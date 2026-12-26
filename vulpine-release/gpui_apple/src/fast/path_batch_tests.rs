// Modified by Longbridge for gpui-fast.
//! vulpine (FOX9-1ce22e1d): paths look as they do drawn one at a time, whatever is drawn near them. Each scene is drawn
//! twice: as it is, so that paths which follow one another may share a batch, and with an empty quad over the whole
//! frame after every path, so that none can. The two pictures must be the same, to the bit.

use gpui::{
    Background, BorderStyle, Bounds, ContentMask, Corners, DevicePixels, Edges, Path, Pixels, Quad,
    ScaledPixels, Scene, linear_color_stop, linear_gradient, point, px, rgb, rgba, size,
};

use crate::metal_renderer::{InstanceBufferPool, MetalRenderer};

const SIDE: f32 = 128.;

fn renderer() -> MetalRenderer {
    MetalRenderer::new_headless(std::sync::Arc::new(parking_lot::Mutex::new(
        InstanceBufferPool::default(),
    )))
    .expect("a Metal device")
}

fn frame() -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(0.), ScaledPixels(0.)),
        size(ScaledPixels(SIDE), ScaledPixels(SIDE)),
    )
}

fn quad(color: Background) -> Quad {
    Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds: frame(),
        content_mask: ContentMask { bounds: frame() },
        background: color,
        border_color: rgba(0x00000000).into(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
        ..Default::default()
    }
}

/// Which way a scene's paths are painted.
#[derive(Clone, Copy, PartialEq)]
enum Drawn {
    /// One after another, with nothing between them.
    Together,
    /// One after another in one layer, so all have one order.
    InOneLayer,
    /// With an empty quad after each: a batch of its own for every path.
    OneAtATime,
}

type Shape = (Path<Pixels>, Background);

fn scene(shapes: &[Shape], drawn: Drawn) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(rgb(0x2a5b86).into()));
    if drawn == Drawn::InOneLayer {
        scene.push_layer(frame());
    }
    for (path, color) in shapes {
        let mut path = path.scale(1.);
        path.content_mask = ContentMask { bounds: frame() };
        path.color = *color;
        scene.insert_primitive(path);
        if drawn == Drawn::OneAtATime {
            scene.insert_primitive(quad(rgba(0x00000000).into()));
        }
    }
    if drawn == Drawn::InOneLayer {
        scene.pop_layer();
    }
    scene.finish();
    scene
}

fn render(renderer: &mut MetalRenderer, scene: &Scene) -> image::RgbaImage {
    renderer
        .render_scene_to_image(
            scene,
            size(DevicePixels(SIDE as i32), DevicePixels(SIDE as i32)),
        )
        .expect("a readback")
}

/// How many pixels differ, and by how much at most.
fn apart(a: &image::RgbaImage, b: &image::RgbaImage) -> (usize, u8) {
    a.pixels()
        .zip(b.pixels())
        .fold((0, 0), |(count, most), (a, b)| {
            let by = (0..4).map(|c| a.0[c].abs_diff(b.0[c])).max().unwrap_or(0);
            (count + usize::from(by > 0), most.max(by))
        })
}

/// Draws `shapes` one at a time and each other way, and reports the ways that differ.
fn check(name: &str, shapes: &[Shape]) {
    let mut renderer = renderer();
    let alone = render(&mut renderer, &scene(shapes, Drawn::OneAtATime));
    let bare = render(&mut renderer, &scene(&[], Drawn::OneAtATime));
    assert!(apart(&alone, &bare).0 > 100, "{name}: something is drawn");
    let ways = [
        ("together", Drawn::Together),
        ("in one layer", Drawn::InOneLayer),
    ];
    let off: Vec<String> = ways
        .into_iter()
        .filter_map(|(way, drawn)| {
            let (count, most) = apart(&alone, &render(&mut renderer, &scene(shapes, drawn)));
            (count > 0).then(|| format!("{way}: {count} px, at most {most} of 255"))
        })
        .collect();
    assert!(off.is_empty(), "{name}: {}", off.join("; "));
}

fn polygon(corners: &[(f32, f32)]) -> Path<Pixels> {
    let mut path = Path::new(point(px(corners[0].0), px(corners[0].1)));
    for corner in &corners[1..] {
        path.line_to(point(px(corner.0), px(corner.1)));
    }
    path
}

/// A line `width` wide.
fn line(from: (f32, f32), to: (f32, f32), width: f32) -> Path<Pixels> {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let half = width / 2. / dx.hypot(dy);
    let (nx, ny) = (-dy * half, dx * half);
    polygon(&[
        (from.0 + nx, from.1 + ny),
        (to.0 + nx, to.1 + ny),
        (to.0 - nx, to.1 - ny),
        (from.0 - nx, from.1 - ny),
    ])
}

#[test]
fn half_clear_paths_over_one_another_look_as_they_do_one_at_a_time() {
    check(
        "three half-clear shapes",
        &[
            (
                polygon(&[(10.3, 12.1), (96.7, 30.4), (40.2, 101.9)]),
                rgba(0xff7a1a80).into(),
            ),
            (
                polygon(&[(118.4, 8.8), (30.6, 44.3), (90.1, 117.2)]),
                rgba(0x30d0ff66).into(),
            ),
            (
                polygon(&[(20.5, 60.5), (110.5, 58.2), (64.9, 90.3), (22., 88.)]),
                rgba(0xffffff4d).into(),
            ),
        ],
    );
}

#[test]
fn the_edges_of_solid_paths_look_as_they_do_one_at_a_time() {
    // Two halves of a square share their long edge; two lines cross them.
    check(
        "solid shapes that share an edge",
        &[
            (
                polygon(&[(20., 20.), (100., 24.), (24., 100.)]),
                rgb(0xffffff).into(),
            ),
            (
                polygon(&[(100., 24.), (104., 104.), (24., 100.)]),
                rgb(0xffffff).into(),
            ),
            (line((8., 70.), (120., 40.), 1.3), rgb(0xff5500).into()),
            (line((60., 6.), (70., 120.), 0.6), rgb(0x101010).into()),
        ],
    );
}

#[test]
fn curves_and_gradients_look_as_they_do_one_at_a_time() {
    let mut leaf = Path::new(point(px(14.), px(64.)));
    leaf.curve_to(point(px(110.), px(64.)), point(px(60.), px(-10.)));
    leaf.curve_to(point(px(14.), px(64.)), point(px(66.), px(140.)));
    let mut drop = Path::new(point(px(64.), px(10.)));
    drop.curve_to(point(px(64.), px(118.)), point(px(140.), px(70.)));
    drop.curve_to(point(px(64.), px(10.)), point(px(-10.), px(70.)));
    check(
        "a curve over a curve",
        &[
            (leaf, rgba(0x55ff99b0).into()),
            (
                drop,
                linear_gradient(
                    30.,
                    linear_color_stop(rgba(0xff00aa99), 0.),
                    linear_color_stop(rgba(0x0033ff40), 1.),
                ),
            ),
        ],
    );
}

/// Paths that do not meet but share a pixel at their boxes' edges, and one far from them all.
#[test]
fn paths_that_share_only_a_pixel_look_as_they_do_one_at_a_time() {
    let block =
        |x: f32, y: f32, w: f32, h: f32| polygon(&[(x, y), (x + w, y), (x + w, y + h), (x, y + h)]);
    check(
        "blocks side by side inside a pixel",
        &[
            (block(10.25, 10.25, 30., 30.), rgba(0xffffffc0).into()),
            (block(40.25, 10.25, 30., 30.), rgba(0xff2200c0).into()),
            (block(40.625, 40.375, 30., 30.25), rgba(0x00ff22c0).into()),
            (block(10.75, 40.625, 29.75, 30.), rgba(0x2200ffc0).into()),
            (block(90.375, 92.75, 20.375, 20.5), rgba(0xffff00c0).into()),
        ],
    );
}

/// Many thin half-clear lines, as an iris or a map draws them.
fn thicket(count: usize) -> Vec<Shape> {
    let mut seed = 0x9e37_79b9_u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 12_000) as f32 / 100. + 4.
    };
    (0..count)
        .map(|index| {
            let path = line((next(), next()), (next(), next()), 0.4 + next() / 60.);
            let color = [0xffffff90, 0xff7a1a70, 0x30d0ffff, 0x10101058][index % 4];
            (path, rgba(color).into())
        })
        .collect()
}

#[test]
fn a_thicket_of_lines_looks_as_it_does_one_at_a_time() {
    check("forty lines", &thicket(40));
}

/// What else the frame draws first moves where the renderer keeps a path, not how it looks.
#[test]
fn a_path_looks_the_same_whatever_paths_come_before_it() {
    let mut renderer = renderer();
    let shapes = thicket(12);
    // all in the lowest corner, which is painted over afterwards
    let corner = |renderer: &mut MetalRenderer, before: &[(f32, f32)]| {
        let mut all: Vec<Shape> = before
            .iter()
            .map(|&(w, h)| {
                let shape = polygon(&[(1., 124.), (1. + w, 124.), (1., 124. + h)]);
                (shape, rgb(0xffffff).into())
            })
            .collect();
        all.extend(shapes.iter().cloned());
        let mut picture = render(renderer, &scene(&all, Drawn::OneAtATime));
        for pixel in picture.enumerate_pixels_mut() {
            if pixel.0 < 40 && pixel.1 > 122 {
                pixel.2.0 = [0; 4];
            }
        }
        picture
    };
    let alone = corner(&mut renderer, &[]);
    for before in [
        &[(3.3, 2.2)][..],
        &[(17.7, 1.1), (4.9, 3.1)],
        &[(30.1, 3.9), (30.1, 3.9), (30.1, 3.9), (9., 1.), (22.5, 2.5)],
    ] {
        let moved = corner(&mut renderer, before);
        assert_eq!(apart(&alone, &moved), (0, 0), "after {before:?}");
    }
}

/// The same on the way a page with a rounded card is drawn.
#[gpui::test]
fn paths_in_a_rounded_card_look_as_they_do_one_at_a_time(cx: &mut gpui::TestAppContext) {
    use gpui::{ParentElement as _, Styled as _};
    fn card(parted: bool) -> gpui::Div {
        let paths = move || {
            gpui::canvas(
                |_, _, _| (),
                move |bounds, (), window, _| {
                    for (mut path, color) in thicket(16) {
                        path.bounds.origin = path.bounds.origin + bounds.origin;
                        for vertex in &mut path.vertices {
                            vertex.xy_position = vertex.xy_position + bounds.origin;
                        }
                        window.paint_path(path, color);
                        if parted {
                            // too faint to change a pixel, and enough to part the batch
                            window.paint_quad(gpui::fill(bounds, gpui::black().opacity(0.0005)));
                        }
                    }
                },
            )
            .absolute()
            .size_full()
        };
        gpui::div()
            .relative()
            .size(px(64.))
            .bg(rgb(0x2a5b86))
            .child(paths())
            .child(
                gpui::div()
                    .absolute()
                    .top(px(8.))
                    .left(px(8.))
                    .size(px(48.))
                    .rounded(px(12.))
                    .overflow_hidden()
                    .bg(rgb(0x804020))
                    .child(paths()),
            )
    }
    let together = super::layers::tests::render_div_fixture(cx, || card(false)).0;
    let parted = super::layers::tests::render_div_fixture(cx, || card(true)).0;
    let off = together
        .iter()
        .zip(&parted)
        .map(|(a, b)| a.abs_diff(*b))
        .fold((0, 0), |(count, most): (usize, u8), by| {
            (count + usize::from(by > 0), most.max(by))
        });
    assert_eq!(off, (0, 0), "channels that differ, and by how much at most");
}

/// Paths that fill more than one picture add some, at most three as large as the frame, and a while without them lets
/// them go.
#[test]
fn the_pictures_a_frame_adds_are_few_and_let_go() {
    let mut renderer = renderer();
    let crowded = scene(&thicket(200), Drawn::Together);
    let quiet = scene(&thicket(1), Drawn::Together);
    render(&mut renderer, &quiet);
    assert_eq!(renderer.fast_path_pictures.added.count(), 0);
    render(&mut renderer, &crowded);
    assert_eq!(
        renderer.fast_path_pictures.added.count(),
        super::path_pictures::MAX_PICTURES - 1
    );
    for _ in 0..130 {
        render(&mut renderer, &quiet);
    }
    assert_eq!(renderer.fast_path_pictures.added.count(), 0);
}

/// A large path of lines is drawn in parts, only where its lines are. It looks the same whatever is drawn before it, and
/// as it does drawn whole.
#[test]
fn a_large_path_cut_into_parts_looks_the_same_among_others() {
    const WIDE: f32 = 700.;
    let shot = |renderer: &mut MetalRenderer, whole: bool, before: &[(f32, f32)]| {
        let mut path = Path::new(point(px(20.), px(30.)));
        let mut seed = 5u32;
        let mut next = || {
            seed = seed.wrapping_mul(48_271) % 0x7fff_ffff;
            (seed % 66_000) as f32 / 100. + 10.
        };
        let solid = (point(0., 1.), point(0., 1.), point(0., 1.));
        for index in 0..14 {
            let (a, b) = ((next(), next()), (next(), next()));
            path.move_to(point(px(a.0), px(a.1)));
            if index % 2 == 0 {
                path.curve_to(point(px(b.0), px(b.1)), point(px(a.0), px(b.1)));
            }
            let long = (b.0 - a.0).hypot(b.1 - a.1);
            let (x, y) = ((a.1 - b.1) / long, (b.0 - a.0) / long);
            let at = |p: (f32, f32), by: f32| point(px(p.0 + x * by), px(p.1 + y * by));
            path.push_triangle((at(a, 0.), at(a, 1.2), at(b, 0.)), solid);
            path.push_triangle((at(a, 1.2), at(b, 1.2), at(b, 0.)), solid);
        }
        if whole {
            // triangles of no area over every cell: nothing is drawn by them, and nothing is worth cutting out
            for y in 0..11 {
                let y = px(y as f32 * 64. + 32.);
                let (from, to) = (point(px(0.), y), point(px(WIDE), y));
                path.push_triangle((from, to, to), solid);
            }
        }
        let frame = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(WIDE), ScaledPixels(WIDE)),
        );
        let mut path = path.scale(1.);
        path.content_mask = ContentMask { bounds: frame };
        path.color = linear_gradient(
            60.,
            linear_color_stop(rgba(0xffffffc0), 0.),
            linear_color_stop(rgba(0xff5500a0), 1.),
        );
        // the gradient is laid over the box, which the added triangles must not change
        path.bounds = frame;
        let mut scene = Scene::default();
        // paths of no colour, which take places of their own
        for (w, h) in before {
            let corners = [(100., 90.), (100. + w, 90.), (100., 90. + h)];
            let mut first = polygon(&corners).scale(1.);
            first.content_mask = ContentMask { bounds: frame };
            first.color = rgba(0xffffff00).into();
            scene.insert_primitive(first);
        }
        scene.insert_primitive(path);
        scene.finish();
        renderer
            .render_scene_to_image(&scene, size(DevicePixels(700), DevicePixels(700)))
            .expect("a readback")
    };
    let mut renderer = renderer();
    let whole = shot(&mut renderer, true, &[]);
    let cut = shot(&mut renderer, false, &[]);
    let drawn = whole.pixels().filter(|pixel| pixel.0[0] > 0).count();
    let neighbours: [&[(f32, f32)]; 8] = [
        &[(33.3, 71.9)],
        &[(5., 5.)],
        &[(190., 60.)],
        &[(333., 201.)],
        &[(9., 130.), (40., 40.)],
        &[(90., 65.); 5],
        &[(500., 90.); 4],
        &[(21., 17.); 90],
    ];
    for before in neighbours {
        assert_eq!(apart(&cut, &shot(&mut renderer, false, before)), (0, 0));
        assert_eq!(apart(&whole, &shot(&mut renderer, true, before)), (0, 0));
    }
    // Drawn whole it is as good as the same: the chip's sums for a line hundreds of px long are out by up to 1/1000 px,
    // so one of the four samples of a pixel may fall to the other side of an edge that runs through it.
    assert!(drawn > 50_000);
    let (pixels, most) = apart(&whole, &cut);
    assert!(pixels <= 1 && most <= 64, "{pixels} apart, by {most}");
}
