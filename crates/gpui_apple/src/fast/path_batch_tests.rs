//! vulpine (FOX9-1ce22e1d): paths look as they do drawn one at a time, whatever is drawn near them. Each scene is drawn
//! twice: as it is, so that paths which follow one another may share a batch, and with an empty quad over the whole
//! frame after every path, so that none can. The two pictures must be the same, to the bit.

use gpui::{
    Background, BorderStyle, Bounds, ContentMask, Corners, DevicePixels, Edges, Path, Pixels,
    Quad, ScaledPixels, Scene, linear_color_stop, linear_gradient, point, px, rgb, rgba, size,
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
        .render_scene_to_image(scene, size(DevicePixels(SIDE as i32), DevicePixels(SIDE as i32)))
        .expect("a readback")
}

/// How many pixels differ, and by how much at most.
fn apart(a: &image::RgbaImage, b: &image::RgbaImage) -> (usize, u8) {
    a.pixels().zip(b.pixels()).fold((0, 0), |(count, most), (a, b)| {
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
    let block = |x: f32, y: f32, w: f32, h: f32| {
        polygon(&[(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
    };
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
#[test]
fn a_thicket_of_lines_looks_as_it_does_one_at_a_time() {
    let mut seed = 0x9e37_79b9_u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 12_000) as f32 / 100. + 4.
    };
    let shapes: Vec<Shape> = (0..40)
        .map(|index| {
            let path = line((next(), next()), (next(), next()), 0.4 + next() / 60.);
            let color = [0xffffff90, 0xff7a1a70, 0x30d0ffff, 0x10101058][index % 4];
            (path, rgba(color).into())
        })
        .collect();
    check("forty lines", &shapes);
}
