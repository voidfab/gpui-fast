// Modified by Longbridge for gpui-fast.
//! vulpine (FOX9-cb9e18): continuous (superellipse) corners, after Plays (MIT; see NOTICE), through the headless
//! Metal renderer and read back. Quads without smoothing must draw exactly as the published renderer draws them
//! (the golden below was recorded on the commit before the patch); a smoothed corner must leave the circular arc
//! where the two differ most, at 45 degrees, and match a CPU twin of the superellipse everywhere; a corner as round as
//! its quad allows (a pill) stays circular.

use std::borrow::Cow;

use gpui::{
    AtlasKey, AtlasTile, BorderStyle, Bounds, ContentMask, Corners, DevicePixels, Edges, ImageId,
    PlatformAtlas as _, PolychromeSprite, Quad, RenderImageParams, ScaledPixels, Scene,
    linear_color_stop, linear_gradient, point, rgb, rgba, size,
};

use crate::metal_renderer::{InstanceBufferPool, MetalRenderer};

/// FNV-1a of the readback of [`published_scene`] at [`SIDE`] px, recorded on the commit before the patch
/// (voidfab/gpui-fast `vulpine-0.1.17-4`, 5d60b7e), headless, one per GPU it was recorded on (a frame is the same
/// picture only on the same GPU family: their antialiasing differs). Each was recorded by running this test on
/// 5d60b7e with this file applied and reading the hash its failure printed (vulpine CNR1, 2026-11-29): the first on
/// a MacBook Pro (Mac14,6), the second on a MacBook Air build host; the patched commit draws the same hash on each. A
/// Mac whose GPU draws none of these fails with its hash, to be recorded the same way on the unpatched commit.
const PUBLISHED_GOLDENS: [(&str, u64); 2] = [
    ("MacBook Pro (Mac14,6)", 0xca10_cdd7_3e2a_aa0b),
    ("MacBook Air build host", 0x429f_9ba0_e795_1a85),
];

const SIDE: f32 = 160.;

fn renderer() -> MetalRenderer {
    MetalRenderer::new_headless(std::sync::Arc::new(parking_lot::Mutex::new(
        InstanceBufferPool::default(),
    )))
    .expect("a Metal device")
}

fn sb(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x), ScaledPixels(y)),
        size(ScaledPixels(width), ScaledPixels(height)),
    )
}

fn frame_mask() -> ContentMask<ScaledPixels> {
    ContentMask {
        bounds: sb(0., 0., SIDE, SIDE),
    }
}

fn render(renderer: &mut MetalRenderer, mut scene: Scene) -> image::RgbaImage {
    scene.finish();
    renderer
        .render_scene_to_image(
            &scene,
            size(DevicePixels(SIDE as i32), DevicePixels(SIDE as i32)),
        )
        .expect("a readback")
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn image_tile(renderer: &MetalRenderer) -> AtlasTile {
    let key = AtlasKey::Image(RenderImageParams {
        image_id: ImageId(9_998),
        frame_index: 0,
    });
    let bytes: Vec<u8> = (0..40 * 40)
        .flat_map(|i: u32| {
            [
                (i * 7 % 256) as u8,
                (i * 13 % 256) as u8,
                (i * 3 % 256) as u8,
                255,
            ]
        })
        .collect();
    renderer
        .sprite_atlas()
        .get_or_insert_with(key, &mut || {
            Ok(Some((
                size(DevicePixels(40), DevicePixels(40)),
                Cow::Owned(bytes.clone()),
            )))
        })
        .expect("image uploaded")
        .expect("image tile")
}

fn sprite(tile: AtlasTile, bounds: Bounds<ScaledPixels>, radius: f32) -> PolychromeSprite {
    PolychromeSprite {
        order: 0,
        pad: 0,
        tile,
        grayscale: false.into(),
        opacity: 1.,
        bounds,
        content_mask: frame_mask(),
        corner_radii: Corners::all(ScaledPixels(radius)),
        corner_smoothing: 0.,
        smoothing_pad: 0,
    }
}

fn uniform_tile(renderer: &MetalRenderer, rgba: [u8; 4]) -> AtlasTile {
    let key = AtlasKey::Image(RenderImageParams {
        image_id: ImageId(9_997),
        frame_index: 0,
    });
    let bytes: Vec<u8> = (0..40 * 40).flat_map(|_| rgba).collect();
    renderer
        .sprite_atlas()
        .get_or_insert_with(key, &mut || {
            Ok(Some((
                size(DevicePixels(40), DevicePixels(40)),
                Cow::Owned(bytes.clone()),
            )))
        })
        .expect("image uploaded")
        .expect("image tile")
}

/// A white quad of `radius` corners and `smoothing` over black.
fn white_card(bounds: Bounds<ScaledPixels>, radius: f32, smoothing: f32) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(Quad {
        bounds: sb(0., 0., SIDE, SIDE),
        content_mask: frame_mask(),
        background: rgb(0x000000).into(),
        ..Default::default()
    });
    scene.insert_primitive(Quad {
        bounds,
        content_mask: frame_mask(),
        background: rgb(0xffffff).into(),
        corner_radii: Corners::all(ScaledPixels(radius)),
        corner_smoothing: smoothing,
        ..Default::default()
    });
    scene
}

/// The CPU twin of the Metal quad's coverage of the pixel centred at `(x, y)`: `squircle_corner`, `quad_sdf_impl`
/// and `squircle_corner_sdf` in f32, then `saturate(0.5 - sdf)`.
fn twin_coverage(x: f32, y: f32, bounds: Bounds<ScaledPixels>, radius: f32, smoothing: f32) -> f32 {
    let half = (bounds.size.width.0 / 2., bounds.size.height.0 / 2.);
    let center = (bounds.origin.x.0 + half.0, bounds.origin.y.0 + half.1);
    let room = half.0.min(half.1);
    let (extent, exponent) = if smoothing <= 0. || radius <= 0. || room <= 0. {
        (radius, 2.)
    } else {
        let r = radius.min(room);
        let e = (room / r - 1.).clamp(0., smoothing);
        (r * (1. + e), 2. + e * (10. / 3.))
    };
    let p = (
        (x - center.0).abs() - half.0 + extent,
        (y - center.1).abs() - half.1 + extent,
    );
    let sdf = if exponent == 2. {
        let outside = (p.0.max(0.).powi(2) + p.1.max(0.).powi(2)).sqrt();
        outside + p.0.max(p.1).min(0.) - extent
    } else if p.0 > 0. && p.1 > 0. {
        let a = (p.0 / extent, p.1 / extent);
        let norm = (a.0.powf(exponent) + a.1.powf(exponent)).powf(1. / exponent);
        let g = (
            (a.0 / norm).powf(exponent - 1.) / extent,
            (a.1 / norm).powf(exponent - 1.) / extent,
        );
        (norm - 1.) / (g.0 * g.0 + g.1 * g.1).sqrt().max(0.0001)
    } else {
        p.0.max(p.1) - extent
    };
    (0.5 - sdf).clamp(0., 1.)
}

fn red(image: &image::RgbaImage, x: u32, y: u32) -> u8 {
    image.get_pixel(x, y).0[0]
}

/// Every kind of rounded quad the published renderer draws: fills, borders (even and uneven), a dashed border, a
/// pill, mixed corners, a gradient, and a rounded image.
fn published_scene(renderer: &MetalRenderer) -> Scene {
    let mut scene = Scene::default();
    let quad = |bounds, background: gpui::Background| Quad {
        bounds,
        content_mask: frame_mask(),
        background,
        ..Default::default()
    };
    scene.insert_primitive(quad(sb(0., 0., SIDE, SIDE), rgb(0x10141c).into()));
    scene.insert_primitive(Quad {
        corner_radii: Corners::all(ScaledPixels(12.)),
        ..quad(sb(6., 6., 70., 46.), rgb(0xe8eef8).into())
    });
    scene.insert_primitive(Quad {
        corner_radii: Corners::all(ScaledPixels(16.)),
        border_widths: Edges::all(ScaledPixels(2.)),
        border_color: rgba(0xff7a1cff).into(),
        ..quad(sb(84., 6., 70., 46.), rgba(0x20304880).into())
    });
    scene.insert_primitive(Quad {
        corner_radii: Corners::all(ScaledPixels(10.)),
        border_widths: Edges {
            top: ScaledPixels(1.),
            right: ScaledPixels(3.),
            bottom: ScaledPixels(5.),
            left: ScaledPixels(2.),
        },
        border_color: rgb(0x7ad0ff).into(),
        ..quad(sb(6., 60., 70., 40.), rgba(0x00000000).into())
    });
    scene.insert_primitive(Quad {
        corner_radii: Corners::all(ScaledPixels(9.)),
        border_widths: Edges::all(ScaledPixels(2.)),
        border_color: rgb(0xffffff).into(),
        border_style: BorderStyle::Dashed,
        ..quad(sb(84., 60., 70., 40.), rgba(0x00000000).into())
    });
    scene.insert_primitive(Quad {
        corner_radii: Corners::all(ScaledPixels(12.)),
        ..quad(sb(6., 108., 80., 24.), rgb(0x3ccf8e).into())
    });
    scene.insert_primitive(Quad {
        corner_radii: Corners {
            top_left: ScaledPixels(0.),
            top_right: ScaledPixels(8.),
            bottom_right: ScaledPixels(20.),
            bottom_left: ScaledPixels(4.),
        },
        ..quad(
            sb(94., 108., 60., 46.),
            linear_gradient(
                45.,
                linear_color_stop(rgb(0xff7a1c), 0.),
                linear_color_stop(rgb(0x6a5cff), 1.),
            ),
        )
    });
    scene.insert_primitive(sprite(image_tile(renderer), sb(6., 136., 40., 20.), 6.));
    scene
}

#[test]
fn quads_without_smoothing_draw_as_published() {
    let mut renderer = renderer();
    let scene = published_scene(&renderer);
    let image = render(&mut renderer, scene);
    let hash = fnv1a(image.as_raw());
    assert!(
        PUBLISHED_GOLDENS.iter().any(|(_, golden)| *golden == hash),
        "the published scene's readback hashes to {hash:#018x}, none of {PUBLISHED_GOLDENS:x?}"
    );
}

#[test]
fn a_smoothed_corner_leaves_the_circle_at_45_degrees() {
    let card = sb(32., 32., 96., 96.);
    let mut renderer = renderer();
    let circular = render(&mut renderer, white_card(card, 24., 0.));
    let smoothed = render(&mut renderer, white_card(card, 24., 0.6));
    // On the diagonal of the top left corner: the circle's edge crosses it at 7.03 px from the corner, the 0.6
    // superellipse's (exponent 4 over 38.4 px) at 6.11 px, so the pixel at (38, 38) is outside one and inside the other.
    assert!(
        red(&circular, 32 + 6, 32 + 6) <= 8,
        "the circle leaves (38, 38) out: {}",
        red(&circular, 38, 38)
    );
    assert!(
        red(&smoothed, 32 + 6, 32 + 6) >= 247,
        "the superellipse fills (38, 38): {}",
        red(&smoothed, 38, 38)
    );
    // Along the side, past the circle's 24 px, the superellipse is still curving (it spreads over 38.4 px).
    assert_eq!(red(&circular, 32, 32 + 30), 255);
    assert!(red(&smoothed, 32, 32 + 30) < 255);
    // Every pixel of both corners within two 8-bit steps of the CPU twin.
    for (image, smoothing) in [(&circular, 0.), (&smoothed, 0.6)] {
        let mut worst = 0u8;
        for y in 32..72u32 {
            for x in 32..72u32 {
                let twin = (twin_coverage(x as f32 + 0.5, y as f32 + 0.5, card, 24., smoothing)
                    * 255.)
                    .round() as u8;
                worst = worst.max(red(image, x, y).abs_diff(twin));
            }
        }
        assert!(
            worst <= 2,
            "smoothing {smoothing}: {worst} steps from the twin"
        );
    }
}

#[test]
fn a_pill_stays_circular() {
    let pill = sb(30., 60., 100., 40.);
    let mut renderer = renderer();
    let circular = render(&mut renderer, white_card(pill, 20., 0.));
    let smoothed = render(&mut renderer, white_card(pill, 20., 0.6));
    assert_eq!(circular.as_raw(), smoothed.as_raw());
}

#[test]
fn a_smoothed_image_cuts_its_corners_as_a_quad_does() {
    let at = sb(40., 40., 80., 80.);
    let mut renderer = renderer();
    let tile = uniform_tile(&renderer, [200, 200, 200, 255]);
    let draw = |renderer: &mut MetalRenderer, smoothing: f32| {
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            bounds: sb(0., 0., SIDE, SIDE),
            content_mask: frame_mask(),
            background: rgb(0x000000).into(),
            ..Default::default()
        });
        scene.insert_primitive(PolychromeSprite {
            corner_smoothing: smoothing,
            ..sprite(tile, at, 20.)
        });
        render(renderer, scene)
    };
    let circular = draw(&mut renderer, 0.);
    let smoothed = draw(&mut renderer, 0.6);
    // The top left corner's diagonal: the circle's edge at 45.86 px, the superellipse's at 45.09 px.
    assert!(red(&circular, 45, 45) <= 8, "{}", red(&circular, 45, 45));
    assert!(red(&smoothed, 45, 45) >= 190, "{}", red(&smoothed, 45, 45));
    assert_eq!(circular.get_pixel(80, 80), smoothed.get_pixel(80, 80));
}

#[test]
fn a_smoothed_border_follows_the_superellipse() {
    let card = sb(32., 32., 96., 96.);
    let draw = |smoothing: f32| {
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            bounds: sb(0., 0., SIDE, SIDE),
            content_mask: frame_mask(),
            background: rgb(0x000000).into(),
            ..Default::default()
        });
        scene.insert_primitive(Quad {
            bounds: card,
            content_mask: frame_mask(),
            background: rgba(0x00000000).into(),
            border_widths: Edges::all(ScaledPixels(2.)),
            border_color: rgb(0xffffff).into(),
            corner_radii: Corners::all(ScaledPixels(24.)),
            corner_smoothing: smoothing,
            ..Default::default()
        });
        scene
    };
    let mut renderer = renderer();
    let circular = render(&mut renderer, draw(0.));
    let smoothed = render(&mut renderer, draw(0.6));
    // The border's outer edge on the diagonal moves in with the fill's (see the 45 degree test): the ring is drawn on
    // the superellipse, not on the circle.
    assert!(red(&circular, 38, 38) <= 8);
    assert!(red(&smoothed, 38, 38) >= 200, "{}", red(&smoothed, 38, 38));
    // Inside the ring both are clear.
    assert_eq!(red(&circular, 80, 80), 0);
    assert_eq!(red(&smoothed, 80, 80), 0);
    // Along the diagonal both rings are as thick (2 px at the normal), the superellipse's starting nearer the corner:
    // the inner edge follows the outer one, so the ring neither thins nor thickens at 45 degrees.
    let ring = |image: &image::RgbaImage| {
        let lit: Vec<u32> = (0..30)
            .filter(|k| red(image, 32 + k, 32 + k) >= 128)
            .collect();
        (lit[0], lit.len())
    };
    let (circular_start, circular_run) = ring(&circular);
    let (smoothed_start, smoothed_run) = ring(&smoothed);
    assert!(
        smoothed_start < circular_start,
        "{smoothed_start} {circular_start}"
    );
    assert!(
        circular_run.abs_diff(smoothed_run) <= 1,
        "{circular_run} {smoothed_run}"
    );
}

#[test]
fn a_dashed_border_stays_circular() {
    let draw = |smoothing: f32| {
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            bounds: sb(0., 0., SIDE, SIDE),
            content_mask: frame_mask(),
            background: rgb(0x000000).into(),
            ..Default::default()
        });
        scene.insert_primitive(Quad {
            bounds: sb(32., 32., 96., 64.),
            content_mask: frame_mask(),
            background: rgba(0x00000000).into(),
            border_widths: Edges::all(ScaledPixels(2.)),
            border_color: rgb(0xffffff).into(),
            border_style: BorderStyle::Dashed,
            corner_radii: Corners::all(ScaledPixels(20.)),
            corner_smoothing: smoothing,
            ..Default::default()
        });
        scene
    };
    let mut renderer = renderer();
    let circular = render(&mut renderer, draw(0.));
    let smoothed = render(&mut renderer, draw(0.6));
    assert_eq!(circular.as_raw(), smoothed.as_raw());
}

#[test]
fn a_nan_smoothing_draws_the_circle() {
    let card = sb(32., 32., 96., 96.);
    let mut renderer = renderer();
    let circular = render(&mut renderer, white_card(card, 24., 0.));
    let nan = render(&mut renderer, white_card(card, 24., f32::NAN));
    assert_eq!(circular.as_raw(), nan.as_raw());
}

/// `build` drawn through a test window (the element tree, `Style::paint`, `Window::paint_quad_with_smoothing` and its
/// border split), then read back, with the window's scale factor.
fn draw_through_window(
    cx: &mut gpui::TestAppContext,
    build: fn() -> gpui::Div,
) -> (image::RgbaImage, f32) {
    use gpui::{AppContext as _, Context, IntoElement, Render};

    struct View(fn() -> gpui::Div);
    impl Render for View {
        fn render(&mut self, _: &mut gpui::Window, _: &mut Context<Self>) -> impl IntoElement {
            (self.0)()
        }
    }
    let window = cx.update(|cx| {
        cx.open_window(Default::default(), |_, cx| cx.new(|_| View(build)))
            .unwrap()
    });
    let mut renderer = renderer();
    window
        .update(cx, |_, window, cx| {
            window.draw(cx).clear(cx);
            let scale = window.scale_factor();
            let side = (64. * scale) as i32;
            let image = renderer
                .render_scene_to_image(
                    window.painted_scene(),
                    size(DevicePixels(side), DevicePixels(side)),
                )
                .expect("a readback");
            (image, scale)
        })
        .unwrap()
}

#[gpui::test]
fn a_superellipse_border_drawn_through_the_window_matches_its_quad(cx: &mut gpui::TestAppContext) {
    use gpui::{ParentElement as _, Styled as _, px};

    // A border-only element: the window splits its quad into strips around the empty interior, which must stay clear
    // of the superellipse's longer corner.
    fn smoothed() -> gpui::Div {
        gpui::div().size(px(64.)).bg(gpui::black()).child(
            gpui::div()
                .absolute()
                .left(px(8.))
                .top(px(8.))
                .size(px(48.))
                .border_2()
                .border_color(gpui::white())
                .superellipse(px(16.)),
        )
    }
    fn circular() -> gpui::Div {
        gpui::div().size(px(64.)).bg(gpui::black()).child(
            gpui::div()
                .absolute()
                .left(px(8.))
                .top(px(8.))
                .size(px(48.))
                .border_2()
                .border_color(gpui::white())
                .superellipse(px(16.))
                .rounded(px(16.)),
        )
    }
    let (through_window, scale) = draw_through_window(cx, smoothed);
    let (rounded, _) = draw_through_window(cx, circular);

    // The same border as one quad, unsplit, with `smoothing`.
    let s = |v: f32| v * scale;
    let side = s(64.);
    let one_quad = |smoothing: f32| {
        let mask = ContentMask {
            bounds: sb(0., 0., side, side),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            bounds: sb(0., 0., side, side),
            content_mask: mask,
            background: rgb(0x000000).into(),
            ..Default::default()
        });
        scene.insert_primitive(Quad {
            bounds: sb(s(8.), s(8.), s(48.), s(48.)),
            content_mask: mask,
            // Style::paint gives a border quad its border color at alpha 0 as its background.
            background: rgba(0xffffff00).into(),
            border_widths: Edges::all(ScaledPixels(s(2.))),
            border_color: rgb(0xffffff).into(),
            corner_radii: Corners::all(ScaledPixels(s(16.))),
            corner_smoothing: smoothing,
            ..Default::default()
        });
        scene.finish();
        renderer()
            .render_scene_to_image(
                &scene,
                size(DevicePixels(side as i32), DevicePixels(side as i32)),
            )
            .expect("a readback")
    };
    let strays = |a: &image::RgbaImage, b: &image::RgbaImage| {
        a.enumerate_pixels()
            .filter_map(|(x, y, p)| {
                let q = b.get_pixel(x, y);
                let worst =
                    p.0.iter()
                        .zip(q.0)
                        .map(|(u, v)| u.abs_diff(v))
                        .max()
                        .unwrap_or(0);
                (worst > 1).then_some((x, y, p.0, q.0))
            })
            .collect::<Vec<_>>()
    };
    // The harness first: the circular border through the window against its one quad.
    let circular_strays = strays(&rounded, &one_quad(0.));
    let smoothed_strays = strays(&through_window, &one_quad(0.6));
    assert!(
        circular_strays.is_empty() && smoothed_strays.is_empty(),
        "scale {scale}: circular {} strays (first {:?}), superellipse {} strays (first {:?})",
        circular_strays.len(),
        &circular_strays[..circular_strays.len().min(4)],
        smoothed_strays.len(),
        &smoothed_strays[..smoothed_strays.len().min(6)]
    );

    // And it is the superellipse, not the circle: `.rounded` after `.superellipse` takes back the circular corner, and
    // between the two edges on the corner's diagonal the pixel is lit only in the superellipse.
    let circle_edge = s(16.) * (1. - std::f32::consts::FRAC_1_SQRT_2);
    let squircle_edge = s(25.6) * (1. - 2f32.powf(-0.25));
    let k = ((circle_edge + squircle_edge) / 2.).floor() as u32;
    let at = s(8.) as u32 + k;
    let (lit, dark) = (red(&through_window, at, at), red(&rounded, at, at));
    assert!(
        lit >= dark.saturating_add(64),
        "superellipse {lit}, circle {dark} at ({at}, {at})"
    );
}
