// Modified by Longbridge for gpui-fast.
//! vulpine (FOX9-cb9e18): continuous (superellipse) corners, after Plays (MIT; see NOTICE): what the styles paint,
//! what retained tiles and baked backgrounds make of a smoothed corner. The pixels are `gpui_apple`'s
//! `fast::continuous_tests`.

use std::sync::Arc;

use crate::{
    Bounds, ContentMask, Corners, ImageSource, IntoElement as _, Quad, RenderImage,
    SUPERELLIPSE_SMOOTHING, ScaledPixels, Scene, Styled as _, TestAppContext, TileCoord, div, img,
    point, px, rgb, size,
};
use image::{Frame, ImageBuffer};
use smallvec::SmallVec;

fn sb(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x), ScaledPixels(y)),
        size(ScaledPixels(width), ScaledPixels(height)),
    )
}

fn card(smoothing: f32) -> Quad {
    Quad {
        bounds: sb(0., 0., 100., 100.),
        content_mask: ContentMask {
            bounds: sb(0., 0., 512., 512.),
        },
        background: rgb(0x203048).into(),
        corner_radii: Corners::all(ScaledPixels(10.)),
        corner_smoothing: smoothing,
        ..Default::default()
    }
}

#[gpui::test]
fn superellipse_paints_its_background_and_border_smoothed(cx: &mut TestAppContext) {
    let window = cx.add_empty_window();
    window.draw(point(px(0.), px(0.)), size(px(200.), px(200.)), |_, _| {
        div()
            .size(px(100.))
            .bg(rgb(0x203048))
            .border_2()
            .border_color(rgb(0xff7a1c))
            .superellipse(px(16.))
            .into_any_element()
    });
    let quads = window.update(|window, _| {
        window
            .rendered_frame
            .scene
            .quads
            .iter()
            .map(|quad| (quad.corner_smoothing, quad.corner_radii.top_left))
            .collect::<Vec<_>>()
    });
    let radius = window.update(|window, _| px(16.).scale(window.scale_factor()));
    assert!(quads.len() >= 2, "a background and a border: {quads:?}");
    for (smoothing, top_left) in quads {
        assert_eq!(smoothing, SUPERELLIPSE_SMOOTHING);
        assert_eq!(top_left, radius);
    }
}

#[gpui::test]
fn rounded_paints_circular_corners(cx: &mut TestAppContext) {
    let window = cx.add_empty_window();
    window.draw(point(px(0.), px(0.)), size(px(200.), px(200.)), |_, _| {
        div()
            .size(px(100.))
            .bg(rgb(0x203048))
            .rounded(px(16.))
            .into_any_element()
    });
    let smoothing = window.update(|window, _| {
        window
            .rendered_frame
            .scene
            .quads
            .iter()
            .map(|quad| quad.corner_smoothing)
            .collect::<Vec<_>>()
    });
    assert!(!smoothing.is_empty());
    assert!(smoothing.iter().all(|smoothing| *smoothing == 0.));
}

#[gpui::test]
fn a_superellipse_image_carries_its_smoothing(cx: &mut TestAppContext) {
    let window = cx.add_empty_window();
    let frame = Frame::new(ImageBuffer::from_pixel(
        40,
        40,
        image::Rgba([200, 40, 40, 255]),
    ));
    let image = Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)));
    window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
        img(ImageSource::Render(image.clone()))
            .size(px(40.))
            .superellipse(px(10.))
            .into_any_element()
    });
    let smoothing = window.update(|window, _| {
        window
            .rendered_frame
            .scene
            .polychrome_sprites
            .last()
            .map(|sprite| sprite.corner_smoothing)
    });
    assert_eq!(smoothing, Some(SUPERELLIPSE_SMOOTHING));
}

#[gpui::test]
fn paint_quad_with_smoothing_carries_it_clamped(cx: &mut TestAppContext) {
    let window = cx.add_empty_window();
    window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
        crate::canvas(
            |_, _, _| (),
            |_, _, window, _| {
                let bounds = Bounds::new(point(px(0.), px(0.)), size(px(40.), px(20.)));
                let quad = crate::fill(bounds, rgb(0xffffff)).corner_radii(px(4.));
                window.paint_quad_with_smoothing(quad.clone(), SUPERELLIPSE_SMOOTHING);
                window.paint_quad_with_smoothing(quad.clone(), 3.);
                window.paint_quad(quad);
            },
        )
        .size_full()
        .into_any_element()
    });
    let smoothing = window.update(|window, _| {
        window
            .rendered_frame
            .scene
            .quads
            .iter()
            .map(|quad| quad.corner_smoothing)
            .collect::<Vec<_>>()
    });
    assert_eq!(smoothing, vec![SUPERELLIPSE_SMOOTHING, 1., 0.]);
}

#[test]
fn smoothing_alone_dirties_a_retained_tile() {
    let hash = |smoothing| {
        let mut scene = Scene::default();
        scene.insert_primitive(card(smoothing));
        scene.finish();
        crate::fast::layers::tiles::tile_hashes(&scene, 512, sb(0., 0., 512., 512.))
            [&TileCoord { x: 0, y: 0 }]
    };
    assert_ne!(hash(0.), hash(SUPERELLIPSE_SMOOTHING));
}

#[test]
fn a_smoothed_corner_is_not_baked_as_a_solid_background() {
    // The viewport misses a circular 10 px corner's box but not the 16 px a 0.6 superellipse curves over.
    let viewport = sb(12., 0., 76., 100.);
    let bake = |smoothing| {
        let mut scene = Scene::default();
        scene.insert_primitive(card(smoothing));
        scene.finish();
        crate::fast::layers::background::bake(&scene, viewport, true)
    };
    assert!(
        bake(0.).is_some(),
        "a circular corner outside the viewport bakes"
    );
    assert_eq!(bake(SUPERELLIPSE_SMOOTHING), None);
}

#[test]
fn rounded_after_superellipse_takes_back_the_circle() {
    let mut element = div().superellipse(px(12.)).rounded(px(8.));
    assert_eq!(element.style().corner_smoothing, Some(0.));
    let mut element = div().rounded(px(8.)).superellipse(px(12.));
    assert_eq!(
        element.style().corner_smoothing,
        Some(SUPERELLIPSE_SMOOTHING)
    );
    let mut element = div().superellipse(px(12.)).rounded_tl(px(8.));
    assert_eq!(element.style().corner_smoothing, Some(0.));
}

#[test]
fn a_nan_smoothing_is_none() {
    let mut element = div().corner_smoothing(f32::NAN);
    assert_eq!(element.style().corner_smoothing, Some(0.));
}
