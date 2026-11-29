// Modified by Longbridge for gpui-fast.
//! vulpine (FOX9-ec9c60): `over()` of two clear colours, in a wide-gamut (`RGBA16Float`) frame. Plays (MIT; see
//! NOTICE) found the quad shaders' `over()` dividing by the colours' combined alpha: a rounded quad whose background
//! and border are both clear (any rounded element at opacity 0, mid fade-in) came out 0 / 0 at its corners, and the
//! NaN stayed in the half-float drawable as dashed arcs. These draw such a quad over an opaque backdrop and read every
//! value back.

use super::{WIDE_FORMAT, read_wide_texture, take_wide_readback};
use crate::metal_renderer::{InstanceBufferPool, MetalRenderer};
use gpui::{
    Bounds, ContentMask, Corners, DevicePixels, Edges, Quad, ScaledPixels, Scene, point, rgb, rgba,
    size,
};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder as _, MTLCommandBuffer as _, MTLCommandBufferStatus,
    MTLCommandEncoder as _, MTLDevice as _, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
};
use parking_lot::Mutex;
use std::sync::Arc;

const SIDE: i32 = 32;

fn sb(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x), ScaledPixels(y)),
        size(ScaledPixels(width), ScaledPixels(height)),
    )
}

/// An opaque grey backdrop under a rounded quad with a clear background and a clear 2 px border.
fn clear_rounded_quad_scene() -> Scene {
    let mask = ContentMask {
        bounds: sb(0., 0., SIDE as f32, SIDE as f32),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(Quad {
        bounds: sb(0., 0., SIDE as f32, SIDE as f32),
        content_mask: mask,
        background: rgb(0x808080).into(),
        ..Default::default()
    });
    scene.insert_primitive(Quad {
        bounds: sb(4., 4., 24., 24.),
        content_mask: mask,
        background: rgba(0x00000000).into(),
        border_color: rgba(0xffffff00).into(),
        border_widths: Edges::all(ScaledPixels(2.)),
        corner_radii: Corners::all(ScaledPixels(8.)),
        ..Default::default()
    });
    scene.finish();
    scene
}

#[test]
fn clear_over_clear_leaves_a_wide_frame_finite() {
    let scene = clear_rounded_quad_scene();
    // a wide renderer of its own: the process-wide headless switch would turn every other test's renderer wide
    let mut renderer =
        MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default()))).unwrap();
    renderer.switch_pixel_format(WIDE_FORMAT).unwrap();
    let descriptor = MTLTextureDescriptor::new();
    unsafe {
        descriptor.setWidth(SIDE as usize);
        descriptor.setHeight(SIDE as usize);
    }
    descriptor.setPixelFormat(WIDE_FORMAT);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
    descriptor.setStorageMode(if uses_shared_storage {
        MTLStorageMode::Shared
    } else {
        MTLStorageMode::Managed
    });
    let target = renderer
        .device
        .newTextureWithDescriptor(&descriptor)
        .unwrap();
    let command_buffer = renderer
        .render_frame(
            &scene,
            &target,
            size(DevicePixels(SIDE), DevicePixels(SIDE)),
        )
        .unwrap();
    if !uses_shared_storage {
        let blit = command_buffer.blitCommandEncoder().unwrap();
        blit.synchronizeResource(ProtocolObject::from_ref(&*target));
        blit.endEncoding();
    }
    drop(scene);
    command_buffer.commit();
    command_buffer.waitUntilCompleted();
    assert_eq!(command_buffer.status(), MTLCommandBufferStatus::Completed);
    drop(renderer);
    read_wide_texture(&target).unwrap();
    let readback = take_wide_readback().expect("the wide frame's values");
    let mut broken = Vec::new();
    for y in 0..SIDE as u32 {
        for x in 0..SIDE as u32 {
            let value = readback.pixel(x, y);
            let grey = 128. / 255.;
            let srgb_grey = |v: f32| (v - grey).abs() < 0.02;
            if value.iter().any(|channel| !channel.is_finite())
                || !value[..3].iter().all(|channel| srgb_grey(*channel))
            {
                broken.push((x, y, value));
            }
        }
    }
    assert!(
        broken.is_empty(),
        "{} of {} pixels are not the backdrop (first {:?})",
        broken.len(),
        SIDE * SIDE,
        &broken[..broken.len().min(4)]
    );
}

#[test]
fn clear_over_clear_leaves_a_narrow_frame_untouched() {
    let scene = clear_rounded_quad_scene();
    let mut renderer =
        MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default()))).unwrap();
    let image = renderer
        .render_scene_to_image(&scene, size(DevicePixels(SIDE), DevicePixels(SIDE)))
        .unwrap();
    let broken: Vec<_> = image
        .enumerate_pixels()
        .filter(|(_, _, pixel)| pixel.0 != [0x80, 0x80, 0x80, 0xff])
        .map(|(x, y, pixel)| (x, y, pixel.0))
        .collect();
    assert!(
        broken.is_empty(),
        "{} pixels are not the backdrop (first {:?})",
        broken.len(),
        &broken[..broken.len().min(4)]
    );
}
