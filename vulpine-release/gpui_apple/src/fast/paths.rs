// Modified by Longbridge for gpui-fast.
//! A frame whose paths are drawn before its one pass begins.
//!
//! Upstream's `draw_primitives_to_texture` gives every path batch two render
//! command encoders of its own: it ends the main encoder, rasterizes the
//! batch's paths into the cleared intermediate texture in a new encoder, and
//! begins a new main encoder to composite them. A frame with six path batches
//! (six sparklines) thus encodes thirteen render passes. Every encoder costs
//! the CPU a render pass descriptor, an encoder and its viewport, and on Apple
//! GPUs, which render in tiles, every restarted main pass stores the whole
//! drawable to memory and loads it back.
//!
//! Here (vulpine, FOX9-1ce22e1d) `fast::path_pictures` gives every path a
//! place of its own in pictures drawn ahead, and the main pass only copies
//! them.

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, PrimitiveBatch, Scene, Size};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::CFRetained;
use objc2_core_video::CVMetalTexture;
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLTexture,
};

use crate::fast::path_pictures::Plan;
use crate::metal_renderer::{
    InstanceBindings, InstanceBufferWriter, MetalRenderer, new_command_encoder_for_texture,
};

/// Forwarded to by `MetalRenderer::draw_primitives_to_texture`. Encodes the
/// frame and returns its command buffer, or returns `None` for upstream to
/// encode a frame without paths, which has no pass to save.
pub(crate) fn draw_primitives_to_texture(
    renderer: &mut MetalRenderer,
    scene: &Scene,
    instance_bindings: &InstanceBindings,
    writer: &mut InstanceBufferWriter,
    texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
) -> Result<Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>> {
    if crate::fast::rounded_clip::has_groups(scene) {
        return crate::fast::rounded_clip::draw(
            renderer,
            scene,
            instance_bindings,
            writer,
            texture,
            viewport_size,
            surface_textures,
        )
        .map(Some);
    }
    if scene.paths.is_empty() {
        return Ok(None);
    }
    let paths: Vec<_> = scene.paths.iter().collect();
    let mut plan = Plan::new(renderer, &paths, writer, viewport_size)?;

    let command_queue = renderer.command_queue.clone();
    let command_buffer = command_queue
        .commandBuffer()
        .context("creating command buffer")?;
    crate::fast::dynamic_textures::encode_uploads(&command_buffer);
    let alpha = if renderer.opaque { 1. } else { 0. };

    plan.draw_ahead(renderer, viewport_size, &command_buffer)?;
    let mut command_encoder = new_command_encoder_for_texture(
        &command_buffer,
        texture,
        viewport_size,
        Some(MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha,
        }),
    )?;

    for batch in scene.batches() {
        match batch {
            PrimitiveBatch::Shadows(range) => {
                renderer.draw_shadows(range, instance_bindings, viewport_size, &command_encoder)
            }
            PrimitiveBatch::Quads(range) => {
                renderer.draw_quads(range, instance_bindings, viewport_size, &command_encoder)
            }
            PrimitiveBatch::Paths(range) => {
                command_encoder = plan.copy(
                    range.len(),
                    renderer,
                    texture,
                    viewport_size,
                    &command_buffer,
                    command_encoder,
                    |_| {},
                )?;
            }
            PrimitiveBatch::Underlines(range) => {
                renderer.draw_underlines(range, instance_bindings, viewport_size, &command_encoder)
            }
            PrimitiveBatch::MonochromeSprites { texture_id, range } => renderer
                .draw_monochrome_sprites(
                    texture_id,
                    range,
                    instance_bindings,
                    viewport_size,
                    &command_encoder,
                ),
            PrimitiveBatch::PolychromeSprites { texture_id, range } => renderer
                .draw_polychrome_sprites(
                    texture_id,
                    range,
                    instance_bindings,
                    viewport_size,
                    &command_encoder,
                ),
            PrimitiveBatch::Surfaces(range) => {
                if let Err(error) = renderer.draw_surfaces(
                    &scene.surfaces[range.clone()],
                    range.start,
                    instance_bindings,
                    viewport_size,
                    &command_encoder,
                    surface_textures,
                ) {
                    command_encoder.endEncoding();
                    return Err(error);
                }
            }
            PrimitiveBatch::GpuPaints(range) => crate::gpu_painter::draw(
                renderer,
                &scene.gpu_paints[range],
                texture,
                &command_buffer,
                &mut command_encoder,
                viewport_size,
                &[],
            )?,
            // vulpine (FOX9-a010dd): the pass breaks for a snapshot of what is drawn so far.
            PrimitiveBatch::BackdropBlurRects(range) => {
                command_encoder = crate::fast::backdrop::draw(
                    &mut renderer.backdrop,
                    &renderer.device,
                    &command_buffer,
                    command_encoder,
                    texture,
                    &scene.backdrop_blur_rects[range.clone()],
                    range.start,
                    &instance_bindings.backdrop_blur_rects,
                    viewport_size,
                    |_| {},
                )?
            }
            PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
        }
    }

    command_encoder.endEncoding();

    Ok(Some(command_buffer))
}
