// vulpine (HFX29), not upstream: the draft look's passes.
//! What the draft look works out about a picture before its ink is drawn: its luma, where it is too even to have ink, and
//! what each pixel is part of (`shader_effect_draft.metal` says how). The shaders are a library of their own, so if they do
//! not build only this look is lost, and only a frame that asks for it pays for building them.
//!
//! The maps are made for the frame and dropped once it is encoded, as the effect's copy is: a window at rest holds none.

use std::cell::RefCell;
use std::ptr::NonNull;

use anyhow::{Context as _, Result};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCompileOptions, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};

use super::{Pipeline, Uniforms};

pub(super) const SOURCE: &str = concat!(
    include_str!("shader_effect.metal"),
    include_str!("shader_effect_draft.metal")
);

/// A tile's side, in pixels: the shader's.
const TILE: usize = 16;
/// A small tile's.
const SMALL: usize = 4;

pub(super) type Map = Retained<ProtocolObject<dyn MTLTexture>>;

/// Each pass's fragment function and what it draws into, in order.
const PASSES: [(&str, &[MTLPixelFormat]); 5] = [
    ("draft_luma", &[MTLPixelFormat::R8Unorm]),
    (
        "draft_tiles",
        &[MTLPixelFormat::RG8Unorm, MTLPixelFormat::RGBA8Unorm],
    ),
    ("draft_rings", &[MTLPixelFormat::RGBA8Unorm; 3]),
    ("draft_small", &[MTLPixelFormat::RG8Unorm]),
    ("draft_mark", &[MTLPixelFormat::R16Uint]),
];

thread_local! {
    static PIPELINES: RefCell<Vec<(u64, Option<Vec<Pipeline>>)>> = const { RefCell::new(Vec::new()) };
}

/// The passes' pipelines, built once per device.
fn pipelines(device: &ProtocolObject<dyn MTLDevice>) -> Option<Vec<Pipeline>> {
    let id = device.registryID();
    PIPELINES.with(|cell| {
        let mut all = cell.borrow_mut();
        if let Some((_, built)) = all.iter().find(|(d, _)| *d == id) {
            return built.clone();
        }
        let built = build(device)
            .map_err(|error| super::warn_once(&format!("the draft passes did not build: {error}")))
            .ok();
        all.push((id, built.clone()));
        built
    })
}

fn build(device: &ProtocolObject<dyn MTLDevice>) -> Result<Vec<Pipeline>, String> {
    let describe = |error: Retained<objc2_foundation::NSError>| error.to_string();
    let library = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(super::source_of(super::DRAFT)),
            Some(&MTLCompileOptions::new()),
        )
        .map_err(describe)?;
    let function = |name: &str| {
        library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| format!("no function {name} in the draft library"))
    };
    let vertex = function("draft_pass_vertex")?;
    PASSES
        .iter()
        .map(|(name, formats)| {
            let descriptor = MTLRenderPipelineDescriptor::new();
            descriptor.setLabel(Some(&NSString::from_str(name)));
            descriptor.setVertexFunction(Some(&vertex));
            let fragment = function(name)?;
            descriptor.setFragmentFunction(Some(&fragment));
            for (index, format) in formats.iter().enumerate() {
                // SAFETY: a pass draws into three at most, within the pipeline's color attachment array.
                let attachment = unsafe {
                    descriptor
                        .colorAttachments()
                        .objectAtIndexedSubscript(index)
                };
                attachment.setPixelFormat(*format);
            }
            device
                .newRenderPipelineStateWithDescriptor_error(&descriptor)
                .map_err(describe)
        })
        .collect()
}

fn map(
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
    (width, height): (usize, usize),
) -> Result<Map> {
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: both sides are positive, for a 2D texture.
    unsafe {
        descriptor.setWidth(width);
        descriptor.setHeight(height);
    }
    descriptor.setPixelFormat(format);
    descriptor.setStorageMode(MTLStorageMode::Private);
    descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
    let map = device
        .newTextureWithDescriptor(&descriptor)
        .context("a map of the draft look could not be made")?;
    #[cfg(test)]
    super::tests::count_map(&map);
    Ok(map)
}

/// What the ink is drawn from: the luma, the flat tiles, the marks.
pub(super) type Maps = [Map; 3];

/// Encodes the passes over `copy`, `width` by `height` pixels, each a render pass of its own on `commands`, which no
/// encoder may hold. `None` when they did not build.
pub(super) fn encode(
    device: &ProtocolObject<dyn MTLDevice>,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    copy: &ProtocolObject<dyn MTLTexture>,
    uniforms: &Uniforms,
    (width, height): (usize, usize),
) -> Result<Option<Maps>> {
    let Some(pipelines) = pipelines(device) else {
        return Ok(None);
    };
    let tiled = (width.div_ceil(TILE), height.div_ceil(TILE));
    // The marks reach one pixel past the picture: the ink of a pixel reads those beside it.
    let small = (width.div_ceil(SMALL), height.div_ceil(SMALL));
    let sizes = [
        (width, height),
        tiled,
        tiled,
        small,
        (width + 2, height + 2),
    ];
    let mut maps: Vec<Vec<Map>> = Vec::new();
    for ((_, formats), size) in PASSES.iter().zip(sizes) {
        let made = formats.iter().map(|format| map(device, *format, size));
        maps.push(made.collect::<Result<_>>()?);
    }
    let [luma, tiles, rings, small, marks] = maps.as_slice() else {
        anyhow::bail!("maps for each pass");
    };
    let pass = |index: usize, from: &[&ProtocolObject<dyn MTLTexture>]| {
        draw(commands, &pipelines[index], uniforms, &maps[index], from)
    };
    pass(0, &[copy])?;
    pass(1, &[&luma[0]])?;
    pass(2, &[&tiles[0], &tiles[1]])?;
    pass(3, &[&luma[0]])?;
    pass(4, &[&luma[0], &rings[0], &rings[1], &rings[2], &small[0]])?;
    #[cfg(test)]
    if super::tests::passes_only() {
        return Ok(None);
    }
    Ok(Some([luma[0].clone(), rings[0].clone(), marks[0].clone()]))
}

/// One pass: every pixel of `into`, from the maps in `from`.
fn draw(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    pipeline: &Pipeline,
    uniforms: &Uniforms,
    into: &[Map],
    from: &[&ProtocolObject<dyn MTLTexture>],
) -> Result<()> {
    #[cfg(test)]
    if !super::tests::pass_runs() {
        return Ok(());
    }
    let descriptor = MTLRenderPassDescriptor::new();
    for (index, map) in into.iter().enumerate() {
        // SAFETY: a pass draws into three at most, within the render pass's color attachment array.
        let attachment = unsafe {
            descriptor
                .colorAttachments()
                .objectAtIndexedSubscript(index)
        };
        attachment.setTexture(Some(map));
        attachment.setLoadAction(MTLLoadAction::DontCare);
        attachment.setStoreAction(MTLStoreAction::Store);
    }
    let encoder = commands
        .renderCommandEncoderWithDescriptor(&descriptor)
        .context("a render pass of the draft look")?;
    encoder.setRenderPipelineState(pipeline);
    // SAFETY: `uniforms` is live for the call, which copies its bytes into the slot the passes read (VulpineEffect at
    // buffer 0); the maps are retained by the command buffer; three vertices cover the target.
    unsafe {
        encoder.setFragmentBytes_length_atIndex(
            NonNull::from(uniforms).cast(),
            std::mem::size_of::<Uniforms>(),
            0,
        );
        for (index, map) in from.iter().enumerate() {
            encoder.setFragmentTexture_atIndex(Some(map), index);
        }
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    encoder.endEncoding();
    Ok(())
}
