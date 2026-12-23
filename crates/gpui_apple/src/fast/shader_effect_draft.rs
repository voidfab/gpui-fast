// vulpine (HFX29), not upstream: the draft look's passes.
//! What the draft look works out about a picture before its ink is drawn: its luma, which tiles are flat, the rule's five
//! filters and each pixel's mark (`shader_effect_draft.metal` says why it is done in passes). The shaders are a library of
//! their own, so if they do not build only this look is lost, and only a frame that asks for it pays for building them.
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

/// The picture's own rim around the filters, and a tile's side, in pixels: the shader's.
const PAD: usize = 40;
const TILE: usize = 16;

pub(super) type Map = Retained<ProtocolObject<dyn MTLTexture>>;

const PAIR: MTLPixelFormat = MTLPixelFormat::RG8Unorm;
/// Each pass's fragment function and what it draws into, in order.
const PASSES: [(&str, &[MTLPixelFormat]); 8] = [
    ("draft_luma", &[PAIR]),
    ("draft_tiles", &[PAIR]),
    ("draft_rings", &[MTLPixelFormat::RGBA8Unorm]),
    ("draft_filter_1", &[PAIR; 5]),
    ("draft_filter_2", &[PAIR; 5]),
    ("draft_filter_3", &[PAIR; 5]),
    ("draft_filter_4", &[PAIR; 5]),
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
                // SAFETY: a pass draws into five at most, within the pipeline's color attachment array.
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
    let padded = (width + 2 * PAD, height + 2 * PAD);
    let tiled = (padded.0.div_ceil(TILE), padded.1.div_ceil(TILE));
    let luma = map(device, PAIR, padded)?;
    let tiles = map(device, PAIR, tiled)?;
    let rings = map(device, MTLPixelFormat::RGBA8Unorm, tiled)?;
    let marks = map(device, MTLPixelFormat::R16Uint, (width + 2, height + 2))?;
    let filters = || -> Result<Vec<Map>> { (0..5).map(|_| map(device, PAIR, padded)).collect() };
    // Each filter reads what the one before it drew, so two sets of five serve the four.
    let (one, two) = (filters()?, filters()?);
    let pass = |index: usize, into: &[Map], from: &[&ProtocolObject<dyn MTLTexture>]| {
        draw(commands, &pipelines[index], uniforms, into, from)
    };
    let filtered = |index: usize, into: &[Map], set: &[Map]| {
        let from: Vec<&ProtocolObject<dyn MTLTexture>> = [&luma, &rings]
            .into_iter()
            .chain(set)
            .map(|map| &**map)
            .collect();
        pass(index, into, &from)
    };
    pass(0, std::slice::from_ref(&luma), &[copy])?;
    pass(1, std::slice::from_ref(&tiles), &[&luma])?;
    pass(2, std::slice::from_ref(&rings), &[&tiles])?;
    filtered(3, &one, &[])?;
    filtered(4, &two, &one)?;
    filtered(5, &one, &two)?;
    filtered(6, &two, &one)?;
    filtered(7, std::slice::from_ref(&marks), &two)?;
    Ok(Some([luma, rings, marks]))
}

/// One pass: every pixel of `into`, from the maps in `from`.
fn draw(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    pipeline: &Pipeline,
    uniforms: &Uniforms,
    into: &[Map],
    from: &[&ProtocolObject<dyn MTLTexture>],
) -> Result<()> {
    let descriptor = MTLRenderPassDescriptor::new();
    for (index, map) in into.iter().enumerate() {
        // SAFETY: a pass draws into five at most, within the render pass's color attachment array.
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
