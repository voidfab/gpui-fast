//! The effect pass run headless on a texture of known pixels and read back. The draft look's ink is held to the CPU rule's
//! (vulpine HFX29): the card and the ink are pictures made by vulpine-gpui-looks' `draft::draw`, which this fork does not
//! depend on. The ASCII and CRT looks are held to the pictures they drew before the draft look came.

use super::{Effect, MAGIC, SLOTS};
use crate::fast::rounded_clip::default_mask;
use crate::metal_renderer::{MetalRenderer, new_command_encoder_for_texture};
use anyhow::{Context as _, Result};
use gpui::{
    Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, Quad, ScaledPixels, Scene, point, size,
};
use objc2::rc::autoreleasepool;
use objc2_metal::{
    MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _, MTLDevice as _, MTLOrigin,
    MTLPixelFormat, MTLRegion, MTLSize, MTLStorageMode, MTLTexture as _, MTLTextureDescriptor,
    MTLTextureUsage,
};
use std::ptr::NonNull;

const CARD: &[u8] = include_bytes!("shader_effect_draft_card.png");
const INK: &[u8] = include_bytes!("shader_effect_draft_ink.png");
const CARD_WIDTH: usize = 192;
const CARD_HEIGHT: usize = 160;
/// The target around the card: what is outside the look's bounds must neither change nor be read.
const LEFT: usize = 13;
const TOP: usize = 9;
const WIDTH: usize = CARD_WIDTH + 31;
const HEIGHT: usize = CARD_HEIGHT + 24;
const OUTSIDE: [u8; 3] = [255, 0, 255];

const PAPER: [f32; 3] = [0.965, 0.957, 0.933];
const DARK_INK: [f32; 3] = [0.090, 0.118, 0.180];

fn card() -> Result<Vec<[u8; 3]>> {
    let image = image::load_from_memory(CARD)?.into_rgb8();
    assert_eq!(image.dimensions(), (CARD_WIDTH as u32, CARD_HEIGHT as u32));
    Ok(image.pixels().map(|pixel| pixel.0).collect())
}

fn bounds(x: usize, y: usize, width: usize, height: usize) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x as f32), ScaledPixels(y as f32)),
        size(ScaledPixels(width as f32), ScaledPixels(height as f32)),
    )
}

/// The effect a group's scene with these sixteen values asks for, read from its sentinels.
fn effect(values: [f32; SLOTS * 4]) -> Effect {
    let place = bounds(LEFT, TOP, CARD_WIDTH, CARD_HEIGHT);
    let mut scene = Scene::default();
    for (slot, four) in values.chunks_exact(4).enumerate() {
        scene.insert_primitive(Quad {
            bounds: bounds(LEFT, TOP, 1, 1),
            content_mask: ContentMask { bounds: place },
            background: Hsla {
                h: four[0],
                s: four[1],
                l: four[2],
                a: 1.0 / 1024.0,
            }
            .into(),
            border_color: Hsla {
                h: MAGIC,
                s: slot as f32 / SLOTS as f32,
                l: four[3],
                a: 0.0,
            },
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
            ..Default::default()
        });
    }
    scene.finish();
    Effect::find(&scene, place).expect("four sentinels are an effect")
}

/// The target after the pass: `card` in its place on [`OUTSIDE`], shaded.
fn shade(renderer: &MetalRenderer, card: &[[u8; 3]], effect: &Effect) -> Result<Vec<[u8; 4]>> {
    let mut bytes: Vec<u8> = Vec::with_capacity(WIDTH * HEIGHT * 4);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let inside =
                (LEFT..LEFT + CARD_WIDTH).contains(&x) && (TOP..TOP + CARD_HEIGHT).contains(&y);
            let [r, g, b] = if inside {
                card[(y - TOP) * CARD_WIDTH + x - LEFT]
            } else {
                OUTSIDE
            };
            bytes.extend([b, g, r, 255]);
        }
    }
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: WIDTH,
            height: HEIGHT,
            depth: 1,
        },
    };
    let viewport = size(DevicePixels(WIDTH as i32), DevicePixels(HEIGHT as i32));
    autoreleasepool(|_| {
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: both sides are positive, for a 2D texture.
        unsafe {
            descriptor.setWidth(WIDTH);
            descriptor.setHeight(HEIGHT);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let target = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("a target")?;
        // SAFETY: `bytes` holds the whole region at this row length, and Metal copies it in the call.
        unsafe {
            target.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                NonNull::from(bytes.as_mut_slice()).cast(),
                WIDTH * 4,
            );
        }
        let commands = renderer
            .command_queue
            .commandBuffer()
            .context("a command buffer")?;
        let encoder = new_command_encoder_for_texture(&commands, &target, viewport, None)?;
        let encoder = effect.apply(renderer, &target, viewport, &commands, encoder, |encoder| {
            default_mask(encoder)
        })?;
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        // SAFETY: `bytes` is as long as the region at this row length, and the GPU is done with the texture.
        unsafe {
            target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::from(bytes.as_mut_slice()).cast(),
                WIDTH * 4,
                region,
                0,
            );
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|p| [p[2], p[1], p[0], p[3]])
            .collect())
    })
}

/// The draft rule's whole numbers: threshold, line width, reach, around, hatch, shade, the ground's tone.
type Rule = [f32; 7];

fn draft_values(rule: Rule, paper: [f32; 3], ink: [f32; 3], mix: f32) -> [f32; SLOTS * 4] {
    let [threshold, width, reach, around, hatch, shade, tone] = rule;
    [
        1.0,
        mix,
        threshold / 2040.0,
        shade / 255.0,
        width / 2.0,
        tone / 2.0,
        reach / 12.0,
        hatch / 12.0,
        paper[0],
        paper[1],
        paper[2],
        around / 24.0,
        ink[0],
        ink[1],
        ink[2],
        0.0,
    ]
}

/// The rule each third of the ink picture was drawn by, and whether on the card's negative: `InkRule` as `Draft::SHEET`
/// gives it for a dark page at 2x, a light page at 2x with a half point line, and an unnamed page at 1x.
const DRAWN: [(bool, Rule); 3] = [
    (false, [96., 2., 11., 15., 6., 18., 1.]),
    (true, [96., 1., 11., 15., 6., 18., 2.]),
    (false, [96., 1., 6., 8., 3., 18., 0.]),
];

/// Every pixel's ink is the CPU rule's; only the last mix of ink into paper may round one level apart.
#[test]
fn draft_draws_the_cpu_rules_ink() -> Result<()> {
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let card = card()?;
    let negative: Vec<[u8; 3]> = card.iter().map(|c| c.map(|v| 255 - v)).collect();
    let want = image::load_from_memory(INK)?.into_luma8();
    for (nth, (light, rule)) in DRAWN.into_iter().enumerate() {
        for (paper, ink) in [(PAPER, DARK_INK), (DARK_INK, PAPER)] {
            let effect = effect(draft_values(rule, paper, ink, 1.0));
            let source = if light { &negative } else { &card };
            let drawn = shade(&renderer, source, &effect)?;
            let mut wrong = Vec::new();
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let inside = (LEFT..LEFT + CARD_WIDTH).contains(&x)
                        && (TOP..TOP + CARD_HEIGHT).contains(&y);
                    let got = drawn[y * WIDTH + x];
                    let expected = if inside {
                        let row = nth * CARD_HEIGHT + y - TOP;
                        let amount = f32::from(want.get_pixel((x - LEFT) as u32, row as u32).0[0]);
                        std::array::from_fn(|c| {
                            let value = paper[c] + (ink[c] - paper[c]) * amount / 255.0;
                            (value * 255.0).round() as u8
                        })
                    } else {
                        OUTSIDE
                    };
                    let near = (0..3).all(|c| got[c].abs_diff(expected[c]) <= u8::from(inside));
                    if !near || got[3] != 255 {
                        wrong.push((x, y, expected, got));
                    }
                }
            }
            assert!(
                wrong.is_empty(),
                "rule {nth}: {} pixels differ, first {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(6)]
            );
        }
    }
    Ok(())
}

/// At a mix of nothing the look leaves every pixel as it was.
#[test]
fn draft_fades_from_the_picture_itself() -> Result<()> {
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let card = card()?;
    let effect = effect(draft_values(DRAWN[0].1, PAPER, DARK_INK, 0.0));
    let drawn = shade(&renderer, &card, &effect)?;
    for (index, source) in card.iter().enumerate() {
        let (x, y) = (index % CARD_WIDTH, index / CARD_WIDTH);
        let [r, g, b, _] = drawn[(y + TOP) * WIDTH + x + LEFT];
        assert_eq!([r, g, b], *source, "{x}, {y}");
    }
    Ok(())
}

/// Values no kit sends still land in the ranges the shader's fixed arrays hold.
#[test]
fn draft_bounds_the_rule_whatever_the_values() {
    for value in [0.0, 1.0, 9.0, -3.0, f32::NAN] {
        let mut values = [value; SLOTS * 4];
        values[0] = 1.0;
        let effect = Effect {
            values,
            bounds: bounds(0, 0, 8, 8),
            clip: bounds(0, 0, 8, 8),
        };
        let uniforms = effect.uniforms((0, 0, 8, 8), size(DevicePixels(8), DevicePixels(8)));
        // The shader casts to int: a NaN there is 0 in Metal, so none may get that far.
        assert!((1.0..=12.0).contains(&uniforms.tone[2]), "reach {value}");
        assert!((2.0..=12.0).contains(&uniforms.tone[3]), "hatch {value}");
        assert!((1.0..=24.0).contains(&uniforms.ground[3]), "around {value}");
        assert!(
            (0.0..=2040.0).contains(&uniforms.look[2]),
            "threshold {value}"
        );
    }
}

/// FNV-1a of the card under the ASCII and the CRT look, recorded on the commit before the draft look (841167883bd7) with
/// this file applied to it, one row per GPU family (their filtering differs). A Mac whose GPU draws none of these fails
/// with its hashes, to be recorded the same way.
const BEFORE_DRAFT: [(&str, [u64; 2]); 1] = [(
    "MacBook Air (Mac15,13, M3)",
    [0x3735_fdd7_6928_f941, 0x65bf_ae76_d269_505b],
)];

#[test]
fn ascii_and_crt_draw_as_they_did_before_draft() -> Result<()> {
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let card = card()?;
    let ascii = [
        0.25, 1.0, 0.125, 0.65, 0.18, 0.3, 0.35, 0.0, 0.012, 0.016, 0.035, 0.08, 0.0, 0.0, 0.0, 0.0,
    ];
    let crt = [
        0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.28, 0.5, 0.0, 0.0, 0.0, 0.0, 0.12, 0.045, 0.16, 0.25,
    ];
    let mut hashes = [0u64; 2];
    for (hash, values) in hashes.iter_mut().zip([ascii, crt]) {
        let drawn = shade(&renderer, &card, &effect(values))?;
        assert_ne!(
            drawn[(TOP + 30) * WIDTH + LEFT + 14][..3],
            card[30 * CARD_WIDTH + 14]
        );
        *hash = drawn
            .as_flattened()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
            });
    }
    assert!(
        BEFORE_DRAFT.iter().any(|(_, golden)| *golden == hashes),
        "this GPU draws {hashes:#x?}"
    );
    Ok(())
}
