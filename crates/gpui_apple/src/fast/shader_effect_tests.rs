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
use objc2::{
    msg_send,
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _, MTLDevice as _, MTLOrigin,
    MTLPixelFormat, MTLRegion, MTLResource as _, MTLSize, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};
use std::{cell::Cell, ptr::NonNull};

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
    let drawn = frame(renderer, (WIDTH, HEIGHT), &mut bytes, effect)?.0;
    Ok(drawn
        .chunks_exact(4)
        .map(|p| [p[2], p[1], p[0], p[3]])
        .collect())
}

/// One frame of `effect` on a target of these BGRA bytes, alone on the GPU: what it drew, and its GPU time in ms.
fn frame(
    renderer: &MetalRenderer,
    (width, height): (usize, usize),
    bytes: &mut [u8],
    effect: &Effect,
) -> Result<(Vec<u8>, f64)> {
    let viewport = size(DevicePixels(width as i32), DevicePixels(height as i32));
    autoreleasepool(|_| {
        let target = texture(renderer, width, height, bytes)?;
        let commands = renderer
            .command_queue
            .commandBuffer()
            .context("a command buffer")?;
        let encoder = new_command_encoder_for_texture(&commands, &target, viewport, None)?;
        let encoder = effect.apply(
            renderer,
            &target,
            viewport,
            &commands,
            encoder,
            default_mask,
        )?;
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        // SAFETY: plain CFTimeInterval reads of a command buffer that has completed.
        let (start, end): (f64, f64) = unsafe {
            (
                msg_send![&*commands, GPUStartTime],
                msg_send![&*commands, GPUEndTime],
            )
        };
        let mut drawn = vec![0; bytes.len()];
        // SAFETY: `drawn` is as long as the region at this row length, and the GPU is done with the texture.
        unsafe {
            target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::from(drawn.as_mut_slice()).cast(),
                width * 4,
                whole(width, height),
                0,
            );
        }
        Ok((drawn, (end - start) * 1000.0))
    })
}

fn whole(width: usize, height: usize) -> MTLRegion {
    MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width,
            height,
            depth: 1,
        },
    }
}

/// A render target that holds `bytes`, BGRA rows from the top.
fn texture(
    renderer: &MetalRenderer,
    width: usize,
    height: usize,
    bytes: &mut [u8],
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    assert_eq!(bytes.len(), width * height * 4);
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: both sides are positive, for a 2D texture.
    unsafe {
        descriptor.setWidth(width);
        descriptor.setHeight(height);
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
            whole(width, height),
            0,
            NonNull::from(bytes).cast(),
            width * 4,
        );
    }
    Ok(target)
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

const CRT: [f32; SLOTS * 4] = [
    0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.28, 0.5, 0.0, 0.0, 0.0, 0.0, 0.12, 0.045, 0.16, 0.25,
];

#[test]
fn ascii_and_crt_draw_as_they_did_before_draft() -> Result<()> {
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let card = card()?;
    let ascii = [
        0.25, 1.0, 0.125, 0.65, 0.18, 0.3, 0.35, 0.0, 0.012, 0.016, 0.035, 0.08, 0.0, 0.0, 0.0, 0.0,
    ];
    let mut hashes = [0u64; 2];
    for (hash, values) in hashes.iter_mut().zip([ascii, CRT]) {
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

thread_local! {
    /// Whether the draft look's shaders are broken on this thread (each has its own pipelines).
    static BROKEN: Cell<bool> = const { Cell::new(false) };
    /// Bytes of the maps the draft look made on this thread.
    static MAP_BYTES: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn draft_is_broken() -> bool {
    BROKEN.get()
}

pub(super) fn count_map(map: &ProtocolObject<dyn MTLTexture>) {
    MAP_BYTES.set(MAP_BYTES.get() + map.allocatedSize());
}

/// Where the draft shaders do not build, a draft group draws as it is and the other looks draw as they do anywhere.
#[test]
fn a_draft_source_that_does_not_build_takes_no_other_look_with_it() -> Result<()> {
    BROKEN.set(true);
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let card = card()?;
    let effect = effect(draft_values(DRAWN[0].1, PAPER, DARK_INK, 1.0));
    let drawn = shade(&renderer, &card, &effect)?;
    for (index, source) in card.iter().enumerate() {
        let (x, y) = (index % CARD_WIDTH, index / CARD_WIDTH);
        let [r, g, b, _] = drawn[(y + TOP) * WIDTH + x + LEFT];
        assert_eq!([r, g, b], *source, "{x}, {y}");
    }
    ascii_and_crt_draw_as_they_did_before_draft()
}

/// A picture's BGRA bytes.
fn bgra(image: &image::RgbImage) -> Vec<u8> {
    let bytes = |p: &image::Rgb<u8>| [p.0[2], p.0[1], p.0[0], 255];
    image.pixels().flat_map(bytes).collect()
}

/// The draft look on all of a picture, black ink on white, is `ink` in every pixel (white less the ink: no rounding).
fn hold_page(
    name: &str,
    page: &image::RgbImage,
    ink: &image::GrayImage,
    light: bool,
) -> Result<()> {
    assert_eq!(page.dimensions(), ink.dimensions());
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let (width, height) = (page.width() as usize, page.height() as usize);
    let place = bounds(0, 0, width, height);
    let effect = Effect {
        values: draft_values(DRAWN[usize::from(light)].1, [1.0; 3], [0.0; 3], 1.0),
        bounds: place,
        clip: place,
    };
    let (drawn, _) = frame(&renderer, (width, height), &mut bgra(page), &effect)?;
    let wrong: Vec<_> = drawn
        .chunks_exact(4)
        .zip(ink.pixels())
        .enumerate()
        .filter(|(_, (got, want))| 255 - got[0] != want.0[0])
        .map(|(at, (got, want))| (at % width, at / width, want.0[0], 255 - got[0]))
        .collect();
    println!(
        "{name}: {} of {} pixels differ",
        wrong.len(),
        width * height
    );
    let first = &wrong[..wrong.len().min(6)];
    assert!(
        wrong.is_empty(),
        "{name}: {} pixels differ, first {first:?}",
        wrong.len()
    );
    Ok(())
}

/// A part of a real page (the showcase's magic page, lit): type at every size, cells, glow and photo-like edges, which the
/// card has only by example.
#[test]
fn draft_draws_the_cpu_rules_ink_of_a_real_page() -> Result<()> {
    let page = image::load_from_memory(include_bytes!("shader_effect_draft_page.png"))?;
    let ink = image::load_from_memory(include_bytes!("shader_effect_draft_page_ink.png"))?;
    hold_page("page", &page.into_rgb8(), &ink.into_luma8(), false)
}

/// The same on whole pages: `VULPINE_DRAFT_PAGES` names pairs `page.png=ink.png:...`, a light page's with "plain" in its
/// name.
#[test]
#[ignore = "whole pages, kept outside the tree: run by name with VULPINE_DRAFT_PAGES=page.png=ink.png"]
fn draft_draws_the_cpu_rules_ink_of_whole_pages() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_PAGES").context("VULPINE_DRAFT_PAGES names pairs")?;
    for pair in names.split(':') {
        let (page, ink) = pair.split_once('=').context("page.png=ink.png")?;
        let (picture, ink) = (
            image::open(page)?.into_rgb8(),
            image::open(ink)?.into_luma8(),
        );
        hold_page(page, &picture, &ink, page.contains("plain"))?;
    }
    Ok(())
}

/// GPU ms a frame of the draft and the CRT look on whole pictures of a page, turn about, each frame on the picture itself
/// and ended before the next is sent: `VULPINE_DRAFT_COST` names PNGs, a light page's with "plain" in its name, and
/// `VULPINE_DRAFT_FRAMES` how many frames of each (10). It fails, and stops, on a first frame over 50 ms or after 15 s.
#[test]
#[ignore = "timed on Metal: run by name with VULPINE_DRAFT_COST=a.png:b.png"]
fn draft_costs_beside_crt() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_COST").context("VULPINE_DRAFT_COST names pictures")?;
    let frames = std::env::var("VULPINE_DRAFT_FRAMES").map_or(Ok(10), |n| n.parse::<usize>())?;
    let started = std::time::Instant::now();
    let renderer = MetalRenderer::new_headless(Default::default())?;
    for name in names.split(':') {
        let page = image::open(name)?.into_rgb8();
        let (width, height) = (page.width() as usize, page.height() as usize);
        let mut bytes = bgra(&page);
        let place = bounds(0, 0, width, height);
        let rule = DRAWN[usize::from(name.contains("plain"))].1;
        let looks = [CRT, draft_values(rule, PAPER, DARK_INK, 1.0)].map(|values| Effect {
            values,
            bounds: place,
            clip: place,
        });
        let mut times = [Vec::new(), Vec::new()];
        // The first frame of each counts for nothing but the 50 ms: it wakes the GPU.
        for turn in 0..2 * (frames + 1) {
            let which = usize::from(matches!(turn % 4, 1 | 2));
            MAP_BYTES.set(0);
            let (_, ms) = frame(&renderer, (width, height), &mut bytes, &looks[which])?;
            if turn < 2 {
                println!(
                    "first frame, look {which}: {ms:.2} ms, maps {} bytes",
                    MAP_BYTES.get()
                );
                anyhow::ensure!(ms <= 50.0, "a frame of {ms:.1} ms: stopped");
            } else {
                times[which].push(ms);
            }
            anyhow::ensure!(started.elapsed().as_secs() < 15, "stopped after 15 s");
        }
        let mut load = [0f64; 3];
        // SAFETY: `load` has room for the three averages asked for.
        unsafe { libc::getloadavg(load.as_mut_ptr(), 3) };
        for (look, times) in ["CRT", "draft"].iter().zip(&mut times) {
            times.sort_by(f64::total_cmp);
            let at = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
            println!(
                "effect cost {width} x {height} {look}: n={} gpu {:.2} / {:.2} ms (median / p95), load {:.1}, {name}",
                times.len(),
                at(0.5),
                at(0.95),
                load[0]
            );
        }
    }
    Ok(())
}

thread_local! { static LEFT_TO_RUN: Cell<usize> = const { Cell::new(usize::MAX) }; }
pub(super) fn pass_runs() -> bool {
    let n = LEFT_TO_RUN.get();
    if n != usize::MAX && n > 0 { LEFT_TO_RUN.set(n - 1); }
    n > 0
}
pub(super) fn passes_only() -> bool { LEFT_TO_RUN.get() != usize::MAX }

#[test]
#[ignore = "profile"]
fn draft_pass_profile() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_COST")?;
    let renderer = MetalRenderer::new_headless(Default::default())?;
    for name in names.split(':') {
        let page = image::open(name)?.into_rgb8();
        let (width, height) = (page.width() as usize, page.height() as usize);
        let mut bytes = bgra(&page);
        let place = bounds(0, 0, width, height);
        let rule = DRAWN[usize::from(name.contains("plain"))].1;
        let look = Effect { values: draft_values(rule, PAPER, DARK_INK, 1.0), bounds: place, clip: place };
        let mut before = 0.0;
        for n in (0..=PROFILED).chain([usize::MAX]) {
            let mut times = Vec::new();
            for _ in 0..6 {
                LEFT_TO_RUN.set(n);
                times.push(frame(&renderer, (width, height), &mut bytes, &look)?.1);
            }
            times.sort_by(f64::total_cmp);
            println!("profile {n}: {:.2} ms, this pass {:.2}", times[2], times[2] - before);
            before = times[2];
        }
    }
    Ok(())
}
const PROFILED: usize = 4;
