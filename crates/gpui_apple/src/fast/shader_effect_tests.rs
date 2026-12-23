//! The effect pass run headless on a texture of known pixels and read back. The draft look's ink is held to the CPU rule's
//! (vulpine HFX29): the card and the ink are pictures made by vulpine-gpui-looks' `draft::draw`, which this fork does not
//! depend on. The ASCII and CRT looks are held to the pictures they drew before the draft look came.

use super::{DraftWants, Effect, MAGIC, SLOTS};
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
use std::{
    cell::Cell,
    ops::Range,
    ptr::NonNull,
    sync::Mutex,
    time::{Duration, Instant},
};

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
    let drawn = settled(renderer, (WIDTH, HEIGHT), &mut bytes, effect)?;
    Ok(drawn
        .chunks_exact(4)
        .map(|p| [p[2], p[1], p[0], p[3]])
        .collect())
}

/// One frame of `effect` on a target of these BGRA bytes, alone on the GPU: what it drew, and when it ran on the GPU, in seconds.
fn frame(
    renderer: &MetalRenderer,
    (width, height): (usize, usize),
    bytes: &mut [u8],
    effect: &Effect,
) -> Result<(Vec<u8>, Range<f64>)> {
    let mut drawn = vec![0; bytes.len()];
    let ran = run(renderer, (width, height), bytes, effect, Some(&mut drawn))?;
    Ok((drawn, ran))
}

/// The same, read back only into `drawn`.
fn run(
    renderer: &MetalRenderer,
    (width, height): (usize, usize),
    bytes: &mut [u8],
    effect: &Effect,
    drawn: Option<&mut Vec<u8>>,
) -> Result<Range<f64>> {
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
        renderer.drafts.borrow_mut().end_frame();
        commands.waitUntilCompleted();
        // SAFETY: plain CFTimeInterval reads of a command buffer that has completed.
        let (start, end): (f64, f64) = unsafe {
            (
                msg_send![&*commands, GPUStartTime],
                msg_send![&*commands, GPUEndTime],
            )
        };
        if let Some(drawn) = drawn {
            // SAFETY: `drawn` is as long as the region at this row length, and the GPU is done with the texture.
            unsafe {
                target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    NonNull::from(drawn.as_mut_slice()).cast(),
                    width * 4,
                    whole(width, height),
                    0,
                );
            }
        }
        Ok(start..end)
    })
}

/// Frames until the look wants no more: the last. (The other looks want none after their first.)
fn settled(
    renderer: &MetalRenderer,
    size: (usize, usize),
    bytes: &mut [u8],
    effect: &Effect,
) -> Result<Vec<u8>> {
    for _ in 0..4_000 {
        let (drawn, _) = frame(renderer, size, bytes, effect)?;
        if wants(renderer) == DraftWants::Nothing {
            return Ok(drawn);
        }
    }
    anyhow::bail!("the look still wants frames after 4,000")
}

/// What the look wants once the GPU's answer is in.
fn wants(renderer: &MetalRenderer) -> DraftWants {
    loop {
        match renderer.drafts.borrow().wants() {
            DraftWants::Answer => std::thread::sleep(Duration::from_millis(1)),
            wants => return wants,
        }
    }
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

/// The card under every rule and both ways of the colors, drawn a row of tiles a frame and in one go.
#[test]
fn draft_draws_the_cpu_rules_ink() -> Result<()> {
    for strip in [1, u32::MAX] {
        STRIP.set(Some(strip));
        hold_card()?;
    }
    Ok(())
}

/// Every pixel's ink is the CPU rule's; only the last mix of ink into paper may round one level apart.
fn hold_card() -> Result<()> {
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
    /// A strip's weight on this thread, in place of what the pace allows.
    static STRIP: Cell<Option<u32>> = const { Cell::new(None) };
}

pub(super) fn draft_is_broken() -> bool {
    BROKEN.get()
}

pub(super) fn strip_weight(most: u32) -> u32 {
    STRIP.get().unwrap_or(most)
}

/// When the GPU ran the redraws' own command buffers, and their weight (the cost test runs alone).
static STRIPS: Mutex<Vec<(Range<f64>, u32)>> = Mutex::new(Vec::new());

pub(super) fn note_run(ran: Range<f64>, weight: u32) {
    STRIPS.lock().unwrap().push((ran, weight));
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
    let mut drawn = Vec::new();
    // a row of tiles a frame, then as many as the pace allows
    for strip in [Some(1), None] {
        STRIP.set(strip);
        renderer.drafts.take();
        let last = settled(&renderer, (width, height), &mut bgra(page), &effect)?;
        assert!(drawn.is_empty() || drawn == last, "{name}: the strips show");
        drawn = last;
    }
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

const PAGE: &[u8] = include_bytes!("shader_effect_draft_page.png");

fn draft(size: (usize, usize)) -> Effect {
    let place = bounds(0, 0, size.0, size.1);
    Effect {
        values: draft_values(DRAWN[0].1, [1.0; 3], [0.0; 3], 1.0),
        bounds: place,
        clip: place,
    }
}

/// The page, the page with a button pressed (a part of it turned to its negative), and another page (it upside down).
fn pictures() -> Result<[(image::RgbImage, Vec<u8>); 3]> {
    let page = image::load_from_memory(PAGE)?.into_rgb8();
    let mut pressed = page.clone();
    for y in 300..340 {
        for x in 100..260 {
            pressed.get_pixel_mut(x, y).0 = page.get_pixel(x, y).0.map(|v| 255 - v);
        }
    }
    let other = image::imageops::rotate180(&page);
    [page, pressed, other]
        .into_iter()
        .map(|picture| {
            let size = (picture.width() as usize, picture.height() as usize);
            let renderer = MetalRenderer::new_headless(Default::default())?;
            let sheet = settled(&renderer, size, &mut bgra(&picture), &draft(size))?;
            Ok((picture, sheet))
        })
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("three pictures"))
}

/// A press and a tab change at any moment of a redraw: every frame is one whole sheet, never a half and never one gone by,
/// and the last is the last picture's.
#[test]
fn draft_never_shows_a_sheet_half_drawn() -> Result<()> {
    let pictures = pictures()?;
    let size = (800, 600);
    STRIP.set(Some(100_000));
    for change in 0..24 {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        settled(&renderer, size, &mut bgra(&pictures[0].0), &draft(size))?;
        let mut newest = 0;
        let mut frames = 0;
        loop {
            // the press, then the other page while the press is being drawn
            let now = usize::from(frames > 0) + usize::from(frames > change);
            let (drawn, _) = frame(&renderer, size, &mut bgra(&pictures[now].0), &draft(size))?;
            let shown = pictures.iter().position(|(_, sheet)| *sheet == drawn);
            let shown = shown.with_context(|| format!("change {change}, frame {frames}: torn"))?;
            assert!(
                newest <= shown && shown <= now,
                "change {change}, frame {frames}: {shown}"
            );
            newest = shown;
            frames += 1;
            if frames > change + 1 && wants(&renderer) == DraftWants::Nothing {
                break;
            }
            anyhow::ensure!(frames < 1000, "change {change}: no end");
        }
        assert_eq!(newest, 2, "change {change}");
    }
    Ok(())
}

/// A resize in the middle of a redraw: until the new size has a sheet its frames are the page itself.
#[test]
fn draft_never_shows_a_sheet_of_the_old_size() -> Result<()> {
    let page = image::load_from_memory(PAGE)?.into_rgb8();
    let small = image::imageops::crop_imm(&page, 40, 30, 640, 480).to_image();
    let (old, new) = ((800, 600), (640, 480));
    let sheet = {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        settled(&renderer, new, &mut bgra(&small), &draft(new))?
    };
    STRIP.set(Some(100_000));
    for change in 0..12 {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        for _ in 0..change {
            frame(&renderer, old, &mut bgra(&page), &draft(old))?;
        }
        let mut finished = false;
        for at in 0.. {
            let (drawn, _) = frame(&renderer, new, &mut bgra(&small), &draft(new))?;
            finished |= drawn == sheet;
            let plain = drawn == bgra(&small);
            assert!(
                if finished { drawn == sheet } else { plain },
                "change {change}, frame {at}"
            );
            if wants(&renderer) == DraftWants::Nothing {
                break;
            }
            anyhow::ensure!(at < 1000, "change {change}: no end");
        }
        assert!(finished, "change {change}");
    }
    Ok(())
}

/// A page at rest: its sheet is there within a quarter second, at 120 frames a second and with a change in the middle of a
/// redraw, and then nothing is wanted, however long one waits. `VULPINE_DRAFT_COST` names whole pages for it.
#[test]
#[ignore = "timed on Metal: run by name with VULPINE_DRAFT_COST=a.png:b.png"]
fn draft_comes_to_rest() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_COST").context("VULPINE_DRAFT_COST names pictures")?;
    for name in names.split(':') {
        let page = image::open(name)?.into_rgb8();
        let size = (page.width() as usize, page.height() as usize);
        let renderer = MetalRenderer::new_headless(Default::default())?;
        let (mut before, mut after) = (bgra(&page), bgra(&page));
        for at in (0..before.len()).step_by(4 * 97) {
            after[at] ^= 0xff;
        }
        let mut look = draft(size);
        look.values = draft_values(
            DRAWN[usize::from(name.contains("plain"))].1,
            [1.0; 3],
            [0.0; 3],
            1.0,
        );
        settled(&renderer, size, &mut after, &look)?;
        settled(&renderer, size, &mut before, &look)?;
        let mut longest = Duration::ZERO;
        for change in 0..6 {
            // a redraw is on its way when the last change comes
            let mut stir = after.clone();
            stir.rotate_left(4 * 40);
            for _ in 0..3 + 2 * change {
                paced(|| run(&renderer, size, &mut stir, &look, None))?;
            }
            let rested = Instant::now();
            let mut frames = 0;
            loop {
                match renderer.drafts.borrow().wants() {
                    DraftWants::Nothing if frames > 0 => break,
                    DraftWants::Answer => {
                        std::thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    _ => {}
                }
                paced(|| run(&renderer, size, &mut before, &look, None))?;
                frames += 1;
                anyhow::ensure!(rested.elapsed().as_secs() < 3, "no rest");
            }
            let took = rested.elapsed();
            println!(
                "rest {name}: change {change}, {frames} frames, {} ms",
                took.as_millis()
            );
            longest = longest.max(took);
            std::thread::sleep(Duration::from_millis(200));
            assert_eq!(renderer.drafts.borrow().wants(), DraftWants::Nothing);
        }
        assert!(longest <= Duration::from_millis(250), "{longest:?}");
    }
    Ok(())
}

/// Runs a frame and waits for the rest of a 120th of a second.
fn paced<T>(run: impl FnOnce() -> T) -> T {
    let began = Instant::now();
    let done = run();
    std::thread::sleep(Duration::from_micros(8_333).saturating_sub(began.elapsed()));
    done
}

/// GPU ms a frame of the draft and the CRT look on whole pictures of a page that changes with every frame, turn about at 120
/// frames a second, each frame ended before the next is sent. The draft's counts its strip and the frame itself.
/// `VULPINE_DRAFT_COST` names PNGs, a light page's with "plain" in its name, and `VULPINE_DRAFT_FRAMES` how many frames of
/// each (60). It stops on a frame over 50 ms or after 15 s, and holds the look to its budget: 4 ms at p95 and 8 at most.
#[test]
#[ignore = "timed on Metal: run by name with VULPINE_DRAFT_COST=a.png:b.png"]
fn draft_costs_beside_crt() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_COST").context("VULPINE_DRAFT_COST names pictures")?;
    let frames = std::env::var("VULPINE_DRAFT_FRAMES").map_or(Ok(60), |n| n.parse::<usize>())?;
    let started = Instant::now();
    let mut over = Vec::new();
    for name in names.split(':') {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        let page = image::open(name)?.into_rgb8();
        let size = (page.width() as usize, page.height() as usize);
        let mut bytes = bgra(&page);
        let place = bounds(0, 0, size.0, size.1);
        let rule = DRAWN[usize::from(name.contains("plain"))].1;
        let looks = [CRT, draft_values(rule, PAPER, DARK_INK, 1.0)].map(|values| Effect {
            values,
            bounds: place,
            clip: place,
        });
        let mut times = [Vec::new(), Vec::new()];
        let mut log = Vec::new();
        MAP_BYTES.set(0);
        for turn in 0..2 * frames {
            let which = usize::from(matches!(turn % 4, 1 | 2));
            // the page moves on: eight pixels a frame to the left
            bytes.rotate_left(4 * 8);
            STRIPS.lock().unwrap().clear();
            let own = paced(|| run(&renderer, size, &mut bytes, &looks[which], None))?;
            let strips = std::mem::take(&mut *STRIPS.lock().unwrap());
            let mut ms = (own.end - own.start) * 1000.0;
            for (ran, weight) in strips {
                // Metal runs buffers beside each other: what they share is counted once.
                let shared = (ran.end.min(own.end) - ran.start.max(own.start)).max(0.0);
                ms += (ran.end - ran.start - shared) * 1000.0;
                log.push(((ran.end - ran.start) * 1000.0, weight));
            }
            times[which].push(ms);
            anyhow::ensure!(ms <= 50.0, "a frame of {ms:.1} ms: stopped");
            anyhow::ensure!(started.elapsed().as_secs() < 15, "stopped after 15 s");
        }
        let mut load = [0f64; 3];
        // SAFETY: `load` has room for the three averages asked for.
        unsafe { libc::getloadavg(load.as_mut_ptr(), 3) };
        let first = &times[1][..12.min(times[1].len())];
        println!(
            "the draft's first frames, ms: {first:.2?}; {} bytes of maps in all",
            MAP_BYTES.get()
        );
        println!("strips, ms and weight: {log:.2?}");
        for (look, times) in ["CRT", "draft"].iter().zip(&mut times) {
            times.sort_by(f64::total_cmp);
            let at = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
            println!(
                "effect cost {} x {} {look}: n={} gpu {:.2} / {:.2} / {:.2} ms (median / p95 / most), load {:.1}, {name}",
                size.0,
                size.1,
                times.len(),
                at(0.5),
                at(0.95),
                at(1.0),
                load[0]
            );
            if *look == "draft" && (at(0.95) > 4.0 || at(1.0) > 8.0) {
                over.push(format!("{name}: {:.2} / {:.2}", at(0.95), at(1.0)));
            }
        }
    }
    assert!(over.is_empty(), "p95 / most over 4 / 8 ms: {over:?}");
    Ok(())
}

/// PROBE, not to be committed: each row's best time over seven redraws.
#[test]
#[ignore = "probe"]
fn draft_probe_rows() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_COST").context("VULPINE_DRAFT_COST names pictures")?;
    for name in names.split(':') {
        STRIP.set(Some(1));
        let renderer = MetalRenderer::new_headless(Default::default())?;
        let page = image::open(name)?.into_rgb8();
        let size = (page.width() as usize, page.height() as usize);
        let mut bytes = bgra(&page);
        let place = bounds(0, 0, size.0, size.1);
        let rule = DRAWN[usize::from(name.contains("plain"))].1;
        let effect = Effect {
            values: draft_values(rule, PAPER, DARK_INK, 1.0),
            bounds: place,
            clip: place,
        };
        let mut best: Vec<(f32, f32, u32)> = Vec::new();
        for _ in 0..7 {
            bytes[0] ^= 0xff;
            STRIPS.lock().unwrap().clear();
            settled(&renderer, size, &mut bytes, &effect)?;
            let rows = std::mem::take(&mut *STRIPS.lock().unwrap());
            let rows: Vec<_> = rows
                .into_iter()
                .skip(2)
                .map(|(r, w)| ((r.end - r.start) as f32 * 1000.0, w))
                .collect();
            // the first redraw tells what the picture weighs: from then on a strip is a step
            if STRIP.get() == Some(1) {
                STRIP.set(Some(rows[..size.1.div_ceil(16)].iter().map(|r| r.1).sum()));
                continue;
            }
            if best.is_empty() {
                best = rows.iter().map(|r| (r.0, r.0, r.1)).collect();
            }
            for (b, r) in best.iter_mut().zip(&rows) {
                b.0 = b.0.min(r.0);
                b.1 = b.1.max(r.0);
            }
        }
        println!("rows best, worst, weight: {best:.2?}");
        println!("sum of best {:.2}", best.iter().map(|b| b.0).sum::<f32>());
    }
    Ok(())
}
