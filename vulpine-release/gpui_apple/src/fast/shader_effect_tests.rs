// Modified by Longbridge for gpui-fast.
//! The effect pass run headless on a texture of known pixels and read back. The draft look's ink is held to the CPU rule's
//! (vulpine HFX29): the card and the ink are pictures made by vulpine-gpui-looks' `draft::draw`, which this fork does not
//! depend on. The ASCII and CRT looks are held to the pictures they drew before the draft look came.

use super::{DraftWants, Effect, MAGIC, SLOTS};
use crate::fast::rounded_clip::default_mask;
use crate::metal_renderer::{
    MetalRenderer, NARROW_FORMAT, WIDE_FORMAT, new_command_encoder_for_texture,
};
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
    sync::{
        Mutex, PoisonError,
        mpsc::{Receiver, Sender, channel},
    },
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
        let mut desks = renderer.drafts.borrow_mut();
        desks.end_frame(&renderer.device, &renderer.command_queue, &commands);
        drop(desks);
        commands.commit();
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

/// The card under every rule and both ways of the colors, drawn a turn a frame and in one go.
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
    /// Libraries and sets of pipelines this thread made.
    static MADE: Cell<usize> = const { Cell::new(0) };
    /// The next library or set of pipelines this thread makes: says it is about to be, and waits to go on.
    static STOPS: Cell<Option<(Sender<()>, Receiver<()>)>> = const { Cell::new(None) };
    /// A strip's weight on this thread, in place of what the pace allows.
    static STRIP: Cell<Option<u32>> = const { Cell::new(None) };
}

pub(super) fn count_made() {
    MADE.set(MADE.get() + 1);
    if let Some((reached, go)) = STOPS.take() {
        reached.send(()).expect("the test waits");
        let _ = go.recv();
    }
}

/// One test at a time has what was made ready.
static SHELF: Mutex<()> = Mutex::new(());

/// HFX55 (FOX9-726417e9): once the shaders were made ready on another thread, a window's first frame with each effect
/// makes none, in both formats a window has, and draws what it did.
#[test]
fn the_first_frame_with_an_effect_made_ready_makes_no_pipeline() -> Result<()> {
    let _alone = SHELF.lock().unwrap_or_else(PoisonError::into_inner);
    let ready = std::thread::spawn(super::make_ready);
    ready.join().expect("made ready");
    let renderer = MetalRenderer::new_headless(Default::default())?;
    for format in [NARROW_FORMAT, WIDE_FORMAT] {
        for draft in [false, true] {
            assert!(super::pipeline(&renderer.device, format, draft).is_some());
            assert_eq!(MADE.get(), 0, "{format:?}, draft {draft}");
        }
    }
    hold_card()?;
    ascii_and_crt_draw_as_they_did_before_draft()?;
    assert_eq!(MADE.get(), 0);
    Ok(())
}

/// While another thread is in the middle of making the shaders ready, a window draws both effects and never waits for it.
#[test]
fn a_frame_does_not_wait_for_effects_being_made_ready() {
    let _alone = SHELF.lock().unwrap_or_else(PoisonError::into_inner);
    super::ahead::empty();
    let ((reached, stopped), (go, goes)) = (channel(), channel());
    let ready = std::thread::spawn(move || {
        STOPS.set(Some((reached, goes)));
        super::make_ready();
    });
    stopped.recv().expect("it began");
    let (done, drawn) = channel();
    std::thread::spawn(move || {
        let both = hold_card().and_then(|()| ascii_and_crt_draw_as_they_did_before_draft());
        let _ = done.send(both.map(|()| MADE.get()));
    });
    let made = drawn.recv_timeout(Duration::from_secs(30));
    let made = made.expect("the window waits for the other thread");
    assert!(made.expect("drawn") > 0, "it made its own");
    go.send(()).expect("it stands there still");
    ready.join().expect("made ready");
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
    // a turn a frame, then as many as the pace allows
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
/// The pen's line in the drawings that have one, in pixels, and the value that lifts it.
const PEN: usize = 2;
const UP: usize = 8;

/// Black ink on white, so that a drawn byte is 255 less its ink.
fn draft(size: (usize, usize), rule: Rule, pen: usize) -> Effect {
    let place = bounds(0, 0, size.0, size.1);
    let mut values = draft_values(rule, [1.0; 3], [0.0; 3], 1.0);
    values[SLOTS * 4 - 1] = pen as f32 / 8.0;
    Effect {
        values,
        bounds: place,
        clip: place,
    }
}

/// A picture, the wash of it (a dark page's), and its finished drawing, as BGRA bytes.
struct Picture {
    size: (usize, usize),
    page: Vec<u8>,
    wash: Vec<u8>,
    drawing: Vec<u8>,
}

impl Picture {
    fn of(image: &image::RgbImage) -> Result<Self> {
        let size = (image.width() as usize, image.height() as usize);
        let mut page = bgra(image);
        let renderer = MetalRenderer::new_headless(Default::default())?;
        let look = draft(size, DRAWN[0].1, 0);
        STRIP.set(None);
        let drawing = settled(&renderer, size, &mut page, &look)?;
        let wash = |p: &[u8]| {
            let (r, g, b) = (u32::from(p[2]), u32::from(p[1]), u32::from(p[0]));
            let light = ((54 * r + 183 * g + 19 * b) >> 8) as f32 / 255.0;
            let bare = ((1.0 - light) * (1.0 - light) * 255.0).round() as u8;
            [bare, bare, bare, 255]
        };
        Ok(Self {
            size,
            wash: page.chunks_exact(4).flat_map(wash).collect(),
            page,
            drawing,
        })
    }

    /// How many rows of this drawing `drawn` shows, if it is them, the pen's line and then all of `below`, each to the pixel
    /// (a wash to a level, for its rounding).
    fn over(&self, below: &[u8], drawn: &[u8]) -> Option<usize> {
        let near = |a: &[u8], b: &[u8]| a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 1);
        let row = self.size.0 * 4;
        let is = |rows: usize| {
            let under = (if rows > 0 { rows + PEN } else { 0 }).min(self.size.1);
            let mut pen = drawn[rows * row..under * row].chunks_exact(4);
            drawn[..rows * row] == self.drawing[..rows * row]
                && pen.all(|p| p == [0, 0, 0, 255])
                && near(&drawn[under * row..], &below[under * row..])
        };
        if drawn == self.drawing {
            return Some(self.size.1);
        }
        let whole = self.size.1.div_ceil(16);
        (0..=whole)
            .map(|at| (at * 16).min(self.size.1))
            .find(|rows| is(*rows))
    }
}

/// The page, the page with a button pressed (a part of it turned to its negative), and another page (it upside down).
fn pictures() -> Result<[Picture; 3]> {
    let page = image::load_from_memory(PAGE)?.into_rgb8();
    let mut pressed = page.clone();
    for y in 300..340 {
        for x in 100..260 {
            pressed.get_pixel_mut(x, y).0 = page.get_pixel(x, y).0.map(|v| 255 - v);
        }
    }
    let other = image::imageops::rotate180(&page);
    Ok([
        Picture::of(&page)?,
        Picture::of(&pressed)?,
        Picture::of(&other)?,
    ])
}

/// A page that beats: the pen goes over it from the top, and starts again when it is through. Every row on screen is the CPU
/// rule's of one picture, the one the pen started on above it and the one before that below it, with one border; the first
/// drawing goes over the wash of its own picture. Once the beats stop, the last picture is drawn and no frame is wanted.
#[test]
fn draft_goes_over_the_drawing_before_with_one_border() -> Result<()> {
    let pictures = pictures()?;
    let size = (800, 600);
    let look = draft(size, DRAWN[0].1, PEN);
    STRIP.set(Some(2_000_000));
    // a beat faster than a drawing, about as fast, slower, and one in every frame
    for beat in [23, 50, 170, 1] {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        // the picture above the pen, the one below it, and how far the pen was
        let (mut above, mut below, mut rows) = (0, None::<usize>, 0);
        let (mut sheets, mut borders) = (0, 0);
        for at in 0.. {
            let last = at >= 600;
            let now = if last { 2 } else { at / beat % 3 };
            let picture = &pictures[now];
            let (drawn, _) = frame(&renderer, size, &mut picture.page.clone(), &look)?;
            let shows = |above: usize, below: Option<usize>| {
                let under = below.map_or(&pictures[above].wash, |k| &pictures[k].drawing);
                pictures[above].over(under, &drawn)
            };
            let goes_on = |above: &usize| {
                let found = shows(*above, below).filter(|found| *found >= rows && rows > 0);
                found.map(|found| (*above, found))
            };
            // two pictures that are the same as far as the pen has come are told apart when it comes to where they differ
            let found = goes_on(&above).or_else(|| (0..3).find_map(|k| goes_on(&k)));
            if let Some(found) = found.filter(|(k, _)| rows < 600 || *k == above) {
                (above, rows) = found;
            } else {
                // a new drawing: over the one before it, which was done, or the first of all
                let differs = |k: usize| {
                    let rows = drawn
                        .chunks(800 * 4)
                        .zip(pictures[k].drawing.chunks(800 * 4));
                    let mut rows = rows.enumerate().filter(|(_, (a, b))| a != b);
                    (
                        rows.next().map(|(y, _)| y),
                        rows.next_back().map(|(y, _)| y),
                    )
                };
                assert!(
                    rows == 0 || rows == 600,
                    "beat {beat}, frame {at} of {now}: {rows} rows of {above} over {below:?}, then another; it is none of them \
                     from the rows {:?}",
                    [0, 1, 2].map(differs)
                );
                let before = (rows == 600).then_some(above).or(below);
                let found = (0..3).find_map(|k| shows(k, before).map(|rows| (k, rows)));
                let (k, found) = found.with_context(|| format!("beat {beat}, frame {at}: torn"))?;
                sheets += usize::from(rows == 600 && found < 600);
                (above, below, rows) = (k, before, found);
            }
            borders += usize::from(rows > 0 && rows < 600);
            if last && wants(&renderer) == DraftWants::Nothing {
                assert_eq!((above, rows), (2, 600), "beat {beat}: the last picture");
                break;
            }
            anyhow::ensure!(at < 3_000, "beat {beat}: no end");
        }
        println!("beat {beat}: {sheets} drawings over another, {borders} frames with a border");
        assert!(
            sheets >= 2 && borders > 50,
            "beat {beat}: {sheets}, {borders}"
        );
    }
    Ok(())
}

/// The page moves under the hand at any moment of a drawing: from that frame on it is the wash of its own picture and wants
/// nothing, and the next drawing begins over the wash, a rest after it.
#[test]
fn draft_is_the_wash_while_the_pen_is_up() -> Result<()> {
    let pictures = pictures()?;
    let size = (800, 600);
    STRIP.set(Some(2_000_000));
    for change in [0, 1, 3, 17, 19, 28, 45, 1_000] {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        for _ in 0..=change {
            let look = draft(size, DRAWN[0].1, PEN);
            frame(&renderer, size, &mut pictures[0].page.clone(), &look)?;
            if wants(&renderer) == DraftWants::Nothing {
                break;
            }
        }
        for turn in 0..6 {
            let picture = &pictures[turn % 3];
            let look = draft(size, DRAWN[0].1, UP);
            let (drawn, _) = frame(&renderer, size, &mut picture.page.clone(), &look)?;
            assert_eq!(
                picture.over(&picture.wash, &drawn),
                Some(0),
                "change {change}, {turn}"
            );
            assert_eq!(renderer.drafts.borrow().wants(), DraftWants::Nothing);
        }
        let let_go = Instant::now();
        let picture = &pictures[1];
        let mut most = 0;
        while most < 600 {
            let look = draft(size, DRAWN[0].1, PEN);
            let (drawn, _) = frame(&renderer, size, &mut picture.page.clone(), &look)?;
            let rows = picture.over(&picture.wash, &drawn).context("torn")?;
            assert!(rows >= most, "{rows} after {most}");
            assert!(rows == 0 || let_go.elapsed() >= super::draft::REST / 2);
            most = rows;
            anyhow::ensure!(let_go.elapsed().as_secs() < 20, "no end");
        }
    }
    Ok(())
}

/// A weighing that the GPU failed at says nothing of what the drawing costs, so there is no drawing: the wash stays and no
/// frame is asked for, until the pen is lifted and let go again.
#[test]
fn draft_whose_weighing_failed_keeps_the_wash() -> Result<()> {
    let picture = &pictures()?[0];
    let size = picture.size;
    STRIP.set(Some(2_000_000));
    for row in [0, size.1.div_ceil(16) - 1] {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        let look = draft(size, DRAWN[0].1, PEN);
        let began = Instant::now();
        while !renderer.drafts.borrow().unweigh(row) {
            frame(&renderer, size, &mut picture.page.clone(), &look)?;
            anyhow::ensure!(began.elapsed().as_secs() < 20, "never weighed");
        }
        // (a strip may have gone out just before)
        frame(&renderer, size, &mut picture.page.clone(), &look)?;
        for turn in 0..60 {
            let (drawn, _) = frame(&renderer, size, &mut picture.page.clone(), &look)?;
            assert_eq!(
                picture.over(&picture.wash, &drawn),
                Some(0),
                "row {row}, {turn}"
            );
        }
        assert_eq!(renderer.drafts.borrow().wants(), DraftWants::Nothing);
        // and the next one is drawn
        let lifted = draft(size, DRAWN[0].1, UP);
        frame(&renderer, size, &mut picture.page.clone(), &lifted)?;
        let let_go = Instant::now();
        let mut rows = 0;
        while rows < size.1 {
            let (drawn, _) = frame(&renderer, size, &mut picture.page.clone(), &look)?;
            rows = picture.over(&picture.wash, &drawn).context("torn")?;
            anyhow::ensure!(let_go.elapsed().as_secs() < 20, "no end");
        }
    }
    Ok(())
}

/// A resize in the middle of a drawing: the new size starts with its wash, and none of the old drawing shows.
#[test]
fn draft_never_shows_a_drawing_of_the_old_size() -> Result<()> {
    let page = image::load_from_memory(PAGE)?.into_rgb8();
    let small = image::imageops::crop_imm(&page, 40, 30, 640, 480).to_image();
    let (old, new) = (Picture::of(&page)?, Picture::of(&small)?);
    STRIP.set(Some(2_000_000));
    for change in [0, 3, 20, 40, 1_000] {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        for (picture, most) in [(&old, change), (&new, 2_000)] {
            let look = draft(picture.size, DRAWN[0].1, PEN);
            for at in 0..=most {
                let mut page = picture.page.clone();
                let (drawn, _) = frame(&renderer, picture.size, &mut page, &look)?;
                let rows = picture.over(&picture.wash, &drawn);
                let rows = rows.with_context(|| format!("change {change}, frame {at}: torn"))?;
                assert!(at > 0 || rows == 0, "change {change}");
                if renderer.drafts.borrow().wants() == DraftWants::Nothing {
                    assert_eq!(rows, picture.size.1);
                    break;
                }
                wants(&renderer);
                anyhow::ensure!(at < 2_000, "change {change}: no end");
            }
        }
    }
    Ok(())
}

/// Without a line (less motion) a drawing comes whole, over the wash or over the drawing before, and never in part.
#[test]
fn draft_without_a_line_comes_whole() -> Result<()> {
    let pictures = pictures()?;
    let size = (800, 600);
    let look = draft(size, DRAWN[0].1, 0);
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let mut before = &pictures[0].wash;
    for picture in &pictures {
        let mut whole = false;
        for at in 0..2_000 {
            let (drawn, _) = frame(&renderer, size, &mut picture.page.clone(), &look)?;
            let rows = picture.over(before, &drawn);
            assert!(matches!(rows, Some(0 | 600)), "frame {at}: {rows:?}");
            assert!(!whole || rows == Some(600), "frame {at}: it went");
            whole = rows == Some(600);
            if wants(&renderer) == DraftWants::Nothing {
                break;
            }
        }
        assert!(whole, "the drawing did not come");
        before = &picture.drawing;
    }
    Ok(())
}

/// A pen that comes from an empty part of a page to a full one, where a unit of weight takes five times the GPU (as on the
/// magic page: 0.4 and 2 ms a million): no strip takes over 5 ms and no drawing over 200 strips, in the first drawing as in
/// those after it, whatever part of the page is empty.
#[test]
fn draft_strips_stay_small_from_an_empty_part_to_a_full_one() {
    // what the lit page weighs
    let whole = 305_000_000u32;
    for empty in [0.05, 0.3, 0.6, 0.9] {
        let mut pace = super::draft::Pace::default();
        for sheet in 0..4 {
            let (mut done, mut strips, mut at) = (0u32, 0, 1.0);
            while done < whole {
                let weight = pace.strip(whole).min(whole - done);
                let full = f64::from(done) >= f64::from(whole) * empty;
                let ms = weight as f32 * if full { 2e-6 } else { 0.4e-6 };
                assert!(
                    ms <= 5.0,
                    "{empty} empty, drawing {sheet}: a strip of {ms} ms"
                );
                pace.took(at..at + f64::from(ms) / 1000.0);
                at += 1.0 / 60.0;
                (done, strips) = (done + weight, strips + 1);
            }
            assert!(
                strips <= 200,
                "{empty} empty, drawing {sheet}: {strips} strips"
            );
        }
    }
}

/// An app's frame that takes the GPU long makes no strip smaller, though the strip's time runs from within it; a strip that
/// takes long by itself does.
#[test]
fn draft_strips_do_not_pay_for_the_apps_own_frame() {
    let whole = 305_000_000u32;
    let mut pace = super::draft::Pace::default();
    let even = pace.strip(whole);
    for at in 0..50 {
        let at = f64::from(at) / 60.0;
        pace.framed(at + 0.009);
        pace.took(at + 0.001..at + 0.011);
        assert_eq!(pace.strip(whole), even);
    }
    pace.took(2.0..2.010);
    assert!(pace.strip(whole) < even);
}

/// The carriage on the pen's line: only in a small box about the line is a frame another than one with a line alone, the line
/// itself goes on through it, it goes from one side to the other, and the finished drawing has none.
#[test]
fn draft_has_a_carriage_on_the_line_and_nowhere_else() -> Result<()> {
    let picture = &pictures()?[0];
    let (width, height) = picture.size;
    STRIP.set(Some(2_000_000));
    let renderer = MetalRenderer::new_headless(Default::default())?;
    let mut look = draft(picture.size, DRAWN[0].1, PEN);
    look.values[SLOTS * 4 - 1] = (PEN as f32 + 0.5) / 8.0;
    let (mut least, mut most, mut rode) = (width, 0, 0);
    for at in 0..3_000 {
        let mut page = picture.page.clone();
        let (drawn, _) = frame(&renderer, picture.size, &mut page, &look)?;
        let shown = |y: usize| &drawn[y * width * 4..][..width * 4];
        let ink = |y: usize| shown(y).chunks_exact(4).all(|p| p[0] == 0);
        if let Some(line) = (16..height)
            .step_by(16)
            .find(|y| ink(*y) && ink(y + PEN - 1))
        {
            let (mut left, mut right) = (width, 0);
            for y in 0..height {
                let under = if y < line {
                    &picture.drawing
                } else {
                    &picture.wash
                };
                let under = &under[y * width * 4..][..width * 4];
                let off = shown(y).iter().zip(under).map(|(a, b)| a.abs_diff(*b) > 1);
                for x in off.enumerate().filter(|(_, off)| *off).map(|(x, _)| x / 4) {
                    let on_the_line = (line..line + PEN).contains(&y);
                    let near = y + 9 >= line && y < line + PEN + 9;
                    assert!(on_the_line || near, "frame {at}: {x}, {y}, line {line}");
                    if !on_the_line {
                        (left, right) = (left.min(x), right.max(x));
                    }
                }
            }
            assert!(
                left < right && right - left < 32,
                "frame {at}: {left} to {right}"
            );
            (least, most, rode) = (least.min(left), most.max(right), rode + 1);
        }
        if wants(&renderer) == DraftWants::Nothing {
            assert!(drawn == picture.drawing, "the finished drawing has none");
            assert!(
                rode > 5 && most - least > width / 2,
                "{rode}: {least} to {most}"
            );
            return Ok(());
        }
    }
    anyhow::bail!("no end")
}

/// Runs a frame and waits for the rest of a 120th of a second.
fn paced<T>(run: impl FnOnce() -> T) -> T {
    let began = Instant::now();
    let done = run();
    std::thread::sleep(Duration::from_micros(8_333).saturating_sub(began.elapsed()));
    done
}

/// GPU ms a frame of the draft look on whole pictures at 120 frames a second: with the pen up on a page that changes with
/// every frame, turn about with the CRT look; then while a page that rests is drawn; then while the pen goes over a page that
/// beats every 0.9 s, for 6 s. A frame's ms count its strip and the frame itself. `VULPINE_DRAFT_COST` names PNGs, a light
/// page's with "plain" in its name. No frame may cost more than 8 ms, a drawing takes 2.5 s at most, and once the page is
/// drawn as it is nothing is wanted.
#[test]
#[ignore = "timed on Metal: run by name with VULPINE_DRAFT_COST=a.png:b.png"]
fn draft_costs_pen_up_and_pen_down() -> Result<()> {
    let names = std::env::var("VULPINE_DRAFT_COST").context("VULPINE_DRAFT_COST names pictures")?;
    let started = Instant::now();
    let mut over = Vec::new();
    for name in names.split(':') {
        let renderer = MetalRenderer::new_headless(Default::default())?;
        let page = image::open(name)?.into_rgb8();
        let size = (page.width() as usize, page.height() as usize);
        let mut bytes = bgra(&page);
        let place = bounds(0, 0, size.0, size.1);
        let crt = Effect {
            values: CRT,
            bounds: place,
            clip: place,
        };
        let rule = DRAWN[usize::from(name.contains("plain"))].1;
        let (up, down) = (draft(size, rule, UP), draft(size, rule, PEN));
        // as the look draws it: with the carriage, but for every other frame of a page at rest
        let mut rides = draft(size, rule, PEN);
        rides.values[SLOTS * 4 - 1] = (PEN as f32 + 0.5) / 8.0;
        let short = name.rsplit('/').next().unwrap_or(name);
        MAP_BYTES.set(0);
        let mut show = |what: &str, held: bool, mut all: Vec<(f64, f64, u32)>| {
            let mut load = [0f64; 3];
            // SAFETY: `load` has room for the three averages asked for.
            unsafe { libc::getloadavg(load.as_mut_ptr(), 3) };
            let slow: Vec<_> = all
                .iter()
                .enumerate()
                .filter(|(_, (ms, _, _))| *ms > 6.0)
                .map(|(at, (ms, own, weight))| {
                    let near = all[at.saturating_sub(4)..(at + 5).min(all.len())].iter();
                    let near: Vec<_> = near
                        .map(|(ms, own, weight)| format!("{:.1}/{}", ms - own, weight / 1000))
                        .collect();
                    format!(
                        "{at}: {ms:.2} (own {own:.2}, strip of {}k, about it {near:?})",
                        weight / 1000
                    )
                })
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            let at = |q: f64| all[((all.len() - 1) as f64 * q).round() as usize].0;
            println!(
                "effect cost {} x {} {what}: n={} gpu {:.2} / {:.2} / {:.2} ms (median / p95 / most), load {:.1}, {short}; over 6 ms: {slow:?}",
                size.0,
                size.1,
                all.len(),
                at(0.5),
                at(0.95),
                at(1.0),
                load[0]
            );
            if held && at(1.0) > 8.0 {
                over.push(format!("{short} {what}: {:.2}", at(1.0)));
            }
        };
        let cost = |bytes: &mut [u8], effect: &Effect| -> Result<(f64, f64, u32)> {
            STRIPS.lock().unwrap().clear();
            let own = paced(|| run(&renderer, size, bytes, effect, None))?;
            let mut ms = (own.end - own.start) * 1000.0;
            let own_ms = ms;
            let mut weight = 0;
            for (ran, one) in std::mem::take(&mut *STRIPS.lock().unwrap()) {
                // Metal runs buffers beside each other: what they share is counted once.
                let shared = (ran.end.min(own.end) - ran.start.max(own.start)).max(0.0);
                ms += (ran.end - ran.start - shared) * 1000.0;
                weight += one;
            }
            anyhow::ensure!(ms <= 50.0, "a frame of {ms:.1} ms: stopped");
            anyhow::ensure!(started.elapsed().as_secs() < 80, "stopped after 80 s");
            Ok((ms, own_ms, weight))
        };
        let mut moving = [Vec::new(), Vec::new()];
        for turn in 0..1200 {
            let which = usize::from(matches!(turn % 4, 1 | 2));
            // the page moves on: eight pixels a frame to the left
            bytes.rotate_left(4 * 8);
            moving[which].push(cost(&mut bytes, [&crt, &up][which])?);
        }
        let [beside, moving] = moving;
        show("CRT, moving", false, beside);
        show("draft, pen up, moving", true, moving);
        for (what, beats) in [("at rest", 0), ("beating", 6)] {
            let began = Instant::now();
            // the hand lets go
            let mut drawing = vec![cost(&mut bytes, &rides)?];
            let mut beat = 0;
            loop {
                if beat < beats && began.elapsed() >= Duration::from_millis(900) * beat {
                    bytes.rotate_left(4 * 8);
                    beat += 1;
                } else {
                    match renderer.drafts.borrow().wants() {
                        DraftWants::Nothing if beat == beats => break,
                        DraftWants::Answer | DraftWants::Nothing => {
                            std::thread::sleep(Duration::from_millis(4));
                            continue;
                        }
                        DraftWants::Frame => {}
                    }
                }
                let bare = beats == 0 && drawing.len() % 2 == 0;
                drawing.push(cost(&mut bytes, if bare { &down } else { &rides })?);
            }
            let sheets = renderer.drafts.take().begun();
            println!(
                "{short}: {what}, {sheets} drawings so far, {} ms",
                began.elapsed().as_millis()
            );
            if beats == 0 {
                // the frame's own ms, with the carriage and without it, turn about
                let own = |odd: usize| {
                    let mut own: Vec<_> =
                        drawing.iter().skip(odd).step_by(2).map(|d| d.1).collect();
                    own.sort_by(f64::total_cmp);
                    own[own.len() / 2]
                };
                println!(
                    "{short}: the frame itself {:.3} ms with the carriage, {:.3} without (medians)",
                    own(1),
                    own(0)
                );
            }
            show(&format!("draft, pen down, {what}"), true, drawing);
        }
        println!("{short}: {} MB of maps made in all", MAP_BYTES.get() >> 20);
    }
    assert!(over.is_empty(), "over 8 ms: {over:?}");
    Ok(())
}
