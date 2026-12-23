// vulpine (HFX29), not upstream: the draft look, drawn over several frames.
//! The draft look costs some 20 ms of GPU a picture, so it is drawn as on twos: at most [`REDRAWS`] times a second, a few
//! rows of tiles a frame, on a picture that is kept. The page shows the last finished sheet all the while and never a half
//! of one; until the first is finished it shows as it is.
//!
//! A frame of a group with the look does one of these, and shows the finished sheet's ink:
//!
//! * no redraw runs: it takes the picture's luma and has the GPU compare it with the luma the shown ink was drawn from. The
//!   answer comes after the frame. If the picture is another, that luma is what the next redraw draws;
//! * a redraw runs: a strip of it, in a command buffer of its own, whose GPU time sizes the next one ([`Pace`]).
//!
//! Nothing here can ask for a frame, so the app does: [`draft_wants`] says whether a frame is wanted, whether that is not
//! known yet (ask again in a moment, drawing nothing), or neither. A page at rest comes to neither.
//!
//! The shaders are a library of their own, so if they do not build only this look is lost, and only a frame that asks for
//! it pays for building them. A sheet at rest keeps its ink and its luma, a byte a pixel each.

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use block2::RcBlock;
use objc2::{msg_send, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLDevice,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLResourceOptions, MTLScissorRect,
    MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use super::{Pipeline, Uniforms};

pub(super) const SOURCE: &str = concat!(
    include_str!("shader_effect.metal"),
    include_str!("shader_effect_draft.metal")
);

/// Drawings a second, at most.
const REDRAWS: u32 = 12;
/// The GPU time a strip aims at, in ms.
const STRIP_MS: f32 = 2.4;
/// Frames a sheet is kept that no group shows.
const UNSEEN: u32 = 8;
/// A tile's side, in pixels: the shader's.
const TILE: usize = 16;
/// A small tile's.
const SMALL: usize = 4;

pub(super) type Map = Retained<ProtocolObject<dyn MTLTexture>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Each pass's fragment function and what it draws into.
const PASSES: [(&str, &[MTLPixelFormat]); 10] = [
    ("draft_luma", &[MTLPixelFormat::R8Unorm]),
    (
        "draft_tiles",
        &[MTLPixelFormat::RG8Unorm, MTLPixelFormat::RGBA8Unorm],
    ),
    ("draft_rings", &[MTLPixelFormat::RGBA8Unorm; 3]),
    ("draft_small", &[MTLPixelFormat::RG8Unorm]),
    ("draft_weigh", &[MTLPixelFormat::R8Unorm]),
    ("draft_mark", &[MTLPixelFormat::R16Uint]),
    ("draft_ask", &[MTLPixelFormat::R16Uint]),
    ("draft_shape", &[MTLPixelFormat::R16Uint]),
    ("draft_settle", &[MTLPixelFormat::R16Uint]),
    ("draft_ink", &[MTLPixelFormat::R8Unorm]),
];
const LUMA: usize = 0;
const TILES: usize = 1;
const RINGS: usize = 2;
const SMALLS: usize = 3;
const WEIGH: usize = 4;
const MARK: usize = 5;
const ASK: usize = 6;
const SHAPE: usize = 7;
const SETTLE: usize = 8;
const INK: usize = 9;

/// The costly passes in their order, each over the whole picture before the next: the pass, the first place it asks, and
/// what a unit of a row's weight counts in it, as measured on two whole pages (2, 2, 11, 3 and 6 ms of GPU).
const STEPS: [(usize, u32, u32); 8] = [
    (MARK, 0, 2),
    (ASK, 0, 1),
    (ASK, 4, 1),
    (ASK, 8, 1),
    (ASK, 12, 1),
    (SHAPE, 0, 5),
    (SETTLE, 0, 2),
    (INK, 0, 3),
];

/// What the draft look wants of the app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftWants {
    /// The sheet shown is the picture's: no frame.
    Nothing,
    /// Not known yet: ask again in a few milliseconds, without drawing.
    Answer,
    /// A frame, to draw more of a sheet or to look at the picture again.
    Frame,
}

/// What is known of one sheet, by the frames and by the GPU's answers to them.
#[derive(Debug)]
struct Told {
    /// A redraw runs.
    running: bool,
    /// The GPU has not said yet whether the picture is another.
    waiting: bool,
    /// It is, and no redraw has taken it up.
    changed: bool,
    /// A picture was drawn that nothing was compared with.
    unseen: bool,
    /// The next redraw begins no earlier.
    after: Instant,
}

impl Told {
    fn wants(&self, now: Instant) -> DraftWants {
        if self.running {
            DraftWants::Frame
        } else if self.waiting || (self.changed && now < self.after) {
            DraftWants::Answer
        } else if self.changed || self.unseen {
            DraftWants::Frame
        } else {
            DraftWants::Nothing
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every sheet of every window.
static TOLD: Mutex<Vec<Weak<Mutex<Told>>>> = Mutex::new(Vec::new());

/// What the draft look wants of the app now, for all its groups in every window. Ask after a frame with the look in it.
pub fn draft_wants() -> DraftWants {
    let now = Instant::now();
    let mut wants = DraftWants::Nothing;
    lock(&TOLD).retain(|told| {
        let Some(told) = told.upgrade() else {
            return false;
        };
        match lock(&told).wants(now) {
            DraftWants::Frame => wants = DraftWants::Frame,
            DraftWants::Answer if wants == DraftWants::Nothing => wants = DraftWants::Answer,
            _ => {}
        }
        true
    });
    wants
}

/// The most a strip may weigh (`draft_weigh`'s weight): less at once after one that took too long, more by and by after
/// short ones. The clock of a GPU changes under it, so it is steered by the last strips and is no constant.
#[derive(Debug, Default)]
struct Pace(Option<f32>);

impl Pace {
    /// The first strip ever of a picture that weighs `whole`: a small part of it.
    fn strip(&mut self, whole: u32) -> u32 {
        *self.0.get_or_insert(whole as f32 / 24.0) as u32
    }

    fn took(&mut self, ms: f32, weight: u32) {
        let Some(most) = &mut self.0 else {
            return;
        };
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let aim = weight as f32 * STRIP_MS / ms;
        if ms > STRIP_MS {
            // Not below a third at once: one slow strip may be another app's work on the GPU.
            *most = most.min(aim.max(*most / 3.0)).max(1.0);
        } else if weight as f32 > *most * 0.6 {
            // A strip that ended with its picture says nothing of a full one.
            *most = most.max(aim.min(*most * 1.5));
        }
    }
}

/// The finished sheet: its ink, and the luma it was drawn from.
struct Sheet {
    ink: Map,
    luma: Map,
    rule: Rule,
}

/// A redraw: its picture, what the passes found of it, and how far it is.
struct Redraw {
    luma: Map,
    rule: Uniforms,
    tiles: Vec<Map>,
    /// The weighing's own map and its answer, until it is sent.
    weighed: Option<(Map, Buffer)>,
    rings: Vec<Map>,
    small: Map,
    marks: Map,
    ink: Map,
    /// The weight of each row of tiles, once the GPU has said.
    rows: Arc<Mutex<Option<Vec<u32>>>>,
    /// The rows done, those of every step of [`STEPS`] counted on.
    done: usize,
}

/// What of the uniforms the ink depends on.
type Rule = [f32; 7];

fn rule_of(uniforms: &Uniforms) -> Rule {
    let ([_, _, threshold, shade], [width, tone, reach, hatch], around) =
        (uniforms.look, uniforms.tone, uniforms.ground[3]);
    [threshold, shade, width, tone, reach, hatch, around]
}

/// One group's sheet and redraw.
struct Desk {
    size: (usize, usize),
    told: Arc<Mutex<Told>>,
    shown: Option<Sheet>,
    /// The luma of the picture last compared.
    seen: Option<(Map, Uniforms)>,
    redraw: Option<Redraw>,
    /// Frames since a group had it.
    unseen: u32,
}

/// The renderer's sheets, one for each group with the look, told apart by size and then by order.
#[derive(Default)]
pub(crate) struct Desks {
    desks: Vec<Desk>,
    pace: Arc<Mutex<Pace>>,
}

impl Desks {
    /// The end of a frame: the sheets that no group showed for a while go.
    pub(crate) fn end_frame(&mut self) {
        self.desks.retain_mut(|desk| {
            desk.unseen += 1;
            desk.unseen <= UNSEEN
        });
    }

    /// What this renderer's groups want (the tests' own renderers run beside each other).
    #[cfg(test)]
    pub(super) fn wants(&self) -> DraftWants {
        let wants = self
            .desks
            .iter()
            .map(|desk| lock(&desk.told).wants(Instant::now()));
        wants.fold(DraftWants::Nothing, |all, one| match (all, one) {
            (DraftWants::Frame, _) | (_, DraftWants::Frame) => DraftWants::Frame,
            (DraftWants::Answer, _) | (_, DraftWants::Answer) => DraftWants::Answer,
            _ => DraftWants::Nothing,
        })
    }

    fn desk(&mut self, size: (usize, usize)) -> &mut Desk {
        let at = self
            .desks
            .iter()
            .position(|desk| desk.size == size && desk.unseen > 0);
        let at = at.unwrap_or_else(|| {
            let told = Arc::new(Mutex::new(Told {
                running: false,
                waiting: false,
                changed: false,
                unseen: true,
                after: Instant::now(),
            }));
            lock(&TOLD).push(Arc::downgrade(&told));
            self.desks.push(Desk {
                size,
                told,
                shown: None,
                seen: None,
                redraw: None,
                unseen: 1,
            });
            self.desks.len() - 1
        });
        self.desks[at].unseen = 0;
        &mut self.desks[at]
    }

    /// One frame of a group of `size`: a strip of its redraw, encoded and sent ahead of the frame's own buffer, and what is
    /// left for the frame itself ([`Frame`]).
    pub(super) fn frame(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        size: (usize, usize),
    ) -> Result<Option<Frame>> {
        let Some(pipelines) = pipelines(device) else {
            return Ok(None);
        };
        let pace = self.pace.clone();
        let desk = self.desk(size);
        let now = Instant::now();
        if desk.redraw.is_none() {
            let mut told = lock(&desk.told);
            if !told.waiting && told.changed && now >= told.after {
                let (luma, rule) = desk.seen.take().context("the picture that changed")?;
                told.changed = false;
                told.running = true;
                told.after = now + Duration::from_secs(1) / REDRAWS;
                drop(told);
                let begun = Redraw::begin(device, queue, &pipelines, luma, rule, size);
                desk.redraw = begun.inspect_err(|_| desk.stop()).ok();
            }
        } else if let Some(redraw) = &mut desk.redraw
            && redraw.strip(queue, &pipelines, size, &pace)?
        {
            desk.finish();
        }
        let look = desk.redraw.is_none() && {
            let mut told = lock(&desk.told);
            // A picture that waits for its redraw is compared no further: the redraw's end looks again.
            told.unseen = told.waiting || told.changed;
            !told.unseen
        };
        Ok(Some(Frame {
            ink: desk.shown.as_ref().map(|sheet| sheet.ink.clone()),
            look,
        }))
    }

    /// Takes the luma of `copy`, the picture of this frame, and has the GPU say whether it is another.
    pub(super) fn look(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        copy: &ProtocolObject<dyn MTLTexture>,
        uniforms: &Uniforms,
        size: (usize, usize),
    ) -> Result<()> {
        let pipelines = pipelines(device).context("the draft look's pipelines")?;
        // The one `frame` found, which it marked as seen this frame.
        let desk = self
            .desks
            .iter_mut()
            .rfind(|desk| desk.size == size && desk.unseen == 0)
            .context("the group's sheet")?;
        let luma = map(device, MTLPixelFormat::R8Unorm, size)?;
        let changed = shared(device, 4)?;
        let same_rule = desk
            .shown
            .as_ref()
            .filter(|sheet| sheet.rule == rule_of(uniforms));
        let mut from = vec![copy];
        from.extend(same_rule.map(|sheet| &*sheet.luma));
        let compare = u32::from(same_rule.is_some());
        let into = std::slice::from_ref(&luma);
        let pass = Pass {
            pipeline: &pipelines[LUMA],
            uniforms,
            into,
            from: &from,
            rows: None,
            begins: true,
        };
        pass.draw(commands, |encoder| {
            // SAFETY: the word is copied by the call; the buffer is retained by the command buffer and holds the one word
            // the pass writes.
            unsafe {
                encoder.setFragmentBytes_length_atIndex(NonNull::from(&compare).cast(), 4, 1);
                encoder.setFragmentBuffer_offset_atIndex(Some(&changed), 0, 2);
            }
        })?;
        desk.seen = Some((luma, *uniforms));
        lock(&desk.told).waiting = true;
        let told = desk.told.clone();
        when_done(commands, move |_| {
            let mut told = lock(&told);
            told.waiting = false;
            told.changed = compare == 0 || words(&changed)[0] != 0;
        });
        Ok(())
    }
}

/// What a frame has still to do itself.
pub(super) struct Frame {
    /// The ink of the sheet to show; none is finished yet without it.
    pub(super) ink: Option<Map>,
    /// Whether to hand its picture to [`Desks::look`].
    pub(super) look: bool,
}

impl Desk {
    /// The redraw's ink is what shows from now on.
    fn finish(&mut self) {
        if let Some(redraw) = self.redraw.take() {
            self.shown = Some(Sheet {
                ink: redraw.ink,
                luma: redraw.luma,
                rule: rule_of(&redraw.rule),
            });
        }
        self.stop();
    }

    fn stop(&self) {
        let mut told = lock(&self.told);
        told.running = false;
        // what the frames since it began drew was not looked at
        told.unseen = true;
    }
}

impl Redraw {
    /// Takes up the picture of `luma`: what its tiles hold.
    fn begin(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pipelines: &[Pipeline],
        luma: Map,
        rule: Uniforms,
        (width, height): (usize, usize),
    ) -> Result<Self> {
        let tiled = (width.div_ceil(TILE), height.div_ceil(TILE));
        let maps = |index: usize, size: (usize, usize)| -> Result<Vec<Map>> {
            let formats = PASSES[index].1.iter();
            formats.map(|format| map(device, *format, size)).collect()
        };
        let one = |index: usize, size: (usize, usize)| map(device, PASSES[index].1[0], size);
        let redraw = Self {
            tiles: maps(TILES, tiled)?,
            rings: maps(RINGS, tiled)?,
            small: one(SMALLS, (width.div_ceil(SMALL), height.div_ceil(SMALL)))?,
            weighed: Some((one(WEIGH, tiled)?, shared(device, 4 * tiled.1)?)),
            // The marks reach one pixel past the picture: the ink of a pixel reads those beside it.
            marks: one(MARK, (width + 2, height + 2))?,
            ink: one(INK, (width, height))?,
            luma,
            rule,
            rows: Arc::new(Mutex::new(None)),
            done: 0,
        };
        let commands = queue
            .commandBuffer()
            .context("a command buffer of the draft look")?;
        let (small, luma) = (std::slice::from_ref(&redraw.small), &[&*redraw.luma]);
        redraw.quick(pipelines, &commands, TILES, &redraw.tiles, luma, None)?;
        redraw.quick(pipelines, &commands, SMALLS, small, luma, None)?;
        when_done(&commands, |ran| note_run(ran, 0));
        commands.commit();
        Ok(redraw)
    }

    /// The frame after: what the tiles about each hold, and what each row will cost.
    fn weigh(
        &self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pipelines: &[Pipeline],
        weighed: &Map,
        weights: Buffer,
    ) -> Result<()> {
        let commands = queue
            .commandBuffer()
            .context("a command buffer of the draft look")?;
        let tiles: [&ProtocolObject<dyn MTLTexture>; 2] = [&self.tiles[0], &self.tiles[1]];
        self.quick(pipelines, &commands, RINGS, &self.rings, &tiles, None)?;
        self.quick(
            pipelines,
            &commands,
            WEIGH,
            std::slice::from_ref(weighed),
            &[&self.luma, &self.rings[0]],
            Some(&weights),
        )?;
        let rows = self.rows.clone();
        when_done(&commands, move |ran| {
            note_run(ran, 0);
            *lock(&rows) = Some(words(&weights).to_vec());
        });
        commands.commit();
        Ok(())
    }

    /// One of the quick passes, over all of its maps.
    fn quick(
        &self,
        pipelines: &[Pipeline],
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        index: usize,
        into: &[Map],
        from: &[&ProtocolObject<dyn MTLTexture>],
        weights: Option<&Buffer>,
    ) -> Result<()> {
        Pass {
            pipeline: &pipelines[index],
            uniforms: &self.rule,
            into,
            from,
            rows: None,
            begins: true,
        }
        .draw(commands, |encoder| {
            // SAFETY: the buffer has a word for each row of tiles, which only the weighing writes; the command buffer
            // retains it.
            unsafe { encoder.setFragmentBuffer_offset_atIndex(weights.map(|w| &**w), 0, 1) };
        })
    }

    /// Draws the next rows, as many as a frame can pay for. Whether that was the last of them.
    fn strip(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pipelines: &[Pipeline],
        (width, height): (usize, usize),
        pace: &Arc<Mutex<Pace>>,
    ) -> Result<bool> {
        if let Some((weighed, weights)) = self.weighed.take() {
            self.weigh(queue, pipelines, &weighed, weights)?;
            return Ok(false);
        }
        let rows = lock(&self.rows);
        let Some(rows) = rows.as_ref() else {
            return Ok(false);
        };
        let costs = |at: usize| rows[at % rows.len()].saturating_mul(STEPS[at / rows.len()].2);
        let end = STEPS.len() * rows.len();
        let most = strip_weight(lock(pace).strip((0..end).map(costs).sum()));
        let from = self.done;
        let mut weight = 0u32;
        while self.done < end {
            let next = weight.saturating_add(costs(self.done));
            if self.done > from && next > most {
                break;
            }
            weight = next;
            self.done += 1;
        }
        let commands = queue
            .commandBuffer()
            .context("a command buffer of the draft look")?;
        let [near, runs, near_runs] = self.rings.as_slice() else {
            anyhow::bail!("three maps of the tiles about each");
        };
        let mut at = from;
        while at < self.done {
            let (index, first, _) = STEPS[at / rows.len()];
            let row = at % rows.len();
            let some = (self.done - at).min(rows.len() - row);
            at += some;
            // The marks have the rim's pixel on every side.
            let (into, wide, tall) = if index == INK {
                (&self.ink, width, height)
            } else {
                (&self.marks, width + 2, height + 2)
            };
            let below = if row + some == rows.len() {
                tall
            } else {
                (row + some) * TILE
            };
            let third = if index == INK { &self.marks } else { runs };
            Pass {
                pipeline: &pipelines[index],
                uniforms: &self.rule,
                into: std::slice::from_ref(into),
                from: &[&self.luma, near, third, near_runs, &self.small],
                rows: Some(MTLScissorRect {
                    x: 0,
                    y: row * TILE,
                    width: wide,
                    height: below - row * TILE,
                }),
                begins: row == 0 && matches!(index, MARK | INK),
            }
            .draw(&commands, |encoder| {
                // SAFETY: the word is copied by the call.
                unsafe {
                    encoder.setFragmentBytes_length_atIndex(NonNull::from(&first).cast(), 4, 1);
                }
            })?;
        }
        let pace = pace.clone();
        when_done(&commands, move |ran| {
            lock(&pace).took(((ran.end - ran.start) * 1000.0) as f32, weight);
            note_run(ran, weight);
        });
        commands.commit();
        Ok(self.done == end)
    }
}

#[cfg(not(test))]
fn strip_weight(most: u32) -> u32 {
    most
}
#[cfg(test)]
use super::tests::strip_weight;

#[cfg(not(test))]
fn note_run(_ran: Range<f64>, _weight: u32) {}
#[cfg(test)]
use super::tests::note_run;

thread_local! {
    static PIPELINES: RefCell<Vec<(u64, Option<Arc<Vec<Pipeline>>>)>> = const { RefCell::new(Vec::new()) };
}

/// The passes' pipelines, built once per device.
fn pipelines(device: &ProtocolObject<dyn MTLDevice>) -> Option<Arc<Vec<Pipeline>>> {
    let id = device.registryID();
    PIPELINES.with(|cell| {
        let mut all = cell.borrow_mut();
        if let Some((_, built)) = all.iter().find(|(d, _)| *d == id) {
            return built.clone();
        }
        #[allow(clippy::arc_with_non_send_sync)]
        let built = build(device)
            .map(Arc::new)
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

/// A buffer the GPU writes words into for the CPU to read, zeroed (as a new buffer is not promised to be).
fn shared(device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<Buffer> {
    let buffer = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .context("a buffer of the draft look")?;
    // SAFETY: the buffer is new, shared and `bytes` long, and no command uses it yet.
    unsafe { buffer.contents().cast::<u8>().write_bytes(0, bytes) };
    Ok(buffer)
}

/// The words the GPU wrote, once the commands that write them are done.
fn words(buffer: &ProtocolObject<dyn MTLBuffer>) -> &[u32] {
    // SAFETY: the buffer is shared, page aligned and lives as long as the borrow; callers read it from the completion of
    // the only commands that write it.
    unsafe {
        std::slice::from_raw_parts(
            buffer.contents().cast::<u32>().as_ptr(),
            buffer.length() / 4,
        )
    }
}

/// Calls `then` with when the GPU ran `commands`, in seconds, once they are done, on a thread of Metal's.
fn when_done(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    then: impl FnOnce(Range<f64>) + 'static,
) {
    let then = Cell::new(Some(then));
    let block = RcBlock::new(
        move |buffer: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal hands its completion handlers the command buffer that completed; both are plain CFTimeInterval
            // reads of it.
            let (start, end): (f64, f64) = unsafe {
                let buffer = buffer.as_ref();
                (
                    msg_send![buffer, GPUStartTime],
                    msg_send![buffer, GPUEndTime],
                )
            };
            if let Some(then) = then.take() {
                then(start..end);
            }
        },
    );
    // SAFETY: Metal copies the live block and invokes it once, after the commands complete. It owns what it captures: locks,
    // numbers and a buffer the GPU is done with.
    unsafe { commands.addCompletedHandler(RcBlock::as_ptr(&block)) };
}

/// One pass: every pixel of `into`, or those of `rows`, from the maps in `from`.
struct Pass<'a> {
    pipeline: &'a Pipeline,
    uniforms: &'a Uniforms,
    into: &'a [Map],
    from: &'a [&'a ProtocolObject<dyn MTLTexture>],
    rows: Option<MTLScissorRect>,
    /// What is in `into` is of no use.
    begins: bool,
}

impl Pass<'_> {
    fn draw(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        more: impl FnOnce(&ProtocolObject<dyn MTLRenderCommandEncoder>),
    ) -> Result<()> {
        let descriptor = MTLRenderPassDescriptor::new();
        for (index, map) in self.into.iter().enumerate() {
            // SAFETY: a pass draws into three at most, within the render pass's color attachment array.
            let attachment = unsafe {
                descriptor
                    .colorAttachments()
                    .objectAtIndexedSubscript(index)
            };
            attachment.setTexture(Some(map));
            attachment.setLoadAction(if self.begins {
                MTLLoadAction::DontCare
            } else {
                MTLLoadAction::Load
            });
            attachment.setStoreAction(MTLStoreAction::Store);
        }
        let encoder = commands
            .renderCommandEncoderWithDescriptor(&descriptor)
            .context("a render pass of the draft look")?;
        encoder.setRenderPipelineState(self.pipeline);
        if let Some(rows) = self.rows {
            encoder.setScissorRect(rows);
        }
        more(&encoder);
        // SAFETY: `uniforms` is live for the call, which copies its bytes into the slot the passes read (VulpineEffect at
        // buffer 0); the maps are retained by the command buffer; three vertices cover the target.
        unsafe {
            encoder.setFragmentBytes_length_atIndex(
                NonNull::from(self.uniforms).cast(),
                std::mem::size_of::<Uniforms>(),
                0,
            );
            for (index, map) in self.from.iter().enumerate() {
                encoder.setFragmentTexture_atIndex(Some(map), index);
            }
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        encoder.endEncoding();
        Ok(())
    }
}
