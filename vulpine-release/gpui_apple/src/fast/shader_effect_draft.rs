// Modified by Longbridge for gpui-fast.
// vulpine (HFX29, HFX29c), not upstream: the draft look, a page as its own line drawing, laid down like a pen plotter's.
//! The drawing costs some 100 ms of GPU, so it is laid down in [`STRIPS`] or more, a few steps of a row of tiles a frame,
//! from the top, with a line where the pen is. It is drawn from the picture as it was when the pen started, whatever moves
//! since. When the pen is through and the picture is another by then, it starts at the top again on the new one, over the
//! finished drawing: every row on screen is of one picture, and the pen is the border between the two.
//!
//! While its host says that the page moves under the hand ([`Pen::Up`]) there is no drawing: the page wears a wash, its light
//! and dark as the sheet's ink on the sheet's paper, one read a pixel. The first drawing after it starts [`REST`] later, over
//! the wash.
//!
//! A frame reads only ink that an earlier frame sent, and goes to the GPU before the strip it sends itself, so it never
//! waits for a strip that is being drawn.
//!
//! Nothing here can ask for a frame, so the app does: [`draft_wants`] says whether a frame is wanted, whether that is not
//! known yet (ask again in a moment, drawing nothing), or neither. A finished drawing of the picture as it is comes to
//! neither. An app that does not ask shows the wash.
//!
//! The shaders are a library of their own, so if they do not build only this look is lost, and only a frame that asks for
//! it pays for building them. A finished drawing keeps its ink and its luma, a byte
//! a pixel each; while the next is drawn over it, that one's ink and luma and two bytes a pixel of marks are beside them.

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
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLResourceOptions, MTLScissorRect,
    MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use super::{Pipeline, Uniforms};

pub(super) const SOURCE: &str = concat!(
    include_str!("shader_effect.metal"),
    include_str!("shader_effect_draft.metal")
);

/// How long after the page last moved under the hand its first drawing begins.
pub(super) const REST: Duration = Duration::from_millis(200);
/// How long the wash under the first drawing may stay the picture the drawing is made of: then it is the picture as it is.
const HOLD: Duration = Duration::from_secs(3);
/// The strips of a drawing at 60 frames a second or more, some 2.4 s of them.
const STRIPS: f32 = 140.0;
/// The most GPU time a strip is to take, in ms: what a frame costs beside it is some 2.5.
const STRIP_MS: f32 = 4.0;
/// The least part of an even strip that one may be.
const LEAST: f32 = 0.25;
/// Frames a drawing is kept that no group shows.
const UNSEEN: u32 = 8;
/// A tile's side, in pixels: the shader's.
const TILE: usize = 16;
/// A small tile's.
const SMALL: usize = 4;

pub(super) type Map = Retained<ProtocolObject<dyn MTLTexture>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Encoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;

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

/// The costly steps of a row of tiles in their order: the pass, the first place it asks, and what a unit of the row's weight
/// counts in it, as measured on two whole pages, a row at a time (8, 24 to 30, 34, 17 and 14 ms of GPU for all rows). The
/// last reads the marks of the row below it by a pixel, so that row's others come before it.
const STEPS: [(usize, u32, u32); 8] = [
    (MARK, 0, 2),
    (ASK, 0, 7),
    (ASK, 4, 7),
    (ASK, 8, 7),
    (ASK, 12, 7),
    (SHAPE, 0, 8),
    (SETTLE, 0, 4),
    (INK, 0, 3),
];
/// The quick passes before them are drawn in so many parts each: whole, they are some 13 ms on a GPU at its low clock.
const OPENING: usize = 8;
/// The turns in which the carriage goes from one side to the other, some half a second of them.
const ACROSS: usize = 160;
/// The steps that find the marks.
const MARKING: usize = STEPS.len() - 1;

/// The step and the row that come at `at` in a drawing of `rows` rows.
fn turn(at: usize, rows: usize) -> (usize, usize) {
    let Some(after) = at.checked_sub(MARKING) else {
        return (at, 0);
    };
    let (row, step) = (after / STEPS.len(), after % STEPS.len());
    if step == MARKING || row + 1 == rows {
        (MARKING, row)
    } else {
        (step, row + 1)
    }
}

/// The rows from the top whose ink is drawn after `done` turns.
fn inked(done: usize, rows: usize) -> usize {
    if done == STEPS.len() * rows {
        rows
    } else {
        ((done + 1) / STEPS.len()).saturating_sub(1)
    }
}

/// What the draft look wants of the app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftWants {
    /// The drawing is done and the picture's: no frame.
    Nothing,
    /// Not known yet: ask again in a few milliseconds, without drawing.
    Answer,
    /// A frame, to draw more.
    Frame,
}

/// What is known of one group's drawing, by the frames and by the GPU's answers to them.
#[derive(Debug)]
struct Told {
    /// The pen is up, or no drawing can be made.
    up: bool,
    /// The first drawing begins no earlier.
    after: Instant,
    /// A drawing is being made.
    drawing: bool,
    /// One is done, by its number.
    done: Option<u64>,
    /// Frames whose picture the GPU has not compared with it yet.
    waiting: u32,
    /// One of them was another.
    changed: bool,
}

impl Told {
    fn wants(&self, now: Instant) -> DraftWants {
        if self.up {
            DraftWants::Nothing
        } else if self.drawing || self.changed {
            DraftWants::Frame
        } else if self.waiting > 0 {
            DraftWants::Answer
        } else if self.done.is_some() {
            DraftWants::Nothing
        } else if now < self.after {
            DraftWants::Answer
        } else {
            DraftWants::Frame
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every group's drawing in every window.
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

/// The most a strip may weigh (`draft_weigh`'s weight): an even part of the drawing, and less after one that took too long,
/// as on a GPU at its low clock. A cheap strip says nothing of the next: a weight is worth five times more GPU in one part of
/// a page than in another, and a small strip is mostly what any strip costs. So it is never more than the even part.
#[derive(Debug, Default)]
pub(super) struct Pace {
    /// The part of the even one, from 1 down; 0 before the first strip.
    part: f32,
    /// When the GPU was done with the last frame of the app that a strip came after, in seconds.
    frame: f64,
}

impl Pace {
    /// The most a strip of a picture that weighs `whole` may.
    pub(super) fn strip(&mut self, whole: u32) -> u32 {
        if self.part == 0.0 {
            self.part = 1.0;
        }
        ((whole as f32 / STRIPS) * self.part).max(1.0) as u32
    }

    /// The GPU was done with the app's own frame.
    pub(super) fn framed(&mut self, end: f64) {
        self.frame = self.frame.max(end);
    }

    /// The GPU ran a strip in `ran`. It runs buffers beside each other, so a strip's time also has the rest of the frame
    /// before it: only what comes after that is the strip's own.
    pub(super) fn took(&mut self, ran: Range<f64>) {
        let ms = ((ran.end - ran.start.max(self.frame)) * 1000.0) as f32;
        super::time_strip(f64::from(ms));
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        // Not below a half at once: one slow strip may be another app's work on the GPU.
        let aim = (STRIP_MS / ms).clamp(0.5, 1.25);
        self.part = (self.part * aim).clamp(LEAST, 1.0);
    }
}

/// A drawing: its picture, what the passes found of it, and how far it is.
struct Plate {
    number: u64,
    began: Instant,
    luma: Map,
    rule: Uniforms,
    ink: Map,
    /// Until the ink is whole.
    work: Option<Work>,
}

/// What only the drawing of it needs.
struct Work {
    tiles: Vec<Map>,
    /// The weighing's own map and its answer.
    weighed: (Map, Buffer),
    rings: Vec<Map>,
    small: Map,
    marks: Map,
    /// The parts of the quick passes that are sent, of twice [`OPENING`].
    opened: usize,
    /// The weight of each row of tiles, once the GPU has said.
    rows: Arc<Mutex<Option<Vec<u32>>>>,
    /// The turns done ([`turn`]).
    done: usize,
    /// When the strip before was sent.
    last: Instant,
}

/// What of the uniforms the ink depends on.
type Rule = [f32; 7];

fn rule_of(uniforms: &Uniforms) -> Rule {
    let ([_, _, threshold, shade], [width, tone, reach, hatch], around) =
        (uniforms.look, uniforms.tone, uniforms.ground[3]);
    [threshold, shade, width, tone, reach, hatch, around]
}

/// One group's drawings.
struct Desk {
    size: (usize, usize),
    told: Arc<Mutex<Told>>,
    /// The one done last.
    done: Option<Plate>,
    /// The one the pen is at.
    next: Option<Plate>,
    /// The luma of a picture that no drawing is made of, written anew by each frame that needs it.
    live: Option<Map>,
    /// Frames since a group had it.
    unseen: u32,
}

/// The renderer's drawings, one for each group with the look, told apart by size and then by order.
#[derive(Default)]
pub(crate) struct Desks {
    desks: Vec<Desk>,
    pace: Arc<Mutex<Pace>>,
    /// The drawings begun so far.
    begun: u64,
}

impl Desks {
    /// The end of a frame, all of it encoded into `commands` and not sent: the next strip of each drawing goes after it.
    /// The drawings that no group showed for a while go.
    pub(crate) fn end_frame(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
    ) {
        if self.desks.is_empty() {
            return;
        }
        let mut ahead = false;
        for desk in self.desks.iter_mut().filter(|desk| desk.unseen == 0) {
            let Some(plate) = desk.next.as_mut().filter(|plate| plate.work.is_some()) else {
                continue;
            };
            if !ahead {
                // The GPU keeps the order of the queue, and this frame reads what the strip draws beside.
                commands.enqueue();
                ahead = true;
                let pace = self.pace.clone();
                when_done(commands, move |ran| lock(&pace).framed(ran.end));
            }
            let drawn = pipelines(device)
                .context("the draft look's pipelines")
                .and_then(|pipelines| plate.strip(queue, &pipelines, desk.size, &self.pace));
            if let Err(error) = drawn {
                super::warn_once(&error.to_string());
                desk.fail();
            }
        }
        self.desks.retain_mut(|desk| {
            desk.unseen += 1;
            desk.unseen <= UNSEEN
        });
    }

    #[cfg(test)]
    pub(super) fn begun(&self) -> u64 {
        self.begun
    }

    /// As after a GPU that failed at the weighing: row `row` of the drawing under way weighs nothing. Whether it was weighed.
    #[cfg(test)]
    pub(super) fn unweigh(&self, row: usize) -> bool {
        let plates = self.desks.iter().filter_map(|desk| desk.next.as_ref());
        let mut works = plates.filter_map(|plate| plate.work.as_ref());
        works.any(|work| {
            lock(&work.rows)
                .as_mut()
                .map(|rows| rows[row] = 0)
                .is_some()
        })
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

    /// The place of the drawing of this frame's next group of `size`.
    fn desk(&mut self, size: (usize, usize)) -> usize {
        let at = self
            .desks
            .iter()
            .position(|desk| desk.size == size && desk.unseen > 0);
        let at = at.unwrap_or_else(|| {
            let told = Arc::new(Mutex::new(Told {
                up: false,
                after: Instant::now() + REST,
                drawing: false,
                done: None,
                waiting: 0,
                changed: false,
            }));
            lock(&TOLD).push(Arc::downgrade(&told));
            self.desks.push(Desk {
                size,
                told,
                done: None,
                next: None,
                live: None,
                unseen: 1,
            });
            self.desks.len() - 1
        });
        self.desks[at].unseen = 0;
        at
    }

    /// One frame of a group of `size`, whose picture `copy` takes: what it shows. A pen that is through starts again if the
    /// picture is another by now.
    pub(super) fn frame(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        copy: impl FnOnce() -> Option<Map>,
        uniforms: &Uniforms,
        size: (usize, usize),
    ) -> Result<Frame> {
        let pipelines = pipelines(device).context("the draft look's pipelines")?;
        let at = self.desk(size);
        let desk = &mut self.desks[at];
        let begins = desk.follow(uniforms, Instant::now());
        // While the pen is on its way the picture as it is shows nowhere, but for the wash under a pen that takes too long.
        let late = |plate: &Plate| plate.began.elapsed() > HOLD;
        if desk.next.is_none() || desk.done.is_none() && desk.next.as_ref().is_some_and(late) {
            let live = match desk.live.take() {
                Some(live) => live,
                None => map(device, MTLPixelFormat::R8Unorm, size)?,
            };
            desk.take(device, commands, &pipelines, copy, uniforms, &live)?;
            desk.live = Some(live);
        }
        if begins && let Some(luma) = desk.live.clone() {
            self.begun += 1;
            match Plate::begin(device, luma, *uniforms, size, self.begun) {
                Ok(plate) => {
                    desk.next = Some(plate);
                    desk.live = None;
                    let mut told = lock(&desk.told);
                    told.drawing = true;
                    told.changed = false;
                }
                Err(error) => {
                    super::warn_once(&error.to_string());
                    desk.fail();
                }
            }
        }
        let rows = desk.next.as_ref().map(|plate| plate.shown(size.1));
        let rides = uniforms.crt[3].fract() > 0.0;
        let carriage = desk.next.as_ref().filter(|_| rides);
        let carriage = carriage.map_or(0, |plate| plate.carriage(size.0));
        let old = desk.done.as_ref().map(|plate| plate.ink.clone());
        let washed = u32::from(old.is_none());
        let held = desk.next.as_ref().map(|plate| &plate.luma);
        let below = old.or_else(|| desk.live.as_ref().or(held).cloned());
        let below = below.context("what shows under the pen")?;
        Ok(Frame {
            above: desk
                .next
                .as_ref()
                .map_or_else(|| below.clone(), |plate| plate.ink.clone()),
            below,
            rows: [rows.unwrap_or(0) as u32, washed, carriage, 0],
        })
    }
}

/// How a host wants the drawing to come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pen {
    /// All at once, when it is done.
    Unseen,
    /// From the top, with a line where it is, as wide as the value says; with a carriage on the line if it is a half more.
    Line,
    /// Not at all: the wash.
    Up,
}

/// The value that says [`Pen::Up`], where lesser ones are the line's width.
const UP: f32 = 8.0;

fn pen_of(uniforms: &Uniforms) -> Pen {
    match uniforms.crt[3] {
        UP => Pen::Up,
        width if width > 0.0 => Pen::Line,
        _ => Pen::Unseen,
    }
}

/// What a frame shows: from the top `rows[0]` rows of pixels of the ink `above`, the pen's line, and then `below`, which is
/// ink too, or a picture's luma for the wash if `rows[1]` is not 0. `rows[2]` is where the carriage is on the line, or 0.
pub(super) struct Frame {
    pub(super) above: Map,
    pub(super) below: Map,
    pub(super) rows: [u32; 4],
}

impl Desk {
    /// Takes note of what the frame's host wants and of a drawing that is through. Whether one begins.
    fn follow(&mut self, uniforms: &Uniforms, now: Instant) -> bool {
        let up = pen_of(uniforms) == Pen::Up;
        let rule = rule_of(uniforms);
        let other = |plate: &Option<Plate>| {
            let rule_of_it = plate.as_ref().map(|plate| rule_of(&plate.rule));
            rule_of_it.is_some_and(|of_it| of_it != rule)
        };
        let mut told = lock(&self.told);
        if up || other(&self.next) || other(&self.done) {
            (self.next, self.done) = (None, None);
            told.after = now + REST;
            (told.drawing, told.changed, told.done) = (false, false, None);
        }
        // (a drawing that cannot be made leaves the pen up for good)
        told.up = up || told.up && told.after > now + REST;
        if let Some(through) = self.next.take_if(|plate| plate.work.is_none()) {
            // All of it shows from this frame on.
            told.done = Some(through.number);
            told.drawing = false;
            self.done = Some(through);
        }
        !told.up
            && self.next.is_none()
            && if self.done.is_some() {
                told.changed
            } else {
                now >= told.after
            }
    }

    /// Takes the luma of the frame's picture, and has the GPU compare it with that of the drawing that is done.
    fn take(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        pipelines: &[Pipeline],
        copy: impl FnOnce() -> Option<Map>,
        uniforms: &Uniforms,
        luma: &Map,
    ) -> Result<()> {
        let copy = copy().context("a copy of the picture")?;
        let changed = shared(device, 4)?;
        let compare = u32::from(self.done.is_some());
        let mut from = vec![&*copy];
        from.extend(self.done.as_ref().map(|plate| &*plate.luma));
        Pass {
            pipeline: &pipelines[LUMA],
            uniforms,
            into: std::slice::from_ref(luma),
            from: &from,
            rows: None,
            begins: true,
        }
        .draw(commands, |encoder| {
            // SAFETY: the word is copied by the call; the buffer is retained by the command buffer and holds the one word
            // the pass writes.
            unsafe {
                encoder.setFragmentBytes_length_atIndex(NonNull::from(&compare).cast(), 4, 1);
                encoder.setFragmentBuffer_offset_atIndex(Some(&changed), 0, 2);
            }
        })?;
        let Some(done) = &self.done else {
            return Ok(());
        };
        let with = done.number;
        lock(&self.told).waiting += 1;
        let told = self.told.clone();
        when_done(commands, move |_| {
            let mut told = lock(&told);
            told.waiting -= 1;
            // An answer about a drawing that the pen has gone over since says nothing.
            if words(&changed)[0] != 0 && !told.drawing && told.done == Some(with) {
                told.changed = true;
            }
        });
        Ok(())
    }

    fn fail(&mut self) {
        (self.next, self.done) = (None, None);
        let mut told = lock(&self.told);
        told.up = true;
        told.after = Instant::now() + Duration::from_secs(1 << 30);
        (told.drawing, told.changed, told.done) = (false, false, None);
    }
}

impl Plate {
    fn begin(
        device: &ProtocolObject<dyn MTLDevice>,
        luma: Map,
        rule: Uniforms,
        (width, height): (usize, usize),
        number: u64,
    ) -> Result<Self> {
        let tiled = (width.div_ceil(TILE), height.div_ceil(TILE));
        let maps = |index: usize, size: (usize, usize)| -> Result<Vec<Map>> {
            let formats = PASSES[index].1.iter();
            formats.map(|format| map(device, *format, size)).collect()
        };
        let one = |index: usize, size: (usize, usize)| map(device, PASSES[index].1[0], size);
        Ok(Self {
            number,
            began: Instant::now(),
            luma,
            rule,
            ink: one(INK, (width, height))?,
            work: Some(Work {
                tiles: maps(TILES, tiled)?,
                rings: maps(RINGS, tiled)?,
                small: one(SMALLS, (width.div_ceil(SMALL), height.div_ceil(SMALL)))?,
                weighed: (one(WEIGH, tiled)?, shared(device, 4 * tiled.1)?),
                // The marks reach one pixel past the picture: the ink of a pixel reads those beside it.
                marks: one(MARK, (width + 2, height + 2))?,
                opened: 0,
                rows: Arc::new(Mutex::new(None)),
                done: 0,
                last: Instant::now(),
            }),
        })
    }

    /// Where the carriage is: it goes from side to side with the work done.
    fn carriage(&self, width: usize) -> u32 {
        let Some(work) = &self.work else { return 0 };
        let at = (work.done % (2 * ACROSS)) as f32 / ACROSS as f32;
        let edge = width.min(32) as f32 / 2.0;
        (edge + (1.0 - (at - 1.0).abs()) * (width as f32 - 2.0 * edge)) as u32
    }

    /// The rows of pixels a frame of `height` may show, those of strips sent before it.
    fn shown(&self, height: usize) -> usize {
        match &self.work {
            None => height,
            Some(work) if matches!(pen_of(&self.rule), Pen::Line) => {
                (inked(work.done, height.div_ceil(TILE)) * TILE).min(height)
            }
            Some(_) => 0,
        }
    }

    /// Sends the next part, in a command buffer of its own: first of what the tiles hold, then of what each row will cost,
    /// then as many turns as a frame can pay for.
    fn strip(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pipelines: &[Pipeline],
        size: (usize, usize),
        pace: &Arc<Mutex<Pace>>,
    ) -> Result<()> {
        let Some(work) = &mut self.work else {
            return Ok(());
        };
        let commands = queue
            .commandBuffer()
            .context("a command buffer of the draft look")?;
        let sheet = Quick {
            pipelines,
            commands: &commands,
            rule: &self.rule,
        };
        if work.opened < 2 * OPENING {
            let (weighs, part) = (work.opened / OPENING == 1, work.opened % OPENING);
            work.opened += 1;
            // The tiles need the picture, those about each need all the tiles.
            let tall = size.1.div_ceil(TILE);
            let some = tall * part / OPENING..tall * (part + 1) / OPENING;
            if weighs {
                let tiles: [&ProtocolObject<dyn MTLTexture>; 2] = [&work.tiles[0], &work.tiles[1]];
                sheet.draw(RINGS, &work.rings, &tiles, some.clone(), None)?;
                let from: [&ProtocolObject<dyn MTLTexture>; 2] = [&self.luma, &work.rings[0]];
                let (map, weights) = &work.weighed;
                sheet.draw(WEIGH, std::slice::from_ref(map), &from, some, Some(weights))?;
            } else {
                sheet.draw(TILES, &work.tiles, &[&self.luma], some.clone(), None)?;
                let small = std::slice::from_ref(&work.small);
                let four = TILE / SMALL;
                let some = some.start * four..(some.end * four).min(size.1.div_ceil(SMALL));
                sheet.draw(SMALLS, small, &[&self.luma], some, None)?;
            }
            let last =
                (work.opened == 2 * OPENING).then(|| (work.rows.clone(), work.weighed.1.clone()));
            when_done(&commands, move |ran| {
                note_run(ran, 0);
                if let Some((rows, weights)) = last {
                    *lock(&rows) = Some(words(&weights).to_vec());
                }
            });
            commands.commit();
            work.last = Instant::now();
            return Ok(());
        }
        let Some(rows) = lock(&work.rows).clone() else {
            return Ok(());
        };
        // A row of tiles always weighs something: the GPU failed at the weighing, and all of the drawing would be one strip.
        anyhow::ensure!(
            !rows.contains(&0),
            "the draft look's drawing was not weighed"
        );
        let weight = work.turns(
            &commands, pipelines, &self.luma, &self.ink, &self.rule, size, &rows, pace,
        )?;
        let timed = pace.clone();
        when_done(&commands, move |ran| {
            lock(&timed).took(ran.clone());
            note_run(ran, weight);
        });
        commands.commit();
        if work.done == STEPS.len() * rows.len() {
            // The command buffers keep what they still read.
            self.work = None;
        }
        Ok(())
    }
}

/// The quick passes.
struct Quick<'a> {
    pipelines: &'a [Pipeline],
    commands: &'a ProtocolObject<dyn MTLCommandBuffer>,
    rule: &'a Uniforms,
}

impl Quick<'_> {
    fn draw(
        &self,
        index: usize,
        into: &[Map],
        from: &[&ProtocolObject<dyn MTLTexture>],
        rows: Range<usize>,
        weights: Option<&Buffer>,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        Pass {
            pipeline: &self.pipelines[index],
            uniforms: self.rule,
            into,
            from,
            rows: Some(MTLScissorRect {
                x: 0,
                y: rows.start,
                width: into[0].width(),
                height: rows.len(),
            }),
            begins: rows.start == 0,
        }
        .draw(self.commands, |encoder| {
            // SAFETY: the buffer has a word for each row of tiles, which only the weighing writes; the command buffer
            // retains it.
            unsafe { encoder.setFragmentBuffer_offset_atIndex(weights.map(|w| &**w), 0, 1) };
        })
    }
}

impl Work {
    /// Encodes the next turns, as many as a frame can pay for and no faster than the pen goes: their weight.
    fn turns(
        &mut self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        pipelines: &[Pipeline],
        luma: &Map,
        ink: &Map,
        rule: &Uniforms,
        (width, height): (usize, usize),
        rows: &[u32],
        pace: &Mutex<Pace>,
    ) -> Result<u32> {
        let costs = |at: usize| {
            let (step, row) = turn(at, rows.len());
            rows[row].saturating_mul(STEPS[step].2)
        };
        let end = STEPS.len() * rows.len();
        let whole = (0..end).map(costs).fold(0, u32::saturating_add);
        let now = Instant::now();
        let mut most = lock(pace).strip(whole);
        if matches!(pen_of(rule), Pen::Line) {
            // The pen goes as fast at 120 frames a second as at 60.
            let since = (now - self.last).as_secs_f32() * 60.0;
            most = (most as f32 * since.clamp(0.4, 1.0)) as u32;
        }
        self.last = now;
        let most = strip_weight(most);
        let [near, runs, near_runs] = self.rings.as_slice() else {
            anyhow::bail!("three maps of the tiles about each");
        };
        let from = self.done;
        let mut weight = 0u32;
        // The steps before the ink all write the marks and read them only where they write, so they share an encoder: the
        // GPU loads and stores the whole of a target for each.
        let mut open: Option<(bool, Encoder)> = None;
        while self.done < end {
            let next = weight.saturating_add(costs(self.done));
            if self.done > from && next > most {
                break;
            }
            weight = next;
            let (step, row) = turn(self.done, rows.len());
            self.done += 1;
            let (index, first, _) = STEPS[step];
            // The marks have the rim's pixel on every side.
            let (into, third, wide, tall) = if index == INK {
                (ink, &self.marks, width, height)
            } else {
                (&self.marks, runs, width + 2, height + 2)
            };
            let below = if row + 1 == rows.len() {
                tall
            } else {
                (row + 1) * TILE
            };
            let pass = Pass {
                pipeline: &pipelines[index],
                uniforms: rule,
                into: std::slice::from_ref(into),
                from: &[luma, near, third, near_runs, &self.small],
                rows: Some(MTLScissorRect {
                    x: 0,
                    y: row * TILE,
                    width: wide,
                    height: below - row * TILE,
                }),
                begins: row == 0 && matches!(index, MARK | INK),
            };
            if let Some((_, before)) = open.take_if(|(inks, _)| *inks != (index == INK)) {
                before.endEncoding();
            }
            let (_, encoder) = match &mut open {
                Some(open) => open,
                none => none.insert((index == INK, pass.open(commands)?)),
            };
            pass.run(encoder, |encoder| {
                // SAFETY: the word is copied by the call.
                unsafe {
                    encoder.setFragmentBytes_length_atIndex(NonNull::from(&first).cast(), 4, 1);
                }
            });
        }
        if let Some((_, last)) = open {
            last.endEncoding();
        }
        Ok(weight)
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
        let built = super::ahead::passes(id).or_else(|| {
            super::library(device, super::DRAFT)
                .and_then(|library| build(device, &library))
                .map_err(|error| {
                    super::warn_once(&format!("the draft passes did not build: {error}"))
                })
                .ok()
        });
        #[allow(clippy::arc_with_non_send_sync)]
        let built = built.map(Arc::new);
        all.push((id, built.clone()));
        built
    })
}

/// Each of [`PASSES`]' pipelines, in their order.
pub(super) fn build(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
) -> Result<Vec<Pipeline>, String> {
    #[cfg(test)]
    super::tests::count_made();
    let describe = |error: Retained<objc2_foundation::NSError>| error.to_string();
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
        let encoder = self.open(commands)?;
        self.run(&encoder, more);
        encoder.endEncoding();
        Ok(())
    }

    /// An encoder of its target, to be ended by the caller.
    fn open(&self, commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<Encoder> {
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
        commands
            .renderCommandEncoderWithDescriptor(&descriptor)
            .context("a render pass of the draft look")
    }

    /// The pass in an encoder of its target: after what is in it, which it reads where it writes.
    fn run(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        more: impl FnOnce(&ProtocolObject<dyn MTLRenderCommandEncoder>),
    ) {
        encoder.setRenderPipelineState(self.pipeline);
        if let Some(rows) = self.rows {
            encoder.setScissorRect(rows);
        }
        more(encoder);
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
    }
}
