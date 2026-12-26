// Modified by Longbridge for gpui-fast.
// vulpine (HFX55, FOX9-726417e9), not upstream: the effects' pipelines, made before the frame that first shows one.
//! Compiling the draft look's shaders takes some 240 ms on a machine that has not seen them, and a frame that does it holds
//! its window's thread for them. [`make_ready`] does it on whichever thread calls it, for every window of the process.
//!
//! A frame looks here only when its thread has no pipeline yet, so one that has drawn an effect before pays nothing. A
//! frame that comes before the call is done makes its own, as it does without the call; it never waits.

use std::sync::{Mutex, MutexGuard, PoisonError};

use objc2_metal::{MTLDevice, MTLPixelFormat};

use super::{DRAFT, Pipeline, build, draft, library, source_of};
use crate::metal_renderer::{MetalRenderer, NARROW_FORMAT, WIDE_FORMAT};

/// What was made on the device with this registry id, of this source: a pipeline for a target of this format, or the draft
/// look's passes, which draw into maps of their own.
struct Made {
    device: u64,
    source: &'static str,
    target: Option<MTLPixelFormat>,
    pipelines: Vec<Pipeline>,
}

static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());

fn all() -> MutexGuard<'static, Vec<Made>> {
    MADE.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
pub(super) fn empty() {
    all().clear();
}

fn find(device: u64, kind: u32, target: Option<MTLPixelFormat>) -> Option<Vec<Pipeline>> {
    let source = source_of(kind);
    let all = all();
    let made = all
        .iter()
        .find(|m| (m.device, m.target, m.source) == (device, target, source))?;
    Some(made.pipelines.clone())
}

/// The pipeline that shows an effect on a target of `format`, if it was made ahead.
pub(super) fn shown(device: u64, format: MTLPixelFormat, draft: bool) -> Option<Pipeline> {
    let kind = if draft { DRAFT } else { 0 };
    find(device, kind, Some(format))?.pop()
}

/// The draft look's passes, if they were made ahead.
pub(super) fn passes(device: u64) -> Option<Vec<Pipeline>> {
    find(device, DRAFT, None)
}

/// Makes the effects' shaders and pipelines, for both formats a window may have. Call it from a thread that draws nothing,
/// before the first effect is shown; it is done once a process, and a second call returns at once. What cannot be made is
/// left to the frame that needs it, which says why it cannot.
pub fn make_ready() {
    let device = match MetalRenderer::create_device() {
        Ok(device) => device,
        Err(error) => return log::error!("the effects were not made ready: {error}"),
    };
    let id = device.registryID();
    for kind in [0, DRAFT] {
        let of_draft = kind == DRAFT;
        let mut wanted = vec![Some(NARROW_FORMAT), Some(WIDE_FORMAT)];
        wanted.extend(of_draft.then_some(None));
        wanted.retain(|target| find(id, kind, *target).is_none());
        if wanted.is_empty() {
            continue;
        }
        let Ok(library) = library(&device, kind) else {
            continue;
        };
        for target in wanted {
            let made = match target {
                Some(format) => build(&device, &library, format, of_draft).map(|made| vec![made]),
                None => draft::build(&device, &library),
            };
            if let Ok(pipelines) = made {
                all().push(Made {
                    device: id,
                    source: source_of(kind),
                    target,
                    pipelines,
                });
            }
        }
    }
}
