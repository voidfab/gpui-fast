// Modified by Longbridge for gpui-fast.
//! Everything gpui-fast adds to the Metal renderer and text system lives under
//! this module.
//!
//! The rest of this crate is kept as close to upstream GPUI (Zed's
//! `crates/gpui_apple`) as possible, so that pulling in upstream changes stays
//! a matter of merging rather than of rewriting. Upstream files only *call
//! into* this module: a field holding this module's state, a line forwarding a
//! call to it. The logic itself — data structures, algorithms, bookkeeping,
//! tests — is written here, one file per topic.

#[cfg(feature = "font-kit")]
pub(crate) mod color_bitmap_fonts;
// vulpine (FOX9-a010dd): backdrop blur, frosted glass over what the frame drew so far.
pub(crate) mod backdrop;
pub(crate) mod composition;
// vulpine (FOX9-cb9e18): continuous (superellipse) corners, read back.
#[cfg(test)]
mod continuous_tests;
pub(crate) mod dynamic_textures;
#[cfg(feature = "font-kit")]
pub(crate) mod font_fallbacks;
#[cfg(feature = "font-kit")]
pub(crate) mod font_traits;
// vulpine (HFX55, FOX9-d896015b): a picture's pixels put on the GPU ahead, once for every window.
pub(crate) mod given_images;
pub(crate) mod layers;
// vulpine (FOX9-1ce22e1d): paths drawn together against the same paths drawn one at a time, read back.
#[cfg(test)]
mod path_batch_tests;
// vulpine (FOX9-1ce22e1d): every path resolved by itself, before the page's pass.
pub(crate) mod path_pictures;
pub(crate) mod paths;
pub(crate) mod rounded_clip;
#[cfg(feature = "vulpine-effect")]
pub(crate) mod shader_effect;
#[cfg(feature = "font-kit")]
pub(crate) mod text_system;
#[cfg(all(test, feature = "font-kit"))]
mod truncation_tests;
