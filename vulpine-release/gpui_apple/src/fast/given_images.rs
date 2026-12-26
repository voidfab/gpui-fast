// Modified by Longbridge for gpui-fast.
// vulpine (HFX55, FOX9-d896015b), not upstream: a picture's pixels put on the GPU ahead, once for every window.
//! Each window has a sprite atlas of its own, and the frame that first draws a picture there puts its pixels into it: for a
//! picture of a window's size some 20 MB and 3 ms of the window's thread, in every window again. [`give`] puts them into a
//! texture from whichever thread calls it, and each atlas then takes that texture as one of its own in place of an upload.
//!
//! The texture is of the picture's size exactly, so an atlas has no room left in it and nothing is ever written there
//! again: windows share it without knowing. Each atlas counts its own tile. A window that closes or drops the picture lets
//! go of its hold and leaves the others'.
//!
//! What frees it: from the first window that takes it the windows alone hold it, so it goes with the last of them that
//! closes or drops the picture, though the app keeps the picture itself. One no window has taken yet is held here. It goes
//! when a window drops the picture; or, once the app has let go of the picture, the next time a picture is given, dropped
//! or first drawn.

use std::borrow::Cow;
use std::ptr::NonNull;
use std::sync::{Arc, Weak};

use gpui::{
    AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTile, DevicePixels, RenderImage,
    RenderImageParams, Size,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLDevice, MTLGPUFamily, MTLOrigin, MTLPixelFormat, MTLRegion, MTLSize, MTLStorageMode,
    MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use parking_lot::Mutex;

use crate::metal_atlas::{MetalAtlasTexture, MetalAtlasTextures, size_to_etagere};
use crate::metal_renderer::MetalRenderer;

/// An atlas texture's least and greatest side. A picture under the least on either side shares a texture with others, so it
/// is left to the frame that draws it; so is one over the greatest, which no texture holds.
const SIDES: std::ops::RangeInclusive<i32> = 1024..=16384;

/// A picture's texture on its way into an atlas.
pub(crate) type Adopting = Option<(Held, Size<DevicePixels>)>;

/// A picture's texture, counted: an atlas that took it holds one.
pub(crate) type Held = Arc<Texture>;

pub(crate) struct Texture(Retained<ProtocolObject<dyn MTLTexture>>);

#[cfg(test)]
impl Drop for Texture {
    fn drop(&mut self) {
        tests::texture_goes();
    }
}

// SAFETY: Metal's objects may be used from any thread; objc2-metal leaves a texture unmarked because its contents may be
// written from two at once. This one's are written before it is put here and never again.
unsafe impl Send for Texture {}
// SAFETY: as above.
unsafe impl Sync for Texture {}

/// Who keeps it: this module until a window takes it, then the windows.
enum Kept {
    Here(Held),
    ByWindows(Weak<Texture>),
}

struct Given {
    of: Weak<RenderImage>,
    key: RenderImageParams,
    /// The registry id of the device it is on.
    device: u64,
    kept: Kept,
}

impl Given {
    fn is_there(&self) -> bool {
        let held = match &self.kept {
            Kept::Here(_) => true,
            Kept::ByWindows(texture) => texture.strong_count() > 0,
        };
        held && self.of.strong_count() > 0
    }
}

static GIVEN: Mutex<Vec<Given>> = Mutex::new(Vec::new());

/// Does `work` on what is given once what `keeps` turns down is out. A window's frame may come for the lock at any time, so
/// a texture that goes, some megabytes the driver takes back, goes after the lock is let go.
fn with<T>(keeps: impl Fn(&Given) -> bool, work: impl FnOnce(&mut Vec<Given>) -> T) -> T {
    let _gone: Vec<Given>;
    let mut given = GIVEN.lock();
    #[cfg(test)]
    let _held = tests::LockHeld::enter();
    // declared before the lock, so dropped after it
    _gone = given.extract_if(.., |g| !keeps(g)).collect();
    work(&mut given)
}

/// Puts the pixels of `image` on the GPU now, from whichever thread this is, so that no window's frame has to: each window
/// that draws it from here on takes the one texture. A picture less than 1024 pixels wide or high is left as it is.
pub fn give(image: &Arc<RenderImage>) {
    let device = match MetalRenderer::create_device() {
        Ok(device) => device,
        Err(error) => return log::error!("a picture could not be given ahead: {error}"),
    };
    let id = device.registryID();
    for frame_index in 0..image.frame_count() {
        let key = RenderImageParams {
            image_id: image.id,
            frame_index,
        };
        if is_given(&key, id) {
            continue;
        }
        // what cannot be put there ahead is left to the frame that draws it, which says why it cannot
        let Some(texture) = uploaded(&device, image, frame_index) else {
            continue;
        };
        let texture = Given {
            of: Arc::downgrade(image),
            key,
            device: id,
            kept: Kept::Here(Arc::new(texture)),
        };
        with(Given::is_there, |given| given.push(texture));
    }
}

fn is_given(key: &RenderImageParams, device: u64) -> bool {
    with(Given::is_there, |given| {
        given.iter().any(|g| g.device == device && g.key == *key)
    })
}

/// The texture for a window, which holds it from here on.
fn take(key: &RenderImageParams, device: u64) -> Option<Held> {
    with(Given::is_there, |given| {
        let found = given
            .iter_mut()
            .find(|g| g.device == device && g.key == *key)?;
        let texture = match &found.kept {
            Kept::Here(texture) => texture.clone(),
            Kept::ByWindows(texture) => texture.upgrade()?,
        };
        found.kept = Kept::ByWindows(Arc::downgrade(&texture));
        Some(texture)
    })
}

/// A frame of `image` in a texture of its size, as an atlas would make it.
fn uploaded(
    device: &ProtocolObject<dyn MTLDevice>,
    image: &RenderImage,
    frame_index: usize,
) -> Option<Texture> {
    let size = image.size(frame_index);
    let sides = [size.width.0, size.height.0];
    if !sides.iter().all(|side| SIDES.contains(side)) {
        return None;
    }
    #[cfg(test)]
    tests::uploading();
    let [width, height] = sides.map(|side| side as usize);
    let bytes = image.as_bytes(frame_index)?;
    if bytes.len() < width * height * 4 {
        return None;
    }
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: both sides are within an atlas texture's.
    unsafe {
        descriptor.setWidth(width);
        descriptor.setHeight(height);
    }
    descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    descriptor.setUsage(MTLTextureUsage::ShaderRead);
    let shared = cfg!(target_os = "ios") || device.supportsFamily(MTLGPUFamily::Apple1);
    descriptor.setStorageMode(if shared {
        MTLStorageMode::Shared
    } else {
        MTLStorageMode::Managed
    });
    let texture = device.newTextureWithDescriptor(&descriptor)?;
    let whole = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width,
            height,
            depth: 1,
        },
    };
    // SAFETY: `bytes` covers every row of the region, which is the new texture's whole, and lives through the copy.
    unsafe {
        texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            whole,
            0,
            NonNull::from(bytes).cast(),
            width * 4,
        );
    }
    Some(Texture(texture))
}

/// The tile of a picture given ahead that this atlas does not have yet; None leaves the atlas to do as it does.
pub(crate) fn adopt(
    state: &mut AtlasState<MetalAtlasTextures>,
    key: &AtlasKey,
) -> Option<AtlasTile> {
    let AtlasKey::Image(image) = key else {
        return None;
    };
    if state.contains(key) {
        return None;
    }
    let texture = take(image, state.backend.device.registryID())?;
    let size = Size {
        width: DevicePixels(texture.0.width() as i32),
        height: DevicePixels(texture.0.height() as i32),
    };
    state.backend.fast_given = Some((texture, size));
    let tile = state.get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Borrowed(&[])))));
    tile.ok().flatten()
}

/// Puts the texture being adopted among the atlas's own, its one tile the whole of it.
pub(crate) fn insert(atlas: &mut MetalAtlasTextures) -> Option<AtlasTile> {
    let (held, size) = atlas.fast_given.take()?;
    let list = &mut atlas.polychrome_textures;
    let index = list.free_list.pop().unwrap_or_else(|| {
        list.textures.push(None);
        list.textures.len() - 1
    });
    let texture = list.textures[index].insert(MetalAtlasTexture {
        id: AtlasTextureId {
            index: index as u32,
            kind: AtlasTextureKind::Polychrome,
        },
        allocator: etagere::BucketedAtlasAllocator::new(size_to_etagere(size)),
        metal_texture: held.0.clone(),
        live_atlas_keys: 0,
        _fast_given: Some(held),
    });
    let tile = texture.allocate(size);
    debug_assert!(tile.is_some(), "an empty texture has room for its own size");
    tile
}

/// A window dropped the picture: the windows that have it keep it, and one that comes after uploads it itself.
pub(crate) fn forget(key: &AtlasKey) {
    if let AtlasKey::Image(image) = key {
        with(|g| g.key != *image, |_| ());
    }
}

#[cfg(test)]
#[path = "given_images_tests.rs"]
mod tests;
