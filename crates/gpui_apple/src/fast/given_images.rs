// vulpine (HFX55, FOX9-d896015b), not upstream: a picture's pixels put on the GPU ahead, once for every window.
//! Each window has a sprite atlas of its own, and the frame that first draws a picture there puts its pixels into it: for a
//! picture of a window's size some 20 MB and 3 ms of the window's thread, in every window again. [`give`] puts them into a
//! texture from whichever thread calls it, and each atlas then takes that texture as one of its own in place of an upload.
//!
//! The texture is of the picture's size exactly, so an atlas has no room left in it and nothing is ever written there
//! again: windows share it without knowing. Each atlas counts its own tile. A window that closes or drops the picture lets
//! go of its hold and leaves the others'. This module's hold ends when a window drops the picture, or with the picture.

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
pub(crate) type Adopting = Option<(Texture, Size<DevicePixels>)>;

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

struct Given {
    of: Weak<RenderImage>,
    key: RenderImageParams,
    /// The registry id of the device it is on.
    device: u64,
    texture: Texture,
}

// SAFETY: Metal's objects may be used from any thread; objc2-metal leaves a texture unmarked because its contents may be
// written from two at once. This one's are written before it is put here and never again.
unsafe impl Send for Given {}

static GIVEN: Mutex<Vec<Given>> = Mutex::new(Vec::new());

/// Puts the pixels of `image` on the GPU now, from whichever thread this is, so that no window's frame has to: each window
/// that draws it from here on takes the one texture. A picture less than 1024 pixels wide or high is left as it is.
pub fn give(image: &Arc<RenderImage>) {
    if true {
        return; // RED
    }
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
        if find(&key, id).is_some() {
            continue;
        }
        // what cannot be put there ahead is left to the frame that draws it, which says why it cannot
        let Some(texture) = uploaded(&device, image, frame_index) else {
            continue;
        };
        GIVEN.lock().push(Given {
            of: Arc::downgrade(image),
            key,
            device: id,
            texture,
        });
    }
}

fn find(key: &RenderImageParams, device: u64) -> Option<Texture> {
    let mut given = GIVEN.lock();
    given.retain(|g| g.of.strong_count() > 0);
    let found = given.iter().find(|g| g.device == device && g.key == *key);
    found.map(|g| g.texture.clone())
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
    Some(texture)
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
    let texture = find(image, state.backend.device.registryID())?;
    let size = Size {
        width: DevicePixels(texture.width() as i32),
        height: DevicePixels(texture.height() as i32),
    };
    state.backend.fast_given = Some((texture, size));
    let tile = state.get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Borrowed(&[])))));
    tile.ok().flatten()
}

/// Puts the texture being adopted among the atlas's own, its one tile the whole of it.
pub(crate) fn insert(atlas: &mut MetalAtlasTextures) -> Option<AtlasTile> {
    let (metal_texture, size) = atlas.fast_given.take()?;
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
        metal_texture,
        live_atlas_keys: 0,
    });
    let tile = texture.allocate(size);
    debug_assert!(tile.is_some(), "an empty texture has room for its own size");
    tile
}

/// A window dropped the picture: the windows that have it keep it, and one that comes after uploads it itself.
pub(crate) fn forget(key: &AtlasKey) {
    if let AtlasKey::Image(image) = key {
        GIVEN.lock().retain(|g| g.key != *image);
    }
}

#[cfg(test)]
#[path = "given_images_tests.rs"]
mod tests;
