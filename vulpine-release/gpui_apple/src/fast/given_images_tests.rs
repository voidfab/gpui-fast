// Modified by Longbridge for gpui-fast.
//! Two windows' renderers, each with its own atlas, and a picture put on the GPU from another thread.

use std::borrow::Cow;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use anyhow::Result;
use gpui::{
    AtlasKey, AtlasTile, Bounds, ContentMask, DevicePixels, PlatformAtlas as _, PolychromeSprite,
    RenderImage, RenderImageParams, ScaledPixels, Scene, point, size,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::MTLTexture;

use super::{GIVEN, Kept, give};
use crate::metal_renderer::MetalRenderer;

thread_local! {
    static LOCKED: Cell<bool> = const { Cell::new(false) };
    /// Textures that went on this thread: in all, and while it held the lock.
    static WENT: Cell<[usize; 2]> = const { Cell::new([0; 2]) };
    /// The next picture this thread puts there: says it is about to, and waits to go on.
    static STOPS: Cell<Option<(Sender<()>, Receiver<()>)>> = const { Cell::new(None) };
}

/// This thread has the lock on what is given.
pub(super) struct LockHeld;

impl LockHeld {
    pub(super) fn enter() -> LockHeld {
        LOCKED.set(true);
        LockHeld
    }
}

impl Drop for LockHeld {
    fn drop(&mut self) {
        LOCKED.set(false);
    }
}

pub(super) fn texture_goes() {
    let [all, locked] = WENT.get();
    WENT.set([all + 1, locked + usize::from(LOCKED.get())]);
}

pub(super) fn uploading() {
    if let Some((reached, go)) = STOPS.take() {
        reached.send(()).expect("the test waits");
        let _ = go.recv();
    }
}

const SIDES: [u32; 2] = [1100, 1030];

/// A picture whose every pixel tells its place.
fn picture([width, height]: [u32; 2]) -> Arc<RenderImage> {
    let pixels = image::RgbaImage::from_fn(width, height, |x, y| {
        image::Rgba([x as u8, y as u8, (x / 256 + y / 256 * 16) as u8, 255])
    });
    Arc::new(RenderImage::new([image::Frame::new(pixels)]))
}

fn key(image: &RenderImage) -> RenderImageParams {
    RenderImageParams {
        image_id: image.id,
        frame_index: 0,
    }
}

/// `image`'s tile in the window's atlas, as `paint_image` asks for it, and whether its pixels were put there for it.
fn drawn(window: &MetalRenderer, image: &RenderImage) -> Result<(AtlasTile, bool)> {
    let mut uploads = false;
    let tile =
        window
            .sprite_atlas()
            .get_or_insert_with(AtlasKey::Image(key(image)), &mut || {
                uploads = true;
                let bytes = image.as_bytes(0).expect("one frame");
                Ok(Some((image.size(0), Cow::Borrowed(bytes))))
            })?;
    Ok((tile.expect("a tile"), uploads))
}

fn texture(window: &MetalRenderer, tile: AtlasTile) -> Retained<ProtocolObject<dyn MTLTexture>> {
    let texture = window.sprite_atlas().metal_texture(tile.texture_id);
    texture.expect("the tile's texture")
}

/// A frame that shows the picture whole, half a pixel off, so its edges and its neighbours are sampled too.
fn frame(window: &mut MetalRenderer, tile: AtlasTile) -> Result<image::RgbaImage> {
    let [width, height] = SIDES.map(|side| side as f32);
    let bounds = Bounds::new(
        point(ScaledPixels::from(8.5), ScaledPixels::from(8.5)),
        size(ScaledPixels::from(width), ScaledPixels::from(height)),
    );
    let mut scene = Scene::default();
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        grayscale: false.into(),
        opacity: 1.0,
        bounds,
        content_mask: ContentMask { bounds },
        corner_radii: Default::default(),
        corner_smoothing: 0.0,
        smoothing_pad: 0,
        tile,
    });
    scene.finish();
    window.render_scene_to_image(&scene, size(DevicePixels(1120), DevicePixels(1050)))
}

fn given_now(image: &RenderImage) -> bool {
    GIVEN
        .lock()
        .iter()
        .any(|g| g.is_there() && g.key == key(image))
}

fn give_elsewhere(image: &Arc<RenderImage>) {
    let image = image.clone();
    let gives = std::thread::spawn(move || give(&image));
    gives.join().expect("given");
}

/// Two windows draw a picture given ahead: neither uploads it, both have the one texture, and it looks as it does in a
/// window that uploaded it.
#[test]
fn a_picture_given_ahead_is_on_the_gpu_once_for_two_windows() -> Result<()> {
    let image = picture(SIDES);
    let mut uploading = MetalRenderer::new_headless(Default::default())?;
    let (tile, uploaded) = drawn(&uploading, &image)?;
    assert!(uploaded, "nobody gave it");
    let want = frame(&mut uploading, tile)?;

    give_elsewhere(&image);
    let mut windows = [(); 2].map(|()| MetalRenderer::new_headless(Default::default()));
    let mut textures = vec![];
    for window in &mut windows {
        let window = window.as_mut().expect("a renderer");
        let (tile, uploaded) = drawn(window, &image)?;
        assert!(!uploaded, "a window put it on the GPU again");
        assert!(frame(window, tile)? == want, "it looks another way");
        assert_eq!(drawn(window, &image)?.0, tile);
        // nothing else goes into the texture the windows share
        let (other, _) = drawn(window, &picture([64, 64]))?;
        assert_ne!(other.texture_id, tile.texture_id);
        textures.push(texture(window, tile));
    }
    assert_eq!(
        Retained::as_ptr(&textures[0]),
        Retained::as_ptr(&textures[1])
    );
    Ok(())
}

/// A window that closes, or drops the picture, leaves it to the other; the last hold but the windows' goes with the drop.
#[test]
fn a_window_that_closes_or_drops_the_picture_leaves_the_others() -> Result<()> {
    let image = picture(SIDES);
    give_elsewhere(&image);
    let window = || MetalRenderer::new_headless(Default::default());
    let (closes, drops, mut stays) = (window()?, window()?, window()?);
    let mut tiles = vec![];
    for window in [&closes, &drops, &stays] {
        let (tile, uploaded) = drawn(window, &image)?;
        assert!(!uploaded);
        tiles.push(tile);
    }
    let before = frame(&mut stays, tiles[2])?;
    drop(closes);
    assert!(given_now(&image), "a window that comes next has it still");
    drops.sprite_atlas().remove(&AtlasKey::Image(key(&image)));
    assert!(!given_now(&image), "dropped");
    assert!(
        drops
            .sprite_atlas()
            .metal_texture(tiles[1].texture_id)
            .is_none()
    );
    assert!(frame(&mut stays, tiles[2])? == before);
    // shown again after the drop: that window uploads it, as it would any
    assert!(drawn(&drops, &image)?.1);
    Ok(())
}

/// The last window that shows it closes, and it is off the GPU, though the app has the picture still.
#[test]
fn the_last_window_that_closes_frees_a_picture_given_ahead() -> Result<()> {
    let image = picture(SIDES);
    give_elsewhere(&image);
    let window = || MetalRenderer::new_headless(Default::default());
    let (first, last) = (window()?, window()?);
    for window in [&first, &last] {
        assert!(!drawn(window, &image)?.1);
    }
    let texture = {
        let given = GIVEN.lock();
        let given = given.iter().find(|g| g.key == key(&image));
        match &given.expect("given").kept {
            Kept::Here(_) => panic!("held beside the windows that have it"),
            Kept::ByWindows(texture) => texture.clone(),
        }
    };
    drop(first);
    assert_eq!(texture.strong_count(), 1, "the last window's hold");
    drop(last);
    assert_eq!(texture.strong_count(), 0);
    assert!(!given_now(&image));
    // a window that opens after it uploads it, as it would any
    assert!(drawn(&window()?, &image)?.1);
    Ok(())
}

/// A small picture shares a texture with others, so it is not given; a picture nobody has any more is let go.
#[test]
fn a_small_picture_is_left_and_a_dead_one_let_go() -> Result<()> {
    let small = picture([1100, 64]);
    give(&small);
    assert!(!given_now(&small));
    let window = MetalRenderer::new_headless(Default::default())?;
    assert!(drawn(&window, &small)?.1);

    let image = picture(SIDES);
    give(&image);
    assert!(given_now(&image));
    let dead = key(&image);
    drop(image);
    give(&small);
    assert!(!GIVEN.lock().iter().any(|g| g.key == dead));
    Ok(())
}

/// A texture goes after the lock is let go: a window that draws its first picture meanwhile does not wait for the driver.
#[test]
fn no_texture_goes_while_the_lock_is_held() -> Result<()> {
    WENT.set([0; 2]);
    // the app lets go of one nobody drew, and the next give finds it
    let image = picture(SIDES);
    give(&image);
    let dead = key(&image);
    drop(image);
    give(&picture([64, 64]));
    give(&picture(SIDES));
    // a window drops one no window has taken
    let image = picture(SIDES);
    give(&image);
    let window = MetalRenderer::new_headless(Default::default())?;
    window.sprite_atlas().remove(&AtlasKey::Image(key(&image)));
    assert!(!given_now(&image));
    assert!(!GIVEN.lock().iter().any(|g| g.key == dead));
    let [all, locked] = WENT.get();
    assert!(all >= 1, "none went on this thread");
    assert_eq!(locked, 0, "of {all}");
    Ok(())
}

/// While another thread is in the middle of giving a picture, a window draws that one and any other, and never waits.
#[test]
fn a_window_does_not_wait_for_a_picture_being_given() {
    let image = picture(SIDES);
    let ((reached, stopped), (go, goes)) = (channel(), channel());
    let giving = image.clone();
    let gives = std::thread::spawn(move || {
        STOPS.set(Some((reached, goes)));
        give(&giving);
    });
    stopped.recv().expect("it began");
    let (done, drawn_there) = channel();
    std::thread::spawn(move || {
        let both = || -> Result<[bool; 2]> {
            let window = MetalRenderer::new_headless(Default::default())?;
            let other = picture(SIDES);
            let uploaded = [drawn(&window, &image)?.1, drawn(&window, &other)?.1];
            window.sprite_atlas().remove(&AtlasKey::Image(key(&other)));
            Ok(uploaded)
        };
        let _ = done.send(both());
    });
    let uploaded = drawn_there.recv_timeout(Duration::from_secs(30));
    let uploaded = uploaded.expect("the window waits for the other thread");
    assert_eq!(uploaded.expect("drawn"), [true; 2]);
    go.send(()).expect("it stands there still");
    gives.join().expect("given");
}
