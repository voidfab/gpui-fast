// Modified by Longbridge for gpui-fast.
//! vulpine (FOX9-1ce22e1d): every path is resolved by itself, before the page's pass begins.
//!
//! Upstream rasterizes a batch of paths into one multisampled texture, resolves it and composites it. Paths that
//! overlap are then blended sample by sample before the resolve, and paths of one order are each composited from their
//! own box, so a pixel in two boxes is laid down twice: what a path looked like hung on whether a quad or a glyph
//! happened to part it from its neighbours. Every batch also ended the page's pass and began it again.
//!
//! Here each path gets a place of its own, as large as what is seen of it, in a picture as large as the window. All the
//! pictures are drawn and resolved first, and the page's pass only copies each path from its place, in drawing order,
//! so a path looks the same whatever is drawn near it and no batch parts the pass. A frame whose paths fill more than
//! [`MAX_PICTURES`] pictures parts it once for each further round of them.
//!
//! A path's place is a whole, even number of pixels from where it is seen: the samples and the 2 x 2 blocks its curves
//! take their slopes from are then the same in every place.

use std::{mem, ops::Range, ptr::NonNull};

use anyhow::{Context as _, Result};
use gpui::{
    Background, Bounds, DevicePixels, Path, Point, ScaledPixels, Size, bounds, point, size,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineState, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};

use crate::metal_renderer::{
    InstanceBinding, InstanceBufferWriter, MetalRenderer, build_path_rasterization_pipeline_state,
    build_path_sprite_pipeline_state, new_command_encoder_for_texture,
};

type Encoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;
type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// The most pictures drawn ahead at once: the renderer's own path texture and the ones added to it.
pub(crate) const MAX_PICTURES: usize = 4;
/// An added picture is let go after this many frames that did without it.
const KEPT_FRAMES: u32 = 120;
/// How many of a picture's lowest shelves are tried for a path.
const SHELVES_TRIED: usize = 8;

/// The pipelines and the added pictures, a field of the renderer.
pub(crate) struct PathPictures {
    draw: Pipeline,
    copy: Pipeline,
    pub(crate) added: Added,
}

/// The pictures beside the renderer's own path texture, of its size and format.
#[derive(Default)]
pub(crate) struct Added {
    textures: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// Frames since all of them were needed.
    idle: u32,
}

impl PathPictures {
    pub(crate) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        format: MTLPixelFormat,
        samples: u32,
    ) -> Result<Self> {
        Ok(Self {
            draw: build_path_rasterization_pipeline_state(
                device,
                library,
                "fast_paths",
                "fast_path_vertex",
                "fast_path_fragment",
                format,
                samples,
            )?,
            copy: build_path_sprite_pipeline_state(
                device,
                library,
                "fast_path_copies",
                "fast_path_copy_vertex",
                "fast_path_copy_fragment",
                format,
            )?,
            added: Added::default(),
        })
    }
}

impl Added {
    /// How many there are.
    #[cfg(test)]
    pub(crate) fn count(&self) -> usize {
        self.textures.len()
    }

    /// Makes room for a frame of `pictures` pictures like `own`.
    fn fit(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        own: &ProtocolObject<dyn MTLTexture>,
        pictures: usize,
    ) -> Result<()> {
        if self.textures.first().is_some_and(|texture| {
            texture.width() != own.width()
                || texture.height() != own.height()
                || texture.pixelFormat() != own.pixelFormat()
        }) {
            self.textures.clear();
        }
        let needed = pictures.min(MAX_PICTURES).saturating_sub(1);
        if needed >= self.textures.len() {
            self.idle = 0;
        } else {
            self.idle += 1;
            if self.idle > KEPT_FRAMES {
                self.textures.truncate(needed);
                self.idle = 0;
            }
        }
        while self.textures.len() < needed {
            let descriptor = MTLTextureDescriptor::new();
            // SAFETY: The dimensions are a live texture's own, and this descriptor creates a 2D texture.
            unsafe {
                descriptor.setWidth(own.width());
                descriptor.setHeight(own.height());
            }
            descriptor.setPixelFormat(own.pixelFormat());
            descriptor.setStorageMode(MTLStorageMode::Private);
            descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            self.textures.push(
                device
                    .newTextureWithDescriptor(&descriptor)
                    .context("allocating a path picture")?,
            );
        }
        Ok(())
    }
}

/// `FastPathVertex` in path_pictures.metal.
#[repr(C)]
struct Vertex {
    xy: Point<ScaledPixels>,
    st: Point<f32>,
    path: u32,
}

/// `FastPathPlace` in path_pictures.metal.
#[repr(C)]
struct Place {
    color: Background,
    bounds: Bounds<ScaledPixels>,
    clip: Bounds<ScaledPixels>,
    offset: Point<f32>,
}

/// Where a frame's paths are, in drawing order, and what of it is drawn so far.
#[derive(Default)]
pub(crate) struct Plan {
    /// Each path's picture, counted over all rounds.
    picture_of: Vec<u32>,
    /// Each picture's vertices.
    pictures: Vec<Range<usize>>,
    /// The vertices and the places.
    written: Option<(InstanceBinding, InstanceBinding)>,
    /// The next path to copy.
    next: usize,
    /// The round whose pictures are drawn.
    round: usize,
}

/// The rows of boxes laid in a picture.
#[derive(Default)]
struct Shelves {
    /// Top, height and how far it is filled.
    rows: Vec<[i32; 3]>,
    bottom: i32,
}

/// The first number from `from` that is odd or even as `like` is.
fn even_with(from: i32, like: i32) -> i32 {
    from + ((like - from) & 1)
}

impl Shelves {
    /// A place for a box of `[w, h]` seen at `[x, y]` in a picture of `[wide, tall]`.
    fn place(
        &mut self,
        at: [i32; 2],
        [w, h]: [i32; 2],
        [wide, tall]: [i32; 2],
    ) -> Option<[i32; 2]> {
        let tried = self.rows.len().saturating_sub(SHELVES_TRIED);
        for [top, height, filled] in &mut self.rows[tried..] {
            let (x, y) = (even_with(*filled, at[0]), even_with(*top, at[1]));
            if x + w <= wide && y + h <= *top + *height {
                *filled = x + w;
                return Some([x, y]);
            }
        }
        let (x, y) = (even_with(0, at[0]), even_with(self.bottom, at[1]));
        if x + w > wide || y + h > tall {
            return None;
        }
        // one more, so that a like box a pixel lower fits beside it
        let height = (y + h + 1).min(tall) - self.bottom;
        self.rows.push([self.bottom, height, x + w]);
        self.bottom += height;
        Some([x, y])
    }
}

/// The part of `path` that is seen, and the whole pixels it lies in.
fn seen(
    path: &Path<ScaledPixels>,
    [wide, tall]: [i32; 2],
) -> Option<(Bounds<ScaledPixels>, [i32; 4])> {
    let window = bounds(
        point(ScaledPixels(0.), ScaledPixels(0.)),
        size(ScaledPixels(wide as f32), ScaledPixels(tall as f32)),
    );
    let clip = path.clipped_bounds().intersect(&window);
    // not `<=`: a path of no number is not seen either
    if !(clip.size.width.0 > 0. && clip.size.height.0 > 0.) || path.vertices.is_empty() {
        return None;
    }
    let end = clip.bottom_right();
    let (x, y) = (
        clip.origin.x.0.floor() as i32,
        clip.origin.y.0.floor() as i32,
    );
    let (right, bottom) = (end.x.0.ceil() as i32, end.y.0.ceil() as i32);
    Some((clip, [x, y, right.min(wide) - x, bottom.min(tall) - y]))
}

impl Plan {
    /// Gives each of `paths`, which are in drawing order, its place, and writes them for the GPU. The caller then draws
    /// the first round ([`Self::draw_ahead`]) before the page's pass.
    pub(crate) fn new(
        renderer: &mut MetalRenderer,
        paths: &[&Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport: Size<DevicePixels>,
    ) -> Result<Self> {
        let mut plan = Self::default();
        if paths.is_empty() {
            return Ok(plan);
        }
        // a window's texture can be of another size than its last resize told
        renderer.update_path_intermediate_textures(viewport)?;
        let room = [viewport.width.0, viewport.height.0];
        let mut shelves = Shelves::default();
        let mut places = Vec::with_capacity(paths.len());
        let mut count = 0;
        for path in paths {
            let mut place = Place {
                color: path.color,
                bounds: path.clipped_bounds(),
                clip: Bounds::default(),
                offset: Point::default(),
            };
            if let Some((clip, [x, y, w, h])) = seen(path, room) {
                let mut laid = shelves.place([x, y], [w, h], room);
                if laid.is_none() || plan.pictures.is_empty() {
                    if laid.is_none() {
                        shelves = Shelves::default();
                        laid = shelves.place([x, y], [w, h], room);
                    }
                    plan.pictures.push(count..count);
                }
                // what is seen of a path is never larger than an empty picture
                if let (Some([to_x, to_y]), Some(vertices)) = (laid, plan.pictures.last_mut()) {
                    place.clip = clip;
                    place.offset = point((to_x - x) as f32, (to_y - y) as f32);
                    count += path.vertices.len();
                    vertices.end = count;
                }
            }
            plan.picture_of
                .push(plan.pictures.len().saturating_sub(1) as u32);
            places.push(place);
        }
        if plan.pictures.is_empty() {
            return Ok(plan);
        }
        let vertices = paths
            .iter()
            .zip(&places)
            .enumerate()
            .filter(|(_, (_, place))| place.clip.size.width.0 > 0.)
            .flat_map(|(index, (path, _))| {
                path.vertices.iter().map(move |v| Vertex {
                    xy: v.xy_position,
                    st: v.st_position,
                    path: index as u32,
                })
            });
        let vertices = writer.write_iter(Counted {
            inner: vertices,
            remaining: count,
        })?;
        plan.written = Some((vertices, writer.write(&places)?));
        let own = renderer
            .path_intermediate_texture
            .clone()
            .context("missing path intermediate texture")?;
        let device = renderer.device.clone();
        renderer
            .fast_path_pictures
            .added
            .fit(&device, &own, plan.pictures.len())?;
        Ok(plan)
    }

    /// Draws this round's pictures, each in a pass of its own. No other pass may be open.
    pub(crate) fn draw_ahead(
        &self,
        renderer: &MetalRenderer,
        viewport: Size<DevicePixels>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        let Some((vertices, places)) = &self.written else {
            return Ok(());
        };
        let from = self.round * MAX_PICTURES;
        for (slot, range) in self
            .pictures
            .iter()
            .skip(from)
            .take(MAX_PICTURES)
            .enumerate()
        {
            let picture = picture(renderer, slot)?;
            let descriptor = MTLRenderPassDescriptor::new();
            // SAFETY: Index zero is within the render pass's color attachment array.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
            attachment.setLoadAction(MTLLoadAction::Clear);
            attachment.setClearColor(MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha: 0.,
            });
            if let Some(samples) = &renderer.path_intermediate_msaa_texture {
                attachment.setTexture(Some(samples));
                attachment.setResolveTexture(Some(picture));
                attachment.setStoreAction(MTLStoreAction::MultisampleResolve);
            } else {
                attachment.setTexture(Some(picture));
                attachment.setStoreAction(MTLStoreAction::Store);
            }
            let encoder = commands
                .renderCommandEncoderWithDescriptor(&descriptor)
                .context("creating path picture encoder")?;
            encoder.setRenderPipelineState(&renderer.fast_path_pictures.draw);
            // SAFETY: Both bindings hold this frame's vertices and places at aligned offsets, in the layouts of the
            // shader's structs, and the range lies within the vertices. Metal retains the buffers, `writer.finish`
            // publishes them before submission, and the viewport's bytes are copied from a live value.
            unsafe {
                encoder.setVertexBuffer_offset_atIndex(Some(&vertices.buffer), vertices.offset, 0);
                encoder.setVertexBytes_length_atIndex(
                    NonNull::from(&viewport).cast(),
                    mem::size_of_val(&viewport),
                    1,
                );
                encoder.setVertexBuffer_offset_atIndex(Some(&places.buffer), places.offset, 2);
                encoder.setFragmentBuffer_offset_atIndex(Some(&places.buffer), places.offset, 2);
                encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::Triangle,
                    range.start,
                    range.end - range.start,
                );
            }
            encoder.endEncoding();
        }
        Ok(())
    }

    /// Copies the next `count` paths onto `texture`, in order. Parts the pass only where a round of pictures is used up;
    /// `rebind` then sets up the new encoder. The encoder given is ended when an error is returned.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy(
        &mut self,
        count: usize,
        renderer: &MetalRenderer,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport: Size<DevicePixels>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        mut encoder: Encoder,
        rebind: impl Fn(&ProtocolObject<dyn MTLRenderCommandEncoder>),
    ) -> Result<Encoder> {
        let (mut at, end) = (self.next, self.next + count);
        self.next = end;
        let Some((_, places)) = self.written.clone() else {
            return Ok(encoder);
        };
        while at < end {
            let number = self.picture_of[at];
            let till = at + self.picture_of[at..end].partition_point(|&other| other == number);
            let (round, slot) = (
                number as usize / MAX_PICTURES,
                number as usize % MAX_PICTURES,
            );
            if round != self.round {
                encoder.endEncoding();
                self.round = round;
                self.draw_ahead(renderer, viewport, commands)?;
                encoder = new_command_encoder_for_texture(commands, texture, viewport, None)?;
                rebind(&encoder);
            }
            let picture = match picture(renderer, slot) {
                Ok(picture) => picture,
                Err(error) => {
                    encoder.endEncoding();
                    return Err(error);
                }
            };
            encoder.setRenderPipelineState(&renderer.fast_path_pictures.copy);
            // SAFETY: The draw uses six unit vertices and the places `at..till`, all written at this aligned binding in
            // the shader's layout. The passes that write the picture come before this one, and Metal tracks it.
            unsafe {
                encoder.setVertexBuffer_offset_atIndex(Some(&renderer.unit_vertices), 0, 0);
                encoder.setVertexBytes_length_atIndex(
                    NonNull::from(&viewport).cast(),
                    mem::size_of_val(&viewport),
                    1,
                );
                encoder.setVertexBuffer_offset_atIndex(Some(&places.buffer), places.offset, 2);
                encoder.setFragmentTexture_atIndex(Some(picture), 0);
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::Triangle,
                    0,
                    6,
                    till - at,
                    at,
                );
            }
            at = till;
        }
        Ok(encoder)
    }
}

/// The picture in `slot` of a round.
fn picture(renderer: &MetalRenderer, slot: usize) -> Result<&ProtocolObject<dyn MTLTexture>> {
    match slot.checked_sub(1) {
        None => renderer.path_intermediate_texture.as_deref(),
        Some(added) => renderer
            .fast_path_pictures
            .added
            .textures
            .get(added)
            .map(|texture| &**texture),
    }
    .context("missing path picture")
}

/// An iterator whose length is known ahead, which `write_iter` needs to reserve its slots.
struct Counted<I> {
    inner: I,
    remaining: usize,
}

impl<I: Iterator> Iterator for Counted<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        let item = self.inner.next()?;
        self.remaining = self.remaining.saturating_sub(1);
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<I: Iterator> ExactSizeIterator for Counted<I> {}

#[cfg(test)]
mod tests {
    use super::Shelves;

    /// The sides of the squares and where they are seen, laid in as many pictures as they take.
    fn laid(boxes: &[[i32; 4]], room: [i32; 2]) -> Vec<Vec<[i32; 4]>> {
        let mut shelves = Shelves::default();
        let mut pictures = vec![Vec::new()];
        for &[x, y, w, h] in boxes {
            let place = shelves.place([x, y], [w, h], room).unwrap_or_else(|| {
                shelves = Shelves::default();
                pictures.push(Vec::new());
                shelves
                    .place([x, y], [w, h], room)
                    .expect("an empty picture holds what the window shows")
            });
            assert_eq!(
                [(place[0] - x) & 1, (place[1] - y) & 1],
                [0, 0],
                "moved by even pixels"
            );
            assert!(place[0] >= 0 && place[1] >= 0);
            assert!(place[0] + w <= room[0] && place[1] + h <= room[1]);
            pictures
                .last_mut()
                .expect("a picture")
                .push([place[0], place[1], w, h]);
        }
        for picture in &pictures {
            for (index, a) in picture.iter().enumerate() {
                for b in &picture[..index] {
                    assert!(
                        a[0] + a[2] <= b[0]
                            || b[0] + b[2] <= a[0]
                            || a[1] + a[3] <= b[1]
                            || b[1] + b[3] <= a[1],
                        "{a:?} lies on {b:?}"
                    );
                }
            }
        }
        pictures
    }

    #[test]
    fn two_thousand_small_paths_take_one_picture() {
        let boxes: Vec<_> = (0..2000)
            .map(|i| [(i % 60) * 41, (i / 60) * 37, 21 + i % 19, 13 + i % 23])
            .collect();
        assert_eq!(laid(&boxes, [2560, 1600]).len(), 1);
    }

    #[test]
    fn a_path_as_large_as_the_window_takes_a_picture() {
        let boxes = [
            [0, 0, 255, 127],
            [1, 1, 254, 126],
            [3, 5, 9, 9],
            [0, 0, 255, 127],
        ];
        assert_eq!(laid(&boxes, [255, 127]).len(), 4);
    }

    #[test]
    fn paths_of_every_size_lie_apart() {
        let mut seed = 7u32;
        let mut next = |most: i32| {
            seed = seed.wrapping_mul(48_271) % 0x7fff_ffff;
            seed as i32 % most
        };
        let boxes: Vec<_> = (0..600)
            .map(|_| {
                let (x, y) = (next(500), next(300));
                [x, y, 1 + next(511 - x), 1 + next(311 - y)]
            })
            .collect();
        laid(&boxes, [511, 311]);
    }
}
