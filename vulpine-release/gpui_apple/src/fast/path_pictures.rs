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
//! What is seen of a line's path is mostly empty: a hairline round a page is as large as the page. So a large path is cut
//! into the runs of [`CELL`]s its triangles reach, each with a place of its own, unless they fill most of its box.
//!
//! A place is a whole, even number of pixels from where the path is seen: the samples and the 2 x 2 blocks its curves
//! take their slopes from are then the same in every place. Its corners are put on the chip's own steps before they are
//! moved, and a mask cuts it sample by sample and not by new corners (FOX9-e16a16a6): so its edges are the same whole, in
//! parts and half hidden. See the shaders.

use std::{mem, ops::Range, ptr::NonNull};

use anyhow::{Context as _, Result};
use gpui::{
    Background, Bounds, DevicePixels, Path, Point, ScaledPixels, Size, bounds, point, size,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineState, MTLScissorRect, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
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
/// The side of a cell of the window, px.
const CELL: i32 = 64;
/// A path is not cut where its cells hold more than this share of its box.
const FULL: f32 = 0.75;
/// A path that is not cut and reaches this many px out of what is seen of it is drawn by itself, within its place alone:
/// what lies outside would be worked out for every pixel there and thrown away.
const SPILL: f32 = (CELL * CELL) as f32;
/// How many of a picture's lowest shelves are tried for a path.
const SHELVES_TRIED: usize = 8;

/// The pipelines and the added pictures, a field of the renderer.
pub(crate) struct PathPictures {
    draw: Pipeline,
    copy: Pipeline,
    pub(crate) added: Added,
    cut: Cut,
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
            cut: Cut::default(),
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
    place: u32,
}

/// `FastPathLook` in path_pictures.metal.
#[repr(C)]
struct Look {
    color: Background,
    bounds: Bounds<ScaledPixels>,
}

/// `FastPathPlace` in path_pictures.metal.
#[repr(C)]
struct Place {
    seen: Bounds<ScaledPixels>,
    within: [f32; 4],
    offset: Point<f32>,
    path: u32,
}

/// Where a frame's paths are, in drawing order, and what of it is drawn so far.
#[derive(Default)]
pub(crate) struct Plan {
    /// Each path's first place, and the end of the last one's.
    first: Vec<u32>,
    /// Each place's picture, counted over all rounds.
    picture_of: Vec<u32>,
    /// What is drawn, picture by picture.
    draws: Vec<Draw>,
    /// How many pictures, over all rounds.
    pictures: usize,
    written: Option<Written>,
    /// The next path to copy.
    next: usize,
    /// The round whose pictures are drawn.
    round: usize,
}

/// Vertices drawn at once into one picture.
struct Draw {
    picture: usize,
    vertices: Range<usize>,
    /// Nothing is drawn outside this box `[x, y, w, h]` of the picture. None: all of it is free.
    only: Option<[i32; 4]>,
}

/// What a plan wrote for the GPU.
#[derive(Clone)]
struct Written {
    vertices: InstanceBinding,
    places: InstanceBinding,
    looks: InstanceBinding,
}

/// The rows of boxes laid in a picture.
#[derive(Default)]
struct Shelves {
    /// Top, height and how far it is filled.
    rows: Vec<[i32; 3]>,
    bottom: i32,
}

/// By what a path of this size is moved. The place on a curve that a pixel is given hangs in its last bits on where in the
/// picture the pixel lies, which can turn a curve's soft edge by 1 of 255: a large path moves by whole cells, which kept it
/// the same wherever it was tried, a small one by the 2 px its samples and slopes need.
fn step(w: i32, h: i32) -> i32 {
    if w.max(h) > CELL { CELL } else { 2 }
}

/// The first number from `from` that lies whole `step`s from `like`.
fn in_step(from: i32, like: i32, step: i32) -> i32 {
    from + (like - from).rem_euclid(step)
}

/// The part of `clip`, which lies in the pixels `whole`, that lies in `part`, and its pixels.
fn part_of(
    clip: Bounds<ScaledPixels>,
    whole: [i32; 4],
    part: [i32; 4],
) -> (Bounds<ScaledPixels>, [i32; 4]) {
    let corner = |v: [i32; 4]| [v[0], v[1], v[0] + v[2], v[1] + v[3]];
    let (a, b) = (corner(whole), corner(part));
    let [x, y, right, bottom] = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    let pixels = bounds(
        point(ScaledPixels(x as f32), ScaledPixels(y as f32)),
        size(
            ScaledPixels((right - x) as f32),
            ScaledPixels((bottom - y) as f32),
        ),
    );
    (clip.intersect(&pixels), [x, y, right - x, bottom - y])
}

impl Shelves {
    /// A place for a box of `[w, h]` seen at `[x, y]` in a picture of `[wide, tall]`, whole `step`s from there.
    fn place(
        &mut self,
        at: [i32; 2],
        [w, h]: [i32; 2],
        [wide, tall]: [i32; 2],
        step: i32,
    ) -> Option<[i32; 2]> {
        let tried = self.rows.len().saturating_sub(SHELVES_TRIED);
        for [top, height, filled] in &mut self.rows[tried..] {
            let (x, y) = (in_step(*filled, at[0], step), in_step(*top, at[1], step));
            if x + w <= wide && y + h <= *top + *height {
                *filled = x + w;
                return Some([x, y]);
            }
        }
        let (x, y) = (in_step(0, at[0], step), in_step(self.bottom, at[1], step));
        if x + w > wide || y + h > tall {
            return None;
        }
        // even, so that the next row starts where an even box does
        let height = (((y + h - self.bottom) + 1) & !1).min(tall - self.bottom);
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

/// Whether `path` reaches so far out of the box `[x, y, w, h]` it is seen in that it is worth a draw of its own.
fn spills(path: &Path<ScaledPixels>, [_, _, w, h]: [i32; 4]) -> bool {
    path.bounds.size.width.0 * path.bounds.size.height.0 - (w * h) as f32 > SPILL
}

/// The rows and columns of cells one path's triangles reach, kept between frames.
#[derive(Default)]
struct Cut {
    /// The first cell row.
    top: i32,
    /// Each row's reached cells, a bit each, and the count of runs in the rows above it.
    rows: Vec<(u128, u32)>,
    runs: u32,
    vertices: Vec<Vertex>,
}

/// Calls `reach` with each cell row a triangle reaches within `[from x, from y, to x, to y]` and its first and last
/// column there.
fn cells(
    corners: [Point<ScaledPixels>; 3],
    [low_x, low_y, high_x, high_y]: [f32; 4],
    mut reach: impl FnMut(i32, i32, i32),
) {
    // the rasterizer moves a corner by less than this
    const SLACK: f32 = 1. / 64.;
    let side = CELL as f32;
    let [a, b, c] = corners.map(|corner| (corner.x.0, corner.y.0));
    let span = |(a, b, c): (f32, f32, f32)| (a.min(b).min(c) - SLACK, a.max(b).max(c) + SLACK);
    let (left, right) = span((a.0, b.0, c.0));
    let (top, bottom) = span((a.1, b.1, c.1));
    let (left, right) = (left.max(low_x), right.min(high_x));
    let (top, bottom) = (top.max(low_y), bottom.min(high_y));
    // not `>=`: a triangle of no number reaches nothing
    if !(left < right && top < bottom) {
        return;
    }
    let column = |x: f32| (x / side) as i32;
    // the far edge itself belongs to the cell before it
    let last = |x: f32| ((x / side).ceil() as i32 - 1).max(0);
    let (rows, columns) = (column(top)..=last(bottom), (column(left), last(right)));
    if rows.start() == rows.end() || columns.0 == columns.1 {
        for row in rows {
            reach(row, columns.0, columns.1);
        }
        return;
    }
    for row in rows {
        // how far the triangle reaches within this row
        let (from, to) = (row as f32 * side - SLACK, (row + 1) as f32 * side + SLACK);
        let (mut least, mut most) = (f32::MAX, f32::MIN);
        for (p, q) in [(a, b), (b, c), (c, a)] {
            let (p, q) = if p.1 <= q.1 { (p, q) } else { (q, p) };
            if q.1 < from || p.1 > to {
                continue;
            }
            let at = |y: f32| {
                if q.1 <= p.1 {
                    return p.0;
                }
                p.0 + (q.0 - p.0) * ((y - p.1) / (q.1 - p.1)).clamp(0., 1.)
            };
            let ends = if q.1 <= p.1 {
                [p.0, q.0]
            } else {
                [at(from), at(to)]
            };
            least = least.min(ends[0]).min(ends[1]);
            most = most.max(ends[0]).max(ends[1]);
        }
        let (least, most) = (
            (least - 2. * SLACK).max(left),
            (most + 2. * SLACK).min(right),
        );
        if least < most {
            reach(row, column(least), last(most));
        }
    }
}

/// The bits `from..=to`.
fn bits(from: i32, to: i32) -> u128 {
    (u128::MAX >> (127 - to)) & (u128::MAX << from)
}

/// The first cell of each run in `row`.
fn starts(row: u128) -> u128 {
    row & !(row << 1)
}

fn corners(triangle: &[gpui::PathVertex<ScaledPixels>]) -> Option<[Point<ScaledPixels>; 3]> {
    match triangle {
        [a, b, c] => Some([a.xy_position, b.xy_position, c.xy_position]),
        _ => None,
    }
}

impl Cut {
    /// Finds the cells `path` reaches in its box `[x, y, w, h]`. Whether it is worth cutting into their runs.
    fn find(&mut self, path: &Path<ScaledPixels>, [x, y, w, h]: [i32; 4]) -> bool {
        let area = w as f32 * h as f32;
        let cell = (CELL * CELL) as f32;
        if area < 4. * cell || x + w > 128 * CELL {
            return false;
        }
        self.top = y / CELL;
        self.rows.clear();
        self.rows
            .resize(((y + h - 1) / CELL - self.top + 1) as usize, (0, 0));
        let window = [x as f32, y as f32, (x + w) as f32, (y + h) as f32];
        for triangle in path.vertices.chunks_exact(3) {
            let Some(corners) = corners(triangle) else {
                continue;
            };
            cells(corners, window, |row, from, to| {
                self.rows[(row - self.top) as usize].0 |= bits(from, to);
            });
        }
        let (mut reached, mut runs) = (0, 0);
        for (row, before) in &mut self.rows {
            *before = runs;
            runs += starts(*row).count_ones();
            reached += row.count_ones();
        }
        self.runs = runs;
        reached as f32 * cell < FULL * area
    }

    /// The boxes of the runs, row by row.
    fn runs(&self) -> impl Iterator<Item = [i32; 4]> + '_ {
        self.rows.iter().zip(self.top..).flat_map(|(&(row, _), y)| {
            let mut left = row;
            std::iter::from_fn(move || {
                if left == 0 {
                    return None;
                }
                let from = left.trailing_zeros();
                let long = (left >> from).trailing_ones();
                left &= !bits(from as i32, (from + long - 1) as i32);
                Some([from as i32 * CELL, y * CELL, long as i32 * CELL, CELL])
            })
        })
    }

    /// Appends the triangles of `path` for each run they reach that `wanted` names, its place the run's after `first`.
    fn write(
        &mut self,
        path: &Path<ScaledPixels>,
        [x, y, w, h]: [i32; 4],
        first: usize,
        wanted: impl Fn(u32) -> bool,
    ) {
        let window = [x as f32, y as f32, (x + w) as f32, (y + h) as f32];
        let mut vertices = mem::take(&mut self.vertices);
        for triangle in path.vertices.chunks_exact(3) {
            let Some(corners) = corners(triangle) else {
                continue;
            };
            cells(corners, window, |row, from, _| {
                let run = self.run_at(row, from);
                if wanted(run) {
                    vertices.extend(triangle.iter().map(|v| Vertex {
                        xy: v.xy_position,
                        st: v.st_position,
                        place: first as u32 + run,
                    }));
                }
            });
        }
        self.vertices = vertices;
    }

    /// The run `row` has at `column`.
    fn run_at(&self, row: i32, column: i32) -> u32 {
        let (row, before) = self.rows[(row - self.top) as usize];
        before + (starts(row) & bits(0, column)).count_ones() - 1
    }
}

/// Puts boxes into pictures, the last one open.
#[derive(Default)]
struct Pictures {
    shelves: Shelves,
    count: usize,
}

impl Pictures {
    /// The box's place in the open picture, or in a new one when it does not fit.
    fn place(&mut self, [x, y, w, h]: [i32; 4], room: [i32; 2], step: i32) -> Option<[i32; 2]> {
        if self.count > 0
            && let Some(place) = self.shelves.place([x, y], [w, h], room, step)
        {
            return Some(place);
        }
        self.shelves = Shelves::default();
        self.count += 1;
        // what is seen of a path is never larger than an empty picture
        self.shelves.place([x, y], [w, h], room, step)
    }
}

impl Plan {
    /// Gives each of `paths`, which are in drawing order, its places, and writes them for the GPU. The caller then draws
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
        let mut pictures = Pictures::default();
        let mut cut = mem::take(&mut renderer.fast_path_pictures.cut);
        cut.vertices.clear();
        let mut places = Vec::with_capacity(paths.len());
        plan.first.push(0);
        for (index, path) in paths.iter().enumerate() {
            if let Some((clip, whole)) = seen(path, room) {
                let parted = cut.find(path, whole);
                let first = places.len();
                let end = clip.bottom_right();
                let step = step(whole[2], whole[3]);
                let mut lay = |part: [i32; 4]| {
                    let (seen, [x, y, w, h]) = part_of(clip, whole, part);
                    if let Some([to_x, to_y]) = pictures.place([x, y, w, h], room, step) {
                        places.push(Place {
                            seen,
                            // from the clip's own corners, so that parts side by side agree where it cuts a pixel
                            within: [
                                clip.origin.x.0.max(x as f32),
                                clip.origin.y.0.max(y as f32),
                                end.x.0.min((x + w) as f32),
                                end.y.0.min((y + h) as f32),
                            ],
                            offset: point((to_x - x) as f32, (to_y - y) as f32),
                            path: index as u32,
                        });
                        plan.picture_of.push(pictures.count as u32 - 1);
                    }
                };
                if parted {
                    cut.runs().for_each(&mut lay);
                } else {
                    lay(whole);
                }
                // a path's triangles follow one another in every picture it has places in
                let from = plan
                    .picture_of
                    .get(first)
                    .map_or(pictures.count, |&at| at as usize);
                for picture in from..pictures.count {
                    let start = cut.vertices.len();
                    if parted {
                        let in_picture = &plan.picture_of[first..];
                        cut.write(path, whole, first, |run| {
                            in_picture[run as usize] as usize == picture
                        });
                    } else {
                        cut.vertices.extend(path.vertices.iter().map(|v| Vertex {
                            xy: v.xy_position,
                            st: v.st_position,
                            place: first as u32,
                        }));
                    }
                    let only = places
                        .get(first)
                        .filter(|_| !parted && spills(path, whole))
                        .map(|place| {
                            let [x, y, w, h] = whole;
                            [x + place.offset.x as i32, y + place.offset.y as i32, w, h]
                        });
                    let end = cut.vertices.len();
                    match plan.draws.last_mut() {
                        Some(last)
                            if last.picture == picture && last.only.is_none() && only.is_none() =>
                        {
                            last.vertices.end = end;
                        }
                        _ => plan.draws.push(Draw {
                            picture,
                            vertices: start..end,
                            only,
                        }),
                    }
                }
            }
            plan.first.push(places.len() as u32);
        }
        plan.pictures = pictures.count;
        let written = (plan.pictures > 0)
            .then(|| {
                let looks = paths.iter().map(|path| Look {
                    color: path.color,
                    bounds: path.clipped_bounds(),
                });
                anyhow::Ok(Written {
                    vertices: writer.write(&cut.vertices)?,
                    places: writer.write(&places)?,
                    looks: writer.write_iter(looks)?,
                })
            })
            .transpose();
        renderer.fast_path_pictures.cut = cut;
        plan.written = written?;
        let own = renderer
            .path_intermediate_texture
            .clone()
            .context("missing path intermediate texture")?;
        let device = renderer.device.clone();
        renderer
            .fast_path_pictures
            .added
            .fit(&device, &own, plan.pictures)?;
        Ok(plan)
    }

    /// Draws this round's pictures, each in a pass of its own. No other pass may be open.
    pub(crate) fn draw_ahead(
        &self,
        renderer: &MetalRenderer,
        viewport: Size<DevicePixels>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        let Some(written) = &self.written else {
            return Ok(());
        };
        let from = self.round * MAX_PICTURES;
        for number in from..self.pictures.min(from + MAX_PICTURES) {
            let picture = picture(renderer, number - from)?;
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
            // Four times a power of two, and past the picture on every side: a triangle of which only a part lies in the
            // picture is then not clipped, which would give it new corners. See the vertex shader.
            let side = viewport.width.0.max(viewport.height.0).max(1) as u32;
            let side = side.next_power_of_two() as f32;
            encoder.setViewport(MTLViewport {
                originX: -side as f64,
                originY: -side as f64,
                width: 4. * side as f64,
                height: 4. * side as f64,
                znear: 0.,
                zfar: 1.,
            });
            encoder.setRenderPipelineState(&renderer.fast_path_pictures.draw);
            // SAFETY: The bindings hold this frame's vertices, places and looks at aligned offsets, in the layouts of the
            // shader's structs. Metal retains the buffers, `writer.finish` publishes them before submission, and the
            // viewport's bytes are copied from a live value.
            unsafe {
                let Written {
                    vertices,
                    places,
                    looks,
                } = written;
                encoder.setVertexBuffer_offset_atIndex(Some(&vertices.buffer), vertices.offset, 0);
                encoder.setVertexBytes_length_atIndex(
                    NonNull::from(&side).cast(),
                    mem::size_of_val(&side),
                    1,
                );
                encoder.setVertexBuffer_offset_atIndex(Some(&places.buffer), places.offset, 2);
                encoder.setFragmentBuffer_offset_atIndex(Some(&places.buffer), places.offset, 2);
                encoder.setFragmentBuffer_offset_atIndex(Some(&looks.buffer), looks.offset, 3);
            }
            let all = [0, 0, picture.width(), picture.height()];
            for draw in self.draws.iter().filter(|draw| draw.picture == number) {
                // a place lies within its picture, so no side is negative
                let [x, y, width, height] = draw.only.map_or(all, |only| only.map(|v| v as usize));
                encoder.setScissorRect(MTLScissorRect {
                    x,
                    y,
                    width,
                    height,
                });
                // SAFETY: The range lies within the vertices bound above.
                unsafe {
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        MTLPrimitiveType::Triangle,
                        draw.vertices.start,
                        draw.vertices.end - draw.vertices.start,
                    );
                }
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
        let place = |path: usize| self.first.get(path).map_or(0, |&place| place as usize);
        let (mut at, end) = (place(self.next), place(self.next + count));
        self.next += count;
        let Some(Written { places, .. }) = self.written.clone() else {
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

#[cfg(test)]
mod tests {
    use super::{CELL, Shelves, cells, step};
    use gpui::{ScaledPixels, point};

    /// Every pixel a triangle covers lies in a cell it is said to reach, and few others are.
    #[test]
    fn a_triangle_reaches_the_cells_its_pixels_lie_in() {
        let mut seed = 11u32;
        let mut next = || {
            seed = seed.wrapping_mul(48_271) % 0x7fff_ffff;
            (seed % 90_000) as f32 / 100. - 100.
        };
        let (mut said, mut held) = (0, 0);
        for thin in [false, true].repeat(60) {
            let mut at = [(next(), next()), (next(), next()), (next(), next())];
            if thin {
                at[2] = (at[1].0 + 1.5, at[1].1 + 0.5);
            }
            let window = [10., 20., 700., 600.];
            let mut reached = std::collections::HashSet::new();
            let corners = at.map(|(x, y)| point(ScaledPixels(x), ScaledPixels(y)));
            cells(corners, window, |row, from, to| {
                assert!(from <= to);
                reached.extend((from..=to).map(|column| (column, row)));
            });
            let mut covered = std::collections::HashSet::new();
            let side = |p: (f32, f32), q: (f32, f32), x: f32, y: f32| {
                (q.0 - p.0) * (y - p.1) - (q.1 - p.1) * (x - p.0)
            };
            // four samples a pixel
            for (y, x) in (40..1200).flat_map(|y| (20..1400).map(move |x| (y, x))) {
                let (x, y) = (x as f32 / 2. + 0.25, y as f32 / 2. + 0.25);
                let [a, b, c] =
                    [(at[0], at[1]), (at[1], at[2]), (at[2], at[0])].map(|(p, q)| side(p, q, x, y));
                if (a >= 0. && b >= 0. && c >= 0.) || (a <= 0. && b <= 0. && c <= 0.) {
                    covered.insert((x as i32 / CELL, y as i32 / CELL));
                }
            }
            assert!(
                covered.is_subset(&reached),
                "{at:?}: {covered:?} in {reached:?}"
            );
            said += reached.len();
            held += covered.len();
        }
        assert!(said < held * 5 / 4, "{said} cells said, {held} held");
    }

    /// The sides of the squares and where they are seen, laid in as many pictures as they take.
    fn laid(boxes: &[[i32; 4]], room: [i32; 2]) -> Vec<Vec<[i32; 4]>> {
        let mut shelves = Shelves::default();
        let mut pictures = vec![Vec::new()];
        for &[x, y, w, h] in boxes {
            let place = shelves
                .place([x, y], [w, h], room, step(w, h))
                .unwrap_or_else(|| {
                    shelves = Shelves::default();
                    pictures.push(Vec::new());
                    shelves
                        .place([x, y], [w, h], room, step(w, h))
                        .expect("an empty picture holds what the window shows")
                });
            assert_eq!(
                [(place[0] - x) % step(w, h), (place[1] - y) % step(w, h)],
                [0, 0],
                "moved by whole steps"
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
