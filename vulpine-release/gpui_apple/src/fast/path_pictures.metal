// Modified by Longbridge for gpui-fast.
// vulpine (FOX9-1ce22e1d): every path drawn into a place of its own in a multisampled picture before the page's pass, and
// copied from there. Appended to shaders.metal by rounded_clip_shader.rs. See path_pictures.rs.

struct FastPathVertex {
  packed_float2 xy;
  packed_float2 st;
  uint place;
};

struct FastPathLook {
  Background color;
  // What a gradient is laid over.
  Bounds_ScaledPixels bounds;
};

// A path, or the part of one that lies in some cells of the window.
struct FastPathPlace {
  // What is copied from it.
  Bounds_ScaledPixels seen;
  // What of the window may show in it, from and to. The samples outside are left out.
  packed_float4 within;
  // From the window to the picture, whole and even pixels.
  packed_float2 offset;
  uint path;
};

struct FastPathVertexOutput {
  float4 position [[position]];
  float2 st_position;
  uint place [[flat]];
};

struct FastPathFragmentOutput {
  float4 color [[color(0)]];
  uint samples [[sample_mask]];
};

vertex FastPathVertexOutput fast_path_vertex(
  uint vertex_id [[vertex_id]],
  constant FastPathVertex *vertices [[buffer(0)]],
  constant float *side [[buffer(1)]],
  constant FastPathPlace *places [[buffer(2)]]
) {
  FastPathVertex v = vertices[vertex_id];
  constant FastPathPlace &place = places[v.place];
  // The chip keeps a corner to 1/256 px, and one half way between two such steps goes to the one or the other by where in
  // the picture it lies. So it is put on a step here, before it is moved. With a viewport whose sides are powers of two
  // everything after this is exact, and a corner lies the same way on the pixels wherever its picture has the path.
  float2 at = round(float2(v.xy) * 256.) / 256. + float2(place.offset);
  // The viewport reaches from one side before the picture to two after it.
  float4 position = float4((at * (.5 / *side) - .5) * float2(1., -1.), 0., 1.);
  return FastPathVertexOutput{position, float2(v.st), v.place};
}

fragment FastPathFragmentOutput fast_path_fragment(
  FastPathVertexOutput input [[stage_in]],
  constant FastPathPlace *places [[buffer(2)]],
  constant FastPathLook *paths [[buffer(3)]]
) {
  float2 dx = dfdx(input.st_position);
  float2 dy = dfdy(input.st_position);
  constant FastPathPlace &place = places[input.place];
  constant FastPathLook &path = paths[place.path];
  float2 at = input.position.xy - float2(place.offset);
  // A triangle is drawn whole into each part it reaches, and is cut by its mask here, sample by sample. A clip distance
  // would give it new corners on the chip's steps, which turn its edges by up to 1/400 px: enough for a sample beside one
  // to fall to the other side, by where the mask is.
  float4 within = place.within;
  float2 corner = at - .5;
  uint samples = 0;
  for (uint index = 0; index < get_num_samples(); index++) {
    float2 spot = corner + get_sample_position(index);
    samples |= uint(all(spot >= within.xy) && all(spot < within.zw)) << index;
  }
  if (samples == 0) {
    discard_fragment();
  }
  Background background = path.color;
  float alpha;
  if (length(float2(dx.x, dy.x)) < 0.001) {
    alpha = 1.0;
  } else {
    float2 gradient = float2(
      (2. * input.st_position.x) * dx.x - dx.y,
      (2. * input.st_position.x) * dy.x - dy.y
    );
    float f = (input.st_position.x * input.st_position.x) - input.st_position.y;
    alpha = saturate(0.5 - f / length(gradient));
  }
  GradientColor gradient_color = prepare_fill_color(
    background.tag, background.color_space, background.solid,
    background.colors[0].color, background.colors[1].color);
  float4 color = fill_color(
    background, at, path.bounds,
    gradient_color.solid, gradient_color.color0, gradient_color.color1);
  return FastPathFragmentOutput{float4(color.rgb * color.a * alpha, alpha * color.a), samples};
}

struct FastPathCopyOutput {
  float4 position [[position]];
  float2 offset [[flat]];
};

vertex FastPathCopyOutput fast_path_copy_vertex(
  uint unit_vertex_id [[vertex_id]],
  uint place_id [[instance_id]],
  constant float2 *unit_vertices [[buffer(0)]],
  constant Size_DevicePixels *viewport_size [[buffer(1)]],
  constant FastPathPlace *places [[buffer(2)]]
) {
  constant FastPathPlace &place = places[place_id];
  return FastPathCopyOutput{
    to_device_position(unit_vertices[unit_vertex_id], place.seen, viewport_size),
    float2(place.offset)
  };
}

fragment float4 fast_path_copy_fragment(
  FastPathCopyOutput input [[stage_in]],
  texture2d<float> picture [[texture(0)]]
) {
  return picture.read(uint2(input.position.xy + input.offset));
}
