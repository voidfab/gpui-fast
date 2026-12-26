// Modified by Longbridge for gpui-fast.
// vulpine (FOX9-1ce22e1d): every path drawn into a place of its own in a multisampled picture before the page's pass, and
// copied from there. Appended to shaders.metal by rounded_clip_shader.rs. See path_pictures.rs.

struct FastPathVertex {
  packed_float2 xy;
  packed_float2 st;
  uint path;
};

struct FastPathPlace {
  Background color;
  // What a gradient is laid over.
  Bounds_ScaledPixels bounds;
  // What may be seen of the path.
  Bounds_ScaledPixels clip;
  // From the window to the picture, whole and even pixels.
  packed_float2 offset;
};

struct FastPathVertexOutput {
  float4 position [[position]];
  float2 st_position;
  uint path [[flat]];
  float clip_distance [[clip_distance]][4];
};

struct FastPathFragmentInput {
  float4 position [[position]];
  float2 st_position;
  uint path [[flat]];
};

vertex FastPathVertexOutput fast_path_vertex(
  uint vertex_id [[vertex_id]],
  constant FastPathVertex *vertices [[buffer(0)]],
  constant Size_DevicePixels *picture_size [[buffer(1)]],
  constant FastPathPlace *paths [[buffer(2)]]
) {
  FastPathVertex v = vertices[vertex_id];
  constant FastPathPlace &path = paths[v.path];
  float2 xy = v.xy;
  // The rasterizer rounds a corner to 1/256 px or coarser. Rounded here first, and set a little past the step, a corner
  // rounds the same way wherever its picture has the path: the moved position's own error can not tip it over.
  float2 at = round(xy * 256.) / 256. + 1. / 1024. + float2(path.offset);
  float4 position = float4(
    at * float2(2. / picture_size->width, -2. / picture_size->height) + float2(-1., 1.), 0., 1.);
  float2 low = float2(path.clip.origin.x, path.clip.origin.y);
  float2 high = low + float2(path.clip.size.width, path.clip.size.height);
  return FastPathVertexOutput{
    position,
    float2(v.st),
    v.path,
    {xy.x - low.x, high.x - xy.x, xy.y - low.y, high.y - xy.y}
  };
}

fragment float4 fast_path_fragment(
  FastPathFragmentInput input [[stage_in]],
  constant FastPathPlace *paths [[buffer(2)]]
) {
  float2 dx = dfdx(input.st_position);
  float2 dy = dfdy(input.st_position);
  constant FastPathPlace &path = paths[input.path];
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
    background, input.position.xy - float2(path.offset), path.bounds,
    gradient_color.solid, gradient_color.color0, gradient_color.color1);
  return float4(color.rgb * color.a * alpha, alpha * color.a);
}

struct FastPathCopyOutput {
  float4 position [[position]];
  float2 offset [[flat]];
};

vertex FastPathCopyOutput fast_path_copy_vertex(
  uint unit_vertex_id [[vertex_id]],
  uint path_id [[instance_id]],
  constant float2 *unit_vertices [[buffer(0)]],
  constant Size_DevicePixels *viewport_size [[buffer(1)]],
  constant FastPathPlace *paths [[buffer(2)]]
) {
  constant FastPathPlace &path = paths[path_id];
  return FastPathCopyOutput{
    to_device_position(unit_vertices[unit_vertex_id], path.clip, viewport_size),
    float2(path.offset)
  };
}

fragment float4 fast_path_copy_fragment(
  FastPathCopyOutput input [[stage_in]],
  texture2d<float> picture [[texture(0)]]
) {
  return picture.read(uint2(input.position.xy + input.offset));
}
