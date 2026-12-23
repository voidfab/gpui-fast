// vulpine (HFX29), not upstream: the draft look, the frame redrawn as ink lines on paper. Compiled after
// shader_effect.metal, whose structs and clip coverage it uses, into a library of its own (shader_effect_draft.rs).
//
// The rule is vulpine-gpui-looks' `draft`, in the same whole numbers on 8-bit luma: read that file for the why of each
// step. shader_effect_tests.rs holds the ink of a card to the CPU rule's.
//
// The rule asks, pixel by pixel, whether a square of ink that wide has the pixel in it, or a run that long. Asked of
// every pixel afresh that is thousands of reads. But "all of a square is at least v" is the square's darkest pixel, and
// "some square with the pixel in it" the lightest of those: a minimum filter and then a maximum filter, once for the whole
// picture, and the question is one read against the pixel's own level. So:
//   luma, tiles   the luma and its inverse (light ink and dark ink are then one question), and where the picture is flat
//   filter_1..4   the five openings: the square, the half square, the square on its corner, the level and the upright run
//   mark          what each pixel is part of
//   vulpine_draft_fragment   the ink, on the frame
// The filters lie on the picture with PAD of its own rim around it: past that nothing they answer changes.

constant int PAD = 40;
constant int TILE = 16;
constant int FULL_STROKE = 96;
constant int FAINT = 4;
constant int HATCHED = 52;
constant int FILLED = 190;

// What a pixel is part of; a stroke is STROKE plus its ink.
constant int GROUND = 0;
constant int PAPER = 1;
constant int HATCH = 2;
constant int SOLID = 3;
constant int STROKE = 4;

constant int2 NEAR[16] = {
    int2(-9, 2), int2(-8, -6), int2(-7, 7), int2(-6, -3), int2(-5, 9), int2(-4, -8), int2(-3, 4), int2(-2, -5),
    int2(2, 6),  int2(3, -9),  int2(4, 3),  int2(5, -2),  int2(6, 8),  int2(7, -7),  int2(8, 5),  int2(9, -4),
};
constant int2 SIDES[4] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1)};

typedef texture2d<float> Map;

// `Effect::uniforms` has checked the ranges: look is kind, mix, threshold, shade; tone is line width, ground's tone, reach,
// hatch; ground is the paper and `around`; crt is the ink.
struct Rule {
  int threshold, shade, width, tone, reach, hatch, around;
};

static Rule rule_of(constant VulpineEffect &e) {
  return Rule{int(e.look.z), int(e.look.w), int(e.tone.x),  int(e.tone.y),
              int(e.tone.z), int(e.tone.w), int(e.ground.w)};
}

// The sides of the filters' windows, in pixels: a run is cut in pieces of `piece`.
struct Windows {
  int square, half_square, corner, run, piece;
};

static Windows windows_of(Rule r) {
  int run = 3 * r.reach + 1;
  return Windows{r.reach + 1, (r.reach + 1) / 2 + 1, (r.reach * 5 + 3) / 7 + 1, run, int(ceil(sqrt(float(run))))};
}

static float2 at(Map map, int2 p) {
  return map.read(uint2(clamp(p, int2(0), int2(map.get_width(), map.get_height()) - 1)), 0).rg;
}

static int2 whole(float2 v) { return int2(round(v * 255.0f)); }

vertex EffectVertex draft_pass_vertex(uint id [[vertex_id]]) {
  return EffectVertex{float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.0, 1.0)};
}

fragment float2 draft_luma(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]],
                           Map copy [[texture(0)]]) {
  int2 p = clamp(int2(in.position.xy) - PAD, int2(0), int2(e.region.zw) - 1);
  int3 v = int3(round(clamp(copy.read(uint2(p), 0).rgb, 0.0f, 1.0f) * 255.0f));
  int luma = (54 * v.r + 183 * v.g + 19 * v.b) >> 8;
  return float2(luma, 255 - luma) / 255.0f;
}

// The darkest and the lightest of a tile.
fragment float2 draft_tiles(EffectVertex in [[stage_in]], Map luma [[texture(0)]]) {
  int2 from = int2(in.position.xy) * TILE;
  float2 ends = float2(1.0, 0.0);
  for (int y = 0; y < TILE; ++y) {
    for (int x = 0; x < TILE; ++x) {
      float v = at(luma, from + int2(x, y)).r;
      ends = float2(min(ends.x, v), max(ends.y, v));
    }
  }
  return ends;
}

// The same with the tiles beside it (rg), and with three rings of them (ba): what a pixel of the tile can read of the
// near places and the squares, and of the long runs.
fragment float4 draft_rings(EffectVertex in [[stage_in]], Map tiles [[texture(0)]]) {
  int2 p = int2(in.position.xy);
  float4 ends = float4(1.0, 0.0, 1.0, 0.0);
  for (int y = -3; y <= 3; ++y) {
    for (int x = -3; x <= 3; ++x) {
      float2 v = at(tiles, p + int2(x, y));
      ends.ba = float2(min(ends.b, v.x), max(ends.a, v.y));
      if (max(abs(x), abs(y)) <= 1) ends.rg = float2(min(ends.r, v.x), max(ends.g, v.y));
    }
  }
  return ends;
}

struct Filters {
  float2 square [[color(0)]];
  float2 half_square [[color(1)]];
  float2 corner [[color(2)]];
  float2 level [[color(3)]];
  float2 upright [[color(4)]];
};

static float2 least(Map map, int2 p, int2 step, int count) {
  float2 v = 1.0;
  for (int k = 0; k < count; ++k) v = min(v, at(map, p + k * step));
  return v;
}

static float2 most(Map map, int2 p, int2 step, int count) {
  float2 v = 0.0;
  for (int k = 0; k < count; ++k) v = max(v, at(map, p - k * step));
  return v;
}

// A run's second half: the pieces that cover it, the last one moved back to end where the run ends.
static float2 least_pieces(Map map, int2 p, int2 step, Windows w) {
  float2 v = 1.0;
  for (int k = 0; k < w.run; k += w.piece) v = min(v, at(map, p + min(k, w.run - w.piece) * step));
  return v;
}

static float2 most_pieces(Map map, int2 p, int2 step, Windows w) {
  float2 v = 0.0;
  for (int k = 0; k < w.run; k += w.piece) v = max(v, at(map, p - min(k, w.run - w.piece) * step));
  return v;
}

// Where all a filter can reach is one level, the filter is that level.
struct Flat {
  bool near, far;
  float2 level;
};

static Flat flat_at(Map rings, Map luma, int2 p) {
  float4 ends = rings.read(uint2(p / TILE), 0);
  Flat flat = {ends.r == ends.g, ends.b == ends.a, float2(0.0)};
  if (flat.near) flat.level = at(luma, p);
  return flat;
}

#define FILTER_INPUTS                                                                                             \
  EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]], Map luma [[texture(0)]],                 \
      Map rings [[texture(1)]], Map square [[texture(2)]], Map half_square [[texture(3)]],                        \
      Map corner [[texture(4)]], Map level [[texture(5)]], Map upright [[texture(6)]]

fragment Filters draft_filter_1(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]],
                                Map luma [[texture(0)]], Map rings [[texture(1)]]) {
  int2 p = int2(in.position.xy);
  Windows w = windows_of(rule_of(e));
  Flat flat = flat_at(rings, luma, p);
  Filters out = {flat.level, flat.level, flat.level, flat.level, flat.level};
  if (!flat.near) {
    // one row for the three that begin along it
    float2 v = 1.0;
    int longest = max(w.square, w.piece);
    for (int k = 1; k <= longest; ++k) {
      v = min(v, at(luma, p + int2(k - 1, 0)));
      if (k == w.square) out.square = v;
      if (k == w.half_square) out.half_square = v;
      if (k == w.piece) out.level = v;
    }
    out.corner = least(luma, p, int2(1, -1), w.corner);
    out.upright = least(luma, p, int2(0, 1), w.piece);
  }
  return out;
}

fragment Filters draft_filter_2(FILTER_INPUTS) {
  int2 p = int2(in.position.xy);
  Windows w = windows_of(rule_of(e));
  Flat flat = flat_at(rings, luma, p);
  Filters out = {flat.level, flat.level, flat.level, flat.level, flat.level};
  if (!flat.near) {
    out.square = least(square, p, int2(0, 1), w.square);
    out.half_square = least(half_square, p, int2(0, 1), w.half_square);
    out.corner = least(corner, p, int2(1, 1), w.corner);
  }
  if (!flat.far) {
    out.level = least_pieces(level, p, int2(1, 0), w);
    out.upright = least_pieces(upright, p, int2(0, 1), w);
  }
  return out;
}

fragment Filters draft_filter_3(FILTER_INPUTS) {
  int2 p = int2(in.position.xy);
  Windows w = windows_of(rule_of(e));
  Flat flat = flat_at(rings, luma, p);
  Filters out = {flat.level, flat.level, flat.level, flat.level, flat.level};
  if (!flat.near) {
    out.square = most(square, p, int2(1, 0), w.square);
    out.half_square = most(half_square, p, int2(1, 0), w.half_square);
    out.corner = most(corner, p, int2(1, -1), w.corner);
  }
  if (!flat.far) {
    out.level = most(level, p, int2(1, 0), w.piece);
    out.upright = most(upright, p, int2(0, 1), w.piece);
  }
  return out;
}

fragment Filters draft_filter_4(FILTER_INPUTS) {
  int2 p = int2(in.position.xy);
  Windows w = windows_of(rule_of(e));
  Flat flat = flat_at(rings, luma, p);
  Filters out = {flat.level, flat.level, flat.level, flat.level, flat.level};
  if (!flat.near) {
    out.square = most(square, p, int2(0, 1), w.square);
    out.half_square = most(half_square, p, int2(0, 1), w.half_square);
    out.corner = most(corner, p, int2(1, 1), w.corner);
  }
  if (!flat.far) {
    out.level = most_pieces(level, p, int2(1, 0), w);
    out.upright = most_pieces(upright, p, int2(0, 1), w);
  }
  return out;
}

// Ink on one side of a level: the places where twice the luma (side 0) or its inverse (side 1) is `bar` or more.
struct Side {
  int side;
  int bar;

  bool on(Map map, int2 p) const { return 2 * whole(at(map, p))[side] >= bar; }
};

// Within three reaches from side to side along `axis` (`runs` is that axis's opening), and as narrow all along the other.
static bool narrow_along(Side s, Map luma, Map runs, int2 p, int2 axis, int reach) {
  if (s.on(runs, p)) return false;
  for (int way = -3; way <= 3; way += 6) {
    for (int k = 1; k <= 2 * reach / 3; ++k) {
      int2 q = p + k * way * axis.yx;
      if (!s.on(luma, q)) break;
      if (s.on(runs, q)) return false;
    }
  }
  return true;
}

static bool cell(Side s, Map luma, Map level, Map upright, int2 p, int reach) {
  return narrow_along(s, luma, level, p, int2(1, 0), reach) || narrow_along(s, luma, upright, p, int2(0, 1), reach);
}

static bool stem(Side s, Map luma, int2 p, int2 step, int most) {
  int one = 0;
  while (one < most && s.on(luma, p + (one + 1) * step)) ++one;
  int two = 0;
  while (one + two < most && s.on(luma, p - (two + 1) * step)) ++two;
  return one + two >= most;
}

// The darkest and the lightest around, and the far sixteen's sum.
static int3 near(Map luma, int2 p, int around) {
  int here = whole(at(luma, p)).x;
  int3 a = int3(here, here, 0);
  for (int k = 0; k < 16; ++k) {
    int2 d = NEAR[k];
    int far = whole(at(luma, p + d * around / 9)).x;
    int close = whole(at(luma, p + int2(-d.y * around / 27, d.x * around / 27))).x;
    a = int3(min(a.x, min(far, close)), max(a.y, max(far, close)), a.z + far);
  }
  return a;
}

// The marks lie on the picture with one pixel of its rim around it.
fragment uint draft_mark(FILTER_INPUTS) {
  int2 p = int2(in.position.xy) - 1 + PAD;
  Rule r = rule_of(e);
  float4 ends = rings.read(uint2(p / TILE), 0);
  int range = int(round((ends.g - ends.r) * 255.0f));
  if (range * 16 < 3 * max(r.threshold, 5)) return GROUND;
  int3 a = near(luma, p, r.around);
  int lo = a.x;
  int hi = a.y;
  int here = whole(at(luma, p)).x;
  bool light = a.z < 8 * (lo + hi);
  bool named = r.tone == 1;
  if (r.tone != 0 && light != named) {
    // The ground: under the middle level when light words lie on it, else from it up. It has to be wide near here.
    Side ground = light ? Side{1, 511 - (lo + hi)} : Side{0, lo + hi};
    bool open = false;
    for (int k = 0; k < 16 && !open; ++k) {
      int2 q = p + NEAR[k] * r.around / 9;
      open = ground.on(square, q) && !cell(ground, luma, level, upright, q, r.reach);
    }
    if (!open) light = named;
  }
  int body = light ? here - lo : hi - here;
  if (body * 16 < 3 * max(r.threshold, 5) || body * FAINT < hi - lo) return GROUND;
  Side ink = light ? Side{0, body + 2 * lo} : Side{1, body + 2 * (255 - hi)};
  bool shape = ink.on(square, p);
  if (!shape && (ink.on(corner, p) || ink.on(corner, p + int2(1, 0)))) {
    shape = !(stem(ink, luma, p, int2(1, 0), 3 * r.reach) || stem(ink, luma, p, int2(0, 1), 3 * r.reach) ||
              stem(ink, luma, p, int2(1, 1), 2 * r.reach) || stem(ink, luma, p, int2(1, -1), 2 * r.reach));
  }
  if (shape) {
    if (body < HATCHED || !cell(ink, luma, level, upright, p, r.reach)) return PAPER;
    return body >= FILLED ? SOLID : HATCH;
  }
  if (body < HATCHED && ink.on(half_square, p)) return PAPER;
  int full = clamp((hi - lo) * 3 / 5, 1, FULL_STROKE);
  return STROKE + min(body * 255 / full, 255);
}

// The ink's own reads: places of the picture, its rim past it.
struct Sheet {
  Map luma;
  texture2d<uint> marks;
  Rule r;

  int v(int2 p) const { return whole(at(luma, p + PAD)).x; }
  int mark(int2 p) const { return int(marks.read(uint2(p + 1), 0).r); }

  bool steep(int2 p) const {
    int tl = v(p + int2(-1, -1)), tr = v(p + int2(1, -1));
    int bl = v(p + int2(-1, 1)), br = v(p + int2(1, 1));
    int gx = tr + 2 * v(p + int2(1, 0)) + br - tl - 2 * v(p + int2(-1, 0)) - bl;
    int gy = bl + 2 * v(p + int2(0, 1)) + br - tl - 2 * v(p + int2(0, -1)) - tr;
    return abs(gx) + abs(gy) >= r.threshold;
  }

  bool solid(int2 p) const {
    int m = mark(p);
    return m == SOLID || m >= STROKE + 128;
  }

  bool outline(int2 p) const {
    if (solid(p)) return false;
    int lo = 255;
    int hi = 0;
    for (int k = 0; k < 25; ++k) {
      int here = v(p + int2(k % 5 - 2, k / 5 - 2));
      lo = min(lo, here);
      hi = max(hi, here);
    }
    // No gradient here or beside here is over eight times what the 5 x 5 spans.
    if (hi == lo || 8 * (hi - lo) < r.threshold) return false;
    bool here = 2 * v(p) >= lo + hi;
    if (!here && r.width < 2) return false;
    bool own = steep(p);
    bool crossed = false;
    for (int k = 0; k < 4 && !crossed; ++k) {
      int2 q = p + SIDES[k];
      crossed = ((2 * v(q) >= lo + hi) != here) && !solid(q) && (own || steep(q));
    }
    if (!crossed) return false;
    int3 a = near(luma, p + PAD, r.around);
    return (hi - lo) * FAINT >= a.y - a.x;
  }

  // One side of an outline across `axis`: the most it departs from its level.
  int flank(int2 p, int2 axis, int level) const {
    int far = r.reach;
    int most = 0;
    int outs[3] = {far / 2, far * 3 / 4, far};
    int alongs[5] = {-far, -far / 2, 0, far / 2, far};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 5; ++j) {
        most = max(most, abs(level - v(p + outs[i] * axis + alongs[j] * abs(axis.yx))));
      }
    }
    return most;
  }

  bool shaded(int2 p, int2 axis) const {
    int a = v(p + r.reach * axis);
    int b = v(p - r.reach * axis);
    int least = max(r.threshold, 1);
    if (abs(a - b) * 4 < least) return false;
    return (abs(a - b) - 2 * (flank(p, axis, a) + flank(p, -axis, b))) * 4 >= least;
  }

  int ink(int2 p) const {
    int m = mark(p);
    int ink = 0;
    if (m >= STROKE) {
      ink = m - STROKE;
    } else if (m == SOLID || (m == HATCH && 2 * ((p.x + p.y) % r.hatch) < r.hatch)) {
      ink = 255;
    }
    if (ink < 255 && outline(p)) ink = 255;
    if (r.shade > ink && (shaded(p, int2(1, 0)) || shaded(p, int2(0, 1)))) ink = r.shade;
    return ink;
  }
};

fragment float4 vulpine_draft_fragment(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]],
                                       Map copy [[texture(0)]], Map luma [[texture(1)]], Map rings [[texture(2)]],
                                       texture2d<uint> marks [[texture(3)]],
                                       constant FastRoundedClip *fast_clip_shapes [[buffer(28)]],
                                       constant uint &fast_clip_enabled [[buffer(29)]]) {
  float2 frag = in.position.xy;
  int2 p = int2(frag - e.region.xy);
  Sheet sheet = {luma, marks, rule_of(e)};
  float4 ends = rings.read(uint2((p + PAD) / TILE), 0);
  // As in `outline`: a tile this even has no line and no mark, and no shade either.
  bool even = round((ends.g - ends.r) * 255.0f) * 8.0f < float(sheet.r.threshold);
  float ink = even ? 0.0 : float(sheet.ink(p)) / 255.0;
  float4 original = copy.read(uint2(p), 0);
  float amount = clamp(e.look.y, 0.0, 1.0);
  float4 color = float4(mix(original.rgb, mix(e.ground.rgb, e.crt.rgb, ink), amount), mix(original.a, 1.0, amount));
  float coverage = 1.0;
  for (uint index = 0; index < fast_clip_enabled; ++index) {
    coverage = min(coverage, clip_coverage(frag, fast_clip_shapes[index]));
  }
  return color * coverage;
}
