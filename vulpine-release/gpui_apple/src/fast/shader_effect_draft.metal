// Modified by Longbridge for gpui-fast.
// vulpine (HFX29), not upstream: the draft look, the frame redrawn as ink lines on paper. Compiled after
// shader_effect.metal, whose structs and clip coverage it uses, into a library of its own (shader_effect_draft.rs).
//
// The rule is vulpine-gpui-looks' `draft`, in the same whole numbers on 8-bit luma: read that file for the why of each
// step. shader_effect_tests.rs holds the ink of a card and of a real page to the CPU rule's.
//
// The rule asks whether a square of ink has the pixel in it, or a run that long: thousands of reads, if every pixel asks
// all of it. But few pixels do (about one in eight of a page is ink), most of those are thin strokes that a run of a few
// reads settles, and a square is found in rows of bits, four pixels to a gather. So:
//   draft_luma     the picture's luma
//   draft_tiles    of each tile, its darkest and lightest and its best runs from side to side; draft_rings the same of the
//                  tiles about it: where the picture is too even to have ink, and where no run is long enough for a ground
//   draft_small    the darkest and lightest of small tiles, which settle most squares
//   draft_mark, draft_ask, draft_shape, draft_settle
//                  what each pixel is part of, the costly questions last and only where the tiles leave them open
//   draft_ink      the ink
//   vulpine_draft_show   the ink as far as the pen is, on the frame, and below it the ink before or the wash
// shader_effect_draft.rs spreads all but the last over several frames; draft_weigh tells it which rows will cost.

constant int TILE = 16;
constant int SMALL = 4;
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

constexpr sampler edge(coord::normalized, address::clamp_to_edge, filter::nearest);

// `Effect::uniforms` has checked the ranges: look is kind, mix, threshold, shade; tone is line width, ground's tone, reach,
// hatch; ground is the paper and `around`; crt is the ink.
struct Rule {
  int threshold, shade, width, tone, reach, hatch, around;
};

static Rule rule_of(constant VulpineEffect &e) {
  return Rule{int(e.look.z), int(e.look.w), int(e.tone.x),  int(e.tone.y),
              int(e.tone.z), int(e.tone.w), int(e.ground.w)};
}

static float4 at(Map map, int2 p) {
  return map.read(uint2(clamp(p, int2(0), int2(map.get_width(), map.get_height()) - 1)), 0);
}

static int whole(float v) { return int(round(v * 255.0f)); }

vertex EffectVertex draft_pass_vertex(uint id [[vertex_id]]) {
  return EffectVertex{float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.0, 1.0)};
}

// The picture's luma, and whether it is another than the one the finished ink was drawn from.
fragment float draft_luma(EffectVertex in [[stage_in]], Map copy [[texture(0)]], Map shown [[texture(1)]],
                          constant uint &compare [[buffer(1)]], device atomic_uint &changed [[buffer(2)]]) {
  uint2 p = uint2(in.position.xy);
  int3 v = int3(round(clamp(copy.read(p, 0).rgb, 0.0f, 1.0f) * 255.0f));
  int luma = (54 * v.r + 183 * v.g + 19 * v.b) >> 8;
  // Asked before it is written: a page that moved differs in millions of places, and as many writes of one word cost 10 ms.
  if (compare != 0 && whole(shown.read(p, 0).r) != luma && atomic_load_explicit(&changed, memory_order_relaxed) == 0) {
    atomic_store_explicit(&changed, 1, memory_order_relaxed);
  }
  return float(luma) / 255.0f;
}

// A tile's darkest and lightest (ends), and its best level run and upright run from side to side: the lightest that a line
// of it is all over (x, z), and the darkest (y, w).
struct Tile {
  float2 ends [[color(0)]];
  float4 runs [[color(1)]];
};

fragment Tile draft_tiles(EffectVertex in [[stage_in]], Map luma [[texture(0)]]) {
  int2 from = int2(in.position.xy) * TILE;
  float2 down[TILE];
  for (int x = 0; x < TILE; ++x) down[x] = float2(1.0, 0.0);
  Tile out = {float2(1.0, 0.0), float4(0.0, 1.0, 0.0, 1.0)};
  for (int y = 0; y < TILE; ++y) {
    float2 across = float2(1.0, 0.0);
    for (int x = 0; x < TILE; ++x) {
      float v = at(luma, from + int2(x, y)).r;
      across = float2(min(across.x, v), max(across.y, v));
      down[x] = float2(min(down[x].x, v), max(down[x].y, v));
    }
    out.ends = float2(min(out.ends.x, across.x), max(out.ends.y, across.y));
    out.runs.xy = float2(max(out.runs.x, across.x), min(out.runs.y, across.y));
  }
  for (int x = 0; x < TILE; ++x) out.runs.zw = float2(max(out.runs.z, down[x].x), min(out.runs.w, down[x].y));
  return out;
}

// The darkest and the lightest of a small tile.
fragment float2 draft_small(EffectVertex in [[stage_in]], Map luma [[texture(0)]]) {
  float2 unit = 1.0f / float2(luma.get_width(), luma.get_height());
  int2 from = int2(in.position.xy) * SMALL;
  float2 ends = float2(1.0, 0.0);
  for (int k = 0; k < 4; ++k) {
    float4 four = luma.gather(edge, float2(from + 2 * int2(k % 2, k / 2) + 1) * unit);
    ends = float2(min(ends.x, min(min(four.x, four.y), min(four.z, four.w))),
                  max(ends.y, max(max(four.x, four.y), max(four.z, four.w))));
  }
  return ends;
}

// What the tiles near one hold: `ends` of it and the tiles beside it, which is all a pixel of it can read of the near
// places, and its own (zw); the best runs that a cell test at a pixel of it can meet, and those that one at any of the near
// places can.
struct Rings {
  float4 ends [[color(0)]];
  float4 runs [[color(1)]];
  float4 near_runs [[color(2)]];
};

// The best runs of the tiles out to `out` along the runs and `side` across them. Past the picture its rim goes on for ever,
// which no tile holds: near it any run may be.
static float4 best(Map runs, int2 p, int out, int side) {
  int most = max(out, side);
  if (any(p < most) || any(p + most >= int2(runs.get_width(), runs.get_height()))) return float4(1.0, 0.0, 1.0, 0.0);
  float4 b = float4(0.0, 1.0, 0.0, 1.0);
  for (int i = -out; i <= out; ++i) {
    for (int j = -side; j <= side; ++j) {
      float2 level = at(runs, p + int2(i, j)).rg;
      float2 upright = at(runs, p + int2(j, i)).ba;
      b = float4(max(b.x, level.x), min(b.y, level.y), max(b.z, upright.x), min(b.w, upright.y));
    }
  }
  return b;
}

fragment Rings draft_rings(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]],
                           Map tiles [[texture(0)]], Map runs [[texture(1)]]) {
  int2 p = int2(in.position.xy);
  Rule r = rule_of(e);
  float2 own = at(tiles, p).rg;
  float2 ends = own;
  for (int k = 0; k < 9; ++k) {
    float2 v = at(tiles, p + int2(k % 3, k / 3) - 1).rg;
    ends = float2(min(ends.x, v.x), max(ends.y, v.y));
  }
  // A cell test walks two reaches across the runs; the near places are `around` away at the most.
  int walk = (2 * r.reach + TILE - 1) / TILE;
  int away = (r.around + TILE - 1) / TILE;
  int both = (2 * r.reach + r.around + TILE - 1) / TILE;
  return Rings{float4(ends, own), best(runs, p, 1, walk), best(runs, p, 1 + away, both)};
}


// Ink at one level: the places as light as that (sign 1), or as dark (sign -1).
struct Ink {
  Map luma;
  float sign;
  float bar;

  bool on(int2 p) const { return sign * at(luma, p).r >= bar; }

  // How far it is ink from `p` along `step`, `most` at the most. `p` itself is not asked.
  int run(int2 p, int2 step, int most) const {
    int n = 0;
    while (n < most && on(p + (n + 1) * step)) ++n;
    return n;
  }

  // A run of more than `most` has `p` in it.
  bool stem(int2 p, int2 step, int most) const {
    int one = run(p, step, most);
    return one >= most || one + run(p, -step, most - one) >= most;
  }

  // Which of `n` places along `step` from `p` are ink, the first the lowest bit; and of the line below them.
  uint2 pair_of_rows(int2 p, int n) const {
    float2 unit = 1.0f / float2(luma.get_width(), luma.get_height());
    uint2 rows = 0;
    for (int x = 0; x < n; x += 2) {
      // a gather is the texels (0, 1), (1, 1), (1, 0), (0, 0)
      float4 four = luma.gather(edge, float2(p + int2(x + 1, 1)) * unit);
      uint4 on = uint4(sign * four >= bar);
      rows |= uint2(on.w | on.z << 1, on.x | on.y << 1) << x;
    }
    return rows;
  }

  // A square of ink `side` wide has `p`, which is ink, in it. Every row of such a square has a place over or under `p`, so
  // only the rows its upright run goes through are read, as far as its level run goes.
  bool square(int2 p, int side) const {
    int far = side - 1;
    int left = run(p, int2(-1, 0), far);
    int across = left + run(p, int2(1, 0), far) + 1;
    if (across < side) return false;
    int up = run(p, int2(0, -1), far);
    int tall = up + run(p, int2(0, 1), far) + 1;
    if (tall < side) return false;
    uint keep = (1u << across) - 1;
    uint rows[26];
    for (int y = 0; y < tall; y += 2) {
      uint2 two = pair_of_rows(p + int2(-left, y - up), across) & keep;
      rows[y] = two.x;
      rows[y + 1] = two.y;
    }
    return holds(rows, tall, side);
  }

  // The same, asked first of the small tiles: `side` places hold (side - 3) / 4 whole ones wherever they lie, so where no
  // square of so many is ink there is none, and where one of as many as cover `side` is, over `p`, there is.
  bool square(Map small, int2 p, int side) const {
    int inside = (side - SMALL + 1) / SMALL;
    int over = (side + SMALL - 1) / SMALL;
    int2 size = int2(small.get_width(), small.get_height());
    int2 from = (p >> 2) - 3;
    if (inside < 1 || any(from < 0) || any(from + 8 > size)) return square(p, side);
    float2 unit = 1.0f / float2(size);
    uint rows[8];
    for (int y = 0; y < 8; y += 2) {
      uint2 two = 0;
      for (int x = 0; x < 8; x += 2) {
        float2 place = float2(from + int2(x + 1, y + 1)) * unit;
        float4 four = sign > 0.0f ? small.gather(edge, place, int2(0), component::x)
                                  : small.gather(edge, place, int2(0), component::y);
        uint4 on = uint4(sign * four >= bar);
        two |= uint2(on.w | on.z << 1, on.x | on.y << 1) << x;
      }
      rows[y] = two.x;
      rows[y + 1] = two.y;
    }
    // the small tile of `p` is the fourth of the eight
    bool some = false;
    bool sure = false;
    for (int y = 0; y < 8; ++y) {
      uint few = 0xff, many = y <= 3 && y + over > 3 ? 0xf : 0;
      for (int k = 0; k < over; ++k) {
        uint row = y + k < 8 ? rows[y + k] : 0;
        for (int x = 0; x < over; ++x) {
          if (k < inside && x < inside) few &= row >> x;
          many &= row >> x;
        }
      }
      some = some || few != 0;
      sure = sure || (many & (0xfu << (4 - over))) != 0;
    }
    return sure || (some && square(p, side));
  }

  // The same of a square on its corner, the rows along one diagonal and the columns along the other.
  bool corner(int2 p, int side) const {
    int2 rising = int2(1, -1), falling = int2(1, 1);
    int far = side - 1;
    if (!on(p)) return false;
    int left = run(p, -rising, far);
    int wide = left + run(p, rising, far) + 1;
    if (wide < side) return false;
    int up = run(p, -falling, far);
    int tall = up + run(p, falling, far) + 1;
    if (tall < side) return false;
    uint rows[26];
    for (int y = 0; y < tall; ++y) {
      int2 from = p + (y - up) * falling - left * rising;
      uint row = 0;
      for (int x = 0; x < wide; ++x) row |= uint(on(from + x * rising)) << x;
      rows[y] = row;
    }
    return holds(rows, tall, side);
  }

  // `side` rows on end have `side` bits on end in the same place: a bit left after `n` halvings stands for 2^n on end.
  static bool holds(thread uint *rows, int tall, int side) {
    int have = 1;
    for (; have < side;) {
      int more = min(have, side - have);
      tall -= more;
      for (int y = 0; y < tall; ++y) {
        uint row = rows[y] & rows[y + more];
        rows[y] = row & (row >> more);
      }
      have += more;
    }
    uint any = 0;
    for (int y = 0; y < tall; ++y) any |= rows[y];
    return any != 0;
  }

  // Within three reaches from side to side along `axis`, and as narrow all along the other.
  bool narrow_along(int2 p, int2 axis, int reach) const {
    if (stem(p, axis, 3 * reach)) return false;
    for (int way = -3; way <= 3; way += 6) {
      for (int k = 1; k <= 2 * reach / 3; ++k) {
        int2 q = p + k * way * axis.yx;
        if (!on(q)) break;
        if (stem(q, axis, 3 * reach)) return false;
      }
    }
    return true;
  }

  bool cell(int2 p, int reach) const {
    return narrow_along(p, int2(1, 0), reach) || narrow_along(p, int2(0, 1), reach);
  }

  // Every pixel of a tile is ink.
  bool all_of(Map rings, int2 tile) const {
    float2 ends = at(rings, tile).ba;
    return min(sign * ends.x, sign * ends.y) >= bar;
  }

  // It is a cell, by `best` runs of the tiles about: a run of 2 TILE - 1 or more has a whole tile's line in it, in the
  // tile it is asked in or the next, so with no such line along one axis it is narrow along that. (False says nothing.)
  bool surely_cell(float4 best, int reach) const {
    if (3 * reach + 1 < 2 * TILE - 1) return false;
    float level = sign > 0.0f ? best.x : -best.y;
    float upright = sign > 0.0f ? best.z : -best.w;
    return min(level, upright) < bar;
  }

  bool cell(Map runs, int2 p, int reach) const {
    return surely_cell(at(runs, max(p, 0) / TILE), reach) || cell(p, reach);
  }
};

// Ink as light, or as dark, as this: twice the luma, or its inverse, is `twice` or more.
static Ink ink_from(Map luma, bool light, int twice) {
  float least = float((twice + 1) / 2) - 0.5f;
  return light ? Ink{luma, 1.0f, least / 255.0f} : Ink{luma, -1.0f, (least - 255.0f) / 255.0f};
}

// The darkest and the lightest around, and the far sixteen's sum.
static int3 near(Map luma, int2 p, int around) {
  int here = whole(at(luma, p).r);
  int3 a = int3(here, here, 0);
  for (int k = 0; k < 16; ++k) {
    int2 d = NEAR[k];
    int far = whole(at(luma, p + d * around / 9).r);
    int close = whole(at(luma, p + int2(-d.y * around / 27, d.x * around / 27)).r);
    a = int3(min(a.x, min(far, close)), max(a.y, max(far, close)), a.z + far);
  }
  return a;
}

// The mark of a pixel is settled in steps, a pass each: a strip lasts as long as its slowest pixel, and the slowest asks some
// ten thousand places one after another. The marks lie on the picture with one pixel of its rim around it; between the
// steps a pixel not settled holds what is known of it, LIGHT and DARK in twos.
constant int ASKED = 1000;   // whether the ground near it is open
constant int LIGHT = 1002;   // its ink is light; DARK its ink is dark
constant int SHAPED = 1004;  // and it is in a shape
constant int LINED = 1006;   // and it is in none
constant int DARK = 1;
constant int PLACES = 4;     // that a step asks

struct Place {
  int2 p;
  int2 tile;
  int lo, hi, here, far;
  int faint;

  bool is_ground(int body) const { return body * 16 < faint || body * FAINT < hi - lo; }
  int body(bool light) const { return light ? here - lo : hi - here; }
  Ink ink(Map luma, bool light) const { return ink_from(luma, light, body(light) + 2 * (light ? lo : 255 - hi)); }
};

static Place place_of(Map luma, Rule r, int2 p) {
  int3 a = near(luma, p, r.around);
  return Place{p, max(p, 0) / TILE, a.x, a.y, whole(at(luma, p).r), a.z, 3 * max(r.threshold, 5)};
}

// First what is ground at once, and which way the ink goes where that needs no asking.
fragment uint draft_mark(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]], Map luma [[texture(0)]],
                         Map rings [[texture(1)]]) {
  int2 p = int2(in.position.xy) - 1;
  Rule r = rule_of(e);
  float4 ends = at(rings, max(p, 0) / TILE);
  if (whole(ends.g - ends.r) * 16 < 3 * max(r.threshold, 5)) return GROUND;
  Place a = place_of(luma, r, p);
  if (a.is_ground(max(a.here - a.lo, a.hi - a.here))) return GROUND;
  bool light = a.far < 8 * (a.lo + a.hi);
  return r.tone != 0 && light != (r.tone == 1) ? ASKED : light ? LIGHT : LIGHT + DARK;
}

// The ground: under the middle level when light words lie on it, else from it up. It has to be wide near here. Four of the
// sixteen places from `first`.
fragment uint draft_ask(EffectVertex in [[stage_in]], uint mark [[color(0)]], constant VulpineEffect &e [[buffer(0)]],
                        constant uint &first [[buffer(1)]], Map luma [[texture(0)]], Map rings [[texture(1)]],
                        Map runs [[texture(2)]], Map near_runs [[texture(3)]], Map small [[texture(4)]]) {
  if (mark != uint(ASKED)) return mark;
  Rule r = rule_of(e);
  Place a = place_of(luma, r, int2(in.position.xy) - 1);
  bool light = r.tone != 1;
  Ink ground = ink_from(luma, !light, light ? 511 - (a.lo + a.hi) : a.lo + a.hi);
  if (ground.surely_cell(at(near_runs, a.tile), r.reach)) return light ? LIGHT + DARK : LIGHT;
  for (int k = 0; k < PLACES; ++k) {
    int2 q = a.p + NEAR[int(first) + k] * r.around / 9;
    if (ground.on(q) && !ground.cell(runs, q, r.reach) && ground.square(small, q, r.reach + 1)) {
      return light ? LIGHT : LIGHT + DARK;
    }
  }
  return ASKED;
}

// Whether it is in a shape. One still asked has no open ground near it.
fragment uint draft_shape(EffectVertex in [[stage_in]], uint mark [[color(0)]], constant VulpineEffect &e [[buffer(0)]],
                          Map luma [[texture(0)]], Map rings [[texture(1)]], Map small [[texture(4)]]) {
  if (mark < uint(ASKED)) return mark;
  Rule r = rule_of(e);
  Place a = place_of(luma, r, int2(in.position.xy) - 1);
  bool light = mark == uint(ASKED) ? r.tone == 1 : mark == uint(LIGHT);
  if (a.is_ground(a.body(light))) return GROUND;
  Ink ink = a.ink(luma, light);
  int2 p = a.p;
  bool shape = ink.all_of(rings, a.tile) || ink.square(small, p, r.reach + 1);
  if (!shape) {
    int side = (r.reach * 5 + 3) / 7 + 1;
    shape = (ink.corner(p, side) || ink.corner(p + int2(1, 0), side)) &&
            !(ink.stem(p, int2(1, 0), 3 * r.reach) || ink.stem(p, int2(0, 1), 3 * r.reach) ||
              ink.stem(p, int2(1, 1), 2 * r.reach) || ink.stem(p, int2(1, -1), 2 * r.reach));
  }
  return (shape ? SHAPED : LINED) + (light ? 0 : DARK);
}

// And what of it is drawn.
fragment uint draft_settle(EffectVertex in [[stage_in]], uint mark [[color(0)]], constant VulpineEffect &e [[buffer(0)]],
                           Map luma [[texture(0)]], Map runs [[texture(2)]], Map small [[texture(4)]]) {
  if (mark < uint(ASKED)) return mark;
  Rule r = rule_of(e);
  Place a = place_of(luma, r, int2(in.position.xy) - 1);
  bool light = (mark & DARK) == 0;
  int body = a.body(light);
  Ink ink = a.ink(luma, light);
  if (mark < uint(LINED)) {
    if (body < HATCHED || !ink.cell(runs, a.p, r.reach)) return PAPER;
    return body >= FILLED ? SOLID : HATCH;
  }
  if (body < HATCHED && ink.square(small, a.p, (r.reach + 1) / 2 + 1)) return PAPER;
  int full = clamp((a.hi - a.lo) * 3 / 5, 1, FULL_STROKE);
  return STROKE + min(body * 255 / full, 255);
}

// The ink's own reads: places of the picture, its rim past it.
struct Sheet {
  Map luma;
  texture2d<uint> marks;
  Rule r;

  int v(int2 p) const { return whole(at(luma, p).r); }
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
    int3 a = near(luma, p, r.around);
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

fragment float draft_ink(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]], Map luma [[texture(0)]],
                         Map rings [[texture(1)]], texture2d<uint> marks [[texture(2)]]) {
  int2 p = int2(in.position.xy);
  Sheet sheet = {luma, marks, rule_of(e)};
  float4 ends = rings.read(uint2(p / TILE), 0);
  // As in `outline`: a tile this even has no line and no mark, and no shade either.
  if (round((ends.g - ends.r) * 255.0f) * 8.0f < float(sheet.r.threshold)) return 0.0f;
  return float(sheet.ink(p)) / 255.0f;
}

// What a tile will cost the mark and the ink, added to its row's: its pixels, and many times over those that look like ink.
fragment float draft_weigh(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]], Map luma [[texture(0)]],
                           Map rings [[texture(1)]], device atomic_uint *rows [[buffer(1)]]) {
  int2 tile = int2(in.position.xy);
  Rule r = rule_of(e);
  float4 ends = rings.read(uint2(tile), 0);
  int lo = whole(ends.r);
  int hi = whole(ends.g);
  bool even = (hi - lo) * 16 < 3 * max(r.threshold, 5);
  uint weight = even ? TILE : TILE * TILE;
  for (int k = 0; !even && k < TILE * TILE; ++k) {
    int v = whole(at(luma, tile * TILE + int2(k % TILE, k / TILE)).r);
    if ((r.tone == 1 ? v - lo : hi - v) * FAINT >= hi - lo) weight += 8;
  }
  atomic_fetch_add_explicit(&rows[tile.y], weight, memory_order_relaxed);
  return 0.0f;
}

// The page while its drawing is not there: how light it is against its ground, as ink on the paper. The curve lifts the
// middle, so that a dim word stays a word.
static float wash(float luma, bool dark_page) {
  float off = dark_page ? 1.0f - luma : luma;
  return 1.0f - off * off;
}

// The rows of the drawing over the group that the pen has done, its line, and what it has not come to: the drawing before, or
// the wash. The group shows through by what the mix leaves.
fragment float4 vulpine_draft_show(EffectVertex in [[stage_in]], constant VulpineEffect &e [[buffer(0)]],
                                   constant uint4 &rows [[buffer(1)]], Map above [[texture(0)]], Map below [[texture(1)]],
                                   constant FastRoundedClip *fast_clip_shapes [[buffer(28)]],
                                   constant uint &fast_clip_enabled [[buffer(29)]]) {
  float2 frag = in.position.xy;
  float amount = clamp(e.look.y, 0.0, 1.0);
  float coverage = 1.0;
  for (uint index = 0; index < fast_clip_enabled; ++index) {
    coverage = min(coverage, clip_coverage(frag, fast_clip_shapes[index]));
  }
  uint2 p = uint2(frag - e.region.xy);
  float drawn;
  // The carriage: a small frame on the line with a pen in its middle, in units of the line's width.
  float line = floor(e.crt.w);
  float2 off = rows.z == 0 ? float2(1e3) : abs(float2(p) + 0.5 - float2(rows.z, rows.x + line * 0.5)) / max(line, 1.0);
  if (rows.x > 0 && off.x < 8.0 && off.y < 4.5 && off.x + off.y < 11.5) {
    bool inside = off.x < 7.0 && off.y < 3.5 && off.x + off.y < 9.5;
    drawn = !inside || off.y < 0.5 || dot(off, off) < 4.0 ? 1.0 : 0.0;
  } else if (p.y < rows.x) {
    drawn = above.read(p, 0).r;
  } else if (rows.x > 0 && p.y < rows.x + uint(e.crt.w)) {
    drawn = 1.0;
  } else {
    drawn = below.read(p, 0).r;
    if (rows.y != 0) drawn = wash(drawn, int(e.tone.y) == 1);
  }
  return float4(mix(e.ground.rgb, e.crt.rgb, drawn), 1.0) * (amount * coverage);
}
