// vulpine (HFX29), not upstream: the draft look, the frame redrawn as ink lines on paper. Compiled after
// shader_effect.metal (shader_effect.rs joins the two), with a fragment function and a pipeline of its own, so the other
// looks' code is as it was.
//
// The rule is vulpine-gpui-looks' `draft`, function for function and in the same whole numbers on 8-bit luma: read that
// file for the why of each step. shader_effect_draft_tests.rs holds the ink of a card to the CPU rule's.

constant int REACH_MAX = 12;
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

// A side of a level: the places where `way * 2 * luma >= bar`.
struct Side {
  int way;
  int bar;
};

struct Draft {
  texture2d<float> copy;
  int2 size;
  int threshold;
  int width;
  int reach;
  int around;
  int hatch;
  int shade;
  int tone;  // the ground's: 0 any, 1 dark, 2 light

  // The luma at a place of the copy, its own rim past it.
  int at(int2 p) const {
    float3 c = copy.read(uint2(clamp(p, int2(0), size - 1)), 0).rgb;
    int3 v = int3(round(clamp(c, 0.0f, 1.0f) * 255.0f));
    return (54 * v.r + 183 * v.g + 19 * v.b) >> 8;
  }

  bool steep(int2 p) const {
    int tl = at(p + int2(-1, -1)), tr = at(p + int2(1, -1));
    int bl = at(p + int2(-1, 1)), br = at(p + int2(1, 1));
    int gx = tr + 2 * at(p + int2(1, 0)) + br - tl - 2 * at(p + int2(-1, 0)) - bl;
    int gy = bl + 2 * at(p + int2(0, 1)) + br - tl - 2 * at(p + int2(0, -1)) - tr;
    return abs(gx) + abs(gy) >= threshold;
  }

  bool on(Side s, int2 p) const { return s.way * 2 * at(p) >= s.bar; }

  // How many places on from `p` by `step` are on the side, at most `most`.
  int run(Side s, int2 p, int2 step, int most) const {
    int n = 0;
    while (n < most && on(s, p + (n + 1) * step)) ++n;
    return n;
  }

  // A square wider than the reach with `p` in it, its rows along `across` and its columns along `down`.
  bool wide(Side s, int2 p, int2 across, int2 down, int reach) const {
    int2 runs[2][REACH_MAX + 1];
    for (int half_ = 0; half_ < 2; ++half_) {
      for (int k = 0; k <= REACH_MAX; ++k) runs[half_][k] = int2(-1);
      int2 least = int2(reach);
      for (int k = 0; k <= reach; ++k) {
        int2 q = p + (half_ == 0 ? -k : k) * down;
        if (!on(s, q)) break;
        least.x = run(s, q, -across, least.x);
        least.y = run(s, q, across, least.y);
        runs[half_][k] = least;
      }
    }
    for (int up = 0; up <= reach; ++up) {
      int2 a = runs[0][up];
      int2 b = runs[1][reach - up];
      if (a.x >= 0 && b.x >= 0 && min(a.x, b.x) + min(a.y, b.y) >= reach) return true;
    }
    return false;
  }

  bool narrow(Side s, int2 p, int2 axis) const {
    int most = 3 * reach;
    int one = run(s, p, axis, most);
    return 1 + one + run(s, p, -axis, most) <= most;
  }

  bool narrow_along(Side s, int2 p, int2 axis) const {
    if (!narrow(s, p, axis)) return false;
    for (int way = -3; way <= 3; way += 6) {
      for (int k = 1; k <= 2 * reach / 3; ++k) {
        int2 q = p + k * way * axis.yx;
        if (!on(s, q)) break;
        if (!narrow(s, q, axis)) return false;
      }
    }
    return true;
  }

  bool cell(Side s, int2 p) const { return narrow_along(s, p, int2(1, 0)) || narrow_along(s, p, int2(0, 1)); }

  bool open(Side s, int2 p) const {
    for (int k = 0; k < 16; ++k) {
      int2 q = p + NEAR[k] * around / 9;
      if (on(s, q) && wide(s, q, int2(1, 0), int2(0, 1), reach) && !cell(s, q)) return true;
    }
    return false;
  }

  bool stem(Side s, int2 p, int2 step, int reaches) const {
    int most = reaches * reach;
    int one = run(s, p, step, most);
    return one + run(s, p, -step, most) >= most;
  }

  bool long_run(Side s, int2 p) const {
    return stem(s, p, int2(1, 0), 3) || stem(s, p, int2(0, 1), 3) || stem(s, p, int2(1, 1), 2) ||
           stem(s, p, int2(1, -1), 2);
  }

  // The darkest and the lightest around, and the far sixteen's sum.
  int3 near(int2 p) const {
    int here = at(p);
    int3 a = int3(here, here, 0);
    for (int k = 0; k < 16; ++k) {
      int2 d = NEAR[k];
      int far = at(p + d * around / 9);
      int close = at(p + int2(-d.y * around / 27, d.x * around / 27));
      a = int3(min(a.x, min(far, close)), max(a.y, max(far, close)), a.z + far);
    }
    return a;
  }

  int mark(int2 p) const {
    int3 a = near(p);
    int lo = a.x;
    int hi = a.y;
    bool light = a.z < 8 * (lo + hi);
    bool named = tone == 1;
    if (tone != 0 && light != named) {
      // The ground: under the middle level when light words lie on it, else from it up.
      Side ground = light ? Side{-1, 1 - (lo + hi)} : Side{1, lo + hi};
      if (!open(ground, p)) light = named;
    }
    int body = light ? at(p) - lo : hi - at(p);
    if (body * 16 < 3 * max(threshold, 5) || body * FAINT < hi - lo) return GROUND;
    Side ink = light ? Side{1, body + 2 * lo} : Side{-1, body - 2 * hi};
    int tilted = (reach * 5 + 3) / 7;
    int2 one = int2(1, 0);
    int2 slant = int2(1, -1);
    if (wide(ink, p, one, int2(0, 1), reach) ||
        (!long_run(ink, p) &&
         (wide(ink, p, slant, int2(1, 1), tilted) || wide(ink, p + one, slant, int2(1, 1), tilted)))) {
      if (body < HATCHED || !cell(ink, p)) return PAPER;
      return body >= FILLED ? SOLID : HATCH;
    }
    if (body < HATCHED && wide(ink, p, one, int2(0, 1), (reach + 1) / 2)) return PAPER;
    int full = clamp((hi - lo) * 3 / 5, 1, FULL_STROKE);
    return STROKE + min(body * 255 / full, 255);
  }

  bool solid(int2 p) const {
    int m = mark(p);
    return m == SOLID || m >= STROKE + 128;
  }

  bool outline(int2 p) const {
    int lo = 255;
    int hi = 0;
    for (int k = 0; k < 25; ++k) {
      int v = at(p + int2(k % 5 - 2, k / 5 - 2));
      lo = min(lo, v);
      hi = max(hi, v);
    }
    if (hi == lo) return false;
    bool here = 2 * at(p) >= lo + hi;
    if (!here && width < 2) return false;
    // The cheap questions first: which neighbours are across a steep step at all.
    bool4 across = bool4(false);
    bool own = steep(p);
    for (int k = 0; k < 4; ++k) {
      int2 q = p + SIDES[k];
      across[k] = ((2 * at(q) >= lo + hi) != here) && (own || steep(q));
    }
    if (!any(across)) return false;
    int3 a = near(p);
    if ((hi - lo) * FAINT < a.y - a.x || solid(p)) return false;
    for (int k = 0; k < 4; ++k) {
      if (across[k] && !solid(p + SIDES[k])) return true;
    }
    return false;
  }

  // One side of an outline across `axis`: its level, and the most it departs from it.
  int2 flank(int2 p, int2 axis) const {
    int far = reach;
    int level = at(p + far * axis);
    int most = 0;
    int outs[3] = {far / 2, far * 3 / 4, far};
    int alongs[5] = {-far, -far / 2, 0, far / 2, far};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 5; ++j) {
        most = max(most, abs(level - at(p + outs[i] * axis + alongs[j] * abs(axis.yx))));
      }
    }
    return int2(level, most);
  }

  bool shaded(int2 p, int2 axis) const {
    int2 a = flank(p, axis);
    int2 b = flank(p, -axis);
    return (abs(a.x - b.x) - 2 * (a.y + b.y)) * 4 >= max(threshold, 1);
  }

  int ink_at(int2 p) const {
    int m = mark(p);
    int ink = 0;
    if (m >= STROKE) {
      ink = m - STROKE;
    } else if (m == SOLID || (m == HATCH && 2 * ((p.x + p.y) % hatch) < hatch)) {
      ink = 255;
    }
    if (ink < 255 && outline(p)) ink = 255;
    if (shade > ink && (shaded(p, int2(1, 0)) || shaded(p, int2(0, 1)))) ink = shade;
    return ink;
  }
};

fragment float4 vulpine_draft_fragment(EffectVertex in [[stage_in]],
                                       constant VulpineEffect &e [[buffer(0)]],
                                       texture2d<float> copy [[texture(0)]],
                                       constant FastRoundedClip *fast_clip_shapes [[buffer(28)]],
                                       constant uint &fast_clip_enabled [[buffer(29)]]) {
  // `Effect::uniforms` has checked the ranges: look is kind, mix, threshold, shade; tone is line width, ground's tone,
  // reach, hatch; ground is the paper and `around`; crt is the ink.
  Draft d;
  d.copy = copy;
  d.size = int2(e.region.zw);
  d.threshold = int(e.look.z);
  d.shade = int(e.look.w);
  d.width = int(e.tone.x);
  d.tone = int(e.tone.y);
  d.reach = int(e.tone.z);
  d.hatch = int(e.tone.w);
  d.around = int(e.ground.w);
  float2 frag = in.position.xy;
  int2 p = int2(frag - e.region.xy);
  float4 original = copy.read(uint2(p), 0);
  float3 drawn = mix(e.ground.rgb, e.crt.rgb, float(d.ink_at(p)) / 255.0);
  float amount = clamp(e.look.y, 0.0, 1.0);
  float4 color = float4(mix(original.rgb, drawn, amount), mix(original.a, 1.0, amount));
  float coverage = 1.0;
  for (uint index = 0; index < fast_clip_enabled; ++index) {
    coverage = min(coverage, clip_coverage(frag, fast_clip_shapes[index]));
  }
  return color * coverage;
}
