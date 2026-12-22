// SPDX-License-Identifier: GPL-3.0-or-later
// Pieces that break again (rigid/breaker.py): which contacts press a body harder than it bears, and copies of the
// solver's state, so the step in which one did can be taken again with that body in parts.
#include "rigid.slang"

static const int HIT = 8;  // floats per hit: body, other geom, force [N], step, the place in the body's frame 3,
                          // the force a step feels over the peak
static const int MOST_HITS = 512;

float press(float* p, int k)  // h^2 N: number k of its points, 9 the force now, 14 a step earlier
{
    float f = 0.0;
    int n = min(asint(p[2]), 4);
    for (int c = 0; c < n; ++c) f += abs(p[16 + PT * c + k]);
    return f;
}

// after the solve, before rb_end: only the first step with a hit in it is told (the ones after it are taken again)
[shader("compute")][numthreads(32, 1, 1)]
void rb_crush(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x >= s.pair_at[pc.par * (s.nb + 1) + s.nb]) return;
    int now = s.counters[1] + 1;
    if (s.counters[7] != 0 && s.counters[7] != now) return;
    float* p = s.pair + (pc.par * s.cap + int(tid.x)) * PAIR;
    if (asint(p[3]) == 0) return;
    float f = press(p, 9) / (pc.h * pc.h);
    float fresh = max(f - press(p, 14) / (pc.h * pc.h), 0.0);
    for (int side = 0; side < 2; ++side)
    {
        int i = asint(p[side]);
        if (i >= s.nb || (s.held[i] & 14) != 0 || s.crush[2 * i] <= 0.0) continue;
        // a blow is over sooner than a step: what is new in this one was that much higher at its peak
        float peak = f + fresh * (s.crush[2 * i + 1] - 1.0);
        if (peak <= s.crush[2 * i]) continue;
        float3 at = float3(0);
        float w = 0.0;
        int n = min(asint(p[2]), 4);
        for (int c = 0; c < n; ++c)
        {
            float* t = p + 16 + PT * c;
            at += abs(t[9]) * at3(t + 3 * side);
            w += abs(t[9]);
        }
        int k;
        InterlockedAdd(s.counters[6], 1, k);
        s.counters[7] = now;
        if (k >= MOST_HITS) continue;
        float* o = s.hits + HIT * k;
        o[0] = asfloat(i);
        o[1] = asfloat(asint(p[1 - side]));
        o[2] = peak;
        o[3] = asfloat(now - 1);
        put3(o + 4, at / max(w, 1.0e-30));
        o[7] = f / max(peak, 1.0e-30);
    }
}
