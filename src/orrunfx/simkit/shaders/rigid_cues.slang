// SPDX-License-Identifier: GPL-3.0-or-later
// Things that happen at set times (Breakable.active_from, destruction/fissure.py): glue that lets go, pieces held still
// that are let go with a push. Run at the start of a substep, for what falls due before its end.
#include "rigid.slang"

static const int WAITS = 8;  // held

[shader("compute")][numthreads(64, 1, 1)]
void rb_cue_bond(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int c = int(tid.x);
    if (c >= s.nbond || s.broken[c] != 0 || !(s.cue_bond[c] < s.clock[0] + pc.h)) return;
    s.broken[c] = 1;
    s.broke_step[c] = s.counters[1];
    int k;
    InterlockedAdd(s.counters[0], 1, k);
    if (k >= s.max_events) return;
    s.events[4 * k] = c;
    s.events[4 * k + 1] = s.counters[1];
    s.events[4 * k + 2] = 5;
    s.events[4 * k + 3] = 0;
}

[shader("compute")][numthreads(64, 1, 1)]
void rb_cue_body(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i >= s.nb || (s.held[i] & WAITS) == 0) return;
    float* q = s.cue_body + 7 * i;
    if (!(q[0] < s.clock[0] + pc.h)) return;
    s.held[i] &= ~(WAITS | 1);
    for (int k = 0; k < 6; ++k) s.v[6 * i + k] += q[1 + k];
    st3(s.vprev, i, at3(s.v + 6 * i));
}

[shader("compute")][numthreads(1, 1, 1)]
void rb_clock(uint3 tid: SV_DispatchThreadID) { if (tid.x == 0) pc.s.clock[0] += pc.h; }
