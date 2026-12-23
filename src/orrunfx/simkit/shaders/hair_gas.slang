// SPDX-License-Identifier: GPL-3.0-or-later
// Fibres in moving, hot air (hair/solver_slang.py): the gas's own file, its call layout and its samplers. Read only.
#include "gas.slang"
import grid;
import forces;

// p0 u, p1 v, p2 w, p3 points (3 floats each), p4 out, p5 the scene's force objects (when i1 says who hair is among those
// they act on, i2 the same for smoke), p6 share of each point under water (when i3); i0 points, i4 the
// hair's row of weights
[shader("compute")][numthreads(64, 1, 1)]
void hair_wind(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= A.i[0]) return;
    float* x = A.p[3];
    float3 q = float3(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
    float3 u = velocity(pc.g, A.p[0], A.p[1], A.p[2], q);
    if (A.i[1] != 0)
    {   // inside the gas its air carries the wind of the forces smoke feels (i2)
        bool inside = index(pc.g, int3(floor((q - origin(pc.g)) * pc.g.inv_dx))) >= 0;
        float dry = A.i[3] != 0 ? 1.0 - ((float*)A.p[6])[i] : 1.0;
        u += dry * fibre_wind(force_air(A.p[5], q, A.i[1], A.i[4], inside ? A.i[2] : 0, 0));
    }
    float* o = A.p[4];
    o[3 * i] = u.x; o[3 * i + 1] = u.y; o[3 * i + 2] = u.z;
}

// Each point is a thin keratin cylinder heated by forced convection; hair/heat.py has the model and its numbers.
// p0 temperature, p1 points, p2 their velocities, p3 the wind there, p4 radius, p5 rho c, p6 T, p7 char; i0 points
// s0 dt, s1 singe on, s2 full char, s3 char time
[shader("compute")][numthreads(64, 1, 1)]
void hair_heat(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= A.i[0]) return;
    float* x = A.p[1];
    float* v = A.p[2];
    float* w = A.p[3];
    float* T = A.p[6];
    float tg = max(sample(pc.g, A.p[0], float3(x[3 * i], x[3 * i + 1], x[3 * i + 2]), CELL), 0.0), t = T[i];
    if (tg < 1.0 && t < 1.0) { T[i] = 0.0; return; }
    float d = 2.0 * A.p[4][i], tf = 0.5 * (tg + t);  // film temperature
    float3 slip = float3(w[3 * i] - v[3 * i], w[3 * i + 1] - v[3 * i + 1], w[3 * i + 2] - v[3 * i + 2]);
    float re = length(slip) * d / (1.5e-5 * pow((293.0 + tf) / 293.0, 1.7)), pr = pow(0.7, 1.0 / 3.0);
    float nu = max(0.36, 0.989 * pow(re, 0.33) * pr);
    if (re > 4.0) nu = max(nu, 0.911 * pow(re, 0.385) * pr);
    float h = nu * (0.0257 + 6.0e-5 * tf) / d;
    t = tg + (t - tg) * exp(-A.s[0] / (A.p[5][i] * d / (4.0 * h)));
    T[i] = t;
    if (t > A.s[1]) A.p[7][i] = min(A.p[7][i] + min((t - A.s[1]) / (A.s[2] - A.s[1]), 1.0) / A.s[3] * A.s[0], 1.0);
}
