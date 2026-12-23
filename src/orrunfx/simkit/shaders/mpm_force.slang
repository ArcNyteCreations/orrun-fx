// SPDX-License-Identifier: GPL-3.0-or-later
// Force objects on sand, snow and mud (mpm/core.py set_forces): run at the start of a call, once the particles' mass is on
// the grid, which says who lies loose: wind takes loose grains and leaves the inside of a heap alone.
#include "mpm.slang"
import forces;

static const int SAND = 8;               // coupling/forces.py FEELS["sand"]
static const int SMOKE = 32;
static const float RHO = 1.2, MUA = 1.81e-5;  // air
static const float FREE = 0.2, HELD = 0.5;    // share of full density at which a grain starts to be shielded, and is

struct ForceLink { float* f; float* rows; int air; int pad; };
// rows, 4 per material: grain density, 1 / size, its row of weights, density
// air: 0 none, 1 all of the wind, 2 what a gas around the grains does not bring them

// drag rate [1/s]: as gas_mix.slang's air_drag (Schiller and Naumann, Newton's constant past Re 1000)
float grain_drag(float slip, float rho_s, float invd)
{
    float re = RHO * slip / (MUA * invd);
    float f = re < 1000.0 ? 1.0 + 0.15 * pow(max(re, 1.0e-12), 0.687) : 0.44 / 24.0 * re;
    return 18.0 * MUA * invd * invd / rho_s * f;
}

[shader("compute")][numthreads(64, 1, 1)]
void mpm_force(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    ForceLink L = *(ForceLink*)s.forces;
    int i = int(t.x) + pc.off;
    if (i >= s.n || (s.mat[i] & GONE) != 0u) return;
    float* row = L.rows + 4 * int(s.mat[i]);
    float3 x = ld3(s.x, i), v = ld3(s.v, i);
    int who = int(row[2]);
    v = force_kick(force_act(L.f, x, v, SAND, who), v, pc.dt);
    Air a = force_air(L.f, x, SAND, who);
    float stir = a.stir;
    float3 whirl = a.u;
    if (L.air == 2) a = force_air(L.f, x, SAND, who, SMOKE, 0);
    bool wet = false;  // in water: the water is what flows past it
    if (s.has_push > 0.5) wet = any(ld3(s.push, i) != float3(0.0));
    if (a.w > 0.0 && L.air != 0 && !wet)
    {
        float3 g = (x - origin(s)) * s.inv_dx;
        int3 base = int3(floor(g - 0.5));
        float3 w0, w1, w2;
        weights(g - float3(base), w0, w1, w2);
        float m = 0.0;
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ni = node_slot(s, base + o);
            if (ni >= 0) m += wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2) * float(double(s.acc[4 * ni]));
        }
        float full = m / s.mscale * s.inv_dx * s.inv_dx * s.inv_dx / row[3];
        float loose = 1.0 - smoothstep(FREE, HELD, full);
        float3 slip = a.u - v;
        float k = pc.dt * grain_drag(length(slip), row[0], row[1]) * a.w * loose;
        v += slip * (k / (1.0 + k));
    }
    if (stir > 0.0) v += (1.0 - exp(-stir * pc.dt)) * (whirl - v);
    st3(s.v, i, v);
}
