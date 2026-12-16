// SPDX-License-Identifier: GPL-3.0-or-later
// Render grains for MPM sand (orrunfx.mpm.grains): many small visible grains per simulated particle, carried with
// it. Newton's implicit MPM does the same (render_grains.py, Apache-2.0): grains are seeded at random in a ball
// round their particle (Newton: a cube, whose corners the first update squashes onto the ball), moved each frame by the particle's displacement plus its affine velocity (APIC C) on
// their offset, then pulled back into the particle's ellipsoid (radius r, its deformation F), so they never drift.
import rand;

struct GrainArgs
{
    float* x_prev;  // particles last frame, float3 packed (grain_keep copies x here after the update)
    float* x;       // particles now
    float* C;       // APIC affine velocity, 3x3 row major (v at offset d = C d)
    float* F;       // elastic deformation gradient, 3x3 row major
    float* g;       // grains, float3 packed: particle p's grains at p * k .. p * k + k - 1
    float* shade;   // per grain 0..1: its colour between the material's two (mineral grains)
    int n;          // particles
    int k;          // grains per particle
    float dt;       // since the last update (s)
    float r;        // particle radius the grains stay within (m)
    uint seed;
    int pad;
};

struct Push
{
    GrainArgs* a;
    int off;
    int pad;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 ld3(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void st3(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }
float3x3 ld9(float* p, int i)
{
    int o = 9 * i;
    return float3x3(p[o], p[o + 1], p[o + 2], p[o + 3], p[o + 4], p[o + 5], p[o + 6], p[o + 7], p[o + 8]);
}

float3x3 inverse3(float3x3 m, float det)
{
    float3 c0 = cross(m[1], m[2]), c1 = cross(m[2], m[0]), c2 = cross(m[0], m[1]);
    return transpose(float3x3(c0, c1, c2)) / det;
}

[shader("compute")][numthreads(64, 1, 1)]
void grain_seed(uint3 t: SV_DispatchThreadID)
{
    GrainArgs a = *pc.a;
    int j = int(t.x) + pc.off;
    if (j >= a.n * a.k) return;
    uint s = rand_init(a.seed, j);
    float3 u;
    do { u = float3(randf(s), randf(s), randf(s)) * 2.0 - 1.0; } while (dot(u, u) > 1.0);  // uniform in the ball
    st3(a.g, j, ld3(a.x, j / a.k) + u * a.r);
    a.shade[j] = randf(s);
}

[shader("compute")][numthreads(64, 1, 1)]
void grain_update(uint3 t: SV_DispatchThreadID)
{
    GrainArgs a = *pc.a;
    int j = int(t.x) + pc.off;
    if (j >= a.n * a.k) return;
    int p = j / a.k;
    float3 xp0 = ld3(a.x_prev, p), xp = ld3(a.x, p);
    float3 loc = ld3(a.g, j) - xp0;
    loc += a.dt * mul(ld9(a.C, p), loc);  // the particle's own stretch and turn over the frame
    float3x3 Fp = ld9(a.F, p);
    float3x3 E = (a.r * a.r) * mul(Fp, transpose(Fp));
    float det = determinant(E);
    if (det > 1e-30)
    {
        float3x3 Ei = inverse3(E, det);
        float vn = max(1.0, dot(loc, mul(Ei, loc)));
        loc /= sqrt(vn);  // back inside the particle's ellipsoid
    }
    else
        loc = float3(0.0);
    st3(a.g, j, xp + loc);
}

[shader("compute")][numthreads(64, 1, 1)]
void grain_keep(uint3 t: SV_DispatchThreadID)
{
    GrainArgs a = *pc.a;
    int i = int(t.x) + pc.off;
    if (i >= a.n) return;
    st3(a.x_prev, i, ld3(a.x, i));
}
