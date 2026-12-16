// SPDX-License-Identifier: GPL-3.0-or-later
// The surface of MPM particles as a signed distance (orrunfx.mpm.surface), sampled at any points: Zhu and
// Bridson 2005 ("Animating sand as a fluid"), phi = |p - weighted mean of the particles near p| - their radius,
// with weights (1 - s^2)^3 out to radius R. Inside the material, where the particles' summed weight passes most
// of a full neighbourhood's in a kernel twice as wide (2 R: past the surface's own cells), phi is pushed down
// towards -deep: Zhu-Bridson alone reads about -r all through
// the inside, and a brick store keeps a brick wherever a corner reads near 0. Where no particle is within R,
// phi = the nearest particle's distance less r (up to ``far``): a lower bound, as a ray marcher needs.
import hashgrid;

struct SurfArgs
{
    float* x;           // particles, float3 packed
    HashGrid* grid;     // over them, cell width >= R
    float* points;      // query points, float3 packed
    float* out;         // phi per point
    int n;              // points
    float R, r, rho0;   // kernel radius, particle radius, summed weight of a full neighbourhood
    float deep;         // how far down the inside is pushed
    float far;          // how far out the nearest particle is looked for where none is within R
};

struct Push
{
    SurfArgs* a;
    int off;
    int pad;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

[shader("compute")][numthreads(64, 1, 1)]
void surf_eval(uint3 t: SV_DispatchThreadID)
{
    SurfArgs a = *pc.a;
    int i = int(t.x) + pc.off;
    if (i >= a.n) return;
    float3 p = float3(a.points[3 * i], a.points[3 * i + 1], a.points[3 * i + 2]);
    HashGridQuery q = hash_grid_query(*a.grid, p, a.R);
    float ws = 0.0;
    float3 xs = float3(0.0);
    float inv = 1.0 / a.R;
    int j;
    while (q.next(j))
    {
        float3 xj = float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2]);
        float3 d = (p - xj) * inv;
        float s2 = dot(d, d);
        if (s2 < 1.0)
        {
            float w = (1.0 - s2) * (1.0 - s2) * (1.0 - s2);
            ws += w;
            xs += w * xj;
        }
    }
    float phi;
    if (ws > 0.0)
    {
        phi = length(p - xs / ws) - a.r;
        if (ws > 0.7 * a.rho0)  // maybe deep inside: ask a kernel twice as wide (far less noisy than this one)
        {
            float ww = 0.0;
            float inv2 = 0.5 * inv;
            HashGridQuery w2 = hash_grid_query(*a.grid, p, 2.0 * a.R);
            while (w2.next(j))
            {
                float3 d = (p - float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2])) * inv2;
                float s2 = dot(d, d);
                if (s2 < 1.0) ww += (1.0 - s2) * (1.0 - s2) * (1.0 - s2);
            }
            phi -= smoothstep(0.93, 1.0, ww / (8.0 * a.rho0)) * a.deep;
        }
        phi = min(phi, a.R);
    }
    else  // out of reach of every particle: the nearest one's distance (a lower bound), up to far
    {
        float best = a.far;
        HashGridQuery f = hash_grid_query(*a.grid, p, a.far);
        while (f.next(j))
        {
            float3 xj = float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2]);
            best = min(best, length(p - xj));
        }
        phi = max(best - a.r, a.R - a.r);
    }
    a.out[i] = phi;
}
