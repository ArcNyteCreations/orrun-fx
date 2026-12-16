// SPDX-License-Identifier: GPL-3.0-or-later
// The VBD-shaped launch-storm benchmark (simkit/bench_replay.py): three kernels with the work of Newton VBD's
// per-colour passes, twins of the Warp kernels in bench_replay.py (same arithmetic, same order).
// Replay kernels take one push-constant struct of device addresses and counts (simkit/vkreplay.py).

struct Args
{
    float* pos;     // float3 per vertex, packed (3 floats)
    float* pred;    // inertia target per vertex
    float* vel;
    float* aux;     // scratch for the small passes
    int* adj_ptr;   // CSR of the spring graph
    int* adj;
    float* rest;    // rest length per CSR entry
    int* colour;    // vertex ids, colour by colour
    int n;          // threads this dispatch
    int off;        // colour's first row in ``colour``
    float k;        // spring stiffness
    float m_h2;     // mass / h^2
};

[[vk::push_constant]] ConstantBuffer<Args> pc;

float3 ld(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void st(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }

// one VBD vertex solve: inertia + springs to the neighbours, 3x3 Newton step
[shader("compute")][numthreads(64, 1, 1)]
void solve(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    int v = pc.colour[pc.off + i];
    float3 x = ld(pc.pos, v);
    float3 f = pc.m_h2 * (ld(pc.pred, v) - x);
    float3x3 H = float3x3(pc.m_h2, 0.0, 0.0, 0.0, pc.m_h2, 0.0, 0.0, 0.0, pc.m_h2);
    for (int e = pc.adj_ptr[v]; e < pc.adj_ptr[v + 1]; e++)
    {
        float3 d = ld(pc.pos, pc.adj[e]) - x;
        float L = max(length(d), 1e-9);
        float3 u = d / L;
        f = f + pc.k * (L - pc.rest[e]) * u;
        H = H + pc.k * float3x3(u.x * u.x, u.x * u.y, u.x * u.z, u.y * u.x, u.y * u.y, u.y * u.z, u.z * u.x,
                                u.z * u.y, u.z * u.z);
    }
    float det = determinant(H);
    if (abs(det) > 1e-12)
    {
        float3x3 A = float3x3(H[1][1] * H[2][2] - H[1][2] * H[2][1], H[0][2] * H[2][1] - H[0][1] * H[2][2],
                              H[0][1] * H[1][2] - H[0][2] * H[1][1], H[1][2] * H[2][0] - H[1][0] * H[2][2],
                              H[0][0] * H[2][2] - H[0][2] * H[2][0], H[0][2] * H[1][0] - H[0][0] * H[1][2],
                              H[1][0] * H[2][1] - H[1][1] * H[2][0], H[0][1] * H[2][0] - H[0][0] * H[2][1],
                              H[0][0] * H[1][1] - H[0][1] * H[1][0]);
        st(pc.pos, v, x + mul(A, f) / det);
    }
}

// a per-vertex pass (truncation, contact scatter, spring accumulate): read three arrays, write one
[shader("compute")][numthreads(64, 1, 1)]
void pass_(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    st(pc.vel, i, ld(pc.vel, i) * 0.999 + (ld(pc.pos, i) - ld(pc.pred, i)) * 1e-3);
}

// the small bookkeeping launches (rigid duals, attachments, mirrors)
[shader("compute")][numthreads(64, 1, 1)]
void tiny(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    pc.aux[i] = pc.aux[i] * 0.5 + 1.0;
}

