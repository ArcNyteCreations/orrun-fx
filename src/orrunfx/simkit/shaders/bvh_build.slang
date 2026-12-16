// SPDX-License-Identifier: GPL-3.0-or-later
// Building and refitting a bvh.slang tree (simkit.prims.Bvh / Mesh record these passes):
//   build: reset, primitive boxes (+ scene box, mesh edge sum), Morton codes, radix sort, Karras topology,
//          box propagation, finalize;   refit: reset, primitive boxes, propagation, finalize.
// Boxes are made with integer atomic min/max on order-preserving float keys, every leaf pushing its box into
// each ancestor: exact and order-free, so builds are deterministic and need no cross-group memory ordering.
import grid;
import scatter;

struct BuildArgs
{
    float* points;      // mesh: float3 packed vertices; boxes: float3 lowers
    int* indices;       // mesh: 3 per triangle;          boxes: (unused)
    float* uppers;      // boxes: float3 uppers
    uint* keys;         // n Morton codes (sorted with vals)
    uint* vals;         // n primitive ids
    float4* prim_lo;    // n primitive boxes (unsorted)
    float4* prim_hi;
    Atomic<uint>* node_keys;  // (2n-1) * 6 box keys
    Atomic<uint>* scene;      // 6 keys of the centroid box
    Atomic<int64_t>* edge_sum;  // mesh: fixed-point sum of edge lengths
    float4* lo;         // the Bvh arrays
    float4* hi;
    int* left;
    int* right;
    int* parent;
    int* prim;
    float* avg_edge;    // mesh: where Mesh.average_edge_length lives
    int n;
    int is_mesh;
};
[[vk::push_constant]] ConstantBuffer<BuildArgs> a;

static const float EDGE_SCALE = 1048576.0;  // 2^20: fixed-point edge lengths (to 1e-6 m, up to 8e12 m total)

int nodes() { return max(2 * a.n - 1, 1); }

[shader("compute")][numthreads(256, 1, 1)]
void bv_reset(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i < nodes())
    {
        for (int k = 0; k < 3; k++)
        {
            a.node_keys[6 * i + k].store(0xFFFFFFFFu);  // min slots start at the largest key
            a.node_keys[6 * i + 3 + k].store(0u);       // max slots at the smallest
        }
    }
    if (i == 0)
    {
        for (int k = 0; k < 3; k++) { a.scene[k].store(0xFFFFFFFFu); a.scene[3 + k].store(0u); }
        a.edge_sum[0].store(0);
    }
}

float3 pt(int i) { return float3(a.points[3 * i], a.points[3 * i + 1], a.points[3 * i + 2]); }

[shader("compute")][numthreads(256, 1, 1)]
void bv_prims(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i >= a.n) return;
    float3 lo, hi;
    if (a.is_mesh != 0)
    {
        float3 p = pt(a.indices[3 * i]), q = pt(a.indices[3 * i + 1]), r = pt(a.indices[3 * i + 2]);
        lo = min(p, min(q, r));
        hi = max(p, max(q, r));
        float e = length(p - q) + length(p - r) + length(r - q);
        a.edge_sum[0].add(to_fixed(e, EDGE_SCALE));
    }
    else
    {
        lo = pt(i);
        hi = float3(a.uppers[3 * i], a.uppers[3 * i + 1], a.uppers[3 * i + 2]);
    }
    a.prim_lo[i] = float4(lo, 0.0);
    a.prim_hi[i] = float4(hi, 0.0);
    float3 c = 0.5 * (lo + hi);
    for (int k = 0; k < 3; k++) { atomic_min_f(a.scene + k, c[k]); atomic_max_f(a.scene + 3 + k, c[k]); }
}

uint expand_bits(uint v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

[shader("compute")][numthreads(256, 1, 1)]
void bv_morton(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i >= a.n) return;
    float3 slo = float3(key_float(a.scene[0].load()), key_float(a.scene[1].load()), key_float(a.scene[2].load()));
    float3 shi = float3(key_float(a.scene[3].load()), key_float(a.scene[4].load()), key_float(a.scene[5].load()));
    float3 c = 0.5 * (a.prim_lo[i].xyz + a.prim_hi[i].xyz);
    float3 ext = max(shi - slo, float3(1e-30));
    float3 u = clamp((c - slo) / ext, 0.0, 1.0);
    uint3 q = uint3(min(u * 1024.0, float3(1023.0)));
    a.keys[i] = (expand_bits(q.x) << 2) | (expand_bits(q.y) << 1) | expand_bits(q.z);
    a.vals[i] = uint(i);
}

int delta(int i, int j)
{
    if (j < 0 || j >= a.n) return -1;
    uint ki = a.keys[i], kj = a.keys[j];
    if (ki == kj) { uint x = uint(i) ^ uint(j); return 32 + (31 - int(firstbithigh(x))); }
    return 31 - int(firstbithigh(ki ^ kj));
}

[shader("compute")][numthreads(256, 1, 1)]
void bv_topology(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i < a.n) a.prim[i] = int(a.vals[i]);
    if (i == 0) a.parent[0] = -1;
    if (i >= a.n - 1) return;
    int d = delta(i, i + 1) - delta(i, i - 1) >= 0 ? 1 : -1;
    int dmin = delta(i, i - d);
    int lmax = 2;
    while (delta(i, i + lmax * d) > dmin) lmax *= 2;
    int l = 0;
    for (int s = lmax / 2; s >= 1; s /= 2)
        if (delta(i, i + (l + s) * d) > dmin) l += s;
    int j = i + l * d;
    int dnode = delta(i, j);
    int s = 0;
    int step = l;
    do
    {
        step = (step + 1) >> 1;
        if (delta(i, i + (s + step) * d) > dnode) s += step;
    } while (step > 1);
    int gamma = i + s * d + min(d, 0);
    int leaf0 = a.n - 1;
    int lc = min(i, j) == gamma ? leaf0 + gamma : gamma;
    int rc = max(i, j) == gamma + 1 ? leaf0 + gamma + 1 : gamma + 1;
    a.left[i] = lc;
    a.right[i] = rc;
    a.parent[lc] = i;
    a.parent[rc] = i;
}

[shader("compute")][numthreads(256, 1, 1)]
void bv_propagate(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i >= a.n) return;
    int p = a.prim[i];
    float3 lo = a.prim_lo[p].xyz, hi = a.prim_hi[p].xyz;
    int node = a.n > 1 ? a.n - 1 + i : 0;
    int guard = 0;
    while (node >= 0 && guard < 4096)  // every ancestor of the leaf takes its box (exact, any order)
    {
        for (int k = 0; k < 3; k++)
        {
            atomic_min_f(a.node_keys + 6 * node + k, lo[k]);
            atomic_max_f(a.node_keys + 6 * node + 3 + k, hi[k]);
        }
        node = node == 0 ? -1 : a.parent[node];
        guard += 1;
    }
}

[shader("compute")][numthreads(256, 1, 1)]
void bv_finalize(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i == 0 && a.is_mesh != 0)
        a.avg_edge[0] = float(double(a.edge_sum[0].load()) / double(EDGE_SCALE) / double(3 * max(a.n, 1)));
    if (i >= nodes()) return;
    float3 lo, hi;
    for (int k = 0; k < 3; k++)
    {
        lo[k] = key_float(a.node_keys[6 * i + k].load());
        hi[k] = key_float(a.node_keys[6 * i + 3 + k].load());
    }
    a.lo[i] = float4(lo, 0.0);
    a.hi[i] = float4(hi, 0.0);
}
