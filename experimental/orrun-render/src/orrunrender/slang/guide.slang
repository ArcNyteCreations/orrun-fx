// SPDX-License-Identifier: GPL-3.0-or-later
// Film v2 path guiding (docs/plans/film-v2.md, M3): where light comes from at a surface, learnt while the frame
// renders, so bounce rays go where the light is. A spatial hash grid of cells (position quantised at a size that
// grows with the distance from the camera, as Binder et al. 2019's path-space filtering hash, times the normal's
// main axis) each holds a 64-bin histogram of incident radiance over the sphere: 8 equal-area bands in z times 8
// sectors in phi (Archimedes: equal bands of z have equal area), so a bin covers 4 pi / 64 sr. Paths record their
// vertices (cell, bin of the direction they left by, the light they had gathered so far, their throughput) and at
// their end splat the light that arrived along each direction into the cell (fixed-point atomics, D3D12-safe);
// guide_update turns the sums into a CDF between dispatches (blended with the last one, a uniform floor kept).
// Bounces then sample one-sample MIS between the BSDF and the cell (alpha each), so every direction keeps a
// non-zero pdf and the picture stays unbiased; the light samples' MIS uses the same mixture pdf.

static const float GD_PI = 3.14159265358979;
static const int GD_BINS = 64;
static const int GD_ROW = 65;          // per cell: 64 bins + the record count (training) / alpha (CDF)
static const int GD_PROBE = 8;         // linear probing of the hash table
static const float GD_FIX = 1024.0;    // fixed-point scale of the training sums
static const float GD_LI_MAX = 64.0;   // a record's radiance is clamped to this (guides only: no bias)
static const int GD_RECS = 4;          // vertices a path records

uniform RWStructuredBuffer<uint> g_gd_keys;   // cell checksums, 0 = empty
uniform RWStructuredBuffer<uint> g_gd_acc;    // training: cells x 65 (64 bins, count)
uniform RWStructuredBuffer<float> g_gd_cdf;   // guiding: cells x 65 (inclusive CDF of 64 bins, alpha)
uniform int g_gd_on;      // 0: no guiding (the cache is not read or written)
uniform int g_gd_mask;    // cells - 1 (a power of two)
uniform float g_gd_min;   // the finest cell size (scene units)
uniform float g_gd_px;    // cell size per unit of camera distance (pixel angle x pixels a cell spans)
uniform float4 g_gd_cam;  // camera position
uniform float g_gd_alpha; // share of bounce rays a trained cell guides

uint gd_pcg(uint v)
{
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// the cell key of a surface point: quantised position at its level, level, and the normal's main axis (6)
uint gd_key(float3 x, float3 n)
{
    float s0 = max(g_gd_min, 1.0e-6);
    float s = max(length(x - g_gd_cam.xyz) * g_gd_px, s0);
    int lvl = clamp(int(ceil(log2(s / s0))), 0, 30);
    float cs = s0 * exp2(float(lvl));
    int3 q = int3(floor(x / cs));
    float3 a = abs(n);
    int ax = a.x >= a.y && a.x >= a.z ? 0 : (a.y >= a.z ? 1 : 2);
    int face = ax * 2 + (n[ax] < 0.0 ? 1 : 0);
    uint h = gd_pcg(uint(q.x) ^ gd_pcg(uint(q.y) ^ gd_pcg(uint(q.z) ^ gd_pcg(uint(lvl * 6 + face)))));
    return h == 0u ? 1u : h;
}

// the cell's row, -1: not in the table (insert: claim a free slot)
int gd_find(uint key, bool insert)
{
    uint start = gd_pcg(key);
    for (int i = 0; i < GD_PROBE; i++)
    {
        int idx = int((start + uint(i)) & uint(g_gd_mask));
        uint k = g_gd_keys[idx];
        if (k == key) return idx;
        if (k == 0u)
        {
            if (!insert) return -1;
            uint prev;
            InterlockedCompareExchange(g_gd_keys[idx], 0u, key, prev);
            if (prev == 0u || prev == key) return idx;
        }
    }
    return -1;
}

int gd_bin(float3 w)
{
    int iz = clamp(int((w.z + 1.0) * 4.0), 0, 7);
    float phi = atan2(w.y, w.x);
    if (phi < 0.0) phi += 2.0 * GD_PI;
    int ip = clamp(int(phi * (8.0 / (2.0 * GD_PI))), 0, 7);
    return iz * 8 + ip;
}

// the cell's guiding share (0: untrained or no cell)
float gd_alpha(int cell)
{
    if (g_gd_on == 0 || cell < 0) return 0.0;
    return g_gd_cdf[cell * GD_ROW + 64];
}

// solid-angle pdf of direction w in the cell's histogram
float gd_pdf(int cell, float3 w)
{
    int b = gd_bin(w);
    float c1 = g_gd_cdf[cell * GD_ROW + b];
    float c0 = b > 0 ? g_gd_cdf[cell * GD_ROW + b - 1] : 0.0;
    return max(c1 - c0, 0.0) * (float(GD_BINS) / (4.0 * GD_PI));
}

// a direction from the cell's histogram (u: two uniforms)
float3 gd_sample(int cell, float2 u)
{
    int base = cell * GD_ROW;
    int lo = 0;
    int hi = 63;
    float t = u.x;
    for (int k = 0; k < 6; k++)  // first bin whose inclusive CDF exceeds u.x
    {
        int mid = (lo + hi) / 2;
        if (g_gd_cdf[base + mid] > t) hi = mid;
        else lo = mid + 1;
    }
    int b = min(lo, 63);
    float c1 = g_gd_cdf[base + b];
    float c0 = b > 0 ? g_gd_cdf[base + b - 1] : 0.0;
    float f = c1 > c0 ? clamp((t - c0) / (c1 - c0), 0.0, 0.999999) : 0.5;  // reuse the leftover of u.x
    int iz = b / 8;
    int ip = b % 8;
    float z = -1.0 + (float(iz) + f) * 0.25;
    float phi = (float(ip) + u.y) * (2.0 * GD_PI / 8.0);
    float r = sqrt(max(0.0, 1.0 - z * z));
    return float3(r * cos(phi), r * sin(phi), z);
}

// a finished path's record: the light that came along bin b into the cell
void gd_splat(int cell, int b, float li)
{
    if (cell < 0 || !(li > 0.0)) return;
    uint v = uint(min(li, GD_LI_MAX) * GD_FIX + 0.5);
    if (v > 0u) InterlockedAdd(g_gd_acc[cell * GD_ROW + b], v);
    InterlockedAdd(g_gd_acc[cell * GD_ROW + 64], 1u);
}

static const uint GD_MIN_RECORDS = 32u;  // a cell guides once it has seen this many records (in one update)

// between dispatches: each cell's sums -> its CDF (blended with the last one, 15% uniform kept), sums cleared
[shader("compute")]
[numthreads(64, 1, 1)]
void guide_update(uint3 tid: SV_DispatchThreadID)
{
    int cell = int(tid.y * 4096u + tid.x);  // dispatched as (4096, cells / 4096): film.py DISPATCH_W
    if (cell > g_gd_mask) return;
    int base = cell * GD_ROW;
    uint n = g_gd_acc[base + 64];
    if (n < GD_MIN_RECORDS) return;  // keep collecting
    float tot = 0.0;
    for (int b = 0; b < 64; b++) tot += float(g_gd_acc[base + b]);
    float old_a = g_gd_cdf[base + 64];
    float prev = 0.0;
    float run = 0.0;
    for (int b = 0; b < 64; b++)
    {
        float c = g_gd_cdf[base + b];
        float p_old = old_a > 0.0 ? c - prev : 1.0 / 64.0;
        prev = c;
        float p_new = tot > 0.0 ? float(g_gd_acc[base + b]) / tot : 1.0 / 64.0;
        float p = old_a > 0.0 ? 0.5 * p_old + 0.5 * p_new : p_new;
        p = 0.85 * p + 0.15 / 64.0;
        run += p;
        g_gd_cdf[base + b] = run;
        g_gd_acc[base + b] = 0u;
    }
    for (int b = 0; b < 64; b++) g_gd_cdf[base + b] = g_gd_cdf[base + b] / run;
    g_gd_cdf[base + 63] = 1.0;
    g_gd_cdf[base + 64] = g_gd_alpha;
    g_gd_acc[base + 64] = 0u;
}
