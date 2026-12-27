// SPDX-License-Identifier: GPL-3.0-or-later
// FR4 in Slang: the real-time viewport's resources (block RT): the light cache glued to level-0 brick facings, the
// G-buffer the denoiser reads, and the cache reads the camera path makes. A port of orrunrender/cache.py (FieldCache,
// field_entry, field_smooth, field_samples_kernel) for field instances.
//
// Entry k of instance i = f_ibase[i] + s, s the store-local entry: a brick facing's res x res entries start at
// f_slot[6 b + facing] (-1 = none); a second sheet of the same facing (deeper than f_split[6 b + facing] cells along
// its axis) has the next res x res. An entry's update rays start at its own surface samples (f_s_off CSR into
// f_s_p, f_s_n, in its brick's cells), so it holds the light of its own patch, and it moves with its instance.
//
// One block, bound beside R on every dispatch of pt_main (a dummy with on = 0 for still renders): D3D12 gets one
// more descriptor table, no loose globals.

import res;
import field;

export static const bool FIELD_RELIEF = false;  // field.slang: no film relief in the FR1 core or the viewport

static const float FIELD_PLANE_TOL = 2.0;  // cells (at least): the smooth read skips entries this far off the hit's plane
static const int RATIO_SAMPLES = 4;        // N3c: unshadowed light samples at a camera hit that reads the cache
static const float SETTLED = 4.0;          // the camera reads an entry after this many updates

// ReSTIR DI (Bitterli et al. 2020) reservoir of one pixel's direct light from emissive triangles and lamps: the
// light point it holds, the shading point it was made for, how many candidates it stands for (M) and its unbiased
// contribution weight W.
struct Resv
{
    float4 y;  // xyz: the light point; w: its triangle (asfloat)
    float4 x;  // xyz: the shading point; w: M
    float4 n;  // xyz: the shading normal; w: W
};

struct RtRes
{
    int on;            // 1: the camera path reads the cache (and the frame writes the G-buffer)
    int res;           // entries a side of a brick facing (8, 4, 2, 1); 0 = no entries
    int smooth;        // 1: the camera reads the settled entries around its hit bilinearly (field_smooth)
    int gb_on;         // 1: write the G-buffer
    float lod_spread;  // FR5: camera rays' footprint growth per unit distance (2 tan(fov/2) / width); 0 = level 0 only
    RWStructuredBuffer<float4> e;    // xyz: irradiance (direct + indirect), w: update count
    RWStructuredBuffer<float4> ei;   // xyz: its indirect part, w: moving average of the update weight
    RWStructuredBuffer<float2> sus;  // N3c: unshadowed / shadowed direct light (luminance), moving averages
    StructuredBuffer<int> f_ibase;   // per instance: its first entry
    StructuredBuffer<int> f_soff;    // per instance: its store's first entry in the per-store arrays below
    StructuredBuffer<int> f_slot;    // per brick row x 6 facings: store-local first entry
    StructuredBuffer<float> f_split; // per brick row x 6: the depth (cells) between two sheets
    StructuredBuffer<float4> f_cen;  // per store entry: mean of its samples (brick cells), 1e30 = none
    StructuredBuffer<int> f_brick;   // per store entry: its brick row
    StructuredBuffer<int> f_s_off;   // per store entry (+1): its surface samples (CSR) ...
    StructuredBuffer<float4> f_s_p;  // ... in its brick's cells
    StructuredBuffer<float4> f_s_n;  // ... and their local unit normals
    StructuredBuffer<float4> f_o2w;  // per instance 3 rows: local -> world
    StructuredBuffer<int2> u_site;   // update sites: (instance, store-local entry) of every entry with samples
    int n_sites;
    // G-buffer (first camera hit): world point, shading normal (0 = sky), albedo, field instance (-1 = none)
    RWStructuredBuffer<float4> gb_pos;
    RWStructuredBuffer<float4> gb_nrm;
    RWStructuredBuffer<float4> gb_alb;
    RWStructuredBuffer<int> gb_ins;
    // ReSTIR DI at the camera hit (restir = 1): this frame's reservoirs (initial + temporal), the final ones
    // (after spatial reuse: next frame's history), and what the shading pass needs of each pixel's surface
    int restir;
    RWStructuredBuffer<Resv> rs_cur;
    RWStructuredBuffer<Resv> rs_fin;
    RWStructuredBuffer<float4> gb_mat;  // material, roughness, metallic, backfacing (-1 material: no reservoir)
    RWStructuredBuffer<float4> gb_ng;   // geometric normal (the side seen), w: the ray offset
};

ParameterBlock<RtRes> RT;

int facing_pick(float3 nl, int second)
{
    float3 ax = abs(nl);
    int a0 = 0;
    if (ax.y > ax[a0]) a0 = 1;
    if (ax.z > ax[a0]) a0 = 2;
    if (second == 1)
    {
        int a1 = (a0 + 1) % 3;
        int a2 = (a0 + 2) % 3;
        if (ax[a2] > ax[a1] || (ax[a2] == ax[a1] && a2 < a1)) a1 = a2;
        a0 = a1;
    }
    return 2 * a0 + (nl[a0] < 0.0 ? 1 : 0);
}

float2 facing_uv(int f, float3 p)
{
    int a = f / 2;
    if (a == 0) return p.yz;
    if (a == 1) return p.xz;
    return p.xy;
}

int facing_base(int b, int f, float depth)
{
    int s = RT.f_slot[6 * b + f];
    if (s >= 0 && depth > RT.f_split[6 * b + f]) s += RT.res * RT.res;
    return s;
}

int field_slot(int b, float3 p, float3 nl)
{
    int f = facing_pick(nl, 0);
    int s = facing_base(b, f, p[f / 2]);
    if (s < 0)
    {
        f = facing_pick(nl, 1);
        s = facing_base(b, f, p[f / 2]);
    }
    if (s < 0) return -1;
    int r = RT.res;
    float2 uv = facing_uv(f, p) * (float(r) / 8.0);
    int iu = clamp(int(floor(uv.x)), 0, r - 1);
    int iv = clamp(int(floor(uv.y)), 0, r - 1);
    return s + iv * r + iu;
}

// Index into the entries of a field hit seen along d (outside only: field surfaces are closed); -1 = none.
int field_entry(int inst, int b, float3 p, float3 nl, float3 ng, float3 d)
{
    if (RT.res == 0 || b < 0 || dot(ng, d) > 0.0) return -1;
    int s = field_slot(b, p, nl);
    if (s < 0) return -1;
    return RT.f_ibase[inst] + s;
}

struct FieldRead
{
    float w;
    float su;
    float ss;
    float3 ei;
    float3 e;
};

// FR4 smooth read: the settled entries of the hit's facing around p, bilinear between their patch centres and across
// brick borders (the neighbour brick's same facing); an entry whose samples lie off the hit's tangent plane (another
// sheet, the far side of a thin part) is left out, so light does not leak through.
FieldRead field_smooth(int inst, int b, float3 p, float3 nl)
{
    FieldRead o;
    o.w = 0.0; o.su = 0.0; o.ss = 0.0; o.ei = float3(0.0); o.e = float3(0.0);
    int f = facing_pick(nl, 0);
    if (facing_base(b, f, p[f / 2]) < 0) f = facing_pick(nl, 1);
    int a = f / 2;
    int ua = a == 0 ? 1 : 0;
    int va = a == 2 ? 1 : 2;
    int r = RT.res;
    float pc = 8.0 / float(r);
    float2 uv = facing_uv(f, p) / pc - float2(0.5, 0.5);
    int i0 = int(floor(uv.x));
    int j0 = int(floor(uv.y));
    float fu = uv.x - float(i0);
    float fv = uv.y - float(j0);
    float tol = max(FIELD_PLANE_TOL, 0.5 * pc);
    int base = RT.f_ibase[inst];
    int soff = RT.f_soff[inst];
    for (int k = 0; k < 4; k++)
    {
        int i = i0 + (k & 1);
        int j = j0 + (k >> 1);
        float w = ((k & 1) == 0 ? 1.0 - fu : fu) * ((k >> 1) == 0 ? 1.0 - fv : fv);
        if (w <= 0.0) continue;
        int3 o3 = int3(0);
        int ii = i;
        int jj = j;
        if (i < 0) { o3[ua] = -1; ii = i + r; }
        else if (i >= r) { o3[ua] = 1; ii = i - r; }
        if (j < 0) { o3[va] = -1; jj = j + r; }
        else if (j >= r) { o3[va] = 1; jj = j - r; }
        int bn = (o3.x == 0 && o3.y == 0 && o3.z == 0) ? b : find_near(b, o3);
        if (bn < 0) continue;
        float3 pn = p - float3(o3) * 8.0;
        int s = facing_base(bn, f, pn[a]);
        if (s < 0) continue;
        s = s + jj * r + ii;
        if (abs(dot(RT.f_cen[soff + s].xyz - pn, nl)) > tol) continue;
        int idx = base + s;
        float4 e = RT.e[idx];
        if (e.w >= SETTLED)
        {
            float2 su = RT.sus[idx];
            o.w += w;
            o.su += su.x * w;
            o.ss += su.y * w;
            o.ei += RT.ei[idx].xyz * w;
            o.e += e.xyz * w;
        }
    }
    if (o.w > 0.0)
    {
        float iw = 1.0 / o.w;
        o.su *= iw; o.ss *= iw; o.ei *= iw; o.e *= iw;
    }
    return o;
}

// The camera's read at its first hit (N3c): the shadowed / unshadowed ratio and the indirect light; w = 0: no read.
FieldRead camera_read(int inst, int b, float3 p, float3 nl, float3 ng, float3 d)
{
    FieldRead o;
    o.w = 0.0; o.su = 0.0; o.ss = 0.0; o.ei = float3(0.0); o.e = float3(0.0);
    if (RT.on == 0) return o;
    int k = field_entry(inst, b, p, nl, ng, d);
    if (k < 0) return o;
    float4 e = RT.e[k];
    if (e.w < SETTLED) return o;
    float2 su = RT.sus[k];
    o.w = 1.0; o.su = su.x; o.ss = su.y; o.ei = RT.ei[k].xyz; o.e = e.xyz;
    if (RT.smooth == 1)
    {
        FieldRead s = field_smooth(inst, b, p, nl);
        if (s.w > 0.0) { s.w = 1.0; return s; }
    }
    return o;
}

// Past the first hit: the cached irradiance where a diffuse-enough surface is hit (w = 0: none, trace on).
FieldRead bounce_read(int inst, int b, float3 p, float3 nl, float3 ng, float3 d)
{
    FieldRead o;
    o.w = 0.0; o.su = 0.0; o.ss = 0.0; o.ei = float3(0.0); o.e = float3(0.0);
    if (RT.on == 0) return o;
    int k = field_entry(inst, b, p, nl, ng, d);
    if (k < 0) return o;
    float4 e = RT.e[k];
    if (e.w <= 0.0) return o;
    o.w = 1.0;
    o.e = e.xyz;
    return o;
}

void gbuffer_write(int pix, float3 x, float3 n, float3 alb, int inst, int lvl = 0)
{
    if (RT.gb_on == 0) return;
    RT.gb_pos[pix] = float4(x, float(lvl));  // w: the brick level the camera ray hit (FR5)
    RT.gb_nrm[pix] = float4(n, 0.0);
    RT.gb_alb[pix] = float4(alb, 0.0);
    RT.gb_ins[pix] = inst;
}

// --- surface samples: one per level-0 cell the surface crosses (cache.py field_samples_kernel) -----------------------
struct SampleArgs
{
    int row0;      // first brick row of the store
    int n;         // its cells (rows x 512)
    RWStructuredBuffer<float4> sp;  // the samples found, in no order
    RWStructuredBuffer<float4> sn;
    RWStructuredBuffer<uint> cell;   // each one's cell: row from row0 * 512 + cell in the brick
    RWStructuredBuffer<uint> found;  // [0]: how many
    uint dispatch_w;
};
ParameterBlock<SampleArgs> g_samp;

[shader("compute")]
[numthreads(64, 1, 1)]
void cache_samples(uint3 tid: SV_DispatchThreadID)
{
    int t = int(tid.y * g_samp.dispatch_w + tid.x);
    if (t >= g_samp.n) return;
    int b = g_samp.row0 + t / 512;
    int c = t % 512;
    int cx = c % 8;
    int cy = (c / 8) % 8;
    int cz = c / 64;
    int base = b * APRON3;
    float lo = 1.0e30;
    float hi = -1.0e30;
    for (int k = 0; k < 8; k++)
    {
        float v = corner(base, cx + (k & 1), cy + ((k >> 1) & 1), cz + ((k >> 2) & 1));
        lo = min(lo, v);
        hi = max(hi, v);
    }
    if (lo > 0.0 || hi < 0.0) return;
    float3 p = float3(float(cx) + 0.5, float(cy) + 0.5, float(cz) + 0.5);
    for (int it = 0; it < 8; it++)
    {
        float dist = sample_brick_ef(b, p).x;
        float3 g = smooth_gradient(b, p);
        float g2 = dot(g, g);
        if (g2 <= 1.0e-12) return;
        p = p - g * (dist / g2);
    }
    if (abs(sample_brick_ef(b, p).x) > 0.02) return;
    float3 lo3 = float3(float(cx), float(cy), float(cz));
    if (any(p < lo3) || any(p >= lo3 + 1.0)) return;
    float3 g = smooth_gradient(b, p);
    if (length(g) <= 0.0) return;
    uint at;
    InterlockedAdd(g_samp.found[0], 1u, at);
    g_samp.sp[at] = float4(p, 1.0);
    g_samp.sn[at] = float4(normalize(g), 0.0);
    g_samp.cell[at] = uint(t);
}
