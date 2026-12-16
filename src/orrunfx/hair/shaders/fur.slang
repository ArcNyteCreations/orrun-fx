// SPDX-License-Identifier: GPL-3.0-or-later
// Fur at film density (hair H8, fur.py): render fibres made from the guides every frame, one thread per binding
// row, on the sims' Vulkan device. Ported from the Warp kernels it replaced; the maths is fur.py's numpy path.
// Entries: fur_vnormals (per skin point, gathering its triangles: no float atomics), fur_gnormals (per guide),
// fur_keep (level of detail -> frac, flag), fur_count (after simkit's scan of flag), fur_make (per kept row).

static const float PARTING_COS = 0.5;

struct Fur
{
    float* x; float* vn;             // (V, 3) posed skin, smooth normals (fur_vnormals writes them)
    int* tris; int* vt_start; int* vt_tri;  // skin triangles, point -> triangles CSR
    int* tri; float* uvw;            // (R, 3) follicles
    int* gi; float* gw;              // (R, 4) guides, weights
    float* len; float* frz; float* rank;  // (R,)
    float* gp; float* gn;            // (G, n, 3) guides now, (G, 3) their skin normals
    int* gtri; float* guvw;          // (G, 3) guide follicles
    float* taper;                    // (n,)
    uint* flag; uint* slot; float* frac;  // (R,)
    float* out; float* wid;          // (cap, n, 3), (cap, n)
    int* rows; int* near;            // (cap,)
    uint* count; uint* pad0;
    float4 vp0; float4 vp1; float4 vp2; float4 vp3;  // view_proj rows
    float4 eye_scale;                // eye xyz, scale_px
    float4 lod;                      // margin, budget, clump, clump_profile
    float4 look;                     // frizz, frizz_waves, gap, max_widen
    int4 use;                        // use_cam, use_vp, R, n
    int4 sizes;                      // V, G, 0, 0
};

struct Push { Fur* f; int base; int pad; };  // base: first item of this dispatch (batches)
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 ld3(float* a, int i) { return float3(a[3 * i], a[3 * i + 1], a[3 * i + 2]); }
void st3(float* a, int i, float3 v) { a[3 * i] = v.x; a[3 * i + 1] = v.y; a[3 * i + 2] = v.z; }
float3 unit(float3 v) { float l = length(v); return l > 1.0e-20 ? v / l : v; }

// the smallest rotation taking unit a to unit b, applied to v
float3 rotate(float3 a, float3 b, float3 v)
{
    float c = dot(a, b);
    float3 k = cross(a, b);
    return v * c + cross(k, v) + k * (dot(k, v) / max(1.0 + c, 1.0e-6));
}

float3 gpt(Fur f, int g, int j) { return ld3(f.gp, g * f.use.w + j); }

// a neighbour guide's weight, or 0 when it points across a parting from the nearest one
float weight(Fur f, int r, int k, float3 d0)
{
    int g = f.gi[4 * r + k];
    int n = f.use.w;
    if (k == 0 || dot(unit(gpt(f, g, n - 1) - gpt(f, g, 0)), d0) >= PARTING_COS)
        return f.gw[4 * r + k];
    return 0.0;
}

float3 root_of(Fur f, int r, out int a, out int b, out int c, out float3 w)
{
    a = f.tri[3 * r]; b = f.tri[3 * r + 1]; c = f.tri[3 * r + 2];
    w = ld3(f.uvw, r);
    return w.x * ld3(f.x, a) + w.y * ld3(f.x, b) + w.z * ld3(f.x, c);
}

[shader("compute")][numthreads(64, 1, 1)]
void fur_vnormals(uint3 tid: SV_DispatchThreadID)
{
    Fur f = *pc.f;
    int v = int(tid.x) + pc.base;
    if (v >= f.sizes.x) return;
    float3 s = float3(0.0);
    for (int i = f.vt_start[v]; i < f.vt_start[v + 1]; i++)
    {
        int t = f.vt_tri[i];
        float3 a = ld3(f.x, f.tris[3 * t]), b = ld3(f.x, f.tris[3 * t + 1]), c = ld3(f.x, f.tris[3 * t + 2]);
        s += cross(b - a, c - a);
    }
    st3(f.vn, v, s);
}

[shader("compute")][numthreads(64, 1, 1)]
void fur_gnormals(uint3 tid: SV_DispatchThreadID)
{
    Fur f = *pc.f;
    int g = int(tid.x) + pc.base;
    if (g >= f.sizes.y) return;
    float3 w = ld3(f.guvw, g);
    float3 n = w.x * unit(ld3(f.vn, f.gtri[3 * g])) + w.y * unit(ld3(f.vn, f.gtri[3 * g + 1]))
             + w.z * unit(ld3(f.vn, f.gtri[3 * g + 2]));
    st3(f.gn, g, unit(n));
}

[shader("compute")][numthreads(64, 1, 1)]
void fur_keep(uint3 tid: SV_DispatchThreadID)
{
    Fur f = *pc.f;
    int r = int(tid.x) + pc.base;
    if (r >= f.use.z) return;
    int a, b, c; float3 w;
    float3 root = root_of(f, r, a, b, c, w);
    float k = 1.0;
    if (f.use.x != 0)
    {
        float d = max(length(root - f.eye_scale.xyz), 1.0e-6);
        float s = f.eye_scale.w / d;
        k = min(1.0, s * s);
    }
    if (f.use.y != 0)
    {
        float4 p = float4(root, 1.0);
        float cx = dot(f.vp0, p), cy = dot(f.vp1, p), cw = dot(f.vp3, p);
        float lim = (1.0 + f.lod.x) * max(cw, 1.0e-9);
        if (cw <= 0.0 || abs(cx) > lim || abs(cy) > lim) k = 0.0;
    }
    k = k * f.lod.y;
    f.frac[r] = k;
    f.flag[r] = f.rank[r] < k ? 1u : 0u;
}

[shader("compute")][numthreads(1, 1, 1)]
void fur_count(uint3 tid: SV_DispatchThreadID)
{
    Fur f = *pc.f;
    int R = f.use.z;
    f.count[0] = R > 0 ? f.slot[R - 1] + f.flag[R - 1] : 0u;
}

[shader("compute")][numthreads(64, 1, 1)]
void fur_make(uint3 tid: SV_DispatchThreadID)
{
    Fur f = *pc.f;
    int r = int(tid.x) + pc.base;
    if (r >= f.use.z || f.flag[r] == 0u) return;
    int n = f.use.w;
    int o = int(f.slot[r]);
    f.rows[o] = r;
    int a, b, c; float3 w;
    float3 root = root_of(f, r, a, b, c, w);
    float3 nr = unit(w.x * unit(ld3(f.vn, a)) + w.y * unit(ld3(f.vn, b)) + w.z * unit(ld3(f.vn, c)));
    float widen = max(min(1.0 / max(f.frac[r], 1.0e-12), f.look.w), 1.0);
    int g0 = f.gi[4 * r];
    f.near[o] = g0;
    float L = f.len[r];
    float3 d0 = unit(gpt(f, g0, n - 1) - gpt(f, g0, 0));
    float wk[4];
    float wsum = 0.0;
    for (int k = 0; k < 4; k++) { wk[k] = weight(f, r, k, d0); wsum += wk[k]; }
    float3 tip = float3(0.0);
    for (int k = 0; k < 4; k++)
    {
        int g = f.gi[4 * r + k];
        tip += (wk[k] / wsum) * rotate(ld3(f.gn, g), nr, gpt(f, g, n - 1) - gpt(f, g, 0));
    }
    float3 dirn = unit(tip + 1.0e-12 * nr);
    float3 e = ld3(f.x, b) - ld3(f.x, a);
    float3 e1 = unit(e - dot(e, dirn) * dirn + 1.0e-9 * nr);
    float3 e2 = cross(dirn, e1);
    float clump = f.lod.z, profile = f.lod.w, frizz = f.look.x, waves = f.look.y, gap = f.look.z;
    for (int j = 0; j < n; j++)
    {
        float u = float(j) / float(n - 1);
        float3 q = float3(0.0);
        for (int k = 0; k < 4; k++)
        {
            int g = f.gi[4 * r + k];
            q += (wk[k] / wsum) * rotate(ld3(f.gn, g), nr, gpt(f, g, j) - gpt(f, g, 0));
        }
        float3 p = root + L * q;
        float amt = clump * pow(u, profile);
        p = p + amt * (gpt(f, g0, j) - p);
        if (frizz != 0.0)
        {
            float amp = frizz * pow(u, 1.5);
            float ph = f.frz[r] + 6.283185307179586 * waves * u;
            p = p + amp * cos(ph) * e1 + amp * sin(ph) * e2;
        }
        float rad = f.taper[j] * widen;
        if (j > 0)
        {
            float h = dot(p - root, nr);
            float lo = gap + rad;
            if (h < lo) p = p + (lo - h) * nr;
        }
        st3(f.out, o * n + j, p);
        f.wid[o * n + j] = rad;
    }
}
