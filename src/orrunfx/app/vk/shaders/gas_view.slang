// SPDX-License-Identifier: GPL-3.0-or-later
// Smoke and fire in the viewport as a volume (owner rule: gas is never a surface or a cloud of dots).
//
// The gas arrives as the film renderer's sparse layout (orrunrender.volume: a leaf table over 8^3 leaves, 512 voxel
// rows per leaf, [x][y][z] in a row) so the viewport and Rendered read the same data with the same Principled
// Volume look (soot colour, absorption, Henyey-Greenstein phase, Cycles' blackbody emission).
//
// - gas_light: per voxel, the transmittance towards the key light and straight up (the sky), marched through the
//   leaves once per gas frame or light change (the real-time "transmittance grid" of Smolder, IOI 2026, and of
//   Hillaire's and Wrenninge's cloud renderers);
// - gas_march: per pixel, a ray march from the eye through the leaf grid to the scene depth, empty leaves skipped,
//   jittered start; in-scattering from the key light uses Wrenninge's multiple-scattering octaves (Oz 2013:
//   extinction, phase anisotropy and contribution each scaled by 1/2 per octave), plus the sky through the up
//   transmittance, plus blackbody emission. Composited over the frame in place:
//   mode 0 linear HDR (Lit, before AgX), mode 1 sRGB-encoded RGBA8 (the flat views: Solid, Wire, X-ray, Color).

static const float PI = 3.14159265;
static const float SIGMA_SB = 5.670373e-8 * 1.0e-6 / 3.14159265;  // Cycles' blackbody scale (volume.slang)
static const float BB_STEP = 20.0;
static const int BB_ROWS = 2501;
static const float BB_MIN_K = 400.0;
static const int LIGHT_STEPS = 96;  // voxels marched towards the light (past that the smoke is ~opaque anyway)
static const int MAX_STEPS = 768;

struct GasView {
    StructuredBuffer<int> leaf;     // [z][y][x] over the leaf grid: row, or -1
    StructuredBuffer<int4> tiles;   // each row's leaf coordinates
    StructuredBuffer<float> dens;   // rows x 512
    StructuredBuffer<float> temp;   // rows x 512 (or one row of zeros)
    StructuredBuffer<float> flame;  // rows x 512 (or one row of zeros)
    RWStructuredBuffer<float2> light;  // rows x 512: transmittance to the key light, to the sky
    StructuredBuffer<float4> bb;    // blackbody table: rgb of luminance 1, w: norm
    Texture2D<float> depth;         // the frame's depth (Vulkan, 0..1)
    RWTexture2D<float4> dst;        // composited in place
    float4x4 inv_view_proj;
    float4 eye;
    float4 org;       // xyz: centre of voxel 0, w: voxel size
    int4 lo;          // leaf grid origin (leaf coordinates); w: rows
    int4 dim;         // leaf grid size; w: 1 temperature, 2 flame
    float4 key_dir;   // towards the light
    float4 key_col;   // its radiance
    float4 sky;       // ambient radiance from above
    float4 col;       // scattering colour; w: anisotropy g
    float4 kab;       // absorption factor max(1 - sqrt(absorption colour), 0); w: blackbody input
    float4 misc;      // x: density scale (per metre), y: temperature offset (ambient K), z: step (voxels), w: jitter seed
    int4 view;        // x0, y0, w, h of the view in the target
    int mode;
    int pad0;
    int pad1;
    int pad2;
};
ParameterBlock<GasView> V;

int row_at(int3 t) {
    int3 i = t - V.lo.xyz;
    if (any(i < 0) || any(i >= V.dim.xyz)) return -1;
    return V.leaf[(i.z * V.dim.y + i.y) * V.dim.x + i.x];
}

int3 floor_div8(int3 v) { return int3(floor(float3(v) / 8.0)); }

// index of voxel v in the row buffers, or -1 outside every leaf
int voxel_index(int3 v) {
    int3 t = floor_div8(v);
    int r = row_at(t);
    if (r < 0) return -1;
    int3 l = v - t * 8;
    return r * 512 + (l.x * 8 + l.y) * 8 + l.z;
}

struct Corners {
    int i[8];
    float w[8];
};

Corners corners(float3 q) {  // q: voxel coordinates (voxel centres at integers)
    Corners c;
    float3 f0 = floor(q);
    int3 b = int3(f0);
    float3 f = q - f0;
    for (int n = 0; n < 8; n++) {
        int3 o = int3(n >> 2, (n >> 1) & 1, n & 1);
        c.i[n] = voxel_index(b + o);
        float3 w3 = lerp(1.0 - f, f, float3(o));
        c.w[n] = w3.x * w3.y * w3.z;
    }
    return c;
}

float read(Corners c, int which) {
    float s = 0.0;
    for (int n = 0; n < 8; n++) {
        if (c.i[n] < 0) continue;
        float x = which == 0 ? V.dens[c.i[n]] : (which == 1 ? V.temp[c.i[n]] : V.flame[c.i[n]]);
        s += x * c.w[n];
    }
    return s;
}

float2 read_light(Corners c) {
    float2 s = float2(0.0);
    float wsum = 0.0;
    for (int n = 0; n < 8; n++) {
        if (c.i[n] < 0) continue;
        s += V.light[c.i[n]] * c.w[n];
        wsum += c.w[n];
    }
    return wsum > 0.0 ? s / wsum : float2(1.0);
}

float dens_nearest(float3 q) {
    int i = voxel_index(int3(floor(q + 0.5)));
    return i < 0 ? 0.0 : V.dens[i];
}

// grey extinction per unit density (the light march only needs one channel)
float ext_grey() {
    float3 e = V.col.rgb + max(1.0 - V.col.rgb, 0.0) * V.kab.rgb;
    return (e.x + e.y + e.z) / 3.0;
}

// optical depth along +dir from voxel coordinates q (nearest reads, one voxel a step, empty leaves skipped)
float optical_depth(float3 q, float3 dir) {
    float tau = 0.0;
    float3 p = q;
    for (int s = 0; s < LIGHT_STEPS; s++) {
        p += dir;
        int3 v = int3(floor(p + 0.5));
        int3 t = floor_div8(v);
        int3 i = t - V.lo.xyz;
        if (any(i < 0) || any(i >= V.dim.xyz)) break;  // left the leaf grid: nothing more to cross
        tau += dens_nearest(p);
    }
    return tau * V.misc.x * ext_grey() * V.org.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gas_light(uint3 tid : SV_DispatchThreadID) {
    int n = int(tid.x);
    if (n >= V.lo.w * 512) return;
    int r = n / 512, k = n % 512;
    int3 l = int3(k / 64, (k / 8) % 8, k % 8);
    float3 q = float3(V.tiles[r].xyz * 8 + l);
    float3 L = normalize(V.key_dir.xyz);
    V.light[n] = float2(exp(-optical_depth(q, L)), exp(-optical_depth(q, float3(0.0, 0.0, 1.0))));
}

float hg(float c, float g) {
    float d = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * PI * d * sqrt(max(d, 1e-6)));
}

float4 bb_row(float t) {
    float x = clamp(t / BB_STEP, 0.0, float(BB_ROWS - 1) - 1.0e-3);
    int i = int(x);
    float f = x - float(i);
    return V.bb[i] * (1.0 - f) + V.bb[i + 1] * f;
}

float3 emission(Corners c) {
    float b = V.kab.w;
    if (b <= 0.0) return float3(0.0);
    if ((V.dim.w & 2) != 0) b *= read(c, 2);
    if (b <= 0.0) return float3(0.0);
    float t = V.misc.y + ((V.dim.w & 1) != 0 ? read(c, 1) : 0.0);
    if (t < BB_MIN_K) return float3(0.0);
    float t2 = t * t;
    return bb_row(t).rgb * SIGMA_SB * (1.0 + b * (t2 * t2 - 1.0));
}

float3 to_linear(float3 c) { return select(c <= 0.04045, c / 12.92, pow((c + 0.055) / 1.055, 2.4)); }
float3 to_srgb(float3 c) {
    c = max(c, 0.0);
    return select(c <= 0.0031308, c * 12.92, 1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

uint hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// ray (o + t d, t in voxel units of length) against the leaf grid's box; returns (t0, t1)
float2 grid_hits(float3 o, float3 d) {
    float3 lo = float3(V.lo.xyz * 8) - 0.5;
    float3 hi = float3((V.lo.xyz + V.dim.xyz) * 8) - 0.5;
    float3 inv = 1.0 / select(abs(d) < 1e-8, float3(1e-8), d);
    float3 a = (lo - o) * inv, b = (hi - o) * inv;
    float3 mn = min(a, b), mx = max(a, b);
    return float2(max(max(mn.x, mn.y), max(mn.z, 0.0)), min(min(mx.x, mx.y), mx.z));
}

// distance along the ray (voxel units) to leave leaf t
float leaf_exit(float3 o, float3 d, int3 t, float tcur) {
    float3 lo = float3(t * 8) - 0.5, hi = lo + 8.0;
    float3 inv = 1.0 / select(abs(d) < 1e-8, float3(1e-8), d);
    float3 a = (lo - o) * inv, b = (hi - o) * inv;
    float3 mx = max(a, b);
    return max(min(min(mx.x, mx.y), mx.z), tcur);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gas_march(uint3 tid : SV_DispatchThreadID) {
    int2 pv = int2(tid.xy);
    if (any(pv >= V.view.zw)) return;
    int2 p = pv + V.view.xy;
    float2 ndc = float2((pv.x + 0.5) / V.view.z * 2.0 - 1.0, 1.0 - (pv.y + 0.5) / V.view.w * 2.0);
    float d01 = V.depth.Load(int3(p, 0));
    float4 far4 = mul(V.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 eye = V.eye.xyz;
    float3 dir = normalize(far4.xyz / far4.w - eye);
    float vs = V.org.w;
    // everything in voxel coordinates from here: q = (world - org) / vs
    float3 o = (eye - V.org.xyz) / vs;
    float2 tt = grid_hits(o, dir);
    float t_scene = 1e30;
    if (d01 < 1.0) {
        float4 s4 = mul(V.inv_view_proj, float4(ndc, d01, 1.0));
        t_scene = length(s4.xyz / s4.w - eye) / vs;
    }
    float t1 = min(tt.y, t_scene);
    if (tt.x >= t1) return;
    float step = V.misc.z;
    float jit = float(hash(uint(p.x) * 1973u + uint(p.y) * 9277u + asuint(V.misc.w)) & 0xffffu) / 65536.0;
    float t = tt.x + jit * step;
    float3 T = float3(1.0);
    float3 Ls = float3(0.0);
    float3 L = normalize(V.key_dir.xyz);
    // cosine between the view ray and the direction to the light: looking into the light is forward scattering
    float cosv = dot(dir, L);
    float g = V.col.w;
    float3 ext = V.col.rgb + max(1.0 - V.col.rgb, 0.0) * V.kab.rgb;
    float ds = step * vs;  // metres per step
    for (int s = 0; s < MAX_STEPS && t < t1; s++) {
        float3 q = o + dir * t;
        int3 lt = floor_div8(int3(floor(q + 0.5)));
        if (row_at(lt) < 0) {  // an empty leaf: jump to where the ray leaves it
            float te = leaf_exit(o, dir, lt, t);
            t = te + step * (0.01 + 0.99 * jit);
            continue;
        }
        Corners c = corners(q);
        float rho = read(c, 0) * V.misc.x;
        float3 em = emission(c);
        if (rho > 1e-5 || any(em > 0.0)) {
            float3 st = rho * ext;
            float3 tr = exp(-st * ds);
            float2 lt2 = read_light(c);
            // the light's transmittance in octaves (extinction halved each time), each with its own phase lobe
            float key = hg(cosv, g) * lt2.x + 0.5 * hg(cosv, 0.5 * g) * sqrt(lt2.x)
                        + 0.25 * hg(cosv, 0.25 * g) * pow(lt2.x, 0.25);
            float3 src = rho * V.col.rgb * (V.key_col.rgb * key + V.sky.rgb * lt2.y) + em;
            // integrate the source over the step with the step's own falloff (Hillaire 2016)
            float3 integ = select(st > 1e-6, src * (1.0 - tr) / max(st, 1e-6), src * ds);
            Ls += T * integ;
            T *= tr;
            if (max(max(T.x, T.y), T.z) < 0.004) { T = float3(0.0); break; }
        }
        t += step;
    }
    float4 base = V.dst[p];
    if (V.mode == 0) {
        V.dst[p] = float4(base.rgb * T + Ls, base.a);
    } else {
        float3 lin = to_linear(base.rgb) * T + Ls;
        V.dst[p] = float4(to_srgb(lin), base.a);
    }
}
