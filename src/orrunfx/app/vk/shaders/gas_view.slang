// SPDX-License-Identifier: GPL-3.0-or-later
// Smoke and fire in the viewport as a volume (owner rule: gas is never a surface or a cloud of dots).
//
// The gas arrives as the film renderer's sparse layout (orrunrender.volume: a leaf table over 8^3 leaves, 512 voxel
// rows per leaf, [x][y][z] in a row) so the viewport and Rendered read the same data with the same Principled
// Volume look (soot colour, absorption, Henyey-Greenstein phase, Cycles' blackbody emission).
//
// - gas_light: per voxel, the transmittance towards the key light and straight up (the sky), marched through the
//   leaves once per gas frame or light change (the real-time "transmittance grid" of Smolder, IOI 2026, and of
//   Hillaire's and Wrenninge's cloud renderers), also straight down (the ground's bounce light) and the fire's
//   glow each voxel sees (the real-time form of Houdini Pyro's scatter field: nearby emission, attenuated);
// - gas_march: per pixel, a ray march from the eye through the leaf grid to the scene depth, empty leaves skipped,
//   jittered start; in-scattering from the key light uses Wrenninge's multiple-scattering octaves (Oz 2013:
//   extinction, phase anisotropy and contribution each scaled by 1/2 per octave), plus the sky through the up
//   transmittance, plus the ground below, plus the fire's glow, plus blackbody emission. The scene behind gets the
//   gas's shadow (its transmittance towards the key light takes that share of the light off). Composited in place:
//   mode 0 linear HDR (Lit, before AgX), mode 1 sRGB-encoded RGBA8 (the flat views: Solid, Wire, X-ray, Color).

static const float PI = 3.14159265;
static const float SIGMA_SB = 5.670373e-8 * 1.0e-6 / 3.14159265;  // Cycles' blackbody scale (volume.slang)
static const float BB_STEP = 20.0;
static const int BB_ROWS = 2501;
static const float BB_MIN_K = 400.0;
static const float SOOT_K = 8.75;  // orrunrender.volume SOOT_K, SOOT_WHITE_K: soot fires (volume.slang has the same)
static const float SOOT_WHITE_K = 1800.0;
static const int LIGHT_STEPS = 96;  // voxels marched towards the light (past that the smoke is ~opaque anyway)
static const int MAX_STEPS = 768;

struct GasView {
    StructuredBuffer<int> leaf;     // [z][y][x] over the leaf grid: row, or -1
    StructuredBuffer<int4> tiles;   // each row's leaf coordinates
    StructuredBuffer<float> dens;   // rows x 512
    StructuredBuffer<float> temp;   // rows x 512 (or one row of zeros)
    StructuredBuffer<float> flame;  // rows x 512 (or one row of zeros)
    RWStructuredBuffer<float4> light;  // rows x 512: transmittance to the key light, to the sky, to the ground
    RWStructuredBuffer<float4> glow;   // rows x 512: radiance from the fire's nearby emission
    RWStructuredBuffer<float4> many;   // rows x 512 (clouds): fluence of the light scattered many times, per unit of
                                       // key light, sky and ground
    StructuredBuffer<float4> bb;    // blackbody table: rgb of luminance 1, w: norm
    Texture2D<float> depth;         // the frame's depth (Vulkan, 0..1)
    RWTexture2D<float4> dst;        // composited in place
    float4x4 inv_view_proj;
    float4 eye;
    float4 org;       // xyz: centre of voxel 0, w: voxel size
    int4 lo;          // leaf grid origin (leaf coordinates); w: rows
    int4 dim;         // leaf grid size; w: 1 temperature, 2 flame, 4 the flame is soot in ppm
    float4 key_dir;   // towards the light
    float4 key_col;   // its radiance
    float4 sky;       // ambient radiance from above
    float4 ground;    // radiance from below (the lit floor); w: the key light's share of the scene's light (shadow)
    float4 oct;       // x: octave contribution a = min(albedo, 1/2), y: octaves, z: 1 = fire glow on
    float4 col;       // scattering colour; w: anisotropy g
    float4 kab;       // absorption factor max(1 - sqrt(absorption colour), 0); w: blackbody input
    float4 fire_tint; // colour on the fire's light
    float4 misc;      // x: density scale (per metre), y: temperature offset (ambient K), z: step (voxels), w: jitter seed
    int4 view;        // x0, y0, w, h of the view in the target
    int mode;
    int cloud;    // 1: a cloud (light bounces on without loss: diffusion, gas_many, instead of octaves)
    int parity;   // gas_many: the half of the voxels this sweep updates
    float relax;  // gas_many: over-relaxation
    float dark;   // clouds: share of the light lost at every scattering
    float4 flash[15];  // lamps inside a cloud (lightning): xyz in voxels, w: share of their light
    int flashes;
    int period;        // rows that show again every so many voxels across (weather/cover.py), 0: none
    float4 flash_col;  // all the lamps' power [W] per channel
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

float4 read4(Corners c, bool fire) {
    float4 s = float4(0.0);
    float wsum = 0.0;
    for (int n = 0; n < 8; n++) {
        if (c.i[n] < 0) continue;
        s += (fire ? V.glow[c.i[n]] : V.light[c.i[n]]) * c.w[n];
        wsum += c.w[n];
    }
    return wsum > 0.0 ? s / wsum : (fire ? float4(0.0) : float4(1.0));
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

// optical depth along +dir from voxel coordinates q: trilinear reads one voxel apart from a jittered start (nearest
// reads on a fixed lattice printed stripes on the smoke)
float optical_depth(float3 q, float3 dir, float jit) {
    float tau = 0.0;
    float3 p = q + dir * (jit - 1.0);
    for (int s = 0; s < LIGHT_STEPS; s++) {
        p += dir;
        int3 i = floor_div8(int3(floor(p + 0.5))) - V.lo.xyz;
        if (any(i < 0) || any(i >= V.dim.xyz)) break;  // left the leaf grid: nothing more to cross
        tau += read(corners(p), 0);
    }
    return tau * V.misc.x * ext_grey() * V.org.w;
}

// transmittance of the whole sky (up = 1) or ground (up = -1), averaged over five directions, weighted by the light
// each brings (a cloud's sides see the sky as well as its top)
float hemisphere(float3 q, float up, float jit) {
    float s = exp(-optical_depth(q, float3(0.0, 0.0, up), jit));
    for (int k = 0; k < 4; k++) {
        float3 d = float3(k == 0 ? 0.866 : (k == 1 ? -0.866 : 0.0), k == 2 ? 0.866 : (k == 3 ? -0.866 : 0.0), 0.5 * up);
        s += exp(-optical_depth(q, d, jit));
    }
    return s / 5.0;
}

uint hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

float jitter(uint a, uint b) { return float(hash(a * 1973u + b * 9277u) & 0xffffu) / 65536.0; }

[shader("compute")]
[numthreads(64, 1, 1)]
void gas_light(uint3 tid : SV_DispatchThreadID) {
    int n = int(tid.x);
    if (n >= V.lo.w * 512) return;
    int r = n / 512, k = n % 512;
    int3 l = int3(k / 64, (k / 8) % 8, k % 8);
    float3 q = float3(V.tiles[r].xyz * 8 + l);
    float3 L = normalize(V.key_dir.xyz);
    float j = jitter(uint(n), 7u);
    V.light[n] = float4(exp(-optical_depth(q, L, j)), exp(-optical_depth(q, float3(0.0, 0.0, 1.0), j)),
                        exp(-optical_depth(q, float3(0.0, 0.0, -1.0), j)), 0.0);
    if (V.cloud != 0) {
        V.light[n].y = hemisphere(q, 1.0, j);
        V.light[n].z = hemisphere(q, -1.0, j);
        V.many[n] = float4(0.0);
        return;
    }
    if (V.oct.z <= 0.0) return;
    // the fire's glow: emission along the 6 axes and 8 diagonals, attenuated by the smoke between, averaged over
    // the sphere (radiance from up to 16 voxels away, as a ray through the flame would see it)
    float3 sum = float3(0.0);
    float kod = V.misc.x * ext_grey() * V.org.w;  // optical depth per voxel per unit density
    for (int d = 0; d < 14; d++) {
        float3 dir = d < 6 ? float3(d == 0 ? 1 : (d == 1 ? -1 : 0), d == 2 ? 1 : (d == 3 ? -1 : 0),
                                    d == 4 ? 1 : (d == 5 ? -1 : 0))
                           : normalize(float3((d & 1) != 0 ? 1 : -1, (d & 2) != 0 ? 1 : -1, (d & 4) != 0 ? 1 : -1));
        float tau = 0.0;
        float3 acc = float3(0.0);
        for (int s = 1; s <= 8; s++) {
            float3 p = q + dir * (2.0 * float(s) - 1.0 + j);
            int3 i = floor_div8(int3(floor(p + 0.5))) - V.lo.xyz;
            if (any(i < 0) || any(i >= V.dim.xyz)) break;
            Corners c = corners(p);
            float3 em = emission(c);
            float rho = read(c, 0);
            // radiance the 2-voxel segment sends this way (its emission integrated with its own falloff, as the
            // march does), seen through the smoke before it
            float od = rho * kod * 2.0 + soot_ext(c) * 2.0 * V.org.w;
            float len = 2.0 * V.org.w;
            acc += exp(-tau) * (od > 1e-4 ? em * len * (1.0 - exp(-od)) / od : em * len);
            tau += od;
            if (tau > 6.0) break;
        }
        sum += acc;
    }
    V.glow[n] = float4(max(sum / 14.0, 0.0), 0.0);  // (deep red blackbody rows dip below 0 in blue)
}

// Light that has bounced many times in a cloud: the diffusion approximation (Stam 1995; Koerner et al. 2014) on the
// voxels, red-black over-relaxation. Fluence phi: div(D grad phi) = -source, D = 1 / (3 sigma_tr), sigma_tr = (1 - g)
// sigma (1 - (1 - dark) g with ``dark`` lost at every scattering, which drains the fluence); a clear neighbour is vacuum (Marshak: a quarter of the fluence leaves through the face
// both ways, J = phi / 2). The source is the first transport collision of the key, the sky and the ground's light.
float transport_share() { return 1.0 - (1.0 - V.dark) * V.col.w; }

static const float CLEAR_TAU = 0.004;  // a voxel thinner than this (transport optical depth) counts as clear air

// from lamp ``k`` to voxel ``q``; a row that is shown again all over the sky counts from the nearest lamp among its places
float3 from_flash(float3 q, int k, bool wrap) {
    float3 d = q - V.flash[k].xyz;
    if (wrap && V.period > 0) d.xy -= float(V.period) * round(d.xy / float(V.period));
    return d;
}

static const float FLASH_BLUR = 2.5;  // voxels: the source is a soft ball this wide

[shader("compute")]
[numthreads(64, 1, 1)]
void gas_many(uint3 tid : SV_DispatchThreadID) {
    int m = int(tid.x);
    if (m >= V.lo.w * 256) return;
    int r = m / 256, k = m % 256;
    int3 l = int3(k / 32, (k / 4) % 8, 0);
    l.z = 2 * (k % 4) + ((l.x + l.y + V.parity) & 1);
    int n = r * 512 + (l.x * 8 + l.y) * 8 + l.z;
    float scale = V.misc.x * ext_grey() * V.org.w * transport_share();  // transport optical depth of a voxel per density
    float ti = V.dens[n] * scale;
    if (ti < CLEAR_TAU) return;
    int3 v = V.tiles[r].xyz * 8 + l;
    float4 sum = float4(0.0);
    float diag = V.dark * ti / transport_share();
    for (int q = 0; q < 6; q++) {
        int3 o = int3(0);
        o[q >> 1] = (q & 1) * 2 - 1;
        int j = voxel_index(v + o);
        float tj = j < 0 ? 0.0 : V.dens[j] * scale;
        if (tj < CLEAR_TAU) { diag += 1.0 / (2.0 + 1.5 * ti); continue; }
        float c = 1.0 / (1.5 * (ti + tj) + 0.5);  // (+ 1/2: thin voxels pass light no faster than it flies)
        diag += c;
        sum += c * V.many[j];
    }
    // the light's first transport collision in this voxel, from the light at its middle (2 sinh(t / 2): its mean
    // over the voxel; at most e times the middle's)
    float g1 = transport_share();
    float4 lt = V.light[n];
    float4 src = float4(pow(lt.x, g1), 6.2831853 * pow(lt.y, g1), 6.2831853 * pow(lt.z, g1), 0.0)
                 * min(2.0 * sinh(0.5 * min(ti, 8.0)), 2.7);
    // the lamps: watts given off in the voxel over the area of its face, a soft ball's worth together
    for (int e = 0; e < V.flashes; e++) {
        float3 d = from_flash(float3(v), e, true);
        float r2 = dot(d, d) / (FLASH_BLUR * FLASH_BLUR);
        if (r2 < 16.0) src.w += V.flash[e].w * exp(-0.5 * r2) / (15.7496 * FLASH_BLUR * FLASH_BLUR * FLASH_BLUR * V.org.w * V.org.w);
    }
    V.many[n] = lerp(V.many[n], (sum + src) / diag, V.relax);
}

float4 read_many(Corners c) {
    float4 s = float4(0.0);
    float w = 0.0;
    for (int n = 0; n < 8; n++) {
        if (c.i[n] < 0 || V.dens[c.i[n]] <= 0.0) continue;
        s += V.many[c.i[n]] * c.w[n];
        w += c.w[n];
    }
    return w > 0.0 ? s / w : float4(0.0);
}

// How a cloud's light divides between what bounced on (x) and what only bent on its way (y; z: how much of the phase
// function's sharpness it keeps), for the key light and for the sky: fitted to film renders of lumpy clouds of
// optical depth 20, 60 and 200 lit from four sides (tests/weather/test_cloud_look.py). Within 10 % of them; a thin cloud
// (5) lit from the camera's side comes out up to a quarter bright.
static const float3 CLOUD_KEY = float3(1.18, 1.40, 0.8);
static const float2 CLOUD_SKY = float2(0.37, 1.80);
static const float CLOUD_LAMP = 0.92;  // and for a lamp inside it: within a fifth at optical depths 20 and 60

float hg(float c, float g) {
    float d = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * PI * d * sqrt(max(d, 1e-6)));
}

// the lamps' light where they really are, not in every copy of the patch they light
float near_flash(float3 q) {
    if (V.period <= 0) return 1.0;
    float s = 0.0;
    for (int e = 0; e < V.flashes; e++) {
        float2 d = from_flash(q, e, false).xy / (0.5 * float(V.period));
        s = max(s, smoothstep(1.0, 0.6, length(d)));
    }
    return s;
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
    if ((V.dim.w & 4) != 0)  // soot: its absorption times Planck's light (volume.slang vol_emit)
        return V.fire_tint.rgb * max(bb_row(1.0 / (1.0 / t - 3.9e-5)).rgb, 0.0)
             * (b * SOOT_K * bb_row(SOOT_WHITE_K).w / max(bb_row(t).w, 1e-30));
    float t2 = t * t;
    return V.fire_tint.rgb * bb_row(t).rgb * SIGMA_SB * (1.0 + b * (t2 * t2 - 1.0));
}

// what glowing soot itself absorbs, per metre
float soot_ext(Corners c) { return (V.dim.w & 4) != 0 ? SOOT_K * read(c, 2) : 0.0; }

float3 to_linear(float3 c) { return select(c <= 0.04045, c / 12.92, pow((c + 0.055) / 1.055, 2.4)); }
float3 to_srgb(float3 c) {
    c = max(c, 0.0);
    return select(c <= 0.0031308, c * 12.92, 1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

// the flat views have no tone mapper: roll bright fire off above 0.8 instead of clipping it flat
float3 soft_clip(float3 c) {
    return select(c < 0.8, c, 0.8 + 0.2 * (1.0 - exp(-(c - 0.8) / 0.2)));
}

// interleaved gradient noise (Jimenez 2014): an even, blue-ish march start per pixel, moved each frame
float ign(int2 p, float frame) {
    float2 q = float2(p) + 5.588238 * frame;
    return frac(52.9829189 * frac(0.06711056 * q.x + 0.00583715 * q.y));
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
    if (V.eye.w > 0.0) {  // orthographic: parallel rays, each from its own place
        float4 near4 = mul(V.inv_view_proj, float4(ndc, 0.0, 1.0));
        eye = near4.xyz / near4.w;
        dir = normalize(far4.xyz / far4.w - eye);
    }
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
    float jit = ign(p, V.misc.w);
    float3 L = normalize(V.key_dir.xyz);
    // the gas's shadow on the scene behind: its optical depth from the surface towards the key light
    float shade = 1.0;
    if (d01 < 1.0 && V.ground.w > 0.0) {
        float3 qs = o + dir * t_scene;
        float2 th = grid_hits(qs, L);
        if (th.x < th.y) shade = 1.0 - V.ground.w * (1.0 - exp(-optical_depth(qs + L * th.x, L, jit)));
    }
    if (tt.x >= t1) {
        if (shade < 1.0) {
            float4 b0 = V.dst[p];
            V.dst[p] = float4(V.mode == 0 ? b0.rgb * shade : to_srgb(to_linear(b0.rgb) * shade), b0.a);
        }
        return;
    }
    float step = V.misc.z;
    float t = tt.x + jit * step;
    float3 T = float3(1.0);
    float3 Ls = float3(0.0);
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
            float3 st = rho * ext + soot_ext(c);
            float3 tr = exp(-st * ds);
            float4 lt4 = read4(c, false);
            // the light's transmittance in octaves (extinction and anisotropy halved each time, contribution
            // a = min(albedo, 1/2) each time; Wrenninge 2013)
            float key = 0.0, a = 1.0, b = 1.0;
            for (int o8 = 0; o8 < int(V.oct.y); o8++) {
                key += a * hg(cosv, b * g) * pow(lt4.x, b);
                a *= V.oct.x;
                b *= 0.5;
            }
            // the whole sphere's ambient: sky from above, the lit floor from below, octave-softened
            float3 amb = 0.5 * V.sky.rgb * sqrt(lt4.y) + 0.5 * V.ground.rgb * sqrt(lt4.z);
            float3 fire = V.oct.z > 0.0 ? read4(c, true).rgb : float3(0.0);
            if (V.cloud != 0) {
                // all that bounced on, seen through the transport extinction (light that only bent a little on its way
                // out still gets out), and what bent once or a few times from the light's own direction
                float4 mny = read_many(c) / (4.0 * PI);
                float g1 = transport_share();
                Ls += (1.0 - V.dark) * pow(T, float3(g1)) * (1.0 - pow(tr, float3(g1)))
                      * (CLOUD_LAMP * near_flash(q) * V.flash_col.rgb * mny.w + CLOUD_KEY.x * V.key_col.rgb * mny.x + CLOUD_SKY.x * (V.sky.rgb * mny.y + V.ground.rgb * mny.z));
                Ls += (1.0 - V.dark) * sqrt(T) * (1.0 - sqrt(tr))
                      * (CLOUD_KEY.y * V.key_col.rgb * hg(cosv, g * CLOUD_KEY.z) * sqrt(lt4.x)
                         + 0.5 * CLOUD_SKY.y * (V.sky.rgb * sqrt(lt4.y) + V.ground.rgb * sqrt(lt4.z)));
                T *= tr;
                if (T.x < 1e-5) { T = float3(0.0); break; }
                t += step;
                continue;
            }
            float3 src = rho * V.col.rgb * (V.key_col.rgb * key + amb + fire) + em;
            // integrate the source over the step with the step's own falloff (Hillaire 2016)
            float3 integ = select(st > 1e-6, src * (1.0 - tr) / max(st, 1e-6), src * ds);
            Ls += T * integ;
            T *= tr;
            if (max(max(T.x, T.y), T.z) < (V.cloud != 0 ? 1e-5 : 0.004)) { T = float3(0.0); break; }
        }
        t += step;
    }
    float4 base = V.dst[p];
    if (V.mode == 0) {
        V.dst[p] = float4(base.rgb * shade * T + Ls, base.a);
    } else {
        float3 lin = to_linear(base.rgb) * shade * T + soft_clip(Ls);
        V.dst[p] = float4(to_srgb(lin), base.a);
    }
}
