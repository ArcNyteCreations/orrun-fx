// SPDX-License-Identifier: GPL-3.0-or-later
// Lit, the viewport's film look on Vulkan (the GL viewport's gl_film.py ported to Slang, same looks):
// the strongest sun with soft shadows (a directional shadow map, tent-filtered depth compares), every other lamp by its own
// size, cone and distance with its own shadow maps (docs/plans/lit-lamps.md), metals and dielectrics
// from the shared material library, a studio cyclorama the ground fades into, the liquid as a screen-space surface
// (van der Laan, Green and Sainz, I3D 2009: sphere depths, bilateral smoothing, normals, refraction, Beer-Lambert
// absorption, Fresnel), a glass tank, and AgX into the display (Troy Sobotka's transform, Wrensch's fit).
// The scene renders in linear HDR (rgba16f), supersampled where the view is small enough, then tone mapped.

import raster;

struct Film {
    float4x4 light_vp;  // Vulkan depth
    float4x4 inv_view_proj;
    float4x4 inv_view;
    float4x4 inv_proj;
    float4 zenith;
    float4 horizon;
    float4 ground;
    float4 key_dir;
    float4 key_col;
    float4 ground_centre;  // xy, z: height, w: extent
    float4 ground_albedo;  // rgb, w: grid on
    float4 proj_xy;  // xy: proj[0][0], proj[1][1]; zw: texel of the HDR target
    float shadow_texel;
    float shadow_offset;
    float rough;
    float metallic;
    float linear_base;
    float exposure;
    float fade;
    int ss;  // supersampling factor of the HDR target (1 or 2)
    int fxaa;
    int has_shadow;
    float studio;  // how bright the big soft light of a studio sky is (0: another sky, or night)
    float pad;
    Texture2D<float> shadow_map;
    SamplerComparisonState shadow_cmp;
    // rain on the ground (weather_view.py wet_block): height of the topmost surface and how wet it is, per column
    float4 wet_lo;  // xy: corner of column (0, 0), z: columns a metre, w: column size
    int4 wet_n;  // xy: columns, z: on
    float wet_out;  // past the map
    float2 ripple;  // seconds of the shot, mm/h of rain that falls on the puddles
    float haze;  // extinction of the falling drops, 1/m
    float sun_ground;  // share of the key light that gets through the clouds
    float snow_out;  // 1: the flat floor goes on under snow past the map
    float4 snow_col;  // its albedo (linear), w: roughness
    Texture2D<float2> wet_map;
    float4 haze_col;  // the brightest light, whichever kind, for the haze
    // every lamp but the strongest sun (lamps.py lamp_set and LampShadows.block write these)
    int lamp_n;
    float lamp_least;  // light under this can't be seen at this exposure
    float lamp_side;  // texels across a shadow view
    StructuredBuffer<float4> lamp_rows;  // 8 a lamp
    StructuredBuffer<float4> lamp_views;  // 5 a shadow view: its matrix's rows; layer, near, far, a texel's width (at 1 m)
    Texture2DArray<float> lamp_maps;
};
ParameterBlock<Film> G;

static const float PI = 3.14159265;

// the raster module's vertex stages, as entry points of this module
[shader("vertex")] MeshOut film_mesh_vs(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) { return mesh_vert(vid, iid); }
[shader("vertex")] SphereOut film_sphere_vs(uint vid : SV_VertexID) { return sphere_vert(vid); }
[shader("vertex")] BgOut film_full_vs(uint vid : SV_VertexID) { return full_vert(vid, 0.0); }

float3 sky(float3 d) {
    float z = d.z;
    float3 up = lerp(G.horizon.rgb, G.zenith.rgb, pow(clamp(z, 0.0, 1.0), 0.6));
    float3 dn = lerp(G.horizon.rgb, G.ground.rgb, pow(clamp(-z, 0.0, 1.0), 0.35));
    float3 c = z >= 0.0 ? up : dn;
    c += G.studio * float3(1.0, 0.97, 0.92) * 1.8 * pow(max(dot(d, normalize(float3(-0.45, 0.55, 0.70))), 0.0), 24.0);
    return c;
}

// texture coordinates of an NDC point (row 0 at the top: NDC +y)
float2 ndc_uv(float2 ndc) { return float2(ndc.x * 0.5 + 0.5, 0.5 - 0.5 * ndc.y); }

float shadow_at(float3 wpos, float3 N, float3 L, float offset) {
    if (G.has_shadow == 0) return 1.0;
    float NL = clamp(dot(N, L), 0.0, 1.0);
    float4 p = mul(G.light_vp, float4(wpos + N * offset * (1.0 + 1.5 * (1.0 - NL)) + L * offset * 0.5, 1.0));
    float3 s = p.xyz / p.w;
    float2 uv = ndc_uv(s.xy);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || s.z > 1.0) return 1.0;
    float ref = s.z - 0.0001;
    float lit = 0.0, wsum = 0.0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++) {
            float w = (3.0 - abs(float(x))) * (3.0 - abs(float(y)));
            lit += w * G.shadow_map.SampleCmpLevelZero(G.shadow_cmp, uv + float2(x, y) * G.shadow_texel * 1.25, ref);
            wsum += w;
        }
    return lit / wsum;
}
float shadow_at(float3 wpos, float3 N, float3 L) { return shadow_at(wpos, N, L, G.shadow_offset); }

float3 ambient(float3 N) {
    return lerp(G.ground.rgb * 1.4, G.zenith.rgb * 1.1 + G.horizon.rgb * 0.4, 0.5 + 0.5 * N.z);
}

// what a surface sends to V of light from L: its dull and its shiny share, times NL. ``wide``: how much a lamp's size
// widens the highlight (Karis, SIGGRAPH 2013: the same light spread over a larger lobe)
struct Lobes { float3 diff; float3 spec; };
Lobes lobes(float3 albedo, float rough, float metallic, float3 N, float3 V, float3 L, float wide = 0.0) {
    rough = clamp(rough, 0.04, 1.0);
    float3 H = normalize(L + V);
    float NL = max(dot(N, L), 0.0), NV = max(dot(N, V), 1e-3), NH = max(dot(N, H), 0.0);
    float a0 = rough * rough, a = saturate(a0 + wide), a2 = a * a;
    float D = a2 / (PI * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float Gs = (NL / (NL * (1.0 - k) + k)) * (NV / (NV * (1.0 - k) + k));
    float3 F0 = lerp(float3(0.04), albedo, metallic);
    float3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    Lobes o;
    o.spec = D * Gs * F / max(4.0 * NL * NV, 1e-3) * NL;
    o.diff = albedo * (1.0 - metallic) / PI * (1.0 - F) * NL;
    return o;
}

// ---------------------------------------------------------------- the other lamps
// how much of lamp ``row``'s light reaches x: the share of a disk, as wide as the lamp's half shadow is there, that its
// shadow view sees past what stands in between (Fernando 2005: blockers first, then the disk they ask for)
float lamp_shadow(uint row, float3 x, float3 N, float3 Ln, float size) {
    float3 to = x - G.lamp_rows[row].xyz, dir = G.lamp_rows[row + 1].xyz;
    float4 s0 = G.lamp_rows[row + 6], s1 = G.lamp_rows[row + 7];
    float slot = s0.x;
    if (s1.z < 0.5) {  // the side of the cube round the lamp that x is on
        float3 q = float3(dot(to, dir), dot(to, normalize(G.lamp_rows[row + 4].xyz)), dot(to, normalize(G.lamp_rows[row + 5].xyz)));
        float3 m = abs(q);
        slot = m.x >= m.y && m.x >= m.z ? (q.x >= 0.0 ? s0.x : s0.y)
             : m.y >= m.z ? (q.y >= 0.0 ? s0.z : s0.w) : (q.z >= 0.0 ? s1.x : s1.y);
    }
    if (slot < 0.0) return 1.0;
    uint v = 5 * uint(slot);
    float4 info = G.lamp_views[v + 4];
    bool flat = G.lamp_rows[row].w < 0.5;  // a sun: parallel rays
    float4x4 vp = float4x4(G.lamp_views[v], G.lamp_views[v + 1], G.lamp_views[v + 2], G.lamp_views[v + 3]);
    float texel = info.w * (flat ? 1.0 : length(to));
    float3 at = x + N * max(1.5 * texel, 1e-4) * (2.5 - 1.5 * saturate(dot(N, Ln))) + Ln * 0.5 * texel;
    float4 p = mul(vp, float4(at, 1.0));
    if (p.w <= 0.0) return 1.0;
    float3 s = p.xyz / p.w;
    float2 uv = ndc_uv(s.xy);
    if (any(uv < 0.0) || any(uv > 1.0) || s.z > 1.0 || s.z < 0.0) return 1.0;
    float near = info.y, far = info.z;
    float zr = flat ? s.z * far : p.w;
    // a millimetre, or the two last digits of a depth where these are more
    float ref = s.z - (flat ? 1e-5 : near * far / ((far - near) * p.w * p.w) * (1e-3 + 1.2e-7 * p.w * p.w / near));
    float turn = 6.2831853 * frac(sin(dot(x, float3(12.9898, 78.233, 37.719)) * 64.0) * 43758.5453);
    float2x2 spin = float2x2(cos(turn), -sin(turn), sin(turn), cos(turn));
    float px = 1.0 / G.lamp_side;
    // blockers, looked for as far to the side as they could shade x from
    float search = clamp((flat ? size * zr / info.w : size * (zr - near) / (zr * near * info.w)) * px, 1.5 * px, 16.0 * px);
    float sum = 0.0, n = 0.0;
    for (int i = 0; i < 12; i++) {
        float2 d = mul(spin, vogel(i, 12)) * search;
        float z = G.lamp_maps.SampleLevel(F.lin, float3(uv + d, info.x), 0.0);
        if (z < ref) { sum += flat ? z * far : near * far / (far - z * (far - near)); n += 1.0; }
    }
    if (n == 0.0) return 1.0;
    float zb = max(sum / n, 1e-4);
    float half_shadow = flat ? size * max(zr - zb, 0.0) / info.w : size * max(zr - zb, 0.0) / (zb * zr * info.w);
    float r = clamp(half_shadow, 1.0, 16.0) * px, lit = 0.0;
    for (int i = 0; i < 16; i++)
        lit += G.lamp_maps.SampleCmpLevelZero(G.shadow_cmp, float3(uv + mul(spin, vogel(i, 16)) * r, info.x), ref);
    return lit / 16.0;
}
float2 vogel(int i, int n) {
    float r = sqrt((float(i) + 0.5) / float(n)), a = 2.39996323 * float(i);
    return r * float2(cos(a), sin(a));
}

// the share of what N sees that a rectangle fills, weighted by the cosine (Lambert's contour sum; Hill and Heitz's
// sphere of the same size where the rectangle dips under the horizon)
float edge_turn(float3 a, float3 b, float3 N) {
    float c = clamp(dot(a, b), -0.9999, 0.9999);
    return acos(c) / sqrt(1.0 - c * c) * dot(cross(a, b), N);
}
float rect_share(float3 x, float3 N, float3 p, float3 u, float3 v) {
    float3 a = normalize(p - u - v - x), b = normalize(p + u - v - x), c = normalize(p + u + v - x), d = normalize(p - u + v - x);
    float3 w = float3(0.0);
    float3 ax[3] = { float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1) };
    for (int k = 0; k < 3; k++)
        w[k] = edge_turn(a, b, ax[k]) + edge_turn(b, c, ax[k]) + edge_turn(c, d, ax[k]) + edge_turn(d, a, ax[k]);
    w /= 2.0 * PI;
    float l = length(w), z = dot(w, N);
    if (dot(w, p - x) < 0.0) z = -z;
    return max((l * l + z) / (l + 1.0), 0.0);
}

// what a surface at x sends to V of all these lamps' light (Blender's units: lamps.py)
float3 lamps_m(float3 albedo, float rough, float metallic, float3 N, float3 V, float3 x) {
    float3 sum = float3(0.0);
    for (int i = 0; i < G.lamp_n; i++) {
        uint row = 8 * uint(i);
        float4 r0 = G.lamp_rows[row], r1 = G.lamp_rows[row + 1], r2 = G.lamp_rows[row + 2], r3 = G.lamp_rows[row + 3];
        float3 to = r0.xyz - x;
        float dist = max(length(to), 1e-4);
        float3 L = to / dist, Ls = L;
        float size = r1.w, e = 0.0, diffuse = -1.0;  // e: the light on a surface that faces the lamp, over its colour
        if (r0.w < 0.5) { L = Ls = -r1.xyz; e = 1.0; dist = 1.0; }
        else if (r0.w < 2.5) {
            float d = max(dist, size);
            e = 1.0 / (d * d);
            if (r0.w > 1.5) {
                float c = dot(-L, r1.xyz);
                if (c <= r2.w) continue;
                float t = r3.z > 0.0 ? min((c - r2.w) / ((1.0 - r2.w) * r3.z), 1.0) : 1.0;
                e *= t * t * (3.0 - 2.0 * t);
            }
        } else {
            float ahead = dot(-to, r1.xyz);
            if (ahead <= 0.0) continue;  // it shines one way only
            float3 u = G.lamp_rows[row + 4].xyz, v = G.lamp_rows[row + 5].xyz;
            diffuse = PI * rect_share(x, N, r0.xyz, u, v);
            // the shine comes from the point of the lamp nearest to where the mirror direction meets it
            float3 R = reflect(-V, N);
            float down = dot(R, r1.xyz);
            float3 hit = down < -1e-3 ? x + R * (ahead / -down) : x + R * 1e3;
            float3 at = hit - r0.xyz;
            at = u * clamp(dot(at, u) / dot(u, u), -1.0, 1.0) + v * clamp(dot(at, v) / dot(v, v), -1.0, 1.0);
            float3 ts = r0.xyz + at - x;
            float ds = max(length(ts), 1e-4);
            Ls = ts / ds;
            e = min(r3.w * max(dot(-Ls, r1.xyz), 0.0) / (ds * ds), PI);
        }
        if (max(max(r2.x, r2.y), r2.z) * max(e, diffuse) < G.lamp_least) continue;
        if (diffuse <= 0.0 && dot(N, L) <= 0.0 && dot(N, Ls) <= 0.0) continue;
        Lobes dull = lobes(albedo, rough, metallic, N, V, L);
        Lobes shiny = lobes(albedo, rough, metallic, N, V, Ls, r0.w < 0.5 ? 0.5 * size : 0.5 * size / max(dist, size));
        float3 c = diffuse >= 0.0 ? albedo * (1.0 - metallic) / PI * 0.96 * diffuse : dull.diff * e;
        c = (c * r3.x + shiny.spec * e * r3.y) * r2.rgb;
        if (max(max(c.x, c.y), c.z) < 0.1 * G.lamp_least) continue;
        sum += c * lamp_shadow(row, x, N, L, size);
    }
    return sum;
}

// about how much light a speck in the air at x gets from all these lamps, whichever way it comes (no shadows)
float3 lamps_air(float3 x) {
    float3 sum = float3(0.0);
    for (int i = 0; i < G.lamp_n; i++) {
        uint row = 8 * uint(i);
        float4 r0 = G.lamp_rows[row], r1 = G.lamp_rows[row + 1], r2 = G.lamp_rows[row + 2], r3 = G.lamp_rows[row + 3];
        float3 to = x - r0.xyz;
        float d = max(length(to), max(r1.w, 1e-3)), c = dot(to, r1.xyz) / d;
        float e = r0.w < 0.5 ? 1.0 : 1.0 / (d * d);
        if (r0.w > 2.5) e *= r3.w * max(c, 0.0);
        else if (r0.w > 1.5) e *= smoothstep(r2.w, lerp(r2.w, 1.0, max(r3.z, 1e-3)), c);
        sum += r2.rgb * e;
    }
    return sum;
}

float3 shade_m(float3 albedo, float rough, float metallic, float3 N, float3 V, float3 L, float3 light_col, float sh, float3 x) {
    rough = clamp(rough, 0.04, 1.0);
    Lobes key = lobes(albedo, rough, metallic, N, V, L);
    float NV = max(dot(N, V), 1e-3);
    float3 F0 = lerp(float3(0.04), albedo, metallic);
    float3 direct = (key.diff + key.spec) * light_col * sh + lamps_m(albedo, rough, metallic, N, V, x);
    float3 amb = albedo * (1.0 - metallic) * ambient(N);
    float3 R = reflect(-V, N);
    float3 env = lerp(sky(R), ambient(N), rough * rough);
    float3 Fr = F0 + (max(float3(1.0 - rough), F0) - F0) * pow(1.0 - NV, 5.0);
    return direct + amb + env * Fr * lerp(0.6, 1.0, metallic);
}

// Snow, and translucent ice-like grains (docs/MPM.md "Look"; the snow judge round's spec, Sola): Lambert with a
// per-channel wrap (light diffuses millimetres under snow, further in blue than in red: a soft terminator tinged
// cyan, a cheap stand-in for subsurface diffusion; wrap / (1 + wrap)^2 keeps the energy), ice's F0 (n = 1.31:
// 0.018) on a rough GGX lobe, and that lobe's energy handed out as sparse glints: ``spark`` is k / lambda for a
// facet count k drawn with mean lambda, so it averages 1 and a far view reads as the plain lobe. A glint is at
// most 40x a white Lambert surface under the same light, and only the key light makes them: none in shadow, none
// from the sky. Snow's lobe holds little energy (F0 0.018 over a rough lobe: a lobe-conserving glint peaked at
// about 0.6x white Lambert, 0.95 on screen against 0.84 snow, judge rounds 4-5), while a real ice facet mirrors the
// sun's tiny disc: a sub-pixel facet comes out near 10x the snow round it (F * E_sun / sun solid angle * facet
// area / pixel area, 0.1 mm facets in 1 mm pixels). So glints get GLINT_GAIN over the lobe's energy: the snow's
// mean brightens by a few percent near the highlight, as snow's forward sheen does.
static const float GLINT_GAIN = 32.0;  // (8 with a 5 deg cone; 10 deg spreads it over 4x the dots)
float3 shade_snow(float3 albedo, float rough, float f0, float3 wrap, float spark, float3 N, float3 V, float3 L,
                  float3 light_col, float sh, float3 x, float ao = 1.0) {
    rough = clamp(rough, 0.04, 1.0);
    float3 H = normalize(L + V);
    float NLs = dot(N, L);
    float NL = max(NLs, 0.0), NV = max(dot(N, V), 1e-3), NH = max(dot(N, H), 0.0);
    float a = rough * rough, a2 = a * a;
    float D = a2 / (PI * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float Gs = (NL / (NL * (1.0 - k) + k)) * (NV / (NV * (1.0 - k) + k));
    float F = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * Gs * F / max(4.0 * NL * NV, 1e-3);
    float3 NLw = max((NLs + wrap) / ((1.0 + wrap) * (1.0 + wrap)), float3(0.0));
    float3 diff = albedo / PI * (1.0 - F) * NLw * light_col * sh;
    float3 glint = min(spec * spark * NL * GLINT_GAIN, 40.0 / PI) * light_col * sh;
    // ao: how open the point is to the sky; snow's bright bounces fill most of a crease back (Jimenez et al.
    // 2016's multi-bounce fit, per channel with the albedo)
    float3 aa = 2.0404 * albedo - 0.3324, ab = -4.7951 * albedo + 0.6417, ac = 2.7552 * albedo + 0.6903;
    float3 occ = max(float3(ao), ((aa * ao + ab) * ao + ac) * ao);
    float3 amb = albedo * ambient(N) * occ;
    float3 R = reflect(-V, N);
    float3 env = lerp(sky(R), ambient(N), rough * rough);
    float Fr = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - NV, 5.0);
    return diff + glint + lamps_m(albedo, rough, 0.0, N, V, x) + amb + env * Fr * 0.6 * occ;
}

// ---------------------------------------------------------------- wet surfaces (weather/ground.py has the same numbers)
bool past_map(float2 g) { return any(g < -0.5) || any(g > float2(G.wet_n.xy) - 0.5); }

// 0 dry .. 1 soaked, and on to 2 in a puddle
float wet_at(float3 x, float3 N) {
    if (G.wet_n.z == 0) return 0.0;
    float2 g = (x.xy - G.wet_lo.xy) * G.wet_lo.z - 0.5;
    if (past_map(g)) return G.wet_out * smoothstep(0.1, 0.6, N.z);
    int2 i = int2(floor(g));
    float2 f = g - float2(i);
    float low = 1e30, w = 0.0;
    for (int k = 0; k < 4; ++k) {
        int2 o = int2(k & 1, k >> 1);
        float2 hw = G.wet_map.Load(int3(clamp(i + o, int2(0), G.wet_n.xy - 1), 0));
        low = min(low, hw.x);
        w += hw.y * (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
    }
    if (x.z < low - 1.5 * G.wet_lo.w) return 0.0;  // something stands over it
    return w * smoothstep(0.1, 0.6, N.z);
}

// Rings that raindrops make in standing water: tilt of the surface at x [m] at time t [s] with ``rate`` mm/h falling.
// Every cell of three grids has a drop now and then; its ring runs out at 0.22 m/s and dies in half a second.
// (the same function in app/vk/shaders/film.slang and orrunrender's film.slang)
uint ring_hash(int3 c, uint k)
{
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu ^ k * 0x9e3779b9u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return h;
}

float2 ripple_tilt(float2 x, float t, float rate)
{
    static const float LIFE = 0.5, SPEED = 0.22;
    float2 tilt = float2(0.0);
    if (rate <= 0.0) return tilt;
    float share = 1.0 - exp(-rate / 12.0);
    for (int g = 0; g < 3; g++)
    {
        float size = 0.11 + 0.05 * float(g);
        int2 home = int2(floor(x / size));
        for (int k = 0; k < 9; k++)
        {
            int2 c = home + int2(k % 3 - 1, k / 3 - 1);
            float turn = t / LIFE + float(ring_hash(int3(c, g), 7u) & 0xffffu) / 65536.0;
            int n = int(floor(turn));
            uint h = ring_hash(int3(c, g + 8 * n), 1u);
            if (float(h & 0xffu) / 256.0 >= share) continue;
            float age = turn - float(n);
            float2 at = (float2(c) + float2(float((h >> 8) & 0xfffu), float(h >> 20)) / 4096.0) * size;
            float2 d = x - at;
            float r = max(length(d), 1e-4), s = (r - SPEED * LIFE * age) / 0.009;
            tilt += d / r * (0.35 * (1.0 - age) * (1.0 - age) * sin(3.6 * s) * exp(-s * s));
        }
    }
    return tilt;
}

void wet_surface(inout float3 albedo, inout float rough, inout float3 N, float3 x, float wet) {  // Lekner and Dorf 1988
    float pool = clamp(wet - 1.0, 0.0, 1.0);
    wet = min(wet, 1.0);
    float3 soaked = 0.98 * albedo * (1.0 - 0.4744) / (1.0 - 0.4744 * albedo);
    albedo = lerp(albedo, soaked, wet * smoothstep(0.3, 0.7, rough));
    rough = lerp(lerp(rough, min(0.25, rough), wet), min(0.03, rough), pool);
    if (pool > 0.0) {  // still water lies level; rain rings it (rings smaller than a pixel would only sparkle)
        float d = length(x - F.eye.xyz);
        float2 t = ripple_tilt(x.xy, G.ripple.x, G.ripple.y) / (1.0 + d * d / 60.0);
        N = normalize(lerp(N, float3(-t, 1.0), pool));
    }
}

// ---------------------------------------------------------------- sky and ground
[shader("fragment")]
float4 sky_fs(BgOut i) : SV_Target0 {
    float2 ndc = i.uv * 2.0 - 1.0;
    float4 a = mul(G.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 b = mul(G.inv_view_proj, float4(ndc, 1.0, 1.0));
    return float4(sky(normalize(b.xyz / b.w - a.xyz / a.w)), 1.0);
}

[shader("vertex")]
GridOut ground_vs(uint vid : SV_VertexID) {
    const float2 c[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(-1, 1), float2(1, -1), float2(1, 1) };
    GridOut o;
    o.world = float3(G.ground_centre.xy + c[vid] * G.ground_centre.w, G.ground_centre.z);
    o.pos = mul(F.view_proj, float4(o.world, 1.0));
    return o;
}

[shader("fragment")]
float4 ground_fs(GridOut i) : SV_Target0 {
    float3 N = float3(0.0, 0.0, 1.0), V = normalize(F.eye.xyz - i.world), L = normalize(G.key_dir.xyz);
    float sh = shadow_at(i.world, N, L);
    float3 albedo = G.ground_albedo.rgb;
    float rough = 0.85;
    wet_surface(albedo, rough, N, i.world, wet_at(i.world, N));
    float3 c = shade_m(albedo, rough, 0.0, N, V, L, G.key_col.rgb, sh, i.world);
    if (G.snow_out > 0.0 && past_map(((i.world.xy - G.wet_lo.xy) * G.wet_lo.z - 0.5 * float2(G.wet_n.xy)) * 1.01
                                     + 0.5 * float2(G.wet_n.xy) - 0.5))  // (starts a little inside: no seam)
        c = shade_snow(G.snow_col.rgb, G.snow_col.w, 0.018, float3(0.3), 0.0, N, V, L, G.key_col.rgb, sh, i.world);
    float g = max(grid_lines(i.world.xy, 0.1) * 0.35, grid_lines(i.world.xy, 0.5)) * G.ground_albedo.w;
    c = lerp(c, float3(0.5, 0.5, 0.52), g * 0.18);
    float d = length(i.world.xy - (F.eye.w > 0.0 ? G.ground_centre.xy : F.eye.xy));
    float f = 1.0 - exp(-pow(d / G.fade, 2.0));
    c = lerp(c, sky(normalize(i.world - F.eye.xyz)), clamp(f, 0.0, 1.0));
    return float4(c, 1.0);
}

// ---------------------------------------------------------------- lit surfaces, shadow depth, glass
[shader("fragment")]
float4 lit_fs(MeshOut i) : SV_Target0 {
    // (no normal of its own, as where the sides of a thin slab became one: the face's)
    float3 N = i.n / max(length(i.n), 1e-6), V = normalize(F.eye.xyz - i.wpos), L = normalize(G.key_dir.xyz);
    float3 Ng = normalize(cross(ddx(i.wpos), ddy(i.wpos)));
    if (dot(Ng, V) < 0.0) Ng = -Ng;
    N = normalize(N - 2.0 * min(dot(N, Ng), 0.0) * Ng + 1e-6 * Ng);
    float3 base = i.rgb;
    float3 albedo = (G.linear_base > 0.5 || D.extra.z > 0.5) ? base : pow(base, float3(2.2));
    float rough = D.extra.x > 0.0 ? D.extra.x : G.rough;
    float metallic = D.extra.y >= 0.0 ? D.extra.y : G.metallic;
    wet_surface(albedo, rough, N, i.wpos, wet_at(i.wpos, N) * (1.0 - metallic));
    return float4(shade_m(albedo, rough, metallic, N, V, L, G.key_col.rgb, shadow_at(i.wpos, N, L), i.wpos), 1.0);
}

[shader("fragment")]
void depth_fs(MeshOut i) {}

[shader("fragment")]
float4 glass_fs(MeshOut i) : SV_Target0 {
    float3 N = i.n / max(length(i.n), 1e-6), V = normalize(F.eye.xyz - i.wpos);
    if (dot(N, V) < 0.0) N = -N;
    float strength = D.extra.x;
    float Fr = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    float3 refl = sky(reflect(-V, N));
    return float4(refl * strength + float3(0.02, 0.03, 0.035), clamp(Fr * strength + 0.035, 0.0, 0.85));
}

// sphere impostors from the light (orthographic: F.view / F.proj are the light's), so particles cast shadows
[shader("fragment")]
float sphere_shadow_fs(SphereOut i) : SV_Depth {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float radius = D.extra.x;
    float4 clip = mul(F.proj, float4(i.vcentre.xy + i.uv * radius, i.vcentre.z + sqrt(1.0 - r2) * radius, 1.0));
    return clip.z / clip.w;
}

// opaque grains (sand, snow, mud: MPM particles) as lit sphere impostors in the HDR pass, with true depth and the
// key light's shadow; D.tint is the material colour (sRGB), D.extra.z the roughness
struct LitSphereOut { float4 color : SV_Target0; float depth : SV_Depth; };

[shader("fragment")]
LitSphereOut sphere_lit_fs(SphereOut i) {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float radius = D.extra.x;
    float3 Nv = float3(i.uv, sqrt(1.0 - r2));
    float3 pv = i.vcentre + Nv * radius;
    float4 clip = mul(F.proj, float4(pv, 1.0));
    float3 wpos = mul(G.inv_view, float4(pv, 1.0)).xyz;
    float3 N = normalize(mul(G.inv_view, float4(Nv, 0.0)).xyz);
    float3 V = normalize(F.eye.xyz - wpos), L = normalize(G.key_dir.xyz);
    LitSphereOut o;
    o.depth = clip.z / clip.w;
    // indexed: each sphere's value picks its colour between tint and foam (sand's grains: light and dark minerals)
    float3 albedo = pow(D.indexed != 0 ? lerp(D.tint.rgb, D.foam.rgb, i.value) : D.tint.rgb, float3(2.2));
    if (D.extra.w < 0.999)  // extra.w: F0 of a translucent ice grain (snow); 1: an opaque mineral grain (sand)
    {
        // a grain is a millimetre of ice: light reaches its back through it (full wrap; Sola, look round 1:
        // grains read as beads otherwise); its shadow stays a shadow (lifting it lit crumbs in the block's shade);
        // one grain in 400 holds a glinting facet (spark 400, mean 1)
        float spark = frac(i.value * 977.0 + 0.37) < 0.00025 ? 400.0 : 0.0;  // (1 in 400: 1 in 50 over 24 grains a
        // particle was 3000 glints per 100k px, glitter: judges round 9; real fresh snow's are sparse)
        o.color = float4(shade_snow(albedo, max(D.extra.z, 0.9), D.extra.w, float3(1.0), spark, N, V, L, G.key_col.rgb,
                                    shadow_at(wpos, N, L), wpos), 1.0);
    }
    else
        o.color = float4(shade_m(albedo, D.extra.z, 0.0, N, V, L, G.key_col.rgb, shadow_at(wpos, N, L), wpos), 1.0);
    return o;
}

// ---------------------------------------------------------------- falling rain and snow (weather_view.py)
struct FallOut {
    float4 pos : SV_Position;
    float2 at : TEXCOORD0;  // pixels along and across the streak from its middle
    nointerpolation float2 half_px : TEXCOORD1;  // half its length, half its width
    float3 wpos : TEXCOORD2;
    nointerpolation float cover : TEXCOORD3;  // a drop thinner than a pixel covers that share of it
};

// D.pos: the streak's two ends per drop, D.val: its radius; D.extra: x 1 = snow, y 1 = a flat view (D.tint)
[shader("vertex")]
FallOut falling_vs(uint vid : SV_VertexID) {
    uint k = vid / 6;
    float2 q = QUAD[vid % 6];
    float3 a = D.pos[2 * k], b = D.pos[2 * k + 1];
    float4 ca = mul(F.view_proj, float4(a, 1.0)), cb = mul(F.view_proj, float4(b, 1.0));
    FallOut o;
    o.pos = float4(0.0, 0.0, -1.0, 1.0);
    o.at = float2(0.0); o.half_px = float2(1.0); o.wpos = a; o.cover = 0.0;
    if (min(ca.w, cb.w) < 0.05) return o;
    float2 half_view = 0.5 * F.viewport.xy;
    float2 pa = ca.xy / ca.w * half_view, pb = cb.xy / cb.w * half_view;
    float len = length(pb - pa);
    float2 dir = len > 1e-3 ? (pb - pa) / len : float2(0.0, 1.0);
    float r = D.val[k] * F.proj[1][1] * half_view.y / (0.5 * (ca.w + cb.w));  // its radius in pixels
    float wide = max(r, 0.6);
    o.half_px = float2(0.5 * len + wide, wide);
    o.at = q * (o.half_px + 1.0);
    float2 p = 0.5 * (pa + pb) + dir * o.at.x + float2(-dir.y, dir.x) * o.at.y;
    float s = clamp(0.5 + 0.5 * o.at.x / max(o.half_px.x, 1e-3), 0.0, 1.0);
    float2 zw = lerp(ca.zw, cb.zw, s);
    o.pos = float4(p / half_view * zw.y, zw.x, zw.y);
    o.wpos = lerp(a, b, s);
    o.cover = saturate(r / wide);
    return o;
}

[shader("fragment")]
float4 falling_fs(FallOut i) : SV_Target0 {
    float along = max(abs(i.at.x) - (i.half_px.x - i.half_px.y), 0.0);
    float shape = saturate(i.half_px.y + 0.5 - length(float2(along, i.at.y)));
    float a = D.alpha * i.cover * shape;
    if (a < 0.002) discard;
    if (D.extra.y > 0.5) return float4(D.tint.rgb, a);
    float3 V = normalize(F.eye.xyz - i.wpos), L = normalize(G.key_dir.xyz);
    float3 key = G.key_col.rgb * shadow_at(i.wpos, float3(0.0), L);
    float3 around = 0.5 * (ambient(float3(0.0, 0.0, 1.0)) + ambient(float3(0.0, 0.0, -1.0)))  // as surfaces get it
                    + lamps_air(i.wpos) / (4.0 * PI);
    // a flake scatters light all ways; a drop shows the world behind it upside down, wide-angle, and glows against the light
    if (D.extra.x > 0.5) return float4(0.9 * (around + key / (4.0 * PI) * 1.6), a);
    float back = pow(saturate(dot(-V, L)), 8.0);
    return float4(0.95 * around + G.horizon.rgb * 0.35 + key / PI * (0.06 + 1.5 * back), a);
}

// the drops too far off to be drawn one by one: haze over the scene (Koschmieder), as bright as light that has bounced
// among them from everywhere
struct HazeArgs { Texture2D<float> depth; };
ParameterBlock<HazeArgs> Z;

[shader("fragment")]
float4 haze_fs(BgOut i) : SV_Target0 {
    float2 ndc = i.uv * 2.0 - 1.0;
    float d = Z.depth.Load(int3(int2(i.pos.xy), 0));
    float4 a = mul(G.inv_view_proj, float4(ndc, 0.0, 1.0)), b = mul(G.inv_view_proj, float4(ndc, d, 1.0));
    float3 ray = b.xyz / b.w - a.xyz / a.w;
    float3 dir = normalize(ray);
    float dist = d < 1.0 ? length(ray) : 1.0e4;
    if (dir.z > 0.0) dist = min(dist, 1500.0 / max(dir.z, 0.02));  // it falls from somewhere: 1500 m up
    float3 light = 0.5 * (G.horizon.rgb + 0.5 * (G.zenith.rgb + G.ground.rgb)) + G.haze_col.rgb / (4.0 * PI);
    return float4(light, 1.0 - exp(-G.haze * dist));
}

// ---------------------------------------------------------------- AgX into the display (and the scene's depth)
struct ToneArgs {
    Texture2D<float4> hdr;
    Texture2D<float> depth;
    int2 origin;  // the view's first pixel in the output (Compare)
    int2 size;  // the view's size in output pixels
};
ParameterBlock<ToneArgs> T;

float3 agx_contrast(float3 x) {
    float3 x2 = x * x, x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 agx(float3 c) {
    // GLSL's column-major constructors, as rows here
    const float3x3 inset = float3x3(0.842479062253094, 0.0784335999999992, 0.0792237451477643,
                                    0.0423282422610123, 0.878468636469772, 0.0791661274605434,
                                    0.0423756549057051, 0.0784336, 0.879142973793104);
    const float3x3 outset = float3x3(1.19687900512017, -0.0980208811401368, -0.0990297440797205,
                                     -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
                                     -0.0529716355144438, -0.0980434501171241, 1.15107367264116);
    const float lo = -12.47393, hi = 4.026069;
    c = mul(inset, c);
    c = clamp(log2(max(c, float3(1e-10))), lo, hi);
    c = (c - lo) / (hi - lo);
    c = agx_contrast(c);
    c = mul(outset, c);
    return pow(max(c, float3(0.0)), float3(2.2));
}

float3 tone_at(int2 p) {
    uint w, h;
    T.hdr.GetDimensions(w, h);
    return agx(T.hdr.Load(int3(clamp(p, int2(0), int2(w - 1, h - 1)), 0)).rgb * G.exposure);
}

float luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

struct ToneOut { float4 color : SV_Target0; float4 normal : SV_Target1; float depth : SV_Depth; };

[shader("fragment")]
ToneOut tonemap_fs(BgOut i) {
    int2 q = int2(i.pos.xy) - T.origin;  // pixel of this view
    int ss = G.ss;
    float3 c = float3(0.0);
    float dmin = 1.0;
    for (int y = 0; y < ss; y++)
        for (int x = 0; x < ss; x++) {
            int2 p = q * ss + int2(x, y);
            c += tone_at(p);
            dmin = min(dmin, T.depth.Load(int3(p, 0)));
        }
    c /= float(ss * ss);
    if (G.fxaa != 0) {  // FXAA 3 style, only without supersampling
        float3 nw = tone_at(q + int2(-1, -1)), ne = tone_at(q + int2(1, -1));
        float3 sw = tone_at(q + int2(-1, 1)), se = tone_at(q + int2(1, 1));
        float lc = luma(c), lnw = luma(nw), lne = luma(ne), lsw = luma(sw), lse = luma(se);
        float mx = max(lc, max(max(lnw, lne), max(lsw, lse))), mn = min(lc, min(min(lnw, lne), min(lsw, lse)));
        if (mx - mn > max(0.0312, mx * 0.125)) {
            float2 dir = float2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
            float red = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
            dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + red), float2(-8.0), float2(8.0));
            float3 a = 0.5 * (tone_at(q + int2(round(dir * (1.0 / 3.0 - 0.5)))) + tone_at(q + int2(round(dir * (2.0 / 3.0 - 0.5)))));
            float3 b = a * 0.5 + 0.25 * (tone_at(q + int2(round(dir * -0.5))) + tone_at(q + int2(round(dir * 0.5))));
            c = luma(b) < mn || luma(b) > mx ? a : b;
        }
    }
    float2 uv = (float2(q) + 0.5) / float2(T.size);
    float2 d = uv - 0.5;
    c *= 1.0 - 0.28 * dot(d, d) * 2.0;
    c += (frac(sin(dot(i.pos.xy, float2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    ToneOut o;
    o.color = float4(c, 1.0);
    o.normal = float4(0.0);
    o.depth = dmin;
    return o;
}
