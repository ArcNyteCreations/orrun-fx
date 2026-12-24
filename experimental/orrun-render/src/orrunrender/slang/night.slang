// SPDX-License-Identifier: GPL-3.0-or-later
// The night sky: stars, the milky way and the moons (orrunrender/night.py makes the buffers and has the same sky in
// numpy, which the tests compare with). A leaf module: the buffers come in as arguments, so film mode and the app's Lit
// view share it.
module night;

static const float NPI = 3.14159265358979;
static const int BAND_W = 2048, BAND_H = 1024, MOON_W = 2048, MOON_H = 1024, MOON_LEVELS = 6, MOON_ROWS = 7;
static const float SLOPE = 0.5;                 // night.SLOPE
static const float STAR_REACH = 3.0;            // night.STAR_REACH
static const float STAR_MOST = 0.005235987756;  // night.STAR_MOST

public struct NightRes
{
    public StructuredBuffer<float4> rows;
    public StructuredBuffer<float4> star;
    public StructuredBuffer<int> cell;
    public StructuredBuffer<uint> map;
}

float3 n_air(float z, float haze, float below)
{
    float3 t = float3(1.0);
    if (haze > 0.0)
    {
        float s = clamp(z, 0.0, 1.0);
        float mass = 1.0 / (s + 0.50572 * pow(degrees(asin(s)) + 6.07995, -1.6364));
        t = exp(-haze * float3(0.10, 0.17, 0.32) * max(mass - 1.0, 0.0));
    }
    return below > 0.0 ? t : t * smoothstep(-0.004, 0.004, z);
}

float3 n_rgb(uint u)
{
    float3 q = float3(float(u & 2047u) / 2047.0, float((u >> 11) & 2047u) / 2047.0, float(u >> 22) / 1023.0);
    return 4.0 * q * q;
}

float4 n_bytes(uint u) { return float4(float(u & 255u), float((u >> 8) & 255u), float((u >> 16) & 255u), float(u >> 24)); }

float3 n_band(NightRes n, float2 uv)
{
    float x = uv.x * float(BAND_W) - 0.5, y = clamp(uv.y * float(BAND_H) - 0.5, 0.0, float(BAND_H - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    float fx = x - float(x0), fy = y - float(y0);
    int xa = (x0 + BAND_W) & (BAND_W - 1), xb = (x0 + 1) & (BAND_W - 1), y1 = min(y0 + 1, BAND_H - 1);
    return lerp(lerp(n_rgb(n.map[y0 * BAND_W + xa]), n_rgb(n.map[y0 * BAND_W + xb]), fx),
                lerp(n_rgb(n.map[y1 * BAND_W + xa]), n_rgb(n.map[y1 * BAND_W + xb]), fx), fy);
}

float4 n_surface(NightRes n, int base, float2 uv, int level)
{
    int w = MOON_W >> level, h = MOON_H >> level;
    for (int k = 0; k < level; k++) base += (MOON_W >> k) * (MOON_H >> k);
    float x = uv.x * float(w) - 0.5, y = clamp(uv.y * float(h) - 0.5, 0.0, float(h - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    float fx = x - float(x0), fy = y - float(y0);
    int xa = (x0 + w) & (w - 1), xb = (x0 + 1) & (w - 1), y1 = min(y0 + 1, h - 1);
    return lerp(lerp(n_bytes(n.map[base + y0 * w + xa]), n_bytes(n.map[base + y0 * w + xb]), fx),
                lerp(n_bytes(n.map[base + y1 * w + xa]), n_bytes(n.map[base + y1 * w + xb]), fx), fy);
}

float n_wobble(float t, float r)  // a star's twinkling, mean about 0
{
    float a = 6.2831853 * r;
    return 0.5 * sin(t * (19.0 + 14.0 * r) + a) + 0.35 * sin(t * (43.0 - 17.0 * r) + 2.7 * a) + 0.25 * sin(t * (71.0 + 9.0 * r) + 5.1 * a);
}

float3 n_stars(NightRes n, float3 q, float px, float twinkle, float t)
{
    float3 ad = abs(q);
    int ax = ad.x >= ad.y && ad.x >= ad.z ? 0 : (ad.y >= ad.z ? 1 : 2);
    float m = ax == 0 ? ad.x : (ax == 1 ? ad.y : ad.z);
    float2 uv = (ax == 0 ? q.yz : (ax == 1 ? q.xz : q.xy)) / m;
    int face = 2 * ax + ((ax == 0 ? q.x : (ax == 1 ? q.y : q.z)) < 0.0 ? 1 : 0);
    int cells = int(n.rows[0].w);
    int2 g = clamp(int2((uv * 0.5 + 0.5) * float(cells)), int2(0), int2(cells - 1));
    int c = (face * cells + g.y) * cells + g.x;
    int first = n.cell[c], past = n.cell[c + 1], numbers = 6 * cells * cells + 1;
    float3 sum = float3(0.0);
    for (int i = first; i < past; i++)
    {
        int k = n.cell[numbers + i];
        float4 a = n.star[2 * k];
        float3 off = q - a.xyz;
        float r = min(max(a.w, 0.6 * px), STAR_MOST / STAR_REACH);
        float o2 = dot(off, off) / (r * r);
        if (o2 >= STAR_REACH * STAR_REACH) continue;
        float4 b = n.star[2 * k + 1];
        float f = exp(-o2) / (NPI * r * r);
        if (twinkle > 0.0) f *= max(1.0 + twinkle * n_wobble(t, b.w), 0.0);
        sum += b.xyz * f;
    }
    return sum;
}

// Whether the moon that a lamp stands for is in direction d (its lamp's own middle).
public bool night_moon_lamp(NightRes n, float3 d)
{
    for (int i = 0; i < int(n.rows[0].z); i++)
        if (dot(n.rows[9 + MOON_ROWS * i].xyz, d) > 0.99999) return true;
    return false;
}

// The night's light towards d (unit), a pixel being px radians wide
public float3 night_rgb(NightRes n, float3 d, float px)
{
    float4 r0 = n.rows[0], r1 = n.rows[1];
    if (r1.y <= 0.0 && d.z < -0.004) return float3(0.0);
    float3 q = float3(dot(n.rows[2].xyz, d), dot(n.rows[3].xyz, d), dot(n.rows[4].xyz, d));
    float3 back = float3(0.0);
    if (r0.y > 0.0)
    {
        float3 g = float3(dot(n.rows[5].xyz, d), dot(n.rows[6].xyz, d), dot(n.rows[7].xyz, d));
        if (abs(g.z) < 0.76)
            back = n_band(n, float2(atan2(g.y, g.x) / (2.0 * NPI) + 0.5, 0.5 - asin(clamp(g.z, -1.0, 1.0)) / NPI)) * n.rows[8].xyz * r0.y;
    }
    if (r0.x > 0.0) back += r0.x * n_stars(n, q, px, r1.z, r1.w);
    int moons = int(r0.z);
    for (int i = 0; i < moons; i++)
    {
        int at = 9 + MOON_ROWS * i;
        float4 m0 = n.rows[at], m1 = n.rows[at + 1], m2 = n.rows[at + 2], m3 = n.rows[at + 3], m4 = n.rows[at + 4],
               m5 = n.rows[at + 5], m6 = n.rows[at + 6];
        float3 off = d - m0.xyz;
        float ang = 2.0 * asin(clamp(0.5 * length(off), 0.0, 1.0));
        float cover = clamp((m0.w - ang) / max(px, 1.0e-7) + 0.5, 0.0, 1.0);
        float lit = 0.5 * (1.0 + m3.z);
        float t = max(ang - m0.w, 0.0) / m1.w;
        float3 glow = 0.05 * m5.w * lit * m4.xyz * (exp(-3.0 * t) + 0.25 / (1.0 + 20.0 * t * t) * exp(-0.35 * t));
        float3 col = float3(0.0);
        if (cover > 0.0)
        {
            float s = sin(m0.w);
            float2 p = float2(dot(off, m1.xyz), dot(off, m2.xyz)) / s;
            p = p / max(length(p), 1.0) * 0.99999;
            float ca = cos(m6.x), sa = sin(m6.x);
            float3 N = float3(ca * p.x + sa * p.y, -sa * p.x + ca * p.y, sqrt(max(1.0 - dot(p, p), 0.0)));
            float3 S = float3(ca * m3.x + sa * m3.y, -sa * m3.x + ca * m3.y, m3.z);
            float lon = atan2(N.x, N.z) + m6.y;
            float2 uv = float2(frac(lon / (2.0 * NPI) + 0.5), 0.5 - asin(clamp(N.y, -1.0, 1.0)) / NPI);
            // the copy of the map whose texels are about a pixel wide there
            float texel = px / m0.w * float(MOON_W) / (2.0 * NPI) / max(N.z, 0.2);
            int level = clamp(int(floor(log2(max(texel, 1.0)))), 0, MOON_LEVELS - 1);
            float4 b = n_surface(n, int(m2.w), uv, level);
            float2 slope = (b.yz - 128.0) / 127.0 * SLOPE * m6.z;
            float3 east = float3(N.z, 0.0, -N.x) / max(length(N.xz), 1.0e-4);
            float3 B = normalize(N - slope.x * east - slope.y * cross(N, east));
            float mu0 = max(dot(B, S), 0.0) * smoothstep(-0.12, 0.02, dot(N, S)), mu = max(N.z, 0.05);
            bool lava = m6.w >= 2.0;
            float chalk = lava ? m6.w - 2.0 : m6.w;
            float shade = lerp(2.0 * mu0 / (mu0 + mu), mu0, chalk) + m3.w;
            float alb = max(0.6 + (b.x / 255.0 - 0.6) * m4.w, 0.0) / 0.6, mix = b.w / 255.0;
            col = lava ? alb * shade * m4.xyz + mix * m5.xyz : alb * shade * lerp(m4.xyz, m5.xyz, mix);
        }
        back = lerp(back + glow, col, cover);
    }
    return back * n_air(d.z, r1.x, r1.y);
}
