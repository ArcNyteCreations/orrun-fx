// SPDX-License-Identifier: GPL-3.0-or-later
// The black hole and the stars (orrunrender/hole.py has the method and the reference). film.slang walks a bent path as
// a chain of short straight rays: hole_step moves (x, v) on by one, hole_disk gives what the disk adds along a chord.

import res;
import sampler;
import volume;
import spectral;

static const float HOLE_PI = 3.14159265358979;
static const float HOLE_STEP = 0.08;
static const float HOLE_SHADOW = 2.598076211353316;
static const int HOLE_MAX_STEPS = 1200;

float3 hole_c() { return R.g_hole[0].xyz; }
float hole_rs() { return R.g_hole[0].w; }
float hole_reach() { return R.g_hole[1].w; }

float3 hole_pull(float3 x, float h2)
{
    float r2 = dot(x, x);
    float r = sqrt(r2);
    float w = 1.0 - smoothstep(0.5, 1.0, r / hole_reach());
    return x * (-1.5 * h2 * w / (r2 * r2 * r));
}

// One step of the path at x (horizon radii from the hole) with velocity v; h2 = |x cross v|^2 stays
void hole_step(inout float3 x, inout float3 v, float h2)
{
    float dt = HOLE_STEP * length(x) / length(v);
    float3 k1 = hole_pull(x, h2);
    float3 v2 = v + 0.5 * dt * k1;
    float3 k2 = hole_pull(x + 0.5 * dt * v, h2);
    float3 v3_ = v + 0.5 * dt * k2;
    float3 k3 = hole_pull(x + 0.5 * dt * v2, h2);
    float3 v4_ = v + dt * k3;
    float3 k4 = hole_pull(x + dt * v3_, h2);
    x += dt / 6.0 * (v + 2.0 * v2 + 2.0 * v3_ + v4_);
    v += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

// Distances (scene units) at which o + t d enters and leaves the hole's region; x >= y: it misses it
float2 hole_span(float3 o, float3 d)
{
    float3 c = o - hole_c();
    float R0 = hole_reach() * hole_rs();
    float b = dot(c, d);
    float3 near = c - b * d;  // (steadier than b^2 - c^2 far away)
    float disc = R0 * R0 - dot(near, near);
    if (disc <= 0.0) return float2(1.0, 0.0);
    float s = sqrt(disc);
    return float2(max(-b - s, 0.0), -b + s);
}

// Is the straight way o + t d, t < tmax, through the shadow (rays that are not bent: diffuse and shadow rays)?
bool hole_blocks(float3 o, float3 d, float tmax)
{
    float3 c = (o - hole_c()) / hole_rs();
    float b = -dot(c, d);
    if (b <= 0.0 || b * hole_rs() >= tmax) return false;
    float3 near = c + b * d;
    return dot(near, near) < HOLE_SHADOW * HOLE_SHADOW;
}

// -- the disk ----------------------------------------------------------------------------------------------------------
uint hole_hash(int3 c, uint k)
{
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu ^ k * 0x9e3779b9u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return h;
}

float hole_rnd(int3 c, uint k) { return float(hole_hash(c, k) >> 8) * (1.0 / 16777216.0); }

// Smooth value noise in [0, 1] that repeats every ``wrap`` cells along x
float hole_noise(float3 p, int wrap, uint k)
{
    float3 f = floor(p);
    int3 i = int3(f);
    f = p - f;
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float s = 0.0;
    for (int n = 0; n < 8; n++)
    {
        int3 o = int3(n & 1, (n >> 1) & 1, n >> 2);
        int3 c = i + o;
        c.x = ((c.x % wrap) + wrap) % wrap;
        float3 w = lerp(1.0 - f, f, float3(o));
        s += w.x * w.y * w.z * hole_rnd(c, k);
    }
    return s;
}

// The gas pattern in [0, 1] at angle a (turns), distance r, height q (half thicknesses): long along the orbit, fine across
float hole_streaks(float a, float r, float q)
{
    float det = R.g_hole[5].x;
    uint seed = uint(R.g_hole[5].z);
    float turn = R.g_hole[5].y;
    float inner = R.g_hole[2].x;
    float lr = log(r / inner);
    float om = pow(inner / r, 1.5);  // Kepler, over the inner edge's
    // the inner gas laps the outer one: two copies of the pattern, each starting over every LIFE turns while the other shows
    static const float LIFE = 1.5;
    float sum = 0.0, sq = 0.0;
    for (int c = 0; c < 2; c++)
    {
        float ph = turn / LIFE + 0.5 * float(c);
        float age = ph - floor(ph);
        float w = 1.0 - abs(2.0 * age - 1.0);
        if (w <= 0.0) continue;
        uint k = seed * 977u + uint(int(floor(ph)) * 2 + c) * 31u;
        float an = a - om * (age - 0.5) * LIFE + 0.35 * lr;  // (a loose trailing spiral)
        float v = 0.0, amp = 0.5, tot = 0.0, fr = 7.0 * det;
        int wrap = max(int(5.0 * det + 0.5), 2);
        float bend = hole_noise(float3(an * float(wrap), lr * 4.0, 0.0), wrap, k + 7u) - 0.5;
        for (int o = 0; o < 5; o++)
        {
            v += amp * hole_noise(float3(an * float(wrap), (lr + 0.06 * bend) * fr, q * (0.7 + 0.4 * float(o))), wrap, k + uint(o));
            tot += amp;
            amp *= 0.72;
            fr *= 2.3;
            wrap *= 2;
        }
        sum += w * (v / tot - 0.5);
        sq += w * w;
    }
    return clamp(0.5 + sum / sqrt(max(sq, 1.0e-6)), 0.0, 1.0);
}

// Gas density at x (horizon radii from the hole), 1 = the middle of an even disk
float hole_gas(float3 x, out float r, out float3 e1)
{
    float3 n = R.g_hole[1].xyz;
    float4 dk = R.g_hole[2];
    float z = dot(x, n);
    float3 p = x - z * n;
    r = max(length(p), 1.0e-6);
    e1 = p / r;
    if (r < dk.x || r > dk.y) return 0.0;
    float q = z / (dk.z * r);
    if (abs(q) > 3.0) return 0.0;
    float span = dk.y - dk.x;
    float edge = smoothstep(0.0, 0.05 * span + 0.15, r - dk.x) * pow(saturate((dk.y - r) / (0.55 * span)), 1.5);
    float body = exp(-q * q);
    float s = R.g_hole[4].w;
    if (s <= 0.0) return edge * body;
    float3 ax = abs(n.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 u = normalize(cross(ax, n));
    float a = atan2(dot(e1, cross(n, u)), dot(e1, u)) / (2.0 * HOLE_PI);
    float t = hole_streaks(a, r, q);
    // streaks 1: dark lanes and bright threads round the same mean
    float lanes = smoothstep(0.32, 0.72, t);
    return edge * body * lerp(1.0, 0.04 + 2.0 * lanes * lanes, s);
}

float4 hole_glow(float temp, float4 lam, int spec)
{
    float3 c = max(bb_row(temp).xyz, float3(0.0)) * R.g_hole[4].xyz;
    if (spec == 1) return rgb_emit4(c, lam);
    return float4(c, c.y);
}

struct HoleDisk
{
    float4 le;   // light added along the way (before ``tr``)
    float tr;    // what is let through
};

// The disk along the chord xa..xb (horizon radii from the hole); v the path's velocity there, h2 as hole_step's.
// u: a random offset. ``many``: a long straight ray instead of a step
HoleDisk hole_disk(float3 xa, float3 xb, float3 v, float h2, float u, float4 lam, int spec, bool many)
{
    HoleDisk hd;
    hd.le = float4(0.0);
    hd.tr = 1.0;
    float4 dk = R.g_hole[2];
    if (R.g_hole[5].w <= 0.0) return hd;
    float3 n = R.g_hole[1].xyz;
    float3 e = xb - xa;
    float len = length(e);
    if (len <= 0.0) return hd;
    // the part within three half thicknesses at the outer edge's height, and within the outer radius
    float top = 3.0 * dk.z * min(dk.y, max(length(xa), length(xb)));
    float za = dot(xa, n), zb = dot(xb, n), dz = zb - za;
    float s0 = 0.0, s1 = 1.0;
    if (abs(dz) < 1.0e-9)
    {
        if (abs(za) > top) return hd;
    }
    else
    {
        float p = (-top - za) / dz, q = (top - za) / dz;
        s0 = max(s0, min(p, q));
        s1 = min(s1, max(p, q));
    }
    float ee = len * len, be = dot(xa, e), ce = dot(xa, xa) - dk.y * dk.y * (1.0 + 9.0 * dk.z * dk.z);
    float disc = be * be - ee * ce;
    if (disc <= 0.0) return hd;
    s0 = max(s0, (-be - sqrt(disc)) / ee);
    s1 = min(s1, (-be + sqrt(disc)) / ee);
    if (!(s0 < s1)) return hd;
    float4 lk = R.g_hole[3];
    float mid_r = length(xa + e * (0.5 * (s0 + s1)));
    float fine = 0.4 * dk.z * max(mid_r, dk.x);
    int cnt = clamp(int(ceil((s1 - s0) * len / fine)), 1, many ? 48 : 12);
    float ds = (s1 - s0) * len / float(cnt);
    // the way (backwards) of the light, energy h2-corrected: b = L / E with E^2 = v^2 - h^2 / r^3
    for (int i = 0; i < cnt; i++)
    {
        float3 x = xa + e * (s0 + (s1 - s0) * (float(i) + u) / float(cnt));
        float r;
        float3 e1;
        float g = hole_gas(x, r, e1);
        if (g <= 0.0) continue;
        float temp = lk.y * pow(dk.x / r, lk.z);
        float level = 1.0;
        if (lk.w > 0.0)
        {
            float rr = length(x);
            float en = sqrt(max(dot(v, v) - h2 / (rr * rr * rr), 1.0e-9));
            float bz = -dot(cross(x, v), n) / en;
            float f = sqrt(max(1.0 - 1.5 / r, 0.02)) / max(1.0 - sqrt(0.5 / (r * r * r)) * bz, 0.05);
            temp *= pow(f, lk.w);
        }
        float tq = temp / lk.y;
        level = tq * tq * tq * tq;
        // straight through the middle of the even disk: optical depth ``opacity`` (the Gaussian's width: sqrt(pi) H)
        float tau = g * dk.w / (1.7724539 * dk.z * r) * ds;
        float em = g * lk.x / (1.7724539 * dk.z * r) * ds;
        // light made and hidden evenly over the piece
        float t1 = exp(-tau);
        float own = tau > 1.0e-4 ? (1.0 - t1) / tau : 1.0 - 0.5 * tau;
        hd.le += hole_glow(clamp(temp, 450.0, 49000.0), lam, spec) * (hd.tr * em * level * own);
        hd.tr *= t1;
        if (hd.tr < 1.0e-3) break;
    }
    return hd;
}

// -- the stars ---------------------------------------------------------------------------------------------------------
float star_noise(float3 p, uint k) { return hole_noise(p, 1 << 20, k); }

// Radiance of the star sky towards d. Cells on a cube round the sky each hold a star or none
float3 stars_rgb(float3 d)
{
    float4 a = R.g_stars[0];
    if (a.y <= 0.0) return float3(0.0);
    float4 b = R.g_stars[1];
    float hue = R.g_stars[2].x;
    uint seed = uint(a.w) * 131u;
    float z = dot(d, b.xyz);
    float wide = exp(-z * z / 0.03) * 0.75 + exp(-z * z / 0.25) * 0.25;  // the band's glow
    float clouds = 0.0, amp = 0.55;
    if (b.w > 0.0)
    {
        float3 q = d * 3.0 + 37.0;
        for (int o = 0; o < 5; o++)
        {
            clouds += amp * star_noise(q, seed + 50u + uint(o));
            amp *= 0.55;
            q *= 2.1;
        }
        clouds /= 1.16;
    }
    float3 sum = float3(0.92, 0.95, 1.12) * (0.012 * b.w * wide * smoothstep(0.32, 0.8, clouds));
    float3 ad = abs(d);
    int face = ad.x >= ad.y && ad.x >= ad.z ? (d.x > 0.0 ? 0 : 1) : (ad.y >= ad.z ? (d.y > 0.0 ? 2 : 3) : (d.z > 0.0 ? 4 : 5));
    float m = max(ad.x, max(ad.y, ad.z));
    float2 uv = face < 2 ? d.yz / m : (face < 4 ? d.xz / m : d.xy / m);
    for (int lay = 0; lay < 3; lay++)  // few bright ones, many faint ones
    {
        float cells = lay == 0 ? 40.0 : (lay == 1 ? 110.0 : 260.0);
        float2 g = (uv * 0.5 + 0.5) * cells;
        int2 at = int2(floor(g));
        for (int k = 0; k < 9; k++)
        {
            int2 c = at + int2(k % 3 - 1, k / 3 - 1);
            uint h = hole_hash(int3(c, face * 8 + lay), seed + 3u);
            float pick = float(h & 0xffffu) / 65536.0;
            float share = 0.16 * a.x * (1.0 + 1.5 * b.w * wide * float(lay));
            if (pick >= share) continue;
            uint h2 = hole_hash(int3(c, face * 8 + lay), seed + 4u);
            float2 p = (float2(c) + float2(float(h2 & 0xffffu), float(h2 >> 16)) / 65536.0) / cells * 2.0 - 1.0;
            float3 s = face == 0 ? float3(1.0, p) : face == 1 ? float3(-1.0, p) : face == 2 ? float3(p.x, 1.0, p.y)
                     : face == 3 ? float3(p.x, -1.0, p.y) : face == 4 ? float3(p, 1.0) : float3(p, -1.0);
            float3 off = d - normalize(s);
            float rnd = float((h >> 16) & 0xffu) / 256.0;
            float mag = (lay == 0 ? 6.0 : (lay == 1 ? 1.6 : 0.5)) * (0.15 + 3.0 * rnd * rnd * rnd * rnd);
            float rad = a.z * (lay == 0 ? 1.0 + 0.6 * rnd : 0.8);
            float f = exp(-dot(off, off) / (rad * rad));
            if (f < 1.0e-4) continue;
            float t = float(h >> 24) / 256.0;
            float3 tone = t < 0.6 ? lerp(float3(0.72, 0.84, 1.25), float3(1.0), t / 0.6)
                                  : lerp(float3(1.0), float3(1.3, 0.92, 0.62), (t - 0.6) / 0.4);
            sum += lerp(float3(1.0), tone, hue) * (mag * f);
        }
    }
    return sum * a.y;
}
