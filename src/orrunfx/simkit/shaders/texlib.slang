// SPDX-License-Identifier: GPL-3.0-or-later
// Follows the texture code of Cycles (kernel/svm: noise.h, fractal_noise.h, noisetex.h, voronoi.h, gabor.h, brick.h,
// white_noise.h; util/hash.h). SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al.; 2011-2026 Blender
// Foundation; 2013 Inigo Quilez. Licences of those files: BSD-3-Clause (noise.h), MIT (parts of voronoi.h), Apache-2.0.
//
// The textures of value wires on the graphics card, step for step the same as core/texture_math.py. D is how many numbers of
// a position count. Choices are generic numbers, so a program holds only the code of the ones it uses.
module texlib;

static const float TX_BIG = 3.4028235e38;

// -- hashes ------------------------------------------------------------------------------------------------------
uint tx_rot(uint x, uint k) { return (x << k) | (x >> (32u - k)); }
uint tx_final(uint a, uint b, uint c)
{
    c ^= b; c -= tx_rot(b, 14u);
    a ^= c; a -= tx_rot(c, 11u);
    b ^= a; b -= tx_rot(a, 25u);
    c ^= b; c -= tx_rot(b, 16u);
    a ^= c; a -= tx_rot(c, 4u);
    b ^= a; b -= tx_rot(a, 14u);
    c ^= b; c -= tx_rot(b, 24u);
    return c;
}
uint tx_jenkins<let D : int>(uint4 k)
{
    uint a = 0xDEADBEEFu + (uint(D) << 2) + 13u, b = a, c = a;
    a += k.x;
    if (D > 1) b += k.y;
    if (D > 2) c += k.z;
    if (D == 4)
    {
        a -= c; a ^= tx_rot(c, 4u); c += b;
        b -= a; b ^= tx_rot(a, 6u); a += c;
        c -= b; c ^= tx_rot(b, 8u); b += a;
        a -= c; a ^= tx_rot(c, 16u); c += b;
        b -= a; b ^= tx_rot(a, 19u); a += c;
        c -= b; c ^= tx_rot(b, 4u); b += a;
        a += k.w;
    }
    return tx_final(a, b, c);
}
float tx_unit(uint h) { return float(h) * (1.0 / 4294967295.0); }
float tx_hash<let D : int>(float4 x) { return tx_unit(tx_jenkins<D>(asuint(x))); }

public float tx_white<let D : int>(float4 p) { return tx_hash<D>(p); }
public float3 tx_white3<let D : int>(float4 p)
{
    if (D == 4) return float3(tx_hash<4>(p), tx_hash<4>(p.zxwy), tx_hash<4>(p.wzyx));
    if (D == 3) return float3(tx_hash<3>(p), tx_hash<4>(float4(p.xyz, 1.0)), tx_hash<4>(float4(p.xyz, 2.0)));
    if (D == 2) return float3(tx_hash<2>(p), tx_hash<3>(float4(p.xy, 1.0, 0.0)), tx_hash<3>(float4(p.xy, 2.0, 0.0)));
    return float3(tx_hash<1>(p), tx_hash<2>(float4(p.x, 1.0, 0.0, 0.0)), tx_hash<2>(float4(p.x, 2.0, 0.0, 0.0)));
}

float4 tx_pcg<let D : int>(int4 v)
{
    v = v * 1664525 + 1013904223;
    for (int k = 0; k < 2; k++)
    {
        if (D == 2)
        {
            v.x += v.y * 1664525;
            v.y += v.x * 1664525;
        }
        else if (D == 3)
        {
            v.x += v.y * v.z;
            v.y += v.z * v.x;
            v.z += v.x * v.y;
        }
        else
        {
            v.x += v.y * v.w;
            v.y += v.z * v.x;
            v.z += v.x * v.y;
            v.w += v.y * v.z;
        }
        if (k == 0) v ^= v >> 16;
    }
    return float4(v & 0x7FFFFFFF) * (1.0 / 2147483647.0);
}

// -- gradient noise and its fractals ---------------------------------------------------------------------------------
float tx_neg(float v, uint on) { return on != 0u ? -v : v; }
float tx_grad<let D : int>(uint h, float4 x)
{
    if (D == 1)
    {
        h &= 15u;
        return tx_neg(float(1u + (h & 7u)), h & 8u) * x.x;
    }
    if (D == 2)
    {
        h &= 7u;
        return tx_neg(h < 4u ? x.x : x.y, h & 1u) + tx_neg(2.0 * (h < 4u ? x.y : x.x), h & 2u);
    }
    if (D == 3)
    {
        h &= 15u;
        float vt = (h == 12u || h == 14u) ? x.x : x.z;
        return tx_neg(h < 8u ? x.x : x.y, h & 1u) + tx_neg(h < 4u ? x.y : vt, h & 2u);
    }
    h &= 31u;
    return tx_neg(h < 24u ? x.x : x.y, h & 1u) + tx_neg(h < 16u ? x.y : x.z, h & 2u) + tx_neg(h < 8u ? x.z : x.w, h & 4u);
}

public float tx_snoise<let D : int>(float4 p)
{
    for (int d = 0; d < 4; d++) p[d] = d < D ? fmod(p[d], 100000.0) + (abs(p[d]) >= 1000000.0 ? 0.5 : 0.0) : 0.0;
    float4 fl = floor(p), f = p - fl;
    uint4 c = uint4(int4(fl));
    float4 q = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float sum = 0.0;
    for (int k = 0; k < (1 << D); k++)
    {
        uint4 b = uint4(k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1);
        float w = 1.0;
        for (int d = 0; d < D; d++) w *= b[d] != 0u ? q[d] : 1.0 - q[d];
        sum += w * tx_grad<D>(tx_jenkins<D>(c + b), f - float4(b));
    }
    return sum * (D == 1 ? 0.25 : D == 2 ? 0.6616 : D == 3 ? 0.9820 : 0.8344);
}

// K: 0 fbm, 1 multifractal, 2 hybrid, 3 ridged, 4 hetero terrain; Z: into 0..1 (fbm)
float tx_fractal<let D : int, let K : int, let Z : int>(float4 p, float detail, float rough, float lac, float offset, float gain)
{
    int last = int(detail);
    float rest = detail - floor(detail);
    if (K == 0)
    {
        float scale = 1.0, amp = 1.0, top = 0.0, sum = 0.0;
        for (int i = 0; i <= last; i++)
        {
            sum += tx_snoise<D>(scale * p) * amp;
            top += amp;
            amp *= rough;
            scale *= lac;
        }
        float full = Z != 0 ? 0.5 * sum / top + 0.5 : sum;
        if (rest == 0.0) return full;
        float more = sum + tx_snoise<D>(scale * p) * amp;
        if (Z != 0) more = 0.5 * more / (top + amp) + 0.5;
        return full * (1.0 - rest) + more * rest;
    }
    if (K == 1)
    {
        float value = 1.0, pwr = 1.0;
        for (int i = 0; i <= last; i++)
        {
            value *= pwr * tx_snoise<D>(p) + 1.0;
            pwr *= rough;
            p *= lac;
        }
        return rest != 0.0 ? value * (rest * pwr * tx_snoise<D>(p) + 1.0) : value;
    }
    if (K == 4)
    {
        float pwr = rough, value = offset + tx_snoise<D>(p);
        p *= lac;
        for (int i = 1; i <= last; i++)
        {
            value += (tx_snoise<D>(p) + offset) * pwr * value;
            pwr *= rough;
            p *= lac;
        }
        return rest != 0.0 ? value + rest * ((tx_snoise<D>(p) + offset) * pwr * value) : value;
    }
    if (K == 2)
    {
        float pwr = 1.0, value = 0.0, weight = 1.0;
        for (int i = 0; weight > 0.001 && i <= last; i++)
        {
            weight = min(weight, 1.0);
            float s = (tx_snoise<D>(p) + offset) * pwr;
            pwr *= rough;
            value += weight * s;
            weight *= gain * s;
            p *= lac;
        }
        if (rest != 0.0 && weight > 0.001) value += rest * min(weight, 1.0) * ((tx_snoise<D>(p) + offset) * pwr);
        return value;
    }
    float s = offset - abs(tx_snoise<D>(p));
    s *= s;
    float value = s, pwr = rough;
    for (int i = 1; i <= last; i++)
    {
        p *= lac;
        float weight = clamp(s * gain, 0.0, 1.0);
        s = offset - abs(tx_snoise<D>(p));
        s = s * s * weight;
        value += s * pwr;
        pwr *= rough;
    }
    return value;
}

float4 tx_offset<let D : int>(float seed)
{
    if (D == 1) return float4(100.0 + tx_hash<1>(float4(seed, 0.0, 0.0, 0.0)) * 100.0, 0.0, 0.0, 0.0);
    float4 o = float4(0.0);
    for (int k = 0; k < D; k++) o[k] = 100.0 + tx_hash<2>(float4(seed, float(k), 0.0, 0.0)) * 100.0;
    return o;
}
float4 tx_warp<let D : int>(float4 p, float distortion)
{
    if (distortion == 0.0) return p;
    float4 d = float4(0.0);
    for (int k = 0; k < D; k++) d[k] = tx_snoise<D>(p + tx_offset<D>(float(k))) * distortion;
    return p + d;
}
public float tx_noise<let D : int, let K : int, let Z : int>(float4 p, float detail, float rough, float lac, float offset, float gain,
                                                             float distortion)
{
    p = tx_warp<D>(p, distortion);
    return tx_fractal<D, K, Z>(p, clamp(detail, 0.0, 15.0), max(rough, 0.0), lac, offset, gain);
}
public float3 tx_noise3<let D : int, let K : int, let Z : int>(float4 p, float detail, float rough, float lac, float offset, float gain,
                                                               float distortion)
{
    p = tx_warp<D>(p, distortion);
    detail = clamp(detail, 0.0, 15.0);
    rough = max(rough, 0.0);
    float3 c;
    for (int k = 0; k < 3; k++)
        c[k] = tx_fractal<D, K, Z>(k == 0 ? p : p + tx_offset<D>(float(D + k - 1)), detail, rough, lac, offset, gain);
    return c;
}

// -- Voronoi -----------------------------------------------------------------------------------------------------------
float4 vo_point<let D : int>(int4 c)
{
    return D == 1 ? float4(tx_hash<1>(float4(c)), 0.0, 0.0, 0.0) : D == 2 ? float4(tx_pcg<2>(c).xy, 0.0, 0.0)
        : D == 3 ? float4(tx_pcg<3>(c).xyz, 0.0) : tx_pcg<4>(c);
}
float3 vo_colour<let D : int>(int4 c)
{
    if (D == 1) return tx_white3<1>(float4(c));
    if (D == 2) return tx_pcg<3>(int4(c.xy, 0, 0)).xyz;
    return (D == 3 ? tx_pcg<3>(c) : tx_pcg<4>(c)).xyz;
}
float vo_far<let D : int, let M : int>(float4 a, float e)
{
    a = abs(a);
    if (D == 1) return a.x;
    if (M == 0) return sqrt(dot(a, a));
    if (M == 1) return a.x + a.y + a.z + a.w;
    if (M == 2) return max(max(a.x, a.y), max(a.z, a.w));
    float s = 0.0;
    for (int k = 0; k < D; k++) s += a[k] > 0.0 ? pow(a[k], e) : 0.0;
    return s > 0.0 ? pow(s, 1.0 / e) : 0.0;
}
// the offset of neighbour k of the (2r+1)^D cells, the first direction fastest
int4 vo_offset<let D : int>(int k, int r)
{
    int w = 2 * r + 1;
    return int4(k % w - r, D > 1 ? (k / w) % w - r : 0, D > 2 ? (k / (w * w)) % w - r : 0, D > 3 ? k / (w * w * w) - r : 0);
}
int vo_count<let D : int>(int w) { return D == 1 ? w : D == 2 ? w * w : D == 3 ? w * w * w : w * w * w * w; }

struct VoCell { float d; float3 colour; float4 at; };
VoCell vo_cells<let D : int, let T : int, let M : int>(float4 x, float smooth, float e, float random)
{
    float4 fl = floor(x), at = x - fl;
    int4 cell = int4(fl);
    VoCell r;
    if (T == 2 && smooth != 0.0)
    {
        r.d = 0.0;
        r.colour = float3(0.0);
        r.at = float4(0.0);
        int n = vo_count<D>(5);
        for (int k = 0; k < n; k++)
        {
            int4 o = vo_offset<D>(k, 2);
            float4 pt = float4(o) + vo_point<D>(cell + o) * random;
            float d = vo_far<D, M>(pt - at, e);
            float t = clamp(0.5 + 0.5 * (r.d - d) / smooth, 0.0, 1.0);
            float h = k == 0 ? 1.0 : (3.0 - 2.0 * t) * (t * t);
            float fix = smooth * h * (1.0 - h);
            r.d = r.d * (1.0 - h) + d * h - fix;
            fix /= 1.0 + 3.0 * smooth;
            r.colour = r.colour * (1.0 - h) + vo_colour<D>(cell + o) * h - fix;
            r.at = r.at * (1.0 - h) + pt * h - fix;
        }
        r.at += fl;
        for (int d = D; d < 4; d++) r.at[d] = 0.0;
        return r;
    }
    float d1 = TX_BIG, d2 = TX_BIG;
    int4 o1 = int4(0), o2 = int4(0);
    float4 p1 = float4(0.0), p2 = float4(0.0);
    int n = vo_count<D>(3);
    for (int k = 0; k < n; k++)
    {
        int4 o = vo_offset<D>(k, 1);
        float4 pt = float4(o) + vo_point<D>(cell + o) * random;
        float d = vo_far<D, M>(pt - at, e);
        if (d < d1)
        {
            d2 = d1; o2 = o1; p2 = p1;
            d1 = d; o1 = o; p1 = pt;
        }
        else if (d < d2)
        {
            d2 = d; o2 = o; p2 = pt;
        }
    }
    r.d = T == 1 ? d2 : d1;
    r.colour = vo_colour<D>(cell + (T == 1 ? o2 : o1));
    r.at = (T == 1 ? p2 : p1) + fl;
    return r;
}
float vo_edge<let D : int>(float4 x, float random)
{
    float4 fl = floor(x), at = x - fl;
    int4 cell = int4(fl);
    if (D == 1)
    {
        float mid = vo_point<1>(cell).x * random;
        float left = -1.0 + vo_point<1>(cell - int4(1, 0, 0, 0)).x * random, right = 1.0 + vo_point<1>(cell + int4(1, 0, 0, 0)).x * random;
        return min(abs((mid + left) / 2.0 - at.x), abs((mid + right) / 2.0 - at.x));
    }
    int n = vo_count<D>(3);
    float best = TX_BIG;
    float4 close = float4(0.0);
    for (int k = 0; k < n; k++)
    {
        int4 o = vo_offset<D>(k, 1);
        float4 v = float4(o) + vo_point<D>(cell + o) * random - at;
        float d = dot(v, v);
        if (d < best) { best = d; close = v; }
    }
    best = TX_BIG;
    for (int k = 0; k < n; k++)
    {
        int4 o = vo_offset<D>(k, 1);
        float4 v = float4(o) + vo_point<D>(cell + o) * random - at, e = v - close;
        float q = dot(e, e);
        if (q > 0.0001) best = min(best, dot((close + v) / 2.0, e / sqrt(q)));
    }
    return best;
}
public float tx_voradius<let D : int>(float4 p, float random)
{
    for (int d = D; d < 4; d++) p[d] = 0.0;
    random = clamp(random, 0.0, 1.0);
    float4 fl = floor(p), at = p - fl;
    int4 cell = int4(fl), co = int4(0);
    int n = vo_count<D>(3);
    float best = TX_BIG;
    float4 close = float4(0.0);
    for (int k = 0; k < n; k++)
    {
        int4 o = vo_offset<D>(k, 1);
        float4 pt = float4(o) + vo_point<D>(cell + o) * random, v = pt - at;
        float d = dot(v, v);
        if (d < best) { best = d; close = pt; co = o; }
    }
    best = TX_BIG;
    for (int k = 0; k < n; k++)
    {
        int4 o = vo_offset<D>(k, 1);
        if (all(o == int4(0))) continue;
        o += co;
        float4 v = float4(o) + vo_point<D>(cell + o) * random - close;
        best = min(best, dot(v, v));
    }
    return sqrt(best) / 2.0;
}
public float tx_voedge<let D : int, let Z : int>(float4 p, float detail, float rough, float lac, float random)
{
    for (int d = D; d < 4; d++) p[d] = 0.0;
    detail = clamp(detail, 0.0, 15.0);
    rough = clamp(rough, 0.0, 1.0);
    random = clamp(random, 0.0, 1.0);
    float reach = 0.5 + 0.5 * random, amp = 1.0, top = reach, size = 1.0, dist = 8.0;
    for (int i = 0; float(i) <= ceil(detail); i++)
    {
        float d = vo_edge<D>(p * size, random);
        if (detail == 0.0 || rough == 0.0) { dist = d; break; }
        float near = dist * (1.0 - amp) + min(dist, d / size) * amp, most = top * (1.0 - amp) + reach / size * amp;
        if (float(i) <= detail)
        {
            top = most;
            dist = near;
            size *= lac;
            amp *= rough;
        }
        else
        {
            float rest = detail - floor(detail);
            top = top * (1.0 - rest) + most * rest;
            dist = dist * (1.0 - rest) + min(dist, near) * rest;
        }
    }
    return Z != 0 ? dist / top : dist;
}
// W: 0 distance, 1 colour, 2 position; T: 0 F1, 1 F2, 2 smooth F1; M: the metric
public float4 tx_voronoi<let D : int, let T : int, let M : int, let Z : int, let W : int>(float4 p, float scale, float detail, float rough,
                                                                                         float lac, float smooth, float e, float random)
{
    for (int d = D; d < 4; d++) p[d] = 0.0;
    detail = clamp(detail, 0.0, 15.0);
    rough = clamp(rough, 0.0, 1.0);
    random = clamp(random, 0.0, 1.0);
    smooth = clamp(smooth / 2.0, 0.0, 0.5);
    float h = 0.5 + 0.5 * random;
    float reach = vo_far<D, M>(float4(h, D > 1 ? h : 0.0, D > 2 ? h : 0.0, D > 3 ? h : 0.0), e) * (T == 1 ? 2.0 : 1.0);
    float amp = 1.0, top = 0.0, size = 1.0;
    VoCell sum;
    sum.d = 0.0;
    sum.colour = float3(0.0);
    sum.at = float4(0.0);
    for (int i = 0; float(i) <= ceil(detail); i++)
    {
        VoCell c = vo_cells<D, T, M>(p * size, smooth, e, random);
        if (detail == 0.0 || rough == 0.0) { sum = c; top = 1.0; break; }
        bool whole = float(i) <= detail;
        float k = whole ? 1.0 : detail - floor(detail);
        top += amp * k;
        sum.d += c.d * amp * k;
        sum.colour += c.colour * (amp * k);
        float4 to = sum.at * (1.0 - amp) + c.at / size * amp;
        sum.at = sum.at * (1.0 - k) + to * k;
        if (whole)
        {
            size *= lac;
            amp *= rough;
        }
    }
    if (W == 0) return float4(Z != 0 ? sum.d / (top * reach) : sum.d);
    if (W == 1) return float4(Z != 0 ? sum.colour / top : sum.colour, 0.0);
    sum.at = scale != 0.0 ? sum.at / scale : float4(0.0);
    return D == 1 ? float4(0.0, 0.0, 0.0, sum.at.x) : sum.at;
}

// -- Gabor ---------------------------------------------------------------------------------------------------------------
public float3 tx_gabor<let D : int>(float4 p, float frequency, float anisotropy, float turn, float3 axis)
{
    const float PI = 3.14159265358979;
    float freq = max(frequency, 0.001), iso = 1.0 - clamp(anisotropy, 0.0, 1.0);
    p.w = 0.0;
    if (D == 2) p.z = 0.0;
    float3 fl = floor(p.xyz), at = p.xyz - fl;
    float2 sum = float2(0.0);
    float inc = 0.0, azi = 0.0;
    if (D == 3)
    {
        float ln = length(axis);
        axis = axis / (ln == 0.0 ? 1.0 : ln);
        float flat = length(axis.xy);
        inc = acos(clamp(axis.z, -1.0, 1.0));
        azi = (axis.y < 0.0 ? -1.0 : 1.0) * acos(clamp(axis.x / (flat == 0.0 ? 1.0 : flat), -1.0, 1.0));
    }
    int n = vo_count<D>(3);
    for (int k = 0; k < n; k++)
    {
        float3 o = float3(vo_offset<D>(k, 1).xyz), c = fl + o, q = at - o;
        for (int i = 0; i < 8; i++)
        {
            float s = float(i * 3), s1 = s + 1.0;
            float3 centre = D == 2 ? float3(tx_hash<3>(float4(c.xy, s1, 0.0)), tx_hash<3>(float4(s1, c.xy, 0.0)), 0.0)
                                   : float3(tx_hash<4>(float4(c, s1)), tx_hash<4>(float4(c.z, c.x, s1, c.y)), tx_hash<4>(float4(s1, c.z, c.y, c.x)));
            float3 d = q - centre;
            float r2 = dot(d, d);
            if (r2 >= 1.0) continue;
            float along;
            if (D == 2)
            {
                float a = turn + (tx_hash<3>(float4(c.xy, s, 0.0)) - 0.5) * PI * iso;
                along = d.x * cos(a) + d.y * sin(a);
            }
            else if (iso == 0.0) along = dot(d, axis);
            else
            {
                float a = inc + tx_hash<4>(float4(c, s)) * PI * iso, b = azi + tx_hash<4>(float4(c.z, c.x, s, c.y)) * PI * iso;
                along = dot(d, float3(sin(a) * cos(b), sin(a) * sin(b), cos(a)));
            }
            float w = D == 2 ? tx_hash<3>(float4(c.xy, s + 2.0, 0.0)) : tx_hash<4>(float4(c, s + 2.0));
            float e = exp(-PI * r2) * (0.5 + 0.5 * cos(PI * r2)) * (w < 0.5 ? -1.0 : 1.0), t = 2.0 * PI * along * freq;
            sum += e * float2(cos(t), sin(t));
        }
    }
    float norm = 6.0 * sqrt(8.0 * 0.5 * (D == 2 ? 0.25 : 1.0 / (4.0 * sqrt(2.0))));
    return float3(sum.y / norm * 0.5 + 0.5, (atan2(sum.y, sum.x) + PI) / (2.0 * PI), length(sum) / norm);
}

// -- brick ---------------------------------------------------------------------------------------------------------------
// a modulo n, 0 or more. (Vulkan leaves % of a negative number undefined; NVIDIA cards take it as unsigned)
int tx_wrapped(int a, int n) { return a >= 0 ? a % n : n - 1 - (~a) % n; }
float tx_brick_random(uint n)
{
    n = (n + 1013u) & 0x7FFFFFFFu;
    n = (n >> 13) ^ n;
    return 0.5 * (float((n * (n * n * 60493u + 19990303u) + 1376312589u) & 0x7FFFFFFFu) / 1073741824.0);
}
public float2 tx_brick<let O : int, let S : int>(float4 p, float mortar, float mortar_smooth, float bias, float width, float height,
                                                 float offset, float squash)
{
    int row = int(floor(p.y / height));
    float shift = 0.0;
    if (O != 0 && S != 0)
    {
        width *= tx_wrapped(row, max(S, 1)) != 0 ? 1.0 : squash;
        shift = tx_wrapped(row, max(O, 1)) != 0 ? 0.0 : width * offset;
    }
    int num = int(floor((p.x + shift) / width));
    float x = p.x + shift - width * float(num), y = p.y - height * float(row);
    float tint = clamp(tx_brick_random(uint(row << 16) + uint(num & 0xFFFF)) + bias, 0.0, 1.0);
    float near = min(min(x, y), min(width - x, height - y));
    if (near >= mortar) return float2(tint, 0.0);
    if (mortar_smooth == 0.0) return float2(tint, 1.0);
    float t = clamp((1.0 - near / mortar) / mortar_smooth, 0.0, 1.0);
    return float2(tint, t * t * (3.0 - 2.0 * t));
}

// -- whole numbers -------------------------------------------------------------------------------------------------------
int tx_gcd(int a, int b)
{
    a = abs(a);
    b = abs(b);
    while (b != 0) { int t = a % b; a = b; b = t; }
    return a;
}
// B: and, or, exclusive or, not, shift, rotate, greatest common divisor, least common multiple, power
public float tx_bits<let B : int>(float fa, float fb)
{
    int a = int(clamp(fa, -2147483648.0, 2147483520.0)), b = int(clamp(fb, -2147483648.0, 2147483520.0));
    if (B == 0) return float(a & b);
    if (B == 1) return float(a | b);
    if (B == 2) return float(a ^ b);
    if (B == 3) return float(~a);
    if (B == 4) return abs(b) > 31 ? 0.0 : float(b >= 0 ? a << b : int(uint(a) >> uint(-b)));
    if (B == 5)
    {
        uint s = uint(tx_wrapped(b, 32));
        return s == 0u ? float(a) : float(int((uint(a) << s) | (uint(a) >> (32u - s))));
    }
    if (B == 6) return float(tx_gcd(a, b));
    if (B == 7)
    {
        int g = tx_gcd(a, b);
        return g != 0 ? float(abs(a / g * b)) : 0.0;
    }
    if (b < 0) return a == 1 ? 1.0 : a == -1 ? ((b & 1) != 0 ? -1.0 : 1.0) : 0.0;
    int r = 1;
    for (int k = 0; k < 32 && b != 0; k++)
    {
        if ((b & 1) != 0) r *= a;
        a *= a;
        b >>= 1;
    }
    return float(r);
}

// Singular values of the matrix with rows x, y, z, as core/values.py _svd. W: 0 row R of U, 1 the values, 2 row R of V
void tx_pair(inout float3 bp, inout float3 bq, inout float3 vp, inout float3 vq)
{
    float g = dot(bp, bq);
    if (g == 0.0) return;
    float far = (dot(bq, bq) - dot(bp, bp)) / (2.0 * g);
    float t = (far < 0.0 ? -1.0 : 1.0) / (abs(far) + sqrt(1.0 + far * far)), c = 1.0 / sqrt(1.0 + t * t), s = c * t;
    float3 b = bp, v = vp;
    bp = c * b - s * bq; bq = s * b + c * bq;
    vp = c * v - s * vq; vq = s * v + c * vq;
}
void tx_larger(inout float sp, inout float sq, inout float3 bp, inout float3 bq, inout float3 vp, inout float3 vq)
{
    if (sq <= sp) return;
    float s = sp; sp = sq; sq = s;
    float3 b = bp; bp = bq; bq = b;
    float3 v = vp; vp = vq; vq = v;
}
public float3 tx_svd<let W : int, let R : int>(float3 x, float3 y, float3 z)
{
    float3 b0 = float3(x.x, y.x, z.x), b1 = float3(x.y, y.y, z.y), b2 = float3(x.z, y.z, z.z);
    float3 v0 = float3(1, 0, 0), v1 = float3(0, 1, 0), v2 = float3(0, 0, 1);
    for (int k = 0; k < 8; k++)
    {
        tx_pair(b0, b1, v0, v1);
        tx_pair(b0, b2, v0, v2);
        tx_pair(b1, b2, v1, v2);
    }
    float s0 = length(b0), s1 = length(b1), s2 = length(b2);
    tx_larger(s0, s1, b0, b1, v0, v1);
    tx_larger(s0, s2, b0, b2, v0, v2);
    tx_larger(s1, s2, b1, b2, v1, v2);
    if (W == 1) return float3(s0, s1, s2);
    if (W == 2) return float3(v0[R], v1[R], v2[R]);
    float3 u0 = s0 > 0.0 ? b0 / s0 : float3(1, 0, 0);
    float3 u1 = s1 > s0 * 1e-6 ? b1 / s1 : normalize(cross(u0, abs(u0.x) < 0.7 ? float3(1, 0, 0) : float3(0, 1, 0)));
    float3 u2 = s2 > s0 * 1e-6 ? b2 / s2 : cross(u0, u1);
    return float3(u0[R], u1[R], u2[R]);
}

// Straight lines between n even numbers from u[0]
public float tx_table(float* u, int n, float t)
{
    float x = clamp(t, 0.0, 1.0) * float(n - 1);
    int i = clamp(int(x), 0, n - 2);
    return u[i] + (u[i + 1] - u[i]) * (x - float(i));
}
