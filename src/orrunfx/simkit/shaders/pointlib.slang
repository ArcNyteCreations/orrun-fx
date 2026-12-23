// SPDX-License-Identifier: GPL-3.0-or-later
// The functions of point code (core/pointprog.py) on the GPU, step for step the same as its NumPy ones.
module pointlib;

public __generic<let N : int> vector<float, N> pp_div(vector<float, N> a, vector<float, N> b)
{
    vector<float, N> r;
    for (int i = 0; i < N; i++) r[i] = b[i] == 0.0 ? 0.0 : a[i] / b[i];
    return r;
}
public float pp_div(float a, float b) { return b == 0.0 ? 0.0 : a / b; }
public __generic<let N : int> vector<float, N> pp_pow(vector<float, N> a, vector<float, N> b)
{
    return pow(max(a, vector<float, N>(1e-30)), b);
}
// (0, 0) has no direction; every card gives something else there, NumPy gives 0
public __generic<let N : int> vector<float, N> pp_atan2(vector<float, N> y, vector<float, N> x)
{
    vector<float, N> r;
    for (int i = 0; i < N; i++) r[i] = pp_atan2(y[i], x[i]);
    return r;
}
public float pp_atan2(float y, float x) { return x == 0.0 && y == 0.0 ? 0.0 : atan2(y, x); }
public float pp_pow(float a, float b) { return pow(max(a, 1e-30), b); }

#define PP_EACH1(NAME, BODY) \
    public float NAME(float a) { return BODY; } \
    public float2 NAME(float2 a) { return BODY; } \
    public float3 NAME(float3 a) { return BODY; } \
    public float4 NAME(float4 a) { return BODY; }
PP_EACH1(pp_pow2, a * a)
PP_EACH1(pp_pow3, a * a * a)
PP_EACH1(pp_pow4, (a * a) * (a * a))
PP_EACH1(pp_asin, asin(clamp(a, -1.0, 1.0)))
PP_EACH1(pp_acos, acos(clamp(a, -1.0, 1.0)))
PP_EACH1(pp_exp, exp(min(a, 80.0)))
PP_EACH1(pp_log, log(max(a, 1e-30)))
PP_EACH1(pp_sqrt, sqrt(max(a, 0.0)))
PP_EACH1(pp_round, floor(a + 0.5))
PP_EACH1(pp_fract, a - floor(a))

#define PP_MORE(T) \
    public T pp_mod(T a, T b) { return a - b * floor(pp_div(a, b)); } \
    public T pp_mix(T a, T b, T t) { return a + (b - a) * t; } \
    public T pp_clamp(T x, T a, T b) { return min(max(x, a), b); } \
    public T pp_step(T a, T x) { return step(a, x); } \
    public T pp_smooth(T a, T b, T x) { T t = clamp(pp_div(x - a, b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); } \
    public T pp_fit(T x, T a, T b, T c, T d) { return c + (d - c) * clamp(pp_div(x - a, b - a), 0.0, 1.0); } \
    public float pp_len(T a) { return sqrt(dot(a, a)); } \
    public float pp_dist(T a, T b) { return pp_len(a - b); } \
    public T pp_unit(T a) { float d = pp_len(a); return d == 0.0 ? T(0.0) : a / d; }
PP_MORE(float)
PP_MORE(float2)
PP_MORE(float3)
PP_MORE(float4)

public float3 pp_rotate(float3 v, float3 axis, float deg)
{
    float3 k = pp_unit(axis);
    float a = deg * 0.017453292519943295, c = cos(a), s = sin(a);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}

uint pp_mix32(uint h)
{
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}
uint pp_seed(float s) { return uint(int(clamp(s, -2.0e9, 2.0e9))); }

uint pp_h(uint h, float x) { return pp_mix32(h ^ asuint(x == 0.0 ? 0.0 : x)) + 0x632BE59Bu; }
uint pp_h0(float seed, uint k) { return pp_mix32(pp_seed(seed) * 0x9E3779B9u + k * 0x7F4A7C15u); }
float pp_out(uint h) { return float(pp_mix32(h) >> 8) * (1.0 / 16777216.0); }
float pp_rk(float x, float s, uint k) { return pp_out(pp_h(pp_h0(s, k), x)); }
float pp_rk(float2 x, float s, uint k) { return pp_out(pp_h(pp_h(pp_h0(s, k), x.x), x.y)); }
float pp_rk(float3 x, float s, uint k) { return pp_out(pp_h(pp_h(pp_h(pp_h0(s, k), x.x), x.y), x.z)); }
float pp_rk(float4 x, float s, uint k) { return pp_out(pp_h(pp_h(pp_h(pp_h(pp_h0(s, k), x.x), x.y), x.z), x.w)); }
#define PP_RAND(T) \
    public float pp_rand(T x, float s) { return pp_rk(x, s, 0u); } \
    public float3 pp_rand3(T x, float s) { return float3(pp_rk(x, s, 0u), pp_rk(x, s, 1u), pp_rk(x, s, 2u)); }
PP_RAND(float)
PP_RAND(float2)
PP_RAND(float3)
PP_RAND(float4)

// gradient noise in space and time: value in .w, its slope in .xyz
float4 pp_noise4(float3 p, float t, float seed)
{
    float4 x = float4(p, t), fl = floor(x), f = x - fl;
    int4 c = int4(clamp(fl, -2.0e9, 2.0e9));
    float4 q = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float4 dq = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    uint s = pp_seed(seed) * 0x9E3779B9u;
    float4 r = float4(0.0);
    for (uint k = 0; k < 16; k++)
    {
        uint4 b = uint4(k & 1u, (k >> 1) & 1u, (k >> 2) & 1u, (k >> 3) & 1u);
        uint4 i = uint4(c) + b;
        uint h = pp_mix32((i.x * 73856093u) ^ (i.y * 19349663u) ^ (i.z * 83492791u) ^ (i.w * 39916801u) ^ s);
        float4 g = float4(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u, h >> 24) * (2.0 / 255.0) - 1.0;
        float v = dot(g, f - float4(b));
        float4 w = lerp(1.0 - q, q, float4(b));
        float3 sg = (float3(b.xyz) * 2.0 - 1.0) * dq.xyz * v;
        r.w += w.x * w.y * w.z * w.w * v;
        r.xyz += w.x * w.y * w.z * w.w * g.xyz + sg * float3(w.y * w.z, w.x * w.z, w.x * w.y) * w.w;
    }
    r.w = clamp(r.w, -1.0, 1.0);
    return r;
}
public float pp_noise(float3 p, float t, float s) { return pp_noise4(p, t, s).w; }
public float3 pp_noise3(float3 p, float t, float s)
{
    return float3(pp_noise4(p, t, s).w, pp_noise4(p, t, s + 101.0).w, pp_noise4(p, t, s + 202.0).w);
}
public float pp_fbm(float3 p, float t, float octaves, float s)
{
    int n = int(clamp(floor(octaves), 1.0, 8.0));
    float r = 0.0, f = 1.0, a = 1.0;
    for (int o = 0; o < n; o++, f *= 2.0, a *= 0.5) r += a * pp_noise4(p * f, t * f, s + float(37 * o)).w;
    return r;
}
public float3 pp_curl(float3 p, float t, float octaves, float s)
{
    int n = int(clamp(floor(octaves), 1.0, 8.0));
    float3 r = float3(0.0);
    float f = 1.0, m = 1.0;
    for (int o = 0; o < n; o++, f *= 2.0, m *= 0.5)
    {
        float k = s + float(37 * o);
        float3 a = pp_noise4(p * f, t * f, k).xyz, b = pp_noise4(p * f, t * f, k + 101.0).xyz, c = pp_noise4(p * f, t * f, k + 202.0).xyz;
        r += m * float3(c.y - b.z, a.z - c.x, b.x - a.y);
    }
    return r;
}
