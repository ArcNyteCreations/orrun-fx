// SPDX-License-Identifier: GPL-3.0-or-later
// Sampling shared by the Slang kernels (pt.slang, film.slang): Warp's PCG random numbers, the padded
// Owen-scrambled Sobol sampler of render.py (sample4, stream_seed) and direction helpers, bit for bit as the Warp
// renderer so the same seed gives the same sample streams.

import res;

static const uint SOBOL_BLOCK = 16;
static const float SAMPLER_PI = 3.14159265358979;

// --- Warp's PCG random numbers (warp/native/rand.h) -----------------------------------------------------------
uint rand_pcg(uint state)
{
    uint b = state * 747796405u + 2891336453u;
    uint c = ((b >> ((b >> 28u) + 4u)) ^ b) * 277803737u;
    return (c >> 22u) ^ c;
}

uint rand_init(uint seed, uint offset) { return rand_pcg(seed + rand_pcg(offset)); }

float randf(inout uint state)
{
    state = rand_pcg(state);
    return float(state >> 8) * (1.0 / 16777216.0);
}

// --- the sampler (render.py: sample4, stream_seed) ------------------------------------------------------------
uint reverse_bits_u(uint x) { return reversebits(x); }

uint nested_uniform_scramble(uint x, uint seed)
{
    x = reverse_bits_u(x);
    x = x + seed;
    x = x ^ (x * 0x6C50B47Cu);
    x = x ^ (x * 0xB82F1E52u);
    x = x ^ (x * 0xC7AFE638u);
    x = x ^ (x * 0x8D22F6E6u);
    return reverse_bits_u(x);
}

uint hash_combine(uint seed, uint v) { return seed ^ (v + (seed << 6u) + (seed >> 2u)); }

uint hash_u32(uint x)
{
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    return x ^ (x >> 16u);
}

uint sobol_u32(uint index, int dim)
{
    uint r = 0u;
    uint i = index;
    int b = 0;
    while (i != 0u)
    {
        if ((i & 1u) != 0u) r = r ^ R.g_sobol[dim * 32 + b];
        i = i >> 1u;
        b += 1;
    }
    return r;
}

float u32_to_unit(uint x) { return min(float(x >> 8u) * (1.0 / 16777216.0), 0.99999994); }

uint permute_block(uint i, uint mask, uint p)
{
    i = i ^ p;
    i = i * 0xE170893Du;
    i = i ^ (p >> 16u);
    i = i ^ ((i & mask) >> 4u);
    i = i ^ (p >> 8u);
    i = i * 0x0929EB3Fu;
    i = i ^ (p >> 23u);
    i = i ^ ((i & mask) >> 1u);
    i = i * (1u | (p >> 27u));
    i = i * 0x6935FA69u;
    i = i ^ ((i & mask) >> 11u);
    i = i * 0x74DCB303u;
    i = i ^ ((i & mask) >> 2u);
    i = i * 0x9E501CC3u;
    i = i ^ ((i & mask) >> 2u);
    i = i * 0xC860A3DFu;
    i = i & mask;
    i = i ^ (i >> 5u);
    return (i + p) & mask;
}

float4 sample4(int index, uint seed)
{
    uint ui = uint(index);
    uint blk = SOBOL_BLOCK;
    uint b = ui / blk;
    uint i = (b ^ (hash_u32(seed + 0x2545F491u) >> 8u)) * blk
             + permute_block(ui % blk, blk - 1u, hash_u32(seed ^ (b * 0x9E3779B9u)));
    return float4(u32_to_unit(nested_uniform_scramble(sobol_u32(i, 0), hash_u32(seed ^ 0x9E3779B9u))),
                  u32_to_unit(nested_uniform_scramble(sobol_u32(i, 1), hash_u32(seed ^ 0x3C6EF372u))),
                  u32_to_unit(nested_uniform_scramble(sobol_u32(i, 2), hash_u32(seed ^ 0xDAA66D2Bu))),
                  u32_to_unit(nested_uniform_scramble(sobol_u32(i, 3), hash_u32(seed ^ 0x78DDE6E4u))));
}

uint stream_seed(int pix, int seed, int use)
{
    return hash_u32(hash_combine(hash_u32(uint(pix) ^ hash_u32(uint(seed) + 0x51ED27u)), uint(use)));
}

float3 sample_cone(float3 axis, float cos_max, float u1, float u2)
{
    float cos_t = 1.0 - u1 * (1.0 - cos_max);
    float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    float phi = 2.0 * SAMPLER_PI * u2;
    float3 a = abs(axis.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(a, axis));
    float3 b = cross(axis, t);
    return t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + axis * cos_t;
}

// Shirley-Chiu concentric map of the unit square onto the unit disc (pbrt-v4 SampleUniformDiskConcentric)
float2 disk_concentric(float u1, float u2)
{
    float a = 2.0 * u1 - 1.0;
    float b = 2.0 * u2 - 1.0;
    if (a == 0.0 && b == 0.0) return float2(0.0);
    float r;
    float t;
    if (abs(a) > abs(b))
    {
        r = a;
        t = SAMPLER_PI / 4.0 * (b / a);
    }
    else
    {
        r = b;
        t = SAMPLER_PI / 2.0 - SAMPLER_PI / 4.0 * (a / b);
    }
    return r * float2(cos(t), sin(t));
}

// A thin lens (pbrt-v4 PerspectiveCamera::GenerateRay): the pinhole ray (o, d) moves its origin to a point of the
// lens disc of radius lens_r (in the camera's right/up plane) and aims at where it met the focus plane, focus
// along the view axis. lens_r = 0 leaves the pinhole ray.
void thin_lens(inout float3 o, inout float3 d, float3 fwd, float3 right, float3 up, float lens_r, float focus,
               float u1, float u2)
{
    if (lens_r <= 0.0) return;
    float2 p = disk_concentric(u1, u2) * lens_r;
    float3 pf = o + d * (focus / dot(d, fwd));
    o = o + right * p.x + up * p.y;
    d = normalize(pf - o);
}

float3 onb_cosine(float3 n, float u1, float u2)
{
    float r = sqrt(u1);
    float phi = 2.0 * SAMPLER_PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));
    float3 a = abs(n.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(a, n));
    float3 b = cross(n, t);
    return x * t + y * b + z * n;
}


// wp.randi: the next state as a signed int (the seeds Warp hands to sub-streams)
int randi(inout uint state)
{
    state = rand_pcg(state);
    return int(state);
}
