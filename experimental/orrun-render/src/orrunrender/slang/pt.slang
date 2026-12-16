// SPDX-License-Identifier: GPL-3.0-or-later
// The FR1 path tracer core of Orrun Render (experimental/orrun-render/src/orrunrender/render.py, render_kernel)
// in Slang, for scenes of field instances under a sun and a constant sky: pinhole camera with the padded,
// Owen-scrambled Sobol sampler, sun next-event estimation with MIS, Principled BSDF v2 or Lambert, FR2/FR3 tiles,
// Russian roulette from bounce 3, accumulation. One source for Vulkan (SPIR-V) and D3D12 (DXIL).
//
// FR8: strands (strands.slang) with the Huang hair BSDF (hair.slang), hit kind 4, as render.py's HAIR path.
//
// Not ported (not in an FR1 scene): meshes and emissive triangles, point/spot/area lamps, splats,
// subsurface, render passes, the FR4 light cache, spectral mode. The Python side refuses scenes that use them.

import res;
import field;
import principled;
import rt;
import strands;
import hair;

static const float RAY_EPS = 1.0e-4;
static const uint SOBOL_BLOCK = 16;

struct Frame
{
    float4 cam_pos;    // w: tan(fov / 2)
    float4 cam_right;
    float4 cam_up;
    float4 cam_fwd;
    float4 env;
    float4 sun_dir;    // w: cos of the half angle
    float4 sun_rgb;    // w: pdf (1 / solid angle)
    int width;
    int height;
    int max_bounces;
    int sample0;
    int n_samples;
    int seed;
    int sun_on;
    float p_sun;
};

uniform ConstantBuffer<Frame> g_frame;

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

// --- lights: the sun (render.py: sample_cone, sample_lamp's sun branch, sun_mis) ------------------------------
float3 sample_cone(float3 axis, float cos_max, float u1, float u2)
{
    float cos_t = 1.0 - u1 * (1.0 - cos_max);
    float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    float phi = 2.0 * PI * u2;
    float3 a = abs(axis.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(a, axis));
    float3 b = cross(axis, t);
    return t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + axis * cos_t;
}

struct LampSample
{
    float3 o;
    float3 wi;
    float dist;
    float pdf;
};

// The scene has no emissive triangles, so with the sun on, NEE always picks it (p_sun = 1).
LampSample sample_sun(float4 ul, float3 origin, float3 back, float3 n_side)
{
    LampSample ls;
    ls.o = origin;
    ls.wi = float3(0.0, 0.0, 1.0);
    ls.dist = 0.0;
    ls.pdf = 0.0;
    if (g_frame.sun_on == 0) return ls;
    float ps = g_frame.p_sun;
    if (!(ul.z < ps)) return ls;
    float3 wi = sample_cone(g_frame.sun_dir.xyz, g_frame.sun_dir.w, ul.x, ul.y);
    if (dot(wi, n_side) < 0.0) ls.o = back;
    ls.wi = wi;
    ls.dist = 1.0e20;
    ls.pdf = ps * g_frame.sun_rgb.w;
    return ls;
}

float sun_mis(int bounce, float pdf_bsdf)
{
    if (bounce == 0) return 1.0;
    float pl = g_frame.p_sun * g_frame.sun_rgb.w;
    return pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pl * pl);
}

float3 onb_cosine(float3 n, float u1, float u2)
{
    float r = sqrt(u1);
    float phi = 2.0 * PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));
    float3 a = abs(n.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(a, n));
    float3 b = cross(n, t);
    return x * t + y * b + z * n;
}

// skip: the strand piece the ray leaves (-1: none); such rays start exactly on the fibre, with no offset
float transmittance(float3 o, float3 d, float dist, int skip)
{
    if (field_occluded(o, d, skip >= 0 ? 0.0 : RAY_EPS, dist)) return 0.0;
    return strand_blocks(o, d, dist, skip) ? 0.0 : 1.0;
}

// render.py's trace() for fields and strands: kind 0 miss, 3 field, 4 strand
struct Hit
{
    int kind;
    float t;
    float eps;    // how far new rays leave the surface: RAY_EPS, a fine field's 0.05 cell, 0 on a strand
    FieldHit fh;
    StrandHit sh;
};

Hit trace(float3 o, float3 d, int skip)
{
    Hit h;
    h.fh = field_trace(o, d, skip >= 0 ? 0.0 : RAY_EPS, 1.0e30);
    h.kind = h.fh.inst >= 0 ? 3 : 0;
    h.t = h.fh.t;
    h.eps = h.kind == 3 ? min(RAY_EPS, R.g_inst[h.fh.inst].eps) : RAY_EPS;
    h.sh = strand_trace(o, d, h.t, skip);
    if (h.sh.seg >= 0)
    {
        h.kind = 4;
        h.t = h.sh.t;
        h.eps = 0.0;
    }
    return h;
}

// --- the path loop --------------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(64, 1, 1)]
void pt_main(uint3 tid: SV_DispatchThreadID)
{
    Frame fr = g_frame;
    int width = fr.width;
    int height = fr.height;
    int pix = int(tid.y * R.g_dispatch_w + tid.x);
    if (pix >= width * height) return;
    int px = pix % width;
    int py = pix / width;
    float aspect = float(height) / float(width);
    float tan_half = fr.cam_pos.w;
    float3 env = fr.env.xyz;
    float3 sun_rgb = fr.sun_rgb.xyz;
    float3 total = float3(0.0);
    for (int s = 0; s < fr.n_samples; s++)
    {
        uint rng = rand_init(uint(fr.seed), uint((fr.sample0 + s) * width * height + pix));
        int si = fr.sample0 + s;
        float4 cs = sample4(si, stream_seed(pix, fr.seed, 0));
        float sx = (float(px) + cs.x) / float(width) * 2.0 - 1.0;
        float sy = 1.0 - (float(py) + cs.y) / float(height) * 2.0;
        float3 d = normalize(fr.cam_fwd.xyz + fr.cam_right.xyz * (sx * tan_half) + fr.cam_up.xyz * (sy * tan_half * aspect));
        float3 o = fr.cam_pos.xyz;
        // FR5: the viewport's camera rays trace the brick level that matches their footprint (dithered)
        s_lod = NO_LOD;
        if (RT.on == 1 && R.g_lod == 1 && RT.lod_spread > 0.0) s_lod = float4(0.0, RT.lod_spread, randf(rng), -1.0);
        float3 beta = float3(1.0);
        float3 radiance = float3(0.0);
        float pdf_bsdf = 0.0;
        int skip = -1;
        for (int bounce = 0; bounce < fr.max_bounces + 2; bounce++)
        {
            Hit hh = trace(o, d, skip);
            FieldHit h = hh.fh;
            rng = rand_pcg(rng);  // render.py's trace() takes wp.randi(rng) (splat coverage): keep the streams aligned
            float4 ul = sample4(si, stream_seed(pix, fr.seed, 1 + 2 * bounce));
            float4 ub = sample4(si, stream_seed(pix, fr.seed, 2 + 2 * bounce));
            if (hh.kind == 0)
            {
                if (bounce == 0 && s == 0) gbuffer_write(pix, o + d * 1.0e6, float3(0.0), float3(1.0), -1);
                radiance += beta * env;
                if (fr.sun_on != 0 && bounce > 0 && dot(d, fr.sun_dir.xyz) >= fr.sun_dir.w)
                    radiance += beta * sun_rgb * sun_mis(bounce, pdf_bsdf);
                break;
            }
            float3 x = o + hh.t * d;
            if (hh.kind == 4)
            {
                // FR8 strand: Huang 2022 near-field microfacet hair, pdf 1 for MIS as Cycles (render.py HAIR)
                if (bounce == fr.max_bounces + 1) break;
                StrandHit sh = hh.sh;
                float3 n = dot(sh.normal, d) > 0.0 ? -sh.normal : sh.normal;
                int cur_skip = sh.seg;  // rays leave a fibre from exactly its surface and skip its piece
                float cov = 1.0e9;
                if (bounce == 0) cov = hh.t * tan_half / float(width) / sh.radius;  // a pixel's width of the fibre
                int ci = R.g_st_curve[sh.seg];
                float4 hp = R.g_st_hair[ci];
                float4 hq = R.g_st_hair2[ci];
                HairFrame hf = hair_frame(sh.tangent, n, -d, cov, float4(hp.x, hp.y, hp.z, hp.x), hp.w, hq.z);
                LampSample ls = sample_sun(ul, x, x, float3(0.0));
                if (ls.pdf > 0.0)
                {
                    float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip);
                    if (tr > 0.0)
                    {
                        rng = rand_pcg(rng);
                        float4 fv = hair_eval(hf, ls.wi, rng);
                        float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + 1.0);
                        radiance += beta * fv.xyz * sun_rgb * (tr * w / ls.pdf);
                    }
                }
                rng = rand_pcg(rng);
                HairSample hs = hair_sample(hf, ub, rng);
                if (hs.ok == 0) break;
                beta = beta * hs.w.xyz;
                pdf_bsdf = 1.0;
                if (bounce >= 3)
                {
                    float p = min(max(beta.x, max(beta.y, beta.z)), 0.95);
                    if (randf(rng) >= p) break;
                    beta = beta / p;
                }
                o = x;
                d = hs.wo;
                skip = cur_skip;
                continue;
            }
            skip = -1;
            // FR5: rays after the first hit keep its footprint, and its level for that instance
            if (s_lod.x > 0.0 || s_lod.y > 0.0) s_lod = float4(s_lod.x + s_lod.y * hh.t, 0.0, s_lod.z, float(h.inst * 64 + h.lvl));
            float eps = hh.eps;
            int m = R.g_inst[h.inst].mat;
            FieldShade fs = field_shade_nm(h.inst, h.b, h.p, h.nl, h.normal, h.nm);
            float3 albedo = shade_colour(fs, R.g_mat_albedo[m].xyz);
            if (bounce == fr.max_bounces + 1) break;
            // FR3: leave on the side of the surface hit; shade with the smooth or tile normal
            bool flip = dot(h.ng, d) > 0.0;
            float3 ng = flip ? -h.ng : h.ng;
            float3 ns = fs.ok == 1 ? fs.n : h.normal;
            if (flip) ns = -ns;
            float3 n = valid_shading_normal(ng, -d, ns);
            float3 origin = x + ng * eps;
            int pid = R.g_mat_pidx[m];
            // FR4 real-time frame (RT.on): the G-buffer at the first hit; past it, a diffuse-enough surface gives
            // its cached light and the path ends (glossy, metal and glass trace on, so reflections stay exact)
            if (bounce == 0 && s == 0) gbuffer_write(pix, x, n, albedo, h.inst, h.lvl);
            if (bounce >= 1 && RT.on == 1)
            {
                float3 dif = albedo;
                bool diffuse = true;
                if (pid >= 0)
                {
                    PMat cpm = R.g_pmats[pid];
                    float2 crm = fs.ok == 1 ? shade_roughmetal(fs, cpm.roughness, cpm.metallic) : float2(cpm.roughness, cpm.metallic);
                    diffuse = !(crm.y > 0.5 || cpm.transmission > 0.5 || crm.x < 0.4);
                    dif = albedo * (1.0 - crm.y);
                }
                FieldRead cb = bounce_read(h.inst, h.b, h.p, h.nl, h.ng, d);
                if (diffuse && cb.w > 0.0)
                {
                    radiance += beta * dif * cb.e * INV_PI;
                    break;
                }
            }
            if (pid >= 0)
            {
                PMat pm = R.g_pmats[pid];
                if (fs.ok == 1)
                {
                    float2 rmv = shade_roughmetal(fs, pm.roughness, pm.metallic);
                    pm.roughness = rmv.x;
                    pm.metallic = rmv.y;
                }
                int back = dot(h.normal, d) > 0.0 ? 1 : 0;
                Closures cl = closures_setup(pm, c4(albedo), R.g_p_spec[pid], R.g_p_coat[pid], R.g_p_sheen[pid], 0.0, n, -d, back);
                float3 n_pick = pm.transmission > 0.0 ? float3(0.0) : n;
                LampSample ls = sample_sun(ul, origin, x - ng * eps, ng);
                if (ls.pdf > 0.0)
                {
                    BsdfEval ev = closures_eval(cl, ls.wi);
                    if (ev.f.x + ev.f.y + ev.f.z + ev.f.w > 0.0)
                    {
                        float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1);
                        if (tr > 0.0)
                        {
                            float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ev.pdf * ev.pdf);
                            radiance += beta * ev.f.xyz * sun_rgb * (tr * w / ls.pdf);
                        }
                    }
                }
                BsdfSample bs = closures_sample(cl, ub);
                if (bs.ok == 0) break;
                if (fs.ok == 1)
                {
                    if (bs.refract == 0 && bs.sss == 0 && dot(bs.wo, ng) <= 0.0) break;
                    if (R.g_ao == 1) beta = beta * shade_occlusion(fs);
                }
                beta = beta * bs.w.xyz;
                if (bs.sss == 1) break;  // no subsurface on fields here (FR6)
                pdf_bsdf = bs.pdf;
                if (bounce >= 3)
                {
                    float p = min(max(beta.x, max(beta.y, beta.z)), 0.95);
                    if (randf(rng) >= p) break;
                    beta = beta / p;
                }
                o = bs.refract == 1 ? x - ng * eps : origin;
                d = bs.wo;
                continue;
            }
            // FR4 (N3c) glued ratio estimator at the camera's hit: direct light = the cache's shadowed / unshadowed
            // ratio here x a few unshadowed sun samples (no shadow ray), plus the cached indirect light; the path ends
            if (bounce == 0 && RT.on == 1)
            {
                FieldRead cr = camera_read(h.inst, h.b, h.p, h.nl, h.ng, d);
                if (cr.w > 0.0)
                {
                    float ratio = cr.su > 0.0 ? min(cr.ss / cr.su, 1.0) : 0.0;
                    float3 cd = float3(0.0);
                    for (int kk = 0; kk < RATIO_SAMPLES; kk++)
                    {
                        float4 ulk = float4(frac(ul.x + float(kk) * 0.7548777), frac(ul.y + float(kk) * 0.5698403),
                                            frac(ul.z + float(kk) * 0.6180340), ul.w);
                        LampSample lk = sample_sun(ulk, origin, origin, float3(0.0));
                        float ck = dot(n, lk.wi);
                        if (lk.pdf > 0.0 && ck > 0.0)
                        {
                            float pb = ck / PI;
                            float wk = lk.pdf * lk.pdf / (lk.pdf * lk.pdf + pb * pb);
                            cd += sun_rgb * (ck / PI * wk / lk.pdf);
                        }
                    }
                    radiance += beta * albedo * (cd * (ratio / float(RATIO_SAMPLES)) + cr.ei * INV_PI);
                    break;
                }
            }
            // Lambert: next-event estimation on the sun, then a cosine-sampled bounce (f cos / pdf = albedo)
            LampSample ls = sample_sun(ul, origin, origin, float3(0.0));
            float cos_x = dot(n, ls.wi);
            if (ls.pdf > 0.0 && cos_x > 0.0)
            {
                float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1);
                if (tr > 0.0)
                {
                    float pdf_b = cos_x / PI;
                    float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pdf_b * pdf_b);
                    radiance += beta * albedo * sun_rgb * (cos_x / PI * tr * w / ls.pdf);
                }
            }
            float3 nd = onb_cosine(n, ub.x, ub.y);
            if (dot(nd, ng) <= 0.0) break;
            pdf_bsdf = max(dot(n, nd), 1.0e-8) / PI;
            beta = beta * albedo;
            if (fs.ok == 1 && R.g_ao == 1) beta = beta * shade_occlusion(fs);
            if (bounce >= 3)
            {
                float p = min(max(beta.x, max(beta.y, beta.z)), 0.95);
                if (randf(rng) >= p) break;
                beta = beta / p;
            }
            o = origin;
            d = nd;
        }
        total += radiance;
    }
#ifdef COLD_SALT
    // cold-compile runs: a constant only this build has, so no Slang or driver cache can serve the program
    R.g_accum[pix] = R.g_accum[pix] + float4(total, float(COLD_SALT) * 1.0e-30);
#else
    R.g_accum[pix] = R.g_accum[pix] + float4(total, 0.0);
#endif
}

// Accumulated mean to a display texture (gamma 2.2, for the Qt surface test): accum / samples.
struct PresentArgs
{
    RWTexture2D<float4> img;
    uint w;
    uint h;
    float inv_spp;
};
ParameterBlock<PresentArgs> g_present;

[shader("compute")]
[numthreads(8, 8, 1)]
void present(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= g_present.w || tid.y >= g_present.h) return;
    float3 c = R.g_accum[tid.y * g_present.w + tid.x].xyz * g_present.inv_spp;
    c = pow(clamp(c, 0.0, 1.0), 1.0 / 2.2);
    g_present.img[tid.xy] = float4(c, 1.0);
}
