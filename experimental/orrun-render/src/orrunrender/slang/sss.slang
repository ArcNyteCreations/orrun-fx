// SPDX-License-Identifier: GPL-3.0-or-later
// Random-walk subsurface scattering (render.py, R3 + FR6): Cycles' "Random Walk" (Chiang, Kutz and Burley 2016, van
// de Hulst albedo mapping, Dwivedi guided walk), four channels per walk (RGB + an unused fourth, or four hero
// wavelengths), the walk ending at the first surface the scene trace accepts (meshes, and field stores whose inside
// is their negative distance). Biophysical skin (N1): epidermis absorption, dermis extinction and albedo per
// wavelength from the skin tables.

import res;
import sampler;
import scene;
__exported import skincoef;  // film.slang uses vdh_alpha, skin_coef, SKIN_RGB_NM through sss

// Link-time (film.py, FilmRenderer.walk_guard): a lower step cap, and Russian roulette from SSS_RR_START steps on
// (each further step kept with SSS_RR_KEEP and its weight divided by it: unbiased), so no single walk runs long
// enough to trip the Windows GPU timeout. pt.slang and the rest keep 256 steps and no roulette.
extern static const int SSS_MAX_STEPS = 256;
extern static const int SSS_RR_START = 1 << 30;
extern static const float SSS_RR_KEEP = 1.0;
static const float SSS_MIN_ALPHA = 0.2;
extern static const float SSS_GUIDED_FRACTION = 0.5;  // Dwivedi-guided steps' share (Cycles: 0.5 isotropic)
// film v2: > 0 = from this step on, a walk goes on with probability its throughput over its start's (at least 0.1)
extern static const int SSS_THR_RR = 0;
static const float SSS_PI = 3.14159265358979;
static const float INV_4PI = 1.0 / (4.0 * 3.14159265358979);
static const float INV_2PI = 1.0 / (2.0 * 3.14159265358979);

struct Walk
{
    int ok;
    float3 x;     // exit point
    float3 n;     // outward normal at the exit point
    int kind;     // what was hit at the exit: 1 triangle, 3 field
    int prim;
    float4 beta;
    float3 d;     // walk direction when it crossed the boundary
    int fb;
    float3 fp;
    float3 fn;
    float3 fg;
};

float4 exp4(float4 v) { return float4(exp(v.x), exp(v.y), exp(v.z), exp(v.w)); }
float maxc4(float4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }

float3 onb_t(float3 n)
{
    float3 a = abs(n.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(a, n));
}

float3 direction_from_cosine(float3 n, float cos_t, float u)
{
    float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    float phi = 2.0 * SSS_PI * u;
    float3 t = onb_t(n);
    float3 b = cross(n, t);
    return normalize((sin_t * cos(phi)) * t + (sin_t * sin(phi)) * b + cos_t * n);
}

float3 sss_ggx_vndf(float3 wi, float alpha, float u1, float u2)
{
    float3 vh = normalize(float3(alpha * wi.x, alpha * wi.y, wi.z));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 = float3(1.0, 0.0, 0.0);
    if (lensq > 0.0) t1 = float3(-vh.y, vh.x, 0.0) / sqrt(lensq);
    float3 t2 = cross(vh, t1);
    float r = sqrt(u1);
    float phi = 2.0 * SSS_PI * u2;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float sh = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - sh) * sqrt(max(0.0, 1.0 - p1 * p1)) + sh * p2;
    float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(float3(alpha * nh.x, alpha * nh.y, max(1.0e-7, nh.z)));
}

// Direction into the material through a rough dielectric boundary (Cycles' refractive entry bounce); zero when the
// sample does not go in. n faces the viewer, wi points to the viewer.
float3 sss_entry(float3 n, float3 wi, float ior, float rough, float u1, float u2)
{
    float cos_ni = dot(n, wi);
    if (cos_ni <= 0.0) return float3(0.0);
    float3 tx = onb_t(n);
    float3 ty = cross(n, tx);
    float a = clamp(rough, 0.0, 1.0);
    float3 li = float3(dot(tx, wi), dot(ty, wi), cos_ni);
    float3 lh = sss_ggx_vndf(li, max(a, 1.0e-4), u1, u2);
    float3 hh = lh.x * tx + lh.y * ty + lh.z * n;
    float neta = 1.0 / clamp(ior, 1.01, 3.8);
    float cos_hi = dot(hh, wi);
    float arg = 1.0 - neta * neta * (1.0 - cos_hi * cos_hi);
    if (arg < 0.0) return float3(0.0);
    float nk = neta * cos_hi - max(sqrt(arg), 1.0e-7);
    float3 wo = -(neta * wi) + nk * hh;
    if (dot(n, wo) >= 0.0) return float3(0.0);
    return normalize(wo);
}

float4 walk_pdf(float4 sigma_t, float t, int hit)
{
    float4 tr = exp4(-sigma_t * t);
    return hit == 1 ? tr : sigma_t * tr;
}

// The walk's state between rays. The film kernel runs the walk one ray at a time from its single trace call site
// (sss_prepare: next ray in rp/rd up to tmax; sss_advance: after its hit), so no brick walk is inlined twice.
struct WalkState
{
    uint rng;
    int step;
    int done;        // 0 walking, 1 left the surface (res), 2 lost
    int have_opp;
    float4 thr;
    float4 alpha;
    float4 sigma_t;
    float4 sigma_s;
    float4 ch_pdf;
    float3 p0;
    float3 n0;
    float3 rp;
    float3 rd;
    float dl;
    float phase_log;
    float sig_min;
    float thr0;      // SSS_THR_RR: the walk's starting throughput (largest channel)
    float opp_dist;
    float t;         // this step: sampled distance, ray length, guiding terms
    float tmax;
    float back_frac;
    float fwd_fac;
    float back_fac;
    float fwd_str;
    float back_str;
    Walk res;
};

// Random walk from p0 (on the surface, outward normal n0) into direction d0 until it crosses a surface again
WalkState sss_begin(float3 p0, float3 n0, float3 d0, float4 sigma_t, float4 ss_albedo, float4 beta_in, int seed)
{
    WalkState w;
    w.res.ok = 0;
    w.res.x = p0;
    w.res.n = n0;
    w.res.kind = 0;
    w.res.prim = -1;
    w.res.beta = float4(0.0);
    w.res.d = d0;
    w.res.fb = -1;
    w.res.fp = float3(0.0);
    w.res.fn = float3(0.0, 0.0, 1.0);
    w.res.fg = float3(0.0, 0.0, 1.0);
    w.rng = rand_init(uint(seed), 3079u);
    w.step = 0;
    w.done = 0;
    w.have_opp = 0;
    w.opp_dist = 0.0;
    w.p0 = p0;
    w.n0 = n0;
    w.rp = p0;
    w.rd = d0;
    w.ch_pdf = float4(0.0);
    w.t = 0.0;
    w.tmax = 0.0;
    w.back_frac = 0.0;
    w.fwd_fac = 0.0;
    w.back_fac = 0.0;
    w.fwd_str = 1.0;
    w.back_str = 1.0;
    w.sigma_t = sigma_t;
    w.thr = beta_in;
    w.thr0 = max(maxc4(beta_in), 1.0e-20);
    w.alpha = ss_albedo;
    for (int i = 0; i < 4; i++)
    {
        if (w.alpha[i] < SSS_MIN_ALPHA)
        {
            w.thr[i] = w.thr[i] * w.alpha[i] / SSS_MIN_ALPHA;
            w.alpha[i] = SSS_MIN_ALPHA;
        }
    }
    w.sigma_s = sigma_t * w.alpha;
    float a_max = maxc4(w.alpha);
    w.dl = 1.0 / sqrt(1.0 - pow(a_max, 2.44294 - 0.0215813 * a_max + 0.578637 / a_max));
    w.phase_log = 0.0;
    w.sig_min = min(min(sigma_t.x, sigma_t.y), min(sigma_t.z, sigma_t.w));
    if (w.dl <= 1.0 + 1.0e-6)
        w.done = 2;
    else
        w.phase_log = log((w.dl + 1.0) / (w.dl - 1.0));
    return w;
}

// The next step's ray: rp along rd, up to tmax (a field crossing counts however close: leaving = 1)
void sss_prepare(inout WalkState w)
{
    if (w.done != 0) return;
    if (w.step >= SSS_MAX_STEPS)
    {
        w.done = 2;
        return;
    }
    if (w.step >= SSS_RR_START)
    {
        if (randf(w.rng) >= SSS_RR_KEEP)
        {
            w.done = 2;
            return;
        }
        w.thr = w.thr * (1.0 / SSS_RR_KEEP);
    }
    if (SSS_THR_RR > 0 && w.step >= SSS_THR_RR)
    {
        float keep = clamp(maxc4(w.thr) / w.thr0, 0.1, 1.0);
        if (keep < 1.0)
        {
            if (randf(w.rng) >= keep)
            {
                w.done = 2;
                return;
            }
            w.thr = w.thr * (1.0 / keep);
        }
    }
    float4 wch = abs(w.thr * w.alpha);
    float wsum = wch.x + wch.y + wch.z + wch.w;
    if (wsum <= 0.0)
    {
        w.done = 2;
        return;
    }
    w.ch_pdf = wch / wsum;
    float uc = randf(w.rng);
    int ch = 3;
    float acc = 0.0;
    for (int k = 0; k < 3; k++)
    {
        acc += w.ch_pdf[k];
        if (uc < acc && ch == 3) ch = k;
    }
    float sample_sigma = w.sigma_t[ch];
    w.back_frac = 0.0;
    w.fwd_fac = 0.0;
    w.back_fac = 0.0;
    w.fwd_str = 1.0;
    w.back_str = 1.0;
    if (w.step > 0)
    {
        int guided = 0;
        float dl = w.dl;
        if (randf(w.rng) < SSS_GUIDED_FRACTION) guided = 1;
        int guide_back = 0;
        if (w.have_opp == 1)
        {
            float xx = clamp(dot(w.rp - w.p0, -w.n0), 0.0, w.opp_dist);
            w.back_frac = 1.0 / (1.0 + exp((w.opp_dist - 2.0 * xx) / dl));
            if (randf(w.rng) < w.back_frac) guide_back = 1;
        }
        float u1 = randf(w.rng);
        float u2 = randf(w.rng);
        float cos_t = 0.0;
        if (guided == 1)
        {
            cos_t = dl - (dl + 1.0) * exp(-u1 * w.phase_log);
            if (guide_back == 1) cos_t = -cos_t;
            w.rd = direction_from_cosine(w.n0, cos_t, u2);
        }
        else
        {
            float z = 1.0 - 2.0 * u1;
            float r = sqrt(max(0.0, 1.0 - z * z));
            float phi = 2.0 * SSS_PI * u2;
            w.rd = float3(r * cos(phi), r * sin(phi), z);
            cos_t = dot(w.rd, w.n0);
        }
        w.fwd_fac = INV_2PI / ((dl - cos_t) * w.phase_log) / INV_4PI;
        w.back_fac = INV_2PI / ((dl + cos_t) * w.phase_log) / INV_4PI;
        w.fwd_str = 1.0 - cos_t / dl;
        w.back_str = 1.0 + cos_t / dl;
        if (guided == 1) sample_sigma = sample_sigma * (guide_back == 1 ? w.back_str : w.fwd_str);
    }
    w.t = -log(max(1.0 - randf(w.rng), 1.0e-12)) / sample_sigma;
    w.tmax = w.t;
    if (w.step == 0) w.tmax = max(w.t, 10.0 / w.sig_min);
    w.rng = rand_pcg(w.rng);  // render.py's trace takes wp.randi(rng) (splat coverage): keep the streams aligned
}

// After the step's ray: scatter on (done = 0) or leave through the surface hit (done = 1)
void sss_advance(inout WalkState w, Hit h)
{
    float t = w.t;
    int hit = h.kind != 0 ? 1 : 0;
    if (w.step == 0 && hit == 1)
    {
        w.have_opp = 1;
        w.opp_dist = dot(w.rp + h.t * w.rd - w.p0, -w.n0);
        if (h.t >= t) hit = 0;
    }
    if (hit == 1) t = h.t;
    w.rp = w.rp + t * w.rd;
    float4 tr = exp4(-w.sigma_t * t);
    float4 pdf = walk_pdf(w.sigma_t, t, hit);
    if (w.step > 0)
    {
        float4 gpdf = walk_pdf(w.sigma_t * w.fwd_str, t, hit);
        if (w.have_opp == 1)
        {
            float4 bpdf = walk_pdf(w.sigma_t * w.back_str, t, hit);
            gpdf = gpdf * (w.fwd_fac * (1.0 - w.back_frac)) + bpdf * (w.back_fac * w.back_frac);
        }
        else
            gpdf = gpdf * w.fwd_fac;
        pdf = pdf * (1.0 - SSS_GUIDED_FRACTION) + gpdf * SSS_GUIDED_FRACTION;
    }
    float4 num = hit == 0 ? w.sigma_s * tr : tr;
    w.thr = w.thr * num * (1.0 / dot(w.ch_pdf, pdf));
    w.step += 1;
    if (hit == 1)
    {
        float3 nn = h.normal;
        if (dot(nn, w.rd) < 0.0) nn = -nn;
        w.res.ok = 1;
        w.res.x = w.rp;
        w.res.n = nn;
        w.res.kind = h.kind;
        w.res.prim = h.prim;
        w.res.beta = w.thr;
        w.res.d = w.rd;
        w.res.fb = h.fb;
        w.res.fp = h.fp;
        w.res.fn = h.fn;
        w.res.fg = h.fg;
        w.done = 1;
        return;
    }
    if (maxc4(w.thr) < 1.0e-6) w.done = 2;
}

// The whole walk (for callers with no other trace site)
Walk sss_walk(float3 p0, float3 n0, float3 d0, float4 sigma_t, float4 ss_albedo, float4 beta_in, int seed)
{
    WalkState w = sss_begin(p0, n0, d0, sigma_t, ss_albedo, beta_in, seed);
    for (int i = 0; i < SSS_MAX_STEPS + 1; i++)
    {
        sss_prepare(w);
        if (w.done != 0) break;
        sss_advance(w, scene_trace(w.rp, w.rd, w.tmax, 1));
        if (w.done != 0) break;
    }
    return w.res;
}


// Layered skin (skin.py "layered"): the epidermis's reduced scattering per scene unit at a wavelength (0: the
// "absorbing" model, where the epidermis only attenuates)
float skin_epi_musp(float lam)
{
    float x = clamp(lam - 360.0, 0.0, 469.999);
    int i = int(x);
    float f = x - float(i);
    return R.g_skin_ta[i].w * (1.0 - f) + R.g_skin_ta[i + 1].w * f;
}

// Fractional table index of an optical thickness on a grid of 0, then g1 times geometric steps of log ratio lr
float epi_index(float tau, float g1, float lr, float n)
{
    float i = tau < g1 ? tau / g1 : 1.0 + log(tau / g1) / lr;
    return clamp(i, 0.0, n - 1.0001);
}

// The epidermis slab's (rc, tc, rd, td) at absorption optical thickness tau_a and reduced scattering tau_s
// (bilinear in skin.epidermis_buffer: row 0 = (tau_a g1, log step, n_a, n_s), row 1 = (tau_s g1, log step, -, -))
float4 epi_slab(float tau_a, float tau_s)
{
    float4 h0 = R.g_skin_epi[0];
    float4 h1 = R.g_skin_epi[1];
    int ns = int(h0.w);
    float ia = epi_index(tau_a, h0.x, h0.y, h0.z);
    float js = epi_index(tau_s, h1.x, h1.y, h0.w);
    int i0 = int(ia);
    int j0 = int(js);
    float fa = ia - float(i0);
    float fs = js - float(j0);
    int r = 2 + i0 * ns + j0;
    float4 v00 = R.g_skin_epi[r];
    float4 v01 = R.g_skin_epi[r + 1];
    float4 v10 = R.g_skin_epi[r + ns];
    float4 v11 = R.g_skin_epi[r + ns + 1];
    return (v00 * (1.0 - fa) + v10 * fa) * (1.0 - fs) + (v01 * (1.0 - fa) + v11 * fa) * fs;
}
