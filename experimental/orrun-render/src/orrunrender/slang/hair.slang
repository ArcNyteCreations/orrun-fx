// SPDX-License-Identifier: GPL-3.0-or-later
// FR8 hair BSDF in Slang: the near-field microfacet hair model of Huang, Hullin and Hanika (EGSR 2022), a line
// for line port of orrunrender/hair.py (itself ported from Cycles' bsdf_principled_hair_huang.h, Apache-2.0, with
// our measured departures: microfacet samples leave on the right side of their mesonormal, TRRT+ uses the
// sampler's own path weight, lobes weighted by the fibre's projected width, jittered strata over gamma, and only
// the part of the fibre whose scales face the light). Sample weight = throughput, pdf 1 for MIS, as Cycles.
//
// Random numbers: the same PCG chains as Warp (rand_init(seed, offset) streams), so the GPU estimate matches the
// Warp reference sample for sample.

import res;

static const float HPI = 3.14159265358979;
static const float HAIR_IOR = 1.55;
static const int E_RES = 32;

uint h_pcg(uint state)
{
    uint b = state * 747796405u + 2891336453u;
    uint c = ((b >> ((b >> 28u) + 4u)) ^ b) * 277803737u;
    return (c >> 22u) ^ c;
}

uint h_rand_init(uint seed, uint offset) { return h_pcg(seed + h_pcg(offset)); }

float h_randf(inout uint state)
{
    state = h_pcg(state);
    return float(state >> 8) * (1.0 / 16777216.0);
}

struct HairFrame
{
    float3 x;    // perpendicular to tangent and incoming direction
    float3 y;    // tangent
    float3 z;
    float3 wi;   // incoming direction (towards the viewer) in the local frame
    float h;     // offset across the fibre, -1..1
    float cov;   // half a pixel in h units (>= 1: far field)
    float4 sigma; // absorption per unit radius
    float rough;
    float tilt;  // radians, Cycles' sign (already negated)
    float eta;
};

struct HairSample
{
    float3 wo;   // world space
    float4 w;    // throughput weight (eval / pdf)
    int ok;
};

HairFrame hair_frame(float3 tangent, float3 n, float3 wi_world, float cov, float4 sigma, float rough, float tilt_deg)
{
    HairFrame f;
    float3 y = normalize(tangent);
    float3 x = cross(y, wi_world);
    if (dot(x, x) < 1.0e-12)
    {
        x = cross(y, float3(0.0, 0.0, 1.0));
        if (dot(x, x) < 1.0e-12) x = cross(y, float3(1.0, 0.0, 0.0));
    }
    x = normalize(x);
    float3 z = normalize(cross(x, y));
    float3 np_ = n - dot(n, y) * y;  // cap hits: use the normal across the fibre
    if (dot(np_, np_) > 1.0e-12) np_ = normalize(np_);
    f.x = x;
    f.y = y;
    f.z = z;
    f.wi = float3(dot(wi_world, x), dot(wi_world, y), dot(wi_world, z));
    f.h = clamp(-dot(x, np_), -0.999, 0.999);
    f.cov = cov;
    f.sigma = sigma;
    f.rough = clamp(rough, 0.001, 1.0);
    f.tilt = -tilt_deg * (HPI / 180.0);
    f.eta = HAIR_IOR;
    return f;
}

float h_sin_theta(float3 w) { return w.y; }
float h_cos_theta(float3 w) { return sqrt(max(w.x * w.x + w.z * w.z, 0.0)); }
float h_dir_phi(float3 w) { return atan2(w.x, w.z); }
float3 sphg_dir(float theta, float gamma) { return float3(sin(gamma) * cos(theta), sin(theta), cos(gamma) * cos(theta)); }

float hg_d(float a2, float cos_nh)
{
    float c2 = min(cos_nh * cos_nh, 1.0);
    float k = (1.0 - c2) + a2 * c2;
    return a2 / (HPI * k * k);
}

float hg_lambda(float a2, float cos_n)
{
    float c2 = max(cos_n * cos_n, 1.0e-12);
    return 0.5 * (sqrt(1.0 + a2 * max(1.0 / c2 - 1.0, 0.0)) - 1.0);
}

float hg_g2(float a2, float ci, float co) { return 1.0 / (1.0 + hg_lambda(a2, ci) + hg_lambda(a2, co)); }

float hg_go(float a2, float ci, float co)
{
    float li = hg_lambda(a2, ci);
    return (1.0 + li) / (1.0 + li + hg_lambda(a2, co));
}

// (unpolarised Fresnel reflectance, cosine of the refracted ray to the normal: negative, 0 on TIR)
float2 fresnel_ct(float cos_i, float eta)
{
    float s = eta * eta - (1.0 - cos_i * cos_i);
    if (s <= 0.0) return float2(1.0, 0.0);
    float ci = abs(cos_i);
    float ct = -sqrt(s) / eta;
    float rs = (ci + eta * ct) / (ci - eta * ct);
    float rp = (ct + eta * ci) / (eta * ci - ct);
    return float2(0.5 * (rs * rs + rp * rp), ct);
}

float3 refract_angle(float3 inc, float3 n, float cos_t, float inv_eta) { return (inv_eta * dot(n, inc) + cos_t) * n - inv_eta * inc; }
float3 h_reflect(float3 inc, float3 n) { return inc - 2.0 * n * dot(inc, n); }

float3 onb_pair(float3 n)
{
    float3 a = abs(n.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(a, n));
}

// GGX visible normal (Heitz 2018), local frame with z = mean normal.
float3 h_vndf(float3 wi, float alpha, float u1, float u2)
{
    float3 vh = normalize(float3(alpha * wi.x, alpha * wi.y, wi.z));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 = float3(1.0, 0.0, 0.0);
    if (lensq > 1.0e-7) t1 = float3(-vh.y, vh.x, 0.0) / sqrt(lensq);
    float3 t2 = cross(vh, t1);
    float r = sqrt(u1);
    float phi = 2.0 * HPI * u2;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float sh = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - sh) * sqrt(max(0.0, 1.0 - p1 * p1)) + sh * p2;
    float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(float3(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

float3 sample_wh(float rough, float3 wi, float3 wm, float u1, float u2)
{
    float3 s = onb_pair(wm);
    float3 t = cross(wm, s);
    float3 loc = h_vndf(float3(dot(wi, s), dot(wi, t), dot(wi, wm)), rough, u1, u2);
    return loc.x * s + loc.y * t + loc.z * wm;
}

int visible1(float3 v, float3 m, float3 h) { return (dot(v, h) > 0.0 && dot(v, m) > 0.0) ? 1 : 0; }
int visible2(float3 wi, float3 wo, float3 m, float3 h) { return visible1(wi, m, h) * visible1(wo, m, h); }

// 1 / albedo of a rough dielectric interface (bilinear in sqrt(roughness) and cosine), R.g_hair_e = (2, 32, 32).
float energy_scale(float mu, float sqrt_rough, int leaving)
{
    float fr = clamp(sqrt_rough, 0.0, 1.0) * float(E_RES - 1);
    float fm = clamp(abs(mu), 0.0, 1.0) * float(E_RES - 1);
    int r0 = min(int(fr), E_RES - 2);
    int m0 = min(int(fm), E_RES - 2);
    float ar = fr - float(r0);
    float am = fm - float(m0);
    int base = leaving * E_RES * E_RES;
    float a = R.g_hair_e[base + r0 * E_RES + m0] * (1.0 - am) + R.g_hair_e[base + r0 * E_RES + m0 + 1] * am;
    float b = R.g_hair_e[base + (r0 + 1) * E_RES + m0] * (1.0 - am) + R.g_hair_e[base + (r0 + 1) * E_RES + m0 + 1] * am;
    return a * (1.0 - ar) + b * ar;
}

float bessel_i0(float x)
{
    float x2 = x * x * 0.25;
    float val = 1.0;
    float term = 1.0;
    for (int i = 1; i < 24; i++)
    {
        term = term * x2 / float(i * i);
        val += term;
    }
    return val;
}

float log_bessel_i0(float x)
{
    if (x > 12.0) return x + 0.5 * (1.0 / (8.0 * x) - log(2.0 * HPI * x));
    return log(bessel_i0(x));
}

// Chiang et al. 2016 longitudinal scattering (as Cycles): used for the TRRT+ residual.
float longitudinal_m(float sin_i, float cos_i, float sin_o, float cos_o, float v)
{
    float inv_v = 1.0 / v;
    float cos_arg = cos_i * cos_o * inv_v;
    float sin_arg = sin_i * sin_o * inv_v;
    if (v <= 0.1) return exp(log_bessel_i0(cos_arg) - sin_arg - inv_v + 0.6931 + log(0.5 * inv_v));
    return exp(-sin_arg) * bessel_i0(cos_arg) / (sinh(inv_v) * 2.0 * v);
}

float avg4(float4 v) { return 0.25 * (v.x + v.y + v.z + v.w); }

// One Monte Carlo draw of the paths light takes through the fibre from one offset: each lobe's throughput and,
// for R, TT and TRT, its outgoing direction in the local frame.
struct HairPaths
{
    int ok;
    float rr;
    float4 tt;
    float4 trt;
    float4 trrt;
    float3 wr;
    float3 wtt;
    float3 wtrt;
};

HairPaths hair_paths(HairFrame f, float gmi, float u1, float u2, float u3, float u4, float u5, float u6)
{
    HairPaths out;
    out.ok = 0;
    out.rr = 0.0;
    out.tt = float4(0.0);
    out.trt = float4(0.0);
    out.trrt = float4(0.0);
    out.wr = float3(0.0);
    out.wtt = float3(0.0);
    out.wtrt = float3(0.0);
    float3 wi = f.wi;
    float rough = f.rough;
    float a2 = rough * rough;
    float sr = sqrt(rough);
    float3 wmi_ = sphg_dir(0.0, gmi);
    float st = sin(f.tilt);
    float ct = cos(f.tilt);
    float3 wmi = float3(wmi_.x * ct, st, wmi_.z * ct);
    float cos_mi1 = dot(wmi, wi);
    if (cos_mi1 < 0.0 || dot(wmi_, wi) < 0.0) return out;
    float3 wh1 = sample_wh(rough, wi, wmi, u1, u2);
    float3 wr = -h_reflect(wi, wh1);
    if (visible1(wi, wmi_, wh1) == 0) return out;
    out.ok = 1;
    float2 fc1 = fresnel_ct(dot(wi, wh1), f.eta);
    float r1 = fc1.x;
    float scale1 = energy_scale(cos_mi1, sr, 0);
    float cos_mo_r = dot(wmi, wr);
    if (cos_mo_r > 0.0) out.rr = r1 * scale1 * float(visible1(wr, wmi_, wh1)) * hg_go(a2, cos_mi1, cos_mo_r);
    out.wr = wr;
    float inv_eta = 1.0 / f.eta;
    float3 wt = refract_angle(wi, wh1, fc1.y, inv_eta);
    float cos_mo1 = dot(wmi, -wt);
    if (r1 >= 1.0 || cos_mo1 <= 0.0) return out;
    float phi_t = h_dir_phi(wt);
    float gmt = 2.0 * phi_t - gmi;
    float3 wmt = sphg_dir(-f.tilt, gmt);
    float3 wmt_ = sphg_dir(0.0, gmt);
    float3 wh2 = sample_wh(rough, -wt, wmt, u3, u4);
    float3 wtr = -h_reflect(wt, wh2);
    float cos_mi2 = dot(-wt, wmt);
    if (!(cos_mi2 > 0.0 && visible1(-wt, wmi_, wh1) == 1 && visible1(-wt, wmt_, wh2) == 1)) return out;
    float4 a_t = exp(f.sigma * (min(2.0 * cos(phi_t - gmi), 0.0) / max(h_cos_theta(wt), 1.0e-6)));
    float2 fc2 = fresnel_ct(dot(-wt, wh2), inv_eta);
    float r2 = fc2.x;
    float t1 = (1.0 - r1) * scale1 * hg_go(a2, cos_mi1, cos_mo1);
    float t2 = 1.0 - r2;
    float scale2 = energy_scale(cos_mi2, sr, 1);
    float3 wtt = refract_angle(-wt, wh2, fc2.y, f.eta);
    out.wtt = wtt;
    if (dot(wmt, -wtt) > 0.0 && t2 > 0.0 && visible1(-wtt, wmt_, wh2) == 1)
        out.tt = a_t * (t1 * t2 * scale2 * hg_go(a2, cos_mi2, dot(wmt, -wtt)));
    float cos_mo2 = dot(wmt, -wtr);
    if (cos_mo2 <= 0.0) return out;
    float phi_tr = h_dir_phi(wtr);
    float gmtr = gmi - 2.0 * (phi_t - phi_tr) + HPI;
    float3 wmtr = sphg_dir(-f.tilt, gmtr);
    float3 wh3 = sample_wh(rough, wtr, wmtr, u5, u6);
    float2 fc3 = fresnel_ct(dot(wtr, wh3), inv_eta);
    float r3 = fc3.x;
    float3 wtrt = refract_angle(wtr, wh3, fc3.y, f.eta);
    out.wtrt = wtrt;
    float cos_mi3 = dot(wmtr, wtr);
    if (cos_mi3 > 0.0)
    {
        float4 a_tr = exp(f.sigma * (-2.0 * abs(cos(phi_tr - gmt)) / max(h_cos_theta(wtr), 1.0e-6)));
        float4 tr = a_t * a_tr * (t1 * r2 * scale2 * energy_scale(cos_mi3, sr, 1) * hg_go(a2, cos_mi2, cos_mo2));
        float t3 = 1.0 - r3;
        float cos_mo3 = dot(wmtr, -wtrt);
        if (t3 > 0.0 && cos_mo3 > 0.0 && visible2(wtr, -wtrt, float3(wmtr.x, 0.0, wmtr.z), wh3) == 1)
            out.trt = tr * (t3 * hg_go(a2, cos_mi3, cos_mo3));
        // TRRT+: the geometric series of the remaining internal bounces
        float cos_mo3r = dot(wmtr, -h_reflect(wtr, wh3));
        if (cos_mo3r > 0.0)
        {
            float4 a_avg = sqrt(a_t * a_tr);
            float t_avg = max(0.5 * (t2 + t3), 1.0e-5);
            float4 a_res = (a_avg * t_avg) / (float4(1.0) - a_avg * (1.0 - t_avg));
            out.trrt = tr * a_res * (r3 * hg_go(a2, cos_mi3, cos_mo3r));
        }
    }
    return out;
}

// TRRT+ direction: Chiang's longitudinal M (v = 4 roughness), uniform azimuth; density M / (2 pi).
float3 sample_trrt_dir(HairFrame f, float u1, float u2, float u3)
{
    float rough = f.rough;
    float rt = max(u1, 1.0e-5);
    float fac = 1.0 + 4.0 * rough * log(rt + (1.0 - rt) * exp(-0.5 / rough));
    float sin_o = -fac * h_sin_theta(f.wi) + sqrt(max(1.0 - fac * fac, 0.0)) * cos(2.0 * HPI * u2) * h_cos_theta(f.wi);
    float cos_o = sqrt(max(1.0 - sin_o * sin_o, 0.0));
    float phi_o = 2.0 * HPI * u3;
    return float3(sin(phi_o) * cos_o, sin_o, cos(phi_o) * cos_o);
}

float eval_r(HairFrame f, float3 wi, float3 wo, float h0, float h1, uint seed)
{
    float3 wh = normalize(wi + wo);
    float a2 = f.rough * f.rough;
    float sr = sqrt(f.rough);
    uint rng = h_rand_init(seed, 1031u);
    float res = f.rough * 0.7;
    float g0 = -asin(h1);  // over the azimuth of the surface normal, gamma = -asin(h)
    float hr = -asin(h0) - g0;
    int n = clamp(int(ceil(hr / res)), 1, 1024);
    res = hr / float(n);
    float integral = 0.0;
    for (int i = 0; i < n; i++)
    {
        float gm = g0 + (float(i) + h_randf(rng)) * res;
        float3 wm = sphg_dir(f.tilt, gm);
        float cmi = dot(wm, wi);
        float cmo = dot(wm, wo);
        if (visible2(wi, wo, float3(wm.x, 0.0, wm.z), wh) == 1 && cmi > 0.0 && cmo > 0.0)
        {
            float w = h_cos_theta(wi) * cos(gm) / cmi;
            integral += w * hg_d(a2, dot(wm, wh)) * hg_g2(a2, cmi, cmo) * energy_scale(cmi, sr, 0);
        }
    }
    integral *= res;
    return 0.25 * fresnel_ct(dot(wi, wh), f.eta).x * integral;
}

float4 eval_residual(HairFrame f, float3 wi, float3 wo, float h0, float h1, uint seed)
{
    uint rng = h_rand_init(seed, 2063u);
    float4 mu_a = f.sigma;
    float eta = f.eta;
    float inv_eta = 1.0 / eta;
    float rough = f.rough;
    float a2 = rough * rough;
    float sr = sqrt(rough);
    float res = rough * 0.8;
    float g0 = -asin(h1);
    float hr = -asin(h0) - g0;
    int n = clamp(int(ceil(hr / res)), 1, 1024);
    res = hr / float(n);
    float4 s_tt = float4(0.0);
    float4 s_trt = float4(0.0);
    float4 s_trrt = float4(0.0);
    for (int i = 0; i < n; i++)
    {
        float gmi = g0 + (float(i) + h_randf(rng)) * res;
        float3 wmi = sphg_dir(f.tilt, gmi);
        float3 wmi_ = sphg_dir(0.0, gmi);
        float u1 = h_randf(rng);
        float u2 = h_randf(rng);
        float u3 = h_randf(rng);
        float u4 = h_randf(rng);
        float v1 = h_randf(rng);
        float v2 = h_randf(rng);
        float v3 = h_randf(rng);
        float v4 = h_randf(rng);
        float v5 = h_randf(rng);
        float v6 = h_randf(rng);
        HairPaths pth = hair_paths(f, gmi, v1, v2, v3, v4, v5, v6);
        s_trrt += pth.trrt * cos(gmi);
        float3 wh1 = sample_wh(rough, wi, wmi, u1, u2);
        float cos_hi1 = dot(wi, wh1);
        if (!(cos_hi1 > 0.0)) continue;
        float cos_mi1 = dot(wi, wmi);
        float2 fc = fresnel_ct(cos_hi1, eta);
        float t1 = 1.0 - fc.x;
        float scale1 = energy_scale(cos_mi1, sr, 0);
        float3 wt = refract_angle(wi, wh1, fc.y, inv_eta);
        float phi_t = h_dir_phi(wt);
        float gmt = 2.0 * phi_t - gmi;
        float3 wmt = sphg_dir(-f.tilt, gmt);
        float3 wmt_ = sphg_dir(0.0, gmt);
        float cos_mo1 = dot(-wt, wmi);
        float cos_mi2 = dot(-wt, wmt);
        float g1o = hg_go(a2, cos_mi1, cos_mo1);
        if (cos_mo1 <= 0.0 || fc.x >= 1.0) continue;
        if (visible2(wi, -wt, wmi, wh1) == 0 || visible2(wi, -wt, wmi_, wh1) == 0) continue;
        float w = 1.0;
        float proj = h_cos_theta(wi) * cos(gmi);
        float4 a_t = exp(mu_a * (min(2.0 * cos(gmi - phi_t), 0.0) / max(h_cos_theta(wt), 1.0e-6)));
        float scale2 = energy_scale(cos_mi2, sr, 1);
        // TT
        if (dot(wo, wt) >= inv_eta - 1.0e-5)
        {
            float3 wh2 = -wt + inv_eta * wo;
            float rn = 1.0 / length(wh2);
            wh2 = wh2 * rn;
            float cos_mh2 = dot(wmt, wh2);
            float cos_mo2t = dot(-wo, wmt);
            if (cos_mh2 >= 0.0 && cos_mo2t > 0.0)
            {
                float cos_hi2 = dot(-wt, wh2);
                float cos_ho2 = dot(-wo, wh2);
                float cos_mo2 = cos_mo2t;
                float t2 = (1.0 - fresnel_ct(cos_hi2, inv_eta).x) * scale2;
                float d2 = hg_d(a2, cos_mh2);
                float g2 = hg_g2(a2, cos_mi2, cos_mo2);
                float k = w * t1 * scale1 * t2 * d2 * g1o * g2 * proj / cos_mi2 * cos_hi2 * cos_ho2 * rn * rn;
                if (isfinite(k)) s_tt += a_t * k;
            }
        }
        // TRT and beyond
        float3 wh2b = sample_wh(rough, -wt, wmt, u3, u4);
        float cos_hi2b = dot(-wt, wh2b);
        if (!(cos_hi2b > 0.0)) continue;
        float r2 = fresnel_ct(cos_hi2b, inv_eta).x;
        float3 wtr = -h_reflect(wt, wh2b);
        if (dot(-wtr, wo) < inv_eta - 1.0e-5) continue;
        if (visible2(-wt, -wtr, wmt, wh2b) == 0 || visible2(-wt, -wtr, wmt_, wh2b) == 0) continue;
        float phi_tr = h_dir_phi(wtr);
        float gmtr = gmi - 2.0 * (phi_t - phi_tr) + HPI;
        float3 wmtr = sphg_dir(-f.tilt, gmtr);
        float3 wmtr_ = sphg_dir(0.0, gmtr);
        float3 wh3 = wtr + inv_eta * wo;
        float rn3 = 1.0 / length(wh3);
        wh3 = wh3 * rn3;
        float cos_mh3 = dot(wmtr, wh3);
        if (cos_mh3 < 0.0 || visible2(wtr, -wo, wmtr, wh3) == 0 || visible2(wtr, -wo, wmtr_, wh3) == 0) continue;
        float cos_hi3 = dot(wh3, wtr);
        float cos_ho3 = dot(wh3, -wo);
        float cos_mi3 = dot(wmtr, wtr);
        float t3 = (1.0 - fresnel_ct(cos_hi3, inv_eta).x) * energy_scale(cos_mi3, sr, 1);
        float d3 = hg_d(a2, cos_mh3);
        float4 a_tr = exp(mu_a * (-2.0 * abs(cos(phi_tr - gmt)) / max(h_cos_theta(wtr), 1.0e-6)));
        float cos_mo2 = dot(wmt, -wtr);
        float g2o = hg_go(a2, cos_mi2, cos_mo2);
        float g3 = hg_g2(a2, cos_mi3, dot(wmtr, -wo));
        float k = w * t1 * scale1 * r2 * scale2 * t3 * d3 * g1o * g2o * g3 * proj / cos_mi3 * cos_hi3 * cos_ho3 * rn3 * rn3;
        if (isfinite(k) && cos_mo2 > 0.0 && dot(wmtr, -wo) > 0.0) s_trt += a_t * a_tr * k;
    }
    float m = longitudinal_m(h_sin_theta(wi), h_cos_theta(wi), h_sin_theta(wo), h_cos_theta(wo), 4.0 * rough);
    float nn = 1.0 / (2.0 * HPI);
    return ((s_tt + s_trt) * (inv_eta * inv_eta) + s_trrt * (m * nn * h_cos_theta(wi))) * res;
}

// The offsets across the fibre whose tilted mesonormal faces the incoming direction.
float2 visible_h(HairFrame f)
{
    float tan_tilt = tan(f.tilt);
    float arg = -tan_tilt * h_sin_theta(f.wi) / max(h_cos_theta(f.wi), 1.0e-8);
    if (arg >= 1.0) return float2(0.0, 0.0);
    float hs = sin(acos(max(arg, 0.0)));
    return float2(max(-hs, -0.999), min(hs, 0.999));
}

// BSDF times cosine for light leaving towards wo_world (Cycles' eval convention; pdf 1 for MIS).
float4 hair_eval(HairFrame f, float3 wo_world, uint seed)
{
    float3 wi = f.wi;
    float3 wo = float3(dot(wo_world, f.x), dot(wo_world, f.y), dot(wo_world, f.z));
    float tan_tilt = tan(f.tilt);
    float cto = h_cos_theta(wo);
    if (cto > 0.0 && tan_tilt * h_sin_theta(wo) / cto < -1.0) return float4(0.0);
    float cti = h_cos_theta(wi);
    float2 hv = visible_h(f);
    float h0 = hv.x;
    float h1 = hv.y;
    if (f.cov < 1.0)  // near field: only the part of the fibre this pixel sees
    {
        float hc = clamp(f.h, h0, h1);
        h0 = max(h0, hc - f.cov);
        h1 = min(h1, hc + f.cov);
    }
    float dh = h1 - h0;
    if (dh <= 0.0) return float4(0.0);
    float r = eval_r(f, wi, wo, h0, h1, seed + 7919u);
    float4 res = eval_residual(f, wi, wo, h0, h1, seed);
    return (float4(r) + res) / (cti * dh);
}

// Pick a lobe by its energy and return its direction and weight (Huang 2022 / Cycles).
HairSample hair_sample(HairFrame f, float4 u, uint seed)
{
    HairSample out;
    out.ok = 0;
    out.wo = float3(0.0, 0.0, 1.0);
    out.w = float4(0.0);
    uint rng = h_rand_init(seed, 977u);  // off the caller's chain (see hair.py)
    float2 hv = visible_h(f);
    float hdr = clamp(f.h, hv.x, hv.y);
    if (f.cov >= 1.0) hdr = hv.x + u.y * (hv.y - hv.x);  // far field: sample where across the fibre
    float v2 = h_randf(rng);
    float v3 = h_randf(rng);
    float v4 = h_randf(rng);
    float v5 = h_randf(rng);
    float v6 = h_randf(rng);
    HairPaths pth = hair_paths(f, -asin(hdr), u.z, v2, v3, v4, v5, v6);
    if (pth.ok == 0) return out;
    float e_r = pth.rr;
    float e_tt = avg4(pth.tt);
    float e_trt = avg4(pth.trt);
    float e_trrt = avg4(pth.trrt);
    if (!(e_tt > 1.0e-20)) e_tt = 0.0;  // underflowed lobes (dark hair) can't be picked: no 0 * inf
    if (!(e_trt > 1.0e-20)) e_trt = 0.0;
    if (!(e_trrt > 1.0e-20)) e_trrt = 0.0;
    float total = e_r + e_tt + e_trt + e_trrt;
    if (!(total > 0.0)) return out;
    float s = u.x * total;
    float3 lo;
    if (s < e_r)
    {
        lo = pth.wr;
        out.w = float4(total);
    }
    else if (s < e_r + e_tt)
    {
        lo = pth.wtt;
        out.w = pth.tt * (total / e_tt);
    }
    else if (s < e_r + e_tt + e_trt)
    {
        lo = pth.wtrt;
        out.w = pth.trt * (total / e_trt);
    }
    else
    {
        float a = h_randf(rng);
        float b = h_randf(rng);
        float c = h_randf(rng);
        lo = sample_trrt_dir(f, a, b, c);
        out.w = pth.trrt * (total / e_trrt);
    }
    out.wo = normalize(lo.x * f.x + lo.y * f.y + lo.z * f.z);
    out.ok = 1;
    return out;
}
