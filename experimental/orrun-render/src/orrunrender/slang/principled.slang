// SPDX-License-Identifier: GPL-3.0-or-later
// Orrun Render's Principled BSDF v2 (experimental/orrun-render/src/orrunrender/principled.py, Cycles' closures
// and energy tables) ported line for line. Colours are four channels (RGB and their mean) as in the Warp code.

import res;
static const float PI = 3.14159265358979;
static const float INV_PI = 0.318309886183791;
static const int RES = 32;
static const float CUTOFF = 1.0e-5;
// offsets into the one flat table (principled._ORDER)
static const int OFF_E = 0;
static const int OFF_EAVG = 1024;
static const int OFF_GLASS_E = 1056;
static const int OFF_GLASS_EAVG = 33824;
static const int OFF_GLASS_INV_E = 34848;
static const int OFF_GLASS_INV_EAVG = 67616;
static const int OFF_S_IOR = 68640;
static const int OFF_S = 101408;
static const int OFF_SHEEN = 134176;




struct Closures
{
    float3 n;
    float3 wi;
    float4 w_sheen, w_coat, w_metal, w_glass, w_spec, w_diff, w_sss;
    float s_sheen, s_coat, s_metal, s_glass, s_spec, s_diff, s_sss;
    float3 sh_t;
    float3 sh_b;
    float sh_a, sh_bb;
    float coat_alpha, coat_eta, coat_es;
    float metal_alpha;
    float4 metal_f0, metal_b;
    float metal_es;
    float glass_alpha, glass_eta;
    float4 glass_f0, glass_tt;
    float glass_es;
    float spec_alpha, spec_eta;
    float4 spec_f0;
    float spec_es;
    float4 col_d;  // colour passes (Cycles' surface_shader_diffuse / _glossy / _transmission): diffuse, sheen, sss
    float4 col_g;  // coat, metal, specular, glass reflection
    float4 col_t;  // glass refraction
    int thin;      // film's thin-walled remainder: the glass lobe only reflects (what it transmits passed straight)
};

struct BsdfEval
{
    float4 f;
    float pdf;
    float4 f_d;  // the diffuse closures' part of f (diffuse, sheen), for the render passes
    float4 f_g;  // the glossy part (coat, metal, specular; glass when wo is on the reflection side)
};

struct BsdfSample
{
    float3 wo;
    float4 w;
    float pdf;
    int ok;
    int refract;
    int sss;
    float4 pd;   // share of w that is diffuse / glossy (the rest is transmission), Cycles'
    float4 pg;   // bsdf_eval_pass_diffuse_weight / _glossy_weight for the light passes
};

float avg4(float4 v) { return (v.x + v.y + v.z + v.w) * 0.25; }
float max4(float4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
float4 c4(float3 c) { return float4(c, (c.x + c.y + c.z) / 3.0); }
float sdiv(float a, float b) { return b != 0.0 ? a / b : 0.0; }
float4 safe_div4(float4 a, float4 b) { return float4(sdiv(a.x, b.x), sdiv(a.y, b.y), sdiv(a.z, b.z), sdiv(a.w, b.w)); }
float4 mix4(float4 a, float4 b, float t) { return a * (1.0 - t) + b * t; }
float sat(float x) { return clamp(x, 0.0, 1.0); }
float4 sat4(float4 v) { return clamp(v, 0.0, 1.0); }

float lut1(float x, int offset, int size)
{
    x = sat(x) * float(size - 1);
    int i = min(int(x), size - 1);
    int ni = min(i + 1, size - 1);
    float t = x - float(i);
    return (1.0 - t) * R.g_ptab[offset + i] + t * R.g_ptab[offset + ni];
}

float lut2(float x, float y, int offset, int xs, int ys)
{
    y = sat(y) * float(ys - 1);
    int i = min(int(y), ys - 1);
    int ni = min(i + 1, ys - 1);
    float t = y - float(i);
    return (1.0 - t) * lut1(x, offset + xs * i, xs) + t * lut1(x, offset + xs * ni, xs);
}

float lut3(float x, float y, float z, int offset)
{
    z = sat(z) * float(RES - 1);
    int i = min(int(z), RES - 1);
    int ni = min(i + 1, RES - 1);
    float t = z - float(i);
    return (1.0 - t) * lut2(x, y, offset + RES * RES * i, RES, RES) + t * lut2(x, y, offset + RES * RES * ni, RES, RES);
}

float ior_z(float ior) { return sqrt(abs((ior - 1.0) / (ior + 1.0))); }
float mu_y(float mu) { return sqrt(max(mu, 0.0)); }
float f0_from_ior(float ior) { float r = (ior - 1.0) / (ior + 1.0); return r * r; }
float ior_from_f0(float f0) { float s = sqrt(clamp(f0, 0.0, 0.99)); return (1.0 + s) / (1.0 - s); }

float2 fresnel_dielectric(float cos_i, float eta)
{
    float e2 = eta * eta - (1.0 - cos_i * cos_i);
    if (e2 <= 0.0) return float2(1.0, 0.0);
    float ci = abs(cos_i);
    float ct = -sqrt(e2) / eta;
    float rs = (ci + eta * ct) / (ci - eta * ct);
    float rp = (ct + eta * ci) / (eta * ci - ct);
    return float2(0.5 * (rs * rs + rp * rp), ct);
}

float fresnel_dielectric_fss(float eta)
{
    if (eta < 1.0) return 0.997118 + eta * (0.1014 - eta * (0.965241 + eta * 0.130607));
    return (eta - 1.0) / (4.08567 + 1.00071 * eta);
}

float4 f82(float cos_i, float4 f0, float4 b)
{
    float s = sat(1.0 - cos_i);
    float s5 = s * s * s * s * s;
    float4 fs = mix4(f0, float4(1.0), s5);
    return sat4(fs - b * (cos_i * s5 * s));
}

float4 f82_tint_b(float4 f0, float4 tint)
{
    float f = 6.0 / 7.0;
    float f5 = f * f * f * f * f;
    float4 fs = mix4(f0, float4(1.0), f5);
    return fs * (7.0 / (f5 * f)) * (float4(1.0) - tint);
}

float4 gen_schlick(float4 f0, float eta, float cos_i)
{
    float fr = fresnel_dielectric(cos_i, eta).x;
    float f0r = f0_from_ior(eta);
    float s = sat((fr - f0r) / (1.0 - f0r));
    return mix4(f0, float4(1.0), s);
}

float ggx_lambda(float a2, float cos_n)
{
    float t = a2 * max(1.0 / (cos_n * cos_n) - 1.0, 0.0);
    return 0.5 * (sqrt(1.0 + t) - 1.0);
}

float ggx_d(float a2, float cos_nh)
{
    float c2 = min(cos_nh * cos_nh, 1.0);
    float d = (1.0 - c2) + a2 * c2;
    return a2 / (PI * d * d);
}

float3 onb_x(float3 n)
{
    if (n.x != n.y || n.x != n.z) return normalize(float3(n.z - n.y, n.x - n.z, n.y - n.x));
    return normalize(float3(n.z - n.y, n.x + n.z, -n.y - n.x));
}

float2 concentric(float u1, float u2)
{
    float a = 2.0 * u1 - 1.0;
    float b = 2.0 * u2 - 1.0;
    float r = 0.0;
    float phi = 0.0;
    if (a == 0.0 && b == 0.0) r = 0.0;
    else if (a * a > b * b) { r = a; phi = (PI / 4.0) * (b / a); }
    else { r = b; phi = (PI / 2.0) - (PI / 4.0) * (a / b); }
    return float2(r * cos(phi), r * sin(phi));
}

float3 ggx_vndf(float3 wi, float alpha, float u1, float u2)
{
    float3 v = normalize(float3(alpha * wi.x, alpha * wi.y, wi.z));
    float lensq = v.x * v.x + v.y * v.y;
    float3 t1 = float3(1.0, 0.0, 0.0);
    if (lensq > 1.0e-7) t1 = float3(-v.y, v.x, 0.0) / sqrt(lensq);
    float3 t2 = cross(v, t1);
    float2 dk = concentric(u1, u2);
    float tx = dk.x;
    float ty = dk.y;
    float s = 0.5 * (1.0 + v.z);
    ty = (1.0 - s) * sqrt(max(1.0 - tx * tx, 0.0)) + s * ty;
    float tz = sqrt(max(1.0 - tx * tx - ty * ty, 0.0));
    float3 h = t1 * tx + t2 * ty + v * tz;
    return normalize(float3(alpha * h.x, alpha * h.y, max(0.0, h.z)));
}

float2 energy_e(int glass, float alpha, float eta, float mu)
{
    float rough = sqrt(alpha);
    float y = mu_y(mu);
    if (glass == 0) return float2(lut2(rough, y, OFF_E, RES, RES), lut1(rough, OFF_EAVG, RES));
    int ofs = OFF_GLASS_E;
    int aofs = OFF_GLASS_EAVG;
    float e = eta;
    if (e < 1.0) { e = 1.0 / e; ofs = OFF_GLASS_INV_E; aofs = OFF_GLASS_INV_EAVG; }
    float z = ior_z(e);
    return float2(lut3(rough, y, z, ofs), lut2(rough, z, aofs, RES, RES));
}

float4 preserve(int glass, float alpha, float eta, float mu)
{
    float2 ee = energy_e(glass, alpha, eta, mu);
    return float4(1.0 + (1.0 - ee.x) / ee.x, ee.x, ee.y, 0.0);
}

float4 darkening(float4 es_e, float4 fss)
{
    float es = es_e.x;
    float e_avg = es_e.z;
    float missing = es - 1.0;
    float4 fms = (fss * e_avg) / (float4(1.0) - fss * (1.0 - e_avg));
    return (float4(1.0) + fms * missing) / es;
}

Closures closures_setup(PMat m, float4 base, float4 spec_tint, float4 coat_tint, float4 sheen_tint, float sss_w,
                        float3 n, float3 wi, int backfacing)
{
    Closures c = {};
    c.n = n;
    c.wi = wi;
    float4 one = float4(1.0);
    float4 w = one;
    float cos_ni = max(dot(n, wi), 1.0e-6);
    float roughness = sat(m.roughness);
    float alpha = roughness * roughness;
    float4 clamped = clamp(base, 0.0, 1.0);
    base = max(base, 0.0);
    if (m.sheen_w > CUTOFF)
    {
        float sr = clamp(m.sheen_rough, 1.0e-3, 1.0);
        float3 b = cross(n, wi);
        if (dot(b, b) < 1.0e-8) b = cross(n, onb_x(n));
        b = normalize(b);
        c.sh_b = b;
        c.sh_t = cross(b, n);
        float ta = lut2(cos_ni, sr, OFF_SHEEN, RES, RES);
        float tb = lut2(cos_ni, sr, OFF_SHEEN + RES * RES, RES, RES);
        float alb_sh = lut2(cos_ni, sr, OFF_SHEEN + 2 * RES * RES, RES, RES);
        if (abs(ta) >= 1.0e-5 && alb_sh >= 1.0e-5)
        {
            c.sh_a = ta;
            c.sh_bb = tb;
            float4 cw = w * m.sheen_w;
            c.w_sheen = cw * sheen_tint * alb_sh;
            c.s_sheen = abs(avg4(c.w_sheen));
            c.col_d = c.col_d + c.w_sheen;
            w = clamp(w - cw * alb_sh, float4(0.0), w);
        }
    }
    if (m.coat_w > CUTOFF)
    {
        float ceta = max(m.coat_ior, 1.0);
        float4 tint = coat_tint;
        if (any(tint != float4(1.0)))
        {
            float depth = ceta / sqrt(ceta * ceta - (1.0 - cos_ni * cos_ni));
            tint = pow(tint, float4(depth));
        }
        float cr = sat(m.coat_rough);
        float ca = cr * cr;
        c.coat_alpha = ca;
        c.coat_eta = ceta;
        float4 cw = w * m.coat_w;
        float s = lut3(cr, mu_y(cos_ni), ior_z(ceta), OFF_S_IOR);
        float alb_c = f0_from_ior(ceta) * (1.0 - s) + s;
        float4 ee = preserve(0, ca, ceta, cos_ni);
        float4 dk = darkening(ee, float4(fresnel_dielectric_fss(ceta)));
        c.coat_es = ee.x;
        c.w_coat = cw * dk;
        c.s_coat = abs(avg4(cw)) * alb_c * avg4(dk);
        c.col_g = c.col_g + c.w_coat * alb_c;
        float4 layer = (one - tint * (1.0 - alb_c)) * cw;
        w = clamp(w - layer, float4(0.0), w);
    }
    float metallic = sat(m.metallic);
    if (metallic > CUTOFF)
    {
        float4 cw = w * metallic;
        c.metal_alpha = alpha;
        c.metal_f0 = clamped;
        float4 f82t = clamp(spec_tint, 0.0, 1.0);
        float4 bb = float4(0.0);
        if (any(f82t != float4(1.0))) bb = f82_tint_b(clamped, f82t);
        c.metal_b = bb;
        float s = lut3(roughness, mu_y(cos_ni), 0.5, OFF_S);
        float4 alb_m = mix4(clamped, one, s);
        float4 ee = preserve(0, alpha, 1.0, cos_ni);
        float4 fss = mix4(clamped, one, 1.0 / 21.0) - bb * (1.0 / 126.0);
        float4 dk = darkening(ee, fss);
        c.metal_es = ee.x;
        c.w_metal = cw * dk;
        c.s_metal = abs(avg4(cw)) * avg4(alb_m) * avg4(dk);
        c.col_g = c.col_g + c.w_metal * alb_m;
        w = w * (1.0 - metallic);
    }
    float trans = sat(m.transmission);
    float ior = max(m.ior, 1.0e-5);
    if (trans > CUTOFF)
    {
        float4 cw = w * trans;
        float geta = backfacing == 1 ? 1.0 / ior : ior;
        c.glass_alpha = alpha;
        c.glass_eta = geta;
        float4 f0 = sat4(spec_tint * f0_from_ior(ior));
        c.glass_f0 = f0;
        float4 tt = sqrt(clamped);
        c.glass_tt = tt;
        float s = lut3(roughness, mu_y(cos_ni), ior_z(geta), OFF_S_IOR);
        float4 mm = mix4(f0, one, s);
        float4 alb_g = mm + tt * (one - mm);
        float4 ee = preserve(1, alpha, geta, cos_ni);
        float4 dk = darkening(ee, tt);
        c.glass_es = ee.x;
        c.w_glass = cw * dk;
        c.s_glass = abs(avg4(cw)) * avg4(alb_g) * avg4(dk);
        c.col_g = c.col_g + c.w_glass * mm;
        c.col_t = c.col_t + c.w_glass * (tt * (one - mm));
        w = w * (1.0 - trans);
    }
    float level = max(m.spec_level, 0.0);
    float eta = ior;
    float f0s = f0_from_ior(eta);
    if (level != 0.5)
    {
        f0s = f0s * 2.0 * level;
        eta = ior_from_f0(f0s);
        if (ior < 1.0) eta = 1.0 / eta;
    }
    if (eta != 1.0)
    {
        c.spec_alpha = alpha;
        c.spec_eta = eta;
        float4 f0 = sat4(spec_tint * f0s);
        c.spec_f0 = f0;
        float s = lut3(roughness, mu_y(cos_ni), ior_z(eta), OFF_S_IOR);
        float4 alb_s = mix4(f0, one, s);
        float4 ee = preserve(0, alpha, eta, cos_ni);
        float f0r = f0_from_ior(eta);
        float sf = sat((fresnel_dielectric_fss(eta) - f0r) / (1.0 - f0r));
        float4 dk = darkening(ee, mix4(f0, one, sf));
        c.spec_es = ee.x;
        c.w_spec = w * dk;
        c.s_spec = abs(avg4(w)) * avg4(alb_s) * avg4(dk);
        c.col_g = c.col_g + c.w_spec * alb_s;
        float4 layer = c.w_spec * max4(alb_s);
        w = clamp(w - layer, float4(0.0), w);
    }
    float sw = sat(sss_w);
    if (sw > CUTOFF)
    {
        c.w_sss = w * sw;
        c.s_sss = abs(avg4(clamped * c.w_sss));
    }
    c.w_diff = base * w * (1.0 - sw);
    c.s_diff = abs(avg4(c.w_diff));
    c.col_d = c.col_d + c.w_diff + clamped * c.w_sss;
    return c;
}

float4 lobe_fresnel_r(int kind, Closures c, float cos_hi)
{
    if (kind == 1) return float4(fresnel_dielectric(cos_hi, c.coat_eta).x);
    if (kind == 2) return f82(cos_hi, c.metal_f0, c.metal_b);
    if (kind == 3) return gen_schlick(c.glass_f0, c.glass_eta, cos_hi);
    return gen_schlick(c.spec_f0, c.spec_eta, cos_hi);
}

struct Lobe
{
    float4 f;
    float pdf;
};

Lobe ggx_eval(int kind, Closures c, float alpha, float eta, float es, float3 wo)
{
    Lobe out_ = {};
    float3 n = c.n;
    float3 wi = c.wi;
    float cos_ni = dot(n, wi);
    float cos_no = dot(n, wo);
    bool is_t = cos_no < 0.0;
    if (cos_ni <= 0.0 || alpha * alpha <= 2.0e-10) return out_;
    if (is_t && kind != 3) return out_;
    float3 h = is_t ? -(wo * eta + wi) : wi + wo;
    float lh = length(h);
    if (lh <= 0.0) return out_;
    float inv_len = 1.0 / lh;
    h = h * inv_len;
    float cos_hi = dot(h, wi);
    if (is_t)
    {
        float3 hs = dot(h, n) < 0.0 ? -h : h;
        if (dot(hs, wi) <= 0.0 || dot(hs, wo) >= 0.0) return out_;
    }
    float4 fr = lobe_fresnel_r(kind, c, cos_hi);
    float4 refl = fr;
    float4 tran = float4(0.0);
    if (kind == 3)
    {
        tran = c.glass_tt * (float4(1.0) - fr);
        if (fresnel_dielectric(cos_hi, eta).x >= 1.0) tran = float4(0.0);
    }
    float tot = avg4(refl + tran);
    if (tot <= 0.0) return out_;
    float cos_nh = dot(n, h);
    float a2 = alpha * alpha;
    float d = ggx_d(a2, cos_nh);
    float li = ggx_lambda(a2, cos_ni);
    float lo = ggx_lambda(a2, cos_no);
    float common = d / cos_ni * 0.25;
    if (is_t) common = d / cos_ni * (eta * inv_len) * (eta * inv_len) * abs(cos_hi * dot(h, wo));
    float p_r = avg4(refl) / tot;
    float lobe = is_t ? 1.0 - p_r : p_r;
    float4 col = is_t ? tran : refl;
    out_.pdf = common * lobe / (1.0 + li);
    out_.f = col * (common / (1.0 + lo + li) * es);
    return out_;
}

struct LobeSample
{
    float3 wo;
    float4 f;
    float pdf;
    int ok;
    int refract;
    int singular;
};

LobeSample ggx_sample(int kind, Closures c, float alpha, float eta, float es, float3 u)
{
    LobeSample out_ = {};
    float3 n = c.n;
    float3 wi = c.wi;
    float cos_ni = dot(n, wi);
    if (cos_ni <= 0.0) return out_;
    bool singular = alpha * alpha <= 2.0e-10;
    float3 x = onb_x(n);
    float3 y = cross(n, x);
    float3 h = n;
    float3 lh = float3(0.0, 0.0, 1.0);
    float3 li_v = float3(dot(x, wi), dot(y, wi), cos_ni);
    if (!singular)
    {
        lh = ggx_vndf(li_v, alpha, u.x, u.y);
        h = x * lh.x + y * lh.y + n * lh.z;
    }
    float cos_hi = dot(h, wi);
    float4 fr = lobe_fresnel_r(kind, c, cos_hi);
    float4 refl = fr;
    float4 tran = float4(0.0);
    float cos_ho = 0.0;
    if (kind == 3)
    {
        float2 fd = fresnel_dielectric(cos_hi, eta);
        cos_ho = fd.y;
        tran = c.glass_tt * (float4(1.0) - fr);
        if (fd.x >= 1.0) tran = float4(0.0);
    }
    float tot = avg4(refl + tran);
    if (tot <= 0.0) return out_;
    float p_r = avg4(refl) / tot;
    bool do_t = u.z >= p_r;
    float3 wo = h * (2.0 * cos_hi) - wi;
    float inv_eta = 1.0 / eta;
    if (do_t) wo = h * (inv_eta * cos_hi + cos_ho) - wi * inv_eta;
    float cos_no = dot(n, wo);
    if ((cos_no < 0.0) != do_t) return out_;
    float4 col = refl;
    float pdf = p_r;
    if (do_t)
    {
        col = tran;
        pdf = 1.0 - p_r;
        if (abs(eta - 1.0) < 1.0e-4) singular = true;
    }
    if (singular)
    {
        pdf = pdf * 1.0e6;
        col = col * 1.0e6;
    }
    else
    {
        float a2 = alpha * alpha;
        float d = ggx_d(a2, lh.z);
        float lo = ggx_lambda(a2, cos_no);
        float li = ggx_lambda(a2, cos_ni);
        float common = d / cos_ni * 0.25;
        if (do_t)
        {
            float den = cos_ho + cos_hi * inv_eta;
            common = d / cos_ni * abs(cos_hi * cos_ho) / (den * den);
        }
        pdf = pdf * common / (1.0 + li);
        col = col * (common / (1.0 + li + lo));
    }
    out_.wo = wo;
    out_.f = col * es;
    out_.pdf = pdf;
    out_.ok = 1;
    out_.refract = do_t ? 1 : 0;
    out_.singular = singular ? 1 : 0;
    return out_;
}

float sheen_eval(Closures c, float3 wo)
{
    float lx = dot(wo, c.sh_t);
    float ly = dot(wo, c.sh_b);
    float lz = dot(wo, c.n);
    float a = c.sh_a;
    float b = c.sh_bb;
    float t = a * lx + b * lz;
    float len_sq = t * t + (a * ly) * (a * ly) + lz * lz;
    return INV_PI * max(lz, 0.0) * (a / len_sq) * (a / len_sq);
}

BsdfEval closures_eval(Closures c, float3 wo)
{
    BsdfEval out_ = {};
    float4 f = float4(0.0);
    float sp = 0.0;
    float sw = c.s_sheen + c.s_coat + c.s_metal + c.s_glass + c.s_spec + c.s_diff + c.s_sss;
    if (sw <= 0.0) return out_;
    float cos_no = dot(c.n, wo);
    if (c.s_diff > 0.0 && cos_no > 0.0)
    {
        float p = cos_no * INV_PI;
        f += c.w_diff * p;
        sp += c.s_diff * p;
        out_.f_d += c.w_diff * p;
    }
    if (c.s_sheen > 0.0 && cos_no > 0.0)
    {
        float p = sheen_eval(c, wo);
        f += c.w_sheen * p;
        sp += c.s_sheen * p;
        out_.f_d += c.w_sheen * p;
    }
    if (c.s_coat > 0.0)
    {
        Lobe lb = ggx_eval(1, c, c.coat_alpha, c.coat_eta, c.coat_es, wo);
        f += c.w_coat * lb.f;
        sp += c.s_coat * lb.pdf;
        out_.f_g += c.w_coat * lb.f;
    }
    if (c.s_metal > 0.0)
    {
        Lobe lb = ggx_eval(2, c, c.metal_alpha, 1.0, c.metal_es, wo);
        f += c.w_metal * lb.f;
        sp += c.s_metal * lb.pdf;
        out_.f_g += c.w_metal * lb.f;
    }
    if (c.s_glass > 0.0 && (c.thin == 0 || cos_no > 0.0))
    {
        Lobe lb = ggx_eval(3, c, c.glass_alpha, c.glass_eta, c.glass_es, wo);
        f += c.w_glass * lb.f;
        sp += c.s_glass * lb.pdf;
        if (cos_no > 0.0) out_.f_g += c.w_glass * lb.f;  // Cycles: glossy on the reflection side, else transmission
    }
    if (c.s_spec > 0.0)
    {
        Lobe lb = ggx_eval(4, c, c.spec_alpha, c.spec_eta, c.spec_es, wo);
        f += c.w_spec * lb.f;
        sp += c.s_spec * lb.pdf;
        out_.f_g += c.w_spec * lb.f;
    }
    out_.f = f;
    out_.pdf = sp / sw;
    return out_;
}

BsdfSample closures_sample(Closures c, float4 u)
{
    BsdfSample out_ = {};
    float sw = c.s_sheen + c.s_coat + c.s_metal + c.s_glass + c.s_spec + c.s_diff + c.s_sss;
    if (sw <= 0.0) return out_;
    float r = u.z * sw;
    int k = 6;
    float a0 = c.s_sheen;
    float a1 = a0 + c.s_coat;
    float a2 = a1 + c.s_metal;
    float a3 = a2 + c.s_glass;
    float a4 = a3 + c.s_spec;
    float a5 = a4 + c.s_diff;
    if (r < a0) k = 0;
    else if (r < a1) k = 1;
    else if (r < a2) k = 2;
    else if (r < a3) k = 3;
    else if (r < a4) k = 4;
    else if (r < a5) k = 5;
    if (k == 6)
    {
        out_.sss = 1;
        out_.ok = 1;
        out_.w = c.w_sss * (sw / c.s_sss);
        out_.pd = float4(1.0);  // light out of a subsurface walk is diffuse (Cycles' subsurface.h)
        return out_;
    }
    if (k == 5 || k == 0)
    {
        float2 dk = concentric(u.x, u.y);
        float dz = sqrt(max(1.0 - dk.x * dk.x - dk.y * dk.y, 0.0));
        float3 wo;
        if (k == 5)
        {
            float3 x = onb_x(c.n);
            float3 y = cross(c.n, x);
            wo = x * dk.x + y * dk.y + c.n * dz;
        }
        else
        {
            float3 lo = normalize(float3(dk.x - dz * c.sh_bb, dk.y, dz * c.sh_a));
            wo = c.sh_t * lo.x + c.sh_b * lo.y + c.n * lo.z;
        }
        if (dot(c.n, wo) <= 0.0) return out_;
        BsdfEval e = closures_eval(c, wo);
        if (e.pdf <= 0.0) return out_;
        out_.wo = wo;
        out_.w = e.f / e.pdf;
        out_.pdf = e.pdf;
        out_.ok = 1;
        out_.pd = safe_div4(e.f_d, e.f);
        out_.pg = safe_div4(e.f_g, e.f);
        return out_;
    }
    float alpha = c.spec_alpha;
    float eta = c.spec_eta;
    float es = c.spec_es;
    float4 wk = c.w_spec;
    float sk = c.s_spec;
    if (k == 1) { alpha = c.coat_alpha; eta = c.coat_eta; es = c.coat_es; wk = c.w_coat; sk = c.s_coat; }
    else if (k == 2) { alpha = c.metal_alpha; eta = 1.0; es = c.metal_es; wk = c.w_metal; sk = c.s_metal; }
    else if (k == 3) { alpha = c.glass_alpha; eta = c.glass_eta; es = c.glass_es; wk = c.w_glass; sk = c.s_glass; }
    LobeSample ls = ggx_sample(k, c, alpha, eta, es, float3(u.x, u.y, u.w));
    if (ls.ok == 0) return out_;
    if (k == 3 && c.thin == 1 && ls.refract == 1) return out_;  // thin-walled: that light already passed straight
    out_.wo = ls.wo;
    out_.refract = ls.refract;
    out_.ok = 1;
    if (ls.singular == 1)
    {
        float p = ls.pdf * (sk / sw);
        out_.pdf = p;
        out_.w = wk * ls.f / p;
        if (ls.refract == 0) out_.pg = float4(1.0);  // one closure: glossy, or transmission if it refracted
        return out_;
    }
    BsdfEval e = closures_eval(c, ls.wo);
    if (e.pdf <= 0.0)
    {
        out_.ok = 0;
        return out_;
    }
    out_.pdf = e.pdf;
    out_.w = e.f / e.pdf;
    out_.pd = safe_div4(e.f_d, e.f);
    out_.pg = safe_div4(e.f_g, e.f);
    return out_;
}
