// SPDX-License-Identifier: GPL-3.0-or-later
// Orrastra Render's Principled BSDF v2 (experimental/orrun-render/src/orrunrender/principled.py, Cycles' closures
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
    int only_t;    // a refraction node (matgraph.slang): the glass lobe reflects nothing
    int thin;      // film's thin-walled remainder: the glass lobe only reflects (what it transmits passed straight)
    // OpenPBR additions
    float3 t, b;   // tangent frame of the anisotropic lobes (onb_x when isotropic, as before)
    float coat_ay, metal_ay, glass_ay, spec_ay;  // alpha along b (the *_alpha above is along t)
    float diff_rough;  // EON roughness (0 = Lambert)
    float4 diff_c;     // EON: the base colour (w_diff = diff_c * diff_w)
    float4 diff_w;
    float tf_w, tf_d, tf_ior;  // thin film: weight, thickness in nm, IOR
    int spectral;      // 1: lanes are the hero wavelengths ``lam`` (nm)
    float4 lam;
    int disp;          // 1: the glass lobe's eta is lane 0's (dispersion); a refraction keeps lane 0 only
    float disp_k;      // what lane 0 of a dispersive refraction carries: 4 (the other lanes' share), 1 once alone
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
    int terminate;  // dispersion: keep the hero wavelength (lane 0) only from here on (x4, others 0)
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

// anisotropic GGX in the tangent frame (t, b, n): a = (alpha_t, alpha_b), v in that frame
float ggx_d_aniso(float2 a, float3 h)
{
    float x = h.x / a.x;
    float y = h.y / a.y;
    float d = x * x + y * y + h.z * h.z;
    return 1.0 / (PI * a.x * a.y * d * d);
}

float ggx_lambda_aniso(float2 a, float3 v)
{
    float z2 = v.z * v.z;
    if (z2 <= 0.0) return 0.0;
    float t = (a.x * a.x * v.x * v.x + a.y * a.y * v.y * v.y) / z2;
    return 0.5 * (sqrt(1.0 + t) - 1.0);
}

// OpenPBR: roughness r and anisotropy an to (alpha_t, alpha_b); an = 0 gives (r^2, r^2)
float2 alpha_aniso(float r, float an)
{
    float a = r * r;
    if (an <= 0.0) return float2(a, a);
    float k = 1.0 - sat(an);
    float at = a * sqrt(2.0 / (1.0 + k * k));
    return float2(max(at, 1.0e-7), max(k * at, 1.0e-7));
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

float3 ggx_vndf(float3 wi, float2 alpha, float u1, float u2)
{
    float3 v = normalize(float3(alpha.x * wi.x, alpha.y * wi.y, wi.z));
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
    return normalize(float3(alpha.x * h.x, alpha.y * h.y, max(0.0, h.z)));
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

// ---- thin film (Belcour and Barla 2017: Airy sums; MaterialX mx_fresnel_airy is the RGB reference) ------------
// Belcour's Gaussian fits of the XYZ sensitivity to an optical path difference (metres), normalised
float3 tf_sensitivity(float opd, float3 shift)
{
    float phase = 2.0 * PI * opd;
    float3 val = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    float3 pos = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    float3 var = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);
    float3 xyz = val * sqrt(2.0 * PI * var) * cos(pos * phase + shift) * exp(-var * phase * phase);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
    return xyz / 1.0685e-7;
}

// XYZ (equal-energy white) to linear Rec.709 with a Bradford adaptation to D65, rows normalised so white stays white
float3 tf_xyz_to_rgb(float3 c)
{
    return float3(dot(float3(3.1466575, -1.6664636, -0.4801939), c), dot(float3(-0.9955216, 1.9557568, 0.0397649), c),
                  dot(float3(0.0635948, -0.2145632, 1.1509684), c));
}

static const int TF_ORDERS = 4;   // Belcour's sum (RGB); the spectral kernel takes the closed Airy form

// the base interface under the film, film side: complex amplitude reflection per lane, s and p
struct TfBase
{
    float4 s_re, s_im, p_re, p_im;
};

// Reflectance of a film (IOR tf_ior, thickness tf_d nm) in air over a base. Amplitudes follow one sign convention
// (r_s = (n1 c1 - n2 c2) / (n1 c1 + n2 c2), r_p = (n2 c1 - n1 c2) / (n2 c1 + n1 c2)); only the round trip's phase
// arg(r21 r23) = arg(-r12) + arg(r23) matters. Spectral lanes: exact r = (r12 + r23 e^iD) / (1 + r12 r23 e^iD).
// RGB: Belcour and Barla's sum with their Gaussian fit of the XYZ observer (MaterialX mx_fresnel_airy's scheme).
float4 tf_airy(Closures c, float cos_i, TfBase bse)
{
    float eta2 = max(c.tf_ior, 1.0);
    float ct = sqrt(max(1.0 - (1.0 - cos_i * cos_i) / (eta2 * eta2), 0.0));
    float rs12 = (cos_i - eta2 * ct) / (cos_i + eta2 * ct);
    float rp12 = (eta2 * cos_i - ct) / (eta2 * cos_i + ct);
    float opd = 2.0 * eta2 * ct * c.tf_d * 1.0e-9;  // metres
    float4 outv = float4(0.0);
    [ForceUnroll]
    for (int pol = 0; pol < 2; pol++)
    {
        float r12 = pol == 0 ? rs12 : rp12;
        float4 re = pol == 0 ? bse.s_re : bse.p_re;
        float4 im = pol == 0 ? bse.s_im : bse.p_im;
        if (c.spectral == 1)
        {
            float4 dl = 2.0 * PI * opd / (c.lam * 1.0e-9);
            float4 er = cos(dl);
            float4 ei = sin(dl);
            float4 zr = re * er - im * ei;  // r23 e^iD
            float4 zi = re * ei + im * er;
            float4 nr = r12 + zr;
            float4 ni = zi;
            float4 dr = 1.0 + r12 * zr;
            float4 di = r12 * zi;
            outv += (nr * nr + ni * ni) / max(dr * dr + di * di, float4(1.0e-12));
        }
        else
        {
            float R12 = r12 * r12;
            float T = 1.0 - R12;
            float3 R23 = re.xyz * re.xyz + im.xyz * im.xyz;
            float3 ph = (r12 > 0.0 ? PI : 0.0) + atan2(im.xyz, re.xyz);
            float3 r123 = sqrt(max(R12 * R23, float3(0.0)));
            float3 rs = (T * T * R23) / max(float3(1.0) - R12 * R23, float3(1.0e-6));
            float3 I = R12 + rs;
            float3 cm = rs - T;
            [ForceUnroll]
            for (int k = 1; k <= TF_ORDERS; k++)
            {
                cm *= r123;
                I += cm * 2.0 * tf_sensitivity(float(k) * opd, float(k) * ph);
            }
            outv += float4(I, 0.0);
        }
    }
    outv *= 0.5;
    if (c.spectral == 1) return sat4(outv);
    return c4(clamp(tf_xyz_to_rgb(outv.xyz), 0.0, 1.0));
}

// thin film over a dielectric of relative IOR eta3 (specular, glass reflection); total internal reflection at the
// film-base interface (eta3 < film IOR, grazing) keeps its phase
float4 tf_dielectric(Closures c, float cos_i, float eta3)
{
    float eta2 = max(c.tf_ior, 1.0);
    float c2 = sqrt(max(1.0 - (1.0 - cos_i * cos_i) / (eta2 * eta2), 0.0));
    float n = eta3 / eta2;
    float k2 = (1.0 - c2 * c2) / (n * n);
    TfBase b = {};
    if (k2 <= 1.0)
    {
        float c3 = sqrt(1.0 - k2);
        b.s_re = float4((c2 - n * c3) / (c2 + n * c3));
        b.p_re = float4((n * c2 - c3) / (n * c2 + c3));
    }
    else
    {
        float k = sqrt(k2 - 1.0);  // c3 = i k
        float2 sn = float2(c2, -n * k);
        float2 sd = float2(c2, n * k);
        float2 pn = float2(n * c2, -k);
        float2 pd = float2(n * c2, k);
        float sd2 = dot(sd, sd);
        float pd2 = dot(pd, pd);
        b.s_re = float4((sn.x * sd.x + sn.y * sd.y) / sd2);
        b.s_im = float4((sn.y * sd.x - sn.x * sd.y) / sd2);
        b.p_re = float4((pn.x * pd.x + pn.y * pd.y) / pd2);
        b.p_im = float4((pn.y * pd.x - pn.x * pd.y) / pd2);
    }
    return tf_airy(c, cos_i, b);
}

// thin film over the F82 metal: amplitude sqrt(F) at the film-side angle, the sign a dielectric of the IOR that F0
// implies would give (MaterialX's Schlick-base scheme)
float4 tf_metal(Closures c, float cos_i)
{
    float eta2 = max(c.tf_ior, 1.0);
    float c2 = sqrt(max(1.0 - (1.0 - cos_i * cos_i) / (eta2 * eta2), 0.0));
    float4 a = sqrt(max(f82(c2, c.metal_f0, c.metal_b), float4(0.0)));
    TfBase b = {};
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        bool denser = ior_from_f0(c.metal_f0[k]) > eta2;
        b.s_re[k] = denser ? -a[k] : a[k];
        b.p_re[k] = denser ? a[k] : -a[k];
    }
    return tf_airy(c, cos_i, b);
}

// ---- EON: energy-preserving Oren-Nayar (OpenPBR base_diffuse_roughness; Portsmouth et al. 2025, Fujii) ----------
static const float FUJII_1 = 0.5 - 2.0 / (3.0 * PI);
static const float FUJII_2 = 2.0 / 3.0 - 28.0 / (15.0 * PI);

float eon_dir_albedo(float mu, float r)
{
    float A = 1.0 / (1.0 + FUJII_1 * r);
    float B = r * A;
    float si = sqrt(max(0.0, 1.0 - mu * mu));
    float G = si * (acos(clamp(mu, -1.0, 1.0)) - si * mu) + 2.0 * ((si / max(mu, 1.0e-6)) * (1.0 - si * si * si) - si) / 3.0;
    return A + B * G * INV_PI;
}

// f * pi / colour-weight: the EON lobe for colour col (multiply by cos / pi)
float4 eon_lobe(float4 col, float r, float mu_i, float mu_o, float cos_io)
{
    float s = cos_io - mu_i * mu_o;
    float stinv = s > 0.0 ? s / max(mu_i, mu_o) : s;
    float A = 1.0 / (1.0 + FUJII_1 * r);
    float4 ss = col * (A * (1.0 + r * stinv));
    float ei = eon_dir_albedo(mu_i, r);
    float eo = eon_dir_albedo(mu_o, r);
    float eavg = A * (1.0 + FUJII_2 * r);
    float4 cms = col * col * eavg / (float4(1.0) - col * max(0.0, 1.0 - eavg));
    float4 ms = cms * (max(1.0e-6, 1.0 - ei) * max(1.0e-6, 1.0 - eo) / max(1.0e-6, 1.0 - eavg));
    return max(ss + ms, float4(0.0));
}

// Film v2: the Principled lobes a program keeps (bits: 1 metal, 2 transmission, 4 coat, 8 sheen, 16 thin film,
// 32 anisotropy, 64 diffuse roughness, 128 dispersion). A film program over a scene that uses fewer links a smaller
// value (film.py prin_lobes): what a material can't have is a constant 0, so the lobe's code drops out.
extern static const int PRIN_LOBES = -1;

PMat pmat_lobes(PMat m)
{
    if ((PRIN_LOBES & 1) == 0) m.metallic = 0.0;
    if ((PRIN_LOBES & 2) == 0) m.transmission = 0.0;
    if ((PRIN_LOBES & 4) == 0) m.coat_w = 0.0;
    if ((PRIN_LOBES & 8) == 0) m.sheen_w = 0.0;
    if ((PRIN_LOBES & 16) == 0) m.tf_w = 0.0;
    if ((PRIN_LOBES & 32) == 0) { m.aniso = 0.0; m.coat_aniso = 0.0; }
    if ((PRIN_LOBES & 64) == 0) m.diff_rough = 0.0;
    if ((PRIN_LOBES & 128) == 0) m.disp_vd = 0.0;
    return m;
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
    float4 clamped = clamp(base, 0.0, 1.0);
    base = max(base, 0.0);
    // tangent frame: onb_x as the isotropic lobes always had; the projected axis when a lobe is anisotropic
    c.t = onb_x(n);
    if (m.aniso > 0.0 || m.coat_aniso > 0.0)
    {
        float3 ax = float3(m.ax_x, m.ax_y, m.ax_z);
        float3 tp = ax - n * dot(n, ax);
        if (dot(tp, tp) > 1.0e-10) c.t = normalize(tp);
    }
    c.b = cross(n, c.t);
    // OpenPBR: a rough coat roughens the base lobes (Gaussian slopes convolved, the coat crossed twice)
    if (m.opbr > 0.5 && m.coat_w > CUTOFF)
    {
        float cr4 = pow(sat(m.coat_rough), 4.0);
        float r4 = pow(roughness, 4.0);
        roughness = lerp(roughness, pow(min(1.0, r4 + 2.0 * cr4), 0.25), sat(m.coat_w));
    }
    float alpha = roughness * roughness;
    float2 aa = alpha_aniso(roughness, m.aniso);
    c.tf_w = sat(m.tf_w);
    c.tf_d = max(m.tf_thick, 0.0) * 1000.0;
    c.tf_ior = m.tf_ior;
    c.diff_rough = sat(m.diff_rough);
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
        float2 caa = alpha_aniso(cr, m.coat_aniso);
        c.coat_alpha = caa.x;
        c.coat_ay = caa.y;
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
        // OpenPBR coat darkening: light the base sends up partly returns from the coat's underside (interfaced
        // Lambertian), Delta = (1 - K) / (1 - E_b K), applied as lerp(1, Delta, C delta)
        if (m.opbr > 0.5 && m.coat_dark > 0.0)
        {
            float fs = f0_from_ior(max(m.ior, 1.0e-5));
            float xi = 2.0 * max(m.spec_level, 0.0);
            float rd = lerp(1.0, roughness, sat(xi * fs));
            float rb = lerp(rd, roughness, sat(m.metallic));
            float ks = fresnel_dielectric(cos_ni, ceta).x;
            float kr = 1.0 - (1.0 - fresnel_dielectric_fss(ceta)) / (ceta * ceta);
            float K = lerp(ks, kr, rb);
            float4 eb = clamped;
            float4 delta = (one - K) / max(one - eb * K, float4(1.0e-6));
            w = w * mix4(one, delta, sat(m.coat_w) * sat(m.coat_dark));
        }
    }
    // energy tables are isotropic: an anisotropic lobe reads them at OpenPBR's rms alpha (alpha_t^2 + alpha_b^2 =
    // 2 alpha^2, i.e. alpha itself). Measured in the white furnace: metal within 0.5%, glass at anisotropy 0.6
    // ~0.5% bright (the geometric mean was 1.6-4.6% dark).
    float alpha_e = alpha;
    float rough_e = roughness;
    float metallic = sat(m.metallic);
    if (metallic > CUTOFF)
    {
        float4 cw = w * metallic;
        if (m.opbr > 0.5) cw = cw * (2.0 * max(m.spec_level, 0.0));  // OpenPBR: specular_weight scales the metal too
        c.metal_alpha = aa.x;
        c.metal_ay = aa.y;
        c.metal_f0 = clamped;
        float4 f82t = clamp(spec_tint, 0.0, 1.0);
        float4 bb = float4(0.0);
        if (any(f82t != float4(1.0))) bb = f82_tint_b(clamped, f82t);
        c.metal_b = bb;
        float s = lut3(rough_e, mu_y(cos_ni), 0.5, OFF_S);
        float4 alb_m = mix4(clamped, one, s);
        float4 ee = preserve(0, alpha_e, 1.0, cos_ni);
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
        c.glass_alpha = aa.x;
        c.glass_ay = aa.y;
        c.glass_eta = geta;
        float4 f0 = sat4(spec_tint * f0_from_ior(ior));
        c.glass_f0 = f0;
        float4 tt = sqrt(clamped);
        c.glass_tt = tt;
        float s = lut3(rough_e, mu_y(cos_ni), ior_z(geta), OFF_S_IOR);
        float4 mm = mix4(f0, one, s);
        float4 alb_g = mm + tt * (one - mm);
        float4 ee = preserve(1, alpha_e, geta, cos_ni);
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
        c.spec_alpha = aa.x;
        c.spec_ay = aa.y;
        c.spec_eta = eta;
        float4 f0 = sat4(spec_tint * f0s);
        c.spec_f0 = f0;
        float s = lut3(rough_e, mu_y(cos_ni), ior_z(eta), OFF_S_IOR);
        float4 alb_s = mix4(f0, one, s);
        float4 ee = preserve(0, alpha_e, eta, cos_ni);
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
    c.diff_c = clamped;
    c.diff_w = w * (1.0 - sw);
    c.s_diff = abs(avg4(c.w_diff));
    c.col_d = c.col_d + c.w_diff + clamped * c.w_sss;
    return c;
}

// spectral kernel: lanes are hero wavelengths. Thin film takes the exact Airy sum per wavelength, and a dispersive
// glass lobe refracts with lane 0's IOR (Cauchy fit to the Abbe number, OpenPBR's form; wavelengths in um).
// hero_only: the path already kept only lane 0 (an earlier dispersive refraction)
void closures_spectral(inout Closures c, PMat m, float4 lam, int backfacing, int hero_only)
{
    c.spectral = 1;
    c.lam = lam;
    if (m.disp_vd > 0.0 && c.s_glass > 0.0)
    {
        float nd = max(m.ior, 1.0e-5);
        float lf = 0.4861;
        float lc = 0.6563;
        float ld = 0.5876;
        float B = (nd - 1.0) / (m.disp_vd * (1.0 / (lf * lf) - 1.0 / (lc * lc)));
        float A = nd - B / (ld * ld);
        float l0 = lam.x * 1.0e-3;
        float eta = max(A + B / (l0 * l0), 1.0e-5);
        c.glass_eta = backfacing == 1 ? 1.0 / eta : eta;
        c.disp = 1;
        c.disp_k = hero_only == 1 ? 1.0 : 4.0;
    }
}

float4 lobe_fresnel_r(int kind, Closures c, float cos_hi)
{
    if (kind == 1) return float4(fresnel_dielectric(cos_hi, c.coat_eta).x);
    float4 f;
    if (kind == 2) f = f82(cos_hi, c.metal_f0, c.metal_b);
    else if (kind == 3) f = gen_schlick(c.glass_f0, c.glass_eta, cos_hi);
    else f = gen_schlick(c.spec_f0, c.spec_eta, cos_hi);
    if (c.tf_w > CUTOFF && cos_hi > 0.0)
    {
        float4 ff;
        if (kind == 2) ff = tf_metal(c, cos_hi);
        else ff = tf_dielectric(c, cos_hi, kind == 3 ? c.glass_eta : c.spec_eta);
        f = mix4(f, ff, c.tf_w);
    }
    return f;
}

struct Lobe
{
    float4 f;
    float pdf;
};

Lobe ggx_eval(int kind, Closures c, float2 alpha2, float eta, float es, float3 wo)
{
    float alpha = sqrt(alpha2.x * alpha2.y);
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
        if (c.only_t == 1) { refl = float4(0.0); fr = float4(0.0); }
        tran = c.glass_tt * (float4(1.0) - fr);
        if (fresnel_dielectric(cos_hi, eta).x >= 1.0 || c.thin == 1) tran = float4(0.0);  // thin-walled: that light already passed straight
    }
    float tot = avg4(refl + tran);
    if (tot <= 0.0) return out_;
    float cos_nh = dot(n, h);
    float a2 = alpha * alpha;
    float d, li, lo;
    if (alpha2.x == alpha2.y)
    {
        d = ggx_d(a2, cos_nh);
        li = ggx_lambda(a2, cos_ni);
        lo = ggx_lambda(a2, cos_no);
    }
    else
    {
        float3 hl = float3(dot(c.t, h), dot(c.b, h), cos_nh);
        d = ggx_d_aniso(alpha2, hl);
        li = ggx_lambda_aniso(alpha2, float3(dot(c.t, wi), dot(c.b, wi), cos_ni));
        lo = ggx_lambda_aniso(alpha2, float3(dot(c.t, wo), dot(c.b, wo), cos_no));
    }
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

LobeSample ggx_sample(int kind, Closures c, float2 alpha2, float eta, float es, float3 u)
{
    float alpha = sqrt(alpha2.x * alpha2.y);
    LobeSample out_ = {};
    float3 n = c.n;
    float3 wi = c.wi;
    float cos_ni = dot(n, wi);
    if (cos_ni <= 0.0) return out_;
    bool singular = alpha * alpha <= 2.0e-10;
    float3 x = c.t;
    float3 y = c.b;
    float3 h = n;
    float3 lh = float3(0.0, 0.0, 1.0);
    float3 li_v = float3(dot(x, wi), dot(y, wi), cos_ni);
    if (!singular)
    {
        lh = ggx_vndf(li_v, alpha2, u.x, u.y);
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
        if (c.only_t == 1) { refl = float4(0.0); fr = float4(0.0); }
        tran = c.glass_tt * (float4(1.0) - fr);
        if (fd.x >= 1.0 || c.thin == 1) tran = float4(0.0);  // (as in ggx_eval)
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
        float d, lo, li;
        if (alpha2.x == alpha2.y)
        {
            d = ggx_d(a2, lh.z);
            lo = ggx_lambda(a2, cos_no);
            li = ggx_lambda(a2, cos_ni);
        }
        else
        {
            d = ggx_d_aniso(alpha2, lh);
            lo = ggx_lambda_aniso(alpha2, float3(dot(x, wo), dot(y, wo), cos_no));
            li = ggx_lambda_aniso(alpha2, li_v);
        }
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
        float4 fd = c.w_diff * p;
        if (c.diff_rough > 0.0)
            fd = c.diff_w * eon_lobe(c.diff_c, c.diff_rough, max(dot(c.n, c.wi), 1.0e-6), cos_no, dot(c.wi, wo)) * p;
        f += fd;
        sp += c.s_diff * p;
        out_.f_d += fd;
    }
    if (c.s_sheen > 0.0 && cos_no > 0.0)
    {
        float p = sheen_eval(c, wo);
        f += c.w_sheen * p;
        sp += c.s_sheen * p;
        out_.f_d += c.w_sheen * p;
    }
    // the four GGX lobes (coat, metal, glass, specular) in one loop: one copy of ggx_eval in the shader, not four
    // (film v2: the shading kernel's size was its cost), same order and sums as one block per lobe
    [loop]
    for (int k = 1; k <= 4; k++)
    {
        float s = k == 1 ? c.s_coat : (k == 2 ? c.s_metal : (k == 3 ? c.s_glass : c.s_spec));
        if (!(s > 0.0)) continue;
        if (k == 3 && !(c.thin == 0 || cos_no > 0.0)) continue;
        float2 al = k == 1 ? float2(c.coat_alpha, c.coat_ay) : (k == 2 ? float2(c.metal_alpha, c.metal_ay)
                  : (k == 3 ? float2(c.glass_alpha, c.glass_ay) : float2(c.spec_alpha, c.spec_ay)));
        float eta = k == 1 ? c.coat_eta : (k == 2 ? 1.0 : (k == 3 ? c.glass_eta : c.spec_eta));
        float es = k == 1 ? c.coat_es : (k == 2 ? c.metal_es : (k == 3 ? c.glass_es : c.spec_es));
        float4 w = k == 1 ? c.w_coat : (k == 2 ? c.w_metal : (k == 3 ? c.w_glass : c.w_spec));
        Lobe lb = ggx_eval(k, c, al, eta, es, wo);
        float4 lf = w * lb.f;
        if (k == 3)
        {
            // dispersive refraction is bent for the hero wavelength only (closures_spectral): the other lanes' share
            // goes to it, as a sampled refraction does (BsdfSample.terminate)
            float4 gf = lf;
            if (c.disp == 1 && cos_no < 0.0) gf = float4(gf.x * c.disp_k, 0.0, 0.0, 0.0);
            f += gf;
            sp += s * lb.pdf;
            if (cos_no > 0.0) out_.f_g += lf;  // Cycles: glossy on the reflection side, else transmission
        }
        else
        {
            f += lf;
            sp += s * lb.pdf;
            out_.f_g += lf;
        }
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
    float3 wo_e;  // the sampled direction both diffuse-type and rough GGX lobes evaluate (one closures_eval copy)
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
        wo_e = wo;
    }
    else
    {
        float2 alpha = float2(c.spec_alpha, c.spec_ay);
        float eta = c.spec_eta;
        float es = c.spec_es;
        float4 wk = c.w_spec;
        float sk = c.s_spec;
        if (k == 1) { alpha = float2(c.coat_alpha, c.coat_ay); eta = c.coat_eta; es = c.coat_es; wk = c.w_coat; sk = c.s_coat; }
        else if (k == 2) { alpha = float2(c.metal_alpha, c.metal_ay); eta = 1.0; es = c.metal_es; wk = c.w_metal; sk = c.s_metal; }
        else if (k == 3) { alpha = float2(c.glass_alpha, c.glass_ay); eta = c.glass_eta; es = c.glass_es; wk = c.w_glass; sk = c.s_glass; }
        LobeSample ls = ggx_sample(k, c, alpha, eta, es, float3(u.x, u.y, u.w));
        if (ls.ok == 0) return out_;
        if (k == 3 && c.thin == 1 && ls.refract == 1) return out_;  // thin-walled: that light already passed straight
        out_.wo = ls.wo;
        out_.refract = ls.refract;
        out_.ok = 1;
        if (k == 3 && ls.refract == 1 && c.disp == 1) out_.terminate = 1;
        if (ls.singular == 1)
        {
            float p = ls.pdf * (sk / sw);
            out_.pdf = p;
            out_.w = wk * ls.f / p;
            if (out_.terminate == 1) out_.w = float4(out_.w.x * c.disp_k, 0.0, 0.0, 0.0);  // as closures_eval
            if (ls.refract == 0) out_.pg = float4(1.0);  // one closure: glossy, or transmission if it refracted
            return out_;
        }
        wo_e = ls.wo;
    }
    BsdfEval e = closures_eval(c, wo_e);
    if (e.pdf <= 0.0)
    {
        out_.ok = 0;
        return out_;
    }
    out_.wo = wo_e;
    out_.pdf = e.pdf;
    out_.w = e.f / e.pdf;
    out_.ok = 1;
    out_.pd = safe_div4(e.f_d, e.f);
    out_.pg = safe_div4(e.f_g, e.f);
    return out_;
}
