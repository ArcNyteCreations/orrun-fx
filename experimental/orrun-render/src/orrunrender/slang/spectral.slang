// SPDX-License-Identifier: GPL-3.0-or-later
// Spectral film mode's helpers (render.py, line for line): sigmoid-polynomial reflectance spectra (Jakob & Hanika
// 2019 uplift), D65 and blackbody emitters, the CIE 1931 observer for the hero-wavelength XYZ estimate, and FR2's
// field reflectance (each colour texel's spectrum, blended as the RGB read, plus the primaries' correction).

import res;
import field;

float table_lookup(StructuredBuffer<float> tab, float lam)
{
    float x = clamp(lam - 360.0, 0.0, 469.999);
    int i = int(x);
    float f = x - float(i);
    return tab[i] * (1.0 - f) + tab[i + 1] * f;
}

float3 table_lookup3(StructuredBuffer<float4> tab, float lam)
{
    float x = clamp(lam - 360.0, 0.0, 469.999);
    int i = int(x);
    float f = x - float(i);
    return tab[i].xyz * (1.0 - f) + tab[i + 1].xyz * f;
}

float sigmoid_poly(float3 c, float lam)
{
    float r;
    if (c.z > 1.0e5)
        r = 1.0;
    else if (c.z < -1.0e5)
        r = 0.0;
    else
    {
        float t = (lam - 360.0) / 470.0;
        float x = (c.x * t + c.y) * t + c.z;
        r = 0.5 + x / (2.0 * sqrt(1.0 + x * x));
    }
    return r;
}

float4 refl4(float3 c, float4 lam)
{
    return float4(sigmoid_poly(c, lam.x), sigmoid_poly(c, lam.y), sigmoid_poly(c, lam.z), sigmoid_poly(c, lam.w));
}

float planck(float lam_nm, float temp)
{
    float lam = lam_nm * 1.0e-9;
    // 2 h c^2 = 1.19104e-16, h c / k = 1.438777e-2
    return 1.19104e-16 / (lam * lam * lam * lam * lam) / (exp(1.438777e-2 / (lam * temp)) - 1.0);
}

float emit1(int kind, float3 c, float k, float temp, float lam)
{
    float e = 0.0;
    if (kind == 1) e = k * sigmoid_poly(c, lam) * table_lookup(R.g_d65, lam);  // k includes the D65 normalisation
    else if (kind == 2) e = k * planck(lam, temp);                               // k includes the blackbody one
    return e;
}

float4 emit4(int kind, float3 c, float k, float temp, float4 lam)
{
    return float4(emit1(kind, c, k, temp, lam.x), emit1(kind, c, k, temp, lam.y), emit1(kind, c, k, temp, lam.z),
                  emit1(kind, c, k, temp, lam.w));
}

// Material m's emission at four wavelengths (g_mat_info.y kind; g_mat_espec: coefficients xyz or temperature x, k w)
float4 mat_emit4(int m, float4 lam)
{
    int kind = R.g_mat_info[m].y;
    float4 e = R.g_mat_espec[m];
    return emit4(kind, e.xyz, e.w, e.x, lam);
}

// An RGB reflectance at the path's wavelengths: the uplifted primaries' spectra in its mix (as rgb_emit4, no light)
float4 rgb_refl4(float3 c, float4 lam)
{
    float3 dc = float3(dot(R.g_sp[3].xyz, c), dot(R.g_sp[4].xyz, c), dot(R.g_sp[5].xyz, c));
    return clamp(refl4(R.g_sp[0].xyz, lam) * dc.x + refl4(R.g_sp[1].xyz, lam) * dc.y + refl4(R.g_sp[2].xyz, lam) * dc.z,
                 float4(0.0), float4(1.0));
}

// Emission of a linear-rgb texel (the emission tiles): the primaries' spectra weighted to give that rgb (the FR2
// correction's sp_minv), times D65 scaled to luminance 1 (g_sp[0].w = d65_norm), so its rgb is the texel's
float4 rgb_emit4(float3 e, float4 lam)
{
    float3 dc = float3(dot(R.g_sp[3].xyz, e), dot(R.g_sp[4].xyz, e), dot(R.g_sp[5].xyz, e));
    float4 r = refl4(R.g_sp[0].xyz, lam) * dc.x + refl4(R.g_sp[1].xyz, lam) * dc.y + refl4(R.g_sp[2].xyz, lam) * dc.z;
    float4 d65 = float4(table_lookup(R.g_d65, lam.x), table_lookup(R.g_d65, lam.y), table_lookup(R.g_d65, lam.z),
                        table_lookup(R.g_d65, lam.w));
    return r * d65 * R.g_sp[0].w;
}

float4 sun_emit4(float4 lam)
{
    LampInfo la = R.g_lamps[0];
    return emit4(la.sun_kind, la.sun_spec.xyz, la.sun_spec.w, 0.0, lam);
}

// An RGB radiance at four wavelengths: the uplifted primaries' reflectance spectra in the mix that gives this RGB
// under D65 (g_sp, as field_refl4's difference term), times D65 normalised like the emitters (k w)
float4 rgb_emit4(float3 rgb, float k, float4 lam)
{
    float3 dc = float3(dot(R.g_sp[3].xyz, rgb), dot(R.g_sp[4].xyz, rgb), dot(R.g_sp[5].xyz, rgb));
    float4 r = refl4(R.g_sp[0].xyz, lam) * dc.x + refl4(R.g_sp[1].xyz, lam) * dc.y + refl4(R.g_sp[2].xyz, lam) * dc.z;
    float4 d65 = float4(table_lookup(R.g_d65, lam.x), table_lookup(R.g_d65, lam.y), table_lookup(R.g_d65, lam.z),
                        table_lookup(R.g_d65, lam.w));
    return max(r, float4(0.0)) * d65 * k;
}

float4 env_emit4(float4 lam, float3 d)
{
    LampInfo la = R.g_lamps[0];
    if (la.env_dim.x != 0) return rgb_emit4(env_map_rgb(d), la.env_rot.w, lam);
    if (R.g_sky[0].x < 0.5) return emit4(la.env_kind, R.g_env_spec[0].xyz, R.g_env_spec[0].w, 0.0, lam);
    // the gradient: its three colours' spectra in the same blend (a spectrum's RGB is linear in it)
    float3 w = sky_weights(d.z);
    float4 e = float4(0.0);
    for (int k = 0; k < 3; k++)
        if (w[k] > 0.0 && R.g_env_spec[1 + k].w > 0.0)
            e += w[k] * emit4(1, R.g_env_spec[1 + k].xyz, R.g_env_spec[1 + k].w, 0.0, lam);
    return e;
}

// XYZ estimate of one hero-wavelength sample: mean over the four of L * cmf / pdf (pdf = 1/470 nm)
float3 xyz_of(float4 c, float4 lam)
{
    float3 xyz = float3(0.0);
    for (int k = 0; k < 4; k++) xyz += table_lookup3(R.g_cmf, lam[k]) * c[k];
    return xyz * (470.0 / 4.0);
}

float3 texel_linear(int ti)
{
    uint p = R.g_tex_col[ti];
    return float3(srgb_to_linear(float(p & 255u) / 255.0), srgb_to_linear(float((p >> 8) & 255u) / 255.0),
                  srgb_to_linear(float((p >> 16) & 255u) / 255.0));
}

struct Bilin
{
    int4 i;
    float4 w;
};

Bilin bilin(int r, float2 uv)
{
    float rf = float(r);
    float x = clamp(uv.x * rf - 0.5, 0.0, rf - 1.0);
    float y = clamp(uv.y * rf - 0.5, 0.0, rf - 1.0);
    int x0 = min(int(floor(x)), r - 1);
    int y0 = min(int(floor(y)), r - 1);
    int x1 = min(x0 + 1, r - 1);
    int y1 = min(y0 + 1, r - 1);
    float fx = x - float(x0);
    float fy = y - float(y0);
    Bilin out;
    out.i = int4(y0 * r + x0, y0 * r + x1, y1 * r + x0, y1 * r + x1);
    out.w = float4((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
    return out;
}

// FR2: a field hit's reflectance at four wavelengths: the spectra of the colour texels it reads, blended with the
// bilinear (and facing) weights, plus the RGB read's difference as the uplifted primaries (so its colour is the RGB
// read's, whatever the filter)
float4 field_refl4(FieldShade fs, float4 lam)
{
    InstInfo ii = R.g_inst[fs.inst];
    int r = ii.r.x;
    int t0 = ii.t0.x;
    float4 out = float4(0.0);
    float3 lin = float3(0.0);
    for (int side = 0; side < 2; side++)
    {
        float ws = side == 0 ? 1.0 - fs.wb : fs.wb;
        if (ws > 0.0)
        {
            Bilin bl = bilin(r, side == 0 ? fs.ua : fs.ub);
            int base = t0 + (side == 0 ? fs.ta : fs.tb) * r * r;
            for (int k = 0; k < 4; k++)
            {
                float w = bl.w[k] * ws;
                if (w > 0.0)
                {
                    int ti = base + bl.i[k];
                    out += refl4(R.g_tex_coef[ti].xyz, lam) * w;
                    lin += texel_linear(ti) * w;
                }
            }
        }
    }
    float3 rgb = shade_colour(fs, float3(0.0));
    float3 dv = rgb - lin;
    float3 dc = float3(dot(R.g_sp[3].xyz, dv), dot(R.g_sp[4].xyz, dv), dot(R.g_sp[5].xyz, dv));  // sp_minv rows
    out += refl4(R.g_sp[0].xyz, lam) * dc.x + refl4(R.g_sp[1].xyz, lam) * dc.y + refl4(R.g_sp[2].xyz, lam) * dc.z;
    return clamp(out, 0.0, 1.0);
}
