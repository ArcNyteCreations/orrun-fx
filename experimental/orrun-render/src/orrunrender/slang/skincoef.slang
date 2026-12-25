// SPDX-License-Identifier: GPL-3.0-or-later
// Subsurface coefficients shared by film mode's random walk (sss.slang) and the real-time core's diffusion
// (diffusion.slang): van de Hulst's surface albedo -> single-scattering albedo map (Cycles' random walk) and the
// N1 biophysical skin coefficients from the skin tables.

import res;

static const float3 SKIN_RGB_NM = float3(625.0, 535.0, 445.0);

float vdh_alpha(float c)
{
    float cc = clamp(c, 0.0, 1.0);
    float s = 4.20863 * cc - sqrt(9.59217 + 41.6808 * cc + 17.7126 * cc * cc) + 4.09712;
    return clamp(1.0 - s * s, 0.0, 0.999999);
}

// ... and back: the colour of a deep medium with single-scattering albedo a (van de Hulst)
float vdh_colour(float a)
{
    float s = sqrt(max(1.0 - a, 0.0));
    return (1.0 - s) * (1.0 - 0.139 * s) / (1.0 + 1.17 * s);
}

float3 skin_table(StructuredBuffer<float4> tab, float lam)
{
    float x = clamp(lam - 360.0, 0.0, 469.999);
    int i = int(x);
    float f = x - float(i);
    return tab[i].xyz * (1.0 - f) + tab[i + 1].xyz * f;
}

// N1 biophysical skin at one wavelength: (epidermis absorption, dermis extinction, dermis single-scattering albedo).
// ska = (melanin, eumelanin share, blood, oxygenation), skb = (epidermis thickness, scattering multiplier, on)
float3 skin_coef(float lam, float4 ska, float3 skb)
{
    float3 a = skin_table(R.g_skin_ta, lam);
    float3 b = skin_table(R.g_skin_tb, lam);
    float mel = ska.y * a.y + (1.0 - ska.y) * a.z;
    float epi = ska.x * mel + (1.0 - ska.x) * a.x;
    float derm = ska.z * (ska.w * b.x + (1.0 - ska.w) * b.y) + (1.0 - ska.z) * a.x;
    float musp = skb.y * b.z;
    float st = derm + musp;
    return float3(epi, st, musp / st);
}
