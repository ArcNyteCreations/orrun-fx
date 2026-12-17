// SPDX-License-Identifier: GPL-3.0-or-later
// Subsurface scattering for the real-time core: Christensen and Burley 2015 ("Approximate reflectance profiles for
// efficient subsurface scattering") diffusion profiles sampled by probe rays (King, Kulla, Conty and Fajardo 2013,
// "BSSRDF importance sampling": disk projection along the normal and both tangents, one-sample MIS over axes and
// channels), Cycles' Burley layout. The diffuse light that enters at x leaves at a nearby point y of the same object;
// the caller lights y as a Lambert surface (film mode's random walk does the same at its exit), so in the viewport
// y gets the sun, ReSTIR-free light-tree NEE and the light cache. This is the multiple-scattering half of NVIDIA's
// real-time skin (d'Eon and Zhang, SIGGRAPH 2025 Advances); film mode keeps the exact random walk.
//
// Parameters as film mode's walk: a plain subsurface material's surface colour A and mean free path (radius, per
// channel); biophysical skin's dermis (extinction, single-scattering albedo) per channel at SKIN_RGB_NM, turned
// into A by inverting van de Hulst's map (the walk's own mapping), and its epidermis absorbing on the way in and out.

import res;
import skincoef;

static const float BURLEY_TRUNC = 16.0;  // profiles end at 16 d (Cycles' BURLEY_TRUNCATE)
static const float BURLEY_TRUNC_CDF = 0.9963790093708328;
static const int PROBE_HITS = 4;          // probe ray crossings kept (one is picked)
static const float DIF_PI = 3.14159265358979;

struct Bssrdf
{
    float3 a;    // surface albedo per channel (0: channel off)
    float3 d;    // Burley shape distance per channel
    float3 epi;  // epidermis optical depth (skin), 0 otherwise
};

// The surface albedo A whose van de Hulst single-scattering albedo is alpha (vdh_alpha is monotone in A)
float vdh_surface(float alpha)
{
    float lo = 0.0;
    float hi = 1.0;
    for (int k = 0; k < 20; k++)
    {
        float mid = 0.5 * (lo + hi);
        if (vdh_alpha(mid) < alpha) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

float burley_s(float a) { return 1.9 - a + 3.5 * (a - 0.8) * (a - 0.8); }  // Cycles' bssrdf_burley_fitting

// skin: ska, skb as film mode (skb.z > 0 = skin); else the material's colour and radius
Bssrdf bssrdf_params(float3 albedo, float3 radius, float4 ska, float3 skb)
{
    Bssrdf b;
    b.epi = float3(0.0);
    float3 mfp = radius;
    b.a = clamp(albedo, 0.0, 1.0);
    if (skb.z > 0.0)
    {
        float3 c0 = skin_coef(SKIN_RGB_NM.x, ska, skb);
        float3 c1 = skin_coef(SKIN_RGB_NM.y, ska, skb);
        float3 c2 = skin_coef(SKIN_RGB_NM.z, ska, skb);
        mfp = float3(1.0 / c0.y, 1.0 / c1.y, 1.0 / c2.y);
        b.a = float3(vdh_surface(c0.z), vdh_surface(c1.z), vdh_surface(c2.z));
        b.epi = float3(c0.x, c1.x, c2.x) * skb.x;
    }
    b.d = max(mfp, 1.0e-9) / float3(burley_s(b.a.x), burley_s(b.a.y), burley_s(b.a.z));
    return b;
}

// Normalised profile (integrates to 1 over the plane), per unit area, cut at 16 d
float burley_r(float r, float d)
{
    r = max(r, 1.0e-6 * d);
    if (r >= BURLEY_TRUNC * d) return 0.0;
    return (exp(-r / d) + exp(-r / (3.0 * d))) / (8.0 * DIF_PI * d * r) / BURLEY_TRUNC_CDF;
}

// Radius with cdf u of the cut profile (Newton on 1 - e^(-r/d)/4 - 3 e^(-r/3d)/4, as Cycles)
float burley_sample(float u, float d)
{
    float xi = u * BURLEY_TRUNC_CDF;
    float r = xi < 1.0e-6 ? 0.0 : -log(1.0 - xi) * d;  // start
    for (int k = 0; k < 10; k++)
    {
        float e1 = exp(-r / d);
        float e3 = exp(-r / (3.0 * d));
        float f = 1.0 - 0.25 * e1 - 0.75 * e3 - xi;
        float fp = 0.25 * e1 / d + 0.25 * e3 / d;
        r = max(r - f / max(fp, 1.0e-30), 0.0);
    }
    return min(r, BURLEY_TRUNC * d);
}

float3 dif_onb_t(float3 n)
{
    float3 a = abs(n.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(a, n));
}

// The probe's frame: axis k (0 normal, 1 tangent, 2 bitangent) and the two others
float3 dif_axis(float3 n, int k)
{
    float3 t = dif_onb_t(n);
    float3 b = cross(n, t);
    return k == 0 ? n : (k == 1 ? t : b);
}

static const float AXIS_P[3] = { 0.5, 0.25, 0.25 };

float bssrdf_channels(Bssrdf b) { return float((b.a.x > 0.0 ? 1 : 0) + (b.a.y > 0.0 ? 1 : 0) + (b.a.z > 0.0 ? 1 : 0)); }

// One-sample MIS pdf (per area at y, normal ny) of reaching y from x over the three axes and live channels
float bssrdf_pdf(Bssrdf b, float3 x, float3 n, float3 y, float3 ny)
{
    float3 v = y - x;
    float nc = max(bssrdf_channels(b), 1.0);
    float pdf = 0.0;
    for (int k = 0; k < 3; k++)
    {
        float3 ax = dif_axis(n, k);
        float h = dot(v, ax);
        float rp = sqrt(max(dot(v, v) - h * h, 0.0));
        float c = abs(dot(ny, ax));
        for (int ch = 0; ch < 3; ch++)
            if (b.a[ch] > 0.0) pdf += AXIS_P[k] / nc * burley_r(rp, b.d[ch]) * c;
    }
    return pdf;
}

// Profile times albedo at distance r (per area), per channel
float3 bssrdf_eval(Bssrdf b, float r)
{
    return float3(b.a.x * burley_r(r, b.d.x), b.a.y * burley_r(r, b.d.y), b.a.z * burley_r(r, b.d.z));
}

struct Probe
{
    float3 o;     // probe ray start
    float3 dir;
    float tmax;
    int axis;
};

// The probe ray for samples u (axis, channel, radius, angle): a chord through the sphere of the largest radius
Probe bssrdf_probe(Bssrdf b, float3 x, float3 n, float4 u)
{
    Probe p;
    p.axis = u.x < 0.5 ? 0 : (u.x < 0.75 ? 1 : 2);
    float nc = max(bssrdf_channels(b), 1.0);
    int pick = min(int(u.y * nc), int(nc) - 1);
    int ch = 0;
    int seen = 0;
    for (int k = 0; k < 3; k++)
    {
        if (b.a[k] > 0.0)
        {
            if (seen == pick) ch = k;
            seen++;
        }
    }
    float d = b.d[ch];
    float r = burley_sample(u.z, d);
    float rmax = BURLEY_TRUNC * max(b.d.x, max(b.d.y, b.d.z));
    float phi = 2.0 * DIF_PI * u.w;
    float3 ax = dif_axis(n, p.axis);
    float3 t1 = dif_axis(n, (p.axis + 1) % 3);
    float3 t2 = dif_axis(n, (p.axis + 2) % 3);
    float h = sqrt(max(rmax * rmax - r * r, 0.0));
    p.o = x + (t1 * cos(phi) + t2 * sin(phi)) * r + ax * h;
    p.dir = -ax;
    p.tmax = 2.0 * h;
    return p;
}

// Epidermis on the way in (along the refracted view ray) and out (a mean exit cosine of 1/2)
float3 epidermis(Bssrdf b, float cos_in)
{
    return exp(-b.epi * (1.0 / max(cos_in, 0.2) + 2.0));
}
