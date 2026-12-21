// SPDX-License-Identifier: GPL-3.0-or-later
// ReSTIR DI for the real-time viewport (Bitterli, Wyman, Pharr, Shirley, Lefohn and Jarosz 2020, "Spatiotemporal
// reservoir resampling for real-time ray tracing with dynamic direct lighting"; the shape of NVIDIA's RTXDI): the
// direct light that emissive triangles and point/spot/area lamps give a camera hit. Per pixel, light-tree candidates
// (lights.slang) are resampled by their unshadowed contribution into one reservoir, the chosen light's visibility is
// checked (visibility reuse), last frame's reservoir at the reprojected pixel is merged (temporal reuse, M capped),
// then pt.slang's restir_spatial merges a few neighbours' (spatial reuse) and shades the result with one shadow ray.
// Only moving frames use it; a still view goes over to full paths (unbiased), so the usual 1/M combination is fine.
//
// Contributions are in the area measure: c(y) = f(wo, wi) cos_x Le(y) cos_l / d^2 (f cos from principled.slang's
// closures_eval or albedo / pi cos), the target p_hat = its luminance; a light-tree candidate's source pdf is
// pmf / area.

import res;
import principled;
import lights;
import rt;

static const int RS_CANDIDATES = 8;    // light-tree candidates a pixel draws each frame
static const float RS_M_CAP = 20.0;    // history counts as at most this many frames' candidates
static const float RS_MIN_ROUGH = 0.25; // smoother surfaces keep NEE + MIS (their highlights need the BSDF rays)
static const float RS_POS_TOL = 0.02;   // reuse: shading points within this share of their camera distance ...
static const float RS_COS_TOL = 0.9;    // ... and normals this close

struct RsSurf
{
    float3 x;
    float3 n;
    float3 wo;   // towards the camera
    float3 alb;
    int pid;     // Principled row, -1 Lambert
    Closures cl;
};

RsSurf rs_surf(float3 x, float3 n, float3 wo, float3 alb, int m, float rough, float metal, int back)
{
    RsSurf s;
    s.x = x;
    s.n = n;
    s.wo = wo;
    s.alb = alb;
    s.pid = R.g_mat_pidx[m];
    if (s.pid >= 0)
    {
        PMat pm = R.g_pmats[s.pid];
        pm.roughness = rough;
        pm.metallic = metal;
        s.cl = closures_setup(pm, c4(alb), R.g_p_spec[s.pid], R.g_p_coat[s.pid], R.g_p_sheen[s.pid], 0.0, n, wo, back);
    }
    else
        s.cl = (Closures)0;
    return s;
}

float rs_lum(float3 c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }

// Unshadowed contribution of light point y on triangle li at s (area measure); 0 where it can't light s.
float3 rs_contrib(RsSurf s, float3 y, int li)
{
    float3 c = float3(0.0);
    float3 v = y - s.x;
    float d2 = dot(v, v);
    if (li >= 0 && d2 > 0.0)
    {
        float3 wi = v * rsqrt(d2);
        float3 a = tri_v(li, 0);
        float3 nl = normalize(cross(tri_v(li, 1) - a, tri_v(li, 2) - a));
        float cos_l = dot(nl, wi);
        bool lit = !(R.g_tri_pmf[li] < 0.0 && cos_l >= 0.0);  // one-sided lamp seen from behind
        cos_l = abs(cos_l);
        int m = R.g_tris[li].w;
        float3 le = R.g_mat_emit[m].xyz * lamp_factor(m, s.x, wi);
        float3 fc = float3(0.0);
        if (s.pid >= 0)
            fc = closures_eval(s.cl, wi).f.xyz;
        else
            fc = s.alb * (max(dot(s.n, wi), 0.0) / 3.14159265358979);
        if (lit) c = fc * le * (cos_l / d2);
    }
    return c;
}

// Weighted reservoir sampling: add a candidate of weight w (it replaces the held one with chance w / w_sum).
struct RsBuild
{
    float3 y;
    int li;
    float w_sum;
    float m;
    float p_hat;  // the target at the held sample
};

RsBuild rs_empty()
{
    RsBuild b;
    b.y = float3(0.0);
    b.li = -1;
    b.w_sum = 0.0;
    b.m = 0.0;
    b.p_hat = 0.0;
    return b;
}

RsBuild rs_add(RsBuild b, float3 y, int li, float w, float p_hat, float m, float u)
{
    b.w_sum += w;
    b.m += m;
    if (w > 0.0 && u * b.w_sum < w)
    {
        b.y = y;
        b.li = li;
        b.p_hat = p_hat;
    }
    return b;
}

float rs_W(RsBuild b) { return b.p_hat > 0.0 && b.m > 0.0 ? b.w_sum / (b.m * b.p_hat) : 0.0; }

Resv rs_pack(RsBuild b, float W, float3 x, float3 n)
{
    Resv r;
    r.y = float4(b.y, asfloat(b.li));
    r.x = float4(x, b.m);
    r.n = float4(n, W);
    return r;
}

Resv rs_none()
{
    Resv r;
    r.y = float4(0.0, 0.0, 0.0, asfloat(-1));
    r.x = float4(0.0);
    r.n = float4(0.0);
    return r;
}

// Can a reservoir made at (x, n) be reused at s? (same surface, near; camera distance dist)
bool rs_similar(Resv r, RsSurf s, float dist)
{
    return asint(r.y.w) >= 0 && r.x.w > 0.0 && dot(r.n.xyz, s.n) > RS_COS_TOL
           && length(r.x.xyz - s.x) < RS_POS_TOL * dist;
}

// Merge reservoir r (made elsewhere) into b at s: its sample resampled by the target here.
RsBuild rs_merge(RsBuild b, Resv r, RsSurf s, float m_cap, float u)
{
    float m = min(r.x.w, m_cap);
    int li = asint(r.y.w);
    float p = rs_lum(rs_contrib(s, r.y.xyz, li));
    return rs_add(b, r.y.xyz, li, p * r.n.w * m, p, m, u);
}
