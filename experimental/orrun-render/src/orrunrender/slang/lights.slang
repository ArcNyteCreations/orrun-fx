// SPDX-License-Identifier: GPL-3.0-or-later
// Lights of the film kernel, line for line as render.py: emissive triangles picked by power over squared distance
// (up to LOCAL_LIGHTS_MAX) or down the N2b light tree, the sun (a cone of directions), point/spot/area lamps as
// one-sided emissive meshes (Scene.with_lamp_geometry) with Cycles' spot falloff, and the MIS pdfs of all of them.

import res;
import sampler;

static const int LOCAL_LIGHTS_MAX = 64;
static const float LIGHTS_PI = 3.14159265358979;

float3 tri_v(int t, int k)
{
    int4 tr = R.g_tris[t];
    int i = k == 0 ? tr.x : (k == 1 ? tr.y : tr.z);
    float4 v = R.g_verts[i];
    if (v.w > 0.0)  // motion blur: a moving vertex, between its keys at the path's moment (motion.vertex_keys)
    {
        int row = (int(v.w) - 1) * MO_KEYS;
        float x = clamp(g_time, 0.0, 1.0) * float(MO_KEYS - 1);
        int k0 = min(int(x), MO_KEYS - 2);
        return lerp(R.g_verts_mo[row + k0].xyz, R.g_verts_mo[row + k0 + 1].xyz, x - float(k0));
    }
    return v.xyz;
}

// motion blur: where the ray meets triangle t (its vertices at the path's moment; either side), or -1
float tri_hit(int t, float3 o, float3 d)
{
    float3 a = tri_v(t, 0);
    float3 e1 = tri_v(t, 1) - a;
    float3 e2 = tri_v(t, 2) - a;
    float3 pv = cross(d, e2);
    float det = dot(e1, pv);
    float r = -1.0;
    if (abs(det) > 1.0e-20)
    {
        float inv = 1.0 / det;
        float3 tv = o - a;
        float u = dot(tv, pv) * inv;
        float3 qv = cross(tv, e1);
        float v = dot(d, qv) * inv;
        float tt = dot(e2, qv) * inv;
        if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) r = tt;
    }
    return r;
}

// wp.mesh_query_ray's normal: the unit cross of the triangle's edges (winding side, not turned to the ray)
float3 tri_normal(int t)
{
    float3 a = tri_v(t, 0);
    return normalize(cross(tri_v(t, 1) - a, tri_v(t, 2) - a));
}

// The same for a triangle of a mesh copy, cp its row in g_cp_i (-1: a mesh that is drawn once, as it is)
float3 copy_dir(int cp, float3 v)
{
    int r = cp < 0 ? -1 : R.g_cp_i[cp].y;
    if (r < 0) return v;
    return float3(dot(R.g_cp_m[3 * r].xyz, v), dot(R.g_cp_m[3 * r + 1].xyz, v), dot(R.g_cp_m[3 * r + 2].xyz, v));
}
// Link-time switch (FilmRenderer.scene_constants): mesh copies are in the scene that change shape or place over the shutter
extern static const bool COPY_BLUR = false;
// motion blur: how far the copy is from its place at the path's moment
float3 copy_way(int cp)
{
    if (!COPY_BLUR || R.g_cp_mo == 0 || cp < 0) return float3(0.0);
    float4 way = R.g_cp_v[R.g_cp_i[cp].y];
    return way.xyz * (clamp(g_time, 0.0, 1.0) - way.w);
}
float3 copy_v(int t, int k, int cp)
{
    float3 v = tri_v(t, k);
    int r = cp < 0 ? -1 : R.g_cp_i[cp].y;
    return r < 0 ? v : copy_dir(cp, v) + float3(R.g_cp_m[3 * r].w, R.g_cp_m[3 * r + 1].w, R.g_cp_m[3 * r + 2].w) + copy_way(cp);
}
float3 copy_normal(int t, int cp)
{
    float3 a = tri_v(t, 0);
    float3 n = normalize(cross(copy_dir(cp, tri_v(t, 1) - a), copy_dir(cp, tri_v(t, 2) - a)));
    return n;
}

// Single exit on purpose: Slang's optimiser has miscompiled early returns in functions inlined into loops (FR1's
// ix_find; here the light-tree walk crashed lavapipe with some lanes of the group finished)
// Set while film.slang's equiangular fog sample picks a lamp for a whole ray segment: a one-sided lamp facing away from
// the segment's middle can still light other points of it, so it keeps its weight
static int g_pick_two_sided = 0;

float light_weight(float3 x, float3 n, int li)
{
    float3 a = tri_v(li, 0);
    float3 b = tri_v(li, 1);
    float3 c3 = tri_v(li, 2);
    float3 c = (a + b + c3) / 3.0;
    float3 v = c - x;
    float d2 = max(dot(v, v), R.g_tri_area[li]);
    float hemi = dot(v, n) <= 0.0 ? 0.1 : 1.0;
    float pmf = R.g_tri_pmf[li];
    float w = abs(pmf) * hemi / d2;
    if (pmf < 0.0 && g_pick_two_sided == 0 && dot(cross(b - a, c3 - a), v) >= 0.0) w = 0.0;  // one-sided, facing away
    return w;
}

float node_importance(int k, float3 x, float3 n)
{
    int a = R.g_lt_link[k].x;
    float imp = 0.0;
    if (a < 0)
        imp = light_weight(x, n, R.g_light_tri[-1 - a]);
    else
    {
        float3 lo = R.g_lt_lo[k].xyz;
        float3 hi = R.g_lt_hi[k].xyz;
        float3 c = (lo + hi) * 0.5;
        float r = length(hi - lo) * 0.5;
        float3 v = c - x;
        float d2 = dot(v, v);
        if (d2 <= r * r)
            imp = R.g_lt_power[k] / max(r * r, 1.0e-12);
        else
        {
            float dist = sqrt(d2);
            float cos_t = clamp(dot(n, v) / dist, -1.0, 1.0);
            float theta = acos(cos_t) - asin(min(r / dist, 1.0));
            float cos_b = 1.0;
            if (theta > 0.0) cos_b = cos(min(theta, LIGHTS_PI));
            imp = R.g_lt_power[k] * max(cos_b, 0.1) / d2;
        }
    }
    return imp;
}

struct LightPick
{
    int tri;
    float pmf;
};

LightPick pick_light(float u, float3 x, float3 n, int n_lights)
{
    LightPick lp;
    if (n_lights > LOCAL_LIGHTS_MAX)
    {
        int k = 0;
        float pmf = 1.0;
        float uu = u;
        bool walking = true;
        // a uniform trip count, predicated (no data-dependent exit): Mesa lavapipe (25.2) crashed on the per-lane exit
        // when only some lanes of a group walked the tree
        int steps = R.g_lamps[0].lt_depth;
        for (int depth = 0; depth < steps; depth++)
        {
            int2 ab = R.g_lt_link[k].xy;
            walking = walking && ab.x >= 0;
            if (walking)
            {
                float wa = node_importance(ab.x, x, n);
                float wb = node_importance(ab.y, x, n);
                float pa = 0.5;
                if (wa + wb > 0.0) pa = wa / (wa + wb);
                if (uu < pa)
                {
                    uu = uu / pa;
                    pmf = pmf * pa;
                    k = ab.x;
                }
                else
                {
                    uu = (uu - pa) / max(1.0 - pa, 1.0e-12);
                    pmf = pmf * (1.0 - pa);
                    k = ab.y;
                }
                uu = min(uu, 0.99999994);
            }
        }
        lp.tri = R.g_light_tri[-1 - R.g_lt_link[k].x];
        lp.pmf = pmf;
        return lp;
    }
    float total = 0.0;
    for (int k = 0; k < n_lights; k++) total += light_weight(x, n, R.g_light_tri[k]);
    lp.tri = R.g_light_tri[n_lights - 1];
    lp.pmf = 0.0;
    if (total <= 0.0) return lp;
    float target = u * total;
    float acc = 0.0;
    lp.pmf = light_weight(x, n, lp.tri) / total;
    for (int k = 0; k < n_lights; k++)
    {
        float w = light_weight(x, n, R.g_light_tri[k]);
        acc += w;
        if (target < acc)
        {
            lp.tri = R.g_light_tri[k];
            lp.pmf = w / total;
            return lp;
        }
    }
    return lp;
}

// The probability that pick_light at (x, n) chooses triangle li (MIS on BSDF hits)
float light_pmf(float3 x, float3 n, int li, int n_lights)
{
    if (n_lights > LOCAL_LIGHTS_MAX)
    {
        int k = R.g_lt_leaf_of[R.g_lt_light_of_tri[li]];
        float pmf = 1.0;
        bool walking = true;
        int steps = R.g_lamps[0].lt_depth;  // uniform trip count, as pick_light
        for (int depth = 0; depth < steps; depth++)
        {
            int q = R.g_lt_link[k].z;
            walking = walking && q >= 0;
            if (walking)
            {
                int2 ab = R.g_lt_link[q].xy;
                float wa = node_importance(ab.x, x, n);
                float wb = node_importance(ab.y, x, n);
                float pa = 0.5;
                if (wa + wb > 0.0) pa = wa / (wa + wb);
                pmf = k == ab.x ? pmf * pa : pmf * (1.0 - pa);
                k = q;
            }
        }
        return pmf;
    }
    float total = 0.0;
    for (int k = 0; k < n_lights; k++) total += light_weight(x, n, R.g_light_tri[k]);
    if (total <= 0.0) return 0.0;
    return light_weight(x, n, li) / total;
}

struct LampSample
{
    float3 o;     // shadow ray origin
    float3 wi;
    float dist;
    float pdf;    // solid-angle pdf including the pick; 0 = no sample
    int m;        // emitting material, -1 = the sun, -2 = the HDRI
    float f;      // spot falloff (1 for everything else)
    int tri;      // the emissive triangle picked (-1: the sun or none)
};

// A spot's cone (Cycles' spot_light_attenuation) for light leaving the lamp along v (unit, from the point of the lamp
// towards x): like Cycles, the ray's own direction, not the one from the lamp's centre, so a big spot sphere lights a
// wider cone near it (fog right in front of the lamp)
float spot_factor(int m, float3 v)
{
    float4 a = R.g_spot_a[m];
    if (a.w < -1.5) return 1.0;
    float4 b = R.g_spot_b[m];
    float t = (dot(v, a.xyz) - a.w) * b.w;
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

// How much of a lamp's emission reaches x along w (unit, from x towards the lamp): a spot's cone (Cycles' smoothstep,
// a.w = cos half angle) or an area lamp's Spread (a.w < -2.5: Cycles' area_light_spread_attenuation, the soft-box
// grid; b.x = tan(spread / 2), b.y = its normalisation, a.xyz = where the lamp shines). 1 for other lamps.
float lamp_factor(int m, float3 x, float3 w)
{
    float4 a = R.g_spot_a[m];
    if (a.w < -2.5)
    {
        float4 sp = R.g_spot_b[m];
        float c = dot(-w, a.xyz);
        if (c <= 0.0) return 0.0;
        float tan_a = sqrt(max(1.0 - c * c, 0.0)) / c;
        return max((sp.x - tan_a) * sp.y, 0.0);
    }
    return spot_factor(m, -w);
}

// The largest i in [0, n) with cdf[i] <= u (cdf[0] = 0, cdf[n] = 1): a fixed number of halvings, so every lane runs
// the same trip count (lavapipe crashes on data-dependent loop exits with diverged lanes). n <= 65536.
int env_find_marg(int n, float u)
{
    int lo = 0;
    int hi = n;
    for (int k = 0; k < 17; k++)
    {
        int mid = (lo + hi) / 2;
        if (mid > lo)
        {
            if (R.g_env_marg[mid] <= u) lo = mid;
            else hi = mid;
        }
    }
    return lo;
}

int env_find_cond(int base, int n, float u)
{
    int lo = 0;
    int hi = n;
    for (int k = 0; k < 17; k++)
    {
        int mid = (lo + hi) / 2;
        if (mid > lo)
        {
            if (R.g_env_cond[base + mid] <= u) lo = mid;
            else hi = mid;
        }
    }
    return lo;
}

// chance NEE picks the HDRI (0 without one)
float env_pick()
{
    LampInfo la = R.g_lamps[0];
    return la.env_dim.x != 0 ? la.p_env : 0.0;
}

// One direction from the HDRI by importance (pbrt's PiecewiseConstant2D::Sample): a row from the marginal CDF with
// u2, a column from that row's conditional CDF with u1, uniform inside the texel. pdf = solid angle, without p_env.
float4 env_sample(float u1, float u2)
{
    int4 dim = R.g_lamps[0].env_dim;
    int w = dim.y;
    int h = dim.z;
    int iy = env_find_marg(h, u2);
    float c0 = R.g_env_marg[iy];
    float c1 = R.g_env_marg[iy + 1];
    float dv = c1 > c0 ? (u2 - c0) / (c1 - c0) : 0.5;
    int base = iy * (w + 1);
    int ix = env_find_cond(base, w, u1);
    float k0 = R.g_env_cond[base + ix];
    float k1 = R.g_env_cond[base + ix + 1];
    float du = k1 > k0 ? (u1 - k0) / (k1 - k0) : 0.5;
    float2 uv = float2((float(ix) + clamp(du, 0.0, 1.0)) / float(w), (float(iy) + clamp(dv, 0.0, 1.0)) / float(h));
    float3 d = env_dir(uv);
    float c = cos((uv.y - 0.5) * ENV_PI);
    float pdf = c > 1.0e-6 ? R.g_env_tex[iy * w + ix].w / (2.0 * ENV_PI * ENV_PI * c) : 0.0;
    return float4(d, pdf);
}

// One next-event sample: the HDRI (chance p_env), else the sun (chance p_sun) or an emissive triangle picked at
// (origin, n_pick). The shadow ray starts at ``back`` when the light lies behind ``n_side`` (pass n_side = 0 to
// never switch).
LampSample sample_lamp(float4 ul, float3 origin, float3 back, float3 n_side, float3 n_pick)
{
    LampInfo la = R.g_lamps[0];
    LampSample ls;
    ls.pdf = 0.0;
    ls.f = 1.0;
    ls.m = -1;
    ls.tri = -1;
    ls.o = origin;
    ls.wi = float3(0.0, 0.0, 1.0);
    ls.dist = 0.0;
    float u = ul.z;
    float pe = env_pick();
    if (pe > 0.0)
    {
        if (u < pe)
        {
            float4 es = env_sample(ul.x, ul.y);
            if (es.w <= 0.0) return ls;
            if (dot(es.xyz, n_side) < 0.0) ls.o = back;
            ls.wi = es.xyz;
            ls.dist = 1.0e20;
            ls.pdf = pe * es.w;
            ls.m = -2;
            return ls;
        }
        u = min((u - pe) / (1.0 - pe), 0.99999994);
    }
    float ps = 0.0;
    bool use_sun = false;
    if (la.sun_on != 0)
    {
        ps = la.p_sun;
        if (u < ps)
        {
            use_sun = true;
            u = u / ps;
        }
        else
            u = min((u - ps) / (1.0 - ps), 0.99999994);
    }
    if (use_sun)
    {
        float3 wi = sample_cone(la.sun_dir.xyz, la.sun_dir.w, ul.x, ul.y);
        if (dot(wi, n_side) < 0.0) ls.o = back;
        ls.wi = wi;
        ls.dist = 1.0e20;
        ls.pdf = (1.0 - pe) * ps * la.sun_rgb.w;
        return ls;
    }
    if (la.n_lights == 0) return ls;
    return sample_tri_light(ul.xy, u, (1.0 - pe) * (1.0 - ps), origin, back, n_side, n_pick);
}

// An emissive triangle picked with u at (origin, n_pick) (the light tree past LOCAL_LIGHTS_MAX), a point on it from
// uxy; the pdf (solid angle) includes the pick and ``scale`` (the chance of picking neither the HDRI nor the sun). pdf 0 = none.
// Film v2: sample an emissive triangle by its solid angle seen from the shading point (Arvo 1995, as PBRT v4's
// SampleSphericalTriangle) instead of by area: the 1/d^2 and lamp-cosine terms then cost no noise, which matters
// for large studio lamps close to the subject. Off by default (the frozen Warp pictures sample by area).
extern static const bool LIGHT_SPHERICAL = false;
static const float SPH_MIN_SA = 3.0e-4;  // smaller (or nearly a hemisphere): area sampling, numerically safer
static const float SPH_MAX_SA = 6.22;

// The solid angle of triangle li from o (Van Oosterom & Strackee), or 0 when it is sampled by area.
float tri_solid_angle(int li, float3 o)
{
    if (!LIGHT_SPHERICAL) return 0.0;
    float3 a = normalize(tri_v(li, 0) - o);
    float3 b = normalize(tri_v(li, 1) - o);
    float3 c = normalize(tri_v(li, 2) - o);
    float sa = 2.0 * atan2(abs(dot(a, cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a));
    return (sa >= SPH_MIN_SA && sa <= SPH_MAX_SA) ? sa : 0.0;
}

float sph_angle_between(float3 v1, float3 v2)
{
    if (dot(v1, v2) < 0.0) return 3.14159265358979 - 2.0 * asin(min(length(v1 + v2) * 0.5, 1.0));
    return 2.0 * asin(min(length(v2 - v1) * 0.5, 1.0));
}

// A direction toward triangle (va, vb, vc) uniform in its solid angle from o; w = 0 when degenerate.
float3 sample_spherical_tri(float3 va, float3 vb, float3 vc, float3 o, float2 u)
{
    float3 a = normalize(va - o);
    float3 b = normalize(vb - o);
    float3 c = normalize(vc - o);
    float3 n_ab = cross(a, b);
    float3 n_bc = cross(b, c);
    float3 n_ca = cross(c, a);
    if (dot(n_ab, n_ab) < 1.0e-20 || dot(n_bc, n_bc) < 1.0e-20 || dot(n_ca, n_ca) < 1.0e-20) return float3(0.0);
    n_ab = normalize(n_ab);
    n_bc = normalize(n_bc);
    n_ca = normalize(n_ca);
    float alpha = sph_angle_between(n_ab, -n_ca);
    float beta = sph_angle_between(n_bc, -n_ab);
    float gamma = sph_angle_between(n_ca, -n_bc);
    const float PI = 3.14159265358979;
    float a_pi = alpha + beta + gamma;
    float ap_pi = lerp(PI, a_pi, u.x);
    float cos_alpha = cos(alpha);
    float sin_alpha = sin(alpha);
    float sin_phi = sin(ap_pi) * cos_alpha - cos(ap_pi) * sin_alpha;
    float cos_phi = cos(ap_pi) * cos_alpha + sin(ap_pi) * sin_alpha;
    float k1 = cos_phi + cos_alpha;
    float k2 = sin_phi - sin_alpha * dot(a, b);
    float den = (k2 * sin_phi + k1 * cos_phi) * sin_alpha;
    if (abs(den) < 1.0e-12) return float3(0.0);
    float cos_bp = clamp((k2 + (k2 * cos_phi - k1 * sin_phi) * cos_alpha) / den, -1.0, 1.0);
    float sin_bp = sqrt(max(0.0, 1.0 - cos_bp * cos_bp));
    float3 ca = c - dot(c, a) * a;
    if (dot(ca, ca) < 1.0e-20) return float3(0.0);
    float3 cp = cos_bp * a + sin_bp * normalize(ca);
    float cos_t = 1.0 - u.y * (1.0 - dot(cp, b));
    float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    float3 cpb = cp - dot(cp, b) * b;
    if (dot(cpb, cpb) < 1.0e-20) return b;
    return normalize(cos_t * b + sin_t * normalize(cpb));
}

LampSample sample_tri_light(float2 uxy, float u, float scale, float3 origin, float3 back, float3 n_side, float3 n_pick)
{
    LampSample ls;
    ls.pdf = 0.0;
    ls.f = 1.0;
    ls.m = -1;
    ls.tri = -1;
    ls.o = origin;
    ls.wi = float3(0.0, 0.0, 1.0);
    ls.dist = 0.0;
    LightPick lpick = pick_light(u, origin, n_pick, R.g_lamps[0].n_lights);
    if (lpick.pmf <= 0.0) return ls;
    int li = lpick.tri;
    float3 a = tri_v(li, 0);
    float3 b = tri_v(li, 1);
    float3 c = tri_v(li, 2);
    float3 nl = normalize(cross(b - a, c - a));
    float sa = tri_solid_angle(li, origin);
    float3 y;
    if (sa > 0.0)
    {
        float3 w = sample_spherical_tri(a, b, c, origin, uxy);
        float dn = dot(w, nl);
        if (abs(dn) < 1.0e-12) return ls;
        y = origin + w * (dot(a - origin, nl) / dn);
    }
    else
    {
        float r1 = sqrt(uxy.x);
        float r2 = uxy.y;
        y = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2);
    }
    if (dot(y - origin, n_side) < 0.0) ls.o = back;
    float3 wi = y - ls.o;
    float dist = length(wi);
    if (dist <= 0.0) return ls;
    wi = wi / dist;
    float cos_l = dot(nl, wi);
    if (R.g_tri_pmf[li] < 0.0 && cos_l >= 0.0) return ls;  // behind a one-sided lamp
    cos_l = abs(cos_l);
    if (cos_l <= 1.0e-8) return ls;
    int m = R.g_tris[li].w;
    float f = lamp_factor(m, ls.o, wi);
    if (f <= 0.0) return ls;
    ls.wi = wi;
    ls.dist = dist;
    ls.m = m;
    ls.f = f;
    ls.tri = li;
    ls.pdf = sa > 0.0 ? lpick.pmf * scale / sa : lpick.pmf * scale / R.g_tri_area[li] * dist * dist / cos_l;
    return ls;
}

float3 lamp_le(LampSample ls)
{
    if (ls.m == -2) return env_map_rgb(ls.wi);
    if (ls.m < 0) return R.g_lamps[0].sun_rgb.xyz;
    return R.g_mat_emit[ls.m].xyz * ls.f;
}

int lamp_lg(int m)
{
    if (m == -2) return R.g_lamps[0].env_lg;
    if (m == -3) return -1;  // glowing gas
    if (m < 0) return R.g_lamps[0].sun_lg;
    return R.g_mat_info[m].x;
}

// MIS weight of a BSDF ray that reached the sun (power heuristic against its NEE pdf)
float sun_mis(int bounce, float pdf_bsdf)
{
    if (bounce == 0) return 1.0;
    LampInfo la = R.g_lamps[0];
    float pl = (1.0 - env_pick()) * la.p_sun * la.sun_rgb.w;
    return pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pl * pl);
}

// MIS weight of a BSDF ray that escaped to the HDRI along d (power heuristic against its NEE pdf)
float env_mis(int bounce, float pdf_bsdf, float3 d)
{
    if (bounce == 0) return 1.0;
    float pl = env_pick() * env_map_pdf(d);
    return pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pl * pl);
}

// The NEE pdf (solid angle) of reaching emissive triangle li from o with the BSDF ray (render.py's pdf_l)
float tri_light_pdf(float3 o, float3 n_prev, int li, float t, float cos_l)
{
    LampInfo la = R.g_lamps[0];
    float pick = (1.0 - env_pick()) * (1.0 - la.p_sun * float(la.sun_on)) * light_pmf(o, n_prev, li, la.n_lights);
    float sa = tri_solid_angle(li, o);
    if (sa > 0.0) return pick / sa;
    return pick / R.g_tri_area[li] * t * t / max(cos_l, 1.0e-8);
}

// The part sp.x..sp.y of the ray o + t d inside spot m's cone (convex, so one interval; x >= y: none). Other lamps: sp.
// Equiangular fog samples (film.slang) then fall only where the spot shines.
bool in_spot(float3 apex, float3 axis, float c, float3 p)
{
    float3 v = p - apex;
    float l = length(v);
    return l > 0.0 && dot(v, axis) > c * l;
}

float2 spot_clip(int m, float3 o, float3 d, float2 sp, float radius)
{
    float4 a = R.g_spot_a[m];
    if (a.w < -1.5) return sp;
    float3 ax = a.xyz;
    float c = a.w;
    // light leaves every point of the lamp's sphere within the cone's half angle of the axis: all of it lies in the cone
    // with the same angle from an apex radius / sin(half angle) behind the centre (Cycles' spot_light_valid_ray_segment)
    float3 apex = R.g_spot_b[m].xyz - ax * (radius / max(sqrt(max(1.0 - c * c, 0.0)), 1.0e-4));
    float3 co = o - apex;
    float da = dot(d, ax);
    float ca = dot(co, ax);
    float qa = da * da - c * c;
    float qb = 2.0 * (da * ca - c * c * dot(d, co));
    float qc = ca * ca - c * c * dot(co, co);
    float r[4];
    int n = 0;
    r[n++] = sp.x;
    if (abs(qa) > 1.0e-12)
    {
        float disc = qb * qb - 4.0 * qa * qc;
        if (disc >= 0.0)
        {
            float s = sqrt(disc);
            float t1 = (-qb - s) / (2.0 * qa);
            float t2 = (-qb + s) / (2.0 * qa);
            if (t1 > t2) { float tt = t1; t1 = t2; t2 = tt; }
            if (t1 > sp.x && t1 < sp.y) r[n++] = t1;
            if (t2 > sp.x && t2 < sp.y) r[n++] = t2;
        }
    }
    else if (abs(qb) > 1.0e-12)
    {
        float t1 = -qc / qb;
        if (t1 > sp.x && t1 < sp.y) r[n++] = t1;
    }
    r[n++] = sp.y;
    float lo = 1.0e30;
    float hi = -1.0e30;
    for (int k = 0; k + 1 < n; k++)
    {
        if (in_spot(apex, ax, c, o + d * (0.5 * (r[k] + r[k + 1]))))
        {
            lo = min(lo, r[k]);
            hi = max(hi, r[k + 1]);
        }
    }
    return float2(lo, hi);
}
