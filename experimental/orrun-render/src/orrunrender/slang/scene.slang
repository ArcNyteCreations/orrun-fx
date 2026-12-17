// SPDX-License-Identifier: GPL-3.0-or-later
// The film kernel's scene queries (render.py's trace / transmittance and the lamp BVH query) on hardware ray
// tracing: one TLAS holds the field instances (procedural brick boxes, instance index = field instance), the scene
// triangles (one BLAS, mask SCENE_MASK), the point/spot/area lamp triangles (mask LAMP_MASK: they neither block
// rays nor cast shadows, as Cycles' lights) and the FR6 hero instances (mask HERO_MASK, walked by scene_query's hero tasks).

import res;
import field;
import lights;

static const float RAY_EPS = 1.0e-4;

struct Hit
{
    float t;
    int kind;      // 0 miss, 1 triangle, 3 field
    int prim;      // global triangle, or field instance
    float3 normal; // triangle: its winding normal; field: shading (smooth) normal, outward
    int fb;        // field: brick row, brick-cell coords, local normal, geometric world normal
    float3 fp;
    float3 fn;
    float3 fg;
};

Hit hit_from_field(FieldHit fh)
{
    Hit h;
    h.t = fh.t;
    h.kind = 3;
    h.prim = fh.inst;
    h.normal = fh.normal;
    h.fb = fh.b;
    h.fp = fh.p;
    h.fn = fh.nl;
    h.fg = fh.ng;
    return h;
}

Hit hit_none(float tmax)
{
    Hit h;
    h.t = tmax;
    h.kind = 0;
    h.prim = -1;
    h.normal = float3(0.0, 0.0, 1.0);
    h.fb = -1;
    h.fp = float3(0.0);
    h.fn = float3(0.0, 0.0, 1.0);
    h.fg = float3(0.0, 0.0, 1.0);
    return h;
}

// render.py's trace (shadow = 0: nearest hit in (t_min, tmax)) and transmittance (shadow = 1: any hit; kind != 0 means
// blocked). The driver inlines every call site, and a brick walk is large, so this has ONE ray query and ONE brick
// walk for all of its parts, run as tasks: task 0 is the scene (triangles + plain field instances, cut around the
// heroes' cover boxes); then per hero h three tasks: band in (blended march), core (h's own walk, hero mask), band out.
Hit scene_query(float3 o, float3 d, float t_min, float tmax, int shadow)
{
    Hit h = hit_none(tmax);
    bool heroes = R.g_n_hero > 0;
    HeroSpans hs;
    hs.n = 0;
    if (heroes) hs = hero_spans(o, d, t_min, tmax);
    int nh = heroes ? min(R.g_n_hero, MAX_HEROES) : 0;
    FieldHit fh = field_miss(tmax);
    float ta = 0.0, ca = 0.0, cb = 0.0, tb = 0.0;
    uint flags = shadow == 1 ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE;
    for (int task = 0; task < 1 + 3 * nh; task++)
    {
        int j = (task - 1) % 3;
        int hh = task > 0 ? R.g_heroes[(task - 1) / 3] : -1;
        float a = t_min;
        float b = tmax;
        if (task == 1) fh = field_miss(h.t);  // heroes only matter in front of the scene's hit
        if (task > 0)
        {
            if (j == 0)
            {
                InstInfo ii = R.g_inst[hh];
                HeroInfo hi = R.g_hero[hh];
                float2 sp = box_span(ii, hi.clo.xyz, hi.chi.xyz, o, d);
                ta = max(sp.x, t_min);
                tb = min(sp.y, fh.t);
                float3 bd = float3(hi.clo.w);
                float2 cs = box_span(ii, hi.clo.xyz + bd, hi.chi.xyz - bd, o, d);
                ca = max(cs.x, ta);
                cb = min(cs.y, tb);
                if (ca >= cb)  // the ray stays in the band
                {
                    ca = tb;
                    cb = tb;
                }
                if (ta >= tb)
                {
                    task += 2;
                    continue;
                }
            }
            a = j == 0 ? ta : (j == 1 ? ca : cb);
            b = j == 0 ? ca : (j == 1 ? cb : tb);
            if (j != 1)
            {
                fh = band_march(fh, hh, o, d, a, b);
                if (shadow == 1 && fh.inst >= 0) break;
                continue;
            }
            b = min(b, fh.t);
            if (b <= a) continue;
        }
        RayDesc ray;
        ray.Origin = o;
        ray.Direction = d;
        ray.TMin = task == 0 ? 0.0 : max(a, 0.0);
        ray.TMax = b;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(R.g_tlas, flags, task == 0 ? SCENE_MASK : HERO_MASK, ray);
        HeroSpans hq = hs;
        if (task > 0) hq.n = 0;
        BrickHit best = brick_none();
        int best_b = -1;
        int best_i = -1;
        float best_t = b;
        bool hit = false;
        while (q.Proceed())
        {
            if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
            {
                int inst = int(q.CandidateInstanceIndex());
                if (task > 0 && inst != hh) continue;
                float cur = q.CommittedStatus() != COMMITTED_NOTHING ? q.CommittedRayT() : b;
                int bb;
                BrickHit bh = brick_candidate_cut(inst, q.CandidatePrimitiveIndex(), q.CandidateObjectRayOrigin(),
                                                  q.CandidateObjectRayDirection(), a, cur, hq, bb);
                if (bh.t >= 0.0 && bh.t < cur)
                {
                    best_t = bh.t;
                    best_i = inst;
                    best_b = bb;
                    best = bh;
                    q.CommitProceduralPrimitiveHit(bh.t);
                    if (shadow == 1)
                    {
                        hit = true;
                        break;
                    }
                }
            }
        }
        if (shadow == 1)
        {
            if (hit || q.CommittedStatus() != COMMITTED_NOTHING)
            {
                h.kind = 3;
                break;
            }
            continue;
        }
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            h.t = q.CommittedRayT();
            h.kind = 1;
            h.prim = int(q.CommittedPrimitiveIndex());
            h.normal = tri_normal(h.prim);
        }
        else if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT && best_b >= 0 && best_t < fh.t)
        {
            FieldHit r = field_miss(best_t);
            r.t = best_t;
            r.inst = best_i;
            r = field_finish(r, best, best_b, d);
            if (task == 0) h = hit_from_field(r);
            else fh = r;
        }
    }
    if (shadow == 0 && fh.inst >= 0) h = hit_from_field(fh);
    if (shadow == 1 && fh.inst >= 0) h.kind = 3;  // a hero's band blocks the shadow ray too (band_march broke out)
    return h;
}

// Nearest hit before tmax. ``leaving`` = 1 (subsurface walks): a field crossing counts however close it is (the walk's
// steps can be far below RAY_EPS in fine media), as render.py's trace.
Hit scene_trace(float3 o, float3 d, float tmax, int leaving)
{
    return scene_query(o, d, leaving == 1 ? 0.0 : RAY_EPS, tmax, 0);
}

// render.py's transmittance without splats: 0 if a triangle or a field surface lies within (0, dist)
float transmittance(float3 o, float3 d, float dist)
{
    return scene_query(o, d, RAY_EPS, dist, 1).kind == 0 ? 1.0 : 0.0;
}

struct LampHit
{
    int ok;
    float t;
    int prim;     // global triangle
    float3 normal;
};

// The nearest point/spot/area lamp triangle in (0, tl) (render.py: wp.mesh_query_ray on the lamp mesh)
LampHit lamp_query(float3 o, float3 d, float tl)
{
    LampHit lh;
    lh.ok = 0;
    lh.t = tl;
    lh.prim = -1;
    lh.normal = float3(0.0, 0.0, 1.0);
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = tl;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_tlas, RAY_FLAG_NONE, LAMP_MASK, ray);
    while (q.Proceed())
    {
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        lh.ok = 1;
        lh.t = q.CommittedRayT();
        lh.prim = int(q.CommittedPrimitiveIndex()) + R.g_lamps[0].lamp_base;
        lh.normal = tri_normal(lh.prim);
    }
    return lh;
}

// render.py field_normals (FR3): leave on the side of the surface hit; shade with the smooth or tile normal
struct FieldNormals
{
    float3 ng;
    float3 n;
};

FieldNormals field_normals(float3 fg, float3 normal, FieldShade fs, float3 d)
{
    FieldNormals r;
    bool flip = dot(fg, d) > 0.0;
    r.ng = flip ? -fg : fg;
    float3 ns = fs.ok == 1 ? fs.n : normal;
    if (flip) ns = -ns;
    r.n = valid_shading_normal(r.ng, -d, ns);
    return r;
}
