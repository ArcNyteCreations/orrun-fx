// SPDX-License-Identifier: GPL-3.0-or-later
// The film kernel's scene queries (render.py's trace / transmittance and the lamp BVH query) on hardware ray
// tracing: one TLAS holds the field instances (procedural brick boxes, instance index = field instance), the scene
// triangles (one BLAS, mask SCENE_MASK), the point/spot/area lamp triangles (mask LAMP_MASK: they neither block
// rays nor cast shadows, as Cycles' lights) and the FR6 hero instances (mask HERO_MASK, walked by scene_query's hero tasks).

import res;
import field;
import lights;
import strands;

// Link-time switches (FilmRenderer.scene_constants exports true for scenes that have them): the driver inlines every
// call site, so a scene without hair or posed bodies must not carry their ray queries (as field.slang FIELD_RELIEF).
extern static const bool SCENE_HAIR = false;    // FR8 strands, R.g_hair_tlas
// Film v2: false = a scene without brick fields or posed bodies (meshes only): their marching and shading code is
// left out of the program (a smaller kernel; film shading is register-bound)
extern static const bool SCENE_FIELDS = true;
extern static const bool SCENE_SHELLS = false;  // FR9 posed bodies, R.g_shell_tlas -> rest world under MASK_SHELL

// FR8: what the next scene_query sees of the hair: -2 none (subsurface walks, guides), -1 all of it, k >= 0 all but
// piece k (the ray leaves that fibre from exactly its surface; pass t_min 0 then, as render.py's strand_skip)
static int g_hair_skip = -2;

static const float RAY_EPS = 1.0e-4;

struct Hit
{
    float t;
    int kind;      // 0 miss, 1 triangle, 3 field, 4 strand (FR8)
    int prim;      // global triangle, field instance, or strand piece
    float3 normal; // triangle: its winding normal; field: shading (smooth) normal, outward; strand: outward
    int fb;        // field: brick row, brick-cell coords, local normal, geometric world normal
    float3 fp;     // (strand: x = the fibre's radius there)
    float3 fn;     // (strand: the curve's unit tangent)
    float3 fg;
    float eps;     // FR8: how far new rays leave the surface: RAY_EPS, a fine field's offset, 0 on a strand
    float3x3 fm;   // FR9: a field hit's local -> world normal map (carries a posed shell's blended map)
    int tet;       // FR9: the posed shell tet the field hit came through (-1: none)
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
    h.eps = min(RAY_EPS, R.g_inst[fh.inst].eps);
    h.fm = fh.nm;
    h.tet = fh.tet;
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
    h.eps = RAY_EPS;
    h.fm = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    h.tet = -1;
    return h;
}

// render.py's trace (shadow = 0: nearest hit in (t_min, tmax)) and transmittance (shadow = 1: any hit; kind != 0 means
// blocked). The driver inlines every call site, and a brick walk is large, so this has ONE ray query and ONE brick
// walk for all of its parts, run as tasks: task 0 is the scene (triangles + plain field instances, cut around the
// heroes' cover boxes); then per hero h three tasks: band in (blended march), core (h's own walk, hero mask), band out.
// Film v3 (docs/plans/film-v3.md): scenes of triangle meshes only can trace through the ray-tracing pipeline's own
// TraceRay instead of an inline ray query, so the GPU can reorder threads by the hit (Shader Execution Reordering,
// NVIDIA's measured 2-2.8x on divergent scenes). FILM_TRACE: 0 = ray query (default), 1 = TraceRay (closest-hit
// film_ch fills TriPayload), 2 = HitObject::TraceRay + ReorderThread(hit), 3 = + a path-state hint (g_reorder_hint).
extern static const int FILM_TRACE = 0;  // link-time (film.py scene_constants): one module for every renderer
struct TriPayload
{
    float t;
    int prim;
};
static uint g_reorder_hint = 0;  // FILM_TRACE 3: set by film.slang before each trace (path state, 2 bits)

Hit scene_query(float3 o, float3 d, float t_min, float tmax, int shadow)
{
    if (FILM_TRACE > 0 && !SCENE_FIELDS && !SCENE_SHELLS && !SCENE_HAIR && R.g_mo_inst < 0)  // triangles only
    {
        Hit th = hit_none(tmax);
        RayDesc tr;
        tr.Origin = o;
        tr.Direction = d;
        tr.TMin = 0.0;  // as the ray query's scene task
        tr.TMax = tmax;
        TriPayload pl;
        pl.t = tmax;
        pl.prim = -1;
        uint tflags = shadow == 1 ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE;
        __stage_switch  // TraceRay / HitObject exist in ray-tracing stages only; compute kernels sharing this module
        {               // never take this branch (FILM_TRACE stays 0 for them)
        case raygen:
            if (FILM_TRACE == 1)
                TraceRay(R.g_tlas, tflags, SCENE_MASK | MOTRI_MASK, 0, 1, 0, tr, pl);
            else
            {
                HitObject ho = HitObject::TraceRay(R.g_tlas, tflags, SCENE_MASK | MOTRI_MASK, 0, 1, 0, tr, pl);
                if (FILM_TRACE == 2)
                    ReorderThread(ho);
                else
                    ReorderThread(ho, g_reorder_hint, 2);
                if (ho.IsHit())
                {
                    pl.t = ho.GetRayDesc().TMax;
                    pl.prim = int(ho.GetPrimitiveIndex());
                }
            }
            break;
        default:
            break;
        }
        if (pl.prim >= 0)
        {
            th.t = pl.t;
            th.kind = shadow == 1 ? 3 : 1;
            th.prim = pl.prim;
            th.normal = tri_normal(pl.prim);
        }
        return th;
    }
    Hit h = hit_none(tmax);
    bool heroes = SCENE_FIELDS && R.g_n_hero > 0;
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
                InstInfo ii = inst_at(hh);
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
        q.TraceRayInline(R.g_tlas, flags, task == 0 ? (SCENE_MASK | MOTRI_MASK) : HERO_MASK, ray);
        HeroSpans hq = hs;
        if (task > 0) hq.n = 0;
        BrickHit best = brick_none();
        int best_b = -1;
        int best_i = -1;
        int best_tri = -1;  // motion blur: a moving mesh triangle committed (its procedural box)
        float best_t = b;
        bool hit = false;
        while (q.Proceed())
        {
            if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
            {
                int inst = int(q.CandidateInstanceIndex());
                float cur = q.CommittedStatus() != COMMITTED_NOTHING ? q.CommittedRayT() : b;
                if (inst == R.g_mo_inst)  // a moving mesh triangle: met where its vertices are at the path's moment
                {
                    int tri = R.g_mo_tri[int(q.CandidatePrimitiveIndex())];
                    float tt = tri_hit(tri, o, d);
                    if (tt > t_min && tt < cur)
                    {
                        best_t = tt;
                        best_tri = tri;
                        best_b = -1;
                        q.CommitProceduralPrimitiveHit(tt);
                        if (shadow == 1)
                        {
                            hit = true;
                            break;
                        }
                    }
                    continue;
                }
                if (!SCENE_FIELDS || (task > 0 && inst != hh)) continue;
                int bb;
                float ai = task == 0 ? inst_tmin(inst, a) : a;  // FR8: a fine store's own surface starts closer
                float3 co = q.CandidateObjectRayOrigin();
                float3 cd = q.CandidateObjectRayDirection();
                inst_ray(inst, co, cd);  // a moving instance: the ray at the path's moment (motion blur)
                BrickHit bh = brick_candidate_cut(inst, q.CandidatePrimitiveIndex(), co, cd, ai, cur, hq, bb);
                if (bh.t >= 0.0 && bh.t < cur)
                {
                    best_t = bh.t;
                    best_i = inst;
                    best_b = bb;
                    best_tri = -1;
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
        else if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT && best_tri >= 0)
        {
            h.t = best_t;
            h.kind = 1;
            h.prim = best_tri;
            h.normal = tri_normal(best_tri);
        }
        else if (SCENE_FIELDS && q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT && best_b >= 0 && best_t < fh.t)
        {
            FieldHit r = field_miss(best_t);
            r.t = best_t;
            r.inst = best_i;
            r = field_finish(r, best, best_b, d);
            if (task == 0) h = hit_from_field(r);
            else fh = r;
        }
    }
    if (shadow == 1 && fh.inst >= 0) h.kind = 3;  // a hero's band blocks the shadow ray too (band_march broke out)
    // FR9: posed bodies, through their shells' tets (one walk for path and shadow rays: one call site)
    if (SCENE_SHELLS && R.g_n_shells > 0 && (shadow == 0 || h.kind == 0))
    {
        float tc = fh.inst >= 0 ? fh.t : h.t;
        FieldHit sf = shell_trace(field_miss(tc), o, d, t_min);
        if (sf.inst >= 0 && sf.t < tc)
        {
            if (shadow == 1) h.kind = 3;
            else fh = sf;
        }
    }
    if (SCENE_FIELDS && shadow == 0 && fh.inst >= 0) h = hit_from_field(fh);
    // FR8: strands (hair as round-cone pieces, their own TLAS); only entering hits count
    if (SCENE_HAIR && g_hair_skip >= -1 && R.g_n_pieces > 0)
    {
        if (shadow == 1)
        {
            if (h.kind == 0 && strand_blocks(o, d, tmax, g_hair_skip)) h.kind = 4;
        }
        else
        {
            StrandHit sh = strand_trace(o, d, h.t, g_hair_skip);
            if (sh.seg >= 0)
            {
                h = hit_none(sh.t);
                h.kind = 4;
                h.prim = sh.seg;
                h.normal = sh.normal;
                h.fn = sh.tangent;
                h.fp = float3(sh.radius, 0.0, 0.0);
                h.eps = 0.0;
            }
        }
    }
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
