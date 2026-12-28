// SPDX-License-Identifier: GPL-3.0-or-later
// The FR1 path tracer core of Orrastra Render (experimental/orrun-render/src/orrunrender/render.py, render_kernel)
// in Slang, for scenes of field instances under a sun and a constant sky: pinhole camera with the padded,
// Owen-scrambled Sobol sampler, sun next-event estimation with MIS, Principled BSDF v2 or Lambert, FR2/FR3 tiles,
// Russian roulette from bounce 3, accumulation. One source for Vulkan (SPIR-V) and D3D12 (DXIL).
//
// FR8: strands (strands.slang) with the Huang hair BSDF (hair.slang), hit kind 4, as render.py's HAIR path.
//
// Not ported (not in an FR1 scene): meshes and emissive triangles, point/spot/area lamps, splats,
// subsurface, render passes, the FR4 light cache, spectral mode. The Python side refuses scenes that use them.

import res;
import field;
import ground;
import principled;
import sampler;
import rt;
import strands;
import hair;
import lights;
import restir;
import diffusion;
import night;

static const float RAY_EPS = 1.0e-4;

// Link-time switches for one still picture (SlangRenderer(still=True), renderer.py still_switches): false leaves the
// code out of the program. The driver inlines every call site, and on a PC without a GPU (lavapipe) one thread then
// compiles all of it before the first sample. Each guards a run-time test that is false for the same scene, so the
// picture is the same. Default true: the viewport's program covers any scene.
extern static const bool PT_LIVE = true;       // the viewport's frame (RT: G-buffer, light cache, ReSTIR)
extern static const bool PT_STRANDS = true;    // some strand piece (R.g_n_pieces)
extern static const bool PT_PRINCIPLED = true; // some Principled material (R.g_mat_pidx)
extern static const bool PT_SSS = true;        // some subsurface or skin material (R.g_mat_sss, R.g_mat_skb)
extern static const bool PT_NIGHT = true;      // a night sky (R.g_night)
extern static const bool PT_THIN = true;       // some thin-walled glass (R.g_thin)

struct Frame
{
    float4 cam_pos;    // w: tan(fov / 2)
    float4 cam_right;
    float4 cam_up;
    float4 cam_fwd;
    float4 env;
    float4 sun_dir;    // w: cos of the half angle
    float4 sun_rgb;    // w: pdf (1 / solid angle)
    int width;
    int height;
    int max_bounces;
    int sample0;
    int n_samples;
    int seed;
    int sun_on;
    float p_sun;
    float4 prev_pos;   // the previous frame's camera (ReSTIR temporal reuse; w: tan(fov / 2))
    float4 prev_right;
    float4 prev_up;
    float4 prev_fwd;
    int has_prev;
};

uniform ConstantBuffer<Frame> g_frame;

// --- lights: the sun (render.py: sample_cone, sample_lamp's sun branch, sun_mis) and, with lights.slang, the
// emissive triangles (scene meshes and the point/spot/area lamps as one-sided meshes: Scene.with_lamp_geometry)
// down the light tree. With no emissive triangle, NEE always picks the sun (p_sun = 1), as the FR1 core always did.

// The sun's cone sampled with chance p of picking it (pdf includes p)
LampSample sun_dir_sample(float2 u, float3 origin, float3 back, float3 n_side, float p)
{
    LampSample ls;
    ls.o = origin;
    ls.wi = float3(0.0, 0.0, 1.0);
    ls.dist = 0.0;
    ls.pdf = 0.0;
    ls.m = -1;
    ls.f = 1.0;
    ls.tri = -1;
    if (g_frame.sun_on == 0) return ls;
    float3 wi = sample_cone(g_frame.sun_dir.xyz, g_frame.sun_dir.w, u.x, u.y);
    if (dot(wi, n_side) < 0.0) ls.o = back;
    ls.wi = wi;
    ls.dist = 1.0e20;
    ls.pdf = p * g_frame.sun_rgb.w;
    return ls;
}

// One next-event sample: the sun (chance p_sun) or an emissive triangle picked at (origin, n_pick).
LampSample sample_light(float4 ul, float3 origin, float3 back, float3 n_side, float3 n_pick)
{
    float ps = g_frame.sun_on != 0 ? g_frame.p_sun : 0.0;
    LampSample ls;
    if (ul.z < ps)
        ls = sun_dir_sample(ul.xy, origin, back, n_side, ps);
    else
        ls = sample_tri_light(ul.xy, min((ul.z - ps) / (1.0 - ps), 0.99999994), 1.0 - ps, origin, back, n_side, n_pick);
    return ls;
}

float3 light_le(LampSample ls)
{
    if (ls.m < 0) return g_frame.sun_rgb.xyz;
    return R.g_mat_emit[ls.m].xyz * ls.f;
}

// p: the chance the last vertex's NEE picked the sun
float rt_sun_mis(int bounce, float pdf_bsdf, float p)
{
    if (bounce == 0) return 1.0;
    float pl = p * g_frame.sun_rgb.w;
    return pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pl * pl);
}

// MIS weight of a BSDF ray that reached emissive triangle li (power heuristic against its NEE pdf)
float tri_mis(float3 o, float3 n_prev, int li, float t, float cos_l, float pdf_bsdf)
{
    float ps = g_frame.sun_on != 0 ? g_frame.p_sun : 0.0;
    float pl = (1.0 - ps) * light_pmf(o, n_prev, li, R.g_lamps[0].n_lights) / R.g_tri_area[li] * t * t / max(cos_l, 1.0e-8);
    return pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pl * pl);
}

// skip: the strand piece the ray leaves (-1: none); such rays start exactly on the fibre, with no offset
static const float THIN_STEP = 1.0e-5;  // past a thin surface before the ray goes on (scene units), as film mode
static const int THIN_MAX = 4;          // thin walls a shadow ray passes (a tank: two panes and a lid)
static const int THIN_PATH_MAX = 8;     // thin walls a path passes without spending a bounce

// OpenPBR thin_walled (film.slang thin_pass): what a thin transmissive mesh triangle hit along d lets straight
// through (transmission x (1 - Fresnel) x base colour); 0 for every other surface.
float3 thin_pass(int tri, int cp, float3 d)
{
    if (R.g_thin == 0 || tri < 0) return float3(0.0);
    int m = R.g_tris[tri].w;
    int pid = R.g_mat_pidx[m];
    if (pid < 0) return float3(0.0);
    PMat pm = R.g_pmats[pid];
    if (pm.thin == 0.0 || pm.transmission <= 0.0) return float3(0.0);
    float f = fresnel_dielectric(abs(dot(copy_normal(tri, cp), d)), max(pm.ior, 1.0e-5)).x;
    return R.g_mat_albedo[m].xyz * (sat(pm.transmission) * (1.0 - f));
}

float transmittance(float3 o, float3 d, float dist, int skip)
{
    float tmin = skip >= 0 ? 0.0 : RAY_EPS;
    if (!PT_THIN || R.g_thin == 0)
    {
        if (field_occluded(o, d, tmin, dist)) return 0.0;
        return PT_STRANDS && strand_blocks(o, d, dist, skip) ? 0.0 : 1.0;
    }
    // thin walls let light through, tinted (as film mode's shadow rays): nearest hits, one after another. A fixed
    // trip count (lavapipe: no data-dependent loop exits with diverged lanes)
    float tr = 1.0;
    bool open = true;
    float back = 0.0;
    for (int i = 0; i < THIN_MAX; i++)
    {
        if (open)
        {
            FieldHit fh = field_trace(o, d, tmin, dist, back);
            if (fh.inst < 0 && fh.tri < 0) open = false;
            else
            {
                float3 tp = fh.tri >= 0 && fh.t < dist ? thin_pass(fh.tri, fh.cp, d) : float3(0.0);
                tr *= (tp.x + tp.y + tp.z) / 3.0;
                // past it by moving the origin: triangles ignore tmin (field_plain's RayDesc.TMin is 0)
                o = o + d * (fh.t + THIN_STEP);
                dist -= fh.t + THIN_STEP;
                tmin = 0.0;
                back = THIN_STEP;
                if (tr <= 0.0) open = false;
            }
        }
    }
    if (open || tr <= 0.0) return 0.0;  // more walls than THIN_MAX: blocked
    return PT_STRANDS && strand_blocks(o, d, dist, skip) ? 0.0 : tr;
}

// render.py's trace() for fields, mesh triangles and strands: kind 0 miss, 1 triangle, 3 field, 4 strand.
// back: the ray goes on that far past a thin wall, and what the wall touches is still met (field_trace).
// lamps = 1: also the nearest point/spot/area lamp triangle the ray crosses before its hit (lamp, -1 none)
struct Hit
{
    int kind;
    float t;
    float eps;    // how far new rays leave the surface: RAY_EPS, a fine field's 0.05 cell, 0 on a strand
    FieldHit fh;
    StrandHit sh;
    int lamp;     // global triangle row of the lamp crossed (-1: none) ...
    float lamp_t; // ... at this distance
};

Hit trace(float3 o, float3 d, int skip, int lamps = 0, float back = 0.0)
{
    Hit h;
    s_see_lamps = lamps;
    h.fh = field_trace(o, d, skip >= 0 || back > 0.0 ? 0.0 : RAY_EPS, 1.0e30, back);
    s_see_lamps = 0;
    h.kind = h.fh.inst >= 0 ? 3 : (h.fh.tri >= 0 ? 1 : 0);
    h.t = h.fh.t;
    h.eps = h.kind == 3 ? min(RAY_EPS, R.g_inst[h.fh.inst].eps) : RAY_EPS;
    h.sh.seg = -1;
    if (PT_STRANDS)
    {
        h.sh = strand_trace(o, d, h.t, skip);
        if (h.sh.seg >= 0)
        {
            h.kind = 4;
            h.t = h.sh.t;
            h.eps = 0.0;
        }
    }
    h.lamp = -1;
    h.lamp_t = h.t;
    if (lamps == 1 && s_lamp_prim >= 0 && (h.kind == 0 || s_lamp_t < h.t))
    {
        h.lamp = s_lamp_prim + R.g_lamps[0].lamp_base;
        h.lamp_t = s_lamp_t;
    }
    return h;
}

// Direct light from emissive triangles and lamps at a Lambert point (irradiance / pi, cos-weighted, shadowed):
// one light-tree sample, all of its weight (the caller's path ends there, so no BSDF ray can meet the light).
float3 tri_direct(float4 ul, float3 origin, float3 n)
{
    float3 c = float3(0.0);
    if (R.g_lamps[0].n_lights == 0) return c;
    LampSample ls = sample_tri_light(ul.xy, ul.w, 1.0, origin, origin, float3(0.0), n);
    float cos_x = dot(n, ls.wi);
    if (ls.pdf > 0.0 && cos_x > 0.0)
    {
        float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1);
        c = light_le(ls) * (cos_x / PI * tr / ls.pdf);
    }
    return c;
}

// --- ReSTIR DI at the camera hit (restir.slang) -------------------------------------------------------------------
float3 rs_project(float3 x)
{
    Frame fr = g_frame;
    float3 v = x - fr.prev_pos.xyz;
    float z = dot(v, fr.prev_fwd.xyz);
    if (z <= 0.0) return float3(0.0, 0.0, -1.0);
    float aspect = float(fr.height) / float(fr.width);
    float sx = dot(v, fr.prev_right.xyz) / (z * fr.prev_pos.w);
    float sy = dot(v, fr.prev_up.xyz) / (z * fr.prev_pos.w * aspect);
    return float3((sx + 1.0) * 0.5 * float(fr.width), (1.0 - sy) * 0.5 * float(fr.height), z);
}

// Initial candidates (light tree), visibility of the one kept, and last frame's final reservoir at the reprojected
// pixel: this frame's reservoir of pixel pix, for restir_spatial. Also the surface it needs (gb_mat, gb_ng).
void restir_pixel(int pix, RsSurf sf, float3 ng, float eps, int m, float rough, float metal, int back, inout uint rng)
{
    RT.gb_mat[pix] = float4(float(m), rough, metal, float(back));
    RT.gb_ng[pix] = float4(ng, eps);
    float3 origin = sf.x + ng * eps;
    float3 npick = R.g_pmats[max(sf.pid, 0)].transmission > 0.0 && sf.pid >= 0 ? float3(0.0) : sf.n;
    RsBuild b = rs_empty();
    for (int k = 0; k < RS_CANDIDATES; k++)
    {
        float2 uxy = float2(randf(rng), randf(rng));
        LampSample ls = sample_tri_light(uxy, randf(rng), 1.0, origin, origin, float3(0.0), npick);
        float u = randf(rng);
        if (ls.pdf > 0.0)
        {
            float3 y = origin + ls.wi * ls.dist;
            float p = rs_lum(rs_contrib(sf, y, ls.tri));
            // source pdf in area measure: pdf_sa cos_l / d^2
            float3 a = tri_v(ls.tri, 0);
            float cos_l = abs(dot(normalize(cross(tri_v(ls.tri, 1) - a, tri_v(ls.tri, 2) - a)), ls.wi));
            float pa = ls.pdf * cos_l / (ls.dist * ls.dist);
            b = rs_add(b, y, ls.tri, pa > 0.0 ? p / pa : 0.0, p, 1.0, u);
        }
        else
            b = rs_add(b, float3(0.0), -1, 0.0, 0.0, 1.0, u);
    }
    float W = rs_W(b);
    if (W > 0.0)  // visibility reuse: an occluded sample stays, worth nothing
    {
        float3 v = b.y - origin;
        float dist = length(v);
        if (transmittance(origin, v / dist, dist * (1.0 - 1.0e-4), -1) <= 0.0) W = 0.0;
    }
    // temporal reuse: the previous frame's final reservoir where this point was
    if (g_frame.has_prev != 0)
    {
        float3 pp = rs_project(sf.x);
        int px = int(floor(pp.x));
        int py = int(floor(pp.y));
        if (pp.z > 0.0 && px >= 0 && py >= 0 && px < g_frame.width && py < g_frame.height)
        {
            Resv r = RT.rs_fin[py * g_frame.width + px];
            if (rs_similar(r, sf, length(sf.x - g_frame.cam_pos.xyz)))
            {
                RsBuild c = rs_empty();
                c = rs_add(c, b.y, b.li, b.p_hat * W * b.m, b.p_hat, b.m, 0.5);
                c = rs_merge(c, r, sf, RS_M_CAP * float(RS_CANDIDATES), randf(rng));
                b = c;
                W = rs_W(b);
            }
        }
    }
    RT.rs_cur[pix] = rs_pack(b, W, sf.x, sf.n);
}

// Whether the camera hit at this pixel takes its triangle / lamp light from ReSTIR
bool restir_on(int bounce, int s, int pid, float rough, float trans)
{
    return PT_LIVE && RT.on == 1 && RT.restir == 1 && bounce == 0 && s == 0 && R.g_lamps[0].n_lights > 0
           && (pid < 0 || (rough >= RS_MIN_ROUGH && trans <= 0.0));
}

// --- subsurface: diffusion to an exit point (diffusion.slang) ------------------------------------------------------
struct SssExit
{
    int ok;
    float3 y;
    float3 ng;   // outward geometric normal at y
    float3 n;    // outward shading normal at y
    float eps;
    float3 w;    // profile x albedo / pdf x crossings x boundary (Fresnel in, epidermis in and out)
};

// From camera-side hit x (outward normals n), along view wo: one probe ray of the profile, a crossing of the same
// object (field instance inst, or mesh material mat) picked among those it meets.
// wsign: +1 when the mesh's winding normal is outward at x (-1: inward)
SssExit sss_exit(float3 x, float3 n, float3 wo, Bssrdf b, int inst, int mat, float ior, float wsign, inout uint rng)
{
    SssExit ex;
    ex.ok = 0;
    ex.y = x;
    ex.ng = n;
    ex.n = n;
    ex.eps = RAY_EPS;
    ex.w = float3(0.0);
    float4 u = float4(randf(rng), randf(rng), randf(rng), randf(rng));
    Probe p = bssrdf_probe(b, x, n, u);
    float4 keep_lod = s_lod;
    s_lod = NO_LOD;  // probes see level 0
    float3 o = p.o;
    float left = p.tmax;
    int count = 0;
    FieldHit pick = field_miss(0.0);
    float3 pick_y = x;
    for (int k = 0; k < PROBE_HITS; k++)
    {
        if (left > 0.0)
        {
            FieldHit fh = field_trace(o, p.dir, 0.0, left);
            bool any = fh.inst >= 0 || fh.tri >= 0;
            bool same = (inst >= 0 && fh.inst == inst) || (mat >= 0 && fh.tri >= 0 && R.g_tris[fh.tri].w == mat);
            if (!same && inst >= 0 && fh.inst >= 0 && R.g_inst_shell[inst] >= 0 && R.g_inst_shell[fh.inst] >= 0)
            {
                int om = R.g_inst[fh.inst].mat;  // the next piece of one posed skin (ShellMap.carve)
                same = R.g_mat_skb[om].z > 0.0 && R.g_mat_skb[R.g_inst[inst].mat].z > 0.0;
            }
            float3 yk = o + p.dir * fh.t;
            if (same)
            {
                count++;
                if (randf(rng) * float(count) < 1.0)
                {
                    pick = fh;
                    pick_y = yk;
                }
            }
            float step = any ? fh.t + RAY_EPS : left;
            o = o + p.dir * step;
            left = left - step;
        }
    }
    s_lod = keep_lod;
    if (count > 0)
    {
        float3 ngy;
        float3 nsy;
        if (pick.tri >= 0)
        {
            float3 tn = copy_normal(pick.tri, pick.cp) * wsign;  // meshes: winding turned as the entry's
            ngy = tn;
            nsy = tn;
            ex.eps = RAY_EPS;
        }
        else
        {
            ngy = pick.ng;
            nsy = pick.normal;
            ex.eps = min(RAY_EPS, R.g_inst[pick.inst].eps);
        }
        float pdf = bssrdf_pdf(b, x, n, pick_y, ngy);
        if (pdf > 0.0)
        {
            float cos_in = max(dot(n, wo), 0.0);
            float eta = 1.0 / max(ior, 1.01);
            float sin2 = eta * eta * (1.0 - cos_in * cos_in);
            float cos_t = sqrt(max(1.0 - sin2, 0.0));
            ex.ok = 1;
            ex.y = pick_y;
            ex.ng = ngy;
            ex.n = dot(nsy, ngy) > 0.0 ? nsy : ngy;
            ex.w = bssrdf_eval(b, length(pick_y - x)) / pdf * float(count) * epidermis(b, cos_t);
        }
    }
    return ex;
}

// --- the path loop --------------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(64, 1, 1)]
void pt_main(uint3 tid: SV_DispatchThreadID)
{
    Frame fr = g_frame;
    int width = fr.width;
    int height = fr.height;
    int pix = int(tid.y * R.g_dispatch_w + tid.x);
    if (pix >= width * height) return;
    int px = pix % width;
    int py = pix / width;
    float aspect = float(height) / float(width);
    float tan_half = fr.cam_pos.w;
    float3 env = fr.env.xyz;
    float3 sun_rgb = fr.sun_rgb.xyz;
    float3 total = float3(0.0);
    for (int s = 0; s < fr.n_samples; s++)
    {
        uint rng = rand_init(uint(fr.seed), uint((fr.sample0 + s) * width * height + pix));
        int si = fr.sample0 + s;
        float4 cs = sample4(si, stream_seed(pix, fr.seed, 0));
        float sx = (float(px) + cs.x) / float(width) * 2.0 - 1.0;
        float sy = 1.0 - (float(py) + cs.y) / float(height) * 2.0;
        float3 d = normalize(fr.cam_fwd.xyz + fr.cam_right.xyz * (sx * tan_half) + fr.cam_up.xyz * (sy * tan_half * aspect));
        float3 o = fr.cam_pos.xyz;
        // FR5: the viewport's camera rays trace the brick level that matches their footprint (dithered)
        s_lod = NO_LOD;
        if (PT_LIVE && RT.on == 1 && R.g_lod == 1 && RT.lod_spread > 0.0) s_lod = float4(0.0, RT.lod_spread, randf(rng), -1.0);
        float3 beta = float3(1.0);
        float3 radiance = float3(0.0);
        float pdf_bsdf = 0.0;
        int skip = -1;
        float3 n_prev = float3(0.0);  // the normal the last vertex picked lights with (MIS of lamps the BSDF ray meets)
        float ps_now = fr.sun_on != 0 ? fr.p_sun : 0.0;
        float p_sun_prev = ps_now;    // the chance the last vertex's NEE picked the sun
        bool tri_off = false;         // the last vertex left triangle and lamp light to ReSTIR (no MIS share here)
        if (PT_LIVE && s == 0 && RT.on == 1 && RT.restir == 1)
        {
            RT.gb_mat[pix] = float4(-1.0);
            RT.rs_cur[pix] = rs_none();
        }
        int thin_n = 0;  // thin walls passed straight (no bounce spent)
        bool passed = false;  // this ray goes on past a thin wall: MIS still from the vertex before it
        float3 o_v = o;  // that vertex, and how far the ray has come from it
        float t_v = 0.0;
        for (int bounce = 0; bounce < fr.max_bounces + 2; bounce++)
        {
            if (!passed)
            {
                o_v = o;
                t_v = 0.0;
            }
            Hit hh = trace(o, d, skip, bounce > 0 && R.g_lamps[0].n_lamp_tris > 0 ? 1 : 0, passed ? THIN_STEP : 0.0);
            passed = false;
            FieldHit h = hh.fh;
            rng = rand_pcg(rng);  // render.py's trace() takes wp.randi(rng) (splat coverage): keep the streams aligned
            float4 ul = sample4(si, stream_seed(pix, fr.seed, 1 + 2 * bounce + 64 * thin_n));
            float4 ub = sample4(si, stream_seed(pix, fr.seed, 2 + 2 * bounce + 64 * thin_n));
            if (hh.lamp >= 0)  // a point/spot/area lamp crossed on the way (not by camera rays, as film mode)
            {
                float3 ln = tri_normal(hh.lamp);
                if (dot(ln, d) < 0.0)
                {
                    int lm = R.g_tris[hh.lamp].w;
                    bool moon = PT_NIGHT && pdf_bsdf > 10.0 && t_v + hh.lamp_t > 5.0e5 && R.g_night[0].w > 0.0;  // as film.slang
                    if (!tri_off && !moon)
                        radiance += beta * R.g_mat_emit[lm].xyz * lamp_factor(lm, o_v, d)
                                    * tri_mis(o_v, n_prev, hh.lamp, t_v + hh.lamp_t, abs(dot(ln, d)), pdf_bsdf);
                }
            }
            if (hh.kind == 0)
            {
                if (PT_LIVE && bounce == 0 && s == 0) gbuffer_write(pix, o + d * 1.0e6, float3(0.0), float3(1.0), -1);
                radiance += beta * sky_rgb(d, env);
                if (PT_NIGHT && R.g_night[0].w > 0.0 && (bounce == 0 || pdf_bsdf > 10.0))  // as film.slang
                {
                    NightRes nr = { R.g_night, R.g_night_star, R.g_night_cell, R.g_night_map };
                    radiance += beta * night_rgb(nr, d, 2.0 * fr.cam_pos.w / float(fr.width));
                }
                bool moon_lamp = false;
                if (PT_NIGHT && R.g_night[0].w > 0.0 && pdf_bsdf > 10.0)  // a mirror sees the moon itself, not its lamp
                {
                    NightRes mr = { R.g_night, R.g_night_star, R.g_night_cell, R.g_night_map };
                    moon_lamp = night_moon_lamp(mr, fr.sun_dir.xyz);
                }
                if (fr.sun_on != 0 && bounce > 0 && !moon_lamp && dot(d, fr.sun_dir.xyz) >= fr.sun_dir.w)
                    radiance += beta * sun_rgb * rt_sun_mis(bounce, pdf_bsdf, p_sun_prev);
                break;
            }
            float3 x = o + hh.t * d;
            if (FIELD_GROUND) s_gd_foot = gd_foot(bounce, hh.t, 2.0 * tan_half / float(width));  // whatever was hit: the next bounce adds to it
            if (PT_STRANDS && hh.kind == 4)
            {
                // FR8 strand: Huang 2022 near-field microfacet hair, pdf 1 for MIS as Cycles (render.py HAIR)
                if (bounce == fr.max_bounces + 1) break;
                StrandHit sh = hh.sh;
                float3 n = dot(sh.normal, d) > 0.0 ? -sh.normal : sh.normal;
                int cur_skip = sh.seg;  // rays leave a fibre from exactly its surface and skip its piece
                float cov = 1.0e9;
                if (bounce == 0) cov = hh.t * tan_half / float(width) / sh.radius;  // a pixel's width of the fibre
                int ci = R.g_st_curve[sh.seg];
                float4 hp = R.g_st_hair[ci];
                float4 hq = R.g_st_hair2[ci];
                HairFrame hf = hair_frame(sh.tangent, n, -d, cov, float4(hp.x, hp.y, hp.z, hp.x), hp.w, hq.z);
                LampSample ls = sample_light(ul, x, x, float3(0.0), float3(0.0));
                if (ls.pdf > 0.0)
                {
                    float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip);
                    if (tr > 0.0)
                    {
                        rng = rand_pcg(rng);
                        float4 fv = hair_eval(hf, ls.wi, rng);
                        float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + 1.0);
                        radiance += beta * fv.xyz * light_le(ls) * (tr * w / ls.pdf);
                    }
                }
                rng = rand_pcg(rng);
                HairSample hs = hair_sample(hf, ub, rng);
                if (hs.ok == 0) break;
                beta = beta * hs.w.xyz;
                pdf_bsdf = 1.0;
                n_prev = float3(0.0);
                p_sun_prev = ps_now;
                tri_off = false;
                if (bounce >= 3)
                {
                    float p = min(max(beta.x, max(beta.y, beta.z)), 0.95);
                    if (randf(rng) >= p) break;
                    beta = beta / p;
                }
                o = x;
                d = hs.wo;
                skip = cur_skip;
                continue;
            }
            skip = -1;
            bool tri = hh.kind == 1;
            int m;
            FieldShade fs;
            float3 ng_hit;
            float3 nsm;
            if (tri)
            {
                // a scene mesh triangle: its winding normal for shading too (film mode's meshes), no tiles
                m = R.g_tris[h.tri].w;
                fs.ok = 0;
                fs.inst = -1;
                ng_hit = copy_normal(h.tri, h.cp);
                nsm = ng_hit;
                float3 le = R.g_mat_emit[m].xyz;
                if (le.x + le.y + le.z > 0.0)
                {
                    float w = 1.0;
                    if (bounce > 0) w = tri_off ? 0.0 : tri_mis(o_v, n_prev, h.tri, t_v + hh.t, abs(dot(ng_hit, d)), pdf_bsdf);
                    radiance += beta * le * w;
                }
            }
            else
            {
                // FR5: rays after the first hit keep its footprint, and its level for that instance
                if (s_lod.x > 0.0 || s_lod.y > 0.0) s_lod = float4(s_lod.x + s_lod.y * hh.t, 0.0, s_lod.z, float(h.inst * 64 + h.lvl));
                m = R.g_inst[h.inst].mat;
                fs = field_shade_nm(h.inst, h.b, h.p, h.nl, h.normal, h.nm, h.tet);
                ng_hit = h.ng;
                nsm = h.normal;
            }
            // a thin wall (film mode's thin_pass): straight through with its pass chance, no bounce spent;
            // otherwise it reflects only (cl.thin below)
            bool thin = false;
            if (PT_THIN && tri && R.g_thin != 0)
            {
                float3 tp = thin_pass(h.tri, h.cp, d);
                float pp = min(max(tp.x, max(tp.y, tp.z)), 1.0);
                thin = pp > 0.0;
                if (thin && thin_n < THIN_PATH_MAX && randf(rng) < pp)
                {
                    beta = beta * tp * (1.0 / pp);
                    thin_n++;
                    passed = true;
                    t_v += hh.t + THIN_STEP;
                    o = x + d * THIN_STEP;
                    skip = -1;
                    bounce--;
                    continue;
                }
                if (thin && pp < 1.0) beta = beta * (1.0 / (1.0 - pp));  // the reflecting share (film mode)
            }
            float eps = hh.eps;
            float3 albedo = shade_colour(fs, R.g_mat_albedo[m].xyz);
            if (bounce == fr.max_bounces + 1) break;
            // FR3: leave on the side of the surface hit; shade with the smooth or tile normal
            bool flip = dot(ng_hit, d) > 0.0;
            float3 ng = flip ? -ng_hit : ng_hit;
            float3 ns = fs.ok == 1 ? fs.n : nsm;
            if (flip) ns = -ns;
            float3 n = valid_shading_normal(ng, -d, ns);
            float3 origin = x + ng * eps;
            int pid = R.g_mat_pidx[m];
            // subsurface (diffusion.slang): a plain subsurface share, or biophysical skin (per surface from the skin
            // tiles). Past the camera's hit the viewport takes it as a diffuse surface of the profile's albedo.
            float4 ska = R.g_mat_ska[m];
            float3 skb = R.g_mat_skb[m].xyz;
            if (PT_SSS && !tri && skb.z > 0.0)
            {
                ska = shade_skin_a(fs, ska);
                skb = shade_skin_b(fs, skb);
            }
            float sss_w = !PT_SSS ? 0.0 : (skb.z > 0.0 ? 1.0 : R.g_mat_sss[m].x);
            Bssrdf bp;
            if (PT_SSS && sss_w > 0.0)
            {
                bp = bssrdf_params(albedo, R.g_mat_sss_r[m].xyz, ska, skb);
                float pig = R.g_mat_skb[m].w;  // an added pigment (SkinParams.pigment): half on the way in, half out
                if (skb.z > 0.0 && pig > 0.0) bp.epi = bp.epi - 0.5 * pig * log(clamp(albedo, float3(0.004), float3(1.0)));
                if (skb.z > 0.0 && pig < 0.0) bp.a = bp.a * clamp(albedo / max(bp.a * epidermis(bp, 1.0), float3(1.0e-5)), float3(0.0), float3(1.0e3));
                float3 aeff = bp.a * epidermis(bp, 1.0);
                if (PT_LIVE && bounce >= 1 && RT.on == 1)
                {
                    albedo = albedo * (1.0 - sss_w) + aeff * sss_w;
                    sss_w = 0.0;
                }
                else if (PT_LIVE && bounce == 0 && s == 0)
                    gbuffer_write(pix, x, n, albedo * (1.0 - sss_w) + aeff * sss_w, tri ? -1 : h.inst, tri ? 0 : h.lvl);
            }
            // FR4 real-time frame (RT.on): the G-buffer at the first hit; past it, a diffuse-enough surface gives
            // its cached light and the path ends (glossy, metal and glass trace on, so reflections stay exact)
            if (PT_LIVE && bounce == 0 && s == 0 && sss_w <= 0.0) gbuffer_write(pix, x, n, albedo, tri ? -1 : h.inst, tri ? 0 : h.lvl);
            bool lamb_exit = false;  // a subsurface exit: lit as a Lambert surface of colour 1 (film mode's ST_LAMB)
            if (PT_LIVE && bounce >= 1 && RT.on == 1 && !tri)
            {
                float3 dif = albedo;
                bool diffuse = true;
                if (pid >= 0)
                {
                    PMat cpm = R.g_pmats[pid];
                    float2 crm = fs.ok == 1 ? shade_roughmetal(fs, cpm.roughness, cpm.metallic) : float2(cpm.roughness, cpm.metallic);
                    diffuse = !(crm.y > 0.5 || cpm.transmission > 0.5 || crm.x < 0.4);
                    dif = albedo * (1.0 - crm.y);
                }
                FieldRead cb = bounce_read(h.inst, h.b, h.p, h.nl, h.ng, d);
                if (diffuse && cb.w > 0.0)
                {
                    radiance += beta * dif * cb.e * INV_PI;
                    break;
                }
            }
            if (PT_PRINCIPLED && pid >= 0)
            {
                PMat pm = R.g_pmats[pid];
                if (fs.ok == 1)
                {
                    float2 rmv = shade_roughmetal(fs, pm.roughness, pm.metallic);
                    pm.roughness = rmv.x;
                    pm.metallic = rmv.y;
                    pm.spec_level *= s_shine;
                    float4 anv = shade_aniso(fs);  // painted marks: the lobe along them
                    if (anv.w >= 0.0) pm.aniso = anv.w;  // the tiles' 0 (painted isotropic) wins too
                    if (anv.w > 0.0) { pm.ax_x = anv.x; pm.ax_y = anv.y; pm.ax_z = anv.z; }
                }
                int back = !thin && dot(nsm, d) > 0.0 ? 1 : 0;  // a thin wall has air on both sides
                Closures cl = closures_setup(pm, c4(albedo), R.g_p_spec[pid], R.g_p_coat[pid], R.g_p_sheen[pid], sss_w, n, -d, back);
                cl.thin = thin ? 1 : 0;
                float3 n_pick = pm.transmission > 0.0 ? float3(0.0) : n;
                bool rs = sss_w <= 0.0 && restir_on(bounce, s, pid, pm.roughness, pm.transmission);
                if (PT_LIVE && rs)
                    restir_pixel(pix, rs_surf(x, n, -d, albedo, m, pm.roughness, pm.metallic, back), ng, eps, m,
                                 pm.roughness, pm.metallic, back, rng);
                LampSample ls = rs ? sun_dir_sample(ul.xy, origin, x - ng * eps, ng, 1.0)
                                   : sample_light(ul, origin, x - ng * eps, ng, n_pick);
                if (ls.pdf > 0.0)
                {
                    BsdfEval ev = closures_eval(cl, ls.wi);
                    if (ev.f.x + ev.f.y + ev.f.z + ev.f.w > 0.0)
                    {
                        float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1);
                        if (tr > 0.0)
                        {
                            float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ev.pdf * ev.pdf);
                            radiance += beta * ev.f.xyz * light_le(ls) * (tr * w / ls.pdf);
                        }
                    }
                }
                BsdfSample bs = closures_sample(cl, ub);
                if (bs.ok == 0) break;
                if (fs.ok == 1)
                {
                    if (bs.refract == 0 && bs.sss == 0 && dot(bs.wo, ng) <= 0.0) break;
                    if (R.g_ao == 1) beta = beta * shade_occlusion(fs);
                }
                beta = beta * bs.w.xyz;
                if (bs.sss == 0)
                {
                    pdf_bsdf = bs.pdf;
                    n_prev = n_pick;
                    p_sun_prev = rs ? 1.0 : ps_now;
                    tri_off = rs;
                    if (bounce >= 3)
                    {
                        float p = min(max(beta.x, max(beta.y, beta.z)), 0.95);
                        if (randf(rng) >= p) break;
                        beta = beta / p;
                    }
                    o = bs.refract == 1 ? x - ng * eps : origin;
                    d = bs.wo;
                    continue;
                }
                lamb_exit = true;  // the subsurface lobe: diffusion to an exit point below
            }
            else if (PT_SSS && sss_w > 0.0 && ub.z < sss_w)
                lamb_exit = true;
            if (PT_SSS && lamb_exit)
            {
                SssExit ex = sss_exit(x, n, -d, bp, tri ? -1 : h.inst, tri ? m : -1, R.g_mat_sss[m].y, flip ? -1.0 : 1.0, rng);
                if (ex.ok == 0) break;
                beta = beta * ex.w;
                x = ex.y;
                ng = ex.ng;
                n = ex.n;
                eps = ex.eps;
                origin = x + ng * eps;
                albedo = float3(1.0);
                ul = float4(randf(rng), randf(rng), randf(rng), randf(rng));
                ub = float4(randf(rng), randf(rng), randf(rng), randf(rng));
            }
            // FR4 (N3c) glued ratio estimator at the camera's hit: direct light = the cache's shadowed / unshadowed
            // ratio here x a few unshadowed sun samples (no shadow ray), plus the cached indirect light; the path ends.
            // Emissive triangles and lamps: one light-tree sample with its shadow ray (the path ends: no MIS).
            bool rs = !lamb_exit && restir_on(bounce, s, -1, 1.0, 0.0);
            if (PT_LIVE && rs) restir_pixel(pix, rs_surf(x, n, -d, albedo, m, 1.0, 0.0, 0), ng, eps, m, 1.0, 0.0, 0, rng);
            if (PT_LIVE && bounce == 0 && RT.on == 1 && !tri && !lamb_exit)
            {
                FieldRead cr = camera_read(h.inst, h.b, h.p, h.nl, h.ng, d);
                if (cr.w > 0.0)
                {
                    float ratio = cr.su > 0.0 ? min(cr.ss / cr.su, 1.0) : 0.0;
                    float3 cd = float3(0.0);
                    for (int kk = 0; kk < RATIO_SAMPLES; kk++)
                    {
                        float2 ulk = float2(frac(ul.x + float(kk) * 0.7548777), frac(ul.y + float(kk) * 0.5698403));
                        LampSample lk = sun_dir_sample(ulk, origin, origin, float3(0.0), 1.0);
                        float ck = dot(n, lk.wi);
                        if (lk.pdf > 0.0 && ck > 0.0)
                        {
                            float pb = ck / PI;
                            float wk = lk.pdf * lk.pdf / (lk.pdf * lk.pdf + pb * pb);
                            cd += sun_rgb * (ck / PI * wk / lk.pdf);
                        }
                    }
                    radiance += beta * albedo * (cd * (ratio / float(RATIO_SAMPLES)) + cr.ei * INV_PI);
                    if (!rs) radiance += beta * albedo * tri_direct(ul, origin, n);
                    break;
                }
            }
            // Lambert: next-event estimation, then a cosine-sampled bounce (f cos / pdf = albedo)
            LampSample ls = rs ? sun_dir_sample(ul.xy, origin, origin, float3(0.0), 1.0)
                               : sample_light(ul, origin, origin, float3(0.0), n);
            float cos_x = dot(n, ls.wi);
            if (ls.pdf > 0.0 && cos_x > 0.0)
            {
                float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1);
                if (tr > 0.0)
                {
                    float pdf_b = cos_x / PI;
                    float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pdf_b * pdf_b);
                    radiance += beta * albedo * light_le(ls) * (cos_x / PI * tr * w / ls.pdf);
                }
            }
            float3 nd = onb_cosine(n, ub.x, ub.y);
            if (dot(nd, ng) <= 0.0) break;
            pdf_bsdf = max(dot(n, nd), 1.0e-8) / PI;
            n_prev = n;
            p_sun_prev = rs ? 1.0 : ps_now;
            tri_off = rs;
            beta = beta * albedo;
            if (fs.ok == 1 && R.g_ao == 1) beta = beta * shade_occlusion(fs);
            if (bounce >= 3)
            {
                float p = min(max(beta.x, max(beta.y, beta.z)), 0.95);
                if (randf(rng) >= p) break;
                beta = beta / p;
            }
            o = origin;
            d = nd;
        }
        total += radiance;
    }
#ifdef COLD_SALT
    // cold-compile runs: a constant only this build has, so no Slang or driver cache can serve the program
    R.g_accum[pix] = R.g_accum[pix] + float4(total, float(COLD_SALT) * 1.0e-30);
#else
    R.g_accum[pix] = R.g_accum[pix] + float4(total, 0.0);
#endif
}

// ReSTIR DI spatial reuse + shading (after pt_main, before the denoiser): this pixel's reservoir and RS_NEIGHBOURS
// random neighbours' within RS_RADIUS pixels (same surface), one shadow ray for the sample kept; its light goes
// into the frame's sample, the reservoir is next frame's history.
static const int RS_NEIGHBOURS = 4;
static const float RS_RADIUS = 16.0;

[shader("compute")]
[numthreads(64, 1, 1)]
void restir_spatial(uint3 tid: SV_DispatchThreadID)
{
    Frame fr = g_frame;
    int width = fr.width;
    int height = fr.height;
    int pix = int(tid.y * R.g_dispatch_w + tid.x);
    if (pix >= width * height) return;
    float4 gm = RT.gb_mat[pix];
    Resv own = RT.rs_cur[pix];
    if (gm.x < 0.0)
    {
        RT.rs_fin[pix] = own;
        return;
    }
    int m = int(gm.x);
    float3 x = own.x.xyz;
    float3 n = own.n.xyz;
    float4 g4 = RT.gb_ng[pix];
    float3 wo = normalize(fr.cam_pos.xyz - x);
    RsSurf sf = rs_surf(x, n, wo, RT.gb_alb[pix].xyz, m, gm.y, gm.z, int(gm.w));
    uint rng = rand_init(uint(fr.seed) * 7919u + 17u, uint(pix));
    RsBuild b = rs_empty();
    float p0 = asint(own.y.w) >= 0 ? rs_lum(rs_contrib(sf, own.y.xyz, asint(own.y.w))) : 0.0;
    b = rs_add(b, own.y.xyz, asint(own.y.w), p0 * own.n.w * own.x.w, p0, own.x.w, 0.5);
    float dist = length(x - fr.cam_pos.xyz);
    int px = pix % width;
    int py = pix / width;
    for (int k = 0; k < RS_NEIGHBOURS; k++)
    {
        float a = randf(rng) * 6.2831853;
        float rr = RS_RADIUS * sqrt(randf(rng));
        int qx = clamp(px + int(round(cos(a) * rr)), 0, width - 1);
        int qy = clamp(py + int(round(sin(a) * rr)), 0, height - 1);
        int q = qy * width + qx;
        float u = randf(rng);
        if (q != pix && RT.gb_mat[q].x >= 0.0)
        {
            Resv r = RT.rs_cur[q];
            if (rs_similar(r, sf, dist)) b = rs_merge(b, r, sf, RS_M_CAP * float(RS_CANDIDATES), u);
        }
    }
    float W = rs_W(b);
    float3 c = float3(0.0);
    if (W > 0.0)
    {
        float3 origin = x + g4.xyz * g4.w;
        float3 v = b.y - origin;
        float dl = length(v);
        if (transmittance(origin, v / dl, dl * (1.0 - 1.0e-4), -1) > 0.0)
            c = rs_contrib(sf, b.y, b.li) * W;
        else
            W = 0.0;
    }
    RT.rs_fin[pix] = rs_pack(b, W, x, n);
    R.g_accum[pix] = R.g_accum[pix] + float4(c, 0.0);
}

// Accumulated mean to a display texture (gamma 2.2, for the Qt surface test): accum / samples.
struct PresentArgs
{
    RWTexture2D<float4> img;
    uint w;
    uint h;
    float inv_spp;
};
ParameterBlock<PresentArgs> g_present;

[shader("compute")]
[numthreads(8, 8, 1)]
void present(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= g_present.w || tid.y >= g_present.h) return;
    float3 c = R.g_accum[tid.y * g_present.w + tid.x].xyz * g_present.inv_spp;
    c = pow(clamp(c, 0.0, 1.0), 1.0 / 2.2);
    g_present.img[tid.xy] = float4(c, 1.0);
}
