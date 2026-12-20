// SPDX-License-Identifier: GPL-3.0-or-later
// Orrun Render's film mode on Slang: render.py's render_kernel (RGB) for full scenes, line for line, so the same seed
// gives the same sample streams as the Warp renderer (the frozen FR6 reference). Meshes and emissive triangles (NEE
// over the light tree, MIS), point/spot/area lamps and the sun, Principled BSDF v2 or Lambert, FR2/FR3 field tiles,
// FR6: random-walk subsurface and biophysical skin (skin tiles per surface), detail-recipe relief at hit time (field
// walk), hero instances, volumes, light passes and light groups; FR8 hair (strands, Huang 2022 near-field microfacet
// hair BSDF, render.py's HAIR path) and FR9 posed bodies (shells, in scene_query). Not here: splats, the FR4 light
// cache (viewport only).
//
// Compiled per feature set (render.py's wp.static flags): the host loads this file from source behind
// "#define FEAT_SSS 0/1" etc. (renderer.film_program), so a scene pays only for what it uses.

import res;
import sampler;
import field;
import principled;
import lights;
import scene;
import sss;
import volume;
import spectral;
import hair;
import guide;

#ifndef FEAT_SSS
#define FEAT_SSS 1
#endif
#ifndef FEAT_PASSES
#define FEAT_PASSES 1
#endif
#ifndef FEAT_MAT
#define FEAT_MAT 1
#endif
#ifndef FEAT_LAMPS
#define FEAT_LAMPS 1
#endif
#ifndef FEAT_VOL
#define FEAT_VOL 1
#endif
#ifndef FEAT_SPEC
#define FEAT_SPEC 0
#endif
#ifndef FEAT_HAIR
#define FEAT_HAIR 0
#endif

// A path's colour: RGB (render_kernel) or four hero wavelengths (render_spectral_kernel, XYZ out)
#if FEAT_SPEC
typedef float4 Col;
Col col4(float4 v) { return v; }
float4 vol_beta(Col b) { return b; }
float4 walk_beta(Col b) { return b; }
float colmax(Col b) { return max(max(b.x, b.y), max(b.z, b.w)); }
#else
typedef float3 Col;
Col col4(float4 v) { return v.xyz; }
float4 vol_beta(Col b) { return float4(b, b.y); }
float4 walk_beta(Col b) { return float4(b, 0.0); }
float colmax(Col b) { return max(b.x, max(b.y, b.z)); }
#endif

static const float FILM_PI = 3.14159265358979;

// render.py PASS_*
static const int PASS_EMIT = 0;
static const int PASS_ENV = 1;
static const int PASS_DIFF_DIR = 2;
static const int PASS_GLOSS_DIR = 4;
static const int PASS_TRANS_DIR = 6;
static const int PASS_VOL_DIR = 8;
static const int PASS_INDIRECT = 3;

struct FilmFrame
{
    float4 cam_pos;    // w: tan(fov / 2)
    float4 cam_right;
    float4 cam_up;     // w: thin-lens radius (0 = pinhole)
    float4 cam_fwd;    // w: focus distance along the view axis
    float4 env;
    int width;
    int height;
    int max_bounces;
    int sample0;
    int n_samples;
    int seed;
    int pix0;   // the first pixel (row-major) the render covers
    int pix_n;  // its pixel count
    int motion; // motion blur (motion.py): 1 = paths sample a moment in the shutter, 2 = the camera moves too
    float4 cam_mp0;  // camera keys over the shutter (open, frame, close): position, w = tan(fov / 2)
    float4 cam_mp1;
    float4 cam_mp2;
    float4 cam_mq0;  // basis (right, up, back columns) as a quaternion
    float4 cam_mq1;
    float4 cam_mq2;
    int wave_slots;  // film v2: GPU threads, each a slot with its own path state (g_pst)
    int wave_steps;  // state steps (one trace each) a slot runs in one dispatch
    int wave_epoch;  // which render the slots' states belong to
    int wave_pad;
};

uniform ConstantBuffer<FilmFrame> g_film;

// --- light passes (render.py: snap, split3, deposit) -----------------------------------------------------------
float snap(float x) { return x < 1.0e-4 ? 0.0 : x; }

void add_pass(int i, float3 c)
{
    R.g_passes[i] = R.g_passes[i] + float4(c, 0.0);
}

void deposit(float3 c, int bounce, int src, int group, float3 wd, float3 wg, int pix, int npix)
{
#if FEAT_PASSES
    if (npix == 0) return;
    if (bounce == 0)
        add_pass(src * npix + pix, c);
    else
    {
        int k = bounce == 1 ? 0 : 1;
        if (wd.x < -0.5)  // the path scattered first in a volume
        {
            add_pass((PASS_VOL_DIR + k) * npix + pix, c);
            if (group >= 0) R.g_lg[group * npix + pix] = R.g_lg[group * npix + pix] + float4(c, 0.0);
            return;
        }
        float3 a = float3(snap(wd.x), snap(wd.y), snap(wd.z));
        float3 b = float3(snap(wg.x), snap(wg.y), snap(wg.z));
        float3 t = float3(1.0) - wd - wg;
        t = float3(snap(t.x), snap(t.y), snap(t.z));
        float3 cd = c * a;
        float3 cg = c * b;
        float3 ct = c * t;
        float3 r = c - cd - cg - ct;
        float sa = a.x + a.y + a.z;
        float sb = b.x + b.y + b.z;
        float st = t.x + t.y + t.z;
        if (sa >= sb && sa >= st) cd = cd + r;
        else if (sb >= st) cg = cg + r;
        else ct = ct + r;
        add_pass((PASS_DIFF_DIR + k) * npix + pix, cd);
        add_pass((PASS_GLOSS_DIR + k) * npix + pix, cg);
        add_pass((PASS_TRANS_DIR + k) * npix + pix, ct);
    }
    if (group >= 0) R.g_lg[group * npix + pix] = R.g_lg[group * npix + pix] + float4(c, 0.0);
#endif
}

float3 v3(float4 v) { return v.xyz; }

// render.py deposit4: the diffuse / glossy / transmission split is per wavelength, so each part goes to XYZ on its own
void deposit4(float4 c, float4 lam, int bounce, int src, int group, float4 wd, float4 wg, int pix, int npix)
{
#if FEAT_PASSES
    if (npix == 0) return;
    if (bounce == 0)
        add_pass(src * npix + pix, xyz_of(c, lam));
    else
    {
        int k = bounce == 1 ? 0 : 1;
        if (wd.x < -0.5)  // the path scattered first in a volume
        {
            add_pass((PASS_VOL_DIR + k) * npix + pix, xyz_of(c, lam));
            if (group >= 0) R.g_lg[group * npix + pix] = R.g_lg[group * npix + pix] + float4(xyz_of(c, lam), 0.0);
            return;
        }
        // split per wavelength (rounding as split3), then to XYZ; the transmission part is what is left of the whole
        // sample's XYZ so the three still add up to it
        float4 a = float4(snap(wd.x), snap(wd.y), snap(wd.z), snap(wd.w));
        float4 b = float4(snap(wg.x), snap(wg.y), snap(wg.z), snap(wg.w));
        float4 t = float4(1.0) - wd - wg;
        float3 xd = xyz_of(c * a, lam);
        float3 xg = xyz_of(c * b, lam);
        float3 xa = xyz_of(c, lam);
        float3 xt = xa - xd - xg;
        if (snap(t.x) + snap(t.y) + snap(t.z) + snap(t.w) == 0.0)
        {
            if (b.x + b.y + b.z + b.w > a.x + a.y + a.z + a.w)
                xg = xa - xd;
            else
                xd = xa - xg;
            xt = float3(0.0);
        }
        add_pass((PASS_DIFF_DIR + k) * npix + pix, xd);
        add_pass((PASS_GLOSS_DIR + k) * npix + pix, xg);
        add_pass((PASS_TRANS_DIR + k) * npix + pix, xt);
    }
    if (group >= 0) R.g_lg[group * npix + pix] = R.g_lg[group * npix + pix] + float4(xyz_of(c, lam), 0.0);
#endif
}

void deposit_c(Col c, float4 lam, int bounce, int src, int group, Col wd, Col wg, int pix, int npix)
{
#if FEAT_SPEC
    deposit4(c, lam, bounce, src, group, wd, wg, pix, npix);
#else
    deposit(c, bounce, src, group, wd, wg, pix, npix);
#endif
}

// emitters as a path colour
Col mat_le(int m, float4 lam)
{
#if FEAT_SPEC
    return mat_emit4(m, lam);
#else
    return R.g_mat_emit[m].xyz;
#endif
}

bool mat_emits(int m)
{
#if FEAT_SPEC
    return R.g_mat_info[m].y != 0;
#else
    float3 le = R.g_mat_emit[m].xyz;
    return dot(le, le) > 0.0;
#endif
}

Col lamp_le_c(LampSample ls, float4 lam)
{
#if FEAT_SPEC
    if (ls.m == -2) return env_emit4(lam, ls.wi);
    if (ls.m < 0) return sun_emit4(lam);
    return mat_emit4(ls.m, lam) * ls.f;
#else
    return lamp_le(ls);
#endif
}


int hit_mat(Hit h)
{
    if (h.kind == 3) return R.g_inst[h.prim].mat;
    return R.g_tris[h.prim].w;
}

static const float THIN_STEP = 1.0e-5;  // past a thin surface before the ray goes on (scene units)

// OpenPBR thin_walled: what a thin transmissive surface hit along d lets straight through (transmission x
// (1 - Fresnel) x base colour); 0 for every other surface. Path rays pass it with this chance, shadow rays with this
// weight, so skin under a nail plate gets direct light (a solid dielectric only gets it as caustics).
// OpenPBR geometry_opacity at a hit: the store's openpbr_mask tiles on a field, else the material's
float cut_opacity(Hit h)
{
    if (R.g_thin == 0 || h.kind == 0) return 1.0;
    if (h.kind == 3 && R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_MASK] != 0)
        return clamp(skin_at(field_shade(h.prim, h.fb, h.fp, h.fn, h.normal), K_MASK, float3(1.0, 1.0, 0.0)).x, 0.0, 1.0);
    int pid = R.g_mat_pidx[hit_mat(h)];
    return pid < 0 ? 1.0 : clamp(R.g_pmats[pid].opacity, 0.0, 1.0);
}

// What a thin-walled transmissive surface passes straight through (0 for any other surface)
Col thin_glass(Hit h, float3 d, float4 lam)
{
    if (R.g_thin == 0 || h.kind == 0 || h.kind == 4) return Col(0.0);
    int m = hit_mat(h);
    int pid = R.g_mat_pidx[m];
    if (pid < 0) return Col(0.0);
    PMat pm = R.g_pmats[pid];
    if (pm.thin == 0.0 || pm.transmission <= 0.0) return Col(0.0);
    float f = fresnel_dielectric(abs(dot(h.normal, d)), max(pm.ior, 1.0e-5)).x;
#if FEAT_SPEC
    Col tint = refl4(R.g_mat_refl[m].xyz, lam);
#else
    Col tint = R.g_mat_albedo[m].xyz;
#endif
    return tint * (sat(pm.transmission) * (1.0 - f));
}

// What passes straight through a hit: a cut-out's 1 - opacity, plus the thin wall's transmission on the rest
Col thin_pass(Hit h, float3 d, float4 lam)
{
    float op = cut_opacity(h);
    return Col(1.0 - op) + thin_glass(h, d, lam) * op;
}

bool roulette(inout Col beta, inout uint rng, int bounce)
{
    if (bounce >= 3)
    {
        float p = min(colmax(beta), 0.95);
        if (randf(rng) >= p) return false;
        beta = beta / p;
    }
    return true;
}

// The path's states. Every scene ray (path, shadow, subsurface step) is traced at ONE call site at the top of the
// loop: the driver inlines each call site, and the trace (brick walk, relief, hero bands) is most of the kernel. The
// states run render.py's bounce body in its order, so the sample streams stay the Warp renderer's.
#ifndef RELIEF_RAYS
#define RELIEF_RAYS 15
#endif
#ifndef RELIEF_WALK_STEPS
#define RELIEF_WALK_STEPS 8
#endif
#ifndef RELIEF_WALK_BISECT
#define RELIEF_WALK_BISECT 6
#endif
#ifndef RELIEF_WALK_PARTS
#define RELIEF_WALK_PARTS 3
#endif
#ifndef RELIEF_LOD_RAYS
#define RELIEF_LOD_RAYS 8
#endif
static const int ST_PATH = 0;     // a path ray came back: lamps crossed, volume, miss, emission, shading
static const int ST_NEE = 1;      // a shadow ray came back (or none was needed): add the light, then nee_next
static const int ST_SSS_IN = 2;   // (no ray) maybe enter the surface: subsurface walk
static const int ST_SSS = 3;      // a walk step came back
static const int ST_LAMB = 4;     // (no ray) Lambert / after-walk light sample
static const int AFTER_VOL = 0;
static const int AFTER_PRIN = 1;
static const int AFTER_LAMB = 2;
static const int AFTER_HAIR = 3;

#if FEAT_HAIR && FEAT_SPEC
// render.py hair_pigment4: a melanin's absorption per unit fibre radius at the hero wavelengths (power law through
// Cycles' RGB coefficients, hair.py EU_LAW / PHEO_LAW; the host defines HAIR_EU_A etc.)
float4 hair_pigment4(float4 lam, float a, float k) { return a * pow(lam / 560.0, float4(-k)); }
#endif

// --- M3 path guiding (guide.slang) -------------------------------------------------------------------------
float lumc(Col c)
{
#if FEAT_SPEC
    return dot(c, float4(0.25));
#else
    return dot(c, float3(0.2126, 0.7152, 0.0722));
#endif
}

// a vertex the path left by direction w: what it had gathered and its throughput from here on
void gd_record(int cell, float3 w, Col radiance, Col beta, inout int nrec, inout int4 rc_cell, inout int4 rc_bin,
               inout float4 rc_r, inout float4 rc_t)
{
    if (g_gd_on == 0 || cell < 0 || nrec >= GD_RECS) return;
    float t = lumc(beta);
    if (!(t > 0.0)) return;
    rc_cell[nrec] = cell;
    rc_bin[nrec] = gd_bin(w);
    rc_r[nrec] = lumc(radiance);
    rc_t[nrec] = t;
    nrec += 1;
}

// Principled lobes the guide may mix with: reflection only (no glass, no subsurface), none near a mirror
bool gd_guidable(Closures cl)
{
    if (cl.s_glass > 0.0 || cl.s_sss > 0.0) return false;
    if (cl.s_spec > 0.0 && cl.spec_alpha < 0.08) return false;
    if (cl.s_coat > 0.0 && cl.coat_alpha < 0.08) return false;
    if (cl.s_metal > 0.0 && cl.metal_alpha < 0.08) return false;
    return true;
}

#if FEAT_MAT
// one-sample MIS between the closures and the cell's histogram (alpha); without a cell: closures_sample as before
BsdfSample gd_closures_sample(Closures cl, float4 ub, int cell, float alpha, inout uint rng, float3 ng)
{
    if (!(alpha > 0.0)) return closures_sample(cl, ub);
    if (randf(rng) < alpha)
    {
        BsdfSample g = (BsdfSample)0;
        g.wo = gd_sample(cell, ub.xy);
        BsdfEval ev = closures_eval(cl, g.wo);
        float pm = (1.0 - alpha) * ev.pdf + alpha * gd_pdf(cell, g.wo);
        g.ok = (pm > 0.0 && dot(g.wo, ng) > 0.0 && max4(ev.f) > 0.0) ? 1 : 0;
        g.w = g.ok == 1 ? ev.f / pm : float4(0.0);
        g.pdf = pm;
        g.pd = safe_div4(ev.f_d, ev.f);
        g.pg = safe_div4(ev.f_g, ev.f);
        return g;
    }
    BsdfSample bs = closures_sample(cl, ub);
    if (bs.ok == 1 && bs.refract == 0 && bs.sss == 0)
    {
        float pm = (1.0 - alpha) * bs.pdf + alpha * gd_pdf(cell, bs.wo);
        bs.w = bs.w * (bs.pdf / max(pm, 1.0e-20));
        bs.pdf = pm;
    }
    return bs;
}
#endif

// Film v2 (docs/plans/film-v2.md): a path between wavefront dispatches. Each slot (GPU thread) owns the pixels
// slot, slot + slots, ... and runs their samples one after another, so no two live paths share a pixel (no
// atomics); a dispatch runs every slot at most wave_steps state steps (one trace each), so none runs long.
struct FilmPath
{
    int epoch;   // the render this state belongs to (another epoch: start afresh)
    int item;    // next work item of the slot (sample-major over its pixels)
    int live;    // a path is in flight
    int it;      // its state steps so far
    int pix;
    float gtime;
    int tr_post;    // film_trace traced the pending ray: tq is its hit
    Hit tq;
    int sh_post;    // film_shadow traced the pending shadow ray: sh_kind is its hit kind (0: the light is seen)
    int sh_kind;
    int wk_post;    // the walk kernel advanced the walk past its last step: film_main goes on from wk.res
    int gcell;      // M3 guiding: this vertex's cache cell (-1 none) and the share of bounces it guides
    float galpha;
    int nrec;       // the path's guiding records (vertex cell, direction bin, light so far, throughput)
    int4 rc_cell;
    int4 rc_bin;
    float4 rc_r;
    float4 rc_t;
    uint rng;
    int si;
    float3 d;
    float3 o;
    float4 lam;
    Col beta;
    int hero_only;
    Col pw_d;
    Col pw_g;
    Col radiance;
    float pdf_bsdf;
    float3 n_prev;
    float4 vcol;
    float4 vk;
    int bounce;
    int st;
    int trace;
    float3 ro;
    float3 rdir;
    float rtmin;
    float rtmax;
    int rshadow;
    Hit h;
    float4 ul;
    float4 ub;
    float3 x;
    float3 xs;
    int m;
    Col albedo;
    FieldShade fs;
    float3 n;
    float3 ng;
    float3 origin;
    float3 n_pick;
    int force_sss;
    Closures cl;
    float4 ska;
    float3 skb;
    float4 epi4;
    int epi_on;
    float4 erd4;
    float4 etd4;
    float4 wk_sig;
    float4 wk_a4;
    int epi_back;
    WalkState wk;
    int thin_hit;
    int hair_skip;
    float eps;
#if FEAT_HAIR
    HairFrame hf;
#endif
    float t_skip;
    int nee_on;
    int nee_next;
    Col nee_b;
    Col nee_f;
    Col nee_le;
    float nee_sc;
    int nee_lg;
    Col nee_pd;
    Col nee_pg;
    int alive;
};

uniform RWByteAddressBuffer g_pst;
// M1e: the path state is stored column-wise (g_pst): field f of slot k at PO_f * slots + k * sizeof(f), so a
// warp's 32 slots read and write each field as one contiguous run (the FilmPath struct only names the fields)
#define PO_0 0u
#define PO_epoch PO_0
#define PE_epoch (PO_epoch + uint(sizeof(int)))
#define PO_item PE_epoch
#define PE_item (PO_item + uint(sizeof(int)))
#define PO_live PE_item
#define PE_live (PO_live + uint(sizeof(int)))
#define PO_it PE_live
#define PE_it (PO_it + uint(sizeof(int)))
#define PO_pix PE_it
#define PE_pix (PO_pix + uint(sizeof(int)))
#define PO_gtime PE_pix
#define PE_gtime (PO_gtime + uint(sizeof(float)))
#define PO_tr_post PE_gtime
#define PE_tr_post (PO_tr_post + uint(sizeof(int)))
#define PO_tq PE_tr_post
#define PE_tq (PO_tq + uint(sizeof(Hit)))
#define PO_sh_post PE_tq
#define PE_sh_post (PO_sh_post + uint(sizeof(int)))
#define PO_sh_kind PE_sh_post
#define PE_sh_kind (PO_sh_kind + uint(sizeof(int)))
#define PO_wk_post PE_sh_kind
#define PE_wk_post (PO_wk_post + uint(sizeof(int)))
#define PO_gcell PE_wk_post
#define PE_gcell (PO_gcell + uint(sizeof(int)))
#define PO_galpha PE_gcell
#define PE_galpha (PO_galpha + uint(sizeof(float)))
#define PO_nrec PE_galpha
#define PE_nrec (PO_nrec + uint(sizeof(int)))
#define PO_rc_cell PE_nrec
#define PE_rc_cell (PO_rc_cell + uint(sizeof(int4)))
#define PO_rc_bin PE_rc_cell
#define PE_rc_bin (PO_rc_bin + uint(sizeof(int4)))
#define PO_rc_r PE_rc_bin
#define PE_rc_r (PO_rc_r + uint(sizeof(float4)))
#define PO_rc_t PE_rc_r
#define PE_rc_t (PO_rc_t + uint(sizeof(float4)))
#define PO_rng PE_rc_t
#define PE_rng (PO_rng + uint(sizeof(uint)))
#define PO_si PE_rng
#define PE_si (PO_si + uint(sizeof(int)))
#define PO_d PE_si
#define PE_d (PO_d + uint(sizeof(float3)))
#define PO_o PE_d
#define PE_o (PO_o + uint(sizeof(float3)))
#define PO_lam PE_o
#define PE_lam (PO_lam + uint(sizeof(float4)))
#define PO_beta PE_lam
#define PE_beta (PO_beta + uint(sizeof(Col)))
#define PO_hero_only PE_beta
#define PE_hero_only (PO_hero_only + uint(sizeof(int)))
#define PO_pw_d PE_hero_only
#define PE_pw_d (PO_pw_d + uint(sizeof(Col)))
#define PO_pw_g PE_pw_d
#define PE_pw_g (PO_pw_g + uint(sizeof(Col)))
#define PO_radiance PE_pw_g
#define PE_radiance (PO_radiance + uint(sizeof(Col)))
#define PO_pdf_bsdf PE_radiance
#define PE_pdf_bsdf (PO_pdf_bsdf + uint(sizeof(float)))
#define PO_n_prev PE_pdf_bsdf
#define PE_n_prev (PO_n_prev + uint(sizeof(float3)))
#define PO_vcol PE_n_prev
#define PE_vcol (PO_vcol + uint(sizeof(float4)))
#define PO_vk PE_vcol
#define PE_vk (PO_vk + uint(sizeof(float4)))
#define PO_bounce PE_vk
#define PE_bounce (PO_bounce + uint(sizeof(int)))
#define PO_st PE_bounce
#define PE_st (PO_st + uint(sizeof(int)))
#define PO_trace PE_st
#define PE_trace (PO_trace + uint(sizeof(int)))
#define PO_ro PE_trace
#define PE_ro (PO_ro + uint(sizeof(float3)))
#define PO_rdir PE_ro
#define PE_rdir (PO_rdir + uint(sizeof(float3)))
#define PO_rtmin PE_rdir
#define PE_rtmin (PO_rtmin + uint(sizeof(float)))
#define PO_rtmax PE_rtmin
#define PE_rtmax (PO_rtmax + uint(sizeof(float)))
#define PO_rshadow PE_rtmax
#define PE_rshadow (PO_rshadow + uint(sizeof(int)))
#define PO_h PE_rshadow
#define PE_h (PO_h + uint(sizeof(Hit)))
#define PO_ul PE_h
#define PE_ul (PO_ul + uint(sizeof(float4)))
#define PO_ub PE_ul
#define PE_ub (PO_ub + uint(sizeof(float4)))
#define PO_x PE_ub
#define PE_x (PO_x + uint(sizeof(float3)))
#define PO_xs PE_x
#define PE_xs (PO_xs + uint(sizeof(float3)))
#define PO_m PE_xs
#define PE_m (PO_m + uint(sizeof(int)))
#define PO_albedo PE_m
#define PE_albedo (PO_albedo + uint(sizeof(Col)))
#define PO_fs PE_albedo
#define PE_fs (PO_fs + uint(sizeof(FieldShade)))
#define PO_n PE_fs
#define PE_n (PO_n + uint(sizeof(float3)))
#define PO_ng PE_n
#define PE_ng (PO_ng + uint(sizeof(float3)))
#define PO_origin PE_ng
#define PE_origin (PO_origin + uint(sizeof(float3)))
#define PO_n_pick PE_origin
#define PE_n_pick (PO_n_pick + uint(sizeof(float3)))
#define PO_force_sss PE_n_pick
#define PE_force_sss (PO_force_sss + uint(sizeof(int)))
#define PO_cl PE_force_sss
#define PE_cl (PO_cl + uint(sizeof(Closures)))
#define PO_ska PE_cl
#define PE_ska (PO_ska + uint(sizeof(float4)))
#define PO_skb PE_ska
#define PE_skb (PO_skb + uint(sizeof(float3)))
#define PO_epi4 PE_skb
#define PE_epi4 (PO_epi4 + uint(sizeof(float4)))
#define PO_epi_on PE_epi4
#define PE_epi_on (PO_epi_on + uint(sizeof(int)))
#define PO_erd4 PE_epi_on
#define PE_erd4 (PO_erd4 + uint(sizeof(float4)))
#define PO_etd4 PE_erd4
#define PE_etd4 (PO_etd4 + uint(sizeof(float4)))
#define PO_wk_sig PE_etd4
#define PE_wk_sig (PO_wk_sig + uint(sizeof(float4)))
#define PO_wk_a4 PE_wk_sig
#define PE_wk_a4 (PO_wk_a4 + uint(sizeof(float4)))
#define PO_epi_back PE_wk_a4
#define PE_epi_back (PO_epi_back + uint(sizeof(int)))
#define PO_wk PE_epi_back
#define PE_wk (PO_wk + uint(sizeof(WalkState)))
#define PO_thin_hit PE_wk
#define PE_thin_hit (PO_thin_hit + uint(sizeof(int)))
#define PO_hair_skip PE_thin_hit
#define PE_hair_skip (PO_hair_skip + uint(sizeof(int)))
#define PO_eps PE_hair_skip
#define PE_eps (PO_eps + uint(sizeof(float)))
#if FEAT_HAIR
#define PO_hf PE_eps
#define PE_hf (PO_hf + uint(sizeof(HairFrame)))
#else
#define PE_hf PE_eps
#endif
#define PO_t_skip PE_hf
#define PE_t_skip (PO_t_skip + uint(sizeof(float)))
#define PO_nee_on PE_t_skip
#define PE_nee_on (PO_nee_on + uint(sizeof(int)))
#define PO_nee_next PE_nee_on
#define PE_nee_next (PO_nee_next + uint(sizeof(int)))
#define PO_nee_b PE_nee_next
#define PE_nee_b (PO_nee_b + uint(sizeof(Col)))
#define PO_nee_f PE_nee_b
#define PE_nee_f (PO_nee_f + uint(sizeof(Col)))
#define PO_nee_le PE_nee_f
#define PE_nee_le (PO_nee_le + uint(sizeof(Col)))
#define PO_nee_sc PE_nee_le
#define PE_nee_sc (PO_nee_sc + uint(sizeof(float)))
#define PO_nee_lg PE_nee_sc
#define PE_nee_lg (PO_nee_lg + uint(sizeof(int)))
#define PO_nee_pd PE_nee_lg
#define PE_nee_pd (PO_nee_pd + uint(sizeof(Col)))
#define PO_nee_pg PE_nee_pd
#define PE_nee_pg (PO_nee_pg + uint(sizeof(Col)))
#define PO_alive PE_nee_pg
#define PE_alive (PO_alive + uint(sizeof(int)))
#define PST_N uint(g_film.wave_slots)
#define PST_A(f, k) (PO_##f * PST_N + uint(k) * uint(sizeof(PT_##f)))
typedef int PT_epoch;
typedef int PT_item;
typedef int PT_live;
typedef int PT_it;
typedef int PT_pix;
typedef float PT_gtime;
typedef int PT_tr_post;
typedef Hit PT_tq;
typedef int PT_sh_post;
typedef int PT_sh_kind;
typedef int PT_wk_post;
typedef int PT_gcell;
typedef float PT_galpha;
typedef int PT_nrec;
typedef int4 PT_rc_cell;
typedef int4 PT_rc_bin;
typedef float4 PT_rc_r;
typedef float4 PT_rc_t;
typedef uint PT_rng;
typedef int PT_si;
typedef float3 PT_d;
typedef float3 PT_o;
typedef float4 PT_lam;
typedef Col PT_beta;
typedef int PT_hero_only;
typedef Col PT_pw_d;
typedef Col PT_pw_g;
typedef Col PT_radiance;
typedef float PT_pdf_bsdf;
typedef float3 PT_n_prev;
typedef float4 PT_vcol;
typedef float4 PT_vk;
typedef int PT_bounce;
typedef int PT_st;
typedef int PT_trace;
typedef float3 PT_ro;
typedef float3 PT_rdir;
typedef float PT_rtmin;
typedef float PT_rtmax;
typedef int PT_rshadow;
typedef Hit PT_h;
typedef float4 PT_ul;
typedef float4 PT_ub;
typedef float3 PT_x;
typedef float3 PT_xs;
typedef int PT_m;
typedef Col PT_albedo;
typedef FieldShade PT_fs;
typedef float3 PT_n;
typedef float3 PT_ng;
typedef float3 PT_origin;
typedef float3 PT_n_pick;
typedef int PT_force_sss;
typedef Closures PT_cl;
typedef float4 PT_ska;
typedef float3 PT_skb;
typedef float4 PT_epi4;
typedef int PT_epi_on;
typedef float4 PT_erd4;
typedef float4 PT_etd4;
typedef float4 PT_wk_sig;
typedef float4 PT_wk_a4;
typedef int PT_epi_back;
typedef WalkState PT_wk;
typedef int PT_thin_hit;
typedef int PT_hair_skip;
typedef float PT_eps;
typedef HairFrame PT_hf;
typedef float PT_t_skip;
typedef int PT_nee_on;
typedef int PT_nee_next;
typedef Col PT_nee_b;
typedef Col PT_nee_f;
typedef Col PT_nee_le;
typedef float PT_nee_sc;
typedef int PT_nee_lg;
typedef Col PT_nee_pd;
typedef Col PT_nee_pg;
typedef int PT_alive;

// M1b: slots whose path is in a subsurface walk go to film_walk, a lean kernel of walk steps alone (coherent,
// light on registers), through this list; g_wave[5 + parity] counts it
uniform RWStructuredBuffer<int> g_walk;
#ifndef FILM_SER
#define FILM_SER 0
#endif
#ifndef WAVE_NOSAVE
#define WAVE_NOSAVE 0  // A/B only: keep no path between dispatches (valid only when every path ends in one)
#endif
#ifndef WALK_KERNEL
#define WALK_KERNEL FEAT_SSS
#endif
// M1c: shadow rays (no thin walls in the scene) likewise go to film_shadow; g_wave[7 + parity] counts the list
uniform RWStructuredBuffer<int> g_shadow;
#ifndef SHADOW_KERNEL
#define SHADOW_KERNEL 1
#endif
// M1d: every other ray (path rays, thin-wall shadow rays) goes to film_trace, so film_main has no trace call site
// at all (the brick walk and relief are most of a kernel's code and registers); g_wave[11 + parity] counts the list
uniform RWStructuredBuffer<int> g_trace;
#ifndef TRACE_KERNEL
#define TRACE_KERNEL 1
#endif
uniform RWStructuredBuffer<int> g_wave;  // [0]: slots that finished every item of this render; [1..4]: state steps (path, shadow, walk, Lambert)

[shader("compute")]
[numthreads(64, 1, 1)]
void film_main(uint3 tid: SV_DispatchThreadID)
{
    film_main_body(tid);
}

[shader("raygeneration")]  // the same kernel through the ray-tracing pipeline (FilmRenderer.film_rt)
void film_main_rg()
{
    film_main_body(DispatchRaysIndex());
}

void film_main_body(uint3 tid)
{
    FilmFrame fr = g_film;
    int width = fr.width;
    int height = fr.height;
    int slot = int(tid.y * R.g_dispatch_w + tid.x);
    if (slot >= fr.wave_slots) return;
    int npix = width * height * R.g_use_passes;
    int gpix = width * height;  // the guides' normal half (R.g_guide)
    float aspect = float(height) / float(width);
    float tan_half = fr.cam_pos.w;
    LampInfo la = R.g_lamps[0];
    int n_lights = la.n_lights;
    bool any_light = n_lights > 0 || la.sun_on != 0 || la.env_dim.x != 0;
    int last = fr.max_bounces + 1;
    int per = (fr.pix_n - slot + fr.wave_slots - 1) / fr.wave_slots;  // this slot's pixels
    int items = max(per, 0) * fr.n_samples;
    // the slot's state is read and written field by field (the whole FilmPath is ~1.4 KB: never a local)
    int p_item = g_pst.Load<PT_item>(PST_A(item, slot));
    int p_live = g_pst.Load<PT_live>(PST_A(live, slot));
    if (g_pst.Load<PT_epoch>(PST_A(epoch, slot)) != fr.wave_epoch)
    {
        g_pst.Store<PT_epoch>(PST_A(epoch, slot), fr.wave_epoch);
        p_item = 0;
        p_live = 0;
    }
    if (p_live == 0 && p_item >= items) return;
    int pix = g_pst.Load<PT_pix>(PST_A(pix, slot));
    int it = g_pst.Load<PT_it>(PST_A(it, slot));
    g_time = g_pst.Load<PT_gtime>(PST_A(gtime, slot));
    int wk_post = g_pst.Load<PT_wk_post>(PST_A(wk_post, slot));
    int sh_post = g_pst.Load<PT_sh_post>(PST_A(sh_post, slot));
    int tr_post = g_pst.Load<PT_tr_post>(PST_A(tr_post, slot));
    int sh_kind = g_pst.Load<PT_sh_kind>(PST_A(sh_kind, slot));
    int gcell = g_pst.Load<PT_gcell>(PST_A(gcell, slot));
    float galpha = g_pst.Load<PT_galpha>(PST_A(galpha, slot));
    int nrec = g_pst.Load<PT_nrec>(PST_A(nrec, slot));
    int4 rc_cell = g_pst.Load<PT_rc_cell>(PST_A(rc_cell, slot));
    int4 rc_bin = g_pst.Load<PT_rc_bin>(PST_A(rc_bin, slot));
    float4 rc_r = g_pst.Load<PT_rc_r>(PST_A(rc_r, slot));
    float4 rc_t = g_pst.Load<PT_rc_t>(PST_A(rc_t, slot));
    int budget = fr.wave_steps;
    int4 n_st = int4(0);  // this dispatch's state steps by kind (path, shadow, walk, Lambert), the wave statistics
    while (true)
    {
        if (p_live == 0 && (p_item >= items || budget <= 0)) break;
        // the path's state lives in this scope only: each sample's values die with it (none carried across samples)
        uint rng = 0u;
        int si = 0;
        float3 d = float3(0.0);
        float3 o = float3(0.0);
        float4 lam = float4(0.0);
        Col beta = Col(0.0);
        int hero_only = 0;
        Col pw_d = Col(0.0);
        Col pw_g = Col(0.0);
        Col radiance = Col(0.0);
        float pdf_bsdf = 0.0;
        float3 n_prev = float3(0.0);
        float4 vcol = float4(0.0);
        float4 vk = float4(0.0);
        int bounce = 0;
        int st = 0;
        bool trace = false;
        float3 ro = float3(0.0);
        float3 rdir = float3(0.0);
        float rtmin = 0.0;
        float rtmax = 0.0;
        int rshadow = 0;
        Hit h = (Hit)0;
        float4 ul = float4(0.0);
        float4 ub = float4(0.0);
        float3 x = float3(0.0);
        float3 xs = float3(0.0);
        int m = 0;
        Col albedo = Col(0.0);
        FieldShade fs = (FieldShade)0;
        float3 n = float3(0.0);
        float3 ng = float3(0.0);
        float3 origin = float3(0.0);
        float3 n_pick = float3(0.0);
        int force_sss = 0;
        Closures cl = (Closures)0;
        float4 ska = float4(0.0);
        float3 skb = float3(0.0);
        float4 epi4 = float4(0.0);
        int epi_on = 0;
        float4 erd4 = float4(0.0);
        float4 etd4 = float4(0.0);
        float4 wk_sig = float4(0.0);
        float4 wk_a4 = float4(0.0);
        int epi_back = 0;
        WalkState wk = (WalkState)0;
        int thin_hit = 0;
        int hair_skip = 0;
        float eps = 0.0;
#if FEAT_HAIR
        HairFrame hf = (HairFrame)0;
#endif
        float t_skip = 0.0;
        int nee_on = 0;
        int nee_next = 0;
        Col nee_b = Col(0.0);
        Col nee_f = Col(0.0);
        Col nee_le = Col(0.0);
        float nee_sc = 0.0;
        int nee_lg = 0;
        Col nee_pd = Col(0.0);
        Col nee_pg = Col(0.0);
        bool alive = false;
#if !WAVE_NOSAVE
        if (p_live != 0)
        {
            rng = g_pst.Load<PT_rng>(PST_A(rng, slot));
            si = g_pst.Load<PT_si>(PST_A(si, slot));
            d = g_pst.Load<PT_d>(PST_A(d, slot));
            o = g_pst.Load<PT_o>(PST_A(o, slot));
            lam = g_pst.Load<PT_lam>(PST_A(lam, slot));
            beta = g_pst.Load<PT_beta>(PST_A(beta, slot));
            hero_only = g_pst.Load<PT_hero_only>(PST_A(hero_only, slot));
            pw_d = g_pst.Load<PT_pw_d>(PST_A(pw_d, slot));
            pw_g = g_pst.Load<PT_pw_g>(PST_A(pw_g, slot));
            radiance = g_pst.Load<PT_radiance>(PST_A(radiance, slot));
            pdf_bsdf = g_pst.Load<PT_pdf_bsdf>(PST_A(pdf_bsdf, slot));
            n_prev = g_pst.Load<PT_n_prev>(PST_A(n_prev, slot));
            vcol = g_pst.Load<PT_vcol>(PST_A(vcol, slot));
            vk = g_pst.Load<PT_vk>(PST_A(vk, slot));
            bounce = g_pst.Load<PT_bounce>(PST_A(bounce, slot));
            st = g_pst.Load<PT_st>(PST_A(st, slot));
            trace = g_pst.Load<PT_trace>(PST_A(trace, slot)) != 0;
            ro = g_pst.Load<PT_ro>(PST_A(ro, slot));
            rdir = g_pst.Load<PT_rdir>(PST_A(rdir, slot));
            rtmin = g_pst.Load<PT_rtmin>(PST_A(rtmin, slot));
            rtmax = g_pst.Load<PT_rtmax>(PST_A(rtmax, slot));
            rshadow = g_pst.Load<PT_rshadow>(PST_A(rshadow, slot));
            h = g_pst.Load<PT_h>(PST_A(h, slot));
            ul = g_pst.Load<PT_ul>(PST_A(ul, slot));
            ub = g_pst.Load<PT_ub>(PST_A(ub, slot));
            x = g_pst.Load<PT_x>(PST_A(x, slot));
            xs = g_pst.Load<PT_xs>(PST_A(xs, slot));
            m = g_pst.Load<PT_m>(PST_A(m, slot));
            albedo = g_pst.Load<PT_albedo>(PST_A(albedo, slot));
            fs = g_pst.Load<PT_fs>(PST_A(fs, slot));
            n = g_pst.Load<PT_n>(PST_A(n, slot));
            ng = g_pst.Load<PT_ng>(PST_A(ng, slot));
            origin = g_pst.Load<PT_origin>(PST_A(origin, slot));
            n_pick = g_pst.Load<PT_n_pick>(PST_A(n_pick, slot));
            force_sss = g_pst.Load<PT_force_sss>(PST_A(force_sss, slot));
            cl = g_pst.Load<PT_cl>(PST_A(cl, slot));
            ska = g_pst.Load<PT_ska>(PST_A(ska, slot));
            skb = g_pst.Load<PT_skb>(PST_A(skb, slot));
            epi4 = g_pst.Load<PT_epi4>(PST_A(epi4, slot));
            epi_on = g_pst.Load<PT_epi_on>(PST_A(epi_on, slot));
            erd4 = g_pst.Load<PT_erd4>(PST_A(erd4, slot));
            etd4 = g_pst.Load<PT_etd4>(PST_A(etd4, slot));
            wk_sig = g_pst.Load<PT_wk_sig>(PST_A(wk_sig, slot));
            wk_a4 = g_pst.Load<PT_wk_a4>(PST_A(wk_a4, slot));
            epi_back = g_pst.Load<PT_epi_back>(PST_A(epi_back, slot));
            wk = g_pst.Load<PT_wk>(PST_A(wk, slot));
            thin_hit = g_pst.Load<PT_thin_hit>(PST_A(thin_hit, slot));
            hair_skip = g_pst.Load<PT_hair_skip>(PST_A(hair_skip, slot));
            eps = g_pst.Load<PT_eps>(PST_A(eps, slot));
#if FEAT_HAIR
            hf = g_pst.Load<PT_hf>(PST_A(hf, slot));
#endif
            t_skip = g_pst.Load<PT_t_skip>(PST_A(t_skip, slot));
            nee_on = g_pst.Load<PT_nee_on>(PST_A(nee_on, slot));
            nee_next = g_pst.Load<PT_nee_next>(PST_A(nee_next, slot));
            nee_b = g_pst.Load<PT_nee_b>(PST_A(nee_b, slot));
            nee_f = g_pst.Load<PT_nee_f>(PST_A(nee_f, slot));
            nee_le = g_pst.Load<PT_nee_le>(PST_A(nee_le, slot));
            nee_sc = g_pst.Load<PT_nee_sc>(PST_A(nee_sc, slot));
            nee_lg = g_pst.Load<PT_nee_lg>(PST_A(nee_lg, slot));
            nee_pd = g_pst.Load<PT_nee_pd>(PST_A(nee_pd, slot));
            nee_pg = g_pst.Load<PT_nee_pg>(PST_A(nee_pg, slot));
            alive = g_pst.Load<PT_alive>(PST_A(alive, slot)) != 0;
        }
#endif
        if (p_live == 0)
        {
            if (p_item >= items) break;
            int k = p_item;
            p_item = k + 1;
            int s = k / per;
            pix = fr.pix0 + slot + (k % per) * fr.wave_slots;
            int px = pix % width;
            int py = pix / width;
            it = 0;
            wk_post = 0;
            sh_post = 0;
            sh_kind = 0;
            tr_post = 0;
            gcell = -1;
            galpha = 0.0;
            nrec = 0;
            rng = rand_init(uint(fr.seed), uint((fr.sample0 + s) * width * height + pix));
            si = fr.sample0 + s;
            float4 cs = sample4(si, stream_seed(pix, fr.seed, 0));
            float sx = (float(px) + cs.x) / float(width) * 2.0 - 1.0;
            float sy = 1.0 - (float(py) + cs.y) / float(height) * 2.0;
            // the lens point (xy) and the moment in the shutter (z) share a sample stream
            float4 lu = float4(0.0);
            if (fr.cam_up.w > 0.0 || fr.motion > 0) lu = sample4(si, stream_seed(pix, fr.seed, 977));
            g_time = fr.motion > 0 ? lu.z : 0.0;
            float3 c_pos = fr.cam_pos.xyz;
            float3 c_right = fr.cam_right.xyz;
            float3 c_up = fr.cam_up.xyz;
            float3 c_fwd = fr.cam_fwd.xyz;
            float c_tan = tan_half;
            if (fr.motion == 2)  // the camera at this moment (motion.camera_keys: position and fov linear, basis slerped)
            {
                float xm = g_time * 2.0;
                bool second = xm >= 1.0;
                float f = second ? xm - 1.0 : xm;
                float4 pa = second ? fr.cam_mp1 : fr.cam_mp0;
                float4 pb = second ? fr.cam_mp2 : fr.cam_mp1;
                float4 qa = second ? fr.cam_mq1 : fr.cam_mq0;
                float4 qb = second ? fr.cam_mq2 : fr.cam_mq1;
                float4 pk = lerp(pa, pb, f);
                float3x3 bm = transpose(q_matrix(q_slerp(qa, qb, f)));
                c_pos = pk.xyz;
                c_tan = pk.w;
                c_right = bm[0];
                c_up = bm[1];
                c_fwd = -bm[2];  // the keys hold (right, up, back): motion.camera_keys
            }
            d = normalize(c_fwd + c_right * (sx * c_tan) + c_up * (sy * c_tan * aspect));
            o = c_pos;
            if (fr.cam_up.w > 0.0)  // depth of field: a point on the lens (its own sample stream)
                thin_lens(o, d, c_fwd, c_right, c_up, fr.cam_up.w, fr.cam_fwd.w, lu.x, lu.y);
            lam = float4(0.0);
#if FEAT_SPEC
            float u0 = cs.z;
            lam = float4(360.0 + 470.0 * u0, 360.0 + 470.0 * fmod(u0 + 0.25, 1.0), 360.0 + 470.0 * fmod(u0 + 0.5, 1.0),
                         360.0 + 470.0 * fmod(u0 + 0.75, 1.0));
#endif
            beta = Col(1.0);
            hero_only = 0;  // spectral: a dispersive refraction left only the hero wavelength (lane 0)
            pw_d = Col(1.0);  // light-pass split of the path (per wavelength in spectral mode)
            pw_g = Col(0.0);
            radiance = Col(0.0);
            pdf_bsdf = 0.0;
            n_prev = float3(0.0, 0.0, 1.0);
            vcol = float4(0.0);
            vk = float4(0.0);
#if FEAT_VOL
            vcol = vol_col4(lam, FEAT_SPEC);
            vk = vol_k4(lam, FEAT_SPEC);
#endif
            // what the states share
            bounce = 0;
            st = ST_PATH;
            trace = true;
            ro = o;
            rdir = d;
            rtmin = RAY_EPS;
            rtmax = 1.0e30;
            rshadow = 0;
            rng = rand_pcg(rng);  // trace(..., wp.randi(rng), ...)
            h = hit_none(1.0e30);
            ul = float4(0.0);
            ub = float4(0.0);
            x = float3(0.0);
            xs = float3(0.0);
            m = 0;
            albedo = Col(0.0);
            fs.ok = 0;
            fs.inst = -1;
            n = float3(0.0, 0.0, 1.0);
            ng = n;
            origin = float3(0.0);
            n_pick = float3(0.0);
            force_sss = 0;
            cl = (Closures)0;
            ska = float4(0.0);
            skb = float3(0.0);
            epi4 = float4(0.0);
            // layered skin: whether the epidermis scatters (skin.py "layered"), its slab's answers for light coming back up
            // (rd back down, td out), the walk's medium for a walk restarted under the epidermis, and how many restarts
            epi_on = 0;
            erd4 = float4(0.0);
            etd4 = float4(0.0);
            wk_sig = float4(1.0);
            wk_a4 = float4(0.0);
            epi_back = 0;
            wk = (WalkState)0;
            thin_hit = 0;  // this path hit is a thin-walled surface that did not pass the ray (reflect only)
            hair_skip = -1;  // FR8: the strand piece this path's rays leave (-1: none); they start on the fibre, t_min 0
            eps = RAY_EPS;  // FR8: how far new rays leave the hit surface (a fine field's own offset)
#if FEAT_HAIR
            hf = (HairFrame)0;
#endif
            t_skip = 0.0;  // how far the ray's origin moved past thin surfaces (triangle queries start at t = 0)
            // the light sample waiting on its shadow ray: c = beta * vtr * f * le * sc
            nee_on = 0;
            nee_next = AFTER_LAMB;
            nee_b = Col(0.0);
            nee_f = Col(0.0);
            nee_le = Col(0.0);
            nee_sc = 0.0;
            nee_lg = -1;
            nee_pd = Col(0.0);
            nee_pg = Col(0.0);
            alive = true;
            p_live = 1;
        }
        for (; alive && it < (fr.max_bounces + 2) * (SSS_MAX_STEPS + 8) && (WAVE_NOSAVE != 0 || budget > 0); it++, budget--)
        {
#if WALK_KERNEL
            if (st == ST_SSS && trace) break;  // the walk's steps run in film_walk
#endif
#if SHADOW_KERNEL
            if (st == ST_NEE && trace && rshadow == 1 && sh_post == 0) break;  // shadow rays run in film_shadow
#endif
#if TRACE_KERNEL
            if (trace && tr_post == 0) break;  // every other ray runs in film_trace
#endif
            n_st += int4(st == ST_PATH ? 1 : 0, st == ST_NEE ? 1 : 0, st == ST_SSS ? 1 : 0, st == ST_LAMB ? 1 : 0);
            Hit q = hit_none(rtmax);
            if (sh_post != 0)  // film_shadow traced this shadow ray: only whether it was blocked matters
            {
                q.kind = sh_kind;
                sh_post = 0;
                trace = false;
            }
#if TRACE_KERNEL
            if (tr_post != 0)  // film_trace traced this ray
            {
                q = g_pst.Load<PT_tq>(PST_A(tq, slot));
                tr_post = 0;
                trace = false;
            }
#else
            if (trace)
            {
                // the relief this ray sees (field.slang), by its kind (1 camera, 2 bounce, 4 shadow, 8 subsurface step):
                // subsurface steps march only ridges and creases, coarser (grown fingertip on a 4090: 0.73 -> 0.53
                // s/spp, furrow contrast and picture unchanged at 256 spp; without relief there the furrows lose 21%)
                int rk = st == ST_NEE ? 4 : (st == ST_SSS ? 8 : (bounce == 0 ? 1 : 2));
                g_relief_on = (RELIEF_RAYS & rk) != 0 ? 1 : 0;
                g_relief_lod = (RELIEF_LOD_RAYS & rk) != 0 ? 1 : 0;
                g_relief_steps = rk == 8 ? RELIEF_WALK_STEPS : RECIPE_STEPS;
                g_relief_bisect = rk == 8 ? RELIEF_WALK_BISECT : 16;
                g_relief_parts = rk == 8 ? RELIEF_WALK_PARTS : 3;
                g_hair_skip = rk == 8 ? -2 : hair_skip;  // subsurface walks don't see hair (render.py)
                q = scene_query(ro, rdir, rtmin, rtmax, rshadow);
            }
#endif
            trace = false;
            bool next_path = false;  // set: continue the path from (o, d) at the next bounce
            if (st == ST_PATH) thin_hit = 0;
            if (st == ST_PATH && R.g_thin != 0 && q.kind != 0)
            {
                float op = cut_opacity(q);
                Col tg = thin_glass(q, rdir, lam);
                Col tp = Col(1.0 - op) + tg * op;
                float pp = min(colmax(tp), 1.0);
                if (pp > 0.0 && randf(rng) < pp)
                {
                    beta = beta * tp * (1.0 / pp);
                    float adv = q.t + THIN_STEP;
                    ro = ro + rdir * adv;
                    rtmax = rtmax - adv;
                    t_skip += adv;
                    rtmin = 0.0;
                    trace = true;
                    continue;
                }
                // a stopped path stands for the opaque share op of the surface: weight op / P(stop) (op = 1:
                // a thin wall's reflection, as before); only a thin wall's own transmission makes the hit thin
                if (pp > 0.0) beta = beta * (op / max(1.0 - pp, 1.0e-6));
                thin_hit = colmax(tg) > 0.0 ? 1 : 0;
            }
            if (st == ST_PATH)
            {
                h = q;
                h.t += t_skip;  // measured from the path vertex again
                t_skip = 0.0;
                hair_skip = -1;
                ul = sample4(si, stream_seed(pix, fr.seed, 1 + 2 * bounce));
                ub = sample4(si, stream_seed(pix, fr.seed, 2 + 2 * bounce));
                VolEvent vev;
                vev.kind = 0;
                vev.t = 0.0;
                vev.beta = float4(0.0);
                vev.le = float4(0.0);
                float vt = 0.0;
#if FEAT_LAMPS
                if (la.n_lamp_tris > 0 && bounce > 0)  // lamps add their light where a ray crosses one (not camera rays)
                {
                    float tl = h.kind != 0 ? h.t : 1.0e30;
                    LampHit lq = lamp_query(o, d, tl);
                    if (lq.ok == 1 && dot(lq.normal, d) < 0.0)
                    {
#if FEAT_VOL
                        vev = vol_run(o, d, 0.0, lq.t, vcol, vk, lam, FEAT_SPEC, 0, randi(rng), vol_beta(beta));
                        vt = lq.t;
                        beta = col4(vev.beta);
                        deposit_c(col4(vev.le), lam, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
                        radiance += col4(vev.le);
#endif
                        int lp = lq.prim;
                        int lm = R.g_tris[lp].w;
                        Col c = beta * mat_le(lm, lam) * spot_factor(lm, o);
                        if (vev.kind != 0) c = c * 0.0;
                        float cos_l = abs(dot(lq.normal, d));
                        float pdf_l = tri_light_pdf(o, n_prev, lp, lq.t, cos_l);
                        c = c * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l));
                        radiance += c;
                        deposit_c(c, lam, bounce, PASS_EMIT, R.g_mat_info[lm].x, pw_d, pw_g, pix, npix);
                    }
                }
#endif
#if FEAT_VOL
                if (vev.kind == 0)
                {
                    float tmx = h.kind != 0 ? h.t : 1.0e30;
                    vev = vol_run(o, d, vt, tmx, vcol, vk, lam, FEAT_SPEC, 0, randi(rng), vol_beta(beta));
                    beta = col4(vev.beta);
                    deposit_c(col4(vev.le), lam, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
                    radiance += col4(vev.le);
                }
                if (vev.kind == 2)
                {
                    alive = false;
                    continue;
                }
                if (vev.kind == 1)  // scattered in the medium: light sampling with the phase function, then a new direction
                {
                    if (bounce == last)
                    {
                        alive = false;
                        continue;
                    }
                    xs = o + vev.t * d;
                    if (bounce == 0)
                    {
                        pw_d = Col(-1.0);
                        pw_g = Col(0.0);
                    }
                    nee_on = 0;
                    if (any_light)
                    {
                        LampSample ls = sample_lamp(ul, xs, xs, float3(0.0), float3(0.0));
                        if (ls.pdf > 0.0)
                        {
                            float ph = hg_eval(vol_g(), dot(d, ls.wi));
                            float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ph * ph);
                            float tr = 1.0;
                            nee_on = 1;
                            ro = ls.o;
                            rdir = ls.wi;
                            rtmax = ls.dist * (1.0 - 1.0e-4);
                            nee_f = Col(1.0);
                            nee_le = lamp_le_c(ls, lam);
                            nee_sc = ph * tr * w / ls.pdf;
                            nee_lg = lamp_lg(ls.m);
                            nee_pd = pw_d;
                            nee_pg = pw_g;
                        }
                    }
                    nee_next = AFTER_VOL;
                    st = ST_NEE;
                }
#endif
                if (st == ST_PATH && h.kind == 0)
                {
#if FEAT_SPEC
                    Col c = beta * env_emit4(lam, d);
#else
                    Col c = beta * (la.env_dim.x != 0 ? env_map_rgb(d) : sky_rgb(d, fr.env.xyz));
#endif
                    if (la.env_dim.x != 0) c = c * env_mis(bounce, pdf_bsdf, d);
                    radiance += c;
                    deposit_c(c, lam, bounce, PASS_ENV, la.env_lg, pw_d, pw_g, pix, npix);
#if FEAT_LAMPS
                    if (la.sun_on != 0 && bounce > 0 && dot(d, la.sun_dir.xyz) >= la.sun_dir.w)
                    {
#if FEAT_SPEC
                        Col cs2 = beta * sun_emit4(lam) * sun_mis(bounce, pdf_bsdf);
#else
                        Col cs2 = beta * la.sun_rgb.xyz * sun_mis(bounce, pdf_bsdf);
#endif
                        radiance += cs2;
                        deposit_c(cs2, lam, bounce, PASS_EMIT, la.sun_lg, pw_d, pw_g, pix, npix);
                    }
#endif
                    alive = false;
                    continue;
                }
#if FEAT_HAIR
                if (st == ST_PATH && h.kind == 4)
                {
                    // FR8 strand: Huang 2022 near-field microfacet hair, pdf 1 for MIS as Cycles (render.py HAIR)
                    if (bounce == last)
                    {
                        alive = false;
                        continue;
                    }
                    x = o + h.t * d;
                    n = dot(h.normal, d) > 0.0 ? -h.normal : h.normal;
                    ng = n;
                    origin = x;  // rays leave a fibre from exactly its surface and skip its piece
                    hair_skip = h.prim;
                    fs.ok = 0;
                    fs.inst = -1;
                    float cov = 1.0e9;  // camera rays see a pixel's width of the fibre; later bounces use far field
                    if (bounce == 0) cov = h.t * tan_half / float(width) / h.fp.x;
                    int ci = R.g_st_curve[h.prim];
                    float4 hp = R.g_st_hair[ci];
                    float4 hq = R.g_st_hair2[ci];
#if FEAT_SPEC
                    float4 sig_h = hq.x * hair_pigment4(lam, HAIR_EU_A, HAIR_EU_K) + hq.y * hair_pigment4(lam, HAIR_PH_A, HAIR_PH_K);
                    albedo = exp(-4.0 * sig_h);
#else
                    float4 sig_h = float4(hp.x, hp.y, hp.z, hp.x);
                    albedo = exp(-4.0 * hp.xyz);  // the pigment's preview colour (render.py hair_preview)
#endif
                    hf = hair_frame(h.fn, n, -d, cov, sig_h, hp.w, hq.z);
#if !FEAT_SPEC
                    if (bounce == 0 && R.g_use_guides != 0)  // the denoiser's guides: the fibre's preview colour, normal
                    {
                        R.g_guide[pix] = R.g_guide[pix] + float4(albedo, 1.0);
                        R.g_guide[gpix + pix] = R.g_guide[gpix + pix] + float4(n, 0.0);
                    }
#endif
                    if (bounce == 0)  // hair is a glossy closure in Cycles' passes
                    {
                        pw_g = pw_d;
                        pw_d = pw_d * 0.0;
                    }
                    nee_on = 0;
                    if (any_light)
                    {
                        LampSample ls = sample_lamp(ul, origin, origin, float3(0.0), float3(0.0));
                        if (ls.pdf > 0.0)
                        {
                            nee_on = 1;
                            ro = ls.o;
                            rdir = ls.wi;
                            rtmax = ls.dist * (1.0 - 1.0e-4);
                            nee_f = Col(0.0);  // hair_eval once the shadow ray is through (render.py's stream order)
                            nee_le = lamp_le_c(ls, lam);
                            nee_sc = ls.pdf / (ls.pdf * ls.pdf + 1.0);  // w / pdf, w = pdf^2 / (pdf^2 + 1)
                            nee_lg = lamp_lg(ls.m);
                            nee_pd = pw_d;
                            nee_pg = pw_g;
                        }
                    }
                    nee_next = AFTER_HAIR;
                    st = ST_NEE;
                }
                else
#endif
                if (st == ST_PATH)
                {
                    x = o + h.t * d;
                    m = hit_mat(h);
                    if (mat_emits(m))
                    {
                        Col c = beta * mat_le(m, lam);
                        if (bounce > 0)
                        {
                            float cos_l = abs(dot(h.normal, d));
                            float pdf_l = tri_light_pdf(o, n_prev, h.prim, h.t, cos_l);
                            c = c * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l));
                        }
                        radiance += c;
                        deposit_c(c, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                    }
                    fs.ok = 0;
                    fs.inst = -1;
#if FEAT_SPEC
                    albedo = refl4(R.g_mat_refl[m].xyz, lam);
                    if (h.kind == 3)  // FR2: the field's tiles, a spectrum per texel blended like the RGB read
                    {
                        fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)
                                        : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR9: a shell's map
                        if (fs.ok == 1 && R.g_inst[h.prim].r.x > 0) albedo = field_refl4(fs, lam);
                    }
#else
                    albedo = R.g_mat_albedo[m].xyz;
                    if (h.kind == 3)  // FR2: the field's tiles
                    {
                        fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)
                                        : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR9: a shell's map
                        albedo = shade_colour(fs, albedo);
                    }
#endif
                    if (h.kind == 3 && fs.ok == 1 && R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_EMISSION] != 0)
                    {   // OpenPBR emission from the store's emission tiles (hit by paths only: not a sampled light)
                        float3 e3 = skin_at(fs, K_EMISSION, float3(0.0));
#if FEAT_SPEC
                        Col ce = beta * rgb_emit4(e3, lam);
#else
                        Col ce = beta * e3;
#endif
                        radiance += ce;
                        deposit_c(ce, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                    }
                    if (bounce == last)
                    {
                        alive = false;
                        continue;
                    }
                    n = h.normal;
                    if (dot(n, d) > 0.0) n = -n;
                    ng = n;
                    if (h.kind == 3)
                    {
                        FieldNormals fnr = field_normals(h.fg, h.normal, fs, d);
                        ng = fnr.ng;
                        n = fnr.n;
                    }
                    eps = h.eps;
                    origin = x + ng * eps;
                    force_sss = 0;
                    st = ST_SSS_IN;
#if !FEAT_SPEC
                    int guide = bounce == 0 ? R.g_use_guides : 0;  // the denoiser's guides (film.py guides=True)
#if FEAT_MAT
                    if (guide != 0 && R.g_mat_pidx[m] < 0) guide = 2;
#else
                    if (guide != 0) guide = 2;
#endif
                    if (guide == 2)
                    {
                        R.g_guide[pix] = R.g_guide[pix] + float4(albedo, 1.0);
                        R.g_guide[gpix + pix] = R.g_guide[gpix + pix] + float4(n, 0.0);
                    }
#endif
#if FEAT_MAT
                    int pid = R.g_mat_pidx[m];
                    if (pid >= 0)
                    {
                        // skin always walks (as pt.slang): its weight is not the Principled subsurface share
                        float sssw = R.g_mat_skb[m].z > 0.0 ? 1.0 : R.g_mat_sss[m].x;
                        PMat pm = R.g_pmats[pid];
                        if (fs.ok == 1)
                        {
                            float2 rmv = shade_roughmetal(fs, pm.roughness, pm.metallic);
                            pm.roughness = rmv.x;
                            pm.metallic = rmv.y;
                            float4 anv = shade_aniso(fs);  // painted marks: the lobe along them
                            if (anv.w >= 0.0) pm.aniso = anv.w;  // the tiles' 0 (painted isotropic) wins too
                            if (anv.w > 0.0) { pm.ax_x = anv.x; pm.ax_y = anv.y; pm.ax_z = anv.z; }
                            if (R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_MASK] != 0)  // OpenPBR coat_weight from the mask tiles
                                pm.coat_w *= clamp(skin_at(fs, K_MASK, float3(1.0, 1.0, 0.0)).y, 0.0, 1.0);
                        }
                        int back = thin_hit == 0 && dot(h.normal, d) > 0.0 ? 1 : 0;  // a thin wall has air on both sides
                        #if FEAT_SPEC
                        cl = closures_setup(pm, albedo, refl4(R.g_p_spec[pid].xyz, lam), refl4(R.g_p_coat[pid].xyz, lam),
                                            refl4(R.g_p_sheen[pid].xyz, lam), sssw, n, -d, back);
                        closures_spectral(cl, pm, lam, back, hero_only);
#else
                        cl = closures_setup(pm, c4(albedo), R.g_p_spec[pid], R.g_p_coat[pid], R.g_p_sheen[pid], sssw, n,
                                            -d, back);
#endif
#if !FEAT_SPEC
                        if (guide != 0)
                        {
                            R.g_guide[pix] = R.g_guide[pix] + float4(cl.col_d.xyz + cl.col_g.xyz + cl.col_t.xyz, 1.0);
                            R.g_guide[gpix + pix] = R.g_guide[gpix + pix] + float4(n, 0.0);
                        }
#endif
                        cl.thin = thin_hit;
                        n_pick = pm.transmission > 0.0 ? float3(0.0) : n;
                        nee_on = 0;
                        gcell = -1;
                        galpha = 0.0;
                        if (g_gd_on != 0 && gd_guidable(cl))
                        {
                            gcell = gd_find(gd_key(origin, n), true);
                            galpha = gd_alpha(gcell);
                        }
                        if (any_light)
                        {
                            LampSample ls = sample_lamp(ul, origin, x - ng * eps, ng, n_pick);
                            if (ls.pdf > 0.0)
                            {
                                BsdfEval ev = closures_eval(cl, ls.wi);
                                if (ev.f.x + ev.f.y + ev.f.z + ev.f.w > 0.0)
                                {
                                    float tr = 1.0;
                                    float pb = galpha > 0.0 ? (1.0 - galpha) * ev.pdf + galpha * gd_pdf(gcell, ls.wi)
                                                            : ev.pdf;
                                    float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pb * pb);
                                    nee_on = 1;
                                    ro = ls.o;
                                    rdir = ls.wi;
                                    rtmax = ls.dist * (1.0 - 1.0e-4);
                                    nee_f = col4(ev.f);
                                    nee_le = lamp_le_c(ls, lam);
                                    nee_sc = tr * w / ls.pdf;
                                    nee_lg = lamp_lg(ls.m);
                                    nee_pd = pw_d;
                                    nee_pg = pw_g;
                                    if (bounce == 0)
                                    {
                                        nee_pd = col4(safe_div4(ev.f_d, ev.f));
                                        nee_pg = col4(safe_div4(ev.f_g, ev.f));
                                    }
                                }
                            }
                        }
                        nee_next = AFTER_PRIN;
                        st = ST_NEE;
                    }
#endif
                }
                if (st == ST_NEE)
                {
                    nee_b = beta;
                    rtmin = hair_skip >= 0 ? 0.0 : RAY_EPS;
                    rshadow = R.g_thin != 0 ? 0 : 1;  // through thin surfaces: nearest hits, one after another
                    trace = nee_on == 1;
                }
                continue;
            }
            if (st == ST_NEE)
            {
                if (nee_on == 1 && q.kind != 0 && R.g_thin != 0)
                {
                    Col tp = thin_pass(q, rdir, lam);
                    if (colmax(tp) > 0.0)
                    {
                        nee_b = nee_b * tp;
                        float adv = q.t + THIN_STEP;
                        ro = ro + rdir * adv;
                        rtmax = rtmax - adv;
                        t_skip += adv;
                        rtmin = 0.0;
                        trace = true;
                        continue;
                    }
                }
                if (nee_on == 1 && q.kind == 0)  // unblocked: tr = 1
                {
#if FEAT_HAIR
                    if (nee_next == AFTER_HAIR) nee_f = col4(hair_eval(hf, rdir, uint(randi(rng))));
#endif
                    float4 vtr = float4(1.0);
#if FEAT_VOL
                    vtr = vol_shadow(ro - rdir * t_skip, rdir, rtmax + t_skip, vcol, vk, randi(rng));
#endif
                    Col c = nee_b * col4(vtr) * nee_f * nee_le * nee_sc;
                    radiance += c;
                    deposit_c(c, lam, bounce + 1, PASS_EMIT, nee_lg, nee_pd, nee_pg, pix, npix);
                }
                nee_on = 0;
                t_skip = 0.0;
                if (nee_next == AFTER_VOL)
                {
#if FEAT_VOL
                    float3 nd = hg_sample(vol_g(), d, ub.x, ub.y);
                    pdf_bsdf = hg_eval(vol_g(), dot(d, nd));
                    if (!roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    o = xs;
                    d = nd;
                    n_prev = float3(0.0);
                    next_path = true;
#endif
                }
#if FEAT_HAIR
                else if (nee_next == AFTER_HAIR)
                {
                    HairSample hs = hair_sample(hf, ub, uint(randi(rng)));
                    if (hs.ok == 0)
                    {
                        alive = false;
                        continue;
                    }
                    beta = beta * col4(hs.w);
                    pdf_bsdf = 1.0;
                    if (!roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    o = origin;
                    d = hs.wo;
                    n_prev = float3(0.0);
                    next_path = true;
                }
#endif
                else if (nee_next == AFTER_PRIN)
                {
#if FEAT_MAT
                    BsdfSample bs = gd_closures_sample(cl, ub, gcell, galpha, rng, ng);
                    if (bs.ok == 0)
                    {
                        alive = false;
                        continue;
                    }
                    if (fs.ok == 1)
                    {
                        if (bs.refract == 0 && bs.sss == 0 && dot(bs.wo, ng) <= 0.0)
                        {
                            alive = false;
                            continue;
                        }
                        if (R.g_ao == 1) beta = beta * shade_occlusion(fs);
                    }
                    beta = beta * col4(bs.w);
#if FEAT_SPEC
                    // a dispersive refraction: only the hero wavelength (lane 0) follows this direction (bs.w already
                    // holds lane 0 alone, with the other lanes' share: closures_spectral's disp_k)
                    if (bs.terminate == 1 && hero_only == 0)
                    {
                        beta = float4(beta.x, 0.0, 0.0, 0.0);
                        hero_only = 1;
                    }
#endif
                    if (bounce == 0)
                    {
                        pw_d = col4(bs.pd);
                        pw_g = col4(bs.pg);
                    }
                    if (bs.sss == 1)
                    {
                        force_sss = 1;
                        st = ST_SSS_IN;  // forced into the walk
                    }
                    else
                    {
                        pdf_bsdf = bs.pdf;
                        if (!roulette(beta, rng, bounce))
                        {
                            alive = false;
                            continue;
                        }
                        gd_record(gcell, bs.wo, radiance, beta, nrec, rc_cell, rc_bin, rc_r, rc_t);
                        o = origin;
                        if (bs.refract == 1) o = x - ng * eps;
                        d = bs.wo;
                        n_prev = n_pick;
                        next_path = true;
                    }
#endif
                }
                else
                {
                    bool guided = false;  // M3: the cell's histogram or the cosine (no draw without a cell)
                    if (galpha > 0.0) guided = randf(rng) < galpha;
                    float3 nd = guided ? gd_sample(gcell, ub.xy) : onb_cosine(n, ub.x, ub.y);
                    if (dot(nd, ng) <= 0.0 || (galpha > 0.0 && dot(nd, n) <= 0.0))  // under the surface: lost
                    {
                        alive = false;
                        continue;
                    }
                    pdf_bsdf = max(dot(n, nd), 1.0e-8) / FILM_PI;
                    if (galpha > 0.0)
                    {
                        float pm = (1.0 - galpha) * pdf_bsdf + galpha * gd_pdf(gcell, nd);
                        beta = beta * (pdf_bsdf / pm);
                        pdf_bsdf = pm;
                    }
                    beta = beta * albedo;
                    if (fs.ok == 1 && R.g_ao == 1) beta = beta * shade_occlusion(fs);
                    if (!roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    gd_record(gcell, nd, radiance, beta, nrec, rc_cell, rc_bin, rc_r, rc_t);
                    o = origin;
                    d = nd;
                    n_prev = n;
                    next_path = true;
                }
            }
            else if (st == ST_SSS_IN)
            {
                st = ST_LAMB;
#if FEAT_SSS
                float4 msss = R.g_mat_sss[m];
                float sss_w = msss.x;
                float ior = msss.y;
                float rough = msss.z;
                ska = R.g_mat_ska[m];
                skb = R.g_mat_skb[m].xyz;
                if (h.kind == 3 && skb.z > 0.0)  // FR6: per-surface skin from the store's skin tiles
                {
                    fs.fp = relief_fp(h.t);  // C2: the footprint the march used
                    ska = shade_skin_a(fs, ska);
                    skb = shade_skin_b(fs, skb);
                }
                if (skb.z > 0.0) sss_w = 1.0;
                if (sss_w > 0.0 && (ub.z < sss_w || force_sss == 1))
                {
                    float ue1 = randf(rng);  // render.py draws them left to right
                    float ue2 = randf(rng);
                    float3 wo = sss_entry(n, -d, ior, rough, ue1, ue2);
                    if (dot(wo, wo) == 0.0)
                    {
                        alive = false;
                        continue;
                    }
                    float3 p_in = x - ng * eps;
                    float4 es4 = float4(0.0);  // layered skin: the epidermis's reduced scattering optical thickness
#if FEAT_SPEC
                    float4 r4 = refl4(R.g_mat_sss_rc[m].xyz, lam) * R.g_mat_sss_rc[m].w;
                    float4 sig = float4(1.0 / max(r4.x, 1.0e-9), 1.0 / max(r4.y, 1.0e-9), 1.0 / max(r4.z, 1.0e-9),
                                        1.0 / max(r4.w, 1.0e-9));
                    float4 a4 = float4(vdh_alpha(albedo.x), vdh_alpha(albedo.y), vdh_alpha(albedo.z), vdh_alpha(albedo.w));
                    epi4 = float4(0.0);
                    if (skb.z > 0.0)  // biophysical skin: real coefficients at each hero wavelength
                    {
                        float3 c0 = skin_coef(lam.x, ska, skb);
                        float3 c1 = skin_coef(lam.y, ska, skb);
                        float3 c2 = skin_coef(lam.z, ska, skb);
                        float3 c3 = skin_coef(lam.w, ska, skb);
                        sig = float4(c0.y, c1.y, c2.y, c3.y);
                        a4 = float4(c0.z, c1.z, c2.z, c3.z);
                        epi4 = float4(c0.x, c1.x, c2.x, c3.x) * skb.x;
                        es4 = float4(skin_epi_musp(lam.x), skin_epi_musp(lam.y), skin_epi_musp(lam.z),
                                     skin_epi_musp(lam.w)) * min(skb.x, R.g_skin_tb[0].w);
                    }
#else
                    float3 rad = R.g_mat_sss_r[m].xyz;
                    float4 sig = float4(1.0 / rad.x, 1.0 / rad.y, 1.0 / rad.z, 1.0 / rad.x);
                    float4 a4 = float4(vdh_alpha(albedo.x), vdh_alpha(albedo.y), vdh_alpha(albedo.z), vdh_alpha(albedo.x));
                    epi4 = float4(0.0);
                    if (skb.z > 0.0)  // biophysical skin, RGB preview: one wavelength per channel
                    {
                        float3 c0 = skin_coef(SKIN_RGB_NM.x, ska, skb);
                        float3 c1 = skin_coef(SKIN_RGB_NM.y, ska, skb);
                        float3 c2 = skin_coef(SKIN_RGB_NM.z, ska, skb);
                        sig = float4(c0.y, c1.y, c2.y, c0.y);
                        a4 = float4(c0.z, c1.z, c2.z, c0.z);
                        epi4 = float4(c0.x, c1.x, c2.x, c0.x) * skb.x;
                        es4 = float4(skin_epi_musp(SKIN_RGB_NM.x), skin_epi_musp(SKIN_RGB_NM.y),
                                     skin_epi_musp(SKIN_RGB_NM.z), skin_epi_musp(SKIN_RGB_NM.x)) *
                              min(skb.x, R.g_skin_tb[0].w);
                    }
#endif
                    epi_on = 0;
                    epi_back = 0;
                    if (es4.x > 0.0)
                    {
                        // layered skin: the scattering epidermis sends light back out (rc), straight through (tcd)
                        // or scattered through (tc - tcd); pick one by its mean share, weight by share per channel
                        float4 rc4, tc4;
                        for (int k = 0; k < 4; k++)
                        {
                            float4 sl = epi_slab(epi4[k], es4[k]);
                            rc4[k] = sl.x;
                            tc4[k] = sl.y;
                            erd4[k] = sl.z;
                            etd4[k] = sl.w;
                        }
                        float4 tcd4 = min(exp4(-(epi4 + es4)), tc4);
                        float4 tcs4 = tc4 - tcd4;
                        float mr = dot(rc4, float4(0.25));
                        float md = dot(tcd4, float4(0.25));
                        float ms = dot(tcs4, float4(0.25));
                        float tot = mr + md + ms;
                        float ue = randf(rng) * tot;
                        if (!(tot > 0.0))
                        {
                            alive = false;
                            continue;
                        }
                        if (ue < mr)  // back out of the epidermis, diffuse, where it came in
                        {
                            beta = beta * col4(rc4 * (tot / mr));
                            albedo = Col(1.0);
                            origin = x + n * RAY_EPS;
                            st = ST_LAMB;
                            continue;
                        }
                        if (ue < mr + md)
                            beta = beta * col4(tcd4 * (tot / md));
                        else
                        {
                            beta = beta * col4(tcs4 * (tot / ms));
                            wo = onb_cosine(-n, randf(rng), randf(rng));
                        }
                        epi_on = 1;
                        wk_sig = sig;
                        wk_a4 = a4;
                    }
                    else
                    {
                        float4 t_in = exp4(-epi4 / max(abs(dot(wo, n)), 0.2));
                        beta = beta * col4(t_in);
                    }
                    if (h.kind == 1) p_in = x - n * min(RAY_EPS, 0.01 / maxc4(sig));
                    if (h.kind == 3) p_in = x - ng * min(RAY_EPS, 0.01 / maxc4(sig));
                    wk = sss_begin(p_in, n, wo, sig, a4, walk_beta(beta), randi(rng));
                    sss_prepare(wk);
                    if (wk.done != 0)
                    {
                        alive = false;
                        continue;
                    }
                    st = ST_SSS;
                    ro = wk.rp;
                    rdir = wk.rd;
                    rtmin = 0.0;
                    rtmax = wk.tmax;
                    rshadow = 0;
                    trace = true;
                }
#endif
                continue;
            }
            else if (st == ST_SSS)
            {
#if FEAT_SSS
                if (wk_post == 0)  // (film_walk took the step already)
                {
                    sss_advance(wk, q);
                    if (wk.done == 0) sss_prepare(wk);
                }
                wk_post = 0;
                if (wk.done == 2)
                {
                    alive = false;
                    continue;
                }
                if (wk.done == 0)
                {
                    ro = wk.rp;
                    rdir = wk.rd;
                    rtmin = 0.0;
                    rtmax = wk.tmax;
                    trace = true;
                    continue;
                }
                if (epi_on != 0)
                {
                    // layered skin: under the epidermis the light goes out (td) or back down (rd) into a new walk
                    float mt = dot(etd4, float4(0.25));
                    float mb = dot(erd4, float4(0.25));
                    float tot = mt + mb;
                    if (!(tot > 0.0))
                    {
                        alive = false;
                        continue;
                    }
                    if (epi_back < 8 && randf(rng) * tot < mb)
                    {
                        epi_back++;
                        float3 nb = wk.res.n;
                        float3 db = onb_cosine(-nb, randf(rng), randf(rng));
                        float4 bb = wk.res.beta * erd4 * (tot / mb);
                        wk = sss_begin(wk.res.x - nb * min(RAY_EPS, 0.01 / maxc4(wk_sig)), nb, db, wk_sig, wk_a4, bb,
                                       randi(rng));
                        sss_prepare(wk);
                        if (wk.done != 0)
                        {
                            alive = false;
                            continue;
                        }
                        ro = wk.rp;
                        rdir = wk.rd;
                        rtmin = 0.0;
                        rtmax = wk.tmax;
                        trace = true;
                        continue;
                    }
                    beta = col4(wk.res.beta * etd4 * (tot / mt));
                }
                else
                {
                    float4 t_out = exp4(-epi4 / max(abs(dot(wk.res.d, wk.res.n)), 0.2));
                    beta = col4(wk.res.beta * t_out);
                }
                x = wk.res.x;
                n = wk.res.n;
                ng = n;
                albedo = Col(1.0);
                origin = x + n * RAY_EPS;
#endif
                st = ST_LAMB;
                continue;
            }
            else if (st == ST_LAMB)
            {
                nee_on = 0;
                gcell = -1;
                galpha = 0.0;
                if (g_gd_on != 0)
                {
                    gcell = gd_find(gd_key(origin, n), true);
                    galpha = gd_alpha(gcell);
                }
                if (any_light)
                {
                    LampSample ls = sample_lamp(ul, origin, origin, float3(0.0), n);
                    float cos_x = dot(n, ls.wi);
                    if (ls.pdf > 0.0 && cos_x > 0.0)
                    {
                        float tr = 1.0;
                        float pdf_b = cos_x / FILM_PI;
                        if (galpha > 0.0) pdf_b = (1.0 - galpha) * pdf_b + galpha * gd_pdf(gcell, ls.wi);
                        float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pdf_b * pdf_b);
                        nee_on = 1;
                        ro = ls.o;
                        rdir = ls.wi;
                        rtmin = RAY_EPS;
                        rtmax = ls.dist * (1.0 - 1.0e-4);
                        rshadow = R.g_thin != 0 ? 0 : 1;
                        nee_b = beta;
                        nee_f = albedo;
                        nee_le = lamp_le_c(ls, lam);
                        nee_sc = cos_x / FILM_PI * tr * w / ls.pdf;
                        nee_lg = lamp_lg(ls.m);
                        nee_pd = pw_d;
                        nee_pg = pw_g;
                    }
                }
                nee_next = AFTER_LAMB;
                st = ST_NEE;
                trace = nee_on == 1;
                continue;
            }
            if (next_path)
            {
                bounce += 1;
                if (bounce >= fr.max_bounces + 2)
                {
                    alive = false;
                    continue;
                }
                rng = rand_pcg(rng);  // trace(..., wp.randi(rng), ...)
                st = ST_PATH;
                ro = o;
                rdir = d;
                rtmin = hair_skip >= 0 ? 0.0 : RAY_EPS;
                rtmax = 1.0e30;
                rshadow = 0;
                trace = true;
            }
        }
        if (alive && it < (fr.max_bounces + 2) * (SSS_MAX_STEPS + 8))
        {
            // out of steps (or waiting on a lean kernel): keep the path for the next dispatch, list it where it waits
#if !WAVE_NOSAVE
            if (p_live != 0)
            {
                g_pst.Store<PT_rng>(PST_A(rng, slot), rng);
                g_pst.Store<PT_si>(PST_A(si, slot), si);
                g_pst.Store<PT_d>(PST_A(d, slot), d);
                g_pst.Store<PT_o>(PST_A(o, slot), o);
                g_pst.Store<PT_lam>(PST_A(lam, slot), lam);
                g_pst.Store<PT_beta>(PST_A(beta, slot), beta);
                g_pst.Store<PT_hero_only>(PST_A(hero_only, slot), hero_only);
                g_pst.Store<PT_pw_d>(PST_A(pw_d, slot), pw_d);
                g_pst.Store<PT_pw_g>(PST_A(pw_g, slot), pw_g);
                g_pst.Store<PT_radiance>(PST_A(radiance, slot), radiance);
                g_pst.Store<PT_pdf_bsdf>(PST_A(pdf_bsdf, slot), pdf_bsdf);
                g_pst.Store<PT_n_prev>(PST_A(n_prev, slot), n_prev);
                g_pst.Store<PT_vcol>(PST_A(vcol, slot), vcol);
                g_pst.Store<PT_vk>(PST_A(vk, slot), vk);
                g_pst.Store<PT_bounce>(PST_A(bounce, slot), bounce);
                g_pst.Store<PT_st>(PST_A(st, slot), st);
                g_pst.Store<PT_trace>(PST_A(trace, slot), trace ? 1 : 0);
                g_pst.Store<PT_ro>(PST_A(ro, slot), ro);
                g_pst.Store<PT_rdir>(PST_A(rdir, slot), rdir);
                g_pst.Store<PT_rtmin>(PST_A(rtmin, slot), rtmin);
                g_pst.Store<PT_rtmax>(PST_A(rtmax, slot), rtmax);
                g_pst.Store<PT_rshadow>(PST_A(rshadow, slot), rshadow);
                g_pst.Store<PT_h>(PST_A(h, slot), h);
                g_pst.Store<PT_ul>(PST_A(ul, slot), ul);
                g_pst.Store<PT_ub>(PST_A(ub, slot), ub);
                g_pst.Store<PT_x>(PST_A(x, slot), x);
                g_pst.Store<PT_xs>(PST_A(xs, slot), xs);
                g_pst.Store<PT_m>(PST_A(m, slot), m);
                g_pst.Store<PT_albedo>(PST_A(albedo, slot), albedo);
                g_pst.Store<PT_fs>(PST_A(fs, slot), fs);
                g_pst.Store<PT_n>(PST_A(n, slot), n);
                g_pst.Store<PT_ng>(PST_A(ng, slot), ng);
                g_pst.Store<PT_origin>(PST_A(origin, slot), origin);
                g_pst.Store<PT_n_pick>(PST_A(n_pick, slot), n_pick);
                g_pst.Store<PT_force_sss>(PST_A(force_sss, slot), force_sss);
                g_pst.Store<PT_cl>(PST_A(cl, slot), cl);
                g_pst.Store<PT_ska>(PST_A(ska, slot), ska);
                g_pst.Store<PT_skb>(PST_A(skb, slot), skb);
                g_pst.Store<PT_epi4>(PST_A(epi4, slot), epi4);
                g_pst.Store<PT_epi_on>(PST_A(epi_on, slot), epi_on);
                g_pst.Store<PT_erd4>(PST_A(erd4, slot), erd4);
                g_pst.Store<PT_etd4>(PST_A(etd4, slot), etd4);
                g_pst.Store<PT_wk_sig>(PST_A(wk_sig, slot), wk_sig);
                g_pst.Store<PT_wk_a4>(PST_A(wk_a4, slot), wk_a4);
                g_pst.Store<PT_epi_back>(PST_A(epi_back, slot), epi_back);
                g_pst.Store<PT_wk>(PST_A(wk, slot), wk);
                g_pst.Store<PT_thin_hit>(PST_A(thin_hit, slot), thin_hit);
                g_pst.Store<PT_hair_skip>(PST_A(hair_skip, slot), hair_skip);
                g_pst.Store<PT_eps>(PST_A(eps, slot), eps);
#if FEAT_HAIR
                g_pst.Store<PT_hf>(PST_A(hf, slot), hf);
#endif
                g_pst.Store<PT_t_skip>(PST_A(t_skip, slot), t_skip);
                g_pst.Store<PT_nee_on>(PST_A(nee_on, slot), nee_on);
                g_pst.Store<PT_nee_next>(PST_A(nee_next, slot), nee_next);
                g_pst.Store<PT_nee_b>(PST_A(nee_b, slot), nee_b);
                g_pst.Store<PT_nee_f>(PST_A(nee_f, slot), nee_f);
                g_pst.Store<PT_nee_le>(PST_A(nee_le, slot), nee_le);
                g_pst.Store<PT_nee_sc>(PST_A(nee_sc, slot), nee_sc);
                g_pst.Store<PT_nee_lg>(PST_A(nee_lg, slot), nee_lg);
                g_pst.Store<PT_nee_pd>(PST_A(nee_pd, slot), nee_pd);
                g_pst.Store<PT_nee_pg>(PST_A(nee_pg, slot), nee_pg);
                g_pst.Store<PT_alive>(PST_A(alive, slot), alive ? 1 : 0);
            }
#endif
#if WALK_KERNEL
            if (p_live != 0 && st == ST_SSS && trace)
            {
                int wi;
                InterlockedAdd(g_wave[5 + fr.wave_pad], 1, wi);
                g_walk[wi] = slot;
            }
#endif
#if SHADOW_KERNEL
            if (p_live != 0 && st == ST_NEE && trace && rshadow == 1 && sh_post == 0)
            {
                int si2;
                InterlockedAdd(g_wave[7 + fr.wave_pad], 1, si2);
                g_shadow[si2] = slot;
            }
            else
#endif
#if TRACE_KERNEL
            if (p_live != 0 && trace && tr_post == 0 && !(WALK_KERNEL != 0 && st == ST_SSS))
            {
                int ti;
                InterlockedAdd(g_wave[11 + fr.wave_pad], 1, ti);
                g_trace[ti] = slot;
            }
#else
            {}  // (closes the shadow list's else)
#endif
            break;
        }
        // the sample is done: its light goes to the pixel this slot owns; its guiding records train the cache
        if (g_gd_on != 0 && nrec > 0)
        {
            float rl = lumc(radiance);
            [unroll]
            for (int k = 0; k < GD_RECS; k++)
                if (k < nrec) gd_splat(rc_cell[k], rc_bin[k], (rl - rc_r[k]) / max(rc_t[k], 1.0e-8));
        }
#if FEAT_SPEC
        R.g_accum[pix] = R.g_accum[pix] + float4(xyz_of(radiance, lam), 0.0);
#else
        R.g_accum[pix] = R.g_accum[pix] + float4(radiance, 0.0);
#endif
        p_live = 0;
        alive = false;
        if (p_item >= items)
        {
            InterlockedAdd(g_wave[0], 1);
            break;
        }
    }
    if (n_st.x > 0) InterlockedAdd(g_wave[1], n_st.x);
    if (n_st.y > 0) InterlockedAdd(g_wave[2], n_st.y);
    if (n_st.z > 0) InterlockedAdd(g_wave[3], n_st.z);
    if (n_st.w > 0) InterlockedAdd(g_wave[4], n_st.w);
    g_pst.Store<PT_pix>(PST_A(pix, slot), pix);
    g_pst.Store<PT_it>(PST_A(it, slot), it);
    g_pst.Store<PT_wk_post>(PST_A(wk_post, slot), wk_post);
    g_pst.Store<PT_sh_post>(PST_A(sh_post, slot), sh_post);
    g_pst.Store<PT_tr_post>(PST_A(tr_post, slot), tr_post);
    g_pst.Store<PT_sh_kind>(PST_A(sh_kind, slot), sh_kind);
    g_pst.Store<PT_gcell>(PST_A(gcell, slot), gcell);
    g_pst.Store<PT_galpha>(PST_A(galpha, slot), galpha);
    g_pst.Store<PT_nrec>(PST_A(nrec, slot), nrec);
    g_pst.Store<PT_rc_cell>(PST_A(rc_cell, slot), rc_cell);
    g_pst.Store<PT_rc_bin>(PST_A(rc_bin, slot), rc_bin);
    g_pst.Store<PT_rc_r>(PST_A(rc_r, slot), rc_r);
    g_pst.Store<PT_rc_t>(PST_A(rc_t, slot), rc_t);
    g_pst.Store<PT_gtime>(PST_A(gtime, slot), g_time);
    g_pst.Store<PT_item>(PST_A(item, slot), p_item);
    g_pst.Store<PT_live>(PST_A(live, slot), p_live);
}


#if WALK_KERNEL
// M1b: the walk steps of the slots film_main listed (g_walk, count g_wave[5 + parity]): trace, advance, prepare, the
// same calls in the same order as film_main's ST_SSS state, so the picture is the same. Persistent threads: a thread
// whose walk leaves takes the next one from the list (g_wave[9 + parity] hands them out), so no lane idles while its
// warp finishes a long walk; each thread takes at most wave_steps steps a round. A walk that leaves (or is lost)
// stops with wk_post set and film_main goes on from its exit; one cut short by the budget is listed again.
WalkState walk_load(int slot, out float3 ro, out float3 rdir, out float rtmax, out int it)
{
    ro = g_pst.Load<PT_ro>(PST_A(ro, slot));
    rdir = g_pst.Load<PT_rdir>(PST_A(rdir, slot));
    rtmax = g_pst.Load<PT_rtmax>(PST_A(rtmax, slot));
    it = g_pst.Load<PT_it>(PST_A(it, slot));
    g_time = g_pst.Load<PT_gtime>(PST_A(gtime, slot));
    return g_pst.Load<PT_wk>(PST_A(wk, slot));
}

void walk_store(int slot, WalkState wk, float3 ro, float3 rdir, float rtmax, int it, int post)
{
    g_pst.Store<PT_wk>(PST_A(wk, slot), wk);
    g_pst.Store<PT_ro>(PST_A(ro, slot), ro);
    g_pst.Store<PT_rdir>(PST_A(rdir, slot), rdir);
    g_pst.Store<PT_rtmax>(PST_A(rtmax, slot), rtmax);
    g_pst.Store<PT_it>(PST_A(it, slot), it);
    if (post != 0)
    {
        g_pst.Store<PT_wk_post>(PST_A(wk_post, slot), 1);
        g_pst.Store<PT_trace>(PST_A(trace, slot), 0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void film_walk(uint3 tid: SV_DispatchThreadID)
{
    film_walk_body(tid);
}

[shader("raygeneration")]  // the same kernel through the ray-tracing pipeline (FilmRenderer.film_rt)
void film_walk_rg()
{
    film_walk_body(DispatchRaysIndex());
}

void film_walk_body(uint3 tid)
{
    FilmFrame fr = g_film;
    int i = int(tid.y * R.g_dispatch_w + tid.x);
    if (i == 0)  // the other parity's list and hand-out: film_main fills it next
    {
        g_wave[6 - fr.wave_pad] = 0;
        g_wave[10 - fr.wave_pad] = 0;
    }
    int n = g_wave[5 + fr.wave_pad];
    if (i >= n) return;  // no more threads than walks
    g_relief_on = (RELIEF_RAYS & 8) != 0 ? 1 : 0;
    g_relief_lod = (RELIEF_LOD_RAYS & 8) != 0 ? 1 : 0;
    g_relief_steps = RELIEF_WALK_STEPS;
    g_relief_bisect = RELIEF_WALK_BISECT;
    g_relief_parts = RELIEF_WALK_PARTS;
    g_hair_skip = -2;  // subsurface walks don't see hair (render.py)
    int cap = (fr.max_bounces + 2) * (SSS_MAX_STEPS + 8);
    int slot = -1;
    WalkState wk = (WalkState)0;
    float3 ro = float3(0.0);
    float3 rdir = float3(0.0, 0.0, 1.0);
    float rtmax = 0.0;
    int it = 0;
    int steps = 0;
    for (int k = 0; k < fr.wave_steps; k++)
    {
        if (slot < 0)
        {
            int j;
            InterlockedAdd(g_wave[9 + fr.wave_pad], 1, j);
            if (j >= n) break;
            slot = g_walk[j];
            wk = walk_load(slot, ro, rdir, rtmax, it);
        }
        if (it >= cap)  // film_main ends the path at its step cap
        {
            walk_store(slot, wk, ro, rdir, rtmax, it, 0);
            slot = -1;
            continue;
        }
        Hit q = scene_query(ro, rdir, 0.0, rtmax, 0);
        it++;
        steps++;
        sss_advance(wk, q);
        if (wk.done == 0) sss_prepare(wk);
        if (wk.done != 0)
        {
            walk_store(slot, wk, ro, rdir, rtmax, it, 1);
            slot = -1;
            continue;
        }
        ro = wk.rp;
        rdir = wk.rd;
        rtmax = wk.tmax;
    }
    if (slot >= 0) walk_store(slot, wk, ro, rdir, rtmax, it, 0);  // out of steps: listed again by film_main
    if (steps > 0) InterlockedAdd(g_wave[3], steps);  // walk steps, in the wave statistics
}
#endif

#if SHADOW_KERNEL
// M1c: the shadow rays of the slots film_main listed (g_shadow, count g_wave[7 + parity]): one any-hit trace each,
// as film_main's ST_NEE state would (relief kind 4); film_main then reads only whether it was blocked
[shader("compute")]
[numthreads(64, 1, 1)]
void film_shadow(uint3 tid: SV_DispatchThreadID)
{
    film_shadow_body(tid);
}

[shader("raygeneration")]  // the same kernel through the ray-tracing pipeline (FilmRenderer.film_rt)
void film_shadow_rg()
{
    film_shadow_body(DispatchRaysIndex());
}

void film_shadow_body(uint3 tid)
{
    FilmFrame fr = g_film;
    int i = int(tid.y * R.g_dispatch_w + tid.x);
    if (i == 0) g_wave[8 - fr.wave_pad] = 0;  // the other parity's list: film_main fills it next
    if (i >= g_wave[7 + fr.wave_pad]) return;
    int slot = g_shadow[i];
    g_time = g_pst.Load<PT_gtime>(PST_A(gtime, slot));
    g_relief_on = (RELIEF_RAYS & 4) != 0 ? 1 : 0;
    g_relief_lod = (RELIEF_LOD_RAYS & 4) != 0 ? 1 : 0;
    g_relief_steps = RECIPE_STEPS;
    g_relief_bisect = 16;
    g_relief_parts = 3;
    g_hair_skip = g_pst.Load<PT_hair_skip>(PST_A(hair_skip, slot));
    Hit q = scene_query(g_pst.Load<PT_ro>(PST_A(ro, slot)), g_pst.Load<PT_rdir>(PST_A(rdir, slot)), g_pst.Load<PT_rtmin>(PST_A(rtmin, slot)), g_pst.Load<PT_rtmax>(PST_A(rtmax, slot)), 1);
    g_pst.Store<PT_sh_kind>(PST_A(sh_kind, slot), q.kind);
    g_pst.Store<PT_sh_post>(PST_A(sh_post, slot), 1);
}
#endif

#if TRACE_KERNEL
// M1d: the listed slots' path rays (and thin-wall shadow rays): film_main's trace, with the relief its ray kind
// sees, the hit kept in the slot's state for film_main
[shader("compute")]
[numthreads(64, 1, 1)]
void film_trace(uint3 tid: SV_DispatchThreadID)
{
    film_trace_body(tid);
}

[shader("raygeneration")]  // the same kernel through the ray-tracing pipeline (FilmRenderer.film_rt)
void film_trace_rg()
{
    film_trace_body(DispatchRaysIndex());
}

void film_trace_body(uint3 tid)
{
    FilmFrame fr = g_film;
    int i = int(tid.y * R.g_dispatch_w + tid.x);
    if (i == 0) g_wave[12 - fr.wave_pad] = 0;  // the other parity's list: film_main fills it next
    if (i >= g_wave[11 + fr.wave_pad]) return;
    int slot = g_trace[i];
    g_time = g_pst.Load<PT_gtime>(PST_A(gtime, slot));
    int st = g_pst.Load<PT_st>(PST_A(st, slot));
    int rk = st == ST_NEE ? 4 : (st == ST_SSS ? 8 : (g_pst.Load<PT_bounce>(PST_A(bounce, slot)) == 0 ? 1 : 2));
    g_relief_on = (RELIEF_RAYS & rk) != 0 ? 1 : 0;
    g_relief_lod = (RELIEF_LOD_RAYS & rk) != 0 ? 1 : 0;
    g_relief_steps = rk == 8 ? RELIEF_WALK_STEPS : RECIPE_STEPS;
    g_relief_bisect = rk == 8 ? RELIEF_WALK_BISECT : 16;
    g_relief_parts = rk == 8 ? RELIEF_WALK_PARTS : 3;
    g_hair_skip = rk == 8 ? -2 : g_pst.Load<PT_hair_skip>(PST_A(hair_skip, slot));
    Hit q = scene_query(g_pst.Load<PT_ro>(PST_A(ro, slot)), g_pst.Load<PT_rdir>(PST_A(rdir, slot)), g_pst.Load<PT_rtmin>(PST_A(rtmin, slot)), g_pst.Load<PT_rtmax>(PST_A(rtmax, slot)),
                        g_pst.Load<PT_rshadow>(PST_A(rshadow, slot)));
    g_pst.Store<PT_tq>(PST_A(tq, slot), q);
    g_pst.Store<PT_tr_post>(PST_A(tr_post, slot), 1);
}
#endif

// The v1 film kernel (main before film v2): one thread per pixel, every sample start to end; kept for A/B timing
// (FilmRenderer.v1 / ORRUNRENDER_FILM_V1=1)
#if !FILM_SER  // (ReorderThread is a ray-generation-only feature: no compute entry may reach it)
[shader("compute")]
[numthreads(64, 1, 1)]
void film_v1(uint3 tid: SV_DispatchThreadID)
{
    film_v1_body(tid);
}
#endif

// The same film kernel as a ray-generation shader (RT pipeline): film v2's test of the GPU's own scheduling, with
// Shader Execution Reordering (FILM_SER) regrouping threads by path state before every step
[shader("raygeneration")]
void film_rg()
{
    film_v1_body(DispatchRaysIndex());
}

void film_v1_body(uint3 tid)
{
    FilmFrame fr = g_film;
    int width = fr.width;
    int height = fr.height;
    int pix = int(tid.y * R.g_dispatch_w + tid.x) + fr.pix0;
    if (pix >= min(width * height, fr.pix0 + fr.pix_n)) return;
    int px = pix % width;
    int py = pix / width;
    int npix = width * height * R.g_use_passes;
    int gpix = width * height;  // the guides' normal half (R.g_guide)
    float aspect = float(height) / float(width);
    float tan_half = fr.cam_pos.w;
    LampInfo la = R.g_lamps[0];
    int n_lights = la.n_lights;
    bool any_light = n_lights > 0 || la.sun_on != 0 || la.env_dim.x != 0;
    int last = fr.max_bounces + 1;
    float3 total = float3(0.0);
    for (int s = 0; s < fr.n_samples; s++)
    {
        uint rng = rand_init(uint(fr.seed), uint((fr.sample0 + s) * width * height + pix));
        int si = fr.sample0 + s;
        float4 cs = sample4(si, stream_seed(pix, fr.seed, 0));
        float sx = (float(px) + cs.x) / float(width) * 2.0 - 1.0;
        float sy = 1.0 - (float(py) + cs.y) / float(height) * 2.0;
        // the lens point (xy) and the moment in the shutter (z) share a sample stream
        float4 lu = float4(0.0);
        if (fr.cam_up.w > 0.0 || fr.motion > 0) lu = sample4(si, stream_seed(pix, fr.seed, 977));
        g_time = fr.motion > 0 ? lu.z : 0.0;
        float3 c_pos = fr.cam_pos.xyz;
        float3 c_right = fr.cam_right.xyz;
        float3 c_up = fr.cam_up.xyz;
        float3 c_fwd = fr.cam_fwd.xyz;
        float c_tan = tan_half;
        if (fr.motion == 2)  // the camera at this moment (motion.camera_keys: position and fov linear, basis slerped)
        {
            float x = g_time * 2.0;
            bool second = x >= 1.0;
            float f = second ? x - 1.0 : x;
            float4 pa = second ? fr.cam_mp1 : fr.cam_mp0;
            float4 pb = second ? fr.cam_mp2 : fr.cam_mp1;
            float4 qa = second ? fr.cam_mq1 : fr.cam_mq0;
            float4 qb = second ? fr.cam_mq2 : fr.cam_mq1;
            float4 pk = lerp(pa, pb, f);
            float3x3 bm = transpose(q_matrix(q_slerp(qa, qb, f)));
            c_pos = pk.xyz;
            c_tan = pk.w;
            c_right = bm[0];
            c_up = bm[1];
            c_fwd = -bm[2];  // the keys hold (right, up, back): motion.camera_keys
        }
        float3 d = normalize(c_fwd + c_right * (sx * c_tan) + c_up * (sy * c_tan * aspect));
        float3 o = c_pos;
        if (fr.cam_up.w > 0.0)  // depth of field: a point on the lens (its own sample stream)
            thin_lens(o, d, c_fwd, c_right, c_up, fr.cam_up.w, fr.cam_fwd.w, lu.x, lu.y);
        float4 lam = float4(0.0);
#if FEAT_SPEC
        float u0 = cs.z;
        lam = float4(360.0 + 470.0 * u0, 360.0 + 470.0 * fmod(u0 + 0.25, 1.0), 360.0 + 470.0 * fmod(u0 + 0.5, 1.0),
                     360.0 + 470.0 * fmod(u0 + 0.75, 1.0));
#endif
        Col beta = Col(1.0);
        int hero_only = 0;  // spectral: a dispersive refraction left only the hero wavelength (lane 0)
        Col pw_d = Col(1.0);  // light-pass split of the path (per wavelength in spectral mode)
        Col pw_g = Col(0.0);
        Col radiance = Col(0.0);
        float pdf_bsdf = 0.0;
        float3 n_prev = float3(0.0, 0.0, 1.0);
        float4 vcol = float4(0.0);
        float4 vk = float4(0.0);
#if FEAT_VOL
        vcol = vol_col4(lam, FEAT_SPEC);
        vk = vol_k4(lam, FEAT_SPEC);
#endif
        // what the states share
        int bounce = 0;
        int st = ST_PATH;
        bool trace = true;
        float3 ro = o;
        float3 rdir = d;
        float rtmin = RAY_EPS;
        float rtmax = 1.0e30;
        int rshadow = 0;
        rng = rand_pcg(rng);  // trace(..., wp.randi(rng), ...)
        Hit h = hit_none(1.0e30);
        float4 ul = float4(0.0);
        float4 ub = float4(0.0);
        float3 x = float3(0.0);
        float3 xs = float3(0.0);
        int m = 0;
        Col albedo = Col(0.0);
        FieldShade fs;
        fs.ok = 0;
        fs.inst = -1;
        float3 n = float3(0.0, 0.0, 1.0);
        float3 ng = n;
        float3 origin = float3(0.0);
        float3 n_pick = float3(0.0);
        int force_sss = 0;
        Closures cl = (Closures)0;
        float4 ska = float4(0.0);
        float3 skb = float3(0.0);
        float4 epi4 = float4(0.0);
        // layered skin: whether the epidermis scatters (skin.py "layered"), its slab's answers for light coming back up
        // (rd back down, td out), the walk's medium for a walk restarted under the epidermis, and how many restarts
        int epi_on = 0;
        float4 erd4 = float4(0.0);
        float4 etd4 = float4(0.0);
        float4 wk_sig = float4(1.0);
        float4 wk_a4 = float4(0.0);
        int epi_back = 0;
        WalkState wk = (WalkState)0;
        int thin_hit = 0;  // this path hit is a thin-walled surface that did not pass the ray (reflect only)
        int hair_skip = -1;  // FR8: the strand piece this path's rays leave (-1: none); they start on the fibre, t_min 0
        float eps = RAY_EPS;  // FR8: how far new rays leave the hit surface (a fine field's own offset)
#if FEAT_HAIR
        HairFrame hf = (HairFrame)0;
#endif
        float t_skip = 0.0;  // how far the ray's origin moved past thin surfaces (triangle queries start at t = 0)
        // the light sample waiting on its shadow ray: c = beta * vtr * f * le * sc
        int nee_on = 0;
        int nee_next = AFTER_LAMB;
        Col nee_b = Col(0.0);
        Col nee_f = Col(0.0);
        Col nee_le = Col(0.0);
        float nee_sc = 0.0;
        int nee_lg = -1;
        Col nee_pd = Col(0.0);
        Col nee_pg = Col(0.0);
        bool alive = true;
        for (int it = 0; alive && it < (fr.max_bounces + 2) * (SSS_MAX_STEPS + 8); it++)
        {
#if FILM_SER
            ReorderThread(uint(st), 3);  // threads in the same path state run together
#endif
            Hit q = hit_none(rtmax);
            if (trace)
            {
                // the relief this ray sees (field.slang), by its kind (1 camera, 2 bounce, 4 shadow, 8 subsurface step):
                // subsurface steps march only ridges and creases, coarser (grown fingertip on a 4090: 0.73 -> 0.53
                // s/spp, furrow contrast and picture unchanged at 256 spp; without relief there the furrows lose 21%)
                int rk = st == ST_NEE ? 4 : (st == ST_SSS ? 8 : (bounce == 0 ? 1 : 2));
                g_relief_on = (RELIEF_RAYS & rk) != 0 ? 1 : 0;
                g_relief_lod = (RELIEF_LOD_RAYS & rk) != 0 ? 1 : 0;
                g_relief_steps = rk == 8 ? RELIEF_WALK_STEPS : RECIPE_STEPS;
                g_relief_bisect = rk == 8 ? RELIEF_WALK_BISECT : 16;
                g_relief_parts = rk == 8 ? RELIEF_WALK_PARTS : 3;
                g_hair_skip = rk == 8 ? -2 : hair_skip;  // subsurface walks don't see hair (render.py)
                q = scene_query(ro, rdir, rtmin, rtmax, rshadow);
            }
            trace = false;
            bool next_path = false;  // set: continue the path from (o, d) at the next bounce
            if (st == ST_PATH) thin_hit = 0;
            if (st == ST_PATH && R.g_thin != 0 && q.kind != 0)
            {
                float op = cut_opacity(q);
                Col tg = thin_glass(q, rdir, lam);
                Col tp = Col(1.0 - op) + tg * op;
                float pp = min(colmax(tp), 1.0);
                if (pp > 0.0 && randf(rng) < pp)
                {
                    beta = beta * tp * (1.0 / pp);
                    float adv = q.t + THIN_STEP;
                    ro = ro + rdir * adv;
                    rtmax = rtmax - adv;
                    t_skip += adv;
                    rtmin = 0.0;
                    trace = true;
                    continue;
                }
                // a stopped path stands for the opaque share op of the surface: weight op / P(stop) (op = 1:
                // a thin wall's reflection, as before); only a thin wall's own transmission makes the hit thin
                if (pp > 0.0) beta = beta * (op / max(1.0 - pp, 1.0e-6));
                thin_hit = colmax(tg) > 0.0 ? 1 : 0;
            }
            if (st == ST_PATH)
            {
                h = q;
                h.t += t_skip;  // measured from the path vertex again
                t_skip = 0.0;
                hair_skip = -1;
                ul = sample4(si, stream_seed(pix, fr.seed, 1 + 2 * bounce));
                ub = sample4(si, stream_seed(pix, fr.seed, 2 + 2 * bounce));
                VolEvent vev;
                vev.kind = 0;
                vev.t = 0.0;
                vev.beta = float4(0.0);
                vev.le = float4(0.0);
                float vt = 0.0;
#if FEAT_LAMPS
                if (la.n_lamp_tris > 0 && bounce > 0)  // lamps add their light where a ray crosses one (not camera rays)
                {
                    float tl = h.kind != 0 ? h.t : 1.0e30;
                    LampHit lq = lamp_query(o, d, tl);
                    if (lq.ok == 1 && dot(lq.normal, d) < 0.0)
                    {
#if FEAT_VOL
                        vev = vol_run(o, d, 0.0, lq.t, vcol, vk, lam, FEAT_SPEC, 0, randi(rng), vol_beta(beta));
                        vt = lq.t;
                        beta = col4(vev.beta);
                        deposit_c(col4(vev.le), lam, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
                        radiance += col4(vev.le);
#endif
                        int lp = lq.prim;
                        int lm = R.g_tris[lp].w;
                        Col c = beta * mat_le(lm, lam) * spot_factor(lm, o);
                        if (vev.kind != 0) c = c * 0.0;
                        float cos_l = abs(dot(lq.normal, d));
                        float pdf_l = tri_light_pdf(o, n_prev, lp, lq.t, cos_l);
                        c = c * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l));
                        radiance += c;
                        deposit_c(c, lam, bounce, PASS_EMIT, R.g_mat_info[lm].x, pw_d, pw_g, pix, npix);
                    }
                }
#endif
#if FEAT_VOL
                if (vev.kind == 0)
                {
                    float tmx = h.kind != 0 ? h.t : 1.0e30;
                    vev = vol_run(o, d, vt, tmx, vcol, vk, lam, FEAT_SPEC, 0, randi(rng), vol_beta(beta));
                    beta = col4(vev.beta);
                    deposit_c(col4(vev.le), lam, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
                    radiance += col4(vev.le);
                }
                if (vev.kind == 2)
                {
                    alive = false;
                    continue;
                }
                if (vev.kind == 1)  // scattered in the medium: light sampling with the phase function, then a new direction
                {
                    if (bounce == last)
                    {
                        alive = false;
                        continue;
                    }
                    xs = o + vev.t * d;
                    if (bounce == 0)
                    {
                        pw_d = Col(-1.0);
                        pw_g = Col(0.0);
                    }
                    nee_on = 0;
                    if (any_light)
                    {
                        LampSample ls = sample_lamp(ul, xs, xs, float3(0.0), float3(0.0));
                        if (ls.pdf > 0.0)
                        {
                            float ph = hg_eval(vol_g(), dot(d, ls.wi));
                            float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ph * ph);
                            float tr = 1.0;
                            nee_on = 1;
                            ro = ls.o;
                            rdir = ls.wi;
                            rtmax = ls.dist * (1.0 - 1.0e-4);
                            nee_f = Col(1.0);
                            nee_le = lamp_le_c(ls, lam);
                            nee_sc = ph * tr * w / ls.pdf;
                            nee_lg = lamp_lg(ls.m);
                            nee_pd = pw_d;
                            nee_pg = pw_g;
                        }
                    }
                    nee_next = AFTER_VOL;
                    st = ST_NEE;
                }
#endif
                if (st == ST_PATH && h.kind == 0)
                {
#if FEAT_SPEC
                    Col c = beta * env_emit4(lam, d);
#else
                    Col c = beta * (la.env_dim.x != 0 ? env_map_rgb(d) : sky_rgb(d, fr.env.xyz));
#endif
                    if (la.env_dim.x != 0) c = c * env_mis(bounce, pdf_bsdf, d);
                    radiance += c;
                    deposit_c(c, lam, bounce, PASS_ENV, la.env_lg, pw_d, pw_g, pix, npix);
#if FEAT_LAMPS
                    if (la.sun_on != 0 && bounce > 0 && dot(d, la.sun_dir.xyz) >= la.sun_dir.w)
                    {
#if FEAT_SPEC
                        Col cs2 = beta * sun_emit4(lam) * sun_mis(bounce, pdf_bsdf);
#else
                        Col cs2 = beta * la.sun_rgb.xyz * sun_mis(bounce, pdf_bsdf);
#endif
                        radiance += cs2;
                        deposit_c(cs2, lam, bounce, PASS_EMIT, la.sun_lg, pw_d, pw_g, pix, npix);
                    }
#endif
                    alive = false;
                    continue;
                }
#if FEAT_HAIR
                if (st == ST_PATH && h.kind == 4)
                {
                    // FR8 strand: Huang 2022 near-field microfacet hair, pdf 1 for MIS as Cycles (render.py HAIR)
                    if (bounce == last)
                    {
                        alive = false;
                        continue;
                    }
                    x = o + h.t * d;
                    n = dot(h.normal, d) > 0.0 ? -h.normal : h.normal;
                    ng = n;
                    origin = x;  // rays leave a fibre from exactly its surface and skip its piece
                    hair_skip = h.prim;
                    fs.ok = 0;
                    fs.inst = -1;
                    float cov = 1.0e9;  // camera rays see a pixel's width of the fibre; later bounces use far field
                    if (bounce == 0) cov = h.t * tan_half / float(width) / h.fp.x;
                    int ci = R.g_st_curve[h.prim];
                    float4 hp = R.g_st_hair[ci];
                    float4 hq = R.g_st_hair2[ci];
#if FEAT_SPEC
                    float4 sig_h = hq.x * hair_pigment4(lam, HAIR_EU_A, HAIR_EU_K) + hq.y * hair_pigment4(lam, HAIR_PH_A, HAIR_PH_K);
                    albedo = exp(-4.0 * sig_h);
#else
                    float4 sig_h = float4(hp.x, hp.y, hp.z, hp.x);
                    albedo = exp(-4.0 * hp.xyz);  // the pigment's preview colour (render.py hair_preview)
#endif
                    hf = hair_frame(h.fn, n, -d, cov, sig_h, hp.w, hq.z);
#if !FEAT_SPEC
                    if (bounce == 0 && R.g_use_guides != 0)  // the denoiser's guides: the fibre's preview colour, normal
                    {
                        R.g_guide[pix] = R.g_guide[pix] + float4(albedo, 1.0);
                        R.g_guide[gpix + pix] = R.g_guide[gpix + pix] + float4(n, 0.0);
                    }
#endif
                    if (bounce == 0)  // hair is a glossy closure in Cycles' passes
                    {
                        pw_g = pw_d;
                        pw_d = pw_d * 0.0;
                    }
                    nee_on = 0;
                    if (any_light)
                    {
                        LampSample ls = sample_lamp(ul, origin, origin, float3(0.0), float3(0.0));
                        if (ls.pdf > 0.0)
                        {
                            nee_on = 1;
                            ro = ls.o;
                            rdir = ls.wi;
                            rtmax = ls.dist * (1.0 - 1.0e-4);
                            nee_f = Col(0.0);  // hair_eval once the shadow ray is through (render.py's stream order)
                            nee_le = lamp_le_c(ls, lam);
                            nee_sc = ls.pdf / (ls.pdf * ls.pdf + 1.0);  // w / pdf, w = pdf^2 / (pdf^2 + 1)
                            nee_lg = lamp_lg(ls.m);
                            nee_pd = pw_d;
                            nee_pg = pw_g;
                        }
                    }
                    nee_next = AFTER_HAIR;
                    st = ST_NEE;
                }
                else
#endif
                if (st == ST_PATH)
                {
                    x = o + h.t * d;
                    m = hit_mat(h);
                    if (mat_emits(m))
                    {
                        Col c = beta * mat_le(m, lam);
                        if (bounce > 0)
                        {
                            float cos_l = abs(dot(h.normal, d));
                            float pdf_l = tri_light_pdf(o, n_prev, h.prim, h.t, cos_l);
                            c = c * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l));
                        }
                        radiance += c;
                        deposit_c(c, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                    }
                    fs.ok = 0;
                    fs.inst = -1;
#if FEAT_SPEC
                    albedo = refl4(R.g_mat_refl[m].xyz, lam);
                    if (h.kind == 3)  // FR2: the field's tiles, a spectrum per texel blended like the RGB read
                    {
                        fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)
                                        : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR9: a shell's map
                        if (fs.ok == 1 && R.g_inst[h.prim].r.x > 0) albedo = field_refl4(fs, lam);
                    }
#else
                    albedo = R.g_mat_albedo[m].xyz;
                    if (h.kind == 3)  // FR2: the field's tiles
                    {
                        fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)
                                        : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR9: a shell's map
                        albedo = shade_colour(fs, albedo);
                    }
#endif
                    if (h.kind == 3 && fs.ok == 1 && R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_EMISSION] != 0)
                    {   // OpenPBR emission from the store's emission tiles (hit by paths only: not a sampled light)
                        float3 e3 = skin_at(fs, K_EMISSION, float3(0.0));
#if FEAT_SPEC
                        Col ce = beta * rgb_emit4(e3, lam);
#else
                        Col ce = beta * e3;
#endif
                        radiance += ce;
                        deposit_c(ce, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                    }
                    if (bounce == last)
                    {
                        alive = false;
                        continue;
                    }
                    n = h.normal;
                    if (dot(n, d) > 0.0) n = -n;
                    ng = n;
                    if (h.kind == 3)
                    {
                        FieldNormals fnr = field_normals(h.fg, h.normal, fs, d);
                        ng = fnr.ng;
                        n = fnr.n;
                    }
                    eps = h.eps;
                    origin = x + ng * eps;
                    force_sss = 0;
                    st = ST_SSS_IN;
#if !FEAT_SPEC
                    int guide = bounce == 0 ? R.g_use_guides : 0;  // the denoiser's guides (film.py guides=True)
#if FEAT_MAT
                    if (guide != 0 && R.g_mat_pidx[m] < 0) guide = 2;
#else
                    if (guide != 0) guide = 2;
#endif
                    if (guide == 2)
                    {
                        R.g_guide[pix] = R.g_guide[pix] + float4(albedo, 1.0);
                        R.g_guide[gpix + pix] = R.g_guide[gpix + pix] + float4(n, 0.0);
                    }
#endif
#if FEAT_MAT
                    int pid = R.g_mat_pidx[m];
                    if (pid >= 0)
                    {
                        // skin always walks (as pt.slang): its weight is not the Principled subsurface share
                        float sssw = R.g_mat_skb[m].z > 0.0 ? 1.0 : R.g_mat_sss[m].x;
                        PMat pm = R.g_pmats[pid];
                        if (fs.ok == 1)
                        {
                            float2 rmv = shade_roughmetal(fs, pm.roughness, pm.metallic);
                            pm.roughness = rmv.x;
                            pm.metallic = rmv.y;
                            float4 anv = shade_aniso(fs);  // painted marks: the lobe along them
                            if (anv.w >= 0.0) pm.aniso = anv.w;  // the tiles' 0 (painted isotropic) wins too
                            if (anv.w > 0.0) { pm.ax_x = anv.x; pm.ax_y = anv.y; pm.ax_z = anv.z; }
                            if (R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_MASK] != 0)  // OpenPBR coat_weight from the mask tiles
                                pm.coat_w *= clamp(skin_at(fs, K_MASK, float3(1.0, 1.0, 0.0)).y, 0.0, 1.0);
                        }
                        int back = thin_hit == 0 && dot(h.normal, d) > 0.0 ? 1 : 0;  // a thin wall has air on both sides
                        #if FEAT_SPEC
                        cl = closures_setup(pm, albedo, refl4(R.g_p_spec[pid].xyz, lam), refl4(R.g_p_coat[pid].xyz, lam),
                                            refl4(R.g_p_sheen[pid].xyz, lam), sssw, n, -d, back);
                        closures_spectral(cl, pm, lam, back, hero_only);
#else
                        cl = closures_setup(pm, c4(albedo), R.g_p_spec[pid], R.g_p_coat[pid], R.g_p_sheen[pid], sssw, n,
                                            -d, back);
#endif
#if !FEAT_SPEC
                        if (guide != 0)
                        {
                            R.g_guide[pix] = R.g_guide[pix] + float4(cl.col_d.xyz + cl.col_g.xyz + cl.col_t.xyz, 1.0);
                            R.g_guide[gpix + pix] = R.g_guide[gpix + pix] + float4(n, 0.0);
                        }
#endif
                        cl.thin = thin_hit;
                        n_pick = pm.transmission > 0.0 ? float3(0.0) : n;
                        nee_on = 0;
                        if (any_light)
                        {
                            LampSample ls = sample_lamp(ul, origin, x - ng * eps, ng, n_pick);
                            if (ls.pdf > 0.0)
                            {
                                BsdfEval ev = closures_eval(cl, ls.wi);
                                if (ev.f.x + ev.f.y + ev.f.z + ev.f.w > 0.0)
                                {
                                    float tr = 1.0;
                                    float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ev.pdf * ev.pdf);
                                    nee_on = 1;
                                    ro = ls.o;
                                    rdir = ls.wi;
                                    rtmax = ls.dist * (1.0 - 1.0e-4);
                                    nee_f = col4(ev.f);
                                    nee_le = lamp_le_c(ls, lam);
                                    nee_sc = tr * w / ls.pdf;
                                    nee_lg = lamp_lg(ls.m);
                                    nee_pd = pw_d;
                                    nee_pg = pw_g;
                                    if (bounce == 0)
                                    {
                                        nee_pd = col4(safe_div4(ev.f_d, ev.f));
                                        nee_pg = col4(safe_div4(ev.f_g, ev.f));
                                    }
                                }
                            }
                        }
                        nee_next = AFTER_PRIN;
                        st = ST_NEE;
                    }
#endif
                }
                if (st == ST_NEE)
                {
                    nee_b = beta;
                    rtmin = hair_skip >= 0 ? 0.0 : RAY_EPS;
                    rshadow = R.g_thin != 0 ? 0 : 1;  // through thin surfaces: nearest hits, one after another
                    trace = nee_on == 1;
                }
                continue;
            }
            if (st == ST_NEE)
            {
                if (nee_on == 1 && q.kind != 0 && R.g_thin != 0)
                {
                    Col tp = thin_pass(q, rdir, lam);
                    if (colmax(tp) > 0.0)
                    {
                        nee_b = nee_b * tp;
                        float adv = q.t + THIN_STEP;
                        ro = ro + rdir * adv;
                        rtmax = rtmax - adv;
                        t_skip += adv;
                        rtmin = 0.0;
                        trace = true;
                        continue;
                    }
                }
                if (nee_on == 1 && q.kind == 0)  // unblocked: tr = 1
                {
#if FEAT_HAIR
                    if (nee_next == AFTER_HAIR) nee_f = col4(hair_eval(hf, rdir, uint(randi(rng))));
#endif
                    float4 vtr = float4(1.0);
#if FEAT_VOL
                    vtr = vol_shadow(ro - rdir * t_skip, rdir, rtmax + t_skip, vcol, vk, randi(rng));
#endif
                    Col c = nee_b * col4(vtr) * nee_f * nee_le * nee_sc;
                    radiance += c;
                    deposit_c(c, lam, bounce + 1, PASS_EMIT, nee_lg, nee_pd, nee_pg, pix, npix);
                }
                nee_on = 0;
                t_skip = 0.0;
                if (nee_next == AFTER_VOL)
                {
#if FEAT_VOL
                    float3 nd = hg_sample(vol_g(), d, ub.x, ub.y);
                    pdf_bsdf = hg_eval(vol_g(), dot(d, nd));
                    if (!roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    o = xs;
                    d = nd;
                    n_prev = float3(0.0);
                    next_path = true;
#endif
                }
#if FEAT_HAIR
                else if (nee_next == AFTER_HAIR)
                {
                    HairSample hs = hair_sample(hf, ub, uint(randi(rng)));
                    if (hs.ok == 0)
                    {
                        alive = false;
                        continue;
                    }
                    beta = beta * col4(hs.w);
                    pdf_bsdf = 1.0;
                    if (!roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    o = origin;
                    d = hs.wo;
                    n_prev = float3(0.0);
                    next_path = true;
                }
#endif
                else if (nee_next == AFTER_PRIN)
                {
#if FEAT_MAT
                    BsdfSample bs = closures_sample(cl, ub);
                    if (bs.ok == 0)
                    {
                        alive = false;
                        continue;
                    }
                    if (fs.ok == 1)
                    {
                        if (bs.refract == 0 && bs.sss == 0 && dot(bs.wo, ng) <= 0.0)
                        {
                            alive = false;
                            continue;
                        }
                        if (R.g_ao == 1) beta = beta * shade_occlusion(fs);
                    }
                    beta = beta * col4(bs.w);
#if FEAT_SPEC
                    // a dispersive refraction: only the hero wavelength (lane 0) follows this direction (bs.w already
                    // holds lane 0 alone, with the other lanes' share: closures_spectral's disp_k)
                    if (bs.terminate == 1 && hero_only == 0)
                    {
                        beta = float4(beta.x, 0.0, 0.0, 0.0);
                        hero_only = 1;
                    }
#endif
                    if (bounce == 0)
                    {
                        pw_d = col4(bs.pd);
                        pw_g = col4(bs.pg);
                    }
                    if (bs.sss == 1)
                    {
                        force_sss = 1;
                        st = ST_SSS_IN;  // forced into the walk
                    }
                    else
                    {
                        pdf_bsdf = bs.pdf;
                        if (!roulette(beta, rng, bounce))
                        {
                            alive = false;
                            continue;
                        }
                        o = origin;
                        if (bs.refract == 1) o = x - ng * eps;
                        d = bs.wo;
                        n_prev = n_pick;
                        next_path = true;
                    }
#endif
                }
                else
                {
                    float3 nd = onb_cosine(n, ub.x, ub.y);
                    if (dot(nd, ng) <= 0.0)  // a normal tile bent the lobe under the surface: that share is lost
                    {
                        alive = false;
                        continue;
                    }
                    pdf_bsdf = max(dot(n, nd), 1.0e-8) / FILM_PI;
                    beta = beta * albedo;
                    if (fs.ok == 1 && R.g_ao == 1) beta = beta * shade_occlusion(fs);
                    if (!roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    o = origin;
                    d = nd;
                    n_prev = n;
                    next_path = true;
                }
            }
            else if (st == ST_SSS_IN)
            {
                st = ST_LAMB;
#if FEAT_SSS
                float4 msss = R.g_mat_sss[m];
                float sss_w = msss.x;
                float ior = msss.y;
                float rough = msss.z;
                ska = R.g_mat_ska[m];
                skb = R.g_mat_skb[m].xyz;
                if (h.kind == 3 && skb.z > 0.0)  // FR6: per-surface skin from the store's skin tiles
                {
                    fs.fp = relief_fp(h.t);  // C2: the footprint the march used
                    ska = shade_skin_a(fs, ska);
                    skb = shade_skin_b(fs, skb);
                }
                if (skb.z > 0.0) sss_w = 1.0;
                if (sss_w > 0.0 && (ub.z < sss_w || force_sss == 1))
                {
                    float ue1 = randf(rng);  // render.py draws them left to right
                    float ue2 = randf(rng);
                    float3 wo = sss_entry(n, -d, ior, rough, ue1, ue2);
                    if (dot(wo, wo) == 0.0)
                    {
                        alive = false;
                        continue;
                    }
                    float3 p_in = x - ng * eps;
                    float4 es4 = float4(0.0);  // layered skin: the epidermis's reduced scattering optical thickness
#if FEAT_SPEC
                    float4 r4 = refl4(R.g_mat_sss_rc[m].xyz, lam) * R.g_mat_sss_rc[m].w;
                    float4 sig = float4(1.0 / max(r4.x, 1.0e-9), 1.0 / max(r4.y, 1.0e-9), 1.0 / max(r4.z, 1.0e-9),
                                        1.0 / max(r4.w, 1.0e-9));
                    float4 a4 = float4(vdh_alpha(albedo.x), vdh_alpha(albedo.y), vdh_alpha(albedo.z), vdh_alpha(albedo.w));
                    epi4 = float4(0.0);
                    if (skb.z > 0.0)  // biophysical skin: real coefficients at each hero wavelength
                    {
                        float3 c0 = skin_coef(lam.x, ska, skb);
                        float3 c1 = skin_coef(lam.y, ska, skb);
                        float3 c2 = skin_coef(lam.z, ska, skb);
                        float3 c3 = skin_coef(lam.w, ska, skb);
                        sig = float4(c0.y, c1.y, c2.y, c3.y);
                        a4 = float4(c0.z, c1.z, c2.z, c3.z);
                        epi4 = float4(c0.x, c1.x, c2.x, c3.x) * skb.x;
                        es4 = float4(skin_epi_musp(lam.x), skin_epi_musp(lam.y), skin_epi_musp(lam.z),
                                     skin_epi_musp(lam.w)) * min(skb.x, R.g_skin_tb[0].w);
                    }
#else
                    float3 rad = R.g_mat_sss_r[m].xyz;
                    float4 sig = float4(1.0 / rad.x, 1.0 / rad.y, 1.0 / rad.z, 1.0 / rad.x);
                    float4 a4 = float4(vdh_alpha(albedo.x), vdh_alpha(albedo.y), vdh_alpha(albedo.z), vdh_alpha(albedo.x));
                    epi4 = float4(0.0);
                    if (skb.z > 0.0)  // biophysical skin, RGB preview: one wavelength per channel
                    {
                        float3 c0 = skin_coef(SKIN_RGB_NM.x, ska, skb);
                        float3 c1 = skin_coef(SKIN_RGB_NM.y, ska, skb);
                        float3 c2 = skin_coef(SKIN_RGB_NM.z, ska, skb);
                        sig = float4(c0.y, c1.y, c2.y, c0.y);
                        a4 = float4(c0.z, c1.z, c2.z, c0.z);
                        epi4 = float4(c0.x, c1.x, c2.x, c0.x) * skb.x;
                        es4 = float4(skin_epi_musp(SKIN_RGB_NM.x), skin_epi_musp(SKIN_RGB_NM.y),
                                     skin_epi_musp(SKIN_RGB_NM.z), skin_epi_musp(SKIN_RGB_NM.x)) *
                              min(skb.x, R.g_skin_tb[0].w);
                    }
#endif
                    epi_on = 0;
                    epi_back = 0;
                    if (es4.x > 0.0)
                    {
                        // layered skin: the scattering epidermis sends light back out (rc), straight through (tcd)
                        // or scattered through (tc - tcd); pick one by its mean share, weight by share per channel
                        float4 rc4, tc4;
                        for (int k = 0; k < 4; k++)
                        {
                            float4 sl = epi_slab(epi4[k], es4[k]);
                            rc4[k] = sl.x;
                            tc4[k] = sl.y;
                            erd4[k] = sl.z;
                            etd4[k] = sl.w;
                        }
                        float4 tcd4 = min(exp4(-(epi4 + es4)), tc4);
                        float4 tcs4 = tc4 - tcd4;
                        float mr = dot(rc4, float4(0.25));
                        float md = dot(tcd4, float4(0.25));
                        float ms = dot(tcs4, float4(0.25));
                        float tot = mr + md + ms;
                        float ue = randf(rng) * tot;
                        if (!(tot > 0.0))
                        {
                            alive = false;
                            continue;
                        }
                        if (ue < mr)  // back out of the epidermis, diffuse, where it came in
                        {
                            beta = beta * col4(rc4 * (tot / mr));
                            albedo = Col(1.0);
                            origin = x + n * RAY_EPS;
                            st = ST_LAMB;
                            continue;
                        }
                        if (ue < mr + md)
                            beta = beta * col4(tcd4 * (tot / md));
                        else
                        {
                            beta = beta * col4(tcs4 * (tot / ms));
                            wo = onb_cosine(-n, randf(rng), randf(rng));
                        }
                        epi_on = 1;
                        wk_sig = sig;
                        wk_a4 = a4;
                    }
                    else
                    {
                        float4 t_in = exp4(-epi4 / max(abs(dot(wo, n)), 0.2));
                        beta = beta * col4(t_in);
                    }
                    if (h.kind == 1) p_in = x - n * min(RAY_EPS, 0.01 / maxc4(sig));
                    if (h.kind == 3) p_in = x - ng * min(RAY_EPS, 0.01 / maxc4(sig));
                    wk = sss_begin(p_in, n, wo, sig, a4, walk_beta(beta), randi(rng));
                    sss_prepare(wk);
                    if (wk.done != 0)
                    {
                        alive = false;
                        continue;
                    }
                    st = ST_SSS;
                    ro = wk.rp;
                    rdir = wk.rd;
                    rtmin = 0.0;
                    rtmax = wk.tmax;
                    rshadow = 0;
                    trace = true;
                }
#endif
                continue;
            }
            else if (st == ST_SSS)
            {
#if FEAT_SSS
                sss_advance(wk, q);
                if (wk.done == 0) sss_prepare(wk);
                if (wk.done == 2)
                {
                    alive = false;
                    continue;
                }
                if (wk.done == 0)
                {
                    ro = wk.rp;
                    rdir = wk.rd;
                    rtmin = 0.0;
                    rtmax = wk.tmax;
                    trace = true;
                    continue;
                }
                if (epi_on != 0)
                {
                    // layered skin: under the epidermis the light goes out (td) or back down (rd) into a new walk
                    float mt = dot(etd4, float4(0.25));
                    float mb = dot(erd4, float4(0.25));
                    float tot = mt + mb;
                    if (!(tot > 0.0))
                    {
                        alive = false;
                        continue;
                    }
                    if (epi_back < 8 && randf(rng) * tot < mb)
                    {
                        epi_back++;
                        float3 nb = wk.res.n;
                        float3 db = onb_cosine(-nb, randf(rng), randf(rng));
                        float4 bb = wk.res.beta * erd4 * (tot / mb);
                        wk = sss_begin(wk.res.x - nb * min(RAY_EPS, 0.01 / maxc4(wk_sig)), nb, db, wk_sig, wk_a4, bb,
                                       randi(rng));
                        sss_prepare(wk);
                        if (wk.done != 0)
                        {
                            alive = false;
                            continue;
                        }
                        ro = wk.rp;
                        rdir = wk.rd;
                        rtmin = 0.0;
                        rtmax = wk.tmax;
                        trace = true;
                        continue;
                    }
                    beta = col4(wk.res.beta * etd4 * (tot / mt));
                }
                else
                {
                    float4 t_out = exp4(-epi4 / max(abs(dot(wk.res.d, wk.res.n)), 0.2));
                    beta = col4(wk.res.beta * t_out);
                }
                x = wk.res.x;
                n = wk.res.n;
                ng = n;
                albedo = Col(1.0);
                origin = x + n * RAY_EPS;
#endif
                st = ST_LAMB;
                continue;
            }
            else if (st == ST_LAMB)
            {
                nee_on = 0;
                if (any_light)
                {
                    LampSample ls = sample_lamp(ul, origin, origin, float3(0.0), n);
                    float cos_x = dot(n, ls.wi);
                    if (ls.pdf > 0.0 && cos_x > 0.0)
                    {
                        float tr = 1.0;
                        float pdf_b = cos_x / FILM_PI;
                        float w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pdf_b * pdf_b);
                        nee_on = 1;
                        ro = ls.o;
                        rdir = ls.wi;
                        rtmin = RAY_EPS;
                        rtmax = ls.dist * (1.0 - 1.0e-4);
                        rshadow = R.g_thin != 0 ? 0 : 1;
                        nee_b = beta;
                        nee_f = albedo;
                        nee_le = lamp_le_c(ls, lam);
                        nee_sc = cos_x / FILM_PI * tr * w / ls.pdf;
                        nee_lg = lamp_lg(ls.m);
                        nee_pd = pw_d;
                        nee_pg = pw_g;
                    }
                }
                nee_next = AFTER_LAMB;
                st = ST_NEE;
                trace = nee_on == 1;
                continue;
            }
            if (next_path)
            {
                bounce += 1;
                if (bounce >= fr.max_bounces + 2)
                {
                    alive = false;
                    continue;
                }
                rng = rand_pcg(rng);  // trace(..., wp.randi(rng), ...)
                st = ST_PATH;
                ro = o;
                rdir = d;
                rtmin = hair_skip >= 0 ? 0.0 : RAY_EPS;
                rtmax = 1.0e30;
                rshadow = 0;
                trace = true;
            }
        }
#if FEAT_SPEC
        total += xyz_of(radiance, lam);
#else
        total += radiance;
#endif
    }
    R.g_accum[pix] = R.g_accum[pix] + float4(total, 0.0);
}
