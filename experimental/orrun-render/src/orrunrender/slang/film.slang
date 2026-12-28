// SPDX-License-Identifier: GPL-3.0-or-later
// Orrastra Render's film mode on Slang: render.py's render_kernel (RGB) for full scenes, line for line, so the same seed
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
import ground;
import principled;
import lights;
import scene;
import sss;
import volume;
import spectral;
import hair;
import hole;
import glow;
import portal;
import night;
import lens;

#ifndef FEAT_SSS
#define FEAT_SSS 1
#endif
#ifndef FEAT_SKIN  // biophysical layered skin (skin_coef, epidermis slab): ~90 registers on the 4090
#define FEAT_SKIN 1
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
// Lamps in fog: their direct light on each path segment through the volume by equiangular sampling (Kulla & Fajardo
// 2012) instead of at the scatter events delta tracking picks (those keep only the sun and HDRI)
#ifndef VOL_EQUI
#define VOL_EQUI 1
#endif
#ifndef FEAT_WET  // rain on surfaces (scene.WetMap)
#define FEAT_WET 0
#endif
#ifndef FEAT_HAIR
#define FEAT_HAIR 0
#endif
#ifndef FEAT_HOLE  // a black hole that bends light (hole.py)
#define FEAT_HOLE 0
#endif
#ifndef FEAT_GLOW  // particles and curves (glow.py Glows)
#define FEAT_GLOW 0
#endif
#ifndef FEAT_ENERGY  // energy surfaces (glow.py EnergySurface)
#define FEAT_ENERGY 0
#endif
#ifndef FEAT_NIGHT  // the night sky: stars, milky way, moons (night.py)
#define FEAT_NIGHT 0
#endif
#ifndef FEAT_STARS  // stars behind everything (hole.py Stars)
#define FEAT_STARS 0
#endif
#ifndef FEAT_PORTAL  // see-through portals (portal.py)
#define FEAT_PORTAL 0
#endif
#ifndef FEAT_VIS  // things hidden from some rays, light linking (controls.py Visibility)
#define FEAT_VIS 0
#endif
#ifndef FEAT_ALPHA  // transparent film, holdouts, shadow catchers
#define FEAT_ALPHA 0
#endif
#ifndef FEAT_CTL  // light-path settings (controls.py Controls)
#define FEAT_CTL 0
#endif
#ifndef FEAT_LINE  // drawn lines (controls.py LineStyle)
#define FEAT_LINE 0
#endif
#ifndef FEAT_SHOWN  // lamps the camera sees
#define FEAT_SHOWN 0
#endif
#ifndef FEAT_GRAPH  // looks made of nodes (matgraph.py)
#define FEAT_GRAPH 0
#endif
// Scenes with a black hole or glowing points and curves split the directions at a surface by the density its BSDF samples
// them with: above SHARP_PDF (a mirror, polished metal, glass) only the BSDF's own rays bring light, and those are bent
// and see small glowing things themselves; below it rays go straight and the usual light samples (MIS) hold.
#define SHARP_SPLIT (FEAT_HOLE != 0 || FEAT_STARS != 0 || FEAT_GLOW != 0 || FEAT_ENERGY != 0 || FEAT_PORTAL != 0)
#ifndef SHARP_PDF
#define SHARP_PDF 10.0
#endif
bool sharp(float pdf_b) { return SHARP_SPLIT && pdf_b > SHARP_PDF; }
// the share of a BSDF ray's light next to light samples of density pdf_l
float mis_bsdf(float pdf_b, float pdf_l) { return sharp(pdf_b) ? 1.0 : pdf_b * pdf_b / (pdf_b * pdf_b + pdf_l * pdf_l); }

// the share of a light sample (density pl) on material m next to BSDF rays of density pb. The stand-ins for glowing
// things (glow.py proxies) are met by light samples alone
float mis_light(LampSample ls, float pl, float pb)
{
    if (sharp(pb)) return 0.0;
#if FEAT_GLOW || FEAT_ENERGY
    if (ls.m >= 0 && R.g_mat_info[ls.m].z != 0)  // (closer than a stand-in is wide, it says nothing about the light: no peak)
    {
        float d2 = ls.dist * ls.dist;
        return d2 / max(d2, 2.0 * R.g_tri_area[ls.tri]);
    }
#endif
    return pl * pl / (pl * pl + pb * pb);
}

#if FEAT_PORTAL
#ifndef PORTAL_SHARE
#define PORTAL_SHARE 0.4  // light samples at a surface that look for light through a portal
#endif
// the chance that a light sample takes the way a path ray took, ``passed`` portals after its last vertex (0 or 1)
float portal_sel(int passed, int samples)
{
    if (samples == 0) return 1.0;
    return passed == 0 ? 1.0 - PORTAL_SHARE : PORTAL_SHARE / float(portal_n());
}
static const int PORTAL_MAX = 48;  // portals one path passes (two that face each other never end)

// A light sample at a surface: straight, or through way ``via`` (>= 0). Then ``ls`` is as seen from the far side, where the
// surface's image is, and near_o, near_wi, near_t lead from the surface to the disc; its density is of the whole choice.
LampSample portal_lamp(float4 ul, float3 origin, float3 back, float3 n_side, float3 n_pick, inout uint rng, out int via,
                       out float3 near_o, out float3 near_wi, out float near_t)
{
    via = -1;
    float u = randf(rng);
    LampSample ls;
    if (u >= PORTAL_SHARE)
    {
        ls = sample_lamp(ul, origin, back, n_side, n_pick);
        ls.pdf *= 1.0 - PORTAL_SHARE;
        near_o = ls.o;
        near_wi = ls.wi;
        near_t = ls.dist * (1.0 - 1.0e-4);
        return ls;
    }
    int n = portal_n();
    via = min(int(u / PORTAL_SHARE * float(n)), n - 1);
    ls = sample_lamp(ul, portal_point(via, origin), portal_point(via, back), portal_turn(via, n_side), portal_turn(via, n_pick));
    near_o = portal_unpoint(via, ls.o);
    near_wi = portal_unturn(via, ls.wi);
    near_t = portal_at(via, near_o, near_wi);
    if (near_t <= RAY_EPS || near_t * portal_scale(via) >= ls.dist) ls.pdf = 0.0;
    ls.pdf *= PORTAL_SHARE / float(n);
    return ls;
}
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
    int pix0;   // this dispatch's first pixel (row-major): a slice of the frame, so no dispatch runs long (Windows TDR)
    int pix_n;  // its pixel count
    int row_stride;  // > 1: slices take every row_stride-th row (mod height), so each slice mixes the frame's costs
    float clamp_direct;    // render settings: largest light a sample takes at its first hit (0: no limit)
    float clamp_indirect;  // ... after it
    int adapt_n;  // adaptive sampling: > 0 = this pass samples only R.g_active[0 .. adapt_n) (pix0 / pix_n index it)
    int adapt_half;  // 1: also add the odd samples to R.g_half (Cycles' half buffer for the per-pixel error)
    int motion; // motion blur (motion.py): 1 = paths sample a moment in the shutter, 2 = the camera moves too
    float4 cam_mp0;  // camera keys over the shutter (open, frame, close): position, w = tan(fov / 2)
    float4 cam_mp1;
    float4 cam_mp2;
    float4 cam_mq0;  // basis (right, up, back columns) as a quaternion
    float4 cam_mq1;
    float4 cam_mq2;
    int4 ctl0;    // most bounces: diffuse, glossy, transmission, volume
    int4 ctl1;    // most see-through surfaces, bounces before the short look at the sky (0: off), CTL_* flags
    float4 ctl2;  // light threshold, 1 / filter glossy, how far the short look goes, how much of the sky it takes
    int4 whole;   // a tile's corner in the whole picture and that one's size (0: the frame is all of it): its random numbers
    float4 ctl3;  // clearest glass's roughness, the widest line's half width (radians a pixel's step)
};
static const int CTL_NO_REFLECT_CAUSTICS = 1, CTL_NO_REFRACT_CAUSTICS = 2, CTL_CLEAR = 4, CTL_CLEAR_GLASS = 8,
                 CTL_CATCH_ONLY = 16;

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

// A light contribution: to the path's radiance and its light passes, clamped as the render settings say (Cycles'
// clamping: "direct" = light at the first hit, its own emission included (deposit bounce <= 1), "indirect" = the
// rest; the colour is scaled so its largest channel is at most the limit; 0 = off)
void add_light(inout Col radiance, Col c, float4 lam, int bounce, int src, int group, Col wd, Col wg, int pix, int npix)
{
    float lim = bounce <= 1 ? g_film.clamp_direct : g_film.clamp_indirect;
    if (lim > 0.0)
    {
        float mx = max(max(c.x, c.y), c.z);
#if FEAT_SPEC
        mx = max(mx, c.w);
#endif
        if (mx > lim) c = c * (lim / mx);
    }
    radiance += c;
    deposit_c(c, lam, bounce, src, group, wd, wg, pix, npix);
}

// The denoiser's guides (R.g_guide: colours, then normals): what a pixel shows. Clear glass and mirrors are looked
// through, to what is seen in them, tinted by the way there: a guide that stops at the glass says nothing of what is
// behind it, and the denoiser smears it.
static const float GUIDE_ALPHA = 0.01;  // a lobe this narrow (GGX alpha: roughness 0.1) shows a picture, not a blur
static const float GUIDE_PDF = 4.0;     // and a ray it sent is denser than any matte or blurry lobe's

// ``c`` and ``n`` seen by a path that weighs ``tint`` (guides() divides the normals by those weights)
void guide_add(int pix, int npix, float3 tint, float3 c, float3 n)
{
    float w = max(tint.x, max(tint.y, tint.z));
    R.g_guide[pix] = R.g_guide[pix] + float4(tint * c, w);
    R.g_guide[npix + pix] = R.g_guide[npix + pix] + float4(w * n, 0.0);
}

// things that glow and have no surface: their light, squeezed under 1
void guide_glow(int pix, float3 c)
{
    R.g_guide[pix] = R.g_guide[pix] + float4(c / (1.0 + max(c.x, max(c.y, c.z))), 0.0);
}

// what the path's weight has become since the camera (a lens fringe starts with whole channels at 0)
float3 guide_tint(float3 beta, float3 beta0)
{
    return float3(beta0.x > 0.0 ? beta.x / beta0.x : 1.0, beta0.y > 0.0 ? beta.y / beta0.y : 1.0,
                  beta0.z > 0.0 ? beta.z / beta0.z : 1.0);
}

// how much of what a surface sends back is a sharp picture of something else
float guide_clear(Closures c)
{
    float all = c.s_sheen + c.s_coat + c.s_metal + c.s_glass + c.s_spec + c.s_diff + c.s_sss;
    float clear = (max(c.coat_alpha, c.coat_ay) <= GUIDE_ALPHA ? c.s_coat : 0.0)
                + (max(c.metal_alpha, c.metal_ay) <= GUIDE_ALPHA ? c.s_metal : 0.0)
                + (max(c.glass_alpha, c.glass_ay) <= GUIDE_ALPHA ? c.s_glass : 0.0)
                + (max(c.spec_alpha, c.spec_ay) <= GUIDE_ALPHA ? c.s_spec : 0.0);
    return all > 0.0 ? clear / all : 0.0;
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

// a light sample at a surface or in a volume: the lamps, or glowing gas (material LAMP_GAS; ``tri`` is the volume). Half go to
// each where there are both; ``g_lamp_k`` makes up for it
static const int LAMP_GAS = -3;
static float g_lamp_k = 1.0;
LampSample film_lamp(float4 ul, float3 origin, float3 back, float3 n_side, float3 n_pick, inout uint rng)
{
#if FEAT_VOL
    if (VOL_LIGHT)
    {
        LampInfo la = R.g_lamps[0];
        float pv = la.n_lights > 0 || la.sun_on != 0 || la.env_dim.x != 0 ? 0.5 : 1.0;
        bool gas = randf(rng) < pv;
        g_lamp_k = 1.0 / (gas ? pv : 1.0 - pv);
        if (gas)
        {
            float u = randf(rng);
            float3 r = float3(randf(rng), randf(rng), randf(rng));
            VolLight vl = vol_light(u, r);
            LampSample ls = (LampSample)0;
            ls.o = dot(vl.y - origin, n_side) < 0.0 ? back : origin;
            float3 w = vl.y - ls.o;
            float d2 = max(dot(w, w), 1.0e-20);
            ls.dist = sqrt(d2);
            ls.wi = w / ls.dist;
            ls.pdf = vl.p * d2;
            ls.f = vl.deep;
            ls.m = LAMP_GAS;
            ls.tri = vl.vol;
            return ls;
        }
    }
#endif
    return sample_lamp(ul, origin, back, n_side, n_pick);
}

// what is on lamp m and in its way (lights.slang lamp_filter), as the picture's film counts it
Col lamp_through(int m, float3 x, float3 w, float dist, float4 lam)
{
    float3 f = lamp_filter(m, x, w, dist);
#if FEAT_SPEC
    float most = max(f.x, max(f.y, f.z));
    return most > 0.0 ? rgb_refl4(f / max(most, 1.0), lam) * max(most, 1.0) : Col(0.0);
#else
    return f;
#endif
}

Col lamp_le_bare(LampSample ls, float4 lam)
{
#if FEAT_VOL
    if (VOL_LIGHT)
    {
        if (ls.m == LAMP_GAS) return col4(vol_light_le(ls.tri, ls.o + ls.wi * ls.dist, lam, FEAT_SPEC)) * (ls.f * g_lamp_k);
        ls.f *= g_lamp_k;
#if FEAT_SPEC
        if (ls.m < 0) return (ls.m == -2 ? env_emit4(lam, ls.wi) : sun_emit4(lam)) * g_lamp_k;
#else
        if (ls.m < 0) return lamp_le(ls) * g_lamp_k;
#endif
    }
#endif
#if FEAT_SPEC
    if (ls.m == -2) return env_emit4(lam, ls.wi);
    if (ls.m < 0) return sun_emit4(lam);
    return mat_emit4(ls.m, lam) * ls.f;
#else
    return lamp_le(ls);
#endif
}

Col lamp_le_c(LampSample ls, float4 lam)
{
    Col e = lamp_le_bare(ls, lam);
    if (LAMP_FX && ls.m >= -1) e = e * lamp_through(ls.m, ls.o, ls.wi, ls.dist, lam);
    return e;
}


// a colour as the picture's film counts it
float3 alpha_rgb(Col c)
{
#if FEAT_SPEC
    return float3(dot(c, float4(0.25)));
#else
    return c;
#endif
}

// Cycles' light threshold: a light sample worth less is taken by chance only, and counts more then
bool light_worth(float most, inout uint rng, inout float scale)
{
    float need = g_film.ctl2.x;
    if (need <= 0.0 || most >= need) return true;
    float p = most / need;
    if (randf(rng) >= p) return false;
    scale /= p;
    return true;
}

int hit_mat(Hit h)
{
    if (SCENE_FIELDS && h.kind == 3) return R.g_inst[h.prim].mat;
#if FEAT_GLOW
    if (h.kind == 5) return int(R.g_gl_c[h.prim].w);
#endif
    return R.g_tris[h.prim].w;
}

static const int VIS_CAMERA = 1, VIS_DIFFUSE = 2, VIS_GLOSSY = 4, VIS_TRANS = 8, VIS_VOLUME = 16, VIS_SHADOW = 32,
                 VIS_HOLDOUT = 64, VIS_CATCHER = 128, VIS_NO_SHADOW = 256, VIS_SHOWN = 512;
#if FEAT_VIS || FEAT_ALPHA
int4 vis_of(Hit h)
{
    if (h.kind == 4) return R.g_vis[int(R.g_st_hair2[R.g_st_curve[h.prim]].w)];
    return R.g_vis[1 + hit_mat(h)];
}

int vis_lamp(int m) { return R.g_vis[1 + m].x; }

// how much lamp m lights what a ray of kind ``ray`` left (Blender's Diffuse, Glossy and Transmission of a light)
float lamp_share_of(int m, int ray)
{
    float3 k = lamp_share(m);
    return ray == VIS_DIFFUSE ? k.x : (ray == VIS_GLOSSY ? k.y : (ray == VIS_TRANS ? k.z : 1.0));
}

// does light ``lm`` (material, or -1 the sun) light what has row v?
bool vis_lit(int4 v, int lm)
{
    if (lm < -1) return true;
    int g = R.g_vis[1 + lm].w;
    return g < 0 || ((v.y >> g) & 1) != 0;
}

// does a ray of kind ``ray`` (VIS_*) go through this hit as if it were not there? ``lm``: the light a shadow ray goes to
bool vis_skip(Hit h, int ray, int lm)
{
    if (h.kind == 0 || h.kind == 5) return false;
    int4 v = vis_of(h);
    if ((v.x & ray) != 0) return true;
    if ((g_film.ctl1.z & CTL_CATCH_ONLY) != 0 && (v.x & VIS_CATCHER) == 0) return true;
    if (ray == VIS_SHADOW && lm >= -1)
    {
        if ((R.g_vis[1 + lm].x & VIS_NO_SHADOW) != 0) return true;
        int g = R.g_vis[1 + lm].w;
        return g >= 0 && ((v.z >> g) & 1) == 0;
    }
    return false;
}
#endif

#if FEAT_SPEC
#define SKIN_ASKED(c) (c)
#else
#define SKIN_ASKED(c) ((c).xyzx)
#endif

static const float THIN_STEP = 1.0e-5;  // past a thin surface before the ray goes on (scene units)

#if FEAT_SSS
// Whether q is no wall for a walk under a brick field's surface: a mesh lying in it (a hair card dipping into the skin), and
// for the skin of a body drawn on its mesh (`in_skin`) its other parts where they reach into the skin (an eyeball behind a
// lid). `inside` counts the parts the walk is in: one met from within that it never went into closes the skin (a nail).
bool walk_passes(Hit q, float3 d, int in_field, int in_skin, inout int inside)
{
    if (in_field == 0) return false;
    if (q.kind == 1) return true;
    if (!SCENE_SHELLS || in_skin == 0 || q.kind != 3) return false;
    int s = R.g_inst_shell[q.prim];
    if (s < 0 || R.g_sh_on[s] == 0 || R.g_mat_skb[R.g_inst[q.prim].mat].z > 0.0) return false;
    if (dot(q.fg, d) < 0.0)
    {
        inside++;
        return true;
    }
    if (inside == 0) return false;
    inside--;
    return true;
}
#endif

// OpenPBR thin_walled: what a thin transmissive surface hit along d lets straight through (transmission x
// (1 - Fresnel) x base colour); 0 for every other surface. Path rays pass it with this chance, shadow rays with this
// weight, so skin under a nail plate gets direct light (a solid dielectric only gets it as caustics).
// OpenPBR geometry_opacity at a hit: the store's openpbr_mask tiles on a field, else the material's
float cut_opacity(Hit h)
{
    if (R.g_thin == 0 || h.kind == 0) return 1.0;
    if (SCENE_FIELDS && h.kind == 3 && R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_MASK] != 0)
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
    PMat pm = pmat_lobes(R.g_pmats[pid]);
    if (pm.thin == 0.0 || pm.transmission <= 0.0) return Col(0.0);
    float f = fresnel_dielectric(abs(dot(h.normal, d)), max(pm.ior, 1.0e-5)).x;
#if FEAT_SPEC
    Col tint = refl4(R.g_mat_refl[m].xyz, lam);
#else
    Col tint = R.g_mat_albedo[m].xyz;
#endif
    return tint * (sat(pm.transmission) * (1.0 - f));
}

// Beer-Lambert: what a path keeps over ``t`` inside a transmissive solid of absorption ``sig`` (RGB, 1/unit); in
// spectral renders each wavelength reads the RGB curve piecewise linearly (b 450, g 550, r 610 nm)
Col absorb(float3 sig, float t, float4 lam)
{
#if FEAT_SPEC
    float4 s4;
    for (int k = 0; k < 4; k++)
    {
        float l = lam[k];
        s4[k] = l < 450.0 ? sig.z : (l < 550.0 ? lerp(sig.z, sig.y, (l - 450.0) / 100.0)
                                     : (l < 610.0 ? lerp(sig.y, sig.x, (l - 550.0) / 60.0) : sig.x));
    }
    return exp(-s4 * t);
#else
    return exp(-sig * t);
#endif
}

// the absorption of the transmissive solid a hit's material is (0 for any other)
float3 mat_sigma(Hit h)
{
    if (h.kind == 0) return float3(0.0);
    int pid = R.g_mat_pidx[hit_mat(h)];
    if (pid < 0) return float3(0.0);
    PMat pm = pmat_lobes(R.g_pmats[pid]);
    return pm.transmission > 0.0 && pm.thin == 0.0 ? float3(pm.sig_r, pm.sig_g, pm.sig_b) : float3(0.0);
}

#if FEAT_GRAPH
#include "matgraph.slang"

// what a look made of nodes lets straight through
Col mg_through(Hit h, float3 o, float3 d, float came, MgPath path, float4 lam)
{
    return mg_col(mg_cover(mg_in(h, o, d, came, path), 0.0).through, lam);
}
#if !FEAT_SPEC && FEAT_MAT && MG_MANY > 1
#define MG_TOGETHER 1

// One lobe of a look towards ``wi``, set up as the path's own lobe is
BsdfEval mg_eval(MgIn s, int k, float3 d, int back, float3 wi)
{
    MgLobe l = mg_lobe_default(s);
    mg_lobe(s, k, l);
    float3 n = dot(l.n, l.n) > 1.0e-12 ? normalize(l.n) : s.N;
    float nv = dot(n, -d);
    if (nv < 0.01) n = normalize(n - d * (0.01 - nv));
    if (l.mode == MG_TRANSLUCENT) n = -n;
    if (l.mode == MG_TOON || l.mode == MG_TOON_GLOSSY) return mg_toon_eval(l, n, -d, wi);
    PMat pm = pmat_lobes(l.pm);
    Closures c = closures_setup(pm, c4(l.base), c4(l.spec), c4(l.coat), c4(l.sheen), l.sss, n, -d, back);
    c.thin = pm.thin > 0.0 ? 1 : 0;
    if (l.mode == MG_REFRACT)
    {
        c.only_t = 1;
        c.w_glass = float4(1.0 / max(c.glass_es, 1.0e-9));
    }
    return closures_eval(c, wi);
}
#endif
#endif

// What passes straight through a hit: a cut-out's 1 - opacity, plus the thin wall's transmission on the rest
Col thin_pass(Hit h, float3 d, float4 lam)
{
    float op = cut_opacity(h);
    return Col(1.0 - op) + thin_glass(h, d, lam) * op;
}

#if FEAT_LINE
// Does this camera sample lie on a drawn line? Rays a line's half width to every side say what is next to it: another
// thing, a sharp bend, or a part that stands in front (Choudhury and Parker 2009). The line belongs to the nearer side.
bool line_at(Hit a, float3 o, float3 d, float3 right, float3 up, float u, out float3 ink)
{
    ink = float3(0.0);
    float widest = g_film.ctl3.y;
    int ma = a.kind == 0 || a.kind == 5 ? -1 : (a.kind == 4 ? int(R.g_line[0].x) : hit_mat(a));
    float own = ma >= 0 ? R.g_line[2 + 2 * ma].w : 0.0;
    float turn = u * 0.785398;
    for (int k = 0; k < 16; k++)
    {
        float r = k < 8 ? widest : (own > 0.0 && own < widest ? own : 0.5 * widest);
        float g = turn + float(k) * 0.785398;
        float3 e = normalize(d + (right * cos(g) + up * sin(g)) * r);
        Hit b = scene_query(o, e, RAY_EPS, 1.0e30, 0);
        int mb = b.kind == 0 || b.kind == 5 ? -1 : (b.kind == 4 ? int(R.g_line[0].x) : hit_mat(b));
        if (ma < 0 && mb < 0) continue;
        bool a_near = mb < 0 || (ma >= 0 && a.t <= b.t);
        int m = a_near ? ma : mb;
        float4 l0 = R.g_line[2 + 2 * m], l1 = R.g_line[3 + 2 * m];
        if (l0.w <= 0.0 || r > l0.w * 1.0001) continue;
        float ga = ma >= 0 ? R.g_line[3 + 2 * ma].w : -1.0, gb = mb >= 0 ? R.g_line[3 + 2 * mb].w : -1.0;
        bool edge = false;
        if (ga != gb) edge = l1.x > 0.0;
        else
        {
            float3 na = dot(a.normal, d) > 0.0 ? -a.normal : a.normal, nb = dot(b.normal, e) > 0.0 ? -b.normal : b.normal;
            edge = dot(na, nb) < l1.y;
            if (l1.z > 0.0)
            {
                float3 step = (o + e * b.t) - (o + d * a.t);
                edge = edge || min(abs(dot(step, na)), abs(dot(step, nb))) > l1.z;
            }
        }
        if (edge)
        {
            ink = l0.xyz;
            return true;
        }
    }
    return false;
}
#endif

// Film v2 knobs (film.py rr_start, rr_sqrt). Cycles (path_state_continuation_probability) starts at its bounce 2
// and continues with min(sqrt(largest throughput), 1).
#if FEAT_WET
// Rings that raindrops make in standing water: tilt of the surface at x [m] at time t [s] with ``rate`` mm/h falling.
// Every cell of three grids has a drop now and then; its ring runs out at 0.22 m/s and dies in half a second.
// (the same function in app/vk/shaders/film.slang and orrunrender's film.slang)
uint ring_hash(int3 c, uint k)
{
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu ^ k * 0x9e3779b9u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return h;
}

float2 ripple_tilt(float2 x, float t, float rate)
{
    static const float LIFE = 0.5, SPEED = 0.22;
    float2 tilt = float2(0.0);
    if (rate <= 0.0) return tilt;
    float share = 1.0 - exp(-rate / 12.0);
    for (int g = 0; g < 3; g++)
    {
        float size = 0.11 + 0.05 * float(g);
        int2 home = int2(floor(x / size));
        for (int k = 0; k < 9; k++)
        {
            int2 c = home + int2(k % 3 - 1, k / 3 - 1);
            float turn = t / LIFE + float(ring_hash(int3(c, g), 7u) & 0xffffu) / 65536.0;
            int n = int(floor(turn));
            uint h = ring_hash(int3(c, g + 8 * n), 1u);
            if (float(h & 0xffu) / 256.0 >= share) continue;
            float age = turn - float(n);
            float2 at = (float2(c) + float2(float((h >> 8) & 0xfffu), float(h >> 20)) / 4096.0) * size;
            float2 d = x - at;
            float r = max(length(d), 1e-4), s = (r - SPEED * LIFE * age) / 0.009;
            tilt += d / r * (0.35 * (1.0 - age) * (1.0 - age) * sin(3.6 * s) * exp(-s * s));
        }
    }
    return tilt;
}

// 0 dry .. 1 soaked, and on to 2 in a puddle
float wet_at(float3 x, float3 n)
{
    float4 a = R.g_wet_info[0], b = R.g_wet_info[1];
    float open = smoothstep(0.1, 0.6, n.z);
    float2 g = (x.xy - a.xy) * a.z - 0.5;
    int2 dim = int2(b.xy);
    if (any(g < -0.5) || any(g > b.xy - 0.5)) return a.w * open;
    int2 i = int2(floor(g));
    float2 f = g - float2(i);
    float low = 1.0e30, w = 0.0;
    for (int k = 0; k < 4; k++)
    {
        int2 o = int2(k & 1, k >> 1);
        int2 c = clamp(i + o, int2(0), dim - 1);
        float2 hw = R.g_wet[c.y * dim.x + c.x];
        low = min(low, hw.x);
        w += hw.y * (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
    }
    return x.z < low - 1.5 * b.z ? 0.0 : w * open;
}

// A soaked surface (Lekner and Dorf 1988): light scattered back is partly caught under the film of water and goes
// through the surface again. Polished surfaces are already as dark as wet. (orrunfx weather/ground.py, same numbers.)
Col wet_albedo(Col a, float wet, float rough)
{
    return lerp(a, 0.98 * a * (1.0 - 0.4744) / (Col(1.0) - 0.4744 * a), Col(wet * smoothstep(0.3, 0.7, rough)));
}
#endif

#ifndef FILM_RR_START
#define FILM_RR_START 3
#endif
#ifndef FILM_RR_SQRT
#define FILM_RR_SQRT 0
#endif
#ifndef FILM_VOL_RR  // 0: a medium that absorbs nothing (clouds): a path ends by leaving it, never by chance
#define FILM_VOL_RR 1
#endif
bool roulette(inout Col beta, inout uint rng, int bounce)
{
    if (bounce >= FILM_RR_START)
    {
#if FILM_RR_SQRT
        float p = min(sqrt(colmax(beta)), 1.0);
        if (p >= 1.0) return true;
#else
        float p = min(colmax(beta), 0.95);
#endif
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

#ifndef FILM_WALK_LOOP
#define FILM_WALK_LOOP 1  // film v2: walk steps in a tight loop (0: one step per state-machine pass)
#endif
#ifndef LAMB_NEE
#define LAMB_NEE 1  // light samples at a diffuse vertex (skin walk exits, Lambert surfaces); MIS counts them
#endif
#ifndef FILM_STATS
#define FILM_STATS 0  // 1: count rays into R.g_half (x walk steps, y path rays, z shadow rays, w walks); 2: GPU clock
#endif                // time instead (x walk loops, y path rays, z shadow rays, w the whole pixel; realtime clock)
// Glass Samples (film.py glass_mask): this pixel's camera saw glass. g_half.w is free beside the odd-sample half
// (profiling counts there instead: FILM_STATS).
void glass_seen(int pix)
{
    if (FILM_STATS == 0 && R.g_half[pix].w == 0.0) R.g_half[pix].w = 1.0;
}

#ifndef FILM_SER
#define FILM_SER 0
#endif

#if !FILM_SER  // (ReorderThread is ray-generation only: no compute entry may reach it)
[shader("compute")]
[numthreads(64, 1, 1)]
void film_main(uint3 tid: SV_DispatchThreadID)
{
    film_body(tid);
}
#endif

// Film v2 (2026-12-20): the same kernel as a ray-generation shader, run through the GPU's ray-tracing pipeline:
// 1.6-2.1x the compute kernel on a 4080 (head and body skin scenes), picture bit-identical. FILM_SER adds Shader
// Execution Reordering by path state before every step (3-4x slower: kept for tests).
[shader("raygeneration")]
void film_rg()
{
    film_body(DispatchRaysIndex());
}

void film_body(uint3 tid)
{
    FilmFrame fr = g_film;
    int width = fr.width;
    int height = fr.height;
    int pix = int(tid.y * R.g_dispatch_w + tid.x) + fr.pix0;
    if (fr.adapt_n > 0)
    {
        if (pix >= min(fr.adapt_n, fr.pix0 + fr.pix_n)) return;
        pix = R.g_active[pix];
    }
    else if (pix >= min(width * height, fr.pix0 + fr.pix_n)) return;
    else if (fr.row_stride > 1) pix = (((pix / width) * fr.row_stride) % height) * width + pix % width;  // a bijection
    int px = pix % width;
    int py = pix / width;
    int wpix = fr.whole.z > 0 ? (py + fr.whole.y) * fr.whole.z + px + fr.whole.x : pix;  // the pixel's number in the whole picture
    int wnum = fr.whole.z > 0 ? fr.whole.z * fr.whole.w : width * height;
    int npix = width * height * R.g_use_passes;
    int gpix = width * height;  // the guides' normal half (R.g_guide)
    float aspect = float(height) / float(width);
    float tan_half = fr.cam_pos.w;
    LampInfo la = R.g_lamps[0];
    int n_lights = la.n_lights;
    bool any_light = n_lights > 0 || la.sun_on != 0 || la.env_dim.x != 0 || (FEAT_VOL != 0 && VOL_LIGHT);
    int last = fr.max_bounces + 1;
    float3 total = float3(0.0);
    float3 odd = float3(0.0);
    float4 nst = float4(0.0);  // FILM_STATS
    uint t_all = FILM_STATS == 2 ? getRealtimeClock().x : 0u;
    for (int s = 0; s < fr.n_samples; s++)
    {
        uint rng = rand_init(uint(fr.seed), uint((fr.sample0 + s) * wnum + wpix));
        int si = fr.sample0 + s;
        float4 cs = sample4(si, stream_seed(wpix, fr.seed, 0));
        float sx = (float(px) + cs.x) / float(width) * 2.0 - 1.0;
        float sy = 1.0 - (float(py) + cs.y) / float(height) * 2.0;
        // the lens point (xy) and the moment in the shutter (z) share a sample stream
        float4 lu = float4(0.0);
        CamIn ci = (CamIn)0;
        if (CAM_X) cam_place(px, py, cam_jitter(cs.xy), ci.ndc, ci.uv);
        if (CAM_X || fr.cam_up.w > 0.0 || fr.motion > 0) lu = sample4(si, stream_seed(wpix, fr.seed, 977));
        g_time = fr.motion > 0 ? (CAM_X ? cam_time(lu.z, ci.uv) : lu.z) : 0.0;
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
        float cam_w = 1.0, cam_reach = 1.0e30;
        int fringed = 0;
        float4 lam = float4(0.0);
#if FEAT_SPEC
        float u0 = cs.z;
        lam = float4(360.0 + 470.0 * u0, 360.0 + 470.0 * fmod(u0 + 0.25, 1.0), 360.0 + 470.0 * fmod(u0 + 0.5, 1.0),
                     360.0 + 470.0 * fmod(u0 + 0.75, 1.0));
#endif
        if (CAM_X)
        {
            ci.lens = lu.xy;
            ci.time = g_time;
            ci.tan_half = c_tan;
            ci.lens_r = fr.cam_up.w;
            ci.focus = fr.cam_fwd.w;
            float4 fringe = cam_row(5);
            if (fringe.z != 0.0 || fringe.w != 0.0)  // one colour a sample: each comes through the lens its own way
            {
#if FEAT_SPEC
                fringed = 1;
                ci.hue = clamp((lam.x - 550.0) / 100.0, -1.5, 1.5);
#else
                float uh = lu.w * 3.0;
                fringed = 1 + min(int(uh), 2);
                ci.hue = 1.0 - uh / 1.5;
#endif
            }
            CamRay cr = cam_ray(ci);
            o = c_pos + c_right * cr.o.x + c_up * cr.o.y + c_fwd * cr.o.z;
            d = normalize(c_right * cr.d.x + c_up * cr.d.y + c_fwd * cr.d.z);
            cam_w = cr.w;
            cam_reach = cam_far(cr.d);
        }
        Col beta = Col(cam_w);
        int hero_only = 0;  // spectral: a dispersive refraction left only the hero wavelength (lane 0)
        if (fringed != 0)
        {
#if FEAT_SPEC
            beta = float4(4.0 * cam_w, 0.0, 0.0, 0.0);
            hero_only = 1;
#else
            beta = cam_w * float3(fringed == 1 ? 3.0 : 0.0, fringed == 2 ? 3.0 : 0.0, fringed == 3 ? 3.0 : 0.0);
#endif
        }
        Col pw_d = Col(1.0);  // light-pass split of the path (per wavelength in spectral mode)
        Col pw_g = Col(0.0);
        Col radiance = Col(0.0);
        float pdf_bsdf = 0.0;
        float3 n_prev = float3(0.0, 0.0, 1.0);
        int vl_at = -9;  // the bounce whose vertex looked for glowing gas with a light sample (film_lamp)
        int prev_vol = 0;  // the path's last vertex scattered in the volume (VOL_EQUI: its lamp light came by equiangular)
        float4 vcol = float4(0.0);
        float4 vk = float4(0.0);
#if FEAT_VOL
        g_vol_i = 0;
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
        int walk_field = 0;    // the walk is in a brick field, and in a body's skin drawn on its mesh (walk_passes)
        int walk_skin = 0;
        int walk_in = 0;
        float walk_back = 0.0;
        float walk_past = 0.0; // how far its step has come through what is no wall
        float4 erd4 = float4(0.0);
        float4 etd4 = float4(0.0);
        float4 wk_a4 = float4(0.0);
        int epi_back = 0;
        WalkState wk = (WalkState)0;
        int thin_hit = 0;  // this path hit is a thin-walled surface that did not pass the ray (reflect only)
        int hair_skip = -1;  // FR8: the strand piece this path's rays leave (-1: none); they start on the fibre, t_min 0
        float eps = RAY_EPS;  // FR8: how far new rays leave the hit surface (a fine field's own offset)
#if FEAT_HAIR
        HairFrame hf = (HairFrame)0;
#endif
        float thin_back = 0.0;  // the last thing passed was a mesh: g_sheet_back of the next piece
        float t_skip = 0.0;  // how far the ray's origin moved past thin surfaces (triangle queries start at t = 0)
        float3 sig_in = float3(0.0);  // the path is inside a transmissive solid that absorbs this much (Beer-Lambert)
        int in_solid = 0;
        // the light sample waiting on its shadow ray: c = beta * vtr * f * le * sc
        int nee_on = 0;
        int nee_next = AFTER_LAMB;
        int lamb_k = 0;  // LAMB_NEE: this diffuse vertex's light samples so far
        Col nee_b = Col(0.0);
        Col nee_f = Col(0.0);
        Col nee_le = Col(0.0);
        float nee_sc = 0.0;
        int nee_lg = -1;
        Col nee_pd = Col(0.0);
        Col nee_pg = Col(0.0);
        // the path ray's way past a black hole: hole_leg 0 = the last (or only) straight ray, 1 = straight up to the hole's
        // region, 2 = a step of the bent path from hx (horizon radii from the hole) along hv
        int hole_leg = 0;
        int en_n = 0;  // energy surfaces this path went through
        // portals: how many this path ray went through, the path's last vertex as seen from where the ray is now, whether that
        // vertex took light samples through portals; and the way its light sample goes, with the rest of it beyond
        float3 mo = o;
        float3 mn = float3(0.0);
#if FEAT_PORTAL
        int pt_n = 0, pt_all = 0;
        int pt_nee = 0;
        float pt_min = 0.0;
        int via = -1;
        float3 via_o = float3(0.0), via_d = float3(0.0);
        float via_t = 0.0;
#endif
#if FEAT_HOLE
        bool hole_new = true;  // a new path ray: how it meets the hole is not known yet
        bool hole_bent = false;
        float3 hx = float3(0.0), hv = float3(0.0), hx1 = float3(0.0), hv1 = float3(0.0);
        float hh2 = 0.0;
        int hole_n = 0;
#endif
#if FEAT_GRAPH
        MgPath mg_path = (MgPath)0;
        MgLobe mg_l = (MgLobe)0;
        bool mg_on = false;  // the surface the path is at has a look made of nodes
#if MG_TOGETHER
        bool mg_all = false;  // each light sample lights all its lobes
        Col beta_all = Col(0.0);  // the path's weight before one of them was picked
#endif
#endif
        bool alive = true;
#if !FEAT_SPEC
        bool gd = R.g_use_guides != 0;  // this path has yet to say what the pixel shows (guide_add)
#if FEAT_ALPHA
        gd = gd && (fr.ctl1.z & CTL_CATCH_ONLY) == 0;  // the catchers' second look is no part of the picture
#endif
        float gd_wait = 0.0;            // it is on its way from clear glass or a mirror, which counts if it meets nothing
        float3 gd_w = float3(0.0), gd_c = float3(0.0), gd_n = float3(0.0);
        Col beta0 = beta;
#endif
        int vray = VIS_CAMERA;  // what kind of ray the path ray is (VIS_*)
        bool path_end = false;  // a bounce limit is reached: the next surface only shines
#if FEAT_VIS
        int4 vis_v = int4(0, -1, -1, -1);  // the row of the path's last vertex
        int nee_lm = -9;  // the light the waiting light sample is on
#endif
#if FEAT_ALPHA
        bool clear = true;    // nothing but see-through things on the way from the camera
        bool caught = false;  // the camera sees a shadow catcher here
        float3 alpha_bg = float3(0.0);
        float alpha_t = 0.0, alpha_c = 0.0;
        npix = width * height * R.g_use_passes;
#endif
#if FEAT_CTL
        int4 n_kind = int4(0);  // bounces so far by kind
        int n_clear = 0;        // see-through surfaces so far
        float min_pdf = 1.0e30;
#endif
        if (CAM_X)
        {
            rtmax = cam_reach;
            if (cam_w <= 0.0) alive = false;
        }
        uint t_mark = FILM_STATS == 3 ? getRealtimeClock().x : 0u;
        int st_prev = -1;
        for (int it = 0; alive && it < (fr.max_bounces + 2) * (SSS_MAX_STEPS + 8); it++)
        {
            if (FILM_STATS == 3)  // clock time by state (x path hits, y shadow rays, z walks, w entries + diffuse)
            {
                uint tn = getRealtimeClock().x;
                float dt = float(tn - t_mark);
                if (st_prev == ST_PATH) nst.x += dt;
                else if (st_prev == ST_NEE) nst.y += dt;
                else if (st_prev == ST_SSS) nst.z += dt;
                else if (st_prev >= 0) nst.w += dt;
                t_mark = tn;
                st_prev = st;
            }
#if FILM_SER == 1
            ReorderThread(uint(st), 3);  // threads in the same path state run together
#elif FILM_SER == 2
            if (st == ST_SSS && trace) ReorderThread(1u, 1);  // walks start together (the step loop below)
#elif FILM_SER == 3
            if (st == ST_PATH && trace) ReorderThread(uint(bounce > 0 ? 1 : 0), 1);  // each new bounce ray
#endif
#if FEAT_HOLE
            if (st == ST_PATH && hole_new)
            {
                hole_new = false;
                hole_leg = 0;
                hole_n = 0;
                hole_bent = bounce == 0 || sharp(pdf_bsdf);
                float2 sp = hole_span(ro, rdir);
                if (hole_bent && sp.x < sp.y && sp.y > 0.0)
                {
                    hole_leg = 1;
                    rtmax = sp.x;
                    if (sp.x <= 0.0)  // it starts inside
                    {
                        hx1 = (ro - hole_c()) / hole_rs();
                        hv1 = rdir;
                        hh2 = dot(cross(hx1, hv1), cross(hx1, hv1));
                        hole_leg = 2;
                        hx = hx1;
                        hv = hv1;
                        hole_step(hx1, hv1, hh2);
                        float3 e = (hx1 - hx) * hole_rs();
                        rtmax = length(e);
                        rdir = e / rtmax;
                        d = rdir;
                    }
                }
            }
#endif
            Hit q = hit_none(rtmax);
            bool walked = false;  // the walk's steps ran below: the ST_SSS state starts from its exit
#if FEAT_SSS && FILM_WALK_LOOP
            if (st == ST_SSS && trace)
            {
                // film v2: a subsurface walk's steps in one tight loop (2/3 of a skin path's rays), not one trip each
                // through the whole state machine; same steps, same numbers, same step budget
                int cap = (fr.max_bounces + 2) * (SSS_MAX_STEPS + 8);
                g_relief_on = (RELIEF_RAYS & 8) != 0 ? 1 : 0;
                g_relief_lod = (RELIEF_LOD_RAYS & 8) != 0 ? 1 : 0;
                g_relief_steps = RELIEF_WALK_STEPS;
                g_relief_bisect = RELIEF_WALK_BISECT;
                g_relief_parts = RELIEF_WALK_PARTS;
                g_hair_skip = -2;
                uint t_w = FILM_STATS == 2 ? getRealtimeClock().x : 0u;
                [loop]
                for (;;)
                {
                    g_sheet_back = walk_past > 0.0 ? walk_back : 0.0;
                    Hit qw = scene_query(ro + rdir * walk_past, rdir, rtmin, rtmax - walk_past, rshadow);
                    if (FILM_STATS == 1) nst.x += 1.0;
                    if (walk_passes(qw, rdir, walk_field, walk_skin, walk_in))
                    {
                        walk_past += qw.t + THIN_STEP;
                        walk_back = qw.kind == 1 ? THIN_STEP : 0.0;
                        if (walk_past < rtmax && it + 1 < cap)
                        {
                            it++;
                            continue;
                        }
                        qw.kind = 0;
                    }
                    else qw.t += walk_past;
                    walk_past = 0.0;
                    sss_advance(wk, qw);
                    if (wk.done == 0) sss_prepare(wk);
                    if (wk.done != 0) break;
                    ro = wk.rp;
                    rdir = wk.rd;
                    rtmin = 0.0;
                    rtmax = wk.tmax;
                    if (it + 1 >= cap) break;  // the step loop's own test ends the path here
                    it++;
                }
                if (FILM_STATS == 2) nst.x += float(getRealtimeClock().x - t_w);
                g_sheet_back = 0.0;
                if (wk.done == 0)
                {
                    trace = true;
                    continue;
                }
                trace = false;
                walked = true;
            }
#endif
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
                g_sheet_back = st == ST_SSS ? (walk_past > 0.0 ? walk_back : 0.0) : (t_skip > 0.0 ? thin_back : 0.0);
                uint t_q = FILM_STATS == 2 ? getRealtimeClock().x : 0u;
#if FEAT_VIS || FEAT_ALPHA
                {
                    // on past what this ray does not see, at one trace call site
                    float gone = 0.0;
                    int ray = st == ST_NEE ? VIS_SHADOW : vray;
                    for (int k = 0; k < 256; k++)
                    {
                        q = scene_query(ro + rdir * gone, rdir, k == 0 ? rtmin : 0.0, rtmax - gone, st == ST_SSS ? rshadow : 0);
#if FEAT_VIS
                        if (st == ST_SSS || !vis_skip(q, ray, nee_lm)) break;
#else
                        if (st == ST_SSS || !vis_skip(q, ray, -9)) break;
#endif
                        if (q.kind == 4) g_hair_skip = q.prim;  // (a ray leaves a fibre from its surface)
                        gone += q.t + (q.kind == 4 ? 0.0 : THIN_STEP);
                        g_sheet_back = q.kind == 1 ? THIN_STEP : 0.0;
                        q.kind = 0;
                        if (gone >= rtmax) break;
                    }
                    if (q.kind != 0) q.t += gone;
                    else q = hit_none(rtmax);
                }
#else
                q = scene_query(ro, rdir, rtmin, rtmax, rshadow);
#endif
                g_sheet_back = 0.0;
#if FEAT_GLOW
                if (st != ST_SSS && (rshadow == 0 || q.kind == 0))
                {
                    // light samples and the rays that go with them pass what shines: they have its stand-ins instead
                    bool dull = st == ST_NEE || (bounce > 0 && !sharp(pdf_bsdf));
                    GlowHit gh = glow_trace(ro, rdir, rtmin, q.kind != 0 ? q.t : rtmax, dull, st == ST_NEE);
                    if (gh.prim >= 0)
                    {
                        q = hit_none(gh.t);
                        q.kind = 5;
                        q.prim = gh.prim;
                        q.normal = gh.normal;
                        q.eps = min(RAY_EPS, 0.02 * max(R.g_gl_a[gh.prim].w, R.g_gl_b[gh.prim].w));
                    }
                }
#endif
#if FEAT_PORTAL
                if (st == ST_NEE && nee_on == 1 && portal_trace(ro, rdir, RAY_EPS, q.kind != 0 ? q.t : rtmax).i >= 0)
                    nee_on = 0;  // a portal in the way: what is behind it is not reached
#endif
                if (FILM_STATS == 2)
                {
                    float dt = float(getRealtimeClock().x - t_q);
                    if (st == ST_SSS) nst.x += dt;
                    else if (rshadow == 1) nst.z += dt;
                    else nst.y += dt;
                }
                if (FILM_STATS == 1)
                {
                    if (st == ST_SSS) nst.x += 1.0;
                    else if (rshadow == 1) nst.z += 1.0;
                    else nst.y += 1.0;
                }
            }
            trace = false;
            bool next_path = false;  // set: continue the path from (o, d) at the next bounce
            if (st == ST_PATH) thin_hit = 0;
            bool cut = hole_leg > 0;  // this piece of the path ray ends at its hit distance though nothing solid is there
#if FEAT_PORTAL
            PortalHit ph;
            ph.i = -1;
            if (st == ST_PATH)
            {
                ph = portal_trace(ro, rdir, pt_min, q.kind != 0 ? q.t : rtmax);
                if (ph.i >= 0)
                {
                    q = hit_none(ph.t);
                    cut = true;
                }
            }
#endif
#if FEAT_ENERGY
            EnergyHit eh;
            eh.tri = -1;
            EnergyShade es = (EnergyShade)0;
            if (st == ST_PATH && (bounce == 0 || sharp(pdf_bsdf)) && en_n < 64)
            {
                float far = q.kind != 0 ? q.t : rtmax;
#if FEAT_PORTAL
                if (ph.i >= 0) far = ph.t;
#endif
                eh = energy_trace(ro, rdir, rtmin, far);
                if (eh.tri >= 0)
                {
                    es = energy_shade(eh, ro, rdir, q.kind != 0 ? far - eh.t : 1.0e30);
                    rtmax -= eh.t;
                    q = hit_none(eh.t);
                    cut = true;
#if FEAT_PORTAL
                    ph.i = -1;  // the sheet first
                    pt_min = 0.0;
#endif
                }
            }
#endif
            if (st == ST_PATH && R.g_thin != 0 && q.kind != 0)
            {
                float op = cut_opacity(q);
                Col tg = thin_glass(q, rdir, lam);
                Col tp = Col(1.0 - op) + tg * op;
#if FEAT_GRAPH
                if (mg_has(q))
                {
                    op = 1.0;
                    tg = Col(0.0);
                    tp = mg_through(q, ro, rdir, q.t + t_skip, mg_path, lam);
                }
#endif
                float pp = min(colmax(tp), 1.0);
                // seen by the camera, clear film (a cornea, a nail) reflects a few percent: with that few rays a lamp's
                // highlight on it is speckled, so at least a quarter of them stop for it (the weights keep the mean)
                if (bounce == 0 && op == 1.0 && colmax(tg) > 0.0) pp = min(pp, 0.75);
                if (bounce == 0 && colmax(tg) > 0.0) glass_seen(pix);
                if (pp > 0.0 && randf(rng) < pp)
                {
                    beta = beta * tp * (1.0 / pp);
#if FEAT_CTL
                    n_clear += 1;
                    if (n_clear > g_film.ctl1.x)
                    {
                        alive = false;
                        continue;
                    }
#endif
#if FEAT_GRAPH
                    mg_path.passed += 1;
#endif
                    float adv = q.t + THIN_STEP;
                    thin_back = q.kind == 1 ? THIN_STEP : 0.0;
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
                if ((q.kind != 0 || cut) && any(sig_in > 0.0)) beta = beta * absorb(sig_in, h.t, lam);
                hair_skip = -1;
#if FEAT_CTL
                if (g_film.ctl1.y > 0 && bounce > g_film.ctl1.y && h.kind != 0)  // the short look for the sky met something
                {
                    alive = false;
                    continue;
                }
#endif
#if FEAT_LINE
                if (bounce == 0)
                {
                    float3 ink;
                    if (line_at(h, o, d, c_right, c_up, randf(rng), ink))
                    {
#if FEAT_SPEC
                        Col lc = beta * rgb_emit4(ink, lam);
#else
                        Col lc = beta * ink;
#endif
                        add_light(radiance, lc, lam, 0, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
#if !FEAT_SPEC
                        if (gd) guide_add(pix, gpix, float3(1.0), ink, float3(0.0));
                        gd = false;
#endif
                        alive = false;
                        continue;
                    }
                }
#endif
#if FEAT_ALPHA
                if (vray == VIS_CAMERA && h.kind != 0 && h.kind != 5)
                {
                    int4 vh = vis_of(h);
                    if ((vh.x & VIS_HOLDOUT) != 0)
                    {
                        alpha_t += dot(alpha_rgb(beta), float3(1.0 / 3.0));
                        alive = false;
                        continue;
                    }
                    if ((vh.x & VIS_CATCHER) != 0 && !caught)
                    {
                        caught = true;
                        npix = 0;  // (its light is not the picture's: no light passes)
                        alpha_c = dot(alpha_rgb(beta), float3(1.0 / 3.0));
#if !FEAT_SPEC
                        if ((g_film.ctl1.z & CTL_CLEAR) == 0)
                            alpha_bg = beta * (la.env_dim.x != 0 ? env_map_rgb(d) : sky_rgb(d, fr.env.xyz));
#else
                        if ((g_film.ctl1.z & CTL_CLEAR) == 0) alpha_bg = xyz_of(beta * env_emit4(lam, d), lam);
#endif
                    }
                }
#endif
                ul = sample4(si, stream_seed(wpix, fr.seed, 1 + 2 * bounce));
                ub = sample4(si, stream_seed(wpix, fr.seed, 2 + 2 * bounce));
#if FEAT_HOLE
                {
                    // the disk along this piece of the way
                    HoleDisk hd;
                    bool stop = false;
                    if (hole_leg == 2)
                        hd = hole_disk(hx, hx + d * (h.t / hole_rs()), hv, hh2, randf(rng), lam, FEAT_SPEC, false);
                    else
                    {
                        float te = h.kind != 0 || cut ? h.t : 1.0e30;
                        float3 c = (o - hole_c()) / hole_rs();
                        float tc = -dot(c, d) * hole_rs();
                        stop = hole_leg == 0 && !hole_bent && hole_blocks(o, d, te);
                        if (stop) te = tc;
                        te = min(te, max(tc, 0.0) + 2.0 * R.g_hole[2].y * hole_rs());
                        float3 xb = c + d * (te / hole_rs());
                        hd = hole_disk(c, xb, d, dot(cross(c, d), cross(c, d)), randf(rng), lam, FEAT_SPEC, true);
                    }
                    if (hd.tr < 1.0)
                    {
                        Col c = beta * col4(hd.le);
                        add_light(radiance, c, lam, bounce, PASS_EMIT, int(R.g_hole[6].x), pw_d, pw_g, pix, npix);
#if !FEAT_SPEC
                        if (gd) guide_glow(pix, c);
#endif
                        beta = beta * hd.tr;
                    }
                    if (stop || colmax(beta) < 1.0e-4)
                    {
                        alive = false;
                        continue;
                    }
                }
#endif
#if FEAT_VOL && FEAT_LAMPS && VOL_EQUI
                if (la.n_lights > 0 && bounce < last && !path_end)
                {
                    // direct lamp light scattered towards o along this segment: integral over t of
                    // T(o, x) sigma_s(x) phase Le G T(x, y) V, with y on a lamp (picked by power from the segment's
                    // middle, uniform by area) and t equiangular about y; delta tracking's scatter events then leave lamps out
                    float4 ecol = vcol;
                    if (VOL_COUNT > 1)  // one of the volumes, for all of them
                    {
                        g_vol_i = min(int(randf(rng) * float(VOL_COUNT)), VOL_COUNT - 1);
                        ecol = vol_col4(lam, FEAT_SPEC) * float(VOL_COUNT);
                    }
                    float2 sp = vol_span(o, d, 0.0, h.kind != 0 || cut ? h.t : 1.0e30);
                    if (sp.x < sp.y && sp.y < 1.0e29)
                    {
                        float4 ue = sample4(si, stream_seed(wpix, fr.seed, 601 + 2 * bounce));
                        float3 mid = o + d * (0.5 * (sp.x + sp.y));
                        g_pick_two_sided = 1;
                        LightPick ep = pick_light(ue.z, mid, float3(0.0), la.n_lights);
                        g_pick_two_sided = 0;
                        if (ep.pmf > 0.0)
                        {
                            int li = ep.tri;
                            float3 a0 = tri_v(li, 0);
                            float3 a1 = tri_v(li, 1);
                            float3 a2 = tri_v(li, 2);
                            float3 nl = normalize(cross(a1 - a0, a2 - a0));
                            float r1 = sqrt(ue.x);
                            float3 y = a0 * (1.0 - r1) + a1 * (r1 * (1.0 - ue.y)) + a2 * (r1 * ue.y);
                            int lm = R.g_tris[li].w;  // a spot: only where it shines (its sphere's radius from a corner)
                            float2 cs = spot_clip(lm, o, d, sp, length(a0 - R.g_spot_b[lm].xyz) * 1.001);
                            sp = cs;
                            float del = dot(y - o, d);
                            float dd = max(length(y - (o + d * del)), 1.0e-5);
                            if (!(sp.x < sp.y)) ep.pmf = 0.0;
                            float th_a = atan((sp.x - del) / dd);
                            float th_b = atan((sp.y - del) / dd);
                            float2 eth = eq_theta(vol_g(), th_a, th_b, ue.w);
                            float te = clamp(del + dd * tan(eth.x), sp.x, sp.y);
                            float pdf_t = eth.y * dd / max(dd * dd + (te - del) * (te - del), 1.0e-30);
                            float3 xe = o + d * te;
                            float3 wi = y - xe;
                            float dist = length(wi);
                            float rho = vol_rho(xe);
                            if (VOL_TINT) ecol = vol_tint_at(xe, lam, FEAT_SPEC, vol_col4(lam, FEAT_SPEC)) * float(VOL_COUNT);
                            if (ep.pmf > 0.0 && dist > 1.0e-6 && rho > 0.0)
                            {
                                wi = wi / dist;
                                float cos_l = dot(nl, wi);
                                int m = R.g_tris[li].w;
                                float f = lamp_factor(m, xe, wi);
                                if (!(R.g_tri_pmf[li] < 0.0 && cos_l >= 0.0) && abs(cos_l) > 1.0e-8 && f > 0.0)
                                {
                                    g_relief_on = (RELIEF_RAYS & 4) != 0 ? 1 : 0;
                                    g_relief_lod = (RELIEF_LOD_RAYS & 4) != 0 ? 1 : 0;
                                    g_relief_steps = RECIPE_STEPS;
                                    g_relief_bisect = 16;
                                    g_relief_parts = 3;
                                    g_hair_skip = -1;
#if FEAT_VIS || FEAT_ALPHA
                                    Hit qe = hit_none(dist);
                                    if ((vis_lamp(m) & VIS_VOLUME) != 0) qe.kind = 1;
                                    else
                                    {
                                        float gone = 0.0, far = dist * (1.0 - 1.0e-4);
                                        for (int k = 0; k < 256 && gone < far; k++)
                                        {
                                            qe = scene_query(xe + wi * gone, wi, 0.0, far - gone, 0);
                                            if (!vis_skip(qe, VIS_SHADOW, m)) break;
                                            if (qe.kind == 4) g_hair_skip = qe.prim;
                                            gone += qe.t + (qe.kind == 4 ? 0.0 : THIN_STEP);
                                            qe.kind = 0;
                                        }
                                    }
#else
                                    Hit qe = scene_query(xe, wi, 0.0, dist * (1.0 - 1.0e-4), 1);
#endif
#if FEAT_GLOW
                                    if (qe.kind == 0 && glow_trace(xe, wi, 0.0, dist * (1.0 - 1.0e-4), true, true).prim >= 0) qe.kind = 5;
#endif
#if FEAT_PORTAL
                                    if (qe.kind == 0 && portal_trace(xe, wi, RAY_EPS, dist * (1.0 - 1.0e-4)).i >= 0) qe.kind = 5;
#endif
                                    if (qe.kind == 0)  // unblocked (thin see-through sheets block here)
                                    {
                                        LampSample els;
                                        els.o = xe;
                                        els.wi = wi;
                                        els.dist = dist;
                                        els.pdf = 1.0;
                                        els.m = m;
                                        els.f = f;
                                        els.tri = li;
                                        float4 uj = sample4(si, stream_seed(wpix, fr.seed, 602 + 2 * bounce));
                                        float4 t_ox = vol_tr_march(o, d, te, vcol, vk, uj.x);
                                        float4 t_xy = vol_tr_march(xe, wi, dist, vcol, vk, uj.y);
                                        float pdf_a = ep.pmf / R.g_tri_area[li];
                                        float g = abs(cos_l) / (dist * dist);
                                        float ph = hg_eval(vol_g(), dot(d, wi));
                                        Col c = beta * col4(t_ox * ecol * rho * t_xy) * lamp_le_c(els, lam)
                                                * (ph * g / (pdf_a * pdf_t));
                                        Col epd = bounce == 0 ? Col(-1.0) : pw_d;
                                        Col epg = bounce == 0 ? Col(0.0) : pw_g;
                                        add_light(radiance, c, lam, bounce + 1, PASS_EMIT, lamp_lg(m), epd, epg, pix, npix);
                                    }
                                }
                            }
                        }
                    }
                }
#endif
                VolEvent vev;
                vev.kind = 0;
                vev.t = 0.0;
                vev.beta = float4(0.0);
                vev.le = float4(0.0);
                float vt = 0.0;
#if FEAT_VOL
                g_vl_pdf = vl_at == bounce - 1 && !sharp(pdf_bsdf) ? pdf_bsdf : 0.0;
#endif
#if FEAT_LAMPS
                if (la.n_lamp_tris > 0 && (bounce > 0 || FEAT_SHOWN != 0))  // lamps add their light where a ray crosses one (not camera rays)
                {
                    float tl = h.kind != 0 || cut ? h.t : 1.0e30;
                    LampHit lq = lamp_query(o, d, tl);
#if FEAT_SHOWN
                    float past = 0.0;  // the camera looks through the lamps it does not see, and through every lamp's back
                    for (int k = 0; k < 64 && bounce == 0 && lq.ok == 1; k++)
                    {
                        if ((vis_lamp(R.g_tris[lq.prim].w) & VIS_SHOWN) != 0 && dot(lq.normal, d) < 0.0) break;
                        past += lq.t + THIN_STEP;
                        lq.ok = 0;
                        if (past >= tl) break;
                        lq = lamp_query(o + d * past, d, tl - past);
                    }
                    lq.t += past;
#endif
                    if (lq.ok == 1 && dot(lq.normal, d) < 0.0)
                    {
#if FEAT_VOL
                        vev = vol_run(o, d, 0.0, lq.t, vcol, vk, lam, FEAT_SPEC, 0, randi(rng), vol_beta(beta));
                        vt = lq.t;
                        beta = col4(vev.beta);
                        add_light(radiance, col4(vev.le), lam, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
#endif
                        int lp = lq.prim;
                        int lm = R.g_tris[lp].w;
                        Col c = beta * mat_le(lm, lam) * lamp_factor(lm, o, d);
                        if (LAMP_FX) c = c * lamp_through(lm, o, d, lq.t, lam);
#if FEAT_VIS
                        if ((vis_lamp(lm) & vray) != 0 || !vis_lit(vis_v, lm)) c = c * 0.0;
                        if (LAMP_FX) c = c * lamp_share_of(lm, vray);
#endif
                        if (vev.kind != 0) c = c * 0.0;
#if FEAT_NIGHT
                        if (pdf_bsdf > SHARP_PDF && lq.t > 5.0e5) c = c * 0.0;  // a mirror sees the moon itself (night_rgb), not its lamp
#endif
                        float cos_l = abs(dot(lq.normal, d));
                        #if FEAT_PORTAL
                        float pdf_l = tri_light_pdf(mo, mn, lp, length(o + d * lq.t - mo), cos_l) * portal_sel(pt_n, pt_nee);
#else
                        float pdf_l = tri_light_pdf(o, n_prev, lp, lq.t, cos_l);
#endif
                        if (bounce > 0 || FEAT_SHOWN == 0) c = c * mis_bsdf(pdf_bsdf, pdf_l);
#if FEAT_VOL && VOL_EQUI
                        if (prev_vol == 1 && pdf_l > 0.0) c = c * 0.0;  // the segment's equiangular sample has it
#endif
                        add_light(radiance, c, lam, bounce, PASS_EMIT, R.g_mat_info[lm].x, pw_d, pw_g, pix, npix);
#if !FEAT_SPEC
                        if (gd) guide_glow(pix, c);
#endif
                    }
                }
#endif
#if FEAT_VOL
                if (vev.kind == 0)
                {
                    float tmx = h.kind != 0 || cut ? h.t : 1.0e30;
                    vev = vol_run(o, d, vt, tmx, vcol, vk, lam, FEAT_SPEC, 0, randi(rng), vol_beta(beta));
                    beta = col4(vev.beta);
                    add_light(radiance, col4(vev.le), lam, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix);
                }
                if (vev.kind == 2)
                {
                    alive = false;
                    continue;
                }
                if (vev.kind == 1)  // scattered in the medium: light sampling with the phase function, then a new direction
                {
                    if (bounce == last || path_end)
                    {
                        alive = false;
                        continue;
                    }
#if FEAT_VIS
                    vis_v = int4(0, -1, -1, -1);
#endif
                    xs = o + vev.t * d;
#if !FEAT_SPEC
                    if (gd) guide_add(pix, gpix, guide_tint(beta, beta0), float3(1.0), float3(0.0));  // smoke: its colour, no side
                    gd = false;
#endif
                    if (bounce == 0)
                    {
                        pw_d = Col(-1.0);
                        pw_g = Col(0.0);
                    }
                    nee_on = 0;
                    if (any_light)
                    {
                        LampSample ls = film_lamp(ul, xs, xs, float3(0.0), float3(0.0), rng);
                        vl_at = bounce;
#if FEAT_VIS
                        nee_lm = ls.m;
                        if (ls.m >= 0 && (vis_lamp(ls.m) & VIS_VOLUME) != 0) ls.pdf = 0.0;
#endif
#if VOL_EQUI
                        if (ls.m >= 0) ls.pdf = 0.0;  // lamps: the next segment's equiangular sample
#endif
                        if (ls.pdf > 0.0)
                        {
                            float ph = hg_eval(vol_g(), dot(d, ls.wi));
                            float w = mis_light(ls, ls.pdf, ph);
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
#if FEAT_ENERGY
                if (st == ST_PATH && eh.tri >= 0)  // through a sheet of energy, and on
                {
#if FEAT_SPEC
                    Col c = beta * rgb_emit4(es.le, lam);
#else
                    Col c = beta * es.le;
                    if (gd) guide_glow(pix, c);
#endif
                    add_light(radiance, c, lam, bounce, PASS_EMIT, es.group, pw_d, pw_g, pix, npix);
                    beta = beta * es.tr;
                    if (colmax(beta) < 1.0e-4)
                    {
                        alive = false;
                        continue;
                    }
                    en_n += 1;
                    o = o + d * h.t;
                    if (hole_leg == 0) d = normalize(d + es.bend);
#if FEAT_HOLE
                    if (hole_leg == 2) hx = (o - hole_c()) / hole_rs();
#endif
                    ro = o;
                    rdir = d;
                    rtmin = min(RAY_EPS, 0.5 * rtmax);
                    trace = true;
                    continue;
                }
#endif
#if FEAT_HOLE
                if (st == ST_PATH && h.kind == 0 && hole_leg > 0)  // nothing met on this piece: on to the next
                {
                    if (hole_leg == 1)
                    {
                        hx1 = (o + d * h.t - hole_c()) / hole_rs();
                        hv1 = d;
                        hh2 = dot(cross(hx1, hv1), cross(hx1, hv1));
                        hole_leg = 2;
                    }
                    float rr = length(hx1);
                    float inw = dot(hx1, hv1);
                    hole_n += 1;
                    if (rr < 1.02 || (rr < 1.5 && inw < 0.0) || hole_n > HOLE_MAX_STEPS)  // fallen in
                    {
                        alive = false;
                        continue;
                    }
                    hx = hx1;
                    hv = hv1;
                    o = hole_c() + hx * hole_rs();
                    rtmin = 0.0;
                    if (rr >= hole_reach() * 0.9999 && inw > 0.0)  // out again: straight on
                    {
                        hole_leg = 0;
                        d = normalize(hv);
                        rtmax = 1.0e30;
                    }
                    else
                    {
                        hole_step(hx1, hv1, hh2);
                        float3 e = (hx1 - hx) * hole_rs();
                        rtmax = length(e);
                        d = e / rtmax;
                    }
                    ro = o;
                    rdir = d;
                    hair_skip = -1;
                    trace = true;
                    continue;
                }
#endif
#if FEAT_PORTAL
                if (st == ST_PATH && ph.i >= 0)  // through a portal, and on
                {
                    if (pt_all >= PORTAL_MAX)
                    {
                        alive = false;
                        continue;
                    }
                    pt_n += 1;
                    pt_all += 1;
                    // what no light sample reaches is this ray's alone: it counts whole, and sees small glowing things itself
                    if (pt_n > 1 || pt_nee == 0) pdf_bsdf = 1.0e30;
                    prev_vol = 0;
                    o = portal_point(ph.i, o + d * h.t);
                    d = portal_turn(ph.i, d);
                    mo = portal_point(ph.i, mo);
                    mn = portal_turn(ph.i, mn);
                    ro = o;
                    rdir = d;
                    rtmin = 0.0;
                    rtmax = 1.0e30;
                    pt_min = RAY_EPS;
#if FEAT_HOLE
                    hole_new = true;
                    hole_leg = 0;
#endif
                    trace = true;
                    continue;
                }
#endif
                if (st == ST_PATH && h.kind == 0)
                {
#if FEAT_PORTAL
                    float pdf_mis = pdf_bsdf / portal_sel(pt_n, pt_nee);
#else
                    float pdf_mis = pdf_bsdf;
#endif
#if FEAT_ALPHA
                    if (clear && (g_film.ctl1.z & CTL_CLEAR) != 0)  // the sky is left out: how much of it shows is kept
                    {
                        alpha_t += dot(alpha_rgb(beta), float3(1.0 / 3.0));
                        alive = false;
                        continue;
                    }
#endif
#if FEAT_CTL
                    if (g_film.ctl1.y > 0 && bounce > g_film.ctl1.y) beta = beta * g_film.ctl2.w;
#endif
#if FEAT_SPEC
                    Col c = beta * env_emit4(lam, d);
#else
                    float3 sky = la.env_dim.x != 0 ? env_map_rgb(d) : sky_rgb(d, fr.env.xyz);
                    Col c = beta * sky;
                    if (gd) guide_add(pix, gpix, guide_tint(beta, beta0), min(sky, float3(1.0)), float3(0.0));
                    gd_wait = 0.0;
#endif
                    if (la.env_dim.x != 0) c = c * (sharp(pdf_bsdf) ? 1.0 : env_mis(bounce, pdf_mis, d));
#if FEAT_STARS
                    if (bounce == 0 || sharp(pdf_bsdf))
                    {
                        float3 stc = stars_rgb(d);
#if FEAT_SPEC
                        c += beta * rgb_emit4(stc, lam);
#else
                        c += beta * stc;
                        if (gd) guide_glow(pix, beta * stc);
#endif
                    }
#endif
#if FEAT_NIGHT
                    // what is drawn in the sky lights nothing (the moons' lamps do), so only the camera and surfaces
                    // sampled as sharply as a mirror see it, by their own rays
                    if (bounce == 0 || pdf_bsdf > SHARP_PDF)
                    {
                        NightRes nr = { R.g_night, R.g_night_star, R.g_night_cell, R.g_night_map };
                        float3 nc = night_rgb(nr, d, R.g_px_angle);
#if FEAT_SPEC
                        c += beta * rgb_emit4(nc, lam);
#else
                        c += beta * nc;
                        if (gd) guide_glow(pix, beta * nc);
#endif
                    }
#endif
                    add_light(radiance, c, lam, bounce, PASS_ENV, la.env_lg, pw_d, pw_g, pix, npix);
#if FEAT_LAMPS
#if FEAT_VIS
                    if (la.sun_on != 0 && bounce > 0 && dot(d, la.sun_dir.xyz) >= la.sun_dir.w && vis_lit(vis_v, -1))
#else
                    if (la.sun_on != 0 && bounce > 0 && dot(d, la.sun_dir.xyz) >= la.sun_dir.w)
#endif
                    {
#if FEAT_SPEC
                        Col cs2 = beta * sun_emit4(lam) * (sharp(pdf_bsdf) ? 1.0 : sun_mis(bounce, pdf_mis));
#else
                        Col cs2 = beta * la.sun_rgb.xyz * (sharp(pdf_bsdf) ? 1.0 : sun_mis(bounce, pdf_mis));
#endif
                        if (LAMP_FX) cs2 = cs2 * lamp_through(-1, o, d, 1.0e20, lam);
#if FEAT_VIS
                        if (LAMP_FX) cs2 = cs2 * lamp_share_of(-1, vray);
#endif
#if FEAT_NIGHT
                        NightRes mr = { R.g_night, R.g_night_star, R.g_night_cell, R.g_night_map };
                        if (pdf_bsdf > SHARP_PDF && night_moon_lamp(mr, la.sun_dir.xyz)) cs2 = cs2 * 0.0;  // a mirror sees the moon itself
#endif
                        add_light(radiance, cs2, lam, bounce, PASS_EMIT, la.sun_lg, pw_d, pw_g, pix, npix);
                    }
#endif
                    alive = false;
                    continue;
                }
                if (FIELD_GROUND && st == ST_PATH) s_gd_foot = gd_foot(bounce, h.t, 2.0 * tan_half / float(width));  // whatever was hit
#if FEAT_HAIR
                if (st == ST_PATH && h.kind == 4)
                {
                    // FR8 strand: Huang 2022 near-field microfacet hair, pdf 1 for MIS as Cycles (render.py HAIR)
                    if (bounce == last || path_end)
                    {
                        alive = false;
                        continue;
                    }
#if FEAT_VIS
                    vis_v = vis_of(h);
#endif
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
                    if (gd) guide_add(pix, gpix, guide_tint(beta, beta0), albedo, n);
                    gd = false;
#endif
                    if (bounce == 0)  // hair is a glossy closure in Cycles' passes
                    {
                        pw_g = pw_d;
                        pw_d = pw_d * 0.0;
                    }
                    nee_on = 0;
                    if (any_light)
                    {
                        LampSample ls = film_lamp(ul, origin, origin, float3(0.0), float3(0.0), rng);
                        vl_at = bounce;
#if FEAT_VIS
                        nee_lm = ls.m;
                        if (ls.m >= 0 && (vis_lamp(ls.m) & VIS_GLOSSY) != 0) ls.pdf = 0.0;
#endif
                        if (ls.pdf > 0.0)
                        {
                            nee_on = 1;
                            ro = ls.o;
                            rdir = ls.wi;
                            rtmax = ls.dist * (1.0 - 1.0e-4);
                            nee_f = Col(0.0);  // hair_eval once the shadow ray is through (render.py's stream order)
                            nee_le = lamp_le_c(ls, lam);
#if FEAT_VIS
                            if (LAMP_FX) nee_le = nee_le * lamp_share_of(ls.m, VIS_GLOSSY);
#endif
#if FEAT_GLOW || FEAT_ENERGY
                            nee_sc = mis_light(ls, ls.pdf, 1.0) / ls.pdf;
#else
                            nee_sc = ls.pdf / (ls.pdf * ls.pdf + 1.0);  // w / pdf, w = pdf^2 / (pdf^2 + 1)
#endif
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
#if FEAT_GLOW
                    if (h.kind == 5 && glow_shines(h.prim))
                    {
#if FEAT_VOL && VOL_EQUI
                        if (prev_vol == 0)  // (the segment's equiangular sample has it)
#endif
                        {
#if FEAT_SPEC
                            Col c = beta * rgb_emit4(R.g_gl_e[h.prim].xyz, lam);
#else
                            Col c = beta * R.g_gl_e[h.prim].xyz;
#endif
                            add_light(radiance, c, lam, bounce, PASS_EMIT, int(R.g_gl_e[h.prim].w), pw_d, pw_g, pix, npix);
                        }
                    }
#endif
                    if (mat_emits(m))
                    {
                        Col c = beta * mat_le(m, lam);
                        if (bounce > 0 && h.cp < 0)  // (no light sample picks a mesh copy: its light comes by hits alone)
                        {
                            float cos_l = abs(dot(h.normal, d));
                            #if FEAT_PORTAL
                            float pdf_l = tri_light_pdf(mo, mn, h.prim, length(o + d * h.t - mo), cos_l) * portal_sel(pt_n, pt_nee);
#else
                            float pdf_l = tri_light_pdf(o, n_prev, h.prim, h.t, cos_l);
#endif
                            c = c * mis_bsdf(pdf_bsdf, pdf_l);
#if FEAT_VOL && VOL_EQUI
                            if (prev_vol == 1 && pdf_l > 0.0) c = c * 0.0;  // the segment's equiangular sample has it
#endif
#if FEAT_VIS
                            if (!vis_lit(vis_v, m)) c = c * 0.0;
#endif
                        }
                        add_light(radiance, c, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                    }
                    fs.ok = 0;
                    fs.inst = -1;
#if FEAT_SPEC
                    albedo = refl4(R.g_mat_refl[m].xyz, lam);
                    if (SCENE_FIELDS && h.kind == 3)  // FR2: the field's tiles, a spectrum per texel blended like the RGB read
                    {
                        fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm, h.tet)
                                        : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR9: a shell's map
                        if (FIELD_GROUND && fs.gd == 1) albedo = rgb_refl4(fs.gc, lam);
                        else if (fs.ok == 1 && R.g_inst[h.prim].r.x > 0) albedo = field_refl4(fs, lam);
                    }
#else
                    albedo = R.g_mat_albedo[m].xyz;
                    if (SCENE_FIELDS && h.kind == 3)  // FR2: the field's tiles
                    {
                        fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm, h.tet)
                                        : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR9: a shell's map
                        albedo = shade_colour(fs, albedo);
                    }
#endif
#if FEAT_GLOW
#if FEAT_SPEC
                    if (h.kind == 5) albedo = rgb_refl4(R.g_gl_c[h.prim].xyz, lam);
#else
                    if (h.kind == 5) albedo = R.g_gl_c[h.prim].xyz;
#endif
#endif
                    if (SCENE_FIELDS && h.kind == 3 && fs.ok == 1 && R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_EMISSION] != 0)
                    {   // OpenPBR emission from the store's emission tiles (hit by paths only: not a sampled light)
                        float3 e3 = skin_at(fs, K_EMISSION, float3(0.0));
#if FEAT_SPEC
                        Col ce = beta * rgb_emit4(e3, lam);
#else
                        Col ce = beta * e3;
#endif
                        add_light(radiance, ce, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                    }
#if FEAT_GRAPH
                    mg_on = mg_has(h);
                    MgIn mg_s;
                    MgCover mg_c;
#if MG_TOGETHER
                    mg_all = false;
#endif
                    if (mg_on)
                    {
#if MG_RAYS
                        g_mg_rng = randi(rng);
#endif
                        mg_s = mg_in(h, o, d, h.t, mg_path);
                        mg_c = mg_cover(mg_s, randf(rng));
                        if (any(mg_c.emit > 0.0))
                        {
#if FEAT_SPEC
                            Col ce = beta * rgb_emit4(mg_c.emit, lam);
#else
                            Col ce = beta * mg_c.emit;
#endif
                            add_light(radiance, ce, lam, bounce, PASS_EMIT, R.g_mat_info[m].x, pw_d, pw_g, pix, npix);
                        }
                    }
#endif
                    if (bounce == last || path_end)
                    {
                        alive = false;
                        continue;
                    }
#if FEAT_VIS
                    vis_v = vis_of(h);
#endif
                    n = h.normal;
                    if (dot(n, d) > 0.0) n = -n;
                    ng = n;
                    if (SCENE_FIELDS && h.kind == 3)
                    {
                        FieldNormals fnr = field_normals(h.fg, h.normal, fs, d);
                        ng = fnr.ng;
                        n = fnr.n;
                    }
                    else if (h.kind == 1 && R.g_has_vn != 0) n = mesh_shading_normal(h.prim, x, ng, d);
                    eps = h.eps;
#if FEAT_GRAPH
                    if (mg_on)
                    {
                        if (mg_c.pick < 0)
                        {
#if !FEAT_SPEC
                            if (gd)  // it only shines: that is its colour
                            {
                                float3 e = mg_c.emit + (mat_emits(m) ? mat_le(m, lam) : float3(0.0));
                                guide_add(pix, gpix, guide_tint(beta, beta0), e / (1.0 + max(e.x, max(e.y, e.z))), n);
                                gd = false;
                            }
#endif
                            alive = false;
                            continue;
                        }
#if MG_TOGETHER
                        beta_all = beta;
                        mg_all = mg_c.n > 1;
#endif
                        beta = beta * mg_col(mg_c.w, lam);
                        mg_l = mg_lobe_default(mg_s);
                        mg_lobe(mg_s, mg_c.pick, mg_l);
                        n = dot(mg_l.n, mg_l.n) > 1.0e-12 ? normalize(mg_l.n) : mg_s.N;
                        float nv = dot(n, -d);
                        if (nv < 0.01) n = normalize(n - d * (0.01 - nv));  // a bump may not face away from the ray
                        if (mg_l.mode == MG_TRANSLUCENT) n = -n;
                        albedo = mg_col(mg_l.base, lam);
                    }
#endif
                    float away = max(h.t, max(abs(x.x), max(abs(x.y), abs(x.z))));
                    if (away > 1000.0) eps = max(eps, 1.0e-6 * away);  // a hit is only this exact there (32-bit positions)
                    origin = x + ng * eps;
                    force_sss = 0;
                    st = ST_SSS_IN;
#if FEAT_WET
                    float wet = R.g_mat_skb[m].z > 0.0 ? 0.0 : wet_at(x, ng), pool = clamp(wet - 1.0, 0.0, 1.0);
                    wet = min(wet, 1.0);
                    if (wet > 0.0)
                    {
                        float dry_rough = 1.0;
#if FEAT_MAT
                        if (R.g_mat_pidx[m] >= 0)
                        {
                            PMat pw = pmat_lobes(R.g_pmats[R.g_mat_pidx[m]]);
                            float2 rmw = fs.ok == 1 ? shade_roughmetal(fs, pw.roughness, pw.metallic)
                                                    : float2(pw.roughness, pw.metallic);
                            dry_rough = rmw.x;
                            wet *= (1.0 - rmw.y) * (1.0 - pw.transmission);
                            pool *= (1.0 - rmw.y) * (1.0 - pw.transmission);
                        }
#endif
                        albedo = wet_albedo(albedo, wet, dry_rough);
                        if (pool > 0.0)  // still water lies level, whatever is under it; falling rain rings it
                        {
                            float2 tilt = ripple_tilt(x.xy, R.g_wet_info[2].x, R.g_wet_info[2].y);
                            n = normalize(lerp(n, float3(-tilt, 1.0), pool));
                        }
                    }
#endif
#if !FEAT_SPEC
#if FEAT_MAT
                    if (gd && R.g_mat_pidx[m] < 0)
#else
                    if (gd)
#endif
                    {
                        guide_add(pix, gpix, guide_tint(beta, beta0), albedo, n);
                        gd = false;
                    }
#endif
#if FEAT_MAT
                    int pid = R.g_mat_pidx[m];
                    if (pid >= 0)
                    {
                        // skin always walks (as pt.slang): its weight is not the Principled subsurface share
                        float sssw = R.g_mat_skb[m].z > 0.0 ? 1.0 : R.g_mat_sss[m].x;
                        PMat pm = pmat_lobes(R.g_pmats[pid]);
#if FEAT_GRAPH
                        if (mg_on)
                        {
                            pm = pmat_lobes(mg_l.pm);
                            sssw = mg_l.sss;
                        }
                        if (fs.ok == 1 && !mg_on)
#else
                        if (fs.ok == 1)
#endif
                        {
                            float2 rmv = shade_roughmetal(fs, pm.roughness, pm.metallic);
                            pm.roughness = rmv.x;
                            pm.metallic = rmv.y;
                            pm.spec_level *= s_shine;
                            float4 anv = shade_aniso(fs);  // painted marks: the lobe along them
                            if (anv.w >= 0.0) pm.aniso = anv.w;  // the tiles' 0 (painted isotropic) wins too
                            if (anv.w > 0.0) { pm.ax_x = anv.x; pm.ax_y = anv.y; pm.ax_z = anv.z; }
                            if (R.g_f_r[NF * R.g_inst[h.prim].fx.x + K_MASK] != 0)  // OpenPBR coat_weight from the mask tiles
                                pm.coat_w *= clamp(skin_at(fs, K_MASK, float3(1.0, 1.0, 0.0)).y, 0.0, 1.0);
                        }
#if FEAT_WET
                        pm.roughness = lerp(lerp(pm.roughness, min(pm.roughness, 0.25), wet), min(pm.roughness, 0.03), pool);
#endif
#if FEAT_CTL
                        if (g_film.ctl2.y > 0.0 && g_film.ctl2.y * min_pdf < 1.0)  // filter glossy: blurrier after a wide bounce
                            pm.roughness = max(pm.roughness, sqrt(0.5 * sqrt(1.0 - g_film.ctl2.y * min_pdf)));
#endif
#if FEAT_ALPHA
                        if (pm.roughness > g_film.ctl3.x) clear = false;
#endif
                        int back = thin_hit == 0 && dot(h.normal, d) > 0.0 ? 1 : 0;  // a thin wall has air on both sides
                        #if FEAT_SPEC
                        float4 tspec = refl4(R.g_p_spec[pid].xyz, lam), tcoat = refl4(R.g_p_coat[pid].xyz, lam);
                        float4 tsheen = refl4(R.g_p_sheen[pid].xyz, lam);
#if FEAT_GRAPH
                        if (mg_on) { tspec = mg_col(mg_l.spec, lam); tcoat = mg_col(mg_l.coat, lam); tsheen = mg_col(mg_l.sheen, lam); }
#endif
                        cl = closures_setup(pm, albedo, tspec, tcoat, tsheen, sssw, n, -d, back);
                        closures_spectral(cl, pm, lam, back, hero_only);
#else
                        float4 tspec = R.g_p_spec[pid], tcoat = R.g_p_coat[pid], tsheen = R.g_p_sheen[pid];
#if FEAT_GRAPH
                        if (mg_on) { tspec = c4(mg_l.spec); tcoat = c4(mg_l.coat); tsheen = c4(mg_l.sheen); }
#endif
                        cl = closures_setup(pm, c4(albedo), tspec, tcoat, tsheen, sssw, n, -d, back);
#endif
#if !FEAT_SPEC
                        if (gd)
                        {
                            gd_w = guide_tint(beta, beta0);
                            gd_c = cl.col_d.xyz + cl.col_g.xyz + cl.col_t.xyz;
                            gd_n = n;
                            gd_wait = guide_clear(cl);
                            gd = gd_wait >= 0.75;
                            if (!gd) guide_add(pix, gpix, gd_w, gd_c, gd_n);
                        }
#endif
                        cl.thin = thin_hit;
                        if (bounce == 0 && pm.transmission > 0.0) glass_seen(pix);
                        n_pick = pm.transmission > 0.0 ? float3(0.0) : n;
#if FEAT_GRAPH
                        if (mg_on)
                        {
                            cl.thin = pm.thin > 0.0 ? 1 : 0;
                            if (mg_l.mode == MG_REFRACT)
                            {
                                cl.only_t = 1;
                                cl.w_glass = float4(1.0 / max(cl.glass_es, 1.0e-9));  // single scatter, as Cycles' node
                            }
                        }
#endif
#if MG_TOGETHER
#if FEAT_WET
                        mg_all = mg_all && wet <= 0.0;
#endif
                        if (mg_all && mg_c.free != 0) n_pick = float3(0.0);
#endif
                        nee_on = 0;
                        if (any_light)
                        {
                            #if FEAT_PORTAL
                            LampSample ls = portal_lamp(ul, origin, x - ng * eps, ng, n_pick, rng, via, via_o, via_d, via_t);
                            float3 lwi = via_d;
#else
                            LampSample ls = film_lamp(ul, origin, x - ng * eps, ng, n_pick, rng);
                            vl_at = bounce;
                            float3 lwi = ls.wi;
#endif
                            if (ls.pdf > 0.0)
                            {
#if FEAT_GRAPH
                                BsdfEval ev = {};
                                if (mg_on && (mg_l.mode == MG_TOON || mg_l.mode == MG_TOON_GLOSSY)) ev = mg_toon_eval(mg_l, n, -d, lwi);
                                else ev = closures_eval(cl, lwi);
#else
                                BsdfEval ev = closures_eval(cl, lwi);
#endif
                                float w = mis_light(ls, ls.pdf, ev.pdf);
#if MG_TOGETHER
                                if (mg_all)
                                {
                                    // every lobe under this one light, each weighed against its own way of finding it: a leaf's two
                                    // sides, taken in turns, would be dark half the time and twice as bright the other half
                                    BsdfEval sum = {};
                                    for (int k = 0; k < mg_c.n; k++)
                                    {
                                        if (all(mg_c.all[k] <= 0.0)) continue;
                                        BsdfEval one = ev;
                                        if (k != mg_c.pick) one = mg_eval(mg_s, k, d, back, lwi);
                                        if (sharp(one.pdf)) continue;
                                        float4 wk = c4(mg_c.all[k]) * mis_light(ls, ls.pdf, one.pdf);
                                        sum.f += wk * one.f;
                                        sum.f_d += wk * one.f_d;
                                        sum.f_g += wk * one.f_g;
                                    }
                                    ev = sum;
                                    w = 1.0;
                                }
#endif
#if FEAT_CTL
                                if (vray == VIS_DIFFUSE)  // caustics: light a mirror or glass would throw on a dull surface
                                {
                                    if ((g_film.ctl1.z & CTL_NO_REFLECT_CAUSTICS) != 0)
                                    {
                                        ev.f = max(ev.f - ev.f_g, float4(0.0));
                                        ev.f_g = float4(0.0);
                                    }
                                    if ((g_film.ctl1.z & CTL_NO_REFRACT_CAUSTICS) != 0) ev.f = min(ev.f, ev.f_d + ev.f_g);
                                }
#endif
#if FEAT_VIS
                                if (ls.m >= 0)  // a light hidden from some of the lobes
                                {
                                    int lv = vis_lamp(ls.m);
                                    float4 f_t = max(ev.f - ev.f_d - ev.f_g, float4(0.0));
                                    if ((lv & VIS_DIFFUSE) != 0) ev.f_d = float4(0.0);
                                    if ((lv & VIS_GLOSSY) != 0) ev.f_g = float4(0.0);
                                    if ((lv & VIS_TRANS) != 0) f_t = float4(0.0);
                                    if (lv != 0) ev.f = ev.f_d + ev.f_g + f_t;
                                }
                                if (LAMP_FX)
                                {
                                    float3 k = lamp_share(ls.m);
                                    float4 f_t = max(ev.f - ev.f_d - ev.f_g, float4(0.0));
                                    ev.f_d = ev.f_d * k.x;
                                    ev.f_g = ev.f_g * k.y;
                                    ev.f = ev.f_d + ev.f_g + f_t * k.z;
                                }
                                nee_lm = ls.m;
#endif
                                if (ev.f.x + ev.f.y + ev.f.z + ev.f.w > 0.0 && !sharp(ev.pdf))
                                {
                                    float tr = 1.0;
                                    nee_on = 1;
                                    ro = ls.o;
                                    rdir = ls.wi;
                                    rtmax = ls.dist * (1.0 - 1.0e-4);
#if FEAT_PORTAL
                                    if (via >= 0)  // first as far as the disc
                                    {
                                        ro = via_o;
                                        rdir = via_d;
                                        rtmax = via_t * (1.0 - 1.0e-4);
                                        via_t = ls.dist * (1.0 - 1.0e-4) - via_t * portal_scale(via);
                                    }
#endif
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
#if MG_TOGETHER
                    if (mg_all && nee_next == AFTER_PRIN) nee_b = beta_all;
#endif
                    rtmin = hair_skip >= 0 ? 0.0 : RAY_EPS;
                    rshadow = R.g_thin != 0 ? 0 : 1;  // through thin surfaces: nearest hits, one after another
#if FEAT_VIS
                    if (nee_on == 1 && !vis_lit(vis_v, nee_lm)) nee_on = 0;
#endif
#if FEAT_CTL
                    if (nee_on == 1 && nee_next == AFTER_PRIN)
                        nee_on = light_worth(colmax(nee_b * nee_f * nee_le) * nee_sc, rng, nee_sc) ? 1 : 0;
#endif
                    trace = nee_on == 1;
                }
                continue;
            }
            if (st == ST_NEE)
            {
                if (nee_on == 1 && q.kind != 0 && R.g_thin != 0)
                {
#if FEAT_GRAPH
                    MgPath mg_sh = mg_path;
                    mg_sh.kind = 8;
                    Col tp = mg_has(q) ? mg_through(q, ro, rdir, q.t + t_skip, mg_sh, lam) : thin_pass(q, rdir, lam);
#else
                    Col tp = thin_pass(q, rdir, lam);
#endif
                    if (colmax(tp) > 0.0)
                    {
                        nee_b = nee_b * tp;
                        float adv = q.t + THIN_STEP;
                        thin_back = q.kind == 1 ? THIN_STEP : 0.0;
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
#if FEAT_HOLE
                    {
                        float3 a = ro - rdir * t_skip;
                        float3 c0 = (a - hole_c()) / hole_rs();
                        float tc = -dot(c0, rdir) * hole_rs();
                        float te = min(rtmax + t_skip, max(tc, 0.0) + 2.0 * R.g_hole[2].y * hole_rs());
                        if (hole_blocks(a, rdir, rtmax + t_skip)) vtr = float4(0.0);
                        else vtr *= hole_disk(c0, c0 + rdir * (te / hole_rs()), rdir, dot(cross(c0, rdir), cross(c0, rdir)),
                                              randf(rng), lam, FEAT_SPEC, true).tr;
                    }
#endif
#if FEAT_PORTAL
                    if (via >= 0)  // as far as the disc: now on from the other one
                    {
                        nee_b = nee_b * col4(vtr);
                        ro = portal_point(via, ro + rdir * portal_at(via, ro, rdir));
                        rdir = portal_turn(via, rdir);
                        rtmin = 0.0;
                        rtmax = via_t;
                        t_skip = 0.0;
                        via = -1;
                        hair_skip = -1;
                        trace = true;
                        continue;
                    }
#endif
                    Col c = nee_b * col4(vtr) * nee_f * nee_le * nee_sc;
                    add_light(radiance, c, lam, bounce + 1, PASS_EMIT, nee_lg, nee_pd, nee_pg, pix, npix);
                }
                nee_on = 0;
                t_skip = 0.0;
#if FEAT_PORTAL
                via = -1;
#endif
                if (LAMB_NEE > 1 && nee_next == AFTER_LAMB)
                {
                    if (lamb_k + 1 < LAMB_NEE)  // the vertex's next light sample
                    {
                        lamb_k += 1;
                        st = ST_LAMB;
                        continue;
                    }
                    lamb_k = 0;
                }
                if (nee_next == AFTER_VOL)
                {
#if FEAT_VOL
                    float3 nd = hg_sample(vol_g(), d, ub.x, ub.y);
                    pdf_bsdf = hg_eval(vol_g(), dot(d, nd));
                    if (FILM_VOL_RR == 1 && !roulette(beta, rng, bounce))
                    {
                        alive = false;
                        continue;
                    }
                    o = xs;
                    d = nd;
                    n_prev = float3(0.0);
                    prev_vol = 1;
#if FEAT_GRAPH
                    mg_path.kind = 5;
#endif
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
                    prev_vol = 0;
                    next_path = true;
                }
#endif
                else if (nee_next == AFTER_PRIN)
                {
#if FEAT_MAT
#if FEAT_GRAPH
                    BsdfSample bs = {};
                    if (mg_on && (mg_l.mode == MG_TOON || mg_l.mode == MG_TOON_GLOSSY)) bs = mg_toon_sample(mg_l, n, -d, ub.xy);
                    else bs = closures_sample(cl, ub);
#else
                    BsdfSample bs = closures_sample(cl, ub);
#endif
#if !FEAT_SPEC
                    if (gd && (bs.ok == 0 || bs.sss == 1 || (gd_wait < 0.999 && bs.pdf < GUIDE_PDF)))  // not by its sharp share: it counts itself
                    {
                        // (a thin wall's own light through it already went straight on, as the paths that did not stop)
                        if (thin_hit == 0 || bs.ok == 1) guide_add(pix, gpix, gd_w, gd_c, gd_n);
                        gd = false;
                    }
#endif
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
#if FEAT_GRAPH
                    if (mg_on && bs.ok == 1 && bs.sss == 0)
                    {
                        // a bent normal sent it through the surface it should leave: that share is lost, as in Cycles
                        if (bs.refract == 0 && (dot(bs.wo, ng) <= 0.0) != (mg_l.mode == MG_TRANSLUCENT))
                        {
                            alive = false;
                            continue;
                        }
                        bool dull = bs.pdf < 1.0e5 && dot(bs.pd, float4(1.0)) > dot(bs.pg, float4(1.0));
                        mg_path.kind = bs.refract == 1 || mg_l.mode == MG_TRANSLUCENT ? 4 : (dull ? 1 : (bs.pdf >= 1.0e5 ? 3 : 2));
                        mg_path.depth += int4(0, mg_path.kind == 1 ? 1 : 0, mg_path.kind == 2 || mg_path.kind == 3 ? 1 : 0, mg_path.kind == 4 ? 1 : 0);
                    }
                    else if (bs.sss == 1) { mg_path.kind = 1; mg_path.depth += int4(0, 1, 0, 0); }
                    else { mg_path.kind = dot(bs.pd, float4(1.0)) > 2.0 ? 1 : (bs.refract == 1 ? 4 : 2); }
#endif
                    int lobe = bs.sss == 1 ? VIS_DIFFUSE
                             : (bs.refract == 1 ? VIS_TRANS : (dot(bs.pd, float4(1.0)) > dot(bs.pg, float4(1.0)) ? VIS_DIFFUSE : VIS_GLOSSY));
#if FEAT_CTL
                    if (vray == VIS_DIFFUSE && ((lobe == VIS_GLOSSY && (g_film.ctl1.z & CTL_NO_REFLECT_CAUSTICS) != 0)
                                                || (lobe == VIS_TRANS && (g_film.ctl1.z & CTL_NO_REFRACT_CAUSTICS) != 0)))
                    {
                        alive = false;
                        continue;
                    }
#endif
#if FEAT_VIS || FEAT_ALPHA || FEAT_CTL
                    vray = lobe;
#endif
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
#if FEAT_GRAPH
                        if (mg_on && mg_l.mode == MG_TRANSLUCENT) o = x - ng * eps;
#endif
                        if (bs.refract == 1)
                        {
                            o = x - ng * eps;
                            // each refraction crosses the solid's surface: in, it absorbs; out again, clear (a toggle:
                            // a mesh's normals may face either way)
                            in_solid = 1 - in_solid;
                            sig_in = in_solid != 0 ? mat_sigma(h) : float3(0.0);
#if FEAT_GRAPH
                            if (mg_on) sig_in = in_solid != 0 ? float3(mg_l.pm.sig_r, mg_l.pm.sig_g, mg_l.pm.sig_b) : float3(0.0);
#endif
                        }
                        d = bs.wo;
                        n_prev = n_pick;
                        prev_vol = 0;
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
                    pdf_bsdf = max(dot(n, nd), 1.0e-8) / FILM_PI / float(LAMB_NEE);  // (MIS only: LAMB_NEE light samples)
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
                    prev_vol = 0;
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
                if (SCENE_FIELDS && h.kind == 3 && skb.z > 0.0)  // FR6: per-surface skin from the store's skin tiles
                {
                    fs.fp = relief_fp(h.t);  // C2: the footprint the march used
                    ska = shade_skin_a(fs, ska);
                    skb = shade_skin_b(fs, skb);
                }
                if (skb.z > 0.0) sss_w = 1.0;
#if FEAT_GRAPH
                if (mg_on)
                {
                    sss_w = force_sss == 1 ? 1.0 : 0.0;
                    ior = mg_l.pm.ior;
                    rough = 1.0;
                }
#endif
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
#if FEAT_GRAPH
                    if (mg_on)
                    {
                        float mr = max(max(mg_l.radius.x, max(mg_l.radius.y, mg_l.radius.z)), 1.0e-9);
                        sig = 1.0 / max(rgb_refl4(mg_l.radius / mr, lam) * mr, float4(1.0e-9));
                    }
#endif
                    float4 a4 = float4(vdh_alpha(albedo.x), vdh_alpha(albedo.y), vdh_alpha(albedo.z), vdh_alpha(albedo.w));
                    epi4 = float4(0.0);
                    if (FEAT_SKIN && skb.z > 0.0)  // biophysical skin: real coefficients at each hero wavelength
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
                        float pig = R.g_mat_skb[m].w;  // an added pigment (SkinParams.pigment): half on the way in, half out
                        if (pig > 0.0) epi4 = epi4 - 0.5 * pig * log(clamp(albedo, float4(0.004), float4(1.0)));
                    }
#else
                    float3 rad = R.g_mat_sss_r[m].xyz;
#if FEAT_GRAPH
                    if (mg_on) rad = max(mg_l.radius, float3(1.0e-9));
#endif
                    float4 sig = float4(1.0 / rad.x, 1.0 / rad.y, 1.0 / rad.z, 1.0 / rad.x);
                    float4 a4 = float4(vdh_alpha(albedo.x), vdh_alpha(albedo.y), vdh_alpha(albedo.z), vdh_alpha(albedo.x));
                    epi4 = float4(0.0);
                    if (FEAT_SKIN && skb.z > 0.0)  // biophysical skin, RGB preview: one wavelength per channel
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
                        float pig = R.g_mat_skb[m].w;
                        if (pig > 0.0) epi4 = epi4 - 0.5 * pig * log(clamp(albedo.xyzx, float4(0.004), float4(1.0)));
                    }
#endif
                    epi_on = 0;
                    epi_back = 0;
                    if (FEAT_SKIN && es4.x > 0.0)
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
                        if (R.g_mat_skb[m].w < 0.0)  // SkinParams.exact: what the layers send back, to the surface's colour
                        {
                            float4 rd4 = float4(vdh_colour(a4.x), vdh_colour(a4.y), vdh_colour(a4.z), vdh_colour(a4.w));
                            float4 all4 = rc4 + tc4 * rd4 * etd4 / max(float4(1.0) - erd4 * rd4, float4(1.0e-3));
                            beta = beta * col4(clamp(SKIN_ASKED(albedo) / max(all4, float4(1.0e-4)), float4(0.0), float4(64.0)));
                        }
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
                        wk_a4 = a4;
                    }
                    else
                    {
                        float4 t_in = exp4(-epi4 / max(abs(dot(wo, n)), 0.2));
                        beta = beta * col4(t_in);
                        if (skb.z > 0.0 && R.g_mat_skb[m].w < 0.0)  // exact, as above: in and out of a layer that only absorbs
                        {
                            float4 all4 = float4(vdh_colour(a4.x), vdh_colour(a4.y), vdh_colour(a4.z), vdh_colour(a4.w)) * exp4(-3.0 * epi4);
                            beta = beta * col4(clamp(SKIN_ASKED(albedo) / max(all4, float4(1.0e-4)), float4(0.0), float4(64.0)));
                        }
                    }
                    if (h.kind == 1) p_in = x - n * min(RAY_EPS, 0.01 / maxc4(sig));
                    if (SCENE_FIELDS && h.kind == 3) p_in = x - ng * min(RAY_EPS, 0.01 / maxc4(sig));
                    wk = sss_begin(p_in, n, wo, sig, a4, walk_beta(beta), randi(rng));
                    walk_field = h.kind == 3 ? 1 : 0;
                    walk_skin = SCENE_SHELLS && h.kind == 3 && skb.z > 0.0 && R.g_inst_shell[h.prim] >= 0 && R.g_sh_on[R.g_inst_shell[h.prim]] != 0 ? 1 : 0;
                    walk_in = 0;
                    walk_past = 0.0;
                    if (FILM_STATS == 1) nst.w += 1.0;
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
                if (!walked)
                {
                    if (walk_passes(q, wk.rd, walk_field, walk_skin, walk_in))  // as in the loop above
                    {
                        walk_past += q.t + THIN_STEP;
                        walk_back = q.kind == 1 ? THIN_STEP : 0.0;
                        if (walk_past < wk.tmax)
                        {
                            ro = wk.rp + wk.rd * walk_past;
                            rdir = wk.rd;
                            rtmin = 0.0;
                            rtmax = wk.tmax - walk_past;
                            trace = true;
                            continue;
                        }
                        q.kind = 0;
                    }
                    else q.t += walk_past;
                    walk_past = 0.0;
                    sss_advance(wk, q);
                    if (wk.done == 0) sss_prepare(wk);
                }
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
                if (FEAT_SKIN && epi_on != 0)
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
                        float3 nb = wk.exit_n;
                        float3 db = onb_cosine(-nb, randf(rng), randf(rng));
                        float4 bb = wk.thr * erd4 * (tot / mb);
                        wk = sss_begin(wk.rp - nb * min(RAY_EPS, 0.01 / maxc4(wk.sigma_t)), nb, db, wk.sigma_t, wk_a4, bb,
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
                    beta = col4(wk.thr * etd4 * (tot / mt));
                }
                else
                {
                    float4 t_out = exp4(-epi4 / max(abs(dot(wk.rd, wk.exit_n)), 0.2));
                    beta = col4(wk.thr * t_out);
                }
                x = wk.rp;
                n = wk.exit_n;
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
                    float4 ulk = ul;
                    if (LAMB_NEE > 1 && lamb_k > 0) ulk = float4(randf(rng), randf(rng), randf(rng), randf(rng));
                    #if FEAT_PORTAL
                    LampSample ls = portal_lamp(ulk, origin, origin, float3(0.0), n, rng, via, via_o, via_d, via_t);
                    float cos_x = dot(n, via_d);
#else
                    LampSample ls = film_lamp(ulk, origin, origin, float3(0.0), n, rng);
                    vl_at = bounce;
                    float cos_x = dot(n, ls.wi);
#endif
#if FEAT_VIS
                    nee_lm = ls.m;
                    if (!vis_lit(vis_v, ls.m) || (ls.m >= 0 && (vis_lamp(ls.m) & VIS_DIFFUSE) != 0)) ls.pdf = 0.0;
#endif
                    if (ls.pdf > 0.0 && cos_x > 0.0)
                    {
                        float tr = 1.0;
                        float pdf_b = cos_x / FILM_PI;
                        float pl = ls.pdf * float(LAMB_NEE);  // power heuristic with the sample counts
                        float w = mis_light(ls, pl, pdf_b) / float(LAMB_NEE);
                        nee_on = 1;
                        ro = ls.o;
                        rdir = ls.wi;
                        rtmin = RAY_EPS;
                        rtmax = ls.dist * (1.0 - 1.0e-4);
#if FEAT_PORTAL
                        if (via >= 0)  // first as far as the disc
                        {
                            ro = via_o;
                            rdir = via_d;
                            rtmax = via_t * (1.0 - 1.0e-4);
                            via_t = ls.dist * (1.0 - 1.0e-4) - via_t * portal_scale(via);
                        }
#endif
                        rshadow = R.g_thin != 0 ? 0 : 1;
                        nee_b = beta;
                        nee_f = albedo;
                        nee_le = lamp_le_c(ls, lam);
#if FEAT_VIS
                        if (LAMP_FX) nee_le = nee_le * lamp_share_of(ls.m, VIS_DIFFUSE);
#endif
                        nee_sc = cos_x / FILM_PI * tr * w / ls.pdf;
                        nee_lg = lamp_lg(ls.m);
                        nee_pd = pw_d;
                        nee_pg = pw_g;
#if FEAT_CTL
                        nee_on = light_worth(colmax(nee_b * nee_f * nee_le) * nee_sc, rng, nee_sc) ? 1 : 0;
#endif
                    }
                }
                nee_next = AFTER_LAMB;
                st = ST_NEE;
                trace = nee_on == 1;
                continue;
            }
            if (next_path)
            {
#if FEAT_VIS || FEAT_ALPHA || FEAT_CTL
                if (nee_next == AFTER_VOL) vray = VIS_VOLUME;
                else if (nee_next == AFTER_HAIR) vray = VIS_GLOSSY;
                else if (nee_next == AFTER_LAMB) vray = VIS_DIFFUSE;
#endif
#if FEAT_ALPHA
                if (vray != VIS_TRANS || (g_film.ctl1.z & CTL_CLEAR_GLASS) == 0) clear = false;
#endif
#if FEAT_CTL
                n_kind += int4(vray == VIS_DIFFUSE ? 1 : 0, vray == VIS_GLOSSY ? 1 : 0, vray == VIS_TRANS ? 1 : 0,
                               vray == VIS_VOLUME ? 1 : 0);
                if (any(n_kind > g_film.ctl0)) path_end = true;
                if (pdf_bsdf < 1.0e5) min_pdf = min(min_pdf, pdf_bsdf);
#endif
                bounce += 1;
                if (bounce >= fr.max_bounces + 2)
                {
                    alive = false;
                    continue;
                }
                rng = rand_pcg(rng);  // trace(..., wp.randi(rng), ...)
                st = ST_PATH;
#if FEAT_GRAPH
                mg_path.depth.x = bounce;
                if (nee_next == AFTER_LAMB) mg_path.kind = 1;
#endif
                ro = o;
                rdir = d;
#if FEAT_PORTAL
                mo = o;
                mn = n_prev;
                pt_n = 0;
                pt_min = RAY_EPS;
                pt_nee = PORTAL_SHARE > 0.0 && (nee_next == AFTER_PRIN || nee_next == AFTER_LAMB) ? 1 : 0;
#endif
                rtmin = hair_skip >= 0 ? 0.0 : RAY_EPS;
                rtmax = 1.0e30;
                rshadow = 0;
                trace = true;
#if FEAT_CTL
                if (g_film.ctl1.y > 0 && bounce > g_film.ctl1.y) rtmax = g_film.ctl2.z;
#endif
#if FEAT_HOLE
                hole_new = true;
#endif
            }
        }
#if FEAT_SPEC
        float3 smp = xyz_of(radiance, lam);
#else
        if (gd && gd_wait > 0.0) guide_add(pix, gpix, gd_w, gd_c, gd_n);
        float3 smp = radiance;
#endif
#if FEAT_ALPHA
        if (caught)
        {
            bool alone = (fr.ctl1.z & CTL_CATCH_ONLY) != 0;
            int cp = (alone ? 2 : 1) * gpix + pix;
            R.g_film_a[cp] = R.g_film_a[cp] + float4(smp, alpha_c);
            smp = float3(0.0);
            if (alone) alpha_bg = float3(0.0);
        }
        if ((fr.ctl1.z & CTL_CATCH_ONLY) != 0) continue;
        R.g_film_a[pix] = R.g_film_a[pix] + float4(alpha_bg, alpha_t);
#endif
        total += smp;
        if (((fr.sample0 + s) & 1) != 0) odd += smp;
    }
#if FEAT_ALPHA
    if ((fr.ctl1.z & CTL_CATCH_ONLY) != 0) return;
#endif
    // w counts the pixel's samples (adaptive sampling gives pixels different counts; film.py divides by it then)
    R.g_accum[pix] = R.g_accum[pix] + float4(total, float(fr.n_samples));
    if (fr.adapt_half != 0) R.g_half[pix] = R.g_half[pix] + float4(odd, 0.0);
    if (FILM_STATS == 2) nst.w = float(getRealtimeClock().x - t_all);
    if (FILM_STATS != 0) R.g_half[pix] = R.g_half[pix] + nst;
}
