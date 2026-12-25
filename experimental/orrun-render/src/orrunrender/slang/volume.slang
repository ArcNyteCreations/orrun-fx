// SPDX-License-Identifier: GPL-3.0-or-later
// FR6 participating media (orrunrender/volume.py, line for line): Cycles' Principled Volume over sparse 8^3 leaves,
// delta tracking with spectral weights against per-leaf majorants (null collisions), emission picked up at every
// tentative collision, ratio-tracked shadows, a DDA over the leaf grid skipping empty leaves, HG phase function.

import res;
import sampler;
import spectral;

// Link-time switches (film.py scene_constants): how many volumes the scene has, and whether one glows in a colour of its
// own. With several, g_vol_i says which one the reads below mean: vol_run leaves it at the one a path scattered in
extern static const int VOL_COUNT = 1;
extern static const bool VOL_GLOW = false;
extern static const bool VOL_TINT = false;   // one has colours of its own at every voxel (g_vol_rgb)
extern static const bool VOL_LIGHT = false;  // surfaces look for glowing gas with light samples (vol_light)
// the ray that vol_run follows left a surface where such a light sample was taken: the density of its direction there (0: not
// so) and how far from there it starts
static float g_vl_pdf = 0.0;
static float g_vl_dist = 0.0;
static int g_vol_i = 0;
static float4 g_vol_lam = float4(0.0);  // the path's wavelengths, for the volumes' own colours (set by vol_col4)
static int g_vol_spec = 0;
int vol_cell0() { return VOL_COUNT > 1 ? int(R.g_vol_fx[4 * g_vol_i + 2].x) : 0; }  // its first leaf cell

static const float SIGMA_SB = 5.670373e-8 * 1.0e-6 / 3.14159265358979;
static const float BB_STEP = 20.0;
static const int BB_ROWS = 2501;
static const float SOOT_K = 8.75;           // volume.py SOOT_K, SOOT_WHITE_K (gas_view.slang has the same)
static const float SOOT_WHITE_K = 1800.0;
static const float BB_MIN_K = 400.0;
static const int MAX_COLLISIONS = 200000;
static const float VOL_PI = 3.14159265358979;

struct VolEvent
{
    int kind;     // 0 passed through, 1 scattered at t, 2 absorbed
    float t;
    float4 beta;
    float4 le;    // emission picked up (already times the path weight)
};

// Motion blur: one moves while the shutter is open (Volume.velocity). Per leaf 4^3 velocities [voxels a frame], as halves
extern static const bool VOL_MOVES = false;

int floor8(int i) { return i >= 0 ? i / 8 : -((7 - i) / 8); }

int vox(VolInfo v, int i, int j, int k)
{
    int ti = floor8(i);
    int tj = floor8(j);
    int tk = floor8(k);
    int ci = ti - v.lo.x;
    int cj = tj - v.lo.y;
    int ck = tk - v.lo.z;
    if (ci < 0 || cj < 0 || ck < 0 || ci >= v.dim.x || cj >= v.dim.y || ck >= v.dim.z) return -1;
    int row = R.g_vol_leaf[vol_cell0() + (ck * v.dim.y + cj) * v.dim.x + ci];
    if (row < 0) return -1;
    return row * 512 + (i - ti * 8) * 64 + (j - tj * 8) * 8 + (k - tk * 8);
}

struct Corners
{
    int i[8];
    float w[8];
};

// The gas's velocity at g [voxels a frame], trilinear over cells of 2^3 voxels; still where there is no leaf
float3 vol_vel(VolInfo v, float3 g)
{
    float3 f = 0.5 * g - float3(0.5);
    float3 fl = floor(f);
    float3 a = f - fl;
    float3 s = float3(0.0);
    for (int n = 0; n < 8; n++)
    {
        int3 di = int3(n & 1, (n >> 1) & 1, (n >> 2) & 1);
        int3 c = 2 * (int3(fl) + di);  // the cell's first voxel
        int q = vox(v, c.x, c.y, c.z);
        if (q < 0) continue;
        int leaf = q / 512, r = q & 511;
        uint2 h = R.g_vol_vel[leaf * 64 + ((r >> 7) & 3) * 16 + ((r >> 4) & 3) * 4 + ((r >> 1) & 3)];
        float3 w = lerp(float3(1.0) - a, a, float3(di));
        s += float3(f16tof32(h.x & 0xffffu), f16tof32(h.x >> 16), f16tof32(h.y & 0xffffu)) * (w.x * w.y * w.z);
    }
    return s;
}

// Where what is at g now, at the path's moment, was on the frame: back along its way, by the velocity it had there
// (one fixed-point step, as Cycles takes for a velocity grid)
float3 vol_was(VolInfo v, float3 g)
{
    float4 m = R.g_vol_fx[4 * g_vol_i + 2];
    if (m.w == 0.0) return g;
    float dt = m.y + m.z * clamp(g_time, 0.0, 1.0);
    return g - dt * vol_vel(v, g - dt * vol_vel(v, g));
}

// Trilinear corners around g (voxel units, voxel i spans [i, i + 1))
Corners corners(VolInfo v, float3 g)
{
    if (VOL_MOVES) g = vol_was(v, g);
    float3 f = g - float3(0.5);
    float3 fl = floor(f);
    int i0 = int(fl.x);
    int j0 = int(fl.y);
    int k0 = int(fl.z);
    float3 a = f - fl;
    Corners c;
    for (int n = 0; n < 8; n++)
    {
        int di = n & 1;
        int dj = (n >> 1) & 1;
        int dk = (n >> 2) & 1;
        float wx = di == 1 ? a.x : 1.0 - a.x;
        float wy = dj == 1 ? a.y : 1.0 - a.y;
        float wz = dk == 1 ? a.z : 1.0 - a.z;
        c.i[n] = vox(v, i0 + di, j0 + dj, k0 + dk);
        c.w[n] = wx * wy * wz;
    }
    return c;
}

float read_dens(Corners c)
{
    float s = 0.0;
    for (int n = 0; n < 8; n++)
        if (c.i[n] >= 0) s += R.g_vol_dens[c.i[n]] * c.w[n];
    return s;
}

float read_temp(Corners c)
{
    float s = 0.0;
    for (int n = 0; n < 8; n++)
        if (c.i[n] >= 0) s += R.g_vol_temp[c.i[n]] * c.w[n];
    return s;
}

float read_flame(Corners c)
{
    float s = 0.0;
    for (int n = 0; n < 8; n++)
        if (c.i[n] >= 0) s += R.g_vol_flame[c.i[n]] * c.w[n];
    return s;
}

float planck_v(float lam_nm, float temp)
{
    float lam = lam_nm * 1.0e-3;  // micrometres: metres to the fifth power leave float's range when a compiler folds them
    return 1.19104e14 / (lam * lam * lam * lam * lam) / (exp(1.438777e4 / (lam * temp)) - 1.0);
}

float4 bb_row(float temp)
{
    float x = clamp(temp / BB_STEP, 0.0, float(BB_ROWS - 1) - 1.0e-3);
    int i = int(x);
    float f = x - float(i);
    return R.g_bb_tab[i] * (1.0 - f) + R.g_bb_tab[i + 1] * f;
}

float sig_poly(float3 c, float lam)
{
    if (c.z > 1.0e5) return 1.0;
    if (c.z < -1.0e5) return 0.0;
    float t = (lam - 360.0) / 470.0;
    float x = (c.x * t + c.y) * t + c.z;
    return 0.5 + x / (2.0 * sqrt(1.0 + x * x));
}

float4 spec4(float3 c, float4 lam)
{
    return float4(sig_poly(c, lam.x), sig_poly(c, lam.y), sig_poly(c, lam.z), sig_poly(c, lam.w));
}

// The scattering colour at the path's wavelengths (spectral) or as (r, g, b, g) (RGB)
float4 vol_col4(float4 lam, int spec)
{
    g_vol_lam = lam;
    g_vol_spec = spec;
    VolInfo v = R.g_vol[g_vol_i];
    if (spec == 1) return spec4(v.col_c.xyz, lam);
    return float4(v.col.x, v.col.y, v.col.z, v.col.y);
}

// the scattering colour at a place, for a volume with colours of its own
float4 vol_tint(Corners c, float4 lam, int spec, float4 col4)
{
    if (R.g_vol_fx[4 * g_vol_i + 3].x == 0.0) return col4;
    float4 s = float4(0.0);
    for (int n = 0; n < 8; n++)
        if (c.i[n] >= 0) s += float4(R.g_vol_rgb[2 * c.i[n]].xyz, 1.0) * c.w[n];
    if (s.w <= 0.0) return col4;
    float3 rgb = s.xyz / s.w;
    return spec == 1 ? rgb_refl4(rgb, lam) : float4(rgb, rgb.y);
}

float4 vol_k4(float4 lam, int spec)
{
    VolInfo v = R.g_vol[g_vol_i];
    if (spec == 1) return max(float4(1.0) - spec4(v.sac_c.xyz, lam), float4(0.0));
    return float4(v.kab.x, v.kab.y, v.kab.z, v.kab.y);
}

float4 vol_emit(VolInfo v, Corners c, float4 lam, int spec)
{
    float b = v.kab.w;
    int has_t = v.dim.w & 1;
    int has_f = (v.dim.w >> 1) & 1;
    if (has_f == 1)
        b = b * read_flame(c);
    else  // no flame grid: the grid's active voxels emit, faded over the last half voxel
    {
        float occ = 0.0;
        for (int q = 0; q < 8; q++)
            if (c.i[q] >= 0) occ += c.w[q];
        b = b * occ;
    }
    if (b <= 0.0) return float4(0.0);
    float temp = v.tint.w;
    if (has_t == 1) temp = v.sac_c.w * read_temp(c) + v.tint.w;
    if (temp <= 0.0) return float4(0.0);
    if ((v.dim.w & 4) != 0)  // soot in ppm: Kirchhoff, its absorption times Planck's light at its temperature
    {
        if (temp < BB_MIN_K) return float4(0.0);
        // soot absorbs as 1 / wavelength, so it looks a little hotter than it is (Wien: 1/T less wavelength / c2)
        float tc = 1.0 / (1.0 / temp - 3.9e-5);
        float4 rs = bb_row(tc);
        float ks = b * SOOT_K * v.tint_c.w * bb_row(SOOT_WHITE_K).w / max(bb_row(temp).w, 1.0e-30);
        if (spec == 1)
            return spec4(v.tint_c.xyz, lam)
                * float4(planck_v(lam.x, tc), planck_v(lam.y, tc), planck_v(lam.z, tc), planck_v(lam.w, tc)) * (ks * rs.w);
        return max(float4(rs.x, rs.y, rs.z, rs.y), float4(0.0)) * float4(v.tint.xyz, v.tint.y) * ks;
    }
    float t2 = temp * temp;
    float inten = SIGMA_SB * (1.0 + b * (t2 * t2 - 1.0)) * v.tint_c.w;
    if (inten <= 0.0) return float4(0.0);
    if (temp < BB_MIN_K) return float4(0.0);
    float4 row = bb_row(temp);
    if (spec == 1)
    {
        float4 tint = spec4(v.tint_c.xyz, lam);
        float k = inten * row.w;
        return float4(tint.x * planck_v(lam.x, temp), tint.y * planck_v(lam.y, temp), tint.z * planck_v(lam.z, temp),
                      tint.w * planck_v(lam.w, temp)) * k;
    }
    float3 rgb = v.tint.xyz * row.xyz * inten;
    return float4(rgb.x, rgb.y, rgb.z, rgb.y);
}

// The free glow (volume.py Volume.glow): a colour that goes over to a second one as the channel rises to 1
float4 vol_glow(Corners c, float4 lam, int spec)
{
    if (VOL_TINT && R.g_vol_fx[4 * g_vol_i + 3].x != 0.0)
    {
        float3 e = float3(0.0);
        for (int n = 0; n < 8; n++)
            if (c.i[n] >= 0) e += R.g_vol_rgb[2 * c.i[n] + 1].xyz * c.w[n];
        if (spec == 1) return rgb_emit4(e, lam);
        return float4(e, e.y);
    }
    float g = 0.0;
    for (int n = 0; n < 8; n++)
        if (c.i[n] >= 0) g += R.g_vol_glow[c.i[n]] * c.w[n];
    if (g <= 0.0) return float4(0.0);
    float4 a = R.g_vol_fx[4 * g_vol_i], b = R.g_vol_fx[4 * g_vol_i + 1];
    float3 rgb = lerp(a.xyz, b.xyz, saturate(g)) * (a.w * g);
    if (spec == 1) return rgb_emit4(rgb, lam);
    return float4(rgb, rgb.y);
}

float avg4v(float4 a) { return 0.25 * (a.x + a.y + a.z + a.w); }
float max4v(float4 a) { return max(max(a.x, a.y), max(a.z, a.w)); }

// --- glowing gas as a light: a point in a leaf picked by how much it shines, evenly inside it. Balanced with the light that
// rays pick up on their way (vl_share), so both together count it once
float4 vol_shine(Corners c, float4 lam, int spec)
{
    VolInfo v = R.g_vol[g_vol_i];
    float4 e = float4(0.0);
    if (v.kab.w > 0.0) e += vol_emit(v, c, lam, spec);
    if (VOL_GLOW) e += vol_glow(c, lam, spec);
    return e;
}

int vol_cell(VolInfo v, int3 c) { return vol_cell0() + (c.z * v.dim.y + c.y) * v.dim.x + c.x; }

// How deep the glowing part is, about [m]. A ray meets a stretch of gas and a light sample a point of it: with this both
// densities are per direction and can be compared (any length gives the right light, a fitting one the least noise)
float vl_depth() { return R.g_vol_fx[4 * g_vol_i + 3].y; }

// the share of the light that a ray finds itself at distance t in leaf ``cell``
float vl_share(int cell, float t)
{
    if (!VOL_LIGHT || g_vl_pdf <= 0.0) return 1.0;
    float d = g_vl_dist + t;
    float pl = R.g_vol_lp[cell] * d * d * vl_depth();
    return g_vl_pdf * g_vl_pdf / (g_vl_pdf * g_vl_pdf + pl * pl);
}

struct VolLight
{
    float3 y;
    float p;     // its chance per volume times the depth; 0: none
    float deep;  // vl_depth
    int vol;
};

VolLight vol_light(float u, float3 r)
{
    VolLight l = (VolLight)0;
    int n = R.g_vol_li[0].x;
    if (n == 0) return l;
    int a = 1, b = n;
    while (a < b)
    {
        int k = (a + b) / 2;
        if (R.g_vol_lc[k] > u) b = k;
        else a = k + 1;
    }
    int was = g_vol_i;
    g_vol_i = l.vol = R.g_vol_li[a].x;
    VolInfo v = R.g_vol[g_vol_i];
    int k = R.g_vol_li[a].y;
    int3 c = int3(k % v.dim.x, (k / v.dim.x) % v.dim.y, k / (v.dim.x * v.dim.y));
    int cell = vol_cell(v, c);
    l.y = v.org.xyz + (float3((v.lo.xyz + c) * 8) + 8.0 * r - float3(0.5)) / v.org.w;
    l.deep = vl_depth();
    l.p = R.g_vol_lp[cell] * l.deep;
    g_vol_i = was;
    return l;
}

float4 vol_light_le(int vol, float3 y, float4 lam, int spec)
{
    int was = g_vol_i;
    g_vol_i = vol;
    VolInfo v = R.g_vol[vol];
    float4 e = vol_shine(corners(v, (y - v.org.xyz) * v.org.w + float3(0.5)), lam, spec);
    g_vol_i = was;
    return e;
}

// One volume's walk along a ray over its leaves, and the next place in it where something may happen (vol_run_many)
struct VolWalk
{
    int3 cell, stp;
    float3 tnext, tdel;
    float t, tb;  // where it is; t >= tb: through
    float m;      // the majorant there
};

void walk_on(inout VolWalk w, inout uint r)
{
    VolInfo v = R.g_vol[g_vol_i];
    for (int guard = 0; guard < 100000 && w.t < w.tb; guard++)
    {
        float te = min(min(w.tnext.x, w.tnext.y), min(w.tnext.z, w.tb));
        w.m = R.g_vol_maj[vol_cell0() + (w.cell.z * v.dim.y + w.cell.y) * v.dim.x + w.cell.x];
        if (w.m > 0.0)
        {
            float tt = w.t - log(1.0 - randf(r)) / w.m;
            if (tt < te)
            {
                w.t = tt;
                return;
            }
        }
        w.t = te;
        if (te >= w.tb) break;
        int ax = 0;
        if (w.tnext.y < w.tnext[ax]) ax = 1;
        if (w.tnext.z < w.tnext[ax]) ax = 2;
        w.cell[ax] = w.cell[ax] + w.stp[ax];
        if (w.cell[ax] < 0 || w.cell[ax] >= v.dim[ax]) break;
        w.tnext[ax] = w.tnext[ax] + w.tdel[ax];
    }
    w.t = 1.0e30;
}

VolWalk walk_start(float3 o, float3 d, float t0, float t1, inout uint r)
{
    VolWalk w = (VolWalk)0;
    w.t = 1.0e30;
    float2 sp = vol_span(o, d, t0, t1);
    if (!(sp.x < sp.y)) return w;
    VolInfo v = R.g_vol[g_vol_i];
    float3 og = (o - v.org.xyz) * v.org.w + float3(0.5);
    float3 dg = d * v.org.w;
    w.t = sp.x;
    w.tb = sp.y;
    w.tnext = float3(1.0e30);
    w.tdel = float3(1.0e30);
    float3 p = og + dg * (0.5 * (sp.x + min(sp.y, sp.x + 1.0e-4 / v.org.w)));
    for (int a = 0; a < 3; a++)
    {
        int c = clamp(int(floor(p[a] / 8.0)) - v.lo[a], 0, v.dim[a] - 1);
        w.cell[a] = c;
        if (abs(dg[a]) <= 1.0e-20) continue;
        w.stp[a] = dg[a] > 0.0 ? 1 : -1;
        w.tnext[a] = (float((v.lo[a] + c + (dg[a] > 0.0 ? 1 : 0)) * 8) - og[a]) / dg[a];
        w.tdel[a] = 8.0 / abs(dg[a]);
    }
    walk_on(w, r);
    return w;
}

// vol_run through several volumes at once, which may overlap. Each has its own chain of tentative collisions; taken in
// the order they come along the ray they are those of the media together
VolEvent vol_run_many(float3 o, float3 d, float t0, float t1, float4 lam, int spec, int shadow, int seed, float4 beta)
{
    VolEvent ev;
    ev.kind = 0;
    ev.t = t1;
    ev.beta = beta;
    ev.le = float4(0.0);
    int was = g_vol_i;
    uint r = rand_init(uint(seed), 0x2545F491u);
    VolWalk w[VOL_COUNT];
    for (int i = 0; i < VOL_COUNT; i++)
    {
        g_vol_i = i;
        w[i] = walk_start(o, d, t0, t1, r);
    }
    for (int count = 0; count < MAX_COLLISIONS; count++)
    {
        int at = 0;
        for (int i = 1; i < VOL_COUNT; i++)
            if (w[i].t < w[at].t) at = i;
        float tt = w[at].t;
        if (tt >= t1) break;
        g_vol_i = at;
        VolInfo v = R.g_vol[at];
        float m = w[at].m;
        Corners c8 = corners(v, (o + d * tt - v.org.xyz) * v.org.w + float3(0.5));
        float rho = read_dens(c8) * v.col_c.w;
        float4 col = spec == 1 ? spec4(v.col_c.xyz, lam) : float4(v.col.xyz, v.col.y);
        if (VOL_TINT) col = vol_tint(c8, lam, spec, col);
        float4 k4 = spec == 1 ? max(float4(1.0) - spec4(v.sac_c.xyz, lam), float4(0.0)) : float4(v.kab.xyz, v.kab.y);
        float4 ss = col * rho;
        float4 sa = max(float4(1.0) - col, float4(0.0)) * k4 * rho;
        if ((v.dim.w & 4) != 0) sa += float4(read_flame(c8) * SOOT_K * v.tint_c.w);
        float4 sn = max(float4(m) - ss - sa, float4(0.0));
        if (shadow == 1)
        {
            ev.beta *= sn / m;
            float mb = max4v(ev.beta);
            if (mb < 0.05)
            {
                if (mb <= 0.0 || randf(r) >= mb * 10.0)
                {
                    ev.kind = 2;
                    ev.beta = float4(0.0);
                    break;
                }
                ev.beta /= mb * 10.0;
            }
        }
        else
        {
            if (VOL_LIGHT) ev.le += ev.beta * vol_shine(c8, lam, spec) * (vl_share(vol_cell(v, w[at].cell), tt) / m);
            else
            {
                if (v.kab.w > 0.0) ev.le += ev.beta * vol_emit(v, c8, lam, spec) / m;
                if (VOL_GLOW) ev.le += ev.beta * vol_glow(c8, lam, spec) / m;
            }
            float pa = avg4v(sa) / m;
            float ps = avg4v(ss) / m;
            float u = randf(r);
            if (u < pa)
            {
                ev.kind = 2;
                ev.t = tt;
                ev.beta = float4(0.0);
                break;
            }
            if (u < pa + ps)
            {
                ev.kind = 1;
                ev.t = tt;
                ev.beta *= ss / (m * ps);
                return ev;  // (g_vol_i stays at the volume it scattered in)
            }
            float pn = 1.0 - pa - ps;
            if (pn > 0.0) ev.beta *= sn / (m * pn);
        }
        walk_on(w[at], r);
    }
    g_vol_i = was;
    return ev;
}

// Delta tracking (shadow = 0) or ratio tracking (shadow = 1) along o + t d over [t0, t1)
VolEvent vol_run(float3 o, float3 d, float t0, float t1, float4 col4, float4 k4, float4 lam, int spec, int shadow,
                 int seed, float4 beta)
{
    if (VOL_COUNT > 1) return vol_run_many(o, d, t0, t1, g_vol_lam, g_vol_spec, shadow, seed, beta);
    VolEvent ev;
    ev.kind = 0;
    ev.t = t1;
    ev.beta = beta;
    ev.le = float4(0.0);
    VolInfo v = R.g_vol[g_vol_i];
    if (v.lo.w == 0) return ev;
    float inv_vs = v.org.w;
    float3 og = (o - v.org.xyz) * inv_vs + float3(0.5);
    float3 dg = d * inv_vs;
    float ta = t0;
    float tb = t1;
    for (int a = 0; a < 3; a++)
    {
        float bmin = float(v.lo[a] * 8);
        float bmax = float((v.lo[a] + v.dim[a]) * 8);
        if (abs(dg[a]) < 1.0e-20)
        {
            if (og[a] < bmin || og[a] > bmax) return ev;
        }
        else
        {
            float tn = (bmin - og[a]) / dg[a];
            float tf = (bmax - og[a]) / dg[a];
            ta = max(ta, min(tn, tf));
            tb = min(tb, max(tn, tf));
        }
    }
    if (ta >= tb) return ev;
    float tm = 0.5 * (ta + min(tb, ta + 1.0e-4 / inv_vs));
    float3 p = og + dg * tm;
    int3 cell = int3(0);
    int3 stp = int3(0);
    float3 tnext = float3(1.0e30);
    float3 tdel = float3(1.0e30);
    for (int a = 0; a < 3; a++)
    {
        int c = int(floor(p[a] / 8.0)) - v.lo[a];
        c = clamp(c, 0, v.dim[a] - 1);
        cell[a] = c;
        if (dg[a] > 1.0e-20)
        {
            stp[a] = 1;
            tnext[a] = (float((v.lo[a] + c + 1) * 8) - og[a]) / dg[a];
            tdel[a] = 8.0 / dg[a];
        }
        else if (dg[a] < -1.0e-20)
        {
            stp[a] = -1;
            tnext[a] = (float((v.lo[a] + c) * 8) - og[a]) / dg[a];
            tdel[a] = -8.0 / dg[a];
        }
    }
    // rand_init(seed) = pcg(seed) would replay the caller's stream: offset it (volume.py)
    uint r = rand_init(uint(seed), 0x2545F491u);
    float t = ta;
    int count = 0;
    float dscale = v.col_c.w;
    const float4 col0 = col4;
    while (t < tb)
    {
        float te = min(min(tnext.x, tnext.y), min(tnext.z, tb));
        float m = R.g_vol_maj[vol_cell0() + (cell.z * v.dim.y + cell.y) * v.dim.x + cell.x];
        if (m > 0.0)
        {
            float tt = t;
            while (count < MAX_COLLISIONS)
            {
                count += 1;
                tt = tt - log(1.0 - randf(r)) / m;
                if (tt >= te) break;
                Corners c8 = corners(v, og + dg * tt);
                float rho = read_dens(c8) * dscale;
                if (VOL_TINT) col4 = vol_tint(c8, g_vol_lam, g_vol_spec, col0);
                float4 ss = col4 * rho;
                float4 sa = max(float4(1.0) - col4, float4(0.0)) * k4 * rho;
                if ((v.dim.w & 4) != 0) sa += float4(read_flame(c8) * SOOT_K * v.tint_c.w);
                float4 sn = max(float4(m) - ss - sa, float4(0.0));
                if (shadow == 1)
                {
                    ev.beta = ev.beta * (1.0 / m);
                    ev.beta = ev.beta * sn;
                    float mb = max4v(ev.beta);
                    if (mb <= 0.0)
                    {
                        ev.kind = 2;
                        return ev;
                    }
                    if (mb < 0.05)
                    {
                        if (randf(r) >= mb * 10.0)
                        {
                            ev.kind = 2;
                            ev.beta = float4(0.0);
                            return ev;
                        }
                        ev.beta = ev.beta / (mb * 10.0);
                    }
                }
                else
                {
                    if (VOL_LIGHT) ev.le += ev.beta * vol_shine(c8, lam, spec) * (vl_share(vol_cell(v, cell), tt) / m);
                    else
                    {
                        if (v.kab.w > 0.0) ev.le = ev.le + ev.beta * vol_emit(v, c8, lam, spec) * (1.0 / m);
                        if (VOL_GLOW) ev.le = ev.le + ev.beta * vol_glow(c8, lam, spec) * (1.0 / m);
                    }
                    float pa = avg4v(sa) / m;
                    float ps = avg4v(ss) / m;
                    float u = randf(r);
                    if (u < pa)
                    {
                        ev.kind = 2;
                        ev.t = tt;
                        ev.beta = float4(0.0);
                        return ev;
                    }
                    if (u < pa + ps)
                    {
                        ev.kind = 1;
                        ev.t = tt;
                        ev.beta = ev.beta * ss * (1.0 / (m * ps));
                        return ev;
                    }
                    float pn = 1.0 - pa - ps;
                    if (pn > 0.0) ev.beta = ev.beta * sn * (1.0 / (m * pn));
                }
            }
        }
        t = te;
        if (te >= tb) break;
        int ax = 0;
        if (tnext.y < tnext[ax]) ax = 1;
        if (tnext.z < tnext[ax]) ax = 2;
        cell[ax] = cell[ax] + stp[ax];
        if (cell[ax] < 0 || cell[ax] >= v.dim[ax]) break;
        tnext[ax] = tnext[ax] + tdel[ax];
    }
    return ev;
}

float hg_eval(float g, float cos_t)
{
    float den = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (4.0 * 3.14159265358979 * den * sqrt(den));
}

float3 hg_sample(float g, float3 d, float u1, float u2)
{
    float cos_t = 1.0 - 2.0 * u1;
    if (abs(g) > 1.0e-3)
    {
        float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        cos_t = (1.0 + g * g - s * s) / (2.0 * g);
    }
    cos_t = clamp(cos_t, -1.0, 1.0);
    float sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    float phi = 6.28318530717959 * u2;
    float3 a = abs(d.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(a, d));
    float3 b = cross(d, t);
    return normalize(t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + d * cos_t);
}

float vol_g() { return R.g_vol[g_vol_i].col.w; }

// Ratio-tracking transmittance at the path's four channels
float4 vol_shadow(float3 o, float3 d, float dist, float4 col4, float4 k4, int seed)
{
    return vol_run(o, d, 0.0, dist, col4, k4, float4(0.0), 0, 1, seed, float4(1.0)).beta;
}

// The part t0..t1 of the ray o + t d inside the volume's leaf grid box (x >= y: none). Equiangular sampling (film.slang)
float2 vol_span(float3 o, float3 d, float t0, float t1)
{
    VolInfo v = R.g_vol[g_vol_i];
    if (v.lo.w == 0) return float2(1.0, 0.0);
    float inv_vs = v.org.w;
    float3 og = (o - v.org.xyz) * inv_vs + float3(0.5);
    float3 dg = d * inv_vs;
    float ta = t0;
    float tb = t1;
    for (int a = 0; a < 3; a++)
    {
        float bmin = float(v.lo[a] * 8);
        float bmax = float((v.lo[a] + v.dim[a]) * 8);
        if (abs(dg[a]) < 1.0e-20)
        {
            if (og[a] < bmin || og[a] > bmax) return float2(1.0, 0.0);
        }
        else
        {
            float tn = (bmin - og[a]) / dg[a];
            float tf = (bmax - og[a]) / dg[a];
            ta = max(ta, min(tn, tf));
            tb = min(tb, max(tn, tf));
        }
    }
    return float2(ta, tb);
}

// Density (times the density scale) at world point x: sigma_s = colour x this, as vol_run's collisions read it
float vol_rho(float3 x)
{
    VolInfo v = R.g_vol[g_vol_i];
    if (v.lo.w == 0) return 0.0;
    return read_dens(corners(v, (x - v.org.xyz) * v.org.w + float3(0.5))) * v.col_c.w;
}

// the scattering colour at x (``col4``: the volume's own)
float4 vol_tint_at(float3 x, float4 lam, int spec, float4 col4)
{
    VolInfo v = R.g_vol[g_vol_i];
    return vol_tint(corners(v, (x - v.org.xyz) * v.org.w + float3(0.5)), lam, spec, col4);
}

// Equiangular angle theta in [ta, tb] (film.slang: x = foot + d D tan(theta), so the phase angle has cos = -sin(theta))
// picked in proportion to the HG phase too, piecewise constant over 16 bins: forward-scattering fog (g 0.75) has a
// phase peak 30x its mean that plain equiangular samples leave as sparkles. Returns (theta, pdf of theta).
float2 eq_theta(float g, float ta, float tb, float u)
{
    float w = (tb - ta) / 16.0;
    if (abs(g) < 1.0e-3) return float2(ta + u * (tb - ta), 1.0 / max(tb - ta, 1.0e-30));
    float tot = 0.0;
    for (int i = 0; i < 16; i++) tot += hg_eval(g, -sin(ta + (float(i) + 0.5) * w));
    float target = u * tot;
    float acc = 0.0;
    for (int i = 0; i < 16; i++)
    {
        float wi = hg_eval(g, -sin(ta + (float(i) + 0.5) * w));
        if (acc + wi >= target || i == 15)
        {
            float f = clamp((target - acc) / max(wi, 1.0e-30), 0.0, 0.99999994);
            return float2(ta + (float(i) + f) * w, wi / max(tot * w, 1.0e-30));
        }
        acc += wi;
    }
    return float2(ta, 0.0);
}

// Transmittance o -> o + dist d by jittered ray marching (half-voxel steps, at most 256): exp of an unbiased estimate of
// the optical depth. For the equiangular fog samples only: ratio tracking against a majorant equal to the density
// (homogeneous fog) is all-or-nothing, which turned every sample into a sparkle. Bias: Jensen's, ~var/2 of the depth
// estimate; for trilinear fog at half-voxel steps it is far below the noise.
float4 vol_tr_march(float3 o, float3 d, float dist, float4 col4, float4 k4, float u)
{
    if (VOL_COUNT > 1)
    {
        int was = g_vol_i;
        float4 tr = float4(1.0);
        for (int i = 0; i < VOL_COUNT; i++)
        {
            g_vol_i = i;
            tr *= vol_tr_one(o, d, dist, vol_col4(g_vol_lam, g_vol_spec), vol_k4(g_vol_lam, g_vol_spec), u);
        }
        g_vol_i = was;
        return tr;
    }
    return vol_tr_one(o, d, dist, col4, k4, u);
}

float4 vol_tr_one(float3 o, float3 d, float dist, float4 col4, float4 k4, float u)
{
    VolInfo v = R.g_vol[g_vol_i];
    float2 sp = vol_span(o, d, 0.0, dist);
    if (!(sp.x < sp.y)) return float4(1.0);
    float len = sp.y - sp.x;
    float h = 0.5 / v.org.w;
    int n = int(ceil(len / h));
    n = clamp(n, 1, 256);
    h = len / float(n);
    float4 kt = col4 + max(float4(1.0) - col4, float4(0.0)) * k4;  // sigma_t per unit density
    if (VOL_TINT)
    {
        float4 sum = float4(0.0);
        for (int i = 0; i < n; i++)
        {
            Corners c = corners(v, (o + d * (sp.x + (float(i) + u) * h) - v.org.xyz) * v.org.w + float3(0.5));
            float4 col = vol_tint(c, g_vol_lam, g_vol_spec, col4);
            sum += (col + max(float4(1.0) - col, float4(0.0)) * k4) * (read_dens(c) * v.col_c.w);
            if ((v.dim.w & 4) != 0) sum += float4(read_flame(c) * SOOT_K * v.tint_c.w);
        }
        return exp(-sum * h);
    }
    float depth = 0.0;
    float soot = 0.0;
    for (int i = 0; i < n; i++)
    {
        float3 x = o + d * (sp.x + (float(i) + u) * h);
        depth += vol_rho(x);
        if ((v.dim.w & 4) != 0) soot += read_flame(corners(v, (x - v.org.xyz) * v.org.w + float3(0.5)));
    }
    return exp(-kt * (depth * h) - float4(soot * h * SOOT_K * v.tint_c.w));
}
