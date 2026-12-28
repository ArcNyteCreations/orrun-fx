// SPDX-License-Identifier: GPL-3.0-or-later
// The unified field as a primitive of the Slang path tracer: Orrastra Render's field_gpu.py (FR1 hits and normals,
// FR2/FR3 tiles, FR3 sharp-edge cells) ported line for line, on hardware ray tracing. Each brick store is one
// BLAS of level-0 brick AABBs (procedural primitives); a TLAS holds the instances. Rays are traced with inline
// ray queries (the measurement: about 2x the RT pipeline on bricks).
//
// Brick lookups by coordinate use the shared brick page table of docs/BRICK_LAYOUT.md (top grid, child tables,
// sharp-edge slots) instead of Warp's binary search over Morton keys: ix_find and ix_edge_record below are the
// GLSL reference of that page, in Slang. Every store's arrays sit in shared buffers with per-store bases.

import res;
import ntc;
import ground;
static const int APRON = 9;
static const int APRON3 = 729;
static const int ROOT_STEPS = 22;
static const float TIE_SLACK = 1.000001;
static const float SMOOTH_H = 0.5;
static const float SMOOTH_H_EDGE = 0.15;
static const float EDGE_COS_LO = 0.9945;
static const float EDGE_COS_HI = 0.9781;
static const uint NONE = 0xFFFFFFFFu;
// FR6 (field_gpu.py): float tile channels and the detail recipe's relief
static const int NF = 16;                // float channel slots an instance (g_f_r / g_f_t0 rows)
static const int K_EMISSION = 7;         // field_layout.K_EMISSION: emitted radiance, linear rgb
static const int K_MASK = 8;             // field_layout.K_MASK: opacity, coat weight, height (mm)
static const int K_ANISO = 9;            // field_layout.K_ANISO: doubled-angle tangent x anisotropy (paint marks)
static const int K_WRINKLE = 10;         // field_layout.K_WRINKLE: 3 sets' bump and roughness, then their 3 colours
static const int RECIPE_STEPS = 64;      // march steps per cell of a displaced brick
static const float RECIPE_MIN_STEP = 0.02;
// FR6 relief is compiled only where a program wants it: film mode (the default). The FR1 core and the viewport
// (rt.slang) export false, and the dead relief code then never reaches the driver, which inlines every call
// site: with it the FR1 program's first pipeline build took 13x longer (lavapipe 500 s vs 38 s; 4090 334 s).
extern static const bool FIELD_RELIEF = true;
// FR6 relief per ray, set by film.slang at its one trace call site: g_relief_on = 0 traces the plain surface d = 0,
// g_relief_lod = 1 keeps ridges and creases only (no pores, no microrelief), and the march takes g_relief_steps steps
// and g_relief_bisect bisections a cell. The footprint the relief fades by is the ray's own distance (relief_fp).
static int g_relief_on = 1;
static int g_relief_steps = RECIPE_STEPS;
static int g_relief_bisect = 16;
static int g_relief_lod = 0;
static int g_relief_parts = 3;  // 1: the recipe tiles (ridges, pores, relief), 2: creases (profiling switch)
float relief_fp(float t) { return t * R.g_px_angle / R.g_mm_unit; }
// Neural texture tier (ntc.slang): 0 = off (texel tiles only), 1 = MLP in plain loops, 2 = on cooperative vectors.
// A renderer whose scene uses the tier links a module exporting 1 or 2 (renderer.py ntc_constants); every other
// program folds the decoder away.
extern static const int NTC_MODE = 0;
static const float RECIPE_FD_MM = 0.004; // the relief normal's central-difference step
static const float RIDGE_MM = 0.45;      // nominal friction-ridge period, for the footprint fade
static const float FIELD_PI = 3.14159265358979;
// C2 (recipe.py): singular-point cores, pore lattice, relief octaves, colour coupling
static const float CORE_MM = 0.1;
static const float RIDGE_MEAN = 0.4244131815783876;  // 4 / (3 pi)
static const float PORE_CUT0 = 0.3;
static const float PORE_CUT1 = 0.5;
static const float PORE_DENSITY_MAX = 600.0;
static const float PORE_LATTICE_MM = 0.408248290463863;  // 10 / sqrt(PORE_DENSITY_MAX)
static const float PORE_KEEP_SOFT = 0.05;
static const float PORE_DEEP_MM = 0.125;
static const float PORE_FLAT_MM = 0.06;
static const float PORE_SHALLOW = 0.8;
static const float PORE_STRETCH = 0.4;
static const float RELIEF_BASE_MM = 0.2;
static const float COUPLE_MM = 0.1;
static const float COUPLE_MELANIN = 0.35;
static const float COUPLE_BLOOD = 0.25;





// page table (docs/BRICK_LAYOUT.md); edge slots and records are global (store bases added)
// sharp-edge records (FR3): header (count | concave << 2 | saddle << 3), 3 planes (unit normal, offset in cells)
// FR2 tiles

// --- page table (docs/BRICK_LAYOUT.md) ------------------------------------------------------------------------
int child_base(int s, int m)
{
    return R.g_store_child[s * 8 + m - 1];
}

// (store-local row or -1, level the walk ended at). Written without returns inside the loop: Slang 2026.x's
// optimiser miscompiled the early-return form once inlined into the tile filters (garbage rows on lavapipe).
int2 ix_find(int s, int level, int3 c)
{
    StoreInfo st = R.g_store[s];
    int t = st.levels - 1;
    int3 r = (c >> (t - level)) - st.top0.xyz;
    int row = -1;
    int at = st.levels;
    if (all(r >= 0) && all(r < st.dims.xyz))
    {
        uint top = R.g_ix_top[st.top_base + (r.z * st.dims.y + r.y) * st.dims.x + r.x];
        if (top != NONE)
        {
            row = int(top);
            at = t;
        }
    }
    int m = t;
    while (row >= 0 && m > level)
    {
        int sh = m - 1 - level;
        int k = ((c.x >> sh) & 1) | (((c.y >> sh) & 1) << 1) | (((c.z >> sh) & 1) << 2);
        uint nxt = R.g_ix_child[(child_base(s, m) + row) * 8 + k];
        if (nxt == NONE)
            row = -1;
        else
        {
            row = int(nxt);
            at = m - 1;
        }
        m -= 1;
    }
    return int2(row, at);
}

// global level-0 row of the brick ``o`` bricks from global row b (same store), -1 if absent
int find_near(int b, int3 o)
{
    int4 bc = R.g_bcoord[b];
    int s = bc.w & 0xFFFF;
    int lvl = bc.w >> 16;  // FR5: coarse rows carry their level (their neighbours are on the same level)
    int2 f = ix_find(s, lvl, bc.xyz + o);
    if (f.x < 0) return -1;
    return (lvl == 0 ? R.g_store[s].base : R.g_lv_base[s * 9 + lvl]) + f.x;
}

int ix_edge_record(int b, int j)
{
    uint s = R.g_ix_slot[b];
    if (s == NONE) return -1;
    uint w = R.g_ix_bits[s * 16 + uint(j >> 5)];
    if (((w >> uint(j & 31)) & 1u) == 0u) return -1;
    int below = countbits(w & ((1u << uint(j & 31)) - 1u));
    for (int q = 0; q < (j >> 5); ++q) below += countbits(R.g_ix_bits[s * 16 + uint(q)]);
    return int(R.g_ix_first[s]) + below;
}

bool has_edges(int b) { return R.g_ix_slot[b] != NONE; }

// --- trilinear bricks -----------------------------------------------------------------------------------------
float corner(int base, int x, int y, int z)
{
    return float(R.g_apron[base + x + APRON * y + APRON * APRON * z]);
}

float tri(float c000, float c100, float c010, float c110, float c001, float c101, float c011, float c111, float3 w)
{
    float x = w.x, y = w.y, z = w.z;
    float c00 = c000 * (1.0 - x) + c100 * x;
    float c10 = c010 * (1.0 - x) + c110 * x;
    float c01 = c001 * (1.0 - x) + c101 * x;
    float c11 = c011 * (1.0 - x) + c111 * x;
    return (c00 * (1.0 - y) + c10 * y) * (1.0 - z) + (c01 * (1.0 - y) + c11 * y) * z;
}

float sample_brick(int b, float3 p)
{
    int base = b * APRON3;
    float3 q = clamp(p, 0.0, 8.0);
    int ix = min(int(floor(q.x)), 7);
    int iy = min(int(floor(q.y)), 7);
    int iz = min(int(floor(q.z)), 7);
    float3 w = q - float3(ix, iy, iz);
    return tri(corner(base, ix, iy, iz), corner(base, ix + 1, iy, iz), corner(base, ix, iy + 1, iz),
               corner(base, ix + 1, iy + 1, iz), corner(base, ix, iy, iz + 1), corner(base, ix + 1, iy, iz + 1),
               corner(base, ix, iy + 1, iz + 1), corner(base, ix + 1, iy + 1, iz + 1), w);
}

float3 cell_gradient(int b, int cx, int cy, int cz, float3 w)
{
    int base = b * APRON3;
    float c000 = corner(base, cx, cy, cz);
    float c100 = corner(base, cx + 1, cy, cz);
    float c010 = corner(base, cx, cy + 1, cz);
    float c110 = corner(base, cx + 1, cy + 1, cz);
    float c001 = corner(base, cx, cy, cz + 1);
    float c101 = corner(base, cx + 1, cy, cz + 1);
    float c011 = corner(base, cx, cy + 1, cz + 1);
    float c111 = corner(base, cx + 1, cy + 1, cz + 1);
    float x = w.x, y = w.y, z = w.z;
    float gx = (c100 - c000) * (1.0 - y) * (1.0 - z) + (c110 - c010) * y * (1.0 - z) + (c101 - c001) * (1.0 - y) * z
               + (c111 - c011) * y * z;
    float gy = (c010 - c000) * (1.0 - x) * (1.0 - z) + (c110 - c100) * x * (1.0 - z) + (c011 - c001) * (1.0 - x) * z
               + (c111 - c101) * x * z;
    float gz = (c001 - c000) * (1.0 - x) * (1.0 - y) + (c101 - c100) * x * (1.0 - y) + (c011 - c010) * (1.0 - x) * y
               + (c111 - c110) * x * y;
    return float3(gx, gy, gz);
}

float cubic(float g0, float g1, float g2, float g3, float s)
{
    float k0 = g0;
    float k1 = -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3;
    float k2 = 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3;
    float k3 = -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3;
    return k0 + s * (k1 + s * (k2 + s * k3));
}

float bisect(float g0, float g1, float g2, float g3, float lo, float hi)
{
    float flo = cubic(g0, g1, g2, g3, lo);
    bool neg = flo < 0.0;
    float a = lo;
    float b = hi;
    for (int i = 0; i < ROOT_STEPS; i++)
    {
        float m = 0.5 * (a + b);
        if ((cubic(g0, g1, g2, g3, m) < 0.0) == neg) a = m;
        else b = m;
    }
    float fa = cubic(g0, g1, g2, g3, a);
    float fb = cubic(g0, g1, g2, g3, b);
    if (fa != fb) return clamp(a - fa * (b - a) / (fb - fa), a, b);
    return 0.5 * (a + b);
}

float first_root(float c000, float c100, float c010, float c110, float c001, float c101, float c011, float c111,
                 float3 pa, float3 pb)
{
    float3 e = pb - pa;
    float g0 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pa);
    float g1 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pa + e * (1.0 / 3.0));
    float g2 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pa + e * (2.0 / 3.0));
    float g3 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pb);
    float k1 = -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3;
    float k2 = 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3;
    float k3 = -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3;
    float r0 = 2.0;
    float r1 = 2.0;
    float qa = 3.0 * k3;
    float qb = 2.0 * k2;
    if (abs(qa) > 1.0e-12 * (abs(qb) + abs(k1)))
    {
        float disc = qb * qb - 4.0 * qa * k1;
        if (disc >= 0.0)
        {
            float sq = sqrt(disc);
            float x0 = (-qb - sq) / (2.0 * qa);
            float x1 = (-qb + sq) / (2.0 * qa);
            r0 = min(x0, x1);
            r1 = max(x0, x1);
        }
    }
    else if (abs(qb) > 0.0)
        r0 = -k1 / qb;
    float lo = 0.0;
    float glo = g0;
    for (int j = 0; j < 3; j++)
    {
        float hi = 1.0;
        if (j == 0) hi = r0;
        else if (j == 1) hi = r1;
        if (j < 2 && (hi <= lo || hi >= 1.0)) continue;
        float ghi = cubic(g0, g1, g2, g3, hi);
        if ((glo < 0.0) != (ghi < 0.0)) return bisect(g0, g1, g2, g3, lo, hi);
        lo = hi;
        glo = ghi;
    }
    return -1.0;
}

// --- FR3 sharp-edge cells -------------------------------------------------------------------------------------
int edge_find(int b, int cx, int cy, int cz)
{
    return ix_edge_record(b, cx + 8 * cy + 64 * cz);
}

float plane_at(int e, int k, float3 rel)
{
    float4 pl = R.g_e_pl[3 * e + k];
    return dot(pl.xyz, rel) - pl.w;
}

float3 pn(int e, int k) { return R.g_e_pl[3 * e + k].xyz; }

float2 edge_planes_value(int e, float3 rel)
{
    int h = R.g_e_head[e];
    int cnt = max(h & 3, 1);
    int concave = (h >> 2) & 1;
    float best = plane_at(e, 0, rel);
    int kb = 0;
    if ((h & 8) != 0)  // a saddle corner: plane 0 against the other two, which combine the other way
    {
        float v = plane_at(e, 1, rel);
        float v2 = plane_at(e, 2, rel);
        int k = 1;
        if ((concave == 1 && v2 > v) || (concave == 0 && v2 < v)) { v = v2; k = 2; }
        if ((concave == 1 && v < best) || (concave == 0 && v > best)) { best = v; kb = k; }
        return float2(best, float(kb));
    }
    for (int k = 1; k < 3; k++)
    {
        if (k < cnt)
        {
            float v = plane_at(e, k, rel);
            if ((concave == 1 && v < best) || (concave == 0 && v > best)) { best = v; kb = k; }
        }
    }
    return float2(best, float(kb));
}

float solid_distance(int e, int cnt, float3 rel, float sg)
{
    float3 ev = float3(0.0);
    for (int k = 0; k < 3; k++)
        if (k < cnt) ev[k] = sg * plane_at(e, k, rel);
    float best = 1.0e30;
    for (int k = 0; k < 3; k++)
    {
        if (k < cnt && ev[k] > 0.0)
        {
            int ok = 1;
            for (int j = 0; j < 3; j++)
                if (j != k && j < cnt && ev[j] - ev[k] * dot(pn(e, j), pn(e, k)) > 1.0e-6) ok = 0;
            if (ok == 1) best = min(best, ev[k]);
        }
    }
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            if (i < j && j < cnt)
            {
                float c = dot(pn(e, i), pn(e, j));
                float den = 1.0 - c * c;
                if (den > 1.0e-6)
                {
                    float a = (ev[i] - c * ev[j]) / den;
                    float b = (ev[j] - c * ev[i]) / den;
                    if (a > 0.0 && b > 0.0)
                    {
                        int ok = 1;
                        for (int k = 0; k < 3; k++)
                            if (k != i && k != j && k < cnt
                                && ev[k] - a * dot(pn(e, i), pn(e, k)) - b * dot(pn(e, j), pn(e, k)) > 1.0e-6)
                                ok = 0;
                        if (ok == 1) best = min(best, sqrt(max(a * ev[i] + b * ev[j], 0.0)));
                    }
                }
            }
        }
    }
    if (best >= 1.0e30 && cnt == 3)
    {
        // rows = the plane normals; solve N x = ev (Cramer)
        float3 r0 = pn(e, 0), r1 = pn(e, 1), r2 = pn(e, 2);
        float det = dot(r0, cross(r1, r2));
        if (abs(det) > 1.0e-9)
        {
            float3 x = (ev.x * cross(r1, r2) + ev.y * cross(r2, r0) + ev.z * cross(r0, r1)) / det;
            best = length(x);
        }
    }
    if (best >= 1.0e30)
    {
        best = ev[0];
        for (int k = 0; k < 3; k++)
            if (k < cnt) best = max(best, ev[k]);
    }
    return best;
}

// outside the wedge where both plane values are negative (c: the normals' cosine): the distance to it
float wedge_distance(float ei, float ej, float c)
{
    float s2 = 1.0 - c * c;
    float a = ei - c * ej, b = ej - c * ei;
    if (s2 > 1.0e-4 && a > 0.0 && b > 0.0) return sqrt(max((a * ei + b * ej) / s2, 0.0));
    return max(ei, ej);
}

// a saddle corner's distance, exact on both sides (bricks._saddle_distance); sg -1 for a min record
float saddle_distance(int e, float3 rel, float sg)
{
    float3 v = sg * float3(plane_at(e, 0, rel), plane_at(e, 1, rel), plane_at(e, 2, rel));
    float3 n0 = pn(e, 0), n1 = pn(e, 1), n2 = pn(e, 2);
    if (max(v.x, min(v.y, v.z)) > 0.0)
        return sg * min(wedge_distance(v.x, v.y, dot(n0, n1)), wedge_distance(v.x, v.z, dot(n0, n2)));
    return sg * max(v.x, -wedge_distance(-v.y, -v.z, dot(n1, n2)));
}

float2 edge_value(int e, float3 rel)
{
    int h = R.g_e_head[e];
    int cnt = max(h & 3, 1);
    int concave = (h >> 2) & 1;
    float2 pv = edge_planes_value(e, rel);
    if ((h & 8) != 0) return float2(saddle_distance(e, rel, concave == 1 ? -1.0 : 1.0), pv.y);
    if ((pv.x > 0.0) == (concave == 1)) return pv;
    float sg = concave == 1 ? -1.0 : 1.0;
    return float2(sg * solid_distance(e, cnt, rel, sg), pv.y);
}

float2 edge_root(int e, float3 pa, float3 pb)
{
    int h = R.g_e_head[e];
    int cnt = max(h & 3, 1);
    float3 ab = pb - pa;
    float c0 = 2.0, c1 = 2.0, c2 = 2.0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            if (i < j && j < cnt)
            {
                float ai = plane_at(e, i, pa);
                float aj = plane_at(e, j, pa);
                float bi = dot(pn(e, i), ab);
                float bj = dot(pn(e, j), ab);
                if (bi != bj)
                {
                    float x = (aj - ai) / (bi - bj);
                    if (x > 0.0 && x < 1.0)
                    {
                        if (x < c0) { c2 = c1; c1 = c0; c0 = x; }
                        else if (x < c1) { c2 = c1; c1 = x; }
                        else c2 = min(c2, x);
                    }
                }
            }
        }
    }
    float lo = 0.0;
    float flo = edge_planes_value(e, pa).x;
    for (int j = 0; j < 4; j++)
    {
        float hi = 1.0;
        if (j == 0) hi = c0;
        else if (j == 1) hi = c1;
        else if (j == 2) hi = c2;
        if (hi <= 1.0 && hi > lo)
        {
            float fhi = edge_planes_value(e, pa + ab * hi).x;
            if ((flo < 0.0) != (fhi < 0.0))
            {
                float x = lo;
                if (flo != fhi) x = lo + (hi - lo) * flo / (flo - fhi);
                float k = edge_planes_value(e, pa + ab * (0.5 * (lo + hi))).y;
                return float2(x, k);
            }
            lo = hi;
            flo = fhi;
        }
    }
    return float2(-1.0, 0.0);
}

float2 sample_brick_ef(int b, float3 p)
{
    if (has_edges(b))
    {
        float3 q = clamp(p, 0.0, 8.0);
        int ix = min(int(floor(q.x)), 7);
        int iy = min(int(floor(q.y)), 7);
        int iz = min(int(floor(q.z)), 7);
        int e = edge_find(b, ix, iy, iz);
        if (e >= 0) return float2(edge_value(e, q - float3(float(ix) + 0.5, float(iy) + 0.5, float(iz) + 0.5)).x, 1.0);
    }
    return float2(sample_brick(b, p), 0.0);
}

// Distance at brick-cell coords p of brick b that may lie in any of its 26 neighbours (face neighbours by row,
// the rest through the page table), edge cells by their planes; with no brick there, b's field extended linearly.
float2 sample_any(int b, float3 p)
{
    int ox = int(floor(p.x * 0.125));
    int oy = int(floor(p.y * 0.125));
    int oz = int(floor(p.z * 0.125));
    if (ox == 0 && oy == 0 && oz == 0) return sample_brick_ef(b, p);
    int n = abs(ox) + abs(oy) + abs(oz);
    int j = -1;
    if (n == 1)
    {
        int k = 0;
        int sgn = ox;
        if (oy != 0) { k = 1; sgn = oy; }
        else if (oz != 0) { k = 2; sgn = oz; }
        j = sgn > 0 ? R.g_nb[b * 6 + 2 * k] : R.g_nb[b * 6 + 2 * k + 1];
    }
    else
        j = find_near(b, int3(ox, oy, oz));
    if (j >= 0) return sample_brick_ef(j, p - float3(8.0 * float(ox), 8.0 * float(oy), 8.0 * float(oz)));
    float3 q = clamp(p, 0.0, 8.0);
    int ix = min(int(floor(q.x)), 7);
    int iy = min(int(floor(q.y)), 7);
    int iz = min(int(floor(q.z)), 7);
    float3 g = cell_gradient(b, ix, iy, iz, q - float3(ix, iy, iz));
    return float2(sample_brick_ef(b, q).x + dot(g, p - q), 0.0);
}

float3 smooth_gradient(int b, float3 p)
{
    float3 g = float3(0.0);
    float edge = 0.0;
    for (int k = 0; k < 8; k++)
    {
        float3 s = float3(float(2 * (k & 1) - 1), float(2 * ((k >> 1) & 1) - 1), float(2 * ((k >> 2) & 1) - 1));
        float2 v = sample_any(b, p + s * SMOOTH_H);
        g += s * v.x;
        edge += v.y;
    }
    if (edge == 0.0) return g * (1.0 / (8.0 * SMOOTH_H));
    g = float3(0.0);
    for (int k = 0; k < 8; k++)
    {
        float3 s = float3(float(2 * (k & 1) - 1), float(2 * ((k >> 1) & 1) - 1), float(2 * ((k >> 2) & 1) - 1));
        g += s * sample_any(b, p + s * SMOOTH_H_EDGE).x;
    }
    return g * (1.0 / (8.0 * SMOOTH_H_EDGE));
}

struct BrickHit
{
    int disp;    // FR6: 1 = the hit is on the relief-displaced surface
    float t;
    float3 p;    // brick-cell coords of the hit
    int3 cell;
    int e;       // sharp-edge record of the hit cell (-1: trilinear)
    int k;       // plane active at the hit
};

// A wall lying on the face between two cells: each may place it a hair inside the other, and then the ray crosses it in
// neither and runs on through the solid (a black spot at a cut's corner). So a sharp-edge cell also takes a surface up
// to this many cells before or past its own stretch of the ray, where the ray goes in through it.
static const float FACE_GAP = 0.05;

// FR6: in a brick with relief (g_b_dh) the surface is d - h = 0 (h <= 0 down to -H): cells within H inside the
// surface are marched too (steps |g| / (1 + L) along the ray, at least RECIPE_MIN_STEP cells, bisection at the first
// sign change).
BrickHit walk_brick(int inst, int b, float3 o, float3 d, float tmin, float tn, float tf)
{
    BrickHit r;
    r.disp = 0;
    r.t = -1.0;
    r.p = float3(0.0);
    r.cell = int3(0);
    r.e = -1;
    r.k = 0;
    bool has_e = has_edges(b);
    int base = b * APRON3;
    float eps = 1.0e-4 / max(max(abs(d.x), abs(d.y)), max(abs(d.z), 1.0e-20));
    float3 p = o + d * (tn + eps);
    int cx = clamp(int(floor(p.x)), 0, 7);
    int cy = clamp(int(floor(p.y)), 0, 7);
    int cz = clamp(int(floor(p.z)), 0, 7);
    int sx = d.x < 0.0 ? -1 : 1;
    int sy = d.y < 0.0 ? -1 : 1;
    int sz = d.z < 0.0 ? -1 : 1;
    float t = tn;
    float gap = FACE_GAP * 1.0e4 * eps;
    for (int steps = 0; steps < 25; steps++)
    {
        float tx = 1.0e30, ty = 1.0e30, tz = 1.0e30;
        if (d.x != 0.0) tx = (float(cx + max(sx, 0)) - o.x) / d.x;
        if (d.y != 0.0) ty = (float(cy + max(sy, 0)) - o.y) / d.y;
        if (d.z != 0.0) tz = (float(cz + max(sz, 0)) - o.z) / d.z;
        float t_exit = min(min(tx, ty), min(tz, tf));
        float c000 = corner(base, cx, cy, cz);
        float c100 = corner(base, cx + 1, cy, cz);
        float c010 = corner(base, cx, cy + 1, cz);
        float c110 = corner(base, cx + 1, cy + 1, cz);
        float c001 = corner(base, cx, cy, cz + 1);
        float c101 = corner(base, cx + 1, cy, cz + 1);
        float c011 = corner(base, cx, cy + 1, cz + 1);
        float c111 = corner(base, cx + 1, cy + 1, cz + 1);
        float mn = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111)));
        float mx = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111)));
        int e = -1;
        if (has_e) e = edge_find(b, cx, cy, cz);
        if (e >= 0)
        {
            if (t_exit > t)
            {
                float3 ctr = float3(float(cx) + 0.5, float(cy) + 0.5, float(cz) + 0.5);
                float ta = t - gap > tmin ? t - gap : t;  // never back over the ray's own start
                float tb = t_exit + gap;
                float2 er = float2(-1.0, 0.0);
                float th = 0.0;
                for (int go = 0; go < 2; go++)
                {
                    er = edge_root(e, o + d * ta - ctr, o + d * tb - ctr);
                    th = ta + er.x * (tb - ta);
                    if (er.x < 0.0 || (th >= t && th <= t_exit) || dot(pn(e, int(er.y)), d) < 0.0) break;
                    er.x = -1.0;  // leaving the surface it started on: only the cell's own stretch counts
                    ta = t;
                    tb = t_exit;
                }
                if (er.x >= 0.0)
                {
                    float3 cf = float3(cx, cy, cz);
                    r.t = th;
                    r.p = cf + clamp(o + d * r.t - cf, 0.0, 1.0);
                    r.cell = int3(cx, cy, cz);
                    r.e = e;
                    r.k = int(er.y);
                    return r;
                }
            }
        }
        else if (FIELD_RELIEF && g_relief_on != 0 && R.g_b_dh[b].x > 0.0 && mn < 0.0 && mx >= -R.g_b_dh[b].x
                 && t_exit > t)
        {
            BrickHit rd = relief_cell(inst, b, int3(cx, cy, cz), o, d, t, t_exit, c000, c100, c010, c110, c001, c101,
                                      c011, c111);
            if (rd.disp == 1) return rd;
        }
        else if (mn < 0.0 && mx >= 0.0 && t_exit > t)
        {
            float3 cf = float3(cx, cy, cz);
            float s = first_root(c000, c100, c010, c110, c001, c101, c011, c111, o + d * t - cf, o + d * t_exit - cf);
            if (s >= 0.0)
            {
                r.t = t + s * (t_exit - t);
                r.p = cf + clamp(o + d * r.t - cf, 0.0, 1.0);
                r.cell = int3(cx, cy, cz);
                return r;
            }
        }
        if (t_exit >= tf) return r;
        if (tx <= ty && tx <= tz) { cx += sx; if (cx < 0 || cx > 7) return r; }
        else if (ty <= tz) { cy += sy; if (cy < 0 || cy > 7) return r; }
        else { cz += sz; if (cz < 0 || cz > 7) return r; }
        t = t_exit;
    }
    return r;
}

// The test of one candidate (instance's store s, brick prim of that store) for the object-space ray.
BrickHit brick_candidate(int inst, uint prim, float3 ol, float3 dl, float tmin, float tmax, out int b, int level = 0)
{
    int s = R.g_inst[inst].store;
    StoreInfo st = R.g_store[s];
    b = (level == 0 ? st.base : R.g_lv_base[s * 9 + level]) + int(prim);
    float inv_c = 1.0 / (st.cell * float(1 << level));
    float3 oc = (ol - R.g_blo[b].xyz) * inv_c;
    float3 dc = dl * inv_c;
    float tn = tmin;
    float tf = tmax;
    for (int k = 0; k < 3; k++)
    {
        if (dc[k] != 0.0)
        {
            float t0 = (0.0 - oc[k]) / dc[k];
            float t1 = (8.0 - oc[k]) / dc[k];
            tn = max(tn, min(t0, t1));
            tf = min(tf, max(t0, t1));
        }
        else if (oc[k] < 0.0 || oc[k] > 8.0)
            tf = -1.0;
    }
    BrickHit h;
    h.disp = 0;
    h.t = -1.0;
    h.p = float3(0.0);
    h.cell = int3(0);
    h.e = -1;
    h.k = 0;
    if (tn < tf) h = walk_brick(inst, b, oc, dc, tmin, tn, tf);
    return h;
}

float3 to_world(InstInfo ii, float3 g, float3 d)
{
    // the inverse transpose of local-to-world = the transpose of world-to-local
    float3 gw = ii.w2o0.xyz * g.x + ii.w2o1.xyz * g.y + ii.w2o2.xyz * g.z;
    float ln = length(gw);
    return ln > 0.0 ? gw / ln : -normalize(d);
}

struct FieldHit
{
    int lvl;       // FR5: the level the ray hit (b and p are level 0's where it is)
    float t;
    int inst;     // -1 = no hit
    float3 normal; // shading (smooth) world normal, outward
    float3 ng;     // world normal of the surface actually hit
    int b;
    float3 p;
    float3 nl;     // local unit normal
    float3x3 nm;   // FR9: local (store) normal -> world (unnormalised), carries a shell's map
    int tet;       // FR9: the posed shell tet the hit came through (-1: none)
    int tri;       // a scene mesh triangle hit (global row; inst = -1 then), -1 = none
    int cp;        // the mesh copy it belongs to, a row of g_cp_i (-1: none)
};

// Lamps in the real-time core: point/spot/area lamp triangles sit in the TLAS as NON-opaque triangles (mask
// MASK_PLAIN), so no query commits them (they neither block rays nor cast shadows, as Cycles' lights). A path ray
// with s_see_lamps = 1 notes the nearest one it crosses (s_lamp_t, s_lamp_prim: primitive index in the lamp BLAS).
static int s_see_lamps = 0;
static float s_lamp_t = 1.0e30;
static int s_lamp_prim = -1;

// --- FR5: levels of detail for viewport camera rays --------------------------------------------------------------
// The current ray's footprint (per thread): x + y t world units at distance t, z a dither in [0, 1), w the
// "own" level of a coarse hit (64 instance + level; -1 none) so rays leaving it never meet a finer copy of the
// surface they left. NO_LOD (y = x = 0, w = -1): level 0 everywhere (film frames, cache updates).
static const float4 NO_LOD = float4(0.0, 0.0, 0.0, -1.0);
static float4 s_lod = float4(0.0, 0.0, 0.0, -1.0);

bool lod_active() { return R.g_lod == 1 && (s_lod.x > 0.0 || s_lod.y > 0.0 || s_lod.w >= 0.0); }

// the level instance i is traced at for the current ray (orrunrender.field_gpu.lod_level)
int lod_level(int i, float3 ol, float3 dl, float3 d, float tmin)
{
    float4 lo = R.g_inst_box[2 * i];
    float4 hi = R.g_inst_box[2 * i + 1];
    int nlv = int(hi.w);
    if (nlv <= 1) return 0;
    if (s_lod.w >= 0.0)
    {
        int own = int(s_lod.w);
        if (own / 64 == i) return min(own % 64, nlv - 1);
    }
    if (s_lod.x <= 0.0 && s_lod.y <= 0.0) return 0;
    float tn = tmin;
    for (int k = 0; k < 3; k++)
    {
        if (dl[k] != 0.0)
        {
            float t0 = (lo[k] - ol[k]) / dl[k];
            float t1 = (hi[k] - ol[k]) / dl[k];
            tn = max(tn, min(t0, t1));
        }
    }
    float w = s_lod.x + s_lod.y * max(tn, 0.0) * length(d);
    float wc = R.g_store[R.g_inst[i].store].cell * lo.w * R.g_lod_px;
    if (w <= wc) return 0;
    return clamp(int(floor(log2(w / wc) + s_lod.z)), 0, nlv - 1);
}

// The level-0 global row holding local point pl of a store (b: any of its rows, for the origin), else the nearest
// of its 26 neighbours; -1 if none.
int level0_row(int b, float3 pl)
{
    int4 bc = R.g_bcoord[b];
    int s = bc.w & 0xFFFF;
    int lvl = bc.w >> 16;
    float c0 = R.g_store[s].cell;
    float3 org = R.g_blo[b].xyz - float3(bc.xyz) * (8.0 * c0 * float(1 << lvl));
    float3 g = (pl - org) / (8.0 * c0);
    int3 c = int3(floor(g));
    int base = R.g_store[s].base;
    int2 f = ix_find(s, 0, c);
    if (f.x >= 0) return base + f.x;
    float3 fr = g - float3(c);
    float best = 1.0e30;
    int j = -1;
    for (int m = 0; m < 27; m++)
    {
        int3 o = int3(m % 3 - 1, (m / 3) % 3 - 1, m / 9 - 1);
        if (o.x == 0 && o.y == 0 && o.z == 0) continue;
        float gap = 0.0;
        for (int k = 0; k < 3; k++)
        {
            if (o[k] > 0) gap += (1.0 - fr[k]) * (1.0 - fr[k]);
            else if (o[k] < 0) gap += fr[k] * fr[k];
        }
        if (gap < best)
        {
            int2 fn = ix_find(s, 0, c + o);
            if (fn.x >= 0) { best = gap; j = base + fn.x; }
        }
    }
    return j;
}

static const uint MASK_PLAIN = 0x01;  // instances placed by their matrix
static const uint MASK_SHELL = 0x02;  // FR9: instances carried by a shell (rest world): reached through its tets

// Local normals -> world for an instance: the transpose of its world -> local linear part.
float3x3 inst_normal_matrix(InstInfo ii) { return transpose(float3x3(ii.w2o0.xyz, ii.w2o1.xyz, ii.w2o2.xyz)); }

FieldHit field_miss(float tmax)
{
    FieldHit fh;
    fh.lvl = 0;
    fh.t = tmax;
    fh.inst = -1;
    fh.b = -1;
    fh.normal = float3(0.0, 0.0, 1.0);
    fh.ng = float3(0.0, 0.0, 1.0);
    fh.p = float3(0.0);
    fh.nl = float3(0.0, 0.0, 1.0);
    fh.nm = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    fh.tet = -1;
    fh.tri = -1;
    fh.cp = -1;
    return fh;
}

BrickHit brick_none()
{
    BrickHit h;
    h.disp = 0;
    h.t = -1.0;
    h.e = -1;
    h.k = 0;
    h.p = float3(0.0);
    h.cell = int3(0);
    return h;
}

static const float EPS_MAX = 1.0e-4;

// FR8: within half its offset of the origin, a fine store's own surface is the one the ray left
float inst_tmin(int inst, float tmin)
{
    float e = R.g_inst[inst].eps;
    return e < EPS_MAX ? min(tmin, 0.5 * e) : tmin;
}

// The normals of a brick hit (fh.t, fh.inst set): sharp-edge plane, cell gradient blended into the smooth one, or
// (FR6) the relief-displaced surface's (shading = geometry there).
FieldHit field_finish(FieldHit fh, BrickHit best, int best_b, float3 d)
{
    InstInfo ii = inst_at(fh.inst);
    float3 geo;
    float3 g;
    if (best.e >= 0)
    {
        geo = R.g_e_pl[3 * best.e + best.k].xyz;
        g = geo;
    }
    else
    {
        geo = cell_gradient(best_b, best.cell.x, best.cell.y, best.cell.z, best.p - float3(best.cell));
        g = geo;
        if (R.g_smooth == 1)
        {
            float3 gs = smooth_gradient(best_b, best.p);
            float lc = length(g);
            float ls = length(gs);
            if (lc > 0.0 && ls > 0.0)
            {
                float c = dot(g, gs) / (lc * ls);
                float w = clamp((c - EDGE_COS_HI) / (EDGE_COS_LO - EDGE_COS_HI), 0.0, 1.0);
                w = w * w * (3.0 - 2.0 * w);
                g = g / lc * (1.0 - w) + gs / ls * w;
            }
        }
        if (best.disp == 1 && length(g) > 0.0)
        {
            g = recipe_normal(fh.inst, best_b, best.p, normalize(g), relief_fp(fh.t));
            geo = g;
        }
    }
    fh.normal = to_world(ii, g, d);
    fh.ng = to_world(ii, geo, d);
    fh.nm = inst_normal_matrix(ii);
    fh.b = best_b;
    fh.p = best.p;
    float lg = length(g);
    fh.nl = lg > 0.0 ? g / lg : float3(0.0, 0.0, 1.0);
    return fh;
}

// Nearest field crossing in (tmin, tmax) along o + t d (the FR1 core: field instances, FR9 shells).
// back: how far before o posed bodies are looked for, as scene.slang's g_sheet_back: a ray that passed a clear film
// (a cornea) goes on a little behind it, and an eye the film all but touches lay in that gap
FieldHit field_trace(float3 o, float3 d, float tmin, float tmax, float back = 0.0)
{
    FieldHit fh = field_plain(o, d, tmin, tmax, MASK_PLAIN, -1);
    if (R.g_n_shells > 0)  // FR9: posed bodies
    {
        fh.t += back;
        fh = shell_trace(fh, o - d * back, d, tmin);
        fh.t -= back;
    }
    return fh;
}

// Nearest crossing of the instances under mask (MASK_SHELL: only shell `shell`'s), as field_trace without shells.
FieldHit field_plain(float3 o, float3 d, float tmin, float tmax, uint mask, int shell)
{
    FieldHit fh = field_miss(tmax);
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;  // per-instance tmin below (FR8: fine stores start closer)
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    bool lod = shell < 0 && lod_active();  // FR5: coarse copies are plain instances' (masks 1 << (1 + l))
    bool lamps = s_see_lamps == 1 && shell < 0;
    if (lamps)
    {
        s_lamp_t = 1.0e30;
        s_lamp_prim = -1;
    }
    q.TraceRayInline(R.g_tlas, lamps ? RAY_FLAG_NONE : RAY_FLAG_CULL_NON_OPAQUE, lod ? (mask | 0xFCu) : mask, ray);
    int best_lvl = 0;
    BrickHit best = brick_none();
    int best_b = -1;
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            float tc = q.CandidateTriangleRayT();
            if (tc < s_lamp_t)
            {
                s_lamp_t = tc;
                s_lamp_prim = int(q.CandidatePrimitiveIndex());
            }
        }
        else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint id = q.CandidateInstanceID();
            int inst = int(id & 0xFFFFFu);  // instance id = field instance | (LOD level << 20)
            int lv = int(id >> 20u);
            if (shell >= 0 && R.g_inst_shell[inst] != shell) continue;  // another shell's rest world
            if (lod && lv != lod_level(inst, q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), d, tmin)) continue;
            int b;
            float ti = shell >= 0 ? tmin : inst_tmin(inst, tmin);
            float cur = fh.t;  // a mesh triangle committed nearer clips the brick walk
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) cur = min(cur, q.CommittedRayT());
            float3 co = q.CandidateObjectRayOrigin();
            float3 cd = q.CandidateObjectRayDirection();
            inst_ray(inst, co, cd);  // a moving instance: the ray at the path's moment (motion blur)
            BrickHit h = brick_candidate(inst, q.CandidatePrimitiveIndex(), co, cd, ti, cur, b, lv);
            if (h.t >= 0.0 && h.t < cur)
            {
                fh.t = h.t;
                fh.inst = inst;
                best_lvl = lv;
                best_b = b;
                best = h;
                q.CommitProceduralPrimitiveHit(h.t);
            }
        }
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)  // a scene mesh (opaque triangles under MASK_PLAIN)
    {
        fh = field_miss(q.CommittedRayT());
        int row = int(q.CommittedInstanceIndex()) - R.g_cp_first;
        int4 ci = R.g_cp_i[row];
        fh.tri = int(q.CommittedPrimitiveIndex()) + ci.x;
        fh.cp = ci.y >= 0 ? row : -1;
        return fh;
    }
    if (best_b < 0) return fh;
    fh = field_finish(fh, best, best_b, d);
    fh.lvl = best_lvl;
    if (best_lvl > 0)
    {
        // FR5: shading, tiles and the light cache read level 0 where it is
        int st = R.g_inst[fh.inst].store;
        float cl = R.g_store[st].cell * float(1 << best_lvl);
        float3 ploc = R.g_blo[best_b].xyz + best.p * cl;
        int b0 = level0_row(best_b, ploc);
        fh.b = b0;  // -1: no level-0 brick near (shading falls back to the material, no cache entry)
        if (b0 >= 0) fh.p = clamp((ploc - R.g_blo[b0].xyz) / R.g_store[st].cell, 0.0, 8.0);
    }
    return fh;
}

// Any field crossing in (tmin, tmax): shadow rays stop at the first brick with a root.
bool field_occluded(float3 o, float3 d, float tmin, float tmax)
{
    if (field_plain_occluded(o, d, tmin, tmax, MASK_PLAIN, -1)) return true;
    return R.g_n_shells > 0 && shell_occluded(o, d, tmin, tmax);
}

bool field_plain_occluded(float3 o, float3 d, float tmin, float tmax, uint mask, int shell)
{
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;  // per-instance tmin below (FR8: fine stores start closer)
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    bool lod = shell < 0 && lod_active();  // FR5: coarse copies are plain instances' (masks 1 << (1 + l))
    q.TraceRayInline(R.g_tlas, RAY_FLAG_CULL_NON_OPAQUE, lod ? (mask | 0xFCu) : mask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint id = q.CandidateInstanceID();
            int inst = int(id & 0xFFFFFu);  // instance id = field instance | (LOD level << 20)
            int lv = int(id >> 20u);
            if (shell >= 0 && R.g_inst_shell[inst] != shell) continue;  // another shell's rest world
            if (lod && lv != lod_level(inst, q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), d, tmin)) continue;
            int b;
            float ti = shell >= 0 ? tmin : inst_tmin(inst, tmin);
            float3 co = q.CandidateObjectRayOrigin();
            float3 cd = q.CandidateObjectRayDirection();
            inst_ray(inst, co, cd);
            BrickHit h = brick_candidate(inst, q.CandidatePrimitiveIndex(), co, cd, ti, tmax, b, lv);
            if (h.t >= 0.0 && h.t < tmax) return true;
        }
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) return true;  // a scene mesh
    return false;
}

// --- FR2 / FR3 tiles ------------------------------------------------------------------------------------------
struct FieldShade
{
    int ok;
    int inst;
    int fa; int ta; int ba; float2 ua;
    int fb; int tb; int bb; float2 ub;
    float wb;
    float3 n;
    int b;       // C2: the hit's brick row, in-brick cell coords and local unit normal (the relief's colour coupling)
    float3 pc;
    float3 nl;
    int gd;      // 1: a ground surface (ground.slang): its colour and roughness, read once with the normal
    float3 gc;
    float gr;
    float3 wr;   // moving wrinkles: how far each set is in at the hit (0 = the resting skin)
    float fp;    // C2: the hit's pixel footprint (mm), so the colour coupling fades with the relief; 0 = none
};

int tile_of(int b, int f)
{
    int m = R.g_b_mask[b];
    if (((m >> f) & 1) == 0) return -1;
    int below = 0;
    for (int k = 0; k < 6; k++)
        if (k < f) below += (m >> k) & 1;
    return R.g_b_tfirst[b] + below;
}

float2 uv_of(int f, float3 local)
{
    int a = f / 2;
    if (a == 0) return float2(local.y, local.z);
    if (a == 1) return float2(local.x, local.z);
    return float2(local.x, local.y);
}

struct TileAt
{
    int t;
    int b;
    float2 uv;
};

TileAt tile_at(int b, float3 local, int f)
{
    TileAt r;
    r.t = tile_of(b, f);
    r.b = b;
    r.uv = uv_of(f, local);
    if (r.t >= 0) return r;
    float best = 1.0e30;
    for (int ox = -1; ox < 2; ox++)
    {
        for (int oy = -1; oy < 2; oy++)
        {
            for (int oz = -1; oz < 2; oz++)
            {
                if (ox != 0 || oy != 0 || oz != 0)
                {
                    float3 o = float3(ox, oy, oz);
                    float gap = 0.0;
                    for (int k = 0; k < 3; k++)
                    {
                        if (o[k] > 0.0) gap += (1.0 - local[k]) * (1.0 - local[k]);
                        else if (o[k] < 0.0) gap += local[k] * local[k];
                    }
                    if (gap < best)
                    {
                        int j = find_near(b, int3(ox, oy, oz));
                        if (j >= 0)
                        {
                            int t = tile_of(j, f);
                            if (t >= 0)
                            {
                                best = gap;
                                r.t = t;
                                r.b = j;
                                r.uv = uv_of(f, local - o);
                            }
                        }
                    }
                }
            }
        }
    }
    return r;
}

float srgb_to_linear(float c)
{
    if (c <= 0.04045) return c / 12.92;
    return pow((c + 0.055) / 1.055, 2.4);
}

int3 axis_vec(int ax)
{
    if (ax == 0) return int3(1, 0, 0);
    if (ax == 1) return int3(0, 1, 0);
    return int3(0, 0, 1);
}

int nb_tile(int b, int f, int du, int dv)
{
    int a = f / 2;
    int ua = 1, va = 2;
    if (a == 1) ua = 0;
    else if (a == 2) { ua = 0; va = 1; }
    int3 off = axis_vec(ua) * du + axis_vec(va) * dv;
    for (int s = 0; s < 3; s++)
    {
        int dw = 0;
        if (s == 1) dw = -1;
        else if (s == 2) dw = 1;
        int3 o = off + axis_vec(a) * dw;
        int j = (o.x == 0 && o.y == 0 && o.z == 0) ? b : find_near(b, o);
        if (j >= 0)
        {
            int t = tile_of(j, f);
            if (t >= 0) return t;
        }
    }
    return -1;
}

float4 cubic_w(float t, int kind)
{
    float t2 = t * t;
    float t3 = t2 * t;
    if (kind == 2)
        return float4((1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
                      (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0);
    return float4(0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t),
                  0.5 * (t3 - t2));
}

// Tile size r of channel ch of an instance's store (0 = none): 0-3 colour, roughmetal, occlusion, normal; 4 + k the
// FR6 float channel k (field_gpu.FCHANNELS)
int ch_r(InstInfo ii, int ch)
{
    if (ch >= 4) return R.g_f_r[NF * ii.fx.x + ch - 4];
    return ii.r[ch];
}

float3 texel(InstInfo ii, int ch, int t, int i)
{
    if (ch >= 4)
    {
        int rf = ch_r(ii, ch);
        int tf = R.g_f_t0[NF * ii.fx.x + ch - 4] + t * rf * rf + i;
        if (ch == 6) return float3(R.g_tex_ph[tf], 0.0, 0.0);  // ridge_phase: cycles, float32
        return float3(float(R.g_tex_f3[3 * tf]), float(R.g_tex_f3[3 * tf + 1]), float(R.g_tex_f3[3 * tf + 2]));
    }
    int r = ii.r[ch];
    int ti = ii.t0[ch] + t * r * r + i;
    if (ch == 0)
    {
        uint c = R.g_tex_col[ti];
        return float3(float(c & 0xFFu), float((c >> 8) & 0xFFu), float((c >> 16) & 0xFFu));
    }
    if (ch == 1) return float3(float(R.g_tex_rm[2 * ti]), float(R.g_tex_rm[2 * ti + 1]), 0.0);
    if (ch == 2) return float3(float(R.g_tex_ao[ti]), 0.0, 0.0);
    float x = float(R.g_tex_nrm[2 * ti]);
    float y = float(R.g_tex_nrm[2 * ti + 1]);
    return float3(x, y, sqrt(max(1.0 - x * x - y * y, 0.0)));
}

// --- neural texture tier (ntc.slang, ntc.py) ------------------------------------------------------------------
// One grid's features at in-tile uv: bilinear over its latent texels, across brick borders from the neighbour's tile
// of the same facing (nbt: the 3 x 3 neighbour tiles, looked up once a read), else the own tile's edge texel: the
// same taps as tile_read's bilinear filter (field_tiles.filter_taps).
void ntc_grid(int res, int nc, uint lat0, int t, float2 uv, int off, int nbt[9], inout float fe[NTC_IN])
{
    float x = uv.x * float(res) - 0.5;
    float y = uv.y * float(res) - 0.5;
    float fx = floor(x);
    float fy = floor(y);
    float tx = x - fx;
    float ty = y - fy;
    int ix0 = int(fx);
    int iy0 = int(fy);
    for (int q = 0; q < 4; q++)
    {
        int ix = ix0 + (q & 1);
        int iy = iy0 + (q >> 1);
        int du = int(floor(float(ix) / float(res)));
        int dv = int(floor(float(iy) / float(res)));
        int tt = nbt[(dv + 1) * 3 + du + 1];
        int lx = ix - du * res;
        int ly = iy - dv * res;
        if (tt < 0)
        {
            tt = t;
            lx = clamp(ix, 0, res - 1);
            ly = clamp(iy, 0, res - 1);
        }
        float w = ((q & 1) == 1 ? tx : 1.0 - tx) * ((q >> 1) == 1 ? ty : 1.0 - ty);
        uint nib = lat0 + uint(((tt * res + ly) * res + lx) * nc);
        for (int c = 0; c < nc; c++) fe[off + c] += w * ntc_latent(nib + uint(c));
    }
}

// The decoded values of this thread's current hit, one slot per facing (FieldShade fa, fb). Decoding happens in
// one place only, ntc_prime from field_shade_nm (and the test kernel): drivers inline every call site, and the MLP
// copied into each tile read of the shading code made the program several times larger (4090 run 1: the plain-loop
// variant lost the device). tile_read's neural path only reads these slots.
static int4 s_ntc_key[2] = { int4(-1, -1, -1, -1), int4(-1, -1, -1, -1) };
static float s_ntc_o[2][NTC_OUT];

void ntc_prime(int slot, int m, int b, int t, int f, float2 uv)
{
    int4 key = int4(m, t, asint(uv.x), asint(uv.y));
    NtcInfo mi = R.g_ntc[m];
    int nbt[9];
    for (int k = 0; k < 9; k++) nbt[k] = -2;
    nbt[4] = t;
    // the neighbour tiles the taps need (|du|, |dv| <= 1 for bilinear taps)
    [loop]
    for (int g = 0; g < 3; g++)
    {
        int res = mi.res[g];
        int ix0 = int(floor(uv.x * float(res) - 0.5));
        int iy0 = int(floor(uv.y * float(res) - 0.5));
        for (int q = 0; q < 4; q++)
        {
            int du = int(floor(float(ix0 + (q & 1)) / float(res)));
            int dv = int(floor(float(iy0 + (q >> 1)) / float(res)));
            int k = (dv + 1) * 3 + du + 1;
            if (nbt[k] == -2) nbt[k] = nb_tile(b, f, du, dv);
        }
    }
    float fe[NTC_IN];
    for (int k = 0; k < NTC_IN; k++) fe[k] = 0.0;
    ntc_grid(mi.res.x, NTC_C0, uint(mi.lat.x), t, uv, 0, nbt, fe);
    ntc_grid(mi.res.y, NTC_C1, uint(mi.lat.y), t, uv, NTC_C0, nbt, fe);
    ntc_grid(mi.res.z, NTC_C2, uint(mi.lat.z), t, uv, NTC_C0 + NTC_C1, nbt, fe);
    ntc_positional(uv, mi.res.x, fe);
    float o[NTC_OUT];
    if (NTC_MODE == 2) ntc_mlp_coop(mi.w.x, fe, o);
    else ntc_mlp_plain(mi.w.x, fe, o);
    s_ntc_key[slot] = key;
    s_ntc_o[slot] = o;
}

// A channel as tile_read gives it (colour 0..255, roughness/metal and occlusion 0..1, the normal's unit xyz)
float3 ntc_read(int m, int ch, int b, int t, int f, float2 uv)
{
    int4 key = int4(m, t, asint(uv.x), asint(uv.y));
    float o[NTC_OUT] = s_ntc_o[all(key == s_ntc_key[1]) ? 1 : 0];
    if (ch == 0) return float3(o[0], o[1], o[2]) * 255.0;
    if (ch == 1) return float3(o[3], o[4], 0.0);
    if (ch == 2) return float3(o[5], 0.0, 0.0);
    float x = 2.0 * o[6] - 1.0;
    float y = 2.0 * o[7] - 1.0;
    return float3(x, y, sqrt(max(1.0 - x * x - y * y, 0.0)));
}

float3 tile_read(InstInfo ii, int ch, int b, int t, int f, float2 uv)
{
    if (NTC_MODE != 0 && ch < 4 && ii.fx.y > 0) return ntc_read(ii.fx.y - 1, ch, b, t, f, uv);
    int r = ch_r(ii, ch);
    float rf = float(r);
    if (R.g_filt == 0)
    {
        float x = clamp(uv.x * rf - 0.5, 0.0, rf - 1.0);
        float y = clamp(uv.y * rf - 0.5, 0.0, rf - 1.0);
        int x0 = min(int(floor(x)), r - 1);
        int y0 = min(int(floor(y)), r - 1);
        int x1 = min(x0 + 1, r - 1);
        int y1 = min(y0 + 1, r - 1);
        float fx = x - float(x0);
        float fy = y - float(y0);
        return texel(ii, ch, t, y0 * r + x0) * ((1.0 - fx) * (1.0 - fy)) + texel(ii, ch, t, y0 * r + x1) * (fx * (1.0 - fy))
               + texel(ii, ch, t, y1 * r + x0) * ((1.0 - fx) * fy) + texel(ii, ch, t, y1 * r + x1) * (fx * fy);
    }
    float x = uv.x * rf - 0.5;
    float y = uv.y * rf - 0.5;
    float fx = floor(x);
    float fy = floor(y);
    float tx = x - fx;
    float ty = y - fy;
    int n = 4;
    int lo = -1;
    float4 wx = float4(1.0 - tx, tx, 0.0, 0.0);
    float4 wy = float4(1.0 - ty, ty, 0.0, 0.0);
    if (R.g_filt == 1)
    {
        n = 2;
        lo = 0;
    }
    else
    {
        wx = cubic_w(tx, R.g_filt);
        wy = cubic_w(ty, R.g_filt);
    }
    float wxa[4] = { wx.x, wx.y, wx.z, wx.w };
    float wya[4] = { wy.x, wy.y, wy.z, wy.w };
    int ix0 = int(fx) + lo;
    int iy0 = int(fy) + lo;
    int du0 = int(floor(float(ix0) / rf));
    int dv0 = int(floor(float(iy0) / rf));
    // the taps span at most two bricks per axis (r >= n): the tiles of those (du, dv) pairs, looked up once
    // (the brick's own tile at (0, 0)); render.py looks them up lazily, same tiles
    int tq[4] = { -1, -1, -1, -1 };
    for (int q = 0; q < 4; q++)
    {
        int du = du0 + (q & 1);
        int dv = dv0 + (q >> 1);
        tq[q] = (du == 0 && dv == 0) ? t : nb_tile(b, f, du, dv);
    }
    float3 v = float3(0.0);
    for (int j = 0; j < n; j++)
    {
        int iy = iy0 + j;
        int dv = int(floor(float(iy) / rf));
        for (int k = 0; k < n; k++)
        {
            int ix = ix0 + k;
            int du = int(floor(float(ix) / rf));
            int tt = tq[(du - du0) + 2 * (dv - dv0)];
            int lx = ix - du * r;
            int ly = iy - dv * r;
            if (tt < 0)  // no neighbour tile there: the own tile's edge texel
            {
                tt = t;
                lx = clamp(ix, 0, r - 1);
                ly = clamp(iy, 0, r - 1);
            }
            v += texel(ii, ch, tt, ly * r + lx) * (wxa[k] * wya[j]);
        }
    }
    return v;
}

float3 facing_frame_t(float3 nl, int f)
{
    float3 e = f / 2 == 0 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(e - nl * dot(nl, e));
}

float3 tile_normal(InstInfo ii, int f, int b, int t, float2 uv, float3 nl)
{
    float3 v = tile_read(ii, 3, b, t, f, uv);
    if (ii.nax == 1)
    {
        int a = f / 2;
        float s = 1.0 - 2.0 * float(f % 2);
        if (a == 0) return float3(s * v.z, v.x, v.y);
        if (a == 1) return float3(v.x, s * v.z, v.y);
        return float3(v.x, v.y, s * v.z);
    }
    float3 tt = facing_frame_t(nl, f);
    float3 bb = cross(nl, tt);
    return tt * v.x + bb * v.y + nl * v.z;
}

FieldShade field_shade(int inst, int b, float3 p, float3 nl, float3 n_world)
{
    return field_shade_nm(inst, b, p, nl, n_world, inst_normal_matrix(inst_at(inst)));
}

// Moving wrinkles: how far each set is in at rest point p (cells in brick b) on the sheet triangle under shell tet ``tet``.
float3 wrinkle_gains(InstInfo ii, int b, float3 p, int tet)
{
    if (tet < 0 || R.g_f_r[NF * ii.fx.x + K_WRINKLE] == 0) return float3(0.0);
    int4 tv = R.g_tet_v[tet];
    float3 ga = R.g_sv_wr[tv.x].xyz, gb = R.g_sv_wr[tv.y].xyz, gc = R.g_sv_wr[tv.z].xyz;
    float3 top = max(ga, max(gb, gc));
    if (max(top.x, max(top.y, top.z)) <= 0.0) return float3(0.0);
    float3 pl = R.g_blo[b].xyz + p * R.g_store[ii.store].cell;
    float4 a4 = float4(R.g_sv_rest[tv.x].xyz, 1.0), b4 = float4(R.g_sv_rest[tv.y].xyz, 1.0), c4 = float4(R.g_sv_rest[tv.z].xyz, 1.0);
    float3 a = float3(dot(ii.w2o0, a4), dot(ii.w2o1, a4), dot(ii.w2o2, a4));
    float3 e1 = float3(dot(ii.w2o0, b4), dot(ii.w2o1, b4), dot(ii.w2o2, b4)) - a;
    float3 e2 = float3(dot(ii.w2o0, c4), dot(ii.w2o1, c4), dot(ii.w2o2, c4)) - a;
    float3 q = pl - a;
    float d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2), q1 = dot(q, e1), q2 = dot(q, e2);
    float den = d11 * d22 - d12 * d12;
    if (den <= 0.0) return ga;
    float v = clamp((d22 * q1 - d12 * q2) / den, 0.0, 1.0);
    float w = clamp((d11 * q2 - d12 * q1) / den, 0.0, 1.0 - v);
    return ga * (1.0 - v - w) + gb * v + gc * w;
}

// What the wrinkle sets add at a hit (one facing's tile): of the sets' changes the strongest rise and the strongest fall,
// so sets that overlap don't pile up. off = 0: bump x, y and roughness, 3: linear colour.
float3 wrinkle_at(InstInfo ii, float3 g, int off, int f, int b, int t, float2 uv)
{
    float3 up = float3(0.0), down = float3(0.0);
    for (int k = 0; k < 3; k++)
        if (g[k] > 0.0)
        {
            float3 v = tile_read(ii, 4 + K_WRINKLE + off + k, b, t, f, uv) * g[k];
            up = max(up, v);
            down = min(down, v);
        }
    return up + down;
}

float3 wrinkled_normal(InstInfo ii, float3 g, int f, int b, int t, float2 uv, float3 v)
{
    float3 dv = wrinkle_at(ii, g, 0, f, b, t, uv);
    int a = f / 2;
    int i = a == 0 ? 1 : 0;
    int j = a == 2 ? 1 : 2;
    v[i] += dv.x;
    v[j] += dv.y;
    float xy = v[i] * v[i] + v[j] * v[j];
    if (xy > 0.98)
    {
        float s = sqrt(0.98 / xy);
        v[i] *= s;
        v[j] *= s;
        xy = 0.98;
    }
    v[a] = (1.0 - 2.0 * float(f % 2)) * sqrt(1.0 - xy);
    return v;
}

// FR9: nm = FieldHit.nm, local normals -> world (a shell's blended map for posed bodies); tet = FieldHit.tet
FieldShade field_shade_nm(int inst, int b, float3 p, float3 nl, float3 n_world, float3x3 nm, int tet = -1)
{
    FieldShade fs;
    fs.ok = 0;
    fs.inst = inst;
    fs.n = n_world;
    fs.b = b;
    fs.pc = p;
    fs.nl = nl;
    fs.fp = 0.0;
    fs.fa = 0; fs.ta = -1; fs.ba = -1; fs.ua = float2(0.0);
    fs.fb = 0; fs.tb = -1; fs.bb = -1; fs.ub = float2(0.0);
    fs.wb = 0.0;
    fs.gd = 0;
    fs.gc = float3(0.0);
    fs.gr = 0.0;
    fs.wr = float3(0.0);
    if (inst < 0 || b < 0) return fs;
    InstInfo ii = inst_at(inst);
    if (FIELD_GROUND && ii.fx.w > 0)
    {
        float3 pl = R.g_blo[b].xyz + p * R.g_store[ii.store].cell;
        GroundAt ga = gd_eval(ii.fx.w - 1, b, p, pl, nl, s_gd_foot * length(float3(ii.w2o0.x, ii.w2o1.x, ii.w2o2.x)));
        fs.ok = 1;
        fs.gd = 1;
        fs.gc = ga.c;
        fs.gr = ga.rough;
        float3 v = nl - (ga.g - nl * dot(nl, ga.g));  // the height's surface gradient tilts the normal
        float3 gw = mul(nm, v);
        if (length(gw) > 0.0) fs.n = normalize(gw);
        return fs;
    }
    int4 rr = ii.r;
    int nr = rr.x + rr.y + rr.z + rr.w;
    for (int k = 0; k < NF; k++) nr += R.g_f_r[NF * ii.fx.x + k];
    if (nr == 0) return fs;
    float3 ax = abs(nl);
    int a0 = 0;
    if (ax.y > ax[a0]) a0 = 1;
    if (ax.z > ax[a0]) a0 = 2;
    int a1 = (a0 + 1) % 3;
    int a2 = (a0 + 2) % 3;
    if (ax[a2] > ax[a1] || (ax[a2] == ax[a1] && a2 < a1)) a1 = a2;
    fs.fa = 2 * a0 + (nl[a0] < 0.0 ? 1 : 0);
    fs.fb = 2 * a1 + (nl[a1] < 0.0 ? 1 : 0);
    float3 local = p * (1.0 / 8.0);
    TileAt ra = tile_at(b, local, fs.fa);
    fs.ta = ra.t;
    fs.ba = ra.b;
    fs.ua = ra.uv;
    if (R.g_seam < 1.0)
    {
        float q = ax[a1] / max(ax[a0], 1.0e-30);
        float x = clamp((q - R.g_seam) / (1.0 - R.g_seam), 0.0, 1.0);
        float w = 0.5 * x * x * (3.0 - 2.0 * x);
        if (w > 0.0)
        {
            TileAt rb = tile_at(b, local, fs.fb);
            if (rb.t >= 0) { fs.tb = rb.t; fs.bb = rb.b; fs.ub = rb.uv; fs.wb = w; }
        }
    }
    if (fs.ta < 0)
    {
        if (fs.tb < 0)
        {
            TileAt rb = tile_at(b, local, fs.fb);
            fs.tb = rb.t;
            fs.bb = rb.b;
            fs.ub = rb.uv;
        }
        if (fs.tb < 0) return fs;
        fs.wb = 1.0;
    }
    fs.ok = 1;
    if (NTC_MODE != 0 && ii.fx.y > 0)  // the neural tier: decode both facings' points here, once (ntc_prime)
    {
        [loop]
        for (int k = 0; k < 2; k++)
        {
            bool use = k == 0 ? fs.wb < 1.0 : fs.wb > 0.0;
            if (use) ntc_prime(k, ii.fx.y - 1, k == 0 ? fs.ba : fs.bb, k == 0 ? fs.ta : fs.tb, k == 0 ? fs.fa : fs.fb,
                               k == 0 ? fs.ua : fs.ub);
        }
    }
    fs.wr = wrinkle_gains(ii, b, p, tet);
    bool creased = ii.nax == 1 && any(fs.wr > 0.0);
    if (rr.w > 0)
    {
        float3 v = float3(0.0);
        if (fs.wb < 1.0)
        {
            float3 va = tile_normal(ii, fs.fa, fs.ba, fs.ta, fs.ua, nl);
            if (creased) va = wrinkled_normal(ii, fs.wr, fs.fa, fs.ba, fs.ta, fs.ua, va);
            v += va * (1.0 - fs.wb);
        }
        if (fs.wb > 0.0)
        {
            float3 vb = tile_normal(ii, fs.fb, fs.bb, fs.tb, fs.ub, nl);
            if (creased) vb = wrinkled_normal(ii, fs.wr, fs.fb, fs.bb, fs.tb, fs.ub, vb);
            v += vb * fs.wb;
        }
        float3 gw = mul(nm, v);
        if (length(gw) > 0.0) fs.n = normalize(gw);
    }
    return fs;
}

float3 rgb_at(InstInfo ii, int f, int b, int t, float2 uv)
{
    float3 c = clamp(tile_read(ii, 0, b, t, f, uv) * (1.0 / 255.0), 0.0, 1.0);
    return float3(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z));
}

float3 shade_colour(FieldShade fs, float3 fallback)
{
    if (fs.ok == 0) return fallback;
    if (FIELD_GROUND && fs.gd == 1) return fs.gc;
    InstInfo ii = inst_at(fs.inst);
    if (ii.r.x == 0) return fallback;
    float3 c = float3(0.0);
    if (fs.wb < 1.0) c += rgb_at(ii, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb);
    if (fs.wb > 0.0) c += rgb_at(ii, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb;
    if (any(fs.wr > 0.0))
    {
        if (fs.wb < 1.0) c += wrinkle_at(ii, fs.wr, 3, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb);
        if (fs.wb > 0.0) c += wrinkle_at(ii, fs.wr, 3, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb;
        c = clamp(c, 0.0, 1.0);
    }
    return c;
}

float2 lin_at(InstInfo ii, int ch, int f, int b, int t, float2 uv)
{
    return clamp(tile_read(ii, ch, b, t, f, uv).xy, 0.0, 1.0);
}

// How much of the material's specular level the last shade_roughmetal left. Skin is never metal, so an imported skin
// (SkinParams.exact) keeps what its shine mask takes away in the metal channel instead.
static float s_shine = 1.0;

float2 shade_roughmetal(FieldShade fs, float rough, float metal)
{
    s_shine = 1.0;
    if (fs.ok == 0) return float2(rough, metal);
    if (FIELD_GROUND && fs.gd == 1) return float2(fs.gr, 0.0);
    InstInfo ii = inst_at(fs.inst);
    if (ii.r.y == 0) return float2(rough, metal);
    float2 v = float2(0.0);
    if (fs.wb < 1.0) v += lin_at(ii, 1, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb);
    if (fs.wb > 0.0) v += lin_at(ii, 1, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb;
    if (any(fs.wr > 0.0))
    {
        if (fs.wb < 1.0) v.x += wrinkle_at(ii, fs.wr, 0, fs.fa, fs.ba, fs.ta, fs.ua).z * (1.0 - fs.wb);
        if (fs.wb > 0.0) v.x += wrinkle_at(ii, fs.wr, 0, fs.fb, fs.bb, fs.tb, fs.ub).z * fs.wb;
        v.x = clamp(v.x, 0.0, 1.0);
    }
    float4 skb = R.g_mat_skb[ii.mat];
    if (skb.z > 0.0 && skb.w < 0.0)
    {
        s_shine = 1.0 - v.y;
        v.y = 0.0;
    }
    return v;
}

float shade_occlusion(FieldShade fs)
{
    if (fs.ok == 0) return 1.0;
    InstInfo ii = inst_at(fs.inst);
    if (ii.r.z == 0) return 1.0;
    float v = 0.0;
    if (fs.wb < 1.0) v += lin_at(ii, 2, fs.fa, fs.ba, fs.ta, fs.ua).x * (1.0 - fs.wb);
    if (fs.wb > 0.0) v += lin_at(ii, 2, fs.fb, fs.bb, fs.tb, fs.ub).x * fs.wb;
    return v;
}

float3 valid_shading_normal(float3 ng, float3 wo, float3 n)
{
    float thr = min(0.9 * dot(wo, ng), 0.01);
    float3 r = n * (2.0 * dot(n, wo)) - wo;
    if (dot(r, ng) >= thr) return n;
    float lo = 0.0;
    float hi = 1.0;
    for (int i = 0; i < 12; i++)
    {
        float mid = 0.5 * (lo + hi);
        float3 m = normalize(n * (1.0 - mid) + ng * mid);
        float3 rm = m * (2.0 * dot(m, wo)) - wo;
        if (dot(rm, ng) >= thr) hi = mid;
        else lo = mid;
    }
    return normalize(n * (1.0 - hi) + ng * hi);
}


// --- FR6: per-surface skin from the skin tiles ----------------------------------------------------------------
// Float channel k (FCHANNELS) of a field hit, facings blended like the other channels; fallback where the store has
// none (or no tile is near)
float3 skin_at(FieldShade fs, int k, float3 fallback)
{
    if (fs.ok == 0) return fallback;
    InstInfo ii = inst_at(fs.inst);
    if (R.g_f_r[NF * ii.fx.x + k] == 0) return fallback;
    float3 v = float3(0.0);
    if (fs.wb < 1.0) v += tile_read(ii, 4 + k, fs.ba, fs.ta, fs.fa, fs.ua) * (1.0 - fs.wb);
    if (fs.wb > 0.0) v += tile_read(ii, 4 + k, fs.bb, fs.tb, fs.fb, fs.ub) * fs.wb;
    return max(v, float3(0.0));  // cubic filters overshoot
}

// Per-texel anisotropy (orrunfx.paint: brushed, turned, milled marks; Raymond et al. 2016's structured scratches as
// an anisotropic lobe along them): the aniso tiles hold the marks' tangent as a doubled angle times the anisotropy
// in the facing's in-tile axes. Lifted onto the surface along the facing axis (recipe.tension_axis), the two facings
// blended as directions (sign-free), then to world. (tangent xyz, anisotropy); 0 where the store has none.
float3 aniso_lift(float3 v, int f, float3 nl)
{
    float a = min(length(v.xy), 1.0);
    if (a < 1.0e-4) return float3(0.0);
    float ang = 0.5 * atan2(v.y, v.x);
    int ax = f / 2;
    float3 t;
    if (ax == 0) t = float3(0.0, cos(ang), sin(ang));
    else if (ax == 1) t = float3(cos(ang), 0.0, sin(ang));
    else t = float3(cos(ang), sin(ang), 0.0);
    float na = nl[ax];
    if (abs(na) < 1.0e-6) na = 1.0e-6;
    t[ax] = -dot(t, nl) / na;
    return normalize(t) * a;
}

float4 shade_aniso(FieldShade fs)
{
    if (fs.ok == 0 || fs.inst < 0) return float4(0.0, 0.0, 0.0, -1.0);
    InstInfo ii = R.g_inst[fs.inst];
    if (R.g_f_r[NF * ii.fx.x + K_ANISO] == 0) return float4(0.0, 0.0, 0.0, -1.0);
    float3 t = float3(0.0);
    if (fs.wb < 1.0) t += aniso_lift(tile_read(ii, 4 + K_ANISO, fs.ba, fs.ta, fs.fa, fs.ua), fs.fa, fs.nl) * (1.0 - fs.wb);
    if (fs.wb > 0.0)
    {
        float3 tb = aniso_lift(tile_read(ii, 4 + K_ANISO, fs.bb, fs.tb, fs.fb, fs.ub), fs.fb, fs.nl);
        if (dot(tb, t) < 0.0) tb = -tb;
        t += tb * fs.wb;
    }
    float a = length(t);
    if (a < 1.0e-4) return float4(0.0);  // painted isotropic: the tile's 0 wins over the material
    float3 tw = mul(inst_normal_matrix(ii), t / a);
    return float4(normalize(tw), min(a, 1.0));
}

// skin vector a = (melanin, eumelanin share, blood, oxygenation) of a field hit; the material's where there is none
float4 shade_skin_a(FieldShade fs, float4 ska)
{
    float3 e = skin_at(fs, 0, float3(ska.x, ska.y, 0.0));
    float3 dm = skin_at(fs, 1, float3(ska.z, ska.w, 0.0));
    float mel = e.x;
    float blood = dm.x;
    if (fs.ok == 1 && fs.inst >= 0 && fs.b >= 0 && R.g_b_dh[fs.b].x > 0.0)  // C2: relief shifts the fine colour
    {                                                                          // (recipe.colour_coupling), faded too
        RecipeAt ra = recipe_at(fs.b, fs.pc, fs.nl);
        float sc = clamp(-recipe_h_at(inst_at(fs.inst), fs.b, ra, fs.pc, fs.fp) / COUPLE_MM, 0.0, 1.0);
        mel = mel * (1.0 + COUPLE_MELANIN * sc);
        blood = blood * (1.0 - COUPLE_BLOOD * sc);
    }
    return float4(min(mel, 1.0), min(e.y, 1.0), min(blood, 1.0), min(dm.y, 1.0));
}

// skin vector b = (epidermis thickness in scene units, scatter multiplier, on)
float3 shade_skin_b(FieldShade fs, float3 skb)
{
    float3 e = skin_at(fs, 0, float3(0.0, 0.0, skb.x / R.g_mm_unit));
    float3 dm = skin_at(fs, 1, float3(0.0, 0.0, skb.y));
    return float3(e.z * R.g_mm_unit, dm.z, skb.z);
}

// --- FR6: relief from the detail recipe (orrunrender.recipe is the reference) --------------------------------
uint fmix32(uint h)
{
    h = h ^ (h >> 16u);
    h = h * 0x85EBCA6Bu;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE35u;
    return h ^ (h >> 16u);
}

float3 hash3(int cx, int cy, int cz, uint seed)
{
    uint h = fmix32(uint(cx) * 73856093u ^ uint(cy) * 19349663u ^ uint(cz) * 83492791u ^ seed);
    float3 o = float3(0.0);
    for (int k = 0; k < 3; k++)
    {
        h = fmix32(h + 0x68E31DA4u + uint(k));
        o[k] = float(h >> 8u) / 16777216.0;
    }
    return o;
}

// recipe.tangent_frame's t: the axis least along n, made normal to it
float3 tangent_t(float3 n)
{
    float3 a = abs(n);
    float3 e = float3(1.0, 0.0, 0.0);
    if (a.y < a.x && a.y <= a.z) e = float3(0.0, 1.0, 0.0);
    else if (a.z < a.x && a.z < a.y) e = float3(0.0, 0.0, 1.0);
    return normalize(e - n * dot(n, e));
}

float smoothstep_(float a, float b, float x)
{
    float t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float3 recipe_slot(InstInfo ii, int k, int tb, int t, int f, float2 uv)
{
    if (t < 0 || R.g_f_r[NF * ii.fx.x + k] == 0) return float3(0.0);
    return tile_read(ii, 4 + k, tb, t, f, uv);
}

// Amplitude kept of relief of feature size s (mm) under a footprint fp (mm): 1 up to s / 2, 0 from 2 s
float recipe_fade(float s, float fp) { return 1.0 - smoothstep_(0.5 * s, 2.0 * s, fp); }

// One octave of the Worley-edge furrows (recipe._relief_octave)
float relief_octave(float3 pm, float cs, float3 tv, float kk, float dep)
{
    float3 q = pm / cs;
    float3 c0 = floor(q);
    float f1 = 1.0e30;
    float f2 = 1.0e30;
    for (int ox = -1; ox < 2; ox++)
        for (int oy = -1; oy < 2; oy++)
            for (int oz = -1; oz < 2; oz++)
            {
                int cx = int(c0.x) + ox;
                int cy = int(c0.y) + oy;
                int cz = int(c0.z) + oz;
                float3 v = float3(float(cx), float(cy), float(cz)) + hash3(cx, cy, cz, 0x85EBCA6Bu) - q;
                float vt = dot(v, tv);
                float dd = sqrt(max(dot(v, v) - kk * vt * vt, 0.0));
                if (dd < f1)
                {
                    f2 = f1;
                    f1 = dd;
                }
                else if (dd < f2)
                    f2 = dd;
            }
    float e = 0.5 * (f2 - f1) * cs;
    float w = max(0.06 * cs, dep);
    return -dep * exp(-(e / w) * (e / w));
}

// Relief height h (mm, <= 0) at store-local point pl with unit local normal n, the recipe tiles read from tile t
// (brick row tb, facing f) at in-tile uv, faded under footprint fp mm (recipe.height)
float recipe_h(InstInfo ii, int tb, int t, int f, float2 uv, float3 pl, float3 n, float fp)
{
    float rd = recipe_slot(ii, 3, tb, t, f, uv).x;
    float3 pm = pl / R.g_mm_unit;
    float h = 0.0;
    float crest = 1.0;
    if (rd > 0.0)  // ridges are on hands and feet only: elsewhere their phase and its cores (a body has dozens) are not worked out
    {
        float phi = 2.0 * FIELD_PI * recipe_slot(ii, 2, tb, t, f, uv).x;
        int2 sg = R.g_inst_sg[ii.fx.x];
        float core = 1.0;
        for (int k = 0; k < sg.y; k++)
        {
            int j = sg.x + k;
            float3 nk = R.g_sg_n[j].xyz;
            float3 tk = tangent_t(nk);
            float3 bk = cross(nk, tk);
            float3 v = pl - R.g_sg_p[j].xyz;
            phi += R.g_sg_p[j].w * atan2(dot(v, bk), dot(v, tk));
            core = min(core, smoothstep_(0.0, CORE_MM, length(v) / R.g_mm_unit));
        }
        float cphi = cos(phi);
        float hr = core * pow(max((1.0 - cphi) * 0.5, 0.0), 1.5) + (1.0 - core) * RIDGE_MEAN;
        h -= rd * hr * recipe_fade(RIDGE_MM, fp);
        if (rd > 0.005) crest = core * smoothstep_(0.55, 0.85, 0.5 * (1.0 + cphi)) + (1.0 - core) * 0.5;
    }
    // ridges only (g_relief_lod 1, the walk's rays): the pore and microrelief tiles are never read
    if (g_relief_lod != 0) return h;
    float3 po = recipe_slot(ii, 4, tb, t, f, uv);
    float3 td = recipe_slot(ii, 5, tb, t, f, uv);
    float3 rl = recipe_slot(ii, 6, tb, t, f, uv);
    float sp = 1.0;
    float fpo = 0.0;
    if (po.x > 0.5)
    {
        sp = 10.0 / sqrt(po.x);
        fpo = recipe_fade(sp, fp);
    }
    // the skin's tension: the direction tv in the tangent plane and how strong a (Langer's lines)
    float a = min(sqrt(td.x * td.x + td.y * td.y), 1.0);
    float ang = 0.5 * atan2(td.y, td.x);
    int ax = f / 2;
    float3 tv;
    if (ax == 0) tv = float3(0.0, cos(ang), sin(ang));
    else if (ax == 1) tv = float3(cos(ang), 0.0, sin(ang));
    else tv = float3(cos(ang), sin(ang), 0.0);
    float na = n[ax];  // lift along the facing axis into the tangent plane (recipe.tension_axis)
    if (abs(na) < 1.0e-6) na = 1.0e-6;
    float3 ea = float3(0.0, 0.0, 1.0);
    if (ax == 0) ea = float3(1.0, 0.0, 0.0);
    else if (ax == 1) ea = float3(0.0, 1.0, 0.0);
    tv = normalize(tv - ea * (dot(tv, n) / na));
    if (po.x > 0.5 && crest > 0.0 && fpo > 0.0)  // pores
    {
        float rho = 0.5 * po.y;
        float occ = po.x / PORE_DENSITY_MAX;
        float lat = PORE_LATTICE_MM;
        float3 q = pm / lat;
        float3 c0 = floor(q);
        // a face's visible pores: shallow dips, each its own, stretched along the tension (recipe.h_pores)
        float wide = max(rho - PORE_DEEP_MM, 0.0);
        float flat_ = min(wide / PORE_DEEP_MM, 1.0);
        float st = 1.0 + min(a, PORE_STRETCH);
        float pull = flat_ * (1.0 - 1.0 / (st * st));
        float dip = min(rho, PORE_DEEP_MM) + (PORE_FLAT_MM - PORE_DEEP_MM) * flat_;
        float best = 0.0;
        for (int ox = -1; ox < 2; ox++)
            for (int oy = -1; oy < 2; oy++)
                for (int oz = -1; oz < 2; oz++)
                {
                    int cx = int(c0.x) + ox;
                    int cy = int(c0.y) + oy;
                    int cz = int(c0.z) + oz;
                    float3 pt = (float3(float(cx), float(cy), float(cz)) + hash3(cx, cy, cz, 0x9E3779B9u)) * lat;
                    float3 v = pt - pm;
                    float dn = dot(v, n);
                    float r = length(v - n * dn);
                    if (pull > 0.0)
                    {
                        float vt = dot(v, tv);
                        r = sqrt(max(r * r - pull * vt * vt, 0.0));
                    }
                    if (abs(dn) < PORE_CUT1 * lat && r < rho)
                    {
                        float3 own = hash3(cx, cy, cz, 0x5BD1E995u);
                        float u = own.x;
                        float ri = wide > 0.0 ? PORE_DEEP_MM + wide * own.y : rho;
                        if (r >= ri) continue;
                        float deep = dip * (1.0 - PORE_SHALLOW * own.z * flat_);
                        float x = r / ri;
                        float keep = (1.0 - smoothstep_(PORE_CUT0 * lat, PORE_CUT1 * lat, abs(dn)))
                                     * smoothstep_(u - PORE_KEEP_SOFT, u + PORE_KEEP_SOFT, occ);
                        best = min(best, -deep * (1.0 - x * x) * (1.0 - x * x) * keep);
                    }
                }
        h += best * crest * fpo;
    }
    float frl = recipe_fade(max(rl.y, 1.0e-3), fp);
    if (rl.x > 1.0e-5 && frl > 0.0)  // microrelief: Worley edges, the metric stretched along Langer's lines
    {
        float cs = max(rl.y, 1.0e-3);
        float kk = 1.0 - 1.0 / ((1.0 + a) * (1.0 + a));  // the metric |v|^2 - kk (v.t)^2: cells stretch along t
        float oct_l = log2(max(cs / RELIEF_BASE_MM, 1.0));
        float oct_k = floor(oct_l);
        float beta = oct_l - oct_k;
        float cb = RELIEF_BASE_MM * pow(2.0, oct_k);
        float hrl = (1.0 - beta) * relief_octave(pm, cb, tv, kk, rl.x) + beta * relief_octave(pm, 2.0 * cb, tv, kk, rl.x);
        h += hrl * frl;
    }
    return h;
}

struct RecipeAt
{
    int f;
    int t;
    int tb;
    float2 shift;
    float3 n;   // the local unit normal the relief is laid on
};

// The recipe tile for in-brick cell coords pc with local normal n (its main facing)
RecipeAt recipe_at(int b, float3 pc, float3 n)
{
    RecipeAt ra;
    float3 ax = abs(n);
    int a0 = 0;
    if (ax.y > ax[a0]) a0 = 1;
    if (ax.z > ax[a0]) a0 = 2;
    ra.f = 2 * a0 + (n[a0] < 0.0 ? 1 : 0);
    float3 local = pc * (1.0 / 8.0);
    TileAt ta = tile_at(b, local, ra.f);
    ra.t = ta.t;
    ra.tb = ta.b;
    ra.shift = ta.uv - uv_of(ra.f, local);
    ra.n = n;
    return ra;
}

// C2 crease relief (mm, <= 0) at store-local pl in brick row b: the deepest of the brick's crease segments
// (recipe.h_creases)
float crease_h(int b, float3 pl, float fp)
{
    int2 cr = R.g_b_cr[b];
    float h = 0.0;
    for (int k = 0; k < cr.y; k++)
    {
        int s = R.g_cr_idx[cr.x + k];
        float3 a = R.g_cr_a[s].xyz;
        float3 ab = R.g_cr_b[s].xyz - a;
        float t = clamp(dot(pl - a, ab) / max(dot(ab, ab), 1.0e-30), 0.0, 1.0);
        float r = length(pl - a - ab * t) / R.g_mm_unit;
        float4 dw = R.g_cr_dw[s];
        float dd = dw.x + t * (dw.y - dw.x);
        float ww = max(dw.z + t * (dw.w - dw.z), 1.0e-6);
        if (r < ww)
        {
            float x = r / ww;
            h = min(h, -dd * (1.0 - x * x) * (1.0 - x * x) * recipe_fade(2.0 * ww, fp));
        }
    }
    return h;
}

// h (mm) at in-brick cell coords pc of brick b with the cell's recipe context (tiles and creases)
float recipe_h_at(InstInfo ii, int b, RecipeAt ra, float3 pc, float fp)
{
    if (!FIELD_RELIEF) return 0.0;
    float c = R.g_store[ii.store].cell;
    float3 pl = R.g_blo[b].xyz + pc * c;
    float h = 0.0;
    if ((g_relief_parts & 1) != 0) h += recipe_h(ii, ra.tb, ra.t, ra.f, uv_of(ra.f, pc * (1.0 / 8.0)) + ra.shift, pl, ra.n, fp);
    if ((g_relief_parts & 2) != 0) h += crease_h(b, pl, fp);
    return h;
}

// Unit local normal of the displaced surface d - h = 0 at a hit: n minus the tangential gradient of h
float3 recipe_normal(int inst, int b, float3 pc, float3 n, float fp)
{
    RecipeAt ra = recipe_at(b, pc, n);
    if (ra.t < 0) return n;
    InstInfo ii = inst_at(inst);
    float c = R.g_store[ii.store].cell;
    float e = RECIPE_FD_MM * R.g_mm_unit / c;  // in cells
    float3 g = float3(0.0);
    for (int k = 0; k < 3; k++)
    {
        float3 dk = float3(0.0);
        dk[k] = e;
        g[k] = (recipe_h_at(ii, b, ra, pc + dk, fp) - recipe_h_at(ii, b, ra, pc - dk, fp)) / (2.0 * RECIPE_FD_MM);
    }
    float3 gt = g - n * dot(g, n);
    return normalize(n - gt);
}

// True where the trilinear d stays above 0, or below -H, all along the chord a..b of a cell
bool clear_of_relief(float c000, float c100, float c010, float c110, float c001, float c101, float c011, float c111,
                     float3 a, float3 b, float H)
{
    float f0 = tri(c000, c100, c010, c110, c001, c101, c011, c111, a);
    float f3 = tri(c000, c100, c010, c110, c001, c101, c011, c111, b);
    float f1 = tri(c000, c100, c010, c110, c001, c101, c011, c111, lerp(a, b, 1.0 / 3.0));
    float f2 = tri(c000, c100, c010, c110, c001, c101, c011, c111, lerp(a, b, 2.0 / 3.0));
    float b1 = (-5.0 * f0 + 18.0 * f1 - 9.0 * f2 + 2.0 * f3) / 6.0;
    float b2 = (2.0 * f0 - 9.0 * f1 + 18.0 * f2 - 5.0 * f3) / 6.0;
    float lo = min(min(f0, f3), min(b1, b2));
    float hi = max(max(f0, f3), max(b1, b2));
    return lo > 1.0e-5 || hi < -H - 1.0e-5;
}

// d - h (cells) at p, where the plain distance is d. Outside the shell the relief lies in, its sign is known: the distance
// to the shell then does for the step, and no recipe is read.
float relief_g(InstInfo ii, int b, RecipeAt ra, float3 p, float d, float H, float fp, float kh)
{
    if (d > 0.0) return d;
    if (d < -H) return d + H;
    return d - recipe_h_at(ii, b, ra, p, fp) * kh;
}

// The displaced march over one cell of a brick with relief (walk_brick): the first sign change of d - h along the ray
BrickHit relief_cell(int inst, int b, int3 cell, float3 o, float3 d, float t, float t_exit, float c000, float c100,
                     float c010, float c110, float c001, float c101, float c011, float c111)
{
    BrickHit r = brick_none();
    float2 dh = R.g_b_dh[b];
    float3 cf = float3(cell);
    // the relief lies in the shell -H <= d <= 0. A stretch of the ray clear of it can't meet it: leave before any recipe
    // is read. Most steps of light under the skin end here. (the ray's d is a cubic; its Bezier points bound it.)
    if (clear_of_relief(c000, c100, c010, c110, c001, c101, c011, c111, o + d * t - cf, o + d * t_exit - cf, dh.x)) return r;
    float3 gc = cell_gradient(b, cell.x, cell.y, cell.z, float3(0.5, 0.5, 0.5));
    if (length(gc) <= 0.0) return r;
    InstInfo ii = inst_at(inst);
    RecipeAt ra = recipe_at(b, cf + float3(0.5, 0.5, 0.5), normalize(gc));
    float cc = R.g_store[ii.store].cell;
    float kh = R.g_mm_unit / cc;            // mm -> cells

    float dl = length(d);
    // the minimum step also covers the whole chord in RECIPE_STEPS (a grazing ray never stops short)
    float mstep = max(RECIPE_MIN_STEP, (t_exit - t) * dl / float(g_relief_steps - 1));
    float s0 = t;
    float3 p0 = o + d * s0;
    float g0 = relief_g(ii, b, ra, p0, tri(c000, c100, c010, c110, c001, c101, c011, c111, p0 - cf), dh.x, relief_fp(s0), kh);
    for (int it = 0; it < g_relief_steps; it++)
    {
        if (s0 >= t_exit) break;
        float s1 = min(s0 + max(abs(g0) / (1.0 + dh.y), mstep) / dl, t_exit);
        float3 p1 = o + d * s1;
        float g1 = relief_g(ii, b, ra, p1, tri(c000, c100, c010, c110, c001, c101, c011, c111, p1 - cf), dh.x, relief_fp(s1), kh);
        if ((g0 < 0.0) != (g1 < 0.0))
        {
            float lo = s0;
            float hi = s1;
            float glo = g0;
            for (int k = 0; k < g_relief_bisect; k++)
            {
                float mid = 0.5 * (lo + hi);
                float3 pm = o + d * mid;
                float gm = relief_g(ii, b, ra, pm, tri(c000, c100, c010, c110, c001, c101, c011, c111, pm - cf), dh.x,
                                    relief_fp(mid), kh);
                if ((gm < 0.0) == (glo < 0.0))
                {
                    lo = mid;
                    glo = gm;
                }
                else
                    hi = mid;
            }
            r.t = 0.5 * (lo + hi);
            r.p = cf + clamp(o + d * r.t - cf, 0.0, 1.0);
            r.cell = cell;
            r.disp = 1;
            return r;
        }
        s0 = s1;
        g0 = g1;
    }
    return r;
}

// --- FR6: hero instances (bricks version 2), field_gpu.py's reference --------------------------------------------
// A hero (priority > 0) replaces what lies below it (the union of the plain instances) inside its cover box, blended
// over the box's inner band: f = lerp(below, hero, w), w = smoothstep(inside / band). On a ray: plain instances skip
// the cover boxes (brick_candidate_cut); a hero's core (w = 1) is its own walk; the band is marched on the blended
// distance with point reads. Heroes sit in the TLAS under mask HERO_MASK, the rest under SCENE_MASK.
static const float HERO_FAR = 4.0;
static const int HERO_STEPS = 1024;
static const int MAX_HEROES = 8;
static const uint SCENE_MASK = 0x01u;
static const uint LAMP_MASK = 0x08u;  // (0x02 is MASK_SHELL: FR9 posed bodies)
static const uint HERO_MASK = 0x04u;
static const uint SOLID_MASK = 0x20u;  // motion blur: solid pieces in their cells (scene.slang solid_hit only)
static const uint MOTRI_MASK = 0x10u;  // motion blur: moving mesh triangles as swept boxes (scene_query only)

float3 w2o_point(InstInfo ii, float3 x)
{
    float4 x4 = float4(x, 1.0);
    return float3(dot(ii.w2o0, x4), dot(ii.w2o1, x4), dot(ii.w2o2, x4));
}

float3 w2o_vector(InstInfo ii, float3 v)
{
    return float3(dot(ii.w2o0.xyz, v), dot(ii.w2o1.xyz, v), dot(ii.w2o2.xyz, v));
}

// coarse level apron read (as sample_brick on level 0)
float sample_cl(int row, float3 p)
{
    int base = row * APRON3;
    float3 q = clamp(p, 0.0, 8.0);
    int ix = min(int(floor(q.x)), 7);
    int iy = min(int(floor(q.y)), 7);
    int iz = min(int(floor(q.z)), 7);
    float3 w = q - float3(ix, iy, iz);
    float c[8];
    for (int k = 0; k < 8; k++)
        c[k] = float(R.g_cl_apron[base + (ix + (k & 1)) + APRON * (iy + ((k >> 1) & 1)) + APRON * APRON * (iz + (k >> 2))]);
    return tri(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], w);
}

// Local distance from instance i's coarser levels at local pl (BrickSet.sample past level 0): the first level with a
// brick there; a dense top answers everywhere (clamped into its box); else the top's band edge
float coarse_dist(int i, float3 pl)
{
    InstInfo ii = inst_at(i);
    StoreInfo st = R.g_store[ii.store];
    StoreLv sl = R.g_store_lv[ii.store];
    float3 org = R.g_hero[i].org.xyz;
    float far = HERO_FAR * st.cell;
    int top = int(sl.info.y);
    for (int lv = 1; lv <= top; lv++)
    {
        float c = st.cell * float(1 << lv);
        far = sl.info.x * c;
        float3 u = (pl - org) / c;
        if (sl.t0.w == 1 && lv == top)
            u = clamp(u, float3(sl.t0.xyz), float3(sl.t1.xyz));
        int3 gb = int3(floor(u / 8.0));
        int row = -1;
        if (lv < st.levels)
        {
            int2 fr = ix_find(ii.store, lv, gb);
            if (fr.x >= 0 && fr.y == lv) row = fr.x;
        }
        if (row >= 0)
        {
            int cb = lv <= 4 ? sl.cl0[lv - 1] : sl.cl1[lv - 5];
            return sample_cl(cb + row, u - float3(gb * 8)) * c;
        }
    }
    return far;
}

// World distance of instance i at world x from its level-0 bricks (coarser levels where it has none)
float point_dist(int i, float3 x)
{
    InstInfo ii = inst_at(i);
    HeroInfo hi = R.g_hero[i];
    StoreInfo st = R.g_store[ii.store];
    float3 pl = w2o_point(ii, x);
    float c = st.cell;
    int3 g = int3(floor((pl - hi.org.xyz) / (8.0 * c)));
    int2 fr = ix_find(ii.store, 0, g);
    if (fr.x < 0) return coarse_dist(i, pl) * hi.chi.w;
    int b = st.base + fr.x;
    float v = sample_brick_ef(b, (pl - R.g_blo[b].xyz) / c).x;
    return v * c * hi.chi.w;
}

// Instance i's level-0 brick holding world x (-1 if none)
int l0_brick(int i, float3 x)
{
    InstInfo ii = inst_at(i);
    StoreInfo st = R.g_store[ii.store];
    float3 pl = w2o_point(ii, x);
    int3 g = int3(floor((pl - R.g_hero[i].org.xyz) / (8.0 * st.cell)));
    int2 fr = ix_find(ii.store, 0, g);
    return fr.x < 0 ? -1 : st.base + fr.x;
}

bool in_box(float3 x, float4 lo, float4 hi)
{
    return all(x >= lo.xyz) && all(x <= hi.xyz);
}

// The plain instances' union at world x: (distance, valid, which instance or -1). One point_dist call site: every
// call site is inlined by the driver, so passes are folded into one loop.
float3 below_dist(float3 x)
{
    float3 best = float3(1.0e30, 0.0, -1.0);
    int n = R.g_n_inst;
    // pass 0: plain instances whose world box holds x; pass 1 (none did): every plain instance (the CPU still reads
    // each store, clamped into its dense top)
    for (int k = 0; k < 2 * n; k++)
    {
        int i = k < n ? k : k - n;
        if (k == n && best.z >= 0.0) break;
        HeroInfo hi = R.g_hero[i];
        if (hi.priority == 0 && (k >= n || in_box(x, hi.wlo, hi.whi)))
        {
            float pd = point_dist(i, x);
            if (pd < best.x) best = float3(pd, 1.0, float(i));
        }
    }
    return best;
}

float hero_w(int h, float3 x)
{
    HeroInfo hi = R.g_hero[h];
    float3 pl = w2o_point(inst_at(h), x);
    float3 lo = hi.clo.xyz;
    float3 up = hi.chi.xyz;
    float inside = min(min(min(pl.x - lo.x, pl.y - lo.y), min(pl.z - lo.z, up.x - pl.x)), min(up.y - pl.y, up.z - pl.z));
    float a = clamp(inside / max(hi.clo.w, 1.0e-30), 0.0, 1.0);
    return a * a * (3.0 - 2.0 * a);
}

// (f, valid, w, below instance) of hero h over the plain union at world x
float4 blended(int h, float3 x)
{
    float w = hero_w(h, x);
    float3 bd = below_dist(x);
    float hd = point_dist(h, x);
    float f = bd.x + w * (hd - bd.x);
    float ok = 1.0;
    if (w == 0.0 && bd.y == 0.0) ok = 0.0;
    if (bd.z < 0.0)  // no plain instance here at all
        f = (1.0 - w) * HERO_FAR * R.g_hero[h].org.w * R.g_hero[h].chi.w + w * hd;
    if (w == 0.0) f = bd.x;
    return float4(f, ok, w, bd.z);
}

// Ray parameter range inside instance i's local box (empty: x > y)
float2 box_span(InstInfo ii, float3 lo, float3 hi, float3 o, float3 d)
{
    float3 ol = w2o_point(ii, o);
    float3 dl = w2o_vector(ii, d);
    float ta = -1.0e30;
    float tb = 1.0e30;
    for (int k = 0; k < 3; k++)
    {
        if (dl[k] != 0.0)
        {
            float t0 = (lo[k] - ol[k]) / dl[k];
            float t1 = (hi[k] - ol[k]) / dl[k];
            ta = max(ta, min(t0, t1));
            tb = min(tb, max(t0, t1));
        }
        else if (ol[k] < lo[k] || ol[k] > hi[k])
            tb = -1.0e30;
    }
    return float2(ta, tb);
}

float3x3 inverse3(float3x3 m)
{
    float3 a = m[0], b = m[1], c = m[2];
    float3 r0 = cross(b, c);
    float3 r1 = cross(c, a);
    float3 r2 = cross(a, b);
    float det = dot(a, r0);
    // inverse = transpose(cofactors) / det; columns r0, r1, r2
    return float3x3(r0.x, r1.x, r2.x, r0.y, r1.y, r2.y, r0.z, r1.z, r2.z) * (1.0 / det);
}

// A hit on a hero's band at x: g = central differences of the blended distance (k = 0..2: f(x + e_k) - f(x - e_k)),
// bl = blended at x. Tiles from the hero where w >= 0.5, else from the plain surface below (C1: single-surface picks
// switch at 0.5)
FieldHit blend_hit(FieldHit fh, int h, float3 x, float t, float3 d, float3 g, float4 bl)
{
    int s = h;
    if (bl.z < 0.5 && bl.w >= 0.0) s = int(bl.w);
    int b = -1;
    for (int k = 0; k < 2; k++)  // no level-0 brick of that surface here: the other one's
    {
        if (k == 1)
        {
            if (s == h && bl.w >= 0.0) s = int(bl.w);
            else s = h;
        }
        b = l0_brick(s, x);
        if (b >= 0) break;
    }
    if (b < 0) return fh;
    InstInfo ii = inst_at(s);
    float3 pl = w2o_point(ii, x);
    float c = R.g_store[ii.store].cell;
    float3 n = length(g) == 0.0 ? -normalize(d) : normalize(g);
    fh.t = t;
    fh.inst = s;
    fh.normal = n;
    fh.ng = n;
    fh.b = b;
    fh.p = clamp((pl - R.g_blo[b].xyz) / c, 0.0, 8.0);
    // local normal: world normals map to local by the transpose of local-to-world's linear part
    float3x3 w2o = float3x3(ii.w2o0.xyz, ii.w2o1.xyz, ii.w2o2.xyz);
    float3x3 a = inverse3(w2o);
    fh.nl = normalize(mul(transpose(a), n));
    return fh;
}

// First sign change of the blended distance over (a, b): bounded steps, then 24 bisection steps, then the gradient
// at the root. One state machine with ONE blended() call site (the driver inlines every call site).
FieldHit band_march(FieldHit fh, int h, float3 o, float3 d, float a, float b)
{
    b = min(b, fh.t);
    if (b <= a) return fh;
    float sc = R.g_hero[h].org.w * R.g_hero[h].chi.w;
    float mn = 0.25 * sc;
    float mx = HERO_FAR * sc;
    float e = 0.5 * sc;
    int phase = 0;  // 0 first sample, 1 march, 2 bisect, 3 gradient samples
    int it = 0;
    float t0 = a;
    float t1 = a;
    float4 f0 = float4(0.0);
    float lo = 0.0, hi = 0.0, flo = 0.0, tt = 0.0;
    float3 g = float3(0.0);
    float4 bl = float4(0.0);
    for (int step = 0; step < HERO_STEPS + 24 + 8; step++)
    {
        float3 x;
        if (phase <= 1) x = o + d * t1;
        else if (phase == 2) x = o + d * (0.5 * (lo + hi));
        else
        {
            x = o + d * tt;
            int k = it >> 1;
            if (k < 3) x[k] += (it & 1) == 0 ? e : -e;
        }
        float4 f = blended(h, x);
        if (phase == 0)
        {
            f0 = f;
            phase = 1;
        }
        else if (phase == 1)
        {
            if (f0.y > 0.0 && f.y > 0.0 && (f0.x < 0.0) != (f.x < 0.0))
            {
                lo = t0;
                hi = t1;
                flo = f0.x;
                phase = 2;
                it = 0;
                continue;
            }
            t0 = t1;
            f0 = f;
            it++;
        }
        else if (phase == 2)
        {
            if ((f.x < 0.0) == (flo < 0.0))
            {
                lo = 0.5 * (lo + hi);
                flo = f.x;
            }
            else
                hi = 0.5 * (lo + hi);
            it++;
            if (it == 24)
            {
                tt = 0.5 * (lo + hi);
                phase = 3;
                it = 0;
            }
            continue;
        }
        else
        {
            int k = it >> 1;
            if (k < 3)
                g[k] += (it & 1) == 0 ? f.x : -f.x;
            else
                return blend_hit(fh, h, o + d * tt, tt, d, g, f);
            it++;
            continue;
        }
        // march: next sample
        if (t0 >= b || it >= HERO_STEPS) break;
        t1 = min(t0 + clamp(0.9 * abs(f0.x), mn, mx), b);
    }
    return fh;
}

// The heroes' cover-box spans along a ray, sorted by entry (what plain instances skip)
struct HeroSpans
{
    float a[MAX_HEROES];
    float b[MAX_HEROES];
    int n;
};

HeroSpans hero_spans(float3 o, float3 d, float tmin, float tmax)
{
    HeroSpans hs;
    hs.n = 0;
    for (int k = 0; k < MAX_HEROES; k++)
    {
        hs.a[k] = 1.0e30;
        hs.b[k] = 1.0e30;
    }
    for (int k = 0; k < min(R.g_n_hero, MAX_HEROES); k++)
    {
        int h = R.g_heroes[k];
        float2 sp = box_span(inst_at(h), R.g_hero[h].clo.xyz, R.g_hero[h].chi.xyz, o, d);
        if (sp.x < sp.y && sp.y > tmin && sp.x < tmax)
        {
            int j = hs.n;  // insertion by entry
            for (int s = 0; s < MAX_HEROES; s++)
            {
                if (j > 0 && hs.a[j - 1] > sp.x)
                {
                    hs.a[j] = hs.a[j - 1];
                    hs.b[j] = hs.b[j - 1];
                    j -= 1;
                }
            }
            hs.a[j] = sp.x;
            hs.b[j] = sp.y;
            hs.n += 1;
        }
    }
    return hs;
}

// brick_candidate on the parts of the ray outside every hero's cover box (a plain instance with heroes about)
BrickHit brick_candidate_cut(int inst, uint prim, float3 ol, float3 dl, float tmin, float tmax, HeroSpans hs, out int b)
{
    float s0 = tmin;
    b = -1;
    for (int k = 0; k <= hs.n; k++)
    {
        float e = k < hs.n ? hs.a[k] : tmax;
        e = min(e, tmax);
        if (e > s0)
        {
            BrickHit h = brick_candidate(inst, prim, ol, dl, s0, e, b);
            if (h.t >= 0.0) return h;
        }
        if (k < hs.n) s0 = max(s0, hs.b[k]);
        if (s0 >= tmax) break;
    }
    return brick_none();
}

// --- FR9: posed bodies through shell maps (orrunrender.shell is the CPU reference, field_gpu._shell the Warp one) ---
// A shell is the skin sheet extruded into prisms cut into tets; a posed tet maps to its rest shape affinely, so the
// ray's piece inside it is a straight ray in rest world with the same t. The posed tets are procedural AABBs (one
// BLAS a shell, R.g_shell_tlas); each candidate tet walks its shell's rest-world instances (MASK_SHELL in g_tlas)
// on the clipped rest ray. Hardware order is not nearest-first, so every tet commits its hit and later tets past
// it are culled. Normals map by the transpose of posed -> rest: the tet's own for ng (the surface actually hit),
// the barycentric blend of its vertices' maps for the shading normal and normal tiles (no tet facets in shading).
static const float TET_EPS = 1.0e-5;  // each tet's span is widened by this share of the ray's length in it

// a shell vertex where it is at the path's moment (motion blur: g_sv_x w > 0 = its keys' row + 1 in g_sv_mo)
float3 sv_at(int v)
{
    float4 x = R.g_sv_x[v];
    if (x.w <= 0.0) return x.xyz;
    int row = (int(x.w) - 1) * MO_KEYS;
    float f = clamp(g_time, 0.0, 1.0) * float(MO_KEYS - 1);
    int k = min(int(f), MO_KEYS - 2);
    return lerp(R.g_sv_mo[row + k].xyz, R.g_sv_mo[row + k + 1].xyz, f - float(k));
}

float3x3 tet_map(int tet, out float3 b)
{
    int4 tv = R.g_tet_v[tet];
    if (R.g_sv_x[tv.x].w > 0.0)  // a moving shell: the tet's posed -> rest map at the path's moment (shell.tet_maps)
    {
        float3 pa = sv_at(tv.x);
        float3 ra = R.g_sv_rest[tv.x].xyz;
        float3 p1 = sv_at(tv.y) - pa, p2 = sv_at(tv.z) - pa, p3 = sv_at(tv.w) - pa;
        float3 q1 = R.g_sv_rest[tv.y].xyz - ra, q2 = R.g_sv_rest[tv.z].xyz - ra, q3 = R.g_sv_rest[tv.w].xyz - ra;
        float3x3 pm = float3x3(float3(p1.x, p2.x, p3.x), float3(p1.y, p2.y, p3.y), float3(p1.z, p2.z, p3.z));
        float3x3 rm = float3x3(float3(q1.x, q2.x, q3.x), float3(q1.y, q2.y, q3.y), float3(q1.z, q2.z, q3.z));
        float3x3 am = mul(rm, mo_inverse3(pm));
        b = ra - mul(am, pa);
        return am;
    }
    float4 r0 = R.g_tet_m[3 * tet];
    float4 r1 = R.g_tet_m[3 * tet + 1];
    float4 r2 = R.g_tet_m[3 * tet + 2];
    b = float3(r0.w, r1.w, r2.w);
    return float3x3(r0.xyz, r1.xyz, r2.xyz);
}

// The ray parameter range of o + t d inside posed tet `tet` (empty: x >= y).
float2 tet_span(int tet, float3 o, float3 d)
{
    int4 tv = R.g_tet_v[tet];
    float3 p[4] = { sv_at(tv.x), sv_at(tv.y), sv_at(tv.z), sv_at(tv.w) };
    float ta = -1.0e30;
    float tb = 1.0e30;
    float3 c = (p[0] + p[1] + p[2] + p[3]) * 0.25;
    for (int k = 0; k < 4; k++)
    {
        float3 a = p[(k + 1) % 4];
        float3 bb = p[(k + 2) % 4];
        float3 e = p[(k + 3) % 4];
        float3 n = cross(bb - a, e - a);
        if (dot(n, c - a) > 0.0) n = -n;
        float den = dot(n, d);
        float num = dot(n, a - o);
        if (den == 0.0)
        {
            if (num < 0.0) tb = -1.0e30;
        }
        else if (den < 0.0)
            ta = max(ta, num / den);
        else
            tb = min(tb, num / den);
    }
    float w = TET_EPS * max(tb - ta, 0.0) + 1.0e-7 * max(abs(ta), abs(tb));
    return float2(ta - w, tb + w);
}

float3x3 inverse3(float3x3 m, out float det)
{
    float3 c0 = cross(m[1], m[2]);
    float3 c1 = cross(m[2], m[0]);
    float3 c2 = cross(m[0], m[1]);
    det = dot(m[0], c0);
    return transpose(float3x3(c0, c1, c2)) / det;
}

// Barycentrics of world x in posed tet `tet`.
float4 shell_bary(int tet, float3 x)
{
    int4 tv = R.g_tet_v[tet];
    float3 a = sv_at(tv.x);
    float3 e1 = sv_at(tv.y) - a;
    float3 e2 = sv_at(tv.z) - a;
    float3 e3 = sv_at(tv.w) - a;
    float3x3 m = float3x3(float3(e1.x, e2.x, e3.x), float3(e1.y, e2.y, e3.y), float3(e1.z, e2.z, e3.z));
    float det;
    float3x3 mi = inverse3(m, det);
    if (det == 0.0) return float4(0.25);
    float3 w = mul(mi, x - a);
    return float4(1.0 - w.x - w.y - w.z, w.x, w.y, w.z);
}

float3x3 sv_map(int v) { return float3x3(R.g_sv_a[3 * v].xyz, R.g_sv_a[3 * v + 1].xyz, R.g_sv_a[3 * v + 2].xyz); }

// The blended posed -> rest linear map at world x in tet `tet` (vertex maps by barycentrics).
float3x3 shell_blend(int tet, float3 x)
{
    int4 tv = R.g_tet_v[tet];
    float4 w = shell_bary(tet, x);
    return sv_map(tv.x) * w.x + sv_map(tv.y) * w.y + sv_map(tv.z) * w.z + sv_map(tv.w) * w.w;
}

// Where world x (in tet `tet` now) was at the previous frame (prev = 1) or will be at the next (0): motion vectors.
float3 shell_moved(int tet, float3 x, int prev)
{
    int4 tv = R.g_tet_v[tet];
    float4 w = shell_bary(tet, x);
    if (prev == 1)
        return R.g_sv_prev[tv.x].xyz * w.x + R.g_sv_prev[tv.y].xyz * w.y + R.g_sv_prev[tv.z].xyz * w.z + R.g_sv_prev[tv.w].xyz * w.w;
    return R.g_sv_next[tv.x].xyz * w.x + R.g_sv_next[tv.y].xyz * w.y + R.g_sv_next[tv.z].xyz * w.z + R.g_sv_next[tv.w].xyz * w.w;
}

float3 unit_or(float3 v, float3 d) { return length(v) > 0.0 ? normalize(v) : -normalize(d); }

// One posed tet over (ta, tb): shell s's instances walked on the rest-world ray from the tet's entry.
FieldHit shell_tet(int s, int tet, float3 o, float3 d, float ta, float tb)
{
    float3 bt;
    float3x3 a = tet_map(tet, bt);
    float3 rd = mul(a, d);
    float3 ro = mul(a, o + d * ta) + bt;
    FieldHit sub = field_plain(ro, rd, 0.0, tb - ta, MASK_SHELL, s);
    if (sub.inst < 0) return sub;
    sub.t = sub.t + ta;
    float3 x = o + d * sub.t;
    float3x3 ab = transpose(shell_blend(tet, x));
    sub.normal = unit_or(mul(ab, sub.normal), d);
    sub.ng = unit_or(mul(transpose(a), sub.ng), d);
    sub.nm = mul(ab, sub.nm);
    sub.tet = tet;
    return sub;
}

// A shell drawn on its sheet (R.g_sh_on): `tet` stands on one of the sheet's triangles, its first three vertices in rising
// order. The edge tests take each edge the same way round for both triangles beside it, so no ray slips between them.
// Returns t (-1: missed) and the corners' weights.
float sheet_cross(int tet, float3 o, float3 d, float tmin, float tmax, out float3 w)
{
    int4 tv = R.g_tet_v[tet];
    float3 a = sv_at(tv.x) - o, b = sv_at(tv.y) - o, c = sv_at(tv.z) - o;
    w = float3(dot(cross(b, c), d), -dot(cross(a, c), d), dot(cross(a, b), d));
    bool inside = (w.x >= 0.0 && w.y >= 0.0 && w.z >= 0.0) || (w.x <= 0.0 && w.y <= 0.0 && w.z <= 0.0);
    float s = w.x + w.y + w.z;
    if (!inside || s == 0.0) return -1.0;
    w /= s;
    float3 n = cross(b - a, c - a);
    float den = dot(n, d);
    if (den == 0.0) return -1.0;
    float t = dot(n, a) / den;
    return t > tmin && t < tmax ? t : -1.0;
}

// The hit there: shape from the posed triangle, everything the pictures say from the store's tiles at the rest point.
FieldHit sheet_hit(int s, int tet, float3 d, float t, float3 w)
{
    int4 tv = R.g_tet_v[tet];
    int up = tv.w - tv.x;  // a sheet vertex's copy in the outer layer
    float3 ra = R.g_sv_rest[tv.x].xyz, rb = R.g_sv_rest[tv.y].xyz, rc = R.g_sv_rest[tv.z].xyz;
    float3 rn = normalize(R.g_sv_rest[tv.x + up].xyz - ra) * w.x + normalize(R.g_sv_rest[tv.y + up].xyz - rb) * w.y
              + normalize(R.g_sv_rest[tv.z + up].xyz - rc) * w.z;
    float3 a = sv_at(tv.x), b = sv_at(tv.y), c = sv_at(tv.z);
    float3 n = normalize(sv_at(tv.x + up) - a) * w.x + normalize(sv_at(tv.y + up) - b) * w.y
             + normalize(sv_at(tv.z + up) - c) * w.z;
    float3 g = cross(b - a, c - a);
    if (dot(cross(rb - ra, rc - ra), rn) < 0.0) g = -g;
    FieldHit fh = field_miss(t);
    fh.inst = R.g_sh_on[s] - 1;
    InstInfo ii = inst_at(fh.inst);
    fh.ng = unit_or(g, d);
    fh.normal = dot(n, fh.ng) > 0.0 ? normalize(n) : fh.ng;
    fh.nm = mul(transpose(sv_map(tv.x) * w.x + sv_map(tv.y) * w.y + sv_map(tv.z) * w.z), inst_normal_matrix(ii));
    float4 r = float4(ra * w.x + rb * w.y + rc * w.z, 1.0);
    float3 pl = float3(dot(ii.w2o0, r), dot(ii.w2o1, r), dot(ii.w2o2, r));
    // local normal of a rest-world normal: the transpose of local -> world, which is a rotation and one scale here
    float3 nl = float3(dot(ii.w2o0.xyz, rn), dot(ii.w2o1.xyz, rn), dot(ii.w2o2.xyz, rn));
    fh.nl = length(nl) > 0.0 ? normalize(nl) : float3(0.0, 0.0, 1.0);
    fh.b = level0_row(R.g_store[ii.store].base, pl);
    if (fh.b >= 0) fh.p = clamp((pl - R.g_blo[fh.b].xyz) / R.g_store[ii.store].cell, 0.0, 8.0);
    fh.tet = tet;
    return fh;
}

FieldHit shell_trace(FieldHit fh, float3 o, float3 d, float tmin)
{
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = fh.t;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_shell_tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            int s = int(q.CandidateInstanceIndex());
            int tet = R.g_sh_tet0[s] + int(q.CandidatePrimitiveIndex());
            if (R.g_sh_on[s] > 0)
            {
                float3 w;
                float t = sheet_cross(tet, o, d, tmin, fh.t, w);
                if (t > 0.0)
                {
                    fh = sheet_hit(s, tet, d, t, w);
                    q.CommitProceduralPrimitiveHit(t);
                }
                continue;
            }
            float2 sp = tet_span(tet, o, d);
            float ta = max(sp.x, tmin);
            float tb = min(sp.y, fh.t);
            if (ta < tb)
            {
                FieldHit sub = shell_tet(s, tet, o, d, ta, tb);
                if (sub.inst >= 0 && sub.t < fh.t)
                {
                    fh = sub;
                    q.CommitProceduralPrimitiveHit(fh.t);
                }
            }
        }
    }
    return fh;
}

bool shell_occluded(float3 o, float3 d, float tmin, float tmax)
{
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_shell_tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            int s = int(q.CandidateInstanceIndex());
            int tet = R.g_sh_tet0[s] + int(q.CandidatePrimitiveIndex());
            if (R.g_sh_on[s] > 0)
            {
                float3 w;
                if (sheet_cross(tet, o, d, tmin, tmax, w) > 0.0) return true;
                continue;
            }
            float2 sp = tet_span(tet, o, d);
            float ta = max(sp.x, tmin);
            float tb = min(sp.y, tmax);
            if (ta < tb)
            {
                float3 bt;
                float3x3 a = tet_map(tet, bt);
                if (field_plain_occluded(mul(a, o + d * ta) + bt, mul(a, d), 0.0, tb - ta, MASK_SHELL, s)) return true;
            }
        }
    }
    return false;
}
