// SPDX-License-Identifier: GPL-3.0-or-later
// The unified field as a primitive of the Slang path tracer: Orrun Render's field_gpu.py (FR1 hits and normals,
// FR2/FR3 tiles, FR3 sharp-edge cells) ported line for line, on hardware ray tracing. Each brick store is one
// BLAS of level-0 brick AABBs (procedural primitives); a TLAS holds the instances. Rays are traced with inline
// ray queries (the measurement: about 2x the RT pipeline on bricks).
//
// Brick lookups by coordinate use the shared brick page table of docs/BRICK_LAYOUT.md (top grid, child tables,
// sharp-edge slots) instead of Warp's binary search over Morton keys: ix_find and ix_edge_record below are the
// GLSL reference of that page, in Slang. Every store's arrays sit in shared buffers with per-store bases.

import res;
static const int APRON = 9;
static const int APRON3 = 729;
static const int ROOT_STEPS = 22;
static const float TIE_SLACK = 1.000001;
static const float SMOOTH_H = 0.5;
static const float SMOOTH_H_EDGE = 0.15;
static const float EDGE_COS_LO = 0.9945;
static const float EDGE_COS_HI = 0.9781;
static const uint NONE = 0xFFFFFFFFu;





// page table (docs/BRICK_LAYOUT.md); edge slots and records are global (store bases added)
// sharp-edge records (FR3): header (count | concave << 2), 3 planes (unit normal, offset in cells)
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

float2 edge_value(int e, float3 rel)
{
    int h = R.g_e_head[e];
    int cnt = max(h & 3, 1);
    int concave = (h >> 2) & 1;
    float2 pv = edge_planes_value(e, rel);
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
    float t;
    float3 p;    // brick-cell coords of the hit
    int3 cell;
    int e;       // sharp-edge record of the hit cell (-1: trilinear)
    int k;       // plane active at the hit
};

BrickHit walk_brick(int b, float3 o, float3 d, float tn, float tf)
{
    BrickHit r;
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
                float2 er = edge_root(e, o + d * t - ctr, o + d * t_exit - ctr);
                if (er.x >= 0.0)
                {
                    float3 cf = float3(cx, cy, cz);
                    r.t = t + er.x * (t_exit - t);
                    r.p = cf + clamp(o + d * r.t - cf, 0.0, 1.0);
                    r.cell = int3(cx, cy, cz);
                    r.e = e;
                    r.k = int(er.y);
                    return r;
                }
            }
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
BrickHit brick_candidate(int s, uint prim, float3 ol, float3 dl, float tmin, float tmax, out int b, int level = 0)
{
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
    h.t = -1.0;
    h.p = float3(0.0);
    h.cell = int3(0);
    h.e = -1;
    h.k = 0;
    if (tn < tf) h = walk_brick(b, oc, dc, tn, tf);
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
};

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
    return fh;
}

static const float EPS_MAX = 1.0e-4;

// FR8: within half its offset of the origin, a fine store's own surface is the one the ray left
float inst_tmin(int inst, float tmin)
{
    float e = R.g_inst[inst].eps;
    return e < EPS_MAX ? min(tmin, 0.5 * e) : tmin;
}

// Nearest field crossing in (tmin, tmax) along o + t d.
FieldHit field_trace(float3 o, float3 d, float tmin, float tmax)
{
    FieldHit fh = field_plain(o, d, tmin, tmax, MASK_PLAIN, -1);
    if (R.g_n_shells > 0) fh = shell_trace(fh, o, d, tmin);  // FR9: posed bodies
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
    q.TraceRayInline(R.g_tlas, RAY_FLAG_NONE, lod ? (mask | 0xFCu) : mask, ray);
    int best_lvl = 0;
    BrickHit best;
    best.e = -1;
    best.k = 0;
    best.p = float3(0.0);
    best.cell = int3(0);
    int best_b = -1;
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
            BrickHit h = brick_candidate(R.g_inst[inst].store, q.CandidatePrimitiveIndex(), q.CandidateObjectRayOrigin(),
                                         q.CandidateObjectRayDirection(), ti, fh.t, b, lv);
            if (h.t >= 0.0 && h.t < fh.t)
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
    if (best_b < 0) return fh;
    InstInfo ii = R.g_inst[fh.inst];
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
    }
    fh.normal = to_world(ii, g, d);
    fh.ng = to_world(ii, geo, d);
    fh.nm = inst_normal_matrix(ii);
    fh.b = best_b;
    fh.p = best.p;
    fh.lvl = best_lvl;
    if (best_lvl > 0)
    {
        // FR5: shading, tiles and the light cache read level 0 where it is
        float cl = R.g_store[ii.store].cell * float(1 << best_lvl);
        float3 ploc = R.g_blo[best_b].xyz + best.p * cl;
        int b0 = level0_row(best_b, ploc);
        fh.b = b0;  // -1: no level-0 brick near (shading falls back to the material, no cache entry)
        if (b0 >= 0) fh.p = clamp((ploc - R.g_blo[b0].xyz) / R.g_store[ii.store].cell, 0.0, 8.0);
    }
    float lg = length(g);
    fh.nl = lg > 0.0 ? g / lg : float3(0.0, 0.0, 1.0);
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
    q.TraceRayInline(R.g_tlas, RAY_FLAG_NONE, lod ? (mask | 0xFCu) : mask, ray);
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
            BrickHit h = brick_candidate(R.g_inst[inst].store, q.CandidatePrimitiveIndex(), q.CandidateObjectRayOrigin(),
                                         q.CandidateObjectRayDirection(), ti, tmax, b, lv);
            if (h.t >= 0.0 && h.t < tmax) return true;
        }
    }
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

float3 texel(InstInfo ii, int ch, int t, int i)
{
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

float3 tile_read(InstInfo ii, int ch, int b, int t, int f, float2 uv)
{
    int r = ii.r[ch];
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
    return field_shade_nm(inst, b, p, nl, n_world, inst_normal_matrix(R.g_inst[inst]));
}

// FR9: nm = FieldHit.nm, local normals -> world (a shell's blended map for posed bodies)
FieldShade field_shade_nm(int inst, int b, float3 p, float3 nl, float3 n_world, float3x3 nm)
{
    FieldShade fs;
    fs.ok = 0;
    fs.inst = inst;
    fs.n = n_world;
    fs.fa = 0; fs.ta = -1; fs.ba = -1; fs.ua = float2(0.0);
    fs.fb = 0; fs.tb = -1; fs.bb = -1; fs.ub = float2(0.0);
    fs.wb = 0.0;
    if (inst < 0 || b < 0) return fs;
    InstInfo ii = R.g_inst[inst];
    int4 rr = ii.r;
    if (rr.x + rr.y + rr.z + rr.w == 0) return fs;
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
    if (rr.w > 0)
    {
        float3 v = float3(0.0);
        if (fs.wb < 1.0) v += tile_normal(ii, fs.fa, fs.ba, fs.ta, fs.ua, nl) * (1.0 - fs.wb);
        if (fs.wb > 0.0) v += tile_normal(ii, fs.fb, fs.bb, fs.tb, fs.ub, nl) * fs.wb;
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
    InstInfo ii = R.g_inst[fs.inst];
    if (ii.r.x == 0) return fallback;
    float3 c = float3(0.0);
    if (fs.wb < 1.0) c += rgb_at(ii, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb);
    if (fs.wb > 0.0) c += rgb_at(ii, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb;
    return c;
}

float2 lin_at(InstInfo ii, int ch, int f, int b, int t, float2 uv)
{
    return clamp(tile_read(ii, ch, b, t, f, uv).xy, 0.0, 1.0);
}

float2 shade_roughmetal(FieldShade fs, float rough, float metal)
{
    if (fs.ok == 0) return float2(rough, metal);
    InstInfo ii = R.g_inst[fs.inst];
    if (ii.r.y == 0) return float2(rough, metal);
    float2 v = float2(0.0);
    if (fs.wb < 1.0) v += lin_at(ii, 1, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb);
    if (fs.wb > 0.0) v += lin_at(ii, 1, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb;
    return v;
}

float shade_occlusion(FieldShade fs)
{
    if (fs.ok == 0) return 1.0;
    InstInfo ii = R.g_inst[fs.inst];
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

// --- FR9: posed bodies through shell maps (orrunrender.shell is the CPU reference, field_gpu._shell the Warp one) ---
// A shell is the skin sheet extruded into prisms cut into tets; a posed tet maps to its rest shape affinely, so the
// ray's piece inside it is a straight ray in rest world with the same t. The posed tets are procedural AABBs (one
// BLAS a shell, R.g_shell_tlas); each candidate tet walks its shell's rest-world instances (MASK_SHELL in g_tlas)
// on the clipped rest ray. Hardware order is not nearest-first, so every tet commits its hit and later tets past
// it are culled. Normals map by the transpose of posed -> rest: the tet's own for ng (the surface actually hit),
// the barycentric blend of its vertices' maps for the shading normal and normal tiles (no tet facets in shading).
static const float TET_EPS = 1.0e-5;  // each tet's span is widened by this share of the ray's length in it

float3x3 tet_map(int tet, out float3 b)
{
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
    float3 p[4] = { R.g_sv_x[tv.x].xyz, R.g_sv_x[tv.y].xyz, R.g_sv_x[tv.z].xyz, R.g_sv_x[tv.w].xyz };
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
    float3 a = R.g_sv_x[tv.x].xyz;
    float3 e1 = R.g_sv_x[tv.y].xyz - a;
    float3 e2 = R.g_sv_x[tv.z].xyz - a;
    float3 e3 = R.g_sv_x[tv.w].xyz - a;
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
