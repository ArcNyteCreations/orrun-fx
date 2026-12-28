// SPDX-License-Identifier: GPL-3.0-or-later
// Reading the unified field's bricks (docs/BRICK_LAYOUT.md), written once for every Slang reader: the page-table
// walk, sharp-edge records, the apron trilinear read and its gradient, and the sharp-edge planes' distance. The
// functions are generic over where the arrays live (IBricks): the sims (orrunfx.simkit, buffer addresses)
// implement it today; field.slang's copies of these functions (same code over the renderer's parameter block R)
// can call them through a wrapper of R.
module brick_read;

public static const uint BR_NONE = 0xFFFFFFFFu;
public static const int BR_APRON = 9;
public static const int BR_APRON3 = 729;

public struct BrickStoreInfo
{
    public float cell;      // level-0 cell (local units)
    public int base;        // first level-0 row in the shared brick arrays
    public int levels;      // page table: L
    public int top_base;    // first entry of its top grid in ix_top
    public int4 top0;       // xyz: top grid's first brick
    public int4 dims;       // xyz: top grid size
    public int4 pad;
};

public interface IBricks
{
    BrickStoreInfo store(int s);
    uint ix_top(int i);
    uint ix_child(int i);
    int store_child(int i);     // per store 8: child row base of levels 1..8
    float apron(int i);         // corner distance in cells, 729 per brick row, x fastest
    uint ix_slot(int b);        // per level-0 brick row: edge slot or BR_NONE
    uint ix_bits(int i);        // 16 words a slot
    uint ix_first(int slot);    // first record of a slot
    int edge_head(int e);       // count | concave << 2 | saddle << 3
    float4 edge_plane(int i);   // 3 per record: unit normal, offset in cells
};

// (store-local row or -1, level the walk ended at). No returns inside the loop: Slang 2026.x's optimiser
// miscompiled the early-return form once inlined (garbage rows on lavapipe).
public int2 ix_find<D : IBricks>(D d, int s, int level, int3 c)
{
    BrickStoreInfo st = d.store(s);
    int t = st.levels - 1;
    int3 r = (c >> (t - level)) - st.top0.xyz;
    int row = -1;
    int at = st.levels;
    if (all(r >= 0) && all(r < st.dims.xyz))
    {
        uint top = d.ix_top(st.top_base + (r.z * st.dims.y + r.y) * st.dims.x + r.x);
        if (top != BR_NONE)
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
        uint nxt = d.ix_child((d.store_child(s * 8 + m - 1) + row) * 8 + k);
        if (nxt == BR_NONE)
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

// (store-local row, level) of the finest brick holding level-`level` brick c: where c's own brick is absent,
// its nearest coarser ancestor (the sims read the next coarser level there, as BrickStore.sample_sdf does).
// (-1, levels) where no level has one. Same no-return-in-loop form as ix_find.
public int2 ix_find_deepest<D : IBricks>(D d, int s, int level, int3 c)
{
    BrickStoreInfo st = d.store(s);
    int t = st.levels - 1;
    int3 r = (c >> (t - level)) - st.top0.xyz;
    int row = -1;
    int at = st.levels;
    if (all(r >= 0) && all(r < st.dims.xyz))
    {
        uint top = d.ix_top(st.top_base + (r.z * st.dims.y + r.y) * st.dims.x + r.x);
        if (top != BR_NONE)
        {
            row = int(top);
            at = t;
        }
    }
    bool walking = row >= 0;
    int m = t;
    while (walking && m > level)
    {
        int sh = m - 1 - level;
        int k = ((c.x >> sh) & 1) | (((c.y >> sh) & 1) << 1) | (((c.z >> sh) & 1) << 2);
        uint nxt = d.ix_child((d.store_child(s * 8 + m - 1) + row) * 8 + k);
        if (nxt == BR_NONE)
            walking = false;
        else
        {
            row = int(nxt);
            at = m - 1;
        }
        m -= 1;
    }
    return int2(row, at);
}

public int ix_edge_record<D : IBricks>(D d, int b, int j)
{
    uint s = d.ix_slot(b);
    if (s == BR_NONE) return -1;
    uint w = d.ix_bits(int(s) * 16 + (j >> 5));
    if (((w >> uint(j & 31)) & 1u) == 0u) return -1;
    int below = countbits(w & ((1u << uint(j & 31)) - 1u));
    for (int q = 0; q < (j >> 5); ++q) below += countbits(d.ix_bits(int(s) * 16 + q));
    return int(d.ix_first(int(s))) + below;
}

public float br_tri(float c000, float c100, float c010, float c110, float c001, float c101, float c011, float c111,
                    float3 w)
{
    float x = w.x, y = w.y, z = w.z;
    float c00 = c000 * (1.0 - x) + c100 * x;
    float c10 = c010 * (1.0 - x) + c110 * x;
    float c01 = c001 * (1.0 - x) + c101 * x;
    float c11 = c011 * (1.0 - x) + c111 * x;
    return (c00 * (1.0 - y) + c10 * y) * (1.0 - z) + (c01 * (1.0 - y) + c11 * y) * z;
}

float corner<D : IBricks>(D d, int base, int x, int y, int z) { return d.apron(base + x + BR_APRON * y + BR_APRON * BR_APRON * z); }

// trilinear distance (cells) at brick-cell coords p of brick row b (clamped into the brick)
public float sample_brick<D : IBricks>(D d, int b, float3 p)
{
    int base = b * BR_APRON3;
    float3 q = clamp(p, 0.0, 8.0);
    int ix = min(int(floor(q.x)), 7);
    int iy = min(int(floor(q.y)), 7);
    int iz = min(int(floor(q.z)), 7);
    float3 w = q - float3(ix, iy, iz);
    return br_tri(corner(d, base, ix, iy, iz), corner(d, base, ix + 1, iy, iz), corner(d, base, ix, iy + 1, iz),
                  corner(d, base, ix + 1, iy + 1, iz), corner(d, base, ix, iy, iz + 1), corner(d, base, ix + 1, iy, iz + 1),
                  corner(d, base, ix, iy + 1, iz + 1), corner(d, base, ix + 1, iy + 1, iz + 1), w);
}

// gradient (cells / cell) of the trilinear read in cell (cx, cy, cz) at weights w
public float3 cell_gradient<D : IBricks>(D d, int b, int cx, int cy, int cz, float3 w)
{
    int base = b * BR_APRON3;
    float c000 = corner(d, base, cx, cy, cz), c100 = corner(d, base, cx + 1, cy, cz);
    float c010 = corner(d, base, cx, cy + 1, cz), c110 = corner(d, base, cx + 1, cy + 1, cz);
    float c001 = corner(d, base, cx, cy, cz + 1), c101 = corner(d, base, cx + 1, cy, cz + 1);
    float c011 = corner(d, base, cx, cy + 1, cz + 1), c111 = corner(d, base, cx + 1, cy + 1, cz + 1);
    float x = w.x, y = w.y, z = w.z;
    float gx = (c100 - c000) * (1.0 - y) * (1.0 - z) + (c110 - c010) * y * (1.0 - z) + (c101 - c001) * (1.0 - y) * z
               + (c111 - c011) * y * z;
    float gy = (c010 - c000) * (1.0 - x) * (1.0 - z) + (c110 - c100) * x * (1.0 - z) + (c011 - c001) * (1.0 - x) * z
               + (c111 - c101) * x * z;
    float gz = (c001 - c000) * (1.0 - x) * (1.0 - y) + (c101 - c100) * x * (1.0 - y) + (c011 - c010) * (1.0 - x) * y
               + (c111 - c110) * x * y;
    return float3(gx, gy, gz);
}

// --- sharp-edge cells (FR3) ------------------------------------------------------------------------------------
float plane_at<D : IBricks>(D d, int e, int k, float3 rel)
{
    float4 pl = d.edge_plane(3 * e + k);
    return dot(pl.xyz, rel) - pl.w;
}

float3 pn<D : IBricks>(D d, int e, int k) { return d.edge_plane(3 * e + k).xyz; }

// (max or min of the record's planes, which plane) at rel (cells, from the cell centre)
public float2 edge_planes_value<D : IBricks>(D d, int e, float3 rel)
{
    int h = d.edge_head(e);
    int cnt = max(h & 3, 1);
    int concave = (h >> 2) & 1;
    float best = plane_at(d, e, 0, rel);
    int kb = 0;
    if ((h & 8) != 0)  // a saddle corner: plane 0 against the other two, which combine the other way
    {
        float v = plane_at(d, e, 1, rel);
        float v2 = plane_at(d, e, 2, rel);
        int k = 1;
        if ((concave == 1 && v2 > v) || (concave == 0 && v2 < v)) { v = v2; k = 2; }
        if ((concave == 1 && v < best) || (concave == 0 && v > best)) { best = v; kb = k; }
        return float2(best, float(kb));
    }
    for (int k = 1; k < 3; k++)
    {
        if (k < cnt)
        {
            float v = plane_at(d, e, k, rel);
            if ((concave == 1 && v < best) || (concave == 0 && v > best)) { best = v; kb = k; }
        }
    }
    return float2(best, float(kb));
}

// off the planes' solid: the distance to its nearest face, edge line or corner (bricks.edge_distance)
public float solid_distance<D : IBricks>(D d, int e, int cnt, float3 rel, float sg)
{
    float3 ev = float3(0.0);
    for (int k = 0; k < 3; k++)
        if (k < cnt) ev[k] = sg * plane_at(d, e, k, rel);
    float best = 1.0e30;
    for (int k = 0; k < 3; k++)
    {
        if (k < cnt && ev[k] > 0.0)
        {
            int ok = 1;
            for (int j = 0; j < 3; j++)
                if (j != k && j < cnt && ev[j] - ev[k] * dot(pn(d, e, j), pn(d, e, k)) > 1.0e-6) ok = 0;
            if (ok == 1) best = min(best, ev[k]);
        }
    }
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            if (i < j && j < cnt)
            {
                float c = dot(pn(d, e, i), pn(d, e, j));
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
                                && ev[k] - a * dot(pn(d, e, i), pn(d, e, k)) - b * dot(pn(d, e, j), pn(d, e, k)) > 1.0e-6)
                                ok = 0;
                        if (ok == 1) best = min(best, sqrt(max(a * ev[i] + b * ev[j], 0.0)));
                    }
                }
            }
        }
    }
    if (best >= 1.0e30 && cnt == 3)
    {
        float3 r0 = pn(d, e, 0), r1 = pn(d, e, 1), r2 = pn(d, e, 2);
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
float saddle_distance<D : IBricks>(D d, int e, float3 rel, float sg)
{
    float3 v = sg * float3(plane_at(d, e, 0, rel), plane_at(d, e, 1, rel), plane_at(d, e, 2, rel));
    float3 n0 = pn(d, e, 0), n1 = pn(d, e, 1), n2 = pn(d, e, 2);
    if (max(v.x, min(v.y, v.z)) > 0.0)
        return sg * min(wedge_distance(v.x, v.y, dot(n0, n1)), wedge_distance(v.x, v.z, dot(n0, n2)));
    return sg * max(v.x, -wedge_distance(-v.y, -v.z, dot(n1, n2)));
}

// (distance in cells, active plane) of edge record e at rel
public float2 edge_value<D : IBricks>(D d, int e, float3 rel)
{
    int h = d.edge_head(e);
    int cnt = max(h & 3, 1);
    int concave = (h >> 2) & 1;
    float2 pv = edge_planes_value(d, e, rel);
    if ((h & 8) != 0) return float2(saddle_distance(d, e, rel, concave == 1 ? -1.0 : 1.0), pv.y);
    if ((pv.x > 0.0) == (concave == 1)) return pv;
    float sg = concave == 1 ? -1.0 : 1.0;
    return float2(sg * solid_distance(d, e, cnt, rel, sg), pv.y);
}

// (distance in cells, 1 if a sharp-edge cell answered) at brick-cell coords p of level-0 brick row b
public float2 sample_brick_ef<D : IBricks>(D d, int b, float3 p)
{
    if (d.ix_slot(b) != BR_NONE)
    {
        float3 q = clamp(p, 0.0, 8.0);
        int ix = min(int(floor(q.x)), 7);
        int iy = min(int(floor(q.y)), 7);
        int iz = min(int(floor(q.z)), 7);
        int e = ix_edge_record(d, b, ix + 8 * iy + 64 * iz);
        if (e >= 0) return float2(edge_value(d, e, q - float3(float(ix) + 0.5, float(iy) + 0.5, float(iz) + 0.5)).x, 1.0);
    }
    return float2(sample_brick(d, b, p), 0.0);
}
