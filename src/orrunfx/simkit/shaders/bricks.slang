// SPDX-License-Identifier: GPL-3.0-or-later
// The unified field's bricks for the sims (replaces wp.Volume colliders): the renderer's brick reading
// (orrunrender/slang/brick_read.slang, one copy for every Slang reader) over buffer addresses, with every
// level's aprons stored (float cells), so a point whose level-0 brick is absent reads the next coarser level,
// as BrickStore.sample_sdf does. Packed by simkit.bricks.SimBricks; read from any sim kernel:
//     float4 dg = brick_query(*pc.bricks, store, p_local);   // (distance, gradient xyz), local units
module bricks;
import brick_read;

public struct BrickArrays
{
    public BrickStoreInfo* stores;
    public uint* top;
    public uint* child;
    public int* store_child;    // per store 8
    public float* apron;        // 729 floats per brick row (every level), distance in that level's cells
    public int* level_base;     // per store 9: first apron row of each level
    public float4* origin_far;  // per store: the top grid's first corner xyz, far distance (local units)
    public uint* slot;          // per level-0 row (global): edge slot or BR_NONE
    public uint* bits;
    public uint* first;
    public int* head;
    public float4* plane;
};

struct SimBricks : IBricks
{
    BrickArrays a;
    BrickStoreInfo store(int s) { return a.stores[s]; }
    uint ix_top(int i) { return a.top[i]; }
    uint ix_child(int i) { return a.child[i]; }
    // max: the walk (brick_read.slang) asks for index -1 once it has passed level 0. No lane uses the value, but
    // lavapipe runs a load that is the same for every lane even with no lane left, and -1 can be unmapped memory
    int store_child(int i) { return a.store_child[max(i, 0)]; }
    float apron(int i) { return a.apron[i]; }
    uint ix_slot(int b) { return a.slot[b]; }
    uint ix_bits(int i) { return a.bits[i]; }
    uint ix_first(int slot) { return a.first[slot]; }
    int edge_head(int e) { return a.head[e]; }
    float4 edge_plane(int i) { return a.plane[i]; }
};

// (signed distance, gradient) of store s at local point p, in local units: the trilinear read and its slope;
// in a sharp-edge cell, its planes' distance and that distance's slope.
// Where the store has no brick at any level: (far, 0, 0, 0).
public float4 brick_query(BrickArrays a, int s, float3 p)
{
    SimBricks d = { a };
    BrickStoreInfo st = a.stores[s];
    float4 of = a.origin_far[s];         // xyz: the top grid's first corner (near the data: float32 keeps
    int t = st.levels - 1;               // its precision where the store's own origin is far off)
    int3 k0 = (st.top0.xyz * 8) << t;    // that corner in level-0 cells
    float3 g = (p - of.xyz) / st.cell;   // level-0 cells from it
    int3 c = int3(floor(g)) + k0;
    int2 f = ix_find_deepest(d, s, 0, c >> 3);
    if (f.x < 0) return float4(of.w, 0.0, 0.0, 0.0);
    int lv = f.y;
    float scale = float(1 << lv);
    float3 gl = g / scale;               // level lv cells
    int3 il = int3(floor(gl));
    int3 cl = il + (k0 >> lv);
    int row = a.level_base[s * 9 + lv] + f.x;
    int ix = cl.x & 7, iy = cl.y & 7, iz = cl.z & 7;
    float3 w = gl - float3(il);
    float3 q = float3(ix, iy, iz) + w;
    float3 grad = cell_gradient(d, row, ix, iy, iz, w);  // cells per cell = local units per unit
    float dist = sample_brick(d, row, q);
    if (lv == 0 && d.ix_slot(row) != BR_NONE)
    {
        int e = ix_edge_record(d, row, ix + 8 * iy + 64 * iz);
        if (e >= 0)  // a sharp-edge cell: its planes' distance, and that distance's slope (central differences)
        {
            float3 rel = w - 0.5;
            dist = edge_value(d, e, rel).x;
            const float h = 1.0e-3;
            grad = float3(edge_value(d, e, rel + float3(h, 0, 0)).x - edge_value(d, e, rel - float3(h, 0, 0)).x,
                          edge_value(d, e, rel + float3(0, h, 0)).x - edge_value(d, e, rel - float3(0, h, 0)).x,
                          edge_value(d, e, rel + float3(0, 0, h)).x - edge_value(d, e, rel - float3(0, 0, h)).x)
                   / (2.0 * h);
        }
    }
    return float4(dist * st.cell * scale, grad);
}
