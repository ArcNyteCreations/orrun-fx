// SPDX-License-Identifier: GPL-3.0-or-later
// Building a hashgrid.slang grid (simkit.prims.HashGrid records: clear, keys, radix sort, ranges).
import grid;
import hashgrid;

struct BuildArgs
{
    float* points;      // float3 packed
    uint* keys;         // cell per point (sorted in place with ``ids``)
    uint* ids;
    int* cell_starts;
    int* cell_ends;
    int n;
    int cells;
    int dim_x, dim_y, dim_z;
    float cell_width_inv;
};
[[vk::push_constant]] ConstantBuffer<BuildArgs> b;

HashGrid grid()
{
    HashGrid g;
    g.cell_starts = b.cell_starts;
    g.cell_ends = b.cell_ends;
    g.point_ids = (int*)b.ids;
    g.dim_x = b.dim_x; g.dim_y = b.dim_y; g.dim_z = b.dim_z;
    g.cell_width_inv = b.cell_width_inv;
    return g;
}

[shader("compute")][numthreads(256, 1, 1)]
void hg_clear(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i >= b.cells) return;
    b.cell_starts[i] = 0;
    b.cell_ends[i] = 0;
}

[shader("compute")][numthreads(256, 1, 1)]
void hg_keys(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i >= b.n) return;
    float3 p = float3(b.points[3 * i], b.points[3 * i + 1], b.points[3 * i + 2]);
    b.keys[i] = uint(hash_grid_index(grid(), p));
    b.ids[i] = uint(i);
}

[shader("compute")][numthreads(256, 1, 1)]
void hg_ranges(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 256), 0, 0);
    int i = int(t.x);
    if (i >= b.n) return;
    uint c = b.keys[i];
    if (i == 0 || b.keys[i - 1] != c) b.cell_starts[c] = i;
    if (i == b.n - 1 || b.keys[i + 1] != c) b.cell_ends[c] = i + 1;
}
