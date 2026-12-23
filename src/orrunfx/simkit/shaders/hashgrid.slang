// SPDX-License-Identifier: GPL-3.0-or-later
// Warp's hash grid (warp/native/hashgrid.h, Apache-2.0, NVIDIA) for the sims: same cell hashing (cells wrap
// modulo dim), same query box and visit order (x fastest, then y, then z; points of a cell in index order).
// Built by hashgrid_build.slang through simkit.prims.HashGrid; queried from any sim kernel:
//     HashGridQuery q = hash_grid_query(grid, p, radius);
//     int j;
//     while (q.next(j)) { ... }
module hashgrid;

public struct HashGrid
{
    public int* cell_starts;  // dim_x * dim_y * dim_z
    public int* cell_ends;
    public int* point_ids;    // sorted by cell
    public int dim_x, dim_y, dim_z;
    public float cell_width_inv;
};

public int cell_coord(float v)
{
    float c = floor(v);
    if (c >= 2147483648.0) return 2147483646;
    if (c >= -2147483648.0) return int(c);
    if (c < -2147483648.0) return int(0x80000000u);
    return 0;  // NaN
}

// a modulo n, 0 or more. (Vulkan leaves % of a negative number undefined; NVIDIA cards take it as unsigned)
int wrapped(int a, int n) { return a >= 0 ? a % n : n - 1 - (~a) % n; }

public int hash_grid_index(HashGrid g, int x, int y, int z)
{
    int cx = wrapped(x, g.dim_x), cy = wrapped(y, g.dim_y), cz = wrapped(z, g.dim_z);
    return cz * (g.dim_x * g.dim_y) + cy * g.dim_x + cx;
}

public int hash_grid_index(HashGrid g, float3 p)
{
    return hash_grid_index(g, cell_coord(p.x * g.cell_width_inv), cell_coord(p.y * g.cell_width_inv),
                           cell_coord(p.z * g.cell_width_inv));
}

int query_end(int start, int end, int dim) { return int64_t(end) - int64_t(start) >= int64_t(dim) ? start + (dim - 1) : end; }

public struct HashGridQuery
{
    HashGrid g;
    int3 lo, hi, c;
    int at, stop;

    [mutating] void set_cell()
    {
        int cell = hash_grid_index(g, c.x, c.y, c.z);
        at = g.cell_starts[cell];
        stop = g.cell_ends[cell];
    }

    // written without returns inside the loop: lavapipe crashes on loops left by return from diverged lanes
    public [mutating] bool next(out int index)
    {
        index = -1;
        bool found = false;
        bool done = false;
        while (!found && !done)
        {
            if (at < stop)
            {
                index = g.point_ids[at];
                at += 1;
                found = true;
            }
            else
            {
                c.x += 1;
                if (c.x > hi.x) { c.x = lo.x; c.y += 1; }
                if (c.y > hi.y) { c.y = lo.y; c.z += 1; }
                if (c.z > hi.z) done = true;
                else set_cell();
            }
        }
        return found;
    }
};

public HashGridQuery hash_grid_query(HashGrid g, float3 pos, float radius)
{
    HashGridQuery q;
    q.g = g;
    float inv = g.cell_width_inv;
    q.lo = int3(cell_coord((pos.x - radius) * inv), cell_coord((pos.y - radius) * inv), cell_coord((pos.z - radius) * inv));
    q.hi = int3(query_end(q.lo.x, cell_coord((pos.x + radius) * inv), g.dim_x),
                query_end(q.lo.y, cell_coord((pos.y + radius) * inv), g.dim_y),
                query_end(q.lo.z, cell_coord((pos.z + radius) * inv), g.dim_z));
    q.c = q.lo;
    q.set_cell();
    return q;
}
