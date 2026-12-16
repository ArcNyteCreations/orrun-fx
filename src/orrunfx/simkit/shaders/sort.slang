// SPDX-License-Identifier: GPL-3.0-or-later
// A stable LSD radix sort of (uint key, uint value) pairs for the sims (Warp's radix_sort_pairs).
// Deterministic: integer arithmetic only, fixed tile order, no float or unordered atomics.
// Replay kernels (simkit/vkreplay.py): one push-constant struct each; simkit/prims.py records the passes.
//
// Radix sort, 4 bits a pass (Satish et al. 2009): each 256-key tile sorts itself on the digit with four 1-bit
// splits in groupshared memory (stable) and writes its digit counts digit-major, counts are scanned, then each
// key goes to scanned[digit][tile] + its rank among the tile's keys of that digit.

import groupscan;
import grid;

// --- radix sort ---------------------------------------------------------------------------------------------
struct SortArgs
{
    uint* keys_in;
    uint* vals_in;
    uint* keys_tmp;   // tile-sorted keys/values (between the two kernels)
    uint* vals_tmp;
    uint* counts;     // 16 * tiles, digit-major: counts[d * tiles + t]; scanned in place between the kernels
    uint* starts;     // 16 per tile: first row of each digit in the tile-sorted order
    uint* keys_out;
    uint* vals_out;
    uint* n_ptr;      // the live count, read on the GPU, if use_nptr (else any valid address)
    uint n;
    uint shift;
    uint tiles;
    uint use_nptr;
};
[[vk::push_constant]] ConstantBuffer<SortArgs> so;

groupshared uint g_k[TILE];
groupshared uint g_v[TILE];
groupshared uint g_cnt[16];
groupshared uint g_d[TILE];

uint sort_n()
{
    uint n = so.n;
    if (so.use_nptr != 0u) n = min(so.n_ptr[0], n);  // never a null pointer: lavapipe faults on them
    return n;
}

[shader("compute")][numthreads(256, 1, 1)]
void sort_tiles(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    uint lid = lt.x;
    uint tile = group_flat(gid);
    if (tile >= so.tiles) return;  // a group past the last tile (grid.slang): the whole group leaves together
    uint n = sort_n();
    uint i = tile * TILE + lid;
    bool live = i < n;
    uint key = live ? so.keys_in[i] : 0xFFFFFFFFu;
    uint val = live ? so.vals_in[i] : 0u;
    uint dig = live ? (key >> so.shift) & 15u : 16u;  // dead lanes sort last (digit 16)
    if (lid < 16) g_cnt[lid] = 0;
    // five stable 1-bit splits: the 4-bit digit, then bit 4 (set only for dead lanes, which go last)
    for (uint b = 0; b < 5; b++)
    {
        uint bit = (dig >> b) & 1u;
        uint ones;
        uint before1 = group_scan(lid, bit, ones);
        uint zeros = TILE - ones;
        uint dst = bit != 0u ? zeros + before1 : lid - before1;
        g_k[dst] = key;
        g_v[dst] = val;
        g_d[dst] = dig;
        GroupMemoryBarrierWithGroupSync();
        key = g_k[lid];
        val = g_v[lid];
        dig = g_d[lid];
        GroupMemoryBarrierWithGroupSync();
    }
    if (dig < 16u) InterlockedAdd(g_cnt[dig], 1u);  // integer: order-independent
    GroupMemoryBarrierWithGroupSync();
    so.keys_tmp[tile * TILE + lid] = key;
    so.vals_tmp[tile * TILE + lid] = val;
    if (lid < 16)
    {
        so.counts[lid * so.tiles + tile] = g_cnt[lid];
        uint s = 0;
        for (uint d = 0; d < lid; d++) s += g_cnt[d];
        so.starts[tile * 16 + lid] = s;
    }
}

[shader("compute")][numthreads(256, 1, 1)]
void sort_scatter(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    uint lid = lt.x;
    uint tile = group_flat(gid);
    uint row = tile * TILE + lid;
    if (row >= sort_n()) return;  // tiles hold their live keys first, so rows past n are exactly the dead lanes
    uint key = so.keys_tmp[row];
    uint d = (key >> so.shift) & 15u;
    uint dst = so.counts[d * so.tiles + tile] + lid - so.starts[tile * 16 + d];
    so.keys_out[dst] = key;
    so.vals_out[dst] = so.vals_tmp[row];
}
