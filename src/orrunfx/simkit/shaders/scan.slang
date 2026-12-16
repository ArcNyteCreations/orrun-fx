// SPDX-License-Identifier: GPL-3.0-or-later
// Prefix sums for the sims (Warp's array_scan), uint, deterministic; simkit/prims.py records the passes.
import groupscan;
import grid;

// --- scan: out[i] = sum(in[0..i)) (exclusive) or sum(in[0..i]) (inclusive), uint ---------------------------------
struct ScanArgs
{
    uint* src;
    uint* dst;
    uint* sums;   // one per SCAN_TILE tile (the next level's input)
    uint* add;    // the scanned tile sums (scan_add)
    uint n;
    uint inclusive;
};
[[vk::push_constant]] ConstantBuffer<ScanArgs> sa;

[shader("compute")][numthreads(256, 1, 1)]
void scan_tiles(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    uint lid = lt.x;
    uint tile = group_flat(gid);
    if (tile > 0u && tile * SCAN_TILE >= sa.n) return;  // a group past the last tile (grid.slang)
    uint base = tile * SCAN_TILE + lid * SCAN_ITEMS;
    uint v[SCAN_ITEMS] = { 0u, 0u, 0u, 0u };
    uint run = 0;
    for (uint j = 0; j < SCAN_ITEMS; j++)
    {
        v[j] = base + j < sa.n ? sa.src[base + j] : 0u;
        run += v[j];
    }
    uint total;
    uint ex = group_scan(lid, run, total);
    for (uint j = 0; j < SCAN_ITEMS; j++)
    {
        if (base + j < sa.n) sa.dst[base + j] = sa.inclusive != 0u ? ex + v[j] : ex;
        ex += v[j];
    }
    if (lid == 0) sa.sums[tile] = total;
}

[shader("compute")][numthreads(256, 1, 1)]
void scan_add(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    uint tile = group_flat(gid);
    if (tile * SCAN_TILE >= sa.n) return;
    uint base = tile * SCAN_TILE + lt.x * SCAN_ITEMS;
    uint a = sa.add[tile];
    for (uint j = 0; j < SCAN_ITEMS; j++)
        if (base + j < sa.n) sa.dst[base + j] += a;
}

