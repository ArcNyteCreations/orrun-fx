// SPDX-License-Identifier: GPL-3.0-or-later
// Moving whole point columns: keep some rows (after a prefix sum of the keep flags) and copy rows (simkit/points.py).
import grid;

struct MoveArgs
{
    uint* src;
    uint* dst;
    uint* keep; // 1 for a row that stays
    uint* to;   // where it goes
    uint n;
    uint size;  // words a row
    uint first; // pt_copy: the row of dst that row 0 goes to
    uint pad;
};
[[vk::push_constant]] ConstantBuffer<MoveArgs> ma;

[shader("compute")][numthreads(256, 1, 1)]
void pt_keep(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    uint i = thread_flat(gid, lt, 256);
    if (i >= ma.n || ma.keep[i] == 0u) return;
    for (uint k = 0; k < ma.size; k++) ma.dst[ma.to[i] * ma.size + k] = ma.src[i * ma.size + k];
}

[shader("compute")][numthreads(256, 1, 1)]
void pt_copy(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    uint i = thread_flat(gid, lt, 256);
    if (i >= ma.n) return;
    for (uint k = 0; k < ma.size; k++) ma.dst[(ma.first + i) * ma.size + k] = ma.src[i * ma.size + k];
}
