// SPDX-License-Identifier: GPL-3.0-or-later
// Dust from cracks into a gas (gas/dust.py). The host lays out points and sums; these kernels find open air next to a
// crack, and add the sums to voxels and faces. Each voxel and face comes once, so runs repeat bit for bit.
#include "gas.slang"

// where a crack's point first meets open air going outwards: p0 points (3), p1 directions (3, one voxel long), p2 solid,
// p3 out: steps taken, -1 none within i1 steps; i0 points
ENTRY void gas_dust_find(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int n = int(tid(gid, lt));
    if (n >= A.i[0]) return;
    float3 x = float3(A.p[0][3 * n], A.p[0][3 * n + 1], A.p[0][3 * n + 2]);
    float3 d = float3(A.p[1][3 * n], A.p[1][3 * n + 1], A.p[1][3 * n + 2]);
    int found = -1;
    for (int k = 0; k < A.i[1] && found < 0; k++)
    {
        int m = index(g, int3(floor((x + d * float(k) - origin(g)) * g.inv_dx)));
        if (m >= 0 && A.p[2][m] < 0.5) found = k;
    }
    ((int*)A.p[3])[n] = found;
}

// p0 field, p1 voxels (3 ints), p2 amounts; i0 voxels
ENTRY void gas_dust_add(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int n = int(tid(gid, lt));
    if (n >= A.i[0]) return;
    int* c = (int*)A.p[1] + 3 * n;
    int m = index(g, int3(c[0], c[1], c[2]));
    if (m >= 0) A.p[0][m] = A.p[0][m] + A.p[2][n];
}

// the air at a face takes up the speed of the dust put there, by their shares of the mass
// p0..2 u v w, p3 faces (4 ints: voxel, axis), p4 (dust over air mass, that times its speed); i0 faces
ENTRY void gas_dust_push(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int n = int(tid(gid, lt));
    if (n >= A.i[0]) return;
    int* c = (int*)A.p[3] + 4 * n;
    int m = index(g, int3(c[0], c[1], c[2]));
    if (m < 0) return;
    float* f = A.p[c[3]];
    f[m] = (f[m] + A.p[4][2 * n + 1]) / (1.0 + A.p[4][2 * n]);
}

// smoke where a piece has just moved in goes to the open voxels round it, from deeper inside to any voxel round it (a
// second round brings that out): gathered, so the sum stays as it was. p0 field, p1 solid, p2 out
static const int3 SIDE[6] = { int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0), int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1) };
void round_of(Grid* g, float* solid, int3 c, out int open, out int there)
{
    open = 0;
    there = 0;
    for (int a = 0; a < 6; a++)
    {
        int m = index_n(g, c.x + SIDE[a].x, c.y + SIDE[a].y, c.z + SIDE[a].z);
        if (m < 0) continue;
        there++;
        if (solid[m] < 0.5) open++;
    }
}
ENTRY void gas_dust_clear(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* f = A.p[0]; float* solid = A.p[1];
    bool shut = solid[n] >= 0.5;
    int open, there;
    float sum = f[n];
    if (shut)
    {
        round_of(g, solid, c, open, there);
        if (there > 0) sum = 0.0;
    }
    for (int a = 0; a < 6; a++)
    {
        int3 e = c + SIDE[a];
        int m = index_n(g, e.x, e.y, e.z);
        if (m < 0 || solid[m] < 0.5 || f[m] <= 0.0) continue;
        round_of(g, solid, e, open, there);
        if (open > 0) { if (!shut) sum += f[m] / float(open); }
        else sum += f[m] / float(there);
    }
    A.p[2][n] = sum;
}
