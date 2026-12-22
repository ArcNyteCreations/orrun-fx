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
