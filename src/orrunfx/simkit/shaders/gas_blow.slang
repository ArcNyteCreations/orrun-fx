// SPDX-License-Identifier: GPL-3.0-or-later
// Force objects blowing the gas (gas/blow.py), in the gas's own file and call layout.
#include "gas.slang"
import forces;

// p0..2 u v w (relative to the domain's wind), p3 the forces; s0 dt, s1 rate; i0 who smoke is among those they act on
ENTRY void gas_blow(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    for (int axis = 0; axis < 3; axis++)
    {
        Air a = force_air(A.p[3], face_centre(g, axis, i, j, k), A.i[0]);
        float old = A.p[axis][n];
        A.p[axis][n] = old + (1.0 - exp(-(A.s[1] * a.w + a.stir) * A.s[0])) * (a.u[axis] - wind(g)[axis] - old);
    }
}
