// SPDX-License-Identifier: GPL-3.0-or-later
// Force objects blowing the gas (gas/blow.py), in the gas's own file and call layout.
#include "gas.slang"
import forces;

// p0..2 u v w (relative to the domain's wind), p3 the forces, p4 density, p5 the air's speed at each voxel's centre; s0 dt, s1 rate; i0 who smoke is among those they
// act on, i1 its row of weights, i2 whether any acts on mass (then only where there is smoke: a push on clear air would be
// held by the pressure round it)
ENTRY void gas_blow_speed(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // before gas_blow changes any face
{
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[5][n] = length(velocity(g, A.p[0], A.p[1], A.p[2], cell_centre(g, i, j, k)));
}

ENTRY void gas_blow(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    for (int axis = 0; axis < 3; axis++)
    {
        float3 x = face_centre(g, axis, i, j, k);
        Air a = force_air(A.p[3], x, A.i[0], A.i[1]);
        float old = A.p[axis][n];
        if (A.i[2] != 0)
        {
            int3 o = int3(axis == 0, axis == 1, axis == 2);
            float dens = 0.5 * (value_n(g, A.p[4], i, j, k) + value_n(g, A.p[4], i - o.x, j - o.y, k - o.z));
            float speed = 0.5 * (value_n(g, A.p[5], i, j, k) + value_n(g, A.p[5], i - o.x, j - o.y, k - o.z));
            Act act = force_act(A.p[3], x, float3(speed, 0.0, 0.0), A.i[0], A.i[1]);  // only its size counts
            float full = saturate(dens);
            old = (old + A.s[0] * full * act.a[axis] + wind(g)[axis]) / (1.0 + A.s[0] * full * act.c) - wind(g)[axis];
        }
        A.p[axis][n] = old + (1.0 - exp(-(A.s[1] * a.w + a.stir) * A.s[0])) * (a.u[axis] - wind(g)[axis] - old);
    }
}
