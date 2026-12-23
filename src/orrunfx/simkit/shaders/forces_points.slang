// SPDX-License-Identifier: GPL-3.0-or-later
// Force objects at a simulation's own points, in its own buffers (coupling/forces_gpu.py).
import forces;
import grid;
import hashgrid;

struct Push
{
    float* f;      // the forces (forces.slang)
    float* x;      // 3 per point
    float* v;      // 3 per point
    uint* flag;    // water: 0 body, 1 spray, 2 gone
    float* out;    // fp_air: 5 per point; fp_wind: 3 per point
    float* iron;   // water: 3 per body: first point, end, its row of weights
    uint* moved;   // water: fastest speed (float bits), points changed
    int n, who, rows, air;
    float dt, drag;
    int row, pad;  // the points' row of weights
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

static const int SMOKE = 32;  // coupling/forces.py FEELS["smoke"]

float3 at(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }

// air velocity 3, drag weight, stirring rate
[shader("compute")][numthreads(64, 1, 1)]
void fp_air(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    Air a = force_air(pc.f, at(pc.x, i), pc.who, pc.row);
    float* o = pc.out + 5 * i;
    o[0] = a.u.x; o[1] = a.u.y; o[2] = a.u.z; o[3] = a.w; o[4] = a.stir;
}

// hair: the wind at each point (v: when rows is not 0, the share of it under water, 1 per point)
[shader("compute")][numthreads(64, 1, 1)]
void fp_wind(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float3 u = fibre_wind(force_air(pc.f, at(pc.x, i), pc.who, pc.row));
    if (pc.rows != 0) u *= 1.0 - pc.v[i];
    pc.out[3 * i] = u.x; pc.out[3 * i + 1] = u.y; pc.out[3 * i + 2] = u.z;
}

// the forces that act on mass, for dt seconds
[shader("compute")][numthreads(64, 1, 1)]
void fp_kick(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float3 v = at(pc.v, i);
    v = force_kick(force_act(pc.f, at(pc.x, i), v, pc.who, pc.row), v, pc.dt);
    pc.v[3 * i] = v.x; pc.v[3 * i + 1] = v.y; pc.v[3 * i + 2] = v.z;
}

// water: forces on mass act on all of it, spray flies with the wind, a stirring force turns the body of it
[shader("compute")][numthreads(64, 1, 1)]
void fp_water(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    uint fl = pc.flag[i];
    if (fl == 2u) return;
    float3 x = at(pc.x, i), v0 = at(pc.v, i), v = v0;
    int row = 0;
    for (int r = 0; r < pc.rows; r++)
        if (float(i) >= pc.iron[3 * r] && float(i) < pc.iron[3 * r + 1]) row = int(pc.iron[3 * r + 2]);
    v = force_kick(force_act(pc.f, x, v, pc.who, row), v, pc.dt);
    Air a = force_air(pc.f, x, pc.who, row);
    if (fl == 1u && pc.air != 0)
    {
        if (pc.air == 2) a = force_air(pc.f, x, pc.who, row, SMOKE, 0);  // a gas brings the rest
        float3 slip = a.u - v;
        float k = pc.dt * pc.drag * length(slip) * a.w;
        v += slip * (k / (1.0 + k));
        v += pc.dt * pc.drag * min(a.w, 1.0) * length(v) * v;  // the water's own step slows spray as in still air: taken back
    }
    else if (fl == 0u && a.stir > 0.0) v += (1.0 - exp(-a.stir * pc.dt)) * (a.u - v);
    if (any(v != v0))
    {
        pc.v[3 * i] = v.x; pc.v[3 * i + 1] = v.y; pc.v[3 * i + 2] = v.z;
        uint old;
        InterlockedAdd(pc.moved[1], 1u, old);
    }
    uint was;
    InterlockedMax(pc.moved[0], asuint(length(v)), was);
}

// how much of each point's surroundings is water: x the points, v the water's particles, iron the hash grid over them,
// flag what each of them is, drag their cell; out 1 per point
[shader("compute")][numthreads(64, 1, 1)]
void fp_under(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float3 p = at(pc.x, i);
    int near = 0, j;
    HashGridQuery q = hash_grid_query(*(HashGrid*)pc.iron, p, pc.drag);
    while (q.next(j))
        if (pc.flag[j] != 2u && length(at(pc.v, j) - p) < pc.drag) near++;  // (2: an empty place)
    // 34 particles stand within a cell of a point under water, 17 at its surface
    pc.out[i] = saturate((float(near) - 8.0) / 9.0);
}
