// SPDX-License-Identifier: GPL-3.0-or-later
// Force objects at a simulation's own points, in its own buffers (coupling/forces_gpu.py).
import forces;
import grid;

struct Push
{
    float* f;      // the forces (forces.slang)
    float* x;      // 3 per point
    float* v;      // 3 per point
    uint* flag;    // water: 0 body, 1 spray, 2 gone
    float* out;    // fp_air: 5 per point; fp_wind: 3 per point
    float* iron;   // water: 3 per row: first point, end, share of iron
    uint* moved;   // water: fastest speed (float bits), points changed
    int n, who, rows, air;
    float dt, drag, pad0, pad1;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 at(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }

// air velocity 3, drag weight, stirring rate
[shader("compute")][numthreads(64, 1, 1)]
void fp_air(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    Air a = force_air(pc.f, at(pc.x, i), pc.who);
    float* o = pc.out + 5 * i;
    o[0] = a.u.x; o[1] = a.u.y; o[2] = a.u.z; o[3] = a.w; o[4] = a.stir;
}

// hair: the wind at each point
[shader("compute")][numthreads(64, 1, 1)]
void fp_wind(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float3 u = force_air(pc.f, at(pc.x, i), pc.who).u;
    pc.out[3 * i] = u.x; pc.out[3 * i + 1] = u.y; pc.out[3 * i + 2] = u.z;
}

// water: spray flies with the wind, magnets pull what counts as iron, a stirring force turns the body of it
[shader("compute")][numthreads(64, 1, 1)]
void fp_water(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    uint fl = pc.flag[i];
    if (fl == 2u) return;
    float3 x = at(pc.x, i), v0 = at(pc.v, i), v = v0;
    float iron = 0.0;
    for (int r = 0; r < pc.rows; r++)
        if (float(i) >= pc.iron[3 * r] && float(i) < pc.iron[3 * r + 1]) iron = pc.iron[3 * r + 2];
    if (iron > 0.0) v += pc.dt * iron * force_pull(pc.f, x, pc.who);
    Air a = force_air(pc.f, x, pc.who);
    if (fl == 1u && pc.air != 0 && a.w > 0.0)
    {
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
