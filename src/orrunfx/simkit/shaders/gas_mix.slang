// SPDX-License-Identifier: GPL-3.0-or-later
// Water and MPM material in a gas, both ways (gas/mixture.py). The gas's own file and its call layout, plus:
// - packed material (a voxel at least half full of water, sand, snow ...) is a wall moving with it;
// - loose material (grains, flakes, droplets in a voxel less full) feels drag towards the air, and the air the
//   opposite impulse. The pair is solved together at each face, so a cloud of sand, a thousand times the air's mass,
//   carries the air along instead of blowing the step up.
// Particles are read and pushed in place, in their own sim's buffers. Sums are fixed-point, so runs repeat bit for
// bit. Only tiles a particle reaches have sums: `pmap` gives a tile slot's place among them (-1 none).
#include "gas.slang"
import scatter;
import forces;

static const int ACC = 13;  // int64 per voxel: volume, volume * velocity (3), then per lower face m, m v, K
static const float PACKED = 0.5;
static const int SMOKE = 32;  // coupling/forces.py FEELS["smoke"]: the forces this gas carries

// Args, the same for every kernel here:
// p0 x, p1 v, p2 tag (MPM: material | GONE; water: LIQUID, SPRAY, DEAD), p3 records (REC per material), p4 pmap,
// p5 acc, p6 tiles (place -> slot), p7..9 u v w, p10 solid, p11..13 su sv sw, p14 dv of the material (3 per voxel),
// p15 stats: int64 impulse given, uint fastest particle (float_key), uint packed voxels. gas_mix_mark: p5 the marks
// s0 side of a particle's cube, s1 its volume, s2 dt, s3 share of the impulse the particles get, s4 air density,
// s5 air viscosity, s6 scale of volumes, s7 scale of drag sums
// g2 (gas_mix_g2p, when i4 is not 0): the scene's force objects (forces.slang); i4 who this material is among those they act on
// i0 particles, i1 kind (0 MPM, 1 water), i2 tiles with sums, i3 the source's place (stats: int64 2 + i3, its share of the
// impulse), i5 records after water's own: which particles are whose (first, end, row of force weights)
static const int REC = 4;  // grain density, 1 / grain size, particle mass, its row of force weights (forces.slang)

// material of particle i, or -1 when it is gone
int material(Args* A, int i)
{
    uint t = ((uint*)A.p[2])[i];
    if (A.i[1] == 1) return t == 2u ? -1 : 0;
    return (t & 0x80000000u) != 0u ? -1 : int(t);
}

int place(Args* A, Grid* g, int3 c)  // voxel c among the sums, -1 none
{
    int n = index(g, c);
    if (n < 0) return -1;
    int k = ((int*)A.p[4])[n >> 9];
    return k < 0 ? -1 : k * 512 + (n & 511);
}

float3 load3(float* f, int i) { return float3(f[3 * i], f[3 * i + 1], f[3 * i + 2]); }

float fill_at(Args* A, Grid* g, float3 x)
{
    int m = place(A, g, int3(floor((x - origin(g)) * g.inv_dx)));
    if (m < 0) return 0.0;
    return from_fixed(((int64_t*)A.p[5])[ACC * m], A.s[6]) * g.inv_dx * g.inv_dx * g.inv_dx;
}

// loose: not packed with its neighbours, and (water) flying as spray
bool loose(Args* A, Grid* g, int i, float3 x)
{
    if (A.i[1] == 1 && ((uint*)A.p[2])[i] != 1u) return false;
    return fill_at(A, g, x) < PACKED;
}

// drag rate [1/s]: Stokes with Schiller and Naumann's correction, Newton's constant 0.44 past Re 1000
float air_drag(float slip, float rho_s, float invd, float rho, float mu)
{
    float re = rho * slip / (mu * invd);
    float f = re < 1000.0 ? 1.0 + 0.15 * pow(max(re, 1.0e-12), 0.687) : 0.44 / 24.0 * re;
    return 18.0 * mu * invd * invd / rho_s * f;
}

ENTRY void gas_mix_mark(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int i = int(tid(gid, lt));
    if (i >= A.i[0] || material(A, i) < 0) return;
    float3 q = (load3(A.p[0], i) - origin(g)) * g.inv_dx;
    float r = 0.5 * A.s[0] * g.inv_dx + 1.0;  // its cube, the faces round it, and those of the voxel past it
    int3 lo = int3(floor(q - r)) >> 3, hi = int3(floor(q + r)) >> 3;
    for (int a = lo.x; a <= hi.x; a++)
        for (int b = lo.y; b <= hi.y; b++)
            for (int c = lo.z; c <= hi.z; c++)
            {
                int s = find_slot(g, int3(a, b, c));
                if (s >= 0) ((Atomic<uint>*)A.p[5])[s].store(1u);
            }
}

ENTRY void gas_mix_clear(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a;
    int i = int(tid(gid, lt));
    if (i < A.i[2] * 512 * ACC) ((int64_t*)A.p[5])[i] = 0;
}

ENTRY void gas_mix_volume(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // a particle's cube of material, cut over the voxels it covers
    Args* A = pc.a; Grid* g = pc.g;
    int i = int(tid(gid, lt));
    if (i >= A.i[0] || material(A, i) < 0) return;
    if (A.i[1] == 1 && ((uint*)A.p[2])[i] != 0u) return;  // spray fills nothing
    float3 q = (load3(A.p[0], i) - origin(g)) * g.inv_dx;
    float3 v = load3(A.p[1], i);
    float r = 0.5 * A.s[0] * g.inv_dx;
    float whole = A.s[1] / (8.0 * r * r * r);  // volume per voxel fully inside the cube
    int3 lo = int3(floor(q - r)), hi = int3(floor(q + r));
    for (int a = lo.x; a <= hi.x; a++)
        for (int b = lo.y; b <= hi.y; b++)
            for (int c = lo.z; c <= hi.z; c++)
            {
                float3 e = min(q + r, float3(a, b, c) + 1.0) - max(q - r, float3(a, b, c));
                if (min(e.x, min(e.y, e.z)) <= 0.0) continue;
                int m = place(A, g, int3(a, b, c));
                if (m < 0) continue;
                float vol = whole * e.x * e.y * e.z;
                Atomic<int64_t>* s = (Atomic<int64_t>*)A.p[5] + ACC * m;
                atomic_add_fixed(s, vol, A.s[6]);
                for (int d = 0; d < 3; d++) atomic_add_fixed(s + 1 + d, vol * v[d], A.s[6]);
            }
}

ENTRY void gas_mix_p2g(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int i = int(tid(gid, lt));
    if (i >= A.i[0]) return;
    int mat = material(A, i);
    float3 x = load3(A.p[0], i);
    if (mat < 0 || !loose(A, g, i, x)) return;
    float* rec = A.p[3] + REC * mat;
    float3 v = load3(A.p[1], i);
    float slip = length(velocity(g, A.p[7], A.p[8], A.p[9], x) - v);
    float k = air_drag(slip, rec[0], rec[1], A.s[4], A.s[5]) * A.s[2];
    float3 q = (x - origin(g)) * g.inv_dx;
    for (int a = 0; a < 3; a++)
    {
        float3 y = q - offset_of(a);
        float3 fl = floor(y);
        float3 t = y - fl;
        for (int c = 0; c < 8; c++)
        {
            int3 o = int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
            int m = place(A, g, int3(fl) + o);
            if (m < 0) continue;
            float w = (o.x == 1 ? t.x : 1.0 - t.x) * (o.y == 1 ? t.y : 1.0 - t.y) * (o.z == 1 ? t.z : 1.0 - t.z);
            w *= rec[2];
            Atomic<int64_t>* s = (Atomic<int64_t>*)A.p[5] + ACC * m + 4 + 3 * a;
            atomic_add_fixed(s, w, A.s[7]);
            atomic_add_fixed(s + 1, w * (v[a] - wind(g)[a]), A.s[7]);
            atomic_add_fixed(s + 2, w * k, A.s[7]);
        }
    }
}

// the voxel of a thread over the tiles with sums: m its place among them, n its place in the fields
bool mixed_voxel(Args* A, Grid* g, uint t, out int m, out int n, out int3 c)
{
    m = int(t); n = 0; c = int3(0);
    if (m >= A.i[2] * 512) return false;
    int slot = ((int*)A.p[6])[m >> 9];
    int l = m & 511;
    int3 tc = int3(g.slot_coord[3 * slot], g.slot_coord[3 * slot + 1], g.slot_coord[3 * slot + 2]);
    c = tc * 8 + int3(l >> 6, (l >> 3) & 7, l & 7);
    n = slot * 512 + l;
    set_home(g, slot, tc);
    return true;
}

ENTRY void gas_mix_faces(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int m, n; int3 c;
    if (!mixed_voxel(A, g, tid(gid, lt), m, n, c)) return;
    float air = A.s[4] * g.dx * g.dx * g.dx;
    int64_t* s = (int64_t*)A.p[5] + ACC * m;
    for (int a = 0; a < 3; a++)
    {
        float mass = from_fixed(s[4 + 3 * a], A.s[7]);
        A.p[14][3 * m + a] = 0.0;
        if (mass <= 0.0) continue;
        float us = from_fixed(s[5 + 3 * a], A.s[7]) / mass;
        float K = from_fixed(s[6 + 3 * a], A.s[7]);
        float J = K * (us - A.p[7 + a][n]) / (1.0 + K / air + K / mass);  // implicit in both velocities
        A.p[7 + a][n] += J / air;
        A.p[14][3 * m + a] = -J / mass * A.s[3];
        atomic_add_fixed((Atomic<int64_t>*)A.p[15], abs(J) * A.s[3], 4294967296.0);
    }
}

ENTRY void gas_mix_g2p(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int i = int(tid(gid, lt));
    if (i >= A.i[0]) return;
    int mat = material(A, i);
    if (mat < 0) return;
    float3 x = load3(A.p[0], i);
    float3 v = load3(A.p[1], i);
    if (loose(A, g, i, x))
    {
        float3 before = v;
        float3 q = (x - origin(g)) * g.inv_dx;
        float missing = 0.0;
        for (int a = 0; a < 3; a++)
        {
            float3 y = q - offset_of(a);
            float3 fl = floor(y);
            float3 t = y - fl;
            for (int c = 0; c < 8; c++)
            {
                int3 o = int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
                float w = (o.x == 1 ? t.x : 1.0 - t.x) * (o.y == 1 ? t.y : 1.0 - t.y) * (o.z == 1 ? t.z : 1.0 - t.z);
                int m = place(A, g, int3(fl) + o);
                if (m >= 0) v[a] += w * A.p[14][3 * m + a];
                else missing += w / 3.0;
            }
        }
        if (missing > 0.0)  // where the gas is not simulated the air moves with the wind, whatever is thrown at it
        {
            float* rec = A.p[3] + REC * mat;
            float3 vr = wind(g) - v;
            float grip = 1.0;
            if (A.i[4] != 0)  // and with the scene's force objects (g2 holds them)
            {
                int row = int(rec[3]);
                if (A.i[1] == 1)
                    for (int r = 1; r <= A.i[5]; r++)
                        if (float(i) >= rec[REC * r] && float(i) < rec[REC * r + 1]) row = int(rec[REC * r + 2]);
                Air a = force_air((float*)A.g2, x, A.i[4], row, 0, SMOKE);
                vr += min(a.w, 1.0) * a.u;
                grip = max(a.w, 1.0);
            }
            float k = air_drag(length(vr), rec[0], rec[1], A.s[4], A.s[5]) * A.s[2] * A.s[3] * missing * grip;
            v += vr * (k / (1.0 + k));
        }
        atomic_add_fixed((Atomic<int64_t>*)A.p[15] + 2 + A.i[3], length(v - before) * A.p[3][REC * mat + 2], 4294967296.0);
        A.p[1][3 * i] = v.x; A.p[1][3 * i + 1] = v.y; A.p[1][3 * i + 2] = v.z;
    }
    atomic_max_f((Atomic<uint>*)A.p[15] + 2, length(v));
}

ENTRY void gas_mix_walls(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // packed voxels are solid, their faces move with what fills them
    Args* A = pc.a; Grid* g = pc.g;
    int m, n; int3 c;
    if (!mixed_voxel(A, g, tid(gid, lt), m, n, c)) return;
    int64_t* acc = (int64_t*)A.p[5];
    float need = PACKED * g.dx * g.dx * g.dx;
    float vol = from_fixed(acc[ACC * m], A.s[6]);
    bool full = vol >= need;
    if (full)
    {
        A.p[10][n] = 1.0;
        ((Atomic<uint>*)A.p[15] + 3)->add(1u);
    }
    for (int a = 0; a < 3; a++)
    {
        int3 b = c;
        b[a] -= 1;
        int l = place(A, g, b);
        float vl = l < 0 ? 0.0 : from_fixed(acc[ACC * l], A.s[6]);
        bool fl = vl >= need;
        if (!full && !fl) continue;
        float p = (full ? from_fixed(acc[ACC * m + 1 + a], A.s[6]) : 0.0) + (fl ? from_fixed(acc[ACC * l + 1 + a], A.s[6]) : 0.0);
        A.p[11 + a][n] = p / ((full ? vol : 0.0) + (fl ? vl : 0.0));
    }
}

// ---- impulses at points: cloth pushing the air (gas/coupling.py PointImpulses) -------------------------------------
// Each point's impulse J [N s] goes into the faces around it with the trilinear weights `velocity` samples them with, as
// a velocity change J w / (rho dx^3), summed in fixed point first. Faces in inactive tiles drop their share (the gas
// solver activates the tiles round the cloth first).
// p0 points, p1 impulses, p4 pmap, p5 sums (3 int64 per voxel; gas_push_mark: the marks), p6 tiles, p7..9 u v w;
// s0 1 / (rho dx^3), s1 scale of the sums; i0 points, i2 tiles with sums

ENTRY void gas_push_mark(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int i = int(tid(gid, lt));
    if (i >= A.i[0]) return;
    float3 q = (load3(A.p[0], i) - origin(g)) * g.inv_dx;
    int3 lo = int3(floor(q - 1.0)) >> 3, hi = int3(floor(q + 1.0)) >> 3;
    for (int a = lo.x; a <= hi.x; a++)
        for (int b = lo.y; b <= hi.y; b++)
            for (int c = lo.z; c <= hi.z; c++)
            {
                int s = find_slot(g, int3(a, b, c));
                if (s >= 0) ((Atomic<uint>*)A.p[5])[s].store(1u);
            }
}

ENTRY void gas_push_add(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int i = int(tid(gid, lt));
    if (i >= A.i[0]) return;
    float3 q = (load3(A.p[0], i) - origin(g)) * g.inv_dx;
    float3 J = load3(A.p[1], i) * A.s[0];
    for (int a = 0; a < 3; a++)
    {
        float3 y = q - offset_of(a);
        float3 fl = floor(y);
        float3 t = y - fl;
        for (int c = 0; c < 8; c++)
        {
            int3 o = int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
            int m = place(A, g, int3(fl) + o);
            if (m < 0) continue;
            float w = (o.x == 1 ? t.x : 1.0 - t.x) * (o.y == 1 ? t.y : 1.0 - t.y) * (o.z == 1 ? t.z : 1.0 - t.z);
            atomic_add_fixed((Atomic<int64_t>*)A.p[5] + 3 * m + a, w * J[a], A.s[1]);
        }
    }
}

ENTRY void gas_push_faces(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    int m, n;
    int3 c;
    if (!mixed_voxel(A, g, tid(gid, lt), m, n, c)) return;
    for (int a = 0; a < 3; a++) A.p[7 + a][n] += from_fixed(((int64_t*)A.p[5])[3 * m + a], A.s[1]);
}
