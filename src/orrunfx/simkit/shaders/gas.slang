// SPDX-License-Identifier: GPL-3.0-or-later
// Smoke, fire and other gases on the sims' Vulkan device: the Slang port of orrunfx/gas (Warp), kernel for kernel
// (gas/ops.py, sources.py, combustion.py, pressure.py, coupling.py, burning.py). The Warp engine stays as the
// reference twin until the off-Warp plan retires it; docs/PYRO.md describes the method.
//
// Grid: 8^3 voxel tiles (an OpenVDB leaf each); voxel (i, j, k) of slot s sits at s * 512 + (i&7) * 64 + (j&7) * 8
// + (k&7). A hash of the active tiles' coordinates gives each tile's slot (-1 inactive), and a table of each slot's
// 26 neighbours makes the common lookup (within one tile of the thread's own voxel) a single read. Velocity is
// staggered (u on a voxel's low x face ...). Every kernel gathers, never scatters, so results repeat bit for bit;
// the reductions (dot products, maxima) run in a fixed tree order.
//
// Calls: each dispatch gets its own 256-byte argument record (Args) in an arena the host fills per recording, so a
// kernel takes one push constant {grid, args}. Iterative work (conjugate gradients) is guarded by a flag on the
// GPU: once converged every later kernel of the block returns at once, so the host records blocks of iterations
// and submits them until the flag is up, reading back four bytes.
import grid;
import rand;
import noise;
import bricks;

static const int AIR = 0, FLUID = 1, SOLID = 2;

struct Grid
{
    int* hash;          // hmask + 1 entries of 4 ints: tile x, y, z, slot (-1 = empty); linear probing (tiles.py)
    int* nbr;           // 27 ints per slot: slots of the tiles at offsets -1..1, (dx+1)*9 + (dy+1)*3 + dz+1; -1 none
    int* slot_coord;    // 3 ints per slot: its tile coordinate
    int* active;        // the active slots, in domain order
    int hmask, nx, ny, nz, closed, n_active;
    float ox, oy, oz, dx, inv_dx, wx, wy, wz;
};

struct Args
{
    float* p[16];       // fields and buffers (cast as needed)
    float s[16];        // float arguments
    int i[16];          // int arguments
    Grid* g2;           // a second grid (multigrid: the coarse level)
    int* flag;          // 0 = run; non-zero = this block is done (converged), return at once
    int* it;            // iteration counter of a guarded block
    float* sc;          // scalars of a solve (dot products, step sizes, residuals)
};

struct Push
{
    Grid* g;
    Args* a;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

// ---------------------------------------------------------------------------------------------------------------
// grid access (gas/grid.py)
float wlerp(float a, float b, float t) { return a * (1.0 - t) + b * t; }  // wp.lerp

float3 wind(Grid* g) { return float3(g.wx, g.wy, g.wz); }
float3 origin(Grid* g) { return float3(g.ox, g.oy, g.oz); }

// The thread's own tile, set by voxel_of: lookups within one tile of it read the neighbour table. Kernels that
// never call voxel_of keep home_slot -1 and always probe the hash. A lookup in another grid (the other multigrid
// level) probes too, unless the kernel reads a parent / child table (pg_*).
static Grid* home_g;
static int home_slot = -1;
static int3 home_tile;

void set_home(Grid* g, int slot, int3 tile)
{
    home_g = g;
    home_slot = slot;
    home_tile = tile;
}

bool voxel_of(Grid* g, uint t, out int n, out int3 ijk)
{
    n = 0;
    ijk = int3(0);
    if (t >= uint(g.n_active) * 512u) return false;
    int slot = g.active[t / 512u];
    int local = int(t % 512u);
    int3 tc = int3(g.slot_coord[3 * slot], g.slot_coord[3 * slot + 1], g.slot_coord[3 * slot + 2]);
    ijk = tc * 8 + int3(local >> 6, (local >> 3) & 7, local & 7);
    n = slot * 512 + local;
    set_home(g, slot, tc);
    return true;
}

uint tile_hash(int3 t)  // tiles.tile_hash and grid.py tile_hash are its twins: change all three together
{
    uint h = uint(t.x) * 0x9E3779B1u + uint(t.y) * 0x85EBCA77u + uint(t.z) * 0xC2B2AE3Du;
    h = h ^ (h >> 15);
    h = h * 0x2C1B3C6Du;
    return h ^ (h >> 12);
}

int find_slot(Grid* g, int3 t)
{
    uint e = tile_hash(t) & uint(g.hmask);
    for (int q = 0; q <= g.hmask; q++)
    {
        int s = g.hash[4 * e + 3];
        if (s < 0) return -1;
        if (g.hash[4 * e] == t.x && g.hash[4 * e + 1] == t.y && g.hash[4 * e + 2] == t.z) return s;
        e = (e + 1u) & uint(g.hmask);
    }
    return -1;
}

// Behind a closed side of the domain (a wall). Open sides have no end: tiles grow past lo and hi there, to negative
// coordinates too, and a voxel in no active tile is open air (docs/plans/sims-cache-boxless.md).
bool beyond(Grid* g, int i, int j, int k)
{
    return (i < 0 && (g.closed & 1) != 0) || (i >= g.nx && (g.closed & 2) != 0) || (j < 0 && (g.closed & 4) != 0)
        || (j >= g.ny && (g.closed & 8) != 0) || (k < 0 && (g.closed & 16) != 0) || (k >= g.nz && (g.closed & 32) != 0);
}

int index(Grid* g, int i, int j, int k)
{
    if (beyond(g, i, j, k)) return -1;
    int3 t = int3(i >> 3, j >> 3, k >> 3);
    int3 d = t - home_tile;
    int s;
    if (home_slot >= 0 && g == home_g && all(abs(d) <= 1))
        s = g.nbr[home_slot * 27 + (d.x + 1) * 9 + (d.y + 1) * 3 + d.z + 1];
    else
        s = find_slot(g, t);
    if (s < 0) return -1;
    return s * 512 + ((i & 7) << 6) + ((j & 7) << 3) + (k & 7);
}

// Fine voxel (i, j, k) under coarse slot cs (coarse tile ct) of a multigrid level: its fine tile is one of the 8
// children of ct, read from the coarse level's child table (8 slots per coarse slot, -1 inactive).
int child_index(Grid* f, int* child, int cs, int3 ct, int i, int j, int k)
{
    if (beyond(f, i, j, k)) return -1;
    int3 d = int3(i >> 3, j >> 3, k >> 3) - 2 * ct;
    int s = child[cs * 8 + d.x * 4 + d.y * 2 + d.z];
    if (s < 0) return -1;
    return s * 512 + ((i & 7) << 6) + ((j & 7) << 3) + (k & 7);
}
int index(Grid* g, int3 c) { return index(g, c.x, c.y, c.z); }

// Stencil lookup: voxel (i, j, k) must lie within one tile of the thread's own tile in the same grid (any offset of
// up to 8 voxels from the voxel voxel_of gave, or set_home). One read of the neighbour table, no branch: the
// voxel lookup runs for every neighbour of every voxel, so it must stay a single read (docs/SPARSE_SOLVERS.md).
int index_n(Grid* g, int i, int j, int k)
{
    if (beyond(g, i, j, k)) return -1;
    int3 d = int3(i >> 3, j >> 3, k >> 3) - home_tile;
    int s = g.nbr[home_slot * 27 + (d.x + 1) * 9 + (d.y + 1) * 3 + d.z + 1];
    if (s < 0) return -1;
    return s * 512 + ((i & 7) << 6) + ((j & 7) << 3) + (k & 7);
}

int outside_kind(Grid* g, int i, int j, int k) { return beyond(g, i, j, k) ? 2 : 0; }

int kind_at(Grid* g, int* kind, int i, int j, int k)  // stencil read (index_n)
{
    if (beyond(g, i, j, k)) return 2;
    int n = index_n(g, i, j, k);
    if (n < 0) return 0;
    return kind[n];
}

float value(Grid* g, float* f, int i, int j, int k)
{
    int n = index(g, i, j, k);
    if (n < 0) return 0.0;
    return f[n];
}

float value_n(Grid* g, float* f, int i, int j, int k)  // stencil read (index_n)
{
    int n = index_n(g, i, j, k);
    if (n < 0) return 0.0;
    return f[n];
}

static const float3 CELL = float3(0.5, 0.5, 0.5);
static const float3 FACE_X = float3(0.0, 0.5, 0.5);
static const float3 FACE_Y = float3(0.5, 0.0, 0.5);
static const float3 FACE_Z = float3(0.5, 0.5, 0.0);

float sample(Grid* g, float* f, float3 p, float3 offset)
{
    float3 q = (p - origin(g)) * g.inv_dx - offset;
    float3 fl = floor(q);
    float3 t = q - fl;
    int i = int(fl.x), j = int(fl.y), k = int(fl.z);
    float c000 = value(g, f, i, j, k);
    float c100 = value(g, f, i + 1, j, k);
    float c010 = value(g, f, i, j + 1, k);
    float c110 = value(g, f, i + 1, j + 1, k);
    float c001 = value(g, f, i, j, k + 1);
    float c101 = value(g, f, i + 1, j, k + 1);
    float c011 = value(g, f, i, j + 1, k + 1);
    float c111 = value(g, f, i + 1, j + 1, k + 1);
    float c00 = wlerp(c000, c100, t.x);
    float c10 = wlerp(c010, c110, t.x);
    float c01 = wlerp(c001, c101, t.x);
    float c11 = wlerp(c011, c111, t.x);
    return wlerp(wlerp(c00, c10, t.y), wlerp(c01, c11, t.y), t.z);
}

float2 sample_range(Grid* g, float* f, float3 p, float3 offset)
{
    float3 q = (p - origin(g)) * g.inv_dx - offset;
    int i = int(floor(q.x)), j = int(floor(q.y)), k = int(floor(q.z));
    float lo = 1.0e30, hi = -1.0e30;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++)
            {
                float v = value(g, f, i + a, j + b, k + c);
                lo = min(lo, v);
                hi = max(hi, v);
            }
    return float2(lo, hi);
}

float3 velocity(Grid* g, float* u, float* v, float* w, float3 p)
{
    return float3(sample(g, u, p, FACE_X), sample(g, v, p, FACE_Y), sample(g, w, p, FACE_Z)) + wind(g);
}

float3 cell_centre(Grid* g, int i, int j, int k) { return origin(g) + float3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) * g.dx; }

float3 face_centre(Grid* g, int axis, int i, int j, int k)
{
    float3 c = cell_centre(g, i, j, k);
    if (axis == 0) c.x -= 0.5 * g.dx;
    else if (axis == 1) c.y -= 0.5 * g.dx;
    else c.z -= 0.5 * g.dx;
    return c;
}

float3 offset_of(int axis) { return axis == 0 ? FACE_X : (axis == 1 ? FACE_Y : (axis == 2 ? FACE_Z : CELL)); }
float3 point_of(Grid* g, int axis, int i, int j, int k) { return axis < 3 ? face_centre(g, axis, i, j, k) : cell_centre(g, i, j, k); }

uint tid(uint3 gid, uint3 lt) { return thread_flat(gid, lt, 64); }

#define VOXEL(G) int n; int3 c; if (!voxel_of(G, tid(gid, lt), n, c)) return; int i = c.x, j = c.y, k = c.z;
#define ENTRY [shader("compute")][numthreads(64, 1, 1)]
#define GUARD if (A.flag[0] != 0) return;

// ---------------------------------------------------------------------------------------------------------------
// basics
ENTRY void gas_put_ints(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // dst[idx[t]] = val[t] for t < i0: p0 idx, p1 val, p2 dst (the changed entries of the tile index)
    Args* A = pc.a;
    uint t = tid(gid, lt);
    if (t >= uint(A.i[0])) return;
    ((int*)A.p[2])[((int*)A.p[0])[t]] = ((int*)A.p[1])[t];
}

ENTRY void gas_probe_index(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // tests: for every active voxel and each of i0 voxel offsets (p0, 3 ints each), p1 gets index() and p2 gets
    // index_n() (offsets of up to 8 voxels only), at [voxel thread * i0 + offset]
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    uint t = tid(gid, lt);
    int* off = (int*)A.p[0];
    for (int q = 0; q < A.i[0]; q++)
    {
        int3 o = int3(off[3 * q], off[3 * q + 1], off[3 * q + 2]);
        ((int*)A.p[1])[int(t) * A.i[0] + q] = index(g, i + o.x, j + o.y, k + o.z);
        if (all(abs(o) <= 8)) ((int*)A.p[2])[int(t) * A.i[0] + q] = index_n(g, i + o.x, j + o.y, k + o.z);
    }
}

ENTRY void gas_grow(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 old, p1 new; i0 voxels the old one holds, i1 the new one: the rest is 0
    Args* A = pc.a;
    int q = tid(gid, lt);
    if (q >= A.i[1]) return;
    ((int*)A.p[1])[q] = q < A.i[0] ? ((int*)A.p[0])[q] : 0;
}

ENTRY void gas_zero_slots(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 = int slots, p1.. = i1 fields (any 32-bit type), i0 = slot count
    Args* A = pc.a;
    uint t = tid(gid, lt);
    if (t >= uint(A.i[0]) * 512u) return;
    int s = ((int*)A.p[0])[t / 512u];
    for (int f = 1; f <= A.i[1]; f++) ((uint*)A.p[f])[s * 512 + int(t % 512u)] = 0u;
}

ENTRY void gas_copy(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    ((uint*)A.p[1])[n] = ((uint*)A.p[0])[n];
}

ENTRY void gas_fill(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    A.p[0][n] = A.s[0];
}

ENTRY void gas_scale(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // k_dissipate
{
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[0][n] = A.p[0][n] * A.s[0];
}

// ---------------------------------------------------------------------------------------------------------------
// advection (ops.py)
float3 backtrace(Grid* g, float* u, float* v, float* w, float3 p, float dt)
{
    float3 v0 = velocity(g, u, v, w, p);
    float3 mid = p - 0.5 * dt * v0;
    float3 v1 = velocity(g, u, v, w, mid);
    return p - dt * v1;
}

ENTRY void gas_advect(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3 src, p4 dst; s0 dt; i0 axis
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int axis = A.i[0];
    float3 p = point_of(g, axis, i, j, k);
    A.p[4][n] = sample(g, A.p[3], backtrace(g, A.p[0], A.p[1], A.p[2], p, A.s[0]), offset_of(axis));
}

ENTRY void gas_maccormack(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3 orig, p4 fwd, p5 back, p6 dst; s0 dt; i0 axis, i1 nonneg
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int axis = A.i[0];
    float3 p = point_of(g, axis, i, j, k);
    float3 q = backtrace(g, A.p[0], A.p[1], A.p[2], p, A.s[0]);
    float2 r = sample_range(g, A.p[3], q, offset_of(axis));
    float fwd = A.p[4][n];
    float x = fwd + 0.5 * (A.p[3][n] - A.p[5][n]);
    if (x < r.x || x > r.y) x = fwd;
    if (A.i[1] != 0) x = max(x, 0.0);
    A.p[6][n] = x;
}

int step_of(int axis, int along) { return axis == along ? 1 : 0; }

float face_speed(Grid* g, float* f, int axis, int i, int j, int k)
{
    if (outside_kind(g, i, j, k) == 2) return 0.0;
    int li = i - step_of(axis, 0), lj = j - step_of(axis, 1), lk = k - step_of(axis, 2);
    if (outside_kind(g, li, lj, lk) == 2) return 0.0;
    float wa = axis == 0 ? g.wx : (axis == 1 ? g.wy : g.wz);
    int m = index_n(g, i, j, k);
    if (m >= 0) return f[m] + wa;
    m = index_n(g, li, lj, lk);
    if (m >= 0) return f[m] + wa;
    return 0.0;
}

float mc_slope(float a, float b)
{
    if (a * b <= 0.0) return 0.0;
    float s = min(min(2.0 * abs(a), 0.5 * abs(a + b)), 2.0 * abs(b));
    return b < 0.0 ? -s : s;
}

float face_flux(Grid* g, float* u, float* v, float* w, float* f, int axis, int i, int j, int k, float dt)
{
    float s = axis == 0 ? face_speed(g, u, 0, i, j, k) : (axis == 1 ? face_speed(g, v, 1, i, j, k) : face_speed(g, w, 2, i, j, k));
    float c = s * dt * g.inv_dx;
    if (c == 0.0) return 0.0;
    int di = step_of(axis, 0), dj = step_of(axis, 1), dk = step_of(axis, 2);
    float fu = value_n(g, f, i - di, j - dj, k - dk);
    float fuu = value_n(g, f, i - 2 * di, j - 2 * dj, k - 2 * dk);
    float fd = value_n(g, f, i, j, k);
    if (c < 0.0)
    {
        fd = fu;
        fu = value_n(g, f, i, j, k);
        fuu = value_n(g, f, i + di, j + dj, k + dk);
    }
    return c * (fu + 0.5 * (1.0 - abs(c)) * mc_slope(fu - fuu, fd - fu));
}

ENTRY void gas_advect_flux(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3 src, p4 dst; s0 dt; i0 nonneg
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* u = A.p[0]; float* v = A.p[1]; float* w = A.p[2]; float* src = A.p[3];
    float dt = A.s[0];
    float x = src[n];
    x = x + face_flux(g, u, v, w, src, 0, i, j, k, dt) - face_flux(g, u, v, w, src, 0, i + 1, j, k, dt);
    x = x + face_flux(g, u, v, w, src, 1, i, j, k, dt) - face_flux(g, u, v, w, src, 1, i, j + 1, k, dt);
    x = x + face_flux(g, u, v, w, src, 2, i, j, k, dt) - face_flux(g, u, v, w, src, 2, i, j, k + 1, dt);
    if (A.i[0] != 0) x = max(x, 0.0);
    A.p[4][n] = x;
}

// what a face with Courant number c lets through of a field with values behind it (b2, b1) and ahead (a1, a2)
float limited_flux(float c, float b2, float b1, float a1, float a2)
{
    if (c == 0.0) return 0.0;
    float fu = c < 0.0 ? a1 : b1, fuu = c < 0.0 ? a2 : b2, fd = c < 0.0 ? b1 : a1;
    return c * (fu + 0.5 * (1.0 - abs(c)) * mc_slope(fu - fuu, fd - fu));
}

ENTRY void gas_advect_flux_all(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // gas_advect_flux for up to 6 fields at once, sharing the face speeds and lookups that cost most of it.
    // p0..2 u v w, p3..8 src, p9..14 dst; s0 dt; i0 fields, i1 bit per field: never below 0
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float dt = A.s[0];
    float cr[6];
    int m[15];
    for (int axis = 0; axis < 3; axis++)
    {
        int3 o = int3(step_of(axis, 0), step_of(axis, 1), step_of(axis, 2));
        cr[2 * axis] = face_speed(g, A.p[axis], axis, i, j, k) * dt * g.inv_dx;
        cr[2 * axis + 1] = face_speed(g, A.p[axis], axis, i + o.x, j + o.y, k + o.z) * dt * g.inv_dx;
        for (int q = 0; q < 5; q++)
            m[5 * axis + q] = index_n(g, i + (q - 2) * o.x, j + (q - 2) * o.y, k + (q - 2) * o.z);
    }
    for (int ch = 0; ch < A.i[0]; ch++)
    {
        float* src = A.p[3 + ch];
        float x = src[n];
        for (int axis = 0; axis < 3; axis++)
        {
            float v[5];
            for (int q = 0; q < 5; q++) { int e = m[5 * axis + q]; v[q] = e < 0 ? 0.0 : src[e]; }
            x = x + limited_flux(cr[2 * axis], v[0], v[1], v[2], v[3]) - limited_flux(cr[2 * axis + 1], v[1], v[2], v[3], v[4]);
        }
        if (((A.i[1] >> ch) & 1) != 0) x = max(x, 0.0);
        A.p[9 + ch][n] = x;
    }
}

// the value a face with Courant number c takes from behind it
float limited_face(float c, float b2, float b1, float a1, float a2)
{
    float fu = c < 0.0 ? a1 : b1, fuu = c < 0.0 ? a2 : b2, fd = c < 0.0 ? b1 : a1;
    return fu + 0.5 * (1.0 - abs(c)) * mc_slope(fu - fuu, fd - fu);
}

ENTRY void gas_advect_mass(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // gas_advect_flux_all for gas that keeps its own mass: faces carry mass, and heat and mixture shares ride on it, so
    // none is made or lost. Equal volumes at 1500 K and 300 K make gas of 500 K, five parts of it air; averaging by
    // volume made 900 K, half of it air, and flames twice too tall.
    // p0..2 u v w, p3..8 src (the first is the gas's density / ambient air's, less 1), p9..14 dst; s0 dt;
    // i0 fields, i1 bit per field: never below 0, i2 bit per field: a share (the rest is matter per volume)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float dt = A.s[0];
    float cr[6], r[15], mf[6];
    int m[15];
    float r0 = 1.0 + A.p[3][n];
    float mass = r0;
    for (int axis = 0; axis < 3; axis++)
    {
        int3 o = int3(step_of(axis, 0), step_of(axis, 1), step_of(axis, 2));
        cr[2 * axis] = face_speed(g, A.p[axis], axis, i, j, k) * dt * g.inv_dx;
        cr[2 * axis + 1] = face_speed(g, A.p[axis], axis, i + o.x, j + o.y, k + o.z) * dt * g.inv_dx;
        for (int q = 0; q < 5; q++)
        {
            int e = index_n(g, i + (q - 2) * o.x, j + (q - 2) * o.y, k + (q - 2) * o.z);
            m[5 * axis + q] = e;
            r[5 * axis + q] = e < 0 ? 1.0 : 1.0 + A.p[3][e];
        }
        int b = 5 * axis;
        mf[2 * axis] = limited_flux(cr[2 * axis], r[b], r[b + 1], r[b + 2], r[b + 3]);
        mf[2 * axis + 1] = limited_flux(cr[2 * axis + 1], r[b + 1], r[b + 2], r[b + 3], r[b + 4]);
        mass += mf[2 * axis] - mf[2 * axis + 1];
    }
    mass = max(mass, 0.02);
    A.p[9][n] = mass - 1.0;
    for (int h = 1; h < A.i[0]; h++)
    {
        float* src = A.p[3 + h];
        bool share = ((A.i[2] >> h) & 1) != 0;
        float x = share ? src[n] * r0 : src[n];
        for (int axis = 0; axis < 3; axis++)
        {
            float v[5];
            for (int q = 0; q < 5; q++) { int e = m[5 * axis + q]; v[q] = e < 0 ? 0.0 : src[e]; }
            float ca = cr[2 * axis], cb = cr[2 * axis + 1];
            if (share)
                x += mf[2 * axis] * limited_face(ca, v[0], v[1], v[2], v[3])
                     - mf[2 * axis + 1] * limited_face(cb, v[1], v[2], v[3], v[4]);
            else
                x += limited_flux(ca, v[0], v[1], v[2], v[3]) - limited_flux(cb, v[1], v[2], v[3], v[4]);
        }
        if (share) x /= mass;
        if (((A.i[1] >> h) & 1) != 0) x = max(x, 0.0);
        A.p[9 + h][n] = x;
    }
}

ENTRY void gas_fill_space(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // Gas swells until its mass at its temperature fills its voxel (constant pressure): burning, radiation and mixing
    // all come out of this one mismatch, and what one step leaves over the next one takes.
    // p0 density less 1, p1 temperature, p2 expansion (added to); s0 ambient, s1 share / dt
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float over = log(max((1.0 + A.p[0][n]) * (A.s[0] + max(A.p[1][n], 0.0)) / A.s[0], 0.02));
    A.p[2][n] += clamp(over, -1.0, 1.0) * A.s[1];
}

static const float BED_RIM = 0.4;  // as in gas/vk.py

// A patchy box bed dies away towards a rounded rim, by as much as it is patchy: with its full force up to a straight edge
// the edge burns brightest and the box shows.
float bed_taper(Pose t, float3 p, float patchy)
{
    float3 q = abs(to_local(t, p) / t.h);
    float rim = pow(pow(q.x, 2.5) + pow(q.y, 2.5), 0.4);
    return 1.0 + min(patchy, 1.0) * (clamp((1.0 - rim) / BED_RIM, 0.0, 1.0) - 1.0);
}

ENTRY void gas_bed(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // A fuel bed or wick gives off exactly its power as hot gas, whatever air blows through it.
    // p0 density less 1, p1 temperature, p2 fuel, p3 burnt; s0..9 transform + size, s10 gas given off [1/s, of ambient
    // density], s11 dt, s12 noise, s13 freq, s14 time, s15 its temperature; i0 shape, i1 seed, i2 heat, i3 full
    // temperature rise of a perfect mixture (both the bits of floats)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float3 p = cell_centre(g, i, j, k);
    float cv = clamp(0.5 - shape_sdf(A.i[0], pose_arr(A.s), p, A.p[4]) * g.inv_dx, 0.0, 1.0);
    if (cv <= 0.0) return;
    if (A.s[12] > 0.0)
    {
        float freq = A.s[13], time = A.s[14];
        float nz = noise(rand_init(A.i[1]), float4(p * freq + float3(0.0, 0.0, -1.3 * time * freq), 0.7 * time));
        cv *= clamp(1.0 + A.s[12] * nz, 0.0, 2.0);
        if (A.i[0] == 1) cv *= bed_taper(pose_arr(A.s), p, A.s[12]);
    }
    float had = max(1.0 + A.p[0][n], 0.02), more = cv * A.s[10] * A.s[11], now = had + more;
    float t = (had * A.p[1][n] + more * A.s[15]) / now;
    float f = (had * A.p[2][n] + more * BED_FUEL) / now;
    float b = (had * A.p[3][n] + more * (1.0 - BED_FUEL / FUEL_PURE)) / now;
    // embers keep it alight on some of its own fuel: heat K a unit, cap units fresh air can burn
    float heat = asfloat(A.i[2]), cap = asfloat(A.i[3]) / heat;
    float coal = min(max(A.s[15] - t, 0.0) / heat, min(f, max(1.0 - b - f / FUEL_PURE, 0.0) * cap));
    A.p[3][n] = min(b + coal * (1.0 / cap + 1.0 / FUEL_PURE), 1.0);
    A.p[2][n] = f - coal;
    A.p[1][n] = t + heat * coal;
    A.p[0][n] = now - 1.0;
}

float neighbour_or(Grid* g, float* f, int i, int j, int k, float own)
{
    int m = index_n(g, i, j, k);
    return m < 0 ? own : f[m];
}

ENTRY void gas_diffuse(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 f, p1 out; s0 a
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* f = A.p[0];
    float cc = f[n];
    float s = neighbour_or(g, f, i + 1, j, k, cc) + neighbour_or(g, f, i - 1, j, k, cc) + neighbour_or(g, f, i, j + 1, k, cc)
            + neighbour_or(g, f, i, j - 1, k, cc) + neighbour_or(g, f, i, j, k + 1, cc) + neighbour_or(g, f, i, j, k - 1, cc);
    A.p[1][n] = cc + A.s[0] * (s - 6.0 * cc);
}

// ---------------------------------------------------------------------------------------------------------------
// subgrid turbulence: Deardorff's eddy viscosity as FDS uses it (FDS Technical Reference, NIST SP 1018: Deardorff
// 1980): nu_t = C_v Delta sqrt(k_sgs), k_sgs = 1/2 |u_c - u_hat|^2, u_hat a 3x3x3 box test filter of the cell-centred
// velocity, Delta = dx. Heat, smoke and fuel diffuse with nu_t / Pr_t. Diffusion is conservative face fluxes, so a
// scalar's total is kept; a neighbour outside the active tiles adds no flux.
ENTRY void gas_centre_velocity(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w (faces), p3..5 out cx cy cz (cell centres, relative to the wind)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* u = A.p[0]; float* v = A.p[1]; float* w = A.p[2];
    A.p[3][n] = 0.5 * (u[n] + neighbour_or(g, u, i + 1, j, k, u[n]));
    A.p[4][n] = 0.5 * (v[n] + neighbour_or(g, v, i, j + 1, k, v[n]));
    A.p[5][n] = 0.5 * (w[n] + neighbour_or(g, w, i, j, k + 1, w[n]));
}

ENTRY void gas_sgs_viscosity(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 cx cy cz, p3 out nu_t; s0 C_v, s1 largest nu_t (the explicit diffusion's limit)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    if (index_n(g, i, j, k) < 0) { A.p[3][n] = 0.0; return; }
    float3 own = float3(A.p[0][n], A.p[1][n], A.p[2][n]);
    float3 sum = float3(0.0);
    for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++)
            for (int cc = -1; cc <= 1; cc++)
                sum += float3(neighbour_or(g, A.p[0], i + a, j + b, k + cc, own.x),
                              neighbour_or(g, A.p[1], i + a, j + b, k + cc, own.y),
                              neighbour_or(g, A.p[2], i + a, j + b, k + cc, own.z));
    float3 d = own - sum / 27.0;
    float ksgs = 0.5 * dot(d, d);
    A.p[3][n] = min(A.s[0] * g.dx * sqrt(ksgs), A.s[1]);
}

// nu_t where a field of this location lives: a cell (axis 3) or the face below the cell along axis
float nu_at(Grid* g, float* nu, int axis, int i, int j, int k)
{
    float c0 = value_n(g, nu, i, j, k);
    if (axis == 3) return c0;
    int3 o = int3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
    return 0.5 * (c0 + value_n(g, nu, i - o.x, j - o.y, k - o.z));
}

ENTRY void gas_diffuse_var(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 f, p1 nu_t (cells), p2 out; s0 dt / dx^2, s1 1 / Prandtl (1 for velocity); i0 location (0..2 face, 3 cell)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* f = A.p[0]; float* nu = A.p[1];
    int axis = A.i[0];
    float f0 = f[n];
    if (index_n(g, i, j, k) < 0) { A.p[2][n] = f0; return; }  // tile padding past the domain: not part of the flow
    float n0 = nu_at(g, nu, axis, i, j, k);
    float acc = 0.0;
    for (int q = 0; q < 6; q++)
    {
        int3 o = int3(0);
        o[q >> 1] = (q & 1) == 0 ? -1 : 1;
        int m = index_n(g, i + o.x, j + o.y, k + o.z);
        if (m < 0) continue;
        float coef = 0.5 * (n0 + nu_at(g, nu, axis, i + o.x, j + o.y, k + o.z));
        acc += coef * (f[m] - f0);
    }
    A.p[2][n] = f0 + A.s[0] * A.s[1] * acc;
}

// ambient air's density over the gas's, from its temperature (amb > 0) or its own density less 1 (amb = 0)
float warmth_at(Grid* g, float* temp, float amb, int loc, int i, int j, int k)
{
    if (amb <= 0.0) return 1.0 / max(1.0 + value_n(g, temp, i, j, k), 0.02);
    float t0 = max(value_n(g, temp, i, j, k), 0.0);
    if (loc >= 3) return amb + t0;
    return amb + 0.5 * (t0 + max(value_n(g, temp, i - step_of(loc, 0), j - step_of(loc, 1), k - step_of(loc, 2)), 0.0));
}

ENTRY void gas_diffuse_mass(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // gas_diffuse_var by mass, for up to 4 shares (or a velocity) at once: cold air at a flame's edge is five times as
    // dense as the flame, so what a face lets through weighs by its density and changes thin hot gas the most.
    // p0 nu (cells), p1 temperature, or density less 1 where s2 = 0 (cells only), p2..5 f, p6..9 out; s0 dt / dx^2, s1 1 / Prandtl, s2 ambient; i0 location, i1 fields
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int loc = A.i[0], many = A.i[1];
    float f0[4], acc[4];
    for (int h = 0; h < 4; h++) { f0[h] = h < many ? A.p[2 + h][n] : 0.0; acc[h] = 0.0; }
    if (index_n(g, i, j, k) >= 0)
    {
        float w0 = warmth_at(g, A.p[1], A.s[2], loc, i, j, k);
        float m0 = nu_at(g, A.p[0], loc, i, j, k) / w0;
        for (int q = 0; q < 6; q++)
        {
            int3 o = int3(0);
            o[q >> 1] = (q & 1) == 0 ? -1 : 1;
            int m = index_n(g, i + o.x, j + o.y, k + o.z);
            if (m < 0) continue;
            float m1 = nu_at(g, A.p[0], loc, i + o.x, j + o.y, k + o.z)
                       / warmth_at(g, A.p[1], A.s[2], loc, i + o.x, j + o.y, k + o.z);
            float coef = 0.5 * (m0 + m1) * w0;
            for (int h = 0; h < many; h++) acc[h] += coef * (A.p[2 + h][m] - f0[h]);
        }
    }
    for (int h = 0; h < many; h++) A.p[6 + h][n] = f0[h] + A.s[0] * A.s[1] * acc[h];
}

// inflow turbulence on an emitter: the horizontal air velocity in the source and a shell round it is pulled
// toward divergence-free curl noise of a stated intensity and integral length (the source size), changing on the
// eddy turnover time; real plumes and jets are never laminar symmetric columns (judges 2026-12-17: Mara, Ilse)
ENTRY void gas_inflow_turbulence(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w; s0..9 transform + size, s10 amplitude [m/s], s11 1/length, s12 time / turnover, s13 shell [m];
    // i0 shape, i1 seed
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    uint state = rand_init(A.i[1]);
    for (int axis = 0; axis < 2; axis++)
    {
        float3 p = face_centre(g, axis, i, j, k);
        float cv = clamp(0.5 - (shape_sdf(A.i[0], pose_arr(A.s), p, A.p[4]) - A.s[13]) * g.inv_dx, 0.0, 1.0);
        if (cv <= 0.0) continue;
        float3 cn = curlnoise(state, float4(p * A.s[11], A.s[12]), 2u, 2.0, 0.5);
        float target = A.s[10] * cn[axis] - wind(g)[axis];
        A.p[axis][n] = wlerp(A.p[axis][n], target, 0.5 * cv);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// forces (ops.py, combustion.py)
ENTRY void gas_buoyancy(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 temp, p1 dens, p2..4 u v w; s0..2 gravity, s3 ambient, s4 lift, s5 weight, s6 dt
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* temp = A.p[0]; float* dens = A.p[1];
    float t0 = value_n(g, temp, i, j, k), d0 = value_n(g, dens, i, j, k);
    float tx = 0.5 * (t0 + value_n(g, temp, i - 1, j, k));
    float ty = 0.5 * (t0 + value_n(g, temp, i, j - 1, k));
    float tz = 0.5 * (t0 + value_n(g, temp, i, j, k - 1));
    float dxs = 0.5 * (d0 + value_n(g, dens, i - 1, j, k));
    float dys = 0.5 * (d0 + value_n(g, dens, i, j - 1, k));
    float dzs = 0.5 * (d0 + value_n(g, dens, i, j, k - 1));
    float amb = A.s[3], lift = A.s[4], weight = A.s[5], dt = A.s[6];
    A.p[2][n] = A.p[2][n] + dt * A.s[0] * (weight * dxs - lift * tx / (amb + max(tx, 0.0)));
    A.p[3][n] = A.p[3][n] + dt * A.s[1] * (weight * dys - lift * ty / (amb + max(ty, 0.0)));
    A.p[4][n] = A.p[4][n] + dt * A.s[2] * (weight * dzs - lift * tz / (amb + max(tz, 0.0)));
}

ENTRY void gas_add_velocity(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[0][n] = A.p[0][n] + A.s[0];
    A.p[1][n] = A.p[1][n] + A.s[1];
    A.p[2][n] = A.p[2][n] + A.s[2];
}

float3 centre_velocity(Grid* g, float* u, float* v, float* w, int i, int j, int k)
{
    return float3(0.5 * (value_n(g, u, i, j, k) + value_n(g, u, i + 1, j, k)),
                  0.5 * (value_n(g, v, i, j, k) + value_n(g, v, i, j + 1, k)),
                  0.5 * (value_n(g, w, i, j, k) + value_n(g, w, i, j, k + 1)));
}

ENTRY void gas_curl(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3..5 cx cy cz, p6 mag
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* u = A.p[0]; float* v = A.p[1]; float* w = A.p[2];
    float h = 0.5 * g.inv_dx;
    float3 xp = centre_velocity(g, u, v, w, i + 1, j, k);
    float3 xm = centre_velocity(g, u, v, w, i - 1, j, k);
    float3 yp = centre_velocity(g, u, v, w, i, j + 1, k);
    float3 ym = centre_velocity(g, u, v, w, i, j - 1, k);
    float3 zp = centre_velocity(g, u, v, w, i, j, k + 1);
    float3 zm = centre_velocity(g, u, v, w, i, j, k - 1);
    float3 cv = float3((yp.z - ym.z) * h - (zp.y - zm.y) * h, (zp.x - zm.x) * h - (xp.z - xm.z) * h,
                       (xp.y - xm.y) * h - (yp.x - ym.x) * h);
    A.p[3][n] = cv.x;
    A.p[4][n] = cv.y;
    A.p[5][n] = cv.z;
    A.p[6][n] = length(cv);
}

float3 confinement_at(Grid* g, float* cx, float* cy, float* cz, float* mag, float* mask, int i, int j, int k)
{
    float h = 0.5 * g.inv_dx;
    float3 gr = float3((value_n(g, mag, i + 1, j, k) - value_n(g, mag, i - 1, j, k)) * h,
                       (value_n(g, mag, i, j + 1, k) - value_n(g, mag, i, j - 1, k)) * h,
                       (value_n(g, mag, i, j, k + 1) - value_n(g, mag, i, j, k - 1)) * h);
    float l = length(gr);
    if (l < 1.0e-8) return float3(0.0);
    float3 nrm = gr / l;
    float3 om = float3(value_n(g, cx, i, j, k), value_n(g, cy, i, j, k), value_n(g, cz, i, j, k));
    return cross(nrm, om) * g.dx * value_n(g, mask, i, j, k);
}

ENTRY void gas_confine(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 cx cy cz, p3 mag, p4 mask, p5..7 u v w; s0 eps, s1 dt
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* cx = A.p[0]; float* cy = A.p[1]; float* cz = A.p[2]; float* mag = A.p[3]; float* mask = A.p[4];
    float3 f = confinement_at(g, cx, cy, cz, mag, mask, i, j, k);
    float3 fx = confinement_at(g, cx, cy, cz, mag, mask, i - 1, j, k);
    float3 fy = confinement_at(g, cx, cy, cz, mag, mask, i, j - 1, k);
    float3 fz = confinement_at(g, cx, cy, cz, mag, mask, i, j, k - 1);
    float s = A.s[0] * A.s[1];
    A.p[5][n] = A.p[5][n] + s * 0.5 * (f.x + fx.x);
    A.p[6][n] = A.p[6][n] + s * 0.5 * (f.y + fy.y);
    A.p[7][n] = A.p[7][n] + s * 0.5 * (f.z + fz.z);
}

ENTRY void gas_mask(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 a, p1 b, p2 out; s0 sa, s1 sb
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[2][n] = clamp(max(A.p[0][n] * A.s[0], A.p[1][n] * A.s[1]), 0.0, 1.0);
}

// More swirl where it burns: the mask becomes s0 mask + s1 (0 below 500 K over the air, 1 from 1000 K)
ENTRY void gas_mask_fire(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 mask, p1 temperature; s0 vorticity, s1 flame vorticity
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[0][n] = A.s[0] * A.p[0][n] + A.s[1] * smoothstep(500.0, 1000.0, A.p[1][n]);
}

ENTRY void gas_combust(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 fuel, p1 temp, p2 dens, p3 flame, p4 expansion; s0 ignition, s1 ramp_k, s2 rate, s3 heat, s4 tmax,
    // s5 soot, s6 flame_gain, s7 grow, s8 dt
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float f = A.p[0][n];
    if (f <= 0.0) return;
    float t = A.p[1][n];
    float ramp = clamp((t - A.s[0]) / A.s[1], 0.0, 1.0);
    if (ramp <= 0.0) return;
    float burn = f * (1.0 - exp(-A.s[2] * ramp * A.s[8]));
    A.p[0][n] = f - burn;
    A.p[1][n] = min(t + A.s[3] * burn, max(A.s[4], t));
    A.p[2][n] = A.p[2][n] + A.s[5] * burn;
    A.p[3][n] = A.p[3][n] + A.s[6] * burn;
    A.p[4][n] = A.p[4][n] + A.s[7] * burn / A.s[8];
}

// ---------------------------------------------------------------------------------------------------------------
// burning with oxygen (docs/PYRO.md "Burning with oxygen"). Channels: fuel [units: one heats its voxel by `heat` K],
// temp [K above ambient], dens (smoke), flame = glowing soot [parts per million by volume], burnt = share of the air
// that is burnt gas (0 = fresh air, which is what an empty tile reads).
static const float BED_FUEL = 8.7;  // as in gas/vk.py
static const float FUEL_PURE = 19.0;     // units in undiluted fuel gas (46 MJ/kg over air's rho cp at 1600 K a unit)
static const float SOOT_OH = 0.3;  // of the burn-off in fresh air
static const float SOOT_MOST = 12.0;     // ppm: growth stops as the soot ages (flames of wood, wax and oil hold 1 to 10)
static const float SMOKE_PER_PPM = 2.6;  // smoke density one ppm of cold soot is (8.7 m^2/g against the look's 6 /m)
static const float SIGMA_RAD = 5.670374e-8;

ENTRY void gas_burn_air(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 fuel, p1 temp, p2 dens, p3 flame, p4 expansion, p5 burnt, p6 nu_t; s0 ignition, s1 ramp_k, s2 heat, s3 full
    // temperature rise of a perfect mixture, s4 smoke kept, s5 grow, s6 dt, s7 ambient, s8 soot formed [ppm/s],
    // s9 soot burned off [1/s], s10 C_v of nu_t, s11 g, s12 radiation; i0 has nu_t
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float t = A.p[1][n], f = A.p[0][n], soot = A.p[3][n];
    if (f <= 0.0 && soot <= 0.0 && t < 1.0) return;
    float dt = A.s[6], amb = A.s[7], t0 = t;
    float cap = A.s[3] / A.s[2];  // fuel units fresh air can burn
    float air = clamp(1.0 - A.p[5][n] - f / FUEL_PURE, 0.0, 1.0);
    // mixing rate (FDS): the fastest of molecular mixing, subgrid eddies and buoyant acceleration across a voxel
    float dm = 2.0e-5 * pow((amb + t) / 293.0, 1.7);
    float rate = max(dm * g.inv_dx * g.inv_dx, sqrt(0.5 * max(A.s[11], 0.1) / g.dx));
    if (A.i[0] != 0)
        rate = max(rate, 0.8165 * A.p[6][n] / (A.s[10] * g.dx * 0.4 * g.dx));  // sqrt(2 k / 3) / (0.4 dx)
    float ramp = clamp((t - A.s[0]) / A.s[1], 0.0, 1.0);
    // too little oxygen puts a flame out (13.5 % by volume in cold air, less the hotter it is)
    float lean = 0.64 * clamp(1.0 - t / 1400.0, 0.0, 1.0);
    if (air < lean) ramp = 0.0;
    float burn = min(f, air * cap) * ramp * (1.0 - exp(-rate * dt));
    f -= burn;
    A.p[0][n] = f;
    A.p[5][n] = min(A.p[5][n] + burn * (1.0 / cap + 1.0 / FUEL_PURE), 1.0);
    t += A.s[2] * burn;
    air = clamp(air - burn / cap, 0.0, 1.0);
    float tk = amb + t;
    // soot: forms from hot fuel short of air, burns off where there is air, turns to smoke once it stops glowing
    float hot = smoothstep(1250.0, 1600.0, tk) * (1.0 - smoothstep(2100.0, 2400.0, tk));
    soot += A.s[8] * min(f / cap, 2.0) * (1.0 - air) * (1.0 - air) * hot * max(1.0 - soot / SOOT_MOST, 0.0) * dt;
    // off where there is air, and where the fuel has just run out: there the flame's own OH eats it, air or not
    float eaten = max(air, SOOT_OH * (1.0 - smoothstep(0.0, 0.3, f)));
    // (Nagle and Strickland-Constable's activation energy: a cooler tip keeps glowing where an 1800 K sheet eats it)
    soot *= exp(-A.s[9] * eaten * min(exp(19800.0 * (1.0 / 1800.0 - 1.0 / tk)), 3.0) * dt);
    float cold = soot * (1.0 - exp(-20.0 * (1.0 - smoothstep(900.0, 1150.0, tk)) * dt));
    soot -= cold;
    A.p[2][n] += A.s[4] * SMOKE_PER_PPM * cold;
    A.p[3][n] = soot;
    // heat radiated away: soot (Planck mean, 1.81e-3 T per ppm) and hot CO2 / H2O, thinned by what is reabsorbed
    float kap = A.s[12] * (1.81e-3 * tk * soot + 0.6 * A.p[5][n]);
    kap /= 1.0 + 0.1 * kap;
    float rad = 4.0 * kap * SIGMA_RAD * tk / 4.2e5;  // rho cp = 4.2e5 / T at one atmosphere
    tk = max(tk * pow(1.0 + 3.0 * rad * tk * tk * tk * dt, -1.0 / 3.0), min(tk, amb));
    A.p[1][n] = tk - amb;
    // the gas swells with its temperature (constant pressure)
    A.p[4][n] += A.s[5] * log(tk / (amb + t0)) / dt;
}

ENTRY void gas_undilute(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 field, p1 expansion the air moved with; s0 dt. The flux advection keeps field x volume, so swelling gas thins
    // it: right for soot and smoke, wrong for a temperature or a mixture share, which this puts back.
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[0][n] *= exp(clamp(A.p[1][n] * A.s[0], -1.0, 1.0));
}

ENTRY void gas_molecular(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 nu, p1 temp; s0 ambient, s1 largest nu, s2 add to what is there (1) or not (0): hot air's own mixing
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float m = 1.5e-5 * pow((A.s[0] + max(A.p[1][n], 0.0)) / 293.0, 1.7);
    A.p[0][n] = min(A.p[0][n] * A.s[2] + m, A.s[1]);
}

// ---------------------------------------------------------------------------------------------------------------
// fine gas over coarser air (GasSettings.split; Stomakhin et al. 2026): heat, fuel, oxygen and soot live on voxels half
// the size of the ones the air and its pressure are solved on
ENTRY void gas_prolong(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // over the fine grid; p0 coarse field, p1 fine out; s0 scale; i0 location (0..2 face, 3 cell); g2 = coarse grid
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[1][n] = A.s[0] * sample(A.g2, A.p[0], point_of(g, A.i[0], i, j, k), offset_of(A.i[0]));
}

ENTRY void gas_restrict(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // over the coarse grid; p0 fine field, p1 coarse out, p2 child table; s0 ambient [K]: above 0 the field is a
    // temperature and the mean keeps its lift, not its kelvins; g2 = fine grid
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    Grid* f = A.g2;
    int* child = (int*)A.p[2];
    float s = 0.0, amb = A.s[0];
    for (int q = 0; q < 8; q++)
    {
        int m = child_index(f, child, n >> 9, home_tile, 2 * i + (q >> 2), 2 * j + ((q >> 1) & 1), 2 * k + (q & 1));
        if (m < 0) continue;
        float x = A.p[0][m];
        s += amb > 0.0 ? x / (amb + max(x, 0.0)) : x;
    }
    s *= 0.125;
    A.p[1][n] = amb > 0.0 ? amb * s / max(1.0 - s, 0.01) : s;
}

// Swirls the coarse air cannot hold, as strong as its subgrid energy says: the curl of a noise potential kept on the
// voxel edges, so the added air is free of divergence to rounding. nu (already scaled to this grid) gives the energy.
float swirl_edge(Grid* g, float* nu, uint state, int axis, int i, int j, int k, float freq, float3 shift, float time)
{
    float3 p = origin(g) + float3(float(i), float(j), float(k)) * g.dx;
    p[axis] += 0.5 * g.dx;
    int a = axis == 0 ? 0 : 1, b = axis == 1 ? 0 : 1, c = axis == 2 ? 0 : 1;
    float e = 0.25 * (value_n(g, nu, i, j, k) + value_n(g, nu, i - a, j - b, k - c)
            + (axis == 0 ? value_n(g, nu, i, j - 1, k) + value_n(g, nu, i, j, k - 1)
             : axis == 1 ? value_n(g, nu, i - 1, j, k) + value_n(g, nu, i, j, k - 1)
                         : value_n(g, nu, i - 1, j, k) + value_n(g, nu, i, j - 1, k)));
    if (e <= 0.0) return 0.0;
    return e * noise(state + uint(axis) * 7919u, float4((p - shift) * freq, time));
}

ENTRY void gas_swirl(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 fine u v w (added to), p3 fine nu; s0 potential per nu, s1 1 / swirl size, s2 time in turnovers, s3..5 how
    // far the noise has been carried; i0 seed
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    uint st = rand_init(A.i[0]);
    float* nu = A.p[3];
    float f = A.s[1], t = A.s[2], q = A.s[0] * g.inv_dx;
    float3 h = float3(A.s[3], A.s[4], A.s[5]);
    float x0 = swirl_edge(g, nu, st, 0, i, j, k, f, h, t), y0 = swirl_edge(g, nu, st, 1, i, j, k, f, h, t),
          z0 = swirl_edge(g, nu, st, 2, i, j, k, f, h, t);
    A.p[0][n] += q * (swirl_edge(g, nu, st, 2, i, j + 1, k, f, h, t) - z0 - swirl_edge(g, nu, st, 1, i, j, k + 1, f, h, t) + y0);
    A.p[1][n] += q * (swirl_edge(g, nu, st, 0, i, j, k + 1, f, h, t) - x0 - swirl_edge(g, nu, st, 2, i + 1, j, k, f, h, t) + z0);
    A.p[2][n] += q * (swirl_edge(g, nu, st, 1, i + 1, j, k, f, h, t) - y0 - swirl_edge(g, nu, st, 0, i, j + 1, k, f, h, t) + x0);
}

ENTRY void gas_swell(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3 out: how fast the gas in a voxel swells [1/s] with the very faces the fluxes use
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[3][n] = g.inv_dx * (face_speed(g, A.p[0], 0, i + 1, j, k) - face_speed(g, A.p[0], 0, i, j, k)
                          + face_speed(g, A.p[1], 1, i, j + 1, k) - face_speed(g, A.p[1], 1, i, j, k)
                          + face_speed(g, A.p[2], 2, i, j, k + 1) - face_speed(g, A.p[2], 2, i, j, k));
}

float heat_mask(Grid* g, float* temp, float* flame, int has_flame, float heat_scale, int i, int j, int k)
{
    if (heat_scale <= 0.0) return 1.0;
    float m = value_n(g, temp, i, j, k) * heat_scale;
    if (has_flame != 0) m = m + value_n(g, flame, i, j, k);
    return clamp(m, 0.0, 1.0);
}

ENTRY void gas_turbulence(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 temp, p1 flame, p2..4 u v w; s0 strength, s1 freq, s2 speed, s3 heat_scale, s4 time, s5 dt; i0 has_flame, i1 seed
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    uint state = rand_init(A.i[1]);
    for (int axis = 0; axis < 3; axis++)
    {
        int a = i, b = j, cc = k;
        if (axis == 0) a = i - 1; else if (axis == 1) b = j - 1; else cc = k - 1;
        float m = 0.5 * (heat_mask(g, A.p[0], A.p[1], A.i[0], A.s[3], i, j, k) + heat_mask(g, A.p[0], A.p[1], A.i[0], A.s[3], a, b, cc));
        if (m > 0.0)
        {
            float3 p = face_centre(g, axis, i, j, k) * A.s[1];
            float3 cn = curlnoise(state, float4(p, A.s[4] * A.s[2]), 2u, 2.0, 0.5);
            float dv = A.s[0] * m * A.s[5] * cn[axis];
            A.p[2 + axis][n] = A.p[2 + axis][n] + dv;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// sources (sources.py): transform = position + quaternion xyzw in s0..6, size s7..9
float3 qrot(float4 q, float3 v)
{
    float3 u = q.xyz;
    return v + 2.0 * cross(u, cross(u, v) + q.w * v);
}
struct Pose { float3 c; float4 q; float3 h; };
Pose pose_ptr(float* s) { Pose o; o.c = float3(s[0], s[1], s[2]); o.q = float4(s[3], s[4], s[5], s[6]); o.h = float3(s[7], s[8], s[9]); return o; }
Pose pose_arr(float s[16]) { Pose o; o.c = float3(s[0], s[1], s[2]); o.q = float4(s[3], s[4], s[5], s[6]); o.h = float3(s[7], s[8], s[9]); return o; }

float3 to_local(Pose t, float3 p) { return qrot(float4(-t.q.xyz, t.q.w), p - t.c); }

// distances over the shape's box (gas/shape.py Field): 3 counts, 3 spacings, 2 spare, then the values, x fastest
float grid_sdf(float* f, float3 q)
{
    float3 n = float3(f[0], f[1], f[2]), h = float3(f[3], f[4], f[5]);
    float3 at = q / h + 0.5 * (n - 1.0);
    float3 c = clamp(at, float3(0.0), n - 1.0);
    float3 lo = min(floor(c), n - 2.0), w = c - lo;
    int nx = int(n.x), row = nx * int(n.y);
    int o = 8 + int(lo.x) + nx * int(lo.y) + row * int(lo.z);
    float a = lerp(lerp(f[o], f[o + 1], w.x), lerp(f[o + nx], f[o + nx + 1], w.x), w.y);
    o += row;
    float b = lerp(lerp(f[o], f[o + 1], w.x), lerp(f[o + nx], f[o + nx + 1], w.x), w.y);
    return lerp(a, b, w.z) + length((at - c) * h);
}

// balls drawn out along paths: how many, 7 spare, then two ends, radius and a spare each
float capsules_sdf(float* f, float3 p)
{
    float d = 1.0e30;
    int n = int(f[0]);
    for (int c = 0; c < n; c++)
    {
        float* r = f + 8 + 8 * c;
        float3 a = float3(r[0], r[1], r[2]), ab = float3(r[3], r[4], r[5]) - a;
        float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1.0e-12), 0.0, 1.0);
        d = min(d, length(p - a - t * ab) - r[6]);
    }
    return d;
}

float shape_sdf(int shape, Pose t, float3 p, float* field)
{
    if (shape == 3) return capsules_sdf(field, p);
    float3 q = to_local(t, p);
    if (shape == 0) return length(q) - t.h.x;
    if (shape == 2) return grid_sdf(field, q);
    float3 d = abs(q) - t.h;
    float outside = length(max(d, float3(0.0)));
    float inside = min(max(d.x, max(d.y, d.z)), 0.0);
    return outside + inside;
}

ENTRY void gas_emit_scalar(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 f, p4 the shape's field, p1 density less 1 (i3 = 1: the amount is for gas of ambient density, shared by what is there);
    // s0..9 transform + size, s10 amount, s11 dt, s12 noise, s13 freq, s14 time; i0 shape, i1 mode, i2 seed
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float3 p = cell_centre(g, i, j, k);
    float cv = clamp(0.5 - shape_sdf(A.i[0], pose_arr(A.s), p, A.p[4]) * g.inv_dx, 0.0, 1.0);
    if (cv <= 0.0) return;
    float nz_amount = A.s[12];
    if (nz_amount > 0.0)
    {
        uint state = rand_init(A.i[2]);
        float freq = A.s[13], time = A.s[14];
        float3 q = p * freq + float3(0.0, 0.0, -1.3 * time * freq);
        float nz = 0.5 + 0.5 * noise(state, float4(q, 0.7 * time));
        cv = cv * clamp(1.0 - nz_amount + 2.0 * nz_amount * nz, 0.0, 1.0);
    }
    if (A.i[1] == 2) A.p[0][n] = A.p[0][n] * (1.0 - cv);  // remove
    else if (A.i[1] == 0) A.p[0][n] = max(A.p[0][n], A.s[10] * cv);
    else A.p[0][n] = A.p[0][n] + A.s[10] * cv * A.s[11] / (A.i[3] != 0 ? max(1.0 + A.p[1][n], 0.02) : 1.0);
}

ENTRY void gas_emit_velocity(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w; s0..9 transform + size, s10..12 velocity, s13..15 spin; i0 shape, i1 speed out of the surface,
    // i2 speed along the shape's Z, i3 how far that fans out, as a tangent (floats)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float3 centre = float3(A.s[0], A.s[1], A.s[2]);
    float3 vel = float3(A.s[10], A.s[11], A.s[12]);
    float3 spin = float3(A.s[13], A.s[14], A.s[15]);
    for (int axis = 0; axis < 3; axis++)
    {
        float3 p = face_centre(g, axis, i, j, k);
        float cv = clamp(0.5 - shape_sdf(A.i[0], pose_arr(A.s), p, A.p[4]) * g.inv_dx, 0.0, 1.0);
        if (cv > 0.0)
        {
            float3 target = vel + cross(spin, p - centre) - wind(g);
            Pose t = pose_arr(A.s);
            if (A.i[2] != 0)
            {
                float3 q = to_local(t, p) / max(t.h, float3(1.0e-6));
                target += qrot(t.q, normalize(float3(asfloat(A.i[3]) * q.xy, 1.0))) * asfloat(A.i[2]);
            }
            if (A.i[1] != 0)
            {
                float e = 0.5 * g.dx;
                float3 out_n = float3(shape_sdf(A.i[0], t, p + float3(e, 0.0, 0.0), A.p[4]) - shape_sdf(A.i[0], t, p - float3(e, 0.0, 0.0), A.p[4]),
                                      shape_sdf(A.i[0], t, p + float3(0.0, e, 0.0), A.p[4]) - shape_sdf(A.i[0], t, p - float3(0.0, e, 0.0), A.p[4]),
                                      shape_sdf(A.i[0], t, p + float3(0.0, 0.0, e), A.p[4]) - shape_sdf(A.i[0], t, p - float3(0.0, 0.0, e), A.p[4]));
                target += out_n / max(length(out_n), 1.0e-6 * g.dx) * asfloat(A.i[1]);
            }
            A.p[axis][n] = wlerp(A.p[axis][n], target[axis], cv);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// walls and projection (ops.py)
bool open_above(Grid* g, int i, int j, int k)
{
    if (index_n(g, i, j, k) >= 0) return false;
    return !beyond(g, i, j, k);
}

ENTRY void gas_kinds(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 solid, p1 kind
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[1];
    int kd = 1;
    if (A.p[0][n] > 0.5) kd = 2;
    else if (open_above(g, i + 1, j, k) || open_above(g, i, j + 1, k) || open_above(g, i, j, k + 1)) kd = 0;
    kind[n] = kd;
}

bool face_solid(Grid* g, int* kind, int axis, int i, int j, int k)
{
    int a = kind_at(g, kind, i, j, k);
    int b = axis == 0 ? kind_at(g, kind, i - 1, j, k) : (axis == 1 ? kind_at(g, kind, i, j - 1, k) : kind_at(g, kind, i, j, k - 1));
    return a == 2 || b == 2;
}

ENTRY void gas_enforce_solid(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1..3 su sv sw, p4..6 u v w
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[0];
    if (face_solid(g, kind, 0, i, j, k)) A.p[4][n] = A.p[1][n] - g.wx;
    if (face_solid(g, kind, 1, i, j, k)) A.p[5][n] = A.p[2][n] - g.wy;
    if (face_solid(g, kind, 2, i, j, k)) A.p[6][n] = A.p[3][n] - g.wz;
}

float upper_face(Grid* g, float* f, int n, int i, int j, int k)
{
    int m = index_n(g, i, j, k);
    if (m >= 0) return f[m];
    if (outside_kind(g, i, j, k) == 2) return 0.0;
    return f[n];
}

ENTRY void gas_divergence(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1..3 u v w, p4 expansion, p5 rhs; i0 use_expansion
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[0];
    if (kind[n] != 1) { A.p[5][n] = 0.0; return; }
    float* u = A.p[1]; float* v = A.p[2]; float* w = A.p[3];
    float d = (upper_face(g, u, n, i + 1, j, k) - u[n] + upper_face(g, v, n, i, j + 1, k) - v[n]
             + upper_face(g, w, n, i, j, k + 1) - w[n]) * g.inv_dx;
    if (A.i[0] != 0) d = d - A.p[4][n];
    A.p[5][n] = -d * g.dx * g.dx;
}

float pressure_at(Grid* g, int* kind, float* p, int i, int j, int k)
{
    int m = index_n(g, i, j, k);
    if (m < 0) return 0.0;
    if (kind[m] != 1) return 0.0;
    return p[m];
}

ENTRY void gas_subtract_gradient(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 p, p2..4 u v w
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[0]; float* p = A.p[1];
    float pcen = kind[n] != 1 ? 0.0 : p[n];
    float s = g.inv_dx;
    if (!face_solid(g, kind, 0, i, j, k)) A.p[2][n] = A.p[2][n] - (pcen - pressure_at(g, kind, p, i - 1, j, k)) * s;
    if (!face_solid(g, kind, 1, i, j, k)) A.p[3][n] = A.p[3][n] - (pcen - pressure_at(g, kind, p, i, j - 1, k)) * s;
    if (!face_solid(g, kind, 2, i, j, k)) A.p[4][n] = A.p[4][n] - (pcen - pressure_at(g, kind, p, i, j, k - 1)) * s;
}

// Hot gas is light: a pressure slope pushes it (ambient + T) / ambient times as hard as cold air, up to 8 times in a
// flame. That is what rolls a fire's edge into puffs. The projection keeps its constant coefficients (Dodd and Ferrante
// 2014): it solves with the lightest gas's push, and the difference is put in here from the last steps' pressure.
ENTRY void gas_light_push(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 pressure / ambient density, p2 the same a step earlier, p3 temperature, p4..6 u v w; s0 ambient, s1 the
    // lightest gas's push, s2 dt, s3 dt / the last step's; s4..6 gravity x lift
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[0];
    float amb = A.s[0];
    float ph = kind[n] != 1 ? 0.0 : A.p[1][n] + A.s[3] * (A.p[1][n] - A.p[2][n]);
    float r0 = amb / (amb + max(value_n(g, A.p[3], i, j, k), 0.0));
    for (int axis = 0; axis < 3; axis++)
    {
        int3 o = int3(step_of(axis, 0), step_of(axis, 1), step_of(axis, 2));
        if (face_solid(g, kind, axis, i, j, k)) continue;
        int a = i - o.x, b = j - o.y, cc = k - o.z;
        float r1 = amb / (amb + max(value_n(g, A.p[3], a, b, cc), 0.0));
        float light = 2.0 / (r0 + r1);
        float pl = pressure_at(g, kind, A.p[1], a, b, cc);
        pl += A.s[3] * (pl - pressure_at(g, kind, A.p[2], a, b, cc));
        A.p[4 + axis][n] += A.s[2] * (A.s[4 + axis] * (1.0 - light) - (light - A.s[1]) * (ph - pl) * g.inv_dx);
    }
}

ENTRY void gas_keep_pressure(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 the solve's pressure, p1 pressure / ambient density, p2 the same a step earlier; s0 1 / (dt x lightest push)
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    A.p[2][n] = A.p[1][n];
    A.p[1][n] = A.p[0][n] * A.s[0];
}

ENTRY void gas_centre_component(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 f, p1 out; i0 axis
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* f = A.p[0];
    int axis = A.i[0];
    if (axis == 0) A.p[1][n] = 0.5 * (f[n] + upper_face(g, f, n, i + 1, j, k)) + g.wx;
    else if (axis == 1) A.p[1][n] = 0.5 * (f[n] + upper_face(g, f, n, i, j + 1, k)) + g.wy;
    else A.p[1][n] = 0.5 * (f[n] + upper_face(g, f, n, i, j, k + 1)) + g.wz;
}

// ---------------------------------------------------------------------------------------------------------------
// per-tile maxima and sums: one group of 64 threads per tile (8 voxels each), a fixed tree in groupshared
groupshared float red[64];

float tree(uint l, float x, int op)  // op 0 sum, 1 max
{
    red[l] = x;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (l < s) red[l] = op == 0 ? red[l] + red[l + s] : max(red[l], red[l + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    return red[0];
}

[shader("compute")][numthreads(64, 1, 1)]
void gas_tile_reduce(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // one group per active tile (gid flat = tile). i0 what: 0 max |p0| over i1 fields p0..p3, 1 max face speed
    // (p0..2), 2 max total Courant speed (p0..2), 3 dot(p0, p1), 4 max |p0| (guarded), 5 sum p0. Out: p4[tile]
    Args* A = pc.a; Grid* g = pc.g;
    uint t = group_flat(gid);
    if (t >= uint(g.n_active)) return;
    if (A.i[0] == 4 && A.flag[0] != 0) return;
    int slot = g.active[t];
    int3 tc = int3(g.slot_coord[3 * slot], g.slot_coord[3 * slot + 1], g.slot_coord[3 * slot + 2]);
    set_home(g, slot, tc);  // face_speed reads the faces next to this tile's voxels
    int what = A.i[0];
    float acc = 0.0;
    for (int e = 0; e < 8; e++)
    {
        int q = int(lt.x) * 8 + e;
        int n = slot * 512 + q;
        if (what == 0 || what == 4)
        {
            float m = abs(A.p[0][n]);
            if (what == 0 && A.i[1] > 1) m = max(m, abs(A.p[1][n]));
            if (what == 0 && A.i[1] > 2) m = max(m, abs(A.p[2][n]));
            if (what == 0 && A.i[1] > 3) m = max(m, abs(A.p[3][n]));
            acc = max(acc, m);
        }
        else if (what == 1)
            acc = max(acc, max(abs(A.p[0][n]), max(abs(A.p[1][n]), abs(A.p[2][n]))));
        else if (what == 2)
        {
            int i = tc.x * 8 + (q >> 6), j = tc.y * 8 + ((q >> 3) & 7), k = tc.z * 8 + (q & 7);
            float sx = max(abs(face_speed(g, A.p[0], 0, i, j, k)), abs(face_speed(g, A.p[0], 0, i + 1, j, k)));
            float sy = max(abs(face_speed(g, A.p[1], 1, i, j, k)), abs(face_speed(g, A.p[1], 1, i, j + 1, k)));
            float sz = max(abs(face_speed(g, A.p[2], 2, i, j, k)), abs(face_speed(g, A.p[2], 2, i, j, k + 1)));
            acc = max(acc, sx + sy + sz);
        }
        else if (what == 5)
            acc = acc + A.p[0][n];
        else
            acc = acc + A.p[0][n] * A.p[1][n];
    }
    float r = tree(lt.x, acc, (what == 3 || what == 5) ? 0 : 1);
    if (lt.x == 0) A.p[4][t] = r;
}

[shader("compute")][numthreads(64, 1, 1)]
void gas_reduce(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // one group: p0[0:i0] per-tile values -> sc[i2]; i1 op (0 sum, 1 max). Guarded when i3 != 0.
    Args* A = pc.a;
    if (A.i[3] != 0 && A.flag[0] != 0) return;
    float acc = 0.0;
    for (int t = int(lt.x); t < A.i[0]; t += 64)
        acc = A.i[1] == 0 ? acc + A.p[0][t] : max(acc, A.p[0][t]);
    float r = tree(lt.x, acc, A.i[1]);
    if (lt.x == 0) A.sc[A.i[2]] = r;
}

// ---------------------------------------------------------------------------------------------------------------
// pressure (pressure.py): 7-point Poisson over FLUID voxels, MGPCG
float neighbours(Grid* g, int* kind, float* x, int i, int j, int k, out float diag)
{
    float s = 0.0;
    diag = 0.0;
    int3 off[6] = { int3(-1, 0, 0), int3(1, 0, 0), int3(0, -1, 0), int3(0, 1, 0), int3(0, 0, -1), int3(0, 0, 1) };
    for (int q = 0; q < 6; q++)
    {
        int a = i + off[q].x, b = j + off[q].y, cc = k + off[q].z;
        int kd = kind_at(g, kind, a, b, cc);
        if (kd != 2) diag += 1.0;
        if (kd == 1) s += x[index_n(g, a, b, cc)];
    }
    return s;
}

ENTRY void pg_apply(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 x, p2 out
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int* kind = (int*)A.p[0];
    if (kind[n] != 1) { A.p[2][n] = 0.0; return; }
    float diag;
    float s = neighbours(g, kind, A.p[1], i, j, k, diag);
    A.p[2][n] = diag * A.p[1][n] - s;
}

ENTRY void pg_residual(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 x, p2 b, p3 r
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int* kind = (int*)A.p[0];
    if (kind[n] != 1) { A.p[3][n] = 0.0; return; }
    float diag;
    float s = neighbours(g, kind, A.p[1], i, j, k, diag);
    A.p[3][n] = A.p[2][n] - (diag * A.p[1][n] - s);
}

ENTRY void pg_jacobi(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 x, p2 b, p3 out; s0 omega
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int* kind = (int*)A.p[0];
    if (kind[n] != 1) { A.p[3][n] = 0.0; return; }
    float diag;
    float s = neighbours(g, kind, A.p[1], i, j, k, diag);
    if (diag == 0.0) { A.p[3][n] = 0.0; return; }
    float x = A.p[1][n];
    A.p[3][n] = x + A.s[0] * (A.p[2][n] - (diag * x - s)) / diag;
}

ENTRY void pg_coarsen_kind(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // over the coarse grid (pc.g); p0 fine kind, p1 coarse kind, p2 child table; g2 = fine grid
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    Grid* f = A.g2;
    int* fk = (int*)A.p[0];
    int* child = (int*)A.p[2];
    int fluid = 0, solid = 0;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int d = 0; d < 2; d++)
            {
                int fi = 2 * i + a, fj = 2 * j + b, fkk = 2 * k + d;
                int kd;
                if (beyond(f, fi, fj, fkk)) kd = 2;
                else
                {
                    int m = child_index(f, child, n >> 9, home_tile, fi, fj, fkk);
                    kd = m < 0 ? 0 : fk[m];
                }
                if (kd == 1) fluid += 1;
                else if (kd == 2) solid += 1;
            }
    ((int*)A.p[1])[n] = fluid > 0 ? 1 : (solid == 8 ? 2 : 0);
}

ENTRY void pg_axpy(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // y += sign * sc[i0] * x: p0 x, p1 y; s0 sign
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    A.p[1][n] = A.p[1][n] + A.s[0] * A.sc[A.i[0]] * A.p[0][n];
}

ENTRY void pg_xpay(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p = x + sc[i0] * p: p0 x, p1 p
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    A.p[1][n] = A.p[0][n] + A.sc[A.i[0]] * A.p[1][n];
}

// The same arithmetic in fewer dispatches. A dispatch with its barrier costs 0.01 to 0.2 ms however little it does (the
// most when the card idles between them), and a step makes hundreds. pg_stencil writes each voxel's row of the matrix
// once a solve: bits 0..5 the FLUID neighbours (-x +x -y +y -z +z), bit 6 itself, bits 8..10 the diagonal.
static const int ROW_FLUID = 64;

float row_diag(int row) { return float(row >> 8); }

int beside(Grid* g, int slot, int3 l, int q)  // the voxel next to l (0..7) of a slot, on side q; its row bit must be set
{
    int a = q >> 1, d = (q & 1) != 0 ? 1 : -1;
    l[a] += d;
    if (l[a] < 0 || l[a] > 7)
    {
        slot = g.nbr[slot * 27 + 13 + d * (a == 0 ? 9 : (a == 1 ? 3 : 1))];
        l[a] &= 7;
    }
    return slot * 512 + (l.x << 6) + (l.y << 3) + l.z;
}

int3 local_of(int n) { return int3((n >> 6) & 7, (n >> 3) & 7, n & 7); }

float row_sum(Grid* g, int row, float* x, int n)
{
    float s = 0.0;
    int3 l = local_of(n);
    for (int q = 0; q < 6; q++)
        if ((row & (1 << q)) != 0) s += x[beside(g, n >> 9, l, q)];
    return s;
}

ENTRY void pg_stencil(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 rows
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[0];
    int row = 0, diag = 0;
    if (kind[n] == 1)
    {
        int3 off[6] = { int3(-1, 0, 0), int3(1, 0, 0), int3(0, -1, 0), int3(0, 1, 0), int3(0, 0, -1), int3(0, 0, 1) };
        for (int q = 0; q < 6; q++)
        {
            int kd = kind_at(g, kind, i + off[q].x, j + off[q].y, k + off[q].z);
            if (kd != 2) diag += 1;
            if (kd == 1) row |= 1 << q;
        }
        row |= ROW_FLUID | (diag << 8);
    }
    ((int*)A.p[1])[n] = row;
}

float first_sweep(int row, float b, float omega) { return (row >> 8) == 0 ? 0.0 : omega * b / row_diag(row); }

ENTRY void pg_start(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // two Jacobi sweeps from x = 0: p0 rows, p1 b, p2 x; s0 omega
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int* rows = (int*)A.p[0];
    int row = rows[n];
    if ((row >> 8) == 0) { A.p[2][n] = 0.0; return; }
    float s = 0.0;
    int3 l = local_of(n);
    for (int q = 0; q < 6; q++)
        if ((row & (1 << q)) != 0)
        {
            int m = beside(g, n >> 9, l, q);
            s += first_sweep(rows[m], A.p[1][m], A.s[0]);
        }
    float x = first_sweep(row, A.p[1][n], A.s[0]);
    A.p[2][n] = x + A.s[0] * (A.p[1][n] - (row_diag(row) * x - s)) / row_diag(row);
}

ENTRY void pg_sweep(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // a Jacobi sweep: p0 rows, p1 x, p2 b, p3 out; s0 omega
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int row = ((int*)A.p[0])[n];
    if ((row >> 8) == 0) { A.p[3][n] = 0.0; return; }
    float x = A.p[1][n], diag = row_diag(row);
    A.p[3][n] = x + A.s[0] * (A.p[2][n] - (diag * x - row_sum(g, row, A.p[1], n))) / diag;
}

ENTRY void pg_restrict_residual(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // over the coarse grid: what the finer level's x leaves of its b. p0 fine rows, p1 fine x, p2 fine b,
    // p3 coarse rows, p4 coarse b, p5 child table; g2 = fine grid
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    if ((((int*)A.p[3])[n] & ROW_FLUID) == 0) { A.p[4][n] = 0.0; return; }
    Grid* f = A.g2;
    float s = 0.0;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int d = 0; d < 2; d++)
            {
                int m = child_index(f, (int*)A.p[5], n >> 9, home_tile, 2 * i + a, 2 * j + b, 2 * k + d);
                if (m < 0) continue;
                int row = ((int*)A.p[0])[m];
                if ((row & ROW_FLUID) != 0) s += A.p[2][m] - (row_diag(row) * A.p[1][m] - row_sum(f, row, A.p[1], m));
            }
    A.p[4][n] = 0.5 * s;
}

float corrected(Grid* g, Args* A, int n)  // the fine x with the coarse level's added
{
    int slot = n >> 9;
    int ps = ((int*)A.p[5])[slot];
    if (ps < 0) return A.p[1][n];
    int3 l = local_of(n);
    int3 c = (int3(g.slot_coord[3 * slot] & 1, g.slot_coord[3 * slot + 1] & 1, g.slot_coord[3 * slot + 2] & 1) * 8 + l) >> 1;
    return A.p[1][n] + A.p[4][ps * 512 + (c.x << 6) + (c.y << 3) + c.z];
}

ENTRY void pg_prolong_sweep(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // add the coarse level's x, then a Jacobi sweep: p0 rows, p1 x, p2 b, p3 out, p4 coarse x, p5 parent table; s0 omega
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int row = ((int*)A.p[0])[n];
    if ((row >> 8) == 0) { A.p[3][n] = 0.0; return; }
    float s = 0.0;
    int3 l = local_of(n);
    for (int q = 0; q < 6; q++)
        if ((row & (1 << q)) != 0) s += corrected(g, A, beside(g, n >> 9, l, q));
    float x = corrected(g, A, n), diag = row_diag(row);
    A.p[3][n] = x + A.s[0] * (A.p[2][n] - (diag * x - s)) / diag;
}

// a whole level of at most 2 x 2 x 2 tiles solved by one group: 512 threads, a voxel of each tile each
groupshared float box_x[2][4096];

[shader("compute")][numthreads(512, 1, 1)]
void pg_coarsest(uint lt: SV_GroupThreadID)
{
    // i0 Jacobi sweeps from x = 0: p0 rows, p1 b, p2 x; s0 omega; i1..8 the tiles' slots (-1 none), x * 4 + y * 2 + z
    Args* A = pc.a;
    GUARD
    int3 l = local_of(int(lt));
    int rows[8];
    float b[8];
    for (int t = 0; t < 8; t++)
    {
        int slot = A.i[1 + t];
        rows[t] = slot < 0 ? 0 : ((int*)A.p[0])[slot * 512 + int(lt)];
        b[t] = slot < 0 ? 0.0 : A.p[1][slot * 512 + int(lt)];
        int3 v = int3(t >> 2, (t >> 1) & 1, t & 1) * 8 + l;
        box_x[0][(v.x << 8) + (v.y << 4) + v.z] = 0.0;
        box_x[1][(v.x << 8) + (v.y << 4) + v.z] = 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    for (int pass = 0; pass < A.i[0]; pass++)
    {
        int from = pass & 1;
        for (int t = 0; t < 8; t++)
        {
            int row = rows[t];
            if ((row >> 8) == 0) continue;
            int3 v = int3(t >> 2, (t >> 1) & 1, t & 1) * 8 + l;
            int at = (v.x << 8) + (v.y << 4) + v.z;
            float s = 0.0;
            for (int q = 0; q < 6; q++)
                if ((row & (1 << q)) != 0)
                    s += box_x[from][at + ((q & 1) != 0 ? 1 : -1) * (q < 2 ? 256 : (q < 4 ? 16 : 1))];
            float x = box_x[from][at], diag = row_diag(row);
            box_x[1 - from][at] = x + A.s[0] * (b[t] - (diag * x - s)) / diag;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (int t = 0; t < 8; t++)
    {
        int slot = A.i[1 + t];
        int3 v = int3(t >> 2, (t >> 1) & 1, t & 1) * 8 + l;
        if (slot >= 0) A.p[2][slot * 512 + int(lt)] = box_x[A.i[0] & 1][(v.x << 8) + (v.y << 4) + v.z];
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void pg_apply_dot(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // out = A x and each tile's x . out (one group a tile): p0 rows, p1 x, p2 out, p3 [tile]
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    uint t = group_flat(gid);
    if (t >= uint(g.n_active)) return;
    int slot = g.active[t];
    float acc = 0.0;
    for (int e = 0; e < 8; e++)
    {
        int n = slot * 512 + int(lt.x) * 8 + e, row = ((int*)A.p[0])[n];
        float x = A.p[1][n], y = 0.0;
        if ((row & ROW_FLUID) != 0) y = row_diag(row) * x - row_sum(g, row, A.p[1], n);
        A.p[2][n] = y;
        acc = acc + x * y;
    }
    float r = tree(lt.x, acc, 0);
    if (lt.x == 0) A.p[3][t] = r;
}

[shader("compute")][numthreads(64, 1, 1)]
void pg_advance(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // x += sc[i0] q, r -= sc[i0] Aq and each tile's max |r|: p0 q, p1 x, p2 Aq, p3 r, p4 [tile]
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    uint t = group_flat(gid);
    if (t >= uint(g.n_active)) return;
    int slot = g.active[t];
    float a = A.sc[A.i[0]], acc = 0.0;
    for (int e = 0; e < 8; e++)
    {
        int n = slot * 512 + int(lt.x) * 8 + e;
        A.p[1][n] = A.p[1][n] + a * A.p[0][n];
        float r = A.p[3][n] - a * A.p[2][n];
        A.p[3][n] = r;
        acc = max(acc, abs(r));
    }
    float m = tree(lt.x, acc, 1);
    if (lt.x == 0) A.p[4][t] = m;
}

[shader("compute")][numthreads(64, 1, 1)]
void pg_reduce(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0[0:i0] per-tile values to one, then the scalar work that waits for it (as pg_scalar). i1:
    // 0 their sum is sc[i2]; sc[i4] = sc[i3] / sc[i2] (the step size)
    // 1 their maximum is sc[i2]; count the iteration, flag when it is at most sc[i3] or the count reaches i4
    // 2 their sum is sc[i2]; sc[i4] = sc[i2] / sc[i3], then sc[i3] = sc[i2] (the next direction)
    Args* A = pc.a;
    GUARD
    int what = A.i[1], op = what == 1 ? 1 : 0;
    float acc = 0.0;
    for (int t = int(lt.x); t < A.i[0]; t += 64)
        acc = op == 0 ? acc + A.p[0][t] : max(acc, A.p[0][t]);
    float r = tree(lt.x, acc, op);
    if (lt.x != 0) return;
    A.sc[A.i[2]] = r;
    if (what == 0) A.sc[A.i[4]] = r == 0.0 ? 0.0 : A.sc[A.i[3]] / r;
    else if (what == 1)
    {
        int it = A.it[0] + 1;
        A.it[0] = it;
        if (r <= A.sc[A.i[3]] || it >= A.i[4]) A.flag[0] = 1;
    }
    else
    {
        float d = A.sc[A.i[3]];
        A.sc[A.i[4]] = d == 0.0 ? 0.0 : r / d;
        A.sc[A.i[3]] = r;
    }
}

[shader("compute")][numthreads(1, 1, 1)]
void pg_scalar(uint3 gid: SV_GroupID)
{
    // i0 op: 0 sc[i3] = sc[i1] / sc[i2] (0 when the divisor is 0); 1 sc[i3] = sc[i1];
    // 2 start: target sc[i3] = s0 * max(sc[i1], 1e-30); flag = res sc[i2] <= target; it = 0
    // 3 check: it += 1; flag = sc[i1] <= sc[i3] or it >= i2
    Args* A = pc.a;
    int op = A.i[0];
    if (op == 2)
    {
        float target = A.s[0] * max(A.sc[A.i[1]], 1.0e-30);
        A.sc[A.i[3]] = target;
        A.it[0] = 0;
        A.flag[0] = A.sc[A.i[2]] <= target ? 1 : 0;
        return;
    }
    if (A.flag[0] != 0) return;
    if (op == 0)
    {
        float d = A.sc[A.i[2]];
        A.sc[A.i[3]] = d == 0.0 ? 0.0 : A.sc[A.i[1]] / d;
    }
    else if (op == 1)
        A.sc[A.i[3]] = A.sc[A.i[1]];
    else if (op == 3)
    {
        int it = A.it[0] + 1;
        A.it[0] = it;
        if (A.sc[A.i[1]] <= A.sc[A.i[3]] || it >= A.i[2]) A.flag[0] = 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// colliders and drag (coupling.py): boxes as 7 floats of pose, 3 half extents, 6 velocity (linear, angular)
static const int BOXF = 16;

bool inside_box(float* b, float3 p)
{
    float3 q = to_local(pose_ptr(b), p);
    return abs(q.x) <= b[7] && abs(q.y) <= b[8] && abs(q.z) <= b[9];
}

float3 box_velocity(float* b, float3 p)
{
    return float3(b[10], b[11], b[12]) + cross(float3(b[13], b[14], b[15]), p - float3(b[0], b[1], b[2]));
}

ENTRY void gas_rasterize_boxes(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 boxes (BOXF each), p1 solid, p2..4 su sv sw; i0 count
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float3 cc = cell_centre(g, i, j, k);
    for (int b = 0; b < A.i[0]; b++)
    {
        float* bx = A.p[0] + BOXF * b;
        bool in_c = inside_box(bx, cc);
        if (in_c) A.p[1][n] = 1.0;
        for (int axis = 0; axis < 3; axis++)
        {
            float3 below = cc;
            below[axis] -= g.dx;
            if (in_c || inside_box(bx, below))
            {
                float3 vel = box_velocity(bx, face_centre(g, axis, i, j, k));
                A.p[2 + axis][n] = vel[axis];
            }
        }
    }
}

// field parts (FS4) read as bricks (simkit/bricks.py): PART floats each: 0..6 pose, 7..12 velocity, 13 brick store,
// 16..18 own-frame lo, 19..21 hi
static const int PARTF = 24;

float part_distance(BrickArrays* br, float* pt, float3 p)
{
    float3 q = to_local(pose_ptr(pt), p);
    if (any(q < float3(pt[16], pt[17], pt[18])) || any(q > float3(pt[19], pt[20], pt[21]))) return 1.0e30;
    return brick_query(*br, int(pt[13]), q).x;
}

ENTRY void gas_rasterize_fields(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 parts, p1 solid, p2..4 su sv sw, p5 = BrickArrays*; i0 count
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    BrickArrays* br = (BrickArrays*)A.p[5];
    float3 cc = cell_centre(g, i, j, k);
    for (int b = 0; b < A.i[0]; b++)
    {
        float* pt = A.p[0] + PARTF * b;
        bool in_c = part_distance(br, pt, cc) < 0.0;
        if (in_c) A.p[1][n] = 1.0;
        for (int axis = 0; axis < 3; axis++)
        {
            float3 below = cc;
            below[axis] -= g.dx;
            if (in_c || part_distance(br, pt, below) < 0.0)
            {
                float3 fp = face_centre(g, axis, i, j, k);
                float3 vel = float3(pt[7], pt[8], pt[9]) + cross(float3(pt[10], pt[11], pt[12]), fp - float3(pt[0], pt[1], pt[2]));
                A.p[2 + axis][n] = vel[axis];
            }
        }
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void gas_box_drag(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // one thread per box. p0..2 u v w, p3 temp, p4 boxes, p5 mass, p6 out (6 per box: force, torque);
    // s0 ambient, s1 dt, s2 scale; i0 count, i1 has_mass
    Args* A = pc.a; Grid* g = pc.g;
    int b = int(tid(gid, lt));
    if (b >= A.i[0]) return;
    float* bx = A.p[4] + BOXF * b;
    float3 h = float3(bx[7], bx[8], bx[9]);
    float3 cen = float3(bx[0], bx[1], bx[2]);
    float4 r = float4(bx[3], bx[4], bx[5], bx[6]);
    float gap = 1.5 * g.dx;
    float3 vg = float3(0.0);
    float heat = 0.0;
    for (int q = 0; q < 6; q++)
    {
        int axis = q / 2;
        float sgn = (q % 2 == 1) ? -1.0 : 1.0;
        float3 local = float3(0.0);
        local[axis] = sgn * (h[axis] + gap);
        float3 p = cen + qrot(r, local);
        vg = vg + velocity(g, A.p[0], A.p[1], A.p[2], p);
        heat = heat + sample(g, A.p[3], p, CELL);
    }
    vg = vg / 6.0;
    heat = max(heat / 6.0, 0.0);
    float amb = A.s[0];
    float rho = 1.2 * amb / (amb + heat);
    float3 vr = vg - float3(bx[10], bx[11], bx[12]);
    float s = length(vr);
    float3 f = float3(0.0);
    if (s > 1.0e-6)
    {
        float3 d = vr / s;
        float area = 0.0;
        for (int axis = 0; axis < 3; axis++)
        {
            float3 e = float3(0.0);
            e[axis] = 1.0;
            float3 nw = qrot(r, e);
            float a = 4.0 * h[(axis + 1) % 3] * h[(axis + 2) % 3];
            area = area + a * abs(dot(nw, d));
        }
        f = 0.5 * rho * 1.05 * area * s * vr * A.s[2];
        if (A.i[1] != 0)
        {
            float m = A.p[5][b];
            if (m > 0.0)
            {
                float cap = 0.5 * m * s / max(A.s[1], 1.0e-6);
                float fl = length(f);
                if (fl > cap) f = f * (cap / fl);
            }
        }
    }
    float* o = A.p[6] + 6 * b;
    o[0] = f.x; o[1] = f.y; o[2] = f.z; o[3] = 0.0; o[4] = 0.0; o[5] = 0.0;
}

// ---------------------------------------------------------------------------------------------------------------
// burning solids (burning.py). Per solid: p0 pose (BOXF), p1 planes (4 each), p2 plane range (2 ints), p3 burn (4),
// p4 alight, p5 seen (uint keys of kelvin: positive floats order as their bits)
float hull_distance(float* bx, float* planes, int first, int count, float3 p)
{
    float3 q = to_local(pose_ptr(bx), p);
    float d = -1.0e30;
    for (int kk = 0; kk < count; kk++)
    {
        float* pl = planes + 4 * (first + kk);
        d = max(d, dot(float3(pl[0], pl[1], pl[2]), q) - pl[3]);
    }
    return d;
}

ENTRY void gas_burn_surface(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p6 temp, p7 fuel, p9 density less 1 (i1 = 1); s0 ambient, s1 fuel_per_heat (gas of ambient density), s2 ember,
    // s3 dt; i0 count
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float3 cc = cell_centre(g, i, j, k);
    float shell = 1.5 * g.dx;
    int* pr = (int*)A.p[2];
    for (int b = 0; b < A.i[0]; b++)
    {
        float* bp = A.p[3] + 4 * b;
        if (bp[0] <= 0.0) continue;
        float d = hull_distance(A.p[0] + BOXF * b, A.p[1], pr[2 * b], pr[2 * b + 1], cc);
        if (d <= 0.0 || d > shell) continue;
        if (A.p[4][b] > 0.0)
        {
            A.p[7][n] = A.p[7][n] + bp[2] * bp[0] * A.s[1] * A.s[3] / (A.i[1] != 0 ? max(1.0 + A.p[9][n], 0.02) : 1.0);
            A.p[6][n] = max(A.p[6][n], A.s[2] - A.s[0]);
        }
        else
        {
            float kel = max(A.p[6][n] + A.s[0], 0.0);
            InterlockedMax(((uint*)A.p[5])[b], asuint(kel));
        }
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void gas_burn_update(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p3 burn, p4 alight, p5 seen, p8 depth; s3 dt; i0 count
    Args* A = pc.a;
    int b = int(tid(gid, lt));
    if (b >= A.i[0]) return;
    float* bp = A.p[3] + 4 * b;
    if (bp[0] <= 0.0) return;
    float seen = asfloat(((uint*)A.p[5])[b]);
    float* alight = A.p[4];
    float* depth = A.p[8];
    if (alight[b] <= 0.0 && seen >= bp[1] && depth[b] < bp[3]) alight[b] = 1.0;
    if (alight[b] > 0.0)
    {
        depth[b] = depth[b] + bp[0] * A.s[3];
        if (depth[b] >= bp[3]) { alight[b] = 0.0; depth[b] = bp[3]; }
    }
    ((uint*)A.p[5])[b] = 0u;
}

// ---------------------------------------------------------------------------------------------------------------
// flow-map velocity (Leapfrog Flow Maps, Sun et al., SIGGRAPH 2025; gas/vk.py VkGasSolver._fm_reinit, PYRO.md)
// Between reinitialisations the solver keeps the projected leapfrog midpoint velocities u_{s+1/2} and the
// non-advective change each step made (forces, sources, subgrid: f_s). At the end of a cycle of m steps every face
// is carried back to the cycle's start through those velocities (RK4 on the backward map psi and its Jacobian T),
// and the velocity is the covector pullback u(x) = T^T u0(psi(x)) plus the forces carried the same way,
// sum_s dt T_s^T f_s(psi_s), and the gauge term grad(|u|^2 / 2) (map_step). One BFECC round on the forward map halves the pullback's error. Velocities and
// their gradients are read with the quadratic B-spline (C1, so T evolves smoothly), as the paper does.
// B-spline reads clamp to the domain (zero gradient at its sides, as the open-side pressure rule and the paper's
// clamped lookups): a cliff to zero at an open side would give the Jacobian a huge strain where gas leaves the box
float value_in(Grid* g, float* f, int i, int j, int k)
{
    // only at closed sides: an open side has no end to clamp to
    if ((g.closed & 1) != 0) i = max(i, 0);
    if ((g.closed & 2) != 0) i = min(i, g.nx - 1);
    if ((g.closed & 4) != 0) j = max(j, 0);
    if ((g.closed & 8) != 0) j = min(j, g.ny - 1);
    if ((g.closed & 16) != 0) k = max(k, 0);
    if ((g.closed & 32) != 0) k = min(k, g.nz - 1);
    return value(g, f, i, j, k);
}

float n2w(float x) { float a = abs(x); return a < 0.5 ? 0.75 - a * a : 0.5 * (1.5 - a) * (1.5 - a); }
float n2d(float x) { float a = abs(x); return a < 0.5 ? -2.0 * x : x - 1.5 * sign(x); }

// value and gradient [1/m] of a staggered component at p
float n2_grad(Grid* g, float* f, float3 p, float3 offset, out float3 grad)
{
    float3 q = (p - origin(g)) * g.inv_dx - offset;
    int3 b = int3(floor(q - 0.5));
    float3 wt[3], dw[3];
    for (int a = 0; a < 3; a++)
    {
        float3 x = q - float3(b + int3(a));
        wt[a] = float3(n2w(x.x), n2w(x.y), n2w(x.z));
        dw[a] = float3(n2d(x.x), n2d(x.y), n2d(x.z));
    }
    float val = 0.0;
    grad = float3(0.0);
    for (int a = 0; a < 3; a++)
        for (int c = 0; c < 3; c++)
            for (int e = 0; e < 3; e++)
            {
                float v = value_in(g, f, b.x + a, b.y + c, b.z + e);
                if (v == 0.0) continue;
                val += v * wt[a].x * wt[c].y * wt[e].z;
                grad += v * float3(dw[a].x * wt[c].y * wt[e].z, wt[a].x * dw[c].y * wt[e].z, wt[a].x * wt[c].y * dw[e].z);
            }
    grad *= g.inv_dx;
    return val;
}

// velocity (wind included) and its Jacobian J[j][k] = d u_j / d x_k
float3 n2_velocity(Grid* g, float* u, float* v, float* w, float3 p, out float3x3 J)
{
    float3 gu, gv, gw;
    float3 r = float3(n2_grad(g, u, p, FACE_X, gu), n2_grad(g, v, p, FACE_Y, gv), n2_grad(g, w, p, FACE_Z, gw));
    J = float3x3(gu, gv, gw);
    return r + wind(g);
}

// the pulled-back field is read with the B-spline too: it smooths by [1/8, 3/4, 1/8] per axis each cycle, which
// BFECC partly undoes; trilinear reads (exact for an identity map) let a plume's exit at an open side blow up
float n2_value(Grid* g, float* f, float3 p, float3 offset)
{
    float3 q = (p - origin(g)) * g.inv_dx - offset;
    int3 b = int3(floor(q - 0.5));
    float3 wt[3];
    for (int a = 0; a < 3; a++)
    {
        float3 x = q - float3(b + int3(a));
        wt[a] = float3(n2w(x.x), n2w(x.y), n2w(x.z));
    }
    float val = 0.0;
    for (int a = 0; a < 3; a++)
        for (int c = 0; c < 3; c++)
            for (int e = 0; e < 3; e++)
                val += value_in(g, f, b.x + a, b.y + c, b.z + e) * wt[a].x * wt[c].y * wt[e].z;
    return val;
}

float3 n2_vector(Grid* g, float* u, float* v, float* w, float3 p)
{
    return float3(n2_value(g, u, p, FACE_X), n2_value(g, v, p, FACE_Y), n2_value(g, w, p, FACE_Z));
}

// one RK4 step of the map and one row of its Jacobian, back in time by h (forward: h < 0):
// dx/dt = -u(x), dT/dt = -J(x) T. Returns the step's share of the gauge term h T^T grad(|u|^2 / 2) at its midpoint:
// pulling back u0 with T^T solves Du/Dt = -(grad u)^T u - grad p, which differs from Euler's Du/Dt = -grad p by
// that gradient. A gradient is the projection's to remove, but at an open side (pressure 0) it cannot, so the
// solver adds it along the path and the projection is left only the real pressure.
float map_step(Grid* g, float* u, float* v, float* w, inout float3 x, inout float3 T, float h)
{
    float3x3 J;
    float3 u1 = n2_velocity(g, u, v, w, x, J);
    float3 d1 = mul(J, T);
    float3 Tm = T - 0.5 * h * d1;
    float3 u2 = n2_velocity(g, u, v, w, x - 0.5 * h * u1, J);
    float gauge = h * dot(Tm, mul(u2 - wind(g), J));  // T^T (J^T u) at the midpoint, u the grid's own velocity
    // (the wind only carries: with U = W + u, D_U u = -grad p, and the impulse term is (grad u)^T u)
    float3 d2 = mul(J, Tm);
    float3 u3 = n2_velocity(g, u, v, w, x - 0.5 * h * u2, J);
    float3 d3 = mul(J, T - 0.5 * h * d2);
    float3 u4 = n2_velocity(g, u, v, w, x - h * u3, J);
    float3 d4 = mul(J, T - h * d3);
    x -= (h / 6.0) * (u1 + 2.0 * u2 + 2.0 * u3 + u4);
    T -= (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4);
    return gauge;
}

float3 force_at(Grid* g, float* fu, float* fv, float* fw, float3 p)
{
    return float3(sample(g, fu, p, FACE_X), sample(g, fv, p, FACE_Y), sample(g, fw, p, FACE_Z));
}

ENTRY void gas_fm_pull(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 history table (6 addresses a step: midpoint u v w, change f_u f_v f_w), p1..3 source u v w, p4 dst,
    // p5 mode 0: force sum out / mode 1: u0 of this component / mode 2: force sum in, p6 (mode 2) pre-correction
    // velocity of this component; s0 dt; i0 axis, i1 steps, i2 mode, i3 clamp
    //   mode 0: dst = T^T src(psi), p5 = sum over steps of dt T^T (f + grad |u|^2 / 2) (f trapezoid, gauge midpoint)
    //   mode 1: dst = F^T src(phi) - u0 (forward map: the BFECC error)
    //   mode 2: dst = p6 - 1/2 T^T src(psi) (clamped to p6's face neighbours) + p5
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int axis = A.i[0], m = A.i[1], mode = A.i[2];
    float dt = A.s[0];
    float** tab = (float**)A.p[0];
    float3 x = face_centre(g, axis, i, j, k);
    float3 T = float3(axis == 0 ? 1.0 : 0.0, axis == 1 ? 1.0 : 0.0, axis == 2 ? 1.0 : 0.0);
    float fsum = 0.0;
    if (mode == 1)
    {
        for (int s = 0; s < m; s++) map_step(g, tab[6 * s], tab[6 * s + 1], tab[6 * s + 2], x, T, -dt);
    }
    else
    {
        for (int s = m - 1; s >= 0; s--)
        {
            float f0 = mode == 0 ? dot(T, force_at(g, tab[6 * s + 3], tab[6 * s + 4], tab[6 * s + 5], x)) : 0.0;
            float gauge = map_step(g, tab[6 * s], tab[6 * s + 1], tab[6 * s + 2], x, T, dt);
            if (mode == 0)
                fsum += gauge + 0.5 * dt * (f0 + dot(T, force_at(g, tab[6 * s + 3], tab[6 * s + 4], tab[6 * s + 5], x)));
        }
    }
    float r = dot(T, n2_vector(g, A.p[1], A.p[2], A.p[3], x));
    if (mode == 0)
    {
        A.p[4][n] = r;
        A.p[5][n] = fsum;
    }
    else if (mode == 1) A.p[4][n] = r - A.p[5][n];
    else
    {
        float* adv = A.p[6];
        float y = adv[n] - 0.5 * r;
        if (A.i[3] != 0)
        {
            float lo = adv[n], hi = adv[n];  // the face itself too (the paper's six neighbours alone cut every peak)
            for (int d = 0; d < 3; d++)
                for (int sgn = -1; sgn <= 1; sgn += 2)
                {
                    int3 o = int3(d == 0 ? sgn : 0, d == 1 ? sgn : 0, d == 2 ? sgn : 0);
                    float nb = value(g, adv, i + o.x, j + o.y, k + o.z);
                    lo = min(lo, nb);
                    hi = max(hi, nb);
                }
            y = clamp(y, lo, hi);
        }
        A.p[4][n] = y + A.p[5][n];
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void gas_fm_strain(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // per active tile (as gas_tile_reduce): p4[tile] = max over its voxels of |S| dx, S the strain rate of p0..2 at the
    // voxel centre (Frobenius norm): how fast the air there pulls a flow map out of shape. Rotation does not count:
    // it turns a map without stretching it.
    Args* A = pc.a; Grid* g = pc.g;
    uint t = group_flat(gid);
    if (t >= uint(g.n_active)) return;
    int slot = g.active[t];
    int3 tc = int3(g.slot_coord[3 * slot], g.slot_coord[3 * slot + 1], g.slot_coord[3 * slot + 2]);
    set_home(g, slot, tc);
    float acc = 0.0;
    for (int e = 0; e < 8; e++)
    {
        int q = int(lt.x) * 8 + e;
        int3 c = int3(tc.x * 8 + (q >> 6), tc.y * 8 + ((q >> 3) & 7), tc.z * 8 + (q & 7));
        float3x3 J;
        for (int a = 0; a < 3; a++)
        {
            float* f = A.p[a];
            int3 up = int3(a == 0 ? 1 : 0, a == 1 ? 1 : 0, a == 2 ? 1 : 0);
            for (int d = 0; d < 3; d++)
            {
                int3 o = int3(d == 0 ? 1 : 0, d == 1 ? 1 : 0, d == 2 ? 1 : 0);
                if (d == a)
                    J[a][d] = value_in(g, f, c.x + o.x, c.y + o.y, c.z + o.z) - value_in(g, f, c.x, c.y, c.z);
                else
                {
                    int3 h = c + o, l = c - o;
                    J[a][d] = 0.25 * (value_in(g, f, h.x, h.y, h.z) + value_in(g, f, h.x + up.x, h.y + up.y, h.z + up.z)
                                      - value_in(g, f, l.x, l.y, l.z)
                                      - value_in(g, f, l.x + up.x, l.y + up.y, l.z + up.z));
                }
            }
        }
        float s2 = 0.0;
        for (int a = 0; a < 3; a++)
            for (int d = 0; d < 3; d++)
            {
                float x = 0.5 * (J[a][d] + J[d][a]);
                s2 += x * x;
            }
        acc = max(acc, sqrt(s2));
    }
    float r = tree(lt.x, acc, 1);
    if (lt.x == 0) A.p[4][t] = r;
}

ENTRY void gas_fm_change(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w now, p3..5 u v w before (overwritten: (now - before) / h); s0 1/h
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    for (int c = 0; c < 3; c++) A.p[3 + c][n] = (A.p[c][n] - A.p[3 + c][n]) * A.s[0];
}
