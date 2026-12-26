// SPDX-License-Identifier: GPL-3.0-or-later
// Liquid (water) on the sims' Vulkan device: FLIP / APIC on a staggered (MAC) grid with a phase field from the
// particles' own mass (Braun, Bender and Thuerey 2025, "Adaptive Phase-Field-FLIP": the field comes from the
// particle-to-grid mass, no surface rebuilt per step) and a ghost-fluid free surface (Gibou et al. 2002; the
// level set is phi - 1/2). Affine transfers per face component (Jiang et al. 2015, APIC) with quadratic
// B-splines, blended with FLIP (Zhu and Bridson 2005) for lively splashes.
//
// No domain box. The grid is blocks of 4^3 cells found through a GPU hash table of block coordinates (open
// addressing), claimed each substep where the particles are, plus a margin; cost and memory follow the water
// only. Floors, tanks and walls are colliders (ground plane, boxes, field parts, meshes); open air is p = 0.
//
// Scatter adds 64-bit fixed-point integers (scatter.slang), and every reduction of the pressure solve sums
// fixed-point block partials, so a run repeats bit for bit whatever order the blocks were claimed in.
//
// One substep, recorded once (orrunfx.flip.core) and replayed:
//   fl_reset    empty last substep's hash entries
//   fl_mark     each liquid particle claims the blocks its stencil (+ a cell) touches
//   fl_args     indirect sizes
//   fl_nbr      each block's six face neighbours
//   fl_p2g      mass and momentum to the faces (APIC), mass to the cells (phase field)
//   fl_faces    face velocities, gravity, colliders (solid faces take the collider's velocity)
//   fl_cells    liquid cells (phi >= 1/2), the Poisson rows (ghost fluid at the surface), CG start
//   [fl_sum, fl_cg_init], then up to N x [fl_cg_q, fl_sum, fl_cg_a, fl_cg_x, fl_sum, fl_cg_b, fl_cg_d]:
//               Jacobi-preconditioned conjugate gradients; once converged the args go to 0 groups
//   fl_project  pressure gradient off the faces, the liquid's pressure on rigid bodies (buoyancy, impacts)
// With sand, snow, mud or jelly in the water (docs/plans/sims-together.md), the MPM core's particles are a second
// phase on the same faces: fls_mark, fls_p2g (its volume, mass, momentum), fls_faces (drag, and the mixture's flux
// and mobility for the pressure solve), fls_fill (no pockets of air between wet grains), fls_g2p (what the water did to
// each particle).
// Thick liquids (viscosity > 0) solve pressure, then viscosity (fl_vis_*: the full stress, implicit, so honey needs no
// smaller steps than water), then pressure again. With surface tension, fl_ten_* find the surface's curvature first and
// the pressure at the free surface is sigma times it.
//   fl_g2p      PIC/FLIP blend + APIC affine back, RK2 move, push out of colliders, spray, kill height
import scatter;
import blockhash;
import bvh;
import bricks;
import grid;

static const uint NONE = 0xFFFFFFFFu;
static const int BOX = 24;
static const int PART = 24;
static const int ACC = 10;     // int64 per cell: (mass, momentum) of faces x, y, z, the cell's mass, then
                                // the impulse cloth gave faces x, y, z (fl_p2g_sheet)
static const int SAVED = 16;   // floats per particle in the call's copy: x 3, v 3, C 9, flag 1
static const uint LIQUID = 0u, SPRAY = 1u, DEAD = 2u;
// counts[]
static const int C_ACTIVE = 0, C_OVERFLOW = 1, C_PREV = 2, C_ITERS = 3, C_SPEED = 4, C_PMAX = 5, C_RMAX = 6,
                 C_LIQ = 7, C_GRID = 8, C_RESET = 12, C_CG = 16, C_CGT = 20, C_ONE = 24, C_UNCONV = 28,
                 C_SPRAY = 29, C_DEAD = 30, C_VITERS = 31, C_EIGHTH = 32;

static const int SACC = 14;    // int64 per cell: (volume, mass, momentum, volume / grain size) of faces x, y, z, then the
                               // cell's volume of porous and of solid material (all as shares of a cell)
static const int SFL = 19;     // floats per cell: 0..2 the solid's face velocity, 3..5 its value before the water acted,
                               // 6..8 the mixture's flux velocity, 9..11 face mobility, 12 pore share of the cell,
                               // 13..15 what a unit of pressure gradient does to the water, 16..18 to the solid
static const int VIS = 25;     // floats per cell: 0..2 residual, 3..5 direction, 6..8 A direction, 9..11 diagonal, 24 fill,
                               // 12..17 stress (xx, yy, zz at the centre; xy, xz, yz at the lower edges), 18..23 how
                               // much liquid carries each
static const int TEN = 6;      // floats per cell: 0, 1 the smoothed phase, 2..4 outward normal, 5 curvature
static const int SMAT = 4;     // floats per material: solid share of a particle's volume, 1 / grain size, porous, -

struct SedSim
{
    float* x;            // 3 per MPM particle (the MPM core's own buffer)
    float* v;            // 3
    uint* mat;           // slot, top bit: left the grid
    float* mats;         // 16 per material (3: particle mass, 4: particle volume)
    float* smats;        // SMAT per material
    float* dv;           // 3: velocity the water has given it in this call (starts as dv0)
    float* dv0;          // 3
    int64_t* acc;        // SACC per cell
    float* f;            // SFL per cell
    int n, sub;          // sub^3 points stand for a particle wider than 0.8 cells
    float spacing, visc;
};

struct FoamSim
{
    float* a;        // FOAM per particle: x 3, v 3, life left [s], -
    float* b;        // the packed copy (swapped with a by the host each call)
    uint* keep;      // per slot, then its prefix sum
    uint* keep_sum;
    uint* born;      // per water particle, then its prefix sum
    uint* born_sum;
    uint* count;     // live now, spray, foam, bubbles, turned away (no room), made
    int cap, call;
    float rate, life, slow, fast, still, quick;  // rate: per second and water particle; the shear's and speed's ranges
    float rise, pad;
};
// Open water round a tank (flip/ocean.py OceanTank): past the tank's sides and floor the water moves as the ocean does
struct OceanSim
{
    float* eta;      // per patch, n x n: height over still water
    float* vel;      // per patch, levels x n x n x 3: velocity at depth deep (level / (levels - 1))^2 under the surface
    uint* spare;     // per particle: free to be used again, then its prefix sum
    uint* spare_sum;
    uint* want;      // per place in the layer round the tank: water belongs there, then its prefix sum
    uint* want_sum;
    uint* place;     // the wanted places, close together
    int* cells;      // 3 per cell of that layer (8 places each)
    uint* count;     // substep number, places left empty (no spare particle), particles in the tank
    int n, patches, levels, places;
    float s0, s1, s2;                  // the patches' sizes [m]
    float lx, ly, lz, hx, hy;          // the tank: its sides and floor
    float still, deep, depth;          // still water's height, how deep the table goes, the sea's depth (0: deep water)
    float ease_width, ease_rate;       // near the sides the tank's water is eased towards the ocean's
    float inflow;                      // m/s through every side (and the floor, when floor_open): keeps the tank's volume
    int floor_open;
    // Patches that place themselves (flip/patches.py): ``tiled`` 1. The simulated water is then the active ones of
    // ``tnx`` x ``tny`` tiles from tile (tx, ty) on, each ``tile`` metres wide, and not the box lx .. hy.
    int tiled;
    float* tiles;    // TILE per tile: floor (over 1e29: not active), its patch, how far it is eased to the water round
                     // it, 1 where its level is counted (nothing solid in it)
    uint* have;      // per patch: particles in its counted tiles
    float* flow;     // per patch: the inflow through its sides (and floors)
    float* map;      // height map (rivers), MAP per cell: surface, u, v, depth; 0: the wave tables
    float* mapw;     // per cell: the surface's own vertical speed
    int tx, ty, tnx, tny;
    float tile, mx, my, mcell;     // the height map's corner and cell
    int mnx, mny, use_map;
    int capacity;                  // places there is room for (the scan's length)
};
static const int TILE = 4, MAP = 4;

// Water coming in and going out through shapes (flip/taps.py)
struct TapSim
{
    float* rows;     // TAP per flow, for every substep of the call
    float* born;     // 6 per particle a metered or driven inflow gives in this call, in the order of their substeps: x, v
    uint* first;     // per substep and one more: where its particles start in ``born``
    int* places;     // 8 per place an inflow at rest keeps full: lattice cell 3, bucket, rank in it, its places, flow, the flow's places
    uint* cells;     // per cell of those inflows' lattices: its bucket + 1, 0 outside the shape
    uint* held;      // per bucket: particles in it; then 2 per flow: particles in its shape, places its buckets are short of
    uint* who;       // the metered outflows' rows
    float* grid;     // the models' distances
    uint* spare;     // per particle: free to be used (or, going out: in the shape), then its prefix sum
    uint* spare_sum;
    uint* want;      // per particle that may come in this substep, then its prefix sum
    uint* want_sum;
    uint* place;
    int* src;        // per cell: particles that came in here this substep less those taken out
    uint* count;     // substep, metered outflow at work, no room for, kept full with, taken, free after the last fill, came in
    int flows, room, n_places, n_held;
};

// Liquid that cools and hardens (flip/heat.py)
struct HeatSim
{
    float* p;        // 2 per particle: enthalpy [J/kg], when it set [s] (under 0: it has not)
    float* saved;    // the call's copy
    int64_t* acc;    // HACC per cell: enthalpy, temperature, set mass, conductivity, conductivity x temperature
    float* f;        // HF per cell: 0..2 the particles' mean temperature, conductivity and their product, 3 the free surface's
                     // area there [1/m], 4 how full (walls counted back), 5 how much thicker it is
    float melt, latent, c_s, c_l, k_s, k_l, air, conv, emis, touch, set_at, start, time, still;
};
static const int HACC = 5, HF = 6;
static const float KELVIN = 1000.0;  // temperatures are added up in these

struct FlipSim
{
    float* x;            // 3 per particle
    float* v;            // 3
    float* C;            // 9: rows = the affine of face components x, y, z
    uint* flag;          // LIQUID, SPRAY or DEAD
    uint64_t* keys;      // hash table: block key or EMPTY_KEY
    uint* vals;          // hash table: the block's slot (NONE: past the pool)
    int* bcoord;         // 3 per slot: block coordinate
    uint* bhash;         // per slot: its hash table entry
    uint* nbr;           // 6 per slot: -x +x -y +y -z +z neighbour slots
    uint* counts;
    int64_t* acc;        // ACC per cell
    float* u;            // 3 per cell: velocity of its lower x, y, z faces (after projection: the new one)
    float* uold;         // 3 per cell: the faces' velocity from the particles (FLIP's old grid)
    uint* fflag;         // per cell: bit a lower face a is solid, 3 + a it has a velocity, 6 centre in a collider,
                         // 7 + a face a lies between two such cells (deep in the collider)
    float* phi;          // per cell (fflag bit 6: its centre is in a collider)
    uint* cflag;         // per cell: bit 0 liquid, bits 1..6 liquid neighbour -x +x -y +y -z +z
    float* cg;           // 6 per cell: p, r, z, d, q, diag
    float* partial;      // per slot
    int64_t* sums;       // 4: fixed-point totals of the reductions
    float* scal;         // 4: rho, alpha, beta, -
    float* boxes;
    float* planes;
    int64_t* box_imp;    // 6 per box
    Bvh* box_bvh;
    BrickArrays* bricks;
    float* parts;
    Mesh* mesh;
    float* mesh_vel;
    float* saved;
    float* tri_thick;
    float* sheet_x;      // 3 per cloth point in the water (solvers/liquid.py set_surface)
    float* sheet_j;      // 3 per cloth point: the impulse its drag gave the water since the water's last call
    SedSim* sed;         // the MPM material in the water (n_sed particles)
    float* sheet_out;    // 4 per cloth point: sum over substeps of (water velocity there, 1) where it is wet
    float* vis;          // VIS per cell, with viscosity
    float* ten;          // TEN per cell, with surface tension
    int n, cap, hmask, n_box, n_parts, has_mesh, has_ground, max_probe;
    int n_sheet, n_sed;
    FoamSim* foam;       // foam, bubbles and fine spray (fw_*), when there are any
    float ox, oy, oz, dx, inv_dx, gx, gy, gz;
    float mscale, iscale, ground_z, rho_dx3, flip, kill_z, tol, drag;
    float density, kappa, spray_phi, mesh_thick, relax;
    float sheet_scale;   // 1 / the call's substeps: each takes that share of the cloth's impulse
    float nu;            // m^2/s: kinematic viscosity
    float sigma;         // m^3/s^2: surface tension / density
    float cos_wall, sin_wall;  // of the angle the surface meets a wall at, measured through the liquid
    OceanSim* ocean;     // open water round the tank, when has_ocean
    int has_ocean;
    float still_drag;    // 1/m: a droplet's drag in still air (``drag`` is 0 where a gas solver gives it)
    MgSim* mg;           // the pressure solve's coarser grids, with ``multigrid``
    int sheet_by_mass;   // cloth meets the water at a point as one mass (see fl_p2g_sheet); 0: scenes before format 22
    int n_flow;          // shapes water comes in or goes out through
    TapSim* tap;
    HeatSim* heat;       // when has_heat
    int has_heat;
};

extension FlipSim
{
    float sed_scale() { return 1073741824.0; }  // 2^30 per cell of water
}

struct Push
{
    FlipSim* s;
    float dt;
    int off;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 ld3(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void st3(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }
float3 origin(FlipSim s) { return float3(s.ox, s.oy, s.oz); }
float3 gravity(FlipSim s) { return float3(s.gx, s.gy, s.gz); }

float3 quat_rot(float4 q, float3 v)
{
    float3 u = q.xyz;
    return v + 2.0 * cross(u, cross(u, v) + q.w * v);
}
float3 quat_inv_rot(float4 q, float3 v) { return quat_rot(float4(-q.xyz, q.w), v); }

// --- the block hash table ----------------------------------------------------------------------------------------

// the slot of block b, or NONE
uint find_block(FlipSim s, int3 b)
{
    int e = find_key(s.keys, s.hmask, s.max_probe, b);
    return e < 0 ? NONE : s.vals[e];
}

void claim(FlipSim s, int3 b)
{
    bool fresh;
    int e = insert_key(s.keys, s.hmask, s.max_probe, b, fresh);
    if (e < 0) s.counts[C_OVERFLOW] = 1u;  // table full
    if (!fresh) return;
    uint slot = ((Atomic<uint>*)(s.counts + C_ACTIVE)).add(1u);
    if (int(slot) >= s.cap)
    {
        s.counts[C_OVERFLOW] = 1u;  // vals keeps NONE: the host grows the pool and redoes the call
        return;
    }
    s.bcoord[3 * slot] = b.x; s.bcoord[3 * slot + 1] = b.y; s.bcoord[3 * slot + 2] = b.z;
    s.bhash[slot] = uint(e);
    for (int c = 0; c < 64 * ACC; c++) s.acc[int(slot) * 64 * ACC + c] = 0;
    if (s.n_sed > 0)
        for (int c = 0; c < 64 * SACC; c++) s.sed->acc[int(slot) * 64 * SACC + c] = 0;
    if (s.has_heat != 0)
        for (int c = 0; c < 64 * HACC; c++) s.heat->acc[int(slot) * 64 * HACC + c] = 0;
    s.vals[e] = slot;
}

// the cell index (slot * 64 + local) of a cell coordinate, or -1
int cell_index(FlipSim s, int3 c)
{
    uint slot = find_block(s, c >> 2);
    if (slot >= uint(s.cap)) return -1;
    int3 l = c & 3;
    return int(slot) * 64 + l.x + 4 * l.y + 16 * l.z;
}

// the neighbour of cell ci (slot, local l) along dir (0 -x, 1 +x, 2 -y, 3 +y, 4 -z, 5 +z), or -1
int cell_nbr(FlipSim s, int ci, int dir)
{
    int slot = ci >> 6;
    int li = ci & 63;
    int3 l = int3(li & 3, (li >> 2) & 3, li >> 4);
    int ax = dir >> 1;
    int step = (dir & 1) != 0 ? 1 : -1;
    l[ax] += step;
    if (l[ax] < 0 || l[ax] > 3)
    {
        uint ns = s.nbr[6 * slot + dir];
        if (ns == NONE) return -1;
        slot = int(ns);
        l[ax] &= 3;
    }
    return slot * 64 + l.x + 4 * l.y + 16 * l.z;
}

int3 cell_coord_of(FlipSim s, int ci)
{
    int slot = ci >> 6;
    int li = ci & 63;
    return int3(s.bcoord[3 * slot], s.bcoord[3 * slot + 1], s.bcoord[3 * slot + 2]) * 4
           + int3(li & 3, (li >> 2) & 3, li >> 4);
}

// The slots of the 2^3 blocks round a particle's stencil, found once per particle: cells [b0 * 4, b0 * 4 + 8)
struct Stencil
{
    int3 b0;
    uint slot[8];
    __init(FlipSim s, int3 lo_cell)
    {
        b0 = lo_cell >> 2;
        for (int k = 0; k < 8; k++) slot[k] = find_block(s, b0 + int3(k & 1, (k >> 1) & 1, k >> 2));
    }
    int cell(FlipSim s, int3 c)
    {
        int3 bk = (c >> 2) - b0;
        if (any(bk < 0) || any(bk > 1)) return -1;
        uint sl = slot[bk.x + 2 * bk.y + 4 * bk.z];
        if (sl >= uint(s.cap)) return -1;
        int3 l = c & 3;
        return int(sl) * 64 + l.x + 4 * l.y + 16 * l.z;
    }
};

void weights(float3 fx, out float3 w0, out float3 w1, out float3 w2)
{
    w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
    w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
    w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
}

float wsel(float3 w0, float3 w1, float3 w2, int k, int axis)
{
    float3 w = k == 0 ? w0 : (k == 1 ? w1 : w2);
    return w[axis];
}

// --- colliders ---------------------------------------------------------------------------------------------------

float4 box_sdf(FlipSim s, int k, float3 p)
{
    int o = k * BOX;
    int np = int(s.boxes[o + 18]);
    if (np > 0)
    {
        int first = int(s.boxes[o + 17]);
        float best = -1.0e30;
        float3 n = float3(0, 0, 1);
        for (int j = 0; j < np; j++)
        {
            float4 pl = float4(s.planes[4 * (first + j)], s.planes[4 * (first + j) + 1], s.planes[4 * (first + j) + 2],
                               s.planes[4 * (first + j) + 3]);
            float d = dot(pl.xyz, p) - pl.w;
            if (d > best) { best = d; n = pl.xyz; }
        }
        return float4(best, n);
    }
    float3 h = float3(s.boxes[o + 7], s.boxes[o + 8], s.boxes[o + 9]);
    float3 q = abs(p) - h;
    float outside = length(max(q, float3(0.0)));
    float inside = min(max(q.x, max(q.y, q.z)), 0.0);
    float3 n;
    if (outside > 0.0) n = sign(p) * max(q, float3(0.0)) / outside;
    else if (q.x >= q.y && q.x >= q.z) n = float3(sign(p.x), 0, 0);
    else if (q.y >= q.z) n = float3(0, sign(p.y), 0);
    else n = float3(0, 0, sign(p.z));
    return float4(outside + inside, n);
}

struct SolidHit
{
    bool hit;
    float depth;   // how far inside (> 0)
    float3 n;      // outward normal of the solid
    float3 vel;    // the solid's velocity there
    int box;       // the box collider, or -1
};

// the first collider point p is inside of (ground, boxes, field parts, meshes); ``pad`` widens them
SolidHit solid_at(FlipSim s, float3 p, float pad, bool meshes)
{
    SolidHit r;
    r.hit = false; r.depth = 0.0; r.n = float3(0, 0, 1); r.vel = float3(0.0); r.box = -1;
    if (s.has_ground != 0 && p.z < s.ground_z + pad)
    {
        r.hit = true; r.depth = s.ground_z + pad - p.z; r.n = float3(0, 0, 1);
        return r;
    }
    if (s.n_box > 0)
    {
        BvhQuery q = bvh_query_aabb(*s.box_bvh, p, p);
        int k;
        while (q.next(k))
        {
            int o = k * BOX;
            float3 c = float3(s.boxes[o], s.boxes[o + 1], s.boxes[o + 2]);
            float4 qr = float4(s.boxes[o + 3], s.boxes[o + 4], s.boxes[o + 5], s.boxes[o + 6]);
            float4 sd = box_sdf(s, k, quat_inv_rot(qr, p - c));
            if (sd.x < pad)
            {
                r.hit = true; r.depth = pad - sd.x; r.n = quat_rot(qr, sd.yzw); r.box = k;
                r.vel = float3(s.boxes[o + 10], s.boxes[o + 11], s.boxes[o + 12])
                        + cross(float3(s.boxes[o + 13], s.boxes[o + 14], s.boxes[o + 15]), p - c);
                return r;
            }
        }
    }
    for (int j = 0; j < s.n_parts; j++)
    {
        int o = j * PART;
        float3 c = float3(s.parts[o], s.parts[o + 1], s.parts[o + 2]);
        float4 qr = float4(s.parts[o + 3], s.parts[o + 4], s.parts[o + 5], s.parts[o + 6]);
        float3 lp = quat_inv_rot(qr, p - c);
        float3 lo = float3(s.parts[o + 16], s.parts[o + 17], s.parts[o + 18]);
        float3 hi = float3(s.parts[o + 19], s.parts[o + 20], s.parts[o + 21]);
        if (all(lp >= lo) && all(lp <= hi))
        {
            float4 dg = brick_query(*s.bricks, int(s.parts[o + 13]), lp);
            float skin = s.parts[o + 14] + pad;
            if (dg.x < skin && dot(dg.yzw, dg.yzw) > 1.0e-12)
            {
                r.hit = true; r.depth = skin - dg.x; r.n = quat_rot(qr, normalize(dg.yzw));
                r.vel = float3(s.parts[o + 7], s.parts[o + 8], s.parts[o + 9])
                        + cross(float3(s.parts[o + 10], s.parts[o + 11], s.parts[o + 12]), p - c);
                return r;
            }
        }
    }
    if (meshes && s.has_mesh != 0)
    {
        MeshPointHit h = mesh_query_point_sign_normal(*s.mesh, p, 2.0 * s.dx + s.mesh_thick + pad);
        if (h.hit)
        {
            Mesh me = *s.mesh;
            int i0 = me.indices[3 * h.face], i1 = me.indices[3 * h.face + 1], i2 = me.indices[3 * h.face + 2];
            float w2 = 1.0 - h.u - h.v;
            float3 cp = h.u * ld3(me.points, i0) + h.v * ld3(me.points, i1) + w2 * ld3(me.points, i2);
            float3 d = p - cp;
            float dl = length(d);
            float dist = dl * h.sign;
            float skin = s.tri_thick[h.face] + pad;
            if (dist < skin)
            {
                r.hit = true; r.depth = skin - dist;
                r.n = dl > 1.0e-9 ? d / dl * h.sign : float3(0, 0, 1);
                r.vel = h.u * ld3(s.mesh_vel, i0) + h.v * ld3(s.mesh_vel, i1) + w2 * ld3(s.mesh_vel, i2);
                return r;
            }
        }
    }
    return r;
}

// --- open water round the tank (flip/ocean.py) -----------------------------------------------------------------------

struct OceanAt
{
    int4 at[3];    // each patch's four table cells
    float2 f[3];
    float2 p;
};

OceanAt ocean_at(OceanSim o, float2 p)
{
    OceanAt r = {};
    r.p = p;
    if (o.tiled != 0 && o.use_map != 0) return r;
    float size[3] = { o.s0, o.s1, o.s2 };
    for (int c = 0; c < o.patches; c++)
    {
        float2 q = p / size[c];
        q = (q - floor(q)) * float(o.n);
        int2 i = int2(floor(q));
        r.f[c] = q - float2(i);
        i = int2(i.x % o.n, i.y % o.n);
        int2 j = int2((i.x + 1) % o.n, (i.y + 1) % o.n);
        r.at[c] = int4(i.x * o.n + i.y, i.x * o.n + j.y, j.x * o.n + i.y, j.x * o.n + j.y);
    }
    return r;
}

float4 ocean_w(float2 f) { return float4((1.0 - f.x) * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * (1.0 - f.y), f.x * f.y); }

// the four height map cells round p and their weights
void map_at(OceanSim o, float2 p, out int4 at, out float4 w)
{
    float2 q = (p - float2(o.mx, o.my)) / o.mcell - 0.5;
    q = clamp(q, float2(0.0), float2(float(o.mnx - 1), float(o.mny - 1)));
    int2 i = min(int2(q), int2(o.mnx - 2, o.mny - 2));
    float2 f = q - float2(i);
    at = int4(i.x * o.mny + i.y, i.x * o.mny + i.y + 1, (i.x + 1) * o.mny + i.y, (i.x + 1) * o.mny + i.y + 1);
    w = float4((1.0 - f.x) * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * (1.0 - f.y), f.x * f.y);
}

// the height map's water there: surface (of its wet cells only), velocity, depth
float4 map_read(OceanSim o, float2 p, out float rise)
{
    int4 at; float4 w;
    map_at(o, p, at, w);
    float4 r = float4(0.0);
    float wet = 0.0;
    rise = 0.0;
    for (int e = 0; e < 4; e++)
    {
        float* m = o.map + MAP * at[e];
        if (!(m[3] > 0.0)) continue;
        r += w[e] * float4(m[0], m[1], m[2], 0.0);
        r.w += w[e] * m[3];
        rise += w[e] * o.mapw[at[e]];
        wet += w[e];
    }
    if (!(wet > 1.0e-6)) return float4(-1.0e30, 0.0, 0.0, 0.0);
    rise /= wet;
    return float4(r.xyz / wet, r.w);
}

// height of the ocean's surface (a z, still water's included)
float ocean_top(OceanSim o, OceanAt q)
{
    if (o.tiled != 0 && o.use_map != 0) { float up; return map_read(o, q.p, up).x; }
    float h = o.still;
    for (int c = 0; c < o.patches; c++)
    {
        float4 w = ocean_w(q.f[c]);
        for (int e = 0; e < 4; e++) h += w[e] * o.eta[c * o.n * o.n + q.at[c][e]];
    }
    return h;
}

// the ocean's velocity at p (over the surface: the surface's)
float3 ocean_vel(OceanSim o, OceanAt q, float3 p, float top)
{
    if (o.tiled != 0 && o.use_map != 0)
    {
        // the height map's flow is the same all the way down; up and down it goes from the bed's slope (no flow through
        // it is up to the bed itself, a collider) to the surface's own speed
        float up;
        float4 m = map_read(o, q.p, up);
        return float3(m.y, m.z, up * clamp(1.0 - (top - p.z) / max(m.w, 1.0e-6), 0.0, 1.0));
    }
    float d = max(top - p.z, 0.0);
    if (o.depth > 0.0) d *= o.depth / max(o.depth + top - o.still, 0.1 * o.depth);
    float l = sqrt(min(d / o.deep, 1.0)) * float(o.levels - 1);
    int l0 = min(int(l), o.levels - 2);
    // linear in depth between the two levels, which lie at deep (l / (levels - 1))^2
    float d0 = float(l0 * l0), d1 = float((l0 + 1) * (l0 + 1));
    float fl = clamp((l * l - d0) / (d1 - d0), 0.0, 1.0);
    float3 v = float3(0.0);
    for (int c = 0; c < o.patches; c++)
    {
        float4 w = ocean_w(q.f[c]);
        for (int k = 0; k < 2; k++)
        {
            float wk = k == 0 ? 1.0 - fl : fl;
            int base = (c * o.levels + l0 + k) * o.n * o.n;
            for (int e = 0; e < 4; e++) v += wk * w[e] * ld3(o.vel, base + q.at[c][e]);
        }
    }
    return v;
}

// the tile p is in, or -1 outside the window
int tile_of(OceanSim o, float2 p)
{
    int2 t = int2(floor(p / o.tile)) - int2(o.tx, o.ty);
    if (any(t < 0) || t.x >= o.tnx || t.y >= o.tny) return -1;
    return t.x * o.tny + t.y;
}
bool tile_on(OceanSim o, int t) { return t >= 0 && o.tiles[TILE * t] < 1.0e29; }

// how far inside the simulated tiles p is: metres to the nearest tile that is not, at most one tile; under 0: outside
float tiles_inside(OceanSim o, float2 p)
{
    float2 q = p / o.tile;
    int2 b = int2(floor(q));
    int2 t = b - int2(o.tx, o.ty);
    if (any(t < 0) || t.x >= o.tnx || t.y >= o.tny || !tile_on(o, t.x * o.tny + t.y)) return -1.0;
    float2 f = q - float2(b);
    float best = 1.0;
    for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
        {
            if (i == 0 && j == 0) continue;
            int2 n = t + int2(i, j);
            bool on = all(n >= 0) && n.x < o.tnx && n.y < o.tny && tile_on(o, n.x * o.tny + n.y);
            if (on) continue;
            float dx_ = i == 0 ? 0.0 : (i > 0 ? 1.0 - f.x : f.x);
            float dy_ = j == 0 ? 0.0 : (j > 0 ? 1.0 - f.y : f.y);
            best = min(best, sqrt(dx_ * dx_ + dy_ * dy_));
        }
    return best * o.tile;
}

bool outside_tank(OceanSim o, float3 p, float pad)
{
    if (o.tiled != 0)
    {
        int t = tile_of(o, p.xy);
        if (!tile_on(o, t) || p.z < o.tiles[TILE * t] + pad) return true;
        return pad > 0.0 && tiles_inside(o, p.xy) < pad;
    }
    return p.x < o.lx + pad || p.x > o.hx - pad || p.y < o.ly + pad || p.y > o.hy - pad || p.z < o.lz + pad;
}

// the steady flow in through the tank's sides, on top of the waves'
float3 ocean_inflow(OceanSim o, float3 p)
{
    float3 v = float3(0.0);
    if (o.tiled != 0)
    {
        int t = tile_of(o, p.xy);
        if (tile_on(o, t))  // under its floor
        {
            if (o.floor_open != 0 && p.z < o.tiles[TILE * t]) v.z = o.flow[int(o.tiles[TILE * t + 1])];
            return v;
        }
        for (int a = 0; a < 2; a++)  // towards the active tile beside it
            for (int e = -1; e <= 1; e += 2)
            {
                float2 q = p.xy;
                q[a] += float(e) * 0.4 * o.tile;
                int k = tile_of(o, q);
                if (tile_on(o, k)) v[a] += float(e) * o.flow[int(o.tiles[TILE * k + 1])];
            }
        return v;
    }
    if (p.z < o.lz) { v.z = o.floor_open != 0 ? o.inflow : 0.0; return v; }
    v.x = p.x < o.lx ? o.inflow : (p.x > o.hx ? -o.inflow : 0.0);
    v.y = p.y < o.ly ? o.inflow : (p.y > o.hy ? -o.inflow : 0.0);
    return v;
}

// what a face or centre at p meets: the ocean's own water past the tank's sides and floor (it moves as the ocean does;
// over its surface there is air, so what splashes out is gone), else the first collider
SolidHit wall_at(FlipSim s, float3 p, float pad)
{
    if (s.has_ocean != 0)
    {
        OceanSim o = *s.ocean;
        if (outside_tank(o, p, pad))
        {
            OceanAt q = ocean_at(o, p.xy);
            float top = ocean_top(o, q);
            if (p.z < top + 0.5 * s.dx)
            {
                SolidHit r;
                r.hit = true; r.depth = 0.0; r.n = float3(0, 0, 1); r.box = -1;
                r.vel = ocean_vel(o, q, p, top) + ocean_inflow(o, p);
                return r;
            }
        }
    }
    return solid_at(s, p, pad, true);
}

// --- the substep ---------------------------------------------------------------------------------------------------

[shader("compute")][numthreads(64, 1, 1)]
void fl_reset(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    if (i == 0)
    {
        s.counts[C_ACTIVE] = 0u;
        s.counts[C_LIQ] = 0u;
    }
    if (i < int(s.counts[C_PREV]))
    {
        uint h = s.bhash[i];
        s.keys[h] = EMPTY_KEY;
        s.vals[h] = NONE;
    }
}

int3 floor_cell(FlipSim s, float3 x) { return int3(floor((x - origin(s)) * s.inv_dx)); }

[shader("compute")][numthreads(64, 1, 1)]
void fl_mark(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n || s.flag[i] != LIQUID) return;
    int3 c = floor_cell(s, ld3(s.x, i));
    int3 b0 = (c - 2) >> 2, b1 = (c + 3) >> 2;
    for (int z = b0.z; z <= b1.z; z++)
        for (int y = b0.y; y <= b1.y; y++)
            for (int x = b0.x; x <= b1.x; x++)
                claim(s, int3(x, y, z));
}

void set_args(FlipSim s, int at, uint groups)
{
    s.counts[at] = min(groups, GRID_X);
    s.counts[at + 1] = max(1u, (groups + GRID_X - 1u) / GRID_X);
    s.counts[at + 2] = 1u;
    if (groups == 0u) { s.counts[at] = 0u; s.counts[at + 1] = 0u; s.counts[at + 2] = 0u; }
}

[shader("compute")][numthreads(1, 1, 1)]
void fl_args(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    uint c = min(s.counts[C_ACTIVE], uint(s.cap));
    s.counts[C_PREV] = c;
    set_args(s, C_GRID, c);
    set_args(s, C_RESET, max(1u, (c + 63u) / 64u));
    set_args(s, C_CG, c);
    set_args(s, C_CGT, (c + 63u) / 64u);
    set_args(s, C_EIGHTH, (c + 7u) / 8u);
    set_args(s, C_ONE, 1u);
    s.sums[0] = 0; s.sums[1] = 0; s.sums[2] = 0; s.sums[3] = 0;
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_nbr(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= int(s.counts[C_PREV])) return;
    int3 b = int3(s.bcoord[3 * i], s.bcoord[3 * i + 1], s.bcoord[3 * i + 2]);
    for (int d = 0; d < 6; d++)
    {
        int3 e = int3(0);
        e[d >> 1] = (d & 1) != 0 ? 1 : -1;
        uint ns = find_block(s, b + e);
        s.nbr[6 * i + d] = ns < uint(s.cap) ? ns : NONE;
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_p2g(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n || s.flag[i] != LIQUID) return;
    float3 x = ld3(s.x, i), v = ld3(s.v, i);
    float mass = s.rho_dx3 * 0.125;  // eight particles a cell
    float3 g = (x - origin(s)) * s.inv_dx;
    Stencil st = Stencil(s, int3(floor(g)) - 2);
    // faces: component a lives at cell index + 0.5 on the other two axes
    for (int a = 0; a < 3; a++)
    {
        float3 ga = g - 0.5;
        ga[a] += 0.5;
        int3 base = int3(floor(ga - 0.5));
        float3 fx = ga - float3(base);
        float3 w0, w1, w2;
        weights(fx, w0, w1, w2);
        float3 ca = float3(s.C[9 * i + 3 * a], s.C[9 * i + 3 * a + 1], s.C[9 * i + 3 * a + 2]);
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ci = st.cell(s, base + o);
            if (ci < 0) continue;
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            float3 dpos = (float3(o) - fx) * s.dx;
            Atomic<int64_t>* p = (Atomic<int64_t>*)(s.acc + ACC * ci + 2 * a);
            atomic_add_fixed(p, w * mass, s.mscale);
            atomic_add_fixed(p + 1, w * mass * (v[a] + dot(ca, dpos)), s.mscale);
        }
    }
    // cells: the phase field's mass
    {
        float3 gc = g - 0.5;
        int3 base = int3(floor(gc - 0.5));
        float3 fx = gc - float3(base);
        float3 w0, w1, w2;
        weights(fx, w0, w1, w2);
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ci = st.cell(s, base + o);
            if (ci < 0) continue;
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            atomic_add_fixed((Atomic<int64_t>*)(s.acc + ACC * ci + 6), w * mass, s.mscale);
        }
    }
}

// how much of a cell is set metal
float set_share(FlipSim s, int ci)
{
    return s.has_heat != 0 && ci >= 0 ? float(double(s.heat->acc[HACC * ci + 2]) / double(s.mscale)) / s.rho_dx3 : 0.0;
}

// the water on face a of cell ci, in cells full
float face_mass(FlipSim s, int ci, int a) { return float(double(s.acc[ACC * ci + 2 * a]) / double(s.mscale)) / s.rho_dx3; }

// Cloth in the water (a porous sheet, solvers/liquid.py): each cloth point's drag impulse on the water, a share
// per substep, onto the faces around it with the particles' own weights. Added after the particles' momentum
// (fl_faces), so it is a force, as gravity is, and conserves what the cloth lost.
// With sheet_by_mass the faces take shares by the water they carry as well, and the cloth reads the water's velocity
// with the same shares: all of a point's water speeds up alike. By the weights alone a face at the surface with a
// splash of water on it took as much as a full one and left at hundreds of m/s, which the cloth then followed.
[shader("compute")][numthreads(64, 1, 1)]
void fl_p2g_sheet(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n_sheet) return;
    float3 J = ld3(s.sheet_j, i) * s.sheet_scale;
    if (dot(J, J) <= 0.0) return;
    float3 g = (ld3(s.sheet_x, i) - origin(s)) * s.inv_dx;
    Stencil st = Stencil(s, int3(floor(g)) - 2);
    for (int a = 0; a < 3; a++)
    {
        float3 ga = g - 0.5;
        ga[a] += 0.5;
        int3 base = int3(floor(ga - 0.5));
        float3 fx = ga - float3(base);
        float3 w0, w1, w2;
        weights(fx, w0, w1, w2);
        float share = 1.0;
        if (s.sheet_by_mass != 0)
        {
            float m = 0.0;
            for (int c = 0; c < 27; c++)
            {
                int3 o = int3(c % 3, (c / 3) % 3, c / 9);
                int ci = st.cell(s, base + o);
                if (ci >= 0) m += wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2) * face_mass(s, ci, a);
            }
            if (m <= 0.0) continue;
            share = 1.0 / m;
        }
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ci = st.cell(s, base + o);
            if (ci < 0) continue;
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            if (s.sheet_by_mass != 0) w *= share * face_mass(s, ci, a);
            atomic_add_fixed((Atomic<int64_t>*)(s.acc + ACC * ci + 7 + a), w * J[a], s.mscale);
        }
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_faces(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float dt = pc.dt;
    int3 cc = cell_coord_of(s, ci);
    uint ff = 0u;
    SolidHit own = wall_at(s, origin(s) + (float3(cc) + 0.5) * s.dx, 0.0);
    for (int a = 0; a < 3; a++)
    {
        int64_t m = s.acc[ACC * ci + 2 * a];
        float u = 0.0, uo = 0.0;
        if (m > 0)
        {
            uo = float(double(s.acc[ACC * ci + 2 * a + 1]) / double(m));
            // gravity and the cloth's push come in as forces: FLIP's old grid (uo) leaves them out
            u = uo + dt * gravity(s)[a] + float(double(s.acc[ACC * ci + 7 + a]) / double(m));
            ff |= 1u << (3 + a);
        }
        // solid if the face, or the centre of either cell it parts, is in a collider (walls between faces)
        float3 fp = origin(s) + (float3(cc) + 0.5) * s.dx;
        fp[a] -= 0.5 * s.dx;
        SolidHit h = wall_at(s, fp, 1.0e-4 * s.dx);
        if (!h.hit && own.hit) h = own;
        if (!h.hit)
        {
            float3 lp = fp;
            lp[a] -= 0.5 * s.dx;
            h = wall_at(s, lp, 0.0);
        }
        if (h.hit)
        {
            u = h.vel[a];
            uo = u;
            ff |= 1u << a;
        }
        else if (max(set_share(s, ci), set_share(s, cell_nbr(s, ci, 2 * a))) >= 0.5)  // set metal is a wall
        {
            u = 0.0;
            uo = 0.0;
            ff |= 1u << a;
        }
        s.u[3 * ci + a] = u;
        s.uold[3 * ci + a] = uo;
    }
    if (own.hit) ff |= 1u << 6;
    s.fflag[ci] = ff;
    s.phi[ci] = float(double(s.acc[ACC * ci + 6]) / double(s.mscale)) / s.rho_dx3;
}

// face a of cell ci's lower side is solid / its velocity; the upper face is the lower face of the neighbour
bool face_solid(FlipSim s, int ci, int a) { return ci >= 0 && (s.fflag[ci] & (1u << a)) != 0u; }

// what the pressure solve sees of face a of cell ci: the volume flux through it and how easily pressure moves it (1
// for water alone)
float face_flux(FlipSim s, int ci, int a) { return s.n_sed > 0 ? s.sed->f[SFL * ci + 6 + a] : s.u[3 * ci + a]; }
float mobility(FlipSim s, int ci, int a) { return s.n_sed > 0 && ci >= 0 ? s.sed->f[SFL * ci + 9 + a] : 1.0; }

// the shared tail of every per-cell CG kernel: a deterministic sum over the block's 64 cells into partial[slot]
groupshared float g_red[64];
groupshared float g_rmax[64];

void block_reduce(FlipSim s, int bi, int li, float v, float rmax, bool want_rmax)
{
    g_red[li] = v;
    g_rmax[li] = rmax;
    GroupMemoryBarrierWithGroupSync();
    for (int w = 32; w > 0; w >>= 1)
    {
        if (li < w)
        {
            g_red[li] += g_red[li + w];
            g_rmax[li] = max(g_rmax[li], g_rmax[li + w]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (li == 0)
    {
        s.partial[bi] = g_red[0];
        atomic_max_f((Atomic<uint>*)(s.counts + C_PMAX), abs(g_red[0]));
        if (want_rmax) atomic_max_f((Atomic<uint>*)(s.counts + C_RMAX), g_rmax[0]);
    }
}

bool is_liquid(FlipSim s, int ci) { return ci >= 0 && (s.cflag[ci] & 1u) != 0u; }
float phi_of(FlipSim s, int ci) { return ci >= 0 ? s.phi[ci] : 0.0; }

// ghost-fluid weight of the face between liquid cell (phase pl) and air cell (phase pa)
float ghost(float pl, float pa)
{
    float th = (pl - 0.5) / max(pl - pa, 1.0e-6);
    return 1.0 / clamp(th, 0.05, 1.0);
}

// surface tension's pressure (P dt / rho) where the surface crosses between liquid cell cl and air cell ca
float surface_pressure(FlipSim s, int cl, int ca, float pl, float pa, float dt)
{
    float k = s.ten[TEN * cl + 5];
    if (ca >= 0) k = lerp(k, s.ten[TEN * ca + 5], clamp((pl - 0.5) / max(pl - pa, 1.0e-6), 0.0, 1.0));
    return s.sigma * k * dt;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_cells(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int li = int(lt.x);
    int ci = bi * 64 + li;
    float dt = pc.dt;
    float ph = s.phi[ci];
    uint cf = 0u;
    if ((s.fflag[ci] & (1u << 6)) != 0u)  // centre in a collider: its faces into other such cells are deep
    {
        uint deep = 0u;
        for (int a = 0; a < 3; a++)
        {
            int lo = cell_nbr(s, ci, 2 * a);
            if (lo >= 0 && (s.fflag[lo] & (1u << 6)) != 0u) deep |= 1u << (7 + a);
        }
        s.fflag[ci] |= deep;
    }
    float diag = 0.0, b = 0.0;
    if (ph >= 0.5)
    {
        float div = 0.0, surf = 0.0;
        bool closed = true;  // no air next to it
        for (int d = 0; d < 6; d++)
        {
            int a = d >> 1;
            bool up = (d & 1) != 0;
            int nb = cell_nbr(s, ci, d);
            int owner = up ? nb : ci;  // the cell whose lower face this is
            float uf = owner >= 0 ? face_flux(s, owner, a) : 0.0;
            div += up ? uf : -uf;
            if (owner >= 0 && face_solid(s, owner, a)) continue;
            float pn = phi_of(s, nb);
            float mob = mobility(s, owner, a);
            if (pn >= 0.5) { diag += mob; cf |= 1u << (1 + d); }
            else
            {
                closed = false;
                float gw = mob * ghost(ph, pn);
                diag += gw;
                if (s.sigma > 0.0) surf += gw * surface_pressure(s, ci, nb, ph, pn, dt);
            }
        }
        div *= s.inv_dx;
        if (diag > 0.0)
        {
            cf |= 1u;
            // packed cells spread back over a relaxation time (keeps the volume; never a kick in one substep)
            // (with a solid in the cell only the water there is pushed out, or a jelly would swell by its own seeding)
            float over = max(ph - 1.0, 0.0);
            if (s.n_sed > 0)
                over = min(over * s.sed->f[SFL * ci + 12], float(double(s.acc[ACC * ci + 6]) / double(s.mscale)) / s.rho_dx3);
            float src = 0.0;
            if (s.n_flow > 0 && s.tap->src[ci] != 0)
            {
                // water pushed in here makes the rest give way at once, and what was taken out draws it in
                float q = float(s.tap->src[ci]) * 0.125;
                if (q > 0.0 && !closed) q = min(q, over);
                if (q > 0.0 || closed) src = q / dt;
                over = max(over - max(q, 0.0), 0.0);
            }
            src += s.kappa * min(over, 0.5) / max(dt, s.relax);
            b = s.dx * s.dx * (src - div) + surf;
            ((Atomic<uint>*)(s.counts + C_LIQ)).add(1u);
        }
    }
    s.cflag[ci] = cf;
    float z = diag > 0.0 ? b / diag : 0.0;
    float* g = s.cg + 6 * ci;
    g[0] = 0.0; g[1] = b; g[2] = z; g[3] = z; g[4] = 0.0; g[5] = diag;
    block_reduce(s, bi, li, b * z, abs(b), true);
}

// fixed-point total of the blocks' partials into sums[k] (scaled by the largest partial: exact, any order)
[shader("compute")][numthreads(64, 1, 1)]
void fl_sum(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= int(s.counts[C_PREV])) return;
    float mx = key_float(s.counts[C_PMAX]);
    if (!(mx > 0.0)) return;
    float scale = 1099511627776.0 / mx;  // 2^40
    atomic_add_fixed((Atomic<int64_t>*)(s.sums + pc.off), s.partial[i], scale);
}

float total(FlipSim s, int k)
{
    float mx = key_float(s.counts[C_PMAX]);
    if (!(mx > 0.0)) return 0.0;
    return float(double(s.sums[k]) / (1099511627776.0 / double(mx)));
}

void stop_cg(FlipSim s)
{
    set_args(s, C_CG, 0u);
    set_args(s, C_CGT, 0u);
    set_args(s, C_EIGHTH, 0u);
    set_args(s, C_ONE, 0u);
}

[shader("compute")][numthreads(1, 1, 1)]
void fl_cg_init(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    s.scal[0] = total(s, 0);
    s.scal[2] = 0.0;
    float rmax = key_float(s.counts[C_RMAX]);
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u;
    s.sums[0] = 0;
    if (s.counts[C_LIQ] == 0u || !(rmax > s.tol * s.dx * s.dx / pc.dt)) stop_cg(s);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_cg_q(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int li = int(lt.x);
    int ci = bi * 64 + li;
    uint cf = s.cflag[ci];
    float dq = 0.0;
    if ((cf & 1u) != 0u)
    {
        float* g = s.cg + 6 * ci;
        float q = g[5] * g[3];
        for (int d = 0; d < 6; d++)
            if ((cf & (1u << (1 + d))) != 0u)
            {
                int nb = cell_nbr(s, ci, d);
                q -= mobility(s, (d & 1) != 0 ? nb : ci, d >> 1) * s.cg[6 * nb + 3];
            }
        g[4] = q;
        dq = g[3] * q;
    }
    block_reduce(s, bi, li, dq, 0.0, false);
}

[shader("compute")][numthreads(1, 1, 1)]
void fl_cg_a(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    float dq = total(s, 0);
    s.scal[1] = abs(dq) > 1.0e-30 ? s.scal[0] / dq : 0.0;
    s.counts[C_PMAX] = 0u;
    s.sums[0] = 0;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_cg_x(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int li = int(lt.x);
    int ci = bi * 64 + li;
    float rz = 0.0, ra = 0.0;
    if ((s.cflag[ci] & 1u) != 0u)
    {
        float* g = s.cg + 6 * ci;
        float al = s.scal[1];
        g[0] += al * g[3];
        g[1] -= al * g[4];
        g[2] = g[1] / g[5];
        rz = g[1] * g[2];
        ra = abs(g[1]);
    }
    block_reduce(s, bi, li, rz, ra, true);
}

[shader("compute")][numthreads(1, 1, 1)]
void fl_cg_b(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    float rz = total(s, 0);
    s.scal[2] = s.scal[0] > 1.0e-30 ? rz / s.scal[0] : 0.0;
    s.scal[0] = rz;
    float rmax = key_float(s.counts[C_RMAX]);
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u;
    s.sums[0] = 0;
    s.counts[C_ITERS] += 1u;
    if (!(rmax > s.tol * s.dx * s.dx / pc.dt)) stop_cg(s);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_cg_d(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    if ((s.cflag[ci] & 1u) == 0u) return;
    float* g = s.cg + 6 * ci;
    g[3] = g[2] + s.scal[2] * g[3];
}

// after the last iteration: was the solve still running? (counted once per substep)
[shader("compute")][numthreads(1, 1, 1)]
void fl_cg_end(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    if (s.counts[C_ONE] != 0u) s.counts[C_UNCONV] += 1u;
    set_args(s, C_ONE, 1u);
}

// --- multigrid (flip/core.py ``multigrid``) ----------------------------------------------------------------------------
// The pressure solve's rounds grow with the water's depth in cells when each round only passes news one cell on. Here
// each round's step is corrected on ever coarser grids (cells joined 2^3 to one, five times over, so 32 cells to one),
// which carry it across the water at once. A V-cycle as the preconditioner of the same conjugate gradients: the answer
// is the same to the solver's tolerance. Coarse equations are sums of the fine ones (aggregation), halved, which is what
// a Laplacian on cells twice as wide is (Braess 1995); a damped Jacobi sweep before and after on every grid keeps it
// symmetric. Grids 1 and 2 are 2^3 and 1 per block; 3 to 5 join blocks, in a hash table of their own. Children are
// added in a fixed order, so runs repeat bit for bit.
static const int MG_LAST = 5;    // the coarsest grid
static const int MG_NODE = 12;   // floats per node: 0..5 couplings, 6 leak (to the free surface), 7 omega / diagonal,
                                 // 8 right side, 9, 10 the correction (10: a sweep before the last on the coarsest)
static const int MG_LINK = 18;   // ints per node of grids 3 to 5: block coordinate 3, hash entry, neighbours 6, children 8
static const float MG_OMEGA = 0.8;

struct MgSim
{
    float* node;     // 12 nodes per slot: 8 of grid 1, then 1 each of grids 2 to 5
    int* link;       // MG_LINK per node of grids 3 to 5
    int* parent;     // per node of grids 2 to 4
    uint64_t* keys;  // hash table of the nodes of grids 3 to 5, as big as the blocks'
    uint* vals;
    uint* count;     // nodes of grids 3 to 5
};

int mg_first(FlipSim s, int l) { return l == 1 ? 0 : (6 + l) * s.cap; }  // of a grid's nodes
float* mg_at(FlipSim s, int l, int i) { return s.mg->node + MG_NODE * (mg_first(s, l) + i); }
int* mg_link(FlipSim s, int l, int i) { return s.mg->link + MG_LINK * ((l - 3) * s.cap + i); }
int mg_nodes(FlipSim s, int l)
{
    int c = int(s.counts[C_PREV]);
    return l == 1 ? 8 * c : (l == 2 ? c : int(s.mg->count[l - 3]));
}
int3 mg_key(int3 b, int l) { return int3(b.x + (l - 4) * (1 << 19), b.y, b.z); }  // grids share the table

int mg_find(FlipSim s, int3 b, int l)
{
    int e = find_key(s.mg->keys, s.hmask, s.max_probe, mg_key(b, l));
    return e < 0 ? -1 : int(s.mg->vals[e]);
}

[shader("compute")][numthreads(64, 1, 1)]
void fm_claim(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= int(s.counts[C_PREV])) return;
    int3 b = int3(s.bcoord[3 * i], s.bcoord[3 * i + 1], s.bcoord[3 * i + 2]);
    for (int l = 3; l <= MG_LAST; l++)
    {
        int3 c = b >> (l - 2);
        bool fresh;
        int e = insert_key(s.mg->keys, s.hmask, s.max_probe, mg_key(c, l), fresh);
        if (e < 0) s.counts[C_OVERFLOW] = 1u;
        if (!fresh) continue;
        int at = l - 3;  // (first: a pointer moved back by a constant loses NVIDIA cards, driver 617)
        int n = int(((Atomic<uint>*)(s.mg->count + at)).add(1u));  // (never more than the blocks)
        int* k = mg_link(s, l, n);
        k[0] = c.x; k[1] = c.y; k[2] = c.z; k[3] = e;
        for (int q = 0; q < 8; q++) k[10 + q] = -1;
        s.mg->vals[e] = uint(n);
    }
}

// each node's parent and its place among the children, and the neighbours of grids 3 to 5
[shader("compute")][numthreads(64, 1, 1)]
void fm_link(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    for (int l = 2; l <= MG_LAST; l++)
    {
        if (i >= mg_nodes(s, l)) continue;
        int* k = l > 2 ? mg_link(s, l, i) : s.bcoord + 3 * i;
        int3 b = int3(k[0], k[1], k[2]);
        if (l > 2)
            for (int d = 0; d < 6; d++)
            {
                int3 e = int3(0);
                e[d >> 1] = (d & 1) != 0 ? 1 : -1;
                k[4 + d] = mg_find(s, b + e, l);
            }
        if (l == MG_LAST) continue;
        int p = mg_find(s, b >> 1, l + 1);
        s.mg->parent[(l - 2) * s.cap + i] = p;
        if (p >= 0) mg_link(s, l + 1, p)[10 + (b.x & 1) + 2 * (b.y & 1) + 4 * (b.z & 1)] = i;
    }
}

// the table empty again, for the next solve
[shader("compute")][numthreads(64, 1, 1)]
void fm_reset(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    for (int l = 3; l <= MG_LAST; l++)
        if (i < mg_nodes(s, l))
        {
            int e = mg_link(s, l, i)[3];
            s.mg->keys[e] = EMPTY_KEY;
            s.mg->vals[e] = NONE;
        }
}

[shader("compute")][numthreads(1, 1, 1)]
void fm_none(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    for (int l = 0; l < 3; l++) s.mg->count[l] = 0u;
}

[shader("compute")][numthreads(64, 1, 1)]
void fm_clear(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i <= s.hmask) { s.mg->keys[i] = EMPTY_KEY; s.mg->vals[i] = NONE; }
    if (i < 3) s.mg->count[i] = 0u;
}

// child q (its place x + 2 y + 4 z) of node n of grid l, in grid l - 1, or -1
int mg_child(FlipSim s, int l, int n, int q)
{
    if (l == 2) return 8 * n + q;
    if (l > 2) return mg_link(s, l, n)[10 + q];
    int3 c = 2 * int3(n & 1, (n >> 1) & 1, (n >> 2) & 1) + int3(q & 1, (q >> 1) & 1, q >> 2);
    return (n >> 3) * 64 + c.x + 4 * c.y + 16 * c.z;
}

int mg_nbr(FlipSim s, int l, int i, int d)
{
    if (l == 2)
    {
        uint n = s.nbr[6 * i + d];
        return n == NONE ? -1 : int(n);
    }
    if (l > 2) return mg_link(s, l, i)[4 + d];
    int bit = 1 << (d >> 1);
    bool up = (d & 1) != 0;
    if (((i & bit) != 0) != up) return i ^ bit;
    uint n = s.nbr[6 * (i >> 3) + d];
    return n == NONE ? -1 : 8 * int(n) + ((i & 7) ^ bit);
}

int mg_parent(FlipSim s, int l, int i)
{
    if (l == 0) return (i >> 6) * 8 + ((i >> 1) & 1) + 2 * ((i >> 3) & 1) + 4 * ((i >> 5) & 1);
    return l == 1 ? i >> 3 : s.mg->parent[(l - 2) * s.cap + i];
}

// a cell's coupling to its neighbour nb along d
float mg_cell_w(FlipSim s, int ci, int nb, int d) { return mobility(s, (d & 1) != 0 ? nb : ci, d >> 1); }

// the equations of grid pc.off from those of the grid under it
[shader("compute")][numthreads(64, 1, 1)]
void fm_coarse(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int l = pc.off, i = int(thread_flat(gid, lt, 64));
    if (i >= mg_nodes(s, l)) return;
    float w[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    float leak = 0.0;
    for (int q = 0; q < 8; q++)
    {
        int c = mg_child(s, l, i, q);
        if (c < 0) continue;
        if (l == 1)
        {
            uint cf = s.cflag[c];
            if ((cf & 1u) == 0u) continue;
            float in_ = 0.0;
            for (int d = 0; d < 6; d++)
            {
                if ((cf & (1u << (1 + d))) == 0u) continue;
                float m = mg_cell_w(s, c, cell_nbr(s, c, d), d);
                in_ += m;
                if (((q >> (d >> 1)) & 1) == (d & 1)) w[d] += 0.5 * m;
            }
            leak += 0.5 * max(s.cg[6 * c + 5] - in_, 0.0);
        }
        else
        {
            float* g = mg_at(s, l - 1, c);
            for (int d = 0; d < 6; d++)
                if (((q >> (d >> 1)) & 1) == (d & 1)) w[d] += 0.5 * g[d];
            leak += 0.5 * g[6];
        }
    }
    float* g = mg_at(s, l, i);
    float diag = leak;
    for (int d = 0; d < 6; d++) { g[d] = w[d]; diag += w[d]; }
    g[6] = leak;
    g[7] = diag > 1.0e-6 ? MG_OMEGA / diag : 0.0;
}

// a node's right side after the first sweep of grid l has been taken off
float mg_left(FlipSim s, int l, int i)
{
    if (l == 0)
    {
        uint cf = s.cflag[i];
        if ((cf & 1u) == 0u) return 0.0;
        float r = (1.0 - MG_OMEGA) * s.cg[6 * i + 1];
        for (int d = 0; d < 6; d++)
            if ((cf & (1u << (1 + d))) != 0u)
            {
                int nb = cell_nbr(s, i, d);
                r += mg_cell_w(s, i, nb, d) * MG_OMEGA * s.cg[6 * nb + 1] / s.cg[6 * nb + 5];
            }
        return r;
    }
    float* g = mg_at(s, l, i);
    if (!(g[7] > 0.0)) return 0.0;
    float r = (1.0 - MG_OMEGA) * g[8];
    for (int d = 0; d < 6; d++)
        if (g[d] > 0.0)
        {
            float* h = mg_at(s, l, mg_nbr(s, l, i, d));
            r += g[d] * h[7] * h[8];
        }
    return r;
}

// down: what is left on the grid under grid pc.off, added up
[shader("compute")][numthreads(64, 1, 1)]
void fm_down(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int l = pc.off, i = int(thread_flat(gid, lt, 64));
    if (i >= mg_nodes(s, l)) return;
    float* g = mg_at(s, l, i);
    float r = 0.0;
    if (g[7] > 0.0)
        for (int q = 0; q < 8; q++)
        {
            int c = mg_child(s, l, i, q);
            if (c >= 0) r += mg_left(s, l - 1, c);
        }
    g[8] = r;
}

// the first sweep and the coarser grid's correction at a node
float mg_guess(FlipSim s, int l, int i)
{
    float* g = mg_at(s, l, i);
    float e = g[7] * g[8];
    if (l < MG_LAST)
    {
        int p = mg_parent(s, l, i);
        if (p >= 0) e += mg_at(s, l + 1, p)[9];
    }
    return e;
}

// up: grid pc.off corrected and swept again (into 10 on the coarsest, which has one more sweep: fm_last)
[shader("compute")][numthreads(64, 1, 1)]
void fm_up(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int l = pc.off, i = int(thread_flat(gid, lt, 64));
    if (i >= mg_nodes(s, l)) return;
    float* g = mg_at(s, l, i);
    float e = 0.0;
    if (g[7] > 0.0)
    {
        e = (1.0 - MG_OMEGA) * mg_guess(s, l, i) + g[7] * g[8];
        for (int d = 0; d < 6; d++)
            if (g[d] > 0.0) e += g[7] * g[d] * mg_guess(s, l, mg_nbr(s, l, i, d));
    }
    g[l == MG_LAST ? 10 : 9] = e;
}

[shader("compute")][numthreads(64, 1, 1)]
void fm_last(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= mg_nodes(s, MG_LAST)) return;
    float* g = mg_at(s, MG_LAST, i);
    float e = (1.0 - MG_OMEGA) * g[10] + g[7] * g[8];
    for (int d = 0; d < 6; d++)
        if (g[d] > 0.0) e += g[7] * g[d] * mg_at(s, MG_LAST, mg_nbr(s, MG_LAST, i, d))[10];
    g[9] = g[7] > 0.0 ? e : 0.0;
}

float mg_cell_guess(FlipSim s, int ci)
{
    return MG_OMEGA * s.cg[6 * ci + 1] / s.cg[6 * ci + 5] + mg_at(s, 1, mg_parent(s, 0, ci))[9];
}

// up to the cells: z, and r . z
[shader("compute")][numthreads(64, 1, 1)]
void fm_cells(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int li = int(lt.x);
    int ci = bi * 64 + li;
    uint cf = s.cflag[ci];
    float rz = 0.0;
    if ((cf & 1u) != 0u)
    {
        float* g = s.cg + 6 * ci;
        float v = g[1];
        for (int d = 0; d < 6; d++)
            if ((cf & (1u << (1 + d))) != 0u)
            {
                int nb = cell_nbr(s, ci, d);
                v += mg_cell_w(s, ci, nb, d) * mg_cell_guess(s, nb);
            }
        g[2] = (1.0 - MG_OMEGA) * mg_cell_guess(s, ci) + MG_OMEGA * v / g[5];
        rz = g[1] * g[2];
    }
    block_reduce(s, bi, li, rz, 0.0, false);
}

[shader("compute")][numthreads(1, 1, 1)]
void fm_beta(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    float rz = total(s, 0);
    s.scal[2] = pc.off == 0 && s.scal[0] > 1.0e-30 ? rz / s.scal[0] : 0.0;  // (off 1: the first round)
    s.scal[0] = rz;
    s.counts[C_PMAX] = 0u;
    s.sums[0] = 0;
}

[shader("compute")][numthreads(64, 1, 1)]
void fm_x(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int li = int(lt.x);
    int ci = bi * 64 + li;
    float ra = 0.0;
    if ((s.cflag[ci] & 1u) != 0u)
    {
        float* g = s.cg + 6 * ci;
        g[0] += s.scal[1] * g[3];
        g[1] -= s.scal[1] * g[4];
        ra = abs(g[1]);
    }
    block_reduce(s, bi, li, 0.0, ra, true);
}

[shader("compute")][numthreads(1, 1, 1)]
void fm_check(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    float rmax = key_float(s.counts[C_RMAX]);
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u;
    s.counts[C_ITERS] += 1u;
    if (!(rmax > s.tol * s.dx * s.dx / pc.dt)) stop_cg(s);
}

float pressure(FlipSim s, int ci) { return is_liquid(s, ci) ? s.cg[6 * ci] : 0.0; }

[shader("compute")][numthreads(64, 1, 1)]
void fl_project(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    int3 cc = cell_coord_of(s, ci);
    for (int a = 0; a < 3; a++)
    {
        int lo = cell_nbr(s, ci, 2 * a);
        bool lh = is_liquid(s, ci), ll = is_liquid(s, lo);
        if (!lh && !ll) continue;
        if (face_solid(s, ci, a))
        {
            // the liquid's pressure on the solid: impulse p rho dx^2 (p = P dt / rho), into the solid
            float3 fp = origin(s) + (float3(cc) + 0.5) * s.dx;
            fp[a] -= 0.5 * s.dx;
            float3 e = float3(0.0);
            e[a] = 1.0;
            float3 imp = (pressure(s, lo) - pressure(s, ci)) * s.density * s.dx * s.dx * e;
            if (s.n_box > 0 && dot(imp, imp) > 0.0)
            {
                // the collider is on the dry side: the face, or that cell's centre (a face can lie just outside it)
                SolidHit h = solid_at(s, fp, 1.0e-4 * s.dx, false);
                if (h.box < 0)
                {
                    float3 dp = fp;
                    dp[a] += (lh ? -0.5 : 0.5) * s.dx;
                    h = solid_at(s, dp, 0.0, false);
                }
                // plain boxes take the pressure on their own surface (fl_box_force); hulls their solid faces
                if (h.box >= 0 && s.boxes[h.box * BOX + 19] > 0.5 && s.boxes[h.box * BOX + 18] > 0.5)
                {
                    int o = h.box * BOX;
                    float3 r = fp - float3(s.boxes[o], s.boxes[o + 1], s.boxes[o + 2]);
                    float3 ang = cross(r, imp);
                    Atomic<int64_t>* p = (Atomic<int64_t>*)(s.box_imp + 6 * h.box);
                    atomic_add_fixed(p, imp.x, s.iscale);
                    atomic_add_fixed(p + 1, imp.y, s.iscale);
                    atomic_add_fixed(p + 2, imp.z, s.iscale);
                    atomic_add_fixed(p + 3, ang.x, s.iscale);
                    atomic_add_fixed(p + 4, ang.y, s.iscale);
                    atomic_add_fixed(p + 5, ang.z, s.iscale);
                }
            }
            continue;
        }
        float ph = s.phi[ci], pl = phi_of(s, lo);
        float grad;
        if (lh && ll) grad = s.cg[6 * ci] - s.cg[6 * lo];
        else if (lh) grad = (s.cg[6 * ci] - (s.sigma > 0.0 ? surface_pressure(s, ci, lo, ph, pl, pc.dt) : 0.0)) * ghost(ph, pl);  // air below: ghost pressure
        else grad = ((s.sigma > 0.0 ? surface_pressure(s, lo, ci, pl, ph, pc.dt) : 0.0) - s.cg[6 * lo]) * ghost(pl, ph);  // air above
        if (s.n_sed > 0)  // the same gradient on water and solid, with the drag between them (fls_faces)
        {
            float* f = s.sed->f + SFL * ci;
            s.u[3 * ci + a] -= grad * s.inv_dx * f[13 + a];
            f[a] -= grad * s.inv_dx * f[16 + a];
        }
        else s.u[3 * ci + a] -= grad * s.inv_dx;
        s.fflag[ci] |= 1u << (3 + a);
    }
}

// --- viscosity -------------------------------------------------------------------------------------------------------
// Backward Euler on the faces, in variational form (Batty and Bridson 2008): minimise
//   sum V_f (u - u*)^2 / 2 + dt nu sum V (e : e),  e the strain rate, V the liquid's share of each volume.
// Nothing pushes on the free surface (no stress there comes out by itself), and faces in a collider keep its velocity
// (no slip). An edge along a wall has its velocity half a cell away, not a whole one: twice the stiffness.

float fill(FlipSim s, int ci) { return ci >= 0 ? s.vis[VIS * ci + 24] : 0.0; }
bool centre_solid(FlipSim s, int ci) { return ci >= 0 && (s.fflag[ci] & (1u << 6)) != 0u; }
float thicker(FlipSim s, int ci) { return s.has_heat != 0 && ci >= 0 ? s.heat->f[HF * ci + 5] : 1.0; }
int nbr2(FlipSim s, int ci, int d, int e) { int n = cell_nbr(s, ci, d); return n < 0 ? -1 : cell_nbr(s, n, e); }
static const int EA[3] = { 0, 0, 1 };  // the edge's two axes: xy, xz, yz
static const int EB[3] = { 1, 2, 2 };
int edge_of(int a, int b) { return a + b - 1; }

// the next solve's sizes and totals (the one before left them at 0)
[shader("compute")][numthreads(1, 1, 1)]
void fl_rearm(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    uint c = s.counts[C_PREV];
    set_args(s, C_CG, c);
    set_args(s, C_CGT, (c + 63u) / 64u);
    set_args(s, C_EIGHTH, (c + 7u) / 8u);
    set_args(s, C_ONE, 1u);
    s.sums[0] = 0;
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u; s.counts[C_LIQ] = 0u;
}

// How full each cell is. Particles beside a wall spread a sixth of their volume into it: that share is counted back
// where it came from, or the liquid would grip the wall too little and slip.
[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_fill(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float v = s.phi[ci];
    if (!centre_solid(s, ci))
        for (int d = 0; d < 6; d++)
        {
            int k = cell_nbr(s, ci, d);
            if (centre_solid(s, k)) v += phi_of(s, k);
        }
    s.vis[VIS * ci + 24] = clamp(v, 0.0, 1.0);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_w(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* g = s.vis + VIS * ci;
    for (int a = 0; a < 3; a++) g[18 + a] = centre_solid(s, ci) ? 0.0 : 2.0 * fill(s, ci) * thicker(s, ci);
    for (int e = 0; e < 3; e++)
    {
        int c[4] = { ci, cell_nbr(s, ci, 2 * EA[e]), cell_nbr(s, ci, 2 * EB[e]), nbr2(s, ci, 2 * EA[e], 2 * EB[e]) };
        float sum = 0.0;
        int wet = 0;
        for (int k = 0; k < 4; k++)
            if (!centre_solid(s, c[k])) { sum += fill(s, c[k]) * thicker(s, c[k]); wet++; }
        g[21 + e] = wet > 0 ? sum / float(wet) * (wet < 4 ? 2.0 : 1.0) : 0.0;
    }
}

float vread(FlipSim s, int ci, int a) { return ci < 0 ? 0.0 : (pc.off == 0 ? s.u[3 * ci + a] : s.vis[VIS * ci + 3 + a]); }

// stress of the velocity (off 0) or of the search direction (off 1), as velocity change: dt nu / dx^2 V (difference)
[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_s(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* g = s.vis + VIS * ci;
    float k = pc.dt * s.nu * s.inv_dx * s.inv_dx;
    int lo[3] = { cell_nbr(s, ci, 0), cell_nbr(s, ci, 2), cell_nbr(s, ci, 4) };
    for (int a = 0; a < 3; a++)
        g[12 + a] = g[18 + a] > 0.0 ? k * g[18 + a] * (vread(s, cell_nbr(s, ci, 2 * a + 1), a) - vread(s, ci, a)) : 0.0;
    for (int e = 0; e < 3; e++)
    {
        int a = EA[e], b = EB[e];
        g[15 + e] = g[21 + e] > 0.0 ? k * g[21 + e] * (vread(s, ci, a) - vread(s, lo[b], a) + vread(s, ci, b) - vread(s, lo[a], b)) : 0.0;
    }
}

float vstress(FlipSim s, int ci, int k) { return ci < 0 ? 0.0 : s.vis[VIS * ci + k]; }

// the stress's pull on face a of cell ci (the operator less its mass term)
float vis_pull(FlipSim s, int ci, int a)
{
    float f = vstress(s, cell_nbr(s, ci, 2 * a), 12 + a) - vstress(s, ci, 12 + a);
    for (int b = 0; b < 3; b++)
        if (b != a) f += vstress(s, ci, 15 + edge_of(a, b)) - vstress(s, cell_nbr(s, ci, 2 * b + 1), 15 + edge_of(a, b));
    return f;
}

// a face's velocity error, weighed by how much liquid the face carries: nearly empty faces settle last and move nothing
float vis_error(FlipSim s, float r) { return abs(r) / (1.0 + 8.0 * pc.dt * s.nu * s.inv_dx * s.inv_dx); }

float face_fill(FlipSim s, int ci, int a) { return 0.5 * (fill(s, ci) + fill(s, cell_nbr(s, ci, 2 * a))); }

[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_init(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* g = s.vis + VIS * ci;
    float k = pc.dt * s.nu * s.inv_dx * s.inv_dx;
    float rz = 0.0, rmax = 0.0;
    for (int a = 0; a < 3; a++)
    {
        float diag = 0.0;
        if (!face_solid(s, ci, a))
        {
            diag = vstress(s, cell_nbr(s, ci, 2 * a), 18 + a) + g[18 + a];
            for (int b = 0; b < 3; b++)
                if (b != a) diag += g[18 + 3 + edge_of(a, b)] + vstress(s, cell_nbr(s, ci, 2 * b + 1), 21 + edge_of(a, b));
            diag = diag * k + face_fill(s, ci, a);
        }
        if (diag < 1.0e-6) diag = 0.0;
        float r = diag > 0.0 ? -vis_pull(s, ci, a) : 0.0;
        float z = diag > 0.0 ? r / diag : 0.0;
        g[a] = r; g[3 + a] = z; g[6 + a] = 0.0; g[9 + a] = diag;
        rz += r * z;
        rmax = max(rmax, vis_error(s, r));
    }
    block_reduce(s, bi, int(lt.x), rz, rmax, true);
}

bool vis_done(FlipSim s) { return !(key_float(s.counts[C_RMAX]) > 0.1 * s.tol * s.dx / pc.dt); }

[shader("compute")][numthreads(1, 1, 1)]
void fl_vis_start(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    s.scal[0] = total(s, 0);
    bool done = vis_done(s);
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u;
    s.sums[0] = 0;
    if (done) stop_cg(s);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_q(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* g = s.vis + VIS * ci;
    float dq = 0.0;
    for (int a = 0; a < 3; a++)
    {
        if (!(g[9 + a] > 0.0)) continue;
        g[6 + a] = face_fill(s, ci, a) * g[3 + a] + vis_pull(s, ci, a);
        dq += g[3 + a] * g[6 + a];
    }
    block_reduce(s, bi, int(lt.x), dq, 0.0, false);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_x(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* g = s.vis + VIS * ci;
    float al = s.scal[1], rz = 0.0, rmax = 0.0;
    for (int a = 0; a < 3; a++)
    {
        if (!(g[9 + a] > 0.0)) continue;
        s.u[3 * ci + a] += al * g[3 + a];
        g[a] -= al * g[6 + a];
        float z = g[a] / g[9 + a];
        rz += g[a] * z;
        rmax = max(rmax, vis_error(s, g[a]));
    }
    block_reduce(s, bi, int(lt.x), rz, rmax, true);
}

[shader("compute")][numthreads(1, 1, 1)]
void fl_vis_b(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    float rz = total(s, 0);
    s.scal[2] = s.scal[0] > 1.0e-30 ? rz / s.scal[0] : 0.0;
    s.scal[0] = rz;
    s.counts[C_VITERS] += 1u;
    bool done = vis_done(s);
    s.counts[C_PMAX] = 0u; s.counts[C_RMAX] = 0u;
    s.sums[0] = 0;
    if (done) stop_cg(s);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_d(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* g = s.vis + VIS * ci;
    for (int a = 0; a < 3; a++)
        if (g[9 + a] > 0.0) g[3 + a] = g[a] / g[9 + a] + s.scal[2] * g[3 + a];
}

// faces the stress reached have a velocity now, with or without particles
[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_end(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    for (int a = 0; a < 3; a++)
        if (s.vis[VIS * ci + 9 + a] > 0.0 && (s.fflag[ci] & (1u << (3 + a))) == 0u)
        {
            s.fflag[ci] |= 1u << (3 + a);
            s.uold[3 * ci + a] = s.u[3 * ci + a];
        }
}

// Faces just inside a wall mirror the liquid beside it about the wall's own speed, so what the particles read half a
// cell away reaches that speed at the wall and not half a cell inside it.
[shader("compute")][numthreads(64, 1, 1)]
void fl_vis_wall(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    for (int a = 0; a < 3; a++)
    {
        if ((s.fflag[ci] & (1u << (7 + a))) == 0u) continue;
        float u = 0.0, uo = 0.0, n = 0.0;
        for (int d = 0; d < 6; d++)
        {
            if ((d >> 1) == a) continue;
            int k = cell_nbr(s, ci, d);
            if (k < 0 || face_solid(s, k, a) || (s.fflag[k] & (1u << (3 + a))) == 0u) continue;
            u += s.u[3 * k + a];
            uo += s.uold[3 * k + a];
            n += 1.0;
        }
        if (n > 0.0)
        {
            float wall = s.uold[3 * ci + a];
            s.u[3 * ci + a] = 2.0 * wall - u / n;
            s.uold[3 * ci + a] = 2.0 * wall - uo / n;
        }
    }
}

// --- surface tension ---------------------------------------------------------------------------------------------------
// The curvature of the phase field, smoothed (Brackbill, Kothe and Zemach 1992 for the force's origin and the wall
// rule; here it sets the pressure at the ghost-fluid surface instead of a force spread over cells).

// one pass of the (1, 2, 1) / 4 filter in 3-D. Colliders have no phase: their cells take their neighbours' mean, so the
// field runs on into the wall. off 0: phi to slot 0; 1: slot 0 to 1; 2: slot 1 to 0
[shader("compute")][numthreads(64, 1, 1)]
void fl_ten_blur(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    int3 cc = cell_coord_of(s, ci);
    Stencil st = Stencil(s, cc - 1);
    float sum = 0.0, ws = 0.0;
    for (int k = 0; k < 27; k++)
    {
        int3 o = int3(k % 3, (k / 3) % 3, k / 9) - 1;
        int n = st.cell(s, cc + o);
        if (pc.off == 0 && centre_solid(s, n)) continue;
        float w = float((2 - abs(o.x)) * (2 - abs(o.y)) * (2 - abs(o.z)));
        float v = n < 0 ? 0.0 : (pc.off == 0 ? clamp(s.phi[n], 0.0, 1.0) : s.ten[TEN * n + (pc.off == 1 ? 0 : 1)]);
        sum += w * v;
        ws += w;
    }
    s.ten[TEN * ci + (pc.off == 1 ? 1 : 0)] = ws > 0.0 ? sum / ws : 0.0;
}

float ten_at(FlipSim s, int ci, int k) { return ci < 0 ? 0.0 : s.ten[TEN * ci + k]; }

[shader("compute")][numthreads(64, 1, 1)]
void fl_ten_n(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float3 n;
    for (int a = 0; a < 3; a++) n[a] = ten_at(s, cell_nbr(s, ci, 2 * a), 0) - ten_at(s, cell_nbr(s, ci, 2 * a + 1), 0);
    float l = length(n);
    n = l > 1.0e-4 ? n / l : float3(0.0);
    if (l > 1.0e-4)
    {
        // at a wall the surface stands at the contact angle: the liquid's outward normal is cos(angle) along the
        // solid's outward one (a flat film has 0 degrees), and the rest along the wall
        SolidHit h = solid_at(s, origin(s) + (float3(cell_coord_of(s, ci)) + 0.5) * s.dx, 0.0, true);
        if (h.hit && h.depth < 1.5 * s.dx)
        {
            float3 t = n - dot(n, h.n) * h.n;
            float tl = length(t);
            if (tl > 1.0e-3) n = s.cos_wall * h.n + s.sin_wall * t / tl;
        }
    }
    st3(s.ten + TEN * ci + 2, 0, n);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_ten_k(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float k = 0.0;
    for (int a = 0; a < 3; a++) k += ten_at(s, cell_nbr(s, ci, 2 * a + 1), 2 + a) - ten_at(s, cell_nbr(s, ci, 2 * a), 2 + a);
    k *= 0.5 * s.inv_dx;
    s.ten[TEN * ci + 5] = clamp(k, -2.0 * s.inv_dx, 2.0 * s.inv_dx);
}

// The outer half cell of the liquid lies on faces no pressure acts on (air on both sides). They take the change of the
// faces beside them that it did act on; left at their old speed, a small drop would carry a skin that does not feel
// the surface tension and swing too slowly.
[shader("compute")][numthreads(64, 1, 1)]
void fl_ten_skin(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    for (int a = 0; a < 3; a++)
    {
        if (is_liquid(s, ci) || is_liquid(s, cell_nbr(s, ci, 2 * a)) || face_solid(s, ci, a)) continue;
        if ((s.fflag[ci] & (1u << (3 + a))) == 0u) continue;
        float sum = 0.0, n = 0.0;
        for (int d = 0; d < 6; d++)
        {
            int k = cell_nbr(s, ci, d);
            if (k < 0 || face_solid(s, k, a) || !(is_liquid(s, k) || is_liquid(s, cell_nbr(s, k, 2 * a)))) continue;
            sum += s.u[3 * k + a] - s.uold[3 * k + a];
            n += 1.0;
        }
        if (n > 0.0) s.u[3 * ci + a] = s.uold[3 * ci + a] + sum / n;
    }
}

// pressure (p = P dt / rho) at x: trilinear over the cell centres; air is 0, cells inside a collider are left out
float pressure_at(FlipSim s, float3 x)
{
    float3 gc = (x - origin(s)) * s.inv_dx - 0.5;
    int3 b = int3(floor(gc));
    float3 f = gc - float3(b);
    float out = 0.0, ws = 0.0;
    for (int k = 0; k < 8; k++)
    {
        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
        int ci = cell_index(s, b + o);
        if (ci >= 0 && (s.fflag[ci] & (1u << 6)) != 0u) continue;
        float w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y) * (o.z != 0 ? f.z : 1.0 - f.z);
        out += w * pressure(s, ci);
        ws += w;
    }
    return ws > 1.0e-6 ? out / ws : 0.0;
}

// The water's push on each plain box that feels it: -p n dA over its surface, sampled on a grid of points half a
// cell apart on each face (at most 32 x 32), the pressure there extrapolated from one and two cells out along the
// normal (exact for the hydrostatic gradient; the voxel faces would count a footprint up to a cell too wide).
// One thread per (box, face, point).
[shader("compute")][numthreads(64, 1, 1)]
void fl_box_force(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    int k = i / (6 * 1024);
    if (k >= s.n_box) return;
    int o = k * BOX;
    if (s.boxes[o + 19] < 0.5 || s.boxes[o + 18] > 0.5) return;
    int f = (i / 1024) % 6, j = i % 1024;
    int ax = f / 2;
    float sg = (f & 1) != 0 ? 1.0 : -1.0;
    int u = (ax + 1) % 3, w = (ax + 2) % 3;
    float3 h = float3(s.boxes[o + 7], s.boxes[o + 8], s.boxes[o + 9]);
    int nu = clamp(int(ceil(4.0 * h[u] * s.inv_dx)), 1, 32), nw = clamp(int(ceil(4.0 * h[w] * s.inv_dx)), 1, 32);
    int iu = j % 32, iw = j / 32;
    if (iu >= nu || iw >= nw) return;
    float3 lp = float3(0.0);
    lp[ax] = sg * h[ax];
    lp[u] = h[u] * (2.0 * (float(iu) + 0.5) / float(nu) - 1.0);
    lp[w] = h[w] * (2.0 * (float(iw) + 0.5) / float(nw) - 1.0);
    float3 ln = float3(0.0);
    ln[ax] = sg;
    float3 c = float3(s.boxes[o], s.boxes[o + 1], s.boxes[o + 2]);
    float4 qr = float4(s.boxes[o + 3], s.boxes[o + 4], s.boxes[o + 5], s.boxes[o + 6]);
    float3 x = c + quat_rot(qr, lp), n = quat_rot(qr, ln);
    float p1 = pressure_at(s, x + n * s.dx), p2 = pressure_at(s, x + 2.0 * n * s.dx);
    float p = p1 > 0.0 ? max(2.0 * p1 - p2, 0.0) : 0.0;  // dry where the water one cell out has none
    if (p <= 0.0) return;
    float dA = (4.0 * h[u] * h[w]) / float(nu * nw);
    float3 imp = -p * s.density * dA * n;
    float3 ang = cross(x - c, imp);
    Atomic<int64_t>* q = (Atomic<int64_t>*)(s.box_imp + 6 * k);
    atomic_add_fixed(q, imp.x, s.iscale);
    atomic_add_fixed(q + 1, imp.y, s.iscale);
    atomic_add_fixed(q + 2, imp.z, s.iscale);
    atomic_add_fixed(q + 3, ang.x, s.iscale);
    atomic_add_fixed(q + 4, ang.y, s.iscale);
    atomic_add_fixed(q + 5, ang.z, s.iscale);
}

// --- sand, snow, mud and jelly in the water --------------------------------------------------------------------------
// Mixture theory (Gao et al. 2018, "Animating fluid sediment mixture in particle-laden flows"; Tampubolon et al. 2017):
// two velocities on the same faces, one pressure. A porous solid (grains) shares its cells with water; jelly and mud
// have no pores, so their volume counts as filled.

static const uint SED_GONE = 0x80000000u;

float smat(FlipSim s, uint m, int k) { return s.sed->smats[SMAT * int(m) + k]; }

float3 sub_point(FlipSim s, float3 x, int k)
{
    int n = s.sed->sub;
    return x + (float3(k % n, (k / n) % n, k / (n * n)) - 0.5 * float(n - 1)) * (s.sed->spacing / float(n));
}

// material without pores holds pressure itself: its cells must exist. Grains only matter where water already is.
[shader("compute")][numthreads(64, 1, 1)]
void fls_mark(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n_sed) return;
    uint m = s.sed->mat[i];
    if ((m & SED_GONE) != 0u || smat(s, m, 2) > 0.5) return;
    float3 x = ld3(s.sed->x, i);
    int3 c = floor_cell(s, x);
    int3 b0 = (c - 2) >> 2, b1 = (c + 3) >> 2;
    for (int z = b0.z; z <= b1.z; z++)
        for (int y = b0.y; y <= b1.y; y++)
            for (int w = b0.x; w <= b1.x; w++)
                claim(s, int3(w, y, z));
}

[shader("compute")][numthreads(64, 1, 1)]
void fls_p2g(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n_sed) return;
    uint m = s.sed->mat[i];
    if ((m & SED_GONE) != 0u) return;
    int nsub = s.sed->sub * s.sed->sub * s.sed->sub;
    float inv3 = s.inv_dx * s.inv_dx * s.inv_dx;
    float vol = s.sed->mats[16 * int(m) + 4] * smat(s, m, 0) * inv3 / float(nsub);
    float mass = s.sed->mats[16 * int(m) + 3] * inv3 / s.density / float(nsub);  // in cells of water
    float invd = smat(s, m, 1);
    int cellk = smat(s, m, 2) > 0.5 ? 12 : 13;
    float3 v = ld3(s.sed->v, i) + ld3(s.sed->dv, i);
    float3 xp = ld3(s.sed->x, i);
    float sc = s.sed_scale();
    for (int k = 0; k < nsub; k++)
    {
        float3 g = (sub_point(s, xp, k) - origin(s)) * s.inv_dx;
        Stencil st = Stencil(s, int3(floor(g)) - 2);
        for (int a = 0; a < 4; a++)  // faces x, y, z, then the cells
        {
            float3 ga = g - 0.5;
            if (a < 3) ga[a] += 0.5;
            int3 base = int3(floor(ga - 0.5));
            float3 fx = ga - float3(base);
            float3 w0, w1, w2;
            weights(fx, w0, w1, w2);
            for (int c = 0; c < 27; c++)
            {
                int3 o = int3(c % 3, (c / 3) % 3, c / 9);
                int ci = st.cell(s, base + o);
                if (ci < 0) continue;
                float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
                Atomic<int64_t>* p = (Atomic<int64_t>*)(s.sed->acc + SACC * ci);
                if (a == 3) { atomic_add_fixed(p + cellk, w * vol, sc); continue; }
                atomic_add_fixed(p + 4 * a, w * vol, sc);
                atomic_add_fixed(p + 4 * a + 1, w * mass, sc);
                atomic_add_fixed(p + 4 * a + 2, w * mass * v[a], sc);
                atomic_add_fixed(p + 4 * a + 3, w * vol * invd * s.dx, sc);
            }
        }
    }
}

// Drag between water and a solid of volume share ph, both per volume [kg/(m^3 s)]: Ergun where packed, Wen and Yu with
// Schiller and Naumann's drag coefficient where dilute (Gidaspow 1994, model A: the pressure acts on both phases)
float drag_rate(float ph, float slip, float invd, float rho, float mu)
{
    float e = max(1.0 - ph, 0.2);
    if (ph > 0.2) return 150.0 * ph * ph * mu * invd * invd / e + 1.75 * ph * rho * slip * invd;
    float re = max(e * rho * slip / (mu * invd), 1.0e-6);
    // Cd |u| written without dividing by a small speed
    float cdu = re < 1000.0 ? 24.0 * mu * invd / (e * rho) * (1.0 + 0.15 * pow(re, 0.687)) : 0.44 * slip;
    return 0.75 * cdu * e * ph * rho * invd * pow(e, -2.65);
}

[shader("compute")][numthreads(64, 1, 1)]
void fls_faces(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float dt = pc.dt;
    int64_t* sa = s.sed->acc + SACC * ci;
    float* f = s.sed->f + SFL * ci;
    double sc = double(s.sed_scale());
    // the slip speed the drag law sees: over the cell's three lower faces
    float uw[3], us[3], ph[3], ms[3], mw[3];
    float slip2 = 0.0;
    for (int a = 0; a < 3; a++)
    {
        ph[a] = float(double(sa[4 * a]) / sc);
        ms[a] = float(double(sa[4 * a + 1]) / sc);
        mw[a] = float(double(s.acc[ACC * ci + 2 * a]) / double(s.mscale)) / s.rho_dx3;
        us[a] = sa[4 * a + 1] > 0 ? float(double(sa[4 * a + 2]) / double(sa[4 * a + 1])) : 0.0;
        uw[a] = s.u[3 * ci + a];
        if (ms[a] > 1.0e-6 && mw[a] > 1.0e-6) slip2 += (us[a] - uw[a]) * (us[a] - uw[a]);
    }
    float slip = sqrt(slip2);
    uint ff = s.fflag[ci];
    for (int a = 0; a < 3; a++)
    {
        f[3 + a] = us[a];
        float share = min(ph[a], 1.0);
        bool solid = (ff & (1u << a)) != 0u;
        // a unit of pressure gradient accelerates the water by 1 and the solid by its volume over its mass; the drag
        // is solved together with it (else the pressure would part again what the drag had joined, and a bed at rest
        // would not feel its own buoyancy)
        float gw = 1.0, gs = ms[a] > 1.0e-6 ? ph[a] / ms[a] : 1.0;
        if (!solid && ms[a] > 1.0e-6 && mw[a] > 1.0e-6)
        {
            float invd = float(double(sa[4 * a + 3]) / double(sa[4 * a])) * s.inv_dx;
            float b = drag_rate(share, slip, invd, s.density, max(s.sed->visc, s.nu * s.density)) / s.density;  // per cell mass of water
            float damp = 1.0 / (1.0 + dt * b * (1.0 / mw[a] + 1.0 / ms[a]));
            float rel = (us[a] - uw[a]) * damp;
            float tot = mw[a] + ms[a];
            float uc = (mw[a] * uw[a] + ms[a] * us[a]) / tot;
            uw[a] = uc - ms[a] / tot * rel;
            us[a] = uc + mw[a] / tot * rel;
            s.u[3 * ci + a] = uw[a];
            float gc = (mw[a] * gw + ms[a] * gs) / tot, gr = (gs - gw) * damp;
            gw = gc - ms[a] / tot * gr;
            gs = gc + mw[a] / tot * gr;
        }
        else if (!solid && ms[a] > 1.0e-6) { uw[a] = us[a]; gw = gs; s.u[3 * ci + a] = uw[a]; }  // no water: as the solid
        if (solid) { us[a] = uw[a]; f[3 + a] = us[a]; }  // (a wall's velocity; the solid's particles do not read it)
        f[a] = us[a];
        f[6 + a] = (1.0 - share) * uw[a] + share * us[a];
        f[9 + a] = (1.0 - share) * gw + share * gs;
        f[13 + a] = gw;
        f[16 + a] = gs;
    }
    float porous = float(double(sa[12]) / sc), full = float(double(sa[13]) / sc);
    float pore = max(1.0 - porous, 0.2);
    f[12] = pore;
    s.phi[ci] = (s.phi[ci] + full) / pore;  // how full the pores are: the phase field between grains
}

// A cell of wet sand holds three water particles, not eight, so now and then one deep in the bed runs out of them. Read
// as air it would be open to the sky for a substep: the pressure round it halves and kicks the grains. So a cell among
// grains is water too if it is full enough with what its particles spread into the walls beside it (off 0: at a wall
// that is where most of them run low), or if water or walls close it in on every side but at most one, and that one
// is an empty cell among grains too (off 1 marks it with -1, off 2 fills it: two such cells side by side both go,
// whatever order they are read in).
[shader("compute")][numthreads(64, 1, 1)]
void fls_fill(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    if (pc.off == 2) { if (s.phi[ci] < 0.0) s.phi[ci] = 0.5; return; }
    if (s.phi[ci] >= 0.5 || s.sed->f[SFL * ci + 12] > 0.95 || centre_solid(s, ci)) return;
    float v = s.phi[ci];
    int open = 0;
    for (int d = 0; d < 6; d++)
    {
        int nb = cell_nbr(s, ci, d);
        if (pc.off == 0) { if (centre_solid(s, nb)) v += phi_of(s, nb); }
        else if (phi_of(s, nb) < 0.5 && !face_solid(s, (d & 1) != 0 ? nb : ci, d >> 1))
        {
            if (nb < 0 || s.sed->f[SFL * nb + 12] > 0.95 || ++open > 1) return;
        }
    }
    if (pc.off != 0) s.phi[ci] = -1.0;
    else if (v >= 0.5) s.phi[ci] = min(v, 1.0);
}

// what the water did to each particle in this substep, with the weights it was scattered with
[shader("compute")][numthreads(64, 1, 1)]
void fls_g2p(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n_sed || (s.sed->mat[i] & SED_GONE) != 0u) return;
    int nsub = s.sed->sub * s.sed->sub * s.sed->sub;
    float3 xp = ld3(s.sed->x, i);
    float3 sum = float3(0.0), wall = float3(0.0);
    for (int k = 0; k < nsub; k++)
    {
        float3 g = (sub_point(s, xp, k) - origin(s)) * s.inv_dx;
        Stencil st = Stencil(s, int3(floor(g)) - 2);
        for (int a = 0; a < 3; a++)
        {
            float3 ga = g - 0.5;
            ga[a] += 0.5;
            int3 base = int3(floor(ga - 0.5));
            float3 fx = ga - float3(base);
            float3 w0, w1, w2;
            weights(fx, w0, w1, w2);
            for (int c = 0; c < 27; c++)
            {
                int3 o = int3(c % 3, (c / 3) % 3, c / 9);
                int ci = st.cell(s, base + o);
                if (ci < 0) continue;
                float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
                if ((s.fflag[ci] & (1u << a)) != 0u) { wall[a] += w; continue; }
                sum[a] += w * (s.sed->f[SFL * ci + a] - s.sed->f[SFL * ci + 3 + a]);
            }
        }
    }
    sum /= float(nsub);
    wall /= float(nsub);
    // faces on a wall carry no pressure gradient: beside one, the others stand for them
    for (int a = 0; a < 3; a++) sum[a] /= max(1.0 - wall[a], 0.25);
    st3(s.sed->dv, i, ld3(s.sed->dv, i) + sum);
}

// --- grid to particles ---------------------------------------------------------------------------------------------

struct Sample
{
    float3 v;      // new grid velocity
    float3 dv;     // new - old
    float3x3 B;    // rows: sum w u (x_i - x_p) of each component
    float3 wsum;
};

Sample sample_faces(FlipSim s, float3 x, bool affine)
{
    Sample r;
    r.v = float3(0.0); r.dv = float3(0.0); r.B = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0); r.wsum = float3(0.0);
    float3 g = (x - origin(s)) * s.inv_dx;
    Stencil st = Stencil(s, int3(floor(g)) - 2);
    for (int a = 0; a < 3; a++)
    {
        float3 ga = g - 0.5;
        ga[a] += 0.5;
        int3 base = int3(floor(ga - 0.5));
        float3 fx = ga - float3(base);
        float3 w0, w1, w2;
        weights(fx, w0, w1, w2);
        // affine moments over the faces used: sum w d, w u d, w d^2 (d = face - particle, in cells)
        float3 sd = float3(0.0), sud = float3(0.0), sdd = float3(0.0);
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ci = st.cell(s, base + o);
            // faces with a velocity, but none deep in a collider (between two cells inside it): those would drag
            // the water along a wall (no-slip, which only a viscous liquid shows at this scale); the wall's own faces (fluid on one side) keep it out
            uint ff = ci >= 0 ? s.fflag[ci] : 0u;
            if ((ff & ((1u << a) | (1u << (3 + a)))) == 0u || ((ff & (1u << (7 + a))) != 0u && !(s.nu > 0.0))) continue;
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            float un = s.u[3 * ci + a];
            float3 d = float3(o) - fx;
            r.v[a] += w * un;
            r.dv[a] += w * (un - s.uold[3 * ci + a]);
            r.wsum[a] += w;
            if (affine) { sd += w * d; sud += w * un * d; sdd += w * d * d; }
        }
        if (affine && r.wsum[a] > 1.0e-6)
        {
            // APIC row over the faces used, about their weighted centre: a cut stencil (free surface, a wall) must
            // not turn a uniform flow into a spurious shear (sum w d != 0 there), which feeds energy in
            float W = r.wsum[a];
            float3 dm = sd / W;
            float3 cov = sud - r.v[a] * dm;                 // sum w u (d - dm)
            float3 var = sdd - W * dm * dm;                 // sum w (d - dm)^2
            float full = 0.25 * W;                          // a full stencil's sum w d^2 per axis (quadratic B-spline)
            float3 row;
            for (int k = 0; k < 3; k++) row[k] = cov[k] / max(var[k], full);
            r.B[a] = row * s.inv_dx;                        // du_a / dx_k
        }
    }
    for (int a = 0; a < 3; a++)
        if (r.wsum[a] > 1.0e-6 && r.wsum[a] < 0.999) { r.v[a] /= r.wsum[a]; r.dv[a] /= r.wsum[a]; }
    return r;
}

// phase at x (trilinear over cell centres; unclaimed cells are air)
// The water's own velocity at x: like sample_faces, over faces that carry water and are not a collider's. full: how much of
// a cell of water is there (with sheet_by_mass).
float3 water_velocity_at(FlipSim s, float3 x, out float full)
{
    float3 v = float3(0.0), ws = float3(0.0);
    float3 g = (x - origin(s)) * s.inv_dx;
    Stencil st = Stencil(s, int3(floor(g)) - 2);
    for (int a = 0; a < 3; a++)
    {
        float3 ga = g - 0.5;
        ga[a] += 0.5;
        int3 base = int3(floor(ga - 0.5));
        float3 fx = ga - float3(base);
        float3 w0, w1, w2;
        weights(fx, w0, w1, w2);
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ci = st.cell(s, base + o);
            uint ff = ci >= 0 ? s.fflag[ci] : 0u;
            if ((ff & (1u << (3 + a))) == 0u || (ff & (1u << a)) != 0u) continue;
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            if (s.sheet_by_mass != 0) w *= face_mass(s, ci, a);
            v[a] += w * s.u[3 * ci + a];
            ws[a] += w;
        }
    }
    for (int a = 0; a < 3; a++) v[a] = ws[a] > 1.0e-6 ? v[a] / ws[a] : 0.0;
    full = min(1.0, (ws.x + ws.y + ws.z) / 3.0);
    return v;
}

// What the cloth reads back each substep: at each of its points that sits in water, the water's velocity there
// (after the pressure solve), summed over the call's substeps with a count; the host takes the ratio.
[shader("compute")][numthreads(64, 1, 1)]
void fl_sheet_water(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n_sheet) return;
    float3 x = ld3(s.sheet_x, i);
    int ci = cell_index(s, int3(floor((x - origin(s)) * s.inv_dx)));
    if (!is_liquid(s, ci)) return;
    float full;
    float3 u = water_velocity_at(s, x, full);
    if (s.sheet_by_mass == 0) full = 1.0;
    float* o = s.sheet_out + 4 * i;
    o[0] += u.x * full;
    o[1] += u.y * full;
    o[2] += u.z * full;
    o[3] += full;
}

float phase_at(FlipSim s, float3 x)
{
    float3 gc = (x - origin(s)) * s.inv_dx - 0.5;
    int3 b = int3(floor(gc));
    float3 f = gc - float3(b);
    float out = 0.0, ws = 0.0;
    for (int k = 0; k < 8; k++)
    {
        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
        int ci = cell_index(s, b + o);
        if (ci >= 0 && (s.fflag[ci] & (1u << 6)) != 0u) continue;  // inside a collider: the liquid's side counts
        float w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y) * (o.z != 0 ? f.z : 1.0 - f.z);
        out += w * phi_of(s, ci);
        ws += w;
    }
    return ws > 1.0e-6 ? out / ws : 1.0;
}

void push_from(inout float3 x, inout float3 v, float depth, float3 n, float3 vel)
{
    x += depth * n;
    float vn = dot(v - vel, n);
    if (vn < 0.0) v -= vn * n;
}

// out of every collider a particle is in (all of them: on the floor next to a wall it is in both)
void push_out(FlipSim s, inout float3 x, inout float3 v)
{
    float pad = 0.1 * s.dx;
    if (s.has_ground != 0 && x.z < s.ground_z + pad) push_from(x, v, s.ground_z + pad - x.z, float3(0, 0, 1), float3(0.0));
    for (int pass = 0; pass < 3 && s.n_box > 0; pass++)  // again: out of the floor can be into a wall's corner; the last time out of
                                                         // what stands still only: a heavy box on the floor pushes nothing through it
    {
        float3 q0 = x;
        BvhQuery q = bvh_query_aabb(*s.box_bvh, q0, q0);
        int k;
        while (q.next(k))
        {
            int o = k * BOX;
            if (pass == 2 && s.boxes[o + 19] > 0.5) continue;
            float3 c = float3(s.boxes[o], s.boxes[o + 1], s.boxes[o + 2]);
            float4 qr = float4(s.boxes[o + 3], s.boxes[o + 4], s.boxes[o + 5], s.boxes[o + 6]);
            float4 sd = box_sdf(s, k, quat_inv_rot(qr, x - c));
            if (sd.x < pad)
            {
                float3 vel = float3(s.boxes[o + 10], s.boxes[o + 11], s.boxes[o + 12])
                             + cross(float3(s.boxes[o + 13], s.boxes[o + 14], s.boxes[o + 15]), x - c);
                push_from(x, v, pad - sd.x, quat_rot(qr, sd.yzw), vel);
            }
        }
    }
    for (int it = 0; it < 2; it++)  // field parts and meshes: the nearest surface
    {
        SolidHit h = solid_at(s, x, pad, true);
        if (!h.hit || h.box >= 0 || (s.has_ground != 0 && x.z < s.ground_z + pad + 1.0e-6)) break;
        push_from(x, v, h.depth, h.n, h.vel);
    }
}

// in open water, or water with taps: is x in the cell over a floor? A shallow stream there is thinner than the phase field can show, but it
// is water, not drops: as drops it would lie in a heap no pressure spreads
bool on_floor(FlipSim s, float3 x)
{
    if (s.n_flow == 0 && (s.has_ocean == 0 || (*s.ocean).tiled == 0)) return false;
    SolidHit h = solid_at(s, x, s.dx, false);
    return h.hit && h.n.z > 0.5;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_g2p(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    uint fl = s.flag[i];
    if (fl == DEAD) return;
    if (s.has_heat != 0 && s.heat->p[2 * i + 1] >= 0.0)  // set
    {
        st3(s.v, i, float3(0.0));
        for (int k = 0; k < 9; k++) s.C[9 * i + k] = 0.0;
        s.flag[i] = LIQUID;
        return;
    }
    float dt = pc.dt;
    float3 x = ld3(s.x, i), v = ld3(s.v, i);
    bool was = fl == SPRAY, drop;  // (drop: too little water round it to be water)
    if (was)
    {
        // a droplet in air: gravity and quadratic drag (radius a quarter cell), back in where it lands in liquid
        float sp = length(v);
        v += dt * (gravity(s) - s.drag * sp * v);
        x += dt * v;
        push_out(s, x, v);
        drop = phase_at(s, x) < 0.5;
        for (int k = 0; k < 9; k++) s.C[9 * i + k] = 0.0;
    }
    else
    {
        // the phase where the particle was: the field is of this substep's start, so read at the moved place it
        // would call the leading face of any fast blob air (a thrown bucket of water would turn to spray)
        float ph0 = phase_at(s, x);
        Sample a = sample_faces(s, x, true);
        float3 vf = v + a.dv;
        float share = s.nu > 0.0 ? s.flip / (1.0 + 12.0 * s.nu * dt * s.inv_dx * s.inv_dx) : s.flip;  // thick: no jitter
        float3 vn = share * vf + (1.0 - share) * a.v;
        float3x3 C = a.B;  // already the velocity gradient
        // RK2 through the new grid velocity
        Sample m = sample_faces(s, x + 0.5 * dt * a.v, false);
        x += dt * m.v;
        v = vn;
        if (s.has_ocean != 0)
        {
            OceanSim o = *s.ocean;
            float in_ = o.tiled != 0 ? tiles_inside(o, x.xy) : min(min(x.x - o.lx, o.hx - x.x), min(x.y - o.ly, o.hy - x.y));
            float w = 1.0 - in_ / o.ease_width;
            if (o.tiled != 0)
            {
                int k = tile_of(o, x.xy);
                if (k >= 0) w = max(w, o.tiles[TILE * k + 2]);
            }
            if (w > 0.0)
            {
                OceanAt q = ocean_at(o, x.xy);
                v += (1.0 - exp(-dt * o.ease_rate * min(w, 1.0) * min(w, 1.0))) * (ocean_vel(o, q, x, ocean_top(o, q)) - v);
            }
        }
        push_out(s, x, v);
        for (int r = 0; r < 3; r++)
        {
            s.C[9 * i + 3 * r] = C[r][0]; s.C[9 * i + 3 * r + 1] = C[r][1]; s.C[9 * i + 3 * r + 2] = C[r][2];
        }
        drop = ph0 < s.spray_phi;
    }
    if (drop && on_floor(s, x))
    {
        // thin water on a floor has no pressure to hold it: by a wall or the floor's edge its affine part would feed its
        // own speed (the still faces make a slope, and the slope a faster particle, up to 1.7 times a substep for a lone
        // one). Without it the grid never gives back more than it got
        drop = false;
        for (int k = 0; k < 9; k++) s.C[9 * i + k] = 0.0;
    }
    if (drop && s.has_ocean != 0 && s.ocean->tiled != 0 && tiles_inside(*s.ocean, x.xy) < s.dx)
    {
        // at the patch's side the cells beyond hold no water, so still water there reads half empty: it is spray only
        // over the open water's surface (else a row of droplets draws the patch's outline)
        OceanSim o = *s.ocean;
        drop = x.z > ocean_top(o, ocean_at(o, x.xy)) + 0.5 * s.dx;
    }
    fl = drop ? SPRAY : LIQUID;
    if (was) ((Atomic<uint>*)(s.counts + C_SPRAY)).add(drop ? 1u : 0u);
    if (x.z < s.kill_z || any(isnan(x)))
    {
        fl = DEAD;
        v = float3(0.0);
        if (s.has_heat != 0) s.heat->p[2 * i] = s.heat->start;  // (it may come in again)
        ((Atomic<uint>*)(s.counts + C_DEAD)).add(1u);
    }
    st3(s.x, i, x);
    st3(s.v, i, v);
    s.flag[i] = fl;
    atomic_max_f((Atomic<uint>*)(s.counts + C_SPEED), length(v));
}

// --- heat (flip/heat.py) -------------------------------------------------------------------------------------------------

float conductivity_of(HeatSim h, float e) { return lerp(h.k_s, h.k_l, clamp(e / h.latent, 0.0, 1.0)); }
float temp_of(HeatSim h, float e) { return h.melt + (e < 0.0 ? e / h.c_s : max(e - h.latent, 0.0) / h.c_l); }

[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_p2g(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n || s.flag[i] != LIQUID) return;
    HeatSim h = *s.heat;
    float mass = s.rho_dx3 * 0.125, e = h.p[2 * i];
    float T = temp_of(h, e), k = conductivity_of(h, e);
    float q[HACC] = { e / h.latent, T / KELVIN, h.p[2 * i + 1] >= 0.0 ? 1.0 : 0.0, k / h.k_s, k / h.k_s * T / KELVIN };
    float3 g = (ld3(s.x, i) - origin(s)) * s.inv_dx - 0.5;
    int3 base = int3(floor(g - 0.5));
    Stencil st = Stencil(s, base);
    float3 w0, w1, w2;
    weights(g - float3(base), w0, w1, w2);
    for (int c = 0; c < 27; c++)
    {
        int3 o = int3(c % 3, (c / 3) % 3, c / 9);
        int ci = st.cell(s, base + o);
        if (ci < 0) continue;
        float w = mass * wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
        for (int j = 0; j < HACC; j++) atomic_add_fixed((Atomic<int64_t>*)(s.heat->acc + HACC * ci + j), w * q[j], s.mscale);
    }
}

// the cells' means; first (off 0) also how full they are and how thick the liquid in them is
[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_cells(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    HeatSim h = *s.heat;
    double m = double(max(s.acc[ACC * ci + 6], int64_t(1)));
    float* f = h.f + HF * ci;
    int64_t* a = h.acc + HACC * ci;
    f[0] = float(double(a[1]) / m) * KELVIN;
    f[1] = float(double(a[3]) / m) * h.k_s;
    f[2] = float(double(a[4]) / m) * h.k_s * KELVIN;
    if (pc.off != 0) return;
    // how full: what particles beside a wall spread into it is counted back, as for viscosity
    float v = s.phi[ci];
    if ((s.fflag[ci] & (1u << 6)) == 0u)
        for (int d = 0; d < 6; d++)
        {
            int k = cell_nbr(s, ci, d);
            if (k >= 0 && (s.fflag[k] & (1u << 6)) != 0u) v += s.phi[k];
        }
    f[4] = clamp(v / 0.85, 0.0, 1.0);  // (particles are never quite even: a full cell must not look like a surface)
    // solid grains in the liquid: Krieger and Dougherty's 2.5 for round ones, packed tight at the share that sets, times the
    // steep rise of slowly stirred metal, whose grains stick together (exp(16) for the solid share gives honey at 0.4)
    float solid = 1.0 - clamp(float(double(a[0]) / m), 0.0, 1.0);
    f[5] = exp(16.0 * min(solid, 0.5)) * pow(max(1.0 - solid / (1.0 - h.set_at / h.latent), 1.0e-3), -1.25);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_area(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    int ci = bi * 64 + int(lt.x);
    float* f = s.heat->f + HF * ci;
    f[3] = 0.0;
    float ph = s.phi[ci];
    if (ph <= 1.0e-4 || (s.fflag[ci] & (1u << 6)) != 0u) return;
    float3 grad = float3(0.0);
    for (int d = 0; d < 6; d++)
    {
        int n = cell_nbr(s, ci, d);
        float fn = n < 0 ? 0.0 : ((s.fflag[n] & (1u << 6)) != 0u ? f[4] : s.heat->f[HF * n + 4]);
        grad[d >> 1] += (d & 1) != 0 ? fn : -fn;
    }
    // 2 f |grad f| adds up to the surface's area across it, and lies where the liquid does; per volume of liquid
    f[3] = f[4] * length(grad) * s.inv_dx / ph;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_zero(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    FlipSim s = *pc.s;
    int bi = int(group_flat(gid));
    if (bi >= int(s.counts[C_PREV])) return;
    for (int k = 0; k < HACC; k++) s.heat->acc[HACC * (bi * 64 + int(lt.x)) + k] = 0;
}

// the heat the walls a particle touches take [W/m^2 / (W/m^2 K)]: its temperature over theirs, wall by wall
float touching(FlipSim s, HeatSim h, float3 x, float T)
{
    float near = 0.5 * s.dx, sum = 0.0;
    if (s.has_ground != 0 && x.z < s.ground_z + near) sum += T - h.air;
    if (s.n_box > 0)
    {
        BvhQuery q = bvh_query_aabb(*s.box_bvh, x, x);
        int k;
        while (q.next(k))
        {
            int o = k * BOX;
            float4 qr = float4(s.boxes[o + 3], s.boxes[o + 4], s.boxes[o + 5], s.boxes[o + 6]);
            if (box_sdf(s, k, quat_inv_rot(qr, x - float3(s.boxes[o], s.boxes[o + 1], s.boxes[o + 2]))).x < near) sum += T - h.air;
        }
    }
    for (int j = 0; j < s.n_parts; j++)
    {
        int o = j * PART;
        if (!(s.parts[o + 22] > 0.0)) continue;  // no temperature: it takes none
        float4 qr = float4(s.parts[o + 3], s.parts[o + 4], s.parts[o + 5], s.parts[o + 6]);
        float3 lp = quat_inv_rot(qr, x - float3(s.parts[o], s.parts[o + 1], s.parts[o + 2]));
        if (any(lp < float3(s.parts[o + 16], s.parts[o + 17], s.parts[o + 18]))
            || any(lp > float3(s.parts[o + 19], s.parts[o + 20], s.parts[o + 21]))) continue;
        float4 dg = brick_query(*s.bricks, int(s.parts[o + 13]), lp);
        if (dg.x < s.parts[o + 14] + near && dot(dg.yzw, dg.yzw) > 1.0e-12) sum += T - s.parts[o + 22];
    }
    return sum;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_g2p(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n || s.flag[i] == DEAD) return;
    HeatSim h = *s.heat;
    float3 x = ld3(s.x, i);
    float e = h.p[2 * i], T = temp_of(h, e), dt = pc.dt;
    float side = 0.5 * s.dx, mass = s.rho_dx3 * 0.125, was = e;
    if (s.flag[i] == LIQUID)
    {
        float3 g = (x - origin(s)) * s.inv_dx - 0.5;
        int3 base = int3(floor(g - 0.5));
        Stencil st = Stencil(s, base);
        float3 w0, w1, w2;
        weights(g - float3(base), w0, w1, w2);
        float T_ = 0.0, k_ = 0.0, kT = 0.0, area = 0.0;
        for (int c = 0; c < 27; c++)
        {
            int3 o = int3(c % 3, (c / 3) % 3, c / 9);
            int ci = st.cell(s, base + o);
            if (ci < 0) continue;
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            float* f = h.f + HF * ci;
            T_ += w * f[0]; k_ += w * f[1]; kT += w * f[2]; area += w * f[3];
        }
        // Each pair of particles that share a cell trades heat by their temperatures and the mean of their conductivities
        // (what one gives the other gets). Over the B-splines to the cells and back that spreads heat by dx^2 / 4 times its rate
        e += dt * 4.0 / s.density * s.inv_dx * s.inv_dx * 0.5 * (conductivity_of(h, e) * (T_ - T) + kT - k_ * T);
        e -= dt * area / s.density * (h.conv * (T - h.air) + h.emis * 5.670374e-8 * (T * T * T * T - h.air * h.air * h.air * h.air));
    }
    else  // a drop in the air
        e -= dt * 4.836 * side * side / mass * (h.conv * (T - h.air) + h.emis * 5.670374e-8 * (T * T * T * T - h.air * h.air * h.air * h.air));
    // each particle within half a cell of a wall stands for a side of its own cube of it
    float to = touching(s, h, x, T);
    if (to != 0.0)
    {
        float cool = dt * side * side * h.touch / mass, cap = min(h.c_s, h.c_l);
        e -= to * cap * (1.0 - exp(-cool / cap));
    }
    float at = h.p[2 * i + 1];
    if (at < 0.0 && e < h.set_at && s.flag[i] == LIQUID && length(ld3(s.v, i)) < h.still) at = h.time;
    else if (at >= 0.0 && e > 1.2 * h.set_at) at = -1.0;  // melted again
    h.p[2 * i] = any(isnan(e)) ? was : e;
    h.p[2 * i + 1] = at;
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_save(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x) + pc.off;
    HeatSim h = *pc.s.heat;
    if (i < pc.s.n) { h.saved[2 * i] = h.p[2 * i]; h.saved[2 * i + 1] = h.p[2 * i + 1]; }
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_heat_load(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x) + pc.off;
    HeatSim h = *pc.s.heat;
    if (i < pc.s.n) { h.p[2 * i] = h.saved[2 * i]; h.p[2 * i + 1] = h.saved[2 * i + 1]; }
}

// --- once per call ---------------------------------------------------------------------------------------------

[shader("compute")][numthreads(64, 1, 1)]
void fl_save(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i < 6 * s.n_box) s.box_imp[i] = 0;
    if (i < 4 * s.n_sheet) s.sheet_out[i] = 0.0;
    if (i < 3 * s.n_sed) s.sed->dv[i] = s.sed->dv0[i];
    if (i == 0)
    {
        s.counts[C_OVERFLOW] = 0u; s.counts[C_SPEED] = 0u; s.counts[C_ITERS] = 0u; s.counts[C_UNCONV] = 0u; s.counts[C_VITERS] = 0u;
        s.counts[C_SPRAY] = 0u; s.counts[C_DEAD] = 0u;
    }
    if (i >= s.n) return;
    float* b = s.saved + SAVED * i;
    for (int k = 0; k < 3; k++) { b[k] = s.x[3 * i + k]; b[3 + k] = s.v[3 * i + k]; }
    for (int k = 0; k < 9; k++) b[6 + k] = s.C[9 * i + k];
    b[15] = asfloat(s.flag[i]);
}

[shader("compute")][numthreads(64, 1, 1)]
void fl_load(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    float* b = s.saved + SAVED * i;
    for (int k = 0; k < 3; k++) { s.x[3 * i + k] = b[k]; s.v[3 * i + k] = b[3 + k]; }
    for (int k = 0; k < 9; k++) s.C[9 * i + k] = b[6 + k];
    s.flag[i] = asuint(b[15]);
}

// the hash table back to empty (at build, and after an overflow left entries in it)
[shader("compute")][numthreads(64, 1, 1)]
void fl_clear_table(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i <= s.hmask) { s.keys[i] = EMPTY_KEY; s.vals[i] = NONE; }
    if (i == 0)
    {
        s.counts[C_PREV] = 0u;
        set_args(s, C_RESET, 1u);
        set_args(s, C_ONE, 1u);
    }
}


// --- foam, bubbles and fine spray (flip/foam.py) -----------------------------------------------------------------------
// A layer carried by the water and never pushing back (after Ihmsen et al. 2012, "Unified spray, foam and air bubbles for
// particle-based fluids"). Once per call, on the grid the call's last substep left:
//   fw_emit   how many each water particle makes: air goes in where the flow shears hard next to the surface and where a
//             droplet lands, the more the faster the water moves
//   fw_move   each one moves by what is round it now (spray in air, foam at the surface, bubble inside), ages, or goes
//   fw_pack   the ones left close ranks (prefix sums, so slots do not depend on the order threads ran in)
//   fw_new    the new ones after them, up to the room there is
static const int FOAM = 8;

uint hash3(uint a, uint b, uint c)
{
    uint h = a * 0x9E3779B1u ^ (b * 0x85EBCA77u + 0x165667B1u) ^ (c * 0xC2B2AE3Du + 0x27D4EB2Fu);
    h ^= h >> 15; h *= 0x85EBCA77u; h ^= h >> 13; h *= 0xC2B2AE3Du; h ^= h >> 16;
    return h;
}
float rnd(uint a, uint b, uint c) { return float(hash3(a, b, c) >> 8) * (1.0 / 16777216.0); }
float ramp(float v, float lo, float hi) { return clamp((v - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0); }

[shader("compute")][numthreads(64, 1, 1)]
void fw_emit(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    FoamSim f = *s.foam;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    f.born[i] = 0u;
    if (s.flag[i] != LIQUID) return;
    float3 x = ld3(s.x, i), v = ld3(s.v, i);
    if (s.has_ocean != 0 && outside_tank(*s.ocean, x, 2.0 * s.dx)) return;  // fresh from the sea round the tank
    float quick = ramp(length(v), f.still, f.quick);
    if (!(quick > 0.0)) return;
    bool landed = asuint(s.saved[SAVED * i + 15]) == SPRAY;
    float air = landed ? 1.0 : 0.0;
    if (!landed)
    {
        // how fast the flow changes across a cell: the symmetric part of its gradient (a turning body traps nothing)
        float e2 = 0.0;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
            {
                float d = 0.5 * (s.C[9 * i + 3 * r + c] + s.C[9 * i + 3 * c + r]);
                e2 += d * d;
            }
        air = ramp(sqrt(e2) * s.dx, f.slow, f.fast);
        if (!(air > 0.0)) return;
        bool top = false;  // air within a cell and a half
        for (int d = 0; d < 6 && !top; d++)
        {
            float3 q = x;
            q[d >> 1] += ((d & 1) != 0 ? 1.5 : -1.5) * s.dx;
            top = phase_at(s, q) < 0.5;
        }
        if (!top) return;
    }
    // a landing droplet brings its air at once, the rest is a rate
    float want = quick * air * f.rate * (landed ? 0.1 : pc.dt);
    f.born[i] = min(uint(floor(want + rnd(uint(i), uint(f.call), 0u))), 64u);
}

[shader("compute")][numthreads(64, 1, 1)]
void fw_move(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    FoamSim f = *s.foam;
    int i = int(t.x) + pc.off;
    if (i >= f.cap) return;
    f.keep[i] = 0u;
    if (uint(i) >= f.count[0]) return;
    float* p = f.a + FOAM * i;
    float3 x = float3(p[0], p[1], p[2]), v = float3(p[3], p[4], p[5]);
    float life = p[6], dt = pc.dt;
    float ph = phase_at(s, x);
    int kind = ph < 0.15 ? 1 : (ph > 0.85 ? 3 : 2);
    // past the patches of full water the sea or river carries it on: there is nothing in the grid there
    bool past = s.has_ocean != 0 && s.ocean->tiled != 0 && outside_tank(*s.ocean, x, 0.0);
    float top = 0.0;
    if (past)
    {
        top = ocean_top(*s.ocean, ocean_at(*s.ocean, x.xy));
        kind = x.z > top + 0.5 * s.dx ? 1 : (x.z > top - s.dx ? 2 : 3);
    }
    if (kind == 1)  // a fine droplet: falls through the air, which holds it back
    {
        float sp = length(v);
        v = (v + dt * gravity(s)) / (1.0 + dt * s.still_drag * sp);
        life -= dt;
    }
    else
    {
        float full;
        float3 u = past ? ocean_vel(*s.ocean, ocean_at(*s.ocean, x.xy), x, top) : water_velocity_at(s, x, full);
        if (kind == 2) { v = u; life -= dt; }  // foam rides the surface and fades
        else  // a bubble is light: it takes on the water's speed at once, plus a steady rise against gravity
        {
            float g = length(gravity(s));
            float3 up = g > 0.0 ? -gravity(s) / g : float3(0.0);
            float tau = max(f.rise / max(2.0 * g, 1.0e-6), 1.0e-6);  // its weight and added mass give it 2 g to start with
            float k = g > 0.0 ? dt / tau : 1.0e6;
            v = (v + k * (u + f.rise * up)) / (1.0 + k);
        }
    }
    // with taps no more than a cell at a time (a drop off a jet crosses a basin's floor in a frame)
    int moves = s.n_flow > 0 ? clamp(int(ceil(length(v) * dt * s.inv_dx)), 1, 32) : 1;
    for (int m = 1; m < moves; m++)
    {
        x += dt / float(moves) * v;
        push_out(s, x, v);
    }
    x += dt / float(moves) * v;
    if (past && kind == 2)  // it stays on that surface
    {
        float at = ocean_top(*s.ocean, ocean_at(*s.ocean, x.xy));
        if (at > -1.0e29) x.z = at;
    }
    push_out(s, x, v);
    p[0] = x.x; p[1] = x.y; p[2] = x.z; p[3] = v.x; p[4] = v.y; p[5] = v.z; p[6] = life; p[7] = float(kind);
    if (!(life > 0.0) || x.z < s.kill_z || any(isnan(x))) return;
    f.keep[i] = 1u;
    ((Atomic<uint>*)(f.count + kind)).add(1u);
}

[shader("compute")][numthreads(64, 1, 1)]
void fw_pack(uint3 t: SV_DispatchThreadID)
{
    FoamSim f = *pc.s.foam;
    int i = int(t.x) + pc.off;
    if (i >= f.cap || f.keep[i] == 0u) return;
    int j = int(f.keep_sum[i]);
    for (int k = 0; k < FOAM; k++) f.b[FOAM * j + k] = f.a[FOAM * i + k];
}

[shader("compute")][numthreads(64, 1, 1)]
void fw_new(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    FoamSim f = *s.foam;
    int i = int(t.x) + pc.off;
    if (i >= s.n || f.born[i] == 0u) return;
    uint live = f.keep_sum[f.cap - 1] + f.keep[f.cap - 1];
    float3 x = ld3(s.x, i), v = ld3(s.v, i);
    for (uint k = 0u; k < f.born[i]; k++)
    {
        uint j = live + f.born_sum[i] + k;
        if (j >= uint(f.cap)) return;
        uint c = uint(f.call) * 64u + k;
        float3 r = float3(rnd(uint(i), c, 1u), rnd(uint(i), c, 2u), rnd(uint(i), c, 3u)) - 0.5;
        float3 q = x + r * s.dx, u = v;
        if (s.n_flow == 0) q += rnd(uint(i), c, 4u) * pc.dt * v;
        else  // a jet's drop would be through a basin's floor by then: along the last cell of its way here, and out of what is solid
        {
            q -= rnd(uint(i), c, 4u) * min(pc.dt, s.dx / max(length(v), 1.0e-6)) * v;
            push_out(s, q, u);
        }
        float* p = f.b + FOAM * int(j);
        p[0] = q.x; p[1] = q.y; p[2] = q.z; p[3] = u.x; p[4] = u.y; p[5] = u.z;
        p[6] = f.life * (0.5 + rnd(uint(i), c, 5u));
        p[7] = 0.0;
    }
}

[shader("compute")][numthreads(1, 1, 1)]
void fw_count(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    FoamSim f = *s.foam;
    if (pc.off == 0) { f.count[1] = 0u; f.count[2] = 0u; f.count[3] = 0u; return; }
    uint live = f.keep_sum[f.cap - 1] + f.keep[f.cap - 1];
    uint made = s.n > 0 ? f.born_sum[s.n - 1] + f.born[s.n - 1] : 0u;
    f.count[0] = min(live + made, uint(f.cap));
    f.count[4] = live + made - f.count[0];
    f.count[5] = made;
}

// --- water in and out of an ocean tank (flip/ocean.py), at the start of each substep ----------------------------------
// What has left the tank is spare; the layer round the tank is filled again up to the ocean's surface with spare
// particles that move as the ocean does, and those near the sides flow in by themselves.

[shader("compute")][numthreads(1, 1, 1)]
void fo_tick(uint3 t: SV_DispatchThreadID)
{
    OceanSim o = *pc.s.ocean;
    o.count[0] = o.count[0] + 1u;
}

[shader("compute")][numthreads(64, 1, 1)]
void fo_spare(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    if (s.flag[i] != DEAD && outside_tank(*s.ocean, ld3(s.x, i), 0.0)) s.flag[i] = DEAD;
    s.ocean->spare[i] = s.flag[i] == DEAD ? 1u : 0u;
}

// how many particles each patch's counted tiles hold (the host zeroes them first)
[shader("compute")][numthreads(64, 1, 1)]
void fo_have(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    OceanSim o = *s.ocean;
    int i = int(t.x) + pc.off;
    if (i >= s.n || s.flag[i] == DEAD) return;
    float3 x = ld3(s.x, i);
    if (outside_tank(o, x, 0.0)) return;
    float* k = o.tiles + TILE * tile_of(o, x.xy);
    if (k[3] > 0.5) ((Atomic<uint>*)(o.have + int(k[1]))).add(1u);
}

float3 place_at(FlipSim s, OceanSim o, int j)
{
    int c = j >> 3;
    float3 corner = float3(float(o.cells[3 * c]), float(o.cells[3 * c + 1]), float(o.cells[3 * c + 2]));
    float3 half_ = float3(float(j & 1), float((j >> 1) & 1), float((j >> 2) & 1));
    float3 r = float3(rnd(uint(j), o.count[0], 11u), rnd(uint(j), o.count[0], 12u), rnd(uint(j), o.count[0], 13u));
    return origin(s) + (corner + 0.5 * (half_ + r)) * s.dx;
}

// Whether p is inside a field part. (Deep inside one its stored distance is the same all over, so ``solid_at``, which
// needs a way out, does not count it as a hit.)
bool in_part(FlipSim s, float3 p)
{
    for (int j = 0; j < s.n_parts; j++)
    {
        int o = j * PART;
        float4 qr = float4(s.parts[o + 3], s.parts[o + 4], s.parts[o + 5], s.parts[o + 6]);
        float3 lp = quat_inv_rot(qr, p - float3(s.parts[o], s.parts[o + 1], s.parts[o + 2]));
        float3 lo = float3(s.parts[o + 16], s.parts[o + 17], s.parts[o + 18]);
        float3 hi = float3(s.parts[o + 19], s.parts[o + 20], s.parts[o + 21]);
        if (all(lp >= lo) && all(lp <= hi) && brick_query(*s.bricks, int(s.parts[o + 13]), lp).x < 0.0) return true;
    }
    return false;
}

[shader("compute")][numthreads(64, 1, 1)]
void fo_want(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    OceanSim o = *s.ocean;
    int j = int(t.x) + pc.off;
    if (o.tiled != 0 && j < o.capacity) o.want[j] = 0u;
    if (j >= o.places) return;
    float3 p = place_at(s, o, j);
    o.want[j] = p.z < ocean_top(o, ocean_at(o, p.xy)) ? 1u : 0u;
    if (o.tiled != 0 && o.want[j] != 0u && (in_part(s, p) || solid_at(s, p, 0.0, true).hit)) o.want[j] = 0u;
}

[shader("compute")][numthreads(64, 1, 1)]
void fo_place(uint3 t: SV_DispatchThreadID)
{
    OceanSim o = *pc.s.ocean;
    int j = int(t.x) + pc.off;
    if (j < o.places && o.want[j] != 0u) o.place[o.want_sum[j]] = uint(j);
}

[shader("compute")][numthreads(64, 1, 1)]
void fo_fill(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    OceanSim o = *s.ocean;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    int last = (o.tiled != 0 ? o.capacity : o.places) - 1;
    uint total = o.want_sum[last] + o.want[last];
    if (i == 0)
    {
        uint have = o.spare_sum[s.n - 1] + o.spare[s.n - 1];
        o.count[2] = uint(s.n) - have;
        if (total > have) o.count[1] = o.count[1] + total - have;
    }
    if (o.spare[i] == 0u || o.spare_sum[i] >= total) return;
    float3 p = place_at(s, o, int(o.place[o.spare_sum[i]]));
    OceanAt q = ocean_at(o, p.xy);
    st3(s.x, i, p);
    st3(s.v, i, ocean_vel(o, q, p, ocean_top(o, q)) + ocean_inflow(o, p));
    for (int k = 0; k < 9; k++) s.C[9 * i + k] = 0.0;
    s.flag[i] = LIQUID;
}

// --- taps, hoses and drains (flip/taps.py) ---------------------------------------------------------------------------
// At the start of a substep new water goes into spare particles: what the taps give in it, and what an inflow at rest is
// short of. Once the cells are known, drains take particles out.
static const int TAP = 40;       // floats per flow and substep: middle 3, turn 4, half extents 3, 10 shape, 11 skin [m],
                                 // 12 what it does now (0 nothing, 1 kept full, 2 takes all, 3 takes a number), 13 that number,
                                 // 14..16 the velocity of the water put in, 17..19 its spin, 20 first of its lattice's cells,
                                 // 21..23 the lattice's size, 24 first of its model's grid, 25..27 the grid's size, 28 its step

float* tap_row(FlipSim s, int j)
{
    TapSim o = *s.tap;
    return o.rows + TAP * (int(o.count[0] - 1u) * o.flows + j);
}

float3 tap_local(float* r, float3 x) { return quat_inv_rot(float4(r[3], r[4], r[5], r[6]), x - float3(r[0], r[1], r[2])); }

bool tap_holds(FlipSim s, float* r, float3 x)
{
    float3 l = tap_local(r, x), h = float3(r[7], r[8], r[9]);
    if (any(abs(l) > h)) return false;
    float d;
    int kind = int(r[10]);
    if (kind == 1) d = (length(l / h) - 1.0) * min(h.x, min(h.y, h.z));
    else if (kind == 2) d = max((length(l.xy / h.xy) - 1.0) * min(h.x, h.y), abs(l.z) - h.z);
    else if (kind == 3)
    {
        int3 n = int3(int(r[25]), int(r[26]), int(r[27]));
        float3 g = clamp(l / r[28] + 0.5 * float3(n - 1), float3(0.0), float3(n - 1) - 0.001);
        int3 b = int3(g);
        float3 f = g - float3(b);
        float* v = s.tap->grid + int(r[24]);
        d = 0.0;
        for (int c = 0; c < 8; c++)
        {
            int3 e = int3(c & 1, (c >> 1) & 1, c >> 2);
            float3 w = lerp(1.0 - f, f, float3(e));
            int3 q = b + e;
            d += w.x * w.y * w.z * v[q.x + n.x * (q.y + n.y * q.z)];
        }
    }
    else d = max(abs(l.x) - h.x, max(abs(l.y) - h.y, abs(l.z) - h.z));
    return d <= 0.0 && (r[11] <= 0.0 || d >= -r[11]);
}

[shader("compute")][numthreads(1, 1, 1)]
void ft_tick(uint3 t: SV_DispatchThreadID)
{
    TapSim o = *pc.s.tap;
    o.count[0] = o.count[0] + 1u;
    o.count[1] = 0u;
}

[shader("compute")][numthreads(1, 1, 1)]
void ft_next(uint3 t: SV_DispatchThreadID)
{
    TapSim o = *pc.s.tap;
    o.count[1] = o.count[1] + 1u;
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_empty(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x) + pc.off;
    if (i < pc.s.tap->n_held + 2 * pc.s.tap->flows) pc.s.tap->held[i] = 0u;
}

// which particles are spare, and how full the inflows at rest are
[shader("compute")][numthreads(64, 1, 1)]
void ft_spare(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    bool gone = s.flag[i] == DEAD;
    o.spare[i] = gone ? 1u : 0u;
    if (gone || o.n_places == 0) return;
    float3 x = ld3(s.x, i);
    for (int j = 0; j < o.flows; j++)
    {
        float* r = tap_row(s, j);
        if (r[12] != 1.0) continue;
        int3 n = int3(int(r[21]), int(r[22]), int(r[23]));
        int3 c = int3(floor(tap_local(r, x) * 2.0 * s.inv_dx)) + (n >> 1);
        if (any(c < 0) || any(c >= n)) continue;
        uint b = o.cells[int(r[20]) + c.x + n.x * (c.y + n.y * c.z)];
        if (b == 0u) continue;
        ((Atomic<uint>*)(o.held + b - 1u)).add(1u);
        ((Atomic<uint>*)(o.held + o.n_held + 2 * j)).add(1u);
    }
}

// whether place j's bucket is short of it (which of its places that leaves changes with every substep)
bool tap_short(FlipSim s, int j)
{
    TapSim o = *s.tap;
    int* p = o.places + 8 * j;
    float* r = tap_row(s, p[6]);
    if (r[12] != 1.0) return false;
    uint turn = hash3(uint(p[3]), o.count[0] + asuint(r[29]), 24u) % uint(p[5]);
    return (uint(p[4]) + turn) % uint(p[5]) + o.held[p[3]] < uint(p[5]);
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_short(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int j = int(t.x) + pc.off;
    if (j < o.n_places && tap_short(s, j)) ((Atomic<uint>*)(o.held + o.n_held + 2 * o.places[8 * j + 6] + 1)).add(1u);
}

float3 tap_place(FlipSim s, int j)
{
    TapSim o = *s.tap;
    int* p = o.places + 8 * j;
    float* r = tap_row(s, p[6]);
    uint at = o.count[0] + asuint(r[29]);
    float3 u = float3(rnd(uint(j), at, 21u), rnd(uint(j), at, 22u), rnd(uint(j), at, 23u));
    return float3(r[0], r[1], r[2]) + quat_rot(float4(r[3], r[4], r[5], r[6]), (float3(float(p[0]), float(p[1]), float(p[2])) + u) * 0.5 * s.dx);
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_want(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int j = int(t.x) + pc.off;
    uint step = o.count[0] - 1u;
    if (j < o.room) { o.want[j] = uint(j) < o.first[step + 1u] - o.first[step] ? 1u : 0u; return; }
    j -= o.room;
    if (j >= o.n_places) return;
    int* p = o.places + 8 * j;
    o.want[o.room + j] = 0u;
    if (!tap_short(s, j)) return;
    // no more than all of the shape is short of: water that is only uneven would be packed ever tighter
    uint has = o.held[o.n_held + 2 * p[6]], lack = o.held[o.n_held + 2 * p[6] + 1];
    if (has >= uint(p[7]) || rnd(uint(j), o.count[0] + asuint(tap_row(s, p[6])[29]), 25u) * float(lack) >= float(uint(p[7]) - has)) return;
    float3 x = tap_place(s, j);
    if (!in_part(s, x) && !solid_at(s, x, 0.0, true).hit) o.want[o.room + j] = 1u;
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_place(uint3 t: SV_DispatchThreadID)
{
    TapSim o = *pc.s.tap;
    int j = int(t.x) + pc.off;
    if (j < o.room + o.n_places && o.want[j] != 0u) o.place[o.want_sum[j]] = uint(j);
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_fill(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    uint step = o.count[0] - 1u, given = o.first[step + 1u] - o.first[step];
    int last = o.room + o.n_places - 1;
    uint total = o.want_sum[last] + o.want[last];
    if (i == 0)
    {
        uint have = o.spare_sum[s.n - 1] + o.spare[s.n - 1];
        if (total > have) o.count[2] = o.count[2] + total - have;
        o.count[3] = o.count[3] + total - given;
        o.count[5] = have > total ? have - total : 0u;
        o.count[6] = o.count[6] + total;
    }
    if (o.spare[i] == 0u || o.spare_sum[i] >= total) return;
    int j = int(o.place[o.spare_sum[i]]);
    float3 x, v;
    if (j < o.room)
    {
        int k = int(o.first[step]) + j;
        x = ld3(o.born, 2 * k);
        v = ld3(o.born, 2 * k + 1);
    }
    else
    {
        float* r = tap_row(s, o.places[8 * (j - o.room) + 6]);
        x = tap_place(s, j - o.room);
        v = float3(r[14], r[15], r[16]) + cross(float3(r[17], r[18], r[19]), x - float3(r[0], r[1], r[2]));
    }
    st3(s.x, i, x);
    st3(s.v, i, v);
    for (int k = 0; k < 9; k++) s.C[9 * i + k] = 0.0;
    s.flag[i] = LIQUID;
    if (s.has_heat != 0)  // (what left through a drain here may have been cold, or set)
    {
        s.heat->p[2 * i] = s.heat->start;
        s.heat->p[2 * i + 1] = -1.0;
    }
}

void tap_source(FlipSim s, float3 x, int by)
{
    int ci = cell_index(s, floor_cell(s, x));
    if (ci >= 0) ((Atomic<int>*)(s.tap->src + ci)).add(by);
}

// the cells the taps' water came into
[shader("compute")][numthreads(64, 1, 1)]
void ft_push(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int j = int(t.x) + pc.off;
    uint step = o.count[0] - 1u;
    if (uint(j) < o.first[step + 1u] - o.first[step]) tap_source(s, ld3(o.born, 2 * (int(o.first[step]) + j)), 1);
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_take(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int i = int(t.x) + pc.off;
    if (i >= s.n || s.flag[i] == DEAD) return;
    float3 x = ld3(s.x, i);
    for (int j = 0; j < o.flows; j++)
    {
        float* r = tap_row(s, j);
        if (r[12] != 2.0 || !tap_holds(s, r, x)) continue;
        s.flag[i] = DEAD;
        st3(s.v, i, float3(0.0));
        ((Atomic<uint>*)(o.count + 4)).add(1u);
        return;
    }
}

// a metered drain: the particles in it, counted, and as many as it takes of them, evenly through
[shader("compute")][numthreads(64, 1, 1)]
void ft_in(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    float* r = tap_row(s, int(o.who[o.count[1]]));
    o.spare[i] = r[12] == 3.0 && s.flag[i] != DEAD && tap_holds(s, r, ld3(s.x, i)) ? 1u : 0u;
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_out(uint3 t: SV_DispatchThreadID)
{
    FlipSim s = *pc.s;
    TapSim o = *s.tap;
    int i = int(t.x) + pc.off;
    if (i >= s.n || o.spare[i] == 0u) return;
    uint64_t n = uint64_t(o.spare_sum[s.n - 1] + o.spare[s.n - 1]);
    uint64_t m = min(n, uint64_t(tap_row(s, int(o.who[o.count[1]]))[13]));
    uint64_t k = uint64_t(o.spare_sum[i]);
    if ((k + 1) * m / n == k * m / n) return;
    if (s.flag[i] == LIQUID) tap_source(s, ld3(s.x, i), -1);
    s.flag[i] = DEAD;
    st3(s.v, i, float3(0.0));
    ((Atomic<uint>*)(o.count + 4)).add(1u);
}

[shader("compute")][numthreads(64, 1, 1)]
void ft_done(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int bi = int(group_flat(gid));
    if (bi < int(pc.s.counts[C_PREV])) pc.s.tap->src[bi * 64 + int(lt.x)] = 0;
}
