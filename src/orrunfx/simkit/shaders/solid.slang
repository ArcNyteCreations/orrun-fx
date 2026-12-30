// SPDX-License-Identifier: GPL-3.0-or-later
// The unified solid solver (orrunfx/solid, docs/plans/unified-solid-solver.md): cloth, tet soft tissue and stiff
// constraints in one implicit solve (Newton steps, each by preconditioned conjugate gradients), hard constraints and pins by
// the augmented Lagrangian of AVBD (Giles et al. 2025), contact by offset geometry with per-vertex conservative bounds (OGC,
// Chen et al. 2025). Membrane, bending, tet and contact energies follow Newton's VBD kernels
// (newton/_src/solvers/vbd/particle_vbd_kernels.py, Apache-2.0, NVIDIA): same formulas, rewritten in Slang.
//
// One substep: sd_begin (inertia target, initial guess), sd_detect + sd_detect_edges + sd_sort (contact lists and
// bounds), then the Newton steps (nt_*: every energy of a vertex fused into one dispatch, each vertex's move truncated to
// its bound) with sd_duals (AVBD) after each; sd_end (velocity,
// coupling impulses). Rigid pieces: host side, orrunfx/solid/rigid.py. Every kernel reaches the model through one pointer
// (push constants hold scalars and addresses only, so a recorded frame replays with simkit.vkreplay).
import bvh;
import grid;
import scatter;
import bricks;

// kinds in the vertex -> element adjacency (kind << 2 | corner)
static const int K_TRI = 0;
static const int K_HINGE = 1;
static const int K_TET = 2;
static const int K_SPRING = 3;
static const int K_BODY = 4;   // a rigid body's contact row (solid_rigid.slang)


// shape types of the analytic colliders
static const int S_PLANE = 0;
static const int S_BOX = 1;
static const int S_SPHERE = 2;
static const int S_CAPSULE = 3;
static const int S_GRID = 5;    // a modeled piece: 20 = where its distance grid starts in shape_grid, in 16 floats
static const int S_FIELD = 4;   // a field part (FS4, part_sdf): size = own-frame lo, 19..21 hi, 22 brick store, 23 skin
static const int SHAPE = 24;   // floats per shape: type, pos 3, quat 4 (xyzw), size 3, vel 3, angvel 3, mu, body, piece, pad 4
                               // (piece: 0 = not a rigid piece's, 1 = a loose piece's, 2 + b = the one of rb row b)

// Keep in step with orrunfx/solid/core.py FIELDS (a test compares them).
struct Solid
{
    float* x;          // positions, float3 packed
    float* xs;         // at the start of the substep
    float* v;          // velocities
    float* vprev;      // velocities one substep ago (adaptive initial guess)
    float* y;          // inertia target
    float* xd;         // positions at the last contact detection (centre of each vertex's bound)
    float* xc1;        // sd_part: each vertex's carried move, and what it has to give
    float* xc2;
    float* mass;       // per vertex; 0 = kinematic (follows kin_a -> kin_b)
    float* fext;       // outside forces per vertex [N] (coupling, surface forces)
    float* kin_a;      // kinematic vertices: where they are at the start and the end of the call
    float* kin_b;
    float* sub;        // per substep of the call: 4 floats (alpha at its end, gravity on/off, friction scale, pad)
    int* vadj_ptr;     // vertex -> elements CSR
    int* vadj;         // element id
    int* vadj_kind;    // kind << 2 | corner
    int* tri;          // 3 per triangle
    float* tri_p;      // 8 per triangle: Dm^-1 (4), area, mu, lambda, damping
    float* tri_lock;   // 2 per triangle: the most it stretches in any direction (1 = its own size), and how hard it stops there [N/m] (0: never)
    float* tri_m;      // 4 per triangle of metal: what it yields at [N/m] (0: not metal), how much more per unit of lasting stretch, that so far, pad
    int* hinge;        // 4 per hinge: opposite 0, opposite 1, edge start, edge end
    float* hinge_p;    // 4 per hinge: rest angle, rest length, stiffness, damping
    float* hinge_q;    // 6 per hinge, c = 0: share of its stiffness lost past an angle, that angle, 1 = metal (the fold stays), folded so far;
                       // else quadratic bending (Bergou 2006) cot weights K (4, hinge order), c = D / (A0 + A1), beta [s];
                       // with c = 0 the first two are buckling: the share of the stiffness lost past an angle, and that angle
    int* tet;          // 4 per tet
    float* tet_p;      // 13 per tet: Dm^-1 (9, row major), rest volume, mu, lambda, damping
    float* tet_f;      // 8 per tet: rest fibre direction (3), active stiffness [Pa], fully shortened stretch, passive
                       // stiffness [Pa], muscle, pad. All stiffness 0 = no fibre (fat, skin, plain tissue)
    float* act;        // per muscle: activation 0..1
    float* swell;      // per muscle: how much larger its pieces want to be, a share of their volume
    float* rest;       // rest positions (used only with rest_min > 0)
    int* mate;         // MATES per vertex: the points it is sewn to, -1 past the last
    int* spring;       // 2 per spring
    float* spring_p;   // 4 per spring: rest, stiffness, damping, hard (1 = AVBD constraint)
    float* spring_d;   // 2 per spring: lambda, rho (AVBD)
    int* pin_of;       // per vertex: its pin, -1 none, -2 - b = held by rigid piece b (it moves with it, no pin)
    float* pin_p;      // 8 per pin: target (3), stiffness (0 = hard), pad 4
    float* pin_d;      // 4 per pin: lambda (3), rho
    float* shape;      // SHAPE floats per analytic collider: as they are now, then all of them at the start of the Newton step, then
                       // where the host put them (only the shapes of a piece solved with the cloth move in between: nt_ride_shapes)
    float* touch;      // TOUCH floats per vertex: what the cloth's contact with ridden pieces is at this Newton step (touched)
    float* shape_grid; // the modeled pieces' distance grids (S_GRID)
    Mesh* cmesh;       // collider triangle mesh (bodies, characters, hair volumes); null-safe through n_cmesh
    float* cmesh_vel;  // its vertex velocities, float3 packed
    float* cmesh_fric; // its friction per vertex, below 0 = cmesh_mu
    float* fric;       // per vertex: the share of the bodies' friction that counts (colliders)
    float* body_h;     // 9 per vertex: the block of its pin and the bodies at this Newton step
    float* body_way;   // 4 per vertex: away from the nearest body surface (unit; 0 = none near), and how far it may close in
    Mesh* smesh;       // the solid's own triangles over x (self and layer contact)
    int* edge;         // 2 per edge (unique triangle edges)
    int* vedge_ptr;    // vertex -> edges CSR
    int* vedge;
    int* vt_n;         // per vertex: triangles near it ...
    int* vt;           // ... `lists` per vertex
    int* tv_n;         // per triangle: vertices near it ...
    int* tv;           // ... `lists` per triangle
    int* ee_n;         // per edge: edges near it ...
    int* ee;           // ... `lists` per edge
    uint* bound_key;   // per vertex: float_key of its nearest non-adjacent distance (atomic min)
    float* bound;      // per vertex: how far it may move from xd this substep
    float* grid_v;     // coupling grid velocity, float3 per node (null when n_grid = 0)
    int64_t* grid_imp; // impulse given to the grid, 3 per node (fixed point)
    int64_t* react_fx; // 6 per shape, fixed point accumulators
    int64_t* cmesh_imp; // 3 per collider-mesh vertex: impulse the solid gave the body there (fixed point)
    uint* stat;        // 8: the most contacts one vertex, triangle or edge had to list (the host makes longer lists)
    float* rad;        // 3 per vertex: how far it keeps from everything else [m], from its own sheet [m], and which sheet it is
    float* drag;       // per vertex: linear drag [N s/m] towards the air (the coupled grid's velocity, else still air)
    float* air;        // 8 per vertex: the air's velocity there, how much of `drag` is a sheet's in that air (a sheet slices
                       // through air edge-on, so only a tenth of that part acts along it), what sd_air gives back [N], pad
    float* nr;         // Newton-PCG (global solve): residual, preconditioned residual, direction, A p, step
    float* nz;
    float* np;
    float* nap;
    float* ndx;
    float* minv;       // 9 per vertex: inverse of its 3x3 block (block Jacobi preconditioner)
    float* partial;    // per 64-thread group: partial dot product
    float* scal;       // 16: rz, alpha, beta, pAp, stop, rz at start, last rz, E0, E, accepted, ...
    float* nx0;        // positions before the Newton step (line search)
    float* tri_h;      // 21 per triangle: the membrane's Hessian in F (6x6 upper, PSD-projected), per Newton step
    float* react_v;    // 4 per vertex: impulse it gave two-way shapes since the host last cleared it, shape + 1
    float* part;       // SHAPE floats per field part (type S_FIELD), read from `bricks`
    BrickArrays* bricks; // the parts' brick stores (simkit/bricks.py SimBricks)
    float* ride;       // RIDE floats per rider: a point fixed on a rigid piece (a held vertex, or a sample of its surface)
    float* rb;         // RB floats per rigid piece solved with the cloth
    int* co_vi;        // the coarse level (nt_co_*): 4 nodes per vertex, -1 none
    float* co_vw;      // and their weights, summing to 1
    int* co_ptr;       // node -> its entries in co_list
    int* co_list;      // 4 * vertex + slot
    float* co_inv;     // the inverse of the coarse matrix, 3 rows and columns per node
    float* co_r;       // 3 per node
    float* co_z;
    float* co_c;       // the coarse matrix, column by column (nt_co_many)
    float* co_ap;      // A P for some of its columns (nt_co_rows)
    int* st_of;        // which stitched-together set a vertex is in, STITCH * set + place, or -1
    int* st_v;         // the vertices of each set (-1: none)
    float* st_h;       // each one's own 3x3 block (nt_grad)
    float* st_inv;     // the inverse of the set's whole block
    uint* go;          // group counts of the dispatches a round (GO rows of 3) and a trial (GO rows) takes, 0 once they are done; then the full counts
    int n;             // vertices
    int n_tri;
    int n_edge;
    int n_shape;
    int n_cmesh;       // triangles in cmesh (0 = none)
    int self_contact;  // 1 = vertex-triangle and edge-edge contact between the solid's own triangles
    int gdx;           // coupling grid nodes per axis
    int gdy;
    int gdz;
    int n_part;        // field parts in `part`
    int carry;         // 1 = contact is found where the bones carry each vertex this substep (kin_a -> kin_b, free ones too)
    int lists;         // contacts kept per vertex / triangle / edge
    int n_ride;        // rigid pieces solved with the cloth (0 = none)
    int planes;        // 1 = what is near is kept apart by planes, so it may slide (free_way); 0 = by OGC's ball
    int n_rpt;         // their riders, sorted by piece
    int n_coarse;      // nodes of the coarse level (0: none)
    int n_stitch;      // sets of stitched vertices solved together (0: none)
    float gx;          // gravity
    float gy;
    float gz;
    float h;           // substep
    float ox;          // coupling grid origin
    float oy;
    float oz;
    float grid_dx;     // 0 = no coupling grid
    float radius;      // the largest contact distance in `rad`, for the searches
    float query;       // extra detection distance beyond radius
    float contact_k;   // contact stiffness [N/m]
    float contact_kd;  // contact damping
    float mu;          // friction against colliders and itself
    float eps_u;       // friction smoothing displacement [m]
    float gamma;       // OGC bound fraction (0.45)
    float grid_drag;   // drag rate [1/s]: force = grid_drag * m * (u - v)
    float avbd_beta;   // penalty ramp
    float avbd_alpha;  // dual carry-over between substeps
    float avbd_gamma;  // penalty carry-over between substeps
    float rho_max;     // largest penalty a hard constraint reaches
    float fx_scale;    // fixed-point scale of the reaction accumulators
    float gx_scale;    // fixed-point scale of the grid impulses
    float rest_min;    // self contact skips pairs closer than this at rest (neighbours on one patch of skin); 0 = none
    float cmesh_mu;    // friction against the collider mesh
    int cmesh_glides;  // 1 = its points move on with every substep (sd_body_on)
    float cmesh_fast;  // the fastest any point of the collider mesh moves [m/s]
    float done;        // [kg m2] the rounds end once h^2 r.z is under this: the solve is off by less than sqrt(done / mass) metres r.m.s.
    float rest_flat;   // 1 = `rest` is the flat cut: what lies closer in it than it may come is no contact (rest_joined)
};

float3 gravity(Solid* s) { return float3(s.gx, s.gy, s.gz); }
float3 grid_origin(Solid* s) { return float3(s.ox, s.oy, s.oz); }
int3 grid_dims(Solid* s) { return int3(s.gdx, s.gdy, s.gdz); }

struct Push
{
    Solid* s;
    float h;
    int sub;     // substep index in the call (row of s.sub)
    int off;     // first thread
    int count;   // threads of this dispatch
    int iter;    // iteration index, or which part of its work a kernel does
    float omega; // how much of the Newton step a trial takes
};

[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 ld(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void st(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }
float3x3 outer(float3 a, float3 b)
{
    return float3x3(a.x * b.x, a.x * b.y, a.x * b.z, a.y * b.x, a.y * b.y, a.y * b.z, a.z * b.x, a.z * b.y, a.z * b.z);
}
float3x3 eye3(float s) { return float3x3(s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s); }
float3x3 skew(float3 a) { return float3x3(0.0, -a.z, a.y, a.z, 0.0, -a.x, -a.y, a.x, 0.0); }
float3 qrot(float4 q, float3 v)
{
    float3 u = q.xyz;
    float3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}
float3 qrot_inv(float4 q, float3 v) { return qrot(float4(-q.xyz, q.w), v); }

// friction against the collider mesh at its vertex v
float body_mu(Solid* s, int v) { return s.cmesh_fric[v] >= 0.0 ? s.cmesh_fric[v] : s.cmesh_mu; }
float3 cpt(Mesh* m, int i) { return float3(m.points[3 * i], m.points[3 * i + 1], m.points[3 * i + 2]); }
// how far a vertex keeps from bodies, and two from each other: what a garment keeps from others does not hold it off itself
float keeps(Solid* s, int v) { return s.rad[3 * v]; }
float between(Solid* s, int a, int b)
{
    int own = s.rad[3 * a + 2] == s.rad[3 * b + 2] ? 1 : 0;
    return s.rad[3 * a + own] + s.rad[3 * b + own];
}
bool is_free(Solid* s, int v) { return s.mass[v] > 0.0; }
static const int LET_GO = -1024; // added to pin_of when the piece lets the vertex go: free, but clear of the piece only later
bool held(Solid* s, int v) { return s.pin_of[v] < -1 && s.pin_of[v] > LET_GO; }

// ------------------------------------------------------------------------------------------------------------
// energies: each returns the force on corner `o` and its 3x3 Hessian block (SPD-projected)

// Cloth that gives freely and then locks, as linked rings do: past `lock` its longest direction is held by a stiff spring.
// `v` is that direction in the cloth, `u` in space, T the pull [N/m]. Energy per area 0.5 k (l - lock)^2.
bool locked(float* q, float3 f0, float3 f1, out float2 v, out float3 u, out float l, out float T)
{
    v = float2(1.0, 0.0); u = float3(0.0); l = 1.0; T = 0.0;
    if (q[1] <= 0.0) return false;
    float a = dot(f0, f0), b = dot(f0, f1), c = dot(f1, f1);
    float half = 0.5 * (a - c), root = sqrt(half * half + b * b);
    l = sqrt(max(0.5 * (a + c) + root, 1e-20));
    if (l <= q[0]) return false;
    if (root > 1e-12) v = normalize(half >= 0.0 ? float2(half + root, b) : float2(b, root - half));
    u = (v.x * f0 + v.y * f1) / l;
    T = q[1] * (l - q[0]);
    return true;
}

// Metal in its own plane: linear elastic in the principal stretches, and past its yield stress (von Mises, plane stress) it
// flows. The yielding is part of the energy (Simo and Hughes 1998, 3.3), so a hit feels the metal give within the same solve;
// sd_yield makes it last. Per unit of rest area, stresses in N/m.
struct Metal
{
    float2 v;          // the first principal direction in the sheet; the second is (-v.y, v.x)
    float3 u0, u1, n;  // both in space, and the normal
    float2 s;          // the principal stretches
    float2 t;          // the stresses along them
    float on, off;     // how stiff it is along them, and one across the other
    float e;           // energy
    float flow;        // lasting stretch this step adds
};

Metal metal_at(float* p, float* q, float3 f0, float3 f1)
{
    Metal m;
    // C - 1, so that the small strains of metal keep their digits
    float a = dot(f0, f0) - 1.0, b = dot(f0, f1), c = dot(f1, f1) - 1.0;
    float half = 0.5 * (a - c), root = sqrt(half * half + b * b), mid = 0.5 * (a + c);
    m.v = root > 1e-9 ? normalize(half >= 0.0 ? float2(half + root, b) : float2(b, root - half)) : float2(1.0, 0.0);
    m.s = sqrt(max(float2(mid + root, mid - root) + 1.0, float2(1e-6)));
    float2 st = (float2(mid + root, mid - root)) / (m.s + 1.0);  // stretch - 1
    m.u0 = (m.v.x * f0 + m.v.y * f1) / m.s.x;
    m.u1 = (-m.v.y * f0 + m.v.x * f1) / m.s.y;
    m.n = cross(m.u0, m.u1);
    // sum and difference of the principal values come apart: stiffness 2 (mu + lambda) and 2 mu
    float kp = 2.0 * (p[5] + p[6]), kq = 2.0 * p[5];
    const float R = 0.70710678;
    float tp = kp * R * (st.x + st.y), tq = kq * R * (st.x - st.y);
    float y0 = q[0] + q[1] * q[2], g = 0.0, ep = 0.0;
    float xp = kp, xq = kq;  // stress over strain, not its slope: see fold_moment
    if (0.5 * tp * tp + 1.5 * tq * tq > y0 * y0)
    {
        // how far it flows (g): the stress comes back onto the yield surface, which grows as it hardens. Newton on
        // sqrt(phi) - y, nearly straight in g
        for (int it = 0; it < 12; it++)
        {
            float dp = 1.0 + g * kp / 3.0, dq = 1.0 + g * kq;
            float sp = tp / dp, sq = tq / dq;
            float phi = sqrt(0.5 * sp * sp + 1.5 * sq * sq);  // von Mises stress
            float dphi = -(0.5 * sp * sp * kp / 3.0 / dp + 1.5 * sq * sq * kq / dq) / max(phi, 1e-20);
            float miss = phi - (y0 + q[1] * (2.0 / 3.0) * g * phi);
            float slope = dphi * (1.0 - q[1] * (2.0 / 3.0) * g) - q[1] * (2.0 / 3.0) * phi;
            float d = miss / min(slope, -1e-20);
            g = max(g - d, 0.0);
            if (abs(d) <= 1e-6 * g) break;
        }
        tp /= 1.0 + g * kp / 3.0;
        tq /= 1.0 + g * kq;
        float phi = sqrt(0.5 * tp * tp + 1.5 * tq * tq);
        ep = (2.0 / 3.0) * g * phi;
        xp = 1.0 / (1.0 / kp + g / 3.0);
        xq = 1.0 / (1.0 / kq + g);
    }
    m.t = float2(tp + tq, tp - tq) * R;
    m.on = 0.5 * (xp + xq);
    m.off = 0.5 * (xp - xq);
    m.e = 0.5 * (tp * tp / kp + tq * tq / kq) + y0 * ep + 0.5 * q[1] * ep * ep;
    m.flow = ep;
    return m;
}

// its Hessian applied to dF = [a0 a1], without the parts that would push it over (compressed sheets buckle)
void metal_hf(Metal m, float3 a0, float3 a1, out float3 r0, out float3 r1)
{
    float3 w0 = m.v.x * a0 + m.v.y * a1, w1 = -m.v.y * a0 + m.v.x * a1;
    float d00 = dot(m.u0, w0), d11 = dot(m.u1, w1), d10 = dot(m.u1, w0), d01 = dot(m.u0, w1);
    float gap = m.s.x - m.s.y;
    float skewed = gap > 1e-5 ? (m.t.x - m.t.y) / gap : m.on - m.off;
    float turn = max((m.t.x + m.t.y) / (m.s.x + m.s.y), 0.0);
    float sy = 0.5 * max(skewed, 0.0) * (d10 + d01), an = 0.5 * turn * (d10 - d01);
    float3 g0 = (m.on * d00 + m.off * d11) * m.u0 + (sy + an) * m.u1 + max(m.t.x / m.s.x, 0.0) * dot(m.n, w0) * m.n;
    float3 g1 = (m.off * d00 + m.on * d11) * m.u1 + (sy - an) * m.u0 + max(m.t.y / m.s.y, 0.0) * dot(m.n, w1) * m.n;
    r0 = m.v.x * g0 - m.v.y * g1;
    r1 = m.v.y * g0 + m.v.x * g1;
}

void membrane(Solid* s, int t, int o, float h, inout float3 f, inout float3x3 H)
{
    int v0 = s.tri[3 * t], v1 = s.tri[3 * t + 1], v2 = s.tri[3 * t + 2];
    float* p = s.tri_p + 8 * t;
    float D00 = p[0], D01 = p[1], D10 = p[2], D11 = p[3];
    float area = p[4], mu = p[5], lm = p[6], damp = p[7];
    float3 x0 = ld(s.x, v0);
    float3 x01 = ld(s.x, v1) - x0, x02 = ld(s.x, v2) - x0;
    float3 f0 = x01 * D00 + x02 * D10;
    float3 f1 = x01 * D01 + x02 * D11;
    float3 av = cross(f0, f1);
    float Js = sqrt(max(dot(av, av), 1e-20));
    float iJ = 1.0 / Js;
    float3 nrm = av * iJ;
    float lnh = lm + mu;
    float lsafe = sign(lnh) * max(abs(lnh), 1e-6);
    float alpha = 1.0 + mu / lsafe;
    float3 g0 = cross(f1, nrm), g1 = cross(nrm, f0);
    float sv = lnh * (Js - alpha);
    float3 P0 = mu * f0 + sv * g0, P1 = mu * f1 + sv * g1;
    float m0 = float(o == 0), m1 = float(o == 1), m2 = float(o == 2);
    float d0 = D00 * (m1 - m0) + D10 * (m2 - m0);
    float d1 = D01 * (m1 - m0) + D11 * (m2 - m0);
    float3 force = -(P0 * d0 + P1 * d1);
    float sc = max(0.0, sv);
    float r = sc * iJ;
    float c1 = lnh - r;
    float3 dJ = g0 * d0 + g1 * d1;
    float3 w = f1 * d0 - f0 * d1;
    float3x3 hess = eye3(mu * (d0 * d0 + d1 * d1) + r * dot(w, w)) + c1 * outer(dJ, dJ) - r * outer(w, w);
    if (s.tri_m[4 * t] > 0.0)
    {
        Metal m = metal_at(p, s.tri_m + 4 * t, f0, f1);
        float2 d = float2(m.v.x * d0 + m.v.y * d1, -m.v.y * d0 + m.v.x * d1);
        force = -(m.t.x * d.x * m.u0 + m.t.y * d.y * m.u1);
        for (int c = 0; c < 3; c++)
        {
            float3 ax = float3(c == 0 ? 1.0 : 0.0, c == 1 ? 1.0 : 0.0, c == 2 ? 1.0 : 0.0), r0, r1;
            metal_hf(m, d0 * ax, d1 * ax, r0, r1);
            hess[c] = d0 * r0 + d1 * r1;
        }
    }
    float2 lv;
    float3 lu;
    float ll, lT;
    if (locked(s.tri_lock + 2 * t, f0, f1, lv, lu, ll, lT))
    {
        float d = lv.x * d0 + lv.y * d1;
        force -= lT * d * lu;
        hess = hess + d * d * (s.tri_lock[2 * t + 1] * outer(lu, lu) + lT / ll * (eye3(1.0) - outer(lu, lu)));
    }
    if (damp > 0.0)
    {
        float idt = 1.0 / h;
        float3 y0 = ld(s.xs, v0);
        float3 y01 = ld(s.xs, v1) - y0, y02 = ld(s.xs, v2) - y0;
        float3 e0 = y01 * D00 + y02 * D10, e1 = y01 * D01 + y02 * D11;
        float r00 = (dot(f0, f0) - dot(e0, e0)) * idt;
        float r01 = (dot(f0, f1) - dot(e0, e1)) * idt;
        float r11 = (dot(f1, f1) - dot(e1, e1)) * idt;
        float3 c00 = 2.0 * d0 * f0, c01 = d0 * f1 + d1 * f0, c11 = 2.0 * d1 * f1;
        force -= damp * (r00 * c00 + 2.0 * r01 * c01 + r11 * c11);
        hess = hess + damp * idt * (outer(c00, c00) + 2.0 * outer(c01, c01) + outer(c11, c11));
    }
    f += force * area;
    H = H + hess * area;
}

float3x3 dnhat(float len, float3 nh, float3x3 draw) { return mul(eye3(1.0) - outer(nh, nh), draw) * (1.0 / len); }

float3 dtheta(float3 n1, float3 n2, float3 e, float3x3 dn1, float3x3 dn2, float sn, float cs)
{
    float3 ds = mul(transpose(mul(skew(n1), dn2) - mul(skew(n2), dn1)), e);
    float3 dc = mul(transpose(dn1), n2) + mul(transpose(dn2), n1);
    return ds * cs - dc * sn;
}

float hinge_angle(float3 x0, float3 x1, float3 x2, float3 x3, out bool ok)
{
    float3 e = x3 - x2;
    float3 n1 = cross(x2 - x0, x3 - x0), n2 = cross(x3 - x1, x2 - x1);
    float el = length(e), l1 = length(n1), l2 = length(n2);
    float aeps = 1e-2 * el * el;
    ok = !(el < 1e-6 || l1 < aeps || l2 < aeps);
    if (!ok) return 0.0;
    float3 a = n1 / l1, b = n2 / l2;
    return atan2(dot(cross(a, b), e / el), dot(a, b));
}

// a fold of angle `d` from rest: stiffness k, less the share q[0] of it past the angle q[1] (buckling; 0: none).
// Returns the moment; k becomes the stiffness it bends on with, e the energy
float fold_moment(float* q, float d, inout float k, out float e)
{
    if (q[2] > 0.0) d -= 6.283185307179586 * round(d / 6.283185307179586);  // metal folded nearly shut
    float past = abs(d) - q[1];
    e = 0.5 * k * d * d;
    float m = k * d;
    if (q[0] <= 0.0 || past <= 0.0) return m;
    e -= 0.5 * k * q[0] * past * past;
    m -= k * q[0] * past * sign(d);
    // Metal that yields has next to no slope: a first guess that lands past the yield point would find nothing to bring it back,
    // and the fold would stay. Moment over angle always does.
    k = q[2] > 0.0 ? m / d : k * (1.0 - q[0]);
    return m;
}

void bending(Solid* s, int b, int o, float h, inout float3 f, inout float3x3 H)
{
    int i0 = s.hinge[4 * b], i1 = s.hinge[4 * b + 1], i2 = s.hinge[4 * b + 2], i3 = s.hinge[4 * b + 3];
    if (i0 < 0 || i1 < 0) return;
    float* qk = s.hinge_q + 6 * b;
    if (qk[4] > 0.0)  // quadratic bending of a flat-rest sheet: E = c/2 |sum K_i x_i|^2, constant Hessian
    {
        int ids[4] = { i0, i1, i2, i3 };
        float3 q = float3(0.0), qs = float3(0.0);
        for (int c = 0; c < 4; c++) { q += qk[c] * ld(s.x, ids[c]); qs += qk[c] * ld(s.xs, ids[c]); }
        float cc = qk[4] * (1.0 + qk[5] / h);
        f += -qk[o] * (qk[4] * q + qk[4] * qk[5] / h * (q - qs));
        H = H + eye3(cc * qk[o] * qk[o]);
        return;
    }
    float* p = s.hinge_p + 4 * b;
    float3 x0 = ld(s.x, i0), x1 = ld(s.x, i1), x2 = ld(s.x, i2), x3 = ld(s.x, i3);
    float3 x02 = x2 - x0, x03 = x3 - x0, x13 = x3 - x1, x12 = x2 - x1, e = x3 - x2;
    float3 n1 = cross(x02, x03), n2 = cross(x13, x12);
    float n1l = length(n1), n2l = length(n2), el = length(e);
    float aeps = 1e-2 * el * el;
    if (el < 1e-6 || n1l < aeps || n2l < aeps) return;
    float3 a = n1 / n1l, bb = n2 / n2l, eh = e / el;
    float sn = dot(cross(a, bb), eh), cs = dot(a, bb);
    float th = atan2(sn, cs);
    float3x3 r1 = skew(e), r2 = -skew(e);
    if (o == 2) { r1 = -skew(x03); r2 = skew(x13); }
    else if (o == 3) { r1 = skew(x02); r2 = -skew(x12); }
    bool hingev = o == 2 || o == 3;
    float3x3 dn1 = (o == 0 || hingev) ? dnhat(n1l, a, r1) : eye3(0.0);
    float3x3 dn2 = (o == 1 || hingev) ? dnhat(n2l, bb, r2) : eye3(0.0);
    float3 dth = dtheta(a, bb, eh, dn1, dn2, sn, cs);
    float k = p[2] * p[1];
    float en;
    float dE = fold_moment(qk, th - p[0], k, en);
    float3x3 go = outer(dth, dth);
    f += -dE * dth;
    H = H + k * go;
    float damp = p[3];
    if (damp > 0.0)
    {
        bool okp;
        float thp = hinge_angle(ld(s.xs, i0), ld(s.xs, i1), ld(s.xs, i2), ld(s.xs, i3), okp);
        if (okp)
        {
            float d = th - thp;
            if (d > 3.141592653589793) d -= 6.283185307179586;
            else if (d < -3.141592653589793) d += 6.283185307179586;
            f += -damp * p[1] * (d / h) * dth;
            H = H + damp * p[1] / h * go;
        }
    }
}

float3x3 cofactor(float3x3 F)
{
    // columns of F: a, b, c; cofactor columns: b x c, c x a, a x b
    float3 a = float3(F[0][0], F[1][0], F[2][0]);
    float3 b = float3(F[0][1], F[1][1], F[2][1]);
    float3 c = float3(F[0][2], F[1][2], F[2][2]);
    float3 ca = cross(b, c), cb = cross(c, a), cc = cross(a, b);
    return float3x3(ca.x, cb.x, cc.x, ca.y, cb.y, cc.y, ca.z, cb.z, cc.z);
}

// Muscle and tendon fibres: energy per volume 0.5 a k_act max(l - l0, 0)^2 + 0.5 k_pas max(l - 1, 0)^2 of the fibre
// stretch l = |F d| (a = activation). Full activation at rest length pulls with k_act (1 - l0) [Pa]; passive fibres
// (tendon) only resist stretch. T = dW/dl >= 0 and K = dT/dl >= 0, so the block stays positive semi-definite.
void fibre_law(Solid* s, float* q, float l, out float T, out float K, out float W)
{
    float a = clamp(s.act[int(q[6])], 0.0, 1.0) * q[3];
    float da = max(l - q[4], 0.0), dp = max(l - 1.0, 0.0);
    T = a * da + q[5] * dp;
    K = (da > 0.0 ? a : 0.0) + (dp > 0.0 ? q[5] : 0.0);
    W = 0.5 * (a * da * da + q[5] * dp * dp);
}

bool has_fibre(float* q) { return q[3] > 0.0 || q[5] > 0.0; }

// How much larger than its own volume a piece wants to be: its muscle's share (SolidCore.set_swell)
float swell(Solid* s, float* q) { return has_fibre(q) ? s.swell[int(q[6])] : 0.0; }

void tetra(Solid* s, int t, int o, float h, inout float3 f, inout float3x3 H)
{
    int i0 = s.tet[4 * t], i1 = s.tet[4 * t + 1], i2 = s.tet[4 * t + 2], i3 = s.tet[4 * t + 3];
    float* p = s.tet_p + 13 * t;
    float3x3 Dm = float3x3(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
    float vol = p[9], mu = p[10], lm = p[11], damp = p[12];
    float3 x0 = ld(s.x, i0);
    float3 c0 = ld(s.x, i1) - x0, c1 = ld(s.x, i2) - x0, c2 = ld(s.x, i3) - x0;
    float3x3 Ds = float3x3(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z);
    float3x3 F = mul(Ds, Dm);
    float J = determinant(F);
    float lnh = lm + mu;
    float lsafe = sign(lnh) * max(abs(lnh), 1e-6);
    float alpha = 1.0 + mu / lsafe + swell(s, s.tet_f + 8 * t);
    float3x3 cof = cofactor(F);
    float sv = lnh * (J - alpha);
    // m = dF/dx_o row: corner 0 = -(sum of Dm rows), corner k = row k-1 of Dm
    float3 m;
    if (o == 0) m = -(float3(Dm[0][0], Dm[0][1], Dm[0][2]) + float3(Dm[1][0], Dm[1][1], Dm[1][2]) + float3(Dm[2][0], Dm[2][1], Dm[2][2]));
    else m = float3(Dm[o - 1][0], Dm[o - 1][1], Dm[o - 1][2]);
    float3 Fm = mul(F, m), Cm = mul(cof, m);
    f += -vol * (mu * Fm + sv * Cm);
    H = H + vol * (eye3(mu * dot(m, m)) + lnh * outer(Cm, Cm));
    float* q = s.tet_f + 8 * t;
    if (has_fibre(q))
    {
        float3 d = float3(q[0], q[1], q[2]);
        float3 Fd = mul(F, d);
        float l = max(length(Fd), 1e-6), md = dot(m, d), T, K, W;
        fibre_law(s, q, l, T, K, W);
        float3 n = Fd / l;
        f += -vol * T * md * n;
        H = H + vol * md * md * (K * outer(n, n) + T / l * (eye3(1.0) - outer(n, n)));
    }
    if (damp > 0.0)
    {
        float3 y0 = ld(s.xs, i0);
        float3 b0 = ld(s.xs, i1) - y0, b1 = ld(s.xs, i2) - y0, b2 = ld(s.xs, i3) - y0;
        float3x3 Fp = mul(float3x3(b0.x, b1.x, b2.x, b0.y, b1.y, b2.y, b0.z, b1.z, b2.z), Dm);
        // rate of the right Cauchy-Green tensor, contracted with its gradient (objective damping)
        float3 fc[3] = { float3(F[0][0], F[1][0], F[2][0]), float3(F[0][1], F[1][1], F[2][1]), float3(F[0][2], F[1][2], F[2][2]) };
        float3 fp[3] = { float3(Fp[0][0], Fp[1][0], Fp[2][0]), float3(Fp[0][1], Fp[1][1], Fp[2][1]), float3(Fp[0][2], Fp[1][2], Fp[2][2]) };
        float mm[3] = { m.x, m.y, m.z };
        float3 fd = float3(0.0);
        float3x3 hd = eye3(0.0);
        for (int a = 0; a < 3; a++)
            for (int c = a; c < 3; c++)
            {
                float rate = (dot(fc[a], fc[c]) - dot(fp[a], fp[c])) / h;
                float3 dc = mm[a] * fc[c] + mm[c] * fc[a];
                float co = a == c ? 1.0 : 2.0;
                fd += co * rate * dc;
                hd = hd + co * outer(dc, dc);
            }
        f += -vol * damp * fd;
        H = H + vol * damp / h * hd;
    }
}

// spring and AVBD constraint |xa - xb| = rest
void spring(Solid* s, int k, int o, inout float3 f, inout float3x3 H)
{
    int a = s.spring[2 * k], b = s.spring[2 * k + 1];
    float* p = s.spring_p + 4 * k;
    float3 me = ld(s.x, o == 0 ? a : b), ot = ld(s.x, o == 0 ? b : a);
    float3 d = me - ot;
    float L = max(length(d), 1e-9);
    float3 u = d / L;
    float C = L - p[0];
    float stiff = p[1];
    float lam = 0.0;
    if (p[3] > 0.5)  // hard: AVBD, penalty rho and dual lambda
    {
        stiff = s.spring_d[2 * k + 1];
        lam = s.spring_d[2 * k];
    }
    float fn = stiff * C + lam;
    f += -fn * u;
    // the geometric term (fn / L)(I - u u^T) only while stretched, so the block stays SPD
    H = H + stiff * outer(u, u) + max(fn, 0.0) / L * (eye3(1.0) - outer(u, u));
    if (p[2] > 0.0)
    {
        float3 dv = (me - ld(s.xs, o == 0 ? a : b)) - (ot - ld(s.xs, o == 0 ? b : a));
        float rate = dot(dv, u) / pc.h;
        f += -p[2] * rate * u;
        H = H + p[2] / pc.h * outer(u, u);
    }
}

// a pin: |x - target| -> 0 (hard: AVBD) or a spring of stiffness k to the target
void pin(Solid* s, int v, inout float3 f, inout float3x3 H)
{
    int q = s.pin_of[v];
    if (q < 0) return;
    float* p = s.pin_p + 8 * q;
    float3 C = ld(s.x, v) - float3(p[0], p[1], p[2]);
    if (p[3] > 0.0)
    {
        f += -p[3] * C;
        H = H + eye3(p[3]);
        return;
    }
    float rho = s.pin_d[4 * q + 3];
    float3 lam = float3(s.pin_d[4 * q], s.pin_d[4 * q + 1], s.pin_d[4 * q + 2]);
    f += -(rho * C + lam);
    H = H + eye3(rho);
}

// ------------------------------------------------------------------------------------------------------------
// contact (offset geometry: distance to the closest feature, energy within `radius`)

// Gone into a body's skin (g_skin set, d below 0): a plain spring back out to where contact begins, no harder than IN_MOST of the radius
// would ask for. A body may start with cloth centimetres inside it (an arm pressed to the chest), which the wall would shoot out.
// Metal keeps the wall all the way in: through a thin frame a softer push lets a belt's hole slip.
static const float IN_MOST = 1.5;
static bool g_skin = false;

void contact_norm(float d, float r, float k, out float dE, out float d2E)
{
    if (g_skin && d < 0.0)
    {
        dE = -k * min(r - d, IN_MOST * r);
        d2E = k;
        return;
    }
    float tau = 0.5 * r;
    float dmin = min(1.0e-5, 0.5 * tau);
    if (d < tau && d > dmin)
    {
        float k2 = tau * tau * k;
        dE = -k2 / d;
        d2E = k2 / (d * d);
    }
    else if (d <= dmin)
    {
        float k2 = tau * tau * k;
        dE = k2 * (d - 2.0 * dmin) / (dmin * dmin);
        d2E = k2 / (dmin * dmin);
    }
    else
    {
        dE = -k * (r - d);
        d2E = k;
    }
}

// friction: lagged normal force fn, relative tangential displacement du over the substep
void friction(float mu, float fn, float3 n, float3 du, float eps, inout float3 f, inout float3x3 H)
{
    float3 ut = du - dot(du, n) * n;
    float ul = length(ut);
    if (ul <= 0.0 || mu <= 0.0 || fn <= 0.0) return;
    float g = ul > eps ? 1.0 / ul : (-ul / eps + 2.0) / eps;
    f += -mu * fn * g * ut;
    H = H + mu * fn * g * (eye3(1.0) - outer(n, n));
}

// While a vertex meets the bodies (colliders) friction is gathered by itself: g_ff, g_fh, and the push it was read from.
static bool g_apart = false;
static float g_w = 1.0, g_fn = 0.0;
static float3 g_ff;
static float3x3 g_fh;
static float3x3 g_hd;  // accum: what pin and bodies add to the block

// contact on a vertex: `bw` its barycentric weight in the pair (1 for the point side), `n` points away from the
// other side, `d` the distance, `du` the relative motion of this vertex's side over the substep
void contact_term(Solid* s, float d, float3 n, float bw, float3 du, float r, float mu, inout float3 f, inout float3x3 H)
{
    float dE, d2E;
    contact_norm(d, r, s.contact_k, dE, d2E);
    float3 g = bw * n;  // d(d)/dx of this vertex
    f += -dE * g;
    H = H + d2E * outer(g, g);
    float rate = dot(du, n) / pc.h;  // closing speed along the normal
    if (rate < -1e-6 && s.contact_kd > 0.0)
    {
        f += -s.contact_kd * rate * bw * g;
        H = H + (s.contact_kd / pc.h) * bw * outer(g, g);
    }
    float fn = -dE * bw;
    float fsc = s.sub[4 * pc.sub + 2];
    if (g_apart)
    {
        g_fn += g_w * fn;
        float3 ff = float3(0.0);
        float3x3 fh = eye3(0.0);
        friction(mu * fsc, fn, n, du, s.eps_u, ff, fh);
        g_ff += g_w * ff;
        g_fh = g_fh + g_w * fh;
    }
    else friction(mu * fsc, fn, n, du, s.eps_u, f, H);
}

// Row `k` of a buffer that ends after `count` rows, in a loop over them. lavapipe runs a load that is the same for every lane even
// with no lane left, so the loop's last look goes one row past the end, and where the next page is not mapped the app went down
// (48 pieces of a wall at a metal sheet, 2026-12-29).
int upto(int k, int count) { return max(min(k, count - 1), 0); }  // (no rows: the one that every buffer has)

// A field part (S_FIELD row): its signed distance (minus its skin) and outward normal from its bricks, inside the
// own-frame box of its stored band (outside: never touched).
float part_sdf(Solid* s, float* sh, float3 p, out float3 n)
{
    float3 c = float3(sh[1], sh[2], sh[3]);
    float4 q = float4(sh[4], sh[5], sh[6], sh[7]);
    float3 l = qrot_inv(q, p - c);
    n = float3(0.0, 0.0, 1.0);
    if (any(l < float3(sh[8], sh[9], sh[10])) || any(l > float3(sh[19], sh[20], sh[21]))) return 1.0e30;
    float4 dg = brick_query(*s.bricks, int(sh[22]), l);
    float gl = length(dg.yzw);
    if (gl > 1e-12) n = qrot(q, dg.yzw / gl);
    return dg.x - sh[23];
}

// A vertex against the field parts: vertex contact only (one brick read per part; the edge points of
// shape_contact are for thin analytic bars). Kept out of the shape loops: lavapipe crashed on kernels with the
// brick read inlined at every edge point.
void part_contact(Solid* s, int v, float3 x, float3 dx, inout float3 f, inout float3x3 H)
{
    for (int k = 0; k < s.n_part; k++)
    {
        float* sh = s.part + SHAPE * upto(k, s.n_part);
        float3 n;
        float d = part_sdf(s, sh, x, n);
        if (d < keeps(s, v)) contact_term(s, d, n, 1.0, dx - shape_vel(sh, x) * pc.h, keeps(s, v), sh[17] >= 0.0 ? sh[17] : s.mu, f, H);
    }
}

float part_contact_energy(Solid* s, int v, float3 x, float3 dx, float3 moved, float h)
{
    float e = 0.0;
    for (int k = 0; k < s.n_part; k++)
    {
        float* sh = s.part + SHAPE * upto(k, s.n_part);
        float3 n;
        float d = part_sdf(s, sh, x, n);
        if (d < keeps(s, v)) e += pair_energy(s, d, n, dx - shape_vel(sh, x) * h, moved, keeps(s, v), (sh[17] >= 0.0 ? sh[17] : s.mu) * s.fric[v]);
    }
    return e;
}

// A modeled piece's signed distance grid (S_GRID; model.distance_grid): 8 floats (low corner, cell, points along x, y, z, pad),
// then the values, z fastest. `l` in the shape's frame. Past the grid the way back to it is added.
float grid_sdf(float* g, float3 l, out float3 nl)
{
    float3 lo = float3(g[0], g[1], g[2]);
    float cell = g[3];
    int3 m = int3(int(g[4]), int(g[5]), int(g[6]));
    float3 in_l = clamp(l, lo, lo + cell * float3(m - 1));
    float3 u = (in_l - lo) / cell;
    int3 i = clamp(int3(floor(u)), int3(0), m - 2);
    float3 t = u - float3(i);
    float* c = g + 8 + (i.x * m.y + i.y) * m.z + i.z;
    int X = m.y * m.z, Y = m.z;
    float c00 = lerp(c[0], c[1], t.z), c01 = lerp(c[Y], c[Y + 1], t.z);
    float c10 = lerp(c[X], c[X + 1], t.z), c11 = lerp(c[X + Y], c[X + Y + 1], t.z);
    float c0 = lerp(c00, c01, t.y), c1 = lerp(c10, c11, t.y);
    float3 grad = float3(c1 - c0, lerp(c01 - c00, c11 - c10, t.x),
                         lerp(lerp(c[1] - c[0], c[Y + 1] - c[Y], t.y), lerp(c[X + 1] - c[X], c[X + Y + 1] - c[X + Y], t.y), t.x));
    float len = length(grad);
    float3 past = l - in_l;
    float out_d = length(past);
    nl = (len > 1e-12 ? grad / len : float3(0.0)) + (out_d > 0.0 ? past / cell : float3(0.0));
    len = length(nl);
    nl = len > 1e-12 ? nl / len : float3(0.0, 0.0, 1.0);
    return lerp(c0, c1, t.x) + out_d;
}

float shape_sdf(Solid* s, float* sh, float3 p, out float3 n)
{
    int type = int(sh[0]);
    float3 c = float3(sh[1], sh[2], sh[3]);
    float4 q = float4(sh[4], sh[5], sh[6], sh[7]);
    float3 sz = float3(sh[8], sh[9], sh[10]);
    float3 l = qrot_inv(q, p - c);
    float d;
    float3 nl;
    if (type == S_PLANE)  // local +z up through c
    {
        d = l.z;
        nl = float3(0.0, 0.0, 1.0);
    }
    else if (type == S_SPHERE)
    {
        float len = length(l);
        d = len - sz.x;
        nl = len > 1e-12 ? l / len : float3(0.0, 0.0, 1.0);
    }
    else if (type == S_CAPSULE)  // along local z, radius sz.x, half height sz.y
    {
        float3 a = float3(0.0, 0.0, clamp(l.z, -sz.y, sz.y));
        float3 dd = l - a;
        float len = length(dd);
        d = len - sz.x;
        nl = len > 1e-12 ? dd / len : float3(1.0, 0.0, 0.0);
    }
    else if (type == S_GRID)
        d = grid_sdf(s.shape_grid + 16 * int(sh[20]), l, nl);
    else  // box, half extents sz
    {
        float3 qd = abs(l) - sz;
        float3 o = max(qd, float3(0.0));
        float out_d = length(o);
        float in_d = min(max(qd.x, max(qd.y, qd.z)), 0.0);
        d = out_d + in_d;
        if (out_d > 0.0)
            nl = o * sign(l) / out_d;
        else
        {
            nl = float3(0.0);
            if (qd.x >= qd.y && qd.x >= qd.z) nl.x = sign(l.x);
            else if (qd.y >= qd.z) nl.y = sign(l.y);
            else nl.z = sign(l.z);
        }
    }
    n = qrot(q, nl);
    return d;
}

float3 shape_vel(float* sh, float3 p)
{
    float3 c = float3(sh[1], sh[2], sh[3]);
    return float3(sh[11], sh[12], sh[13]) + cross(float3(sh[14], sh[15], sh[16]), p - c);
}

// how much further a shape has come since the start of the Newton step, per second of the substep
float3 shape_way(float* sh, float* sh0, float3 p) { return shape_vel(sh, p) - shape_vel(sh0, p); }

// A cloth vertex against one analytic collider: its own contact, plus its share of contact points along its edges
// (at 1/4, 1/2, 3/4). Vertex-only contact lets a thin bar (a buckle's, a few mm) slip between vertices a
// centimetre apart; the edge points catch it. Each endpoint takes its barycentric share of an edge point's force.
// An edge point counts only by how much deeper it is than both ends (weight ramping to 1 over half the contact
// radius, held fixed within the step like IPC's lagged friction): on flat contact the vertices already carry it,
// and counting it again would multiply the contact's stiffness several times over.
static const int EDGE_SAMPLES = 3;
float edge_t(int i) { return 0.25 * float(i + 1); }
float edge_weight(float dp, float dv, float du, float r) { return clamp((min(dv, du) - dp) / (0.5 * r), 0.0, 1.0); }

// The same for a cloth edge bent over a box's sharp edge, by where along it that lies: all of it in the middle half, nothing at an end,
// where the end's own contact holds it. Never by depth: pulled tight across the corner, both ends lie as near as the middle, so by depth
// it would weigh next to nothing until the edge had cut into the box, and then all at once. But an end inside the
// box (`dv`, `du`: how far out each is) is fastened there, as cloth tied to a bar's middle: that edge comes out of the box, not over it.
float corner_weight(float t, float dv, float du, float r)
{
    return clamp(4.0 * min(t, 1.0 - t), 0.0, 1.0) * clamp(1.0 + min(dv, du) / (0.5 * r), 0.0, 1.0);
}

// A cloth edge from `a` to `b` bent over one sharp edge of a box: `over`, the two faces that meet there (axis * 2 + side; -1: it is
// not). Then the push is square to both edges, not off one face. The points at fixed places along it can't tell: one just below the top
// is pushed off the side only, and cloth drawn over a square shoulder hangs there, stretched.
// Told by the two lines alone, whichever box edge the cloth's line clears best (or cuts least), and never by which faces its ends lie
// beside: an end that slides round the box's edge or dips a hair below a face would drop a contact that carries the cloth, take it
// up again on the way back, and throw the cloth a little faster each time. As it is, the contact ends where its place on the cloth
// reaches an end, and there it carries nothing any more (corner_weight).
int2 over_corner(float* sh, float3 a, float3 b)
{
    if (int(sh[0]) != S_BOX) return int2(-1);
    float3 c = float3(sh[1], sh[2], sh[3]), sz = float3(sh[8], sh[9], sh[10]);
    float4 q = float4(sh[4], sh[5], sh[6], sh[7]);
    float3 la = qrot_inv(q, a - c), way = qrot_inv(q, b - a);
    int2 found = int2(-1);
    float most = -1e9;
    for (int k = 0; k < 3; k++)  // the box's edges along axis k
    {
        int i = (k + 1) % 3, j = (k + 2) % 3;
        float2 m = float2(way[j], -way[i]);
        float len = length(m);
        if (len < 1e-9) continue;
        m /= len;
        float side = m.x * la[i] + m.y * la[j];
        float d = abs(side) - abs(m.x) * sz[i] - abs(m.y) * sz[j];
        if (d <= most) continue;
        // two ends outside the box can't have carried the cloth deeper past its edge than half the way between them, nor past its middle:
        // then only the line drawn on and on runs through the box, and the cloth itself may be metres away
        if (-d > min(0.5 * len, min(sz[i] / max(abs(m.x), 1e-9), sz[j] / max(abs(m.y), 1e-9)))) continue;
        bool turned = side < 0.0;
        if (turned) m = -m;
        int2 over = int2(2 * i + (m.x >= 0.0 ? 1 : 0), 2 * j + (m.y >= 0.0 ? 1 : 0));
        if ((turned != (m.x < 0.0)) != (m.y < 0.0)) over = over.yx;  // (corner_sdf's push points off the box for one order of the two)
        float t, along;
        float3 n;
        corner_sdf(sh, over, a, b, t, n, along);
        if (t <= 0.0 || t >= 1.0 || along >= 0.0) continue;
        if (along > d) continue;  // (a hair inside the top: out through that, not over the upright edge far to the side)
        most = d;
        found = over;
    }
    return found;
}

float3 face_of(int f)
{
    float3 n = float3(0.0);
    n[f / 2] = (f & 1) != 0 ? 1.0 : -1.0;
    return n;
}

// how far clear of the edge between the faces `over` the cloth edge is, where along it (`t`), the push `n`, and how far the place is
// past the end of the box's edge
float corner_sdf(float* sh, int2 over, float3 a, float3 b, out float t, out float3 n, out float along)
{
    float3 c = float3(sh[1], sh[2], sh[3]), sz = float3(sh[8], sh[9], sh[10]);
    float4 q = float4(sh[4], sh[5], sh[6], sh[7]);
    float3 la = qrot_inv(q, a - c), lb = qrot_inv(q, b - c), fi = face_of(over.x), fj = face_of(over.y);
    float2 to = float2(dot(abs(fi), sz), dot(abs(fj), sz));
    float2 pa = float2(dot(fi, la), dot(fj, la)) - to, way = float2(dot(fi, lb), dot(fj, lb)) - to - pa;  // across the box's edge, from it
    float len2 = max(dot(way, way), 1e-16);
    float2 m = float2(way.y, -way.x) / sqrt(len2);
    t = clamp(-dot(pa, way) / len2, 0.0, 1.0);
    int k = 3 - over.x / 2 - over.y / 2;
    along = abs(lerp(la[k], lb[k], t)) - sz[k];
    n = qrot(q, m.x * fi + m.y * fj);
    return dot(pa, m);
}

// A vertex held by a rigid piece never meets that piece's own shapes: it is part of it. Nor do the edges that lead out
// of the piece from there. Let go, it stays so until it has cleared the piece (sd_begin), or the overlap would throw both.
bool on_piece(Solid* s, int v, float* sh)
{
    int q = s.pin_of[v];
    return q < -1 && int(sh[19]) == (q <= LET_GO ? LET_GO - q : -q);
}

void shape_contact(Solid* s, int v, float3 x, float3 dx, float* sh, inout float3 f, inout float3x3 H)
{
    float r = keeps(s, v);
    float mu = sh[17] >= 0.0 ? sh[17] : s.mu;
    float3 n;
    float d = shape_sdf(s, sh, x, n);
    bool own = on_piece(s, v, sh);
    if (d < r && !own) contact_term(s, d, n, 1.0, dx - shape_vel(sh, x) * pc.h, r, mu, f, H);
    if (int(sh[0]) == S_PLANE) return;  // a plane never reaches between two vertices that are both clear of it
    for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
    {
        int e = s.vedge[j];
        int u = s.edge[2 * e] == v ? s.edge[2 * e + 1] : s.edge[2 * e];
        if (own || on_piece(s, u, sh)) continue;
        float3 xu = ld(s.x, u), dxu = xu - ld(s.xs, u);
        float3 nu;
        float dus = shape_sdf(s, sh, xu, nu);
        r = 0.5 * (keeps(s, v) + keeps(s, u));
        int2 over = over_corner(sh, x, xu);
        for (int i = 0; i < (over.x >= 0 ? 1 : EDGE_SAMPLES); i++)
        {
            float t = edge_t(i), dp, along;
            if (over.x >= 0) dp = corner_sdf(sh, over, x, xu, t, n, along);
            float3 p = (1.0 - t) * x + t * xu;
            if (over.x < 0) dp = shape_sdf(s, sh, p, n);
            if (dp >= r) continue;
            float w = over.x >= 0 ? corner_weight(t, d, dus, r) : edge_weight(dp, d, dus, r);
            if (w <= 0.0) continue;
            float3 df = float3(0.0);
            float3x3 dH = eye3(0.0);
            float3 du = (1.0 - t) * dx + t * dxu - shape_vel(sh, p) * pc.h;
            g_w = w;
            contact_term(s, dp, n, 1.0 - t, du, r, mu, df, dH);
            g_w = 1.0;
            f += w * df;
            H = H + w * dH;
        }
    }
}

// the same contact's energy, each edge point counted once (by the edge's lower vertex)
// (`sh0`: the same shape at the start of the Newton step; `moved` is told against the shape's own way since)
float shape_contact_energy(Solid* s, int v, float* X, float3 x, float3 dx, float* sh, float* sh0, float h)
{
    bool rides = int(sh[19]) >= 2;
    float r = keeps(s, v);
    float mu = (sh[17] >= 0.0 ? sh[17] : s.mu) * s.fric[v];
    float3 n;
    float e = 0.0;
    float d = shape_sdf(s, sh, x, n);
    bool own = on_piece(s, v, sh);
    float3 moved = x - ld(s.nx0, v);
    if (d < r && !own) e += pair_energy(s, d, n, dx - shape_vel(sh, x) * h, rides ? moved - shape_way(sh, sh0, x) * h : moved, r, mu);
    if (int(sh[0]) == S_PLANE) return e;
    for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
    {
        int ed = s.vedge[j];
        int u = s.edge[2 * ed] == v ? s.edge[2 * ed + 1] : s.edge[2 * ed];
        if (u < v || own || on_piece(s, u, sh)) continue;
        float3 xu = ld(X, u), dxu = xu - ld(s.xs, u), went = xu - ld(s.nx0, u);
        // the weight of the step's start, as in shape_contact: read at the trial, an edge point that slides past a corner of the body
        // starts to count at once, at a price no step can pay, and all the cloth stands still
        float3 v0 = ld(s.nx0, v), u0 = ld(s.nx0, u), n0;
        float dv0 = shape_sdf(s, sh0, v0, n0), du0 = shape_sdf(s, sh0, u0, n0);
        r = 0.5 * (keeps(s, v) + keeps(s, u));
        int2 over = over_corner(sh0, v0, u0);  // (so is the box's edge it is bent over)
        for (int i = 0; i < (over.x >= 0 ? 1 : EDGE_SAMPLES); i++)
        {
            float t = edge_t(i), t0 = t, dp, d0, along;
            if (over.x >= 0)
            {
                d0 = corner_sdf(sh0, over, v0, u0, t0, n0, along);
                dp = corner_sdf(sh, over, x, xu, t, n, along);
            }
            float3 p = (1.0 - t) * x + t * xu;
            if (over.x < 0)
            {
                d0 = shape_sdf(s, sh0, (1.0 - t) * v0 + t * u0, n0);
                dp = shape_sdf(s, sh, p, n);
            }
            if (dp < r)
                e += (over.x >= 0 ? corner_weight(t0, dv0, du0, r) : edge_weight(d0, dv0, du0, r)) * pair_energy(s, dp, n, (1.0 - t) * dx + t * dxu - shape_vel(sh, p) * h,
                                                               (1.0 - t) * moved + t * went - (rides ? shape_way(sh, sh0, p) * h : float3(0.0)), r, mu);
        }
    }
    return e;
}

// The place on a body nearest to a vertex, if it touches it or may have just gone in: as deep as the two came at each other within two
// substeps, and a centimetre at least. What lies deeper is cloth caught in a crease of the skin: nothing drives it out.
static const float IN_LOOK = 0.01;  // m; thin cloth looks 3 mm far on its own: a hem 6 mm in felt no push and stayed there
MeshPointHit body_hit(Solid* s, int v, float3 x, float r)
{
    float h = pc.h, own = max(r + s.query + 2.0 * h * length(ld(s.v, v)), IN_LOOK);
    MeshPointHit hit = mesh_query_point_sign_normal(*s.cmesh, x, own + 2.0 * h * s.cmesh_fast);
    if (hit.hit && hit.sign < 0.0)
    {
        int a = s.cmesh.indices[3 * hit.face], b = s.cmesh.indices[3 * hit.face + 1], c = s.cmesh.indices[3 * hit.face + 2];
        float w = 1.0 - hit.u - hit.v;
        float3 deep = hit.u * (x - cpt(s.cmesh, a)) + hit.v * (x - cpt(s.cmesh, b)) + w * (x - cpt(s.cmesh, c));
        float3 vel = hit.u * ld(s.cmesh_vel, a) + hit.v * ld(s.cmesh_vel, b) + w * ld(s.cmesh_vel, c);
        hit.hit = length(deep) < own + 2.0 * h * length(vel);
    }
    return hit;
}

// Friction needs the push between cloth and body. The contact is so stiff that a tenth of a micrometre of depth is a cloth
// vertex's whole weight: less than rounding a metre from the origin, or a solve not quite finished. So the push is read from
// what holds the vertex against the body, `f` on the way in (`first`: every other force on it is in), and the depth only
// says how it is shared out. Unless that asks for clearly more than the depth gives: then the vertex is not down yet.
static const float PUSH_BLUR = 1.0e-6;  // m of depth
void colliders(Solid* s, int v, float3 x, bool first, inout float3 f, inout float3x3 H)
{
    float r = keeps(s, v);
    float3 others = f;
    g_apart = s.planes != 0;
    g_fn = 0.0;
    g_ff = float3(0.0);
    g_fh = eye3(0.0);
    float3 dx = x - ld(s.xs, v);
    if (first && s.n_ride > 0) touch_clear(s, v);
    for (int k = 0; k < s.n_shape; k++)
    {
        int piece = int(s.shape[SHAPE * k + 19]) - 2;
        if (piece < 0 || !first) shape_contact(s, v, x, dx, s.shape + SHAPE * k, f, H);
        else
        {
            float3 df = float3(0.0), was = g_ff;
            float3x3 dH = eye3(0.0), wasH = g_fh;
            g_ff = float3(0.0);
            g_fh = eye3(0.0);
            shape_contact(s, v, x, dx, s.shape + SHAPE * k, df, dH);
            touch_add(s, v, piece, 0, df, dH);
            touch_add(s, v, piece, 9, g_ff, g_fh);
            f += df;
            H = H + dH;
            g_ff += was;
            g_fh = g_fh + wasH;
        }
    }
    if (s.n_part > 0) part_contact(s, v, x, dx, f, H);
    if (s.n_cmesh > 0)
    {
        MeshPointHit hit = body_hit(s, v, x, r);
        if (hit.hit)
        {
            int t = hit.face;
            int a = s.cmesh.indices[3 * t], b = s.cmesh.indices[3 * t + 1], c = s.cmesh.indices[3 * t + 2];
            float u = hit.u, w = hit.v;
            float3 pa = cpt(s.cmesh, a), pb = cpt(s.cmesh, b), pcc = cpt(s.cmesh, c);
            float3 dd = u * (x - pa) + w * (x - pb) + (1.0 - u - w) * (x - pcc);  // far from the origin x - (the point) is too coarse
            float dl = length(dd);
            float3 n = dl > 1e-12 ? dd / dl : float3(0.0, 0.0, 1.0);
            float sd = dl;
            if (hit.sign < 0.0) { n = -n; sd = -dl; }  // inside the body: push out along the outward normal
            float3 cv = u * ld(s.cmesh_vel, a) + w * ld(s.cmesh_vel, b) + (1.0 - u - w) * ld(s.cmesh_vel, c);
            if (sd < r)
            {
                g_skin = true;
                contact_term(s, sd, n, 1.0, dx - cv * pc.h, r, body_mu(s, a), f, H);
                g_skin = false;
            }
        }
    }
    if (!g_apart) return;
    g_apart = false;
    if (first)
    {
        float3 push = f - others;
        float l = length(push);
        float need = l > 0.0 ? max(0.0, -dot(others, push / l)) : 0.0;
        s.fric[v] = g_fn > 0.0 && !held(s, v) && need < g_fn + PUSH_BLUR * s.contact_k ? need / g_fn : 1.0;
    }
    f += s.fric[v] * g_ff;
    H = H + s.fric[v] * g_fh;
}

// The contact between a cloth vertex and a ridden piece belongs to both: the piece gets the opposite force, and in the matrix product
// their stiffness acts on how the two move against each other. Told only the push of the substep before, a light buckle under a
// belt's pull was a millimetre from where the cloth met it, and the belt's hole slid off its prong. Two pieces per vertex (a third
// pushes the cloth only): each piece + 1 (0 = none), then force and symmetric 3x3 stiffness, along the push and of the friction.
static const int TOUCH = 38;
static const int TOUCH_ONE = 19;
void touch_clear(Solid* s, int v) { s.touch[TOUCH * v] = 0.0; s.touch[TOUCH * v + TOUCH_ONE] = 0.0; }
void touch_add(Solid* s, int v, int piece, int at, float3 f, float3x3 H)
{
    if (all(f == float3(0.0)) && H[0][0] + H[1][1] + H[2][2] == 0.0) return;
    for (int k = 0; k < 2; k++)
    {
        float* t = s.touch + TOUCH * v + TOUCH_ONE * k;
        if (t[0] == 0.0)
        {
            t[0] = float(piece + 1);
            for (int i = 1; i < TOUCH_ONE; i++) t[i] = 0.0;
        }
        if (int(t[0]) != piece + 1) continue;
        float* q = t + (1 + at);
        q[0] += f.x; q[1] += f.y; q[2] += f.z;
        q[3] += H[0][0]; q[4] += H[0][1]; q[5] += H[0][2]; q[6] += H[1][1]; q[7] += H[1][2]; q[8] += H[2][2];
        return;
    }
}
bool touched(Solid* s, int v, int k, int piece, out float3 f, out float3x3 H)
{
    float* t = s.touch + TOUCH * v + TOUCH_ONE * k;
    f = float3(0.0);
    H = eye3(0.0);
    if (int(t[0]) != piece + 1) return false;
    float w = s.fric[v];
    float a[9];
    for (int i = 0; i < 9; i++) a[i] = t[1 + i] + w * t[10 + i];
    f = float3(a[0], a[1], a[2]);
    H = float3x3(a[3], a[4], a[5], a[4], a[6], a[7], a[5], a[7], a[8]);
    return true;
}

// vertex-triangle contact between p and triangle t; `o` = which side this vertex is: 3 = the point, 0..2 = corner
void vt_contact(Solid* s, int p, int t, int o, inout float3 f, inout float3x3 H)
{
    int a = s.tri[3 * t], b = s.tri[3 * t + 1], c = s.tri[3 * t + 2];
    float3 xp = ld(s.x, p), xa = ld(s.x, a), xb = ld(s.x, b), xc = ld(s.x, c);
    float2 bc = closest_point_to_triangle(xa, xb, xc, xp);
    float w0 = bc.x, w1 = bc.y, w2 = 1.0 - bc.x - bc.y;
    float3 cp = w0 * xa + w1 * xb + w2 * xc;
    float3 dd = xp - cp;
    float d = length(dd);
    float r = between(s, p, a);
    if (d >= r || d < 1e-12) return;
    float3 n = dd / d;
    float3 dup = xp - ld(s.xs, p);
    float3 dut = w0 * (xa - ld(s.xs, a)) + w1 * (xb - ld(s.xs, b)) + w2 * (xc - ld(s.xs, c));
    if (o == 3)
        contact_term(s, d, n, 1.0, dup - dut, r, s.mu, f, H);
    else
    {
        float wc = o == 0 ? w0 : (o == 1 ? w1 : w2);
        contact_term(s, d, -n, wc, dut - dup, r, s.mu, f, H);
    }
}

void ee_contact(Solid* s, int e1, int e2, int o, inout float3 f, inout float3x3 H)
{
    int a = s.edge[2 * e1], b = s.edge[2 * e1 + 1], c = s.edge[2 * e2], d2 = s.edge[2 * e2 + 1];
    float3 xa = ld(s.x, a), xb = ld(s.x, b), xc = ld(s.x, c), xd = ld(s.x, d2);
    float3 st3 = closest_point_edge_edge(xa, xb, xc, xd, 1e-12);
    float sa = st3.x, tc = st3.y;
    float3 p1 = xa + sa * (xb - xa), p2 = xc + tc * (xd - xc);
    float3 dd = p1 - p2;
    float d = length(dd);
    float r = between(s, a, c);
    if (d >= r || d < 1e-12) return;
    float3 n = dd / d;
    float wv = o == 0 ? 1.0 - sa : sa;
    float3 du1 = (1.0 - sa) * (xa - ld(s.xs, a)) + sa * (xb - ld(s.xs, b));
    float3 du2 = (1.0 - tc) * (xc - ld(s.xs, c)) + tc * (xd - ld(s.xs, d2));
    contact_term(s, d, n, wv, du1 - du2, r, s.mu, f, H);
}

// ------------------------------------------------------------------------------------------------------------
// kernels

static const float ALONG = 0.1;  // of a sheet's air drag that acts along it (the rest acts along its normal)

float3 air_slip(Solid* s, int v) { return float3(s.air[8 * v + 4], s.air[8 * v + 5], s.air[8 * v + 6]); }

// What `drag` takes too much along the sheet, given back: the drag itself is implicit and the same all ways, this part goes by
// the velocity and the normal at the substep's start, so it runs before sd_begin moves anything.
[shader("compute")][numthreads(64, 1, 1)]
void sd_air(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    float* a8 = s.air + 8 * v;
    a8[4] = 0.0; a8[5] = 0.0; a8[6] = 0.0;
    if (a8[3] <= 0.0 || !is_free(s, v)) return;
    float3 n = float3(0.0);
    for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
    {
        if ((s.vadj_kind[j] >> 2) != K_TRI) continue;
        int t = s.vadj[j];
        float3 a = ld(s.x, s.tri[3 * t]);
        n += cross(ld(s.x, s.tri[3 * t + 1]) - a, ld(s.x, s.tri[3 * t + 2]) - a);
    }
    float len = length(n);
    if (len < 1.0e-20) return;
    n /= len;
    float3 w = ld(s.v, v) - float3(a8[0], a8[1], a8[2]);
    float3 f = (1.0 - ALONG) * a8[3] * (w - dot(w, n) * n);
    a8[4] = f.x; a8[5] = f.y; a8[6] = f.z;
}

[shader("compute")][numthreads(64, 1, 1)]
void sd_begin(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x) + pc.off;
    if (int(tid.x) >= pc.count) return;
    Solid* s = pc.s;
    float h = pc.h;
    float3 x = ld(s.x, v);
    st(s.xs, v, x);
    if (s.pin_of[v] <= LET_GO)
    {
        bool clear = true;
        float3 n;
        for (int k = 0; k < s.n_shape; k++)
            if (on_piece(s, v, s.shape + SHAPE * k) && shape_sdf(s, s.shape + SHAPE * k, x, n) < keeps(s, v)) clear = false;
        if (clear) s.pin_of[v] = -1;
    }
    if (s.carry != 0)  // bounds are kept round the carried place, so flesh on a fast bone is not held back
    {
        float al1 = s.sub[4 * pc.sub], al0 = pc.sub > 0 ? s.sub[4 * (pc.sub - 1)] : 0.0;
        st(s.xd, v, is_free(s, v) ? x + (al1 - al0) * (ld(s.kin_b, v) - ld(s.kin_a, v)) : lerp(ld(s.kin_a, v), ld(s.kin_b, v), al1));
    }
    if (!is_free(s, v))
    {
        float al = s.sub[4 * pc.sub];
        float3 t = lerp(ld(s.kin_a, v), ld(s.kin_b, v), al);
        st(s.v, v, (t - x) / h);
        st(s.y, v, t);
        st(s.x, v, t);
        return;
    }
    float3 vel = ld(s.v, v);
    float3 g = gravity(s) * s.sub[4 * pc.sub + 1];
    float3 a = g + (ld(s.fext, v) + air_slip(s, v)) / s.mass[v];
    float3 yv = x + h * vel + h * h * a;
    st(s.y, v, yv);
    // adaptive initial guess (VBD sec. 3.6): the part of the pull, gravity and forces together, it was really falling with.
    // One of the two taken whole would lean the guess its way, and what the solve leaves unfinished would keep that lean
    float al = length(a);
    float3 init = x + h * vel;
    if (al > 1e-8) init += h * h * clamp(dot((vel - ld(s.vprev, v)) / h, a / al) / al, 0.0, 1.0) * a;
    st(s.vprev, v, vel);
    st(s.x, v, init);
}

// Flesh carried by two bones that swing past each other (thighs in a run) can end up inside the other's skin, and contact
// that only knows distances would hold it there. At the start of the substep the two are still apart, so that is where the
// way out is read: skin that faces skin stays on its own side of the line between them, each side giving half
// (SolidCore.part rounds). iter 0: the carried move goes to xc1 and xd back to the start, for the tree; 1: what each vertex
// has to give, into xc2; 2: give it; 3: xd is the carried place again.
static const float PART_REACH = 0.03;  // m: skin further away than this is not met in one substep
static const float PART_FACING = 0.7;  // cosine: both skins look at each other along the line between them
float3 skin_normal(Solid* s, float* at, int v)
{
    float3 n = 0.0;
    for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
    {
        if ((s.vadj_kind[j] >> 2) != K_TRI) continue;
        int t = s.vadj[j];
        float3 a = ld(at, s.tri[3 * t]);
        n += cross(ld(at, s.tri[3 * t + 1]) - a, ld(at, s.tri[3 * t + 2]) - a);
    }
    float l = length(n);
    return l > 1e-15 ? n / l : float3(0.0);
}

float3 part_give(Solid* s, int v)
{
    if (!is_free(s, v)) return 0.0;
    float3 nv = skin_normal(s, s.xs, v);
    if (dot(nv, nv) < 0.5) return 0.0;
    float3 x = ld(s.xs, v), mv = ld(s.xc1, v), give = 0.0;
    float best = PART_REACH;
    BvhQuery q = bvh_query_aabb(s.smesh.bvh, x - PART_REACH, x + PART_REACH);
    int t;
    while (q.next(t))
    {
        int a = s.tri[3 * t], b = s.tri[3 * t + 1], c = s.tri[3 * t + 2];
        if (shares(a, b, c, v) || rest_joined(s, v, a, b, c)) continue;
        float3 xa = ld(s.xs, a), xb = ld(s.xs, b), xc = ld(s.xs, c);
        float2 bc = closest_point_to_triangle(xa, xb, xc, x);
        float3 w = float3(bc.x, bc.y, 1.0 - bc.x - bc.y);
        float3 n = x - (w.x * xa + w.y * xb + w.z * xc);
        float d = length(n);
        if (d >= best || d < 1e-9) continue;
        n = n / d;
        float3 nt = cross(xb - xa, xc - xa);
        if (dot(n, nv) > -PART_FACING || dot(n, nt) < PART_FACING * length(nt)) continue;
        best = d;
        float3 mt = w.x * ld(s.xc1, a) + w.y * ld(s.xc1, b) + w.z * ld(s.xc1, c);
        give = 0.5 * max(min(d, between(s, v, a)) - (d + dot(mv - mt, n)), 0.0) * n;
    }
    return give;
}

[shader("compute")][numthreads(64, 1, 1)]
void sd_part(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    if (pc.iter == 0)
    {
        st(s.xc1, v, ld(s.xd, v) - ld(s.xs, v));
        st(s.xd, v, ld(s.xs, v));
    }
    else if (pc.iter == 1)
        st(s.xc2, v, part_give(s, v));
    else if (pc.iter == 2)
        st(s.xc1, v, ld(s.xc1, v) + ld(s.xc2, v));
    else
        st(s.xd, v, ld(s.xs, v) + ld(s.xc1, v));
}

// contact looked for again round where the solve has got to (SolidCore.redetect): new bounds from here on
// A body on the move goes on to where it is at the end of this substep. Moved in bigger jumps, a fast arm jumps through a sleeve.
[shader("compute")][numthreads(64, 1, 1)]
void sd_body_on(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v < pc.count) for (int c = 0; c < 3; c++) pc.s.cmesh.points[3 * v + c] += pc.h * pc.s.cmesh_vel[3 * v + c];
}

[shader("compute")][numthreads(64, 1, 1)]
void sd_recentre(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v < pc.count) st(pc.s.xd, v, ld(pc.iter == 1 ? pc.s.xs : pc.s.x, v));  // iter 1: back to the substep's start
}

// How far along dp vertex v may go from p0 (0..1) with planes (SolidCore.slide, and with rigid pieces in the solve), where p0 lies within what the last
// contact search (at xd) left free. OGC's ball stops a vertex in every direction at 0.45 of its gap, so two layers a
// fast hit has pressed to a hair's breadth can neither part nor move on together, while the body they are fastened to
// leaves without them. So a pair in the contact lists is kept apart by planes instead (Chen et al. 2026, "Divide and
// Truncate", arXiv 2604.15513): square to the line between the closest points, one for each side, 0.1 of the gap
// apart. A convex primitive lies wholly behind the plane through its closest point, so while every corner stays on its
// side the two cannot meet, and moving away or along is free. The ball holds for whatever is not in the lists.
static const float GAP_FLOOR = 2.0e-5;  // m: float positions near 1 m are good to 1e-7
// own, other: the pair's corners from the vertex's place at xd (nearby, so exact in float; a closest point worked out near
// 1 m is off by 0.1 um, which turns the plane between layers 10 um apart far enough for an edge's end to stand behind
// it). own_n, other_n: how many corners; gap: from the other's closest point to the own; face: a sharper direction
// where the pair has one (the triangle's normal, the edges' cross product), or 0.
float plane_limit(Solid* s, float3 own[3], int own_n, float3 other[3], int other_n, float3 gap, float3 face, float3 off, float3 dp)
{
    float d = length(gap);
    if (d < 1e-12) return 0.0;
    float3 n = gap / d;
    float l = length(face);
    if (l > 0.0)
    {
        face = face * ((dot(face, gap) < 0.0 ? -1.0 : 1.0) / l);
        if (dot(face, n) > 0.9) n = face;
    }
    float lo = 1e30, hi = -1e30;
    for (int i = 0; i < own_n; i++) lo = min(lo, dot(own[i], n));
    for (int i = 0; i < other_n; i++) hi = max(hi, dot(other[i], n));
    float free = lo - hi;
    if (free < 0.5 * d)  // no plane to be had between them: the ball, which needs none
    {
        float A = dot(dp, dp), B = dot(off, dp), r = s.gamma * d, C = min(dot(off, off) - r * r, 0.0);
        return A < 1e-20 ? 1.0 : clamp((sqrt(max(B * B - A * C, 0.0)) - B) / A, 0.0, 1.0);
    }
    float g = dot(dp, n);
    if (g >= 0.0) return 1.0;
    // several searches a substep may each take most of the gap: stop closing where rounding could finish the job
    float go = min(s.gamma * free, max(0.0, 0.5 * (free - GAP_FLOOR)));
    return clamp((dot(off, n) - lo + go) / -g, 0.0, 1.0);
}

// point p and triangle t, as seen from c0; tri_side: the vertex that moves is the triangle's
float tri_limit(Solid* s, int t, float3 p, float3 c0, bool tri_side, float3 off, float3 dp)
{
    float3 one[3], tri[3];
    for (int k = 0; k < 3; k++) { one[k] = p - c0; tri[k] = ld(s.xd, s.tri[3 * t + k]) - c0; }
    float2 bc = closest_point_to_triangle(tri[0] - one[0], tri[1] - one[0], tri[2] - one[0], float3(0.0));
    float w = 1.0 - bc.x - bc.y;
    float3 gap = -(bc.x * (tri[0] - one[0]) + bc.y * (tri[1] - one[0]) + w * (tri[2] - one[0]));
    float3 face = min(min(bc.x, bc.y), w) > 0.0 ? cross(tri[1] - tri[0], tri[2] - tri[0]) : float3(0.0);
    if (tri_side) return plane_limit(s, tri, 3, one, 1, -gap, face, off, dp);
    return plane_limit(s, one, 1, tri, 3, gap, face, off, dp);
}

// edges e (the moving vertex's) and f, as seen from c0
float edge_limit(Solid* s, int e, int f, float3 c0, float3 off, float3 dp)
{
    float3 a[3], b[3];
    for (int k = 0; k < 2; k++) { a[k] = ld(s.xd, s.edge[2 * e + k]) - c0; b[k] = ld(s.xd, s.edge[2 * f + k]) - c0; }
    a[2] = a[1];
    b[2] = b[1];
    float3 sc = closest_point_edge_edge(a[0], a[1], b[0], b[1], 1e-12);
    float3 u = a[1] - a[0], v = b[1] - b[0];
    float3 gap = (a[0] - b[0]) + sc.x * u - sc.y * v, face = cross(u, v);
    bool inside = min(sc.x, sc.y) > 0.0 && max(sc.x, sc.y) < 1.0;
    if (!inside || dot(face, face) < 1e-6 * dot(u, u) * dot(v, v)) face = float3(0.0);
    return plane_limit(s, a, 2, b, 2, gap, face, off, dp);
}

// The same for the first guess towards the bodies' boxes, balls and capsules: along them freely, towards them only by a share of the gap.
// Past the surface their push is so stiff that a guess a few millimetres inside holds joules, and what the solve leaves of that
// throws the cloth across the room. The solve's own steps are not cut short like this: one point held back bends the whole step off
// its way down, and the line search refuses it. All of them are convex, so whatever stays above the plane square to
// the shortest way out stays outside; over a box's edge both ends of the cloth's edge stand equally high above that plane.
// A piece that rides in the solve has moved on since xd: only its push holds it off. So does a modeled piece's (not convex).
static const float SHAPE_SHARE = 0.8;
float shape_way_free(float d, float3 n, float3 off, float3 dp)
{
    float g = dot(dp, n);
    if (d <= 0.0 || g >= 0.0) return 1.0;  // (already in: the push gets it out)
    return clamp((dot(off, n) + SHAPE_SHARE * d) / -g, 0.0, 1.0);
}

float shapes_way(Solid* s, int v, float3 c0, float3 off, float3 dp)
{
    float t = 1.0;
    for (int k = 0; k < s.n_shape; k++)
    {
        float* sh = s.shape + SHAPE * k;
        if (int(sh[0]) == S_GRID || int(sh[19]) >= 2 || on_piece(s, v, sh)) continue;
        float3 n;
        t = min(t, shape_way_free(shape_sdf(s, sh, c0, n), n, off, dp));
        if (int(sh[0]) != S_BOX) continue;
        for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
        {
            int e = s.vedge[j];
            float3 u = ld(s.xd, s.edge[2 * e] == v ? s.edge[2 * e + 1] : s.edge[2 * e]);
            int2 over = over_corner(sh, c0, u);
            if (over.x < 0) continue;
            float at, along;
            float d = corner_sdf(sh, over, c0, u, at, n, along);
            t = min(t, shape_way_free(d, n, off, dp));
        }
    }
    return t;
}

float free_share(Solid* s, int v, float3 p0, float3 dp, bool body)
{
    float A = dot(dp, dp);
    if (A < 1e-20) return 1.0;
    float3 c0 = ld(s.xd, v), off = p0 - c0;
    float bd = s.bound[v], t = 1.0;
    if (length(off + dp) > bd)
    {
        float B = dot(off, dp), C = min(dot(off, off) - bd * bd, 0.0);
        t = clamp((sqrt(max(B * B - A * C, 0.0)) - B) / A, 0.0, 1.0);
    }
    if (body && s.n_cmesh > 0)  // a body: along its surface freely, towards it only so far
    {
        float* w = s.body_way + 4 * v;
        float3 n = float3(w[0], w[1], w[2]);
        float g = dot(dp, n);
        if (g < 0.0) t = min(t, clamp((dot(off, n) + w[3]) / -g, 0.0, 1.0));
    }
    if (s_self(s) == 0) return t;
    for (int j = 0; j < s.vt_n[v]; j++) t = min(t, tri_limit(s, s.vt[s.lists * v + j], c0, c0, false, off, dp));
    for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
    {
        if ((s.vadj_kind[j] >> 2) != K_TRI) continue;
        int tr = s.vadj[j];
        for (int k = 0; k < s.tv_n[tr]; k++)
            t = min(t, tri_limit(s, tr, ld(s.xd, s.tv[s.lists * tr + k]), c0, true, off, dp));
    }
    for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
    {
        int e = s.vedge[j];
        for (int k = 0; k < s.ee_n[e]; k++) t = min(t, edge_limit(s, e, s.ee[s.lists * e + k], c0, off, dp));
    }
    return t;
}

// What is left of the step dp. Towards a body only the part into it is cut: cutting the whole step held a point that had got in
// where it was, while the hand it lay on moved away.
float3 free_way(Solid* s, int v, float3 p0, float3 dp)
{
    if (s.n_cmesh > 0)
    {
        float* w = s.body_way + 4 * v;
        float3 n = float3(w[0], w[1], w[2]);
        float g = dot(dp, n), most = min(-(dot(p0 - ld(s.xd, v), n) + w[3]), 0.0);
        if (g < most) dp += (most - g) * n;
    }
    return free_share(s, v, p0, dp, false) * dp;
}

// The way to the first guess with planes (SolidCore.advance), in several goes: a strap swinging along a garment
// at 2 m/s goes further in a substep than one contact search leaves free. iter 0 notes where inertia takes each
// vertex; iter 1, after each search round where it has got to, moves it on towards there as far as is free.
[shader("compute")][numthreads(64, 1, 1)]
void sd_advance(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    if (pc.iter == 0) { st(s.nx0, v, ld(s.x, v)); return; }
    if (!is_free(s, v) || held(s, v)) return;
    float3 c0 = ld(s.xd, v), off = ld(s.nx0, v) - c0;
    off = free_way(s, v, c0, off);
    if (s.n_shape > 0) off *= shapes_way(s, v, c0, float3(0.0), off);
    st(s.x, v, c0 + off);
}

// contact lists of vertex v (as a point) and its bound; resets the per-triangle and per-edge counts first
[shader("compute")][numthreads(64, 1, 1)]
void sd_reset_lists(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    if (i < s.n) { s.vt_n[i] = 0; s.bound_key[i] = float_key(1e30); if (s.carry == 0 && pc.iter == 0) st(s.xd, i, ld(s.xs, i)); }
    if (i < s.n_tri) s.tv_n[i] = 0;
    if (i < s.n_edge) s.ee_n[i] = 0;
}

float query_radius(Solid* s, int v)
{
    // reach of this vertex's search: the contact offset plus what it may move this substep (its speed), so a fast
    // vertex is never held back by a bound smaller than its step
    float sp = length(ld(s.v, v)) * pc.h;
    return 2.0 * s.radius + s.query + 3.0 * sp;
}

// what is outside the search is not seen, so a vertex goes no further than its share of what it has looked over. The search is a
// vertex's: a slow one does not see a fast triangle coming, which looks for itself then (sd_detect_tris).
bool is_fast(Solid* s, int v) { return 3.0 * length(ld(s.v, v)) * pc.h > 2.0 * s.radius + s.query; }

float looked_over(Solid* s, int v)
{
    if (s.planes == 0 || (s_self(s) == 0 && s.n_cmesh == 0)) return 1e30;
    return is_fast(s, v) ? query_radius(s, v) : 2.0 * s.radius + s.query;
}

void wanted(Solid* s, int count) { InterlockedMax(s.stat[0], uint(count)); }

// two vertices' things this close go on the contact lists
float listed(Solid* s, int a, int b) { return between(s, a, b) * (1.0 + 0.5 * s.query / s.radius); }

bool rest_near(Solid* s, int a, int b)
{
    if (s.rest_min <= 0.0) return false;
    float3 d = ld(s.rest, a) - ld(s.rest, b);
    return dot(d, d) < s.rest_min * s.rest_min;
}

// A point and what hangs on the point it is sewn to: the stitch draws them into one, as neighbours in one piece of cloth are. A push there
// held every seam a few millimetres open.
static const int MATES = 4;
bool sewn_to(Solid* s, int v, int a, int b, int c)
{
    for (int k = 0; k < MATES; k++)
    {
        int o = s.mate[MATES * v + k];
        if (o < 0) return false;
        if (o == a || o == b || o == c) return true;
    }
    return false;
}

// Cloth meshed finer than it is thick (the rim of a punched hole) lies closer to itself, flat and at rest, than two layers may
// come. That is no contact: a push there would never end, and it threw a leather belt off its buckle's prong.
bool rest_joined(Solid* s, int v, int a, int b, int c)
{
    if (sewn_to(s, v, a, b, c)) return true;
    if (rest_near(s, a, v)) return true;
    if (s.rest_flat <= 0.0) return false;
    float3 o = ld(s.rest, v), xa = ld(s.rest, a) - o, xb = ld(s.rest, b) - o, xc = ld(s.rest, c) - o;
    float2 w = closest_point_to_triangle(xa, xb, xc, float3(0.0));
    return length(w.x * xa + w.y * xb + (1.0 - w.x - w.y) * xc) < between(s, v, a);
}

bool rest_joined_edges(Solid* s, int a, int b, int c, int d)
{
    if (sewn_to(s, a, c, d, d) || sewn_to(s, b, c, d, d)) return true;
    if (rest_near(s, min(a, b), min(c, d))) return true;
    if (s.rest_flat <= 0.0) return false;
    float3 o = ld(s.rest, a), xb = ld(s.rest, b) - o, xc = ld(s.rest, c) - o, xd = ld(s.rest, d) - o;
    float3 w = closest_point_edge_edge(float3(0.0), xb, xc, xd, 1e-12);
    return length(w.x * xb - (xc + w.y * (xd - xc))) < between(s, a, c);
}

bool shares(int a, int b, int c, int p) { return p == a || p == b || p == c; }

[shader("compute")][numthreads(64, 1, 1)]
void sd_detect(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    float3 x = ld(s.xd, v);
    float best = looked_over(s, v);
    if (s.self_contact != 0 && s.n_tri > 0)
    {
        float R = query_radius(s, v);
        BvhQuery q = bvh_query_aabb(s.smesh.bvh, x - R, x + R);
        int t;
        int cnt = 0, want = 0;
        while (q.next(t))
        {
            int a = s.tri[3 * t], b = s.tri[3 * t + 1], c = s.tri[3 * t + 2];
            if (shares(a, b, c, v) || rest_joined(s, v, a, b, c)) continue;
            float3 xa = ld(s.xd, a), xb = ld(s.xd, b), xc = ld(s.xd, c);
            float2 bc = closest_point_to_triangle(xa, xb, xc, x);
            float d = length(x - (bc.x * xa + bc.y * xb + (1.0 - bc.x - bc.y) * xc));
            // listed by what these two keep: a thick garment in the scene must not fill the lists of a thin one
            bool planes = false, plane_t = false;  // listed on this side and the triangle's: free_way keeps them apart
            bool near = d < listed(s, v, a);
            if (near) want++;
            if (near && cnt < s.lists)
            {
                s.vt[s.lists * v + cnt] = t;
                cnt++;
                int slot;
                InterlockedAdd(s.tv_n[t], 1, slot);
                if (slot < s.lists) s.tv[s.lists * t + slot] = v;
                planes = s.planes != 0;
                plane_t = planes && slot < s.lists;
            }
            if (!planes) best = min(best, d);
            if (plane_t) continue;
            // the triangle's corners may not come closer than this either (OGC bounds are symmetric)
            Atomic<uint>* bk = (Atomic<uint>*)s.bound_key;
            atomic_min_f(bk + a, d);
            atomic_min_f(bk + b, d);
            atomic_min_f(bk + c, d);
        }
        s.vt_n[v] = cnt;
        if (want > s.lists) wanted(s, want);
    }
    if (s.n_cmesh > 0)  // a body collider: never step through it
    {
        float3 way = float3(0.0);
        MeshPointHit hit;
        if (s.planes != 0) hit = mesh_query_point_sign_normal(*s.cmesh, x, query_radius(s, v));
        else hit = mesh_query_point_no_sign(*s.cmesh, x, query_radius(s, v));
        if (hit.hit)
        {
            int t = hit.face;
            float3 pa = cpt(s.cmesh, s.cmesh.indices[3 * t]), pb = cpt(s.cmesh, s.cmesh.indices[3 * t + 1]);
            float3 pcc = cpt(s.cmesh, s.cmesh.indices[3 * t + 2]);
            float3 away = x - (hit.u * pa + hit.v * pb + (1.0 - hit.u - hit.v) * pcc);
            float d = length(away);
            // within the offset the contact energy holds it, not the bound; and a body that moves (a rising chest)
            // must be followable: the vertex may move as far as the body's surface does this substep, on top
            int ia = s.cmesh.indices[3 * t], ib = s.cmesh.indices[3 * t + 1], ic = s.cmesh.indices[3 * t + 2];
            float3 cv = hit.u * ld(s.cmesh_vel, ia) + hit.v * ld(s.cmesh_vel, ib) + (1.0 - hit.u - hit.v) * ld(s.cmesh_vel, ic);
            float follow = s.cmesh_glides != 0 ? 0.0 : length(cv) * pc.h;  // (a gliding body is where it ends up already)
            // along the surface it may slide further than towards it: a step as short as what the inside of the contact
            // still finds, should the body bend up in its way
            float reach = s.planes != 0 ? max(d, 2.0 * s.radius / max(s.gamma, 1e-3)) : max(d, keeps(s, v));
            best = min(best, reach + follow / max(s.gamma, 1e-3));
            if (d > 1e-12)
            {
                // several searches a substep: each may take part of the gap that is left, and nothing once it is inside
                way = hit.sign < 0.0 ? -away / d : away / d;
                s.body_way[4 * v + 3] = (hit.sign < 0.0 ? 0.0 : s.gamma * d) + follow;
            }
        }
        for (int c = 0; c < 3; c++) s.body_way[4 * v + c] = way[c];
    }
    atomic_min_f((Atomic<uint>*)s.bound_key + v, best);
}

[shader("compute")][numthreads(64, 1, 1)]
void sd_detect_tris(uint3 tid: SV_DispatchThreadID)
{
    int t = int(tid.x);
    if (t >= pc.count || s_self(pc.s) == 0) return;
    Solid* s = pc.s;
    int a = s.tri[3 * t], b = s.tri[3 * t + 1], c = s.tri[3 * t + 2];
    if (!is_fast(s, a) && !is_fast(s, b) && !is_fast(s, c)) return;
    float R = max(query_radius(s, a), max(query_radius(s, b), query_radius(s, c)));
    float3 xa = ld(s.xd, a), xb = ld(s.xd, b), xc = ld(s.xd, c);
    BvhQuery q = bvh_query_aabb(s.smesh.bvh, min(xa, min(xb, xc)) - R, max(xa, max(xb, xc)) + R);
    int o;
    float best = 1e30;
    while (q.next(o))
    {
        for (int k = 0; k < 3; k++)
        {
            int v = s.tri[3 * o + k];
            if (shares(a, b, c, v) || rest_joined(s, v, a, b, c)) continue;
            float3 x = ld(s.xd, v);
            float2 bc = closest_point_to_triangle(xa, xb, xc, x);
            float d = length(x - (bc.x * xa + bc.y * xb + (1.0 - bc.x - bc.y) * xc));
            if (d >= 2.0 * s.radius + s.query) best = min(best, d);  // nearer: the vertex has seen it (sd_detect)
        }
    }
    Atomic<uint>* bk = (Atomic<uint>*)s.bound_key;
    atomic_min_f(bk + a, best);
    atomic_min_f(bk + b, best);
    atomic_min_f(bk + c, best);
}

[shader("compute")][numthreads(64, 1, 1)]
void sd_detect_edges(uint3 tid: SV_DispatchThreadID)
{
    int e = int(tid.x);
    if (e >= pc.count || s_self(pc.s) == 0) return;
    Solid* s = pc.s;
    int a = s.edge[2 * e], b = s.edge[2 * e + 1];
    float3 xa = ld(s.xd, a), xb = ld(s.xd, b);
    float R = max(query_radius(s, a), query_radius(s, b));
    BvhQuery q = bvh_query_aabb(s.smesh.bvh, min(xa, xb) - R, max(xa, xb) + R);
    int t;
    int cnt = 0, want = 0;
    float best = 1e30;
    while (q.next(t))
    {
        for (int k = 0; k < 3; k++)
        {
            int c = s.tri[3 * t + k], d2 = s.tri[3 * t + (k + 1) % 3];
            if (c == a || c == b || d2 == a || d2 == b || rest_joined_edges(s, a, b, c, d2)) continue;
            // each unique edge once: the edge list stores (min, max) pairs; find e2 by its vertices later
            int lo = min(c, d2), hi = max(c, d2);
            float3 sc = closest_point_edge_edge(xa, xb, ld(s.xd, lo), ld(s.xd, hi), 1e-12);
            float3 p1 = xa + sc.x * (xb - xa), p2 = ld(s.xd, lo) + sc.y * (ld(s.xd, hi) - ld(s.xd, lo));
            float d = length(p1 - p2);
            bool planes = false;  // listed: free_way keeps them apart
            bool near = d < listed(s, a, c);
            if (near && cnt >= s.lists) want++;
            if (near && cnt < s.lists)
            {
                // find the edge id of (lo, hi) in lo's edge list
                int id = -1;
                for (int j = s.vedge_ptr[lo]; j < s.vedge_ptr[lo + 1]; j++)
                {
                    int ej = s.vedge[j];
                    if (s.edge[2 * ej] == lo && s.edge[2 * ej + 1] == hi) id = ej;
                }
                bool dup = false;
                for (int j = 0; j < cnt; j++) dup = dup || s.ee[s.lists * e + j] == id;
                if (id >= 0 && !dup) { s.ee[s.lists * e + cnt] = id; cnt++; }
                planes = s.planes != 0 && id >= 0;
            }
            if (!planes) best = min(best, d);
        }
    }
    s.ee_n[e] = cnt;
    if (want > 0) wanted(s, cnt + want);
    Atomic<uint>* bk = (Atomic<uint>*)s.bound_key;
    atomic_min_f(bk + a, best);
    atomic_min_f(bk + b, best);
}

int s_self(Solid* s) { return s.self_contact != 0 && s.n_tri > 0 ? 1 : 0; }

// sort each list (the triangles' lists fill in thread order) so sums run in one order on every GPU; then bounds
[shader("compute")][numthreads(64, 1, 1)]
void sd_sort(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    if (i < s.n_tri)
    {
        if (s.tv_n[i] > s.lists) wanted(s, s.tv_n[i]);
        int n = min(s.tv_n[i], s.lists);
        s.tv_n[i] = n;
        for (int a = 1; a < n; a++)
        {
            int key = s.tv[s.lists * i + a];
            int b = a - 1;
            while (b >= 0 && s.tv[s.lists * i + b] > key) { s.tv[s.lists * i + b + 1] = s.tv[s.lists * i + b]; b--; }
            s.tv[s.lists * i + b + 1] = key;
        }
    }
    if (i < s.n)
    {
        float d = key_float(s.bound_key[i]);
        // OGC: a vertex moves at most gamma x the distance to the nearest primitive it could meet
        float b = s.gamma * d;
        s.bound[i] = b;
        if (s.planes != 0) return;  // sd_advance does what follows, once the lists are sorted
        // the initial guess (inertia) obeys the bound too
        float3 c0 = ld(s.xd, i);
        float3 off = ld(s.x, i) - c0;
        float ol = length(off);
        if (ol > b && is_free(s, i))
            st(s.x, i, c0 + off * (b / ol));
    }
}

// every energy of vertex v at the current positions: force f (minus the gradient) and its 3x3 block H
void accum(Solid* s, int v, out float3 f, out float3x3 H)
{
    float h = pc.h;
    float m = s.mass[v];
    float3 x = ld(s.x, v);
    float mh2 = m / (h * h);
    f = mh2 * (ld(s.y, v) - x);
    H = eye3(mh2);
    for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
    {
        int e = s.vadj[j];
        int kind = s.vadj_kind[j] >> 2, o = s.vadj_kind[j] & 3;
        if (kind == K_TRI) membrane(s, e, o, h, f, H);
        else if (kind == K_HINGE) bending(s, e, o, h, f, H);
        else if (kind == K_TET) tetra(s, e, o, h, f, H);
        else if (kind == K_SPRING) spring(s, e, o, f, H);
    }
    if (s_self(s) != 0)
    {
        for (int j = 0; j < s.vt_n[v]; j++) vt_contact(s, v, s.vt[s.lists * v + j], 3, f, H);
        for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
        {
            if ((s.vadj_kind[j] >> 2) != K_TRI) continue;
            int t = s.vadj[j], o = s.vadj_kind[j] & 3;
            for (int k = 0; k < s.tv_n[t]; k++) vt_contact(s, s.tv[s.lists * t + k], t, o, f, H);
        }
        for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
        {
            int e = s.vedge[j];
            int o = s.edge[2 * e] == v ? 0 : 1;
            for (int k = 0; k < s.ee_n[e]; k++) ee_contact(s, e, s.ee[s.lists * e + k], o, f, H);
        }
    }
    float c = s.drag[v] + (s.grid_dx > 0.0 ? s.grid_drag * m : 0.0);
    if (c > 0.0)  // drag towards the air / coupled fluid's velocity (implicit: its Hessian joins the block)
    {
        float3 u = s.grid_dx > 0.0 ? grid_sample(s, x) : float3(0.0);
        float3 vel = (x - ld(s.xs, v)) / h;
        f += c * (u - vel);
        H = H + eye3(c / h);
    }
    g_hd = eye3(0.0);
    pin(s, v, f, g_hd);
    colliders(s, v, x, true, f, g_hd);
    H = H + g_hd;
}

float3x3 inverse3(float3x3 Hm, float det)
{
    float3x3 A = float3x3(Hm[1][1] * Hm[2][2] - Hm[1][2] * Hm[2][1], Hm[0][2] * Hm[2][1] - Hm[0][1] * Hm[2][2],
                          Hm[0][1] * Hm[1][2] - Hm[0][2] * Hm[1][1], Hm[1][2] * Hm[2][0] - Hm[1][0] * Hm[2][2],
                          Hm[0][0] * Hm[2][2] - Hm[0][2] * Hm[2][0], Hm[0][2] * Hm[1][0] - Hm[0][0] * Hm[1][2],
                          Hm[1][0] * Hm[2][1] - Hm[1][1] * Hm[2][0], Hm[0][1] * Hm[2][0] - Hm[0][0] * Hm[2][1],
                          Hm[0][0] * Hm[1][1] - Hm[0][1] * Hm[1][0]);
    return A * (1.0 / det);
}

// coupling grid: node velocities at origin + i * dx (trilinear)
float3 grid_node(Solid* s, int3 c)
{
    c = clamp(c, int3(0), grid_dims(s) - 1);
    int i = (c.z * grid_dims(s).y + c.y) * grid_dims(s).x + c.x;
    return ld(s.grid_v, i);
}

float3 grid_sample(Solid* s, float3 x)
{
    float3 g = (x - grid_origin(s)) / s.grid_dx;
    int3 b = int3(floor(g));
    float3 fr = g - float3(b);
    float3 out_v = float3(0.0);
    for (int k = 0; k < 8; k++)
    {
        int3 o = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y) * (o.z == 1 ? fr.z : 1.0 - fr.z);
        out_v += w * grid_node(s, b + o);
    }
    return out_v;
}

// AVBD duals after each iteration: hard springs and pins (lambda += rho C, rho ramps by beta |C|)
[shader("compute")][numthreads(64, 1, 1)]
void sd_duals(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    int nsp = pc.off;  // springs first, then pins
    if (i < nsp)
    {
        if (s.spring_p[4 * i + 3] < 0.5) return;
        int a = s.spring[2 * i], b = s.spring[2 * i + 1];
        float C = length(ld(s.x, a) - ld(s.x, b)) - s.spring_p[4 * i];
        float rho = s.spring_d[2 * i + 1];
        s.spring_d[2 * i] = s.spring_d[2 * i] + rho * C;
        s.spring_d[2 * i + 1] = min(rho + s.avbd_beta * abs(C), s.rho_max);
        return;
    }
    int q = i - nsp;
    float* p = s.pin_p + 8 * q;
    if (p[3] > 0.0) return;
    int v = int(p[4]);
    float3 C = ld(s.x, v) - float3(p[0], p[1], p[2]);
    float rho = s.pin_d[4 * q + 3];
    s.pin_d[4 * q] += rho * C.x;
    s.pin_d[4 * q + 1] += rho * C.y;
    s.pin_d[4 * q + 2] += rho * C.z;
    s.pin_d[4 * q + 3] = min(rho + s.avbd_beta * length(C), s.rho_max);
}

// AVBD warm start at the start of a substep: lambda *= alpha gamma, rho *= gamma (floored at the element's own
// material stiffness guess, so stiff seams start stiff)
[shader("compute")][numthreads(64, 1, 1)]
void sd_duals_begin(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    int nsp = pc.off;
    float ag = s.avbd_alpha * s.avbd_gamma;
    if (i < nsp)
    {
        if (s.spring_p[4 * i + 3] < 0.5) return;
        s.spring_d[2 * i] *= ag;
        s.spring_d[2 * i + 1] = max(s.spring_d[2 * i + 1] * s.avbd_gamma, s.spring_p[4 * i + 1]);
        return;
    }
    int q = i - nsp;
    if (s.pin_p[8 * q + 3] > 0.0) return;
    s.pin_d[4 * q] *= ag;
    s.pin_d[4 * q + 1] *= ag;
    s.pin_d[4 * q + 2] *= ag;
    s.pin_d[4 * q + 3] = max(s.pin_d[4 * q + 3] * s.avbd_gamma, s.pin_p[8 * q + 5]);
}

// end of substep: velocity, and the momentum the drag moved goes back into the coupled grid (same weights)
[shader("compute")][numthreads(64, 1, 1)]
void sd_end(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    float h = pc.h;
    float3 x = ld(s.x, v);
    if (!is_free(s, v)) return;
    float3 vel = (x - ld(s.xs, v)) / h;
    st(s.v, v, vel);
    if (s.grid_dx > 0.0 && s.grid_drag > 0.0)
    {
        float3 u = grid_sample(s, x);
        float3 imp = -s.grid_drag * s.mass[v] * (u - vel) * h;  // what the fluid gets: minus what the cloth got
        float3 g = (x - grid_origin(s)) / s.grid_dx;
        int3 b = int3(floor(g));
        float3 fr = g - float3(b);
        for (int k = 0; k < 8; k++)
        {
            int3 o = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
            float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y) * (o.z == 1 ? fr.z : 1.0 - fr.z);
            int3 c = clamp(b + o, int3(0), grid_dims(s) - 1);
            int i = (c.z * grid_dims(s).y + c.y) * grid_dims(s).x + c.x;
            Atomic<int64_t>* a = (Atomic<int64_t>*)(s.grid_imp + 3 * i);
            atomic_add_fixed(a, w * imp.x, s.gx_scale);
            atomic_add_fixed(a + 1, w * imp.y, s.gx_scale);
            atomic_add_fixed(a + 2, w * imp.z, s.gx_scale);
        }
    }
}

// end of substep: metal that gave keeps its new shape (iter 0: triangles, 1: folds)
[shader("compute")][numthreads(64, 1, 1)]
void sd_yield(uint3 tid: SV_DispatchThreadID)
{
    int e = int(tid.x);
    if (e >= pc.count) return;
    Solid* s = pc.s;
    if (pc.iter == 0)
    {
        float* q = s.tri_m + 4 * e;
        if (q[0] <= 0.0) return;
        float* p = s.tri_p + 8 * e;
        float3 x0 = ld(s.x, s.tri[3 * e]);
        float3 x01 = ld(s.x, s.tri[3 * e + 1]) - x0, x02 = ld(s.x, s.tri[3 * e + 2]) - x0;
        Metal m = metal_at(p, q, x01 * p[0] + x02 * p[2], x01 * p[1] + x02 * p[3]);
        if (m.flow <= 0.0) return;
        // the rest shape moves so that what stretch is left gives just the stress it holds
        float mu = p[5], lm = p[6], det = 4.0 * mu * (mu + lm);
        float2 el = 1.0 + float2((2.0 * mu + lm) * m.t.x - lm * m.t.y, (2.0 * mu + lm) * m.t.y - lm * m.t.x) / det;
        float2 g = el / m.s;
        float a = g.x * m.v.x * m.v.x + g.y * m.v.y * m.v.y, b = (g.x - g.y) * m.v.x * m.v.y;
        float c = g.x * m.v.y * m.v.y + g.y * m.v.x * m.v.x;
        float4 D = float4(p[0], p[1], p[2], p[3]);
        p[0] = D.x * a + D.y * b;
        p[1] = D.x * b + D.y * c;
        p[2] = D.z * a + D.w * b;
        p[3] = D.z * b + D.w * c;
        q[2] += m.flow;
        return;
    }
    float* q = s.hinge_q + 6 * e;
    if (q[4] > 0.0 || q[2] <= 0.0 || s.hinge[4 * e] < 0 || s.hinge[4 * e + 1] < 0) return;
    float* p = s.hinge_p + 4 * e;
    bool ok;
    float d = hinge_angle(ld(s.x, s.hinge[4 * e]), ld(s.x, s.hinge[4 * e + 1]), ld(s.x, s.hinge[4 * e + 2]), ld(s.x, s.hinge[4 * e + 3]), ok) - p[0];
    d -= 6.283185307179586 * round(d / 6.283185307179586);
    float past = abs(d) - q[1];
    if (!ok || past <= 0.0) return;
    p[0] += q[0] * past * sign(d);
    q[1] += (1.0 - q[0]) * past;
    q[3] += q[0] * past;
}

// reactions on analytic colliders: the contact force each vertex felt, given back to the shape (equal, opposite)
// what one vertex gives back to a body of another solver is capped at the contact's linear-penalty force at full
// depth (k r, x2): a vertex squeezed between that body and something fixed (a crate landing on cloth on the floor)
// sits deep in the barrier, and handing that barrier force to a lagged rigid solver would fling the body. The cloth
// itself still feels the full barrier; the body's own contacts (its solver's floor) carry the rest of the load.
float3 react_cap(Solid* s, int v, float3 f)
{
    float fm = 2.0 * s.contact_k * keeps(s, v);
    float l = length(f);
    return l > fm ? f * (fm / l) : f;
}

[shader("compute")][numthreads(64, 1, 1)]
void sd_react(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    if (!is_free(s, v)) return;
    float3 x = ld(s.x, v);
    float3 dx = x - ld(s.xs, v);
    // each collider's own contact force at the end of the step, and their sum
    float tot = 0.0;
    for (int k = 0; k < s.n_shape; k++)
    {
        float3 f = float3(0.0);
        float3x3 H = eye3(0.0);
        shape_contact(s, v, x, dx, s.shape + SHAPE * k, f, H);
        tot += length(f);
    }
    if (s.n_part > 0)  // field parts take their share too, given to no one
    {
        float3 f = float3(0.0);
        float3x3 H = eye3(0.0);
        part_contact(s, v, x, dx, f, H);
        tot += length(f);
    }
    float3 fm = float3(0.0);
    MeshPointHit hit;
    hit.hit = false;
    float u = 0.0, w = 0.0;
    int ia = 0, ib = 0, ic = 0;
    if (s.n_cmesh > 0)
    {
        float r = keeps(s, v);
        hit = body_hit(s, v, x, r);
        if (hit.hit)
        {
            int t = hit.face;
            ia = s.cmesh.indices[3 * t]; ib = s.cmesh.indices[3 * t + 1]; ic = s.cmesh.indices[3 * t + 2];
            u = hit.u; w = hit.v;
            float3 dd = u * (x - cpt(s.cmesh, ia)) + w * (x - cpt(s.cmesh, ib)) + (1.0 - u - w) * (x - cpt(s.cmesh, ic));
            float dl = length(dd);
            float3 n = dl > 1e-12 ? dd / dl : float3(0.0, 0.0, 1.0);
            float sd = dl;
            if (hit.sign < 0.0) { n = -n; sd = -dl; }
            if (sd < r)
            {
                float3 cv = u * ld(s.cmesh_vel, ia) + w * ld(s.cmesh_vel, ib) + (1.0 - u - w) * ld(s.cmesh_vel, ic);
                float3x3 H = eye3(0.0);
                g_skin = true;
                contact_term(s, sd, n, 1.0, dx - cv * pc.h, r, body_mu(s, ia), fm, H);
                g_skin = false;
            }
            else hit.hit = false;
        }
    }
    tot += length(fm);
    if (tot <= 0.0) return;
    // What the colliders really gave this vertex: the force that balances everything else on it this step
    // (inertia, elasticity, pins, drag, self contact: f_all - f_colliders). At convergence it is the contact force
    // itself; when the step stopped short (a fast hit truncated by the conservative bound) the barrier force at the
    // end point can be far larger than what changed the vertex's momentum, and only this keeps momentum balanced.
    float3 fall;
    float3x3 Hall;
    accum(s, v, fall, Hall);
    float3 fcol = float3(0.0);
    float3x3 Hcol = eye3(0.0);
    colliders(s, v, x, false, fcol, Hcol);
    // a held vertex is not in balance by itself (its piece carries the rest): it gives back the contact force alone
    float3 feff = held(s, v) ? fcol : fcol - fall;
    for (int k = 0; k < s.n_shape; k++)
    {
        float* sh = s.shape + SHAPE * k;
        if (sh[18] < 0.0) continue;  // not a body of another solver: nothing to give back to
        float3 f = float3(0.0);
        float3x3 H = eye3(0.0);
        shape_contact(s, v, x, dx, sh, f, H);
        if (length(f) <= 0.0) continue;
        f = react_cap(s, v, feff * (length(f) / tot));
        float3 c = float3(sh[1], sh[2], sh[3]);
        float3 tq = cross(x - c, -f);
        Atomic<int64_t>* a = (Atomic<int64_t>*)(s.react_fx + 6 * k);
        atomic_add_fixed(a, -f.x * pc.h, s.fx_scale);
        atomic_add_fixed(a + 1, -f.y * pc.h, s.fx_scale);
        atomic_add_fixed(a + 2, -f.z * pc.h, s.fx_scale);
        atomic_add_fixed(a + 3, tq.x * pc.h, s.fx_scale);
        atomic_add_fixed(a + 4, tq.y * pc.h, s.fx_scale);
        atomic_add_fixed(a + 5, tq.z * pc.h, s.fx_scale);
        // per vertex too (this thread owns v): where the push acts, so a light piece's solve can hold it implicitly
        float* rv = s.react_v + 4 * v;
        rv[0] -= f.x * pc.h;
        rv[1] -= f.y * pc.h;
        rv[2] -= f.z * pc.h;
        rv[3] = float(k + 1);
    }
    if (hit.hit)  // the body under the cloth: what the cloth pressed on it, onto the triangle's corners
    {
        float3 f = feff * (length(fm) / tot);
        float wts[3] = { u, w, 1.0 - u - w };
        int ids[3] = { ia, ib, ic };
        for (int c = 0; c < 3; c++)
        {
            Atomic<int64_t>* a = (Atomic<int64_t>*)(s.cmesh_imp + 3 * ids[c]);
            atomic_add_fixed(a, -wts[c] * f.x * pc.h, s.fx_scale);
            atomic_add_fixed(a + 1, -wts[c] * f.y * pc.h, s.fx_scale);
            atomic_add_fixed(a + 2, -wts[c] * f.z * pc.h, s.fx_scale);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Global Newton step (projected Gauss-Newton Hessian, preconditioned CG): the "accurate" mode. VBD's local sweeps
// converge slowly when stretch stiffness dwarfs mass / h^2 (every fabric at cloth resolution); one PCG solve
// per Newton iteration spreads a stretch across the whole sheet at once. Same energies as the sweeps (A's
// products are built from the same Jacobians), block-Jacobi preconditioner = each vertex's VBD block, OGC
// truncation of every vertex's step. Sums are per-group trees then one fixed-order pass: bit-identical reruns.

static int co_col = -1;  // >= 0: not the search direction but this column of the coarse level's P (nt_co_rows)
float3 co_column(Solid* s, int v);
float3 pv(Solid* s, int i) { return co_col < 0 ? ld(s.np, i) : co_column(s, i); }

// (A p) for vertex v, the elastic and contact parts (inertia, drag, pins and colliders are diagonal: in Ap_diag)
float3 Ap_elastic(Solid* s, int v)
{
    float h = pc.h;
    float3 out_v = float3(0.0);
    for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
    {
        int e = s.vadj[j];
        int kind = s.vadj_kind[j] >> 2, o = s.vadj_kind[j] & 3;
        if (kind == K_TRI)
        {
            int ids[3] = { s.tri[3 * e], s.tri[3 * e + 1], s.tri[3 * e + 2] };
            float* p = s.tri_p + 8 * e;
            float D00 = p[0], D01 = p[1], D10 = p[2], D11 = p[3], area = p[4], mu = p[5], lm = p[6], damp = p[7];
            float3 x0 = ld(s.x, ids[0]);
            float3 x01 = ld(s.x, ids[1]) - x0, x02 = ld(s.x, ids[2]) - x0;
            float3 f0 = x01 * D00 + x02 * D10, f1 = x01 * D01 + x02 * D11;
            float3 av = cross(f0, f1);
            float Js = sqrt(max(dot(av, av), 1e-20));
            float3 nrm = av / Js;
            float3 g0 = cross(f1, nrm), g1 = cross(nrm, f0);
            float lnh = lm + mu;
            float d0[3] = { -(D00 + D10), D00, D10 };
            float d1[3] = { -(D01 + D11), D01, D11 };
            float3 sF0 = float3(0.0), sF1 = float3(0.0);
            float sJ = 0.0, sc00 = 0.0, sc01 = 0.0, sc11 = 0.0;
            for (int c = 0; c < 3; c++)
            {
                float3 q = pv(s, ids[c]);
                sF0 += d0[c] * q;
                sF1 += d1[c] * q;
                sJ += dot(g0 * d0[c] + g1 * d1[c], q);
                sc00 += dot(2.0 * d0[c] * f0, q);
                sc01 += dot(d0[c] * f1 + d1[c] * f0, q);
                sc11 += dot(2.0 * d1[c] * f1, q);
            }
            // the membrane's F-Hessian, PSD-projected per Newton step (nt_tri), applied to dF = (sF0, sF1)
            float* hf = s.tri_h + 21 * e;
            float dF[6] = { sF0.x, sF0.y, sF0.z, sF1.x, sF1.y, sF1.z };
            float3 y0 = float3(0.0), y1 = float3(0.0);
            for (int i = 0; i < 3; i++)
                for (int jj = 0; jj < 6; jj++)
                {
                    y0[i] += hf[sym6(i, jj)] * dF[jj];
                    y1[i] += hf[sym6(i + 3, jj)] * dF[jj];
                }
            float3 r = d0[o] * y0 + d1[o] * y1;
            if (damp > 0.0)
                r += damp / h * (sc00 * 2.0 * d0[o] * f0 + 2.0 * sc01 * (d0[o] * f1 + d1[o] * f0) + sc11 * 2.0 * d1[o] * f1);
            out_v += area * r;
        }
        else if (kind == K_HINGE)
        {
            int i0 = s.hinge[4 * e], i1 = s.hinge[4 * e + 1], i2 = s.hinge[4 * e + 2], i3 = s.hinge[4 * e + 3];
            if (i0 < 0 || i1 < 0) continue;
            float* qk = s.hinge_q + 6 * e;
            if (qk[4] > 0.0)
            {
                float3 sq = qk[0] * pv(s, i0) + qk[1] * pv(s, i1) + qk[2] * pv(s, i2) + qk[3] * pv(s, i3);
                out_v += qk[4] * (1.0 + qk[5] / h) * qk[o] * sq;
                continue;
            }
            float* hp = s.hinge_p + 4 * e;
            float3 x0 = ld(s.x, i0), x1 = ld(s.x, i1), x2 = ld(s.x, i2), x3 = ld(s.x, i3);
            float3 x02 = x2 - x0, x03 = x3 - x0, x13 = x3 - x1, x12 = x2 - x1, ev = x3 - x2;
            float3 n1 = cross(x02, x03), n2 = cross(x13, x12);
            float n1l = length(n1), n2l = length(n2), el = length(ev);
            float aeps = 1e-2 * el * el;
            if (el < 1e-6 || n1l < aeps || n2l < aeps) continue;
            float3 a = n1 / n1l, bb = n2 / n2l, eh = ev / el;
            float sn = dot(cross(a, bb), eh), cs = dot(a, bb);
            float3 dth[4];
            dth[0] = dtheta(a, bb, eh, dnhat(n1l, a, skew(ev)), eye3(0.0), sn, cs);
            dth[1] = dtheta(a, bb, eh, eye3(0.0), dnhat(n2l, bb, -skew(ev)), sn, cs);
            dth[2] = dtheta(a, bb, eh, dnhat(n1l, a, -skew(x03)), dnhat(n2l, bb, skew(x13)), sn, cs);
            dth[3] = dtheta(a, bb, eh, dnhat(n1l, a, skew(x02)), dnhat(n2l, bb, -skew(x12)), sn, cs);
            int hid[4] = { i0, i1, i2, i3 };
            float st_ = 0.0;
            for (int c = 0; c < 4; c++) st_ += dot(dth[c], pv(s, hid[c]));
            float k = hp[2] * hp[1], en;
            if (qk[0] > 0.0) fold_moment(qk, atan2(sn, cs) - hp[0], k, en);
            k += hp[3] * hp[1] / h;
            out_v += k * dth[o] * st_;
        }
        else if (kind == K_TET)
        {
            int tid4[4] = { s.tet[4 * e], s.tet[4 * e + 1], s.tet[4 * e + 2], s.tet[4 * e + 3] };
            float* tp = s.tet_p + 13 * e;
            float3x3 Dm = float3x3(tp[0], tp[1], tp[2], tp[3], tp[4], tp[5], tp[6], tp[7], tp[8]);
            float vol = tp[9], mu = tp[10], lm = tp[11];
            float3 x0 = ld(s.x, tid4[0]);
            float3 c0 = ld(s.x, tid4[1]) - x0, c1 = ld(s.x, tid4[2]) - x0, c2 = ld(s.x, tid4[3]) - x0;
            float3x3 F = mul(float3x3(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z), Dm);
            float3x3 cof = cofactor(F);
            float3 mrow[4];
            mrow[1] = float3(Dm[0][0], Dm[0][1], Dm[0][2]);
            mrow[2] = float3(Dm[1][0], Dm[1][1], Dm[1][2]);
            mrow[3] = float3(Dm[2][0], Dm[2][1], Dm[2][2]);
            mrow[0] = -(mrow[1] + mrow[2] + mrow[3]);
            float3x3 dF = eye3(0.0);
            float cdot = 0.0;
            for (int c = 0; c < 4; c++)
            {
                float3 q = pv(s, tid4[c]);
                dF = dF + outer(q, mrow[c]);
                cdot += dot(q, mul(cof, mrow[c]));
            }
            out_v += vol * (mu * mul(dF, mrow[o]) + (lm + mu) * mul(cof, mrow[o]) * cdot);
            float* fq = s.tet_f + 8 * e;
            if (has_fibre(fq))
            {
                float3 d = float3(fq[0], fq[1], fq[2]);
                float3 Fd = mul(F, d), dFd = mul(dF, d);
                float l = max(length(Fd), 1e-6), T, K, W;
                fibre_law(s, fq, l, T, K, W);
                float3 n = Fd / l;
                float along = dot(n, dFd);
                out_v += vol * dot(mrow[o], d) * (K * along * n + T / l * (dFd - along * n));
            }
        }
        else if (kind == K_SPRING)
        {
            int a = s.spring[2 * e], b = s.spring[2 * e + 1];
            float* sp = s.spring_p + 4 * e;
            float3 d = ld(s.x, a) - ld(s.x, b);
            float L = max(length(d), 1e-9);
            float3 u = d / L;
            float stiff = sp[3] > 0.5 ? s.spring_d[2 * e + 1] : sp[1];
            float lam = sp[3] > 0.5 ? s.spring_d[2 * e] : 0.0;
            float fn = stiff * (L - sp[0]) + lam;
            float3 q = pv(s, a) - pv(s, b);
            float3 r = (stiff + sp[2] / h) * u * dot(u, q) + max(fn, 0.0) / L * (q - u * dot(u, q));
            out_v += o == 0 ? r : -r;
        }
    }
    if (s_self(s) != 0)  // contact pairs: d2E g g^T with barycentric weights, friction on the tangent plane
    {
        for (int j = 0; j < s.vt_n[v]; j++) out_v += Ap_vt(s, v, s.vt[s.lists * v + j], 3);
        for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
        {
            if ((s.vadj_kind[j] >> 2) != K_TRI) continue;
            int t = s.vadj[j], o = s.vadj_kind[j] & 3;
            for (int k = 0; k < s.tv_n[t]; k++) out_v += Ap_vt(s, s.tv[s.lists * t + k], t, o);
        }
        for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
        {
            int e = s.vedge[j];
            int o = s.edge[2 * e] == v ? 0 : 1;
            for (int k = 0; k < s.ee_n[e]; k++) out_v += Ap_ee(s, e, s.ee[s.lists * e + k], o);
        }
    }
    return out_v;
}

float contact_d2(Solid* s, float d, float r, float wsum_n, out float fn)
{
    float dE, d2E;
    contact_norm(d, r, s.contact_k, dE, d2E);
    fn = -dE;
    return d2E + s.contact_kd / pc.h;
}

float3 Ap_pair(Solid* s, float d, float3 n, float wts[4], int ids[4], int o, float r)
{
    float fn;
    float k = contact_d2(s, d, r, 1.0, fn);
    float sn = 0.0;
    float3 st3 = float3(0.0);
    for (int c = 0; c < 4; c++)
    {
        float3 q = pv(s, ids[c]);
        sn += wts[c] * dot(n, q);
        st3 += wts[c] * q;
    }
    float3 res = k * wts[o] * n * sn;
    float fsc = s.sub[4 * pc.sub + 2];
    if (s.mu * fsc > 0.0 && fn > 0.0)  // friction at its largest slope (1 / eps): the tangent plane
    {
        float c = s.mu * fsc * fn / s.eps_u;
        res += c * wts[o] * (st3 - n * dot(n, st3));
    }
    return res;
}

float3 Ap_vt(Solid* s, int p, int t, int o)
{
    int a = s.tri[3 * t], b = s.tri[3 * t + 1], c = s.tri[3 * t + 2];
    float3 xp = ld(s.x, p), xa = ld(s.x, a), xb = ld(s.x, b), xc = ld(s.x, c);
    float2 bc = closest_point_to_triangle(xa, xb, xc, xp);
    float w0 = bc.x, w1 = bc.y, w2 = 1.0 - bc.x - bc.y;
    float3 dd = xp - (w0 * xa + w1 * xb + w2 * xc);
    float d = length(dd);
    float r = between(s, p, a);
    if (d >= r || d < 1e-12) return float3(0.0);
    float wts[4] = { -w0, -w1, -w2, 1.0 };
    int ids[4] = { a, b, c, p };
    return Ap_pair(s, d, dd / d, wts, ids, o, r);
}

float3 Ap_ee(Solid* s, int e1, int e2, int o)
{
    int a = s.edge[2 * e1], b = s.edge[2 * e1 + 1], c = s.edge[2 * e2], d2 = s.edge[2 * e2 + 1];
    float3 xa = ld(s.x, a), xb = ld(s.x, b), xc = ld(s.x, c), xd = ld(s.x, d2);
    float3 st3 = closest_point_edge_edge(xa, xb, xc, xd, 1e-12);
    float3 dd = (xa + st3.x * (xb - xa)) - (xc + st3.y * (xd - xc));
    float d = length(dd);
    float r = between(s, a, c);
    if (d >= r || d < 1e-12) return float3(0.0);
    float wts[4] = { 1.0 - st3.x, st3.x, -(1.0 - st3.y), -st3.y };
    int ids[4] = { a, b, c, d2 };
    return Ap_pair(s, d, dd / d, wts, ids, o, r);
}

groupshared float g_red[64];

// deterministic dot product: tree in the group, the group's sum to partial[group]
void reduce_store(Solid* s, uint gi, uint gid, float val)
{
    g_red[gi] = val;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 32; w > 0; w >>= 1)
    {
        if (gi < w) g_red[gi] += g_red[gi + w];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) s.partial[gid] = g_red[0];
}

float3x3 minv_of(Solid* s, int v)
{
    float* q = s.minv + 9 * v;
    return float3x3(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]);
}

// gradient and preconditioner at the current iterate; r = f, dx = 0, z = M^-1 r, p = z; partial r.z
// the stable neo-Hookean membrane's Hessian with respect to F = [f0 f1] (6x6), applied to dF
void memb_hf(float3 f0, float3 f1, float mu, float lm, float3 a0, float3 a1, out float3 r0, out float3 r1)
{
    float3 av = cross(f0, f1);
    float Js = sqrt(max(dot(av, av), 1e-20));
    float3 nrm = av / Js;
    float3 g0 = cross(f1, nrm), g1 = cross(nrm, f0);
    float lnh = lm + mu;
    float sv = lnh * (Js - (1.0 + mu / (sign(lnh) * max(abs(lnh), 1e-6))));
    float3 dap = cross(a0, f1) + cross(f0, a1);
    float3 dpp = dap - nrm * dot(nrm, dap);
    float gd = dot(g0, a0) + dot(g1, a1);
    r0 = mu * a0 + lnh * g0 * gd + sv * (cross(f1, dpp) + cross(a1, av)) / Js;
    r1 = mu * a1 + lnh * g1 * gd + sv * (cross(dpp, f0) + cross(av, a0)) / Js;
}

int sym6(int i, int j) { int a = min(i, j), b = max(i, j); return a * 6 - a * (a - 1) / 2 + (b - a); }

// per triangle, once per Newton step: build the 6x6 F-Hessian, project it to PSD (Jacobi eigen, negative
// eigenvalues to 0, as projected Newton / IPC do) and store it, so the CG only ever sees a convex model
[shader("compute")][numthreads(64, 1, 1)]
void nt_tri(uint3 tid: SV_DispatchThreadID)
{
    int e = int(tid.x);
    Solid* s = pc.s;
    if (e >= s.n_tri) return;
    float* p = s.tri_p + 8 * e;
    int i0 = s.tri[3 * e], i1 = s.tri[3 * e + 1], i2 = s.tri[3 * e + 2];
    float3 x0 = ld(s.x, i0), x01 = ld(s.x, i1) - x0, x02 = ld(s.x, i2) - x0;
    float3 f0 = x01 * p[0] + x02 * p[2], f1 = x01 * p[1] + x02 * p[3];
    float2 lv;
    float3 lu;
    float ll, lT;
    bool lock = locked(s.tri_lock + 2 * e, f0, f1, lv, lu, ll, lT);
    if (s.tri_m[4 * e] > 0.0)  // convex as it is built
    {
        Metal m = metal_at(p, s.tri_m + 4 * e, f0, f1);
        float* mh = s.tri_h + 21 * e;
        for (int c = 0; c < 6; c++)
        {
            float3 a0 = float3(0.0), a1 = float3(0.0), r0, r1;
            if (c < 3) a0[c] = 1.0; else a1[c - 3] = 1.0;
            metal_hf(m, a0, a1, r0, r1);
            for (int r = 0; r <= c; r++) mh[sym6(r, c)] = r < 3 ? r0[r] : r1[r - 3];
        }
        return;
    }
    float A[6][6];
    float V[6][6];
    for (int c = 0; c < 6; c++)
    {
        float3 a0 = float3(0.0), a1 = float3(0.0);
        if (c < 3) a0[c] = 1.0; else a1[c - 3] = 1.0;
        float3 r0, r1;
        memb_hf(f0, f1, p[5], p[6], a0, a1, r0, r1);
        if (lock)
        {
            float3 w = lv.x * a0 + lv.y * a1, on = dot(lu, w) * lu;
            float3 g = s.tri_lock[2 * e + 1] * on + lT / ll * (w - on);
            r0 += lv.x * g;
            r1 += lv.y * g;
        }
        for (int r = 0; r < 3; r++) { A[r][c] = r0[r]; A[r + 3][c] = r1[r]; }
    }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) V[i][j] = i == j ? 1.0 : 0.0;
    for (int i = 0; i < 6; i++)
        for (int j = i + 1; j < 6; j++) { float m = 0.5 * (A[i][j] + A[j][i]); A[i][j] = m; A[j][i] = m; }
    float scale = 0.0;
    for (int i = 0; i < 6; i++) scale = max(scale, abs(A[i][i]));
    for (int sweep = 0; sweep < 10; sweep++)
    {
        float off = 0.0;
        for (int i = 0; i < 6; i++)
            for (int j = i + 1; j < 6; j++) off += A[i][j] * A[i][j];
        if (off <= 1e-14 * scale * scale) break;
        for (int pp = 0; pp < 5; pp++)
            for (int q = pp + 1; q < 6; q++)
            {
                float apq = A[pp][q];
                if (abs(apq) <= 1e-12 * scale) continue;
                float th = (A[q][q] - A[pp][pp]) / (2.0 * apq);
                float t = sign(th) / (abs(th) + sqrt(th * th + 1.0));
                if (th == 0.0) t = 1.0;
                float cs = 1.0 / sqrt(t * t + 1.0), sn = t * cs;
                for (int k = 0; k < 6; k++)
                {
                    float akp = A[k][pp], akq = A[k][q];
                    A[k][pp] = cs * akp - sn * akq;
                    A[k][q] = sn * akp + cs * akq;
                }
                for (int k = 0; k < 6; k++)
                {
                    float apk = A[pp][k], aqk = A[q][k];
                    A[pp][k] = cs * apk - sn * aqk;
                    A[q][k] = sn * apk + cs * aqk;
                }
                for (int k = 0; k < 6; k++)
                {
                    float vkp = V[k][pp], vkq = V[k][q];
                    V[k][pp] = cs * vkp - sn * vkq;
                    V[k][q] = sn * vkp + cs * vkq;
                }
            }
    }
    float* out = s.tri_h + 21 * e;
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++)
        {
            float acc = 0.0;
            for (int k = 0; k < 6; k++) acc += V[i][k] * max(A[k][k], 0.0) * V[j][k];
            out[sym6(i, j)] = acc;
        }
}

[shader("compute")][numthreads(64, 1, 1)]
void nt_grad(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int v = int(tid.x);
    Solid* s = pc.s;
    float val = 0.0;
    if (v < pc.count)
    {
        float3 f = float3(0.0);
        float3x3 Mi = eye3(0.0);
        if (is_free(s, v))
        {
            float3x3 H;
            accum(s, v, f, H);
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) s.body_h[9 * v + 3 * a + b] = g_hd[a][b];
            float det = determinant(H);
            if (s.n_stitch > 0 && s.st_of[v] >= 0)
                for (int a = 0; a < 3; a++) st(s.st_h + 9 * s.st_of[v], a, H[a]);
            Mi = held(s, v) ? H : (abs(det) > 1e-30 ? inverse3(H, det) : eye3(0.0));  // held: its piece takes H
        }
        else if (s.n_ride > 0)  // cloth held in the world still carries the piece that lies on it
        {
            float3 none = float3(0.0);
            float3x3 Hn = eye3(0.0);
            colliders(s, v, ld(s.x, v), true, none, Hn);
            s.fric[v] = 1.0;
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) s.minv[9 * v + 3 * a + b] = Mi[a][b];
        st(s.nr, v, f);
        float3 z = mul(Mi, f);
        st(s.nz, v, z);
        st(s.np, v, z);
        st(s.ndx, v, float3(0.0));
        val = held(s, v) ? 0.0 : dot(f, z);
    }
    reduce_store(s, gi, gid.x, val);
}

static const int GO = 24;  // (SolidCore._go)

// set 0: what a round of the linear solve dispatches, 1: a trial of the line search. on: at full size, or not at all
void go(Solid* s, int set, bool on)
{
    for (int i = 0; i < 3 * GO; i++) s.go[3 * GO * set + i] = on ? s.go[6 * GO + i] : 0;
}

// one thread: the fixed-order sum of the partials, then the scalar step (op in pc.iter)
[shader("compute")][numthreads(1, 1, 1)]
void nt_sum(uint3 tid: SV_DispatchThreadID)
{
    Solid* s = pc.s;
    int groups = (s.n + 63) / 64;
    float t = 0.0;
    for (int g = 0; g < groups; g++) t += s.partial[g];
    int op = pc.iter;
    if (op != 5) for (int b = 0; b < s.n_ride; b++) t += s.rb[RB * upto(b, s.n_ride) + RB_DOT];  // (nt_left looks at the cloth alone)
    if (op == 0)                                                            // r.z at the start, CG running
    {
        s.scal[0] = t; s.scal[5] = t; s.scal[10] = 0.0;
        s.scal[4] = t * pc.h * pc.h < s.done ? 1.0 : 0.0;
        go(s, 0, s.scal[4] < 0.5);
    }
    else if (op == 1)                                                       // alpha = rz / pAp, Steihaug stop
    {
        s.scal[3] = t;
        bool first = s.scal[10] < 0.5;
        s.scal[10] = 1.0;
        bool neg = !(t > 1e-30);
        bool stop = s.scal[4] > 0.5 || neg || s.scal[0] <= 1e-12 * s.scal[5];
        if (stop && first && neg && s.scal[4] < 0.5)
        {
            // negative curvature on the first direction: take the preconditioned gradient step (the
            // block-Newton step) and let the line search shorten it, rather than not moving at all
            s.scal[4] = 0.75;
            s.scal[1] = 1.0;
            s.scal[11] = s.scal[11] + 1.0;
        }
        else
        {
            if (stop) { s.scal[4] = 1.0; go(s, 0, false); }
            s.scal[13] = s.scal[13] + (stop ? 0.0 : 1.0);                   // rounds taken so far
            s.scal[1] = stop ? 0.0 : s.scal[0] / t;
        }
    }
    else if (op == 2)
    {
        float rz = s.scal[0];
        s.scal[2] = (rz > 1e-30 && s.scal[4] < 0.5) ? t / rz : 0.0;        // beta
        if (s.scal[4] < 0.5) { s.scal[0] = t; s.scal[6] = t; }
        if (s.scal[4] > 0.5 || t * pc.h * pc.h < s.done) { s.scal[4] = 1.0; go(s, 0, false); }  // near enough, or the one gradient step is taken
    }
    else if (op == 3) { s.scal[7] = 0.0; s.scal[9] = 0.0; go(s, 1, true); }                // line search starts
    else if (op == 5) s.scal[12] = sqrt(max(t, 0.0) / float(max(s.n, 1)));  // what the rounds left (nt_left), in metres
    else if (op == 4)                                                       // a trial: accept the first that decreases
    {
        s.scal[8] = t;
        if (s.scal[9] < 0.5 && t <= 0.0) { s.scal[9] = 1.0; go(s, 1, false); }
    }
}

// row v of A times p, where nothing rides; q: p at v
float3 Ap_row(Solid* s, int v, float3 q)
{
    float h = pc.h;
    float m = s.mass[v];
    float diag = m / (h * h) + s.drag[v] / h + (s.grid_dx > 0.0 ? s.grid_drag * m / h : 0.0);
    float3 a = diag * q + Ap_elastic(s, v);
    // pins and colliders act on this vertex alone: their 3x3 blocks, the same ones accum() builds
    float* hb = s.body_h + 9 * v;
    return a + float3(dot(float3(hb[0], hb[1], hb[2]), q), dot(float3(hb[3], hb[4], hb[5]), q), dot(float3(hb[6], hb[7], hb[8]), q));
}

// Ap and partial p.Ap
[shader("compute")][numthreads(64, 1, 1)]
void nt_matvec(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int v = int(tid.x);
    Solid* s = pc.s;
    float val = 0.0;
    if (v < pc.count)
    {
        float3 q = pv(s, v);
        float3 a = float3(0.0);
        if (is_free(s, v))
        {
            a = Ap_row(s, v, q);
            for (int k = 0; k < (s.n_ride > 0 ? 2 : 0); k++)  // but a ridden piece moves too
            {
                int piece = int(s.touch[TOUCH * v + TOUCH_ONE * k]) - 1;
                float3 f;
                float3x3 H;
                if (piece < 0 || !touched(s, v, k, piece, f, H)) continue;
                float* b = s.rb + RB * piece;
                a -= mul(H, rb_move(b, RB_P, ld(s.x, v) - ld3(b + RB_C)));
            }
        }
        st(s.nap, v, a);
        val = held(s, v) ? 0.0 : dot(q, a);  // held: in its piece's own product
    }
    reduce_store(s, gi, gid.x, val);
}

// dx += alpha p; r -= alpha Ap; z = M^-1 r; partial r.z
[shader("compute")][numthreads(64, 1, 1)]
void nt_update(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int v = int(tid.x);
    Solid* s = pc.s;
    float val = 0.0;
    if (v < pc.count)
    {
        float al = s.scal[1];
        if (s.scal[4] > 0.9) al = 0.0;
        st(s.ndx, v, ld(s.ndx, v) + al * pv(s, v));
        float3 r = ld(s.nr, v) - al * ld(s.nap, v);
        st(s.nr, v, r);
        float3 z = mul(minv_of(s, v), r);
        st(s.nz, v, z);
        val = dot(r, z);
    }
    reduce_store(s, gi, gid.x, val);
}

// How far each vertex would still move under the push the rounds left on it. Told apart from r.z on purpose: that one is weighed
// with the coarse matrix, and an old matrix hides just the error it causes.
[shader("compute")][numthreads(64, 1, 1)]
void nt_left(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int v = int(tid.x);
    Solid* s = pc.s;
    float val = 0.0;
    if (v < pc.count && is_free(s, v) && !held(s, v))
    {
        float3 z = mul(minv_of(s, v), ld(s.nr, v));
        val = dot(z, z);
    }
    reduce_store(s, gi, gid.x, val);
}

[shader("compute")][numthreads(64, 1, 1)]
void nt_dir(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    if (s.scal[4] > 0.5) return;
    st(s.np, v, ld(s.nz, v) + s.scal[2] * pv(s, v));
}

// The coarse level: a few nodes spread over each piece of cloth, every vertex blended from the 4 nearest. Next to M^-1 r, which only
// passes a push on from neighbour to neighbour, z gets P C^-1 P^T r: whole areas moved at once, C = P^T A P. Without it a
// released strap needs over 100 rounds before it swings as fast as it should, with it under 10. A preconditioner only: it changes
// how soon the solve settles, not what on, so C may be a little old (SolidCore._coarse_matrix).
bool co_on(Solid* s, int v) { return is_free(s, v) && s.pin_of[v] < 0 && !held(s, v); }

groupshared float3 g_co[64];

// one group per node: P^T r into co_r
[shader("compute")][numthreads(64, 1, 1)]
void nt_co_sum(uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    Solid* s = pc.s;
    int k = int(gid.x);
    float3 t = 0.0;
    if (k < pc.count)
        for (int j = s.co_ptr[k] + int(gi); j < s.co_ptr[k + 1]; j += 64)
        {
            int e = s.co_list[j], v = e >> 2;
            if (co_on(s, v)) t += s.co_vw[e] * ld(s.nr, v);
        }
    g_co[gi] = t;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 32; w > 0; w >>= 1)
    {
        if (gi < w) g_co[gi] += g_co[gi + w];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0 && k < pc.count) st(s.co_r, k, g_co[0]);
}

[shader("compute")][numthreads(64, 1, 1)]
void nt_co_solve(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    float* row = s.co_inv + pc.count * i;
    float t = 0.0;
    for (int j = 0; j < pc.count; j++) t += row[j] * s.co_r[upto(j, pc.count)];
    s.co_z[i] = t;
}

// Stitched points. A stitch is far stiffer than the cloth: with a 3x3 block for each point alone, moving one asks for the other to
// follow in the next round, and the seams alone took twice the rounds. So points that are stitched together (up to four, where seams
// meet) are solved together, by the inverse of their whole block. Nothing but the stitches ties them here; a preconditioner only.
static const int STITCH = 4;  // (core.STITCH)

bool st_on(Solid* s, int v) { return v >= 0 && is_free(s, v) && !held(s, v); }

[shader("compute")][numthreads(16, 1, 1)]
void nt_stitch(uint3 tid: SV_DispatchThreadID)
{
    int g = int(tid.x);
    if (g >= pc.count) return;
    Solid* s = pc.s;
    static const int N = 3 * STITCH;
    float A[N][N];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) A[i][j] = i == j ? 1.0 : 0.0;
    for (int i = 0; i < STITCH; i++)
    {
        int v = s.st_v[STITCH * g + i];
        if (!st_on(s, v)) continue;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) A[3 * i + a][3 * i + b] = s.st_h[9 * (STITCH * g + i) + 3 * a + b];
        for (int k = s.vadj_ptr[v]; k < s.vadj_ptr[v + 1]; k++)
        {
            if ((s.vadj_kind[k] >> 2) != K_SPRING || (s.vadj_kind[k] & 3) != 0) continue;  // each once, from its first end
            int e = s.vadj[k], w = s.spring[2 * e + 1], o = s.st_of[w];
            if (o < 0 || o / STITCH != g || !st_on(s, w)) continue;
            float* sp = s.spring_p + 4 * e;
            float3 d = ld(s.x, v) - ld(s.x, w);
            float L = max(length(d), 1e-9);
            float3 u = d / L;
            float stiff = sp[3] > 0.5 ? s.spring_d[2 * e + 1] : sp[1];
            float fn = stiff * (L - sp[0]) + (sp[3] > 0.5 ? s.spring_d[2 * e] : 0.0);
            float3x3 K = (stiff + sp[2] / pc.h) * outer(u, u) + max(fn, 0.0) / L * (eye3(1.0) - outer(u, u));
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                {
                    A[3 * i + a][3 * (o % STITCH) + b] -= K[a][b];
                    A[3 * (o % STITCH) + b][3 * i + a] -= K[a][b];
                }
        }
    }
    // the inverse by Gauss-Jordan in place: fine without swapping rows while it is positive, and else each point stands alone
    bool good = true;
    for (int k = 0; k < N && good; k++)
    {
        float piv = A[k][k];
        good = piv > 1e-20;
        if (!good) break;
        A[k][k] = 1.0;
        for (int j = 0; j < N; j++) A[k][j] /= piv;
        for (int i = 0; i < N; i++)
        {
            if (i == k) continue;
            float f = A[i][k];
            A[i][k] = 0.0;
            for (int j = 0; j < N; j++) A[i][j] -= f * A[k][j];
        }
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
        {
            float a = 0.5 * (A[i][j] + A[j][i]);
            if (!good)
            {
                int v = s.st_v[STITCH * g + i / 3];
                a = i / 3 == j / 3 && v >= 0 ? s.minv[9 * v + 3 * (i % 3) + j % 3] : 0.0;
            }
            s.st_inv[N * N * g + N * i + j] = a;
        }
}

// M^-1 r at v
float3 st_solve(Solid* s, int v)
{
    int o = s.n_stitch > 0 ? s.st_of[v] : -1;
    if (o < 0 || !st_on(s, v)) return ld(s.nz, v);
    int g = o / STITCH, i = o % STITCH;
    float3 z = 0.0;
    for (int j = 0; j < STITCH; j++)
    {
        int w = s.st_v[STITCH * g + j];
        if (!st_on(s, w)) continue;
        float3 r = ld(s.nr, w);
        for (int a = 0; a < 3; a++) z[a] += dot(ld(s.st_inv + 3 * STITCH * (3 * STITCH * g + 3 * i + a), j), r);
    }
    return z;
}

// z += P co_z and the partial r.z again. iter 0: at the start, where p = z; 1: in the loop
[shader("compute")][numthreads(64, 1, 1)]
void nt_co_add(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int v = int(tid.x);
    Solid* s = pc.s;
    float val = 0.0;
    if (v < pc.count)
    {
        float3 z = st_solve(s, v);
        if (co_on(s, v))
            for (int q = 0; q < 4; q++)
                if (s.co_vi[4 * v + q] >= 0) z += s.co_vw[4 * v + q] * ld(s.co_z, s.co_vi[4 * v + q]);
        st(s.nz, v, z);
        if (pc.iter == 0) st(s.np, v, z);
        val = pc.iter == 0 && held(s, v) ? 0.0 : dot(ld(s.nr, v), z);
    }
    reduce_store(s, gi, gid.x, val);
}

// The coarse matrix C = P^T A P, many columns in one go: they need nothing from each other, and a card works through a hundred
// thousand rows as fast as through a few thousand. ``off``: the first column, ``iter``: how many.
float3 co_column(Solid* s, int v)
{
    float3 p = 0.0;
    if (co_on(s, v))
        for (int q = 0; q < 4; q++)
            if (s.co_vi[4 * v + q] == co_col / 3) p[co_col % 3] = s.co_vw[4 * v + q];
    return p;
}

// A P: thread = vertex + count * column. The pieces that ride along stand still here
[shader("compute")][numthreads(64, 1, 1)]
void nt_co_rows(uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    uint i = group_flat(gid) * 64 + gi;
    if (i >= uint(pc.count) * uint(pc.iter)) return;
    Solid* s = pc.s;
    int v = int(i % uint(pc.count));
    co_col = pc.off + int(i / uint(pc.count));
    st(s.co_ap, int(i), co_on(s, v) ? Ap_row(s, v, co_column(s, v)) : float3(0.0));
}

// P^T (A P): one group per node and column. count: vertices
[shader("compute")][numthreads(64, 1, 1)]
void nt_co_many(uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    Solid* s = pc.s;
    int g = int(group_flat(gid)), k = g % s.n_coarse, c = g / s.n_coarse;
    float3 t = 0.0;
    if (c < pc.iter)
        for (int j = s.co_ptr[k] + int(gi); j < s.co_ptr[k + 1]; j += 64)
        {
            int e = s.co_list[j];
            t += s.co_vw[e] * ld(s.co_ap, c * pc.count + (e >> 2));
        }
    g_co[gi] = t;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 32; w > 0; w >>= 1)
    {
        if (gi < w) g_co[gi] += g_co[gi + w];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0 && c < pc.iter) st(s.co_c + 3 * s.n_coarse * (pc.off + c), k, g_co[0]);
}

// line search trial: x = x0 + alpha dx (alpha in pc.omega), each vertex truncated to its OGC bound, unless an
// earlier trial was accepted
[shader("compute")][numthreads(64, 1, 1)]
void nt_trial(uint3 tid: SV_DispatchThreadID)
{
    int v = int(tid.x);
    if (v >= pc.count) return;
    Solid* s = pc.s;
    if (pc.iter == 0) st(s.nx0, v, ld(s.x, v));  // first trial: keep where the step starts
    if (!is_free(s, v) || held(s, v) || s.scal[9] > 0.5) return;  // held: moves with its piece (nt_ride_move)
    float3 xn = ld(s.nx0, v) + pc.omega * ld(s.ndx, v);
    if (s.planes != 0)
    {
        float3 p0 = ld(s.nx0, v), dp = xn - p0;
        st(s.x, v, p0 + free_way(s, v, p0, dp));
        return;
    }
    float3 c0 = ld(s.xd, v);
    float3 off = xn - c0;
    float b = s.bound[v];
    float ol = length(off);
    if (ol > b) xn = c0 + off * (b / ol);
    st(s.x, v, xn);
}

// incremental potential at x, per group (each element's energy split over its corners; contacts once per pair)
[shader("compute")][numthreads(64, 1, 1)]
void nt_energy(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int v = int(tid.x);
    Solid* s = pc.s;
    float val = 0.0;
    // the change of the potential since the step started, element by element (a float sum of totals would
    // round away the decrease near rest and stall the search)
    if (v < pc.count && s.scal[9] < 0.5) val = vertex_energy(s, v, s.x, false) - vertex_energy(s, v, s.nx0, true);
    reduce_store(s, gi, gid.x, val);
}

float contact_energy(float d, float r, float k)
{
    float tau = 0.5 * r;
    float dmin = min(1.0e-5, 0.5 * tau);
    float k2 = tau * tau * k;
    float e_tau = 0.5 * k * (r - tau) * (r - tau);
    if (d >= r) return 0.0;
    if (g_skin && d < 0.0)  // always higher than anywhere outside: no way in is downhill
    {
        float deep = r - d, most = IN_MOST * r;
        float wall = e_tau - k2 * log(dmin / tau) + 1.5 * k2;
        return wall + (deep < most ? 0.5 * k * deep * deep : k * most * (deep - 0.5 * most));
    }
    if (d >= tau) return 0.5 * k * (r - d) * (r - d);
    if (d > dmin) return e_tau - k2 * log(d / tau);
    float e0 = e_tau - k2 * log(dmin / tau);
    float g0 = -k2 / dmin, h0 = k2 / (dmin * dmin);
    float t = d - dmin;
    return e0 + g0 * t + 0.5 * h0 * t * t;
}

float friction_energy(float mu, float fn, float3 n, float3 du, float eps)
{
    float3 ut = du - dot(du, n) * n;
    float x = length(ut);
    if (mu <= 0.0 || fn <= 0.0) return 0.0;
    float f0 = x >= eps ? x : (-x * x * x / (3.0 * eps * eps) + x * x / eps + eps / 3.0);
    return mu * fn * f0;
}

// `moved`: how far the two sides have moved apart since the Newton step began. Friction keeps to the push of that moment, as in
// the step itself: read at the trial, rounding alone changes a stiff contact's push by more than the step gains
float pair_energy(Solid* s, float d, float3 n, float3 du, float3 moved, float r, float mu)
{
    float e = contact_energy(d, r, s.contact_k);
    float dE, d2E;
    float d0 = d - dot(moved, n);
    if (d0 < r) contact_norm(d0, r, s.contact_k, dE, d2E); else dE = 0.0;
    float rate = dot(du, n) / pc.h;
    if (rate < 0.0 && s.contact_kd > 0.0) e += 0.5 * s.contact_kd * pc.h * rate * rate;
    return e + friction_energy(mu * s.sub[4 * pc.sub + 2], -dE, n, du, s.eps_u);
}

// (`start`: at the start of the Newton step, X = nx0, with the pieces where they were then)
float vertex_energy(Solid* s, int v, float* X, bool start)
{
    int set = start ? s.n_shape : 0;
    float h = pc.h;
    float3 x = ld(X, v);
    float e = 0.0;
    if (is_free(s, v))
    {
        float m = s.mass[v];
        float3 dy = x - ld(s.y, v);
        e += 0.5 * m / (h * h) * dot(dy, dy);
        float c = s.drag[v] + (s.grid_dx > 0.0 ? s.grid_drag * m : 0.0);
        if (c > 0.0)
        {
            float3 u = s.grid_dx > 0.0 ? grid_sample(s, x) : float3(0.0);
            float3 w = x - ld(s.xs, v) - u * h;
            e += 0.5 * c / h * dot(w, w);
        }
        int q = s.pin_of[v];
        if (q >= 0)
        {
            float* pp = s.pin_p + 8 * q;
            float3 C = x - float3(pp[0], pp[1], pp[2]);
            if (pp[3] > 0.0) e += 0.5 * pp[3] * dot(C, C);
            else e += 0.5 * s.pin_d[4 * q + 3] * dot(C, C) + dot(float3(s.pin_d[4 * q], s.pin_d[4 * q + 1], s.pin_d[4 * q + 2]), C);
        }
        float3 dx = x - ld(s.xs, v);
        for (int k = 0; k < s.n_shape; k++)
            e += shape_contact_energy(s, v, X, x, dx, s.shape + SHAPE * (set + k), s.shape + SHAPE * (s.n_shape + k), h);
        if (s.n_part > 0) e += part_contact_energy(s, v, x, dx, x - ld(s.nx0, v), h);
        if (s.n_cmesh > 0)
        {
            MeshPointHit hit = body_hit(s, v, x, keeps(s, v));  // (as deep as colliders look, or it pays for a push it never gets)
            if (hit.hit)
            {
                int t = hit.face;
                int a = s.cmesh.indices[3 * t], b = s.cmesh.indices[3 * t + 1], cc = s.cmesh.indices[3 * t + 2];
                float u = hit.u, w = hit.v;
                float3 dd = u * (x - cpt(s.cmesh, a)) + w * (x - cpt(s.cmesh, b)) + (1.0 - u - w) * (x - cpt(s.cmesh, cc));
                float dl = length(dd);
                float3 n = dl > 1e-12 ? dd / dl : float3(0.0, 0.0, 1.0);
                float sd = dl;
                if (hit.sign < 0.0) { n = -n; sd = -dl; }
                float3 cv = u * ld(s.cmesh_vel, a) + w * ld(s.cmesh_vel, b) + (1.0 - u - w) * ld(s.cmesh_vel, cc);
                g_skin = true;
                if (sd < keeps(s, v)) e += pair_energy(s, sd, n, dx - cv * h, x - ld(s.nx0, v), keeps(s, v), body_mu(s, a) * s.fric[v]);
                g_skin = false;
            }
        }
    }
    else
        for (int k = 0; k < (s.n_ride > 0 ? s.n_shape : 0); k++)
            if (int(s.shape[SHAPE * k + 19]) >= 2)
                e += shape_contact_energy(s, v, X, x, x - ld(s.xs, v), s.shape + SHAPE * (set + k), s.shape + SHAPE * (s.n_shape + k), h);
    for (int j = s.vadj_ptr[v]; j < s.vadj_ptr[v + 1]; j++)
    {
        int el = s.vadj[j];
        int kind = s.vadj_kind[j] >> 2, o = s.vadj_kind[j] & 3;
        if (o != 0) continue;  // each element once, from its first corner
        if (kind == K_TRI)
        {
            int v0 = s.tri[3 * el], v1 = s.tri[3 * el + 1], v2 = s.tri[3 * el + 2];
            float* p = s.tri_p + 8 * el;
            float3 x0 = ld(X, v0), x01 = ld(X, v1) - x0, x02 = ld(X, v2) - x0;
            float3 f0 = x01 * p[0] + x02 * p[2], f1 = x01 * p[1] + x02 * p[3];
            float J = length(cross(f0, f1));
            float mu = p[5], lnh = p[6] + p[5];
            float al = 1.0 + mu / (sign(lnh) * max(abs(lnh), 1e-6));
            float psi = 0.5 * mu * (dot(f0, f0) + dot(f1, f1) - 2.0) + 0.5 * lnh * (J - al) * (J - al);
            if (s.tri_m[4 * el] > 0.0) psi = metal_at(p, s.tri_m + 4 * el, f0, f1).e;
            float2 lv;
            float3 lu;
            float ll, lT;
            if (locked(s.tri_lock + 2 * el, f0, f1, lv, lu, ll, lT)) psi += 0.5 * lT * (ll - s.tri_lock[2 * el]);
            if (p[7] > 0.0)
            {
                float3 y0 = ld(s.xs, v0), y01 = ld(s.xs, v1) - y0, y02 = ld(s.xs, v2) - y0;
                float3 e0 = y01 * p[0] + y02 * p[2], e1 = y01 * p[1] + y02 * p[3];
                float r00 = dot(f0, f0) - dot(e0, e0), r01 = dot(f0, f1) - dot(e0, e1), r11 = dot(f1, f1) - dot(e1, e1);
                psi += 0.5 * p[7] / h * (r00 * r00 + 2.0 * r01 * r01 + r11 * r11);
            }
            e += p[4] * psi;
        }
        else if (kind == K_HINGE)
        {
            int i0 = s.hinge[4 * el], i1 = s.hinge[4 * el + 1], i2 = s.hinge[4 * el + 2], i3 = s.hinge[4 * el + 3];
            if (i0 < 0 || i1 < 0) continue;
            float* qk = s.hinge_q + 6 * el;
            if (qk[4] > 0.0)
            {
                float3 q = qk[0] * ld(X, i0) + qk[1] * ld(X, i1) + qk[2] * ld(X, i2) + qk[3] * ld(X, i3);
                float3 qs = qk[0] * ld(s.xs, i0) + qk[1] * ld(s.xs, i1) + qk[2] * ld(s.xs, i2) + qk[3] * ld(s.xs, i3);
                e += 0.5 * qk[4] * dot(q, q) + 0.5 * qk[4] * qk[5] / h * dot(q - qs, q - qs);
                continue;
            }
            float* hp = s.hinge_p + 4 * el;
            bool ok;
            float th = hinge_angle(ld(X, i0), ld(X, i1), ld(X, i2), ld(X, i3), ok);
            if (!ok) continue;
            float kb = hp[2] * hp[1], en;
            fold_moment(qk, th - hp[0], kb, en);
            e += en;
            if (hp[3] > 0.0)
            {
                bool okp;
                float thp = hinge_angle(ld(s.xs, i0), ld(s.xs, i1), ld(s.xs, i2), ld(s.xs, i3), okp);
                if (okp) e += 0.5 * hp[3] * hp[1] / h * (th - thp) * (th - thp);
            }
        }
        else if (kind == K_TET)
        {
            int i0 = s.tet[4 * el], i1 = s.tet[4 * el + 1], i2 = s.tet[4 * el + 2], i3 = s.tet[4 * el + 3];
            float* tp = s.tet_p + 13 * el;
            float3x3 Dm = float3x3(tp[0], tp[1], tp[2], tp[3], tp[4], tp[5], tp[6], tp[7], tp[8]);
            float3 x0 = ld(X, i0);
            float3 c0 = ld(X, i1) - x0, c1 = ld(X, i2) - x0, c2 = ld(X, i3) - x0;
            float3x3 F = mul(float3x3(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z), Dm);
            float mu = tp[10], lnh = tp[11] + tp[10];
            float al = 1.0 + mu / (sign(lnh) * max(abs(lnh), 1e-6)) + swell(s, s.tet_f + 8 * el);
            float J = determinant(F);
            float fro = 0.0;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) fro += F[a][b] * F[a][b];
            e += tp[9] * (0.5 * mu * (fro - 3.0) + 0.5 * lnh * (J - al) * (J - al));
            float* fq = s.tet_f + 8 * el;
            if (has_fibre(fq))
            {
                float T, K, W;
                fibre_law(s, fq, max(length(mul(F, float3(fq[0], fq[1], fq[2]))), 1e-6), T, K, W);
                e += tp[9] * W;
            }
        }
        else if (kind == K_SPRING)
        {
            float* sp = s.spring_p + 4 * el;
            int a = s.spring[2 * el], b = s.spring[2 * el + 1];
            float C = length(ld(X, a) - ld(X, b)) - sp[0];
            if (sp[3] > 0.5) e += 0.5 * s.spring_d[2 * el + 1] * C * C + s.spring_d[2 * el] * C;
            else e += 0.5 * sp[1] * C * C;
        }
    }
    if (s_self(s) != 0)
    {
        for (int j = 0; j < s.vt_n[v]; j++)
        {
            int t = s.vt[s.lists * v + j];
            int a = s.tri[3 * t], b = s.tri[3 * t + 1], c = s.tri[3 * t + 2];
            float3 xa = ld(X, a), xb = ld(X, b), xc = ld(X, c);
            float2 bc = closest_point_to_triangle(xa, xb, xc, x);
            float w0 = bc.x, w1 = bc.y, w2 = 1.0 - bc.x - bc.y;
            float3 dd = x - (w0 * xa + w1 * xb + w2 * xc);
            float d = length(dd);
            float r = between(s, v, a);
            if (d >= r || d < 1e-12) continue;
            float3 du = (x - ld(s.xs, v)) - (w0 * (xa - ld(s.xs, a)) + w1 * (xb - ld(s.xs, b)) + w2 * (xc - ld(s.xs, c)));
            float3 moved = (x - ld(s.nx0, v)) - (w0 * (xa - ld(s.nx0, a)) + w1 * (xb - ld(s.nx0, b)) + w2 * (xc - ld(s.nx0, c)));
            e += pair_energy(s, d, dd / d, du, moved, r, s.mu);
        }
        for (int j = s.vedge_ptr[v]; j < s.vedge_ptr[v + 1]; j++)
        {
            int e1 = s.vedge[j];
            if (s.edge[2 * e1] != v) continue;  // each edge once, from its first vertex
            int a = s.edge[2 * e1], b = s.edge[2 * e1 + 1];
            for (int k = 0; k < s.ee_n[e1]; k++)
            {
                int e2 = s.ee[s.lists * e1 + k];
                int c = s.edge[2 * e2], d2 = s.edge[2 * e2 + 1];
                float3 xa = ld(X, a), xb = ld(X, b), xc = ld(X, c), xd = ld(X, d2);
                float3 st3 = closest_point_edge_edge(xa, xb, xc, xd, 1e-12);
                float3 dd = (xa + st3.x * (xb - xa)) - (xc + st3.y * (xd - xc));
                float d = length(dd);
                float r = between(s, a, c);
                if (d >= r || d < 1e-12) continue;
                float3 du1 = (1.0 - st3.x) * (xa - ld(s.xs, a)) + st3.x * (xb - ld(s.xs, b));
                float3 du2 = (1.0 - st3.y) * (xc - ld(s.xs, c)) + st3.y * (xd - ld(s.xs, d2));
                float3 m1 = (1.0 - st3.x) * (xa - ld(s.nx0, a)) + st3.x * (xb - ld(s.nx0, b));
                float3 m2 = (1.0 - st3.y) * (xc - ld(s.nx0, c)) + st3.y * (xd - ld(s.nx0, d2));
                e += 0.5 * pair_energy(s, d, dd / d, du1 - du2, m1 - m2, r, s.mu);  // each pair is listed from both edges
            }
        }
    }
    return e;
}

// ------------------------------------------------------------------------------------------------------------
// Rigid pieces solved with the cloth (hardware the cloth holds: buckles, weights, charms). A held vertex is not an
// unknown of its own: it sits at c + R r on its piece, so its forces and stiffness go to the piece's six unknowns
// (motion of the centre, then the turn) through J = [I, -[r]x], and one Newton-PCG solve moves cloth and pieces
// together. Solving them in turn instead aims the cloth at where the piece would be with no cloth, a drift of h^2 g
// that stretches stiff leather by far more than the piece's weight does. The piece's own terms: its inertia, points
// of its surface against the static and moving colliders (the cloth's own contact law), the cloth it touches (touched),
// and the pull of its springy attachments in the substep before (a force plus its stiffness, set by the host: solid/rigid.py).

static const int RIDE = 20;    // per rider: piece, vertex (-1 = a surface sample), r in the piece's frame 3, force 3, block 9, a held vertex's pull 3
static const int RB = 128;     // per piece, the offsets below
static const int RB_CS = 0;    // centre and turn at the start of the substep (3 + 4)
static const int RB_CY = 7;    // where inertia takes it
static const int RB_CX = 14;   // where the cloth's contact sees it this substep, also the first guess
static const int RB_C = 21;    // now
static const int RB_C0 = 28;   // at the start of the Newton step
static const int RB_M = 35;    // mass / h^2
static const int RB_I = 36;    // world inertia / h^2 (9)
static const int RB_F = 45;    // its springs' pull: force and torque (6)
static const int RB_K = 51;    // its stiffness (6x6 upper, 21)
static const int RB_PTR = 72;  // first rider and how many
static const int RB_R = 74;    // residual, preconditioned residual, direction, A p, step (6 each)
static const int RB_Z = 80;
static const int RB_P = 86;
static const int RB_AP = 92;
static const int RB_D = 98;
static const int RB_MI = 104;  // inverse of its 6x6 block (upper, 21)
static const int RB_DOT = 125; // its share of the running sum
static const int RB_LO = 126;  // the first and the last cloth vertex that touch it at this Newton step (+ 1)
static const int RB_HI = 127;

float4 ld4(float* p) { return float4(p[0], p[1], p[2], p[3]); }
float3 ld3(float* p) { return float3(p[0], p[1], p[2]); }
void st3p(float* p, float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
float4 qmul(float4 a, float4 b) { return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
float4 qexp(float3 w)
{
    float a2 = dot(w, w);  // small angles by their series: a card's sin and atan2 are too coarse for a substep's turn (rigid.slang)
    if (a2 < 0.04) return normalize(float4(w * (0.5 - a2 * (1.0 / 48.0 - a2 / 3840.0)), 1.0 - a2 * (0.125 - a2 * (1.0 / 384.0 - a2 / 46080.0))));
    float a = sqrt(a2);
    return normalize(float4(w * (sin(0.5 * a) / a), cos(0.5 * a)));
}
float3 qlog(float4 q)  // the short way round
{
    if (q.w < 0.0) q = -q;
    float l2 = dot(q.xyz, q.xyz), t2 = l2 / (q.w * q.w);
    if (t2 < 0.01) return q.xyz * (2.0 / q.w * (1.0 - t2 * (1.0 / 3.0 - t2 * (0.2 - t2 / 7.0))));
    float l = sqrt(l2);
    return q.xyz * (2.0 * atan2(l, q.w) / l);
}
float3 turn(float4 to, float4 from) { return qlog(qmul(to, float4(-from.xyz, from.w))); }
float3 rb_iw(float* b, float3 w)
{
    return float3(dot(ld3(b + RB_I), w), dot(ld3(b + RB_I + 3), w), dot(ld3(b + RB_I + 6), w));
}
// what a piece's motion d (6, at `at`) does to a point r from its centre
float3 rb_move(float* b, int at, float3 r) { return ld3(b + at) + cross(ld3(b + at + 3), r); }

// nearest point of the body mesh to a surface sample: distance (inside: minus), outward normal, the body's velocity
bool sample_mesh(Solid* s, float3 x, out float d, out float3 n, out float3 vel, out float mu)
{
    d = 0.0; n = float3(0.0, 0.0, 1.0); vel = float3(0.0); mu = 0.0;
    MeshPointHit hit = mesh_query_point_sign_normal(*s.cmesh, x, s.radius + s.query);
    if (!hit.hit) return false;
    int a = s.cmesh.indices[3 * hit.face], b = s.cmesh.indices[3 * hit.face + 1], c = s.cmesh.indices[3 * hit.face + 2];
    float w = 1.0 - hit.u - hit.v;
    float3 dd = hit.u * (x - cpt(s.cmesh, a)) + hit.v * (x - cpt(s.cmesh, b)) + w * (x - cpt(s.cmesh, c));
    float l = length(dd);
    if (l > 1e-12) n = dd / l;
    d = l;
    if (hit.sign < 0.0) { n = -n; d = -l; }
    vel = hit.u * ld(s.cmesh_vel, a) + hit.v * ld(s.cmesh_vel, b) + w * ld(s.cmesh_vel, c);
    mu = body_mu(s, a);
    return d < s.radius;
}

// a surface sample of ridden piece `bi` against every collider but its own shapes, other pieces where they are
// predicted to be (point contact, the vertices' law)
void sample_contact(Solid* s, int bi, float3 x, float3 dx, inout float3 f, inout float3x3 H)
{
    float dm, mm;
    float3 nm, vm;
    if (s.n_cmesh > 0 && sample_mesh(s, x, dm, nm, vm, mm))
        contact_term(s, dm, nm, 1.0, dx - vm * pc.h, s.radius, mm, f, H);
    for (int k = 0; k < s.n_shape; k++)
    {
        float* sh = s.shape + SHAPE * (2 * s.n_shape + upto(k, s.n_shape));
        if (int(sh[19]) == 2 + bi) continue;
        float3 n;
        float d = shape_sdf(s, sh, x, n);
        if (d < s.radius)
            contact_term(s, d, n, 1.0, dx - shape_vel(sh, x) * pc.h, s.radius, sh[17] >= 0.0 ? sh[17] : s.mu, f, H);
    }
}
float sample_energy(Solid* s, int bi, float3 x, float3 dx, float3 moved)
{
    float e = 0.0;
    float dm, mm;
    float3 nm, vm;
    if (s.n_cmesh > 0 && sample_mesh(s, x, dm, nm, vm, mm))
        e += pair_energy(s, dm, nm, dx - vm * pc.h, moved, s.radius, mm);
    for (int k = 0; k < s.n_shape; k++)
    {
        float* sh = s.shape + SHAPE * (2 * s.n_shape + upto(k, s.n_shape));
        if (int(sh[19]) == 2 + bi) continue;
        float3 n;
        float d = shape_sdf(s, sh, x, n);
        if (d < s.radius) e += pair_energy(s, d, n, dx - shape_vel(sh, x) * pc.h, moved, s.radius, sh[17] >= 0.0 ? sh[17] : s.mu);
    }
    return e;
}

// per rider. iter 0: the force and 3x3 block it brings (a held vertex hands over what nt_grad found and keeps no
// unknown of its own); iter 1: its product with the direction
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_points(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    float* q = s.ride + RIDE * i;
    float* b = s.rb + RB * int(q[0]);
    int v = int(q[1]);
    float3 r = qrot(ld4(b + RB_C + 3), ld3(q + 2));
    if (v >= 0)
    {
        if (pc.iter == 1) { st3p(q + 5, ld(s.nap, v)); st(s.nap, v, float3(0.0)); return; }
        st3p(q + 5, ld(s.nr, v));
        st3p(q + 17, ld(s.nr, v));  // kept: how hard the cloth pulls the piece here (core.rider_pull)
        for (int k = 0; k < 9; k++) { q[8 + k] = s.minv[9 * v + k]; s.minv[9 * v + k] = 0.0; }
        st(s.nr, v, float3(0.0));
        st(s.nz, v, float3(0.0));
        return;
    }
    if (pc.iter == 1)
    {
        float3 d = rb_move(b, RB_P, r);
        st3p(q + 5, float3(dot(ld3(q + 8), d), dot(ld3(q + 11), d), dot(ld3(q + 14), d)));
        return;
    }
    float3 x = ld3(b + RB_C) + r;
    float3 f = float3(0.0);
    float3x3 H = eye3(0.0);
    sample_contact(s, int(q[0]), x, x - (ld3(b + RB_CS) + qrot(ld4(b + RB_CS + 3), ld3(q + 2))), f, H);
    st3p(q + 5, f);
    for (int a = 0; a < 3; a++)
        for (int c = 0; c < 3; c++) q[8 + 3 * a + c] = H[a][c];
}

groupshared float g_ride[64 * 27];
groupshared int g_lo[64];
groupshared int g_hi[64];

// one group per piece: its residual and 6x6 block from its riders, inertia and the cloth's push; z = M^-1 r, p = z
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_grad(uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int bi = int(gid.x);
    if (bi >= pc.count) return;
    Solid* s = pc.s;
    float* b = s.rb + RB * bi;
    float acc[27];
    for (int k = 0; k < 27; k++) acc[k] = 0.0;
    int first = int(b[RB_PTR]), cnt = int(b[RB_PTR + 1]);
    for (int i = int(gi); i < cnt; i += 64)
    {
        float* q = s.ride + RIDE * (first + i);
        float3 r = qrot(ld4(b + RB_C + 3), ld3(q + 2));
        float3 f = ld3(q + 5), t = cross(r, f);
        for (int a = 0; a < 3; a++) { acc[a] += f[a]; acc[3 + a] += t[a]; }
        float3x3 H = float3x3(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15], q[16]);
        float3x3 S = skew(r);
        float3x3 HS = -mul(H, S), SHS = mul(S, HS);
        for (int a = 0; a < 3; a++)
            for (int c = 0; c < 3; c++)
            {
                if (c >= a) acc[6 + sym6(a, c)] += H[a][c];
                acc[6 + sym6(a, c + 3)] += HS[a][c];
                if (c >= a) acc[6 + sym6(a + 3, c + 3)] += SHS[a][c];
            }
    }
    int lo = s.n, hi = 0;
    float3 mid = ld3(b + RB_C);
    for (int v = int(gi); v < s.n; v += 64)
        for (int side = 0; side < 2; side++)
        {
            float3 f;
            float3x3 H;
            if (!touched(s, v, side, bi, f, H)) continue;
            lo = min(lo, v);
            hi = v + 1;
            float3 r = ld(s.x, v) - mid, t = cross(r, f);
            for (int a = 0; a < 3; a++) { acc[a] -= f[a]; acc[3 + a] -= t[a]; }
            float3x3 S = skew(r);
            float3x3 HS = -mul(H, S), SHS = mul(S, HS);
            for (int a = 0; a < 3; a++)
                for (int c = 0; c < 3; c++)
                {
                    if (c >= a) acc[6 + sym6(a, c)] += H[a][c];
                    acc[6 + sym6(a, c + 3)] += HS[a][c];
                    if (c >= a) acc[6 + sym6(a + 3, c + 3)] += SHS[a][c];
                }
        }
    for (int k = 0; k < 27; k++) g_ride[27 * int(gi) + k] = acc[k];
    g_lo[gi] = lo;
    g_hi[gi] = hi;
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0) return;
    for (int g = 1; g < 64; g++) { lo = min(lo, g_lo[g]); hi = max(hi, g_hi[g]); }
    b[RB_LO] = float(lo);
    b[RB_HI] = float(hi);
    for (int g = 1; g < 64; g++)
        for (int k = 0; k < 27; k++) acc[k] += g_ride[27 * g + k];
    float3 c = ld3(b + RB_C);
    float4 qc = ld4(b + RB_C + 3);
    for (int k = 0; k < 7; k++) b[RB_C0 + k] = b[RB_C + k];
    float3 fl = -b[RB_M] * (c - ld3(b + RB_CY));
    float3 fa = -rb_iw(b, turn(qc, ld4(b + RB_CY + 3)));
    float xi[6];
    float3 xl = c - ld3(b + RB_CX), xa = turn(qc, ld4(b + RB_CX + 3));
    for (int a = 0; a < 3; a++)
    {
        acc[a] += fl[a];
        acc[3 + a] += fa[a];
        xi[a] = xl[a];
        xi[3 + a] = xa[a];
    }
    for (int a = 0; a < 6; a++)
    {
        acc[a] += b[RB_F + a];
        for (int k = 0; k < 6; k++) acc[a] -= b[RB_K + sym6(a, k)] * xi[k];
    }
    float A[6][6];
    for (int a = 0; a < 6; a++)
        for (int k = 0; k < 6; k++)
        {
            A[a][k] = acc[6 + sym6(a, k)] + b[RB_K + sym6(a, k)];
            if (a < 3 && a == k) A[a][k] += b[RB_M];
            if (a >= 3 && k >= 3) A[a][k] += 0.5 * (b[RB_I + 3 * (a - 3) + k - 3] + b[RB_I + 3 * (k - 3) + a - 3]);
        }
    // Cholesky A = L L^T, then the inverse column by column
    for (int j = 0; j < 6; j++)
    {
        float d = A[j][j];
        for (int k = 0; k < j; k++) d -= A[j][k] * A[j][k];
        d = sqrt(max(d, 1e-9 * abs(A[j][j]) + 1e-30));
        for (int a = j + 1; a < 6; a++)
        {
            float o = A[a][j];
            for (int k = 0; k < j; k++) o -= A[a][k] * A[j][k];
            A[a][j] = o / d;
        }
        A[j][j] = d;
    }
    for (int e = 0; e < 6; e++)
    {
        float y[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        for (int a = 0; a < 6; a++)
        {
            float o = a == e ? 1.0 : 0.0;
            for (int k = 0; k < a; k++) o -= A[a][k] * y[k];
            y[a] = o / A[a][a];
        }
        for (int a = 5; a >= 0; a--)
        {
            for (int k = a + 1; k < 6; k++) y[a] -= A[k][a] * y[k];
            y[a] /= A[a][a];
        }
        for (int a = 0; a <= e; a++) b[RB_MI + sym6(a, e)] = y[a];
    }
    float dt = 0.0;
    for (int a = 0; a < 6; a++)
    {
        float z = 0.0;
        for (int k = 0; k < 6; k++) z += b[RB_MI + sym6(a, k)] * acc[k];
        b[RB_R + a] = acc[a];
        b[RB_Z + a] = z;
        b[RB_P + a] = z;
        b[RB_D + a] = 0.0;
        dt += acc[a] * z;
    }
    b[RB_DOT] = dt;
}

// a held vertex's direction is its piece's
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_spread(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    float* q = s.ride + RIDE * i;
    if (q[1] < 0.0) return;
    float* b = s.rb + RB * int(q[0]);
    st(s.np, int(q[1]), rb_move(b, RB_P, qrot(ld4(b + RB_C + 3), ld3(q + 2))));
}

[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_matvec(uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int bi = int(gid.x);
    if (bi >= pc.count) return;
    Solid* s = pc.s;
    float* b = s.rb + RB * bi;
    float3 al = float3(0.0), aa = float3(0.0);
    int first = int(b[RB_PTR]), cnt = int(b[RB_PTR + 1]);
    for (int i = int(gi); i < cnt; i += 64)
    {
        float* q = s.ride + RIDE * (first + i);
        float3 f = ld3(q + 5);
        al += f;
        aa += cross(qrot(ld4(b + RB_C + 3), ld3(q + 2)), f);
    }
    for (int v = int(b[RB_LO]) + int(gi); v < int(b[RB_HI]); v += 64)
        for (int side = 0; side < 2; side++)
        {
            float3 f;
            float3x3 H;
            if (!touched(s, v, side, bi, f, H)) continue;
            float3 r = ld(s.x, v) - ld3(b + RB_C);
            f = mul(H, rb_move(b, RB_P, r) - pv(s, v));
            al += f;
            aa += cross(r, f);
        }
    int g0 = 6 * int(gi);
    for (int a = 0; a < 3; a++) { g_ride[g0 + a] = al[a]; g_ride[g0 + 3 + a] = aa[a]; }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0) return;
    for (int g = 1; g < 64; g++)
        for (int a = 0; a < 3; a++) { al[a] += g_ride[6 * g + a]; aa[a] += g_ride[6 * g + 3 + a]; }
    al += b[RB_M] * ld3(b + RB_P);
    aa += rb_iw(b, ld3(b + RB_P + 3));
    float dt = 0.0;
    for (int a = 0; a < 6; a++)
    {
        float o = a < 3 ? al[a] : aa[a - 3];
        for (int k = 0; k < 6; k++) o += b[RB_K + sym6(a, k)] * b[RB_P + k];
        b[RB_AP + a] = o;
        dt += b[RB_P + a] * o;
    }
    b[RB_DOT] = dt;
}

// iter 0: d += alpha p, r -= alpha A p, z = M^-1 r (as nt_update); iter 1: p = z + beta p (as nt_dir)
[shader("compute")][numthreads(1, 1, 1)]
void nt_ride_update(uint3 tid: SV_DispatchThreadID)
{
    int bi = int(tid.x);
    if (bi >= pc.count) return;
    Solid* s = pc.s;
    float* b = s.rb + RB * bi;
    if (pc.iter == 1)
    {
        if (s.scal[4] > 0.5) return;
        for (int a = 0; a < 6; a++) b[RB_P + a] = b[RB_Z + a] + s.scal[2] * b[RB_P + a];
        return;
    }
    float al = s.scal[4] > 0.9 ? 0.0 : s.scal[1];
    for (int a = 0; a < 6; a++)
    {
        b[RB_D + a] += al * b[RB_P + a];
        b[RB_R + a] -= al * b[RB_AP + a];
    }
    float dt = 0.0;
    for (int a = 0; a < 6; a++)
    {
        float z = 0.0;
        for (int k = 0; k < 6; k++) z += b[RB_MI + sym6(a, k)] * b[RB_R + k];
        b[RB_Z + a] = z;
        dt += b[RB_R + a] * z;
    }
    b[RB_DOT] = dt;
}

// one group per piece: a line search trial (iter >= 0: the Newton step times omega) or the way to the substep's
// first guess (iter -1), shortened as a whole so that every held vertex keeps to what is free (free_share)
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_move(uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int bi = int(gid.x);
    if (bi >= pc.count) return;
    Solid* s = pc.s;
    float* b = s.rb + RB * bi;
    if (pc.iter >= 0 && s.scal[9] > 0.5) return;
    int from = pc.iter < 0 ? RB_C : RB_C0;
    float3 c0 = ld3(b + from);
    float4 q0 = ld4(b + from + 3);
    float3 dl = pc.iter < 0 ? ld3(b + RB_CX) - c0 : pc.omega * ld3(b + RB_D);
    float3 da = pc.iter < 0 ? turn(ld4(b + RB_CX + 3), q0) : pc.omega * ld3(b + RB_D + 3);
    float4 q1 = qmul(qexp(da), q0);
    float t = 1.0;
    int first = int(b[RB_PTR]), cnt = int(b[RB_PTR + 1]);
    for (int i = int(gi); i < cnt; i += 64)
    {
        float* q = s.ride + RIDE * (first + i);
        int v = int(q[1]);
        if (v < 0) continue;
        float3 p0 = c0 + qrot(q0, ld3(q + 2));
        t = min(t, free_share(s, v, p0, c0 + dl + qrot(q1, ld3(q + 2)) - p0, true));
    }
    g_ride[gi] = t;
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0) return;
    for (int g = 1; g < 64; g++) t = min(t, g_ride[g]);
    float4 qn = normalize(qmul(qexp(t * da), q0));
    st3p(b + RB_C, c0 + t * dl);
    for (int k = 0; k < 4; k++) b[RB_C + 3 + k] = qn[k];
}

// held vertices go where their piece is
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_place(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x);
    if (i >= pc.count) return;
    Solid* s = pc.s;
    float* q = s.ride + RIDE * i;
    if (q[1] < 0.0) return;
    float* b = s.rb + RB * int(q[0]);
    st(s.x, int(q[1]), ld3(b + RB_C) + qrot(ld4(b + RB_C + 3), ld3(q + 2)));
}

// the shapes of ridden pieces go where their piece is; iter 0: and that is the start of a Newton step
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_shapes(uint3 tid: SV_DispatchThreadID)
{
    int k = int(tid.x);
    if (k >= pc.count) return;
    Solid* s = pc.s;
    float* sh = s.shape + SHAPE * k;
    int piece = int(sh[19]) - 2;
    if (piece < 0) return;
    float* b = s.rb + RB * piece;
    float* seen = s.shape + SHAPE * (2 * s.n_shape + k);  // where it is with its piece at RB_CX
    float4 qx = ld4(b + RB_CX + 3), back = float4(-qx.xyz, qx.w);
    float3 at = qrot(back, ld3(seen + 1) - ld3(b + RB_CX));
    float4 q = ld4(b + RB_C + 3), qs = ld4(b + RB_CS + 3);
    float3 p = ld3(b + RB_C) + qrot(q, at);
    float4 qn = normalize(qmul(q, qmul(back, ld4(seen + 4))));
    st3p(sh + 1, p);
    for (int i = 0; i < 4; i++) sh[4 + i] = qn[i];
    st3p(sh + 11, (p - ld3(b + RB_CS) - qrot(qs, at)) / pc.h);
    st3p(sh + 14, turn(q, qs) / pc.h);
    if (pc.iter == 0)
        for (int i = 0; i < SHAPE; i++) s.shape[SHAPE * (s.n_shape + k) + i] = sh[i];
}

// one group per piece: the change of its own potential since the Newton step started
[shader("compute")][numthreads(64, 1, 1)]
void nt_ride_energy(uint gi: SV_GroupIndex, uint3 gid: SV_GroupID)
{
    int bi = int(gid.x);
    if (bi >= pc.count) return;
    Solid* s = pc.s;
    float* b = s.rb + RB * bi;
    if (s.scal[9] > 0.5) { if (gi == 0) b[RB_DOT] = 0.0; return; }
    float3 c = ld3(b + RB_C), c0 = ld3(b + RB_C0);
    float4 qc = ld4(b + RB_C + 3), q0 = ld4(b + RB_C0 + 3), qs = ld4(b + RB_CS + 3);
    float e = 0.0;
    int first = int(b[RB_PTR]), cnt = int(b[RB_PTR + 1]);
    for (int i = int(gi); i < cnt; i += 64)
    {
        float* q = s.ride + RIDE * (first + i);
        if (q[1] >= 0.0) continue;
        float3 l = ld3(q + 2);
        float3 xs = ld3(b + RB_CS) + qrot(qs, l), x1 = c + qrot(qc, l), x0 = c0 + qrot(q0, l);
        e += sample_energy(s, bi, x1, x1 - xs, x1 - x0) - sample_energy(s, bi, x0, x0 - xs, float3(0.0));
    }
    g_ride[gi] = e;
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0) return;
    for (int g = 1; g < 64; g++) e += g_ride[g];
    // differences of squares as (a - b).(a + b): the totals would round the decrease away near rest
    float3 cy = ld3(b + RB_CY), cx = ld3(b + RB_CX);
    float4 qy = ld4(b + RB_CY + 3), qx = ld4(b + RB_CX + 3);
    float3 a1 = turn(qc, qy), a0 = turn(q0, qy);
    e += 0.5 * b[RB_M] * dot(c - c0, (c - cy) + (c0 - cy)) + 0.5 * dot(a1 - a0, rb_iw(b, a1 + a0));
    float3 w1 = turn(qc, qx), w0 = turn(q0, qx);
    float d[6];
    float m[6];
    for (int a = 0; a < 3; a++)
    {
        d[a] = c[a] - c0[a];
        d[3 + a] = w1[a] - w0[a];
        m[a] = 0.5 * ((c[a] - cx[a]) + (c0[a] - cx[a]));
        m[3 + a] = 0.5 * (w1[a] + w0[a]);
    }
    for (int a = 0; a < 6; a++)
    {
        e -= b[RB_F + a] * d[a];
        for (int k = 0; k < 6; k++) e += d[a] * b[RB_K + sym6(a, k)] * m[k];
    }
    b[RB_DOT] = e;
}
