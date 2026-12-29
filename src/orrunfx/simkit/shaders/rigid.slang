// SPDX-License-Identifier: GPL-3.0-or-later
// Rigid bodies with breakable bonds (orrunfx/rigid, docs/plans/sims-together.md R1-R3), reimplemented from the papers:
//   * augmented vertex block descent, Giles, Diaz, Yuksel 2025: each body solves one 6x6 system against every
//     contact and bond it has, body colours in turn; multipliers carry the hard part and warm start the next step;
//   * separating axes with the Gauss-map edge test (Gregorius 2013), then clipping one face against the other.
//
// One substep: rb_aabb, rb_pair_mask/count/scan/write (broad phase, sorted pairs; many bodies: rb_tree_* over a
// bounding volume hierarchy, the same pairs in the same order), rb_collide (manifolds, matched to
// the last step's), rb_wake_*, rb_predict, rb_adj_* (pairs by body), rb_colour*, then per iteration one rb_solve per
// colour and rb_dual_* (small scenes: rb_sweep does all of them); rb_break (bond strength), rb_end (velocities).
//
// Units: forces are kept as h^2 F (kg m) and stiffness as h^2 k (kg), so every number in the 6x6 system is of the
// size of the bodies' masses whatever the step. Body frames sit at the centre of mass.

import bvh;

static const int MAXP = 40;    // corners of a clipped face
static const int PT = 16;      // floats per contact point: rA 3, rB 3, C0 3 (n, t1, t2), lam 3, rho, stick, lam_n a step earlier, bounce
static const int PAIR = 80;    // floats per pair: a, b, count, touching, n 3, mu, pad 8, 4 points
static const int LATE = 24;    // colours solved one after another; what is left over is solved together (Jacobi)
static const float BIG = 1.0e30;
static const float BOUNCE_FROM = 0.2; // m/s: slower meetings do not bounce, so things come to rest

struct Debris
{
    int* n_chunks;   // per bond
    int* n_dust;
    float* size;
    float* cx;       // 3
    float* cv;
    float* cr;
    int* alive;      // 1 flying, 2 at rest
    float* dx;
    float* dv;
    float* age;      // -1: not born
    int* count;      // chunks and dust thrown so far
    uint* first;     // per bond: 2, scratch
    float* cq;       // 4: how a chunk is turned
    float* cw;       // 3: its spin
    int* kind;       // per chunk: which breakable it came off
    int* bond_kind;  // per bond
    float* pit;      // 4 per edge of the outlines of the hole in the floor: the normal out of it, where it is, which outline
    int nbond, ncap, dcap, seed;
    float gx, gy, gz, floor_z;
    float life, pit_z, pit_n, pad;
};

// what is under a place: the floor, or the bottom of the hole that fissured ground lies in
float ground_under(Debris* d, float2 p)
{
    int n = int(d.pit_n);
    bool inside = false, all = n > 0;
    for (int k = 0; k < n; ++k)
    {
        float* e = d.pit + 4 * k;
        all = all && dot(p, float2(e[0], e[1])) <= e[2];
        if (k + 1 == n || d.pit[4 * k + 7] != e[3]) { inside = inside || all; all = true; }
    }
    return inside ? d.pit_z : d.floor_z;
}

struct Rigid
{
    float* x;        // 3 per geom: centre of mass (bodies first, then the fixed shapes)
    float* q;        // 4 per geom
    float* v;        // 6 per body: linear, angular
    float* xd;           // moved since the step's start (see between)
    float* lo;           // what x is short of, below its last bit
    float* q0;
    float* yx;       // where inertia alone would take it
    float* yq;
    float* xt;       // 7 per body: the late colour's new poses
    float* mass;     // per body
    float* inertia;  // 6 per body, own frame: xx yy zz xy xz yz
    float* force;    // 6 per body: force and torque from coupled solvers
    float* vprev;    // 3 per body: velocity a step earlier, for the first guess
    float* slept;    // 6 per body: the same when it fell asleep
    float* quiet;
    int* held;       // bit 0 asleep, bit 1 frozen out of view, bit 2 not there (broken up, or room for a part),
                     // bit 3 waiting to be let go (cue_body)
    int* island;
    int* wake;
    int* geom;       // 8 per geom: vertex start, count, face start, count, edge start, count, kind (1 = plane), 0
    float* gsize;    // 8 per geom: box centre 3, half extents 3, friction, radius
    float* verts;    // 3
    float* faces;    // 4: outward normal, distance
    int* loops;      // 2 per face: start, count into loop
    int* loop;       // corner indices, counter-clockwise from outside
    int* edges;      // 4: v0, v1, face0, face1
    float* aabb;     // 6 per geom
    int* skip_at;    // per body: start into skip (bodies + 1)
    int* skip;       // 2: other geom, bond (-1 = never collide; else only while the bond holds)
    uint* pair_n;    // per body: pairs it owns
    uint* pair_at;   // 2 x (bodies + 1): start of its pairs, this step's and the last one's
    float* pair;     // 2 x cap x PAIR
    uint* rev_n;
    uint* rev_at;
    int* rev;        // pairs in which a body is the second one
    int* col;        // 2 x bodies
    uint* args;      // 4 per colour: groups x y z, start in order
    uint* col_n;
    int* order;
    int* bond_at;    // per body: start into bond_of (bodies + 1)
    int* bond_of;    // bond << 1 | side
    int* bond;       // 4: a, b, kind, 0
    float* bdata;    // 36 per bond, see bond_* below
    float* blam;     // 8 per bond: force 3, torque 3 (h^2 units, on a), rho, rho_ang
    int* broken;
    int* broke_step;
    float* load;
    float* bforce;   // 3
    float* peak;
    int* events;     // 4
    uint* pair_mask; // per body: a bit per geom
    float* bvh_lo;   // 3 per body: aabb again, as the tree's builder reads boxes
    float* bvh_hi;
    int* counters;   // 0 events, 1 steps, 2 pairs asked for, 3 bodies left uncoloured (ever), 4 touching pairs,
                     // 5 colours in use lately, 6 hits, 7 the step of the first one + 1
    float* crush;    // 2 per body: the push [N] it breaks again under, 0 none does; steps a blow's peak is hidden in (rigid_crush.slang)
    float* hits;
    float* cue_bond; // per bond: s, when its glue goes whatever holds it (rigid_cues.slang)
    float* cue_body; // 7 per body that waits: s, when it is let go, and the velocity it then gets
    float* clock;    // s
    float* traits;   // 4 per geom: bounciness, share of its speed and of its spin it keeps over a second, 0
    Debris* debris;  // null: none
    Bvh* bvh;        // over the bodies' boxes; null: none is built
    void* shards;    // rigid_shards.slang; null: none
    int nb, ng, nbond, cap;
    float gx, gy, gz, margin;
    float alpha, gamma, rho0, ramp;
    float rho_max, max_spin, share, weight_g;
    int max_events, n_loop;
    float slip_rho, near;
    int n_col;       // colours the recording solves in turn; bodies of later ones go to LATE
    float part;      // m/s: the fastest that depth two bodies start a step with goes out; 0: as alpha has it
};

struct Push { Rigid* s; float h; int par; int a; int b; };
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 ld3(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void st3(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }
float4 ld4(float* p, int i) { return float4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]); }
void st4(float* p, int i, float4 v) { p[4 * i] = v.x; p[4 * i + 1] = v.y; p[4 * i + 2] = v.z; p[4 * i + 3] = v.w; }
float3 at3(float* p) { return float3(p[0], p[1], p[2]); }
void put3(float* p, float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
float4 at4(float* p) { return float4(p[0], p[1], p[2], p[3]); }

float4 qmul(float4 a, float4 b) { return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
float4 qinv(float4 q) { return float4(-q.xyz, q.w); }
float3 qrot(float4 q, float3 v) { float3 t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
// A substep turns a body by about a thousandth of a radian. Graphics cards are allowed a fixed error in sin and atan2, which is
// large beside so small an angle: every substep took a little of the spin (a 4090 lost a fifth in half a second). Small
// angles use the series, exact to a float's last digit.
float4 qexp(float3 w)
{
    float a2 = dot(w, w);
    if (a2 < 0.04) return float4(w * (0.5 - a2 * (1.0 / 48.0 - a2 / 3840.0)), 1.0 - a2 * (0.125 - a2 * (1.0 / 384.0 - a2 / 46080.0)));
    float a = sqrt(a2);
    return float4(w * (sin(0.5 * a) / a), cos(0.5 * a));
}
float3 qlog(float4 q)
{
    if (q.w < 0.0) q = -q;
    float s2 = dot(q.xyz, q.xyz), t2 = s2 / (q.w * q.w);
    if (t2 < 0.01) return q.xyz * (2.0 / q.w * (1.0 - t2 * (1.0 / 3.0 - t2 * (0.2 - t2 / 7.0))));
    float s = sqrt(s2);
    return q.xyz * (2.0 * atan2(s, q.w) / s);
}
float3x3 rotm(float4 q)
{
    float3 a = qrot(q, float3(1, 0, 0)), b = qrot(q, float3(0, 1, 0)), c = qrot(q, float3(0, 0, 1));
    return float3x3(a.x, b.x, c.x, a.y, b.y, c.y, a.z, b.z, c.z);
}
float3x3 skew(float3 a) { return float3x3(0.0, -a.z, a.y, a.z, 0.0, -a.x, -a.y, a.x, 0.0); }
float3x3 outer(float3 a, float3 b) { return float3x3(a.x * b.x, a.x * b.y, a.x * b.z, a.y * b.x, a.y * b.y, a.y * b.z, a.z * b.x, a.z * b.y, a.z * b.z); }
float3x3 eye(float s) { return float3x3(s, 0, 0, 0, s, 0, 0, 0, s); }
float3x3 inertia_own(Rigid* s, int i)
{
    float* p = s.inertia + 6 * i;
    return float3x3(p[0], p[3], p[4], p[3], p[1], p[5], p[4], p[5], p[2]);
}
float3 solve3(float3x3 A, float3 b)
{
    float3 c0 = float3(A[0][0], A[1][0], A[2][0]), c1 = float3(A[0][1], A[1][1], A[2][1]), c2 = float3(A[0][2], A[1][2], A[2][2]);
    float d = dot(c0, cross(c1, c2));
    if (abs(d) < 1.0e-37) return float3(0);
    return float3(dot(b, cross(c1, c2)), dot(c0, cross(b, c2)), dot(c0, cross(c1, b))) / d;
}
void basis(float3 n, out float3 t1, out float3 t2)
{
    float3 a = abs(n.x) < 0.57 ? float3(1, 0, 0) : float3(0, 1, 0);
    t1 = normalize(cross(a, n));
    t2 = cross(n, t1);
}
bool moves(Rigid* s, int i) { return i >= 0 && i < s.nb && s.held[i] == 0; }
float inv_mass(Rigid* s, int i) { return moves(s, i) ? 1.0 / s.mass[i] : 0.0; }
// the mass two bodies meet with. Where neither moves (one sleeps on the ground) it is as if they did: this step may wake them
float met_mass(Rigid* s, int a, int b)
{
    float w = inv_mass(s, a) + inv_mass(s, b);
    if (w <= 0.0) w = (a < s.nb ? 1.0 / s.mass[a] : 0.0) + (b < s.nb ? 1.0 / s.mass[b] : 0.0);
    return 1.0 / max(w, 1.0e-12);
}

// ---- broad phase -------------------------------------------------------------------------------------------------
[shader("compute")][numthreads(64, 1, 1)]
void rb_aabb(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i >= s.ng) return;
    float* gs = s.gsize + 8 * i;
    float4 q = ld4(s.q, i);
    float3 c = ld3(s.x, i) + qrot(q, at3(gs));
    float3x3 R = rotm(q);
    float3 he = at3(gs + 3);
    float3 e = float3(dot(abs(R[0]), he), dot(abs(R[1]), he), dot(abs(R[2]), he)) + s.margin;
    float3 sweep = float3(0);
    if (i < s.nb)
    {
        float* v = s.v + 6 * i;
        sweep = at3(v) * pc.h;
        e += min(length(at3(v + 3)) * pc.h, 1.0) * gs[7];
    }
    if (s.geom[8 * i + 6] == 1) { c = float3(0); e = float3(BIG); }
    float3 lo = min(c, c + sweep) - e, hi = max(c, c + sweep) + e;
    put3(s.aabb + 6 * i, lo);
    put3(s.aabb + 6 * i + 3, hi);
    if (i < s.nb && s.bvh != nullptr) { st3(s.bvh_lo, i, lo); st3(s.bvh_hi, i, hi); }
}

bool alert(Rigid* s, int i) { return (s.held[i] & 1) != 0 && (s.wake[s.island[i]] & 2) != 0; }
bool wanted(Rigid* s, int i, int j)
{
    float* a = s.aabb + 6 * i;
    float* b = s.aabb + 6 * j;
    if (a[0] > b[3] || b[0] > a[3] || a[1] > b[4] || b[1] > a[4] || a[2] > b[5] || b[2] > a[5]) return false;
    if ((s.held[i] & 4) != 0 || (j < s.nb && (s.held[j] & 4) != 0)) return false;
    // two bodies at rest are left alone, unless something awake came near their island: if it wakes in this step,
    // it needs its floor and neighbours at once
    if (!moves(s, i) && !moves(s, j) && !alert(s, i) && !(j < s.nb && alert(s, j))) return false;
    return meets(s, i, j);
}
bool meets(Rigid* s, int i, int j)
{
    float* a = s.aabb + 6 * i;
    float* b = s.aabb + 6 * j;
    if (s.geom[8 * j + 6] == 1)  // a plane: the box's lowest corner against it
    {
        float3 n = qrot(ld4(s.q, j), float3(0, 0, 1));
        float3 lo = at3(a), hi = at3(a + 3);
        float3 p = select(n > 0.0, lo, hi);
        if (dot(n, p - ld3(s.x, j)) > 0.0) return false;
    }
    for (int k = s.skip_at[i]; k < s.skip_at[i + 1]; ++k)
        if (s.skip[2 * k] == j && (s.skip[2 * k + 1] < 0 || s.broken[s.skip[2 * k + 1]] == 0)) return false;
    return true;
}

// sleeping islands that an awake body came near
[shader("compute")][numthreads(16, 1, 1)]
void rb_alert(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i >= s.nb || (s.held[i] & 1) == 0) return;
    float* a = s.aabb + 6 * i;
    if (s.bvh != nullptr)
    {
        BvhQuery q = bvh_query_aabb(*s.bvh, at3(a), at3(a + 3));
        int k;
        bool near = false;
        while (!near && q.next(k)) near = moves(s, k);
        if (near) InterlockedOr(s.wake[s.island[i]], 2);
        return;
    }
    for (int j = 0; j < s.nb; ++j)
    {
        float* b = s.aabb + 6 * j;
        if (!moves(s, j) || a[0] > b[3] || b[0] > a[3] || a[1] > b[4] || b[1] > a[4] || a[2] > b[5] || b[2] > a[5]) continue;
        InterlockedOr(s.wake[s.island[i]], 2);
        return;
    }
}

// A bit per body and later geom: is that pair wanted? One thread for 32 geoms, so no thread walks the whole scene
[shader("compute")][numthreads(64, 1, 1)]
void rb_pair_mask(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    Rigid* s = pc.s;
    uint words = uint(s.ng + 31) / 32, t = (gid.y * 65535u + gid.x) * 64u + gi;
    int i = int(t / words), w = int(t % words);
    if (i >= s.nb) return;
    uint m = 0;
    for (int j = max(32 * w, i + 1); j < min(32 * w + 32, s.ng); ++j)
        if (wanted(s, i, j)) m |= 1u << (j & 31);
    s.pair_mask[t] = m;
}

[shader("compute")][numthreads(64, 1, 1)]
void rb_pair_count(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x), words = (s.ng + 31) / 32;
    if (i > s.nb) return;
    uint n = 0;
    if (i < s.nb)
        for (int w = (i + 1) / 32; w < words; ++w) n += countbits(s.pair_mask[i * words + w]);
    s.pair_n[i] = n;
}

// the same pairs from the tree: bodies through it, the few fixed shapes one by one
[shader("compute")][numthreads(16, 1, 1)]
void rb_tree_count(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i > s.nb) return;
    uint n = 0;
    if (i < s.nb)
    {
        BvhQuery q = bvh_query_aabb(*s.bvh, at3(s.aabb + 6 * i), at3(s.aabb + 6 * i + 3));
        int j;
        while (q.next(j)) if (j > i && wanted(s, i, j)) ++n;
        for (j = s.nb; j < s.ng; ++j) if (wanted(s, i, j)) ++n;
    }
    s.pair_n[i] = n;
}
[shader("compute")][numthreads(16, 1, 1)]
void rb_tree_write(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i > s.nb) return;
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    uint k = s.pair_n[i];
    at[i] = min(k, uint(s.cap));
    if (i == s.nb)
    {
        s.counters[2] = max(s.counters[2], int(k));
        return;
    }
    int room = int(min(s.pair_n[i + 1], uint(s.cap))) - int(k), n = 0;
    if (room <= 0) return;
    int* p = (int*)(s.pair + (pc.par * s.cap + int(k)) * PAIR);
    BvhQuery q = bvh_query_aabb(*s.bvh, at3(s.aabb + 6 * i), at3(s.aabb + 6 * i + 3));
    int j;
    while (q.next(j)) if (j > i && n < room && wanted(s, i, j)) p[PAIR * n++ + 1] = j;
    // the tree gives them in any order: sort (Shell's, in place)
    for (int g = n / 2; g > 0; g /= 2)
        for (int a = g; a < n; ++a)
        {
            int v = p[PAIR * a + 1], b = a;
            for (; b >= g && p[PAIR * (b - g) + 1] > v; b -= g) p[PAIR * b + 1] = p[PAIR * (b - g) + 1];
            p[PAIR * b + 1] = v;
        }
    for (j = s.nb; j < s.ng; ++j) if (n < room && wanted(s, i, j)) p[PAIR * n++ + 1] = j;
    for (int c = 0; c < n; ++c) p[PAIR * c] = i;
}

// pair_n holds the scan of itself now
[shader("compute")][numthreads(64, 1, 1)]
void rb_pair_write(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x), words = (s.ng + 31) / 32;
    if (i > s.nb) return;
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    uint k = s.pair_n[i];
    at[i] = min(k, uint(s.cap));
    if (i == s.nb)
    {
        s.counters[2] = max(s.counters[2], int(k));
        return;
    }
    for (int w = (i + 1) / 32; w < words; ++w)
        for (uint m = s.pair_mask[i * words + w]; m != 0; m &= m - 1, ++k)
            if (k < uint(s.cap))
            {
                float* p = s.pair + (pc.par * s.cap + int(k)) * PAIR;
                p[0] = asfloat(i);
                p[1] = asfloat(32 * w + int(firstbitlow(m)));
            }
}

// ---- narrow phase ------------------------------------------------------------------------------------------------
struct Hull { int v, nv, f, nf, e, ne; };
Hull hull(Rigid* s, int i)
{
    int* g = s.geom + 8 * i;
    Hull h;
    h.v = g[0]; h.nv = g[1]; h.f = g[2]; h.nf = g[3]; h.e = g[4]; h.ne = g[5];
    return h;
}
struct Manifold
{
    int n;
    float3 pa[4];   // world points on a and on b
    float3 pb[4];
};

// deepest face of A against B's corners; (R, t) takes B's frame to A's. `stop`: separation beyond which nothing touches
float face_query(Rigid* s, Hull A, Hull B, float3x3 R, float3 t, float stop, out int face)
{
    float best = -BIG;
    face = -1;
    for (int k = 0; k < A.nf; ++k)
    {
        float4 pl = ld4(s.faces, A.f + k);
        float3 n = mul(pl.xyz, R);  // R^T n
        float m = BIG;
        for (int c = 0; c < B.nv; ++c) m = min(m, dot(n, ld3(s.verts, B.v + c)));
        m += dot(pl.xyz, t) - pl.w;
        if (m > best) { best = m; face = k; if (best > stop) return best; }
    }
    return best;
}

float edge_query(Rigid* s, Hull A, Hull B, float3x3 R, float3 t, float stop, out float3 axis, out int ea, out int eb)
{
    float best = -BIG;
    ea = -1; eb = -1; axis = float3(0);
    for (int i = 0; i < A.ne; ++i)
    {
        int* e = s.edges + 4 * (A.e + i);
        float3 a0 = ld3(s.verts, A.v + e[0]), da = ld3(s.verts, A.v + e[1]) - a0;
        float3 a = ld4(s.faces, A.f + e[2]).xyz, b = ld4(s.faces, A.f + e[3]).xyz;
        float3 bxa = cross(b, a);
        for (int j = 0; j < B.ne; ++j)
        {
            int* g = s.edges + 4 * (B.e + j);
            float3 c = -mul(R, ld4(s.faces, B.f + g[2]).xyz), d = -mul(R, ld4(s.faces, B.f + g[3]).xyz);
            float cba = dot(c, bxa), dba = dot(d, bxa);
            if (cba * dba >= 0.0) continue;
            float3 dxc = cross(d, c);
            float adc = dot(a, dxc), bdc = dot(b, dxc);
            if (adc * bdc >= 0.0 || cba * bdc <= 0.0) continue;
            float3 b0 = mul(R, ld3(s.verts, B.v + g[0])) + t;
            float3 db = mul(R, ld3(s.verts, B.v + g[1])) + t - b0;
            float3 n = cross(da, db);
            float l = length(n);
            if (l < 1.0e-3 * length(da) * length(db)) continue;
            n /= l;
            if (dot(n, a + b) < 0.0) n = -n;
            float sep = dot(n, b0 - a0);
            if (sep > best) { best = sep; axis = n; ea = i; eb = j; if (best > stop) return best; }
        }
    }
    return best;
}

// keep the four that span the patch best: the deepest, the furthest from it, then the largest triangle each side
void reduce(float3 p[MAXP], float d[MAXP], int n, float3 nrm, out int keep[4], out int count)
{
    keep = { 0, 1, 2, 3 };
    count = n;
    if (n <= 4) return;
    count = 0;
    int a = 0;
    for (int i = 1; i < n; ++i) if (d[i] < d[a] - 1.0e-6) a = i;
    int b = -1;
    float m = 1.0e-12;
    for (int i = 0; i < n; ++i) { float l = dot(p[i] - p[a], p[i] - p[a]); if (l > m * 1.0001) { m = l; b = i; } }
    keep[count++] = a;
    if (b < 0) return;
    keep[count++] = b;
    int c = -1, e = -1;
    float hi = 1.0e-10, lo = -1.0e-10;
    for (int i = 0; i < n; ++i)
    {
        float ar = dot(nrm, cross(p[b] - p[a], p[i] - p[a]));
        if (ar > hi * 1.0001) { hi = ar; c = i; }
        if (ar < lo * 1.0001) { lo = ar; e = i; }
    }
    if (c >= 0) keep[count++] = c;
    if (e >= 0) keep[count++] = e;
}

// world normal from b towards a
bool collide(Rigid* s, int ia, int ib, float reach, out float3 n, out Manifold m)
{
    m.n = 0;
    m.pa = { float3(0), float3(0), float3(0), float3(0) };
    m.pb = m.pa;
    n = float3(0, 0, 1);
    Hull A = hull(s, ia), B = hull(s, ib);
    float3 xa = ld3(s.x, ia), xb = ld3(s.x, ib);
    float4 qa = ld4(s.q, ia), qb = ld4(s.q, ib);
    float3 P[MAXP] = {};
    float D[MAXP] = {};
    int cnt = 0;
    int keep[4];
    int kn;
    if (s.geom[8 * ib + 6] == 1)
    {
        n = qrot(qb, float3(0, 0, 1));
        for (int c = 0; c < A.nv; ++c)
        {
            float3 p = xa + qrot(qa, ld3(s.verts, A.v + c));
            float d = dot(n, p - xb);
            if (d < reach && cnt < MAXP) { P[cnt] = p; D[cnt++] = d; }
        }
        if (cnt == 0) return false;
        reduce(P, D, cnt, n, keep, kn);
        m.n = kn;
        for (int k = 0; k < kn; ++k) { m.pa[k] = P[keep[k]]; m.pb[k] = P[keep[k]] - n * D[keep[k]]; }
        return true;
    }
    float3x3 Ra = rotm(qa), Rb = rotm(qb);
    float3x3 R = mul(transpose(Ra), Rb);
    float3 t = mul(transpose(Ra), xb - xa);
    int fa, fb;
    float sa = face_query(s, A, B, R, t, reach, fa);
    if (sa > reach) return false;
    float sb = face_query(s, B, A, transpose(R), -mul(transpose(R), t), reach, fb);
    if (sb > reach) return false;
    float3 ax;
    int ea, eb;
    float se = edge_query(s, A, B, R, t, reach, ax, ea, eb);
    if (se > reach) return false;
    float face = max(sa, sb);
    if (ea >= 0 && se > face + 0.05 * abs(face) + 5.0e-5)
    {
        // edge against edge: the closest points of the two edges
        int* e = s.edges + 4 * (A.e + ea);
        int* g = s.edges + 4 * (B.e + eb);
        float3 p0 = xa + mul(Ra, ld3(s.verts, A.v + e[0])), d0 = xa + mul(Ra, ld3(s.verts, A.v + e[1])) - p0;
        float3 p1 = xb + mul(Rb, ld3(s.verts, B.v + g[0])), d1 = xb + mul(Rb, ld3(s.verts, B.v + g[1])) - p1;
        float3 r = p0 - p1;
        float aa = dot(d0, d0), ee = dot(d1, d1), f = dot(d1, r), c = dot(d0, r), bb = dot(d0, d1);
        float den = max(aa * ee - bb * bb, 1.0e-20);
        float u = clamp((bb * f - c * ee) / den, 0.0, 1.0);
        float w = clamp((bb * u + f) / ee, 0.0, 1.0);
        n = -mul(Ra, ax);
        m.n = 1;
        m.pa[0] = p0 + u * d0;
        m.pb[0] = p1 + w * d1;
        return true;
    }
    bool flip = sb > sa + 0.02 * abs(sa) + 2.0e-5;  // b's face is the reference
    Hull F = flip ? B : A, I = flip ? A : B;
    float3x3 RF = flip ? Rb : Ra, RI = flip ? Ra : Rb;
    float3 xF = flip ? xb : xa, xI = flip ? xa : xb;
    int rf = flip ? fb : fa;
    float4 pl = ld4(s.faces, F.f + rf);
    float3 fn = mul(RF, pl.xyz);
    // incident face: the one facing it most
    int inc = 0;
    float least = BIG;
    float3 ln = mul(fn, RI);
    for (int k = 0; k < I.nf; ++k) { float d = dot(ln, ld4(s.faces, I.f + k).xyz); if (d < least - 1.0e-6) { least = d; inc = k; } }
    int ls = s.loops[2 * (I.f + inc)], lc = min(s.loops[2 * (I.f + inc) + 1], 24);
    for (int k = 0; k < lc; ++k) P[k] = xI + mul(RI, ld3(s.verts, I.v + s.loop[ls + k]));
    cnt = lc;
    int rs = s.loops[2 * (F.f + rf)], rc = s.loops[2 * (F.f + rf) + 1];
    float3 prev = xF + mul(RF, ld3(s.verts, F.v + s.loop[rs + rc - 1]));
    float3 Q[MAXP] = {};
    for (int k = 0; k < rc && cnt > 0; ++k)
    {
        float3 cur = xF + mul(RF, ld3(s.verts, F.v + s.loop[rs + k]));
        float3 side = cross(cur - prev, fn);
        side /= max(length(side), 1.0e-20);
        int o = 0;
        float3 a = P[cnt - 1];
        float da = dot(side, a - prev);
        for (int c = 0; c < cnt; ++c)
        {
            float3 b = P[c];
            float db = dot(side, b - prev);
            if ((da <= 0.0) != (db <= 0.0) && o < MAXP) Q[o++] = a + (b - a) * (da / (da - db));
            if (db <= 0.0 && o < MAXP) Q[o++] = b;
            a = b;
            da = db;
        }
        for (int c = 0; c < o; ++c) P[c] = Q[c];
        cnt = o;
        prev = cur;
    }
    float off = dot(fn, xF) + pl.w;
    int o = 0;
    for (int c = 0; c < cnt; ++c)
    {
        float d = dot(fn, P[c]) - off;
        if (d < reach) { P[o] = P[c]; D[o++] = d; }
    }
    if (o == 0) return false;
    reduce(P, D, o, fn, keep, kn);
    m.n = kn;
    n = flip ? fn : -fn;
    for (int k = 0; k < kn; ++k)
    {
        float3 on = P[keep[k]] - fn * D[keep[k]];
        m.pa[k] = flip ? P[keep[k]] : on;
        m.pb[k] = flip ? on : P[keep[k]];
    }
    return true;
}

[shader("compute")][numthreads(8, 1, 1)]
void rb_collide(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    uint k = tid.x;
    if (k >= at[s.nb]) return;
    float* p = s.pair + (pc.par * s.cap + int(k)) * PAIR;
    int a = asint(p[0]), b = asint(p[1]);
    float3 va = at3(s.v + 6 * a), vb = b < s.nb ? at3(s.v + 6 * b) : float3(0);
    float wr = length(at3(s.v + 6 * a + 3)) * s.gsize[8 * a + 7] + (b < s.nb ? length(at3(s.v + 6 * b + 3)) * s.gsize[8 * b + 7] : 0.0);
    float reach = s.margin + (length(va - vb) + wr) * pc.h;
    float3 n;
    Manifold m;
    bool hit = collide(s, a, b, reach, n, m);
    p[2] = asfloat(hit ? m.n : 0);
    p[3] = asfloat(0);
    if (!hit)  // nothing left over from another pair, so a run's buffers (and its checkpoints) repeat bit for bit
    {
        for (int e = 4; e < PAIR; ++e) p[e] = 0.0;
        return;
    }
    for (int e = 16 + PT * m.n; e < PAIR; ++e) p[e] = 0.0;
    put3(p + 4, n);
    p[7] = 0.5 * (s.gsize[8 * a + 6] + s.gsize[8 * b + 6]);
    float3 t1, t2;
    basis(n, t1, t2);
    float3 xa = ld3(s.x, a), xb = ld3(s.x, b);
    float4 qa = ld4(s.q, a), qb = ld4(s.q, b);
    // the same pair in the last step: its owner's pairs are sorted by the other body
    uint* was = s.pair_at + (1 - pc.par) * (s.nb + 1);
    int lo = int(was[a]), hi = int(was[a + 1]);
    float* old = nullptr;
    while (lo < hi)
    {
        int mid = (lo + hi) / 2;
        float* o = s.pair + ((1 - pc.par) * s.cap + mid) * PAIR;
        int j = asint(o[1]);
        if (j == b) { old = o; break; }
        if (j < b) lo = mid + 1; else hi = mid;
    }
    float meff = met_mass(s, a, b);
    float near = 0.15 * min(s.gsize[8 * a + 7], s.gsize[8 * b + 7]);
    near = near * near;
    float hop = max(s.traits[4 * a], s.traits[4 * b]);
    int used = 0;
    bool touch = false;
    for (int c = 0; c < m.n; ++c)
    {
        float* d = p + 16 + PT * c;
        float3 ra = qrot(qinv(qa), m.pa[c] - xa), rb = qrot(qinv(qb), m.pb[c] - xb);
        float3 lam = float3(0);
        float rho = s.rho0 * meff, was_n = 0.0;
        if (old != nullptr)
        {
            int hitc = -1;
            float best = near;
            int on = asint(old[2]);
            for (int o = 0; o < on; ++o)
            {
                if ((used & (1 << o)) != 0) continue;
                float3 e = at3(old + 16 + PT * o) - ra;
                if (dot(e, e) < best) { best = dot(e, e); hitc = o; }
            }
            if (hitc >= 0)
            {
                used |= 1 << hitc;
                float* o = old + 16 + PT * hitc;
                float3 on3 = at3(old + 4), o1, o2;
                basis(on3, o1, o2);
                float3 F = on3 * o[9] + o1 * o[10] + o2 * o[11];
                lam = s.gamma * float3(max(dot(F, n), 0.0), dot(F, t1), dot(F, t2));
                // a blow is no guide to the next step's load: start from at most twice the load before it
                float most = 2.0 * o[14] + meff * s.weight_g * pc.h * pc.h;
                if (lam.x > most) lam *= most / lam.x;
                was_n = o[9];
                rho = clamp(o[12] * 0.7, rho, s.rho_max * meff);
                // held by friction: keep its old anchors, so it does not creep down a slope
                float3 oa = at3(o), ob = at3(o + 3);
                float3 dd = xa + qrot(qa, oa) - xb - qrot(qb, ob);
                float slip = length(dd - n * dot(dd, n));
                float want = dot(m.pa[c] - m.pb[c], n);
                if (asint(o[13]) == 1 && slip < 1.0e-3 && abs(dot(dd, n) - want) < 2.0e-4 && best < 1.0e-2 * near) { ra = oa; rb = ob; }
            }
        }
        float3 d0 = xa + qrot(qa, ra) - xb - qrot(qb, rb);
        put3(d, ra);
        put3(d + 3, rb);
        d[6] = dot(d0, n); d[7] = dot(d0, t1); d[8] = dot(d0, t2);
        put3(d + 9, lam);
        d[12] = rho;
        d[13] = asfloat(0);
        d[14] = was_n;
        d[15] = 0.0;
        // touching, or about to within this step
        float3 u = va + cross(at3(s.v + 6 * a + 3), qrot(qa, ra));
        if (b < s.nb) u -= vb + cross(at3(s.v + 6 * b + 3), qrot(qb, rb));
        float un = dot(u, n);
        if (d[6] + min(un, 0.0) * pc.h < 1.0e-4) touch = true;
        // it bounces: how far apart the points are to be after this step, so that they part at that share of the speed
        if (hop > 0.0 && un < -BOUNCE_FROM && d[6] + un * pc.h < 0.0) d[15] = d[6] - hop * un * pc.h;
    }
    p[3] = asfloat(touch ? 1 : 0);
}

// ---- sleep --------------------------------------------------------------------------------------------------------
[shader("compute")][numthreads(64, 1, 1)]
void rb_wake_mark(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    uint k = tid.x;
    if (k < uint(s.nb) && (s.held[k] & 1) != 0)
    {
        float3 d = at3(s.force + 6 * k) - at3(s.slept + 6 * k);
        if (length(d) > s.share * s.mass[k] * s.weight_g) InterlockedOr(s.wake[s.island[k]], 1);
    }
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    if (k >= at[s.nb]) return;
    float* p = s.pair + (pc.par * s.cap + int(k)) * PAIR;
    if (asint(p[3]) == 0) return;
    int a = asint(p[0]), b = asint(p[1]);
    if (b >= s.nb) return;
    bool sa = (s.held[a] & 1) != 0, sb = (s.held[b] & 1) != 0;
    if (sa && s.held[b] == 0) InterlockedOr(s.wake[s.island[a]], 1);
    if (sb && s.held[a] == 0) InterlockedOr(s.wake[s.island[b]], 1);
}
[shader("compute")][numthreads(64, 1, 1)]
void rb_wake_apply(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i >= s.nb || (s.held[i] & 1) == 0 || (s.wake[s.island[i]] & 1) == 0) return;
    s.held[i] &= ~1;
    s.quiet[i] = 0.0;
}

// ---- start of the step -------------------------------------------------------------------------------------------
[shader("compute")][numthreads(64, 1, 1)]
void rb_predict(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i < s.nbond)  // bonds: keep last step's forces as the first guess
    {
        float* l = s.blam + 8 * i;
        if (s.broken[i] != 0) for (int c = 0; c < 6; ++c) l[c] = 0.0;
    }
    if (i >= s.nb) return;
    s.wake[i] = 0;
    float3 x = ld3(s.x, i);
    float4 q = ld4(s.q, i);
    st3(s.xd, i, float3(0));
    st4(s.q0, i, q);
    st3(s.yx, i, float3(0));
    st4(s.yq, i, q);
    if (!moves(s, i)) return;
    float h = pc.h;
    float* v = s.v + 6 * i;
    float* f = s.force + 6 * i;
    float3 a = float3(s.gx, s.gy, s.gz) + at3(f) / s.mass[i];
    float3 y = (at3(v) + a * h) * h;
    // the free spin, gyroscopic term taken implicitly (one Newton step), so a tumbling shard never gains energy
    float3x3 I = inertia_own(s, i);
    float3 w = qrot(qinv(q), at3(v + 3));
    w += solve3(I, qrot(qinv(q), at3(f + 3))) * h;
    float3 Iw = mul(I, w);
    w -= solve3(I + h * (mul(skew(w), I) - skew(Iw)), h * cross(w, Iw));
    float4 yq = normalize(qmul(qexp(qrot(q, w) * h), q));
    st3(s.yx, i, y);
    st4(s.yq, i, yq);
    // first guess: as much of the pull as the body followed last step (none at rest, all of it in free fall)
    float3 v0 = at3(v);
    float w0 = clamp(dot(v0 - ld3(s.vprev, i), a) / max(dot(a, a) * h, 1.0e-20), 0.0, 1.0);
    st3(s.vprev, i, v0);
    st3(s.xd, i, (v0 + a * (h * w0)) * h);
    st4(s.q, i, yq);
}

// ---- pairs by body, colours -------------------------------------------------------------------------------------
[shader("compute")][numthreads(64, 1, 1)]
void rb_adj_clear(uint3 tid: SV_DispatchThreadID) { if (tid.x <= uint(pc.s.nb)) pc.s.rev_n[tid.x] = 0; }

[shader("compute")][numthreads(64, 1, 1)]
void rb_adj_count(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    if (tid.x >= at[s.nb]) return;
    float* p = s.pair + (pc.par * s.cap + int(tid.x)) * PAIR;
    int b = asint(p[1]);
    if (asint(p[2]) == 0 || b >= s.nb) return;
    InterlockedAdd(s.rev_n[b], 1);
}
// rev_at = scan of rev_n; rev_n becomes the fill cursor
[shader("compute")][numthreads(64, 1, 1)]
void rb_adj_fill(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    if (tid.x >= at[s.nb]) return;
    float* p = s.pair + (pc.par * s.cap + int(tid.x)) * PAIR;
    int b = asint(p[1]);
    if (asint(p[2]) == 0 || b >= s.nb) return;
    uint k;
    InterlockedAdd(s.rev_n[b], 1, k);
    s.rev[s.rev_at[b] + k] = int(tid.x);
}
void sift(int* a, int root, int end)
{
    while (2 * root + 1 < end)
    {
        int c = 2 * root + 1;
        if (c + 1 < end && a[c] < a[c + 1]) c++;
        if (a[root] >= a[c]) return;
        int t = a[root]; a[root] = a[c]; a[c] = t;
        root = c;
    }
}
// threads fill the lists in any order: sort them, so sums run in one order on every GPU
[shader("compute")][numthreads(16, 1, 1)]
void rb_adj_sort(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x >= uint(s.nb)) return;
    int* a = s.rev + s.rev_at[tid.x];
    int n = int(s.rev_n[tid.x]);
    for (int r = n / 2 - 1; r >= 0; --r) sift(a, r, n);
    for (int e = n - 1; e > 0; --e)
    {
        int t = a[0]; a[0] = a[e]; a[e] = t;
        sift(a, 0, e);
    }
}

uint rank_of(int i) { uint x = uint(i) * 2654435761u; x ^= x >> 15; x *= 2246822519u; return x ^ (x >> 13); }
bool before(int i, int j) { uint a = rank_of(i), b = rank_of(j); return a > b || (a == b && i > j); }

struct Seen { uint2 taken; bool wait; bool clash; };
void see(Rigid* s, int* col, int i, int mine, int j, inout Seen r)
{
    if (j < 0 || j >= s.nb || j == i || !moves(s, j)) return;
    int c = col[j];
    if (c < 0) { if (before(j, i)) r.wait = true; return; }
    if (c < 32) r.taken.x |= 1u << c; else if (c < 64) r.taken.y |= 1u << (c - 32);
    if (c == mine && before(j, i)) r.clash = true;
}
Seen look(Rigid* s, int* col, int i, int mine)
{
    Seen r;
    r.taken = uint2(0); r.wait = false; r.clash = false;
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    for (uint k = at[i]; k < at[i + 1]; ++k)
    {
        float* p = s.pair + (pc.par * s.cap + int(k)) * PAIR;
        if (asint(p[2]) != 0) see(s, col, i, mine, asint(p[1]), r);
    }
    for (uint k = 0; k < s.rev_n[i]; ++k)
        see(s, col, i, mine, asint(s.pair[(pc.par * s.cap + s.rev[s.rev_at[i] + k]) * PAIR]), r);
    for (int k = s.bond_at[i]; k < s.bond_at[i + 1]; ++k)
    {
        int b = s.bond_of[k] >> 1;
        if (s.broken[b] == 0) see(s, col, i, mine, s.bond[4 * b + 1 - (s.bond_of[k] & 1)], r);
    }
    return r;
}
// keep last step's colours where they still fit; a: round (0 = drop clashes), b: which half is read
[shader("compute")][numthreads(16, 1, 1)]
void rb_colour(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i >= s.nb) return;
    int* src = s.col + pc.b * s.nb;
    int* dst = s.col + (1 - pc.b) * s.nb;
    int c = src[i];
    if (pc.a == 0)
    {
        if (c >= 0 && moves(s, i) && look(s, src, i, c).clash) c = -1;
        dst[i] = c;
        return;
    }
    if (c < 0 && moves(s, i))
    {
        Seen r = look(s, src, i, -2);
        if (!r.wait)
        {
            uint f = ~r.taken.x;
            c = f != 0 ? int(firstbitlow(f)) : (~r.taken.y != 0 ? 32 + int(firstbitlow(~r.taken.y)) : 63);
        }
    }
    dst[i] = c;
}
int colour_of(Rigid* s, int i)
{
    int c = s.col[pc.b * s.nb + i];
    return c < 0 || c >= s.n_col ? LATE : c;
}
[shader("compute")][numthreads(32, 1, 1)]
void rb_order_clear(uint3 tid: SV_DispatchThreadID) { if (tid.x <= uint(LATE)) pc.s.col_n[tid.x] = 0; }
[shader("compute")][numthreads(64, 1, 1)]
void rb_order_count(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x >= uint(s.nb) || !moves(s, int(tid.x))) return;
    int c = colour_of(s, int(tid.x));
    InterlockedAdd(s.col_n[c], 1);
    InterlockedMax(s.counters[5], min(s.col[pc.b * s.nb + int(tid.x)] + 1, LATE));
    if (c == LATE) InterlockedAdd(s.counters[3], 1);
}
[shader("compute")][numthreads(1, 1, 1)]
void rb_order_args(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x != 0) return;
    uint at = 0;
    for (int c = 0; c <= LATE; ++c)
    {
        uint n = s.col_n[c];
        s.args[4 * c] = (n + 7) / 8; s.args[4 * c + 1] = 1; s.args[4 * c + 2] = 1; s.args[4 * c + 3] = at;
        at += n;
        s.col_n[c] = 0;
    }
}
[shader("compute")][numthreads(64, 1, 1)]
void rb_order_fill(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x >= uint(s.nb) || !moves(s, int(tid.x))) return;
    int c = colour_of(s, int(tid.x));
    uint k;
    InterlockedAdd(s.col_n[c], 1, k);
    s.order[s.args[4 * c + 3] + k] = int(tid.x);
}

// ---- the solve ----------------------------------------------------------------------------------------------------
struct Sys { float3x3 A, B, D; float3 f, t; };  // [A B; B^T D] (dx, dw) = (f, t)

// a point force F at arm r with stiffness K
void add_point(inout Sys y, float3 r, float3 F, float3x3 K)
{
    y.f += F;
    y.t += cross(r, F);
    float3x3 S = skew(r);
    float3x3 KS = mul(K, S);        // dF = -K (dx + dw x r) = -K dx + K [r] dw
    y.A += K;
    y.B -= KS;
    y.D -= mul(S, KS);              // [r]^T K [r] = -[r] K [r]
}

// Where bodies are while a step is solved is x (the step's start) + xd (what they moved since). The two stay apart until
// rb_end: a body 2 m from the origin is known to 0.2 um, and a substep's own fall at 1/1152 s is only 7 um, so a load
// on a joint read from the sum would be off by several percent.
// From b's point to a's, ra and rb the arms: the large terms cancel first, then the moves are added.
float3 between(Rigid* s, int a, int b, float3 ra, float3 rb)
{
    float3 xa = a >= 0 ? ld3(s.x, a) : float3(0), xb = b >= 0 ? ld3(s.x, b) : float3(0);
    float3 da = a >= 0 ? ld3(s.xd, a) + ld3(s.lo, a) : float3(0), db = b >= 0 ? ld3(s.xd, b) + ld3(s.lo, b) : float3(0);
    // precise: a driver that reorders the sum in one kernel and not in another makes the bond's force differ between them
    precise float3 apart = xa - xb, arms = ra - rb, rest = apart + arms, moved = da - db, u = rest + moved;
    return u;
}

// how deep a contact may still be after the step that starts ``depth`` (< 0) deep
float deep(Rigid* s, float depth)
{
    float d = min(depth, 0.0), slow = s.alpha * d;
    return s.part > 0.0 ? min(slow, d + s.part * pc.h) : slow;
}

// where a contact is held off to, along its normal
float off(Rigid* s, float* d) { return d[15] != 0.0 ? d[15] : deep(s, d[6]); }

// contact force on a at the current poses, u its point from b's; K its stiffness
float3 contact_force(Rigid* s, float* p, float* d, float3 u, out float3x3 K, out float3 l, out bool stick)
{
    float3 n = at3(p + 4), t1, t2;
    basis(n, t1, t2);
    float rho = d[12], rt = rho * s.slip_rho;
    // depth already there at the start of the step goes out slowly (alpha), so nothing pops
    float cn = dot(u, n) - off(s, d);
    float2 ct = float2(dot(u, t1) - s.alpha * d[7], dot(u, t2) - s.alpha * d[8]);
    l.x = max(d[9] - rho * cn, 0.0);
    float2 lt = float2(d[10], d[11]) - rt * ct;
    float cap = p[7] * min(d[9], l.x), m = length(lt);
    float3x3 Kt = (eye(1.0) - outer(n, n)) * rt;
    stick = m <= cap;
    if (!stick)
    {
        // sliding: the secant stiffness (a majorizer of the slip's cost), which always goes downhill; the true
        // one is zero along the slip and lets a cold start jump back and forth
        lt *= cap / max(m, 1.0e-30);
        Kt = Kt * (cap / max(m, 1.0e-30));
    }
    l.yz = lt;
    K = eye(0.0);
    // a point that is close but not pressing keeps half its stiffness: with none, a body that was just pushed clear
    // falls straight back through the face in the next iteration, and so on forever
    if (l.x > 0.0) K = outer(n, n) * rho + Kt;
    else if (cn < s.near) K = outer(n, n) * (0.5 * rho);
    return n * l.x + t1 * lt.x + t2 * lt.y;
}

// bond data (36 floats): anchor a 3, anchor b 3, rest rotation 4, axis a 3, axis b 3, normal a 3, tension,
// compression, shear, torque, stiffness (0 = rigid), angular stiffness (0 = rigid), give (0 = snaps), how much of it is
// used, lever, softens; along or about its axis: lowest, highest [m, rad], speed [m/s, rad/s], most force [N, N m];
// damping [N s/m], which of them it has (1 stops, 2 a motor), pad. Places and speeds are of b seen from a
struct BondF { float3 F, T, ra, rb; float3x3 K, Ka; };
// what a joint's stops and motor put on a, towards b: ``now`` where b is along (or about) the axis, ``went`` since the
// step's start, ``lam`` the last force; k its stiffness. One force does for all three: a stop only ever adds to the motor's
float along(float* d, float lam, float rho, float now, float went, float h2, float close, out float k)
{
    k = 0.0;
    int has = int(d[34]);
    float f = 0.0;
    if ((has & 2) != 0)
    {
        float raw = lam + rho * (went - d[31] * pc.h), most = d[32] * h2;
        f = clamp(raw, -most, most);
        k = rho * min(1.0, most / max(abs(raw), 1.0e-30));
    }
    if ((has & 1) != 0)
    {
        float over = lam + rho * (now - d[30]), under = lam + rho * (now - d[29]);
        if (over > f) { f = over; k = rho; }
        if (under < f) { f = under; k = rho; }
        // near a stop but clear of it: half the stiffness, or it falls back through in the next iteration (contact_force)
        if (f == 0.0 && (now > d[30] - close || now < d[29] + close)) k = 0.5 * rho;
    }
    return f;
}
float wrap(float a) { return a - 6.2831853 * round(a / 6.2831853); }
float turned_by(float4 q, float3 ax) { return wrap(2.0 * atan2(dot(q.xyz, ax), q.w)); }

BondF bond_force(Rigid* s, int c, float h2)
{
    float* d = s.bdata + 36 * c;
    float* l = s.blam + 8 * c;
    int a = s.bond[4 * c], b = s.bond[4 * c + 1], kind = s.bond[4 * c + 2];
    float4 qa = a >= 0 ? ld4(s.q, a) : float4(0, 0, 0, 1), qb = b >= 0 ? ld4(s.q, b) : float4(0, 0, 0, 1);
    BondF o;
    o.ra = qrot(qa, at3(d));
    o.rb = qrot(qb, at3(d + 3));
    float3 u = between(s, a, b, o.ra, o.rb);
    float3 ax = qrot(qa, at3(d + 10));
    float3x3 P = eye(1.0);
    bool slides = kind == 4 || kind == 5;
    float rho = l[6], stiff = d[23] * h2, push = 0.0, kp = 0.0;
    float3 was = at3(l), u0 = float3(0);
    if (d[33] > 0.0 || (slides && d[34] != 0.0))  // where it was at the step's start
    {
        float4 a0 = a >= 0 ? ld4(s.q0, a) : float4(0, 0, 0, 1), b0 = b >= 0 ? ld4(s.q0, b) : float4(0, 0, 0, 1);
        float3 xa = a >= 0 ? ld3(s.x, a) + ld3(s.lo, a) : float3(0), xb = b >= 0 ? ld3(s.x, b) + ld3(s.lo, b) : float3(0);
        u0 = (xa - xb) + (qrot(a0, at3(d)) - qrot(b0, at3(d + 3)));
    }
    if (slides)
    {
        if (d[34] != 0.0) push = along(d, dot(was, ax), rho, -dot(u, ax), dot(u0 - u, ax), h2, s.near, kp);
        was -= dot(was, ax) * ax;
        u -= dot(u, ax) * ax;
        P = P - outer(ax, ax);
    }
    else if (d[33] > 0.0 && stiff > 0.0)  // a damper is a spring over one step, from where the step began
    {
        float damp = d[33] * pc.h;
        u -= u0 * (damp / (stiff + damp));
        stiff += damp;
    }
    float soft = stiff > 0.0 ? 1.0 / (1.0 + rho / stiff) : 1.0;
    float3 F = (was - rho * u) * soft;
    float3 n = qrot(qa, at3(d + 16));
    float fn = clamp(dot(F, n), -d[20] * h2, d[19] * h2);
    float3 fs = F - dot(F, n) * n;
    float m = length(fs), cap = d[21] * h2;
    if (m > cap) fs *= cap / m;
    o.F = n * fn + fs + ax * push;
    o.K = P * (rho * soft) + outer(ax, ax) * kp;
    o.T = float3(0);
    o.Ka = eye(0.0);
    if (kind != 2 && kind != 3)
    {
        float3 th;
        float3x3 Pa = eye(1.0);
        bool turns = kind == 1 || kind == 5;
        if (turns) { th = cross(ax, qrot(qb, at3(d + 13))); Pa = Pa - outer(ax, ax); }
        else th = qlog(qmul(qb, qinv(qmul(qa, at4(d + 6)))));
        float ra = l[7], sa = d[24] > 0.0 ? 1.0 / (1.0 + ra / (d[24] * h2)) : 1.0;
        float3 T = (at3(l + 3) + ra * th) * sa;
        if (turns) T -= dot(T, ax) * ax;
        float tm = length(T), tc = d[22] * h2;
        if (tm > tc) T *= tc / tm;
        o.T = T;
        o.Ka = Pa * (ra * sa);
        if (kind == 1 && d[34] != 0.0)
        {
            float4 a0 = a >= 0 ? ld4(s.q0, a) : float4(0, 0, 0, 1), b0 = b >= 0 ? ld4(s.q0, b) : float4(0, 0, 0, 1);
            float now = turned_by(qmul(qb, qinv(qmul(qa, at4(d + 6)))), ax);
            float then = turned_by(qmul(b0, qinv(qmul(a0, at4(d + 6)))), qrot(a0, at3(d + 10)));
            float kt, t = along(d, dot(at3(l + 3), ax), ra, now, wrap(now - then), h2, 0.02, kt);
            o.T += ax * t;
            o.Ka += outer(ax, ax) * kt;
        }
    }
    return o;
}

void add_contacts(Rigid* s, uint k, int i, inout Sys y)
{
    float* p = s.pair + (pc.par * s.cap + int(k)) * PAIR;
    int n = asint(p[2]);
    if (n == 0) return;
    int a = asint(p[0]), b = asint(p[1]);
    float4 qa = ld4(s.q, a), qb = ld4(s.q, b);
    for (int c = 0; c < n; ++c)
    {
        float* d = p + 16 + PT * c;
        float3 ra = qrot(qa, at3(d)), rb = qrot(qb, at3(d + 3));
        float3x3 K;
        float3 l;
        bool st;
        float3 F = contact_force(s, p, d, between(s, a, b, ra, rb), K, l, st);
        if (i == a) add_point(y, ra, F, K); else add_point(y, rb, -F, K);
    }
}

void solve_body(Rigid* s, int i, out float3 x, out float4 q)  // x: what it moved since the step's start
{
    x = ld3(s.xd, i);
    q = ld4(s.q, i);
    float3x3 R = rotm(q);
    Sys y;
    y.A = eye(s.mass[i]);
    y.B = eye(0.0);
    y.D = mul(R, mul(inertia_own(s, i), transpose(R)));
    y.f = -s.mass[i] * (x - ld3(s.yx, i));
    y.t = -mul(y.D, qlog(qmul(q, qinv(ld4(s.yq, i)))));
    uint* at = s.pair_at + pc.par * (s.nb + 1);
    for (uint k = at[i]; k < at[i + 1]; ++k) add_contacts(s, k, i, y);
    for (uint k = 0; k < s.rev_n[i]; ++k) add_contacts(s, uint(s.rev[s.rev_at[i] + k]), i, y);
    float h2 = pc.h * pc.h;
    for (int k = s.bond_at[i]; k < s.bond_at[i + 1]; ++k)
    {
        int c = s.bond_of[k] >> 1;
        if (s.broken[c] != 0) continue;
        BondF o = bond_force(s, c, h2);
        bool isb = (s.bond_of[k] & 1) != 0;
        add_point(y, isb ? o.rb : o.ra, isb ? -o.F : o.F, o.K);
        y.t += isb ? -o.T : o.T;
        y.D += o.Ka;
    }
    // Schur complement on the rotation
    float3x3 Bt = transpose(y.B);
    float3 c0 = solve3(y.A, float3(y.B[0][0], y.B[1][0], y.B[2][0])), c1 = solve3(y.A, float3(y.B[0][1], y.B[1][1], y.B[2][1])),
           c2 = solve3(y.A, float3(y.B[0][2], y.B[1][2], y.B[2][2]));
    float3x3 AiB = float3x3(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z);
    float3 Aif = solve3(y.A, y.f);
    float3 dw = solve3(y.D - mul(Bt, AiB), y.t - mul(Bt, Aif));
    float3 dx = Aif - mul(AiB, dw);
    float l = length(dw);
    if (l > 0.5) dw *= 0.5 / l;
    if (!all(isfinite(dx)) || !all(isfinite(dw))) return;
    x += dx;
    q = normalize(qmul(qexp(dw), q));
}

// Bodies of one colour share nothing, so each may write its pose at once
void solve_one(Rigid* s, int i, bool late)
{
    float3 x;
    float4 q;
    solve_body(s, i, x, q);
    if (!late) { st3(s.xd, i, x); st4(s.q, i, q); return; }
    put3(s.xt + 7 * i, 0.5 * (x + ld3(s.xd, i)));  // left over: from the same poses, half a step each
    float4 o = ld4(s.q, i);
    q = normalize(dot(q, o) < 0.0 ? o - q : o + q);
    put3(s.xt + 7 * i + 3, q.xyz);
    s.xt[7 * i + 6] = q.w;
}
void take_late(Rigid* s, int i)
{
    st3(s.xd, i, at3(s.xt + 7 * i));
    st4(s.q, i, at4(s.xt + 7 * i + 3));
}
void dual_pair(Rigid* s, uint k)
{
    float* p = s.pair + (pc.par * s.cap + int(k)) * PAIR;
    int n = asint(p[2]);
    if (n == 0) return;
    int a = asint(p[0]), b = asint(p[1]);
    float4 qa = ld4(s.q, a), qb = ld4(s.q, b);
    if (!moves(s, a) && !moves(s, b)) return;  // what held them when they came to rest holds them when they wake
    float top = s.rho_max * met_mass(s, a, b);
    for (int c = 0; c < n; ++c)
    {
        float* d = p + 16 + PT * c;
        float3x3 K;
        float3 l;
        bool st;
        float3 u = between(s, a, b, qrot(qa, at3(d)), qrot(qb, at3(d + 3)));
        contact_force(s, p, d, u, K, l, st);
        float cn = dot(u, at3(p + 4)) - off(s, d);
        put3(d + 9, l);
        d[13] = asfloat(st && l.x > 0.0 ? 1 : 0);
        if (l.x > 0.0 && abs(cn) > 2.0e-6) d[12] = min(d[12] * s.ramp, top);
    }
}
void dual_bond(Rigid* s, int c)
{
    if (c >= s.nbond || s.broken[c] != 0) return;
    BondF o = bond_force(s, c, pc.h * pc.h);
    put3(s.blam + 8 * c, o.F);
    put3(s.blam + 8 * c + 3, o.T);
}

// a: colour
[shader("compute")][numthreads(8, 1, 1)]
void rb_solve(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x < s.col_n[pc.a]) solve_one(s, s.order[s.args[4 * pc.a + 3] + tid.x], pc.a == LATE);
}
[shader("compute")][numthreads(8, 1, 1)]
void rb_late(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x < s.col_n[LATE]) take_late(s, s.order[s.args[4 * LATE + 3] + tid.x]);
}
[shader("compute")][numthreads(32, 1, 1)]
void rb_dual_pair(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    if (tid.x < s.pair_at[pc.par * (s.nb + 1) + s.nb]) dual_pair(s, tid.x);
}

// All iterations of a small scene (a: how many) in one group of threads. Its colours hold a few bodies each, and on a GPU
// starting a dispatch costs several times what solving them does; inside a group the threads only wait for each other.
static const uint SWEEP = 128;
[shader("compute")][numthreads(SWEEP, 1, 1)]
void rb_sweep(uint t: SV_GroupIndex)
{
    Rigid* s = pc.s;
    uint pairs = s.pair_at[pc.par * (s.nb + 1) + s.nb];
    for (int it = 0; it < pc.a; ++it)
    {
        for (int c = 0; c <= LATE; ++c)
        {
            uint n = s.col_n[c], at = s.args[4 * c + 3];
            if (n == 0) continue;
            for (uint k = t; k < n; k += SWEEP) solve_one(s, s.order[at + k], c == LATE);
            AllMemoryBarrierWithGroupSync();
            if (c < LATE) continue;
            for (uint k = t; k < n; k += SWEEP) take_late(s, s.order[at + k]);
            AllMemoryBarrierWithGroupSync();
        }
        for (uint k = t; k < pairs; k += SWEEP) dual_pair(s, k);
        for (int k = int(t); k < s.nbond; k += int(SWEEP)) dual_bond(s, k);
        AllMemoryBarrierWithGroupSync();
    }
}
[shader("compute")][numthreads(64, 1, 1)]
void rb_dual_bond(uint3 tid: SV_DispatchThreadID) { dual_bond(pc.s, int(tid.x)); }

// ---- end of the step -----------------------------------------------------------------------------------------------
// a bond at its strength gives way for good: its rest shape follows, so what is left of the strain is what its strength
// holds. False: it has given all it had
bool flow(Rigid* s, int c, bool pulled, bool turned)
{
    float* d = s.bdata + 36 * c;
    float* l = s.blam + 8 * c;
    float inv = 1.0 / (pc.h * pc.h);
    int a = s.bond[4 * c], b = s.bond[4 * c + 1];
    float4 qa = a >= 0 ? ld4(s.q, a) : float4(0, 0, 0, 1), qb = b >= 0 ? ld4(s.q, b) : float4(0, 0, 0, 1);
    float went = 0.0;
    if (pulled)
    {
        float3 u = between(s, a, b, qrot(qa, at3(d)), qrot(qb, at3(d + 3)));
        float3 kept = d[23] > 0.0 ? -at3(l) * inv / d[23] : float3(0);
        float3 du = u - kept;
        if (dot(du, at3(l)) < 0.0)  // (against the force: the force does work on it)
        {
            put3(d + 3, at3(d + 3) + qrot(qinv(qb), du));
            went += length(du);
        }
    }
    if (turned)
    {
        float3 th = qlog(qmul(qb, qinv(qmul(qa, at4(d + 6)))));
        float3 kept = d[24] > 0.0 ? at3(l + 3) * inv / d[24] : float3(0);
        float3 dth = th - kept;
        if (dot(dth, at3(l + 3)) > 0.0)
        {
            st4(d + 6, 0, normalize(qmul(qinv(qa), qmul(qexp(-kept), qb))));
            went += length(dth) * d[27];
        }
    }
    float was = d[26];
    d[26] = was + went;
    if (d[26] >= d[25]) return false;
    if (d[28] > 0.0)
    {
        float left = (d[25] - d[26]) / (d[25] - was);
        for (int k = 19; k < 23; ++k) d[k] *= left;
    }
    return true;
}

[shader("compute")][numthreads(64, 1, 1)]
void rb_break(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int c = int(tid.x);
    if (c >= s.nbond || s.broken[c] != 0) return;
    int a = s.bond[4 * c], b = s.bond[4 * c + 1];
    if (!moves(s, a) && !moves(s, b)) return;  // both ends asleep: keep the last reading
    float* d = s.bdata + 36 * c;
    float inv = 1.0 / (pc.h * pc.h);
    float3 f = at3(s.blam + 8 * c) * inv;
    float t = length(at3(s.blam + 8 * c + 3)) * inv;
    float3 n = at3(d + 16);
    if (a >= 0) n = qrot(ld4(s.q, a), n);
    float fn = dot(f, n), fs = length(f - fn * n);
    float u1 = fn / d[19], u2 = -fn / d[20], u3 = fs / d[21], u4 = t / d[22];
    float use = max(max(u1, u2), max(u3, u4));
    s.load[c] = use;
    st3(s.bforce, c, float3(fn, fs, t));
    s.peak[c] = max(s.peak[c], length(f));
    if (use > 0.999 && d[25] > 0.0 && d[26] < d[25] && flow(s, c, max(max(u1, u2), u3) > 0.999, u4 > 0.999)) return;
    if (use > 0.999)
    {
        s.broken[c] = 1;
        s.broke_step[c] = s.counters[1];
        int k;
        InterlockedAdd(s.counters[0], 1, k);
        if (k < s.max_events)
        {
            s.events[4 * k] = c;
            s.events[4 * k + 1] = s.counters[1];
            s.events[4 * k + 2] = u1 >= use ? 1 : (u2 >= use ? 2 : (u3 >= use ? 3 : 4));
            s.events[4 * k + 3] = 0;
        }
    }
}
double unit44() { return double(int64_t(1) << 44); }  // (as a literal, Slang reads it wrong)
int64_t fixed44(float v) { return int64_t(double(v) * unit44()); }

[shader("compute")][numthreads(64, 1, 1)]
void rb_end(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i == 0 && ++s.counters[1] % 64 == 0) s.counters[5]--;  // forget a colour nobody uses any more, slowly
    if (i >= s.nb || !moves(s, i)) return;
    float3 d = ld3(s.xd, i), v = d / pc.h;
    // what rounding x drops is kept, or a rigid bond would feel each rounding as a jolt of a few newtons. In integers
    // of 2^-44 m (up to 500 km): drivers simplify the same sum in floats or doubles to a remainder of nothing
    for (int k = 0; k < 3; ++k)
    {
        int64_t at = fixed44(s.x[3 * i + k]) + fixed44(d[k]) + fixed44(s.lo[3 * i + k]);
        float to = float(double(at) / unit44());
        s.x[3 * i + k] = to;
        s.lo[3 * i + k] = float(double(at - fixed44(to)) / unit44());
    }
    float3 w = qlog(qmul(ld4(s.q, i), qinv(ld4(s.q0, i)))) / pc.h;
    float l = length(w);
    if (l > s.max_spin) w *= s.max_spin / l;
    float* keeps = s.traits + 4 * i;
    if (keeps[1] < 1.0) v *= pow(max(keeps[1], 1.0e-12), pc.h);
    if (keeps[2] < 1.0) w *= pow(max(keeps[2], 1.0e-12), pc.h);
    put3(s.v + 6 * i, v);
    put3(s.v + 6 * i + 3, w);
}

// ---- debris (destruction/debris.py has the look): chunks and dust thrown out where a bond breaks -------------------
static const float CHUNK_RESTITUTION = 0.3;
static const float CHUNK_FRICTION = 0.6;
static const float DUST_DRAG = 6.0;
static const float DUST_GRAVITY = 0.04;

uint next(inout uint r) { r = r * 747796405u + 2891336453u; uint w = ((r >> ((r >> 28) + 4)) ^ r) * 277803737u; return (w >> 22) ^ w; }
float rnd(inout uint r) { return float(next(r) >> 8) / 16777216.0; }
float3 on_sphere(inout uint r)
{
    float z = 2.0 * rnd(r) - 1.0, a = 6.2831853 * rnd(r), k = sqrt(max(1.0 - z * z, 0.0));
    return float3(k * cos(a), k * sin(a), z);
}
bool just_broke(Rigid* s, int c) { return s.broken[c] != 0 && s.broke_step[c] == s.counters[1] - 1; }

// places in the pools go out in bond order (one thread), so a run repeats
[shader("compute")][numthreads(1, 1, 1)]
void rb_debris_place(uint3 tid: SV_DispatchThreadID)
{
    Debris* d = pc.s.debris;
    if (tid.x != 0 || pc.s.counters[0] == d.count[2]) return;
    d.count[2] = pc.s.counters[0];
    for (int c = 0; c < d.nbond; ++c)
        if (just_broke(pc.s, c))
        {
            d.first[2 * c] = uint(d.count[0]);
            d.first[2 * c + 1] = uint(d.count[1]);
            d.count[0] += d.n_chunks[c];
            d.count[1] += d.n_dust[c];
        }
}
[shader("compute")][numthreads(32, 1, 1)]
void rb_debris_emit(uint3 tid: SV_DispatchThreadID)
{
    Debris* d = pc.s.debris;
    Rigid* s = pc.s;
    int c = int(tid.x);
    if (c >= d.nbond || !just_broke(pc.s, c)) return;
    int a = s.bond[4 * c], b = s.bond[4 * c + 1];
    float3 x = at3(s.bdata + 36 * c), va = float3(0), vb = float3(0);
    if (a >= 0)
    {
        float3 r = qrot(ld4(s.q, a), x);
        x = ld3(s.x, a) + r;
        va = at3(s.v + 6 * a) + cross(at3(s.v + 6 * a + 3), r);
    }
    if (b >= 0) vb = at3(s.v + 6 * b) + cross(at3(s.v + 6 * b + 3), x - ld3(s.x, b));
    float3 base = 0.5 * (va + vb);
    float over = min(s.peak[c] / max(s.bdata[36 * c + 19], 1.0e-6), 4.0);
    float spread = 0.5 + 0.35 * length(va - vb) + 0.4 * over;
    uint r = rank_of(c + 7919 * d.seed + 1);
    for (int i = 0; i < d.n_chunks[c]; ++i)
    {
        int k = int((d.first[2 * c] + uint(i)) % uint(d.ncap));
        float3 u = on_sphere(r);
        st3(d.cx, k, x + u * (0.25 * d.size[c]));
        st3(d.cv, k, base + u * spread * lerp(0.3, 1.0, rnd(r)));
        d.cr[k] = d.size[c] * lerp(0.25, 1.0, rnd(r));
        d.alive[k] = 1;
        d.kind[k] = d.bond_kind[c];
        uint o = rank_of(k + 104729 * c + 13);  // a stream of its own: the turn must not change where chunks go
        float3 ax = on_sphere(o);
        float half_turn = 3.1415927 * rnd(o);
        st4(d.cq, k, float4(ax * sin(half_turn), cos(half_turn)));
        st3(d.cw, k, on_sphere(o) * min(0.5 * spread / max(d.cr[k], 1.0e-4), 60.0) * rnd(o));
    }
    for (int i = 0; i < d.n_dust[c]; ++i)
    {
        int k = int((d.first[2 * c + 1] + uint(i)) % uint(d.dcap));
        float3 u = on_sphere(r);
        st3(d.dx, k, x + u * (0.5 * d.size[c] * rnd(r)));
        st3(d.dv, k, base * 0.5 + u * spread * 0.8 * lerp(0.2, 1.0, rnd(r)));
        d.age[k] = 0.0;
    }
}
[shader("compute")][numthreads(64, 1, 1)]
void rb_debris_move(uint3 tid: SV_DispatchThreadID)
{
    Debris* d = pc.s.debris;
    int i = int(tid.x);
    float h = pc.h;
    float3 g = float3(d.gx, d.gy, d.gz);
    if (i < d.ncap && d.alive[i] != 0)
    {
        float3 v = ld3(d.cv, i) + g * h, x = ld3(d.cx, i) + v * h;
        float under = ground_under(d, x.xy);
        if (x.z - d.cr[i] < under)
        {
            x.z = under + d.cr[i];
            float up = -CHUNK_RESTITUTION * v.z;
            if (up < 0.05) up = 0.0;
            float2 f = v.xy;
            float l = length(f), dv = CHUNK_FRICTION * abs(v.z) + 9.81 * CHUNK_FRICTION * h;
            f = l <= dv ? float2(0) : f * ((l - dv) / l);
            v = float3(f, up);
            if (length(v) < 1.0e-3) d.alive[i] = 2;
            st3(d.cw, i, float3(-v.y, v.x, 0.0) / max(d.cr[i], 1.0e-4));  // on the ground it rolls
        }
        float3 w = ld3(d.cw, i);
        float4 q = ld4(d.cq, i);
        st4(d.cq, i, normalize(q + 0.5 * h * qmul(float4(w, 0.0), q)));
        st3(d.cx, i, x);
        st3(d.cv, i, v);
    }
    if (i < d.dcap && d.age[i] >= 0.0 && d.age[i] <= d.life)
    {
        float3 v = ld3(d.dv, i) * exp(-DUST_DRAG * h) + g * (DUST_GRAVITY * h), x = ld3(d.dx, i) + v * h;
        float under = ground_under(d, x.xy);
        if (x.z < under) { x.z = under; v.z = 0.0; }
        st3(d.dx, i, x);
        st3(d.dv, i, v);
        d.age[i] += h;
    }
}
