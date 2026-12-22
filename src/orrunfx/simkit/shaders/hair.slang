// SPDX-License-Identifier: GPL-3.0-or-later
// Guide fibres on the sim device (hair/solver_slang.py). The method is hair/solver.py's: one thread solves one fibre
// (hr_fibre), then hair touching hair on a grid (hr_box .. hr_gather, hair/contact.py), cloth over hair (hr_cloth_*,
// hair/cloth_contact.py) and wet hair (hr_soak, hr_clump, hair/wet.py). Sums over points are fixed-point integers, so
// a run repeats bit for bit. Every array is packed (3 floats per vector, 4 per quaternion), n points per fibre.
import scatter;
import hashgrid;
import bvh;
import grid;

struct Hair
{
    float* x;
    float* v;
    float* x_old;
    float* corr;
    float* y;
    float* rhs;
    float* band;        // 6 per point: a0 a1 a2 l1 l2 d
    float* x_rest;
    float* rest_len;
    float* rest_b;
    float* mass;
    float* radius;
    float* bend_k;
    float* hold_k;
    float* root_n;
    float* root_pos;
    float* root_rot;
    float* root0_pos;
    float* root0_rot;
    float* sdf;
    float* wind_pt;
    float* air_k0;
    float* vane;
    float* rest_vn;
    int* asleep;
    float* quiet;
    float* slept_pos;
    float* slept_rot;
    float* slept_wind;
    // hair touching hair
    int64_t* cell;      // CELL per cell: mass, momentum (3), volume, excess, its weight
    uint* box;          // 6 float keys (min, max of the points)
    int* lattice;       // 0..2 lowest cell, 3..5 cells per side, 6 cells, 7 the cell size (float); 8.. dispatch args
    float* vol;
    float* rho0;
    float* ratio;
    // cloth over hair
    float* c_base;
    float* c_vel;
    float* c_pts;
    float* c_prev;
    int* c_tri;
    float* c_half;
    Mesh* c_mesh;
    int64_t* c_J;       // 3 per cloth point
    int* c_hits;
    float* c_tau;
    // wet hair
    float* wet;
    float* phi;
    float* rho_f;
    HashGrid* near;     // the fibre points
    float* lx;          // the liquid's particles
    float* lv;
    HashGrid* liquid;

    int S, n, iters, has_body;
    int has_wind, sleep_on, wake_all, has_liquid;
    int nx, ny, nz, max_cells;
    int nc, use_volume, pad0, pad1;
    float dt, gx, gy, gz;
    float wx, wy, wz, drag;
    float damping, dftl, stretch_k, contact_k;
    float sox, soy, soz, voxel;
    float bx, by, bz, gap;
    float bqx, bqy, bqz, bqw;
    float obx, oby, obz, friction;
    float obqx, obqy, obqz, obqw;
    float air, nu, sleep_speed, quiet_time;
    float wind_wake, h, h_friction, h_volume;
    float squash, rho_ref, m_scale, mv_scale;
    float vol_scale, c_reach, c_friction, j_scale;
    float l_h, l_mass, l_rho, dry_time;
    float reach, clump_rate, pad2, pad3;
};

struct Push { Hair* s; int first; int pad; };
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 at(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void put(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }
float4 at4(float* p, int i) { return float4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]); }
void put4(float* p, int i, float4 v) { p[4 * i] = v.x; p[4 * i + 1] = v.y; p[4 * i + 2] = v.z; p[4 * i + 3] = v.w; }
float4 qmul(float4 a, float4 b) { return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
float4 qinv(float4 q) { return float4(-q.xyz, q.w); }
float3 qrot(float4 q, float3 v) { float3 t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
float3 unit(float3 a) { float l = length(a); return l > 0.0 ? a / l : float3(0.0); }

// ---- one fibre ----------------------------------------------------------------------------------------------------
// trilinear distance and its gradient in the body's own frame; outside the grid the distance to the grid is added
float sdf_sample(Hair* s, float3 p, out float3 g)
{
    int3 n = int3(s.nx, s.ny, s.nz);
    float3 q = (p - float3(s.sox, s.soy, s.soz)) / s.voxel;
    float3 f = clamp(q, float3(0.0), float3(n - 1) - 1.0e-4);
    int3 i = min(int3(f), n - 2);
    float3 t = f - float3(i);
    int a = (i.x * n.y + i.y) * n.z + i.z, dx = n.y * n.z, dy = n.z;
    float c000 = s.sdf[a], c100 = s.sdf[a + dx], c010 = s.sdf[a + dy], c110 = s.sdf[a + dx + dy];
    float c001 = s.sdf[a + 1], c101 = s.sdf[a + dx + 1], c011 = s.sdf[a + dy + 1], c111 = s.sdf[a + dx + dy + 1];
    float c00 = c000 + (c100 - c000) * t.x, c10 = c010 + (c110 - c010) * t.x;
    float c01 = c001 + (c101 - c001) * t.x, c11 = c011 + (c111 - c011) * t.x;
    float c0 = c00 + (c10 - c00) * t.y, c1 = c01 + (c11 - c01) * t.y;
    g = float3(((c100 - c000) * (1.0 - t.y) + (c110 - c010) * t.y) * (1.0 - t.z) + ((c101 - c001) * (1.0 - t.y) + (c111 - c011) * t.y) * t.z,
               ((c010 - c000) * (1.0 - t.x) + (c110 - c100) * t.x) * (1.0 - t.z) + ((c011 - c001) * (1.0 - t.x) + (c111 - c101) * t.x) * t.z,
               c1 - c0) / s.voxel;
    return c0 + (c1 - c0) * t.z + length((q - f) * s.voxel);
}

float3 frame_n(float3 nprev, float3 c)
{
    float3 n = nprev - dot(nprev, c) * c;
    float ln = length(n);
    if (ln < 1.0e-8)
    {
        float3 a = abs(c.x) > 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        n = cross(c, a);
        ln = length(n);
    }
    return n / ln;
}

bool wakes(Hair* s, int f)
{
    if (pc.first != 0 && s.wake_all != 0) return true;
    if (length(at(s.root_pos, f) - at(s.slept_pos, f)) > 1.0e-7) return true;
    if (abs(dot(at4(s.root_rot, f), at4(s.slept_rot, f))) < 1.0 - 1.0e-6) return true;
    bool gust = false;
    if (s.has_wind != 0)
        for (int i = f * s.n; i < (f + 1) * s.n; ++i)
            if (length(at(s.wind_pt, i) - at(s.slept_wind, i)) > s.wind_wake) gust = true;
    return gust;
}

// x is kept relative to the fibre's own root while it is solved: float32 positions far from the world's origin would
// lose the sub-micrometre steps a substep makes
void predict(Hair* s, int f, int base, float3 o, float4 R)
{
    int n = s.n;
    float dt = s.dt;
    float3 rpl = at(s.root_pos, f) - o, rrp = at(s.root0_pos, f), wind = float3(s.wx, s.wy, s.wz), g = float3(s.gx, s.gy, s.gz);
    if (s.air > 0.0 && s.vane[base + n - 1] > 0.0)
    {
        // a feather's vane (or a scale) faces the air: its normal now, kept in rhs until the solve needs it
        float3 nprev = qrot(R, at(s.root_n, f));
        for (int i = 0; i < n; ++i)
        {
            int p = base + i;
            float3 c = unit(at(s.x, min(p + 1, base + n - 1)) - at(s.x, max(p - 1, base)));
            float3 nn = frame_n(nprev, c), r = at(s.rest_vn, p);
            put(s.rhs, p, unit(r.x * c + r.y * nn + r.z * cross(c, nn)));
            nprev = nn;
        }
    }
    for (int i = 0; i < n; ++i)
    {
        int p = base + i;
        float3 xp = at(s.x, p);
        put(s.x_old, p, xp);
        put(s.corr, p, float3(0.0));
        float3 y;
        if (s.mass[p] == 0.0) y = rpl + qrot(R, at(s.x_rest, p) - rrp);  // clamped root points follow the follicle
        else
        {
            float3 wa = wind, v = at(s.v, p);
            if (s.has_wind != 0) wa += at(s.wind_pt, p);
            float3 vi = v + dt * (g + s.drag * (wa - v));
            if (s.air > 0.0)
            {
                // drag on a thin cylinder, 1/2 rho Cd d |u| u with White's Cd = 1 + 10 Re^(-2/3), taken at the speed
                // after it (two fixed-point passes): a falling hair settles at exactly its terminal speed
                float3 vr = vi - wa;
                float l0 = length(vr), sp = l0, ka = 0.0;
                for (int k = 0; k < 2; ++k)
                {
                    float re = max(sp * 2.0 * s.radius[p] / s.nu, 0.1);
                    ka = s.air * s.air_k0[p] * (1.0 + 10.0 * pow(re, -2.0 / 3.0)) * sp;
                    sp = l0 / (1.0 + dt * ka);
                }
                vi = wa + vr / (1.0 + dt * ka);
                if (s.vane[p] > 0.0)
                {
                    // flat-plate drag square to the vane, solved exactly: q |u'|^2 + |u'| = |u_n|
                    float3 nv = at(s.rhs, p);
                    float un = dot(vi - wa, nv), q = dt * s.air * s.vane[p];
                    float au = (sqrt(1.0 + 4.0 * q * abs(un)) - 1.0) / (2.0 * q);
                    vi -= (un - (un < 0.0 ? -au : au)) * nv;
                }
            }
            y = (xp - o) + dt * vi;
        }
        put(s.y, p, y);
        put(s.x, p, y);
    }
}

// one Newton step: the fibre's banded system (the same matrix for x, y and z), solved exactly root to tip and back
void solve(Hair* s, int f, int base, float3 o, float4 R)
{
    int n = s.n;
    float idt2 = 1.0 / (s.dt * s.dt);
    float3 rpl = at(s.root_pos, f) - o, rrp = at(s.root0_pos, f), bpl = float3(s.bx, s.by, s.bz) - o;
    float4 bq = float4(s.bqx, s.bqy, s.bqz, s.bqw);
    float* A = s.band + 6 * base;
    for (int i = 0; i < n; ++i)
    {
        int p = base + i;
        float mi = s.mass[p] * idt2, kh = s.hold_k[p];
        A[6 * i] = mi; A[6 * i + 1] = 0.0; A[6 * i + 2] = 0.0;
        float3 r = mi * at(s.y, p);
        if (kh > 0.0)  // style hold toward the groomed place carried by the root
        {
            A[6 * i] += kh;
            r += kh * (rpl + qrot(R, at(s.x_rest, p) - rrp));
        }
        put(s.rhs, p, r);
    }
    float3 nprev = qrot(R, at(s.root_n, f));
    for (int i = 1; i < n - 1; ++i)  // bending: stencil (1, -2, 1) toward the groomed second difference
    {
        int p = base + i;
        float3 c = unit(at(s.x, p + 1) - at(s.x, p - 1)), nn = frame_n(nprev, c), rb = at(s.rest_b, p);
        float w = s.bend_k[p];
        float3 t = w * (rb.x * c + rb.y * nn + rb.z * cross(c, nn));
        A[6 * i - 6] += w; A[6 * i] += 4.0 * w; A[6 * i + 6] += w;
        A[6 * i - 5] -= 2.0 * w; A[6 * i + 1] -= 2.0 * w;
        A[6 * i - 4] += w;
        put(s.rhs, p - 1, at(s.rhs, p - 1) + t);
        put(s.rhs, p, at(s.rhs, p) - 2.0 * t);
        put(s.rhs, p + 1, at(s.rhs, p + 1) + t);
        nprev = nn;
    }
    for (int i = 0; i < n - 1; ++i)  // stretch: each segment toward its rest length along its direction now
    {
        int p = base + i;
        float3 d = at(s.x, p + 1) - at(s.x, p);
        float L = length(d);
        float w = s.stretch_k * (s.mass[p] + s.mass[p + 1] + 1.0e-12) * idt2;
        float3 t = L > 1.0e-12 ? w * s.rest_len[p] * d / L : float3(0.0);
        A[6 * i] += w; A[6 * i + 6] += w; A[6 * i + 1] -= w;
        put(s.rhs, p, at(s.rhs, p) - t);
        put(s.rhs, p + 1, at(s.rhs, p + 1) + t);
    }
    if (s.has_body != 0)  // contact: a stiff pull to just outside the body
        for (int i = 0; i < n; ++i)
        {
            int p = base + i;
            if (s.mass[p] <= 0.0) continue;
            float3 g, xp = at(s.x, p);
            float dist = sdf_sample(s, qrot(qinv(bq), xp - bpl), g), m = s.radius[p] + s.gap, gl = length(g);
            if (dist < m && gl > 1.0e-6)
            {
                float w = s.contact_k * s.mass[p] * idt2;
                A[6 * i] += w;
                put(s.rhs, p, at(s.rhs, p) + w * (xp + qrot(bq, g / gl) * (m - dist)));
            }
        }
    for (int i = 0; i < n; ++i)  // clamped points: identity rows, their couplings moved to the right-hand side
    {
        int p = base + i;
        if (s.mass[p] != 0.0) continue;
        float3 xp = at(s.x, p);
        if (i >= 1) { put(s.rhs, p - 1, at(s.rhs, p - 1) - A[6 * i - 5] * xp); A[6 * i - 5] = 0.0; }
        if (i >= 2) { put(s.rhs, p - 2, at(s.rhs, p - 2) - A[6 * i - 10] * xp); A[6 * i - 10] = 0.0; }
        if (i + 1 < n) { put(s.rhs, p + 1, at(s.rhs, p + 1) - A[6 * i + 1] * xp); A[6 * i + 1] = 0.0; }
        if (i + 2 < n) { put(s.rhs, p + 2, at(s.rhs, p + 2) - A[6 * i + 2] * xp); A[6 * i + 2] = 0.0; }
        A[6 * i] = 1.0;
        put(s.rhs, p, xp);
    }
    // L D L^T with two bands: carry the last two rows along
    float d1 = 0.0, d2 = 0.0, l1a = 0.0, l2a = 0.0, l2b = 0.0;  // d of rows i-1, i-2; l1, l2 of i-1; l2 of i-2
    float3 z1 = float3(0.0), z2 = float3(0.0);
    for (int i = 0; i < n; ++i)
    {
        int p = base + i;
        float piv = A[6 * i] - l1a * l1a * d1 - l2b * l2b * d2;
        float l1 = (A[6 * i + 1] - l2a * l1a * d1) / piv, l2 = A[6 * i + 2] / piv;
        float3 z = at(s.rhs, p) - l1a * z1 - l2b * z2;
        A[6 * i + 3] = l1; A[6 * i + 4] = l2;
        put(s.rhs, p, z / piv);
        z2 = z1; z1 = z;
        d2 = d1; d1 = piv;
        l2b = l2a; l1a = l1; l2a = l2;
    }
    float3 x1 = float3(0.0), x2 = float3(0.0);
    for (int i = n - 1; i >= 0; --i)
    {
        int p = base + i;
        float3 z = at(s.rhs, p) - A[6 * i + 3] * x1 - A[6 * i + 4] * x2;
        if (s.mass[p] > 0.0) put(s.x, p, z); else z = at(s.x, p);
        x2 = x1; x1 = z;
    }
}

void finish(Hair* s, int f, int base, float3 o)
{
    int n = s.n;
    float dt = s.dt;
    float3 bpl = float3(s.bx, s.by, s.bz) - o, obp = float3(s.obx, s.oby, s.obz) - o;
    float4 bq = float4(s.bqx, s.bqy, s.bqz, s.bqw), obq = float4(s.obqx, s.obqy, s.obqz, s.obqw);
    if (s.has_body != 0)  // nothing ends inside the body
        for (int i = 0; i < n; ++i)
        {
            int p = base + i;
            if (s.mass[p] <= 0.0) continue;
            float3 g, xp = at(s.x, p);
            float dist = sdf_sample(s, qrot(qinv(bq), xp - bpl), g), m = s.radius[p] + s.gap, gl = length(g);
            if (dist < m && gl > 1.0e-6) put(s.x, p, xp + qrot(bq, g / gl) * (m - dist));
        }
    for (int i = 0; i < n - 1; ++i)  // exact lengths: follow the leader, root to tip
    {
        int p = base + i;
        if (s.mass[p + 1] <= 0.0) continue;
        float3 a = at(s.x, p), b = at(s.x, p + 1), d = b - a;
        float L = length(d);
        if (L > 1.0e-12)
        {
            float3 t = a + d / L * s.rest_len[p];
            put(s.corr, p + 1, t - b);
            put(s.x, p + 1, t);
        }
    }
    float fastest = 0.0;
    for (int i = 0; i < n; ++i)
    {
        int p = base + i;
        float3 xp = at(s.x, p), vi = (xp - (at(s.x_old, p) - o)) / dt;
        if (s.mass[p] > 0.0)
        {
            if (i + 1 < n) vi -= s.dftl * at(s.corr, p + 1) / dt;
            vi *= max(0.0, 1.0 - s.damping * dt);
            if (s.has_body != 0 && s.friction > 0.0)
            {
                float3 g, lp = qrot(qinv(bq), xp - bpl);
                float dist = sdf_sample(s, lp, g), gl = length(g);
                if (dist < s.radius[p] + 2.0 * s.gap && gl > 1.0e-6)
                {
                    float3 nw = qrot(bq, g / gl), vb = (xp - (obp + qrot(obq, lp))) / dt;  // the body's own speed there
                    float3 rel = vi - vb;
                    float vn = dot(rel, nw);
                    vi = vb + max(vn, 0.0) * nw + (rel - vn * nw) * (1.0 - s.friction);
                }
            }
        }
        put(s.v, p, vi);
        put(s.x, p, xp + o);
        fastest = max(fastest, length(vi));
    }
    if (s.sleep_on == 0) return;  // still for quiet_time (root included): fall asleep (docs/SPARSE_SOLVERS.md)
    s.quiet[f] = fastest < s.sleep_speed ? s.quiet[f] + dt : 0.0;
    if (s.quiet[f] < s.quiet_time) return;
    s.asleep[f] = 1;
    put(s.slept_pos, f, at(s.root_pos, f));
    put4(s.slept_rot, f, at4(s.root_rot, f));
    for (int p = base; p < base + n; ++p)
    {
        put(s.v, p, float3(0.0));
        if (s.has_wind != 0) put(s.slept_wind, p, at(s.wind_pt, p));
    }
}

[shader("compute")][numthreads(32, 1, 1)]
void hr_fibre(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int f = int(thread_flat(gid, lt, 32));
    if (f >= s.S) return;
    if (s.sleep_on != 0 && s.asleep[f] != 0)  // a sleeper stays exactly where it is until something changes
    {
        if (!wakes(s, f)) return;
        s.asleep[f] = 0;
        s.quiet[f] = 0.0;
    }
    int base = f * s.n;
    float4 R = qmul(at4(s.root_rot, f), qinv(at4(s.root0_rot, f)));
    float3 o = at(s.x, base);
    predict(s, f, base, o, R);
    for (int it = 0; it < s.iters; ++it) solve(s, f, base, o, R);
    finish(s, f, base, o);
}

// a sleeper that something outside the fibre solve set moving (hair touching hair, cloth over it) wakes
[shader("compute")][numthreads(64, 1, 1)]
void hr_wake(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int f = int(thread_flat(gid, lt, 64));
    if (f >= s.S || s.asleep[f] == 0) return;
    float fastest = 0.0;
    for (int p = f * s.n; p < (f + 1) * s.n; ++p) fastest = max(fastest, length(at(s.v, p)));
    if (fastest > s.sleep_speed) { s.asleep[f] = 0; s.quiet[f] = 0.0; }
}

// ---- hair touching hair -------------------------------------------------------------------------------------------
static const int CELL = 7;
static const float UNIT = 1073741824.0;  // 2^30, for sums of numbers up to 1

[shader("compute")][numthreads(1, 1, 1)]
void hr_box_clear()
{
    for (int k = 0; k < 3; ++k) { pc.s.box[k] = 0xFFFFFFFFu; pc.s.box[3 + k] = 0u; }
}

[shader("compute")][numthreads(64, 1, 1)]
void hr_box(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n) return;
    float3 x = at(s.x, p);
    for (int k = 0; k < 3; ++k)
    {
        atomic_min_f((Atomic<uint>*)(s.box + k), x[k]);
        atomic_max_f((Atomic<uint>*)(s.box + 3 + k), x[k]);
    }
}

// cells on a fixed lattice, so a still groom reads the same cells every substep; coarser ones when it is spread too far
[shader("compute")][numthreads(1, 1, 1)]
void hr_lattice()
{
    Hair* s = pc.s;
    float h = s.h;
    int3 lo = int3(0), n = int3(1);
    bool fits = false;
    for (int t = 0; t < 40 && !fits; ++t)
    {
        double3 c = double3(0.0);
        for (int k = 0; k < 3; ++k)
        {
            lo[k] = int(floor(key_float(s.box[k]) / h)) - 2;
            n[k] = int(ceil(key_float(s.box[3 + k]) / h)) + 5 - lo[k];
            c[k] = double(n[k]);
        }
        fits = c.x * c.y * c.z <= double(s.max_cells);
        if (!fits) h *= 2.0;
    }
    int cells = fits ? n.x * n.y * n.z : 0;
    s.lattice[0] = lo.x; s.lattice[1] = lo.y; s.lattice[2] = lo.z;
    s.lattice[3] = n.x; s.lattice[4] = n.y; s.lattice[5] = n.z;
    s.lattice[6] = cells;
    s.lattice[7] = asint(h);
    s.lattice[8] = max((cells + 255) / 256, 1); s.lattice[9] = 1; s.lattice[10] = 1;
}

[shader("compute")][numthreads(256, 1, 1)]
void hr_cells(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= pc.s.lattice[6]) return;
    for (int k = 0; k < CELL; ++k) pc.s.cell[CELL * tid.x + k] = 0;
}

struct Corner { int c; float w; float3 g; };  // cell (-1: off the lattice), weight, and the weight's gradient times h

int3 cell_of(Hair* s, float3 x, out float3 f)
{
    float3 q = x / asfloat(s.lattice[7]) - float3(s.lattice[0], s.lattice[1], s.lattice[2]);
    float3 fl = floor(q);
    f = q - fl;
    return int3(fl);
}

Corner corner(Hair* s, int3 i, float3 f, int k)
{
    int3 o = int3(k >> 2, (k >> 1) & 1, k & 1), n = int3(s.lattice[3], s.lattice[4], s.lattice[5]), c = i + o;
    float3 w = float3(o.x == 1 ? f.x : 1.0 - f.x, o.y == 1 ? f.y : 1.0 - f.y, o.z == 1 ? f.z : 1.0 - f.z);
    float3 sg = float3(2 * o - 1);
    Corner r;
    r.c = s.lattice[6] > 0 && all(c >= 0) && all(c < n) ? (c.x * n.y + c.y) * n.z + c.z : -1;
    r.w = w.x * w.y * w.z;
    r.g = sg * float3(w.y * w.z, w.x * w.z, w.x * w.y);
    return r;
}

void add(int64_t* p, float v, float scale) { atomic_add_fixed((Atomic<int64_t>*)p, v, scale); }

[shader("compute")][numthreads(64, 1, 1)]
void hr_scatter(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n) return;
    float m = s.mass[p];
    if (m == 0.0) return;
    float3 f, v = at(s.v, p);
    int3 i = cell_of(s, at(s.x, p), f);
    for (int k = 0; k < 8; ++k)
    {
        Corner r = corner(s, i, f, k);
        if (r.c < 0) continue;
        int64_t* c = s.cell + CELL * r.c;
        add(c, r.w * m, s.m_scale);
        add(c + 1, r.w * m * v.x, s.mv_scale);
        add(c + 2, r.w * m * v.y, s.mv_scale);
        add(c + 3, r.w * m * v.z, s.mv_scale);
        add(c + 4, r.w * s.vol[p], s.vol_scale);
    }
}

float packing(Hair* s, int3 i, float3 f)  // hair volume over cell volume at a point
{
    float r = 0.0, h = asfloat(s.lattice[7]);
    for (int k = 0; k < 8; ++k)
    {
        Corner c = corner(s, i, f, k);
        if (c.c >= 0) r += c.w * from_fixed(s.cell[CELL * c.c + 4], s.vol_scale) / (h * h * h);
    }
    return r;
}

[shader("compute")][numthreads(64, 1, 1)]
void hr_rest_packing(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // how packed the groom is at each point
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n || s.mass[p] == 0.0) return;
    float3 f;
    int3 i = cell_of(s, at(s.x, p), f);
    s.rho0[p] = packing(s, i, f);
}

[shader("compute")][numthreads(64, 1, 1)]
void hr_excess(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // packing against the groom's, back onto the grid
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n || s.mass[p] == 0.0 || s.rho0[p] <= 0.0) return;
    float3 f;
    int3 i = cell_of(s, at(s.x, p), f);
    float r = packing(s, i, f);
    s.ratio[p] = r / s.rho0[p];
    // in units of the groom's typical packing (not this point's: a lone tip would blow up), capped
    float e = min(max(r - s.rho0[p] * (1.0 + s.squash), 0.0) / s.rho_ref, 1.0);
    for (int k = 0; k < 8; ++k)
    {
        Corner c = corner(s, i, f, k);
        if (c.c < 0) continue;
        add(s.cell + CELL * c.c + 5, c.w * e, UNIT);
        add(s.cell + CELL * c.c + 6, c.w, UNIT);
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void hr_gather(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n || s.mass[p] == 0.0) return;
    float3 f, vg = float3(0.0), grad = float3(0.0);
    float wsum = 0.0, h = asfloat(s.lattice[7]);
    int3 i = cell_of(s, at(s.x, p), f);
    for (int k = 0; k < 8; ++k)
    {
        Corner r = corner(s, i, f, k);
        if (r.c < 0) continue;
        int64_t* c = s.cell + CELL * r.c;
        float m = from_fixed(c[0], s.m_scale);
        if (m > 0.0)
        {
            vg += r.w * float3(from_fixed(c[1], s.mv_scale), from_fixed(c[2], s.mv_scale), from_fixed(c[3], s.mv_scale)) / m;
            wsum += r.w;
        }
        float w = from_fixed(c[6], UNIT);
        if (w > 0.0) grad += from_fixed(c[5], UNIT) / w * r.g / h;
    }
    float3 v = at(s.v, p);
    if (wsum > 0.0 && s.h_friction > 0.0) v += s.h_friction * (vg / wsum - v);
    if (s.h_volume > 0.0) v -= s.dt * s.h_volume * h * grad;
    put(s.v, p, v);
}

// ---- cloth over hair ----------------------------------------------------------------------------------------------
[shader("compute")][numthreads(1, 1, 1)]
void hr_cloth_time() { pc.s.c_tau[0] += pc.s.dt; }

[shader("compute")][numthreads(64, 1, 1)]
void hr_cloth_move(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= s.nc) return;
    put(s.c_prev, i, at(s.c_pts, i));
    put(s.c_pts, i, at(s.c_base, i) + s.c_tau[0] * at(s.c_vel, i));
}

static const float CLOTH_GAP = 0.3e-3;  // hair/cloth_contact.py GAP

[shader("compute")][numthreads(64, 1, 1)]
void hr_cloth_push(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n || s.mass[p] == 0.0) return;
    Mesh mesh = s.c_mesh[0];
    float3 xp = at(s.x, p);
    MeshPointHit q = mesh_query_point_no_sign(mesh, xp, s.c_reach);
    if (!q.hit) return;
    int3 t = int3(s.c_tri[3 * q.face], s.c_tri[3 * q.face + 1], s.c_tri[3 * q.face + 2]);
    float3 bc = float3(q.u, q.v, 1.0 - q.u - q.v);
    float3 a = at(s.c_pts, t.x), b = at(s.c_pts, t.y), e = at(s.c_pts, t.z);
    float3 c = bc.x * a + bc.y * b + bc.z * e, nf = cross(b - a, e - a);
    float ln = length(nf);
    if (ln < 1.0e-20) return;
    float3 n = nf / ln;
    float d = dot(xp - c, n), sd = 1.0;
    float3 vc = bc.x * at(s.c_vel, t.x) + bc.y * at(s.c_vel, t.y) + bc.z * at(s.c_vel, t.z);
    // Did the point cross the cloth this substep? Cast from where it started, carried along with the cloth there, to
    // where it is now. A crossing puts it back on the side it came from; otherwise it keeps its side.
    float3 xo = at(s.x_old, p) + (c - (bc.x * at(s.c_prev, t.x) + bc.y * at(s.c_prev, t.y) + bc.z * at(s.c_prev, t.z)));
    float3 dv = xp - xo, target = xp;
    float L = length(dv);
    bool crossed = false;
    if (L > 1.0e-9)
    {
        MeshRayHit r = mesh_query_ray(mesh, xo, dv / L, L);
        if (r.hit)
        {
            float3 nh = unit(r.normal);
            float side = dot(dv, nh);
            sd = side > 0.0 ? -1.0 : 1.0;
            target = xo + r.t * (dv / L) + sd * nh * (s.c_half[r.face] + s.radius[p] + CLOTH_GAP);
            n = nh;
            crossed = true;
            t = int3(s.c_tri[3 * r.face], s.c_tri[3 * r.face + 1], s.c_tri[3 * r.face + 2]);
            bc = float3(r.u, r.v, 1.0 - r.u - r.v);
        }
    }
    if (!crossed)
    {
        float h = s.c_half[q.face] + s.radius[p] + CLOTH_GAP;
        if (d < 0.0) sd = -1.0;
        if (sd * d >= h) return;
        target = xp + (h - sd * d) * sd * n;
    }
    float3 corr = target - xp, v0 = at(s.v, p);
    put(s.x, p, target);
    float3 rel = v0 + corr / s.dt - vc;
    float vn = dot(rel, n);
    float3 vt = rel - vn * n;
    if (sd * vn < 0.0) vn = 0.0;
    put(s.v, p, vc + vn * n + vt * (1.0 - s.c_friction));
    ((Atomic<int>*)s.c_hits).add(1);
    // The cloth's share: the momentum the point lost with the speed it came in with, never the position fix, so an
    // overlap found late is not fired back into the cloth. Resting hair hands over its weight, m g, per substep.
    float3 rel0 = v0 - vc;
    float vn0 = dot(rel0, n);
    float3 imp = s.mass[p] * ((sd * vn0 < 0.0 ? vn0 * n : float3(0.0)) + s.c_friction * (rel0 - vn0 * n));
    for (int k = 0; k < 3; ++k)
        for (int j = 0; j < 3; ++j) add(s.c_J + 3 * t[k] + j, bc[k] * imp[j], s.j_scale);
}

// ---- wet hair -----------------------------------------------------------------------------------------------------
static const float WATER_DENSITY = 1000.0;
static const float WATER_VISCOSITY = 1.0e-6;  // m^2/s
static const float WET_TIME = 0.05;           // hair/wet.py has these too
static const float WET_LIMIT = 0.02;
static const float PI = 3.14159265358979;

[shader("compute")][numthreads(64, 1, 1)]
void hr_soak(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n) return;
    float phi = 0.0, dt = s.dt;
    float3 vw = float3(0.0);
    if (s.has_liquid != 0)
    {
        float3 xp = at(s.x, p);
        float sum = 0.0, h = s.l_h, h2 = h * h, k6 = 315.0 / (64.0 * PI * h2 * h2 * h2 * h2 * h);
        HashGridQuery q = hash_grid_query(s.liquid[0], xp, h);
        int j;
        while (q.next(j))
        {
            float3 d = xp - at(s.lx, j);
            float e = h2 - dot(d, d);
            if (e > 0.0) { float w = k6 * e * e * e; sum += w; vw += w * at(s.lv, j); }
        }
        if (sum > 0.0) vw /= sum;
        phi = min(s.l_mass * sum / s.l_rho, 1.0);
    }
    s.phi[p] = phi;
    float w0 = s.wet[p];
    if (phi > 0.2) w0 = 1.0 + (w0 - 1.0) * exp(-dt / WET_TIME);
    else if (s.dry_time > 0.0) w0 = max(w0 - dt / s.dry_time, 0.0);
    s.wet[p] = w0;
    if (phi <= 0.0 || s.mass[p] == 0.0) return;
    // under water: buoyancy, then drag toward the water's velocity (implicit, as the air drag)
    float3 vr = at(s.v, p) - float3(s.gx, s.gy, s.gz) * (WATER_DENSITY / s.rho_f[p]) * phi * dt - vw;
    float d2 = 2.0 * s.radius[p], k0 = 2.0 * WATER_DENSITY / (PI * s.rho_f[p] * d2), l0 = length(vr), sp = l0;
    for (int k = 0; k < 2; ++k)
    {
        float re = max(sp * d2 / WATER_VISCOSITY, 0.1);
        sp = l0 / (1.0 + dt * phi * k0 * (1.0 + 10.0 * pow(re, -2.0 / 3.0)) * sp);
    }
    if (l0 > 1.0e-12) vr *= sp / l0;
    put(s.v, p, vw + vr);
}

[shader("compute")][numthreads(64, 1, 1)]
void hr_clump(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // the pull, kept in corr until every point has read x
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p >= s.S * s.n) return;
    put(s.corr, p, float3(0.0));
    float w = s.wet[p];
    if (w < WET_LIMIT || s.mass[p] == 0.0 || s.phi[p] > 0.2) return;  // under water there is no meniscus to pull
    float3 xp = at(s.x, p), c = float3(0.0);
    float sum = 0.0;
    HashGridQuery q = hash_grid_query(s.near[0], xp, s.reach);
    int j;
    while (q.next(j))
    {
        if (j / s.n == p / s.n || s.wet[j] < WET_LIMIT || s.phi[j] > 0.2) continue;
        float3 xj = at(s.x, j);
        float d = length(xj - xp);
        if (d < s.reach) { float om = s.wet[j] * (1.0 - d / s.reach); c += om * xj; sum += om; }
    }
    if (sum > 0.0) put(s.corr, p, 0.5 * s.clump_rate * w * min(sum, 1.0) * (c / sum - xp));
}

[shader("compute")][numthreads(64, 1, 1)]
void hr_clump_add(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    Hair* s = pc.s;
    int p = int(thread_flat(gid, lt, 64));
    if (p < s.S * s.n) put(s.x, p, at(s.x, p) + at(s.corr, p));
}
