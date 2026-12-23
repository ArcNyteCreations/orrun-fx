// SPDX-License-Identifier: GPL-3.0-or-later
// Rivers and floods (flip/flood.py): the shallow water equations on a height map over the ground.
//
// Second order in space (limited slopes, theta 1.3) and time (Heun, SSP), HLLC fluxes (Toro 2001), and the hydrostatic
// reconstruction of Chen and Noelle (2017): still water stays still with dry shores and islands, depths never go
// negative. Manning friction is taken implicitly at the end of each step.

static const float G = 9.81;
static const float DRY = 1e-5;     // m: less water than this does not move
static const float FILM = 1e-3;    // m: under this depth speeds are damped smoothly (Kurganov and Petrova 2007)
static const float THETA = 1.3;

struct Flood
{
    float* u;      // 3 per cell: depth, depth x speed (x, y)
    float* u0;     // the same at the start of the step
    float* bed;    // the ground's height over the datum
    float* fx;     // 4 per face between (i-1, j) and (i, j): water through, push on the cell before, on the one after, sideways
    float* fy;
    float* src;    // m/s of water put in (taken out where negative) per cell
    float* lost;   // m taken out so far (drains, and off the edge of the ground)
    float* rough;  // Manning's n per cell; negative: no ground there, what flows in falls off
    float* map;    // MAP per cell for the full water (flip.slang map_read): surface, speed, depth
    float* mapw;   // how fast the surface rises
    float* old;    // the depth when the call began
    uint* red;     // 0: fastest wave (float bits); 1..4: the wet cells' box
    float* clock;  // 0: this step, 1: time left, 2: steps taken
    int nx, ny;
    float dx, cfl, rain, datum;
};

struct Push { Flood* s; float dt; int off; };
[[vk::push_constant]] ConstantBuffer<Push> pc;

int at(Flood s, int i, int j) { return i * s.ny + j; }

float speed(float h, float q)
{
    if (h < DRY) return 0.0;
    float h2 = h * h, e = max(h2, FILM * FILM);
    return h >= FILM ? q / h : 2.0 * h * q / (h2 + e);
}

struct Cell { float h, w, u, v, b; };  // depth, surface, speed along and across the face, ground

Cell cell(Flood s, int2 c, int axis)
{
    Cell r;
    // past the window's edge: a wall
    int2 q = clamp(c, int2(0, 0), int2(s.nx - 1, s.ny - 1));
    float flip = (axis == 0 ? c.x != q.x : c.y != q.y) ? -1.0 : 1.0;
    int k = at(s, q.x, q.y);
    r.h = s.u[3 * k];
    r.b = s.bed[k];
    r.w = r.h + r.b;
    float a = speed(r.h, s.u[3 * k + 1]), b = speed(r.h, s.u[3 * k + 2]);
    r.u = flip * (axis == 0 ? a : b);
    r.v = axis == 0 ? b : a;
    return r;
}

float limited(float a, float b, float c)
{
    float l = THETA * (b - a), m = 0.5 * (c - a), r = THETA * (c - b);
    if (l > 0.0 && r > 0.0) return min(l, min(m, r));
    if (l < 0.0 && r < 0.0) return max(l, max(m, r));
    return 0.0;
}

// the cell's state at its face on ``side`` (+1 / -1)
Cell facing(Cell a, Cell b, Cell c, float side)
{
    if (min(a.h, min(b.h, c.h)) < FILM) return b;  // next to dry ground: flat
    Cell r;
    float t = 0.5 * side;
    r.h = b.h + t * limited(a.h, b.h, c.h);
    r.w = b.w + t * limited(a.w, b.w, c.w);
    r.b = r.w - r.h;
    r.u = b.u + t * limited(a.u, b.u, c.u);
    r.v = b.v + t * limited(a.v, b.v, c.v);
    return r;
}

float4 face(Flood s, int2 c, int axis)
{
    int2 e = axis == 0 ? int2(1, 0) : int2(0, 1);
    Cell a = cell(s, c - 2 * e, axis), b = cell(s, c - e, axis), d = cell(s, c, axis), f = cell(s, c + e, axis);
    Cell l = facing(a, b, d, 1.0), r = facing(b, d, f, -1.0);
    if (l.h < DRY && r.h < DRY) return 0.0;
    float bs = min(max(l.b, r.b), min(l.w, r.w));
    float hl = max(min(l.w - bs, l.h), 0.0), hr = max(min(r.w - bs, r.h), 0.0);
    float mass = 0.0, mom = 0.0, side = 0.0;
    if (hl > 0.0 || hr > 0.0)
    {
        float cl = sqrt(G * hl), cr = sqrt(G * hr);
        float sl, sr;
        if (hl <= 0.0) { sl = r.u - 2.0 * cr; sr = r.u + cr; }
        else if (hr <= 0.0) { sl = l.u - cl; sr = l.u + 2.0 * cl; }
        else
        {
            float us = 0.5 * (l.u + r.u) + cl - cr, cs = max(0.5 * (cl + cr) + 0.25 * (l.u - r.u), 0.0);
            sl = min(l.u - cl, us - cs);
            sr = max(r.u + cr, us + cs);
        }
        float ql = hl * l.u, qr = hr * r.u;
        float pl = 0.5 * G * hl * hl, pr = 0.5 * G * hr * hr;
        if (sl >= 0.0) { mass = ql; mom = ql * l.u + pl; }
        else if (sr <= 0.0) { mass = qr; mom = qr * r.u + pr; }
        else
        {
            float k = 1.0 / (sr - sl);
            mass = (sr * ql - sl * qr + sl * sr * (hr - hl)) * k;
            mom = (sr * (ql * l.u + pl) - sl * (qr * r.u + pr) + sl * sr * (qr - ql)) * k;
        }
        side = mass * (mass >= 0.0 ? l.v : r.v);
    }
    // the ground's push between the cells' own bed at the face and the shared one
    float left = mom + 0.5 * G * (l.h + hl) * (bs - l.b);
    float right = mom - 0.5 * G * (hr + r.h) * (r.b - bs);
    return float4(mass, left, right, side);
}

void put(float* p, int k, float4 v) { p[4 * k] = v.x; p[4 * k + 1] = v.y; p[4 * k + 2] = v.z; p[4 * k + 3] = v.w; }
float4 get(float* p, int k) { return float4(p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]); }

// the ground's push inside the cell, between its two faces' states
float inside(Flood s, int2 c, int axis)
{
    int2 e = axis == 0 ? int2(1, 0) : int2(0, 1);
    Cell a = cell(s, c - e, axis), b = cell(s, c, axis), d = cell(s, c + e, axis);
    Cell l = facing(a, b, d, -1.0), r = facing(a, b, d, 1.0);
    return -0.5 * G * (l.h + r.h) * (r.b - l.b);
}

[shader("compute")][numthreads(1, 1, 1)]
void fd_open(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    s.clock[0] = 0.0;
    s.clock[1] = pc.dt;
    s.clock[2] = 0.0;
}

[shader("compute")][numthreads(64, 1, 1)]
void fd_start(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    int k = int(t.x) + pc.off;
    if (k < s.nx * s.ny) s.old[k] = s.u[3 * k];
}

[shader("compute")][numthreads(1, 1, 1)]
void fd_clear(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    s.red[0] = 0u;
    s.red[1] = s.red[2] = 0x7fffffffu;
    s.red[3] = s.red[4] = 0u;
}

// the fastest wave, and the box of the wet cells
[shader("compute")][numthreads(64, 1, 1)]
void fd_reduce(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    int k = int(t.x) + pc.off;
    if (k >= s.nx * s.ny) return;
    float h = s.u[3 * k];
    s.u0[3 * k] = h;
    s.u0[3 * k + 1] = s.u[3 * k + 1];
    s.u0[3 * k + 2] = s.u[3 * k + 2];
    if (h < DRY) return;
    float a = abs(speed(h, s.u[3 * k + 1])), b = abs(speed(h, s.u[3 * k + 2]));
    InterlockedMax(s.red[0], asuint(max(a, b) + sqrt(G * h)));
    uint i = uint(k / s.ny), j = uint(k % s.ny);
    InterlockedMin(s.red[1], i);
    InterlockedMin(s.red[2], j);
    InterlockedMax(s.red[3], i + 1u);
    InterlockedMax(s.red[4], j + 1u);
}

[shader("compute")][numthreads(1, 1, 1)]
void fd_tick(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    float left = s.clock[1];
    float h = min(s.cfl * s.dx / max(asfloat(s.red[0]), 1e-3), 0.1);
    if (h >= left) h = left;
    else if (2.0 * h > left) h = 0.5 * left;
    s.clock[0] = h;
    s.clock[1] = left - h;
    if (h > 0.0) s.clock[2] += 1.0;
}

[shader("compute")][numthreads(64, 1, 1)]
void fd_flux(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    int k = int(t.x) + pc.off, m = s.ny + 1;
    if (k >= (s.nx + 1) * m || s.clock[0] <= 0.0) return;
    int2 c = int2(k / m, k % m);
    put(s.fx, k, c.y < s.ny ? face(s, c, 0) : 0.0);
    put(s.fy, k, c.x < s.nx ? face(s, c, 1) : 0.0);
}

// pc.dt 0: the first stage; 1: the second, averaged with the start of the step, then what is put in, and friction
[shader("compute")][numthreads(64, 1, 1)]
void fd_rate(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    int k = int(t.x) + pc.off;
    float dt = s.clock[0];
    if (k >= s.nx * s.ny || dt <= 0.0) return;
    int2 c = int2(k / s.ny, k % s.ny);
    int m = s.ny + 1, f = c.x * m + c.y;
    float4 w = get(s.fx, f), e = get(s.fx, f + m), n0 = get(s.fy, f), n1 = get(s.fy, f + 1);
    float r = dt / s.dx;
    // (the ground's push reads neighbours, which this pass must not have moved on: kept in map till fd_step)
    s.map[4 * k] = -r * (e.x - w.x + n1.x - n0.x);
    s.map[4 * k + 1] = -r * (e.y - w.z + n1.w - n0.w - inside(s, c, 0));
    s.map[4 * k + 2] = -r * (e.w - w.w + n1.y - n0.z - inside(s, c, 1));
}

[shader("compute")][numthreads(64, 1, 1)]
void fd_step(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    int k = int(t.x) + pc.off;
    float dt = s.clock[0];
    if (k >= s.nx * s.ny || dt <= 0.0) return;
    float3 q = float3(s.u[3 * k] + s.map[4 * k], s.u[3 * k + 1] + s.map[4 * k + 1], s.u[3 * k + 2] + s.map[4 * k + 2]);
    if (pc.dt > 0.5)
    {
        q = 0.5 * (q + float3(s.u0[3 * k], s.u0[3 * k + 1], s.u0[3 * k + 2]));
        float add = dt * (s.src[k] + s.rain);
        float n = s.rough[k];
        if (n < 0.0) add = -q.x;  // off the edge of the ground
        float h = max(q.x + add, 0.0);
        if (add < 0.0)
        {
            s.lost[k] += q.x - h;
            q.yz *= q.x > 0.0 ? h / q.x : 0.0;
        }
        q.x = h;
        if (h > DRY && n > 0.0)
        {
            float2 v = float2(speed(h, q.y), speed(h, q.z));
            q.yz = h * v / (1.0 + dt * G * n * n * length(v) / pow(h, 4.0 / 3.0));
        }
    }
    q.x = max(q.x, 0.0);
    if (q.x < DRY) q.yz = 0.0;
    s.u[3 * k] = q.x;
    s.u[3 * k + 1] = q.y;
    s.u[3 * k + 2] = q.z;
}

// what the full water reads
[shader("compute")][numthreads(64, 1, 1)]
void fd_map(uint3 t: SV_DispatchThreadID)
{
    Flood s = *pc.s;
    int k = int(t.x) + pc.off;
    if (k >= s.nx * s.ny) return;
    float h = s.u[3 * k];
    s.map[4 * k] = h + s.bed[k] + s.datum;
    s.map[4 * k + 1] = speed(h, s.u[3 * k + 1]);
    s.map[4 * k + 2] = speed(h, s.u[3 * k + 2]);
    s.map[4 * k + 3] = h;
    s.mapw[k] = pc.dt > 0.0 ? (h - s.old[k]) / pc.dt : 0.0;
}
