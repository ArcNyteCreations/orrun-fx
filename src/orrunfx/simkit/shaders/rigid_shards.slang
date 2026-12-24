// SPDX-License-Identifier: GPL-3.0-or-later
// Shards of a crack (rigid/shards.py): balls to the solver, thousands of them, after the bodies each substep.
// A bond that breaks lays its shards over its facet. There they wait on the piece they came off until the crack has
// opened wide enough to let them out, then fly, bounce off pieces' hulls and fixed shapes, pile up on each other and
// come to rest. They feel the bodies; the bodies do not feel them (they weigh a hundredth as much).
#include "rigid.slang"
import hashgrid;

static const int WAIT = 3, FLY = 1, REST = 2;  // state; 0: none (or ground to dust between two pieces)
static const float BOUNCE = 0.25, FRICTION = 0.6, PILE_FRICTION = 0.4;
static const float WAIT_MOST = 4.0;  // s, a crack that has not opened by then keeps its rubble for good
static const float STILL = 0.03;     // m/s
static const float STILL_FOR = 0.1;  // s
static const float AIR = 0.45;       // 3/8 of drag coefficient 1 times the air's 1.2 kg/m^3

struct Shards
{
    int* n;          // per bond
    float* facet;    // 4 per bond: radius of a disc of the facet's area, smallest and largest shard, density
    int* bond_kind;
    float* x;        // 3; waiting: in the host's frame
    float* v;        // 3; waiting: what it will leave with, over the host's own
    float* r;
    float* q;
    float* w;
    float* rho;
    float* quiet;    // s it has been still (waiting: has waited)
    float* move;     // 6: what its neighbours in a pile ask of x and v
    float* gx;       // 3: places as the grid sees them
    int* state;
    int* host;       // body it waits or lies on, -1 none
    int* kind;
    int* count;      // shards given out, steps placed
    uint* first;     // per bond
    HashGrid* grid;
    int nbond, ncap, seed;
    float cell;
};
Shards* shards() { return (Shards*)pc.s.shards; }

float3 body_v(Rigid* s, int j, float3 p)
{
    if (j < 0 || j >= s.nb || s.held[j] != 0) return float3(0);
    float* v = s.v + 6 * j;
    return at3(v) + cross(at3(v + 3), p - ld3(s.x, j));
}

// signed distance of p to shape j's nearest face plane, and its world normal; past `stop` it does not matter
float to_shape(Rigid* s, int j, float3 p, float stop, out float3 n)
{
    float3 d = p - ld3(s.x, j);
    float4 q = ld4(s.q, j);
    if (s.geom[8 * j + 6] == 1)
    {
        n = qrot(q, float3(0, 0, 1));
        return dot(n, d);
    }
    d = qrot(qinv(q), d);
    float best = -BIG;
    float3 m = float3(0, 0, 1);
    int f = s.geom[8 * j + 2], e = f + s.geom[8 * j + 3];
    for (int k = f; k < e && best <= stop; ++k)
    {
        float4 pl = ld4(s.faces, k);
        float g = dot(pl.xyz, d) - pl.w;
        if (g > best) { best = g; m = pl.xyz; }
    }
    n = qrot(q, m);
    return best;
}

[shader("compute")][numthreads(1, 1, 1)]
void rb_shard_place(uint3 tid: SV_DispatchThreadID)
{
    Shards* d = shards();
    if (tid.x != 0 || pc.s.counters[0] == d.count[1]) return;
    d.count[1] = pc.s.counters[0];
    for (int c = 0; c < d.nbond; ++c)
        if (just_broke(pc.s, c)) { d.first[c] = uint(d.count[0]); d.count[0] = min(d.count[0] + d.n[c], d.ncap); }
}

[shader("compute")][numthreads(16, 1, 1)]
void rb_shard_emit(uint3 tid: SV_DispatchThreadID)
{
    Shards* d = shards();
    Rigid* s = pc.s;
    int c = int(tid.x);
    if (c >= d.nbond || d.n[c] == 0 || !just_broke(s, c)) return;
    int a = s.bond[4 * c], b = s.bond[4 * c + 1];
    if (a < 0) return;
    float* bd = s.bdata + 36 * c;
    float* fc = d.facet + 4 * c;
    float4 qa = ld4(s.q, a);
    float3 x = ld3(s.x, a) + qrot(qa, at3(bd)), n = qrot(qa, at3(bd + 16));
    float3 t = normalize(cross(n, abs(n.x) < 0.6 ? float3(1, 0, 0) : float3(0, 1, 0))), u = cross(n, t);
    float over = min(s.peak[c] / max(bd[19], 1.0e-6), 4.0);
    float spread = 0.4 + 0.35 * length(body_v(s, a, x) - body_v(s, b, x)) + 0.3 * over;
    uint o = rank_of(c + 7919 * d.seed + 3);
    for (int i = 0; i < d.n[c]; ++i)
    {
        int k = int(d.first[c]) + i;
        if (k >= d.ncap) break;
        // sizes as rubble has them: number above a size falls with its 2.5th power
        float lo = fc[1], hi = fc[2];
        float r = lo * pow(1.0 - rnd(o) * (1.0 - pow(lo / hi, 2.5)), -0.4);
        float at = 6.2831853 * rnd(o), out_ = fc[0] * sqrt(rnd(o));
        bool other = b >= 0 && (i & 1) != 0;
        int host = other ? b : a;
        float3 away = other ? -n : n;
        float3 p = x + (t * cos(at) + u * sin(at)) * out_ + away * r;
        st3(d.x, k, qrot(qinv(ld4(s.q, host)), p - ld3(s.x, host)));
        st3(d.v, k, (on_sphere(o) + 0.6 * away) * spread * lerp(0.2, 1.0, rnd(o)) * pow(lo / r, 0.4));
        d.r[k] = r;
        float3 ax = on_sphere(o);
        float half_turn = 3.1415927 * rnd(o);
        st4(d.q, k, float4(ax * sin(half_turn), cos(half_turn)));
        st3(d.w, k, on_sphere(o) * min(0.5 * spread / r, 80.0) * rnd(o));
        d.rho[k] = fc[3];
        d.quiet[k] = 0.0;
        d.host[k] = host;
        d.kind[k] = d.bond_kind[c];
        d.state[k] = WAIT;
    }
}

// what p's ball meets among the bodies and fixed shapes: the deepest, but for `skip`
float nearest(Rigid* s, float3 p, float r, int skip, out int who, out float3 n)
{
    float best = r;
    who = -1;
    n = float3(0, 0, 1);
    BvhQuery q = bvh_query_aabb(*s.bvh, p - r, p + r);
    int j;
    float3 m;
    while (q.next(j))
        if (j != skip && (s.held[j] & 4) == 0)
        {
            float g = to_shape(s, j, p, best, m);
            if (g < best) { best = g; who = j; n = m; }
        }
    for (j = s.nb; j < s.ng; ++j)
    {
        float g = to_shape(s, j, p, best, m);
        if (g < best) { best = g; who = j; n = m; }
    }
    return best;
}

[shader("compute")][numthreads(32, 1, 1)]
void rb_shard_move(uint3 tid: SV_DispatchThreadID)
{
    Shards* d = shards();
    Rigid* s = pc.s;
    int i = int(tid.x);
    if (i >= d.ncap || d.state[i] == 0) return;
    float h = pc.h, r = d.r[i];
    int who;
    float3 n;
    if (d.state[i] == WAIT)
    {
        int host = d.host[i];
        float3 p = ld3(s.x, host) + qrot(ld4(s.q, host), ld3(d.x, i));
        if (nearest(s, p, r, host, who, n) < 0.9 * r)
        {
            d.quiet[i] += h;
            if (d.quiet[i] > WAIT_MOST) d.state[i] = 0;
            return;
        }
        st3(d.x, i, p);
        st3(d.v, i, ld3(d.v, i) + body_v(s, host, p));
        d.state[i] = FLY;
        d.quiet[i] = 0.0;
    }
    float3 x = ld3(d.x, i), v = ld3(d.v, i);
    if (d.state[i] == REST)
    {
        int host = d.host[i];
        bool up = host >= 0 && length(body_v(s, host, x)) > STILL;
        if (!up && nearest(s, x, 0.8 * r, host, who, n) < 0.8 * r) up = length(body_v(s, who, x)) > STILL;
        if (!up) return;
        d.state[i] = FLY;
        d.quiet[i] = 0.0;
    }
    v += float3(s.gx, s.gy, s.gz) * h;
    v /= 1.0 + AIR / (d.rho[i] * r) * length(v) * h;
    x += v * h;
    int on = -1;
    bool held_up = false;
    for (int k = 0; k < 3; ++k)  // (a corner between shapes takes a second look)
    {
        float g = nearest(s, x, r, -1, who, n);
        if (who < 0) break;
        if (k == 2 && g < 0.0) { d.state[i] = 0; return; }  // caught between two pieces: ground to dust
        x += n * (r - g);
        float3 u = v - body_v(s, who, x);
        float un = dot(u, n);
        if (un < 0.0)
        {
            float3 ut = u - n * un;
            float push = -un * (un < -0.15 ? 1.0 + BOUNCE : 1.0), l = length(ut);
            v += n * push - ut * min(1.0, FRICTION * push / max(l, 1.0e-9));
        }
        float3 slip = v - body_v(s, who, x);
        st3(d.w, i, cross(n, slip) / r);
        if (n.z > 0.5 && length(slip) < STILL) { held_up = true; on = who < s.nb ? who : -1; }
    }
    if (held_up)
    {
        d.quiet[i] += h;
        if (d.quiet[i] > STILL_FOR) { d.state[i] = REST; d.host[i] = on; v = float3(0); st3(d.w, i, float3(0)); }
    }
    float3 w = ld3(d.w, i);
    float4 q = ld4(d.q, i);
    st4(d.q, i, normalize(q + 0.5 * h * qmul(float4(w, 0.0), q)));
    st3(d.x, i, x);
    st3(d.v, i, v);
}

[shader("compute")][numthreads(64, 1, 1)]
void rb_shard_see(uint3 tid: SV_DispatchThreadID)  // the ones not there are spread over the grid's far cells
{
    Shards* d = shards();
    int i = int(tid.x);
    if (i >= d.ncap) return;
    bool here = d.state[i] == FLY || d.state[i] == REST;
    st3(d.gx, i, here ? ld3(d.x, i) : float3(1.0e3 + d.cell * (i & 1023), d.cell * (i >> 10), 0.0));
}

[shader("compute")][numthreads(32, 1, 1)]
void rb_shard_near(uint3 tid: SV_DispatchThreadID)
{
    Shards* d = shards();
    int i = int(tid.x);
    if (i >= d.ncap) return;
    float3 dx = float3(0), dv = float3(0);
    int mine = d.state[i];
    if (mine == FLY || mine == REST)
    {
        float3 x = ld3(d.x, i), v = ld3(d.v, i);
        float r = d.r[i], m = d.rho[i] * r * r * r, hits = 0.0;
        bool up = false, deep = false;
        HashGridQuery q = hash_grid_query(*d.grid, ld3(d.gx, i), 1.3 * r + 0.5 * d.cell);
        int j;
        while (q.next(j))
        {
            int his = d.state[j];
            if (j == i || (his != FLY && his != REST)) continue;
            float3 e = x - ld3(d.x, j);
            float l = length(e), pen = r + d.r[j] - l;
            if (pen <= 0.0) continue;
            float3 n = l > 1.0e-7 ? e / l : float3(0, 0, i > j ? 1.0 : -1.0);
            float mj = d.rho[j] * d.r[j] * d.r[j] * d.r[j];
            float3 u = v - ld3(d.v, j);
            deep = deep || pen > 0.12 * min(r, d.r[j]);
            if (mine == REST && his == REST) { up = up || pen > 0.18 * min(r, d.r[j]); continue; }
            if (mine == REST) { up = up || (length(u) > 0.3 && mj > 0.3 * m); continue; }
            float share = his == REST ? 1.0 : mj / (m + mj);
            // in a pile the lower one stands on what is below it: the upper gives way
            float up_mj = mj * pow(8.0, clamp(3.0 * n.z, -1.0, 1.0));
            dx += n * (pen * (his == REST ? 1.0 : up_mj / (m + up_mj)));
            float un = dot(u, n);
            if (un < 0.0) dv -= share * (n * un + PILE_FRICTION * (u - n * un));
            hits += 1.0;
        }
        if (up) d.quiet[i] = -1.0;
        else if (deep && mine == FLY) d.quiet[i] = 0.0;  // still pressed into another: not yet at rest
        if (hits > 0.0) { dx *= min(1.0, 1.5 / hits); dv /= hits; }
        float most = 0.5 * r, l = length(dx);
        if (l > most) dx *= most / l;
    }
    st3(d.move, 2 * i, dx);
    st3(d.move, 2 * i + 1, dv);
}

[shader("compute")][numthreads(64, 1, 1)]
void rb_shard_apply(uint3 tid: SV_DispatchThreadID)
{
    Shards* d = shards();
    int i = int(tid.x);
    if (i >= d.ncap) return;
    if (d.state[i] == REST && d.quiet[i] < 0.0) { d.state[i] = FLY; d.quiet[i] = 0.0; return; }
    if (d.state[i] != FLY) return;
    float3 dx = ld3(d.move, 2 * i), v = ld3(d.v, i) + ld3(d.move, 2 * i + 1);
    if (any(dx != 0.0) || any(ld3(d.move, 2 * i + 1) != 0.0))
    {
        st3(d.x, i, ld3(d.x, i) + dx);
        if (length(v) < 3.0 * STILL)  // lying in a pile
        {
            v *= 0.9;
            d.quiet[i] += pc.h;
            if (d.quiet[i] > 2.0 * STILL_FOR) { d.state[i] = REST; d.host[i] = -1; v = float3(0); st3(d.w, i, float3(0)); }
        }
        else d.quiet[i] = 0.0;
        st3(d.v, i, v);
    }
}
