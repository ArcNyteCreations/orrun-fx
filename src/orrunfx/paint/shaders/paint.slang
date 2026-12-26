// SPDX-License-Identifier: GPL-3.0-or-later
// Paint on bricks (P1, orrunfx.paint): every level-0 tile texel of a brick store is a paint sample. Kernels:
//   ps_surface  texel -> its point on the zero set (along the facing axis) and the field normal there
//   ps_bakes    curvature, cavity, ambient occlusion and thickness from the SDF (the paint stack's masks)
//   ps_stack    the layer stack (orrunfx.paint.core.layers.evaluate's maths, compiled by orrunfx.paint.stack)
//   ps_dabs     a brush stroke's coverage per sample;  ps_project  a camera image projected on the samples
// Distances come from simkit's brick reader (bricks.slang over the renderer's brick_read.slang).
import bricks;
import grid;

static const int DATA_ALIGN = 256;  // data offsets travel as float32 in units of 256 floats (exact to 4G floats)
static const int CH = 19;      // channel slots: albedo 0-2, roughness 3, specular 4, metal 5, normal 6-8,
                               // anisotropy 9, tangent 10-12, emission 13-15, height 16 (mm), opacity 17,
                               // coat 18 (stack.CHANNELS)
static const int DEPTH = 4;    // folders inside folders
static const int INS = 32;     // floats an instruction
static const float PI = 3.14159265358979;

// one push struct for every entry (a replay kernel takes one): what b0..b4 and i0..i2 are is per entry, below
struct PC { BrickArrays* bricks; float* b0; float* b1; float* b2; float* b3; float* b4; int n; int i0; int i1; int i2; };
[[vk::push_constant]] ConstantBuffer<PC> pc;

// ---- surface --------------------------------------------------------------------------------------------------------
// params: origin xyz, cell; tiles: (brick x, y, z, facing) per tile; out per texel: p xyz, ok, n xyz, 0
float sdf(BrickArrays* b, int s, float3 p) { return brick_query(*b, s, p).x; }

[shader("compute")][numthreads(64, 1, 1)]
void ps_surface(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // b0 tiles (int4), b1 params, b2 out; i0 r, i1 store
{
    int r = pc.i0, store = pc.i1;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    int r2 = r * r;
    int ti = i / r2, k = i % r2;
    int4 t = int4(asint(pc.b0[4 * ti]), asint(pc.b0[4 * ti + 1]), asint(pc.b0[4 * ti + 2]), asint(pc.b0[4 * ti + 3]));
    int f = t.w, ax = f / 2;
    float sg = (f % 2 == 0) ? 1.0 : -1.0;
    int ua = ax == 0 ? 1 : 0, va = ax == 2 ? 1 : 2;
    float cell = pc.b1[3];
    float L = 8.0 * cell;
    float3 lo = float3(pc.b1[0], pc.b1[1], pc.b1[2]) + float3(t.xyz) * L;
    float3 p = lo;
    p[ua] = lo[ua] + (float(k % r) + 0.5) / float(r) * L;
    p[va] = lo[va] + (float(k / r) + 0.5) / float(r) * L;
    // walk the facing axis through the brick (and a cell either side) for a crossing whose outside is the facing's
    float a0 = lo[ax] - cell, a1 = lo[ax] + L + cell;
    float step = 0.5 * cell;
    float best = 3.0e38, bestx = lo[ax] + 0.5 * L;
    float prev_x = a0;
    float3 q = p; q[ax] = a0;
    float prev_d = sdf(pc.bricks, store, q);
    int found = 0;
    for (float x = a0 + step; x <= a1 + 1.0e-6 * L; x += step)
    {
        q[ax] = x;
        float d = sdf(pc.bricks, store, q);
        if (abs(d) < best) { best = abs(d); bestx = x; }
        bool cross = sg > 0.0 ? (prev_d <= 0.0 && d > 0.0) : (prev_d > 0.0 && d <= 0.0);
        if (cross && found == 0)
        {
            float xa = prev_x, xb = x, da = prev_d;
            for (int it = 0; it < 20; it++)  // bisection: exact enough at any cell size
            {
                float xm = 0.5 * (xa + xb);
                q[ax] = xm;
                float dm = sdf(pc.bricks, store, q);
                if ((dm > 0.0) == (da > 0.0)) { xa = xm; da = dm; } else xb = xm;
            }
            bestx = 0.5 * (xa + xb);
            found = 1;
        }
        prev_x = x; prev_d = d;
    }
    p[ax] = bestx;
    float4 dg = brick_query(*pc.bricks, store, p);
    if (found == 0 && dot(dg.yzw, dg.yzw) < 0.25)  // the line stays past the band (a tile's corner texel): the
    {                                                // brick's 4^3 grid point nearest the surface, then walk
        float bd = 3.0e38;
        float3 bq = p;
        for (int gz = 0; gz < 4; gz++)
            for (int gy = 0; gy < 4; gy++)
                for (int gx = 0; gx < 4; gx++)
                {
                    float3 c = lo + (float3(gx, gy, gz) + 0.5) * 0.25 * L;
                    float d = abs(sdf(pc.bricks, store, c));
                    if (d < bd) { bd = d; bq = c; }
                }
        p = bq;
        dg = brick_query(*pc.bricks, store, p);
    }
    if (found == 0)  // no crossing on the line: walk to the nearest point of the zero set
        for (int it = 0; it < 6; it++)
        {
            float g2 = dot(dg.yzw, dg.yzw);
            if (g2 < 0.25) break;  // outside every brick: no slope to follow
            p -= dg.x * dg.yzw / g2;
            dg = brick_query(*pc.bricks, store, p);
        }
    float3 n = dg.yzw;
    float ln = length(n);
    n = ln > 1.0e-12 ? n / ln : float3(0.0);
    if (found == 0 && ln > 0.5 && abs(dg.x) < 0.1 * cell) found = 2;
    float* o = pc.b2 + 8 * i;
    o[0] = p.x; o[1] = p.y; o[2] = p.z; o[3] = float(found);
    o[4] = n.x; o[5] = n.y; o[6] = n.z; o[7] = 0.0;
}

// ---- bakes ---------------------------------------------------------------------------------------------------------
// samples: 8 floats a sample (p, ok, n, 0) in store-local units; params: edge width, cavity width, ao distance,
// thickness distance, cell, ao rays, thickness rays, curvature scale (local units per metre).
// out (nb a sample): curvature in -1..1, ao 1 = open, cavity 0..1, thickness 1 = thick  (the paint core's bakes' ranges)
float3 surface_normal(BrickArrays* b, int s, inout float3 q)
{
    float4 dg = brick_query(*b, s, q);
    for (int it = 0; it < 3; it++)  // onto the zero set: the band holds true distances only near it
    {
        float g2 = dot(dg.yzw, dg.yzw);
        if (g2 < 0.25) break;
        q -= dg.x * dg.yzw / g2;
        dg = brick_query(*b, s, q);
    }
    float l = length(dg.yzw);
    return l > 1.0e-12 ? dg.yzw / l : float3(0.0);
}

// mean curvature x 2 (the divergence of the unit normal along the surface: 2 / r on a sphere of radius r), over
// a step of half the edge width, mapped as the paint core's bake: tanh(div n * w / 2), convex positive
float curvature(BrickArrays* b, int s, float3 p, float3 n, float w)
{
    float h = 0.5 * w;
    float3 hp = abs(n.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(hp, n));
    float3 bt = cross(n, t);
    float div = 0.0;
    for (int a = 0; a < 2; a++)
    {
        float3 e = a == 0 ? t : bt;
        float3 qp = p + h * e, qm = p - h * e;
        float3 np = surface_normal(b, s, qp), nm = surface_normal(b, s, qm);
        div += dot(np - nm, e) / max(dot(qp - qm, e), 1.0e-12);
    }
    return tanh(div * w * 0.5);
}

float3x3 frame_of(float3 n, int i)
{
    float3 hp = abs(n.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(hp, n));
    float3 bb = cross(n, t);
    float a = frac(float(i) * 0.6180339887) * 2.0 * PI;  // the splat bake's hashed twist
    float c = cos(a), sn = sin(a);
    return float3x3(c * t + sn * bb, -sn * t + c * bb, n);
}

// fraction of rays about n that reach the other side of the surface within dist (outside: hit; inside: exit)
float hits(BrickArrays* b, int s, float3 p, float3 n, float* dirs, int rays, float dist, float cell, int i)
{
    float3x3 F = frame_of(n, i);
    float inside = 1.0;
    int hit = 0;
    float3 start = p + 2.0 * cell * n;
    float sgn = sdf(b, s, start) < 0.0 ? -1.0 : 1.0;  // inward rays (thickness) start inside
    for (int k = 0; k < rays; k++)
    {
        float3 dl = float3(dirs[3 * k], dirs[3 * k + 1], dirs[3 * k + 2]);
        float3 d = dl.x * F[0] + dl.y * F[1] + dl.z * F[2];
        float t = 0.0;
        while (t < dist)
        {
            float v = sdf(b, s, start + t * d) * sgn;
            if (v < 0.25 * cell) { hit++; break; }
            t += max(v, 0.5 * cell);
        }
    }
    return float(hit) / float(max(rays, 1));
}

[shader("compute")][numthreads(64, 1, 1)]
void ps_bakes(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // b0 samples, b1 dirs, b2 params, b3 out; i0 want, i1 store, i2 nb
{
    int want = pc.i0, store = pc.i1;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float* sm = pc.b0 + 8 * i;
    float3 p = float3(sm[0], sm[1], sm[2]);
    float3 n = float3(sm[4], sm[5], sm[6]);
    float* o = pc.b3 + pc.i2 * i;
    float* q = pc.b2;
    float u = q[7];  // local units a metre
    float cell = q[4];
    if ((want & 1) != 0) o[0] = curvature(pc.bricks, store, p, n, q[0] * u);
    if ((want & 4) != 0) o[2] = max(-curvature(pc.bricks, store, p, n, q[1] * u), 0.0);
    if ((want & 2) != 0) o[1] = 1.0 - hits(pc.bricks, store, p, n, pc.b1, int(q[5]), q[2] * u, cell, i);
    if ((want & 8) != 0) o[3] = 1.0 - hits(pc.bricks, store, p, -n, pc.b1, int(q[6]), q[3] * u, cell, i);
}

// ---- noise (orrunfx.paint.core.noise, the same hash bit for bit) -----------------------------------------------------
float hash3(int3 c, uint seed)
{
    uint h = (uint(c.x) * 0x8DA6B343u) ^ (uint(c.y) * 0xD8163841u) ^ (uint(c.z) * 0xCB1AB31Fu) ^ (seed * 0x9E3779B1u);
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h & 0xFFFFFFu) / 16777216.0;
}

float value_noise(float3 p, uint seed)
{
    float3 fl = floor(p);
    float3 f = p - fl;
    float3 u = f * f * (3.0 - 2.0 * f);
    int3 i = int3(fl);
    float out = 0.0;
    for (int dx = 0; dx < 2; dx++)
        for (int dy = 0; dy < 2; dy++)
            for (int dz = 0; dz < 2; dz++)
            {
                float w = (dx == 1 ? u.x : 1.0 - u.x) * (dy == 1 ? u.y : 1.0 - u.y) * (dz == 1 ? u.z : 1.0 - u.z);
                out += w * hash3(i + int3(dx, dy, dz), seed);
            }
    return out;
}

float fbm_q(float3 q, int oct, float rough, int seed)
{
    float total = 0.0, amp = 1.0, norm = 0.0;
    for (int o = 0; o < oct; o++)
    {
        total += amp * value_noise(q * float(1 << o) + 17.31 * float(o), uint(seed + 101 * o));
        norm += amp;
        amp *= rough;
    }
    float v = total / norm;
    return clamp(0.5 + (v - 0.5) * (1.6 + 0.4 * float(min(oct, 4))), 0.0, 1.0);
}

// ---- grooves (orrunfx.paint.core.noise.groove_*) ----------------------------------------------------------------------
struct Groove { int pattern; int profile; float3 a; float3 f; float3 c; float radius; float pitch; float streak;
                float jitter; int seed; float band; };

Groove groove_at(float* g)  // g: pattern, profile, axis 3, feed 3, centre 3, radius, pitch, streak, jitter, seed
{
    Groove s;
    s.pattern = int(g[0]); s.profile = int(g[1]);
    s.a = float3(g[2], g[3], g[4]); s.f = float3(g[5], g[6], g[7]); s.c = float3(g[8], g[9], g[10]);
    s.radius = g[11]; s.pitch = g[12]; s.streak = g[13]; s.jitter = g[14]; s.seed = int(g[15]);
    s.band = max(g[25], 1.0);  // fills only (g[24..26]: bands, band, its fade)
    return s;
}

void perp_frame(float3 a, out float3 e1, out float3 e2)
{
    float3 h = abs(a.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    e1 = normalize(cross(h, a));
    e2 = cross(a, e1);
}

// gradient of the mark coordinate (marks run perpendicular to it) and the noise coordinate q
void groove_frame(Groove s, float3 pos, out float3 g, out float3 q)
{
    float3 rel = pos - s.c;
    if (s.pattern == 0)  // linear
    {
        float3 e1, e2;
        perp_frame(s.a, e1, e2);
        g = e1;
        q = float3(dot(rel, e1) / s.pitch, dot(rel, e2) / s.pitch, dot(rel, s.a) / s.streak);
        return;
    }
    if (s.pattern == 1)  // turned
    {
        float z = dot(rel, s.a);
        float3 rv = rel - z * s.a;
        float rho = length(rv);
        g = rv / max(rho, 1.0e-12) + s.a;
        q = float3(rho / s.pitch, z / s.pitch, 0.0) + rel / s.streak;
        return;
    }
    float3 f, lat;
    if (s.pattern == 2) { f = s.f; lat = cross(s.a, s.f); }
    else { float3 e2; f = s.a; perp_frame(s.a, lat, e2); }
    float x = dot(rel, f), w = dot(rel, lat);
    float root = sqrt(max(s.radius * s.radius - w * w, 0.0));
    float slope = root > 1.0e-9 ? w / root : 0.0;
    g = f + slope * lat;
    q = float3((x - root) / s.pitch, w / s.streak, dot(rel, cross(f, lat)) / s.streak);
}

float groove_height(Groove s, float3 q)
{
    if (s.profile == 0)
        return 0.65 * value_noise(q, uint(s.seed)) + 0.35 * value_noise(q * 2.0 + 7.1, uint(s.seed + 1));
    float wob = value_noise(q * float3(0.25, 1.0, 1.0), uint(s.seed)) - 0.5;
    return 0.5 + 0.5 * cos(2.0 * PI * (q.x + s.jitter * wob));
}

float groove_band(Groove s, float3 q)  // coarse streak bands (paint.core.noise.groove_band)
{
    float b = 1.0 / s.band;
    return value_noise(q * float3(b, b, 1.0) + 3.3, uint(s.seed + 2));
}

float groove_relief(Groove s, float3 q, float fade, float bw, float fade_b)
{
    return (1.0 - bw) * fade * (groove_height(s, q) - 0.5) + bw * fade_b * (groove_band(s, q) - 0.5);
}

// ---- the stack -----------------------------------------------------------------------------------------------------
float mask_raw(float* ins, int i, float3 p, float3 n, float* bk, float* data)
{
    int kind = int(ins[1]);
    float* q = ins + 8;
    if (kind == 0) return data[DATA_ALIGN * int(q[0]) + i];                                            // paint
    if (kind == 1) return q[0];                                                           // constant
    if (kind == 2)                                                                        // curvature (side)
    {
        float c = bk[0];
        int side = int(q[0]);
        return side == 0 ? max(c, 0.0) : side == 1 ? max(-c, 0.0) : side == 2 ? abs(c) : 0.5 + 0.5 * c;
    }
    if (kind == 3) return q[0] > 0.5 ? 1.0 - bk[1] : bk[1];                               // ao (occluded)
    if (kind == 4) return bk[int(q[0])];                                                  // a bake slot
    if (kind == 6)                                                                        // noise
    {
        float t = fbm_q(p / q[0], int(q[1]), q[2], int(q[3]));
        return 0.5 + (t - 0.5) * q[4];
    }
    if (kind == 7)                                                                        // height
    {
        float h = dot(p, float3(q[0], q[1], q[2]));
        float span = q[4] - q[3];
        return clamp((h - q[3]) / (abs(span) > 1.0e-12 ? span : 1.0e-12), 0.0, 1.0);
    }
    if (kind == 8) return pow(clamp(dot(n, float3(q[0], q[1], q[2])), 0.0, 1.0), q[3]); // facing
    if (kind == 9)                                                                        // region
    {
        float soft = max(q[7], 1.0e-9);
        float d;
        if (q[8] < 0.5) d = length(p - float3(q[0], q[1], q[2])) - q[3];
        else
        {
            float3 m = max(float3(q[0], q[1], q[2]) - p, p - float3(q[3], q[4], q[5]));
            d = max(m.x, max(m.y, m.z));
        }
        return soft > 1.0e-6 ? clamp(0.5 - d / soft, 0.0, 1.0) : (d <= 0.0 ? 1.0 : 0.0);
    }
    if (kind == 12)                                                                       // a named feature
    {
        int fk = int(q[0]);
        float wd = max(q[1], 1.0e-9);
        float d = 3.0e38;
        if (fk == 0)  // flat face: point, normal, half axes u, v (rows 2-13)
        {
            float3 c = float3(q[2], q[3], q[4]), fn = float3(q[5], q[6], q[7]);
            float3 u = float3(q[8], q[9], q[10]), v = float3(q[11], q[12], q[13]);
            float3 rel = p - c;
            float uu = dot(rel, u) / max(dot(u, u), 1.0e-20), vv = dot(rel, v) / max(dot(v, v), 1.0e-20);
            float out_u = max(abs(uu) - 1.0, 0.0) * length(u), out_v = max(abs(vv) - 1.0, 0.0) * length(v);
            if (dot(n, fn) < 0.5 || abs(dot(rel, fn)) > q[14]) return 0.0;
            d = length(float2(out_u, out_v));
        }
        else if (fk == 1)  // straight edge: E, d, s0, s1
        {
            float3 E = float3(q[2], q[3], q[4]), dd = float3(q[5], q[6], q[7]);
            float s = clamp(dot(p - E, dd), q[8], q[9]);
            d = length(p - (E + s * dd));
        }
        else if (fk == 2)  // rim: centre, axis, radius
        {
            float3 c = float3(q[2], q[3], q[4]), a = float3(q[5], q[6], q[7]);
            float3 rel = p - c;
            float z = dot(rel, a);
            float3 rv = rel - z * a;
            d = length(float2(length(rv) - q[8], z));
        }
        else if (fk == 3) d = length(p - float3(q[2], q[3], q[4]));  // corner
        else if (fk == 4)  // curved face: its part (a bake slot) where the normal is off the axis
        {
            float own = bk[int(q[2])];
            float3 a = float3(q[3], q[4], q[5]);
            return own * (abs(dot(n, a)) < q[6] ? 1.0 : 0.0);
        }
        else return bk[int(q[2])];  // a part: its bake slot
        return 1.0 - smoothstep(0.5 * wd, wd, d);
    }
    return 0.0;
}

float mask_eval(float* ins, int i, float3 p, float3 n, float* bk, float* data)
{
    float v = mask_raw(ins, i, p, n, bk, data);
    float lo = ins[3], hi = ins[4], span = hi - lo;
    v = clamp((v - lo) / (abs(span) > 1.0e-9 ? span : 1.0e-9), 0.0, 1.0);
    if (ins[5] != 0.0) v = v + ins[5] * (v * v * (3.0 - 2.0 * v) - v);
    if (ins[6] > 0.5) v = 1.0 - v;
    return v * ins[7];
}

// the mask so far (have 0: none) with one more, by stack.MASK_OP
float mask_op(int have, float m, float v, int mo)
{
    if (have == 0 || mo == 5) return v;
    if (mo == 0) return m * v;
    if (mo == 1) return min(m + v, 1.0);
    if (mo == 2) return max(m - v, 0.0);
    return mo == 3 ? max(m, v) : min(m, v);
}

float3 unit3(float3 v) { return v / max(length(v), 1.0e-12); }

// a channel's first slot and its width (stack.SLOT, stack.WIDTH)
int slot_of(int ch) { return ch == 0 ? 0 : ch == 1 ? 3 : ch == 2 ? 4 : ch == 3 ? 5 : ch == 4 ? 6 : ch == 5 ? 9 :
                             ch == 6 ? 10 : ch == 7 ? 13 : ch == 8 ? 16 : ch == 9 ? 17 : 18; }
int width_of(int ch) { return (ch == 0 || ch == 7) ? 3 : 1; }

void blend(inout float st[CH], int ch, int width, float3 v, float w, int mode, float3 geo)
{
    int at = slot_of(ch);
    if (ch == 4)  // normal
    {
        float3 prev = float3(st[6], st[7], st[8]);
        float3 o = mode == 6 ? unit3(prev + w * (v - geo)) : unit3(prev + w * (v - prev));
        st[6] = o.x; st[7] = o.y; st[8] = o.z;
        return;
    }
    if (ch == 6)  // tangent: a direction with no sign
    {
        float3 prev = float3(st[10], st[11], st[12]);
        if (dot(v, prev) < 0.0) v = -v;
        float3 o = prev + w * (v - prev);
        float l = length(o);
        if (l > 1.0e-9) o /= l; else o = prev;
        st[10] = o.x; st[11] = o.y; st[12] = o.z;
        return;
    }
    for (int c = 0; c < width; c++)
    {
        float pv = st[at + c], x = v[c], target;
        if (mode == 0) target = x;
        else if (mode == 1) target = pv * x;
        else if (mode == 2) target = pv + x;
        else if (mode == 3) target = pv - x;
        else if (mode == 4) target = 1.0 - (1.0 - pv) * (1.0 - x);
        else if (mode == 5) target = pv < 0.5 ? 2.0 * pv * x : 1.0 - 2.0 * (1.0 - pv) * (1.0 - x);
        else target = pv + (x - 0.5);
        float o = pv + w * (target - pv);
        if (ch == 0 || ch == 7) o = max(o, 0.0);  // albedo, emission
        else if (ch != 8) o = clamp(o, 0.0, 1.0);  // roughness, specular, metal, anisotropy, opacity, coat (height: mm)
        st[at + c] = o;
    }
}

float3 fill_value(float* ins, int ch, float3 p, float3 n, float3x3 R)
{
    int src = int(ins[3]);
    float* q = ins + 4;
    if (src == 0)  // value
    {
        float3 v = float3(q[0], q[1], q[2]);
        if (ch == 4) { float3 t = unit3(v); return unit3(R[0] * t.x + R[1] * t.y + n * t.z); }
        if (ch == 6) return unit3(v - dot(n, v) * n);
        return v;
    }
    if (src == 1)  // noise: scale, octaves, roughness, seed, fade, lo 3, hi 3
    {
        float t = fbm_q(p / q[0], int(q[1]), q[2], int(q[3]));
        t = 0.5 + (t - 0.5) * q[4];
        return float3(q[5], q[6], q[7]) + (float3(q[8], q[9], q[10]) - float3(q[5], q[6], q[7])) * t;
    }
    if (src == 2)  // bump: scale, octaves, strength, seed
    {
        int oct = int(q[1]);
        float h = 0.05 * q[0] / float(1 << max(oct - 1, 0));
        float3 g;
        for (int a = 0; a < 3; a++)
        {
            float3 e = float3(0.0); e[a] = h;
            g[a] = (fbm_q((p + e) / q[0], oct, 0.5, int(q[3])) - fbm_q((p - e) / q[0], oct, 0.5, int(q[3]))) / (2.0 * h);
        }
        g = g - dot(g, n) * n;
        return unit3(n - q[2] * q[0] * g);
    }
    // grooves: spec (16 floats), fade, strength, lo 3, hi 3, bands, band (pitches), fade of the bands
    Groove s = groove_at(q);
    float fade = q[16];
    float3 g, nq;
    groove_frame(s, p, g, nq);
    float3 t;
    if (s.pattern == 1)  // turned: round the spin axis, laid on the surface
    {
        t = cross(s.a, p - s.c);
        t = unit3(t - dot(t, n) * n);
    }
    else t = unit3(cross(n, g));
    if (ch == 6) return t;
    if (ch == 4)
    {
        float3 across = unit3(cross(t, n));
        float e = 0.25 * s.pitch;
        float3 g2, qp, qm;
        groove_frame(s, p + e * across, g2, qp);
        groove_frame(s, p - e * across, g2, qm);
        float slope = (groove_relief(s, qp, fade, q[24], q[26]) - groove_relief(s, qm, fade, q[24], q[26]))
                      / (2.0 * e) * s.pitch;
        return unit3(n - q[17] * slope * across);
    }
    float hgt = 0.5 + groove_relief(s, nq, fade, q[24], q[26]);
    float3 lo = float3(q[18], q[19], q[20]), hi = float3(q[21], q[22], q[23]);
    return lo + (hi - lo) * hgt;
}

// samples: 8 floats (p world, 0, n world, 0); data[0..CH) of each sample's base is at code's data (base offset);
// out: CH floats a sample. Ops: 1 layer (opacity), 2 mask, 3 fill (ch, blend, source...), 4 paint (ch, blend,
// values offset, width, alpha offset), 5 base (data offset: CH floats a sample), 6 folder start (keep the channels
// so far), 7 folder end (mix the folder's result over what was kept by the folder's opacity x its masks), 8 mask group
// start, 9 mask group end (mask op, invert, opacity: the group's own mask combined with the layer's so far).
[shader("compute")][numthreads(64, 1, 1)]
void ps_stack(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // b0 samples, b1 bakes, b2 code, b3 data, b4 out; i0 ncode, i1 nb
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float* sm = pc.b0 + 8 * i;
    float3 p = float3(sm[0], sm[1], sm[2]);
    float3 geo = float3(sm[4], sm[5], sm[6]);
    float3 hp = abs(geo.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tx = unit3(cross(hp, geo));
    float3x3 R = float3x3(tx, cross(geo, tx), geo);
    float* bk = pc.b1 + pc.i1 * i;
    float* data = pc.b3;
    float st[CH] = {};
    float opacity = 0.0, m = 1.0;
    int have = 0;
    float out_m = 1.0;  // the layer's mask outside a mask group
    int out_have = 0;
    float kept[DEPTH * CH] = {};
    int depth = 0;
    // min(k, last): lavapipe runs a load that is the same for every lane once more after the last step, with no lane
    // left, and the step past the end can be unmapped memory (as in issue 530)
    int last = max(pc.i0 - 1, 0);
    for (int k = 0; k < pc.i0; k++)
    {
        float* ins = pc.b2 + INS * min(k, last);
        int op = int(ins[0]);
        if (op == 5)
        {
            for (int c = 0; c < CH; c++) st[c] = data[DATA_ALIGN * int(ins[1]) + CH * i + c];
        }
        else if (op == 1) { opacity = ins[1]; m = 1.0; have = 0; }
        else if (op == 6)
        {
            if (depth < DEPTH) for (int c = 0; c < CH; c++) kept[depth * CH + c] = st[c];
            depth++;
        }
        else if (op == 7)
        {
            depth--;
            if (depth >= 0 && depth < DEPTH)
            {
                float w = opacity * m;
                for (int c = 0; c < CH; c++) st[c] = kept[depth * CH + c] + w * (st[c] - kept[depth * CH + c]);
                float3 nn = unit3(float3(st[6], st[7], st[8]));
                st[6] = nn.x; st[7] = nn.y; st[8] = nn.z;
                float3 tt = float3(st[10], st[11], st[12]);
                if (length(tt) > 1.0e-9) { tt = unit3(tt); st[10] = tt.x; st[11] = tt.y; st[12] = tt.z; }
            }
        }
        else if (op == 2)
        {
            m = mask_op(have, m, mask_eval(ins, i, p, geo, bk, data), int(ins[2]));
            have = 1;
        }
        else if (op == 8) { out_m = m; out_have = have; m = 1.0; have = 0; }
        else if (op == 9)
        {
            m = mask_op(out_have, out_m, (ins[2] > 0.5 ? 1.0 - m : m) * ins[3], int(ins[1]));
            have = 1;
        }
        else if (op == 3)
        {
            int ch = int(ins[1]);
            float3 v = fill_value(ins, ch, p, geo, R);
            int width = width_of(ch);
            blend(st, ch, width, v, opacity * m, int(ins[2]), geo);
        }
        else if (op == 4)
        {
            int ch = int(ins[1]);
            int width = int(ins[4]);
            int off = DATA_ALIGN * int(ins[3]);
            float3 v = float3(data[off + width * i], width > 1 ? data[off + width * i + 1] : 0.0,
                              width > 2 ? data[off + width * i + 2] : 0.0);
            float a = ins[5] >= 0.0 ? data[DATA_ALIGN * int(ins[5]) + i] : 1.0;
            blend(st, ch, width_of(ch), v, opacity * m * a, int(ins[2]), geo);
        }
    }
    float* o = pc.b4 + CH * i;
    for (int c = 0; c < CH; c++) o[c] = st[c];
}

// ---- brushes -------------------------------------------------------------------------------------------------------
// dabs: centre xyz, radius, hardness (0 soft .. 1 hard), flow, tip, seed; out: the stroke's coverage 0..1 (max of
// dabs). Tips: 0 round, 1 square (a cube in 3D: square where it meets the surface), 2 spatter (round, broken up by
// blobs a third of the radius), 3 grain (round, with fine grain a tenth of the radius), 4 chalk (round, broken at
// the rim)
[shader("compute")][numthreads(64, 1, 1)]
void ps_dabs(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // b0 samples, b1 dabs, b2 out; i0 dabs
{
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float3 p = float3(pc.b0[8 * i], pc.b0[8 * i + 1], pc.b0[8 * i + 2]);
    float cov = 0.0;
    for (int k = 0; k < pc.i0; k++)
    {
        float* d = pc.b1 + 8 * k;
        float rad = max(d[3], 1.0e-9);
        float3 rel = p - float3(d[0], d[1], d[2]);
        int tip = int(d[6]);
        float x = tip == 1 ? max(abs(rel.x), max(abs(rel.y), abs(rel.z))) / rad : length(rel) / rad;
        if (x >= 1.0) continue;
        float hard = clamp(d[4], 0.0, 0.999);
        float c = x <= hard ? 1.0 : 1.0 - smoothstep(hard, 1.0, x);
        int seed = int(d[7]);
        if (tip == 2) c *= smoothstep(0.45, 0.6, fbm_q(p / (0.33 * rad), 2, 0.5, seed));
        else if (tip == 3) c *= 0.35 + 0.65 * fbm_q(p / (0.1 * rad), 2, 0.5, seed);
        else if (tip == 4) c *= smoothstep(0.0, 0.25, fbm_q(p / (0.2 * rad), 2, 0.5, seed) - 0.6 * x + 0.3);
        cov = max(cov, c * d[5]);
    }
    pc.b2[i] = cov;
}

// ---- projection ----------------------------------------------------------------------------------------------------
// params: camera position xyz, unit; right xyz, tan(fov x / 2); up xyz, aspect h/w; forward xyz, cell; store-local
// to world: 3x4 rows (16..27) and world to local (28..39). image: rgba floats, row 0 at the top.
// out: rgba (a = 0 where the sample faces away or is hidden from the camera)
float3 xf(float* m, float3 p) { return float3(dot(float3(m[0], m[1], m[2]), p) + m[3],
                                              dot(float3(m[4], m[5], m[6]), p) + m[7],
                                              dot(float3(m[8], m[9], m[10]), p) + m[11]); }

[shader("compute")][numthreads(64, 1, 1)]
void ps_project(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)  // b0 samples, b1 params, b2 image, b3 out; i0 w, i1 h, i2 store
{
    int W = pc.i0, H = pc.i1, store = pc.i2;
    int i = int(thread_flat(gid, lt, 64));
    if (i >= pc.n) return;
    float* q = pc.b1;
    float3 pl = float3(pc.b0[8 * i], pc.b0[8 * i + 1], pc.b0[8 * i + 2]);
    float3 nl = float3(pc.b0[8 * i + 4], pc.b0[8 * i + 5], pc.b0[8 * i + 6]);
    float3 pw = xf(q + 16, pl);
    float3 cam = float3(q[0], q[1], q[2]);
    float3 rt = float3(q[4], q[5], q[6]), up = float3(q[8], q[9], q[10]), fw = float3(q[12], q[13], q[14]);
    float3 rel = pw - cam;
    float z = dot(rel, fw);
    float4 res = float4(0.0);
    float3 nw = unit3(xf(q + 16, pl + nl) - pw);
    if (z > 1.0e-6 && dot(nw, rel) < 0.0)
    {
        float sx = dot(rel, rt) / (z * q[7]), sy = dot(rel, up) / (z * q[7] * q[11]);
        if (abs(sx) <= 1.0 && abs(sy) <= 1.0)
        {
            // hidden? march from just off the surface toward the camera (store-local units)
            float3 cl = xf(q + 28, cam);
            float3 dir = cl - pl;
            float len = length(dir);
            dir /= max(len, 1.0e-12);
            float cell = q[15];
            float t = 2.0 * cell;
            bool seen = true;
            while (t < len)
            {
                float d = sdf(pc.bricks, store, pl + nl * cell + t * dir);
                if (d < 0.25 * cell) { seen = false; break; }
                t += max(d, 0.5 * cell);
            }
            if (seen)
            {
                float x = (sx * 0.5 + 0.5) * float(W) - 0.5, y = (0.5 - sy * 0.5) * float(H) - 0.5;
                int x0 = int(floor(x)), y0 = int(floor(y));
                float fx = x - float(x0), fy = y - float(y0);
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++)
                    {
                        int xi = clamp(x0 + dx, 0, W - 1), yi = clamp(y0 + dy, 0, H - 1);
                        float w = (dx == 1 ? fx : 1.0 - fx) * (dy == 1 ? fy : 1.0 - fy);
                        float* px = pc.b2 + 4 * (yi * W + xi);
                        res += w * float4(px[0], px[1], px[2], px[3]);
                    }
            }
        }
    }
    float* o = pc.b3 + 4 * i;
    o[0] = res.x; o[1] = res.y; o[2] = res.z; o[3] = res.w;
}
