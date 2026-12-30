// The race: today's bricks against curved pieces. Same rays, same ray query, same buffers style. Scratch test, not app code.
// Brick side: field.slang's walk_brick / first_root line for line, without relief and sharp-edge records (both would only slow it).
#ifndef SIDE
#define SIDE 0
#endif
#ifndef FAST
#define FAST 0
#endif
struct Shape { uint brick0; uint leaf0; uint patch0; float inv_cell; };
struct Leaf { float3 c; float S; uint first; uint word; uint2 pad; };   // word: count | table << 16
struct P { uint nrays; uint shadow; uint loops; uint offset; };
ConstantBuffer<P> par;
RaytracingAccelerationStructure tlas;
StructuredBuffer<float4> ro, rd;
RWStructuredBuffer<float4> hit;      // normal, t
StructuredBuffer<Shape> shapes;
StructuredBuffer<uint> inst_shape;
ByteAddressBuffer apron;             // u8, 729 a brick
StructuredBuffer<float> boxes;       // 6 a primitive, as the acceleration structure has them
StructuredBuffer<float4> blo;        // brick low corner
StructuredBuffer<Leaf> leaves;
ByteAddressBuffer patches;           // 24 bytes: direction, ten 16-bit coefficients
static const float LEVEL = 127.5;    // the byte where the distance is zero is set by the builder below

float cub(float4 k, float s) { return k.x + s * (k.y + s * (k.z + s * k.w)); }
float refine(float4 k, float a, float b, float fa, float fb)
{
#if FAST
    float x = a - fa * (b - a) / (fb - fa);
    for (int i = 0; i < 6; i++)
    {
        float f = cub(k, x);
        if ((f < 0.0) == (fa < 0.0)) a = x; else b = x;
        float g = k.y + x * (2.0 * k.z + x * 3.0 * k.w);
        float n = x - f / g;
        x = (n >= a && n <= b) ? n : 0.5 * (a + b);
    }
    return x;
#else
    bool neg = fa < 0.0;
    for (int i = 0; i < 22; i++) { float m = 0.5 * (a + b); if ((cub(k, m) < 0.0) == neg) a = m; else b = m; }
    float ga = cub(k, a), gb = cub(k, b);
    return ga != gb ? clamp(a - ga * (b - a) / (gb - ga), a, b) : 0.5 * (a + b);
#endif
}
// first sign change of the cubic after s0, or 2
float next_root(float4 k, float s0)
{
    float r0 = 2.0, r1 = 2.0, qa = 3.0 * k.w, qb = 2.0 * k.z;
    if (abs(qa) > 1.0e-12 * (abs(qb) + abs(k.y)))
    {
        float disc = qb * qb - 4.0 * qa * k.y;
        if (disc >= 0.0) { float q = -0.5 * (qb + (qb < 0.0 ? -1.0 : 1.0) * sqrt(disc)); float x0 = q / qa, x1 = q != 0.0 ? k.y / q : x0; r0 = min(x0, x1); r1 = max(x0, x1); }
    }
    else if (abs(qb) > 0.0) r0 = -k.y / qb;
    float lo = s0, flo = cub(k, s0);
    for (int j = 0; j < 3; j++)
    {
        float hi = j == 0 ? r0 : (j == 1 ? r1 : 1.0);
        if (j < 2 && (hi <= lo || hi >= 1.0)) continue;
        float fhi = cub(k, hi);
        if ((flo < 0.0) != (fhi < 0.0)) return refine(k, lo, hi, flo, fhi);
        lo = hi; flo = fhi;
    }
    return 2.0;
}
bool clip(uint b, float3 o, float3 d, inout float tn, inout float tf)
{
    float3 lo = float3(boxes[6 * b], boxes[6 * b + 1], boxes[6 * b + 2]), hi = float3(boxes[6 * b + 3], boxes[6 * b + 4], boxes[6 * b + 5]);
    float3 id = 1.0 / select(abs(d) < 1.0e-12, float3(1.0e-12), d), a = (lo - o) * id, c = (hi - o) * id;
    tn = max(tn, max(max(min(a.x, c.x), min(a.y, c.y)), min(a.z, c.z)));
    tf = min(tf, min(min(max(a.x, c.x), max(a.y, c.y)), max(a.z, c.z)));
    return tn < tf;
}
struct Cand { float t; float3 aux; int3 cell; };
#if SIDE == 0
float corner(uint base, int x, int y, int z)
{
    uint i = base + uint(x + 9 * y + 81 * z);
    return float((apron.Load(i & ~3u) >> ((i & 3u) * 8u)) & 255u) - LEVEL;
}
float tri8(float c[8], float3 w)
{
    float4 x = lerp(float4(c[0], c[2], c[4], c[6]), float4(c[1], c[3], c[5], c[7]), w.x);
    float2 y = lerp(x.xz, x.yw, w.y);
    return lerp(y.x, y.y, w.z);
}
void corners(uint base, int3 c, out float v[8]) { for (int i = 0; i < 8; i++) v[i] = corner(base, c.x + (i & 1), c.y + ((i >> 1) & 1), c.z + (i >> 2)); }
bool test(Shape s, uint prim, float3 ol, float3 dl, float tmin, float tmax, out Cand r)
{
    uint b = s.brick0 + prim; r.t = -1.0; r.aux = 0; r.cell = 0;
    float tn = tmin, tf = tmax;
    if (!clip(b, ol, dl, tn, tf)) return false;
    float3 o = (ol - blo[b].xyz) * s.inv_cell, d = dl * s.inv_cell;
    uint base = b * 729;
    float eps = 1.0e-4 / max(max(abs(d.x), abs(d.y)), max(abs(d.z), 1.0e-20));
    int3 c = clamp(int3(floor(o + d * (tn + eps))), 0, 7), sg = select(d < 0.0, int3(-1), int3(1));
    float t = tn;
    for (int steps = 0; steps < 25; steps++)
    {
        float3 tx = select(d != 0.0, (float3(c + max(sg, 0)) - o) / d, float3(1.0e30));
        float te = min(min(tx.x, tx.y), min(tx.z, tf));
        float v[8]; corners(base, c, v);
        float mn = v[0], mx = v[0];
        for (int i = 1; i < 8; i++) { mn = min(mn, v[i]); mx = max(mx, v[i]); }
        if (mn < 0.0 && mx >= 0.0 && te > t)
        {
            float3 pa = o + d * t - float3(c), e = d * (te - t);
            float g0 = tri8(v, pa), g1 = tri8(v, pa + e / 3.0), g2 = tri8(v, pa + e * (2.0 / 3.0)), g3 = tri8(v, pa + e);
            float4 k = float4(g0, -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3, 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3, -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3);
            float q = next_root(k, 0.0);
            if (q <= 1.0) { r.t = t + q * (te - t); r.aux = clamp(pa + e * q, 0.0, 1.0); r.cell = c; return true; }
        }
        if (te >= tf) return false;
        int a = (tx.x <= tx.y && tx.x <= tx.z) ? 0 : (tx.y <= tx.z ? 1 : 2);
        c[a] += sg[a];
        if (c[a] < 0 || c[a] > 7) return false;
        t = te;
    }
    return false;
}
float3 normal_of(Shape s, uint prim, Cand h)
{
    float v[8]; corners((s.brick0 + prim) * 729, h.cell, v); float3 w = h.aux;
    float4 dx = float4(v[1] - v[0], v[3] - v[2], v[5] - v[4], v[7] - v[6]), dy = float4(v[2] - v[0], v[3] - v[1], v[6] - v[4], v[7] - v[5]), dz = float4(v[4] - v[0], v[5] - v[1], v[6] - v[2], v[7] - v[3]);
    return normalize(float3(lerp(lerp(dx.x, dx.y, w.y), lerp(dx.z, dx.w, w.y), w.z), lerp(lerp(dy.x, dy.y, w.x), lerp(dy.z, dy.w, w.x), w.z), lerp(lerp(dz.x, dz.y, w.x), lerp(dz.z, dz.w, w.x), w.y)));
}
#else
struct Patch { float3 n, u, v; float c[10]; };
float s16(uint w, int hi) { return float(hi != 0 ? int(w) >> 16 : (int(w) << 16) >> 16); }
Patch load_patch(uint i)
{
    Patch p; uint w0 = patches.Load(24 * i); uint4 w1 = patches.Load4(24 * i + 4); uint w5 = patches.Load(24 * i + 20);
    float2 q = float2(s16(w0, 0), s16(w0, 1)) / 32767.0;
    float3 n = float3(q, 1.0 - abs(q.x) - abs(q.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0));
    n = normalize(n);
    float3 a = abs(n), ax = (a.x <= a.y && a.x <= a.z) ? float3(1, 0, 0) : (a.y <= a.z ? float3(0, 1, 0) : float3(0, 0, 1));
    p.n = n; p.u = normalize(cross(n, ax)); p.v = cross(n, p.u);
    uint w[5] = { w1.x, w1.y, w1.z, w1.w, w5 };
    for (int j = 0; j < 10; j++) p.c[j] = s16(w[j >> 1], j & 1) / 16383.0;
    return p;
}
float4 along(Patch p, float3 x, float3 e)   // the patch's height above the ray, exactly a cubic in s
{
    float a = dot(x, p.u), b = dot(e, p.u), c = dot(x, p.v), d = dot(e, p.v); float k[10] = p.c;
    float4 r = float4(dot(x, p.n), dot(e, p.n), 0, 0);
    r.x -= k[0] + a * (k[1] + a * (k[3] + a * k[6])) + c * (k[2] + a * (k[4] + a * k[7]) + c * (k[5] + a * k[8] + c * k[9]));
    r.y -= k[1] * b + k[2] * d + 2.0 * k[3] * a * b + k[4] * (a * d + b * c) + 2.0 * k[5] * c * d + 3.0 * k[6] * a * a * b + k[7] * (a * a * d + 2.0 * a * b * c) + k[8] * (c * c * b + 2.0 * a * c * d) + 3.0 * k[9] * c * c * d;
    r.z -= k[3] * b * b + k[4] * b * d + k[5] * d * d + 3.0 * k[6] * a * b * b + k[7] * (b * b * c + 2.0 * a * b * d) + k[8] * (d * d * a + 2.0 * b * c * d) + 3.0 * k[9] * c * d * d;
    r.w -= b * b * (k[6] * b + k[7] * d) + d * d * (k[8] * b + k[9] * d);
    return r;
}
bool test(Shape s, uint prim, float3 ol, float3 dl, float tmin, float tmax, out Cand r)
{
    r.t = -1.0; r.aux = 0; r.cell = 0;
    float tn = tmin, tf = tmax;
    if (!clip(s.leaf0 + prim, ol, dl, tn, tf)) return false;
    Leaf L = leaves[s.leaf0 + prim];
    float3 x = (ol + dl * tn - L.c) / L.S, e = dl * ((tf - tn) / L.S);
    uint n = L.word & 0xFFFF, first = s.patch0 + L.first;
    float q = 2.0; int who = 0;
    if (n == 1)
    {
        float4 k = along(load_patch(first), x, e);
        if (k.x < 0.0 && tn > tmin) q = 0.0;          // came in below the surface: it crossed exactly at the border
        else q = next_root(k, 0.0);
    }
    else
    {
        float4 k[4]; float at[4]; uint in_ = 0, table = L.word >> 16;
        for (uint i = 0; i < n; i++) { k[i] = along(load_patch(first + i), x, e); at[i] = next_root(k[i], 0.0); if (k[i].x < 0.0) in_ |= 1u << i; }
        bool start = ((table >> in_) & 1u) != 0u;
        if (start && tn > tmin)
        {
            q = 0.0; float best = 1.0e30;
            for (uint i = 0; i < n; i++) if (abs(k[i].x) < best) { best = abs(k[i].x); who = int(i); }
        }
        else for (int go = 0; go < 12; go++)
        {
            int m = 0;
            for (uint i = 1; i < n; i++) if (at[i] < at[m]) m = int(i);
            if (at[m] > 1.0) break;
            in_ ^= 1u << m;
            if ((((table >> in_) & 1u) != 0u) != start) { q = at[m]; who = m; break; }
            at[m] = next_root(k[m], at[m] + 1.0e-6);
        }
    }
    if (q > 1.0) return false;
    r.t = tn + q * (tf - tn); r.aux = x + e * q; r.cell = int3(int(first) + who, 0, 0);
    return true;
}
float3 normal_of(Shape s, uint prim, Cand h)
{
    Patch p = load_patch(uint(h.cell.x)); float k[10] = p.c; float a = dot(h.aux, p.u), c = dot(h.aux, p.v);
    float gu = k[1] + 2.0 * k[3] * a + k[4] * c + 3.0 * k[6] * a * a + 2.0 * k[7] * a * c + k[8] * c * c;
    float gv = k[2] + k[4] * a + 2.0 * k[5] * c + k[7] * a * a + 2.0 * k[8] * a * c + 3.0 * k[9] * c * c;
    return normalize(p.n - gu * p.u - gv * p.v);
}
#endif
#ifndef PATHS
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.y * 1024 + id.x + par.offset;
    if (i >= par.nrays) return;
    RayDesc ray; ray.Origin = ro[i].xyz; ray.Direction = rd[i].xyz; ray.TMin = 0.0; ray.TMax = 1.0e6;
    RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, ray);
    Cand best; best.t = -1.0; best.aux = 0; best.cell = 0; uint bs = 0, bp = 0; float tests = 0.0; float3x4 bw = {};
    while (q.Proceed())
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint sh = inst_shape[q.CandidateInstanceID()], pr = q.CandidatePrimitiveIndex(); Cand c; tests += 1.0;
            if (test(shapes[sh], pr, q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), ray.TMin, q.CommittedRayT(), c))
            {
                q.CommitProceduralPrimitiveHit(c.t); best = c; bs = sh; bp = pr; bw = q.CandidateObjectToWorld3x4();
                if (par.shadow != 0) q.Abort();
            }
        }
    float3 n = 0;
    if (best.t >= 0.0 && par.shadow == 0) n = normalize(mul((float3x3)bw, normal_of(shapes[bs], bp, best)));
#if COUNT
    n = float3(tests, 0, 0);
#endif
    hit[i] = float4(n, best.t);
}
#endif
