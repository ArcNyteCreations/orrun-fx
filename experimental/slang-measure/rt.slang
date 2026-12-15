// Slang + Vulkan RT measurement (stack round 2026-12-15): the FR1 brick traversal of
// experimental/orrun-render/src/orrunrender/field_gpu.py ported line for line, as an intersection shader on
// hardware-traversed brick AABBs (one BLAS per store, a TLAS over instances), plus hair as FR8 round cones
// (PR 406's ray-relative round_cone_hit) and triangles for reference. Rays come from a buffer so Warp and Slang trace the very
// same rays; each ray writes (t, normal) and the instance or primitive it hit.

static const int APRON = 9;
static const int APRON3 = 729;
static const int ROOT_STEPS = 22;
static const float EDGE_COS_LO = 0.9945;
static const float EDGE_COS_HI = 0.9781;

uniform RaytracingAccelerationStructure g_tlas;
uniform StructuredBuffer<float4> g_org;   // xyz origin, w tmin
uniform StructuredBuffer<float4> g_dir;   // xyz direction, w tmax
uniform RWStructuredBuffer<float4> g_out; // t (-1 miss), world normal
uniform RWStructuredBuffer<int> g_hit;    // instance (field) / primitive (hair, triangles), -1 miss
uniform uint g_n;
uniform uint g_width;

// field
uniform StructuredBuffer<half> g_apron;   // per brick 729 corner distances in cells, x fastest
uniform StructuredBuffer<float4> g_blo;   // per brick local lower corner
uniform StructuredBuffer<int> g_nb;       // per brick 6 face neighbours (+x,-x,+y,-y,+z,-z), -1 absent
uniform StructuredBuffer<float4> g_store; // per store: cell, asfloat(first row)
uniform int g_smooth;

// hair: per FR8 round-cone piece (pa, ra), (pb, rb)
uniform StructuredBuffer<float4> g_cap0;
uniform StructuredBuffer<float4> g_cap1;

// triangles
uniform StructuredBuffer<float4> g_vtx;
uniform StructuredBuffer<uint> g_idx;

struct Payload
{
    float4 tn;
    int id;
};

struct BrickAttr
{
    float3 p;
    int b;
    int cell;
};

struct CapAttr
{
    float3 n;
};

#ifdef NEURAL_CORNER
// Neural bricks test (experimental/neural-bricks): corners decoded from per-brick latent codes by a small MLP.
#include "neural.slang"
float corner(int base, int x, int y, int z)
{
    return neural_corner(base / APRON3, x, y, z);
}
#else
float corner(int base, int x, int y, int z)
{
    return float(g_apron[base + x + APRON * y + APRON * APRON * z]);
}
#endif

float tri(float c000, float c100, float c010, float c110, float c001, float c101, float c011, float c111, float3 w)
{
    float x = w.x, y = w.y, z = w.z;
    float c00 = c000 * (1.0 - x) + c100 * x;
    float c10 = c010 * (1.0 - x) + c110 * x;
    float c01 = c001 * (1.0 - x) + c101 * x;
    float c11 = c011 * (1.0 - x) + c111 * x;
    return (c00 * (1.0 - y) + c10 * y) * (1.0 - z) + (c01 * (1.0 - y) + c11 * y) * z;
}

float sample_brick(int b, float3 p)
{
    int base = b * APRON3;
    float3 q = clamp(p, 0.0, 8.0);
    int ix = min(int(floor(q.x)), 7);
    int iy = min(int(floor(q.y)), 7);
    int iz = min(int(floor(q.z)), 7);
    float3 w = q - float3(ix, iy, iz);
    return tri(corner(base, ix, iy, iz), corner(base, ix + 1, iy, iz), corner(base, ix, iy + 1, iz),
               corner(base, ix + 1, iy + 1, iz), corner(base, ix, iy, iz + 1), corner(base, ix + 1, iy, iz + 1),
               corner(base, ix, iy + 1, iz + 1), corner(base, ix + 1, iy + 1, iz + 1), w);
}

float3 cell_gradient(int b, int cx, int cy, int cz, float3 w)
{
    int base = b * APRON3;
    float c000 = corner(base, cx, cy, cz);
    float c100 = corner(base, cx + 1, cy, cz);
    float c010 = corner(base, cx, cy + 1, cz);
    float c110 = corner(base, cx + 1, cy + 1, cz);
    float c001 = corner(base, cx, cy, cz + 1);
    float c101 = corner(base, cx + 1, cy, cz + 1);
    float c011 = corner(base, cx, cy + 1, cz + 1);
    float c111 = corner(base, cx + 1, cy + 1, cz + 1);
    float x = w.x, y = w.y, z = w.z;
    float gx = (c100 - c000) * (1.0 - y) * (1.0 - z) + (c110 - c010) * y * (1.0 - z) + (c101 - c001) * (1.0 - y) * z
               + (c111 - c011) * y * z;
    float gy = (c010 - c000) * (1.0 - x) * (1.0 - z) + (c110 - c100) * x * (1.0 - z) + (c011 - c001) * (1.0 - x) * z
               + (c111 - c101) * x * z;
    float gz = (c001 - c000) * (1.0 - x) * (1.0 - y) + (c101 - c100) * x * (1.0 - y) + (c011 - c010) * (1.0 - x) * y
               + (c111 - c110) * x * y;
    return float3(gx, gy, gz);
}

float2 sample_near(int b, float3 p, int k)
{
    float3 q = p;
    int bb = b;
    float x = p[k];
    if (p[k] > 8.0)
    {
        int j = g_nb[b * 6 + 2 * k];
        if (j >= 0) { bb = j; q[k] = p[k] - 8.0; }
        else x = 8.0;
    }
    else if (p[k] < 0.0)
    {
        int j = g_nb[b * 6 + 2 * k + 1];
        if (j >= 0) { bb = j; q[k] = p[k] + 8.0; }
        else x = 0.0;
    }
    return float2(sample_brick(bb, q), x);
}

float3 smooth_gradient(int b, float3 p)
{
    float3 g = float3(0.0);
    for (int k = 0; k < 3; k++)
    {
        float3 pa = p;
        float3 pb = p;
        pa[k] = p[k] - 0.5;
        pb[k] = p[k] + 0.5;
        float2 fa = sample_near(b, pa, k);
        float2 fb = sample_near(b, pb, k);
        g[k] = (fb.x - fa.x) / max(fb.y - fa.y, 1.0e-6);
    }
    return g;
}

float cubic(float g0, float g1, float g2, float g3, float s)
{
    float k0 = g0;
    float k1 = -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3;
    float k2 = 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3;
    float k3 = -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3;
    return k0 + s * (k1 + s * (k2 + s * k3));
}

float bisect(float g0, float g1, float g2, float g3, float lo, float hi)
{
    float flo = cubic(g0, g1, g2, g3, lo);
    bool neg = flo < 0.0;
    float a = lo;
    float b = hi;
    for (int i = 0; i < ROOT_STEPS; i++)
    {
        float m = 0.5 * (a + b);
        if ((cubic(g0, g1, g2, g3, m) < 0.0) == neg) a = m;
        else b = m;
    }
    float fa = cubic(g0, g1, g2, g3, a);
    float fb = cubic(g0, g1, g2, g3, b);
    if (fa != fb) return clamp(a - fa * (b - a) / (fb - fa), a, b);
    return 0.5 * (a + b);
}

float first_root(float c000, float c100, float c010, float c110, float c001, float c101, float c011, float c111,
                 float3 pa, float3 pb)
{
    float3 e = pb - pa;
    float g0 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pa);
    float g1 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pa + e * (1.0 / 3.0));
    float g2 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pa + e * (2.0 / 3.0));
    float g3 = tri(c000, c100, c010, c110, c001, c101, c011, c111, pb);
    float k1 = -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3;
    float k2 = 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3;
    float k3 = -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3;
    float r0 = 2.0;
    float r1 = 2.0;
    float qa = 3.0 * k3;
    float qb = 2.0 * k2;
    if (abs(qa) > 1.0e-12 * (abs(qb) + abs(k1)))
    {
        float disc = qb * qb - 4.0 * qa * k1;
        if (disc >= 0.0)
        {
            float sq = sqrt(disc);
            float x0 = (-qb - sq) / (2.0 * qa);
            float x1 = (-qb + sq) / (2.0 * qa);
            r0 = min(x0, x1);
            r1 = max(x0, x1);
        }
    }
    else if (abs(qb) > 0.0)
        r0 = -k1 / qb;
    float lo = 0.0;
    float glo = g0;
    for (int j = 0; j < 3; j++)
    {
        float hi = 1.0;
        if (j == 0) hi = r0;
        else if (j == 1) hi = r1;
        if (j < 2 && (hi <= lo || hi >= 1.0)) continue;
        float ghi = cubic(g0, g1, g2, g3, hi);
        if ((glo < 0.0) != (ghi < 0.0)) return bisect(g0, g1, g2, g3, lo, hi);
        lo = hi;
        glo = ghi;
    }
    return -1.0;
}

struct BrickHit
{
    float t;
    float3 p;
    int cell; // packed x | y << 3 | z << 6
};

BrickHit walk_brick(int b, float3 o, float3 d, float tn, float tf)
{
    BrickHit r;
    r.t = -1.0;
    r.p = float3(0.0);
    r.cell = 0;
    int base = b * APRON3;
    float eps = 1.0e-4 / max(max(abs(d.x), abs(d.y)), max(abs(d.z), 1.0e-20));
    float3 p = o + d * (tn + eps);
    int cx = clamp(int(floor(p.x)), 0, 7);
    int cy = clamp(int(floor(p.y)), 0, 7);
    int cz = clamp(int(floor(p.z)), 0, 7);
    int sx = d.x < 0.0 ? -1 : 1;
    int sy = d.y < 0.0 ? -1 : 1;
    int sz = d.z < 0.0 ? -1 : 1;
    float t = tn;
    for (int steps = 0; steps < 25; steps++)
    {
        float tx = 1.0e30, ty = 1.0e30, tz = 1.0e30;
        if (d.x != 0.0) tx = (float(cx + max(sx, 0)) - o.x) / d.x;
        if (d.y != 0.0) ty = (float(cy + max(sy, 0)) - o.y) / d.y;
        if (d.z != 0.0) tz = (float(cz + max(sz, 0)) - o.z) / d.z;
        float t_exit = min(min(tx, ty), min(tz, tf));
        float c000 = corner(base, cx, cy, cz);
        float c100 = corner(base, cx + 1, cy, cz);
        float c010 = corner(base, cx, cy + 1, cz);
        float c110 = corner(base, cx + 1, cy + 1, cz);
        float c001 = corner(base, cx, cy, cz + 1);
        float c101 = corner(base, cx + 1, cy, cz + 1);
        float c011 = corner(base, cx, cy + 1, cz + 1);
        float c111 = corner(base, cx + 1, cy + 1, cz + 1);
        float mn = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111)));
        float mx = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111)));
        if (mn < 0.0 && mx >= 0.0 && t_exit > t)
        {
            float3 cf = float3(cx, cy, cz);
            float3 pa = o + d * t - cf;
            float3 pb = o + d * t_exit - cf;
            float s = first_root(c000, c100, c010, c110, c001, c101, c011, c111, pa, pb);
            if (s >= 0.0)
            {
                r.t = t + s * (t_exit - t);
                float3 w = o + d * r.t - cf;
                r.p = cf + clamp(w, 0.0, 1.0);
                r.cell = cx | (cy << 3) | (cz << 6);
                return r;
            }
        }
        if (t_exit >= tf) return r;
        if (tx <= ty && tx <= tz) { cx += sx; if (cx < 0 || cx > 7) return r; }
        else if (ty <= tz) { cy += sy; if (cy < 0 || cy > 7) return r; }
        else { cz += sz; if (cz < 0 || cz > 7) return r; }
        t = t_exit;
    }
    return r;
}

// The brick test of one candidate (store s, brick prim of that store) for the object-space ray: the hit t or -1.
BrickHit brick_candidate(int s, uint prim, float3 ol, float3 dl, float tmin, float tmax, out int b)
{
    int4 st = asint(g_store[s]);
    float c = asfloat(st.x);
    b = st.y + int(prim);
    float inv_c = 1.0 / c;
    float3 oc = (ol - g_blo[b].xyz) * inv_c;
    float3 dc = dl * inv_c;
    float tn = tmin;
    float tf = tmax;
    for (int k = 0; k < 3; k++)
    {
        if (dc[k] != 0.0)
        {
            float t0 = (0.0 - oc[k]) / dc[k];
            float t1 = (8.0 - oc[k]) / dc[k];
            tn = max(tn, min(t0, t1));
            tf = min(tf, max(t0, t1));
        }
        else if (oc[k] < 0.0 || oc[k] > 8.0)
            tf = -1.0;
    }
    BrickHit h;
    h.t = -1.0;
    h.p = float3(0.0);
    h.cell = 0;
    if (tn < tf) h = walk_brick(b, oc, dc, tn, tf);
    return h;
}

// Local gradient at a brick hit, with the FR1 smooth/edge blend; world normal via the world->local 3x3.
float3 field_normal(int b, float3 p, int cell, float3x4 w2o, float3 dworld)
{
    int cx = cell & 7, cy = (cell >> 3) & 7, cz = (cell >> 6) & 7;
    float3 g = cell_gradient(b, cx, cy, cz, p - float3(cx, cy, cz));
    if (g_smooth == 1)
    {
        float3 gs = smooth_gradient(b, p);
        float lc = length(g);
        float ls = length(gs);
        if (lc > 0.0 && ls > 0.0)
        {
            float c = dot(g, gs) / (lc * ls);
            float w = clamp((c - EDGE_COS_HI) / (EDGE_COS_LO - EDGE_COS_HI), 0.0, 1.0);
            w = w * w * (3.0 - 2.0 * w);
            g = g / lc * (1.0 - w) + gs / ls * w;
        }
    }
    float3 gw = float3(w2o[0][0] * g.x + w2o[1][0] * g.y + w2o[2][0] * g.z,
                       w2o[0][1] * g.x + w2o[1][1] * g.y + w2o[2][1] * g.z,
                       w2o[0][2] * g.x + w2o[1][2] * g.y + w2o[2][2] * g.z);
    float ln = length(gw);
    return ln > 0.0 ? gw / ln : -normalize(dworld);
}

// --- hair: FR8 round cones (strands.round_cone_hit / round_cone_sdf, PR 406), ray-relative ---------------
float round_cone_sdf(float3 x, float3 pa, float3 pb, float ra, float rb)
{
    float3 ba = pb - pa;
    float l2 = dot(ba, ba);
    float rr = ra - rb;
    float a2 = l2 - rr * rr;
    if (l2 <= 0.0 || a2 <= 0.0) return min(length(x - pa) - ra, length(x - pb) - rb);
    float il2 = 1.0 / l2;
    float3 pa_ = x - pa;
    float y = dot(pa_, ba);
    float z = y - l2;
    float3 xv = pa_ * l2 - ba * y;
    float x2 = dot(xv, xv);
    float y2 = y * y * l2;
    float z2 = z * z * l2;
    float k = sign(rr) * rr * rr * x2;
    if (sign(z) * a2 * z2 > k) return sqrt(x2 + z2) * il2 - rb;
    if (sign(y) * a2 * y2 < k) return sqrt(x2 + y2) * il2 - ra;
    return (sqrt(x2 * a2 * il2) + y * rr) * il2 - ra;
}

float4 round_cone_hit(float3 o, float3 d, float3 pa, float3 pb, float ra, float rb)
{
    float3 mid = 0.5 * (pa + pb);
    float reach = 0.5 * length(pb - pa) + max(ra, rb);
    float3 om = o - mid;
    if (dot(om, om) <= reach * reach)
        if (round_cone_sdf(o, pa, pb, ra, rb) <= 0.0) return float4(-1.0, 0.0, 0.0, 0.0);
    float t0 = dot(mid - o, d);
    float3 oo = o + t0 * d;
    float3 ba = pb - pa;
    float3 oa = oo - pa;
    float3 ob = oo - pb;
    float rr = ra - rb;
    float m0 = dot(ba, ba);
    float m1 = dot(ba, oa);
    float m2 = dot(ba, d);
    float m3 = dot(d, oa);
    float m5 = dot(oa, oa);
    float m6 = dot(ob, d);
    float m7 = dot(ob, ob);
    float d2 = m0 - rr * rr;
    float3 nrm = float3(0.0);
    if (d2 > 1.0e-12 * m0 && m0 > 0.0)
    {
        float k2 = d2 - m2 * m2;
        float k1 = d2 * m3 - m1 * m2 + m2 * rr * ra;
        float k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra;
        if (abs(k2) > 1.0e-12 * d2)
        {
            float h = k1 * k1 - k0 * k2;
            if (h < 0.0) return float4(-1.0, 0.0, 0.0, 0.0);
            float t = (-sqrt(h) - k1) / k2;
            float y = m1 - ra * rr + t * m2;
            if (y > 0.0 && y < d2)
            {
                float3 n = d2 * (oa + t * d) - ba * y;
                float ln = length(n);
                nrm = ln > 0.0 ? n / ln : -d;
                if (t + t0 > 0.0) return float4(t + t0, nrm);
                return float4(-1.0, 0.0, 0.0, 0.0);
            }
        }
    }
    float h1 = m3 * m3 - m5 + ra * ra;
    float h2 = m6 * m6 - m7 + rb * rb;
    float tb = 1.0e30;
    if (h1 > 0.0)
    {
        float t = -m3 - sqrt(h1);
        if (t + t0 > 0.0) { tb = t; nrm = (oa + t * d) / ra; }
    }
    if (h2 > 0.0)
    {
        float t = -m6 - sqrt(h2);
        if (t + t0 > 0.0 && t < tb) { tb = t; nrm = (ob + t * d) / rb; }
    }
    if (tb < 1.0e29) return float4(tb + t0, nrm);
    return float4(-1.0, 0.0, 0.0, 0.0);
}

// --- RT pipeline entry points ------------------------------------------------------------------------------
uint ray_index()
{
    uint2 ix = DispatchRaysIndex().xy;
    return ix.y * g_width + ix.x;
}

[shader("raygeneration")]
void rg_main()
{
    uint i = ray_index();
    if (i >= g_n) return;
    float4 o = g_org[i];
    float4 d = g_dir[i];
    RayDesc ray;
    ray.Origin = o.xyz;
    ray.Direction = d.xyz;
    ray.TMin = o.w;
    ray.TMax = d.w;
    Payload pl;
    pl.tn = float4(-1.0, 0.0, 0.0, 0.0);
    pl.id = -1;
    TraceRay(g_tlas, RAY_FLAG_NONE, 0xff, 0, 0, 0, ray, pl);
    g_out[i] = pl.tn;
    g_hit[i] = pl.id;
}

[shader("miss")]
void ms_main(inout Payload pl)
{
    pl.tn = float4(-1.0, 0.0, 0.0, 0.0);
    pl.id = -1;
}

[shader("intersection")]
void is_field()
{
    int b;
    BrickHit h = brick_candidate(int(InstanceID()), PrimitiveIndex(), ObjectRayOrigin(), ObjectRayDirection(),
                                 RayTMin(), RayTCurrent(), b);
    if (h.t >= 0.0)
    {
        BrickAttr a;
        a.p = h.p;
        a.b = b;
        a.cell = h.cell;
        ReportHit(h.t, 0, a);
    }
}

[shader("closesthit")]
void ch_field(inout Payload pl, BrickAttr a)
{
    float3 n = field_normal(a.b, a.p, a.cell, WorldToObject3x4(), WorldRayDirection());
    pl.tn = float4(RayTCurrent(), n);
    pl.id = int(InstanceIndex());
}

[shader("intersection")]
void is_capsule()
{
    uint k = PrimitiveIndex();
    float4 c0 = g_cap0[k];
    float4 c1 = g_cap1[k];
    float4 r = round_cone_hit(ObjectRayOrigin(), ObjectRayDirection(), c0.xyz, c1.xyz, c0.w, c1.w);
    if (r.x > RayTMin() && r.x < RayTCurrent())
    {
        CapAttr a;
        a.n = r.yzw;
        ReportHit(r.x, 0, a);
    }
}

[shader("closesthit")]
void ch_capsule(inout Payload pl, CapAttr a)
{
    pl.tn = float4(RayTCurrent(), a.n);
    pl.id = int(PrimitiveIndex());
}

[shader("closesthit")]
void ch_tri(inout Payload pl, BuiltInTriangleIntersectionAttributes a)
{
    uint k = PrimitiveIndex();
    float3 v0 = g_vtx[g_idx[3 * k]].xyz;
    float3 v1 = g_vtx[g_idx[3 * k + 1]].xyz;
    float3 v2 = g_vtx[g_idx[3 * k + 2]].xyz;
    pl.tn = float4(RayTCurrent(), normalize(cross(v1 - v0, v2 - v0)));
    pl.id = int(k);
}

// --- inline ray queries (compute), the other way to reach the RT cores ------------------------------------
[shader("compute")]
[numthreads(64, 1, 1)]
void rq_field(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.y * g_width + tid.x;
    if (i >= g_n) return;
    float4 o = g_org[i];
    float4 d = g_dir[i];
    RayDesc ray;
    ray.Origin = o.xyz;
    ray.Direction = d.xyz;
    ray.TMin = o.w;
    ray.TMax = d.w;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xff, ray);
    int best_b = -1;
    float3 best_p = float3(0.0);
    int best_cell = 0;
    int best_inst = -1;
    float3x4 best_w2o;
    float best_t = d.w;
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            int b;
            BrickHit h = brick_candidate(int(q.CandidateInstanceID()), q.CandidatePrimitiveIndex(),
                                         q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), o.w, best_t, b);
            if (h.t >= 0.0 && h.t < best_t)
            {
                best_t = h.t;
                best_b = b;
                best_p = h.p;
                best_cell = h.cell;
                best_inst = int(q.CandidateInstanceIndex());
                best_w2o = q.CandidateWorldToObject3x4();
                q.CommitProceduralPrimitiveHit(h.t);
            }
        }
    }
    if (best_b >= 0)
    {
        g_out[i] = float4(best_t, field_normal(best_b, best_p, best_cell, best_w2o, d.xyz));
        g_hit[i] = best_inst;
    }
    else
    {
        g_out[i] = float4(-1.0, 0.0, 0.0, 0.0);
        g_hit[i] = -1;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rq_capsule(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.y * g_width + tid.x;
    if (i >= g_n) return;
    float4 o = g_org[i];
    float4 d = g_dir[i];
    RayDesc ray;
    ray.Origin = o.xyz;
    ray.Direction = d.xyz;
    ray.TMin = o.w;
    ray.TMax = d.w;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xff, ray);
    float best_t = d.w;
    int best_k = -1;
    float3 best_n = float3(0.0);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint k = q.CandidatePrimitiveIndex();
            float4 c0 = g_cap0[k];
            float4 c1 = g_cap1[k];
            float4 r = round_cone_hit(o.xyz, d.xyz, c0.xyz, c1.xyz, c0.w, c1.w);
            if (r.x > o.w && r.x < best_t)
            {
                best_t = r.x;
                best_k = int(k);
                best_n = r.yzw;
                q.CommitProceduralPrimitiveHit(r.x);
            }
        }
    }
    if (best_k >= 0)
    {
        g_out[i] = float4(best_t, best_n);
        g_hit[i] = best_k;
    }
    else
    {
        g_out[i] = float4(-1.0, 0.0, 0.0, 0.0);
        g_hit[i] = -1;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rq_tri(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.y * g_width + tid.x;
    if (i >= g_n) return;
    float4 o = g_org[i];
    float4 d = g_dir[i];
    RayDesc ray;
    ray.Origin = o.xyz;
    ray.Direction = d.xyz;
    ray.TMin = o.w;
    ray.TMax = d.w;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        uint k = q.CommittedPrimitiveIndex();
        float3 v0 = g_vtx[g_idx[3 * k]].xyz;
        float3 v1 = g_vtx[g_idx[3 * k + 1]].xyz;
        float3 v2 = g_vtx[g_idx[3 * k + 2]].xyz;
        g_out[i] = float4(q.CommittedRayT(), normalize(cross(v1 - v0, v2 - v0)));
        g_hit[i] = int(k);
    }
    else
    {
        g_out[i] = float4(-1.0, 0.0, 0.0, 0.0);
        g_hit[i] = -1;
    }
}

// --- call overhead probe and a shade pass for the Qt test ------------------------------------------------
[shader("compute")]
[numthreads(64, 1, 1)]
void noop(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x == 0) g_hit[0] = g_hit[0] + 1;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shade(uint3 tid: SV_DispatchThreadID, StructuredBuffer<float4> res, RWTexture2D<float4> img, uniform uint w,
           uniform uint h)
{
    if (tid.x >= w || tid.y >= h) return;
    float4 r = res[tid.y * w + tid.x];
    float3 L = normalize(float3(0.5, -0.4, 0.75));
    float c = r.x > 0.0 ? 0.15 + 0.85 * max(dot(r.yzw, L), 0.0) : 0.05;
    img[tid.xy] = float4(c, c, c, 1.0);
}
