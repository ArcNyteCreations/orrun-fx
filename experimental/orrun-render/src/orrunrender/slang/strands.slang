// SPDX-License-Identifier: GPL-3.0-or-later
// FR8 strands in Slang: hair as round-cone pieces the tracer hits directly (orrunrender.strands, PR 406). The
// pieces are procedural AABBs in their own BLAS under their own TLAS (R.g_hair_tlas, one identity instance);
// rays use inline ray query with our ray-relative round-cone intersector: the 4090's Vulkan driver has no
// linear-swept-sphere curves, and the 2026-12-15 measurement found ray query 25-29x Warp on 2M-piece hair,
// faster than the RT pipeline.
//
// Semantics follow strands.py exactly: only entering hits count; a ray that leaves a fibre (skip >= 0) ignores
// hits inside the piece it left; shadow rays treat fibres as opaque (their transmission is the BSDF's TT lobe).

import res;


// a piece's ends where they are at the path's moment (motion blur: g_st_ta w = the piece's keys' row + 1 in g_st_mo,
// KEYS x (a, b) rows a piece; the radius stays)
float4 st_end(int i, int e)
{
    float4 v = e == 0 ? R.g_st_a[i] : R.g_st_b[i];
    float m = R.g_st_ta[i].w;
    if (m > 0.0)
    {
        int row = (int(m) - 1) * 2 * MO_KEYS;
        float x = clamp(g_time, 0.0, 1.0) * float(MO_KEYS - 1);
        int k = min(int(x), MO_KEYS - 2);
        v.xyz = lerp(R.g_st_mo[row + 2 * k + e].xyz, R.g_st_mo[row + 2 * (k + 1) + e].xyz, x - float(k));
    }
    return v;
}
float4 st_a(int i) { return st_end(i, 0); }
float4 st_b(int i) { return st_end(i, 1); }

static const float INSIDE_SLACK = 1.0e-3;

float wsign(float x) { return x < 0.0 ? -1.0 : 1.0; }  // Warp's sign: 1 at 0 (Slang's sign gives 0)

// Signed distance to the round cone (Quilez's exact form).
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
    float k = wsign(rr) * rr * rr * x2;
    if (wsign(z) * a2 * z2 > k) return sqrt(x2 + z2) * il2 - rb;
    if (wsign(y) * a2 * y2 < k) return sqrt(x2 + y2) * il2 - ra;
    return (sqrt(x2 * a2 * il2) + y * rr) * il2 - ra;
}

// Entering hit of a unit-direction ray with the round cone: (t, outward normal); t < 0 for a miss or when the
// ray starts inside. The ray is first moved next to the piece's middle (float32 precision for thin fibres).
float4 round_cone_hit(float3 o, float3 d, float3 pa, float3 pb, float ra, float rb)
{
    float3 mid = 0.5 * (pa + pb);
    float reach = 0.5 * length(pb - pa) + max(ra, rb);
    float3 om = o - mid;
    if (dot(om, om) <= reach * reach)
    {
        if (round_cone_sdf(o, pa, pb, ra, rb) <= 0.0) return float4(-1.0, 0.0, 0.0, 0.0);
    }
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
                return float4(-1.0, 0.0, 0.0, 0.0);  // entered behind the origin: starts inside (convex)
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

float4 piece_hit(int i, float3 o, float3 d)
{
    float4 a = st_a(i);
    float4 b = st_b(i);
    return round_cone_hit(o, d, a.xyz, b.xyz, a.w, b.w);
}

// Is x inside (or on) piece seg? Rays that leave a strand skip hits there.
bool piece_inside(int seg, float3 x)
{
    float4 a = st_a(seg);
    float4 b = st_b(seg);
    return round_cone_sdf(x, a.xyz, b.xyz, a.w, b.w) < INSIDE_SLACK * max(a.w, b.w);
}

struct StrandHit
{
    float t;
    int seg;          // piece, -1 = none
    float3 normal;    // outward surface normal
    float3 tangent;   // the curve's tangent (root to tip), interpolated across the piece
    float radius;     // the fibre's radius at the hit
};

// Nearest entering strand hit before tmax; skip_seg = the piece the ray leaves (-1: none).
StrandHit strand_trace(float3 o, float3 d, float tmax, int skip_seg)
{
    StrandHit sh;
    sh.t = tmax;
    sh.seg = -1;
    sh.normal = float3(0.0, 0.0, 1.0);
    sh.tangent = float3(0.0, 0.0, 1.0);
    sh.radius = 0.0;
    if (R.g_n_pieces == 0) return sh;
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_hair_tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            int i = int(q.CandidatePrimitiveIndex());
            float4 r = piece_hit(i, o, d);
            // ties go to the lower piece index, as the Warp BVH walk
            if (r.x > 0.0 && (r.x < sh.t || (r.x == sh.t && i < sh.seg)))
            {
                if (skip_seg >= 0 && piece_inside(skip_seg, o + r.x * d)) continue;
                sh.t = r.x;
                sh.seg = i;
                sh.normal = r.yzw;
                q.CommitProceduralPrimitiveHit(r.x);
            }
        }
    }
    if (sh.seg >= 0)
    {
        float4 a = st_a(sh.seg);
        float4 b = st_b(sh.seg);
        float3 ba = b.xyz - a.xyz;
        float s = clamp(dot(o + sh.t * d - a.xyz, ba) / max(dot(ba, ba), 1.0e-30), 0.0, 1.0);
        float3 t = (1.0 - s) * R.g_st_ta[sh.seg].xyz + s * R.g_st_tb[sh.seg].xyz;
        if (dot(t, t) < 1.0e-20) t = ba;
        sh.tangent = normalize(t);
        sh.radius = (1.0 - s) * a.w + s * b.w;
    }
    return sh;
}

// Any strand hit before dist (shadow rays).
bool strand_blocks(float3 o, float3 d, float dist, int skip_seg)
{
    if (R.g_n_pieces == 0) return false;
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = dist;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_hair_tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            int i = int(q.CandidatePrimitiveIndex());
            float4 r = piece_hit(i, o, d);
            if (r.x > 0.0 && r.x < dist)
            {
                if (skip_seg >= 0 && piece_inside(skip_seg, o + r.x * d)) continue;
                return true;
            }
        }
    }
    return false;
}
