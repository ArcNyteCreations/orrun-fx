// Rays against recipe cells. In a cell only the few parts kept there are worked out, and the surface is found exactly from them.
#include "tape.slang"
#ifndef COUNT
#define COUNT 0
#endif
struct P { uint nrays; uint shadow; uint width; uint pad; };
ConstantBuffer<P> par;
RaytracingAccelerationStructure tlas;
StructuredBuffer<float4> ro, rd;
RWStructuredBuffer<float4> hit;      // normal, t
StructuredBuffer<uint> cell0;        // per instance: its shape's first cell
StructuredBuffer<float> boxes;
StructuredBuffer<uint2> head;
ByteAddressBuffer tape;
static uint evals;
float4 eval(uint o, uint end, float3 p)
{
    evals++;
    float4 st[8]; int n = 0;
    while (o < end)
    {
        uint w = tape.Load(4 * o), t = w >> 28, d = w & 0xFFFFFFF; o++;
        if (t == PSET)
        {
            float4 best = float4(0, 0, 0, -1.0e9);
            for (uint k = 0; k < (w & 255); k++, o += 4) { float4 q = asfloat(tape.Load4(4 * o)); q.w += dot(q.xyz, p); if (q.w > best.w) best = q; }
            st[n++] = best;
        }
        else if (t == POLY)
        {
            float4 x = pf4(d), y = pf4(d + 4); uint e0 = par_.Load(4 * (d + 8)), k = tape.Load(4 * o); o++; float2 q = float2(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w), to, bt = 0; float b = 1.0e18, s = 0, cr; float4 be = 0; bool mid = false;
            for (uint j = 0; j < k; j++, o++) { float4 e = edges[e0 + tape.Load(4 * o)]; float2 r = side(q, e, cr, to); float tie = 3.0e-6 * sqrt(min(b, 1.0)) + 1.0e-11; if (r.x < b - tie || (r.x < b + tie && abs(cr) > abs(s))) { b = r.x; s = cr; bt = to; be = e; mid = r.y > 0.0 && r.y < 1.0; } }
            float v = sqrt(b); float2 g;
            if (mid || v < 1.0e-6) { float2 u = normalize(be.zw - be.xy); g = float2(u.y, -u.x); } else g = bt / (s < 0.0 ? -v : v);
            st[n++] = float4(g.x * x.xyz + g.y * y.xyz, s < 0.0 ? -v : v);
        }
        else if (t == BOX) st[n++] = box_at(d, p);
        else if (t == CYL) st[n++] = cyl_at(d, p);
        else if (t == SEGS)
        {
            uint e0 = par_.Load(4 * d), k = tape.Load(4 * o); o++; float4 best = float4(0, 0, 0, 1.0e9);
            for (uint j = 0; j < k; j++, o++) { float4 q = pipe_at(2 * (e0 + tape.Load(4 * o)), pf(d + 2), p); if (q.w < best.w) best = q; }
            st[n++] = best;
        }
        else if (t == NEG) st[n - 1] = -st[n - 1];
        else { float r = asfloat(tape.Load(4 * o)); o++; st[n - 2] = join(st[n - 2], st[n - 1], w, r); n--; }
    }
    return st[0];
}
static const float NEAR = 4.0e-6;
bool test(uint c, float3 o, float3 d, float tmin, float tmax, out float t, out float3 nrm)
{
    float3 lo = float3(boxes[6 * c], boxes[6 * c + 1], boxes[6 * c + 2]), hi = float3(boxes[6 * c + 3], boxes[6 * c + 4], boxes[6 * c + 5]);
    float3 id = 1.0 / select(abs(d) < 1.0e-12, float3(1.0e-12), d), a = (lo - o) * id, b = (hi - o) * id;
    float tn = max(tmin, max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z))), tf = min(tmax, min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)));
    t = tn; nrm = 0;
    if (tn >= tf) return false;
    uint2 h = head[c]; uint k = h.x, e = h.x + (h.y & 0xFFFFFFF), cls = h.y >> 28;
    if (cls == 0)            // one flat side: straight to it
    {
        float4 q = asfloat(tape.Load4(4 * (k + 1))); evals++;
        if ((tape.Load(4 * k) >> 28) == PSET && k + 5 == e)
        {
            float s = dot(q.xyz, d), f = dot(q.xyz, o) + q.w;
            if (s >= 0.0) return false;
            t = -f / s; nrm = q.xyz;
            if (t < tn) { if (tn <= tmin) return false; t = tn; }   // came in behind it: it crossed at the border
            return t <= tf;
        }
    }
    float4 v = eval(k, e, o + d * t);
    if (v.w < NEAR) { if (tn <= tmin && v.w < 0.0) return false; nrm = v.xyz; return dot(v.xyz, d) < 0.0 || v.w < 0.0; }
    if (cls <= 1)            // bulging or flat: Newton's steps from outside never pass the surface
    {
        for (int i = 0; i < 24; i++)
        {
            float s = dot(v.xyz, d);
            if (s >= 0.0) return false;
            t -= v.w / s;
            if (t > tf) return false;
            v = eval(k, e, o + d * t);
            if (v.w < NEAR) { nrm = v.xyz; return true; }
        }
        return false;
    }
    if (cls == 2)            // hollow: outside at both ends means outside all the way; else Newton's steps back from inside
    {
        float4 v2 = eval(k, e, o + d * tf); float t2 = tf;
        if (v2.w >= 0.0) return false;
        for (int i = 0; i < 24; i++)
        {
            float s = dot(v2.xyz, d);
            if (s >= 0.0) break;
            t2 -= v2.w / s;
            v2 = eval(k, e, o + d * t2);
            if (abs(v2.w) < NEAR) { t = t2; nrm = v2.xyz; return true; }
        }
    }
    float slow = cls == 4 ? 0.7071 : cls == 5 ? 0.5 : 1.0;
    for (int i = 0; i < 96; i++)   // both: careful steps, each as long as the distance allows
    {
        float s = dot(v.xyz, d), step = v.w * slow;
        if (s < -0.02 && v.w < 0.002)
        {
            float t2 = t - v.w / s;
            if (t2 - t < 0.004) { float4 v2 = eval(k, e, o + d * t2); if (abs(v2.w) < NEAR) { if (t2 > tf) return false; t = t2; nrm = v2.xyz; return true; } }
        }
        t += step;
        if (t > tf) return false;
        v = eval(k, e, o + d * t);
        if (v.w < NEAR) { nrm = v.xyz; return true; }
    }
    return false;
}
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.y * 1024 + id.x;
    if (i >= par.nrays) return;
    evals = 0;
    RayDesc ray; ray.Origin = ro[i].xyz; ray.Direction = rd[i].xyz; ray.TMin = 0.0; ray.TMax = 1.0e6;
    RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, ray);
    float best = -1.0, tests = 0; float3 nn = 0; float3x4 bw = {};
    while (q.Proceed())
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            float t; float3 n; tests += 1.0;
            if (test(cell0[q.CandidateInstanceID()] + q.CandidatePrimitiveIndex(), q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), ray.TMin, q.CommittedRayT(), t, n))
            {
                q.CommitProceduralPrimitiveHit(t); best = t; nn = n; bw = q.CandidateObjectToWorld3x4();
                if (par.shadow != 0) q.Abort();
            }
        }
    float3 n = best >= 0.0 && par.shadow == 0 ? normalize(mul((float3x3)bw, nn)) : float3(0);
#if COUNT
    n = float3(tests, evals, 0);
#endif
    hit[i] = float4(n, best);
}
