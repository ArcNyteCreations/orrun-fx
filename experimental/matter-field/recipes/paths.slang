// Light paths through the corner: worn metals, clear glass, soft lamps and glowing strips. WHO 0: recipes, 1: bricks with race.slang's
// walk, 2: bricks with the film renderer's own ray query. Everything but the way a ray finds the surface is the same for all.
import texlib;
struct Met { float t; float3 n; int inst; };
uint next(inout uint s) { s = s * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd(inout uint s) { return float(next(s) >> 8) / 16777216.0; }
float3 tangent(float3 n) { float s = n.z >= 0.0 ? 1.0 : -1.0, a = -1.0 / (s + n.z); return float3(1.0 + s * n.x * n.x * a, s * n.x * n.y * a, -s * n.x); }
StructuredBuffer<uint> look_of;      // per instance
#if WHO == 0
#include "trace.slang"
#elif WHO == 1
#include "../race.slang"
#else
import res;
import scene;
#endif
#include "metal_types.slang"
bool is_glass(uint i) { return looks[look_of[i]].d.w > 0.5; }
#if WHO == 0
// from within the glass to its far side
bool out_of(uint c, float3 o, float3 d, float tmin, float tmax, out float t, out float3 nrm)
{
    float3 lo = float3(boxes[6 * c], boxes[6 * c + 1], boxes[6 * c + 2]), hi = float3(boxes[6 * c + 3], boxes[6 * c + 4], boxes[6 * c + 5]), id = 1.0 / select(abs(d) < 1.0e-12, float3(1.0e-12), d), a = (lo - o) * id, b = (hi - o) * id;
    float tn = max(tmin, max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z))), tf = min(tmax, min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z))); t = tn; nrm = 0;
    if (tn >= tf) return false;
    uint2 h = head[c]; uint k = h.x, e = h.x + (h.y & 0xFFFFFFF), cls = h.y >> 28; float slow = cls == 4 ? 0.7071 : cls == 5 ? 0.5 : 1.0; float4 v = eval(k, e, o + d * t);
    if (v.w > 0.0) { nrm = v.xyz; return tn > tmin || dot(v.xyz, d) > 0.0; }
    for (int i = 0; i < 64; i++)
    {
        float s = dot(v.xyz, d), step = max(-v.w * slow, 1.0e-6);
        if (s > 0.02 && -v.w < 0.002) { float t2 = t - v.w / s; if (t2 - t < 0.004) { float4 v2 = eval(k, e, o + d * t2); if (abs(v2.w) < NEAR) { if (t2 > tf) return false; t = t2; nrm = v2.xyz; return true; } } }
        t += step; if (t > tf) return false;
        v = eval(k, e, o + d * t); if (v.w > -NEAR) { nrm = v.xyz; return true; }
    }
    float x = tf; float4 z = eval(k, e, o + d * x); if (z.w <= 0.0) return false;
    for (int i = 0; i < 24; i++) { float m = 0.5 * (t + x); z = eval(k, e, o + d * m); if (z.w < 0.0) t = m; else x = m; }
    t = x; nrm = eval(k, e, o + d * t).xyz; return true;
}
#endif
#if WHO == 2
bool find(float3 o, float3 d, float tmin, float tmax, bool within, bool any, out Met h) { let q = scene_query(o, d, tmin, tmax, any ? 1 : 0); h.t = q.t; h.n = q.normal; h.inst = q.prim; return q.kind != 0; }
#else
bool find(float3 o, float3 d, float tmin, float tmax, bool within, bool any, out Met h)
{
    RayDesc ray; ray.Origin = o; ray.Direction = d; ray.TMin = tmin; ray.TMax = tmax; h.t = -1.0; h.n = 0; h.inst = -1; float3x4 bw = {}; float3 nn = 0;
    RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, ray);
#if WHO == 1
    Cand best; best.t = -1.0; best.aux = 0; best.cell = 0; uint bs = 0, bp = 0;
#endif
    while (q.Proceed())
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            uint I = q.CandidateInstanceID(), pr = q.CandidatePrimitiveIndex(); float3 a = q.CandidateObjectRayOrigin(), b = q.CandidateObjectRayDirection();
#if WHO == 0
            float t; float3 n; bool ok;
            if (within) ok = is_glass(I) && out_of(cell0[I] + pr, a, b, tmin, q.CommittedRayT(), t, n); else ok = test(cell0[I] + pr, a, b, tmin, q.CommittedRayT(), t, n);
            if (ok) { q.CommitProceduralPrimitiveHit(t); h.t = t; nn = n; bw = q.CandidateObjectToWorld3x4(); h.inst = int(I); if (any) q.Abort(); }
#else
            if (within && !is_glass(I)) continue;
            uint sh = inst_shape[I]; Cand c;
            if (test(shapes[sh], pr, a, b, tmin, q.CommittedRayT(), c)) { q.CommitProceduralPrimitiveHit(c.t); best = c; bs = sh; bp = pr; bw = q.CandidateObjectToWorld3x4(); h.t = c.t; h.inst = int(I); if (any) q.Abort(); }
#endif
        }
    if (h.inst < 0) return false;
#if WHO == 1
    if (!any) nn = normal_of(shapes[bs], bp, best);
#endif
    if (!any) h.n = normalize(mul((float3x3)bw, nn));
    return true;
}
#endif
bool closest(float3 o, float3 d, float tmin, float tmax, bool within, out Met h) { return find(o, d, tmin, tmax, within, false, h); }
#define EDGE(a, b) (4.0 * saturate(1.0 - dot(a, b)))
#include "metal.slang"
#if LOOK == 2
#include "cards.slang"
#endif
struct Lamp { float4 a, b, e; };     // a: middle and size, b: the way it faces (w 1: a ball), e: its light
struct Strip { float4 a, b, e; };    // a glowing rod from a to b, a.w thick
struct V { float4 eye, fwd, right, up, sky; uint w, h, frame, bounces; uint nlamp, nstrip, npane, mode; };
ConstantBuffer<V> view;
StructuredBuffer<Lamp> lamps; StructuredBuffer<Strip> strips; StructuredBuffer<float4> panes;
RWStructuredBuffer<float4> film;
static const float EPS = 1.0e-4;
float ggx(float a2, float c) { float x = c * c * (a2 - 1.0) + 1.0; return a2 / (3.14159265 * x * x); }
float lam(float a2, float c) { return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c)); }
float3 fres(float3 f, float c) { float x = saturate(1.0 - c); return f + (1.0 - f) * (x * x * x * x * x); }
struct Bsdf { float3 f0, dif; float a2, c2, coat, pc, ps; float3 n; };
Bsdf make(Surf s, float3 v)
{
    Bsdf b; b.n = s.n; float a = s.rough * s.rough, c = s.crough * s.crough; b.a2 = a * a; b.c2 = c * c; b.coat = s.coat; b.f0 = lerp(float3(0.04), s.col, s.metal); b.dif = s.col * (1.0 - s.metal);
    float nv = max(dot(b.n, v), 0.02), fc = b.coat * fres(float3(0.0533), nv).x, sp = dot(fres(b.f0, nv), float3(0.333)) * (1.0 - fc), di = dot(b.dif, float3(0.333)) * (1.0 - fc), w = fc + sp + di; b.pc = fc / w; b.ps = sp / w; return b;
}
float3 bsdf(Bsdf b, float3 v, float3 l, out float pdf)       // times the cosine
{
    float nl = dot(b.n, l), nv = max(dot(b.n, v), 0.02); pdf = 0.0; if (nl <= 0.0) return float3(0.0);
    float3 h = normalize(v + l); float nh = saturate(dot(b.n, h)), vh = saturate(dot(v, h)); float ds = ggx(b.a2, nh), dc = ggx(b.c2, nh), gs = lam(b.a2, nv), gc = lam(b.c2, nv), fc = b.coat * fres(float3(0.0533), vh).x;
    pdf = b.ps * ds * gs / (4.0 * nv) + b.pc * dc * gc / (4.0 * nv) + (1.0 - b.ps - b.pc) * nl / 3.14159265;
    return (1.0 - fc) * (fres(b.f0, vh) * (ds * gs * lam(b.a2, nl) / (4.0 * nv)) + b.dif * (nl / 3.14159265)) + fc * (dc * gc * lam(b.c2, nl) / (4.0 * nv));
}
float3 pick(Bsdf b, float3 v, inout uint r)
{
    float u = rnd(r), x = rnd(r), y = rnd(r) * 6.2831853; float3 t = tangent(b.n), s = cross(b.n, t);
    if (u >= b.pc + b.ps) return normalize(t * (sqrt(x) * cos(y)) + s * (sqrt(x) * sin(y)) + b.n * sqrt(1.0 - x));
    float a = sqrt(u < b.pc ? b.c2 : b.a2); float3 w = float3(dot(v, t), dot(v, s), max(dot(v, b.n), 0.02)), k = normalize(float3(a * w.xy, w.z));   // the normals this way can see
    float z = (1.0 - x) * (1.0 + k.z) - k.z, q = sqrt(saturate(1.0 - z * z)); float3 m = float3(q * cos(y), q * sin(y), z) + k; m = normalize(float3(a * m.xy, m.z)); m = t * m.x + s * m.y + b.n * m.z;
    return reflect(-v, m);
}
bool near_pane(float3 o, float3 d, float tmax)
{
    float3 i = 1.0 / select(abs(d) < 1.0e-9, float3(1.0e-9), d);
    for (uint k = 0; k < view.npane; k++) { float3 a = (panes[2 * k].xyz - o) * i, b = (panes[2 * k + 1].xyz - o) * i; float n = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0)), f = min(min(max(a.x, b.x), max(a.y, b.y)), min(max(a.z, b.z), tmax)); if (n < f) return true; }
    return false;
}
float seen(float3 o, float3 d, float far)        // how much light comes through; glass lets it pass
{
    float at = 0.0, w = 1.0; int mode = 0;       // 0: is anything there, 1: what is first, 2: the glass's far side
    for (int k = 0; k < 10; k++)
    {
        Met h; bool got = find(o, d, at, far, mode == 2, mode == 0, h);
        if (mode == 0) { if (!got) return 1.0; if (!near_pane(o, d, far)) return 0.0; mode = 1; }
        else if (mode == 1) { if (!got) return w; if (!is_glass(h.inst)) return 0.0; w *= 0.91; at = h.t + 2.0 * EPS; mode = 2; }
        else { if (got && is_glass(h.inst)) at = h.t + 2.0 * EPS; mode = 1; }
    }
    return 0.0;
}
float3 strip_light(float3 o, float3 d, inout float t)         // a glowing rod in front of what the ray met
{
    float3 e = 0;
    for (uint k = 0; k < view.nstrip; k++)
    {
        Strip s = strips[k]; float3 ba = s.b.xyz - s.a.xyz, oa = o - s.a.xyz; float bb = dot(ba, ba), bd = dot(ba, d), bo = dot(ba, oa), rd_ = dot(d, oa), oo = dot(oa, oa), r2 = s.a.w * s.a.w, a = bb - bd * bd, b = bb * rd_ - bo * bd, c = bb * oo - bo * bo - r2 * bb, h = b * b - a * c;
        if (h < 0.0 || a <= 0.0) continue;
        float x = (-b - sqrt(h)) / a, y = bo + x * bd; if (y > 0.0 && y < bb && x > 0.0 && x < t) { t = x; e = s.e.xyz; }
    }
    return e;
}
float3 lit(float3 p, float3 g, Bsdf b, float3 v, inout uint r)
{
    uint n = view.nlamp + view.nstrip, k = 0; float sumw = 0.0, mine = 0.0, x = rnd(r);          // one lamp, picked by how much it could give here
    for (uint j = 0; j < n; j++)
    {
        float y; if (j < view.nlamp) { Lamp L = lamps[j]; float3 m = L.a.xyz - p; float d2 = dot(m, m); y = L.e.x * L.a.w * L.a.w * (L.b.w > 0.5 ? 3.0 : max(dot(L.b.xyz, -m) / sqrt(d2), 0.0) + 0.05) / max(d2, 0.02); }
        else { Strip S = strips[j - view.nlamp]; float3 c = S.b.xyz - S.a.xyz, m = lerp(S.a.xyz, S.b.xyz, saturate(dot(p - S.a.xyz, c) / dot(c, c))) - p; float l2 = dot(c, c); y = S.e.x * 2.0 * S.a.w * sqrt(l2) / max(dot(m, m) + 0.1 * l2, 0.01); }
        sumw += y; float t = y / sumw; if (x < t) { k = j; mine = y; x /= t; } else x = (x - t) / (1.0 - t);
    }
    if (mine <= 0.0) return float3(0.0);
    float3 q, e; float pdf, u = rnd(r), w = rnd(r); float3 l; float f;
    if (k < view.nlamp)
    {
        Lamp L = lamps[k]; float3 z = L.b.xyz; if (L.b.w > 0.5) z = normalize(p - L.a.xyz);
        float3 t = tangent(z), s = cross(z, t); if (L.b.w > 0.5) { float m = L.a.w * sqrt(u); q = L.a.xyz + t * (m * cos(6.2831853 * w)) + s * (m * sin(6.2831853 * w)); f = 3.14159265 * L.a.w * L.a.w; } else { q = L.a.xyz + t * ((u - 0.5) * L.a.w) + s * ((w - 0.5) * L.a.w); f = L.a.w * L.a.w; }
        l = q - p; float d2 = dot(l, l); l /= sqrt(d2); float c = dot(-l, z); if (c <= 0.0) return float3(0.0); e = L.e.xyz * (c * f / d2);
    }
    else
    {
        Strip S = strips[k - view.nlamp]; q = lerp(S.a.xyz, S.b.xyz, u); float3 ax = normalize(S.b.xyz - S.a.xyz); l = q - p; float d2 = dot(l, l); l /= sqrt(d2); float3 side_ = normalize(cross(ax, l)); q += side_ * ((2.0 * w - 1.0) * S.a.w); l = normalize(q - p);
        float sn = length(cross(ax, l)); e = S.e.xyz * (2.0 * S.a.w * length(S.b.xyz - S.a.xyz) * sn / d2);
    }
    if (dot(g, l) <= 0.0) return float3(0.0);
    float3 c = bsdf(b, v, l, pdf); if (max(c.x, max(c.y, c.z)) <= 0.0) return float3(0.0);
    return c * e * (sumw / mine * seen(p + g * EPS, l, length(q - p) - EPS));
}
float3 path(float3 o, float3 d, inout uint r, out float rays)
{
    float3 w = 1.0, sum = 0; bool sharp = true, within = false; rays = 0; float wide = 0.0, spread = view.up.w;    // how wide the ray has grown
    for (uint k = 0; k < view.bounces + 6; k++)
    {
        Met h; float t = 1.0e6; bool got = closest(o, d, 0.0, 1.0e6, within, h); rays += 1.0; if (got) t = h.t;
        float3 e = strip_light(o, d, t); if (any(e > 0.0)) { if (sharp) sum += w * e; break; }
        if (!got) { sum += w * view.sky.xyz; break; }
        wide += h.t * spread; float3 p = o + d * h.t, g = h.n; Finish f = looks[look_of[h.inst]];
        if (f.d.w > 0.5)         // clear glass: bend or bounce
        {
            float eta = within ? 1.5 : 1.0 / 1.5; float3 n = dot(g, d) < 0.0 ? g : -g; float c = saturate(-dot(n, d)), s2 = eta * eta * (1.0 - c * c), F = 1.0;
            if (s2 < 1.0) { float ct = sqrt(1.0 - s2), a = (eta * c - ct) / (eta * c + ct), b = (c - eta * ct) / (c + eta * ct); F = 0.5 * (a * a + b * b); }
            if (rnd(r) < F) { d = reflect(d, n); o = p + n * EPS; } else { d = normalize(eta * d + (eta * c - sqrt(1.0 - s2)) * n); o = p - n * EPS; within = !within; w *= 0.98; }
            sharp = true; continue;
        }
        if (dot(g, d) > 0.0) g = -g;
        float3 v = -d;
#if LOOK == 2
        Surf s = by_card(look_of[h.inst], p, g, wide, sharp && view.mode == 0 ? 0.0 : 1.0, r);
#else
        Surf s = surface(f, p, g, r);
#endif
        if (dot(s.n, v) < 0.02) s.n = normalize(s.n + v * (0.03 - dot(s.n, v))); Bsdf b = make(s, v);
        sum += w * lit(p, g, b, v, r); rays += 1.0;
        float pdf; float3 l = pick(b, v, r); if (dot(l, g) <= 0.0) break;
        float3 c = bsdf(b, v, l, pdf); if (pdf <= 0.0) break;
        w *= min(c / pdf, float3(8.0)); sharp = false; o = p + g * EPS; d = l; spread = max(spread, min(0.06 / sqrt(pdf), 0.05));
        if (k >= view.bounces) break;
        if (k > 2) { float q = min(max(w.x, max(w.y, w.z)), 0.95); if (rnd(r) >= q) break; w /= q; }
    }
    return sum;
}
[shader("compute")] [numthreads(8, 8, 1)]
void paths(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= view.w || id.y >= view.h) return;
    uint i = id.y * view.w + id.x, r = i * 9781u + view.frame * 6271u + 1u; next(r); r ^= view.frame * 2654435761u; next(r);
    float2 a = (float2(id.xy) + float2(rnd(r), rnd(r))) / float2(view.w, view.h) * 2.0 - 1.0; float3 d = normalize(view.fwd.xyz + view.right.xyz * a.x - view.up.xyz * a.y); float n; float3 c = path(view.eye.xyz, d, r, n);
    if (any(isnan(c)) || any(isinf(c))) c = 0; film[i] += float4(min(c, float3(20.0)), n);
}
