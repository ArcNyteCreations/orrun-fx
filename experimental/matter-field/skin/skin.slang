// A scanned face whose skin light goes into and comes back out of. Rays are followed in the head's own space; the camera and the light turn around it.
// Inside the skin light wanders from bump to bump (a random walk), red the furthest; how much of each colour returns is set by the scan's colour map
// (Chiang et al. 2016, "Practical and Controllable Subsurface Scattering for Production Path Tracing"). On top sits a thin oily layer with the scan's roughness.
struct V { float4 eye, fwd, right, up, lc, lu, lv, lum, amb, reach; uint w, h, frame, look; uint tex, etex; float lens, focus; uint4 first; float oil, bump, pad0, pad1; };
struct Vert { float4 p, n; };      // p.w, n.w: the place in the colour map
ConstantBuffer<V> view; RWStructuredBuffer<float4> film; RaytracingAccelerationStructure tlas;
StructuredBuffer<Vert> verts; StructuredBuffer<uint> tris, colour, relief, eyes;
static const float PI = 3.14159265; static const uint SKIN = 1, EYE = 2, HAIR = 4, WET = 8;
uint next(inout uint s) { s = s * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd(inout uint s) { return float(next(s) >> 8) / 16777216.0; }
float4 unpack(uint c) { return float4(c & 255u, (c >> 8) & 255u, (c >> 16) & 255u, c >> 24) / 255.0; }
float4 read(StructuredBuffer<uint> b, uint size, float2 uv, bool light)
{
    float2 x = clamp(frac(uv) * size - 0.5, 0.0, size - 1.001); uint2 i = uint2(x); float2 f = x - i; uint k = i.y * size + i.x; float4 c[4] = { unpack(b[k]), unpack(b[k + 1]), unpack(b[k + size]), unpack(b[k + size + 1]) };
    if (light) for (int j = 0; j < 4; j++) c[j].rgb = select(c[j].rgb < 0.04045, c[j].rgb / 12.92, pow((c[j].rgb + 0.055) / 1.055, 2.4));
    return lerp(lerp(c[0], c[1], f.x), lerp(c[2], c[3], f.x), f.y);
}
struct Hit { float t; uint kind; float3 p, g, n; float2 uv; float3 tu, tv; };
bool blocked(float3 o, float3 d, float tmax) { RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 0; r.TMax = tmax; RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q; q.TraceRayInline(tlas, RAY_FLAG_NONE, SKIN | EYE | HAIR, r); while (q.Proceed()) {} return q.CommittedStatus() != COMMITTED_NOTHING; }
bool trace(float3 o, float3 d, uint mask, float tmax, out Hit h)
{
    h = {}; RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 0; r.TMax = tmax; RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(tlas, RAY_FLAG_NONE, mask, r); while (q.Proceed()) {}
    if (q.CommittedStatus() == COMMITTED_NOTHING) return false;
    uint k = q.CommittedInstanceIndex(), j = view.first[k] + 3 * q.CommittedPrimitiveIndex(); float2 b = q.CommittedTriangleBarycentrics(); Vert a = verts[tris[j]], c = verts[tris[j + 1]], e = verts[tris[j + 2]];
    h.t = q.CommittedRayT(); h.kind = 1u << k; h.p = o + d * h.t; float3 x = c.p.xyz - a.p.xyz, y = e.p.xyz - a.p.xyz; h.g = normalize(cross(x, y)); h.n = normalize(a.n.xyz * (1 - b.x - b.y) + c.n.xyz * b.x + e.n.xyz * b.y);
    float2 ua = float2(a.p.w, a.n.w), uc = float2(c.p.w, c.n.w) - ua, ue = float2(e.p.w, e.n.w) - ua; h.uv = ua + uc * b.x + ue * b.y; float D = uc.x * ue.y - uc.y * ue.x; D = abs(D) < 1e-14 ? 1e-14 : D; h.tu = (x * ue.y - y * uc.y) / D; h.tv = (y * uc.x - x * ue.x) / D; return true;
}
float3 bumped(Hit h, float3 n)
{
    float3 m = read(relief, view.tex, h.uv, false).xyz * 2.0 - 1.0; float3 t = h.tu - n * dot(n, h.tu), b = -(h.tv - n * dot(n, h.tv));      // the map's green points up the picture, v runs down it
    float a = length(t), c = length(b); if (a < 1e-9 || c < 1e-9) return n; return normalize(n * max(m.z, 0.1) + (t / a * m.x + b / c * m.y) * view.bump);
}
float3 toward(float3 n, float3 v) { float3 a = abs(n.z) < 0.9 ? float3(0, 0, 1) : float3(1, 0, 0), x = normalize(cross(a, n)); return x * v.x + cross(n, x) * v.y + n * v.z; }
float3 cosine(float3 n, inout uint s) { float a = 2 * PI * rnd(s), r = rnd(s), q = sqrt(r); return toward(n, float3(q * cos(a), q * sin(a), sqrt(1 - r))); }
float3 sphere(inout uint s) { float z = 1 - 2 * rnd(s), a = 2 * PI * rnd(s), r = sqrt(max(1 - z * z, 0.0)); return float3(r * cos(a), r * sin(a), z); }
// the light: a soft box, brighter in its middle as real ones are
float glow(float a, float b) { return 1.0 - 0.45 * saturate(0.5 * (a * a + b * b)); }
float3 lamp(float3 o, float3 d)      // what a ray that leaves the head sees
{
    float3 n = normalize(cross(view.lu.xyz, view.lv.xyz)); float c = dot(d, n), t = dot(view.lc.xyz - o, n) / (abs(c) < 1e-6 ? 1e-6 : c);
    if (t > 0) { float3 x = o + d * t - view.lc.xyz; float a = dot(x, view.lu.xyz) / dot(view.lu.xyz, view.lu.xyz), b = dot(x, view.lv.xyz) / dot(view.lv.xyz, view.lv.xyz); if (abs(a) < 1 && abs(b) < 1) return view.lum.rgb * glow(a, b); }
    return view.amb.rgb;
}
float3 lit(float3 p, float3 g, float3 n, inout uint s)      // light that lands on a matt spot, over pi
{
    float a = 2 * rnd(s) - 1, b = 2 * rnd(s) - 1; float3 to = view.lc.xyz + view.lu.xyz * a + view.lv.xyz * b - p; float r2 = dot(to, to), r = sqrt(r2); float3 d = to / r, x = cross(view.lu.xyz, view.lv.xyz); float c = dot(n, d);
    if (c <= 0 || dot(g, d) <= 0 || blocked(p, d, r)) return 0; return view.lum.rgb * glow(a, b) * c * 4.0 * abs(dot(x, d)) / (r2 * PI);
}
float schlick(float f0, float c) { float k = 1 - saturate(c); return f0 + (1 - f0) * k * k * k * k * k; }
float3 half_dir(float3 n, float3 o, float al, inout uint s)      // visible normals of GGX (Heitz 2018)
{
    float3 a = abs(n.z) < 0.9 ? float3(0, 0, 1) : float3(1, 0, 0), x = normalize(cross(a, n)), y = cross(n, x); float3 v = normalize(float3(al * dot(o, x), al * dot(o, y), max(dot(o, n), 1e-4)));
    float l = v.x * v.x + v.y * v.y; float3 t1 = l > 0 ? float3(-v.y, v.x, 0) / sqrt(l) : float3(1, 0, 0), t2 = cross(v, t1); float r = sqrt(rnd(s)), ph = 2 * PI * rnd(s), p1 = r * cos(ph), p2 = r * sin(ph), k = 0.5 * (1 + v.z); p2 = (1 - k) * sqrt(1 - p1 * p1) + k * p2;
    float3 h = p1 * t1 + p2 * t2 + sqrt(max(1 - p1 * p1 - p2 * p2, 0.0)) * v; h = normalize(float3(al * h.x, al * h.y, max(h.z, 1e-6))); return x * h.x + y * h.y + n * h.z;
}
float mask1(float c, float al) { float t = (1 - c * c) / max(c * c, 1e-8); return 2.0 / (1.0 + sqrt(1.0 + al * al * t)); }
static const float EPS = 2.0e-5;
float3 matt(Hit h) { return h.kind == HAIR ? float3(0.020, 0.012, 0.008) : h.kind == EYE ? read(eyes, view.etex, h.uv, true).rgb * 0.85 : read(colour, view.tex, h.uv, true).rgb; }
float3 round_(float3 p, float3 g, float3 n, inout uint s)      // the light on a spot straight from the lamp, and once by way of something near it
{
    float3 L = lit(p, g, n, s), d = cosine(n, s); if (dot(d, g) <= 0) return L; Hit h; if (!trace(p, d, SKIN | EYE | HAIR, 10, h)) return L + view.amb.rgb;
    float3 g2 = dot(h.g, d) > 0 ? -h.g : h.g, n2 = dot(h.n, g2) < 0 ? -h.n : h.n; return L + matt(h) * (lit(h.p + g2 * EPS, g2, n2, s) + view.amb.rgb * 0.3);
}
float3 under(Hit h, float3 g, float3 n, inout uint s)      // into the skin, about, and out somewhere else
{
    Hit lid; float3 deep = trace(h.p - g * EPS, -g, EYE, 0.010, lid) ? lerp(float3(3.0e-4), view.reach.xyz, smoothstep(0.004, 0.010, lid.t)) : view.reach.xyz;      // eyelids are thin: light doesn't get far in them
    float3 A = clamp(read(colour, view.tex, h.uv, true).rgb, 0.002, 0.97), al = 1 - exp(-5.09406 * A + 2.61188 * A * A - 4.31805 * A * A * A), q = A - 0.8, st = 1.0 / (deep * max(1.9 - A + 3.5 * q * q, 0.1)), ss = st * al;
    float3 p = h.p - g * EPS, d = -cosine(n, s), b = 1; if (dot(d, g) >= 0) d = d - 2 * dot(d, g) * g;
    for (int k = 0; k < 200; k++)
    {
        float3 w = b * al; w /= w.x + w.y + w.z; float u = rnd(s); int c = u < w.x ? 0 : u < w.x + w.y ? 1 : 2; float t = -log(1 - rnd(s)) / st[c]; Hit e; bool out_ = trace(p, d, SKIN | EYE, t, e);
        if (out_)
        {
            float3 T = exp(-st * e.t); b *= T / max(dot(w, T), 1e-20); float3 g2 = dot(e.g, d) < 0 ? -e.g : e.g, n2 = dot(e.n, g2) < 0 ? -e.n : e.n; if (e.kind == EYE) { b *= matt(e); p = e.p - g2 * EPS; d = -cosine(g2, s); continue; }      // where the eye itself lies against the flesh, it hands the light back
            float3 x = e.p + g2 * EPS; Hit y;
            if (trace(x, g2, EYE, 0.002, y)) { b *= matt(y); p = e.p - g2 * EPS; d = -cosine(g2, s); continue; }      // the back of an eyelid lies on the eye, which hands the light back
            return b * round_(e.p + g2 * EPS, g2, bumped(e, n2), s);
        }
        float3 T = exp(-st * t); b *= ss * T / max(dot(w, st * T), 1e-20); p += d * t; d = sphere(s);
        float m = max(b.x, max(b.y, b.z)); if (k > 6 && m < 0.5) { if (rnd(s) > m * 2) return 0; b /= m * 2; }
    }
    return 0;
}
float3 seen(float3 o, float3 d, inout uint s)
{
    float3 L = 0, W = 1; Hit h; uint mask = 15;
    for (int k = 0; k < 6; k++)
    {
        if (!trace(o, d, mask, 10, h)) { return L + W * view.reach.w * float3(0.9, 0.95, 1.1); }
        float3 g = dot(h.g, d) > 0 ? -h.g : h.g, n = dot(h.n, g) < 0 ? -h.n : h.n;
        if (h.kind == WET)      // the clear front of the eye and the tears along the lid: a sharp glint, the rest goes through
        {
            float F = schlick(0.025, -dot(d, n)); float3 r = reflect(d, n); if (dot(r, g) > 0) { Hit e; float3 x = h.p + g * EPS; L += W * F * (trace(x, r, SKIN | HAIR, 10, e) ? matt(e) * lit(e.p + EPS * (dot(e.g, r) > 0 ? -e.g : e.g), dot(e.g, r) > 0 ? -e.g : e.g, dot(e.n, r) > 0 ? -e.n : e.n, s) : lamp(x, r)); }
            W *= 1 - F; o = h.p + d * EPS; continue;
        }
        float3 at = h.p + g * EPS; if (h.kind != SKIN) return L + W * matt(h) * round_(at, g, n, s);
        float3 m = bumped(h, n); if (dot(m, -d) < 0.02) m = normalize(m - d * (0.02 - dot(m, -d)));
        float ro = clamp(read(colour, view.tex, h.uv, false).w * view.oil, 0.12, 0.95); if (rnd(s) < 0.2) ro *= 0.55; float a = ro * ro; float3 hv = half_dir(m, -d, a, s), r = reflect(d, hv); float F = schlick(0.028, dot(-d, hv)), c = dot(r, m);
        if (c > 0 && dot(r, g) > 0) { Hit e; float3 x = trace(at, r, SKIN | EYE | HAIR, 10, e) ? matt(e) * lit(e.p + EPS * (dot(e.g, r) > 0 ? -e.g : e.g), dot(e.g, r) > 0 ? -e.g : e.g, dot(e.n, r) > 0 ? -e.n : e.n, s) : lamp(at, r); L += W * F * mask1(c, a) * x; }
        float through = 1 - schlick(0.028, dot(-d, m)); return L + W * through * (view.look == 1 ? matt(h) * round_(at, g, m, s) : under(h, g, n, s));
    }
    return L;
}
[shader("compute")] [numthreads(8, 8, 1)]
void skin(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= view.w || id.y >= view.h) return; uint k = id.y * view.w + id.x, s = k * 9781u + view.frame * 26699u + 7u; next(s); s ^= view.frame * 0x9E3779B9u; next(s);
    float a = 2 * PI * rnd(s), r = view.lens * sqrt(rnd(s)); float2 j = float2(rnd(s) + rnd(s), rnd(s) + rnd(s)) - 0.5, x = (float2(id.xy) + j) / float2(view.w, view.h) * 2 - 1;
    float3 d = view.fwd.xyz + view.right.xyz * x.x - view.up.xyz * x.y, e = view.eye.xyz + normalize(view.right.xyz) * r * cos(a) + normalize(view.up.xyz) * r * sin(a); d = normalize(view.eye.xyz + d * view.focus - e);
    float3 c = seen(e, d, s); if (all(isfinite(c))) film[k] += float4(min(c, 30.0), 1);
}
