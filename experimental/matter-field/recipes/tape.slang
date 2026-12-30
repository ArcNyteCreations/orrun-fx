// A recipe as words, children first. Shared by the builder (intervals over a box) and the tracer (value and slope at a point).
// PSET n [n.xyz d]*n = the highest of n planes; POLY id k [side]*k; BOX id; CYL id; SEGS id k [piece]*k; NEG; OP bits radius.
static const uint PSET = 1, POLY = 2, BOX = 3, CYL = 4, SEGS = 5, NEG = 7, OP = 8;
static const float H2 = 0.70710678;
ByteAddressBuffer par_;               // the leaves' numbers
StructuredBuffer<float4> edges;       // outline sides, a.xy b.xy, inside on the left
StructuredBuffer<float4> segs;        // pipe pieces, two rows each
float4 pf4(uint i) { return asfloat(par_.Load4(4 * i)); }
float pf(uint i) { return asfloat(par_.Load(4 * i)); }

// union of two values with their slopes (xyz) in w; every "max" is minus the union of minuses
float4 uni(float4 a, float4 b, uint bl, float r)
{
    float4 lo = a.w < b.w ? a : b;
    if (bl == 0) return lo;
    if (bl == 1) { float4 c = (a + b) * H2; c.w -= r * H2; return c.w < lo.w ? c : lo; }
    if (bl == 2)
    {
        float2 q = max(r - float2(a.w, b.w), 0.0);
        if (q.x <= 0.0 || q.y <= 0.0) { lo.w = max(r, lo.w) - (q.x + q.y); return lo; }
        float l = length(q); float4 c = (a * q.x + b * q.y) / l; c.w = max(r, lo.w) - l; return c;
    }
    if (bl == 3)
    {
        float h = max(r - abs(a.w - b.w), 0.0) / r; float4 hi = a.w < b.w ? b : a, c = lerp(lo, hi, 0.5 * h);
        c.w = lo.w - h * h * r * 0.25; return c;
    }
    // 4: the true corner of two walls, as a union of minuses
    float2 q = max(-float2(a.w, b.w), 0.0);
    if (q.x <= 0.0 || q.y <= 0.0) return lo;
    float l = length(q); float4 c = (a * q.x + b * q.y) / l; c.w = -l; return c;
}
float4 join(float4 a, float4 b, uint w, float r)
{
    if ((w & 16) != 0) b = -b;
    return ((w & 8) != 0) ? -uni(-a, -b, w & 7, r) : uni(a, b, w & 7, r);
}
float unis(float a, float b, uint bl, float r)
{
    float lo = min(a, b);
    if (bl == 0) return lo;
    if (bl == 1) return min(lo, (a + b - r) * H2);
    if (bl == 2) return max(r, lo) - length(max(r - float2(a, b), 0.0));
    if (bl == 3) { float h = max(r - abs(a - b), 0.0) / r; return lo - h * h * r * 0.25; }
    return max(lo, 0.0) - length(max(-float2(a, b), 0.0));
}
float2 side(float2 p, float4 e, out float cr, out float2 to)   // distance squared, signed offset from the line, vector to p
{
    float2 d = e.zw - e.xy, w = p - e.xy; float L = dot(d, d), t = clamp(dot(w, d) / L, 0.0, 1.0);
    to = w - t * d; cr = (w.x * d.y - w.y * d.x) / sqrt(L); return float2(dot(to, to), t);
}
float4 box_at(uint i, float3 p)
{
    float4 x = pf4(i), y = pf4(i + 4), z = pf4(i + 8), h = pf4(i + 12);
    float3 l = float3(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w, dot(z.xyz, p) + z.w), g;
    float3 s = select(l < 0.0, float3(-1.0), float3(1.0)), q = abs(l) - (h.xyz - h.w);
    float m = max(q.x, max(q.y, q.z)), v;
    if (m <= 0.0) { g = q.x >= m ? float3(1, 0, 0) : (q.y >= m ? float3(0, 1, 0) : float3(0, 0, 1)); v = m; }
    else { g = max(q, 0.0); v = length(g); g /= v; }
    g *= s; return float4(g.x * x.xyz + g.y * y.xyz + g.z * z.xyz, v - h.w);
}
float4 cyl_at(uint i, float3 p)
{
    float4 x = pf4(i), y = pf4(i + 4), z = pf4(i + 8), h = pf4(i + 12);
    float3 l = float3(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w, dot(z.xyz, p) + z.w); float R = max(length(l.xy), 1.0e-9);
    float4 a = float4((l.x * x.xyz + l.y * y.xyz) / R, R - h.x), b = float4(l.z < 0.0 ? -z.xyz : z.xyz, abs(l.z) - h.y);
    if (h.w > 0.0) return -uni(-a, -b, 1, h.z);
    a.w += h.z; b.w += h.z; float4 c = -uni(-a, -b, 4, 0.0); c.w -= h.z; return c;
}
float4 pipe_at(uint e, float lip, float3 p)   // one piece of a pipe, its radius running from one end to the other
{
    float4 a = segs[e], b = segs[e + 1]; float3 f = b.xyz - a.xyz, u = p - a.xyz; float L = dot(f, f), t = clamp(dot(u, f) / L, 0.0, 1.0);
    u -= t * f; float l = length(u); float3 g = u / max(l, 1.0e-9); if (t > 0.0 && t < 1.0) g -= f * ((b.w - a.w) / L);
    return float4(g, l - lerp(a.w, b.w, t)) / lip;
}
// the least and most a box or a cylinder can be inside a box of half size h round p (both only grow with their own distances)
float2 solid_span(uint t, uint i, float3 p, float3 h)
{
    float4 x = pf4(i), y = pf4(i + 4), z = pf4(i + 8), g = pf4(i + 12);
    float3 l = abs(float3(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w, dot(z.xyz, p) + z.w)), e = float3(dot(abs(x.xyz), h), dot(abs(y.xyz), h), dot(abs(z.xyz), h)); float2 v;
    for (int k = 0; k < 2; k++)
    {
        float3 a = k == 0 ? max(l - e, 0.0) : l + e;
        if (t == BOX) { float3 q = a - (g.xyz - g.w); v[k] = length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - g.w; }
        else
        {
            float c = length(l.xy), f = length(e.xy), A = (k == 0 ? max(c - f, 0.0) : c + f) - g.x, B = a.z - g.y;
            v[k] = g.w > 0.0 ? max(max(A, B), (A + B + g.z) * H2) : -unis(-(A + g.z), -(B + g.z), 4, 0.0) - g.z;
        }
    }
    return v;
}
