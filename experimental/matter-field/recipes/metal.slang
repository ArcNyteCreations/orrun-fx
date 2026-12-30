// A worn metal made of noise, worked out where a ray lands: nine-layer smears, grain, two sets of scratches, rubbed edges (four
// short rays) and relief (the pattern three times). LOOK 1: all of it. LOOK 0: the same surface with every pattern at its middle.
struct Surf { float3 col; float metal, rough, coat, crough; float3 n; };
#if LOOK
float fb(float3 p, float s, float det, float r, float dist) { return tx_noise<3, 0, 1>(float4(p * s, 0.0), det, r, 2.0, 0.0, 1.0, dist); }
struct Pat { float broad, smear, fine, sc; };
Pat pattern(Finish f, float3 p)
{
    Pat o; float s = f.c.x; static const float c1 = 0.913545, s1 = 0.406737, c2 = 0.990268, s2 = 0.139173;
    o.broad = fb(float3(c1 * p.x + s1 * p.y, (c1 * p.y - s1 * p.x) / 0.55, p.z), 0.75 * s, 9.0, 0.66, 0.5);
    o.smear = fb(float3((c2 * p.x - s2 * p.y) / 3.2, (c2 * p.y + s2 * p.x) / 0.42, p.z), 2.6 * s, 8.0, 0.62, 0.0);
    o.fine = fb(p, 34.0 * s, 6.0, 0.72, 0.0);
    float a = abs(fb(float3(dot(f.l1[0].xyz, p), dot(f.l1[1].xyz, p), dot(f.l1[2].xyz, p)), s, 0.0, 0.5, 0.0) - 0.5), b = abs(fb(float3(dot(f.l2[0].xyz, p), dot(f.l2[1].xyz, p), dot(f.l2[2].xyz, p)), s, 0.0, 0.5, 0.0) - 0.5);
    o.sc = max(saturate(1.0 - 95.0 * a), saturate(1.0 - 120.0 * b)) * saturate(7.0 * o.smear - 3.35) * f.b.w; return o;
}
float height(Pat p) { return 0.5 * p.fine + 1.6 * p.broad - 1.2 * p.sc; }
#endif
Surf surface(Finish f, float3 p, float3 n, inout uint rng)
{
    float broad = 0.5, smear = 0.5, fine = 0.5, sc = 0.0, ed = 0.0; Surf o; o.n = n;
#if LOOK
    Pat q = pattern(f, p); broad = q.broad; smear = q.smear; fine = q.fine; sc = q.sc; float3 t = tangent(n), b = cross(n, t);
    float3 sum = n * 1.0e-3; float rad = f.d.x;       // the mean normal nearby, as Cycles' bevel finds it
    for (int k = 0; k < 4; k++)
    {
        float r0 = rnd(rng), a = 6.2831853 * rnd(rng), rr = rnd(rng); float3 ax = r0 < 0.5 ? n : (r0 < 0.75 ? t : b), u = r0 < 0.5 ? t : (r0 < 0.75 ? b : n), v = r0 < 0.5 ? b : (r0 < 0.75 ? n : t);
        float r = rad * sqrt(rr), hh = sqrt(max(rad * rad - r * r, 0.0)); float3 s = p + (u * cos(a) + v * sin(a)) * r + ax * hh; Met h;
        if (!closest(s, -ax, 0.0, 2.0 * hh, false, h)) continue;
        float3 w = s - ax * h.t, hn = h.n; if (dot(hn, n) < -0.2) hn = -hn;
        float dd = length(w - p); if (dd >= rad) continue;
        float pdf = 0.5 * abs(dot(n, hn)) + 0.25 * (abs(dot(t, hn)) + abs(dot(b, hn))), x = 1.0 - dd / rad; sum += hn * (x * x * x / max(pdf, 1.0e-3));
    }
    float bev = EDGE(n, normalize(sum)), chip = saturate(4.0 * fb(p, 7.0 * f.c.x, 6.0, 0.7, 0.0) + f.d.y); ed = saturate(saturate(2.4 * bev) * chip * f.c.w);
    static const float st = 4.0e-4; float h0 = height(q); float2 g = float2(height(pattern(f, p + t * st)) - h0, height(pattern(f, p + b * st)) - h0) * (0.0012 / st);
    o.n = normalize(lerp(n, normalize(n - g.x * t - g.y * b), f.d.z));
#endif
    float mix_ = 0.62 * broad + 0.38 * smear + f.c.y * (fine - 0.5), wear = saturate(f.b.z * (mix_ - f.b.y) + 0.5), lift = max(sc, ed), top = max(wear, lift);
    float tone = 0.45 * smear + 0.40 * fine + 0.55 * lift + 0.10;
    o.col = tone < 0.72 ? lerp(f.lo.xyz, f.hi.xyz, saturate((tone - 0.30) / 0.42)) : lerp(f.hi.xyz, f.bare.xyz, saturate((tone - 0.72) / 0.26));
    o.metal = saturate(f.a.x + lift * (1.0 - f.a.x)); o.rough = clamp(f.a.y + top * (f.a.z - f.a.y) + f.c.z * (fine - 0.5), 0.05, 1.0); o.coat = saturate(top * f.a.w); o.crough = clamp(f.b.x + 0.12 * (fine - 0.5), 0.03, 1.0); return o;
}
