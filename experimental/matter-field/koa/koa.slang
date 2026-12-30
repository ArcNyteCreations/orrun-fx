// A koa cutting board, cut from a log that is worked out in space: rings, dark streaks, pores and wavy fibers all run through it.
// Light sees two things: the finish on top, and the fibers under it (Marschner et al. 2005, "Measuring and Modeling the Appearance of Finished Wood").
struct V { float4 eye, fwd, right, up, bx, by, bz, bo, win, wu, wv; uint w, h, frame, look; float beta, rough, raw, lens; float focus, curl, room, pad; };
ConstantBuffer<V> view; RWStructuredBuffer<float4> film;
static const float PI = 3.14159265, ETA = 1.55;
uint next(inout uint s) { s = s * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd(inout uint s) { return float(next(s) >> 8) / 16777216.0; }
uint hash(int3 c) { uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu; h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; return h ^ (h >> 15); }
float h01(int3 c) { return float(hash(c) >> 8) / 16777216.0; }
float grad(int3 c, float3 f) { uint h = hash(c) & 15u; float u = h < 8 ? f.x : f.y, v = h < 4 ? f.y : (h == 12 || h == 14 ? f.x : f.z); return ((h & 1) != 0 ? -u : u) + ((h & 2) != 0 ? -v : v); }
float noise(float3 p)        // about -1 to 1
{
    int3 i = int3(floor(p)); float3 f = p - floor(p), w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    #define G(a, b, c) grad(i + int3(a, b, c), f - float3(a, b, c))
    return lerp(lerp(lerp(G(0, 0, 0), G(1, 0, 0), w.x), lerp(G(0, 1, 0), G(1, 1, 0), w.x), w.y), lerp(lerp(G(0, 0, 1), G(1, 0, 1), w.x), lerp(G(0, 1, 1), G(1, 1, 1), w.x), w.y), w.z);
}
float fbm(float3 p, int n) { float s = 0.0, a = 0.5; for (int k = 0; k < n; k++) { s += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; } return s; }
struct Wood { float3 col, glow, fib; float dent; };
// p in the board's own metres: x along the trunk, z up through the board
Wood wood(float3 p)
{
    Wood o; float3 pith = float3(0.0, 0.035 + 0.02 * noise(float3(p.x * 5.0, 3.1, 0.0)), -0.105 + 0.10 * p.x + 0.018 * noise(float3(p.x * 7.0, 9.7, 0.0)));
    float2 q = p.yz - pith.yz; float r = length(q); float2 out_ = q / r;
    // the curl: fibers grow in waves; short bands that lie across the grain, stronger in some places
    float patch = saturate(0.50 + 1.1 * noise(float3(p.x * 11.0, p.y * 17.0, p.z * 17.0 + 4.0)) + 0.5 * noise(float3(p.x * 34.0, p.y * 45.0, p.z * 45.0))), ph = 6.2831853 * (p.x / 0.0135 + 1.0 * noise(float3(p.x * 12.0, p.y * 21.0, p.z * 21.0)) + 0.55 * noise(float3(p.x * 36.0, p.y * 62.0, p.z * 62.0)));
    float other = saturate(0.4 + 1.2 * noise(float3(p.x * 13.0 + 5.0, p.y * 22.0, p.z * 22.0 + 9.0))), phb = 6.2831853 * (p.x / 0.0082 - p.y * 24.0 + 0.9 * noise(float3(p.x * 25.0, p.y * 40.0, p.z * 40.0 + 30.0)));      // a second, finer curl crosses the first
    float amp = view.curl * patch, wave = sin(ph) + 0.25 * sin(2.0 * ph + 1.0), rise = amp * wave + 0.45 * view.curl * other * sin(phb), shift = -amp * cos(ph) * 0.0135 / 6.2831853;
    float ph2 = 6.2831853 * (p.x / 0.055 + noise(float3(p.x * 6.0, p.y * 18.0, p.z * 18.0 + 8.0))), roll = 0.07 * sin(ph2);
    float fine = noise(float3(p.x * 45.0, p.y * 1900.0, p.z * 1900.0)), mid = noise(float3(p.x * 14.0, (p.y - shift * out_.x) * 420.0, (p.z - shift * out_.y) * 420.0));
    rise += 0.035 * fine + 0.03 * mid; float2 side = float2(-out_.y, out_.x);
    o.fib = normalize(float3(1.0, out_ * rise + side * (roll + 0.3 * amp * sin(ph + 1.3))));
    // rings and streaks ride on the displaced fibers
    float R = r - shift + 0.0035 * fbm(float3(p.x * 5.0, p.y * 22.0, p.z * 22.0), 3) + 0.0002 * mid, k = R / 0.0062 + 0.5 * noise(float3(R * 130.0, 1.0, 2.0)), ring = floor(k), f = k - ring;
    float late = smoothstep(0.45, 0.97, f) * (1.0 - smoothstep(0.97, 1.0, f)), tone = lerp(h01(int3(int(ring), 5, 9)), h01(int3(int(ring) + 1, 5, 9)), smoothstep(0.8, 1.0, f));
    float zone = saturate(0.5 + 0.9 * noise(float3(p.x * 2.5, p.y * 11.0, p.z * 11.0 + 2.0))), s1 = noise(float3(p.x * 1.6, R * 95.0, 3.0)) + 0.45 * noise(float3(p.x * 2.5, R * 330.0, 13.0)), streak = smoothstep(0.10, 0.46, s1) * saturate(0.75 + 0.9 * noise(float3(p.x * 7.0, R * 60.0, 8.0)));
    float3 gold = float3(0.47, 0.150, 0.028), red = float3(0.205, 0.040, 0.009), dark = float3(0.040, 0.013, 0.006);
    float3 c = lerp(gold, red, saturate(0.10 + 0.65 * tone * zone + 0.35 * late + 0.25 * zone)); c = lerp(c, dark, 0.80 * streak); c *= 1.0 + 0.30 * mid + 0.20 * fine;
    // pores: open tubes a few millimetres long, cut lengthwise on the faces and round on the ends
    float2 g = p.yz / 0.00085; int2 gi = int2(floor(g)); float hole = 0.0;
    for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++)
    {
        int2 n = gi + int2(a, b); float shiftx = h01(int3(n, 71)), L = 0.007; float X = p.x / L + shiftx; int m = int(floor(X)); if (h01(int3(n, m)) > 0.34) continue;
        float2 at = float2(n) + float2(h01(int3(n, m + 301)), h01(int3(n, m + 602))); float e = 2.0 * (X - floor(X)) - 1.0, rad = 0.105 * sqrt(max(1.0 - e * e, 0.0)) * (0.7 + 0.6 * h01(int3(n, m + 903))), d = length(g - at); hole = max(hole, 1.0 - smoothstep(rad * 0.7, rad + 0.02, d));
    }
    c *= 1.0 - 0.72 * hole; o.col = c * 0.50; float3 h = lerp(float3(1.0, 0.41, 0.095), float3(0.80, 0.22, 0.045), saturate(0.2 + 0.5 * zone + 0.3 * late)); o.glow = h * (0.34 * (1.0 - 0.75 * streak) * (1.0 - 0.8 * hole) * (1.0 - 0.35 * late) * (1.0 + 0.25 * mid)); o.dent = hole; return o;
}
float board(float3 p)
{
    float2 h = float2(0.19, 0.115), q = abs(p.xy) - h + 0.024; float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 0.024;
    float2 s = float2(p.x - 0.157, max(abs(p.y) - 0.034, 0.0)); d = max(d, 0.0125 - length(s)); float e = 0.0045; float2 w = float2(d + e, abs(p.z) - 0.0115 + e); return min(max(w.x, w.y), 0.0) + length(max(w, 0.0)) - e;
}
float3 to_board(float3 v) { return float3(dot(v, view.bx.xyz), dot(v, view.by.xyz), dot(v, view.bz.xyz)); }
float3 from_board(float3 v) { return view.bx.xyz * v.x + view.by.xyz * v.y + view.bz.xyz * v.z; }
bool hit_board(float3 o, float3 d, float tmax, out float t, out float3 p, out float3 n)
{
    o = to_board(o - view.bo.xyz); d = to_board(d); t = 0; p = o; n = 0; float3 i = 1.0 / select(abs(d) < 1.0e-9, float3(1.0e-9), d), a = (-float3(0.191, 0.116, 0.0125) - o) * i, b = (float3(0.191, 0.116, 0.0125) - o) * i;
    float n0 = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0)), f0 = min(min(max(a.x, b.x), max(a.y, b.y)), min(max(a.z, b.z), tmax)); if (n0 >= f0) return false;
    t = n0; for (int k = 0; k < 160; k++) { float s = board(o + d * t); if (s < 2.0e-6) break; t += s; if (t > f0) return false; }
    p = o + d * t; float2 e = float2(2.0e-5, 0.0); n = normalize(float3(board(p + e.xyy) - board(p - e.xyy), board(p + e.yxy) - board(p - e.yxy), board(p + e.yyx) - board(p - e.yyx))); return true;
}
float3 window_at(float2 s)       // s 0 to 1 across the panes: cloudy sky over a dark line of trees, two bars
{
    float2 c = abs(s - 0.5); float bar = min(c.x, abs(s.y - 0.62)) < 0.022 ? 0.02 : 1.0; float tree = smoothstep(0.10, 0.22, s.y + 0.05 * sin(s.x * 23.0) + 0.03 * sin(s.x * 61.0)); return float3(0.82, 0.93, 1.08) * (11.0 * bar * (0.10 + tree * (0.62 + 0.5 * s.y)));
}
bool hit_window(float3 o, float3 d, out float t, out float2 s)
{
    float3 n = cross(view.wu.xyz, view.wv.xyz); float c = dot(n, d); s = 0; t = dot(view.win.xyz - o, n) / c; if (t <= 0.0) return false;
    float3 q = o + d * t - view.win.xyz; s = float2(dot(q, view.wu.xyz) / dot(view.wu.xyz, view.wu.xyz), dot(q, view.wv.xyz) / dot(view.wv.xyz, view.wv.xyz)); return all(s > 0.0) && all(s < 1.0);
}
float3 room(float3 d) { return view.room * lerp(float3(0.10, 0.085, 0.07), float3(0.30, 0.29, 0.28), saturate(d.z * 0.8 + 0.2)) * (1.0 + 0.5 * saturate(-d.y)); }
float3 tangent(float3 n) { float s = n.z >= 0.0 ? 1.0 : -1.0, a = -1.0 / (s + n.z); return float3(1.0 + s * n.x * n.x * a, s * n.x * n.y * a, -s * n.x); }
float fresnel(float c) { float g = sqrt(ETA * ETA - 1.0 + c * c), a = (g - c) / (g + c), b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0); return 0.5 * a * a * (1.0 + b * b); }
struct Mat { float3 dif, glow, fib, n; float a, coat, beta; };
float ggx(float a2, float c) { float x = c * c * (a2 - 1.0) + 1.0; return a2 / (PI * x * x); }
float lam(float a2, float c) { return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c)); }
float3 inside(float3 v, float3 n) { float c = dot(n, v); float3 s = (v - n * c) / ETA; return s + n * sqrt(max(1.0 - dot(s, s), 0.0)); }
float gauss(float b, float x) { return exp(-0.5 * x * x / (b * b)) / (b * 2.5066283); }
float3 bsdf(Mat m, float3 v, float3 l, out float pdf)         // times the cosine
{
    float nl = dot(m.n, l), nv = max(dot(m.n, v), 0.02); pdf = 0.0; if (nl <= 0.0) return 0.0;
    float3 h = normalize(v + l); float a2 = m.a * m.a, ds = ggx(a2, saturate(dot(m.n, h))), g1 = lam(a2, nv), F = fresnel(saturate(dot(v, h))) * m.coat, pc = 0.35 * m.coat; pdf = pc * ds * g1 / (4.0 * nv) + (1.0 - pc) * nl / PI;
    float3 under = m.dif / PI;
    if (m.glow.x > 0.0) { float si = asin(clamp(dot(inside(l, m.n), m.fib), -1.0, 1.0)), sr = asin(clamp(dot(inside(v, m.n), m.fib), -1.0, 1.0)), c = cos(0.5 * (sr - si)); under += m.glow * (gauss(m.beta, sr + si) / (c * c)); }
    return F * ds * g1 * lam(a2, nl) / (4.0 * nv) + (1.0 - fresnel(nl) * m.coat) * (1.0 - fresnel(nv) * m.coat) * under * nl;
}
float3 pick(Mat m, float3 v, inout uint r)
{
    float u = rnd(r), x = rnd(r), y = rnd(r) * 6.2831853; float3 t = tangent(m.n), s = cross(m.n, t);
    if (u >= 0.35 * m.coat) return normalize(t * (sqrt(x) * cos(y)) + s * (sqrt(x) * sin(y)) + m.n * sqrt(1.0 - x));
    float3 w = float3(dot(v, t), dot(v, s), max(dot(v, m.n), 0.02)), k = normalize(float3(m.a * w.xy, w.z)); float z = (1.0 - x) * (1.0 + k.z) - k.z, q = sqrt(saturate(1.0 - z * z)); float3 h = float3(q * cos(y), q * sin(y), z) + k; h = normalize(float3(m.a * h.xy, h.z)); return reflect(-v, t * h.x + s * h.y + m.n * h.z);
}
float finish_tilt(float3 p) { return 0.010 * noise(float3(p.x * 30.0, p.y * 700.0, p.z * 700.0)) + 0.008 * noise(float3(p.x * 30.0 + 7.0, p.y * 260.0, p.z * 260.0)); }
float finish_rough(float dent) { return lerp(view.rough * view.rough, 0.5, 0.6 * dent); }
#ifdef CARDS
#include "wood_cards.slang"
#endif
Mat board_mat(float3 p, float3 n)
{
    Wood w = wood(p); Mat m; float3 g = normalize(n + float3(0.0, finish_tilt(p), 0.0)); m.a = finish_rough(w.dent); m.coat = 1.0; m.beta = view.beta; m.dif = w.col; m.glow = w.glow; m.fib = from_board(w.fib);
    if (view.look == 1) { float s = asin(clamp(w.fib.x * -0.10 + w.fib.z * 0.995, -1.0, 1.0)); m.dif = w.col + w.glow * (gauss(view.beta, 2.0 * s) * 2.0); m.glow = 0.0; }   // a photo of the same wood: the bands are painted on
    if (view.raw > 0.0) { float3 pale = lerp(w.col * 1.6, float3(0.40, 0.29, 0.18), 0.55); m.dif = lerp(m.dif, pale, 0.72 * view.raw); m.glow *= 1.0 - 0.80 * view.raw; m.beta *= 1.0 + view.raw; m.a = lerp(m.a, 0.55, view.raw); m.coat = 1.0 - 0.6 * view.raw; }
    m.n = from_board(g); return m;
}
float3 path(float3 o, float3 d, inout uint r)
{
    float3 w = 1.0, sum = 0.0; float last = -1.0, wide = 0.0;
    for (int k = 0; k < 5; k++)
    {
        float tt = 1.0e6, tb, tw; float3 pb, nb; int what = 0; if (d.z < 0.0) { tt = -o.z / d.z; what = 1; } if (hit_board(o, d, tt, tb, pb, nb)) { tt = tb; what = 2; }
        float2 s; if (hit_window(o, d, tw, s) && tw < tt)
        {
            float mis = 1.0; if (last >= 0.0) { float3 c = cross(view.wu.xyz, view.wv.xyz); float A = length(c), pl = tw * tw / (abs(dot(c / A, d)) * A); mis = last * last / (last * last + pl * pl); }
            sum += w * window_at(s) * mis; break;
        }
        if (what == 0) { sum += w * room(d); break; }
        float3 p = o + d * tt, v = -d, g; Mat m;
        if (what == 2) { g = from_board(nb);
#ifdef CARDS
            wide += tt * (k == 0 ? 2.0 * length(view.right.xyz) / float(view.w) : 0.3); m = by_card(pb, nb, wide, k == 0 ? 0.0 : 1.0, r);
#else
            m = board_mat(pb, nb);
#endif
        }
        else { g = float3(0, 0, 1); float a = fbm(float3(p.xy * 60.0, 1.0), 5), b = fbm(float3(p.xy * 9.0, 5.0), 4); m.dif = float3(0.050, 0.053, 0.058) * (1.0 + 0.7 * a + 0.6 * b); m.glow = 0.0; m.fib = float3(1, 0, 0); m.beta = 1.0; m.a = 0.22 + 0.10 * a; m.coat = 0.6; m.n = normalize(float3(0.03 * a, 0.03 * b, 1.0)); }
        float3 q = view.win.xyz + view.wu.xyz * (s.x = rnd(r)) + view.wv.xyz * (s.y = rnd(r)), l = q - p, c = cross(view.wu.xyz, view.wv.xyz); float d2 = dot(l, l), A = length(c); l /= sqrt(d2); float cl = abs(dot(c / A, l)), pdf;
        if (dot(g, l) > 0.0)
        {
            float3 f = bsdf(m, v, l, pdf); float t0; float3 a0, b0; float pl = d2 / (cl * A);
            if (any(f > 0.0) && !hit_board(p + g * 2.0e-5, l, sqrt(d2), t0, a0, b0)) sum += w * f * window_at(s) / pl * (pl * pl / (pl * pl + pdf * pdf));
        }
        float3 n = pick(m, v, r); if (dot(n, g) <= 0.0) break; float3 f = bsdf(m, v, n, pdf); if (pdf <= 0.0) break; w *= f / pdf; last = pdf; o = p + g * 2.0e-5; d = n;
        if (k > 1) { float z = min(max(w.x, max(w.y, w.z)), 0.95); if (rnd(r) >= z) break; w /= z; }
    }
    return sum;
}
[shader("compute")] [numthreads(8, 8, 1)]
void koa(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= view.w || id.y >= view.h) return;
    uint i = id.y * view.w + id.x, r = i * 9781u + view.frame * 6271u + 1u; next(r); r ^= view.frame * 2654435761u; next(r);
    float2 j = float2(rnd(r) + rnd(r), rnd(r) + rnd(r)) - 0.5, a = (float2(id.xy) + j) / float2(view.w, view.h) * 2.0 - 1.0; float3 d = view.fwd.xyz + view.right.xyz * a.x - view.up.xyz * a.y, f = view.eye.xyz + d * view.focus;
    float x = sqrt(rnd(r)) * view.lens, y = rnd(r) * 6.2831853; float3 o = view.eye.xyz + normalize(view.right.xyz) * (x * cos(y)) + normalize(view.up.xyz) * (x * sin(y)); float3 c = path(o, normalize(f - o), r);
    if (any(isnan(c)) || any(isinf(c))) c = 0; film[i] += float4(min(c, 30.0), 1.0);
}
