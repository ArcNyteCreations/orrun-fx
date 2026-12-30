// Wood on cards: the wood is worked out 24 times over a small patch and kept as two looks of 16 bytes: the fibers that lean one way and those
// that lean the other. One average would point them both straight up, and the light under the finish would stop moving. Lean left over inside
// a look widens its highlight. Patches sit in the board's own space, so a board that moves keeps its cards.
static const uint TRIES = 24;
struct Card { uint4 a, b; }; struct Ask { float4 p, n; }; struct Table { uint mask, cap, count, seed; };
RWStructuredBuffer<uint> keys; RWStructuredBuffer<Card> cards; RWStructuredBuffer<Ask> asks; RWStructuredBuffer<uint> tally; ConstantBuffer<Table> table;       // tally: asked, reads, reads with no card
uint mix_(uint a) { a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15; a *= 0x846ca68bu; return a ^ (a >> 16); }
uint facing(float3 n) { float3 a = abs(n); return a.x > a.y && a.x > a.z ? (n.x > 0.0 ? 0 : 1) : a.y > a.z ? (n.y > 0.0 ? 2 : 3) : (n.z > 0.0 ? 4 : 5); }
uint rgb(float3 c) { uint3 q = uint3(sqrt(saturate(c)) * float3(2047.0, 2047.0, 1023.0) + 0.5); return q.x | q.y << 11 | q.z << 22; }
float3 unrgb(uint k) { float3 c = float3(k & 2047, (k >> 11) & 2047, k >> 22) / float3(2047.0, 2047.0, 1023.0); return c * c; }
struct Look { float3 col, glow; float2 lean; float wide, a, tilt; };       // lean: the fiber's y and z for x = 1; tilt: the finish's small lean in y
uint4 pack(Look s, uint top)
{
    uint2 l = uint2(saturate(s.lean / 1.6 + 0.5) * 2047.0 + 0.5); return uint4(rgb(s.col), rgb(s.glow), l.x | l.y << 11 | uint(saturate(s.wide) * 1023.0 + 0.5) << 22, uint(sqrt(saturate(s.a)) * 16383.0 + 0.5) | uint(saturate(s.tilt * 12.0 + 0.5) * 4095.0 + 0.5) << 14 | top << 26);
}
Look unpack(uint4 k)
{
    Look s; s.col = unrgb(k.x); s.glow = unrgb(k.y); s.lean = (float2(k.z & 2047, (k.z >> 11) & 2047) / 2047.0 - 0.5) * 1.6; s.wide = float(k.z >> 22) / 1023.0; float r = float(k.w & 16383) / 16383.0; s.a = r * r; s.tilt = (float((k.w >> 14) & 4095) / 4095.0 - 0.5) / 12.0; return s;
}
bool card_at(float3 p, float3 n, float wide, float blend, inout uint rng, out Look s)
{
    int lv = clamp(int(floor(log2(wide) - 1.0 + rnd(rng))), -14, -4);      // half to one time ``wide``, sizes mixed so that no line shows where they change
    float size = exp2(float(lv)); float3 t = tangent(n), b = cross(n, t), q = p + (t * (rnd(rng) - 0.5) + b * (rnd(rng) - 0.5)) * (size * blend);
    int3 c = int3(floor(q / size)); uint a = mix_(uint(c.x) + mix_(uint(c.y) + mix_(uint(c.z) + mix_(facing(n) + uint(lv + 32) * 4096u)))), key = max(mix_(a ^ uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u), 1u); s = {};
    for (uint i = 0; i < 12; i++)
    {
        uint at = (a + i) & table.mask, k = keys[at];
        if (k == key) { Card w = cards[at]; if (w.a.w >> 26 == 0) return false; s = unpack(rnd(rng) * 63.0 < float(w.b.w >> 26) ? w.a : w.b); return true; }
        if (k != 0) continue;
        uint was; InterlockedCompareExchange(keys[at], 0, key, was); if (was == key) return false; if (was != 0) continue;
        uint me; InterlockedAdd(tally[0], 1, me); if (me >= table.cap) { keys[at] = 0; return false; }
        asks[me].p = float4(q, size); asks[me].n = float4(n, asfloat(at)); return false;
    }
    return false;
}
Mat mat_of(Look s, float3 n)
{
    Mat m; m.dif = s.col; m.glow = s.glow; m.fib = from_board(normalize(float3(1.0, s.lean))); m.beta = s.wide; m.a = s.a; m.coat = 1.0; m.n = from_board(normalize(n + float3(0.0, s.tilt, 0.0))); return m;
}
Mat by_card(float3 p, float3 n, float wide, float blend, inout uint rng)
{
    Look s; if (card_at(p, n, wide, blend, rng, s)) return mat_of(s, n);
    if (card_at(p, n, wide * 8.0, 1.0, rng, s)) return mat_of(s, n);
    InterlockedAdd(tally[2], 1); s.col = float3(0.15, 0.045, 0.010); s.glow = float3(0.25, 0.09, 0.02); s.lean = 0.0; s.wide = 0.3; s.a = 0.13; s.tilt = 0.0; return mat_of(s, n);
}
[shader("compute")] [numthreads(64, 1, 1)]
void fill(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= table.count) return;
    uint i = id.x, rng = i * 9781u + table.seed * 7919u + 7u; next(rng); Ask a = asks[i]; float3 n = a.n.xyz, t = tangent(n), b = cross(n, t); float size = a.p.w;
    float3 mid = (floor(a.p.xyz / size) + 0.5) * size; mid -= n * dot(mid - a.p.xyz, n); Look all[TRIES] = {}; float cut = 0.0;
    for (uint k = 0; k < TRIES; k++)
    {
        float2 u = (float2(k % 6, k / 6) + float2(rnd(rng), rnd(rng))) / float2(6.0, 4.0) - 0.5; float3 p = mid + (t * u.x + b * u.y) * size, g = n;
        for (int z = 0; z < 3; z++) p -= g * clamp(board(p), -size, size);          // back onto the real surface
        Wood w = wood(p); Look s; s.col = w.col; s.glow = w.glow; s.lean = w.fib.yz / w.fib.x; s.tilt = finish_tilt(p); s.a = finish_rough(w.dent); s.wide = dot(w.fib, n); all[k] = s; cut += s.wide / float(TRIES);
    }
    Card o; o.a = 0; o.b = 0; float share = 0.0;
    for (int z = 0; z < 2; z++)
    {
        Look m; m.col = 0; m.glow = 0; m.lean = 0; m.a = 0; m.tilt = 0; m.wide = 0; float c = 0.0, e = 0.0, g = 0.0, gg = 0.0, tt = 0.0;     // the fibers that glow more count more
        for (uint k = 0; k < TRIES; k++) { Look s = all[k]; if ((s.wide >= cut) != (z == 0)) continue; float h = s.glow.x + 1.0e-4; c += 1.0; g += h; m.col += s.col; m.glow += s.glow; m.lean += s.lean * h; m.a += s.a * s.a; m.tilt += s.tilt; tt += s.tilt * s.tilt; e += s.wide * h; gg += s.wide * s.wide * h; }
        float w = 1.0 / max(c, 1.0); g = max(g, 1.0e-6); m.col *= w; m.glow *= w; m.lean /= g; m.tilt *= w; e /= g; m.a = sqrt(m.a * w + max(tt * w - m.tilt * m.tilt, 0.0)); m.wide = sqrt(view.beta * view.beta + 4.0 * max(gg / g - e * e, 0.0));
        if (z == 0) { share = c / float(TRIES); o.a = pack(m, 1); } else o.b = pack(m, uint(share * 63.0 + 0.5));
    }
    cards[asuint(a.n.w)] = o;
}
