// Material cards: the metal recipe runs once per small patch of surface, several times over that patch, and leaves two looks of 16 bytes
// and the share of each (a scratch and the paint beside it don't average to a third thing). Rays read one of the two, picked by its share.
// Patches live in a hash table, keyed by place, size and the way they face; a patch nobody has filled yet is asked for and filled before the next round.
static const uint TRIES = 24;
struct Ask { float4 p, n; };                 // p.w: patch size; n.w: its slot, packed
RWStructuredBuffer<uint> keys; RWStructuredBuffer<Card> cards; RWStructuredBuffer<Ask> asks; RWStructuredBuffer<uint> ask_look; RWStructuredBuffer<uint> tally;    // tally: asked, reads, reads that found nothing
struct Card { uint4 a, b; };               // a.w: ready in bit 30; b.w: a's share in the top 5 bits
struct Table { uint mask, cap, from, count; }; ConstantBuffer<Table> table;
uint mix_(uint a) { a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15; a *= 0x846ca68bu; return a ^ (a >> 16); }
uint facing(float3 n) { float3 a = abs(n); return a.x > a.y && a.x > a.z ? (n.x > 0.0 ? 0 : 1) : a.y > a.z ? (n.y > 0.0 ? 2 : 3) : (n.z > 0.0 ? 4 : 5); }
uint4 write_look(Surf s, float3 dn, float bits)
{
    uint3 c = uint3(sqrt(saturate(s.col)) * float3(2047.0, 2047.0, 1023.0) + 0.5); uint3 d = uint3(saturate(dn + 0.5) * bits + 0.5); uint sh = bits > 600.0 ? 10 : 9;
    return uint4(c.x | c.y << 11 | c.z << 22, uint(s.rough * 65535.0) | uint(s.crough * 65535.0) << 16, uint(s.metal * 65535.0) | uint(s.coat * 65535.0) << 16, d.x | d.y << sh | d.z << (2 * sh));
}
Surf read_card(Card w, float3 n, float u)
{
    bool first = u * 31.0 < float(w.b.w >> 27); uint4 k = first ? w.a : w.b; uint sh = first ? 10 : 9, m = (1u << sh) - 1;
    Surf s; float3 c = float3(k.x & 2047, (k.x >> 11) & 2047, k.x >> 22) / float3(2047.0, 2047.0, 1023.0); s.col = c * c; s.rough = (k.y & 65535) / 65535.0; s.crough = (k.y >> 16) / 65535.0; s.metal = (k.z & 65535) / 65535.0; s.coat = (k.z >> 16) / 65535.0;
    s.n = normalize(n + float3(k.w & m, (k.w >> sh) & m, (k.w >> (2 * sh)) & m) / float(m) - 0.5); return s;
}
// the card for a patch about ``wide`` across; false if there is none yet
bool card_at(uint look, float3 p, float3 n, float wide, float blend, bool ask, inout uint rng, out Surf s)
{
    int lv = clamp(int(floor(log2(wide))), -13, -4); float size = exp2(float(lv)); float3 t = tangent(n), b = cross(n, t), q = p + (t * (rnd(rng) - 0.5) + b * (rnd(rng) - 0.5)) * (size * blend);   // a random step to a neighbour blends the patches
    int3 c = int3(floor(q / size)); uint a = mix_(uint(c.x) + mix_(uint(c.y) + mix_(uint(c.z) + mix_(look * 6u + facing(n) + uint(lv + 32) * 4096u)))), key = max(mix_(a ^ uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u), 1u); s = {};
    for (uint i = 0; i < 12; i++)
    {
        uint at = (a + i) & table.mask, k = keys[at];
        if (k == key) { Card w = cards[at]; if (w.a.w == 0) return false; s = read_card(w, n, rnd(rng)); return true; }
        if (k != 0) continue;
        if (!ask) return false;
        uint was; InterlockedCompareExchange(keys[at], 0, key, was); if (was == key) return false; if (was != 0) continue;
        uint me; InterlockedAdd(tally[0], 1, me); if (me >= table.cap) { keys[at] = 0; return false; }
        asks[me].p = float4(q, size); asks[me].n = float4(n, asfloat(at)); ask_look[me] = look; return false;
    }
    return false;
}
Surf by_card(uint look, float3 p, float3 n, float wide, float blend, inout uint rng)       // seen straight on, the pixel blends its own patches: another blend would only blur them
{
    Surf s; if (card_at(look, p, n, wide, blend, true, rng, s)) return s;
    InterlockedAdd(tally[2], 1); if (card_at(look, p, n, wide * 8.0, 1.0, true, rng, s)) return s;       // a coarser patch until its own is there
    InterlockedAdd(tally[1], 1); Finish f = looks[look]; s.n = n; s.col = lerp(f.lo.xyz, f.hi.xyz, 0.5); s.metal = f.a.x; s.rough = f.a.y; s.coat = 0.0; s.crough = f.b.x; return s;
}
[shader("compute")] [numthreads(64, 1, 1)]
void fill(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= table.count) return;
    uint i = id.x + table.from, rng = i * 9781u + table.count * 31u + 7u; next(rng); Ask a = asks[i]; Finish f = looks[ask_look[i]]; float3 n = a.n.xyz, t = tangent(n), b = cross(n, t); float size = a.p.w;
    float3 mid = (floor(a.p.xyz / size) + 0.5) * size; mid -= n * dot(mid - a.p.xyz, n); Surf all[TRIES] = {}; float cut = 0.0; float2 g = 1.0 / float2(6.0, 4.0);
    for (uint k = 0; k < TRIES; k++)
    {
        float2 u = (float2(k % 6, k / 6) + float2(rnd(rng), rnd(rng))) * g - 0.5; float3 p = mid + (t * u.x + b * u.y) * size, m1 = n; Met h; float up = size + 2.0e-4;
        if (closest(p + n * up, -n, 0.0, 2.0 * up, false, h) && dot(h.n, n) > 0.3) { p += n * (up - h.t); m1 = h.n; }       // back onto the real surface
        Surf s = surface(f, p, m1, rng); s.n -= m1; all[k] = s; cut += s.rough * s.rough;
    }
    cut /= float(TRIES); Surf two[2]; float share[2];              // the shinier tries and the duller ones, each averaged
    for (int z = 0; z < 2; z++)
    {
        Surf m; m.col = 0; m.metal = m.rough = m.coat = m.crough = 0; m.n = 0; float dd = 0.0, c = 0.0;
        for (uint k = 0; k < TRIES; k++) { Surf s = all[k]; if ((s.rough * s.rough <= cut) != (z == 0)) continue; c += 1.0; m.col += s.col; m.metal += s.metal; m.rough += s.rough * s.rough; m.coat += s.coat; m.crough += s.crough * s.crough; m.n += s.n; dd += dot(s.n, s.n); }
        float w = 1.0 / max(c, 1.0); m.col *= w; m.metal *= w; m.coat *= w; m.n *= w; float var = max(dd * w - dot(m.n, m.n), 0.0), r = m.rough * w, q = m.crough * w;      // bumps smaller than the patch become a duller shine
        m.rough = saturate(sqrt(sqrt(r * r + var))); m.crough = saturate(sqrt(sqrt(q * q + var))); two[z] = m; share[z] = c / float(TRIES);
    }
    Card o; o.b = write_look(two[1], two[1].n, 511.0); o.b.w |= uint(share[0] * 31.0 + 0.5) << 27; o.a = write_look(two[0], two[0].n, 1023.0); o.a.w |= 1u << 30; cards[asuint(a.n.w)] = o;
}
