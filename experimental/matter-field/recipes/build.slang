// One level of building: every parent cell is cut in eight and each child keeps only the parts of the recipe that can matter in it.
#include "tape.slang"
#ifndef MAXN
#define MAXN 64
#endif
struct Cell { float3 lo; float size; uint tape; uint words; uint shape; uint pad; };
struct Out { float3 lo; float size; uint tape; uint words; uint shape; uint cls; };   // cls: 0 flat, 1 bulging, 2 hollow, 3 both, 4 and 5 both with bevels or fillets, which can grow faster than the distance
struct Arg { uint cells; uint roots; float smin; float smax; uint most; uint cap_tape; uint cap_cell; uint pad; };
ConstantBuffer<Arg> arg;
StructuredBuffer<Cell> cells;
ByteAddressBuffer tin;
RWStructuredBuffer<Cell> next;
RWStructuredBuffer<Out> done;
RWByteAddressBuffer tout, tdone;
RWByteAddressBuffer cnt;              // next cells, next words, done cells, done words, overflow

uint len_of(uint o, uint w) { uint t = w >> 28; return t == PSET ? 1 + 4 * (w & 255) : (t == POLY || t == SEGS) ? 2 + tin.Load(4 * (o + 1)) : t == OP ? 2 : 1; }
void put(bool fin, inout uint at, uint v) { if (fin) tdone.Store(4 * at, v); else tout.Store(4 * at, v); at++; }

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.y * 65536 + id.x;
    if (i >= arg.cells * (arg.roots != 0 ? 1 : 8)) return;
    Cell c = cells[arg.roots != 0 ? i : i >> 3];
    if (arg.roots == 0) { c.size *= 0.5; c.lo += c.size * float3(i & 1, (i >> 1) & 1, (i >> 2) & 1); }
    float3 h = 0.5 * c.size, p = c.lo + h; float hl = length(h);
    uint at[MAXN], word[MAXN], first[MAXN]; float lo[MAXN], hi[MAXN], m[MAXN], M[MAXN]; uint n = 0;
    for (uint o = c.tape; o < c.tape + c.words;)
    {
        uint w = tin.Load(4 * o), t = w >> 28, d = w & 0xFFFFFFF; at[n] = o; word[n] = w; first[n] = n;
        if (t == PSET)
        {
            lo[n] = -1.0e9; hi[n] = -1.0e9;
            for (uint k = 0; k < (w & 255); k++) { float4 q = asfloat(tin.Load4(4 * (o + 1 + 4 * k))); float v = dot(q.xyz, p) + q.w, r = dot(abs(q.xyz), h); lo[n] = max(lo[n], v - r); hi[n] = max(hi[n], v + r); }
        }
        else if (t == POLY)
        {
            float4 x = pf4(d), y = pf4(d + 4); uint e0 = par_.Load(4 * (d + 8)), k = tin.Load(4 * (o + 1)); float2 q = float2(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w), to; float b = 1.0e18, s = 0, cr;
            for (uint j = 0; j < k; j++) { float r = side(q, edges[e0 + tin.Load(4 * (o + 2 + j))], cr, to).x; float tie = 3.0e-6 * sqrt(min(b, 1.0)) + 1.0e-11; if (r < b - tie || (r < b + tie && abs(cr) > abs(s))) { b = r; s = cr; } }
            float v = s < 0.0 ? -sqrt(b) : sqrt(b), r = length(float2(dot(abs(x.xyz), h), dot(abs(y.xyz), h))); lo[n] = v - r; hi[n] = v + r;
        }
        else if (t == BOX || t == CYL) { float2 v = solid_span(t, d, p, h); lo[n] = v.x; hi[n] = v.y; }
        else if (t == SEGS)
        {
            uint e0 = par_.Load(4 * d), k = tin.Load(4 * (o + 1)); float v = 1.0e9;
            for (uint j = 0; j < k; j++) v = min(v, pipe_at(2 * (e0 + tin.Load(4 * (o + 2 + j))), pf(d + 2), p).w);
            lo[n] = v - hl; hi[n] = v + hl;
        }
        else if (t == NEG) { first[n] = first[n - 1]; lo[n] = -hi[n - 1]; hi[n] = -lo[n - 1]; }
        else
        {
            uint b = n - 1, a = first[b] - 1; float r = asfloat(tin.Load(4 * (o + 1))); first[n] = first[a];
            float2 bb = ((w & 16) != 0) ? float2(-hi[b], -lo[b]) : float2(lo[b], hi[b]);
            if ((w & 8) != 0) { lo[n] = -unis(-lo[a], -bb.x, w & 7, r); hi[n] = -unis(-hi[a], -bb.y, w & 7, r); }
            else { lo[n] = unis(lo[a], bb.x, w & 7, r); hi[n] = unis(hi[a], bb.y, w & 7, r); }
        }
        o += len_of(o, w); n++;
    }
    if (n == 0 || lo[n - 1] > 0.0 || hi[n - 1] < 0.0) return;   // no surface in here
    // which parts matter: m..M is the span of values in which a part has to be exact
    uint keep[MAXN];
    for (uint q = 0; q < n; q++) keep[q] = 0;
    keep[n - 1] = 1; m[n - 1] = 0.0; M[n - 1] = 0.0;
    for (int j = int(n) - 1; j >= 0; j--)
    {
        uint w = word[j];
        if (keep[j] == 0) continue;
        if ((w >> 28) == NEG) { keep[j - 1] = 1; m[j - 1] = -M[j]; M[j - 1] = -m[j]; continue; }
        if ((w >> 28) != OP) continue;
        uint b = uint(j) - 1, a = first[b] - 1, bl = w & 7; float r = asfloat(tin.Load(4 * (at[j] + 1)));
        bool mx = (w & 8) != 0; float mm = mx ? m[j] : -M[j], MM = mx ? M[j] : -m[j];     // as a max
        float ah = mx ? hi[a] : -lo[a], bh = ((w & 16) != 0) == mx ? -lo[b] : hi[b], al = mx ? lo[a] : -hi[a], bL = ((w & 16) != 0) == mx ? -hi[b] : lo[b];
        float need = bl == 1 ? 1.4142136 * mm - r - MM : bl == 2 ? min(mm, -r) : bl == 3 ? mm - r : mm;
        bool da = ah < need, db = bh < need;
        if (bl == 0 && !da && !db) { da = ah < bL; db = bh < al; }
        if (da && db) { if (ah > bh) da = false; else db = false; }
        if (da || db)
        {
            uint k = da ? b : a; keep[j] = 2; keep[k] = 1; bool ng = da && (w & 16) != 0;
            if (ng) { keep[j] = 3; m[k] = -M[j]; M[k] = -m[j]; } else { m[k] = m[j]; M[k] = M[j]; }
        }
        else
        {
            keep[a] = keep[b] = 1;
            if (bl == 4 && MM <= 0.0) word[j] = (w & ~7u);                                 // the corner's outside is never read: plain max
            if (bl == 1 && (ah + bh + r) * H2 < mm) { word[j] = (w & ~7u); need = mm; }
            float lo_ = need, hi_ = MM;
            m[a] = mx ? lo_ : -hi_; M[a] = mx ? hi_ : -lo_;
            bool nb = ((w & 16) != 0) == mx; m[b] = nb ? -hi_ : lo_; M[b] = nb ? -lo_ : hi_;
        }
    }
    // keep 3: only a subtracted part is left: it needs a "minus", written as min(+far, -part)
    uint total = 0, cost = 0, cls = 0, base = 0, fil = 0; bool fin = false;
    for (int pass = 0; pass < 2; pass++)
    {
        uint o = base, st[24], sp = 0; uint need = 0; cost = 0; fil = 0;
        for (uint j = 0; j < n; j++)
        {
            uint w = word[j], t = w >> 28, d = w & 0xFFFFFFF, s = at[j]; bool wr = pass == 1;
            if (keep[j] == 0) continue;
            if (t == NEG) { if (wr) put(fin, o, w); need += 1; if (st[sp - 1] != 0 && st[sp - 1] != 3) st[sp - 1] = 3 - st[sp - 1]; }
            else if (t == OP)
            {
                if (keep[j] == 1)
                {
                    if (wr) { put(fin, o, w); put(fin, o, tin.Load(4 * (s + 1))); } need += 2;
                    uint b = st[sp - 1], a = st[sp - 2]; sp--; if ((w & 16) != 0 && b != 0 && b != 3) b = 3 - b;
                    uint want = ((w & 8) != 0) ? 1 : 2; uint k = (a == 3 || b == 3 || a == 3 - want || b == 3 - want) ? 3 : want; st[sp - 1] = k; cost += (w & 7) == 0 ? 0 : 1; if ((w & 7) == 1 || (w & 7) == 2) fil++;
                }
                else if (keep[j] == 3)
                {
                    if (wr) put(fin, o, NEG << 28); need += 1; if (st[sp - 1] != 0 && st[sp - 1] != 3) st[sp - 1] = 3 - st[sp - 1];
                }
            }
            else if (t == PSET)
            {
                uint k = 0;
                for (uint q = 0; q < (w & 255); q++) { float4 e = asfloat(tin.Load4(4 * (s + 1 + 4 * q))); float r = dot(abs(e.xyz), h); if (dot(e.xyz, p) + e.w + r >= max(m[j], lo[j])) k++; }
                if (wr) put(fin, o, (PSET << 28) | k);
                for (uint q = 0; q < (w & 255); q++) { float4 e = asfloat(tin.Load4(4 * (s + 1 + 4 * q))); float r = dot(abs(e.xyz), h); if (dot(e.xyz, p) + e.w + r >= max(m[j], lo[j])) { if (wr) { put(fin, o, asuint(e.x)); put(fin, o, asuint(e.y)); put(fin, o, asuint(e.z)); put(fin, o, asuint(e.w)); } } }
                need += 1 + 4 * k; cost += k; st[sp++] = k > 1 ? 1 : 0;
            }
            else if (t == POLY)
            {
                float4 x = pf4(d), y = pf4(d + 4); uint e0 = par_.Load(4 * (d + 8)), all = par_.Load(4 * (d + 9)), k = tin.Load(4 * (s + 1)), kept = 0; float2 q = float2(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w), to; float cr;
                float r = length(float2(dot(abs(x.xyz), h), dot(abs(y.xyz), h))), lim = max(abs(lo[j]), abs(hi[j])) + r + 1.0e-6, turn0 = 0, turn1 = 0; uint one = 0, prev = 0, head = 0; bool chain = true;
                if (wr) { put(fin, o, w); put(fin, o, 0); }
                uint hold = o - 1;
                for (uint f = 0; f < k; f++)
                {
                    uint e = tin.Load(4 * (s + 2 + f));
                    if (sqrt(side(q, edges[e0 + e], cr, to).x) > lim) continue;
                    if (kept == 0) head = e;
                    else
                    {
                        if (e != prev + 1) chain = false;
                        else { float4 A = edges[e0 + prev], B = edges[e0 + e]; float2 u = normalize(A.zw - A.xy), v = normalize(B.zw - B.xy); float z = u.x * v.y - u.y * v.x; turn0 = min(turn0, z); turn1 = max(turn1, z); }
                    }
                    if (wr) put(fin, o, e);
                    one = e; prev = e; kept++;
                }
                if (kept == 1)
                {
                    if (wr)
                    {
                        o = hold - 1; float4 E = edges[e0 + one]; float2 u = normalize(E.zw - E.xy), nn = float2(u.y, -u.x); float3 g = nn.x * x.xyz + nn.y * y.xyz; float D = nn.x * (x.w - E.x) + nn.y * (y.w - E.y);
                        put(fin, o, (PSET << 28) | 1); put(fin, o, asuint(g.x)); put(fin, o, asuint(g.y)); put(fin, o, asuint(g.z)); put(fin, o, asuint(D));
                    }
                    need += 5; cost += 1; st[sp++] = 0;
                }
                else
                {
                    if (wr) { if (fin) tdone.Store(4 * hold, kept); else tout.Store(4 * hold, kept); }
                    if (!chain && kept == 2 && head == 0 && prev == all - 1) { float4 A = edges[e0 + prev], B = edges[e0]; float2 u = normalize(A.zw - A.xy), v = normalize(B.zw - B.xy); float z = u.x * v.y - u.y * v.x; turn0 = min(0.0, z); turn1 = max(0.0, z); chain = true; }
                    need += 2 + kept; cost += kept; st[sp++] = !chain ? 3 : turn0 >= -1.0e-7 ? 1 : turn1 <= 1.0e-7 ? 2 : 3;
                    if (wr && kept == 0) cnt.InterlockedAdd(16, 1);
                }
            }
            else if (t == SEGS)
            {
                uint e0 = par_.Load(4 * d), k = tin.Load(4 * (s + 1)), kept = 0; float lim = 0.5 * (lo[j] + hi[j]) + 2.0 * hl + 1.0e-6;
                if (wr) { put(fin, o, w); put(fin, o, 0); }
                uint hold = o - 1;
                for (uint f = 0; f < k; f++)
                {
                    uint id2 = tin.Load(4 * (s + 2 + f));
                    if (pipe_at(2 * (e0 + id2), pf(d + 2), p).w > lim) continue;
                    if (wr) put(fin, o, id2);
                    kept++;
                }
                if (wr) { if (fin) tdone.Store(4 * hold, kept); else tout.Store(4 * hold, kept); }
                need += 2 + kept; cost += 2 * kept; st[sp++] = kept == 1 ? 1 : 3;
            }
            else
            {
                // a flat side of a box or a cap of a cylinder, when nothing else of it is near
                float4 x = pf4(d), y = pf4(d + 4), z = pf4(d + 8), g = pf4(d + 12); float4 pl = 0; bool flat_ = false;
                float3 l = float3(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w, dot(z.xyz, p) + z.w), ex = float3(dot(abs(x.xyz), h), dot(abs(y.xyz), h), dot(abs(z.xyz), h));
                if (t == BOX)
                {
                    float3 q = abs(l) - g.xyz; float lim = min(m[j], -g.w) ; bool3 off = q + ex < lim;
                    if (off.y && off.z && abs(l.x) > ex.x) { pl = l.x < 0 ? -x : x; pl.w -= g.x; flat_ = true; }
                    else if (off.x && off.z && abs(l.y) > ex.y) { pl = l.y < 0 ? -y : y; pl.w -= g.y; flat_ = true; }
                    else if (off.x && off.y && abs(l.z) > ex.z) { pl = l.z < 0 ? -z : z; pl.w -= g.z; flat_ = true; }
                }
                else
                {
                    float R = length(l.xy) - g.x + length(ex.xy);
                    if (R < (g.w > 0.0 ? 1.4142136 * m[j] - g.z - max(M[j], 0.0) : min(m[j], -g.z)) && abs(l.z) > ex.z) { pl = l.z < 0 ? -z : z; pl.w -= g.y; flat_ = true; }
                }
                if (flat_) { if (wr) { put(fin, o, (PSET << 28) | 1); put(fin, o, asuint(pl.x)); put(fin, o, asuint(pl.y)); put(fin, o, asuint(pl.z)); put(fin, o, asuint(pl.w)); } need += 5; cost += 1; st[sp++] = 0; }
                else { if (wr) put(fin, o, w); need += 1; cost += 2; st[sp++] = 1; }
            }
        }
        if (pass == 0)
        {
            total = need; cls = st[0];
            fin = (cls == 0 && cost <= 1) || c.size <= arg.smin * 1.001 || (cls != 3 && cost <= arg.most && c.size <= arg.smax * 1.001);
            cnt.InterlockedAdd(fin ? 12 : 4, total, base);
            if (base + total > arg.cap_tape) { cnt.InterlockedAdd(16, 1); return; }
        }
    }
    uint k; cnt.InterlockedAdd(fin ? 8 : 0, 1, k);
    if (k >= arg.cap_cell) { cnt.InterlockedAdd(16, 1); return; }
    if (fin) { Out r; r.lo = c.lo; r.size = c.size; r.tape = base; r.words = total; r.shape = c.shape; r.cls = cls == 3 ? 3 + min(fil, 2) : cls; done[k] = r; }
    else { Cell r; r.lo = c.lo; r.size = c.size; r.tape = base; r.words = total; r.shape = c.shape; r.pad = 0; next[k] = r; }
}
