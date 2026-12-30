// Shrinks every finished cell's box round the surface inside it: slabs that the recipe proves empty are cut off, side by side.
#include "tape.slang"
struct Out { float3 lo; float size; uint tape; uint words; uint shape; uint cls; };
struct Arg { uint cells; uint tape0; uint pad0; uint pad1; };
ConstantBuffer<Arg> arg;
StructuredBuffer<Out> done;
ByteAddressBuffer tape;
RWStructuredBuffer<float> boxes;      // lo xyz, hi xyz
RWStructuredBuffer<uint2> head;       // tape start, words | class << 28
bool clear(uint o, uint end, float3 p, float3 h)
{
    float lo[16], hi[16]; int n = 0; float hl = length(h);
    while (o < end)
    {
        uint w = tape.Load(4 * o), t = w >> 28, d = w & 0xFFFFFFF; o++;
        if (t == PSET)
        {
            lo[n] = -1.0e9; hi[n] = -1.0e9;
            for (uint k = 0; k < (w & 255); k++, o += 4) { float4 q = asfloat(tape.Load4(4 * o)); float v = dot(q.xyz, p) + q.w, r = dot(abs(q.xyz), h); lo[n] = max(lo[n], v - r); hi[n] = max(hi[n], v + r); }
            n++;
        }
        else if (t == POLY)
        {
            float4 x = pf4(d), y = pf4(d + 4); uint e0 = par_.Load(4 * (d + 8)), k = tape.Load(4 * o); o++; float2 q = float2(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w), to; float b = 1.0e18, s = 0, cr;
            for (uint j = 0; j < k; j++, o++) { float r = side(q, edges[e0 + tape.Load(4 * o)], cr, to).x; float tie = 3.0e-6 * sqrt(min(b, 1.0)) + 1.0e-11; if (r < b - tie || (r < b + tie && abs(cr) > abs(s))) { b = r; s = cr; } }
            float v = s < 0.0 ? -sqrt(b) : sqrt(b), r = length(float2(dot(abs(x.xyz), h), dot(abs(y.xyz), h))); lo[n] = v - r; hi[n] = v + r; n++;
        }
        else if (t == BOX || t == CYL) { float2 v = solid_span(t, d, p, h); lo[n] = v.x; hi[n] = v.y; n++; }
        else if (t == SEGS)
        {
            uint e0 = par_.Load(4 * d), k = tape.Load(4 * o); o++; float v = 1.0e9;
            for (uint j = 0; j < k; j++, o++) v = min(v, pipe_at(2 * (e0 + tape.Load(4 * o)), pf(d + 2), p).w);
            lo[n] = v - hl; hi[n] = v + hl; n++;
        }
        else if (t == NEG) { float z = lo[n - 1]; lo[n - 1] = -hi[n - 1]; hi[n - 1] = -z; }
        else
        {
            float r = asfloat(tape.Load(4 * o)); o++; int b = n - 1, a = n - 2; n--;
            float2 bb = ((w & 16) != 0) ? float2(-hi[b], -lo[b]) : float2(lo[b], hi[b]);
            if ((w & 8) != 0) { lo[a] = -unis(-lo[a], -bb.x, w & 7, r); hi[a] = -unis(-hi[a], -bb.y, w & 7, r); }
            else { lo[a] = unis(lo[a], bb.x, w & 7, r); hi[a] = unis(hi[a], bb.y, w & 7, r); }
        }
    }
    return lo[0] > 0.0 || hi[0] < 0.0;
}
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.y * 65536 + id.x; if (i >= arg.cells) return;
    Out c = done[i]; float3 lo = c.lo, hi = c.lo + c.size;
    for (int turn = 0; turn < 2; turn++)
        for (int ax = 0; ax < 3; ax++)
            for (int up = 0; up < 2; up++)
            {
                float cut = 0.5 * (hi[ax] - lo[ax]);
                for (int k = 0; k < 5; k++, cut *= 0.5)
                {
                    float3 a = lo, b = hi; if (up == 0) b[ax] = lo[ax] + cut; else a[ax] = hi[ax] - cut;
                    if (clear(c.tape, c.tape + c.words, 0.5 * (a + b), 0.5 * (b - a))) { if (up == 0) lo[ax] = b[ax]; else hi[ax] = a[ax]; }
                }
            }
    float3 e = 2.0e-5 + 2.0e-7 * abs(c.lo) + 1.0e-4 * (hi - lo); lo -= e; hi += e;
    for (int k = 0; k < 3; k++) { boxes[6 * i + k] = lo[k]; boxes[6 * i + 3 + k] = hi[k]; }
    head[i] = uint2(arg.tape0 + c.tape, c.words | (c.cls << 28));
}
