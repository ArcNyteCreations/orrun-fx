// New boxes for a bent shape: each cell's own box, bent, with room for the curve between its corners. The cells and their words stay.
#include "warp.slang"
struct Arg { uint cells; uint first; float curve; uint pad; };
ConstantBuffer<Arg> arg; ConstantBuffer<Warp> w;
StructuredBuffer<float> boxes; RWStructuredBuffer<float> outb;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.y * 65536 + id.x; if (i >= arg.cells) return; uint c = 6 * (arg.first + i);
    float3 lo = float3(boxes[c], boxes[c + 1], boxes[c + 2]), hi = float3(boxes[c + 3], boxes[c + 4], boxes[c + 5]), a = 1.0e9, b = -1.0e9, e = hi - lo;
    for (uint k = 0; k < 8; k++) { float3 x = warp(w, float3((k & 1) != 0 ? hi.x : lo.x, (k & 2) != 0 ? hi.y : lo.y, (k & 4) != 0 ? hi.z : lo.z)); a = min(a, x); b = max(b, x); }
    float m = 0.125 * arg.curve * dot(e, e) + 1.0e-5; for (uint k = 0; k < 3; k++) { outb[6 * i + k] = a[k] - m; outb[6 * i + 3 + k] = b[k] + m; }
}
