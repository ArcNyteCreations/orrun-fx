// SPDX-License-Identifier: GPL-3.0-or-later
// First hits of a batch of rays (for tests and benches): the same scene_query film mode traces with.

import res;
import scene;

struct ProbeArgs
{
    int n;
    float tmin;
    float tmax;
    int shadow;  // 1: the shadow query (any hit; kind != 0 = blocked), as transmittance
};

struct ProbeRes
{
    StructuredBuffer<float4> o;
    StructuredBuffer<float4> d;
    RWStructuredBuffer<float4> hit;  // xyz: shading normal (outward), w: t
    RWStructuredBuffer<int2> inst;   // x: kind (0 miss, 1 triangle, 3 field), y: global triangle or field instance
};

uniform ConstantBuffer<ProbeArgs> g_probe;
uniform ParameterBlock<ProbeRes> P;

[numthreads(64, 1, 1)]
void probe_main(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.y * 4096 + tid.x);
    if (i >= g_probe.n) return;
    Hit h = scene_query(P.o[i].xyz, P.d[i].xyz, g_probe.tmin, g_probe.tmax, g_probe.shadow);
    P.hit[i] = float4(h.normal, h.t);
    P.inst[i] = int2(h.kind, h.prim);
}
