// SPDX-License-Identifier: GPL-3.0-or-later
// First hits of a batch of rays on the fields alone, posed bodies included (FR9 shells), with the FR1 core
// renderer's resources: film mode (probe.slang) takes no posed bodies yet, so posed skin is probed here.

import res;
import field;

struct ProbeArgs
{
    int n;
    float tmin;
    float tmax;
    float back;  // how far before its start a ray still meets a posed body (field_trace)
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
void probe_field_main(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.y * 4096 + tid.x);
    if (i >= g_probe.n) return;
    FieldHit fh = field_trace(P.o[i].xyz, P.d[i].xyz, g_probe.tmin, g_probe.tmax, g_probe.back);
    P.hit[i] = float4(fh.normal, fh.inst >= 0 ? fh.t : 1.0e30);
    P.inst[i] = int2(fh.inst >= 0 ? 3 : 0, fh.inst);
}
