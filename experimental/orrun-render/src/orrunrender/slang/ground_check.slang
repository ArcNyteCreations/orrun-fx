// SPDX-License-Identifier: GPL-3.0-or-later
// Ground surfaces on the GPU (ground.slang gd_eval) at given points, for tests to compare with ground.py's twin.
import res;
import field;
import ground;

uniform StructuredBuffer<float4> q_p;  // in-brick cell coordinates (0..8), global brick row
uniform StructuredBuffer<float4> q_n;  // local normal, footprint
uniform RWStructuredBuffer<float4> q_out;  // colour, roughness; gradient, height
uniform uint q_count;

[shader("compute")]
[numthreads(64, 1, 1)]
void ground_check(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= q_count) return;
    float4 a = q_p[tid.x];
    float4 n = q_n[tid.x];
    int b = int(a.w);
    float3 pl = R.g_blo[b].xyz + a.xyz * R.g_store[R.g_inst[0].store].cell;
    GroundAt g = gd_eval(R.g_inst[0].fx.w - 1, b, a.xyz, pl, n.xyz, n.w);
    q_out[2 * tid.x] = float4(g.c, g.rough);
    q_out[2 * tid.x + 1] = float4(g.g, g.h);
}
