// SPDX-License-Identifier: GPL-3.0-or-later
// The neural texture tier's reads on the GPU (field.slang tile_read with NTC_MODE, nb_tile), for tests to compare
// with ntc.py's numpy decoder and neighbour table on the same queries.
import res;
import field;

uniform StructuredBuffer<int4> q_a;    // instance, channel, global brick row, tile
uniform StructuredBuffer<float4> q_b;  // facing, u, v, -
uniform RWStructuredBuffer<float4> q_out;
uniform RWStructuredBuffer<int> q_nb;  // 9 a query: nb_tile(b, f, du, dv)
uniform uint q_n;

[shader("compute")]
[numthreads(64, 1, 1)]
void ntc_check(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= q_n) return;
    int4 a = q_a[tid.x];
    float4 b = q_b[tid.x];
    int f = int(b.x);
    InstInfo ii = R.g_inst[a.x];
    ntc_prime(0, ii.fx.y - 1, a.z, a.w, f, b.yz);  // as field_shade_nm does for a hit
    q_out[tid.x] = float4(tile_read(ii, a.y, a.z, a.w, f, b.yz), 0.0);
    for (int k = 0; k < 9; k++)
        q_nb[tid.x * 9 + k] = (k == 4) ? a.w : nb_tile(a.z, f, k % 3 - 1, k / 3 - 1);
}
