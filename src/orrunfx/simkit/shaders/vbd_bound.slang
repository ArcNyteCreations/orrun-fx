// SPDX-License-Identifier: GPL-3.0-or-later
// SlangPy's own binding path (bench_replay "slangpy" row: the per-frame encoder's CPU cost). slang-rhi cannot
// bind the push-constant kernels of vbd_shape.slang, so this one takes ordinary global parameters.
RWStructuredBuffer<float> g_aux;
uniform int g_n;

[shader("compute")][numthreads(64, 1, 1)]
void tiny_bound(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= g_n) return;
    g_aux[i] = g_aux[i] * 0.5 + 1.0;
}
