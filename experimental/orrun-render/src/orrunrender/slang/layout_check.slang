// SPDX-License-Identifier: GPL-3.0-or-later
// The page-table walk (field.slang ix_find / find_near / ix_edge_record) on the GPU, for layout_check.py to
// compare with the numpy reader (orrunfx.unified.layout) on the same queries.
import field;

uniform StructuredBuffer<int4> q_in;   // global brick row, offset xyz
uniform RWStructuredBuffer<int> q_out;
uniform uint q_n;

[shader("compute")]
[numthreads(64, 1, 1)]
void find_main(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= q_n) return;
    int4 q = q_in[tid.x];
    q_out[tid.x] = find_near(q.x, q.yzw);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void dbg_main(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= q_n) return;
    int b = int(tid.x);
    int4 bc = g_bcoord[b];
    StoreInfo st = g_store[bc.w];
    q_out[8 * b + 0] = bc.x;
    q_out[8 * b + 1] = bc.y;
    q_out[8 * b + 2] = bc.z;
    q_out[8 * b + 3] = bc.w;
    q_out[8 * b + 4] = st.base;
    q_out[8 * b + 5] = st.levels;
    q_out[8 * b + 6] = st.dims.x;
    q_out[8 * b + 7] = int(g_ix_top[0]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void dims_main(uint3 tid: SV_DispatchThreadID)
{
    { uint n, s; g_store.GetDimensions(n, s); q_out[0] = int(n); }
    { uint n, s; g_inst.GetDimensions(n, s); q_out[1] = int(n); }
    { uint n, s; g_apron.GetDimensions(n, s); q_out[2] = int(n); }
    { uint n, s; g_blo.GetDimensions(n, s); q_out[3] = int(n); }
    { uint n, s; g_nb.GetDimensions(n, s); q_out[4] = int(n); }
    { uint n, s; g_bcoord.GetDimensions(n, s); q_out[5] = int(n); }
    { uint n, s; g_ix_top.GetDimensions(n, s); q_out[6] = int(n); }
    { uint n, s; g_ix_child.GetDimensions(n, s); q_out[7] = int(n); }
    { uint n, s; g_store_child.GetDimensions(n, s); q_out[8] = int(n); }
    { uint n, s; g_ix_slot.GetDimensions(n, s); q_out[9] = int(n); }
    { uint n, s; g_ix_bits.GetDimensions(n, s); q_out[10] = int(n); }
    { uint n, s; g_ix_first.GetDimensions(n, s); q_out[11] = int(n); }
    { uint n, s; g_e_head.GetDimensions(n, s); q_out[12] = int(n); }
    { uint n, s; g_e_pl.GetDimensions(n, s); q_out[13] = int(n); }
    { uint n, s; g_b_mask.GetDimensions(n, s); q_out[14] = int(n); }
    { uint n, s; g_b_tfirst.GetDimensions(n, s); q_out[15] = int(n); }
    { uint n, s; g_tex_col.GetDimensions(n, s); q_out[16] = int(n); }
    { uint n, s; g_tex_rm.GetDimensions(n, s); q_out[17] = int(n); }
    { uint n, s; g_tex_ao.GetDimensions(n, s); q_out[18] = int(n); }
    { uint n, s; g_tex_nrm.GetDimensions(n, s); q_out[19] = int(n); }
}

uniform StructuredBuffer<float4> tr_in;   // b, f, u, v
uniform RWStructuredBuffer<float4> tr_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void tileread_main(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= q_n) return;
    float4 q = tr_in[tid.x];
    int b = int(q.x);
    int f = int(q.y);
    int t = tile_of(b, f);
    if (t < 0) { tr_out[tid.x] = float4(-1.0); return; }
    tr_out[tid.x] = float4(tile_read(g_inst[0], 0, b, t, f, q.zw), 1.0);
}
