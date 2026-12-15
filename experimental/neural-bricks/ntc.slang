// Neural texture decode cost vs hardware BC fetches (neural bricks test, 2026-12-15). One thread = one shading
// sample at a hashed uv: neural = two bilinear latent reads (f16 grids) + MLP (IN -> H -> H -> 8); BC = bilinear
// samples of the four U1 BC textures (base BC7, normal BC5, rough/metal BC5, occlusion BC4).
// Defines: up to three grids NT_C0/NT_D0, NT_C1/NT_D1, NT_C2/NT_D2 (channels, divisor of the map size; C = 0
// absent), NT_IN (sum C + 8 PE, padded to 8), NT_H, NT_COOPVEC. Mirrors colour_nn.Ntc (2 hidden layers).

uniform StructuredBuffer<half> g_t0;   // (S/D0)^2 x C0
uniform StructuredBuffer<half> g_t1;   // (S/D1)^2 x C1
uniform StructuredBuffer<half> g_t2;   // (S/D2)^2 x C2
uniform StructuredBuffer<half> g_tw1;  // H x IN
uniform StructuredBuffer<half> g_tw2;  // H x H
uniform StructuredBuffer<half> g_tw3;  // 8 x H
uniform StructuredBuffer<half> g_tb;   // b1 (H), b2 (H), b3 (8)
uniform RWStructuredBuffer<float> g_tout;
uniform uint g_size;
uniform uint g_count;
uniform uint g_coherent; // 1: raster order over the map (primary-ray-like), 0: hashed (bounce-like)

uniform Texture2D<float4> g_bc0;
uniform Texture2D<float4> g_bc1;
uniform Texture2D<float4> g_bc2;
uniform Texture2D<float4> g_bc3;
uniform SamplerState g_samp;

float2 hash_uv(uint i)
{
    uint a = i * 747796405u + 2891336453u;
    uint b = ((a >> ((a >> 28u) + 4u)) ^ a) * 277803737u;
    b = (b >> 22u) ^ b;
    uint c = b * 1664525u + 1013904223u;
    return float2(float(b & 0xffffu), float(c >> 16u)) / 65536.0;
}

float2 sample_uv(uint i)
{
    if (g_coherent == 1u)
    {
        uint x = i % 2048u, y = (i / 2048u) % 2048u;
        return (float2(x, y) + 0.5) / 2048.0;
    }
    return hash_uv(i);
}

void grid_read<let NC : int>(StructuredBuffer<half> g, int res, float2 uv, int off, inout float f[NT_IN])
{
    float2 p = uv * float(res) - 0.5;
    int2 i0 = int2(floor(p));
    float2 w = p - float2(i0);
    [unroll]
    for (int k = 0; k < 4; k++)
    {
        int2 q = clamp(i0 + int2(k & 1, k >> 1), int2(0), int2(res - 1));
        float wk = ((k & 1) == 1 ? w.x : 1.0 - w.x) * ((k >> 1) == 1 ? w.y : 1.0 - w.y);
        int base = (q.y * res + q.x) * NC;
        [unroll]
        for (int c = 0; c < NC; c++) f[off + c] += wk * float(g[base + c]);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ntc_decode(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.y * 65536 + tid.x;
    if (i >= g_count) return;
    float2 uv = sample_uv(i);
    float f[NT_IN];
    for (int k = 0; k < NT_IN; k++) f[k] = 0.0;
    grid_read<NT_C0>(g_t0, int(g_size / NT_D0), uv, 0, f);
#if NT_C1 > 0
    grid_read<NT_C1>(g_t1, int(g_size / NT_D1), uv, NT_C0, f);
#endif
#if NT_C2 > 0
    grid_read<NT_C2>(g_t2, int(g_size / NT_D2), uv, NT_C0 + NT_C1, f);
#endif
    static const int NF = NT_C0 + NT_C1 + NT_C2;
    float2 fr = uv * float(g_size / NT_D0) - 0.5;
    f[NF] = sin(6.2831853 * fr.x);
    f[NF + 1] = sin(6.2831853 * fr.y);
    f[NF + 2] = cos(6.2831853 * fr.x);
    f[NF + 3] = cos(6.2831853 * fr.y);
    f[NF + 4] = sin(3.1415927 * fr.x);
    f[NF + 5] = sin(3.1415927 * fr.y);
    f[NF + 6] = cos(3.1415927 * fr.x);
    f[NF + 7] = cos(3.1415927 * fr.y);
    float s = 0.0;
#if NT_COOPVEC
    CoopVec<half, NT_IN> x;
    [unroll]
    for (int k = 0; k < NT_IN; k++) x[k] = half(f[k]);
    CoopVec<half, NT_H> h1 = coopVecMatMulAdd<half, NT_H>(x, CoopVecComponentType::Float16, g_tw1, 0,
        CoopVecComponentType::Float16, g_tb, 0, CoopVecComponentType::Float16, CoopVecMatrixLayout::RowMajor,
        false, NT_IN * 2);
    h1 = max(h1, CoopVec<half, NT_H>(half(0.0)));
    CoopVec<half, NT_H> h2 = coopVecMatMulAdd<half, NT_H>(h1, CoopVecComponentType::Float16, g_tw2, 0,
        CoopVecComponentType::Float16, g_tb, NT_H * 2, CoopVecComponentType::Float16, CoopVecMatrixLayout::RowMajor,
        false, NT_H * 2);
    h2 = max(h2, CoopVec<half, NT_H>(half(0.0)));
    CoopVec<half, 8> o = coopVecMatMulAdd<half, 8>(h2, CoopVecComponentType::Float16, g_tw3, 0,
        CoopVecComponentType::Float16, g_tb, NT_H * 4, CoopVecComponentType::Float16, CoopVecMatrixLayout::RowMajor,
        false, NT_H * 2);
    [unroll]
    for (int k = 0; k < 8; k++) s += 1.0 / (1.0 + exp(-float(o[k])));
#else
    float h1[NT_H];
    float h2[NT_H];
    [unroll]
    for (int j = 0; j < NT_H; j++)
    {
        float a = float(g_tb[j]);
        [unroll]
        for (int k = 0; k < NT_IN; k++) a += float(g_tw1[j * NT_IN + k]) * f[k];
        h1[j] = max(a, 0.0);
    }
    [unroll]
    for (int j = 0; j < NT_H; j++)
    {
        float a = float(g_tb[NT_H + j]);
        [unroll]
        for (int k = 0; k < NT_H; k++) a += float(g_tw2[j * NT_H + k]) * h1[k];
        h2[j] = max(a, 0.0);
    }
    [unroll]
    for (int c = 0; c < 8; c++)
    {
        float a = float(g_tb[2 * NT_H + c]);
        [unroll]
        for (int k = 0; k < NT_H; k++) a += float(g_tw3[c * NT_H + k]) * h2[k];
        s += 1.0 / (1.0 + exp(-a));
    }
#endif
    g_tout[i] = s;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bc_fetch(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.y * 65536 + tid.x;
    if (i >= g_count) return;
    float2 uv = sample_uv(i);
    float4 a = g_bc0.SampleLevel(g_samp, uv, 0.0);
    float4 b = g_bc1.SampleLevel(g_samp, uv, 0.0);
    float4 c = g_bc2.SampleLevel(g_samp, uv, 0.0);
    float4 d = g_bc3.SampleLevel(g_samp, uv, 0.0);
    g_tout[i] = a.x + a.y + a.z + b.x + b.y + c.x + c.y + d.x;
}
