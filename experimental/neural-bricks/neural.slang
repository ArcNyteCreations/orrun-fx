// Neural bricks test (2026-12-15): one brick's SDF corner decoded from a latent code instead of read from the
// u8 store. Per brick, a (G+1)^3 lattice of C-channel u8 latents spans the brick (lattice spacing 8/G cells);
// a corner's features are the trilinear mix of the lattice, then a per-store MLP (C+3 -> H -> H -> 1, ReLU,
// f16 weights) maps [features, local position] to the distance in band units. Mirrors shape_nn.decode_np.
//
// Compile-time sizes (SlangCompilerOptions.defines): NB_G, NB_C (multiple of 4), NB_IN (>= C+3, padded),
// NB_H, NB_SAT (clamp, cells), NB_BAND; NB_COOPVEC = 1 runs the two hidden layers as cooperative-vector
// matrix products (tensor cores; needs VK_NV_cooperative_vector), NB_OPTIMAL = 1 with matrices converted to
// the driver's inferencing-optimal layout.

uniform StructuredBuffer<uint> g_nlat;   // per brick L*C u8 latents (L = (G+1)^3, x fastest), packed 4 a uint
uniform StructuredBuffer<float> g_nq;    // per channel: scale, offset (latent = q * scale + offset)
uniform StructuredBuffer<half> g_nw1;    // H x IN (row major, or driver optimal)
uniform StructuredBuffer<half> g_nw2;    // H x H
uniform StructuredBuffer<half> g_nbias;  // b1 (H), b2 (H), w3 (H), b3 (1)

static const int NB_L1 = NB_G + 1;
static const int NB_L = NB_L1 * NB_L1 * NB_L1;
static const int NB_W = NB_C / 4;

void nb_features(int b, int x, int y, int z, out float f[NB_IN])
{
    for (int i = 0; i < NB_IN; i++) f[i] = 0.0;
    float3 u = float3(x, y, z) * (float(NB_G) / 8.0);
    int3 i0 = min(int3(floor(u)), int3(NB_G - 1));
    float3 w = u - float3(i0);
    [unroll]
    for (int k = 0; k < 8; k++)
    {
        int dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
        float wk = (dx == 1 ? w.x : 1.0 - w.x) * (dy == 1 ? w.y : 1.0 - w.y) * (dz == 1 ? w.z : 1.0 - w.z);
        if (wk == 0.0) continue;
        int l = (i0.x + dx) + NB_L1 * ((i0.y + dy) + NB_L1 * (i0.z + dz));
        int base = (b * NB_L + l) * NB_W;
        [unroll]
        for (int j = 0; j < NB_W; j++)
        {
            uint v = g_nlat[base + j];
            [unroll]
            for (int s = 0; s < 4; s++)
                f[4 * j + s] += wk * float((v >> (8 * s)) & 0xff);
        }
    }
    [unroll]
    for (int c = 0; c < NB_C; c++) f[c] = f[c] * g_nq[2 * c] + g_nq[2 * c + 1];
    f[NB_C] = float(x) * 0.25 - 1.0;
    f[NB_C + 1] = float(y) * 0.25 - 1.0;
    f[NB_C + 2] = float(z) * 0.25 - 1.0;
}

float neural_corner(int b, int x, int y, int z)
{
    float f[NB_IN];
    nb_features(b, x, y, z, f);
    float o = float(g_nbias[3 * NB_H]);
#if NB_COOPVEC
    CoopVec<half, NB_IN> xin;
    [unroll]
    for (int i = 0; i < NB_IN; i++) xin[i] = half(f[i]);
#if NB_OPTIMAL
    CoopVec<half, NB_H> h1 = coopVecMatMulAdd<half, NB_H>(xin, CoopVecComponentType::Float16, g_nw1, 0,
        CoopVecComponentType::Float16, g_nbias, 0, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
#else
    CoopVec<half, NB_H> h1 = coopVecMatMulAdd<half, NB_H>(xin, CoopVecComponentType::Float16, g_nw1, 0,
        CoopVecComponentType::Float16, g_nbias, 0, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::RowMajor, false, NB_IN * 2);
#endif
    h1 = max(h1, CoopVec<half, NB_H>(half(0.0)));
#if NB_OPTIMAL
    CoopVec<half, NB_H> h2 = coopVecMatMulAdd<half, NB_H>(h1, CoopVecComponentType::Float16, g_nw2, 0,
        CoopVecComponentType::Float16, g_nbias, NB_H * 2, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
#else
    CoopVec<half, NB_H> h2 = coopVecMatMulAdd<half, NB_H>(h1, CoopVecComponentType::Float16, g_nw2, 0,
        CoopVecComponentType::Float16, g_nbias, NB_H * 2, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::RowMajor, false, NB_H * 2);
#endif
    [unroll]
    for (int j = 0; j < NB_H; j++) o += max(float(h2[j]), 0.0) * float(g_nbias[2 * NB_H + j]);
#else
    float h1[NB_H];
    [unroll]
    for (int j = 0; j < NB_H; j++)
    {
        float a = float(g_nbias[j]);
        [unroll]
        for (int i = 0; i < NB_IN; i++) a += float(g_nw1[j * NB_IN + i]) * f[i];
        h1[j] = max(a, 0.0);
    }
    [unroll]
    for (int j = 0; j < NB_H; j++)
    {
        float a = float(g_nbias[NB_H + j]);
        [unroll]
        for (int i = 0; i < NB_H; i++) a += float(g_nw2[j * NB_H + i]) * h1[i];
        o += max(a, 0.0) * float(g_nbias[2 * NB_H + j]);
    }
#endif
    return clamp(o * NB_BAND, -NB_SAT, NB_SAT);
}

// Decode-to-cache: every corner of every brick back into the tracer's f16 apron (streaming / load-time use).
uniform RWStructuredBuffer<half> g_ndec;
uniform uint g_nbricks;

[shader("compute")]
[numthreads(64, 1, 1)]
void nb_decode_all(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.y * 65536 + tid.x;
    if (i >= g_nbricks * 729) return;
    int b = int(i / 729);
    int c = int(i % 729);
    g_ndec[i] = half(neural_corner(b, c % 9, (c / 9) % 9, c / 81));
}
