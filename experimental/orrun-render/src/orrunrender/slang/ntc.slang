// SPDX-License-Identifier: GPL-3.0-or-later
// Neural texture low-memory tier (orrunrender/slang/ntc.py): one store's four surface channels (colour, roughness +
// metal, occlusion, normal: 8 values) decoded from three 4-bit latent grids and one small MLP, in place of the
// texel buffers. Config E of the neural bricks tuning pass (judges/2026-12-15/neural-bricks/NTC-TUNING.md): grids at
// 1/2, 1/4 and 1/8 of the tile resolution with 4, 8 and 16 channels, features + 8 positional terms -> 96 -> 96 ->
// 8, ReLU, sigmoid out. The latent grids are per-(brick, facing) tiles like the texel tiles and are read across
// brick borders the same way (field.slang ntc_features), so the grids have no seams.
//
// This module holds the MLP; ntc_train.slang trains the same network (keep the two in step: ntc.py's numpy
// decoder is the reference both are tested against).

import res;
__exported import ntc_cfg;

// 4-bit latent nibble k of a store's latent words (base in nibbles, 8 a word) as -1..1
public float ntc_latent(uint nib)
{
    uint w = R.g_ntc_lat[nib >> 3];
    uint q = (w >> ((nib & 7u) * 4u)) & 0xFu;
    return float(q) * (2.0 / 15.0) - 1.0;
}

float ntc_sigmoid(float a) { return 1.0 / (1.0 + exp(-a)); }

// MLP with plain loops (any GPU; lavapipe). Layers 2 and 3 fused (each hidden-2 unit goes straight into the
// outputs): one hidden array live, not two.
public void ntc_mlp_plain(int w0, float f[NTC_IN], out float o[NTC_OUT])
{
    float h1[NTC_H] = {};
    [loop]
    for (int j = 0; j < NTC_H; j++)
    {
        float a = float(R.g_ntc_w[w0 + NTC_B1 + j]);
        int row = w0 + NTC_W1 + j * NTC_IN;
        [loop]
        for (int k = 0; k < NTC_NF + 8; k++) a += float(R.g_ntc_w[row + k]) * f[k];
        h1[j] = max(a, 0.0);
    }
    float acc[NTC_OUT];
    for (int c = 0; c < NTC_OUT; c++) acc[c] = float(R.g_ntc_w[w0 + NTC_B3 + c]);
    [loop]
    for (int j = 0; j < NTC_H; j++)
    {
        float a = float(R.g_ntc_w[w0 + NTC_B2 + j]);
        int row = w0 + NTC_W2 + j * NTC_H;
        [loop]
        for (int k = 0; k < NTC_H; k++) a += float(R.g_ntc_w[row + k]) * h1[k];
        a = max(a, 0.0);
        for (int c = 0; c < NTC_OUT; c++) acc[c] += float(R.g_ntc_w[w0 + NTC_W3 + c * NTC_H + j]) * a;
    }
    for (int c = 0; c < NTC_OUT; c++) o[c] = ntc_sigmoid(acc[c]);
}

// MLP on cooperative vectors (tensor cores; the 4090 run: 0.13-0.30 ns a sample). Only linked where the device has
// them (field.slang NTC_MODE 2): a program for a device without them never reaches this code. Cooperative vectors
// are SPIR-V only here: other targets (the D3D12 portability check) get the plain loops, as the link-time constant
// is folded after the target's capability check.
public void ntc_mlp_coop(int w0, float f[NTC_IN], out float o[NTC_OUT])
{
    __target_switch
    {
    case spirv:
        ntc_mlp_coop_spirv(w0, f, o);
    default:
        ntc_mlp_plain(w0, f, o);
    }
}

void ntc_mlp_coop_spirv(int w0, float f[NTC_IN], out float o[NTC_OUT])
{
    CoopVec<half, NTC_IN> x;
    [unroll]
    for (int k = 0; k < NTC_IN; k++) x[k] = half(f[k]);
    uint wb = uint(w0) * 2u;
    CoopVec<half, NTC_H> h1 = coopVecMatMulAdd<half, NTC_H>(x, CoopVecComponentType::Float16, R.g_ntc_w,
        wb + NTC_W1 * 2, CoopVecComponentType::Float16, R.g_ntc_w, wb + NTC_B1 * 2, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::RowMajor, false, NTC_IN * 2);
    h1 = max(h1, CoopVec<half, NTC_H>(half(0.0)));
    CoopVec<half, NTC_H> h2 = coopVecMatMulAdd<half, NTC_H>(h1, CoopVecComponentType::Float16, R.g_ntc_w,
        wb + NTC_W2 * 2, CoopVecComponentType::Float16, R.g_ntc_w, wb + NTC_B2 * 2, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::RowMajor, false, NTC_H * 2);
    h2 = max(h2, CoopVec<half, NTC_H>(half(0.0)));
    CoopVec<half, NTC_OUT> y = coopVecMatMulAdd<half, NTC_OUT>(h2, CoopVecComponentType::Float16, R.g_ntc_w,
        wb + NTC_W3 * 2, CoopVecComponentType::Float16, R.g_ntc_w, wb + NTC_B3 * 2, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::RowMajor, false, NTC_H * 2);
    [unroll]
    for (int c = 0; c < NTC_OUT; c++) o[c] = ntc_sigmoid(float(y[c]));
}
