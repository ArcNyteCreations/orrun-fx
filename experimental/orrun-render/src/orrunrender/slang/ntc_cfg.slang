// SPDX-License-Identifier: GPL-3.0-or-later
// Neural texture tier: the network's sizes (config E), shared by the decoder (ntc.slang) and the trainer
// (ntc_train.slang); ntc.py mirrors them.

public static const int NTC_C0 = 4;
public static const int NTC_C1 = 8;
public static const int NTC_C2 = 16;
public static const int NTC_NF = NTC_C0 + NTC_C1 + NTC_C2;  // 28 latent features
public static const int NTC_IN = 40;                         // + 8 positional terms, padded to a multiple of 8
public static const int NTC_H = 96;
public static const int NTC_OUT = 8;
// g_ntc_w layout (halves) from NtcInfo.w: W1 (H x IN), W2 (H x H), W3 (OUT x H) row-major, then b1, b2, b3. Each
// block starts on a 32-half (64-byte) boundary (cooperative vectors want aligned matrices).
public static const int NTC_W1 = 0;
public static const int NTC_W2 = NTC_W1 + NTC_H * NTC_IN;
public static const int NTC_W3 = NTC_W2 + NTC_H * NTC_H;
public static const int NTC_B1 = NTC_W3 + NTC_OUT * NTC_H;
public static const int NTC_B2 = NTC_B1 + NTC_H;
public static const int NTC_B3 = NTC_B2 + NTC_H;
public static const int NTC_WN = NTC_B3 + 32;                // halves a model

// The 8 positional terms of in-tile coords at the finest grid's resolution res0 (ntc.py positional)
public void ntc_positional(float2 uv, int res0, inout float f[NTC_IN])
{
    float2 fr = uv * float(res0) - 0.5;
    f[NTC_NF] = sin(6.2831853 * fr.x);
    f[NTC_NF + 1] = sin(6.2831853 * fr.y);
    f[NTC_NF + 2] = cos(6.2831853 * fr.x);
    f[NTC_NF + 3] = cos(6.2831853 * fr.y);
    f[NTC_NF + 4] = sin(3.1415927 * fr.x);
    f[NTC_NF + 5] = sin(3.1415927 * fr.y);
    f[NTC_NF + 6] = cos(3.1415927 * fr.x);
    f[NTC_NF + 7] = cos(3.1415927 * fr.y);
    for (int k = NTC_NF + 8; k < NTC_IN; k++) f[k] = 0.0;
}
