// SPDX-License-Identifier: GPL-3.0-or-later
// The Principled node's OpenPBR Fresnel pieces on the GPU (thin film over a dielectric or the F82 metal), for
// tests to compare with an exact numpy reference on the same queries.
import res;
import principled;

uniform StructuredBuffer<float4> q_a;    // cos_i, film thickness um, film IOR, base: eta3 (dielectric) or -1 (metal)
uniform StructuredBuffer<float4> q_lam;  // spectral: four wavelengths (nm); RGB: x < 0
uniform StructuredBuffer<float4> q_f0;   // metal F0 per lane (RGB + mean, or per wavelength)
uniform RWStructuredBuffer<float4> q_out;
uniform uint q_n;

[shader("compute")]
[numthreads(64, 1, 1)]
void tf_check(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= q_n) return;
    float4 a = q_a[tid.x];
    float4 lam = q_lam[tid.x];
    Closures c = {};
    c.tf_w = 1.0;
    c.tf_d = a.y * 1000.0;
    c.tf_ior = a.z;
    if (lam.x > 0.0) { c.spectral = 1; c.lam = lam; }
    if (a.w > 0.0)
    {
        q_out[tid.x] = tf_dielectric(c, a.x, a.w);
    }
    else
    {
        c.metal_f0 = q_f0[tid.x];
        c.metal_b = float4(0.0);
        q_out[tid.x] = tf_metal(c, a.x);
    }
}
