// SPDX-License-Identifier: GPL-3.0-or-later
// The night sky in the Lit view: the final renderer's own (orrunrender/slang/night.slang), added to the world's sky.

import raster;
import night;

struct NightView {
    float4x4 inv_view_proj;
    float px;  // radians a pixel
    float3 pad;
    NightRes sky;
};
ParameterBlock<NightView> N;

[shader("vertex")] BgOut night_vs(uint vid : SV_VertexID) { return full_vert(vid, 0.0); }

[shader("fragment")]
float4 night_fs(BgOut i) : SV_Target0 {
    float2 ndc = i.uv * 2.0 - 1.0;
    float4 a = mul(N.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 b = mul(N.inv_view_proj, float4(ndc, 1.0, 1.0));
    return float4(night_rgb(N.sky, normalize(b.xyz / b.w - a.xyz / a.w), N.px), 1.0);
}
