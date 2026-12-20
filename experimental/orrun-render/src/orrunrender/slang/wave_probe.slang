// SPDX-License-Identifier: GPL-3.0-or-later
// Film v2 profiling (tools/slang/film_v2_profile.py): the bare cost of film's scene trace. Per pixel, `rays`
// rounds of a camera ray, a cosine bounce and a shadow ray through scene.slang's scene_query, nothing shaded, so
// the time is the trace alone (the ceiling a lean film kernel can reach on this GPU and scene).

import res;
import sampler;
import scene;

struct ProbeFrame
{
    float4 cam_pos;  // w: tan(fov / 2)
    float4 cam_right;
    float4 cam_up;
    float4 cam_fwd;
    float4 light;    // direction to the light
    int width;
    int height;
    int rounds;
    int seed;
};

uniform ConstantBuffer<ProbeFrame> g_probe;
uniform RWStructuredBuffer<float> g_probe_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void probe_main(uint3 tid: SV_DispatchThreadID)
{
    ProbeFrame f = g_probe;
    int pix = int(tid.y * 4096u + tid.x);
    if (pix >= f.width * f.height) return;
    uint rng = rand_init(uint(f.seed), uint(pix));
    float acc = 0.0;
    for (int k = 0; k < f.rounds; k++)
    {
        float sx = (float(pix % f.width) + randf(rng)) / float(f.width) * 2.0 - 1.0;
        float sy = 1.0 - (float(pix / f.width) + randf(rng)) / float(f.height) * 2.0;
        float th = f.cam_pos.w;
        float3 d = normalize(f.cam_fwd.xyz + f.cam_right.xyz * (sx * th) + f.cam_up.xyz * (sy * th));
        g_hair_skip = -1;
        Hit h = scene_query(f.cam_pos.xyz, d, 1.0e-4, 1.0e30, 0);
        if (h.kind == 0) continue;
        float3 x = f.cam_pos.xyz + d * h.t;
        float3 n = dot(h.normal, d) < 0.0 ? h.normal : -h.normal;
        float3 b = onb_cosine(n, randf(rng), randf(rng));
        Hit h2 = scene_query(x + n * 1.0e-4, b, 1.0e-4, 1.0e30, 0);
        Hit hs = scene_query(x + n * 1.0e-4, f.light.xyz, 1.0e-4, 1.0e30, 1);
        acc += h.t + (h2.kind != 0 ? 1.0 : 0.0) + (hs.kind != 0 ? 1.0 : 0.0);
    }
    g_probe_out[pix] = acc;
}
