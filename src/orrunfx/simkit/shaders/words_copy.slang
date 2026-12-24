// SPDX-License-Identifier: GPL-3.0-or-later
// One buffer copied into another, 32 bits at a time.
struct Push { uint* from; uint* to; uint n; uint pad; };
[[vk::push_constant]] ConstantBuffer<Push> pc;

[shader("compute")][numthreads(256, 1, 1)]
void words_copy(uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    uint t = (gid.y * 65535u + gid.x) * 256u + gi;
    if (t < pc.n) pc.to[t] = pc.from[t];
}
