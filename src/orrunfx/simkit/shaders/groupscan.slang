// SPDX-License-Identifier: GPL-3.0-or-later
// Shared by scan.slang and sort.slang: a 256-thread group scan in groupshared memory (deterministic).
module groupscan;

public static const uint TILE = 256;
public static const uint SCAN_ITEMS = 4;
public static const uint SCAN_TILE = TILE * SCAN_ITEMS;

groupshared uint g_s[TILE];

// exclusive scan of one value per thread across the group (Hillis-Steele), returns the group total too
public uint group_scan(uint lid, uint v, out uint total)
{
    g_s[lid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint o = 1; o < TILE; o <<= 1)
    {
        uint add = lid >= o ? g_s[lid - o] : 0u;
        GroupMemoryBarrierWithGroupSync();
        g_s[lid] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint inc = g_s[lid];
    total = g_s[TILE - 1];
    GroupMemoryBarrierWithGroupSync();
    return inc - v;
}

