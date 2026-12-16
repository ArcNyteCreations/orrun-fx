// SPDX-License-Identifier: GPL-3.0-or-later
// Dispatches past 65535 groups: Vulkan only guarantees maxComputeWorkGroupCount[0] = 65535, so Recording.dispatch
// (vkreplay.py) lays the groups out GRID_X wide and as many rows tall as needed. Kernels take their flat group or
// thread index from here, never from SV_DispatchThreadID.x alone; the last row can hold groups past the count,
// which the kernel's own bounds check skips.
module grid;

public static const uint GRID_X = 65535;

public uint group_flat(uint3 gid) { return gid.y * GRID_X + gid.x; }

public uint thread_flat(uint3 gid, uint3 lt, uint size) { return group_flat(gid) * size + lt.x; }
