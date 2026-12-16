// SPDX-License-Identifier: GPL-3.0-or-later
// Deterministic scatter for the sims (replaces Warp's deterministic mode, which records every float atomic and
// replays it sorted). Two tools, both exact and order-independent on every GPU:
// - fixed-point sums: values scaled by 2^FRAC and added as 64-bit integers (integer addition is associative,
//   so any thread order gives the same bits), read back as float. Range +-2^(63-FRAC); a scale per buffer.
// - float min/max through integer atomics on order-preserving bits (no VK_EXT_shader_atomic_float2 needed).
module scatter;

// float <-> uint keeping order: unsigned compare of the keys = float compare (-0 < +0; NaN sorts above +inf)
public uint float_key(float f)
{
    uint b = asuint(f);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

public float key_float(uint k)
{
    return asfloat((k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k);
}

public void atomic_max_f(Atomic<uint>* p, float v) { p.max(float_key(v)); }
public void atomic_min_f(Atomic<uint>* p, float v) { p.min(float_key(v)); }

// Halves round up (floor(x + 0.5), exact in double): SPIR-V's Round leaves the 0.5 case to the device, and
// lavapipe broke ties differently on two Windows runners (the same frame summed to different bits).
public int64_t to_fixed(float v, float scale) { return int64_t(floor(double(v) * double(scale) + 0.5)); }
public float from_fixed(int64_t v, float scale) { return float(double(v) / double(scale)); }

public void atomic_add_fixed(Atomic<int64_t>* p, float v, float scale) { p.add(to_fixed(v, scale)); }
