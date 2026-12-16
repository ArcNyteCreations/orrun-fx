// SPDX-License-Identifier: GPL-3.0-or-later
// Warp's random numbers (warp/native/rand.h, Apache-2.0, NVIDIA) in Slang, so ported sims draw the same numbers:
// the PCG hash of Jarzynski and Olano (JCGT 2020). The integer functions and randf are bit-exact with Warp on
// every device; the float range forms round like Warp's CPU build (no fused multiply-add: ``precise``).
module rand;

public uint rand_pcg(uint state)
{
    uint b = state * 747796405u + 2891336453u;
    uint c = ((b >> ((b >> 28u) + 4u)) ^ b) * 277803737u;
    return (c >> 22u) ^ c;
}

public uint rand_init(int seed) { return rand_pcg(uint(seed)); }
public uint rand_init(int seed, int offset) { return rand_pcg(uint(seed) + rand_pcg(uint(offset))); }
public uint rand_init(uint seed, int offset) { return rand_pcg(seed + rand_pcg(uint(offset))); }

public int randi(inout uint state) { state = rand_pcg(state); return int(state); }
public int randi(inout uint state, int lo, int hi) { state = rand_pcg(state); return int(state % uint(hi - lo)) + lo; }
public uint randu(inout uint state) { state = rand_pcg(state); return state; }

public float randf(inout uint state)
{
    state = rand_pcg(state);
    return float(state >> 8) * (1.0 / 16777216.0);
}

public float randf(inout uint state, float lo, float hi)
{
    precise float r = (hi - lo) * randf(state);
    precise float v = r + lo;
    return v;
}

public float4 sample_unit_hypercube(inout uint state)
{
    float a = randf(state) - 0.5;
    float b = randf(state) - 0.5;
    float c = randf(state) - 0.5;
    float d = randf(state) - 0.5;
    return float4(a, b, c, d);
}
