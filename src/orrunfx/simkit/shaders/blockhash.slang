// SPDX-License-Identifier: GPL-3.0-or-later
// The sparse sims' block index: an open-addressing hash of 64-bit block keys (signed block coordinates, 21 bits an
// axis), linear probing, claimed on the GPU by whichever particle comes first. MPM (mpm.slang) and water (flip.slang)
// share it; each keeps its own table of slots beside the keys, because what a new block clears is its own. Entry
// order depends on thread order, so no result may depend on it. The gas keeps its host-built tile index (gas.slang).
module blockhash;

public static const uint64_t EMPTY_KEY = 0xFFFFFFFFFFFFFFFFull;
static const int KEY_BIAS = 1 << 20;

public uint64_t pack_block(int3 b)
{
    uint3 u = uint3(b + KEY_BIAS) & 0x1FFFFFu;
    return (uint64_t(u.x) << 42) | (uint64_t(u.y) << 21) | uint64_t(u.z);
}

public int3 unpack_block(uint64_t p)
{
    return int3(int(uint(p >> 42) & 0x1FFFFFu), int(uint(p >> 21) & 0x1FFFFFu), int(uint(p) & 0x1FFFFFu)) - KEY_BIAS;
}

public uint key_hash(uint64_t k)
{
    uint h = uint(k) * 0x9E3779B1u ^ uint(k >> 32) * 0x85EBCA77u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    return h ^ (h >> 12);
}

// entry of block b in a table of mask + 1 keys, -1 when it is not there (within `probes` entries)
public int find_key(uint64_t* keys, int mask, int probes, int3 b)
{
    uint64_t k = pack_block(b);
    uint e = key_hash(k) & uint(mask);
    for (int q = 0; q < probes; q++)
    {
        uint64_t c = keys[e];
        if (c == k) return int(e);
        if (c == EMPTY_KEY) return -1;
        e = (e + 1u) & uint(mask);
    }
    return -1;
}

// the same, putting the key in when it is missing; fresh: this thread put it there. -1: no room within `probes`
public int insert_key(uint64_t* keys, int mask, int probes, int3 b, out bool fresh)
{
    fresh = false;
    uint64_t k = pack_block(b);
    uint e = key_hash(k) & uint(mask);
    for (int q = 0; q < probes; q++)
    {
        uint64_t c = keys[e];
        if (c == k) return int(e);
        if (c == EMPTY_KEY)
        {
            uint64_t old = ((Atomic<uint64_t>*)(keys + e)).compareExchange(EMPTY_KEY, k);
            fresh = old == EMPTY_KEY;
            if (fresh || old == k) return int(e);
        }
        e = (e + 1u) & uint(mask);
    }
    return -1;
}
