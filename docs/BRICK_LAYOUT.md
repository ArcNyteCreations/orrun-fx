# Brick layout: one index for every reader

The unified field's brick stores (U1, `orrunfx.unified.bricks`, saved as `orrunfx.stream/1` folders of kind
"bricks") are read by four codes: numpy (`bricks.py`), Rust (`native/orrunfx-core/src/bricks.rs`), Slang (Orrastra
Render, `slang/field.slang`) and GLSL (the viewport). Until now each looked bricks up its own way: binary search over
the sorted Morton keys, once per level, and a dense per-level index texture in the viewport. This page is the
one runtime layout they all use instead. The file format doesn't change: the index is built from a store's
level coords and edge cells when it is loaded (a few milliseconds; `layout.index`).

Reference readers, each checked against `tests/data/unified/brick-layout/expected.npz`
(`tests/unified/test_brick_layout.py`):

| Reader | Where |
|---|---|
| numpy | `orrunfx.unified.layout` (`BrickIndex.find`, `edge_record`; built by the Rust core) |
| Rust | `native/orrunfx-core/src/bricks.rs` (`index`, `Index::find`, `Index::edge_record`) |
| Slang | `experimental/orrun-render/src/orrunrender/slang/field.slang` (`ix_find`, `ix_edge_record`) |
| GLSL | to do in the viewport (the code below; check it against the same vectors) |

## Arrays

`NONE = 0xFFFFFFFF`. All u32, little-endian. `L` levels, level 0 finest; each level's bricks are the store's
rows in Morton order (`L{l}.coord`, `L{l}.sdf`).

| Array | Shape | Meaning |
|---|---|---|
| `top0`, `dims` | 3 ints each | the top level's brick grid: bricks `top0 .. top0 + dims - 1`. A dense-top store uses `meta.top0`/`meta.top`; a sparse store (an edit layer) the bounding box of its top-level bricks. |
| `top` | `dims.x * dims.y * dims.z` | row of top-level brick `top0 + (x, y, z)` at `(z * dims.y + y) * dims.x + x`, or NONE |
| `child[l]`, l >= 1 | (n_l, 8) | rows at level `l - 1` of brick r's children: child `k = dx | dy << 1 | dz << 2` is brick `2 * coord + (dx, dy, dz)`; NONE where absent |
| `edge_slot` | n_0 | NONE, or the level-0 brick's slot in the two arrays below |
| `edge_bits` | (slots, 16) | 512-bit mask: bit `j` (word `j >> 5`, bit `j & 31`) set when cell `j = z*64 + y*8 + x` has a sharp-edge record |
| `edge_first` | slots | the row in `L0.edge_cell` / `L0.edge_planes` of the slot's first record |

**Invariant:** every brick below the top level has its parent stored. The build keeps only children of kept
bricks, `_levels_from_coords` builds parents from children, and both index builders refuse a store that breaks
it. So a missing brick at level l means its whole region holds no surface at level l (one sign throughout, which
U2's views and the apron rely on), and the walk tells you the finest level that does have data there.

Memory: 13 B per level-0 brick on the hard reference object (child tables are 32 B per brick above level 0,
about a quarter of level 0's count; 4 B of slot per level-0 brick, 68 B per brick with edges).

## Walk

```
// (row or NONE, level the walk ended at; L when past the top grid)
find(level, c):                       // c = brick coords at `level`
    t = L - 1
    r = (c >> (t - level)) - top0
    if any(r < 0) or any(r >= dims): return (NONE, L)
    row = top[(r.z * dims.y + r.y) * dims.x + r.x]
    if row == NONE: return (NONE, L)
    at = t
    for m = t down to level + 1:
        s = m - 1 - level
        k = ((c.x >> s) & 1) | ((c.y >> s) & 1) << 1 | ((c.z >> s) & 1) << 2
        nxt = child[m][row][k]
        if nxt == NONE: return (NONE, at)
        row = nxt; at = m - 1
    return (row, at)

edge_record(b, j):                    // level-0 row b, local cell j
    s = edge_slot[b]; if s == NONE: return NONE
    w = edge_bits[s]
    if not (w[j >> 5] >> (j & 31)) & 1: return NONE
    return edge_first[s] + popcount(w[0 .. (j >> 5) - 1]) + popcount(w[j >> 5] & ((1 << (j & 31)) - 1))
```

A corner read (`BrickStore._corner_values`): clamp to the top grid at a dense top level, find its brick, read
`sdf[row][z*64 + y*8 + x]`; when absent, read the next coarser level trilinearly at that corner's position (the
`at` level is where data exists). A brick's +1 corners come from its neighbours this way; `apron(level)` packs
each brick's 9^3 corners with them filled in (the Rust core does this 20x faster than numpy).

On the GPU, pack every store's arrays into shared buffers with per-store bases (`child_base[l]` for each level's
rows in one stacked child buffer, as the Slang renderer's `page_table` does) and add the store's level row base to `row`.

**Streaming (paging after rc.1; the hooks are in the files now, [COMPOSITION.md](COMPOSITION.md) "Out-of-core
hooks"):** rows stay the store's rows; a resident table maps a row to a slot in a GPU brick pool, with NONE meaning
"not resident yet, read the coarser level and ask for it". The coarsest level is always resident. A reader picks
what to page from the brick manifest (version 2) alone: per chunk (the bricks sharing `key >> 9`) its brick count,
bytes, brick box `[lo, hi)` at its level and `near` (the smallest `|q - 127.5|`; 0 means it holds the surface),
through `genstore.open_index`, and reads a chunk with `read_chunk` when it is asked for.

## GLSL

```glsl
const uint NONE = 0xFFFFFFFFu;
// top, child (stacked, 8 per row), edge_slot, edge_bits (16 per slot), edge_first as usamplerBuffer or SSBOs
ivec2 ix_find(int level, ivec3 c) {
    int t = uLevels - 1;
    ivec3 r = (c >> (t - level)) - uTop0;
    if (any(lessThan(r, ivec3(0))) || any(greaterThanEqual(r, uDims))) return ivec2(-1, uLevels);
    uint row = texelFetch(uTop, (r.z * uDims.y + r.y) * uDims.x + r.x).r;
    if (row == NONE) return ivec2(-1, uLevels);
    int at = t;
    for (int m = t; m > level; --m) {
        int s = m - 1 - level;
        int k = ((c.x >> s) & 1) | (((c.y >> s) & 1) << 1) | (((c.z >> s) & 1) << 2);
        uint nxt = texelFetch(uChild, (uChildBase[m] + int(row)) * 8 + k).r;
        if (nxt == NONE) return ivec2(-1, at);
        row = nxt; at = m - 1;
    }
    return ivec2(int(row), at);
}
int ix_edge_record(int b, int j) {
    uint s = texelFetch(uEdgeSlot, b).r;
    if (s == NONE) return -1;
    uint w = texelFetch(uEdgeBits, int(s) * 16 + (j >> 5)).r;
    if (((w >> uint(j & 31)) & 1u) == 0u) return -1;
    int below = bitCount(w & ((1u << uint(j & 31)) - 1u));
    for (int q = 0; q < (j >> 5); ++q) below += bitCount(texelFetch(uEdgeBits, int(s) * 16 + q).r);
    return int(texelFetch(uEdgeFirst, int(s)).r) + below;
}
```

## Changing the layout

Change all four readers in one PR, regenerate the vectors (`python -m orrunfx.unified.layout
tests/data/unified/brick-layout`), and tell the viewport and renderer threads. The file format (`stream/1`
kind "bricks") has its own version and its own golden store (`tests/data/unified/golden-bricks`).
