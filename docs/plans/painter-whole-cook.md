# Painter: fast whole-object changes

**Goal.** A fill, a filter, a smart or library material, or a layer setting on a finely painted object shows in Rendered
in seconds, not a minute, and fits in a 16 GB PC. Follows `painter-2.md`, which made brush strokes fast.

**Now** (RTX 4090, the housing at 32 texels a tile, run 51028147225): fill and rivets 56 s, dirt and hue 34 s, library
rust 68 s, changing the detail 50 s. The same fill runs a 15 GB machine out of memory.

**Why.** Every step makes arrays for all texels at once (tens of millions, mostly 64-bit floats), once per layer, also for
strokes that touch a handful of tiles.

## What changes
1. **Whole cooks run in batches of tiles.** The stack is evaluated, stored and encoded batch by batch through the code a
   brush stroke's cook uses (`TileSamples`), so a layer costs only the batches it reaches.
2. **What a layer kept between cooks is filled in per batch**, so strokes after a whole cook stay as fast as now.
3. **Filters that read past a texel** (blur, sharpen, warp) and brushes that move paint need everything under them: that
   part stays whole.
4. Whatever the Obelisk profile (`tests/app/paint_profile.py`) shows is left at the top.

Out of scope: tiles of different sizes on one object, new tools, other changes to how paint looks.

## Gates
| Gate | Measured |
|---|---|
| W1 same paint | Every tile block byte for byte the same as the whole evaluation gives, for stacks of fills, masks, generators, strokes, erasers, folders, images, library materials and filters |
| W2 fast | On the RTX 4090 at 32 texels a tile, each of the four changes above under 10 s to the live Rendered view |
| W3 fits | Peak memory of the fill at 32 at most half of today's |
| W4 strokes | The gates L1 and L3 of `painter-2.md` still hold |

## As built
Timed on the RTX 4090 with the housing at 32 texels a tile, through code mode, to the live Rendered view (runs 51115689266
and 51115705441).

| Step | Before | Now |
|---|---|---|
| Fill and rivets (two changes) | 56 s | 22.2 s |
| Dirt and hue (two changes) | 34 s | 13.4 s |
| Library rust | 68 s | 13.2 s |
| Detail 8 to 32 | 50 s | 19.0 to 21.4 s |

One change at a time: smart material 7.7 s, filter 11.7 s, a filter's value 11.2 s, fill 12.7 s, library material 12.7 s.

| Gate | Result |
|---|---|
| W1 same paint | Pass: 80 random stacks, and 60 more with smudge, soften and clone, give the same bytes as the whole evaluation; `tests/paint/test_paint_batches.py` keeps it so |
| W2 under 10 s | **Missed**: only a smart material is under 10 s |
| W3 memory | Pass: a region fill of 4.7 million texels peaks at 4.1 GB, 42% of the 9.8 GB before |
| W4 strokes | L1 passes: median 0.27 to 0.32 s at 8 texels, 0.35 to 0.41 s at 32, worst 0.79 s. L3 (no stop over 0.1 s) passed at 0.075 s in the shots run, but one stop of 0.137 s showed in the profiling run, which samples the app as it goes |

**What is left of the time.** The region fill's neighbour search (5 to 6 s), and waiting: the window's thread keeps
redrawing and holds Python's lock, so each small numpy step of a cook can wait for it. Fewer, bigger steps or one native
call helps; `triplanar_read` in the Rust core is the first such call. Next would be the neighbour search in Rust.

**Also changed.**
- Smudge, soften and clone cook in batches too, unless they cover most of the object. Blur, sharpen and warp cook whole.
- Changing the detail keeps the bricks and lays out only the tiles again.
- `ps_stack` read one instruction past the end of its list. lavapipe crashed on it when the list filled a memory page
  exactly (32 instructions); the bug was there before this work, and looks like issue 530.
