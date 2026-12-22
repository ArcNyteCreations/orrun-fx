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
