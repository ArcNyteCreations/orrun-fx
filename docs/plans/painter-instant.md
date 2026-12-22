# Painter: whole-object changes show at once

**Goal.** A fill, filter, smart or library material, or a layer setting shows in Rendered in under a second at any detail,
then sharpens by itself. Arc: "10 seconds for a fill is way too slow". Follows `painter-whole-cook.md`.

**Why this way.** At 8 texels a tile the same changes take a sixteenth of the texels. Making the fine cook itself twice as
fast would still leave 6 s of waiting, so the wait goes behind the picture instead.

## What changes
1. **A quick cook.** When a change needs a whole cook of a finely painted object (16 or 32 texels a tile), the stack is first
   evaluated at 8 on the very same tiles. It keeps its own per-layer results, so it plays only new strokes.
2. **Rendered takes it in place.** The renderer keeps room for 8-texel tiles beside the fine ones and points the object at
   them; the fine tiles are switched back in the same way. No new renderer, and tiles are decoded off the window's thread.
3. **The fine cook gives way.** Between batches it lets a newer change's quick cook run. It goes on when the newer change is
   only brush strokes (they are patched in after), and stops for anything else.
4. **Only the view sees the quick result.** Exports, saves, scripts and the node's own value are always the fine one.

Out of scope: how paint looks, tiles of different sizes on one object, a faster fine cook (its neighbour search in Rust is
the next step there), and the new renderer a change of detail needs.

## Gates
| Gate | Measured |
|---|---|
| Q1 at once | RTX 4090, housing at 32 texels a tile, by code mode: fill, smart material, library material, filter and a filter's value each show in Rendered in under 1 s (aim: median under 0.5 s) |
| Q2 no freeze | The window never stops over 0.1 s for the quick or the fine picture |
| Q3 same end | The fine paint is byte for byte what a cook without the quick one gives, also after a stroke or another change made part way |
| Q4 gives way | A second change made during the fine cook shows in under 1 s; strokes do not start the fine cook over |
| Q5 view only | An export or a script's read right after a change gets the fine paint |
| Q6 strokes | The gates L1 and L3 of `painter-2.md` still hold |

## As built
- `paint/quick.py` holds the quick cook and the giving way; `engine.quick_field` gives the view its picture; the geometry thread
  runs it as its own job, also half way through a fine cook. After a second with nothing to do the app lays the strokes down on
  the coarse tiles, so the next change plays only itself.
- A stroke made during a fine cook used to hold the window until the cook ended (the engine's geometry lock); status now cooks
  on a copy of the cache, as the previews do.
- Rendered passes a quick picture over when it can't take it in place (the old picture stays until the fine paint). The still
  view's film preview waits for the fine paint too.
- Render Image cooks the fine paint first, on the window's thread (it holds for as long as that takes), and says so when that
  fails. Pressed in the moment before the quick picture shows, it still renders what is on screen: the paint before the change.
- A change of detail still makes a new renderer.
