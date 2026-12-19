# Brick edits and undo (Rust brick core, phase 3)

Edits, sculpt and CSG on the unified field's brick stores (`orrunfx.unified`, [BRICK_LAYOUT.md](BRICK_LAYOUT.md)),
done on the bricks an edit reaches, with copy-on-write generations so undo, saves and the GPU all share the pages
that did not change. Decided in the stack review (project files `judges/2026-12-15/stack/APP_IMPACT.md` row 4):
undo used to be a JSON snapshot with no brick data (`core/commands.py` `_Snap`), so without this a brick edit
would be silently not undoable.

## Generations

A **generation** (`orrunfx_core.BrickGen`, numpy twin `orrunfx.unified.gen.BrickGen`, same bits; `gen.new_gen`
picks one) is one immutable version of a store's shape:

- the store's grid (origin, cell, band, levels, dense top `top0`/`top`, lipschitz, edge angle);
- per level, a **page table**: the sorted list of chunks, a chunk holding the bricks whose Morton key shares
  `key >> 9` (an 8^3-brick block), as sorted keys and one **page** per brick;
- a page is the brick's 512 u8 distances, then at level 0 its sharp-edge records (u16 local cell + the 10 plane
  bytes of `L0.edge_planes`).

Pages and chunks are immutable and ref-counted (`Arc` in Rust, plain references in the twin). An edit **forks
the page table**: the new generation copies the chunk list (pointers), rebuilds only the chunks that hold a brick
it changed, and inside them shares every page it did not change. Nothing is written in place, so a generation can
be held by the undo stack, a save in progress and the GPU uploader at once.

The chunking is canonical (by key, never by history), which gives a cheap **content hash**: sha256 over the grid
header and, per level, each chunk's id and digest (the sha256 of the chunk's bytes, computed once). The same
bricks give the same hash however they were made.

Tile channels, custom channels, layers and instances are not part of a generation (phase 3 edits shape only;
`gen.to_store` gives a `BrickStore` with the shape and sharp edges). An edited level-0 brick drops its sharp-edge
records; the edit's own edges are not found again yet.

## Edits

`BrickGen.edit(brush, op, blend, strength) -> (BrickGen, dirty)`: one kernel for CSG and sculpt.

- **Brushes** are analytic and evaluated in f64 with the same arithmetic in Rust and numpy: sphere, box (with
  rounding), capsule. A sculpt dab weighs its strength by `s(1 - r / radius)`, `s` the smoothstep polynomial,
  `r` the distance to the sphere's centre or the capsule's segment.
- **Ops**: union, subtract, intersect (hard, or smooth with a blend radius, `_smin` as edit layers use), offset (a
  displacement added to the distance: the sculpt dab; positive strength builds up).
- **Old values** are the store's own reads (`BrickStore._corner_values`: the brick's u8, else the coarser level
  trilinearly), so a brick an edit creates starts from what the store said there.
- **Reach**: at level l, bricks within the brush's box padded by the band (plus the blend); intersect reaches
  everything. The compiled kernel finds them chunk by chunk, so a dab costs the bricks it touches, not the store.
- **Structure** (the layout's invariant: every brick below the top has its parent): levels are edited top down; a
  new brick is a child of a brick present one level up after the edit; a brick is kept when a corner is within
  `keep` cells of the surface (the build's rule); a brick whose parent was removed goes with it. A dense top grid
  grows to hold a union or a dab beyond it (new top bricks read the old grid's clamped values).
- **Dirty list**: per level, the Morton keys of bricks changed, added and removed, plus the new top grid. This is
  the renderer's update: the API stays **bytes + dirty list + generation** (SlangPy owns the device; nothing of
  Vulkan crosses the PyO3 line). `BrickGen.level(l)` hands (coords, sdf) for a first upload or a rebuild after a
  lost device: the generation in Rust is the brick data the GPU rebuilds from.

Measured (4-CPU cloud box, compiled): a dab on the hard reference object is 1.0 ms at 512 cells (17k bricks) and
1.9 ms at 1024 cells (63k bricks); 16 dabs at 256 cells 18 ms against the twin's 154 ms.

## Brick objects and undo

A scene holds **brick objects** (`Scene.bricks`: `{"name", "store": "sha256:<hex>"}`), driven by the `bricks`
commands (MCP group `bricks`): `bricks_from_field` bakes a field node, `brick_edit` (CSG or one dab),
`brick_stroke` (dabs along a polyline), `brick_info`, `list_bricks`, `remove_bricks`. Each change is one undo step.
`Engine.brick_gen(name)` is the live generation for Python callers (viewport, renderer).

- `_Snap.gens` keeps the generations its scene uses, so Undo gives back the exact pages without replaying.
- **Undo memory** is what the history costs beyond the live scene: each generation is charged once, to the
  oldest step holding it, for the pages it holds that neither the generation before it nor the next different
  one holds (`BrickGen.bytes_alone`, by identity, so both twins give the same number), and nothing while the live
  scene holds it too. A dab that touched 40 bricks costs about 40 x 512 B plus its chunks' entries, not the store.
- Generations no step and not the live scene use are dropped (`Engine._prune_gens`), and their pages with them.

M3's sculpt layers store strokes and replay them (the owner-approved design); that stays. Sculpt mode now writes
into brick generations (the cached result of a replay, kept by undo and saves): docs/SCULPT_MODE.md "On bricks".

## On disk

Scene format 9 adds `bricks`. The stores are saved beside the scene in `<scene>.bricks/`
(`unified/genstore.py`):

- `<hex>.json`: a manifest per store, named by its hash: the grid and, per level, each chunk's id and sha256
  (version 2 adds each chunk's brick count, bytes, box and nearest distance, for out-of-core readers:
  [COMPOSITION.md](COMPOSITION.md));
- `chunks/<sha256>`: each chunk's bytes, written once and shared by every store and every later save.

A save after a stroke writes the chunks the stroke changed and one manifest (32 dabs on the 1024-cell object:
25 chunks, 10 ms), then removes stores neither the file nor its kept older versions use. Loading checks every
chunk against its name and the store against its hash: a missing or damaged store refuses the scene with the
object's name and the reason. The autosave writes its stores beside the recovery file on its writer thread, and
`Engine.recover` reads them back. Older files have no brick objects (migration 8 -> 9);
`tests/data/scenes/format8-field-views.orrun` keeps one opening.

## Tests

`tests/unified/test_brick_gen.py` (shapes against analytic CSG, sculpt height, sharing, hashes, the chunk store,
compiled against twin on seven edits), `tests/core/test_brick_objects.py` (undo and redo, refusals, undo memory,
save and load, older versions, crash recovery, format 8), `tests/core/test_native_twins.py` (`BrickGen`).

## Cost (agent hours)

| Step | Estimate | Spent |
|---|---|---|
| Design (this page) | 0.5 | 0.5 |
| Rust `BrickGen` + edit kernel + hash, numpy twin, twin tests | 5-6 | 4 |
| Undo (`_Snap.gens`, memory accounting) + engine commands | 2-3 | 2 |
| Scene format 9 + chunk store + old scene | 2 | 1.5 |
| Bench, docs, review | 2 | 1 |

Next: brick objects in the viewport and renderer through
`level(l)` + dirty lists, sharp edges found again for edited bricks, tiles carried through edits.
