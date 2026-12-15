# Brick edits and undo (Rust brick core, phase 3)

Edits, sculpt and CSG on the unified field's brick stores (`orrunfx.unified`, [BRICK_LAYOUT.md](BRICK_LAYOUT.md)),
done on the bricks an edit dirties, with copy-on-write generations so undo, the node cache and the GPU all share
the pages that did not change. Decided in the stack review (project files `judges/2026-12-15/stack/APP_IMPACT.md`
row 4): undo today is a JSON snapshot with no brick data (`core/commands.py` `_Snap`), so without this a brick edit
would be silently not undoable.

## Generations

A **generation** (`orrunfx_core.BrickGen`, numpy twin `orrunfx.unified.gen.BrickGen`) is one immutable version of
a store's shape:

- the store's grid (origin, cell, band, levels, dense top `top0`/`top`, lipschitz, edge angle);
- per level, a **page table**: the sorted list of chunks, a chunk holding the bricks whose Morton key shares
  `key >> 9` (an 8^3-brick block), as sorted keys and one **page** per brick;
- a page is the brick's 512 u8 distances, then at level 0 its sharp-edge records (2 B local cell + 10 B planes,
  as `L0.edge_cell` / `L0.edge_planes`).

Pages and chunks are immutable and ref-counted (`Arc` in Rust, plain references in the twin). An edit **forks
the page table**: the new generation copies the chunk list (pointers), rebuilds only the chunks that hold a dirty
brick, and inside them shares every page it did not change. Nothing is ever written in place, so a generation
can be held by the undo stack, the node cache, a save in progress and the GPU uploader at once.

The chunking is canonical (by key, never by history), which gives a cheap **content hash**: sha256 over the grid
header and, per level, each chunk's id and digest (the chunk digest is sha256 of its keys and pages, computed
once when the chunk is made). Two generations with the same bricks have the same hash however they were made.

Tile channels, custom channels, layers and instances are not part of a generation: they stay on the store an edit
started from (phase 3 edits shape only). An edited level-0 brick drops its sharp-edge records (the edit's own
edges are not found again yet).

## Edits on dirty bricks

`BrickGen.edit(brush, op, ...) -> (BrickGen, Dirty)`: one kernel for CSG and sculpt, on the bricks inside the
brush's reach at every level. The old value at a corner is the store's own read (`BrickStore._corner_values`:
the brick's u8, else the coarser level trilinearly), so a brick the edit creates starts from what the store
already said there.

- **Brushes** are analytic and evaluated in f64 the same way in Rust and numpy (same bits): sphere, box (with
  rounding), capsule (a stroke segment). Sculpt dabs use the sphere's falloff: `strength * s(1 - r / radius)`
  with `s` the smoothstep polynomial.
- **Ops**: union, subtract, intersect (hard, or smooth with a radius, `_smin` as edit layers do), and offset (a
  signed displacement added to the distance: the sculpt dab; negative builds up).
- **Structure rules** (the layout's invariant, every brick below the top has its parent): levels are edited top
  down; a candidate brick at level l is a child of a brick present at l + 1 after the edit, inside the reach; it
  is kept when a corner is within `keep` cells of the surface (the build's rule); a brick whose parent was
  dropped goes with it. A dense top level grows its box to hold the edit (new top bricks read the old grid's
  clamped values first).
- **Dirty list**: per level, the Morton keys of bricks changed, added and removed. This is the GPU's update: the
  API to the renderer stays **bytes + dirty list + generation** (SlangPy owns the device; no Vulkan handles cross
  the PyO3 line). `BrickGen.level(l)` hands the full (coords, sdf) arrays for a first upload, or for a rebuild
  after a driver crash: the Rust generation is the source of truth the GPU rebuilds from.

`BrickGen.rebuild(program, boxes)` is the procedural twin: when a field changes inside known boxes (a moved CSG
primitive's old and new boxes), it resamples the field program at the bricks inside them through the build's own
rules and shares every other page. The result is the bits a full `brick_build` of the new program gives.

## Undo

- `_Snap` keeps a reference to every generation its scene uses (`_Snap.gens`), so undoing a brick edit restores
  the exact pages without replaying anything.
- **Undo memory** counts, per step, the bytes of pages and chunks that step's generations hold and no other
  step's do (`BrickGen.bytes_alone(others)`: identity of pages, not refcounts, so both twins give the same
  number). A sculpt dab that touched 40 bricks costs about 40 x 512 B plus its rebuilt chunks, not the store.
- When the oldest step is dropped, its pages are freed by reference counting as soon as nothing else holds them.

M3's sculpt layers store strokes and replay them (owner-approved design): that stays. A generation is the cached
result of a replay, so undo and reopening skip the replay; the strokes remain the source of truth.

## Scenes

Scene format 9: `bricks` (`{hash: {"name", "bytes"}}`) lists the stores a scene references by content hash; any
node parameter or object that holds a store holds its `sha256:<hex>`. The stores are saved next to the scene in
`<scene>.bricks/<hex>/` (`stream/1` kind "bricks", one folder per hash, written once and shared by later saves).
A store is never inlined in the scene JSON. Older files have no stores (migration 8 -> 9 adds an empty table);
`tests/data/scenes/format8-*.orrun` keeps one opening.

## Cost (agent hours)

| Step | Hours |
|---|---|
| Design (this page) | 0.5 |
| Rust `BrickGen` + edit kernel + hash, numpy twin, twin tests | 5-6 |
| `rebuild` on boxes (shared build rules) | 2 |
| Undo (`_Snap.gens`, memory accounting) + engine commands | 2-3 |
| Scene format 9 + sidecar save/load + old scene | 2 |
| Bench, docs, review | 2 |
