# Scene composition: layers, references, payloads, overrides and time

Scene format 13. One shot can be split across files the way studio pipelines split it: a layout file, an animation
file and a lighting file stacked as **layers**, props brought in by **reference**, big set pieces brought in as
**payloads** that load only when wanted, and each file holding only its own **overrides**. The model is OpenUSD's
(we take its rules, not its code), so the same files map one to one onto a USD layer stack.

Decided 2026-12-18 (rc.1 blocker, judge round `judges/2026-12-18/roadmap`): the USD core subset now, layers,
references, payloads, sparse overrides and time samples. Variants, inherits, specializes and relocates are left
for later: each is a new key, added by a normal format migration, and breaks no file written now.

Code: `scene/compose.py` (merge, diff, composing a stack; plain data), `scene/compose_commands.py` (commands, MCP
group `compose`), `scene/usd_layers.py` (USD export), `unified/genstore.py` (brick manifest summaries).

## The rules

- A scene file with a `compose` block is a **layer**:

  ```json
  {"format": {"name": "orrun-scene", "version": 13},
   "compose": {"sublayers": ["anim.orrun", "layout.orrun"],
               "references": [{"name": "crate1", "asset": "props/crate.orrun", "translate": [2, 0, 0]},
                              {"name": "town", "asset": "sets/town.orrun", "payload": true, "loaded": false}]},
   "graph": {"nodes": {"crate1:crate": {"params": {"density": 900.0}}, "old_lamp": {"$delete": true}}}}
  ```

  Paths are relative to the file that names them.
- **Strength**, strongest first (USD's LIVRPS for the arcs we have): the file's own opinions, then its sublayers
  in the order listed (each composed the same way, recursively), then its references, then its payloads.
- **What composes:** the parts of a scene that are not cooked: the node graph (the source of truth for every
  object), brick objects, settings, render settings, markers and the node layout. Object lists are the graph's
  cooked result. Parts that live in the scene itself and not in the graph (garments, straps and the other cloth
  kinds, modeled breakables, their coupling rules) do not compose yet: a layer file writes its own whole and
  they come only from the file that is opened.
- **Merging:** dicts merge key by key (so a node override can change one parameter), named lists merge by their
  key (brick objects by `name`, markers by `frame` and `name`, wires by both ends, network boxes and notes by
  `id`), anything else is replaced whole. `{"$delete": true}` deletes (USD: `active = false`).
- **Opinions are sparse:** saving a composed scene writes only what differs from its arcs, so a lighter's file
  holds the lights they changed and nothing else, and changes to the layers underneath come through on the next
  open.
- **Saving against what was opened:** saving diffs the scene against the layers as they were when it was opened
  (or when its arcs last changed), so a layer someone changed in the meantime is not written back as an override;
  its change shows on the next open. If a layer can't be read when saving, the file is written whole (marked
  `"flat": true`), so no work is lost.
- **Orphans:** an override or a delete whose target is gone (a payload unloaded, a reference removed, the referenced file
  changed) is kept, shown by `describe_composition`, and written back on save. It applies again when its target
  comes back, as an `over` without a `def` does in USD.
- **A file loop** (a layer stacking itself, directly or not) and a **missing layer** are refused with the file
  names, never half read.
- **A plain scene's defaults are not opinions:** when a scene gets its first arc, settings it never changed do not
  shadow the layer's.

## References and payloads

A reference brings another scene file in under a name. Its nodes, subnets, network boxes and brick objects are
named `<reference>:<their name>` (two references of one prop are two objects); expressions that read its own
nodes (`ch("crate.position.z")`) are pointed at the renamed nodes. Solver and Output nodes keep their names, so
the referenced objects join the scene's solvers instead of bringing their own; the tank is the scene's too
(one tank per scene). A reference brings nodes, not the other file's view state (its display flag).

`translate` [x, y, z] and `scale` (0.01 to 100) move the reference as one: the composer puts a Transform node on
every wire that carries its objects to a solver (`<reference>::place<n>`; `::` never comes from renaming a
referenced node). Overriding those nodes in the scene is allowed like any override; one goes with the last
thing it moved when that is deleted or unwired. Brick objects in a reference keep their own place for now (they move with an instance
transform once the renderer reads one; see "What's next").

A **payload** is a reference with `"payload": true`: `set_reference(name, loaded=False)` drops what it brings
(and its brick stores are not read), `loaded=True` brings it back with the scene's overrides. This is the scene
level hook for big sets; the brick level hooks are below.

## Time

- **Time samples** follow USD: a value or `[[frame, value], ...]`, sorted, frames unique. A reference's
  `translate` and `scale` may be sampled; the Transform nodes get linear keys at those frames.
- **Brick store sequences:** a brick object may hold `frames: [[frame, "sha256:<hex>"], ...]`, the store it shows
  from each frame on (held until the next sample, USD's held interpolation); `store` is always the first
  frame's store, and an edit or sculpt stroke changes that one (bake again to change the others). `bake_brick_frames(node, name, start, end, step, resolution)` bakes an
  animated field into one; frames that come out the same share one store, and all frames share their unchanged
  chunks on disk through the content hash. `Engine.brick_gen_at(name, frame)` is what the viewport and renderer
  read.
- Motion blur's shutter belongs to the render settings and comes with that work, as its own format step.

## Commands (MCP group `compose`)

`describe_composition`, `add_sublayer(path, index)`, `remove_sublayer(path)`, `add_reference(name, asset, payload,
translate, scale)`, `set_reference(name, translate, scale, loaded)`, `remove_reference(name)`,
`set_brick_frames(name, frames)`, `bake_brick_frames(...)`, `export_usd_layers(folder)`. Each change is one undo
step. While the app holds a composed scene its `compose` block has absolute paths and `"flat": true` (undo steps,
the autosave and `describe_scene` hold the composed result); saving writes paths relative to the saved file.

## USD mapping

`export_usd_layers(folder)` writes each Orrun layer file as one `.usda` with the same arcs, and the result composes
in any USD tool the way the scene composes here (checked with OpenUSD in `tests/core/test_composition.py`).

| Orrun | USD |
|---|---|
| layer file | layer (`.usda`), `defaultPrim` `/World`, Z up, metres, `timeCodesPerSecond` = scene fps |
| `sublayers` | `subLayers`, same order (strongest first) |
| reference / payload `name` | `/World/<name>` with `references` / `payloads` to the other file's `/World` |
| reference `translate` / `scale` (samples) | `xformOp:translate` / `xformOp:scale` (timeSamples) |
| node made in this layer / changed / `$delete` | `def` / `over` / `active = false` prim at `/World/<id>`; `ref:id` -> `/World/ref/id` |
| node parameter, keyframes, expression | `orrun:params:<name>` (keys -> timeSamples), `orrun:expr:<name>` |
| node type and version | `customData` `orrun:type`, `orrun:version` |
| wires | `customData` `orrun:links` on `/World` (JSON) |
| brick object, `frames` | prim with `asset orrun:store` (the store's manifest), timeSamples for a sequence |
| unloaded payload | open the stage with `LoadNone` |

The mapping is for interchange and for reading Orrun shots in USD tools. Not yet: UsdVol/NanoVDB export of brick
stores as SDF volumes, reading USD layers back as Orrun layers, and Orrun's merging of shared solver nodes (in USD
each reference keeps its own copy).

## Out-of-core hooks

The brick store files are frozen at rc.1, so the hooks a paging reader needs are in them now (paging itself comes
after rc.1, once the town bench measures the need; [BRICK_LAYOUT.md](BRICK_LAYOUT.md) "Streaming"):

- **Manifest version 2** (`<scene>.bricks/<hex>.json`, `orrunfx-brick-store`): each chunk entry is
  `[id, sha256, bricks, bytes, lo, hi, near]`: its brick count, its size on disk, the box of its bricks in level
  brick coordinates `[lo, hi)` and `near`, the smallest `|q - 127.5|` of its distance codes rounded down (0: the
  surface is in it; 127: every cell is a full band away). The content hash is unchanged (it covers the grid and
  chunk digests, not the manifest), and version 1 manifests still open.
- **`genstore.open_index(folder, hash)`** reads a manifest without its chunks: per level, each chunk's entry,
  `box(level, i)` in world units, `nbytes`, and `read_chunk(level, i)` (checked against its digest).
- **Residency rule:** the coarsest level is always read first (a dense top grid at most). A finer chunk not read
  yet is NONE to a reader, which reads the coarser level there; the layout's invariant (every brick below the top
  has its parent) makes that the right shape, only coarser.
- **Payloads** keep whole sets out of memory at the scene level.

## Old files

Files before format 13 have no `compose` block: each is one flat layer and opens as it did
(`tests/data/scenes/format12-render-and-bricks.orrun`). `format13-shot-layers.orrun` stacks that file as a
sublayer and references `format13-prop-crate.orrun` with a moving placement and overrides, so every later build
keeps opening a layered shot. Migrations from now on also run on layer files, which are
sparse: a step must only touch keys that are there.

## What's next (not in this phase)

Variants, inherits and specializes; an instance transform for referenced brick objects in the renderer; the town
bench and GPU brick pool with miss feedback (out-of-core phase); UsdVol/NanoVDB export of stores; USD layer import;
app UI for layers (a Layers panel) on top of these commands.
