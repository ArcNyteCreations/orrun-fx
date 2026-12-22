# Sculpt mode on fields and character bodies (M3)

Hands-on sculpting without the agent. A stroke is one `sculpt_stroke` command (one undo step) that adds a brush
stroke to a **Sculpt Layer** node. The layer keeps the strokes, not the result, so it re-applies whenever
anything upstream changes: a new pose, a longer bone, an edit to the field under it. Plan: the hands-on modelling
design doc (decisions section), phase M3.

## Entering

Pick **Sculpt** in the mode row (or the Ctrl+Tab pie) with a field node or a **Character Body** shown. The
Sculpt box at the top right holds the brushes, radius and strength, falloff, stamp, mirror, the tissue chips,
the layer stack (click a row to make it the active layer), New Layer, the layer's opacity, and the corrective's
driver joint and bend. On a body the joints show as handles.

| Do | Keys |
| --- | --- |
| Stroke | drag on the surface (a pen's pressure scales strength) |
| Invert the brush, smooth while held | Ctrl+drag, Shift+drag |
| Radius, strength | F, Shift+F (move the mouse, click to keep, Esc to undo) |
| Brush pie | Shift+Space |
| Mask brush on and off | M |
| Mirror X on and off | X (Y and Z on the box) |
| Tissue: Bone, Muscle, Fat, Skin, Detail | 1 to 5 |
| New layer | N |
| Bone length | drag a joint handle along its bone |
| Back to Object mode | Tab |

## Brushes

33 brushes in four groups (`sculpt/brushes.py` GROUPS; the box shows one group's grid under its tab):

- **Add**: Draw, Draw Sharp, Clay, Clay Strips, Clay Thumb, Layer, Inflate, Blob, Crease.
- **Shape**: Smooth, Relax, Flatten, Fill (only raises), Scrape (only lowers), Multiplane Scrape, Pinch, Edge,
  Fillet (rounds inside corners only), Project (onto other objects, below).
- **Move**: Grab, Elastic Grab, Snake Hook, Thumb, Nudge, Rotate, Twist, Pose, Cloth.
- **Other**: Boolean, Thickness, Randomize, Erase (takes the layer's correction back to 0), Mask.

Falloffs: smooth, sphere, root, sharp, linear, constant and a curve. Stamps: noise, pores, scales, ridges. Grab and
Elastic Grab move the area under the press by the whole drag; Snake Hook follows the mouse. Mirror copies a stroke
across the X, Y or Z plane through the model's centre (through the world origin on a body). A copy that lands on
nothing (one arm, no other side) is skipped.

**Radial** (the box's Radial copies and axis button) repeats a stroke 2 to 64 times round X, Y or Z through the same
centre, with a ring on the surface for every copy; it adds to Mirror.

**Project** moves the surface under the brush onto other objects: pick them in the box's **Project Onto** menu (they are
wired into the Sculpt Layer's `project onto` input, so the stroke follows when they change). Ctrl only raises. With
nothing picked the box says so. A target a layer already uses stays on for that layer: start a New Layer to go to others
only. If the target is deleted, the layer says so and waits for the undo.

**Stroke**: Stabilize (a lazy rope, in brush radii), Jitter (dabs moved across the stroke by up to that many radii)
and Tiles (tiling symmetry: copies of every stroke side by side along X). Every compiled brush has a numpy twin in
`tests/sculpt/reference_brushes.py`; `tests/sculpt/test_brushes_new.py` holds them within one 8-bit step.

## Masks, face sets and gestures

Ops are plain data kept in the Sculpt Layer's stroke list (`{"op": ...}`, `sculpt/ops.py`), so they replay, undo
and save like strokes:

- `mask_filter`: grow, shrink, smooth, sharpen, contrast, invert, clear (by cells).
- `mask_from`: cavity, slope (faces turned toward a direction, e.g. the view) or a face set.
- `expand`: mask or a face set grown from a seed point by surface distance.
- `gesture`: box, lasso, line or polyline in the view's NDC with its world-to-clip matrix; target mask, unmask,
  a face set, or hide.
- `hide` / `show`: face sets.

In the app: the **Mask** menu (filters, Mask from Cavity, Mask Faces Toward the View, Show All), the **Gesture** menu
(Box Mask, Lasso Mask, Box Hide, Box Trim, Lasso Trim, Line Project; drag on the view) and **Extract** (Extract a
Shell, Slice Out, Slice).

**Trim** (`sculpt_trim`) turns a box, lasso or line gesture into a Field Outline (or Field Half Space for Line
Project) and a Field Boolean after the layer: cut, add or intersect; the next stroke starts a new layer above it, so
the trim keeps its place in the history. **Extract** (`sculpt_extract`) makes a new part from the masked area (or a
face set): a shell of a thickness, slice out (the part cut out, also a new part) or slice (cut away).

## Layers and tissues

A Sculpt Layer stores its strokes as JSON (`strokes`), its tissue, opacity, cell size, driver joint and rest
frames. On a plain field the cooked strokes become a sparse correction added to the field (the `band` kind,
which the viewport traces; see "On bricks" below). On a Character Body each layer has a **tissue**:

- **Bone, Muscle**: strokes act where the nearest tissue under the skin is bone, or muscle. Muscle strokes ride
  on their muscle's centre line, so a bulge made with the arm straight moves with the biceps when the elbow flexes.
- **Fat, Skin**: strokes ride on the bones.
- **Detail**: like Skin on a finer grid (0.5 mm cells; the others are 2 to 3 mm).

Strokes are kept in the layer's **rest frames** (the bones' and muscles' rest positions when the layer was
made). A stroke made on a posed body is moved back into those frames first, and the layer is replayed on the
body at rest. A new pose or flex then only moves the layer: nothing is replayed. A longer or shorter bone
replays the layer once, stretched with the bone.

A layer with a **driver** joint is a **pose corrective**. A stroke made with the driver bent records the angle as
its key. The layer adds nothing at rest, all of a key's stroke at its angle, a smooth blend between keys, and the
last key held past it, so there is no pop as the joint bends past it. Pick the driver on the box before the
first stroke (the New Layer step) or on an existing layer; the box's Bend scrub bends the driver.

## Bodies

A **Character Body** node outputs a field body (bones, muscles, fat and skin), posed (`pose`, joint-local XYZ
degrees), flexed (`activations`) and with bone lengths (`lengths`, a scale per joint). Templates: `arm` (one arm,
quick) and `full_body` (the Z-Anatomy body, slow on a CPU). It is an `external` recipe shape: fields hold it
alive, and the viewport bakes it into a brick store like any field (`field_nodes.view_bricks`).

## On bricks

The brushes run in the compiled core (`native/orrunfx-core/src/sculpt.rs`, `SculptStroke`) and write straight
into brick generations ([BRICK_EDITS.md](BRICK_EDITS.md)), so Sculpt needs the compiled core (owner decision
2026-12-15; the mode says so and does not open without it). A layer's state (`sculpt/gens.py`, `LayerGens`) is:

- a **base** generation: the field under the layer, one level, sparse, filled lazily (a dab asks the field only
  for bricks it reaches that are not there yet);
- one **work** generation per corrective key (`None` for a plain layer): the base plus the strokes. Unchanged
  pages are shared with the base, so a stroke costs only the pages it touched;
- the painted mask (a grid canvas).

The correction a layer adds is work - base (0 wherever they share a page). Values are 8-bit with a band of 8
cells (a step of about 1/16 cell); a stroke keeps float scratch for the pages it touches and rounds once when
it ends, so many dabs do not pile up rounding. A dab centre farther than half the band from the surface is first
brought onto it (`gens._onto`), as the clamped band carries no gradient there.

The node keeps the strokes (they still re-apply upstream) and, in **Stored bricks** (`gens`), the content hashes
of the generations they made with a key of the strokes, the field under them and the cell. Undo steps, saves
(`<scene>.bricks/`, beside the brick objects) and autosaves hold those generations, so undo, redo and opening a
scene do not replay strokes. When anything upstream changes, the key no longer matches and the layer replays.

### Field health

**Strokes leave a true distance.** A brush moves the surface but leaves the numbers around it stretched or squeezed, and
later offsets, blends and strokes then read wrong distances. Every new stroke therefore ends by measuring the vertices it
changed again from the surface it made (`"remeasure": true` in the stroke; `SculptStroke.remeasure`: closest-point
marching out from the surface). A smooth surface stays put (a tenth of a cell); a sharp edge can move by about half a cell,
because a grid holds no edge sharper than one. Strokes saved before replay exactly as they did; the
command `sculpt_remeasure(layer)` turns it on for a whole layer (its Snake Hook strokes keep the pull they were made with). The box's **Health** button (`sculpt_health`) samples the
field and says how true its distances are. One brush also changed with it: Snake Hook now follows the hand when pulled
outward; before, it could pull the surface inward (old strokes keep their old result).

**Live preview.** While a stroke is drawn, the view shows it every 90 ms: the layer replays only the stroke so far
(the state before it is remembered) off the UI thread, and the field's quick bricks are drawn. The last preview
is the same cook the finished stroke makes, so ending a stroke does not replay it again. A viewport that uploads
bricks itself can take `sculpt_bricks(layer, generation, dirty)`, the generation and the bricks (Morton keys,
level 0) that changed since the last preview (`Engine._sculpt_dirty`, `sculpt_changed` in the core).

## For agents

Group `sculpt` (docs/AGENTS.md): `sculpt_stroke`, `sculpt_layers`, `sculpt_layer_add`, `sculpt_layer_set`,
`sculpt_health`, `sculpt_remeasure`, `sculpt_body`, `sculpt_op`, `sculpt_marks`, `sculpt_trim`, `sculpt_extract`. A stroke's dabs are world points on the surface as the body is now; the command maps them to rest.

## Speed

On the 4-CPU cloud box: a stroke of 40 dabs replays in about 1 s (the replay cache keeps the last two states,
so only the new stroke is replayed; one cook at a time, so the viewport and the scene never replay the same
stroke twice). The 60 fps gate on a 2M-brick character is a GPU gate (4090 nightly); the sculpt kernel moves to
the Rust brick core next (thread "Modeling: Sculpt on Rust bricks").

## Tests

`tests/sculpt/test_sculpt.py` (brushes, layers, the exit cases on the arm), `tests/sculpt/test_sculpt_bricks.py`
(each compiled brush against the old numpy kernel, kept as `tests/sculpt/reference_brushes.py`; sharing, dirty
lists, undo, saves and the live preview without replays) and
`tests/app/test_sculpt_mode.py`, which runs `tests/app/sculpt_bench.py` in the app: Muscle strokes on the
biceps, the elbow flexed, a 120° corrective, the upper arm made 30 % longer, undo back to the start. With
`ORRUNFX_SCULPT_SHOTS=<dir>` the bench saves a picture after each step. `tests/sculpt/test_masks_sets.py` covers
the ops, trims and extracts; `tests/sculpt/test_field_health.py` the distances every brush leaves; `tests/app/test_modeling_modes.py` (bench `modeling_bench.py`) drives the brush tabs,
a Box Mask, Grow Mask and a Lasso Trim in the app.

## Decisions

- Strokes, not results, are stored, so layers re-apply upstream; the replay cache makes that cheap.
- Layers replay on the body at rest (no pose, no flex), so posing never replays. Correctives are offsets in rest
  frames too, blended by the driver angle.
- No dyntopo: a field has no topology. Detail comes from finer grids (Detail tissue) and, for skin, from the
  renderer's detail recipe (characters plan).
