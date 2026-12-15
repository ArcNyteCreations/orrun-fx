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

Draw, Inflate, Clay, Clay Strips, Layer, Flatten, Smooth, Pinch, Crease, Grab, Snake Hook, Elastic Grab, Mask,
Cloth, Boolean and Thickness (`sculpt/brushes.py`). Falloffs: smooth, sphere, root, sharp, linear, constant and a
curve. Stamps: noise, pores, scales, ridges. Grab and Elastic Grab move the area under the press by the whole
drag; Snake Hook follows the mouse. Mirror copies a stroke across the X, Y or Z plane through the model's centre
(through the world origin on a body). A copy that lands on nothing (one arm, no other side) is skipped.

## Layers and tissues

A Sculpt Layer stores its strokes as JSON (`strokes`), its tissue, opacity, cell size, driver joint and rest
frames. On a plain field the cooked strokes become a sparse correction grid added to the field (the `band` kind,
which the viewport traces). On a Character Body each layer has a **tissue**:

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
alive, and the viewport meshes it at 192 cells (`field_nodes.PREVIEW_BODY`) until the brick viewport lands.

## For agents

Group `sculpt` (docs/AGENTS.md): `sculpt_stroke`, `sculpt_layers`, `sculpt_layer_add`, `sculpt_layer_set`,
`sculpt_body`. A stroke's dabs are world points on the surface as the body is now; the command maps them to rest.

## Speed

On the 4-CPU cloud box: a stroke of 40 dabs replays in about 1 s (the replay cache keeps the last two states,
so only the new stroke is replayed; one cook at a time, so the viewport and the scene never replay the same
stroke twice). The preview mesh of a posed, sculpted arm takes 5 to 14 s on the CPU. The 60 fps gate on a
2M-brick character is a GPU gate (4090 nightly) and waits for the brick viewport.

## Tests

`tests/sculpt/test_sculpt.py` (grids, brushes, layers, the exit cases on the arm) and
`tests/app/test_sculpt_mode.py`, which runs `tests/app/sculpt_bench.py` in the app: Muscle strokes on the
biceps, the elbow flexed, a 120° corrective, the upper arm made 30 % longer, undo back to the start. With
`ORRUNFX_SCULPT_SHOTS=<dir>` the bench saves a picture after each step.

## Decisions

- Strokes, not results, are stored, so layers re-apply upstream; the replay cache makes that cheap.
- Layers replay on the body at rest (no pose, no flex), so posing never replays. Correctives are offsets in rest
  frames too, blended by the driver angle.
- No dyntopo: a field has no topology. Detail comes from finer grids (Detail tissue) and, for skin, from the
  renderer's detail recipe (characters plan).
