# Feathers and wings

Arc 2026-12-25: "I dont need you to make wagons now or birds, just the mechanisms that houdini uses in things like cars and
feathers etc". The feather part of Build 8 in the Houdini overview. One piece of work, handed over as commits.

## Goal

Real layered feathers on any body, cloak or headdress: draw or trace one feather, mix several kinds on one body, paint which
goes where, move a whole wing with a few main feathers, and never see one feather cut through another. Tools only: no bird,
only plain test shapes.

## What there is, and what Houdini and Blender do

- Ours: a feather is a fibre with a flat ribbon (`hair/kinds.py`), so Hair Roots, Groom Fibres, the groom brushes, the curve
  nodes and the Fibre Solver already place, comb, bend and simulate it. Scale Layering keeps flat plates apart.
- Houdini 22 (feathers/ and the Feather nodes, read 2026-12-25): a feather is a shaft curve that carries its barbs as numbers;
  Template from Shape, Template Assign and Interpolate (layers with masks, random pick or blend), Uncondense (barbs as curves),
  Clump, Noise, Width, Surface, Deintersect, Deform (simple feathers move detailed ones).
- Blender 5 has no feather tool: its hair nodes are the yardstick for guides, which we have (docs/PLANTS.md), and its
  Principled BSDF for the look, which is what the feather's own material is made of.

## Method

A feather stays **one shaft curve** on the wire (points, `N` = the way its face looks), so every tool we have still works on it.
Its barbs are never stored: they are made from the feather types at the end, as fur is.

1. **Feather type** (`Feather Shape`, `Trace Feather`). Shaft, two edges and barbs, lying flat, at real size. From settings, from
   drawn curves (shaft, edges, and strokes that show how barbs run), or from a picture: outline by background or alpha, the
   shaft as the stiff curve (a cubic, then honed) that best follows a thin line and has barbs leaning away on both sides,
   colours from the picture. Barb points are kept in *sheet coordinates*: how far along
   the shaft, how far to the side. So however the shaft bends, barbs lie on the bent sheet.
2. **Feather Types** gives each feather its type: chance by weight or a blend, limited by a skin attribute with the type's name
   (any map, painted or worked out) and by strokes from **Feather Paint** (the Groom tool draws them). Sets the size too.
3. **Wing**: **Main Feathers** puts a few along an arm and opens or folds them; **Feathers Between** fills in the rest and the
   rows of coverts; **Follow Main Feathers** carries any feathers along when the main ones move, keyed or simulated.
4. **Feather Layering** keeps bent sheets apart. Order: one height number per feather from a least-squares fit over
   neighbours (upstream on top, and to one side within a row), so it has no loops; `layer` overrules it. Each feather may rise and
   roll at each station along its shaft, not slide. First all share the correction (6 rounds), then up to 4 passes from the bottom up
   lift what still touches, with a rise that starts at the root and never makes a kink. Where a coat runs together (the foot of a
   ball) feathers pile up without room: those get `crowded` and nothing is laid on them, so one heap never lifts the coat. A triangle test that shares no code with it checks.
5. **Feather Strands** makes what is seen. First choice: each feather a bent sheet with a picture of its type, colours and a soft alpha
   channel (`hair/feather_card.py`), three pictures a type; a traced feather wears its own photo, cut out and laid straight. Also: every
   barb as a ribbon, curves for other tools, or plain sheets. (Arc 2026-12-25: shape and arrangement are good; the plain ribbons
   lacked alpha between fibres; ribbons with gaps cut by a formula looked worse, and Arc asked for an alpha texture.)

## Scope

Those nodes; the paint brush in the Groom tool; one command and Add entry that sets up feathers on the picked shape and one that
sets up a wing; USD export through the existing hair export; docs/FEATHERS.md. Command API 1.41. Scene format unchanged (new
nodes only).

## Out of scope

Bird models, flight motion, barbules as geometry (the look draws them), feathers of the wing's underside as rows of their own,
collision of feathers in the solver itself (Feather Layering runs after it), fields as feathers.

## Acceptance

- F1 Drawn: barb ends lie on the drawn edges (within 1 % of the length), either order and direction of curves.
- F2 Traced: a picture of a known feather gives its outline (overlap 0.97) and its shaft (within 1.5 % of the length); a real photo works.
- F3 Sets: a stroke's inside has its type, its outside doesn't; a random mix hits its weights within 3 %; a blend of two equal
  types is that type.
- F4 Wing: main feathers move exactly as told; moving all of them as one body moves everything as one body (1e-6 m); feathers keep
  their length within 1 %.
- F5 Layering: no crossing sheets by the separate triangle test on a flat coat, a ball and a wing over its whole fold; roots
  don't move; feathers that were clear don't move; from frame to frame no feather jumps.
- F6 Barbs of neighbours touch with no gap where the vane is whole, and lie on the sheet.
- F7 Speeds are measured and written here. The view stays usable for a coat of 2,000 feathers.
- F8 Old scenes open as before; node contract, type check and ui_lint pass; pictures from the real app and a film render.

## Measured (2026-12-25, 4 processor cores, no graphics card)

- Feather Layering: 1,300 feathers on a ball 9 s; a wing of 71 feathers 0.7 to 1 s for each fold.
- Feather Types: 2,000 feathers 0.26 s. Feather Strands as ribbons for 2,000 feathers: view 0.8 s (0.4 million faces, 115 MB), final 7 s (3.3
  million faces, about 900 MB).
- With pictures: 2,000 feathers 1 s and 126 MB in the final, 52 MB in the view. Drawing a type's three pictures the first time, or after
  a change to it: 2 s (flight), 4 s (contour), 7 s (down); then they are read from the cache. Film render of the coat, 1280 x 800, 48
  samples: 183 s (ribbons 176 s, ribbons with cut gaps 316 s); the open wing 73 s (75 and 100 s).
- One real photo tried (a white feather on black): its fine barbs and down come through; some of the dark backdrop stays between them.
- Tracing a 960 by 1280 photo: about 1.5 s. Tried on a real, ruffled body feather (public domain, Wikimedia Commons "A single white
  feather closeup"): the outline, its split and the shaft are found. More photos have not been tried.
- Known limits: around 30 feathers at the foot of a densely covered ball stay `crowded`; the quick views (Solid, Lit) show a feather as one
  mean colour, as they do for every node look; Rendered and the final render show bars and tips.
