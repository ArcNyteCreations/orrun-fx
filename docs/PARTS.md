# Parts: hard surface built from real parts

A **base shape** (any solid from Modeling or an import; `hull` in scripts) gets closed panels, bolts, ribs and hinges that fit together as real ones do. Nothing here is a sheet without a
thickness. Plan and gates: [plans/parts-tab.md](plans/parts-tab.md). Code: `src/orrunfx/assembly/`.

Pick any field model, open the **Parts** workspace and draw. The first part puts a Hull Parts node on the model; the model
below stays as it is and can still be changed.

## Curved metal

The base shape is the mold: parts lie on it and take its curve, so nothing is bent by hand. A cylinder gives rolled panels, a box with rounded
edges folded ones. To change a curve, change the base shape; the parts follow.

## Tools

| Tool | Key | What it does |
| --- | --- | --- |
| Select | S | Click a part, Shift adds. Drag a bolt, a rib or a panel's edge. X deletes. |
| Panel | P | Drag on the base shape. Type `600 x 400` for an exact size. It snaps to edges and seams beside it. |
| Split | K | Click a panel to cut it in two; drag to turn the cut, R turns it square. The gap opens along it. |
| Bolt | F | Click where it goes. Shift+click bolts a panel all round. |
| Rib | R | Drag along the base shape. **Ribs Behind** lays ribs under every seam. |
| Hinge | H | Click a straight edge. Then drag the panel open. |
| Fit check | C | Measures every gap and opens every hinge. |
| Pull off | T | Hides a panel and its bolts, to see behind it. |
| Ruler | M | Two points give a distance, a third the angle. |

`[` and `]` turn the next panel. Sizes can be typed while dragging. Numpad / (or **Local View**) shows the picked parts alone.
**Exploded View** slides every part away from the others, to look at each, and back together. It only changes the view. The sun casts no shadow meanwhile, as a part's shadow on another reads as a dark patch.

## What parts know

- **Panel:** thickness, where that goes from the base shape (Offset), corner radius and shape, edge bevel, material, and:
  - **Edge Slope:** its sides lean in under the outer face. A thick door needs it, because its inner corner swings wide of its
    outer one. The gap is kept where the slope begins, just under the bevel.
  - **Lift:** how far it stands off the base shape. **Lay Over** sets it so the panel lies on the ones it crosses, as hull plates and
    roof tiles do.
- **Gap:** one number for the whole assembly, half of it taken from each neighbour.
- **Bolt:** metric size (M3 to M12), countersunk, socket or hex head, with ISO holes at a close, medium or free fit. It drills every panel and
  rib it holds; move it and the holes move.
- **Hinge:** the edge it is on, and how far it opens. Two hinged panels can **Open Together** as double doors.

## The fit check

Runs after every change and measures the solids. It finds gaps that are off, panels that run into each other, bolts too near an edge, too near
each other, too short, or holding nothing, panels nothing holds, and hinged panels that hit something on their way. Most
findings have a button that puts them right, and **Fix All** does them in turn.

It also warns of a panel or rail that bends two ways at once, as flat metal can't without stretching. Rolled and folded parts are fine. If the
shape is meant (pressed, cast), **Keep** marks the part as formed and the warning goes.

## Simulations

Parts describes and does not simulate. `field_to_physical` hands each panel to the metal sheet solver as its middle surface,
thickness and material, each rib as a solid, and each bolt and hinge as a joint with its place and strength (class 8.8 steel on the ISO
stress area). The metal solver holds each panel by its bolts, and a bolt pulled past its strength lets go. Hinges come back under `waiting`
until it can hold a sheet by one too. **Pull Off** only hides a panel.

## By script

```python
n = e.parts_add("hull")["node"]
a = e.parts_panel(n, corners=[...], settings={"t": 0.08})["part"]
e.parts_ribs_behind(n, [a]); e.parts_bolt_ring(n, a)
e.parts_hinge(n, a, at=[0, -0.45, -0.08], limit=100)
print(e.parts_check(n)["findings"]); e.parts_fix(n)
```

## Limits

Threads are not modeled. A panel or rib has to be at least 1/900 of its length thick (0.7 mm for 600 mm), or it can't be drawn whole. A hinge needs a straight edge. An edge slope on a strongly curved edge widens the gap towards the edge's
ends, and the fit check says so. The check does not see parts of another Hull Parts node.
