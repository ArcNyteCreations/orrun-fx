# Model with Unified Fields: the playbook

A Unified Field is a solid described by a formula: for any point in space it knows how far the surface is. So a cut is always
clean, an edge can be crisp or rounded at any size, everything has an inside, and the same model can be drawn, rendered,
broken, burned, melted and flooded. Nobody has to rebuild it for each of those jobs. This page says how to use that in any
scene, then builds one: an alcove in a spaceship wall that holds a pod, from the first curve to the damage the launch leaves.

## Six rules for any film scene

1. **Draw big smooth curves, then cut them from thick plate.** A hero shape is a drawn outline with a thickness, not a pile
   of boxes. Put a small flat bevel on every edge (2 to 20 mm, up to 40 on a thick wall): that thin line of light is what reads as real metal.
2. **Blend only what melts together in life.** Flesh, roots, welds, cast metal and wax get a soft seam. Plates, frames
   and panels get a sharp or chamfered one. Soft seams everywhere look like bubbles.
3. **Build it the way it is made.** Give each part its thickness, its material, a gap to its neighbor (4 to 15 mm) and bolts.
   Real gaps cast real shadows, and the parts then come off where real ones would.
4. **Give a hero object an inside.** Wood rings, ribs, bars and layers (Field Inside) show as soon as something cuts or
   breaks it.
5. **Let the story mark the set.** Dents, holes, cuts, soot, rust, frost and worn edges are nodes after the clean part, each
   starting at its own frame. The clean set stays underneath, so you can still change the shape, and the marks stay where they hit.
6. **Put detail where the camera goes, and don't force it.** Big shapes first, then only what this shot can see. Cloth, hair,
   paper and leaves are sheets and strands, not solids: use their own tools. Let simulations do the bending and breaking.

**Which of these do you need?**

| The scene | Where to start |
| --- | --- |
| Ship, lab, vault, machine | Curved plate with bevels, layers with gaps, Parts for anything bolted |
| Cave, cliff, ruin | Big shapes joined with a soft seam, then cuts; rock layers inside |
| House, cabin, street | Boxes and outlines with real wall thickness; wood grain and rings inside |
| Creature, plant, organ | Soft seams, one Field Material for each tissue |
| A set that is destroyed | Build it clean, tag materials, simulate, keep the damage |

**Indie film:** one alcove, built once, gives the wide shot, the close-up and the wreck. Change the light and the marks, not the
model. **Feature film:** shape, look and damage stay separate steps, so the director's late note about the arch doesn't cost
the damage work after it.

## Traps

- **Look the right way.** `scene_image(camera="hero")` looks through your camera, `paint=True` shows real colors and paint layers (slower the
  first time). No quick picture shows lights; only `render_final` does.
- **The quick view lies about edges.** `scene_image()` uses 96 cells, which rounds small bevels off and hides narrow gaps.
  Judge with `scene_image(detail=400)`, and use `focus="name"` to look at one part closely.
- **One look for each part.** Give each part its own `object_look`. That also shows it: a scene can show many parts at once,
  while the display flag shows one. A union has one look, so join only what shares a finish. Field Material says what a part
  is made of for simulations; it doesn't color it.
- **Bare metal in the dark is black.** `metallic=1.0` shows only what it reflects. Use painted steel (`metallic=0.0`) for walls and keep bare
  metal for worn edges, rails and bolts.
- **A curve needs its corners named.** One smooth line through every point turns the corners to mush. Say which points are
  corners (the `curve` helper does this).
- **Cut past the edge.** A cutter that ends exactly on a face leaves a thin skin. Run it through and out the other side.
- **Bolts need something behind them.** Put ribs behind a panel before its bolts, and keep the panel's corner radius under
  about 30 mm with 50 mm ribs, or the bolts land beside the rib.
- **A part that feeds another part is hidden.** Wire `pipes` into a second node and you see only the second one. To show both, put a
  `field_transform` with no move after `pipes`, feed the new node from `pipes`, and show the transform.
- **A new node is not shown by itself.** `object_look("new_part", ...)` or `show_object("new_part", view=True)` shows it. Check the count of
  models in the picture's caption.
- **Dents need metal behind them.** On a thin plate keep a dent shallow (a 40 mm dent tore a hole in a 4 mm cover). Make one blow from two or three
  overlapping dents of different sizes; a single one is a perfect bowl.
- **`field_cut` does not find the surface.** `field_dent` moves to it by itself; a cut's points must lie on it, or nothing shows.
- **A mark goes on its own node.** Damage tools want a Field Damage node after the part; show that one and hide the clean one.
- **Paint takes over from the look.** A painted part no longer uses its `object_look`, so make the first layer a plain coat over
  everything, then add wear and soot on top. Paint colors are linear, look colors are sRGB: 0.5 in a look is 0.21 in paint.
- **Noise is measured in meters.** `scale: 0.15` in a mask makes 15 cm patches; `scale: 9` is so big it is one even tone.
- **Soot is paint.** `field_scorch` marks meshes and simulation results. For the picture, add a paint layer with a mask.

## Where to look things up

`api_docs(["field_dent", ...])` explains commands. For node types, run `node_help("field_outline")` inside a script. `paint_shelf()` lists what paint can
do, and `api_docs(["paint_add_mask"])` every kind of mask. Keys that switch at once use `interpolation="constant"`.

## The helpers

Small functions the steps share. Every script starts fresh, so put these at the top of each one. An AI runs a script with
`run_script`; in the app, **Help > Lesson: Build an Alcove** runs each step for you.

```python
import json
import math
def curve(points, corners=(), steps=10):
    """A smooth line through the points. It only breaks at the numbered corners."""
    cuts = [0] + sorted(corners) + [len(points) - 1]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        run = points[a:b + 1]
        for i in range(len(run) - 1):
            p1, p2 = run[i], run[i + 1]
            p0 = run[i - 1] if i else [2 * p1[0] - p2[0], 2 * p1[1] - p2[1]]
            p3 = run[i + 2] if i + 2 < len(run) else [2 * p2[0] - p1[0], 2 * p2[1] - p1[1]]
            for s in range(steps):
                t = s / steps
                out.append([round(0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t ** 2
                                         + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t ** 3), 4) for k in (0, 1)])
    return out + [points[-1]]

def mouth(grow=0.0, foot=-0.2):
    """The opening, seen from the front: narrow feet, sides that swell, a hard corner on each side of a nearly flat head."""
    w, h = 1.05 + grow, 2.75 + grow
    right = [[w * 0.90, foot], [w * 0.90, 0.12], [w, 0.9], [w * 0.97, 1.7], [w * 0.78, 2.35 + grow * 0.8], [w * 0.45, h]]
    left = [[-x, z] for x, z in reversed(right)]
    return curve(right + [[0, h + 0.05]] + left, corners=(1, 5, 7, 11))

def grow(outline, by):
    """A closed outline moved out by the same distance all round (negative: in). Works for any opening you draw."""
    n = len(outline)
    turn = sum(outline[i - 1][0] * outline[i][1] - outline[i][0] * outline[i - 1][1] for i in range(n))
    by = by if turn > 0 else -by
    out = []
    for i in range(n):
        (ax, ay), (bx, by_), (cx, cy) = outline[i - 1], outline[i], outline[(i + 1) % n]
        la, lb = math.hypot(bx - ax, by_ - ay) or 1.0, math.hypot(cx - bx, cy - by_) or 1.0
        nx, ny = (by_ - ay) / la + (cy - by_) / lb, (ax - bx) / la + (bx - cx) / lb
        k = 2 * by / max(nx * nx + ny * ny, 0.5)
        out.append([round(bx + nx * k, 4), round(by_ + ny * k, 4)])
    return out

def plate(name, outline, thick, front, bevel):
    """A plate cut to an outline. Its face stands `front` metres toward you (-y), with a small flat bevel round it."""
    create_node("field_outline", name=name, params={"shape": "lasso", "points": json.dumps(outline), "size": [1, 1, thick],
        "cap": bevel, "cap_style": "flat", "cap_end": "top", "center": [0, thick / 2 - front, 0], "rotation": [90, 0, 0]})

def cut(name, plate_name, holes, bevel=0.0):
    create_node("field_boolean", name=name, params={"mode": "subtract", "seam": "chamfer" if bevel else "sharp", "radius": bevel})
    connect(source=plate_name, output="field", target=name, input="a")
    for hole in holes:
        connect(source=hole, output="field", target=name, input="b")
```

## Step 1: Cut the wall

![After step 1](playbook_1.jpg)

A 60 cm thick wall, and one drawn opening cut through it. The opening has narrow feet, sides that swell and a nearly flat head
with a hard corner at each end. The cut gets a 4 cm chamfer, the wall's own edge 2 cm.

**Look for:** smooth sides, four clear corners, one even line of light round the opening.

**By hand:** add a Field Outline node, set its Shape to lasso and draw the wall. The third number of its Size is the thickness, and
turning it 90 degrees about X stands it up. Add a second outline for the
opening and wire both into a Field Boolean set to Subtract, with a Chamfer seam.

**Makes:** `frame` (the wall)

```python
wall = [[-2.0, 0], [2.0, 0], [2.0, 3.6], [-2.0, 3.6]]
plate("frame_plate", wall, 0.60, 0.0, 0.02)
plate("frame_mouth", mouth(0.0), 2.0, 1.0, 0.0)
cut("frame", "frame_plate", ["frame_mouth"], 0.04)
object_look("frame", material="steel", colour=[0.34, 0.35, 0.37], roughness=0.48, metallic=0.0)
look(scene_image(view="persp", detail=400))
```

## Step 2: Layer the trim

![After step 2](playbook_2.jpg)

Rich metalwork is layers at different depths. The trim uses the same curve drawn 30 cm larger, stands 6 cm proud and is cut into lengths by 12 mm
gaps. The wall around it is covered in 5 cm plates, parted along swung lines, because a straight grid looks like tiles.

**Look for:** three depths (wall, plates, trim) and dark gaps that follow the curve.

**By hand:** copy the opening's outline, scale it up, and give it its own thickness. Cut the lines with Field Spline nodes that have a
rectangular Profile.

**Makes:** `trim` and `cheeks`

```python
# the trim: a wider, thinner layer standing 6 cm in front of the frame, cut into lengths by thin gaps
plate("trim_plate", mouth(0.30, 0.0), 0.10, 0.06, 0.018)
plate("trim_mouth", grow(mouth(), 0.08), 1.0, 0.5, 0.0)
gaps = []
for i, (x, z, turn) in enumerate([(1.2, 0.5, 0), (1.25, 1.6, 0), (0.95, 2.75, 45), (-1.2, 0.5, 0), (-1.25, 1.6, 0), (-0.95, 2.75, -45)]):
    create_node("field_box", name=f"trim_gap{i}", params={"size": [0.9 if turn == 0 else 0.012, 0.6, 0.012 if turn == 0 else 0.9], "center": [x, 0, z], "rotation": [0, turn, 0]})
    gaps.append(f"trim_gap{i}")
cut("trim", "trim_plate", ["trim_mouth"] + gaps, 0.006)

# cheek plates: the rest of the wall in cut panels, swung lines instead of a grid
plate("cheek_plate", [[-1.97, 0.03], [1.97, 0.03], [1.97, 3.57], [-1.97, 3.57]], 0.05, 0.025, 0.008)
plate("cheek_mouth", mouth(0.315), 1.0, 0.5, 0.0)
lines = []
for i, pts in enumerate([[[-2, 0.75], [-1.5, 0.80], [-1.2, 0.95]], [[2, 0.75], [1.5, 0.80], [1.2, 0.95]],
                         [[-0.8, 2.6], [-1.15, 3.05], [-1.35, 3.7]], [[0.8, 2.6], [1.15, 3.05], [1.35, 3.7]],
                         [[-1.0, 2.1], [-1.5, 2.2], [-2.05, 2.0]], [[1.0, 2.1], [1.5, 2.2], [2.05, 2.0]]]):
    c = curve(pts)
    create_node("field_spline", name=f"cheek_line{i}", params={"type": "poly", "profile": "rect", "width": 0.4, "height": 0.014,
        "points": json.dumps([[x, 0, z] for x, z in c])})
    lines.append(f"cheek_line{i}")
cut("cheeks", "cheek_plate", ["cheek_mouth"] + lines, 0.005)

object_look("trim", material="steel", colour=[0.52, 0.50, 0.46], roughness=0.36, metallic=0.0)
object_look("cheeks", material="steel", colour=[0.34, 0.35, 0.37], roughness=0.48, metallic=0.0)
look(scene_image(view="persp", detail=400))
```

## Step 3: Fill the inside

![After step 3](playbook_3.jpg)

Tall back plates at two depths, a round two-layer step, hoses that run into sockets, and a handrail. This is where soft seams belong:
the hoses are molded into their sockets and the rail's tubes are welded. Everything else stays crisp.

The pod is a plain capsule here. Put your own hero object in its place.

**Look for:** something at every depth from the step to the back wall, and small rounded welds where the tubes meet.

**By hand:** Field Box and Field Cylinder with a flat corner style; Field Spline for hoses and rails; Field Boolean with a Round seam only for the welds.

**Makes:** `back_wall`, `shell`, `step`, `hoses`, `rails` and `pod`

```python
def union(name, parts, seam="sharp", radius=0.0):
    create_node("field_boolean", name=name, params={"mode": "union", "seam": seam, "radius": radius})
    for i, part in enumerate(parts):
        connect(source=part, output="field", target=name, input="b" if i else "a")

def box(name, size, center, bevel=0.0):
    create_node("field_box", name=name, params={"size": size, "center": center, "corner_radius": bevel, "corner_style": "flat"})

def disc(name, radius, height, center, bevel=0.0):
    create_node("field_cylinder", name=name, params={"radius": radius, "height": height, "center": center, "edge_radius": bevel, "edge_style": "flat"})

def pipe(name, points, radius):
    create_node("field_spline", name=name, params={"type": "bezier", "profile": "circle", "radius": radius,
        "points": json.dumps([{"co": p, "handle": "auto"} for p in points])})

# back wall: tall plates at different depths, dark gaps between them
backs = []
for i, (x, wide, y) in enumerate([(-0.86, 0.50, 0.93), (-0.30, 0.58, 0.97), (0.30, 0.58, 0.97), (0.86, 0.50, 0.93)]):
    for j, (z0, z1) in enumerate([(0.02, 1.02), (1.04, 2.12), (2.14, 3.10)]):
        n = f"back_{i}{j}"
        box(n, [wide, 0.08, z1 - z0], [x, y, (z0 + z1) / 2], 0.010)
        backs.append(n)
box("back_frame", [2.6, 0.06, 3.3], [0, 1.05, 1.65])
union("back_wall", ["back_frame"] + backs)
object_look("back_wall", material="steel", colour=[0.34, 0.35, 0.37], roughness=0.48, metallic=0.0)
box("side_l", [0.08, 0.60, 3.3], [-1.26, 0.80, 1.65]); box("side_r", [0.08, 0.60, 3.3], [1.26, 0.80, 1.65])
box("alcove_roof", [2.6, 0.60, 0.08], [0, 0.80, 3.16])
union("shell", ["side_l", "side_r", "alcove_roof"])
object_look("shell", material="steel", colour=[0.34, 0.35, 0.37], roughness=0.48, metallic=0.0)

# round step in front, two layers
disc("step_low", 1.55, 0.06, [0, 0.2, 0.03], 0.018)
disc("step_high", 1.30, 0.07, [0, 0.2, 0.095], 0.018)
union("step", ["step_low", "step_high"])
object_look("step", material="steel", colour=[0.52, 0.50, 0.46], roughness=0.36, metallic=0.0)

# hoses run into sockets; here the metal really is moulded together, so here the seam is soft
hoses, sockets = [], []
for i, (x, z) in enumerate([(-0.80, 2.45), (-0.92, 2.15), (0.86, 2.35)]):
    side = -1 if x < 0 else 1
    pipe(f"hose{i}", [[x, 0.90, z], [x + side * 0.03, 0.60, z - 0.12], [x + side * 0.05, 0.50, 1.2], [x - side * 0.08, 0.42, 0.12]], 0.035 + 0.008 * (i == 1))
    create_node("field_cylinder", name=f"socket{i}", params={"radius": 0.07, "height": 0.06, "center": [x, 0.88, z], "rotation": [90, 0, 0], "edge_radius": 0.008})
    hoses += [f"hose{i}", f"socket{i}"]
union("hoses", hoses, seam="round", radius=0.02)
object_look("hoses", material="rubber", colour=[0.16, 0.16, 0.17], roughness=0.6)

# hand rail: tubes welded with a real fillet
rails = []
for s, side in ((-1, "l"), (1, "r")):
    pipe(f"rail_{side}", [[s * 1.18, -0.10, 1.05], [s * 1.12, -0.55, 1.02], [s * 0.82, -0.88, 0.95], [s * 0.70, -0.95, 0.60], [s * 0.70, -0.95, 0.05]], 0.026)
    disc(f"post_{side}", 0.018, 1.0, [s * 1.115, -0.57, 0.52])
    disc(f"foot_{side}", 0.055, 0.03, [s * 0.70, -0.95, 0.075], 0.008)
    disc(f"foot2_{side}", 0.050, 0.03, [s * 1.115, -0.57, 0.075], 0.008)
    rails += [f"rail_{side}", f"post_{side}", f"foot_{side}", f"foot2_{side}"]
union("rails", rails, seam="round", radius=0.012)
object_look("rails", material="steel", colour=[0.35, 0.33, 0.30], roughness=0.22, metallic=1.0)

# a stand-in for what the alcove protects
create_node("field_capsule", name="pod", params={"length": 1.5, "radius": 0.42, "center": [0, 0.52, 1.28]})
object_look("pod", material="steel", colour=[0.62, 0.63, 0.65], roughness=0.30, metallic=0.0)
look(scene_image(view="persp", detail=400))
```

## Step 4: Bolt on a cover

![After step 4](playbook_4.jpg)

A cover that is a real 4 mm steel plate, with ribs behind it and M6 bolts that go through drilled holes. In a simulation the plate
bends, the bolts hold up to their real strength, and then let go.

**Look for:** an even gap round the plate, bolts on every side, and a fit check that finds nothing.

**By hand:** pick the seat, open the **Parts** tab, draw with Panel (P), press Ribs Behind, then Shift+click with Bolt (F). Fit check is C.

**Makes:** `cover_seat_parts` (the cover, its ribs and its bolts, on `cover_seat`)

```python
# a bolted cover left of the alcove: a real plate with its own thickness, gap, ribs and bolts
create_node("field_box", name="cover_seat", params={"size": [0.62, 0.10, 0.92], "center": [-1.66, -0.01, 1.32], "corner_radius": 0.02, "corner_style": "flat"})
cover = parts_add("cover_seat")["node"]
part = parts_panel(cover, corners=[[-1.93, -0.06, 0.90], [-1.39, -0.06, 0.90], [-1.39, -0.06, 1.74], [-1.93, -0.06, 1.74]],
                   settings={"name": "cover", "t": 0.004, "corner": 0.02, "edge": 0.001, "material": "steel"})["part"]
parts_ribs_behind(cover, [part])
parts_bolt_ring(cover, part)
found = parts_check(cover)["findings"]  # gaps, bolts that hold nothing, thin edges; parts_fix(cover) mends them
print(cover, "fit check:", found or "nothing wrong")
object_look(cover, material="steel", colour=[0.52, 0.50, 0.46], roughness=0.36, metallic=0.0)
look(scene_image(view="front", width=1200, detail=400, focus=cover))
```

## Step 5: Light it

![After step 5](playbook_5.jpg)

A dark room is a few good lights, not many dim ones: two warm ceiling spots do the work, two short amber strips show the depth
behind the trim, and one large weak panel gives the metal something to reflect.

**Look for** (in the rendered view or a final render; the quick picture has no light): a bright pool on the step, one light edge along the trim, and black kept for the gaps.

**By hand:** Add > Light, then the Properties. Z shows the shading modes, F12 renders.

**Makes:** `hero` (the camera) and the lights

```python
# two short amber strips tucked behind the trim: the only coloured light
for side, x in (("l", -1.0), ("r", 1.0)):
    add_light("area", name=f"amber_{side}", position=[x * 0.98, 0.50, 1.55], target=[x * 0.98, 1.0, 1.55], power=14,
              size=0.03, size_y=0.55, shape="rectangle", color=[1.0, 0.42, 0.10], visible_camera=True)
# a few warm ceiling spots do the work; one large weak panel gives the metal something to reflect
set_lighting(exposure=0.0, world={"kind": "const", "color": [0.010, 0.011, 0.013], "strength": 1.0}, floor_color=[0.05, 0.05, 0.053])
add_light("spot", name="ceiling_main", position=[-1.4, -3.4, 5.5], target=[0.0, 0.0, 1.1], power=2600, size=0.12, spot_angle=44, spot_blend=0.6, color=[1.0, 0.90, 0.78])
add_light("spot", name="ceiling_side", position=[3.4, -1.4, 4.6], target=[0.7, -0.2, 0.8], power=900, size=0.12, spot_angle=44, spot_blend=0.6, color=[1.0, 0.92, 0.82])
add_light("area", name="soft_fill", position=[2.5, -5.0, 3.5], target=[0, 0, 1.4], power=60, size=3.0, color=[0.80, 0.88, 1.0])
create_camera(name="hero", eye=[2.2, -5.6, 1.55], target=[-0.15, 0.1, 1.42], fov=38)
look(scene_image(detail=400, camera="hero", paint=True))  # the framing and the colors; no light in this one
# the real picture, with the light (minutes on a computer without a strong graphics card):
# look(render_final(spp=64, width=960, height=720, camera="hero"))
```

## Step 6: Let the launch mark it

![After step 6](playbook_6.jpg)

The pod clips the trim on its way out: a blow at frame 10, another blow and a scrape at frame 11, so the shot plays the hit. Then a paint layer
wears the edges to bare metal. Its mask reads the shape itself, so it finds the new dents without anyone painting them. Another
layer puts soot on the step from the frame of the exhaust on.

**Look for:** the trim clean at frame 0 and marked at frame 20. Change the opening's curve a little afterwards: the marks stay where they hit.

**Going further:** `field_to_physical(cover)` hands the cover to the metal simulation with its bolts; throw something at it, and
`field_damage_from_sim` keeps the dents in a Field Damage node after the cover. `field_grow` adds frost to a cold hose, or rust over the years.

**By hand:** add a Field Damage node after the trim. There is no dent or scrape tool to click yet, so use Build This Step in the
app's lesson, a script or your AI for those. The paint layers can all be made in the **Paint** tab.

**Makes:** `trim_hit` and `trim_hit_paint`, shown in place of `trim`, and `step_paint` in place of `step`

```python
TRIM = dict(material="steel", colour=[0.52, 0.50, 0.46], roughness=0.36, metallic=0.0)

def swap(old, new, **finish):
    """Show the later version of a part in place of the earlier one, which stays in the graph."""
    object_look(new, **finish)
    show_object(old, view=False, render=False)

def coat(node):
    """The first layer: its paint takes over from the part's own look, so start with the same finish."""
    paint_add_layer(node, {"name": "coat", "channels": {"albedo": {"value": [0.22, 0.20, 0.17]}, "roughness": {"value": 0.36}, "metal": {"value": 0.0}}})

def damaged(part):
    node = create_node("field_damage", name=part + "_hit")["id"]
    connect(source=part, output="field", target=node, input="field")
    return node

# the pod clips the trim on its way out: two blows and a long scrape, a frame apart
trim = damaged("trim")
for at, radius, depth, frame in [([-1.17, -0.3, 0.75], 0.10, 0.030, 10), ([-1.13, -0.3, 0.84], 0.06, 0.015, 10), ([-1.20, -0.3, 0.68], 0.05, 0.012, 10),
                                 ([-1.20, -0.3, 1.12], 0.07, 0.020, 11), ([-1.17, -0.3, 1.18], 0.05, 0.010, 11)]:
    field_dent(trim, at=at, direction=[0.1, 1, 0], radius=radius, depth=depth, frame=frame)  # a blow is a few dents, not one round one
field_cut(trim, points=[[-1.12, -0.062, 0.62], [-1.17, -0.062, 0.95], [-1.16, -0.062, 1.28]], width=0.010, tool="gouge", frame=11)
coat(trim)
# bare metal where the edges are worn: the mask reads the shape, so it finds the new dents too
worn = paint_add_layer(trim + "_paint", {"name": "worn edges", "channels": {"albedo": {"value": [0.55, 0.53, 0.50]}, "metal": {"value": 1.0}, "roughness": {"value": 0.28}},
                                "masks": [{"kind": "generator", "params": {"type": "edge_wear"}}]})
swap("trim", worn["node"], **TRIM)
coat("step")
# soot on the step: a dull dark layer, thick near the exhaust and broken up by noise
soot = paint_add_layer("step_paint", {"name": "soot", "channels": {"albedo": {"value": [0.012, 0.011, 0.010]}, "roughness": {"value": 0.92}},
                                "masks": [{"kind": "region", "params": {"center": [0, -0.5, 0.13], "radius": 0.6, "falloff": 0.7}},
                                          {"kind": "noise", "params": {"scale": 0.15, "octaves": 4}, "op": "multiply", "lo": 0.15, "hi": 0.45}]})
layer = paint_layers("step_paint")["layers"][-1]["node"]
set_keyframe(node=layer, param="opacity", frame=0, value=0.0, interpolation="constant")
set_keyframe(node=layer, param="opacity", frame=14, value=1.0, interpolation="constant")  # paint starts at a frame this way
swap("step", soot["node"], **TRIM)
create_camera(name="close", eye=[-2.2, -3.3, 1.75], target=[-0.5, -0.1, 0.72], fov=40)
look(scene_image(detail=400, camera="close", paint=True, frame=20))  # after the launch; at frame 0 it is still clean
```

## Now make your own

Keep the order: one big curve cut from thick plate, layers and gaps, the inside, bolted parts, light, marks. Look at every step with
`detail=400` before the next one, and ask what a builder of the real thing would have done. Then check:

- Are there three or more depths, with gaps that cast shadows?
- Does every edge have a small bevel, and is every soft seam something that melts together in life?
- Could a real person build it, bolt it on and take it off?
- Does it still read in a small picture, before any light or paint?
- Do the marks tell what happened, and where it came from?
