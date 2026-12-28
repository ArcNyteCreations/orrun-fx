# Cloth engine (phase 2, first milestone)

This is the garment side of phase 2: sewing-pattern garments, straps and rigid hardware, solved with the ZOZO
contact solver (the hero backend) or Newton's VBD solver, and plugged into the coupling layer. Destruction (the other
half of phase 2) comes later.

## Backends

| Backend | Use it for | Notes |
| --- | --- | --- |
| `zozo` | Hero garments, stiff leather, layered outfits | ZOZO contact solver (st-tech `ppf-contact-solver`, Apache 2.0): implicit, intersection-free contact for shells, rods and solids. Holds stiff leather at its real bending rigidity: a leather cantilever lands on the elastica at 1x, 10x and 100x stiffness, at any resolution, where VBD and position-based rods droop. CUDA on Windows and Linux (native, no WSL), plus a CPU backend. Colliders must be keyframed (`AnimatedBox`): coupling is one way. |
| `vbd` | Fast previews, cloth pushing simulated rigid bodies | Newton VBD. Two-way lagged coupling with rigid bodies. Under-converges on stiff leather (see known limits). |
| `unified` | Two-way groups (rigid bodies, gas, MPM, bodies that change shape), stiff leather | The unified Slang solver (`solid/`, `solvers/cloth_unified.py`) on the sims' Vulkan device: projected-Newton steps with a PCG solve per substep, dihedral bending calibrated on the elastica (leather cantilever within 1.2-2.5% at 1x/10x/100x), contact that never tunnels (per-vertex conservative bounds), cloth-cloth contact on. Tier name **Unified**. See below. |
| `nedo` | Fast previews of soft garments in the app | NeDO (NVIDIA's learned cloth optimizer, `zhojyu/nedo`, Apache-2.0) in VBD's step: 8-15x faster per frame than VBD on a 4090, no layer or self pass-through. Soft sheets only, not repeatable; VBD takes over by itself for the rest (see "NeDO" below). CUDA, its own Python environment (the `nedo` component). |
| `auto` (default) | | In the app's live view (fast runs, CUDA, NeDO installed) `nedo` when the scene suits it; otherwise, and always for repeatable runs, bakes, gates and tests, `zozo` when it is installed and no simulated rigid body is coupled into the cloth, else `vbd`. |

**One solver per contact group.** Garments, straps and hardware that can touch (an attachment, the same
`group` name, or placement bounds within 15 cm) form a *contact group*, and each group runs on one solver. Under `auto`:
a group that needs two-way coupling (rigid hardware riding on it, or a rigid body, hair, field or gas that can reach
it) runs on VBD (tier name **Fast**); every other group runs on ZOZO (**Hero**), all of them in ONE ZOZO scene; NeDO
(**Preview**) takes soft groups in the app's live view. Props and hardware never move into ZOZO by default: rigid
contact on cloth costs about 100x more per frame there (probe, 4090). Pin an item with `set_param(name, "pin", "zozo")`;
its whole group follows (two different pins in one group: the first wins and `cloth_plan` says so). The scene-wide
`cloth_backend` still works: when not `auto` it pins every group. `cloth_plan()` and `get_object(...)["cloth_solver"]` show
"Auto -> Hero" with the one-line reason; an unavailable pick says why and offers the nearest option. Groups on different
solvers that sit near each other are ordered heavier first (`cloth_plan()["handover"]`); a solver that cannot take
a moving cloth mesh as a collider yet is listed under `stats()["cloth"]["handover"]["not_applied"]`. Code:
`cloth/groups.py` (plan), `solvers/cloth_groups.py` (several solvers behind the name `cloth`).

**Unified.** The groups `auto` gives the Fast tier go to the unified solver instead, when it takes everything in the group (`cloth_unified.scene_refusal`: not yet
hardware moved by keys, drags and releases, springy attachments, cloth resting on hair; those groups stay on VBD
and say why). Rigid hardware rides on it (`solid/rigid.py`). A free piece the cloth is attached to (a buckle on a
strap's end, a charm, a weight) is solved together with the cloth: its attached points are points of the piece, so
the strap feels the piece's true weight and swing, whatever it weighs. "auto" gives such groups to this solver. A loose piece the strap
only runs through takes its own implicit step after the cloth's. Strap points on a buckle bar also check points
along their edges, so a 4 mm bar cannot slip between points a centimetre apart. Hero groups stay on ZOZO until the unified solver is trusted (`groups.UNIFIED_HERO`,
after two green nightlies of the side-by-side runner, `experimental/unified-solver/side_by_side.py`). It builds the
scene exactly as VBD does (the same Newton model, read as plain arrays), so straps, seams, sewing, attachments to the
world, static and animated colliders behave the same; field parts are read straight from their bricks inside the
contact solve (no mesh, no push-out pass); a rigid body that lands on cloth gets back the
force that really changed the cloth's momentum (`sd_react`), never the barrier force of a squeezed point. Bodies under
tight garments (`coupling/body.py`): the flesh solver hands over its skin every substep (`BodySurface`, the shape may
change), the cloth hands back the force and pressure it put on each skin point (`BodyContact`, capped at 8 kPa), and
`take_turns(cloth, flesh, frames)` bakes the two together. Water and air push back too (format 20+): in FLIP water
the cloth is a porous sheet that follows the water's flow through it and hands the water the opposite impulse, and
in a gas domain the air drag's opposite impulse goes into the air, so a swinging sheet stirs still air. Tests: `tests/solid` (lavapipe, in `simkit-tests.yml`).
Plan and gates: [plans/unified-solid-solver.md](plans/unified-solid-solver.md); hung hardware:
[plans/hung-hardware.md](plans/hung-hardware.md).

**What still needs VBD.** Hardware moved by keys; drags, releases and springy attachments; cloth resting on hair;
free hardware hanging on cloth in a group with a modeled piece (`shape="mesh"`), or on
points something else holds too; NeDO's sewing and its fallback;
machines with no Vulkan device, and a unified solver that fails to build. The unified solver also builds its scene
with VBD's code (`UnifiedClothSolver` extends `cloth_vbd.ClothSolver`).

Pick one for the whole scene with `set_settings(cloth_backend=...)` over MCP, `Scene.settings.cloth_backend`, or
`python -m orrunfx.cloth.gate --backend zozo`.

**Orrastra's own ZOZO build.** Orrastra ships ZOZO with its own patches (`packaging/zozo/*.patch`), which add
buckling (Marvelous Designer's buckling ratio) to shell bending: `SheetMaterial.buckle_ratio` (share of the
bending stiffness kept, 1 = off) and `buckle_curvature` (1/m, past which a fold softens). The force is exact; the
Hessian is scaled by the same secant ratio, so it stays PSD and Newton converges to the buckled shape. Upstream
does not take pull requests, so the patches stay ours (Tora's decision, 2026-12-12). `zozo-release.yml` builds
the patched solver (Linux and Windows, CUDA and CPU) with upstream's own build scripts and publishes it as a
`zozo-...` release of this repository; setup and `python -m orrunfx.solvers.cloth_zozo install` take it in
preference to upstream's release. CI's ZOZO job applies the same patches. `cloth_zozo.has_buckling()` tells
whether the loaded ZOZO carries them; a material that buckles is refused on one that does not.

**Installing ZOZO.** Setup installs it (`python -m orrunfx.solvers.cloth_zozo install --dest DIR`). By hand on
Windows, download the latest `zozo-...` release of this repository (or upstream's, without buckling, from the
[ZOZO releases page](https://github.com/st-tech/ppf-contact-solver/releases)) and unzip it (no Python, CUDA toolkit or
admin rights needed). From source (Linux, or any OS for the CPU backend): clone the repository and run
`cargo build --release --features cpu` (or `cuda`) with `CARGO_TARGET_DIR=target/<backend>`. Then
`pip install -e ".[zozo]"` for the Python packages its frontend imports, and set `ORRUNFX_ZOZO_ROOT` to the ZOZO
folder (and `CARGO_TARGET_DIR` to the build, for a source build). CI builds the CPU backend from a pinned commit and
runs the ZOZO tests (`-m zozo`). A packaged release carries a `.ppf-selfcontained` marker that makes ZOZO refuse
every write outside its own folder, for the whole Python process; Orrastra deletes it when it installs or loads ZOZO,
so caches and renders can go anywhere.

## NeDO: fast previews of soft garments

Owner decision 2026-12-15, after a head-to-head with VBD on a 4090 (project files `cloth/nedo-vs-vbd/SUMMARY.md`):
NeDO previews soft garments, VBD takes over automatically for everything else, ZOZO stays the hero solver.

- **What runs it.** `cloth_backend="nedo"`, or `auto` in a preview: the app's live view (`Engine.preview`, which the
  app's window turns on) in fast runs on a CUDA GPU with the `nedo` component installed. A bake (`simworker`), a repeatable run,
  a gate and `Simulation()` without `preview=True` never pick it.
- **How it plugs in** (`solvers/cloth_nedo.py`). `NedoClothSolver` is the VBD solver with its time step handed to
  NeDO: the scene builds into the same Newton model, dressing (sewing) runs on VBD, then NeDO takes one implicit
  step every 4 substeps (12 a frame at 24 fps, 15 iterations). NeDO runs in its own Python environment (PyTorch,
  Triton, the pinned NeDO tree with its weights) as a subprocess, `solvers/nedo_worker.py`; each step sends
  positions, velocities, collider vertices and pin targets and reads positions and velocities back. Mapping is
  exact where the energies share a form: NeDO's per-hinge bending weight is VBD's per-edge `ke` times the rest
  length, masses are copied, a constant external force over a step (hair pushing a hood, air drag) is a velocity
  kick of h f / m. NeDO has one material per model: the area-weighted mean.
- **When VBD takes over** (the reason is in `stats()["cloth"]["nedo"]["fallback"]` and is a `sim_health`
  warning): rigid hardware (buckles, rings), snaps, drags and pins that let go, springy attachments, laced seams,
  sheets stiffer than 3e4 N/m stretch or 1e-4 N m bending (leather and webbing: erratic on the cantilever), sheets
  more than 10x apart in stretch, moving air (gas field), field parts as colliders, cloth pushing rigid bodies
  back, repeatable runs, a device that is not CUDA, NeDO not installed, or the NeDO process failing mid-run
  (VBD carries on from the last good step).
- **Known gaps.** Not repeatable run to run (a tunic differed by 40 mm between runs), erratic on stiff bending (a
  retrain on our stiffness range is the option), no sleeping or off-screen freezing while NeDO runs (it solves
  every piece every step), and no checkpoints of a NeDO run (as with ZOZO, a recording of one keeps its frames but
  cannot resume mid-run). If "auto" picked NeDO and the build shows it cannot run the scene after all (a moving
  body, a collider it cannot take), "auto" chooses again without it (ZOZO or VBD). A NeDO process that stops
  answering for a minute is stopped and VBD carries on.
- **Tests.** CPU: the mapping (`tests/solvers/test_cloth_nedo.py`), the fallback rules and the worker protocol.
  GPU (`-m nedo`; gpu-tests.yml installs the component on main, nightly, by hand, and on PRs
  labelled `gpu` and `nedo`): the hood-over-hair gates one and two way on NeDO, a
  layered tunic and cloak with no cloth through cloth, and the speed against VBD.

**How the adapter maps things** (`solvers/cloth_zozo.py`): each garment is one shell object, its seams are ZOZO
stitches, and its bending rest shape is the flat pattern. Sewing runs without gravity, friction or momentum
(quasi-static), then they come on. Straps are shells, hardware pieces are stiff solids with their material's density,
and strap ends are held on hardware with ties (exact, no stiffness). Keyframed colliders and anything riveted to them
follow pin scripts sampled from their keys. Materials map as `density` = areal density, `young-mod` = stretch /
density with the StVK membrane, and `bend` = 1.2e5 x D / density (calibrated against the elastica). ZOZO runs as a
separate process held between frames; Orrastra advances it one frame at a time and reads the vertices back.

## What works

| Piece | Where | Notes |
| --- | --- | --- |
| Physical material library | `orrunfx/cloth/materials.py` | Sheets (silk, cotton, denim, spandex, cryosuit shell, nylon webbing, leather, rubber) and rigids (steel, brass, aluminium, titanium, plastic, wood). SI units per unit area, so a material behaves the same at any mesh resolution. Each preset names a look for the renderer. `list_materials` over MCP. Sheets can bend more stiffly along one grain (`bend_weft_scale`, `bend_warp_scale`; u is the weft), on ZOZO. |
| Flat sewing patterns | `orrunfx/cloth/pattern.py` | Any simple polygon outline (concave too) is meshed with a hexagonal lattice and Delaunay triangulation; every outline segment is checked to be a mesh edge. Seamed edges get matching vertex counts so seams pair one to one. Edges can be cubic Béziers (`Panel.curves`: necklines, armholes, curved hems), their points spaced evenly along the curve; square holes punch through a panel (`Panel.holes`). Darts (`Panel.darts`: edge, at, width, depth) cut a wedge into a straight edge and are sewn shut with the seams, so a flat panel takes a curve (a waist or bust dart); the edge keeps its number and point count. Inner darts (`Panel.inner_darts`: u, v, width, length) cut a diamond out of the panel's inside and sew its two sides shut, tip to tip (a fitted waist with no seam there). Straight fold lines (`Panel.folds`) are followed by the mesh exactly, with a rest fold angle (ZOZO): a cuff, a lapel, a crease; a fold end on the outline takes over the outline point nearest it, so seam point counts stay the same. |
| Panel placement | `Panel.position / rotation / wrap_radius / cone_apex` | Panels are placed around the body and can be rolled around a cylinder, or a cone (flared skirts, capes, A-line robes), before sewing; both rolls keep every length of the flat pattern. The **flat pattern stays the rest shape**: no wrinkles or stretch baked in from a draped mesh (the lesson from the NeDO tests). |
| Sewing | `Seam`, `Garment.sew_time` | During the sewing phase gravity and friction are off, velocities are damped and each seam is drawn shut at a steady pace (seam rest length shrinks from the starting gap to zero), as in Marvelous Designer. Then gravity and friction come on. Edges of different lengths gather: points pair at the same share of each edge, so a ruffle twice as wide gathers into its band (Marvelous Designer's M:N sewing). `Garment.tacks` (`Tack`) stitch one point to another ("panel:edge:k") the same way: a corner caught up, a cuff turned back. |
| Shrinkage and gathering | `Garment.shrink_weft / shrink_warp`, `Attachment.gather` | A garment's rest shape shrinks across (weft) or along (warp) during sewing, as Marvelous Designer's shrinkage: a belt cut loose enough to start clear of the layers under it cinches them. A gathered pin pulls a waistband or drawstring in towards its collider while sewing. ZOZO does both while sewing; VBD starts the garment already shrunk and ignores gathering. |
| Inflation | `Garment.pressure` | Pressure in pascals on a closed garment (pillows, puffer baffles), ZOZO only. Each panel's faces are turned to point away from the garment's middle, since ZOZO pushes along each face's normal; ZOZO's `pressure` is three times the pascals (calibrated: a free sheet accelerates at p / (3 x areal density)). |
| Layer order | `Garment.layer`, `Panel.layer`, `Garment.contact_offset`, `orrunfx/cloth/layers.py` | As Marvelous Designer's layers: 0 next to the body, higher numbers outside; a panel can sit on a higher layer than its garment (a patch pocket). Before the run starts, any part of a higher layer that its placement left inside, or within 4 mm of, a lower layer is pushed out, away from the nearest body point (or the garments' middle axis with no body), and the push fades over 6 cm of cloth around it so the sheet moves smoothly. A pushed garment rests as cut, so it pulls back in onto the layer under it. ZOZO's contact then never lets the layers cross; on VBD they hold only with self-contact on. `contact_offset` (m) is ZOZO's contact offset (a larger contact radius on VBD): stacked layers sit that much apart, like thick wool over a shirt. |
| Describe an outfit | `orrunfx/cloth/outfit.py`, `describe.py`, `dress` and `plan_outfit` commands | See below. |
| Straps | `Strap` | A strip of sheet material between two points; `across` sets which way its width faces. |
| Hardware | `Hardware` | Rigid pieces with density from their material; solved in the same implicit solve as the cloth, so a heavy buckle drags its strap and the strap holds it, with no lag. `shape` "box" (solid) or "frame" (a buckle frame a strap passes through: a rectangular ring `bar` wide, opening along local z, `slots` 1 or 2 as on a slide). `fixed` holds a piece where it is (riveted to something solid); with `keys` a fixed piece is moved (ZOZO). `prong` adds a buckle's tongue. `shape` "mesh" is a modeled piece (ring, D-ring, clasp, plate) from an OBJ, USD or glTF/GLB file (`source`, `prim`, `scale`; glTF is turned from Y up to Z up) or inline `points` and `triangles`; it must be a closed surface, and its volume gives its mass. |
| Attachments | `Attachment`, `attach` command | Pin a strap end or a garment edge (or one point of it) to the world, a hardware piece, or a collider. `length` pins a patch (riveted or stitched, holds bending) instead of one row (a hinge, like a strap looped over a buckle bar). Hard or with a stiffness. |
| Animated colliders | `AnimatedBox`, `solvers/animated.py` | Keyframed boxes (position, rotation) for simple props and stand-in bodies. Driven by the clock, they push every solver coupled to them. |
| Character bodies | `MeshCollider`, `import_character`, `scene/usd_character.py` | Triangle-mesh bodies the cloth collides with, from USD: an InsideOut character package (its collision proxy) or a shot that animates it, skinned with UsdSkel at every time code so the body deforms through the shot. Still or moving on `zozo`, still on `vbd`. Also inline points and triangles for props. Uses `usd-core`, a core dependency. |
| Coupling | `solvers/cloth_vbd.py` | Colliders of other solvers are mirrored as kinematic bodies that keep moving between sync points. Contact forces the cloth puts on them are averaged over the sync interval and sent back (lagged two-way), so cloth weighs on a rigid crate. A body coupled to several solvers gets the sum of their reactions. |
| Air drag | `ClothSolver(air_drag=...)` | Per-triangle air resistance, strong against the face and weak along it. Wind fields (phase 3) plug in here. |
| Backends | `settings.cloth_backend` | `zozo`, `vbd`, `nedo` and `auto` (see above). |

## Describe an outfit

`dress("a knee-length linen tunic with long sleeves, a leather belt with a brass buckle, a pouch, a knife and a
canteen, and a wool cloak")` builds the outfit in three steps:

1. **Words to a spec.** `plan_outfit` (or `describe.parse_outfit`) turns the sentence into an outfit spec and reports
   every word it used, assumed or ignored ("boots: not supported yet"). An agent can also write the spec itself, for
   example from a picture it has looked at, and pass it to `dress(outfit=...)`.
2. **Spec to sewing patterns.** Each piece is drafted from the body's measurements as real flat panels: front and back
   with armholes and a neckline (round, V or boat), sleeves whose caps match the armholes, flare as a share of the
   length, skirts as two flared panels, trousers as a front and a back panel per leg with a crotch extension, a cape
   as a sector of a circle, a belt as a strip. A top can have a stand collar (a front and a back band) or a two-piece
   hood; their bottom edges are cut in segments as long as the neckline edges they are sewn to. Pieces are placed
   around a box mannequin in layers (skirt or trousers, then top, then belt, then cape), each rolled onto a cylinder
   or cone just clear of what is under it, and seams are oriented so the nearer ends sew together.
3. **Sewing and wearing.** The sewing phase closes the seams, the belt shrinks across to cinch the top at the waist
   and rests on the hips, the skirt's and trousers' waists are drawn onto the waist like a drawstring, the cape is
   pinned along its top, and belt items hang from the belt: pouches and sheaths are tied to it, a canteen hangs on a
   short strap from a ring. A belt with a buckle is threaded through it like a real one: the buckle is a frame
   standing across the belt at the front, one end of the band is tied to its bar, and the band goes once round
   (`Panel.path`, a row laid along a line by arc length) and out through the frame's opening, its 7 cm tail
   lying over the tied end. The frame has a prong across its opening, and the band a hole punched where it passes
   through (`Panel.holes`, square holes in any pattern piece, the mesh graded finer round each), laid round the
   prong with clearance on every side. Nothing else holds the band: sewing shrinks it to the waist, it cinches
   against the prong and stays up, on the mannequin and on a real body (base body: seams 9 mm, belt settles 2.5 cm
   onto the hips over 3 s). `Attachment.where` "panel:@share" (a line across a panel) can still hold a band to
   hardware directly; ZOZO ties points inside a frame's opening to its eight outer corners.

**Trousers start around each leg.** Rolled around the whole body, a trouser panel's inseam would have to pass
between the thighs to close, and the solver locks up there. So each panel's rows are laid around the body's parts
instead (`Panel.rings`, see `pattern.arrange`): below the crotch around its own leg (a superellipse that hugs the box,
so the two legs' tubes do not touch), at the crotch around the hips with the crotch extension laid in under the body,
and above it around the hips. Every seam then starts within 2 cm. The start pose is not the cut shape, so the ZOZO
adapter gives the solver the flat pattern as the rest shape (`set_rest_vert_anim`); a shrinking belt in the same scene
then shrinks through its rest shape too. Trousers are meshed at 4 cm or finer: coarser cloth locks up between the
thighs while the waistband draws in.

**For an agent or a vision model:** `plan_outfit` also returns the spec's JSON Schema (`outfit.outfit_schema()`), so a
model that looks at a picture can fill in every field, not only the ones the sentence named.

The spec:

```
{"name": "kestrel", "resolution": 0.035, "motion": "still | sway",
 "body": {"height": 1.75, "chest": 0.96, "waist": 0.80, "hips": 0.98, "arm_angle": 45, "position": [0, 0]},
 "pieces": [
   {"kind": "top", "name": null, "material": "linen", "length": "waist | hip | thigh | knee | calf | ankle",
    "sleeves": "none | short | elbow | forearm | long", "neckline": "round | v | boat", "fit": "fitted | regular | loose",
    "sleeve_fit": "fitted | regular | loose | null", "collar": "none | stand | shirt", "hood": false, "flare": null},
   {"kind": "skirt", "length": "knee", "fit": "regular", "rise": "low | mid | high", "flare": null},
   {"kind": "pants", "length": "thigh | knee | calf | ankle", "fit": "regular", "rise": "mid", "flare": null},
   {"kind": "cape", "length": "knee", "flare": 0.3},
   {"kind": "belt", "material": "leather", "buckle": "brass | null",
    "items": [{"kind": "pouch | sheath | canteen", "material": null, "side": "auto | left | right | front | back"}]}]}
```

Defaults: trousers are ankle length in cotton with a mid rise; a skirt sits low; everything else is hip length.
Up to four tops with a name each (see [Tailoring](#tailoring)), a coif under a cloak, else one of each kind; trousers and a skirt not together yet.

The mannequin is boxes (chest, waist, hips, neck, head, arms in an A-pose, legs) sized from the measurements, named
`<name>_torso`, `<name>_waist` and so on, so the outfit can be posed or swapped for an animated character later. The
character faces -y; its left is +x.

### Outfit gate

`python -m orrunfx.cloth.outfit_gate --backend zozo` dresses the sentence above through MCP calls only and checks:
the sentence became the right garments and hardware, seams shut (under 12 mm), no cloth inside the body, fabric
stretch p99 under 5 % (the cinched belt under 10 %), the belt cinched in by more than 20 % and resting on the hips,
the buckle in front and the items hanging from the belt, the tunic's hem at the knee, the cloak behind and pinned, and
(with `--motion sway`) the tunic following the body. Last CPU run (resolution 0.04 m, 1.5 s still, 2252 points):
passes in about 150 s; seams 7.5 mm (the widest is where the sleeve cap, shoulder and armhole meet in the A-pose),
tunic stretch p99 1.1 %, belt cut 1.41 m and worn 1.08 m, hem 0.3 cm from the knee.

## Gate

`python -m orrunfx.cloth.gate --device cuda:0` builds the shot through MCP calls only: a two-panel tunic (sloped shoulders,
neckline, side seams) sewn onto a torso-and-neck stand-in that then sways, rises and turns, with two leather straps
riveted to the hips carrying a brass and a plastic buckle. Ten checks: finite, seams shut, tunic rests on the shoulders,
follows the torso, no cloth inside the body, fabric stretch, strap stretch, pins hold, heavy buckle loads its strap more,
buckles hang below the roots. It runs as a regression test (`tests/coupling/test_cloth_gate.py`) on CPU in CI.

Last CPU runs (resolution 0.04 m):

| | VBD (48 substeps) | ZOZO |
| --- | --- | --- |
| Time for 3.5 s | about 140 s | about 65 s |
| Seam gap | 0.2 mm | 2.1 mm (stitches close to contact distance) |
| Tunic follows the torso | within 1.5 cm | within 0.4 cm |
| Tunic stretch p99 / worst | 0.5 % / 0.9 % | 0.15 % / 0.4 % |
| Brass buckle strap tension (weight 1.33 N) | about 10 N (under-converged) | 1.52 N (buckle plus strap) |
| Pins | within 0.06 mm | exact |

## Modeled hardware

`Hardware(shape="mesh", source="d_ring.obj", scale=0.01)` brings in a piece modeled in Blender or anywhere else: an
OBJ (polygons are split into fans, texture and normal indices ignored) or a USD mesh (`prim` picks it; transforms and
the stage's metres per unit are applied). Points written twice along texture seams are merged. The surface has to
be a closed solid, every edge shared by two triangles running opposite ways, and a piece authored inside out is
turned outward; an open or torn mesh is refused with the number of open edges, since a piece with holes has no volume
and so no mass. The piece's own coordinates are kept: `position` and `rotation` place its origin.

On ZOZO the piece is filled with tetrahedra by fTetWild (`pytetwild`, MPL 2.0, in the `zozo` extra), one thread so
it meshes the same way every run, and solved as a stiff solid like the other hardware, so a strap can pass through a
ring's hole and the ring hangs on it (`tests/cloth/test_mesh_hardware.py`). VBD collides with the surface as a
solid Newton mesh. Hardware stiffness on ZOZO is `young-mod` 3e4 per density (steel reads as E = 2.4e8 Pa, rigid under
strap loads); stiffer solids made ZOZO's solve under-converge, and a dropped buckle sank at 1 cm/s instead of falling.

## Straps through buckles

A buckle frame is `Hardware(shape="frame")`: a rectangular ring in its local xy plane, `bar` wide, with the strap's way
through along local z (`slots=2` adds a centre bar, as on a slide). A strap goes through it by being laid through
it: `Strap.path` lists points the strap passes on its way from `start` to `end`, so it can start threaded and
folded back. A laid strap is not stretched (each row sits at its arc length along the path) and rests straight and
flat, so it bends back towards straight as it would. On ZOZO the strap then slides through the frame by contact
with the frame's friction; nothing else holds it, so it can be pulled through, tightened or let out.

```python
Hardware("buckle", (0, 0, 1.0), (0.022, 0.01, 0.003), material="steel", shape="frame", bar=0.005, fixed=True)
Strap("strap", (0, -0.02, 1.0), (0, 0, 1.15), width=0.025, across=(1, 0, 0),
      path=((0, -0.05, 0.95), (0, -0.05, 0.80), (0, 0.05, 0.80), (0, 0.05, 0.95), (0, 0, 0.985), (0, 0, 1.03)))
```

That strap is stitched beside the buckle, loops down round a post, and comes back up through the slot; a hand pulls
the tail 16 cm and the loop cinches up snug under the post (`tests/cloth/test_buckles.py`). A strap pulled through a
fixed buckle carries the pull to a weight on its other end, straight or from the side, and stays in the slot.
Rules: the strap must not start touching the frame or a box it is tied to (ZOZO refuses a scene that starts
intersecting), and the slot must be wider than the strap and taller than its thickness.

### Latches

A latch is a part through a hole in the strap. `Strap.holes` punches square holes on the strap's centre line
(`(distance from the start, size)`; the mesh gets grid lines on their edges). `Hardware.prong` adds a buckle's
tongue across a one-slot frame: a strap laid through the frame with a hole at the frame holds on the prong by
contact alone. To let go on cue, make the tongue its own fixed piece and move it with `keys` (position and
rotation per time, held at its pose until the first key): swung down about its end, the way the load pulls,
it slips out of the hole and the strap slides away through the buckle. Pulling a loaded pin straight out
along its axis drags the strap with it by friction, as a real one would. In `tests/cloth/test_latches.py` a
weight on a strap through a buckle falls with no latch, hangs on a prong, and falls once the tongue swings out.

## Character bodies from InsideOut

InsideOut publishes each character as a versioned USD package (its `docs/USD_PACKAGE.md`): plain-text USD,
Z up, metres, a `SkelRoot` with a UsdSkel skeleton, and a collision proxy at `/<Name>/Geo/<Body>_Proxy`
(purpose "proxy", `insideout:collider = true`) that inherits the body and so skins with it.
`import_character(path)` adds it as a `MeshCollider`:

- `path` is the character's folder (the newest version in `versions.json`), a package's root `.usda`, or a
  shot that sublayers or references the package and binds a `SkelAnimation`.
- The proxy is fan-triangulated and posed with UsdSkel at every time code of the shot (`start` is the time
  code at t = 0); the ZOZO backend then drives the body through those poses, so cloth on it rides along.
- A body is also an attachment target: `attach(object, where, target=<body>)` holds the points where they
  are on the body, following their three nearest body points as it is skinned (a strap riveted to the
  chest leans with it). On VBD the body is still, so this is a pin.
- The result also gives the package's measurements (`insideout:measure:*`: height, mass, BMI, age), its
  version and bounds, and `body`: girths taken from the mesh the way a tape would (`cloth/fit.py`: the
  body is cut with planes, the girth is the torso loop's convex-hull perimeter; hips the widest between
  46 and 56 % of the height, waist the narrowest between 58 and 68 %, chest the widest up to the armpits,
  plus the A-pose arm angle). Pass it as an outfit spec's `body` and the patterns are drafted to that
  character. The base body measures 86 / 69 / 90 cm, arms 46 degrees down, in 0.6 s.

### Sewn clothes on your people

`dress("a wool tunic with long sleeves", character="Ann")` cuts the patterns to a person made in the app (Add > Person), and
`fit_outfit("Ann")` sews them on. In the app: the Person page, Clothes, **Sewn outfit**, **Describe Outfit**. Both use ZOZO.

- **Cut to the body at rest**, arms out, whatever pose the shot starts in (`cloth/outfit.py character_frame`, with `fit.mesh_frame`).
  The shoulder line follows the slope of the person's own shoulders, and a neckline is never narrower than their neck.
- **The fitting run** (`cloth/worn.py fit`): the outfit is sewn on the resting body, piece by piece (one left with a seam over 2 cm open is sewn once more, slower), and settles; then the body moves to the pose the
  shot starts in and the clothes follow. Both shapes are kept in the scene (`Scene.outfits`), so the shot starts dressed on its first
  frame, and a new first pose needs only the second half again. A change to a pattern, a fabric or the body makes the kept shape stale:
  the panel says so, and a simulation asks for Fit Outfit instead of starting from a wrong shape.
- Moving the person or giving them another place to walk from needs no new fitting. Walks, poses and lines after the first frame never do.
- Waistbands, belts and cloaks hang from the person's own skin, not from boxes.
- `list_worn` says who wears what and whether it is fitted, `take_off_outfit` removes it. Stop fitting in the person panel ends a run and keeps the old shape.
- Changing the person's age or build cuts the outfit again for the new body; fit it again after that.
- **Guides**: `arrangement_points(character)` lists the points of a person a pattern piece can be put on (`arrange_panel`, or a click in the
  3D view while arranging). `add_body_guide` adds your own between two joints, for a tail, a bag strap or a thick coat.

**In final renders** (`cloth/finish.py`) a garment's seams are closed, the sheet is smoothed (`subdivisions`, Loop's scheme, corrected so
that it does not shrink), and it gets its thickness (`solidify`, with Blender's Thickness, Offset and Rim) and its topstitching as thread.
`set_cloth_finish`, or "In final renders" in the sidebar, changes these; the simulated frames stay.

**Where a pose closes on itself** (`solvers/skin_folds.py`). Lower the arms and the skin of the armpit shuts on the sleeve. A body that
only does as it is told catches the cloth there and the solver never arrives, so the skins are drawn back just as far as the cloth needs, the
flesh there is held by springs instead of fixed (`FLESH`), and the few triangles right in the crease are left out. Cloth in such a fold lies
between two skins, out of sight. Hands wear smooth mittens while cloth is near them (the hull of the hand), so a skirt isn't caught between
fingers.

### Tailoring

Each of these is a setting of a piece in an outfit's spec, and most are words Describe Outfit knows (`cloth/tailor.py` cuts them):

| Setting | What it makes |
| --- | --- |
| several `top` pieces with a `name` each | Layers, up to four: shirt, gambeson, coat. Each goes on over those under it, from the skin out. `layer` changes the order |
| `opening: front`, `closure`: buttons, zipper, clasp, none | Coats, doublets, jackets. `closed_to` says how far down; `buttons` how many; `button_style` which |
| `sides: open` | A tabard: front and back joined at the shoulders. `fit: fitted` ("a narrow tabard") hangs as a straight strip, a little wider than the neck |
| `hem: ragged` | Tops, plain skirts and capes: the hem is torn into tatters, short ones and a few long rips, the same way every time. Words: ragged, torn, tattered, frayed |
| kind `scarf` | A wide tube drawn in round the neck, so that it lies on the shoulders in folds, over a cloak too; not with a hood. Words: scarf, snood |
| `collar: stand` or `shirt`, `cuffs: band` or `turned`, `pockets` | Collars, cuffs, patch pockets |
| `pleats: knife` or `box` on a skirt | A kilt, a box-pleated skirt. The pleats start already folded |
| `interfacing` (width) | The strip along a closed front that is stiffened from inside, as tailors do it, so the front lies flat: 8 cm unless you say so, 0 for none |
| `quilt` (channel width), `binding` (a fabric) | Padded channels with their stitches; a tape round every open edge |
| a cape with `around` and `hood` | A cloak round the shoulders, gathered into a neckband. A plain cape on a person from the app is cut the same way, with less of the front covered |
| `swept` | Capes: thrown back behind the shoulders, so the arms and what is worn under it stay in view. Its neckband is cut to go round the collars under it and pinned lightly along them, below the chin. Words: thrown back, swept back |
| `colour` | Any piece: [red, green, blue] from 0 to 1, for its cloth or leather. Words before a piece: black, dark brown, charcoal, dark red and so on; "dark mail" darkens the metal |

**With plate armor** ([ARMOR.md](ARMOR.md)) cloaks, capes and scarves go over the plates: they are cut clear of them and rest on them as they
move. Fit the outfit again after changing the armor. As soon as anything else is in the outfit (a gambeson, mail, a tabard), all of it is worn
beneath the plates and does not meet them.

**Arm room.** Many motions swing a hand right through the hip. A dressed person's arms are therefore held a little further out, just
enough for the cloth between arm and body: the clothes set how far (`arm_room` on the character, in metres; "Arm room" under Sewn outfit in the
person panel). 0 turns it off, and the arms then move exactly as animated.

`set_garment_trim` changes quilting, binding and mail rings later without fitting again, `list_closures` and `set_closure` open or close buttons and
zippers during the shot, and `save_outfit` / `load_outfit` keep an outfit in an `.outfit.json` file that any person can put on: the pieces are
cut again to whoever wears them. Keys of the file this version does not know (such as `armor`) are kept as they are.

### Chainmail

The fabrics **mail** (steel) and **mail_light** (aluminium). By words: chainmail, hauberk, haubergeon, byrnie, coif, chausses, "a mail skirt".

- `cloth/mail.py` works out from the rings alone how European 4-in-1 mail can lie: rows of rings leaning one way and the next row the other,
  each ring through four others. For the ordinary ring (8 mm hole, 1.5 mm wire) a row opens to 1.56 times its cut size and closes to a third of
  it, while the rows themselves pull straight within 8 %. Nothing is fitted by hand.
- The solver moves a sheet of the mail's weight (9.9 kg per square metre) that closes almost freely and locks where the rings do. Rows run round the
  body, as on a real shirt. ZOZO only. Hung for a second, a 30 cm piece got 3.7 % longer across its rows and 49 % longer along them.
- Final renders and USD draw every ring, as copies of one: each leans as far as the mail is open where it hangs. `set_garment_trim(ring_inner=,
  ring_wire=)`, or Ring size and Ring wire in the sidebar, changes them; the hole must be 4 to 12 times the wire.
- Limits: along and across lock apart from each other (real mail opened all the way is a little shorter), the weight stays the ordinary ring's when
  the drawn size changes, rings of neighbouring panels meet at the seam without being linked, and the viewport shows the sheet, not the rings.

### Dressing an outfit on a character

Give an outfit spec `character: <body name>` (a still mesh collider in the scene) and `dress` drafts and
places it on that body instead of on the box mannequin. A box mannequin cannot simply be swapped in: on
the base body its boxes stand up to 13 cm out of the skin. So `fit.mesh_frame` reads the mannequin frame
off the mesh itself:

- **Levels** from horizontal cuts: the crotch is the first cut whose largest loop surrounds the body's
  axis, the shoulders where the cut narrows to the neck above the armpits, knee and ankle by proportion.
- **Layout sizes** are the body's own reach at each level (shrunk by 2^-1/4, because garments are laid on
  power-4 superellipses around the boxes). The legs are followed cut by cut (`Frame.leg_at`), since a real
  stance leans them out towards the feet, and a waistband slides onto the waist's own outline
  (`Frame.waist_quarter`, the cut's convex hull) rather than onto a box.
- **Anchors** (torso, waist, pelvis, neck) are boxes that fit inside every cut over their span (85 % of
  the largest), so they never touch the cloth. They only carry what hangs from the body (a waistband's
  slide); the mesh itself is what the cloth rests on.
- **Arms** are followed, not assumed straight (`fit.trace_limb`): from the upper arm the mesh is cut
  across the arm's own direction every centimetre, the next centre is the middle of that cut, and the
  direction turns with the centres, so the trace goes round a bent elbow and stops at the fingers. That
  gives the arm's centre line, its true thickness (a level cut through a leaning arm reads it too thick),
  the upper-arm girth the sleeve is cut to, and the wrist (the thinnest place in the far half). A sleeve
  then starts as a bent tube around that line (`Panel.spine`, `pattern.spine_points`): each row goes
  round the arm where it will sit, the line is rounded until it bends no tighter than the tube is wide
  (so rows do not cross inside the elbow), and the frame is carried down the line without twist. A
  sleeve starts all but closed round the arm, wider than it is cut, and draws in: half open, its end slides off
  beside the wrist, and a loose sleeve under it hangs out below the arm and is sewn in outside (mail can't start stretched). A sleeve cap's front half is found from the cap itself, since a real arm reaches forward.

**How close clothes are cut.** `outfit.EASE` says how much further round than the body each kind of cut is: 5 cm at
the chest for a fitted top, 12 for a regular one, 20 for a loose one, and so on for the waist, hips, armhole, sleeve,
wrist and leg, as tailors' tables give it. What is worn under a piece, and half of its own thickness, is added. Quilted sleeves, and tops held close
by a closer one over them, get 2 cm more (4 in the sleeves of the latter): they can't slide round to a bent elbow or the bust. A sleeve over
quilting gets 2 cm more too, and each armhole lies below the one under it. A top is at least 2 cm
further round than the one it goes over (`tailor._outside`, `_round_the_sleeve`), and a top under a closer one is cut as close. On a real
body a top's side seams turn at the waist (`Block.nip`) and go out over the hips, a sleeve narrows with the arm to the
wrist, and a trouser leg follows the thigh, knee and calf. Above the seat the trousers go in to the waist as
the body does (`_hip_line`). Each curve is the narrowest that is nowhere tighter than its
ease (`least_curve`). A top is as long from shoulder to waist as the longest tape over the chest or back (`over_shoulder`), so its
waist hangs at the wearer's, and its armhole reaches at least 1.5 to 4 cm below the armpit. One plain curve can't follow a narrow waist over wide hips: what is left over there goes into four waist
darts (`Block.dart`, not in quilting or mail). `cloth/room.py` measures a sewn outfit the way a tailor does and reports every piece that has more
than 8 cm over its ease; the costume check fails on it. Without this a knight passed every other check in clothes that
looked two sizes too big.

On the InsideOut base body a sleeveless top, tops with short, elbow or long sleeves (with or without a
hood), a skirt, trousers, a cape, and a top with trousers and a belt all sew shut (seams 2 to 12 mm
after 1.5 s on CPU; long sleeves 8 mm, where a straight sleeve tube left 5 to 9 cm open on the base
body's bent arms).

**An animated character** (a shot from `import_character`) is dressed on its first pose: the body holds
that pose (`MeshCollider.hold`, the outfit's sewing time plus half a second) while the outfit is sewn on,
then the shot plays. The anchor boxes ride the body: each is keyed to the rigid motion that best fits
the body's points around it (`outfit.follow_body`), so a waistband slid onto the waist anchor goes where
the waist goes. The floor goes 5 mm under the lowest point a moving body reaches, since ZOZO cannot drive
a pinned foot along an analytic wall it touches. Zero-area triangles in a collision mesh
are dropped, since ZOZO refuses them. Tests: `tests/cloth/test_dress_character.py`, on a figure built of
tubes (`tests/cloth/figures.py`).

Checked in `tests/cloth/test_mesh_colliders.py` with a small package written by InsideOut's own publisher
(`tests/data/insideout`): a scarf hangs on the still body and rides along when the shot walks it and leans
its spine. The real base body (13,718 points, 104 joints) reads in 0.3 s and builds in ZOZO cleanly.

### Snaps

A `Snap` (a press stud, clasp or magnet) joins two points and can let go again. One half sits on cloth (`a`,
`a_where`: a garment point `"panel:edge:k"`, or a strap's `"start"` / `"end"`), the other on cloth or on a free
hardware piece (`b`, `b_where`; for hardware the point of it nearest the first half). With `engage_time` it shuts
at that time. Without, it shuts by itself the first time the halves come within `distance` of each other, also
when they pass between two frames. The halves are drawn together at half a metre a second, then held 1 mm apart
and square to the cloth; `stiffness` [N/m] is how firmly at first (the hold stiffens as it is pulled open).
`release_time` lets go. A snap engaged at 0 s is a tack between two garments (a lining caught to its shell). `ZozoClothSolver.snap_state(name)` tells whether a snap is shut, when it engaged and how
far apart its halves are.

ZOZO cannot add a constraint to a running simulation, so each snap is in the scene from the start as two
weightless, limp triangles tied to the two halves (two arms in the first half's cloth, square to each other, and
the second half's point). A timed snap keys their stiffness on and their rest shape shut. A snap on touch is found
by running: at the frame the halves meet, the run is built again with that snap keyed in at that time and
replayed up to the present frame, which on the CPU retraces the first run exactly. A shot with touch snaps so
costs one replay per snap that shuts (snaps shutting in the same frame share one). Halves more than 1.25 m apart
when a timed snap engages are refused. Not on VBD. Tests: `tests/cloth/test_snaps.py` (two straps snap together
and part again, a swinging strap is caught as it passes, a sheet's corner is caught up, a charm hangs from a
strap until it is let go).

### Stitching and fasteners

Any seam can show its stitches: `Seam.stitch = {"style": "leather_cord"}` picks a style from
`orrunfx.cloth.stitching.STITCH_STYLES` (thread, heavy thread, twine, leather cord, sinew, wire, chain, glow
thread) and may change its `color`, `diameter`, stitch length `spacing`, `pattern` (running, saddle, backstitch,
whip, cross, blanket, zigzag, lace), `inset` (holes this far in from each edge), `gap` (lacing) and `emission`
(glow, for sci-fi thread). Bad values are refused with the allowed range. `list_stitch_styles()` lists the presets.

`Garment.fasteners` places rivets, grommets, studs and spikes at a pattern point (`panel`, `u`, `v`), each with a
style from `FASTENER_STYLES` (brass, copper or steel rivets, steel or brass grommets, dome or pyramid studs, black
spikes) and its own `diameter` and `color` if wanted. A grommet punches its hole through the cloth; a rivet with
`to=(panel, u, v)` also pins two layers together (paired like a tack while sewing).

The holes are placed once on the flat pattern, as points on the cloth's triangles, so the stitches ride on the
simulated cloth: each thread passes over the outer face, through its hole and along the inner face, lifted half the
cloth's thickness plus its own radius. `garment_trims(g)` gives `curves(x)` and `meshes(x)` for any frame's
positions. The USD cache writes each garment as an Xform with its cloth Mesh (`geo`), one `BasisCurves` per thread
(widths = the thread's diameter, displayColor, and kind, style, pattern and emission in customData, for Blender's
curve bevel or a renderer's hair/curve primitive) and one Mesh per fastener (metal name in customData).
Hardware pieces are written as Xforms whose translate and orient follow the solver frame by frame, each holding
a Mesh `geo`: the piece's `render_points`/`render_triangles` when set (the fine surface from Field to Hardware),
else the solver's surface. A piece with `looks` gets one GeomSubset per look (familyName `materialBind`) bound to a
placeholder Material under `/World/Looks/<look>` (customData `look`), which the renderer fills from its look list.

Another solver can push on the cloth: `ClothSolver.set_surface_forces(source, forces)` (VBD) adds one force per
cloth vertex (newtons, in the order of the garment and strap surfaces) every step until cleared with `None`; forces
from several sources add up. Hair uses it for two-way contact. ZOZO cannot take outside forces mid-run and refuses.

The stitch also sets how the seam behaves. A style with a `gap` (leather cord and chain lace by default, or
any style given `gap`) holds the two edges that far apart instead of closing them: on ZOZO each seam pair gets
its own rest length (`stitching.seam_rest`, the contact gap for ordinary seams), on VBD the sewing springs close
to the gap. On VBD a seam left at the default stiffness takes its stitch style's (wire sews stiffer); ZOZO has one
stitch stiffness per garment. Tests: `tests/cloth/test_stitching.py`, `tests/cloth/test_lacing.py`.

### Points inside a panel, pins that let go, drags

Wherever a garment point "panel:edge:k" is accepted (`Attachment.where`, `Tack.a`/`b`, `Snap.a_where`/`b_where`),
"panel@u,v" names a point inside the panel instead, in pattern metres as cut (e.g. "front@0.12,0.30"). It is the
panel's mesh vertex nearest that point (within half the resolution); a point off the panel is refused.
`cloth.pattern.resolve_point(gm, panels, ref)` gives the vertex.

`Attachment.release` lets a pin go at that time (ZOZO unpins it; VBD switches the attachment off). A tie to
hardware cannot let go on ZOZO: use a `Snap` with `release_time`. `Attachment.path` is a drag: a list of
`(t, x, y, z)` world positions the pinned point is drawn to, free before the first key, linear between keys,
held at the last until `release`. With no stiffness it follows firmly. On VBD a kinematic handle moves along the
path and the attachment switches on when the path starts. On ZOZO, which cannot add a constraint to a running
simulation, the drag is a ghost handle (keyed hardware nothing collides with) and a timed snap from the cloth to
it, found and replayed like any snap. The engine command `drag(object, where, points, stiffness, release)` adds
one from the current frame and simulates the run again up to that frame with it in. Tests:
`tests/cloth/test_pins_drag.py`.

`Seam.open` rips part of a seam: `(start, end)` stretches, shares 0..1 of the seam's length along edge `a` from
its start corner, are left unsewn on both solvers (their seam pairs are dropped; no pattern point moves), and the
seam's stitches stop either side of each stretch. Tests: `tests/cloth/test_seam_rip.py`.

Fold lines (`Panel.folds`) take an optional sixth value, the angle at the line's end: the fold angle then runs
from the first to the second along the line. Such a crease is not developable, so the flat parts beside it rest
slightly bent too.

### Tearing and cutting

Garments and straps have two settings under **Tearing**:

- **Tear** (`tear`): how far the cloth stretches before it rips, times its fabric's own breaking stretch
  (`SheetMaterial.tear_strain`, typical elongation at break of a strip test: cotton 12 %, silk 20 %, leather 40 %). 1 rips as the
  real cloth, 0.5 at half that stretch, 0 never. A rip opens square to the pull; its end gives at half the stretch, so a
  rip that has started runs on.
- **Cut by** (`cut_by`): names of rigid or animated boxes, comma separated. The box's long axis is the blade: it cuts where it sweeps through, and
  it does not push the cloth (of this scene's cloth solver) aside. For a sword, attach a thin hidden box to it.

Only the Unified solver tears cloth: Auto picks it for such a group, and `cloth_plan` says so when another one is pinned. Rips run along
the cloth's triangle sides, whose points are first moved onto the rip's line (`src/orrunfx/solid/tear.py`), so a cut is straight whatever the
mesh; a finer `resolution` gives finer rips. A sheet keeps as many spare points as it has points; when they are used up it
rips no further. Within about two triangle sides of each other its points do not collide with the same panel, so that fresh
edges can part. Caches, bakes and USD exports carry the changing triangles.

Blender's cloth has no tearing, so there is no setting of its to match.

Not yet: loose threads along a rip, thread-by-thread direction (warp and weft give alike), and garments worn by a moving character, which run
on ZOZO unless the character has simulated flesh. Tests: `tests/solid/test_cloth_tear.py`.

## The 2D pattern window

The **Cloth** workspace (Ctrl+7) puts a garment's flat pattern beside the 3D view, the way a pattern maker works.
The window draws the garment straight from the scene and sends pattern commands (`cloth/commands.py`, MCP group
`pattern`), so anything you do there an agent can do too, and every edit is one undo step. Each edit is checked by
meshing the garment before it is accepted. Before simulating, the 3D view shows where every panel starts, panel by
panel in its fabric's colour, so edits show at once; the panel picked in 2D lights up in 3D.

| Tool (key) | What it does |
| --- | --- |
| Select (Q) | Drag a panel to move it in the window (`Panel.layout`, the cloth is unchanged); click an edge to see its length; click a seam's edge, then Delete removes it and Shift+F flips it (F frames the pattern) |
| Edit Points (W) | Drag corners (Shift adds to the selection) and curve handles; double-click an edge to add a point; Delete removes the point |
| Curve (C) | Drag an edge sideways to bow it; drag it back to straighten |
| Rectangle (R), Ellipse (E), Polygon (P) | Draw a new panel (polygon: click the corners, double-click or Enter closes). In a scene with no garment the first panel starts one |
| Seam (S) | Click an edge, then the edge to sew it to; the direction is chosen so the seam does not twist |
| Dart (D), Hole (H), Notch (N), Internal Line (L) | Add those where you click (a line: drag across the panel) |
| Fastener (B) | Click a panel to put on the rivet, grommet, stud or spike picked in the strip over the window; drag one to move it (also with Select), Delete takes it off |

The bar over the window picks the garment, sets the selected panel's fabric and mirrors a panel into a linked
left/right copy (`Panel.mirror`). Seams show in matching colours on both of their edges, with a dot where each edge
starts; a seam that would cross itself is drawn red. Panels with no `layout` sit in a row (`cloth.edit.layouts`).

**Seams show their thread.** Each seam is drawn in its own colour on both edges, with a dot where each edge
starts, arrows along both edges showing the way the thread runs, and seven thread lines joining the points that
sewing brings together (the selected seam's are bright). Lines that cross mean the seam is twisted and are drawn
red; Shift+F flips it. Until the garment is simulated, the 3D view draws the same seam colours and thread lines between
the panels where they start.

**Place on body.** The button with the shrinkwrap icon shows arrangement points on the body in the 3D view (from
animated boxes, mesh colliders and characters, `cloth/arrange.py`): front, back and sides of the torso at chest,
waist and hip, the neck, and front, back, outside and inside of each arm and leg. Select a panel, then click a
point (or pick it from the button's menu): the panel's centre goes there, facing out, rolled around that part of
the body at most nine tenths of the way round, so a front and a back meet at the sides and sewing only closes short
gaps (`arrange_panel`). The 2D pattern does not change. A warning says when a panel starts touching another.

**Stitches and fasteners.** Pick a seam and the strip over the window offers its stitching: plain, thread, heavy
thread, twine, leather cord, sinew, wire, chain or glow thread (`cloth/stitching.py`, `set_seam_stitch`). The pattern
window draws the stitches at their real colour, length, thickness and inset from the edge, and the 3D view draws them
riding on the cloth, start or simulated. A lacing style (leather cord, chain) holds the edges its gap apart. The
Fastener tool (B) puts on rivets, grommets, studs and spikes at their real size (`add_fastener`, `set_fastener`,
`remove_fastener`); pick one to move it by dragging or by its U and V, or restyle it from the strip. A grommet
punches its own hole for lacing; a rivet with `to` joins two layers. Fasteners move with their panel when it is
flipped, turned, renamed, copied or mirrored, and go with it when it is deleted.

**3D cloth tools.** The shelf's Cloth tab (shown in the Cloth workspace) holds the 3D tools, defined once as data
in `cloth/tools.py` so the shelf and later the Stage ring read the same list: Simulate; Drag (grab the cloth and
pull: on release the run is simulated again up to the current frame with the pull in it, one key per frame of hand
time; Stiffness, Let go after); Pin (click anywhere: on an edge it takes the edge's point "panel:edge:k", inside a
panel the point itself "panel@u,v"; Stiffness 0 is a hard pin); Pinch (brush a stroke: the cloth under it is caught
point to point every Spacing cm, as tacks before the run and as snaps that shut now during it, ZOZO; the whole
stroke is one undo step); Tack (two clicks, anywhere); Seam Rip (click a seam: it goes, and both edges keep loose
threads in the seam's stitch, Fray length; `Garment.frays`, drawn in 2D and 3D and written to USD as BasisCurves
`fray_NNN`, the cloth itself unchanged); and Fold Line (two clicks on one panel; Fold angle and Angle at end, so a
fold can fade or open along its length). The active tool's own settings show at the top of Properties, Esc drops a
half-done job, and every action is one undo step that says what changed. Commands: `drag`, `attach`, `pinch`,
`add_tack`, `rip_seam`, `remove_fray`, `add_fold(end_angle=)`.

Keys in the 3D view, live in the Cloth workspace or while a cloth tool is on (app/keymap.py `viewport.cloth`,
the tools' own `shortcut`): D Drag, P Pin, C Pinch, T Tack, U Seam Rip, K Fold Line. Seam Rip's **Rip length**
(cm, 0 = the whole seam) unpicks only that stretch around the click (`rip_seam(start=, end=)` adds to
`Seam.open`; stretches merge, and a seam open all along goes). **Hardware** puts a piece modeled as a field (a
buckle, badge, clasp; pick the field model and its side in Properties) on the cloth where you click, pinned to it
so it rides along (`place_hardware`, one undo step; the solver collides with its light copy, renders use the fine
mesh and its looks). Pins and tacks show on the flat pattern too (a ring with a dot; a dashed thread).

**Auto sew, trace and look (C4).** `auto_sew(garment)` proposes seams: every free edge is laid in 3D as the
garment starts and paired with the one across from it, facing it (the other edge lies past this panel's edge,
not beside it), with a matching length (a longer one gathers, up to `max_ratio`); seams over the top of the body
(shoulders, a hood's middle) count when both edges point the same way, side by side, equally far apart at both
ends. Two cut-in curves (an armhole and a neckline) or two edges whose ends meet but whose middles part (a waist
ring) are never paired. A pair is swapped for two when that sews more for less (a sleeve's cap takes the front and
back armholes that would otherwise look alike to each other). Results are best first with a score and a reason;
`apply=True` sews those at `min_score` or more as one undo step; panels not yet placed apart fall back to length
alone and say so. Checked against the outfit program's own seams (`tests/cloth/test_autosew.py`): tops, skirts,
trousers and the gate tunic exact; collars and hoods with many short neck edges only partly.
`trace_pattern(garment, image, width)` traces a picture's pieces (background = the border's colour; `threshold`,
`detail`, `min_area`) into panels named `traced1...` largest first, laid out as in the picture, each edge a line
or a cubic Bézier cut at the corners; holes inside a piece are reported, not traced. `pattern_image(garment)`
draws the pattern for an agent (numbered edges, seams S0..., suggestions dashed ?0..., a 10 cm grid).

**Grading (sizes).** `add_size(garment, name, scale=[su, sv])` adds a size as a scaled copy of the size shown
(the first one makes the present cut the base, "M" unless `base=` says otherwise); `set_size` cuts every panel
in that size, `remove_size` drops one. The outline is always the active size, so meshing and the solvers never
see sizes: each panel keeps, per size, its points' offsets from the base (`Panel.grade`; `Garment.sizes`, base
first, and `Garment.size`). Edits at the base size move every size along; edits at another size change only that
size; points added or removed stay in step in every size. The pattern window's Size picker switches sizes and adds
the next size up or down (4% wider, 2% longer a step).

**Hero shots.** `export_cache(path, hero=True)` adds, for each garment, what a close-up needs (`cloth/hero.py`):
a closed thick shell ("hero": the sheet pushed out and in by half its render thickness, rolled half-round hems on
free edges, a seam ridge where the seam allowance lifts the cloth, pattern UVs in `primvars:st` with one UDIM tile
per panel at one texel density) and fabric surfels ("Surfels": 2D Gaussian discs in the outer face, bound to the
cloth so they ride on every frame, with `orientations` (+z out, +x along the weft), `scales` (sx, sy, 0),
`primvars:splatchar:albedo` and `roughness` from the fabric's look, `primvars:orrun:material` indexing the
garment's fabric list and `primvars:orrun:shell`). A fabric's `render_thickness` sets how thick it looks; the
shell never leaves the room the simulation kept (half the collision `thickness` plus the garment's
`contact_offset`), so it cannot cut into the body or the layer under it. A surfel's 3-sigma disc stays inside
the cloth at hems and seams.

**Layers and fabric.** The bar sets the selected panel's fabric and its layer (by default the garment's).
Properties sets the garment's layer and thickness (`contact_offset`): layers only decide who is pushed out of whom
at the start; while simulating, every garment rests on whatever it touches, so a thin silk layer with a small
thickness lies flush on a lumpy layer under it and falls onto the skin through a cut-out.

Edge numbers matter: inserting or deleting a corner renumbers the edges after it, and seams, darts, curves, notches,
pins ("panel:edge"), tacks and snaps all follow. A point reference "panel:edge:k" keeps its k (the k-th meshed point
along the edge), so after a split it may move along the cloth; the command warns when that happens.

## Instant preview: Orrastra Drape

Our own small drape network, trained on our ZOZO sims, previews a garment in well under a second;
ZOZO still makes the final cloth. See [NEURAL_CLOTH.md](NEURAL_CLOTH.md).

## Known limits (next milestones)

1. **Stiff leather in VBD.** At 48 substeps and 10 iterations VBD does not fully converge on stiff, light strips: a
   leather strap bends and stretches more easily than its material says (strain-based tension reads about 7x the
   buckle's weight; it falls to about 1.3x at 96 substeps). The fix in the roadmap is rods for straps and tethers
   (Newton's cable / rod joints solved with AVBD, or Stable Cosserat Rods via YarnBall), with sheets only for wide
   leather pieces. Until then, give strap-heavy shots more substeps. A side effect: a light buckle on a
   leather strap keeps whipping around after the body stops instead of settling, so the gate only asks the heavy
   brass buckle to settle below its root. **Fixed by the `zozo` and `unified` backends**, which hold the real stiffness.
2. **Colliders:** boxes, and triangle meshes from USD (InsideOut characters, skinned per frame). Not yet: FBX,
   Alembic and BVH import, SDF colliders, and moving meshes on VBD. Garments are still drafted for the box
   mannequin; sizing them from a character's measurements comes next.
3. **Hardware is boxes and buckle frames.** Mesh import (FBX, OBJ, USD, glTF) with convex decomposition comes next.
4. **Seams are springs.** After sewing they stay as stiff springs rather than being welded into one mesh; welding and
   seam-line bending (seam allowance stiffness) come with the pattern editor.
5. **No cloth self-contact by default in VBD** (`self_contact=True` turns it on; it is slower on CPU). ZOZO always
   has full contact, including cloth on cloth.
6. **Straps through buckles** slide by contact on ZOZO (see below). VBD builds frames but its strap contact is too
   loose to thread reliably. Latches hold by a prong through a punched hole and release by keyframed hardware
   (ZOZO only); a character unbuckling with their hands (contact-driven adjustment) is the stretch stage.
7. Cloth is not yet written to the USD cache or drawn in the viewport (UI thread).
8. **Outfits:** tops (with a stand collar or a hood), skirts, trousers, capes and belts with box-shaped items; one of
   each per outfit; no jackets with open fronts, cuffs, pockets or pleats yet; no hood on a cape yet. Seams where
   sleeve cap, shoulder and armhole meet close to about 1 cm in the A-pose, and where the hood or collar meets the
   shoulder seam to about 2.5 cm at 3 to 4 cm resolution (fabric elsewhere closes to a few mm). Trousers close to
   about 1 cm in cotton, denim and canvas (ZOZO's stitches get stronger with the fabric's stiffness, see
   `cloth_zozo.stitch_stiffness`: with the default stitch, canvas crotch seams stayed 3.5 cm open). The belt's leather takes its load at the buckle ties (local
   stretch up to about 10 %) until outfit belts are threaded through their buckles (frames are built; the belt builder does not use them yet); images go through an agent that writes the spec
   (no local image-to-pattern model yet).
9. **ZOZO limits for now:** a garment that mixes fabrics gets one stitch stiffness for all its seams (the stiffest
   fabric's); each panel otherwise keeps its own fabric (ZOZO spatial parameters). Colliders must be keyframed (no two-way
   coupling with simulated rigid bodies), and one ZOZO simulation per machine at a time.
