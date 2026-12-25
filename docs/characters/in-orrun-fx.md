# Characters inside Orrun FX

How the character core (`packages/splatchar`) plugs into the app, its scene, its solvers and its MCP
server. Phases M0, M2 and M3 of [the merge plan](orrun-fx-merge-plan.md).

## Core and extras (M0)

The app imports only splatchar's light core (`splatchar.core.CORE_MODULES`): numpy, Warp and OpenUSD,
nothing else. Every other module keeps torch, gsplat, scipy, mcp and Pillow inside the functions that
use them; `packages/splatchar/tests/test_core_split.py` checks this with those packages blocked. The
Windows app freezes the core as `.py` files (Warp compiles kernels from source), and its self-test
builds the stub arm and runs two frames of its skin and fat sim on the CPU.

Pod images come from one recipe, `docker/gpu-runner/Dockerfile`: `orrun-fx-gpu-runner` (target
`orrunfx`) and `splatchar-gpu-runner` (target `splatchar`, the same image plus torch, gsplat and the MHR
assets). See [../CLOUD_GPU.md](../CLOUD_GPU.md#prebuilt-pod-image-fast-boot).

## Commands and MCP (M2)

Every splatchar command is also an Orrun FX command and MCP tool named `char_<name>`, with the same
arguments and documentation, in three tool groups:

| Group | What |
| --- | --- |
| `char_body` | build and fit bodies, anatomy checks, muscles, joints, flesh settings and gates, `char_skin` |
| `char_look` | appearance fitting, captures, relight checks, the Splat Painter |
| `char_model` | field modeling: cages, exact field operations, mesh and surfel export |

An agent drives the body, its look, cloth and the rest of the scene through one connection. Errors an
agent can fix come back with their reason; a look tool that needs torch or gsplat where they are not
installed says so.

## The character in the scene (M2)

`create_object("character", name, package=..., keys=[...], tier=..., flesh={...}, position=[...],
output="mesh")` adds an `orrunfx.scene.scene.Character`:

- `package`: the root USD layer of a character package.
- `keys`: `[{time, pose: {joint: [x, y, z] degrees}}]`, joint-local XYZ Euler on top of the rest pose,
  blended smoothly; none = rest pose.
- `tier`: `hero` (full sim), `background` (fewer substeps), `crowd` (skinned field, no dynamics) or
  `far` (plain skinning): splatchar's `FleshSettings.preset` levels. `flesh` overrides single settings.
- `output`: the final look, `mesh` or `surfels`. Both stay available.

### A finished body mesh as a character

**File > Import Body...** or `import_body(path, name, height_m, up)` takes an OBJ, glTF or USD body that has no
skeleton and makes a posable character package of it, in about 20 seconds on the CPU. The shape is not touched (only
turned upright and brought to metres). Our joints, limits, bones and muscles are placed from the body's own shape and
its skin gets weights, fingers included. How it works and what was measured:
[the plan](../plans/import-body-rig.md).

- The body must stand in an A-pose or T-pose with open hands, fingers apart, arms clear of the trunk. Anything else is
  refused with the reason. Eyes, teeth and lashes may be pieces of their own; head, trunk, arms and legs may be split
  along texture seams but must meet.
- The result reports the fit: `fit_p90_mm` and `hand_fit_p90_mm` (gap between our measuring body and the skin).
- The file's textures and materials come along (`look=False` leaves them out), in some minutes more. Skin
  becomes our own skin (melanin, blood and so on), each part stored as finely as its own pictures (about 0.125 mm for a
  4K face); `skin_mm` sets one size for all of it instead. The file's roughness and bump are used, and `bump` and
  `skin_roughness` adjust them. Our own pores are added only to a file without bump. Eyes, teeth, nails and clothes keep their colour, roughness and normal maps.
  See-through parts are drawn with their own pictures of colour and opacity (lashes, brows, hair cards) or as a clear
  film (cornea, tear line), and follow the body in any pose. The live view leaves them out. Lashes without a picture of
  opacity, and parts whose opacity is 0 everywhere, are left out and named in the result.
- A Character Creator body keeps its .json beside the model file (OBJ or FBX, same name): its second normal map,
  tiled micro-normal, mask and roughness by area are read from there (`micro_bump` adjusts the micro-normal).
  `examples/cc4_compare/compare.py` renders it under CC4's own test lights. Plan:
  [imported skin detail](../plans/import-skin-detail.md).
- An FBX's face shapes come along too, so the body can blink, look at things, make expressions and talk with the commands in
  [People](../PEOPLE.md). Export from Character Creator with any of its facial profiles; files that use the ARKit names work
  as well. The result's `face` says how many of our 52 shapes were found and names the missing ones. OBJ files can't hold
  shapes, and those of glTF and USD files are not read yet. Character Creator keeps some proportions as sizes on the
  bones: those are read from the FBX's first frame. Plan: [imported faces](../plans/import-face.md).
- The look is kept in the package's `look` folder and follows every pose. Renders and the Rendered view draw it in
  full; the other views show one colour per mesh point. How it was checked:
  [the plan](../plans/import-body-textures.md).

`orrunfx.solvers.character.CharacterSolver` runs one `FleshSolver` per character, one flesh frame per
scene frame. It is time-driven (`advance_to`), so it never slows the other solvers' substeps, and it is
also advanced at each frame's end so a cached frame holds that frame's skin. Results:

| Call | Returns |
| --- | --- |
| `skin(name)` | skin particles and normals (P, 3), world metres |
| `skin_mesh(name)` | the skin as a triangle mesh on the body mesh's topology: points (V, 3), triangles (T, 3) |
| `surfels(name)` | posed skin surfels: centres, normals, radii (N, 2), albedo, opacity |
| `stats()["characters"][name]` | frame, tier, output, particles, triangles, surfels, slide, energy |

For a skin-sheet character (meshless skin, MHR with `binding="sheet"`) `skin_mesh` skins the body mesh
and moves each vertex by its nearest sheet particles' offset from their skinned anchors. The Poly
track's mesh carried by the sheet (`splatchar.polymesh`) replaces that when it lands.

`export_cache` writes each character's skin as an animated USD Mesh (`customData orrunfx = "character"`).

## Colliders (M3)

The skin of every character is one Warp mesh, refit each frame with the skin's velocity, offered to
other solvers as `MeshColliders` (`orrunfx.coupling.interfaces`). Coupling rules:

| Rule | Mode | Effect |
| --- | --- | --- |
| `character -> fluid` | one_way | SPH particles stay outside the skin and leave it with its velocity, with friction |
| `rigid -> character` | lagged | boxes land and rest on the skin: the character takes the boxes and hands back contact forces (springs and dampers at 26 points per box, Coulomb friction) |
| `character -> cloth` | one_way | ZOZO gets the character's skin through the whole shot ahead of time (last key plus a second); VBD takes a character that holds still |

Characters are not pushed back yet (two-way, for straps that dent the skin, is later work). Tests:
`tests/character/test_character_colliders.py` (a box resting on a level arm, water poured on it never
inside the skin, cloth on a still arm with VBD, a scarf riding a moving arm with ZOZO).
