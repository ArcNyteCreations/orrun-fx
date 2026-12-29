# Moving shots between tools

Orrastra reads and writes USD, Alembic, glTF and FBX, so a shot can start or finish in Blender, Maya, Houdini, Unreal
or any other tool that knows one of them. The same files go in and out with no window open, for scripts and farms.

## What goes where

| | USD `.usd .usda .usdc` | Alembic `.abc` | glTF `.gltf .glb` | FBX `.fbx` |
|---|---|---|---|---|
| Objects, parents, motion | in, out | in, out | in, out | in, out |
| Meshes that bend (cloth, caches) | in, out | in, out | in, out (as morph targets) | in, out (as blend shapes) |
| Meshes whose faces change (fluid surfaces) | in, out | in, out | first frame only | first frame only |
| UVs, normals | in, out | in, out | in, out | in, out |
| Materials: colour, metal, roughness, opacity, emission and their textures | in, out | names only | in, out | in, out |
| Characters on a moving skeleton | in, out | no: written as the moving skin | in, out | in, out |
| Camera with movement | in, out | in, out | in, out | in, out |
| Lens that zooms | in, out | in, out | first frame only | in, out |
| Points and curves | in, out | in, out | still ones (moving: first frame) | left out |

`.usdz` is read, not written. Whatever a format cannot hold is said in the notes after an export or an import.

Pick **USD** or **Alembic** for simulations and long caches, **FBX** or **glTF** for characters and game engines.

## In the app

- **File > Import Scene File…** takes any of the formats. What moves comes in as a **File Geometry** node that plays
  along the timeline; a still prop comes in as a **Import Model**, ready to model on; the file's first camera becomes
  the render camera with its movement. It is one undo step.
- **File > Import Body…** takes a finished character mesh in the same formats (and OBJ) and fits our skeleton to it.
- The Animate workspace's motion import takes FBX and glTF beside BVH and USD.
- **File > Export > Shot…** writes the play range: baked frames, the displayed node, characters, materials and the
  render camera. A simulated scene has to be baked first; the menu says so.

File Geometry shows its materials' colour, metal, roughness, opacity and glow in renders, but not their pictures;
loose points render as small balls and curves as round threads. Exporting again keeps all of it; the displayed node goes out as one object.

Nothing imported becomes a polygon object to model on: a prop turns into a field, and File Geometry stays the file's
own mesh. If the file changes on disk, File Geometry follows at the next cook.

## Scripts and agents

`describe_file(path)` says what a file holds without bringing it in. `import_scene(path, kind=..., scale=...,
offset=...)` and `export_scene(path, start, end, skeletons=...)` do what the menus do.

## Without the app: `orrunfx-shot`

```
orrunfx-shot info    shot.orrun
orrunfx-shot render  shot.orrun --frames 1-240 --out renders/shot_####.exr
orrunfx-shot render  shot.orrun --frames 1-240 --chunk 3/8 --skip-existing
orrunfx-shot export  shot.orrun shot.abc --frames 1-240
orrunfx-shot convert walk.fbx walk.usdc
orrunfx-shot story   film.orrstory
```

`story` makes the film of a story file: its shots, titles and sound as one video ([STORY.md](STORY.md)).

- It prints one line of JSON, the result, on standard output, and its progress on standard error.
- It exits with 0 when everything worked, 1 when anything failed (`"error"` in the JSON says what) and 2 for a wrong
  command line. A scene with a node that does not cook, such as a missing file, fails; `--allow-broken` goes on.
- `--chunk 3/8` renders the third of eight even parts, so a farm can give each machine the same command with another
  number. `--skip-existing` leaves out frames whose pictures are there, so a job that was stopped carries on.
- A machine that renders a later part of a **simulated** scene first simulates up to it. To avoid that, export the
  simulation once and render a scene that reads it through File Geometry. A liquid is held as loose points, so there it
  renders as beads and not as a surface.
- `export` writes every frame of a range, so its `--frames` takes no steps (`1-240`, not `1-240x2`).

## Units and axes

Everything is metres, Z up inside. USD and FBX say their unit and their up axis, and glTF is always metres and Y up,
so those land at the right size and upright by themselves. **Alembic says neither**: it is read as metres and Y up
(as Blender and Houdini write it). For one made in centimetres, use a scale of 0.01.

## Limits

- A file is read into memory whole; File Geometry keeps the last two it used.
- Animation is sampled once a frame at the scene's rate. Layers, constraints and rig controls of other tools are not
  rebuilt; their result is.
- Materials come across as one plain principled surface each, not as node graphs.
- glTF holds triangles only, so faces with more corners arrive split.
- FBX point caches in separate files are not read. An orthographic camera comes in as perspective.
- Energy effects (black holes, portals, glows) are not exported; the notes name them.
- Smoke and fire still go out as VDB, and hair as USD curves, through their own entries in File > Export.
- Exported fields are meshed at 192 cells along their longest side. For a clean, textured mesh of one field use
  File > Export > Selected Object, Textured.

## How it is built

Every format turns into one plain description (`orrunfx.interchange.model.Doc`) and back, so units and axes are
handled in one place for each format, and any two formats convert to each other. USD goes through OpenUSD. FBX is read
by [ufbx](https://github.com/ufbx/ufbx) in the compiled core and written by our own writer, since there is no free
library that writes it. Alembic has no Python package on PyPI from its makers, so `abc_in` and `abc_out` read and
write its Ogawa container themselves (files in the older HDF5 container are refused with a message).

`tests/interchange` round-trips one test scene through every format and, where Blender is installed
(`ORRUNFX_BLENDER_PYTHON` names a Python with `bpy`), checks that Blender sees the same scene in our files and that we
see the same scene in Blender's.
