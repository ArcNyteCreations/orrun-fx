# File import and export, and rendering without the app

Thread "Build file import and export" (2026-12-23). Arc asked for USD, Alembic, glTF and FBX in and out, plus
rendering without opening the app. One PR.

## Goal

A shot moves between Orrun FX and other studio tools without hand fixing: scenes, characters with their skeleton
and motion, simulation caches, cameras and materials go out and come in, and a saved scene renders from the
command line.

## What existed before

- Out: `export_cache` (recorded sims to USD), Textured Mesh (one still field as glTF, USD, MaterialX), hair USD,
  smoke VDB, rig BVH. No Alembic, no FBX, no camera, no skinned character in glTF or FBX.
- In: Field Import (glTF), Import Body (OBJ, USD, glTF), motion (BVH, USD), sim-ready USD. No Alembic, no FBX, no
  camera, no moving mesh cache.
- `Engine.render_final` renders headless from Python; there is no command for it. The render camera cannot move.

## Design

- `orrunfx.interchange.model`: one plain numpy description of a file's contents (`Doc`): a tree of nodes with local
  matrices (still or sampled), polygon meshes (still or moving points, UVs, normals, material per face, skin
  weights), points, curves, cameras, skeletons with motion, materials. Always metres, Z up, column vectors.
- One module per format reads to and writes from `Doc`. Unit and axis changes happen only there.
- `gather` turns the engine's recorded frames, displayed geometry, characters and camera into a `Doc`.
- Libraries, as chosen: OpenUSD (already shipped) for USD. ufbx (MIT or Unlicense, the reader Blender uses) reads FBX in
  the compiled core. FBX writing has no free library, so it is ours. Alembic has no official Python package and its
  C++ library would add a second native build, so reading and writing its Ogawa container is ours, checked against
  Blender's Alembic. glTF is JSON plus numpy buffers.
- What comes in: a still prop becomes a field (Field Import reads every format); a moving mesh becomes geometry
  that follows the timeline (new File Geometry node); a skinned character goes through Import Body, its motion
  through the existing retargeting; a camera becomes the render camera.
- The moving render camera uses the scene's own animation channels (`scene.anim`, format 21), so the scene format
  does not change.
- Polygons stay an exchange format: nothing imported becomes a polygon modelling object.

## Scope

1. `Doc`, and readers and writers for .usd/.usda/.usdc, .abc, .gltf/.glb, .fbx.
2. Commands `describe_file`, `export_scene`, `import_scene`; File > Import and File > Export entries; MCP and
   code mode get them through the command API.
3. File Geometry node; Field Import, Import Body and motion import accept the new formats.
4. Moving render camera, in and out.
5. `orrunfx-shot`: `info`, `render`, `export`, `convert`; frame ranges and chunks, clear exit codes, a JSON result
   line, so a render farm can drive it.
6. User guide `docs/INTERCHANGE.md`; components list and licence rows for any new library.

## Out of scope

- Farm submitter plug-ins, publishing and version pinning.
- Live links to other apps; editing USD variants.
- Rebuilding another tool's rig controls, node materials or simulation set-ups.
- Volumes and hair beyond the exporters that exist.

## Acceptance

Each check is automated.

1. Round trip in every format of one test scene (parented moving node, moving mesh, UVs, two materials, skinned
   mesh with a moving skeleton, moving camera): positions within 0.01 mm at 1 m size, angles within 0.01 degrees,
   lens within 0.1 percent, topology and UVs equal. Alembic holds no skeleton or materials, so there the skinned
   mesh is compared as moving points.
2. A second, independent reader agrees with every file we write, and we read files that reader's tool wrote.
   Blender is the second tool; checked in a test that is skipped where Blender is not installed.
3. Centimetre, Y-up files land at the right size, upright and facing the same way as metre, Z-up ones.
4. Broken and truncated files give a plain error, never a crash or a hang.
5. `orrunfx-shot render` in a fresh process writes the same pixels as `render_final` in Python, for a frame range,
   and returns a non-zero code when a frame fails.
6. A recorded sim (rigid, cloth, fluid) exported to Alembic and USD has the same positions as the recorder.
7. The app's import and export entries run in the UI monkey test.
8. A fresh check of the finished work against this list is reported in the PR.
