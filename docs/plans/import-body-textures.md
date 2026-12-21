# Characters: imported bodies keep their textures and materials (import-base phase 3)

Asked 2026-12-21 21:29 UTC, after `import-body-rig.md` (PR 603). One PR of its own.

## Goal
File > Import Body brings in the file's own look with its shape: skin becomes our biophysical skin (so it renders as
skin and not as a painted surface), everything else (eyes, teeth, nails, clothes) keeps its colour, roughness and
normal maps. The look follows every pose, in the live view and in renders.

## Method
1. **Read** (`character/look_read.py`): one part per material from OBJ + MTL, glTF/GLB (existing `materials.load_maps`)
   and USD (UsdPreviewSurface + UsdUVTexture). Factors apply where there is no map. The readers give each triangle its
   material in the same order as the shape reader, so the rig and the look can never disagree about which is which.
2. **Sort**: the parts of the body's main skin surface, and parts named as skin, are skin. Parts that are see-through
   in the file (cornea, tear line, lash and hair cards) are not drawn as solid; they are left out and named in the
   result.
3. **Bake**: skin goes through the scan importer (`scan_skin.import_scan`, PR 585) into a store of melanin, blood and
   so on; other parts through `materials.import_parts`. Both are kept in the character package, so opening a scene
   bakes nothing.
4. **Pose**: a shell map (FR9) per part carries its rest store through the posed skin mesh. Stores are never re-baked.
5. **Live view**: one colour per mesh point, read from the maps.

## Scope
The bake, its storage, renders, the live view, the command's result, and a faster skin fit with identical results (a
whole body took minutes).

## Out of scope
Changing the imported geometry; hair cards as strands; a refracting cornea; finger look work; look sliders; textures
per pixel in the live view; look renders for the owner (licensed bodies: Obelisk only).

## Acceptance (automated; each against a reference)
- **T1** points, triangles, joints and weights are the same with and without the look.
- **T2** the same body as OBJ, glTF and USD gives the same parts and the same colours.
- **T3** baked colours against the source texture, read at the same surface points: mean error under 3 of 255.
- **T4** skin values turned back into colour against the source texture: mean under 3 dE for colours skin can have.
- **T5** posed: a surface point carries the same colour as at rest, for elbow 90 and fist (shell map check).
- **T6** see-through parts are left out and named; a file without textures imports as before.
- **T7** the look survives save and reopen; a missing or damaged look folder draws the plain body with a note.
- **T8** faster skin fit: identical arrays to the old code.
- **T9** fresh-subagent check against this file, reported in the PR.
