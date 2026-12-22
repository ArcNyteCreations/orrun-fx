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

## Results (2026-12-21, free test body with made-up textures, CPU)
| | Reference | Measured |
| --- | --- | --- |
| T1 | the source mesh | points within 1 µm, triangles equal; the look adds files and changes none |
| T2 | the painted colours at each triangle | OBJ, glTF and USD: same parts, within 1.5 of 255 |
| T3 | source texture at the same surface points | skin 0.29, button part 0.69 of 255 (mean) |
| T4 | source colour | 0.47 dE (mean) |
| T5 | the rest point of each posed point | elbow 90 and fist: over 99.8 % found, under 0.1 mm away (99th percentile), same colour |
| T6, T7 | cut, missing and foreign look files | reported, plain body drawn: tests/character/test_body_look.py |
| T8 | the old fit | identical arrays; 72.8 s to 18.2 s and 64.6 s to 5.8 s on two samples |

- A whole body at 1 mm bakes in 63 s, peaks at 3.5 GB of memory and takes 88 MB on disk. The first render measures the
  shell (25 s, kept on disk); each pose after that takes 3 to 7 s.
- A tight fist folds a few shell cells inside out (61 of a whole body's); they are left out rather than drawn wrong.
- In that fist about 1.2 % of the points on the moved fingers map to a rest point more than 1 mm off (independent
  check), where fingers press into each other.
- The share of open skin with no baked surface inside its shell is 0.04 %, all where skin touches skin.

On the licensed CC4 v6 body (on the owner's PC only; numbers, no picture; 1 mm, 4 cores): all four skin materials are
skin; eyes, teeth, tongue and nails are parts; corneas are left out. The import takes 257 s, 3.8 GB at its peak and
255 MB on disk. Baked colour against the source: skin 1.37 of 255 (mean), skin values 2.1 dE; parts 0.3 to 1.8. Both
elbows at 90 and both fists: at least 99.97 % of the skin points found, at most 87 of 602,496 shell cells left out.
Skin missing at rest: 0.02 %. Its lashes had lost their opacity map and came in as solid strips; such lashes are now
left out with a note.

## Known limits
- Where two pieces almost touch (teeth), about 4 % of the triangles take some of the neighbour's colour.
- 1 mm skin is coarser than the finest pores of an 8K texture; `skin_mm=0.3` reaches further and costs far more.
- No lashes, hair cards or refracting cornea; the eye part gets a wet coat in their place.
- Skin darker than our skin model goes (below about sRGB 70, 47, 35) is still skin, but renders up to 13 L* lighter than
  the file; the import says so. Widening the model is its own piece of work.
- The live view shows one colour per mesh point.
- One set of texture coordinates per material (its colour map's); a map that uses another is left out with a note.
- An imported body published again as a new version does not take its look along; nothing in the app does that today.
