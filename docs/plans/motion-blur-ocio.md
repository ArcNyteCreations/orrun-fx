# Plan: motion blur and OCIO colour (rc.1 blocker)

Phase plan for thread "Renderer: motion blur and OCIO colour" (2026-12-18). Source: judge verdict
`judges/2026-12-18/roadmap/VERDICT.md` item 1; owner approved the pick 2026-12-18 03:01 UTC ("Go as planned").

## Goal
Film finals with motion blur and OpenColorIO colour management, settled in the scene format before the rc.1 freeze,
so neither needs a format migration or a look change later.

## Scope
1. **OCIO as the source of truth** (`orrunrender/ocio.py`): opencolorio 2.6 (BSD), built-in ACES CG config pinned
   (`cg-config-v5.0.0_aces-v2.1_ocio-v2.6`) plus AgX added as an OCIO view. Views AgX (default), Standard, ACES 2.0,
   Raw; displays sRGB and Display P3. CPU path for PNGs; GPU path for the viewport (OCIO's own shader through Slang).
   EXRs tagged with `colorInteropID` beside chromaticities. Render primaries stay linear Rec.709.
2. **Motion blur in film mode** (`orrunrender/motion.py`): per-sample shutter time (pbrt-v4 / Cycles model), keys from
   the existing prev/next-frame data (Vector pass convention), centred shutter as a fraction of a frame.
   Covers the camera, moving and turning field instances (decomposed slerp keys, swept-box BLAS), deforming meshes
   (procedural motion triangles), posed bodies (shell vertices, tet maps rebuilt at the path's moment) and hair
   strands (piece ends between keys). Portable: no NVIDIA-only motion extension.
3. **App and format**: scene format 14 (after scene-composition thread's 13): `render.motion_blur`,
   `render.shutter`, `render.view`, `render.display`; Render Settings dialog, agent `set_render_settings`, Rendered
   viewport and final PNGs follow them; the app fills prev/next frame data when motion blur is on.

## Out of scope (flagged to owner)
- Blur in the live moving viewport (Rendered preview / finals only).
- Lamps moving during the shutter; light-tree bounds of moving emitters stay at the frame (unbiased, only weights).
- AOV passes (depth, normal, cryptomatte) are not blurred; the denoiser guides are (film samples).
- Rendering in ACEScg primaries.
- Shading normals of posed bodies and strand tangents use the frame's pose (positions are exact at each moment).

## Acceptance checks (automated; lavapipe in CI, one 4090 check)
- AgX and Standard as OCIO views match `display.py` within 0.25/255; ACES 2.0 is OCIO's; P3 differs only in primaries.
- Viewport GPU display matches OCIO's CPU path within 1/255 for ACES 2.0, AgX on P3, Standard.
- Blurred render = mean of still renders over the shutter (accumulation-buffer reference) within noise, for a
  moving and turning field, a deforming mesh, a panning camera, a bending posed body and moving hair.
- A shutter with nothing moving renders bit-identical to no shutter; existing film/viewport tests unchanged.
- Old scene files open (format corpus test), with motion blur off and AgX/sRGB.
- Real-app shots (motion-blurred final, ACES 2.0 vs AgX) reviewed by the owner before merge.
- Verify step: a fresh reviewer checks the result against this plan; result reported in the PR.
