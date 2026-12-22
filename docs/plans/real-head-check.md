# Real head skin check (renderer feasibility, ~1 agent day)

> **SUPERSEDED 2026-12-20.** The grown-body direction (tissue/fat layers, MHR identity, grown skeleton/skin) stopped; the body direction is now: import a base mesh and wrap our rig, MHR kept only for skeleton and weights (see docs/plans/repo-cleanup.md). Kept as history; do not build on it.

Owner ask (2026-12-18): before more hand rounds, find out whether the risk is in the renderer or in growing
bodies. Thread "Renderer: real head skin check".

## Goal

Answer one question: **can Orrun's film renderer make a real human head look human?** A real captured head
(not a grown one) goes through the existing field import, gets our biophysical skin, and is rendered in film
mode. Two judges score it against photos of real faces.

- Looks human: the renderer is proven; the risk is in growing bodies.
- Doesn't: the faults found are the renderer's real problems, found cheaply.

## Scope

- Asset: **Lee Perry-Smith head scan** by Infinite-Realities, **CC BY 3.0** (commercial use OK with credit),
  as shipped in three.js `examples/models/gltf/LeePerrySmith` (mesh 9.3k verts, 1024 px colour, tangent normal
  and specular maps). The standard skin-rendering test head (Jimenez separable SSS, NVIDIA demos), so known-good
  renders of it exist. Limits named up front: low texture resolution (~0.2 mm/texel on the face, no pores), no
  eyeballs, no hair, front of head only, colour map has some baked light.
- Import: glTF -> U1 brick store with `orrunfx.unified.materials` (same bake as `import_parts`: colour,
  normal tiles), opened by the renderer's `field_store`. Uncarved scan.
- Skin: two variants, same light, same camera:
  - **bio**: layered biophysical skin (scattering epidermis, NIST-fitted; branch of PR for FR7 grown finger),
    melanin/eumelanin/blood **fitted per texel** to the scan's colour map (`skin_optics` grid fit in Lab,
    lightness weighted down because the map holds baked shading), written as `skin_epi`/`skin_derm` f16 tiles.
  - **scan**: the scan colour tiles as albedo with a random-walk subsurface (skin radii), the "texture artist"
    way, as a control.
- Shots (film mode, AgX display, OIDN denoise, 1024 px, 3-point neutral studio light + dim HDRI-free fill):
  face 3/4, profile, eye region close-up. One GPU run on whichever PC GPU is free (`slang-render` cmd,
  gpu=any). Not polled.
- References: CC/PD studio photos of real faces from Wikimedia Commons (3/4, profile, eye region), credited.
- Judges: 2 fresh judges score human-likeness 0-10 per shot vs photos and list top faults, each tagged
  **renderer** (light transport, SSS, specular, tone, denoise) or **asset** (scan resolution, missing eyes/hair,
  baked light, mesh).

## Out of scope

- No changes to shipped renderer or app code (a tiny import fix only if needed). No PR unless needed: the
  script lives on branch `claude/project-thread-h4vgr1` so the GPU job can run it.
- No eyes, hair, teeth or brows modelling; no fixes from the verdict (those are follow-up proposals).
- Not a gate: a one-off feasibility verdict.

## Acceptance

1. Plan written before code (this file).
2. Shots exist for both variants x 3 views, denoised, in project files `orrun-fx/renderer/real-head-check/`.
3. Reference photos (with licences) beside them.
4. Two judge reports with scores and faults split renderer vs asset; a one-paragraph verdict.
5. A fresh-subagent check of this list, reported with the verdict.
