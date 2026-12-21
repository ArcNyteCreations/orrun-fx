# Characters: import a base body and graft features (option C)

Owner decision 2026-12-20 (thread "Characters: import a base body and graft features"): import a finished body
mesh as the character's shape, optionally graft one region (e.g. breasts) from a second mesh, then add our bone /
fat / muscle layers for subtle detail only, and our skin. Options doc: https://claude.ai/artifact/RWvVfrdzoLCY47YzxtKmce.

## Goal
A user imports any humanoid body (scan, sculpt, generated, or exported from a character tool they own) and gets a
rigged, posable Orrun character whose form and mid-size detail come from that mesh, with our skin and pores on top.

## Phase 1: CC4 test (now, on Obelisk)
1. Owner builds (with agent help on Obelisk) one high-definition CC4.75 + SkinGen Premium character; export at the
   highest subdivision, all normal maps, full-size textures, A-pose, no "Game Base" conversion. Files stay on
   Obelisk (C:\Users\torae\trellis2-test\cc4\...) only.
2. List the maps the export really contains (colour, normal, roughness, micro-normal, wrinkle, any height).
3. Wrap our template + rig onto it (scripts/trellis2_fit.py wrap path), rebuild mid-band height (0.5-5 mm) from its
   normal maps, our bio skin + pore recipe on top. CPU views.
4. Graft the breast region from the owner's chosen sculpt: wrap it onto the same template, blend with a soft mask
   and a 0-100 % dial; pose elbow 90 / knee 60 and shoulders to check the seam.
5. Owner judges look on side-by-side sheets (ours vs the CC export vs the TRELLIS body, same angle and light).
   Film-mode shots only after film v2 (PR 576) lands.

## Phase 2: app import (after the owner's verdict on phase 1)
File > Import Body (GLB/OBJ/FBX): auto orient/scale (height input), inner-wall strip, wrap, rig, keep-ours masks
(hands/feet/face), hair excluded, feature graft with preset region masks, MHR pose correctives for bending,
existing bone/fat/muscle layers capped subtle, maps -> surface detail. UI action added to the UI monkey test.

## Out of scope
Reshaping sliders after import, a body library / region-mixing UI (option D), our own shape model, GPU renders
with the pre-v2 renderer, hand/finger look work.

## Licence rules
- Nothing from Character Creator / MetaHuman ships: no mesh, layout, weights, preset or saved feature part derived
  from one in the repo, installer, project files or a built-in library. Shared layout = free base (MakeHuman CC0/MHR).
- A wrapped import lives only in that user's scene. Never pooled or reused for defaults; kept out of AI features.
- Automated tests and gates use only MakeHuman, MHR or owner-owned bodies.
- Importer is generic (any humanoid mesh). Import dialog says the source tool's terms apply.
- Before release the owner asks Epic and Reallusion in writing to confirm user import is OK.
- Real people's meshes/photos stay off the repo; friend's sculpts only under her agreement (detail OK, never her mesh as is).

## Detail rules
Pores and fine relief = our hit-time recipe (never voxel geometry). Import mid-band personal detail from
displacement or normal maps (sampled once from the import's UVs onto the wrapped surface). Drop tiling
micro-normals. Real displacement layers only where the outline changes (scars, deep wrinkles), sparse + masked.
Tune pore/wrinkle strength against a real close-up before owner shots.

## Acceptance (measurable; owner's eye is the final pass)
- Wrap median <= 2 mm torso/limbs vs the import (both directions reported); main joints inside the body.
- Elbow 90 / knee 60 / shoulder 90: no tears, volume change < 2 %.
- Lumpiness ratio no worse than the import's own surface.
- Graft seam: surface step < 1 mm, normal jump < 10 deg across the blend band.
- Mid-band height from normal maps: re-rendered normals match the import's within 5 deg median (CPU check).
- Owner yes/no on the side-by-side sheet each round (agent eye is not the judge).
- Ends with a fresh-subagent verify against this plan, reported in the PR.

## Results (2026-12-20/21)

- **Keep the imported mesh.** Wrapping MHR onto a clean CC4 export (0.9 mm median) lost face detail, left a centre
  seam and faceting. Wrap only messy meshes (TRELLIS); a clean import keeps its own mesh, our skeleton and weights
  are copied onto it.
- **Importer (in this branch).** `scan_skin.import_scan` takes several parts (`parts`: a character's skin pieces
  without eyes and teeth), can skip the file's normal map (`normal_map=False`) and can bake our own detail recipe
  (`recipe=True`: follicle pores and microrelief furrows by region) onto imported skin. Node, command and cache
  key carry the options; defaults keep old behaviour. The layered skin model moved out of splatchar
  (`orrunfx.character.skin_optics`).
- **Pore A/B (CC4 v6, 1 mm cell, AgX, studio light).** File relief brings back CC4's muscle-layer grooves on the
  torso; our recipe alone looked less plastic. Owner: all three read plastic and bleached at that cell and light,
  lips not full. Next renders only as one best-quality set (0.2 mm cell on face and torso, studio rig with
  softbox key, fill, rim, back wall, 85 mm lens).
- **Feature graft (FemFatal sculpt, Obelisk only, not in the repo).** Breast shape scaled to CC4's volume
  (within 1%) plus nipple/fold relief, and a lip detail bake (misaligned by a few mm: a second edge). Owner
  verdict 2026-12-21: "looks horrible". **Geometry blending between bodies is paused until a new method is
  found.** Don't retry region grafts by displacement or normal bakes.
