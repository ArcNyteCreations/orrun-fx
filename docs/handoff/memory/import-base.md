---
name: import-base
description: Read before touching character import, skin look tests or rig attach
---
Status: open (2026-12-21); PR 585 merged, phase 2 not built
- Direction (owner, 2026-12-20): import a clean base mesh from a licensed tool, keep THEIR mesh, transfer our skeleton/weights and add our skin/relief. Wrap (NICP) only for messy meshes.
- PR 585 merged 2026-12-21: import_scan parts/normal_map/recipe; skin_optics moved to orrunfx.character. PR 594 (rig foundation): `attach_to_body(template, body, joint_positions, joint_map)` never writes body.points; checks volume/edge stretch/inside; subtle layer cap 3 mm.
- Decisions: bake normal-map relief into field bricks once at import; freckles are OUR procedural melanin spots (density map, limited to real freckle zones, lips masked out), never the vendor's baked ones; bio skin needs areola/nipple pigment.
- Licensed assets stay on the owner's PC only: never in repo, CI or project files. CC4 renders may run on RunPod if pod and storage are wiped after (owner 2026-12-21). Private licensed test bodies are not shippable.
- Render lessons: AgX + one hard sun + gloss coat 0.25 read "plastic/bleached". Use the portrait lighting preset (PR 587), Standard view, weak coat (0.05, rough 0.5, skin rough 0.55). Owner wants ~0.05 mm/px close-ups. Black edge shading was an SSS grazing artifact (fixed with N.V).
- Breast/lip geometry grafts from a private sculpt FAILED ("looks horrible", lip crease = misalignment). Do NOT retry grafts by blending until a new method exists.
- Rig test: MHR weights copied 4-NN, no limits/muscles, fists tear; not a fair test.
- Next: phase 2 = joint placement from the body itself + better finger weights. Gates: elbow 90, knee 60, shoulder 90, fist, no tears, volume change < 2%.
