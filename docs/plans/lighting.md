# Lighting: real presets, a studio sweep and a light rig

Thread "Renderer: real lighting presets and light rig" (2026-12-21). One PR.

## Goal

Renders of people stop looking "plastic and bleached" because of the light. Today every film render is lit by
`look.studio_look()`, the U1 viewport preset: one small 2 degree sun and a grey gradient sky. Real portrait and
product work is lit by big soft sources, a fill, a rim and a seamless backdrop, or by a real sky. The film v2
renderer already draws area, spot and point lamps and HDRI worlds, matched to Cycles; the app just never gives it
good light. This phase gives it good light, lets the artist (and agents) change it per shot, and proves with a
Cycles render of the same scene that what we see is the light and the skin, not a renderer difference.

## Scope

1. **Presets** (`orrunfx.look`), placed around the subject, not in fixed world metres:
   - `portrait`: three-light portrait studio. Key = large softbox (area, about 1 x 1.3 m for a 1.75 m person)
     45 degrees camera-left and above eye line; fill = big dim card camera-right (key:fill about 4:1, two stops);
     rim = strip softbox behind, camera-right. Mid-grey seamless sweep. Standard view (AgX greys skin; see below).
   - `overcast`: the Poly Haven overcast sky HDRI, no lamps, a neutral ground.
   - `window`: one tall soft window-sized area light at the subject's side, a dim room around it.
   - HDRI set (Poly Haven, CC0, 2k): overcast, partly cloudy day, dusk, small studio, loft studio.
   - `studio` (the old viewport look) stays, unchanged, and stays the default: older files open as they were.
   A preset is "subject-relative": positions in units of the subject's height around its feet, turned so its
   front faces the camera, power scaled with size squared so the light on the subject is the same for a head or a
   whole body. `Look.resolve(lo, hi, eye)` turns it into world lamps.
2. **Studio sweep** (`Backdrop`): a curved seamless (floor, a quarter-circle cove, back wall) behind the subject,
   mid-grey matte. Built in the film renderer, the Rendered preview and the Cycles check from one mesh function.
3. **HDRI worlds in the renderer's look path**: `apply_look` loads an HDRI world (`World(kind="hdri")`, a file or a
   preset name found in `ORRUNFX_HDRI_DIR`), falling back to the gradient with a note when the file is missing.
   Rectangular area lamps (`Light.size_y`).
4. **Per-shot lighting in the scene** (format 19, `scene.lighting`; None = the old studio, so older files are
   unchanged) and engine/MCP commands: `list_light_presets`, `get_lighting`, `set_lighting` (preset, exposure,
   world, backdrop), `add_light`, `set_light`, `remove_light`. One undo step each. Final renders, the Rendered
   preview and Lit read it. Exposure lives with the lighting; the Standard/AgX view is the render settings' `view`
   (already per scene), and picking a preset sets it to the preset's view.
5. **Light rig in the app**: a Lighting panel (Render menu > Lighting…): preset, exposure, view, the lamp list with
   kind, power, colour, size, add/remove. The selected lamp gets viewport handles (move, aim, size) using the
   existing handle layer; releasing a drag is one undoable `set_light`. Lamps are drawn as outlines on the stage
   while the panel is open. New actions are in the UI monkey test.
6. **Cycles check** (`tools/lighting_check.py`): a legal test body (the founder body from the human family, and
   the Lee Perry-Smith head scan, CC BY 3.0) under each preset, rendered by film mode and by Cycles (`bpy`) with the
   same meshes, lamps, sweep and world; reports brightness ratio and FLIP per preset and a side-by-side sheet.
   The Cycles builder (`orrunrender.bench.cycles`) learns gradient skies and HDRI worlds for this.

## Out of scope

- Changing the default look of new scenes (owner call; flagged in the PR). Changing skin material values.
- Lamp textures/gobos, IES profiles, light linking, animated lamps, emissive-mesh lamps.
- Light handles in the Lit raster viewport beyond the key: Lit stays a preview (it shows the strongest lamp as its
  key light); Rendered and finals show every lamp.
- Bundling the extra HDRIs inside the installer beyond the components entry (they install like `hdri-overcast`).

## Acceptance (automated)

1. Unit tests (CPU): presets build and round-trip through JSON; `resolve` scales positions by subject height and
   power by its square (same irradiance at the subject for a 0.25 m head and a 1.75 m body, within 1%); the rig turns
   with the camera; the sweep mesh is watertight-free of gaps (one connected sheet), its floor at the ground and its
   cove tangent to floor and wall; an HDRI world loads into the scene (`env_map` set) and a missing one falls back
   with a note; rectangular area lamps keep both sizes.
2. Scene format 19: a format 18 file loads with `lighting` None and renders exactly as before; a scene with lighting
   saves and loads unchanged; the corpus keeps a format 18 file.
3. Engine commands: each is one undo step, refuses bad values with a clear message, and `render_final` uses the
   scene's lighting (scene built by `orrun.build_scene` has the preset's lamps and the sweep).
4. App: Lighting panel opens, picks a preset, adds/edits/removes a lamp, and a handle drag moves a lamp by one undo
   step (offscreen Qt test); monkey coverage passes.
5. Cycles agreement (CPU, small: 96x96 head and body, both renderers, every lamp preset + one HDRI): mean brightness
   within 5% and the same picture by FLIP mean under 0.1 against Cycles' converged reference. Run on MoonHome (pinned)
   at 512 px when it is free; the CPU run is the gate.
6. Fresh-subagent verify against this plan, reported in the PR.

## Notes

- Units (orrunrender.scene.Lamp, Cycles): an area lamp of power P and area A has radiance P / (pi A), so on its
  axis at distance d it gives irradiance about P / (pi d^2). The old studio sun gives 3.2 W/m^2; the portrait key
  is set to about 3 at the face, fill 0.75, rim 2.
- AgX vs Standard on skin: the body import thread found AgX turns skin pale grey-pink and Standard keeps warmth
  (owner's private page). The portrait and window presets ask for Standard; the view stays one click away.
