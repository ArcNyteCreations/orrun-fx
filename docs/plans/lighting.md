# Lighting system: lights, presets, sky, fog and god rays

Thread "Renderer: research and build the lighting system" (2026-12-21). ONE PR (owner 08:14 UTC "Do the light work on
1 pr"). Research notes (project files `orrun-fx/lighting/research/`): Blender lights read from source, film studio
practice, light research, atmosphere. Owner-facing pick: "Lighting system: research and pick" (Claude doc).

## Goal

Renders of people stop looking "plastic and bleached" because of the light, and artists can light any shot: real
world, studio, epic and magical. Today every film render is lit by `look.studio_look()`: one 2 degree sun and a grey
gradient sky. The film v2 renderer already draws area, spot, point and sun lamps, HDRI worlds and volumes, matched to
Cycles; what is missing is the lighting system around it.

## Scope

1. **Lights with Blender's full settings plus film extras** (`orrunfx.look.Light`): point, spot, sun, area
   (square, rectangle, disk, ellipse); power (Blender watts / sun W/m^2) or physical input (lux at a distance, lumens),
   colour or blackbody temperature, exposure (stops), normalize, radius, spot size and blend, area spread, sun angle,
   cast shadow, camera visibility, volume factor, light group, on/off. Power-to-radiance follows Cycles exactly
   (`scene/light.cpp`, `kernel/light/*.h`).
2. **Scene lighting** (`scene.lighting`, format 19; None = the old studio so older files are unchanged): the lights,
   the world, the atmosphere, the backdrop, exposure and the preset it came from. Engine/MCP commands:
   `list_light_presets`, `apply_light_preset`, `get_lighting`, `set_lighting`, `add_light`, `set_light`,
   `remove_light`. One undo step each. Final renders, Rendered and Lit read it.
3. **Presets** (about 25, `look/presets.py`), placed around the subject (units of its height, front to the camera,
   power scaled with size squared): Studio (three-point portrait, Rembrandt, butterfly, loop, split, clamshell, high
   key, low key, rim and kicker, book light, product sweep, SkyPanel key, green screen), Real world (clear noon,
   golden hour, overcast, blue hour, window daylight, moonlit night, candle), Epic (backlit hero, sunset battlefield,
   sci-fi hangar, stormy), Magical (fairy forest, enchanted glow, crystal cave, spell light). Fog presets use the
   atmosphere (8). Each preset suggests a view (Standard for skin portraits; AgX greys skin, body import thread).
4. **Studio sweep** (`Backdrop`): floor, quarter-circle cove, back wall, matte grey (or white/black/green), one mesh
   function used by film, Rendered and the Cycles check.
5. **Sky**: physical sky (Nishita single scattering as Cycles' Sky Texture, baked to an equirect map on the CPU and
   drawn by the existing HDRI path) with sun elevation, rotation, altitude, air, dust, ozone, sun disc/size/intensity;
   HDRI set (Poly Haven CC0 2k: overcast, partly cloudy, dusk, small studio, loft studio) with rotation and strength.
6. **App** (Stage with benches bible): Light verb on the rail opens a glass preset window (Studio / Real world /
   Epic / Magical tabs, a card per preset, click = apply, one undo step; Save as preset). Lamps drawn as outlines on
   the stage; a picked lamp gets move / aim / size handles (the handle layer); a Lighting tray in the right stack
   lists lamps with every setting, plus World (sky/HDRI/colour), Atmosphere and exposure; view (Standard/AgX) stays
   in Render settings and a preset sets it. New actions are in the UI monkey test.
7. **Cycles check** (`experimental/orrun-render/tools/slang/lighting_check.py` + `orrunrender.bench.cycles` learning
   sky, HDRI, every lamp setting, world fog): the same scene (legal test body: the human family founder; a sphere
   and a card) in film mode and Cycles per preset and per lamp setting.
8. **Atmosphere** (`look.Atmosphere`): world fog (density from visibility distance, Koschmieder 3.912 / V; colour;
   anisotropy), height fog (falloff height, base), fog box with noise, per-light volume factor. Rendered as an analytic
   medium inside the film renderer's existing delta tracking (summed majorant with the pyro grid), ratio-tracked
   shadows, so sun and spot shafts (god rays) come out of it. Cycles check uses a world/box Principled Volume.

## Out of scope (later, in the research notes)

- Light filters (barn doors, blockers, gobos/cookies), IES profiles, window portals, light linking, light tree for
  thousands of lamps, Prague / Hillaire aerial-perspective sky, multiple-scattering sky, clouds, aurora, bloom.
- Lights and fog as graph nodes (they live in scene lighting until the graph carries render objects).
- Changing the global default look or view of new scenes, and skin material values.
- Equiangular sampling for lamps in fog if delta tracking + NEE meets the fog gate (8); added only if it does not.

## Acceptance (automated)

1. Unit (CPU): every light setting round-trips through JSON and the scene file; temperature, exposure, normalize and
   physical-unit input give the Cycles radiance formulas; presets resolve with positions scaled by subject height
   and power by its square (same irradiance on a 0.25 m head and a 1.75 m body within 1%), turned to the camera;
   the sweep is one connected sheet, floor at the ground, cove tangent to floor and wall; the Nishita bake matches
   reference values; an HDRI world loads (`env_map`) and a missing file falls back with a note.
2. Format 19: a format 18 file loads with `lighting` None and builds the same render scene as before; the corpus
   keeps a format 18 file; lighting saves and loads unchanged.
3. Commands: one undo step each, clear refusals, `render_final` and Rendered use the scene's lighting.
4. App (offscreen Qt): the preset window applies a preset; add/edit/remove a lamp; a handle drag moves a lamp in one
   undo step; monkey coverage passes.
5. Cycles agreement, CPU (lavapipe film vs bpy Cycles, 96 px, every lamp kind/shape/spread/spot, sky, HDRI, fog box
   and two presets on the founder body): mean brightness within 5%, FLIP mean under 0.1 against Cycles' converged
   picture. Full-size run on MoonHome (pinned) for every preset.
6. Fog: a spot in a fog box shows a beam (in-beam vs out-of-beam brightness ratio above 3) and matches Cycles (5).
7. Fresh-subagent verify against this plan, reported in the PR.

## Notes

- Units (Cycles): area radiance P / (A pi) (disk/ellipse area = pi/4 x size x size_y), on axis E ~ P / (pi d^2);
  point/spot sphere radiance P / (4 pi r^2 pi), so E = P / (4 pi^2 d^2); sun disc radiance E / (pi sin^2(angle/2)).
  Light exposure multiplies power by 2^exposure. Physical input: lux at distance d -> W such that E (W/m^2,
  Blender's unit) = lux / 683 * pi ... see `look.lux_to_power`: Blender treats 1 W/m^2 of sun as giving diffuse
  white radiance 1/pi; we take 1 W/m^2 = 683 lux / (luminous efficacy factor) as Blender's "photometric" docs do.
- Presets aim for key irradiance about 3 W/m^2 (the old sun was 3.2) so exposure stays near 0.
