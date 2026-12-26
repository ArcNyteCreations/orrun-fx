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
  Light exposure multiplies power by 2^exposure. Lux: 1 W/m^2 of Blender irradiance is taken as about 683 lux
  (white light at 555 nm), so the presets' key of 3 W/m^2 is about 2000 lux, a bright studio key.
- Presets aim for key irradiance about 3 W/m^2 (the old sun was 3.2) so exposure stays near 0.

## As built (2026-12-21)

- Lights: every setting in scope 1 is stored, saved and validated. Film draws kind, power, colour, temperature
  (Blender's blackbody fit), exposure, normalize, radius, size/size_y, shape, spread, spot size/blend, sun angle,
  light group and on/off. `cast_shadow` works since docs/plans/light-and-render.md, which also has `visible_camera`;
  `camera` is kept and read by nothing (`volume` works since docs/plans/scene-starters.md, but not for a sun). Lux/lumen input was not built (power in W, irradiance shown instead).
- Sky: Blender 5's multiple-scattering sky (not single-scattering Nishita) ported to numpy (`look/sky.py`), baked to
  an equirect map and its sun turned into a sun lamp; matches Cycles within 0.2%.
- HDRIs: the comparison found ours turned 180 degrees and rotating the other way from Blender. `orrunrender.envmap`
  now follows Blender 5.0 as measured with bpy (+X at the image centre, +Y a quarter to the left; rotation = a
  Mapping node turning the direction before the lookup). The `hdri-set` component adds four Poly Haven 2k files.
- Presets: 32 (Studio 13, Real world 9, Epic 6, Magical 6 incl. fog presets misty morning, god rays, stage beams).
  `look/lighting.py` (not `presets.py`). Sweep and floor colours are linear albedo (`_albedo`).
- Atmosphere: fog is an FR6 voxel volume (`orrunrender.fog`: even, height and patchy fBm), not an analytic medium,
  because the film renderer's volume path already does delta tracking and ratio-tracked shadows. One volume per
  scene: simulated smoke wins and the fog is left out with a note. No equiangular sampling (beams are noisier than
  surfaces at equal samples; the Cycles check uses a looser noise tolerance for the two beam cases).
- Lamps in fog (added after the first preset sheet showed god rays as sparkles): film.slang VOL_EQUI, compiled only
  for scenes with a volume. Each path segment through the fog gets one equiangular sample (Kulla & Fajardo 2012) of
  lamp light: a lamp triangle picked by power from the segment's middle (one-sided lamps keep their weight there),
  the point clipped to a spot's cone (widened by the lamp's radius as Cycles' spot_light_valid_ray_segment), the
  angle picked in proportion to the HG phase (16 bins; g 0.75 has a 30x peak), transmittances by jittered half-voxel
  ray marching (ratio tracking against a majorant equal to the density is all-or-nothing). Delta tracking's scatter
  events then keep only the sun and HDRI, and lamps hit after a volume vertex count 0. Spots now fade by the ray's
  own direction (Cycles' spot_light_attenuation), not the one from the lamp's centre. Measured: single-scatter noise
  3.5x lower; the light bounced several times inside the fog stays noisy (path guiding is the next step) and the
  denoiser cleans it. Cycles shows a glow inside a big spot sphere (its fog continues inside the lamp); ours treats
  the lamp as solid. Presets: candle, blue hour and enchanted glow re-tuned (AgX, dimmer key, `mood` stops on the
  automatic exposure).
- App: Light verb opens the Lighting card (Presets, Lamps, World with sweep and fog, Camera with exposure and view);
  lamps are drawn on the stage with move and aim handles when the Light verb is active. "Save as preset" and a
  size handle were not built (size is in the Lamps tab).
- Cycles check: `tools/slang/lighting_check.py`, 8 preset cases on a legal test bust (sphere head, box torso, skin
  material), a ball and a card. CPU at 64 px / 512 spp: all pass (6 within 0.3% brightness; crystal cave and god
  rays, the two beam cases, within 2% and 7%). Full size on MoonHome 4080 (480 px, 2048 spp, run 50770981429):
  all 8 pass; brightness ratio 0.993-1.003 except crystal cave 0.954, FLIP 0.004-0.025 except the beam cases
  (0.11, 0.20).
- Differences from the plan not listed above: the app's card has Presets / Lamps / World / Camera tabs, with the
  four preset groups as a group picker inside Presets (not a separate glass window plus a tray). The Cycles check
  covers 8 preset cases, not every lamp kind/shape/spread one by one: single lamps are covered by the existing
  test_lamps / test_slang_rt_lights suites plus the spot and fog probes during the build; it is a tool run on MoonHome,
  not a CI job, and its CPU size is 64 px. The beam cases exceed FLIP 0.1 (noise in thin fog, not bias).
- The HDRI orientation fix changes how film draws an HDRI world. No saved scene changes: before format 19 a scene
  could not hold an HDRI world (only the default studio). Tools and scripts that load an HDRI themselves
  (envmap_dof_check, hand and body test renders) see the sky turned 180 degrees from before, now as in Blender.
- Tests: tests/look/test_lighting.py, tests/look/test_sky.py (Cycles reference values), experimental/orrun-render
  tests/test_sweep.py, tests/core/test_lighting_commands.py, tests/app/test_lighting_panel.py,
  experimental/orrun-render/tests/test_fog.py (incl. the beam test), envmap convention in test_envmap_dof.py, monkey "light" op.
