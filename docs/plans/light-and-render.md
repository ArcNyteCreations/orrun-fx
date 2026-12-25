# Light and render: blur on water and smoke, lamp controls, windows, a render window, resume

Thread "Build light and render upgrades" (Arc, 2026-12-25). Build 5 of the Houdini comparison. One piece of work, commits
only (no PR of its own): it joins the combined PR. Command API 1.38, scene format 45.

## Goal

Splashes and smoke look filmed, lamps can be shaped as on a set, rooms get daylight without grain, a street of windows
looks lived in, a finished render can be studied in the app, and a long still survives a crash. A scene that uses none
of it renders bit for bit as before, in the same time.

## Scope

1. **Motion blur on smoke, fire and water.**
   - Gas: velocity travels with the frame's gas (it already does in baked files). A sample at shutter time tau reads the
     gas where it was, carried back along its velocity (Cycles' way with a velocity grid); the bound that free flights use is widened by how
     far the gas can move, so nothing is cut off and the picture stays unbiased.
   - Water, spray, foam, sand and snow surfaces: rebuilt every frame, so they have no vertices to follow. The surface is put
     in a lattice of tetrahedra whose corners move with the water, the same exact map that bends bodies (`shell.py`).
   - The sea round a tank: its sheet's own speed.
2. **Lamp controls** (`look.Light`, `look.Blocker`): a pattern in front of a lamp (built-in ones, any picture, an IES
   profile), a color gel, four flaps (barn doors), blockers that hold light back from chosen lamps, solo, and the light's share
   of diffuse, glossy and transmission. Every one works on point, spot and area lamps and in fog; patterns, gels and blockers on the sun too.
3. **Windows**: an area lamp set to Portal guides light samples of the world through the opening; one command puts one in every
   opening of a village house. A Room node draws a furnished room behind a flat window, different for every window.
4. **Render window**: zoom and pan, exposure and gamma, pixel values, channels, layers of the EXR, slots, compare
   (wipe, side by side, difference), a histogram, save as.
5. **Resuming a still**: samples are saved while a still renders; the next render of the same picture goes on from there. Tiles
   for pictures too large for the graphics card.

## Next to Blender 5.3 (settings read from Blender itself, `bpy`)

| Blender | Here |
| --- | --- |
| Light: color, temperature, exposure, normalize, power, radius, spot size and blend, area shape, size, spread, sun angle, volume factor | had them |
| Light: Diffuse, Glossy, Transmission factors | new (in Blender only EEVEE reads them; Cycles ignores them, measured) |
| Light: Portal | new |
| Light: Cast Shadow, camera ray visibility | new where film did not draw them |
| Light nodes: image, IES, blackbody | pattern (picture, IES), temperature; any other node tree on a lamp: not |
| Light: Max Bounces, Multiple Importance, Shadow Caustics | not: we always weigh both ways; bounces are set for the picture |
| Light: Soft Falloff, Custom Distance, shadow map settings | not: EEVEE's, or no meaning in a path tracer |
| Flaps, blockers, gels, solo | Blender has none (built by hand from objects) |
| Volume: Velocity grid, unit and scale | our own simulations know their unit; Render Settings > Motion blur > Smoke and water (`blur_flow`) is Velocity Scale |
| Object: Motion Blur, Deformation, Steps | per object on or off (had it) |
| Image editor: zoom, channels, exposure and gamma, slots, passes, sample line, histogram, scopes | all but the sample line, waveform and vectorscope |
| Use Tiling, tile size | new |
| Resume a still | Blender can't |

## Out of scope

Lamps moving within the shutter, filters in the moving real-time view (as motion blur: the picture gets them once the
view is still), node trees on lamps, MNEE caustics, compositing.

## How it is checked

1. **Nothing changes without it.** Five pictures (lamps, smoke in fog, skin, water, a graph look) are the same bits before and after.
   Speed on MoonHome, old and new in turns: within 2%.
2. **Gas blur.** A block of gas moving at a constant speed blurs to the average of 64 still pictures along its way (ratio within 1%,
   FLIP under 0.05), and matches Cycles with the same velocity grid.
3. **Water blur.** A ball of water flying at a constant speed: as 2. A lattice without motion gives the picture without a lattice.
4. **Lamps.** Each control against a brute force version built of real geometry (flaps and blockers as black cards, a pattern
   as a cut-out sheet) or against Cycles (IES, picture on an area lamp): brightness within 2%.
5. **Portals.** The same mean as without (1%), and at least 3 times less noise at equal samples in a room with one window.
6. **Room node.** The furniture shifts with the eye as a real box room does: against a built room, wall edges within 1 pixel.
7. **Render window.** Offscreen Qt: each control, on EXRs we wrote; pixel values equal the file's.
8. **Resume.** Killed half way and resumed = the bits of the uninterrupted render, also with adaptive sampling; a changed scene starts
   afresh; tiles give the same picture's mean and leave no seams.
9. Every new command and button: unit tests, one undo step, the UI monkey, `ui_lint`, type check. Format 44 files load unchanged.
10. A fresh reader checks the build against this file.

## Results (2026-12-25, on a processor with lavapipe)

1. Same bits: lamps, water, a graph look, smoke with fire, and skin, 64 x 48 with every EXR channel (94 each), old code and new.
   Speed on MoonHome: `tests/app/light_render_shots.py`.
2. Gas: Cycles 5.3's own blur of a moving puff is not usable as a reference: it clips the smoke at its resting bounds and leaves
   bright pixels. The mean of 8 Cycles stills along the way agrees with our blur: brightness 1.0001, the smoke's own share 0.996. The stills themselves agree
   to 1.0002. The test in the repo compares with the mean of 8 of our stills (1.5%), not 64, and measures the error, not FLIP.
3. Water: as the test for gas, 8 stills, 1.5%.
4. Against Cycles, one lamp over a floor, 48 x 48 at 256 samples: plain area lamp 1.0000 and shape within 0.06%; Cast Shadow off 1.0000;
   IES on a point and a spot lamp, shape within 0.5% (we keep the lamp's power, Cycles multiplies it by the file's candela); a picture on an area lamp 1.5% and
   shape within 1.1%. This found the IES files a quarter turn off, now fixed. Cycles ignores the Diffuse and Glossy factors.
5. Portals: mean 1.003 times that without, at 5 x 512 samples (the plain render's own error is 0.3%); the test asks for at least 3 times less grain.
6. Room node: floor and ceiling edges within 1 pixel from three places (test_looks.py).
