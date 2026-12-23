# Film cameras, IMAX and 3D shapes, and the anime look

Thread "Build film cameras and anime look" (2026-12-23). Arc chose "Build it" on the research thread's plan
(https://claude.ai/artifact/8jMf6V5Ka4VfJsGWrTMy9h). One PR, built on PR 656 (moving render camera) and PR 661 (value
and material nodes). Bar set by Arc: the same settings as Blender, and nothing worse than Blender.

## Goal

A shot is filmed with a camera that behaves like a real one: a body and a lens, a focus puller, a rig, an operator and
shake, each a node. A scene holds several cameras. Everything a Blender user can set about a camera, the frame, the
light paths and an object's part in a render can be set here, and does something. With nothing set, a render is the
picture it was before.

## Design

- **One camera path.** `core/render_camera.py` `camera_at(scene, frame)` stays the only source: renders, exports, the
  viewport and Follow Camera read it. It returns {eye, target, up, fov} as before, plus lens keys readers may ignore.
  `cut_frames(scene)` lists the first frame after each cut.
- **Camera chain.** A new wire type, `camera`. Nodes: Camera Body, Lens, Focus, Rig, Operator, Shake, Impact Shake,
  Camera Output. A scene camera is either plain settings or the result of a node graph.
- **Time.** Lag, overshoot and shake are solved from the shot's first frame forward with a fixed step, so frame 80 is the
  same rendered alone or in a range. No clock and no unseeded chance. The camera never changes a simulation and never
  re-runs one; following a simulated object reads its recorded positions.
- **Renderer.** One shared lens module makes the camera ray for the film kernel and the data passes. Scenes that use none
  of the new settings compile the kernel they compile today.
- **Settings.** One schema (key, label, group, limits, default, Blender's name, help) feeds validation, the panels, the
  docs table and the tests, so a setting cannot exist in one place only.
- **Scene format 33** for cameras and new render settings. Old files open unchanged.

## Scope

1. Camera Body and Lens: sensor, focal length, f-stop, blades, squeeze, shutter; distortion, dark corners, cat's-eye
   blur, colour fringing, focus breathing.
2. Focus: click to focus, lock onto an object, pulls with timing. Rig: tripod, dolly, crane, Steadicam, car mount,
   drone. Operator: follows late, overshoots, corrects. Shake: recorded handheld motion, strength, speed, lens-aware.
3. Impact Shake: collisions, explosions and footsteps shake the camera, delayed by distance and sized by the event.
4. Several cameras; takes on one simulation; cuts at timeline markers; views side by side; frame guides; shot presets
   and commands so a described shot becomes ordinary nodes.
5. IMAX shapes 1.43:1 and 1.90:1 with a widescreen-safe crop guide; 3D pairs with a comfort warning; 48 fps.
6. Anime look: two-tone shading, smoothed or copied shading normals, outlines and inner lines, held frames.
7. The settings below, and the 18 per-object settings that were only stored.

## Settings (Blender 5.3.1's list)

"Have" was there before this work, "done" came with it.

| Area | Setting | Status |
|---|---|---|
| Camera | perspective, field of view | have |
| Camera | orthographic + scale; focal length in mm; sensor width, height, fit | done |
| Camera | equirectangular (+ limits), cube face, mirror ball, fisheye equidistant, equisolid, lens polynomial, central cylindrical | done |
| Camera | custom camera code | done |
| Camera | shift x, y; tilt-shift (focus plane tilt, roll); near and far clip | done |
| Focus | on/off, object or bone, distance, f-stop | done |
| Focus | blades, rotation, ratio; blade curvature; picture that shapes the blur | done |
| Lens | distortion (radial, uneven, from a map); squeeze; colour fringing sideways and in depth; natural and optical dark corners; focus breathing; per-camera exposure | done |
| Motion | blur on/off, shutter | have |
| Motion | shutter position, opening curve; rolling shutter, direction, duration; per-object blur and steps | done |
| Time | frame rate | have |
| Time | time remapping, frame step | done |
| 3D | parallel, off-axis, toe-in; eye spacing, convergence, pivot; spherical 3D, pole merge | done |
| Views | several named views in one go; cameras bound to markers; aim, follow, attach, limit | done |
| Viewport | look through, camera to view, safe areas, sensor outline, limits; thirds, centre, diagonals, golden, harmony; surround; background pictures | done |
| Frame | width, height | have |
| Frame | percentage, pixel shape, render region, crop | done |
| Film | exposure, view, display | have |
| Film | transparent, transparent glass, pixel filter and width; look, gamma, curves, white balance | done |
| Sampling | samples, adaptive, minimum, time limit, denoise, seed | have |
| Sampling | light threshold; denoiser quality and guides; viewport samples and denoise | done |
| Light paths | total bounces, clamping | have |
| Light paths | bounces by type, minimum bounces, caustics, glossy blur, fast ambient light | done |
| Output | layered EXR, PNG | have |
| Output | EXR compression and depth; JPEG, TIFF, WebP, AVIF, DPX, Cineon, JPEG 2000; video; burn-in; metadata; overwrite or skip | done |
| Object | hide in viewport, hide in renders; seen by camera, diffuse, glossy, glass, volume, shadow; holdout; shadow catcher | done |
| Object | name, axes, wireframe, bounds, in front; display style; colour; motion path; light linking | done |

Settings with nothing to act on in our renderer. They get no control, because a control that does nothing is worse than
none:

| Setting | Why |
|---|---|
| Path guiding | Our renderer has no path guiding. Building it is renderer work Arc has stopped. A real gap against Cycles. |
| Volume step size and limit | Our volumes are sampled without steps, so there is no step error to trade. |
| Subdivision (dicing) rate | Fields render at their own cell size, set on the object. |
| Camera and distance culling | Cycles uses them to save memory in its scene copy; ours keeps far bricks out by level of detail. |
| GPU debug, tile size | Tune Blender's own engine. |

RenderMan and Arnold, from their public guides: bokeh shaping, shutter curves, rolling shutter, filters, holdouts, ray
visibility and light linking are covered above.

### Where a setting does less than Blender's

| Setting | What is missing |
|---|---|
| Per-object blur steps | An object's own blur can be turned off. Movement in the shutter is read at three moments for everything (before, at and after the frame), so there is no count to raise. |
| Box filter width | The box filter is one pixel wide. The other two filters take any width. |
| View transform, look, curves | One set for the scene. A camera has its own exposure and shutter only. |
| Time stretching | Shows whole simulated frames. It does not blend between two. |
| Guides, side views, red and cyan preview | In Solid and Material. The Rendered view shows the camera's picture alone. |
| Ray visibility | Loose grains, loose points, smoke and fire can be hidden from renders, not from single kinds of rays. A lamp has no ray switches. |
| Drawn lines | On surfaces. Hair has none. |
| Text inside files | EXR, PNG, JPEG and videos carry it. TIFF, WebP, AVIF, DPX, Cineon and JPEG 2000 files don't. |
| Keys | Numbers and places. Choices, switches and seeds of a camera node hold for the shot. |
| Camera code | Renders and the Rendered view follow it. Solid shows a plain camera for it. |

## Out of scope

Compositing nodes (Blender keeps that job). Tracing every glass element, dirt and raindrops on the lens, matching a
camera to real footage. AI restyling of pictures.

## Acceptance

1. A scene with no new setting renders bit for bit what it rendered before; every old scene file opens unchanged.
2. Blur size at set distances matches the lens formula within 3%. Field of view matches focal length and sensor.
3. Distortion matches a second implementation within 0.5 pixel. Each projection matches its published formula.
4. Recorded shake plays back as recorded at strength 1; frame N alone equals frame N in a range.
5. A blast shakes the camera on the frame its front arrives, harder when closer.
6. Moving or changing a camera re-runs no simulation.
7. Every row marked "done" has a test that the setting changes the result it names, and every one of the 18 object
   settings has one.
8. Shutter, filter, holdout, shadow catcher, transparent film and ray visibility agree with Cycles on small scenes.
9. New actions are in the UI monkey test; the node contract only grows.
10. Real-app pictures and a short clip go to Arc before merge. A fresh agent checks the work against this file.
