# Rendering

**Status, 17 December 2026:** final frames come from Orrastra Render (film mode) inside the app. Blender is no longer
needed for a final; it keeps compositing (it reads our multilayer EXRs) and Cycles stays a reference renderer in CI.

## Final renders in the app (Orrastra Render)

Cameras, lenses, 3D, the anime look, which rays see an object, and every other render setting: [CAMERAS.md](CAMERAS.md).

- **Render > Render Image (F12)** renders the frame on screen; **Render Animation (Ctrl+F12)** renders every cooked
  frame of the play range. **Stop Render** or Esc stops (frames already written stay). The viewport's own pictures
  moved to Save Viewport Image and Render Flipbook (no shortcut).
- **Render > Render Settings** (saved in the scene, format 12; one undo step): size, samples a pixel, bounces,
  denoise (Open Image Denoise), spectral (hero wavelengths), output path (`#` = frame number; relative paths go
  in the renders folder, Preferences > File Paths) and the camera (the viewport's view, or one fixed view).
- **Sampling and clamping** (Render Settings, scene format 16), as Cycles' panels: *Noise threshold* turns on adaptive
  sampling (a pixel stops once its error estimate, Cycles' formula, is under it; 0.01 is Cycles' default; off by
  default), *Min samples* (0 = automatic, 16 / threshold^0.3), *Time limit* (seconds a frame; stops early) and
  *Clamping* direct / indirect (the most light one light contribution adds at the first hit / after it, each light
  sample and each emitter hit clamped on its own rather than Cycles' whole sample; off by default).
- **Glass Samples** (Render Settings > Sampling, scene format 67; off by default): final renders only. After the
  frame's samples, the pixels in which the camera saw glass (and the 2 around them) go on until they have this many,
  and the rest of the picture stays as it was. Glass seen only in a mirror or behind other glass gets no extra samples
  of its own. With adaptive sampling a glass pixel that stopped early gets the same number of extra samples as the
  others. Not with a shadow catcher in the scene. Blender has no such setting.
- **Glare** (Render Settings, scene format 27; off by default): the light a lens spreads round very bright things, put
  on the finished picture. *Glare* is the share of the light that is spread (0.1 a clear lens, 0.3 a misty one), *Size*
  the halo's radius as a share of the picture, *Glare star* the points an iris makes and their turn. It moves light
  and adds none, so there is no threshold to tune and an ordinary picture barely changes. The EXR's `Combined` has it
  and the `Glare` pass holds what it changed (Combined less Glare is the picture without it). The still Rendered view
  shows it too.
- **Motion blur** (Render Settings, scene format 14; plan `docs/plans/motion-blur-ocio.md`). Off by default; the
  shutter is in frames, centred on the frame unless `blur_position` says otherwise (0.5 = a 180 degree shutter). Each light sample is taken at its own
  moment in the shutter (the pbrt-v4 / Cycles model), from three keys per thing that moves: the frame before, the
  frame and the frame after. The camera, fields (moved and turned), meshes and characters (bending skin), posed
  bodies (shells) and hair all blur; lamps don't move during the shutter. Works on every Vulkan GPU (no
  vendor motion extension): moving things sit in swept boxes and are hit at the sample's moment
  (`orrunrender/motion.py`, `inst_at`/`inst_ray` in `slang/res.slang`). **Smoke and fire** are read where they were at the
  sample's moment, carried back along their own speed. **Water, spray, foam, sand and snow** get a new surface every
  frame, so a lattice that goes with the material bends the surface instead (`orrunrender/flow.py`). *Smoke and water* in
  All settings makes that blur longer or shorter. Film renders and the Rendered view's still
  preview blur; the moving real-time view does not.
- **Colour** (Render Settings > Colour). OpenColorIO 2.6 with the built-in ACES 2.1 CG config
  (`orrunrender/ocio.py`). Views: AgX (default, the same curve as before), Standard, ACES 2.0, Raw; displays sRGB and
  Display P3. Rendering stays in linear Rec.709; the EXR is linear and tagged (`colorInteropID`
  `lin_rec709_scene`), only the PNG and the screen get the view. The Rendered view shows the scene's Render
  Settings colour; on the GPU it runs OCIO's own shader (compiled by Slang), so it matches the final.
- **What is rendered** (`src/orrunfx/render/orrun.py`, `build_scene`): the displayed field (with its surface
  tiles), boxes, broken pieces, sheets, cloth (each fabric's material), characters (posed skin mesh in skin
  shading until they are made as bricks), liquid (a smooth surface from the particles), smoke and fire (the
  bake's grids as a volume), hair, the Look's lamps and sky (gradient worlds are a real sky now) and the floor.
  Object settings (Lens > Visibility) decide what of it each kind of ray sees. Notes in the result window say what was left out (sand grains need a grain primitive; HDRI worlds).
- **Files.** The output's ending picks the format (pictures and videos, [CAMERAS.md](CAMERAS.md#files)). A `.exr` output writes one multilayer EXR with Blender's pass names (Combined denoised plus
  "Noisy Image", Depth, Normal, light passes, Cryptomatte) and a display PNG (the Render Settings view) beside it; `.png` writes the
  PNG only. Spectral renders write Combined only.
- **How.** Each frame's scene is built in the app and rendered in a child process (`python -m orrunfx.app
  --render`; SlangPy holds Python's lock while it waits on the GPU), so the window stays live.
- **Agents (MCP).** `get_render_settings`, `set_render_settings` and `render_final(frames="1-48")` do the same
  without the window (`src/orrunfx/core/render_commands.py`).
- **Without the app.** `orrunfx-shot render shot.orrun --frames 1-240 --chunk 3/8` renders a saved scene from the command
  line, for scripts and render farms ([INTERCHANGE.md](INTERCHANGE.md)).
- **Moving camera.** The render camera can be keyed on every frame (`core/render_camera.py`): importing a scene file that
  holds a moving camera does it. Every final render follows it, motion blur included; setting a camera by hand removes
  the keys. A Camera node in use comes before it ([CAMERAS.md](CAMERAS.md)). The simulation never runs again for it.
- **Rendered view.** While the view moves it shows the real-time core (fields under the sun); when it is still,
  the film preview draws the whole shot, the same scene Render Image renders.

## The render window (F11)

**Render > View Render (F11)**, or a click on a finished render, opens it. The wheel zooms at the pointer, dragging pans, and
it has exposure, gamma, the view, single channels, every layer of the EXR, a histogram and the numbers under the
pointer (read from the file, before exposure). Slots keep earlier renders; Compare shows two of them as a wipe, side by side or as
their difference. Exposure and view change what you see, never the file. Code: `app/render_view.py`, `render/layers.py`.

## Lamps

Everything here is per lamp, in **Light > Lamps** and in `set_light`, `add_blocker` and `add_portals`. The Lit view shows every lamp's
position, color, size, cone and shadow; the Rendered view, once still, and every render show all of it.

- **Gel**: a colour filter. **Pattern**: light through a window, leaves, blinds or your own picture. **IES**: a real fitting's light profile.
- **Flaps**: four barn doors, for point, spot and area lamps (a sun takes neither flaps nor an IES file).
- **What it lights**: the lamp's share of matte, glossy and see-through light, whether it casts shadows, and whether the camera sees it.
- **Blockers**: a card, disc, box or ball that holds light back from one lamp or all of them (from several with `set_blocker`). The camera and other lamps don't see it.
- **Light portal**: an area lamp set to Portal gives no light. It shows the renderer where daylight comes in, so a room has less grain
  at the same samples. *Portals in a Building* (`add_portals`) puts one in every opening.
- **Solo**: shows one lamp alone in the view. It is not saved and renders ignore it.

The **Interior Room** node draws a furnished room behind a flat window, another one for every window, without any geometry.

## Large stills and stopped renders

While a picture renders, its progress is saved beside it (`.<picture>.part/`), about once a minute and never more than 2% of
the time; Stop saves first (asked twice, it stops at once). After Stop, a crash or a power cut, **render again** and it goes on from the last save, to the very same
picture. A changed scene, frame or setting starts afresh. The folder goes once the picture is finished. *Go on after a stop* turns
it off. A picture too large for the graphics card is drawn in tiles by itself; *Tile size* sets their size. Tiles are denoised
together, so they leave no seams. Code: `render/tiles.py`.

## Denoising

The denoiser (Open Image Denoise) looks at two pictures beside the render: the colour and the direction of what each pixel shows.
Clear glass and mirrors (roughness up to 0.1) are looked through, to what is behind or in them, so it doesn't smear that. A
spectral render still stops at the glass. For the saved file the two are cleaned first (*Denoise Prefilter*); the viewport
cleans everything at once, which is quicker. It works on one frame at a time: with too few samples a movie can still flicker.

## Rendering in Blender (compositing and reference)

To render in Cycles instead (or build a .blend to composite in), export a cache from Orrastra (the `export_cache`
command, or the File menu), then render it in Blender Cycles:

    orrunfx-blender shot.usda --frames 1-48 --samples 256 --res 1920x1080
    orrunfx-blender shot.usda --blend shot.blend --no-render     # build the scene, light it by hand

- **Finding Blender.** In this order: `--blender PATH`, the `ORRUNFX_BLENDER` env var, `blender` on PATH, then
  the usual install folders (Program Files, the Windows user Programs folder, Steam, /Applications, /opt).
  Blender 4.2 or newer is needed.
- **What gets built** (`src/orrunfx/render/blender_scene.py`, runs inside Blender):
  - the cache through Blender's USD importer, with animated boxes and animated fluid points;
  - fluid points meshed every frame (points to volume to mesh, smoothed) and shaded as water;
  - the tank (a guide cube in the cache) rebuilt as glass on a dark frame;
  - boxes bevelled and coloured;
  - a studio with a glossy floor, a lit backdrop, a key light and a camera framing the tank.
- **Output.** `--out renders/shot_####` writes PNGs, with `####` replaced by the frame number. `--frames`
  takes `all`, `12`, `1-48`, `1-48x2` (every 2nd frame) or `3 4 8`.
- **GPU.** Cycles tries OptiX, then CUDA (and HIP, Metal or oneAPI elsewhere), and falls back to the CPU.
  Use `--device CPU` to force the CPU.
- **Many frames.** For long shots, split the frames across RunPod pods with `orrunfx-render`
  ([CLOUD_GPU.md](CLOUD_GPU.md)). Renders over 30 minutes wait for the local 4090.
- **Tests.** `tests/render` covers this. The Blender half runs in CI against Blender as a Python module
  (`pip install bpy`).
