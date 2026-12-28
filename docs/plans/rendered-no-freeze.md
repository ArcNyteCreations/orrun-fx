# Plan: Rendered view never freezes the window (2026-12-19)

**Why.** Owner, installed test build (main, run 50412176313) on Obelisk's 4090, scene "Floating boxes" (three boxes
over a liquid sim): clicking Rendered froze the whole window for minutes. The 4090 was shared with runner jobs and
llama-server (Qwen 35B loaded), so VRAM and GPU time were short.

**What blocks the window (measured on lavapipe, `fluid_tank_gate`, 480x320, cProfile).** Everything Rendered does
runs on the GUI thread, and SlangPy's `device.wait()` holds Python's lock (checked: another Python thread gets ~1.5%
of its normal progress during a wait), so even a GPU wait on another thread freezes the window.

1. First frame: `RenderedView.encode` builds a `SlangViewport` for the fields (renderer, BVH builds with waits, light
   cache surface samples read back, 4 warm frames then `device.wait()`).
2. 0.3 s later `_whole` builds the whole shot on the GUI thread: `shot_from_view`, `render.orrun.build_scene` (the
   liquid's particle surface on the sims' GPU, `points_store`), then `set_scene` builds a second full core (warm +
   wait again), then `set_film_scene` pickles the whole scene and writes it into the film worker's pipe (blocks
   while the worker is still starting).
3. Every frame: `_show_frame` submits a new path-traced frame whether or not the last one finished, so a slow,
   shared GPU backs the queue up and `acquire_next_image` / the swapchain block; the backdrop copy does a
   `device.wait()` every `BACKDROP_EVERY`.
4. Leaving Rendered or a rebuild: `FilmPreview.close()` waits up to 10 s for the worker on the GUI thread.

On lavapipe the first two frames took 232 s and 115 s; on a 4090 alone these are short, but with the GPU shared and
VRAM oversubscribed (WDDM pages to system memory) every wait stretches.

**Goal.** Clicking Rendered (any scene, any GPU load) never blocks the window for more than a short, bounded
moment: the scene is prepared in the background with a progress line over the view, Esc or leaving Rendered cancels
it, and a GPU without room says so instead of trying.

**Scope.**
1. `app/vk/rendered.py`: a `RenderedView` prepares its scene on a worker thread (`build_scene`, or the whole shot
   via `shot_from_view` + `render.orrun.build_scene` + `core_scene`) and delivers it through `UiResults`. The
   fields-only core is skipped when the whole shot is coming (one build, not two). While preparing, the view draws
   its Solid look with a status line ("Preparing Rendered view: <step>", Esc cancels). A newer request or leaving
   Rendered drops a stale result (job ids).
2. Low VRAM: before building, the worker reads free GPU memory (`nvidia-smi` where present; none: no check) and
   compares it with the scene's estimate (store bytes x margin + frame targets). Too little: no build, the line says
   how much is free and that other programs hold the rest, the view stays Solid's look, and a later click retries.
   Any exception from making the renderer (out of memory, device lost) does the same with its message, no crash.
3. Orrun Render: `SlangViewport(..., wait=False)` submits the warm frames without `device.wait()` (the queue orders
   them before the first frame). `FilmPreview` posts on its own writer thread (a full pipe never blocks the caller)
   and `close()` returns at once, reaping the worker on a thread (kill after 10 s).
4. `app/vk/surface.py` frame pacing: a frame is recorded only when the last frame's submit has finished
   (`device.is_submit_finished`); otherwise the tick re-polls a few ms later. The backdrop copy is read back from
   the previous frame once its submit finished, no `device.wait()`. `render_to_image` (pictures, tests) stays
   synchronous.
5. Window-stall log: a GUI-thread heartbeat re-arms `faulthandler.dump_traceback_later`; if the window's thread is
   stuck for `ORRUNFX_STALL_S` (default 20 s) every thread's stack is appended to `stall.log` in the app's log folder
   (the app goes on). So the next freeze report carries its cause.
7. Found while measuring: the app's render device (`orrunrender.slang.shared_device`) was made without SlangPy's
   shader cache, so every session compiled Rendered's programs cold on the window's thread (the film worker already
   used the cache). `shared_device` now uses `shader_cache_dir()`.
6. Tests (lavapipe, offscreen Qt): entering Rendered on the fluid tank returns at once (GUI thread not blocked by
   the build: a heartbeat timer keeps ticking), shows the preparing line, then draws a path-traced frame; Esc /
   switching away cancels and the late result is dropped; a forced low-VRAM reading and a renderer that raises
   both fall back with the message; pacing skips a frame while the last submit is unfinished; FilmPreview close
   returns fast with a hung worker; the stall log writes a stack for a blocked GUI thread. Monkey test: no new
   action (Rendered button exists; Esc already a key).

**Follow-up (2026-12-27).** With an imported person (205,724 bricks, 2 GB of tiles) the window still stood for 52 s on an RTX 4090:
46 s decoding and packing the tiles, 4.8 s the light cache's layout. Packing now runs on the scene's own thread
(`SlangViewport.pack`), and the renderer goes onto the GPU in steps, a little every frame (`SlangViewport.advance`,
`RenderedView._rise`); the picture that was up stays until then while the camera holds still. In
that moving view a ray past a clear film also missed an eye the film touches (black eye whites): it now looks back over the
step it took, as film mode does (`field_trace`'s `back`). Cards are cut to
0.07 mm there, not 0.25, and only where their picture is not clear: hairs, not dots.

**Out of scope.** Removing the remaining short GPU waits inside renderer construction (BLAS builds, surface sample
read back: needed before the first trace; bounded by the VRAM check); moving the real-time core into its own
process; the black boxes over the window (other thread); any change to how Rendered looks.

**Acceptance.**
1. New tests pass on lavapipe; `tests/app/test_vk_viewport.py`, `tests/app/test_ui_results.py`, orrun-render's
   film preview and viewport tests pass.
2. On lavapipe the GUI thread's longest block while entering Rendered on the fluid tank drops from minutes to the
   renderer construction alone, and the preparing line shows meanwhile (measured, numbers in the PR).
3. One 4090 check pinned to Obelisk only if CPU can't answer something (not planned).
4. Fresh-subagent verify against this plan, reported in the PR.
