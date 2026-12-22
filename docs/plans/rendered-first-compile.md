# Plan: Rendered's first compile never stops the window, and lighting presets where the light shows (2026-12-21)

**Why.** Owner, 2026-12-21, on Obelisk's RTX 4090: "it crashed when I tried rendered view, also there was no lighting
presets to be able to get a good look".

**What happened.** The window with the posable body stopped answering when Rendered was chosen, and Windows closed it
as not responding (`AppHangB1`, 21:38:03 UTC). There was no GPU reset and no exception. `stall.log`, 20 s in, has the
window's thread at `realtime.py` `r.kernel.pipeline`: the path tracer's first bind. SlangPy makes a compute pipeline
at that moment and holds Python's lock while the driver compiles it. Measured on lavapipe: 29 to 36 s in that one
property, and another Python thread gets no time at all meanwhile, so a worker thread can't help.
`rendered-no-freeze.md` moved the scene's preparation off the window but left this compile on it, taking it for a
lavapipe cost. On the owner's 4090 (driver 617.24, nothing cached) that program alone takes 88.6 s, all of it with the lock held; a new
process then gets it in 0.02 to 0.11 s from SlangPy's own shader cache, which keeps compiled pipelines
(`tools/slang/pipeline_warm_check.py`).
A test on lavapipe sees it as slowness of the software driver, so nothing failed.

The presets were in both builds, only in the Light tool's panel (a folded group of the rail). Nothing in Rendered or
Lit points there. The panel also ignored the view's camera, so with no shot camera a preset's sweep could stand between
the view and the subject.

**Goal.** Choosing Rendered, on a machine that never compiled it, leaves the window answering throughout; and the
lighting presets, portrait included, are one click from the view that shows the light.

**Scope.**
1. `orrunrender.slang.warm`: a helper process that makes the real-time view's pipelines through the same shader cache.
   That cache keeps the compiled pipelines, so the window's own compile afterwards is a read.
2. `app/vk/rendered.py`: the scene job (worker thread) runs the helper once a session for each kind of program set,
   before the window makes its renderer. The view stays Solid's look and says what it waits for; Esc cancels. A helper
   that fails says why, and the view stays Solid. Pictures (`render_to_image`) and lavapipe (no disk cache) compile
   inline as before, except in the app before the first compile is done: a picture then shows what the view shows.
3. `app/stall_log.py`: two open windows write to one `stall.log`; a window that answered all along no longer signs
   another's stall as its own ("answered again after about 1 s", which misled this diagnosis).
4. Stage: a "Light: <preset>" button in the bottom arm while Lit or Rendered shows the shot's light (where Heatmap's
   scale sits in Heatmap). It opens the presets: the portrait first, then every group, the default studio, and Edit
   Lights (the Light tool). The same menu is in the Z menu and View > Shading. Presets face the shot camera, or the
   view's when there is none, from the button and from the panel.

5. The shader cache never fills up. The helper alone did not help on the owner's PC: the window still stopped for 65 s
   on entering Rendered. The app's cache was at 126 of its 128 MB (one set of programs takes about 31 MB), and a second
   process found none of the 20 programs the first had just made; with an empty folder it found all 20, in 0.56 s
   (`tools/slang/pipeline_cache_check.py`). SlangPy evicts by a clock that starts with the computer, so after a restart
   the newest entries can look the oldest. Now the limit is 1 GB, and a folder past half of it is left for a new one.
   That took the stop from 65 s to 5.6 s. The rest was Slang translating the path tracer again: its hash of a program,
   which is the cache's key, depends on the files loaded before it, and the window loaded them in another order than the
   helper. Every device now loads the view's files in one order first (`renderer.VIEW_FILES`).
6. A device keeps its compiled kernels, so a light or shot change that rebuilds the view compiles nothing (it stopped
   the window for another 65 s).
7. A still view stays smooth until it has enough full paths. From the first still frame it showed the raw blend of a
   few paths a pixel, whose specks read as a rough surface close up (owner's question about the plain test box). Now
   the blend goes through the denoiser and fades to the raw picture between 32 and 224 paths.

**Out of scope.** Rendered on lavapipe still compiles on the window's thread. An
OCIO view (ACES 2.0, Raw) picked later in a session compiles its own small display pass there too. New presets, or changes to how any looks.

**Acceptance.**
1. Test: with a slow helper, no renderer is made until it ends, the window's heartbeat goes on, the view says it is
   compiling, and Esc drops it. A failing helper leaves Solid with the reason.
2. Test: `warm.PROGRAMS` names every program a `SlangViewport` makes, so a new one can't be forgotten.
3. On the 4090, with programs no cache has seen (`ORRUN_COLD_SALT`), entering Rendered on a free body in the real
   window never stops it for more than 2 s (`tests/app/rendered_cold_check.py`); without the helper it does. The
   nightly viewport gate runs it.
4. Tests: the button shows only in Lit and Rendered, a pick lights the shot in one undo step facing the view, and the
   label follows undo.
5. Fresh-subagent verify against this plan, reported in the PR.
