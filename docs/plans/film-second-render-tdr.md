# Plan: film renders never trip the Windows GPU timeout (2026-12-20)

**Why.** P3 grown-body film runs (slang-render `cmd=tools/slang/grown_body_film.py`, two views a process) lost the
Vulkan device (`VK_ERROR_DEVICE_LOST`) on MoonHome's 4080 (runs 50528660774, 50536763807, 50569142235) and on
Obelisk's 4090 (50541598028). It looked like "a second `FilmRenderer` in one process loses the GPU".

**What the logs say.** Two separate long GPU jobs, both Windows timeouts (TDR, ~2 s a job):

1. **The denoiser's guide pass is not sliced.** In 3 of the 4 runs the device was already lost in the *first* view,
   after its raw picture: `denoised()` -> `aov.denoise_features` -> `_first_hit` dispatches 16 samples of the whole
   frame (614x1024, relief walk + AO rays) as ONE submission. The `_den` PNG came out blank (a few bytes), then
   `close()` hit `vkQueueWaitIdle` DEVICE_LOST. The same blank `_den` pictures are in the archived hand round
   `film10/windows/` (guide_spp 64). The main film kernel has been sliced on Windows since PR 487; the AOV pass never was.
2. **The main render's slice sizing trusts the last slice.** `_render_sliced` resizes each slice by the time of the
   one before (up to 2x a step). Slices run in pixel order, so cheap sky rows grow the slice and the next slice lands on
   the dense body at that size; a slice that costs >4x its budget passes 2 s. In run 50569142235 the first view
   finished clean and the second view's *main render* was lost 43 s in, with no earlier error: this, not leftover
   state from the first renderer. The second view starts from the blind first guess again (`_slice` is per renderer).

Teardown itself (`SlangRenderer.close`, OIDN's shared CUDA device, Warp's context) shows no fault in the logs; the
regression test still covers two renderers one after the other, with the denoiser, in one process.

**Goal.** On Windows no film dispatch (beauty or AOV/guide pass) is sized past a fraction of the timeout, whatever the
picture's cost varies across the frame, so a process can render any number of film views with the denoiser.

**Scope.**
1. `slang/aov.slang`: `AovFrame.pix0/pix_n` (a dispatch covers a pixel range, as film.slang does).
2. `slang/film.py`: one slicer (`FilmRenderer._sliced`) for the beauty kernel and the AOV pass. It keeps a **cost map**
   (seconds a pixel, per block of pixels, from the slices that ran) per kernel, and sizes each slice from the predicted
   cost of the pixels it will cover, not from the slice before. Blocks not yet measured (the first pass) take the
   dearest rate seen so far, and a slice never covers more unmeasured pixels than the first guess (128k, the size
   PR 487 already relied on). A whole-frame multi-sample dispatch rescales the map instead of flattening it.
   `slice_max_s` records the longest slice (logs and the GPU check). The guide pass skips the Cryptomatte readback.
3. `slang/aov.py`: `_first_hit` dispatches through the slicer when `r.slice_s > 0` (Windows), one submission per slice;
   results unchanged (same sample seeds a pixel).
4. Tests (lavapipe, forced slicing): guide/AOV pass sliced == one submission; a frame whose cost jumps across rows is
   sliced so no slice is predicted past budget (unit test of the sizing on a synthetic cost map); two FilmRenderers one
   after the other in one process (render + guides/denoise + close) give the same picture.
5. GPU check on Obelisk (target=obelisk, gpu=4090): grown body two views + denoise in ONE process on a scratch branch
   (P3 branch + this fix), prints `slice_max_s` per view.

**Out of scope.** Changing P3's fresh-subprocess-per-view workaround (stays; harmless). Device-loss recovery
(`render_picture` retry exists). TdrDelay registry changes (project rule: never). Linux/lavapipe (no timeout there).

**Acceptance.**
- Lavapipe tests above pass; existing `test_film_sliced_dispatches_match_one_submission` and AOV tests unchanged.
- 4090 run: both views raw + `_den` written (non-blank) in one process, no DEVICE_LOST, every view's `slice_max_s`
  under 1.0 s (budget 0.5 s, timeout 2 s).
- Fresh-subagent verify against this plan, reported in the PR.
