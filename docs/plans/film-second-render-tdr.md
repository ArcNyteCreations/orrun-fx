# Plan: film renders never trip the Windows GPU timeout (2026-12-20)

**Why.** P3 grown-body film runs (slang-render `cmd=tools/slang/grown_body_film.py`, two views a process) lost the
Vulkan device (`VK_ERROR_DEVICE_LOST`) on MoonHome's 4080 (runs 50528660774, 50536763807, 50569142235) and on
Obelisk's 4090 (50541598028). It looked like "a second `FilmRenderer` in one process loses the GPU".

**What the logs and measurements say.** Windows timeouts (TDR, ~2 s a GPU job), two causes:

1. **The denoiser's guide pass was not sliced.** In 3 of the 4 runs the device was lost in the *first* view's
   `denoised()`: `aov._first_hit` dispatched 16 samples of the whole 614x1024 frame as ONE submission (blank `_den`
   PNG; same blank pictures in the archived hand round `film10/windows/`).
2. **Single light paths of ~1.7 s.** Check run 50573777962 (Obelisk 4090, this fix's first version, both views in
   one process) rendered the front view and its denoised picture, then lost the device in the second view; the
   longest slice was ~1.7 s even when slices were a few dozen pixels. A per-pixel count of scene queries on the
   baked woman (lavapipe, three-quarter view, 1 spp) found it: mean 0.9 subsurface steps a pixel, p99.9 114, max
   293 - rare skin walks running the full 256-step cap deep inside the body. The film kernel runs a whole path in
   one GPU thread (megakernel), so such a path can't be cut by slicing pixels.

A first attempt sized slices from a per-pixel cost map: dispatch overhead fed back into it and it made 64-pixel slices
(front view 73 min instead of ~4). Reverted; the old adaptive slice sizing stays.

**Goal.** No film path or dispatch runs near the timeout, so a process can render any number of film views with the
denoiser, with the picture unchanged within noise.

**Scope.**
1. `slang/aov.slang` + `aov.py`: the AOV / guide pass dispatches pixel ranges (`AovFrame.pix0/pix_n`) through the same
   slicer as the beauty (`FilmRenderer._sliced`, old adaptive sizing, per kernel) when `slice_s > 0` (Windows); the
   guide pass skips the Cryptomatte readback. `slice_max_s` records the longest slice.
2. `sss.slang`: `SSS_MAX_STEPS` a link-time constant (default 256 for pt.slang etc.); `FilmRenderer.sss_max_steps`
   exports 64 (`ORRUNRENDER_SSS_STEPS` to change it). Same-seed A/B on the body (16 spp): red -0.07%, G/B unchanged.
3. Tests (lavapipe): sliced guide pass == one submission; two FilmRenderers one after the other in one process give
   the same picture; existing film tests (Warp goldens) still pass with the cap.
4. GPU check on Obelisk (target=obelisk, gpu=4090): grown body, two views + denoise in ONE process, scratch commit
   (P3 branch + this fix), prints `SLICE_MAX`.

**Out of scope.** The real fix for speed and the timeout is a wavefront film kernel (paths cut into short stages):
own phase "Renderer: film v2" (owner 2026-12-20). P3's fresh-process-per-view workaround stays. TdrDelay registry
(project rule: never). Linux/lavapipe has no timeout.

**Acceptance.**
- Lavapipe tests above pass.
- 4090 run: both views raw + `_den` written in one process, no DEVICE_LOST, `slice_max_s` under 1.0 s, front view
  time no worse than the pre-fix ~4-5 min.
- Fresh-subagent verify against this plan, reported in the PR.
