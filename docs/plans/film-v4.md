# Film v4: measure film fairly, cut its fixed cost, then the idle lanes

Thread "Renderer: film v2 at 3x Cycles speed" (2026-12-21). Follows film-v2.md and film-v3.md. One PR.

## Goal

Film mode faster than Cycles at equal quality on the gate's skin scenes (head, hand, body; 512 px, 4090), with the
same picture: only unbiased changes (owner 2026-12-20: no approximate skin methods).

## What the 4090 profile showed (Nsight Graphics 2026.4.1 GPU Trace, Obelisk, 2026-12-21)

- Film's ray-tracing dispatch: SM throughput 21-22 %, RT cores 6-8 %, VRAM 0.3 %, L2 hit 99.8 %, L1 hit 80-83 %;
  8-9.5 warps per SM (17-20 % occupancy, the 255-register limit); 8-11 of 32 threads active per warp. Bound by
  divergence and register-limited occupancy, not by traversal or memory.
- v2's wavefront build (b7210fd), traced the same way: film_main 80-91 % of GPU time, VRAM 40-56 %, L1 hit ~30 %
  (path state through memory every step); its separate walk kernel was 6-15 % of time with 15 of 32 lanes active.
  A walk-only pass is not the lever; keeping the path in registers (today's raygen) is why v2 won.
- GPU busy only 62-77 % during short film renders: time outside the GPU.
- Real-time shader profiler: 0 samples for this Vulkan RT pipeline (capture-side), so no per-line data.

## Scope

1. **Fair gate.** film_v2_gate.py timed Cycles by its marginal rate (fixed costs cancel) but film by one 48-sample
   window (a fixed ~30 ms a call counted). Now both: (REF - HI) / (t(REF) - t(HI)) from clean starts, 2 s GPU
   warm-up, median of 3 pairs; the old window rate and film's fixed cost per call are logged.
2. **Fixed cost per render() call.** film_v4_fixed.py splits a call: dispatches vs image(). Found: image()'s
   read-back of the running sum 26-39 ms at 512 px; the dispatches themselves carry no ramp cost (the learnt slice
   survives reset()). Split (run 50787925200): to_numpy of the 4 MB sum 16-24 ms, a 16-byte read-back 0.3 ms (so
   it is slangpy's copy path, ~190 MB/s on Windows, not a wait), numpy conversions 2-3 ms. Kept: lean image()
   (same float32 values, no float64 frame copies, ~2-5 ms). Tried, no gain, removed: a reusable host-visible
   read-back buffer (its to_numpy is as slow), a faster slice ramp, the 1 ms Windows timer. Follow-up (not this
   PR): the Rendered view reads the frame back every update (film_preview.py), ~3.5x the bytes at 720p; it should
   present from a GPU texture or read through a faster path.
3. **Idle lanes (body).** Next, from the profile; to be planned here once 1-2 are measured.

## Out of scope

Approximate skin (diffusion profiles), anything that changes the picture, the wavefront/walk-split designs already
measured (film-v2.md), SER/TraceRay variants (film-v3.md).

## Acceptance

- The fair gate on the 4090 reports both renderers' rates the same way (done: run 50777622887 head 1.08x,
  hand 1.22x, body 0.82x Cycles at equal error; the old gate read 0.78 / 0.70 / 0.59).
- image() bit-identical to before (lavapipe check). Its read-back time is slangpy's, out of reach here (see above).
- Film tests on lavapipe pass.

## Results

- 2026-12-21 run 50778657340 (film_v4_fixed.py): render(64) after reset() 99 ms head / 67 ms body, all four
  dispatches whole frames of 16 spp (no ramp); image() 31-43 ms. slice_fast (faster slice ramp) no change: removed.
- Run 50777622887 (fair gate): head 1.08x, hand 1.22x, body 0.82x Cycles at equal error; film's fixed cost 29-31 ms
  a render() call. Gate since: Cycles' rate from fresh pairs only (its first reference runs cold; verify finding).
