# Orrun Render: handoff after N8 (moving-camera fixes), 2026-12-13

PR 276 (ready, auto-merge squash, label renderer-bench). Branch claude/project-thread-6iwweq. Gate measure unchanged.

## Found and fixed
- Lamps scene never moved the camera in the harness: Renderer uploads a copy of a scene with lamps and kept
  its first camera; the orbit rebinds scene.camera on the caller's scene. Frames 0/59 were scored against
  other views (the old "lamps edge frames": frame 30 = start view). Renderer.scene now follows the caller's cameras.
- Denoiser: sky and lamp pixels (both normal 0) took each other's history; a lamp leaving the view smeared
  its light on the sky (skin frame 0 denoised 1.7x too bright). Now positions must agree (UNLIT_TOL 5%).
- Defaults: Denoiser max_history 8 + feedback off (were 32/on); CACHE_RAYS = 4 (update_cache and measure).
- Splat smooth read (cache.splat_smooth_e): surfel cache read through 8 nearest surfels (Shepard, width =
  own scale), neighbours built once by Warp hash grid (GluedCache.set_splats). Renderer(splat_smooth=False) = off.

## CPU 240x135, 256-spp refs, worst denoised moving FLIP (N7 code -> N8)
skin .152 -> .077, lamps .166 -> .076, cornell .152 -> .135 (.135/.117/.102), hybrid .140 -> .128 (.128/.107/.101).
Splat smooth read alone: hybrid floor .092 -> .091, raw .119 -> .116 (small at CPU size; bench row decides).

## Failed (measured, don't retry)
- Cache weight k/(n+k-1) to forget young updates (k 2, 4): cornell worse at every frame (noise).
- Longer history (16/32) and feedback on: worse on all 4 scenes at CPU size.

## Open
1. Cornell/hybrid frame 0: raw frame 0 is worse too (young cache). 64 warm-up instead of 32: cornell raw
   .174 -> .154 only. Longer warm-up is Tora's call (pending).
2. Hybrid splat sphere reads ~+4/+15/+15% (R/G/B) against the plain reference, uniform over the sphere,
   in the cache floor too (not the denoiser, not the smooth read). Unexplained; next lead: compare peeled
   compositing against the stochastic-opacity reference on the splat sphere alone.
3. 4090 numbers: see PR 276's bench run (rows: default, rays 1, N7 history, no splat smooth). Rays 4 cost
   +4.4 ms on skin on the slow pod: check fps stays >= 30.

## 4090 bench, run 49124483874 (slow pod again: plain skin 103 ms, same as N7's run), 1080p, worst of frames 0/30/59
| Scene | Denoised N7 -> N8 default (rays 4) | fps N8 | rays 1 (fps) | N7 history | Cache floor |
| --- | --- | --- | --- | --- | --- |
| skin | 0.132 -> 0.071 | 29.4 | 0.072 (33.2, PASSES gate) | 0.072 | 0.052 |
| hybrid | 0.121 -> 0.119 | 25.8 | 0.119 (27.1) | 0.119 | 0.080 (no splat smooth: 0.122) |
| cornell | 0.125 -> 0.117 | 35.2 | 0.123 (33.5) | 0.117 | 0.088 |
| lamps | 0.154 -> 0.073 | 29.1 | 0.074 (29.5) | 0.079 | 0.065 |
Reading: skin + lamps meet FLIP 0.10 (the two bug fixes did it); on this slow pod fps sits at 29-33, a normal
pod (N6: plain skin 62 ms) would be ~1.6x faster. Rays 4 only helps cornell (.123 -> .117); skin/lamps could
stay at rays 1. History 8 vs 32 is a wash at 1080p. Splat smooth read: small (.122 -> .119).
Left for the gate: cornell .117 and hybrid .119 (frame 0 / young cache; hybrid sphere colour bias).
