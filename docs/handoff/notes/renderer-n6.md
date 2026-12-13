# Orrun Render: handoff after N6 (viewport denoiser), 2026-12-13

PR 258 merged (squash). Package `experimental/orrun-render`, module `orrunrender.denoise`; the cached render kernel
writes a G-buffer (`Renderer.gbuf`). Memory: `renderer-n6-denoise.md`.

## 4090 bench, 1080p, 1 spp (run 49100616493, normal pod), worst of 3 moving frames (frames 0 / 30 / 59)

| Scene | Raw cached | Denoised | Denoised frame ms | Cache floor | Reference noise |
| --- | --- | --- | --- | --- | --- |
| skin | 0.157 (.157/.124/.122) | 0.159 (.159/.100/.100) | 16.8 | 0.107 | 0.022 |
| hybrid | 0.139 | 0.119 (.119/.108/.106) | 22.0 | 0.105 | 0.023 |
| cornell | 0.200 | 0.119 (.119/.108/.089) | 16.9 | 0.134 | 0.075 |
| lamps | 0.230 | 0.155 (.150/.074/.155) | 23.1 | 0.078 | 0.029 |

- Speed passes everywhere (43-60 fps incl. denoise and read back). FLIP gate 0.10: not yet.
- Cache floor = 64 cached frames of a still view, cache updating, vs reference: the cache's own bias. Skin and hybrid
  sit at ~0.105 floor: no screen filter gets them under 0.10. Cornell's denoised frames (0.089-0.108) beat its floor
  (hot gap cells cut). Cornell's 1024-spp reference itself is noisy (0.075 between halves).
- Frame 0 is worst in raw AND denoised: it comes right after only 32 cache warm-up updates (young cache moving fast;
  history mixes stale cache states). Cut-frame (no history) at the same view: skin 0.102, hybrid 0.108.
- Lamps frames 0 and 59 stay ~0.15 (raw 0.23); frame 30 0.074. Not investigated (glossy metal sphere / lamp edges?).
- Sweep: 6 passes best at 1080p (auto picks 6). Hot cut and history feedback change little at 1080p.

## Next levers (in order)
1. Cache bias floor (skin/hybrid 0.105, cornell 0.134): cache-space filtering of update samples across neighbouring
   cells, or treat the cornell lamp gap as a virtual light. Gate can't pass while floor > 0.10.
2. Warm-up: faster cache convergence (or longer load-time warm-up; that changes the gate's measure: ask Tora).
3. Lamps edge frames.
4. Motion vectors for moving objects (denoiser resets history today).
