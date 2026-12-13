# Orrun Render: handoff after N7 (cache accuracy), 2026-12-13

PR 268 merged (squash). Memory: `renderer-n7-cache.md`. Bench run 49114913260 (owner PC runner; this run was ~1.65x slower
than the N6 pod: plain skin 103 ms vs 62, so compare frame times relative to plain).

## What changed
- Skin cache entries walk in from the camera's direction (was head-on): fixes view-dependent SSS light (ear rims,
  terminator). `cache.l` read at camera hits only.
- Smooth camera-hit read of triangle caches through lattice nodes shared at vertices/edges within 37 deg
  (`cache.node_weights`, `cache_nodes_kernel`, `GluedCache._edge_mates`).
- Bench: denoised sweep = rays 2 / rays 4 (+ their cache floors) and p5; N6 passes/hot/feedback rows dropped.

## 4090, 1080p, 1 spp, worst of frames 0/30/59 (per frame in brackets)
| Scene | Cache floor N6 -> N7 (rays 4) | Raw cached N6 -> N7 | Denoised N7 (rays 1) | Denoised rays 4 |
| --- | --- | --- | --- | --- |
| skin | 0.107 -> 0.062 (0.052) | 0.157 -> 0.096 (.096/.076/.077) PASS | 0.132 (.132/.079/.083) | 0.130 |
| hybrid | 0.105 -> 0.088 (0.080) | 0.139 -> 0.115 | 0.121 (.121/.108/.107) | 0.122 |
| cornell | 0.134 -> 0.113 (0.088) | 0.200 -> 0.169 | 0.125 (.125/.113/.095) | 0.117 (.117/.101/.082) |
| lamps | 0.078 -> 0.067 (0.065) | 0.230 -> 0.225 | 0.154 (.150/.074/.154) | 0.153 |
Ref noise: skin .022, hybrid .023, cornell .075, lamps .029. Denoised frame ms (slow pod): skin 29.5, hybrid 36.5,
cornell 28.4, lamps 33.5; rays 4 adds +4.4 ms skin, +1.7 hybrid, ~0 cornell/lamps.

## Reading
- Cache floor is now under 0.10 everywhere (cornell needs 4 rays). The gate's remaining blockers are NOT the floor:
  1. Frame 0 (after 32 warm-up updates + 8 lead-in): denoiser history mixes young-cache frames. Skin raw frame 0
     is 0.096 but denoised 0.132: the denoiser makes it worse. Lever: cache-age-aware history (weight history
     down while entries are young / changing fast), or blend raw vs denoised by history confidence.
     (Longer warm-up = changes the gate measure: Tora's call, still pending.)
  2. Hybrid ~0.108-0.12 everywhere: Gaussian entries get no smooth read or neighbour filtering (floor .088,
     raw .115). Lever: KNN-smoothed splat entries (normal-aware), as triangles now have.
  3. Lamps frames 0 and 59 at 0.15 (frame 30: 0.074): still not investigated (edges / glossy sphere?).
  4. Default update rays: 4 helps cornell (frame 59 0.082) for little cost; not switched yet (renderer default 1).
- Raw cached frames read back to host every frame in the harness, so raw "+cache" frame times are not real
  viewport costs.
