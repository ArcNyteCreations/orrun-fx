# Plan: Film renderer v2 (2026-12-20)

**Why.** Owner (2026-12-20 05:01 UTC): "super fast and super amazing quality, like 3x what cycles gets", all of it
in one phase. Film mode today is one GPU thread per pixel sample running the whole path (a state machine around one
`scene_query` call site). On the grown body a few pixels' subsurface walks run 256-293 steps (p99.9 114, mean 0.9;
run 50573777962), so one pixel's path takes ~1.7 s on the 4090: its warp idles 31 lanes meanwhile, and a dispatch
that holds such a path trips the Windows GPU timeout (TDR). PR 570 caps the walk as a stopgap; v2 replaces the cap.

**Research picks** (published, newest first; owner briefed in the renderer thread 2026-12-20 05:04 UTC):
- ReSTIR PT Enhanced (Lin et al., I3D 2026, best paper): reciprocal neighbour selection, footprint-based
  reconnection, duplication maps, direct + global light in one reservoir; 2-3x over ReSTIR PT (Lin et al. 2022).
- ReSTIR PG (Zeng et al., SIGGRAPH Asia 2025): guiding distributions fitted to the paths ReSTIR accepts.
- A Data-Driven Approach to Dwivedi Guiding (EGSR 2025, CGF 10.1111/cgf.70164): Dwivedi slab normal taken from the
  light arriving at the medium's boundary instead of the entry normal; matches volume path guiding on skin-like media.
- GPU path guiding: online vMF mixtures in a spatial hash grid (Markov-chain mixture updates, Dittebrandt et al.;
  wavefront SVO guiding, 2405.06997), one-sample MIS with the BSDF so finals stay unbiased.
- Reordering: `VK_NV/EXT_ray_tracing_invocation_reorder` works only in ray-tracing pipelines (raygen); film traces
  with inline ray queries in compute, so v2 reorders in software (sort paths by state and material between wavefront
  steps), which is what SER does in hardware. An RT-pipeline port is out of scope.

**Findings so far (2026-12-20 05:30-09:20 UTC, 4090 + 4080 profiles, `tools/slang/film_v2_profile.py`).** Per-kernel
GPU timestamps show every ray (walk steps 1.1 G/s, shadow rays, bounces) is 5-10% of film time; the shading code is
90-95%. Principled skin shades 2.4x slower than Lambert skin. A compute wavefront (M1a-e: persistent slots, separate
walk/shadow/trace kernels, column-wise state) is bit-identical but at best matches the v1 megakernel: moving the
~1.7 KB path state or the loop structure was not the bottleneck; the giant shading kernel is. De-duplicating the
Principled code (one GGX lobe copy) gave 9%.

**Owner decision (2026-12-20 09:32 UTC).** Rebuild the renderer first, before other work ("render tests are what
tanked our development speed"), on the points from the engine comparison: the GPU ray-tracing pipeline with small
per-material hit shaders and Shader Execution Reordering (Karma XPU / Omniverse RTX style), per-material precompute,
GPU path guiding (Cycles guides on the CPU only), guided skin walks, ReSTIR for the moving view; and users adjust the
render settings in the app like any other renderer.

## Goal

Film finals reach equal error ~3x faster than Cycles (4090, OptiX) on skin scenes, with no dispatch able to run past
the Windows GPU timeout, and the moving Rendered view gets ReSTIR PT quality.

## Scope (milestones, each with a measured check)

- **R0 RT-pipeline test.** The v1 film kernel as a ray-generation shader (`ORRUNRENDER_FILM_RT=1`) and with SER by
  path state (`=2`), timed against v1 compute: does the GPU's own scheduling fix the shading cost?
- **R1 RT-pipeline film.** Raygen loop traces with `HitObject` (SER: reorder by material and path state), shading
  split into per-material closest-hit / callable shaders (skin, Principled, Lambert, hair, glass, emitters), walk
  steps and shadow rays as their own short trace calls; procedural bricks keep their intersection shader. Check:
  bit-close to v1 on lavapipe (same seeds), spp/s vs v1 and Cycles on 4090/4080.
- **R2 per-material precompute.** Material constants (closure weights, skin coefficients, van de Hulst albedo,
  epidermis slab) computed once per material (or per texel) into a buffer, not per hit. Check: same picture, spp/s.
- **R3 render settings in the app.** Render Settings dialog grows to what Cycles/Arnold users expect: max samples +
  noise threshold (adaptive) + time limit, viewport samples, light paths per type (diffuse, glossy, transmission,
  volume, transparent, subsurface walk), clamping (direct / indirect), path guiding on/off, denoise + preview denoise,
  seed, film exposure. Scene format migration + an old file in tests/data/scenes; agent commands; UI monkey entries.

- **M0 gate first.** `tools/slang/film_v2_gate.py` (slang-render `cmd`, target=obelisk gpu=4090): head (Lee
  Perry-Smith scan, field import, scan skin = albedo tiles + random-walk SSS; Cycles renders the same glTF with
  Principled random-walk SSS, same radii), hand and body (grown stores; Cycles renders their mesh export with the same
  uniform skin Principled). Per renderer: a converged reference (its own, high spp), then relMSE vs time; the gate
  number is time-to-equal-error (Cycles' time to reach relMSE E / ours, E = Cycles at 64 spp) plus agreement
  (FLIP of the two converged references, so "equal quality" means the same picture). Baseline on main first.
- **M1 wavefront film.** Path state in a GPU buffer; each dispatch runs every live path a bounded number of state
  steps, then compacts, regenerates finished paths with the next (sample, pixel) work item (persistent paths: no
  idle lanes behind one long walk) and sorts live paths by (state, material) key (software reorder). Every dispatch
  has a fixed work bound, so the time slicer and the cost map go; the walk cap from PR 570 goes too (walks run to
  their natural end across dispatches). Results deposit with float atomics. Same estimator, same seeds per
  (pixel, sample): frozen Warp goldens and film tests keep passing.
- **M2 guided skin walks.** Data-driven Dwivedi: slab normal from the boundary's incident light (the M3 guiding
  cache's direction lobe at the entry point, falling back to the entry normal), MIS against the classic sampler, plus
  unbiased Russian roulette on walk throughput. Check: walk step histogram (p99.9, max) and walk-only relMSE at equal
  time vs v1 on the hand and body.
- **M3 GPU path guiding for finals.** Hash grid (position + normal octant) of small vMF mixtures, trained online
  from finished path vertices in the wavefront's spare step, sampled with one-sample MIS against the BSDF
  (unbiased). Check: indirect-only relMSE at equal time vs off, furnace and Cycles agreement tests unchanged.
- **M4 ReSTIR PT for the moving Rendered view** (pt.slang, replaces its ReSTIR DI): hybrid shift (reconnection with
  the I3D 2026 footprint criterion, random replay otherwise), temporal + reciprocal spatial reuse, duplication map,
  direct + indirect in one reservoir. Still views still go to unbiased film. Check: relMSE vs converged at equal
  frame time vs ReSTIR DI + PT on the gate scenes (lavapipe for correctness, 4090 for time).
- **M5 gate on 4090** (+ MoonHome 4080 for the timeout check), fresh-subagent verify against this plan, one PR.

## Out of scope

Neural guiding (NPM), denoiser changes (OIDN stays), spectral-only paths beyond keeping
them working, bidirectional methods, hair/volume guiding (they keep their samplers).

## Acceptance

1. Gate: time-to-equal-error vs Cycles >= 3x on head, hand and body (4090), with agreement FLIP within the existing
   Cycles agreement threshold. If a scene falls short, the PR reports the measured ratio and what bounds it (the
   phase ships working over polish; owner rule 2026-12-19).
2. No film dispatch > 0.5 s GPU time on the grown body at 1024 px on the 4090 and 4080 (timestamp queries), and the
   two-view body render that lost the device in run 50573777962 completes.
3. Existing film / Slang / AOV / Warp-golden tests pass on lavapipe; furnace tests pass with guiding on.
4. ReSTIR PT view: lower relMSE than the current moving view at equal frame time on all three scenes.

## Results (2026-12-20, 4090 on Obelisk, 512 px, time-to-equal-error vs Cycles; runs vary about 5%)

| step | head | hand | body |
|---|---|---|---|
| main (film v1, compute): Cycles 8-40x faster | 0.03-0.12 (range over the three scenes) | | |
| R0: film kernel as a ray-generation shader (run 50611786343) | 0.17 | 0.34 | 0.18 |
| walk loop, mesh-only programs (no brick-field code), unused Principled lobes compiled out, PR 570 walk guard off (50620177435) | 0.64 | 0.54 | 0.50 |
| two light samples at diffuse vertices and walk exits, MIS by count (50622025458) | 0.68 | 0.63 | 0.54 |
| throughput roulette in skin walks from step 24 (50628761296) | 0.76 | 0.68 | 0.60 |
| latest (50632691566) | 0.73 | 0.69 | 0.56 |

Samples per second, ours vs Cycles: head 413 vs 530, hand 648 vs 796, body 547 vs 868. Error a sample (relMSE x spp vs
each renderer's own converged picture): head 0.66 vs 0.62, hand 0.41 vs 0.35, body 0.33 vs 0.29. Pictures agree with
the earlier film (brightness ratio 1.000 on every variant row).

What bounds it: film now traces about as many rays a sample as Cycles and its noise a sample is within 6-17% of
Cycles'; Cycles' GPU kernels run 1.3-1.6x more samples a second. Clock profiles (FILM_STATS 2/3) put head time at
path hits 24%, shadow rays 18%, skin walks 42%, entry/diffuse 16%; the bare ray rate is 5-10% of GPU time.

Tried and backed out (4090 gate each): wavefront compute kernels with state in buffers (slower than one raygen
kernel), SER by path state every step (-65%) or at walk start / bounce rays, no-ray states falling through in the
same iteration (-30%), path regeneration (-40%), 8x4 pixel blocks (0%), three light samples (no better than two),
Dwivedi-guided share 0.3 / 0.75 (no better than 0.5), walk roulette from step 8 / 16 / 40 / 64 (24 best), lamp
triangles sampled by solid angle (Arvo; -6 to -16%: 1-2% less noise for much more math; kept as an option,
ORRUNRENDER_LIGHT_SPHERICAL=1), pipeline recursion 0 (noise).

Acceptance 2 (4090 run 50633295748, 4080 run 50633767905): grown body at 1024 px, two views in one process, longest
submission 0.089 s (4090) and 0.075 s (4080)
(limit 0.5 s), both finite.

Acceptance 1 is not met: 3x Cycles would need about 4-5x more, and the published methods left in scope (guided skin
walks, GPU path guiding) cut noise in indirect light, which is a small share on these studio-lit skin scenes.

### Cycles source comparison (2026-12-20, blender/cycles 7c48cb7, src/kernel/integrator)

Read against film.slang / sss.slang: the random walk (`subsurface_random_walk.h`: channel pick by throughput x
albedo, Dwivedi guided share 0.5, backward guiding from the opposite interface, 256 steps), the entry and exit
(`subsurface.h`: a diffuse vertex at the exit, one light sample, then the path goes on) and the walk's trace (OptiX:
the whole BVH with an any-hit filter on the object, no cheaper local structure) are the same method as film's. One
difference: Cycles' path Russian roulette (`path_state_continuation_probability`) starts one to two bounces earlier
with chance sqrt(throughput). Added as knobs (`rr_start`, `rr_sqrt`), unbiased; on the 4090 (run 50664356599) and
4080 (50663545659) no variant beat the default beyond the runs' own +-10% timing noise, so the default stays. The
remaining gap is therefore not a different algorithm but how the same work runs on the GPU (Cycles: wavefront CUDA /
OptiX kernels with sorted path states; film: one Vulkan ray-generation shader).
