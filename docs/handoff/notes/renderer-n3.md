# Orrun Render: handoff after N3 (real-time viewport), 2026-12-13

Package: `experimental/orrun-render` (Python package `orrunrender`). It stays SEPARATE: nothing imports it.
Branch `claude/project-thread-v1qgbf`. PRs open ready with auto-merge (squash) and the `renderer-bench` label.
The 4090 bench runs on RunPod (`renderer-bench.yml`; pod lifetime 100 min; logs: `actions/jobs/<id>/logs`).
Memory: `renderer.md`, `renderer-n2-hair.md`, `renderer-roadmap.md` (latest numbers and lessons).

## Where N3 stands (PRs 211, 215, 218, 220, 224, 228, 232, 233, 242, 243, 254)
- **Glued cache** (`cache.py`): cells per triangle plus one entry per Gaussian. The camera reads it:
  - N3a: bounce >= 1;
  - N3b: skin exit light;
  - N3c: ratio estimator at the camera hit;
  - N3d: splat peeling, one BVH pass for the 8 nearest splats.
- **Still camera:** 2 cached frames, then full paths (`render_unbiased`), blended on the GPU (`STILL_CACHE_WEIGHT` = 2).
- **4090, 1080p, 1 spp** (N3c run 49069867748, normal pod), plain / with cache:

  | Scene | Plain | With cache |
  | --- | --- | --- |
  | skin | 63 ms | 28 ms |
  | hybrid | 64 ms | 24 ms |
  | cornell | 32 ms | 19 ms |
  | lamps | 31 ms | 30 ms |

  Every cached scene was above 30 fps. Peeling (after that run) made hybrid cost more; PR 242 cut it again (CPU 123 -> 79 ms).
- **Moving-frame FLIP with cache** (gate 0.10): skin 0.157, hybrid 0.139, cornell 0.200, lamps 0.230.
- **Community 4090 pods vary up to ~70% in speed:** compare only within one run.

## Measured dead ends (don't retry)
- The cache as a control variate.
- Image-estimated blend weights.
- Clamping cache updates (cornell gap light is real: -4 to -6%).
- Analytic (Lambert polygon) unshadowed light.
- Jittered cache lookup.
- 8 update rays.

The converged cached image is limited by the cache's cell structure, not by noise.

## Next lever for FLIP 0.10
A denoiser on the 1-spp cached frame. Guide it with albedo, normal, depth and cache-cell id (we already write these as AOVs).
- **Option 1:** OIDN (Apache-2.0, R5 in the design doc).
- **Option 2:** our own small temporal filter: reproject with the Vector pass, and use the cache's smoothness as a guide.

Gate it on the bench: moving FLIP <= 0.10 at 30 fps.

## Also queued
- **After Thursday's usage reset:** the Open4DGS importer and motion-format study (`renderer-roadmap.md`).
- **Later:** solid-angle sampling for sphere lamps; groom FLIP 0.07; the skin noise ratio; HDRI worlds; N4 inverse skin; N5 neural control variate.
- Any renderer UI goes in Stage only.
