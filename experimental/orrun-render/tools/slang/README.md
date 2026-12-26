# Slang FR1 port (experimental)

Orrastra Render's FR1 path tracer core in Slang, beside the Warp renderer (which is unchanged): field walk over the
shared brick page table (docs/BRICK_LAYOUT.md), FR3 sharp-edge records and smooth normals, FR2 tiles (all four
filters), padded Owen-Sobol + PCG sampler, sun + sky with MIS, Principled BSDF v2, 3 bounces + RR, accumulation.
One source compiles for Vulkan (SPIR-V, inline ray query) and D3D12 (DXIL); Metal is the same source later.

- `field.slang`, `principled.slang`, `pt.slang`: the shaders. `layout_check.slang`: GPU page-table/tile probes.
- `slang_render.py`: `SlangRenderer(scene, api)` and `render_picture(scene, spp)`, the one off-screen call for
  thumbnails, playblast, glass stage and agent screenshots (shared device per API, rebuilt after device loss
  from the scene's CPU-side brick data).
- `bench.py`: the 4090 measurement (workflow `slang-render.yml`). Its compile section times Slang only; set
  `SLANG_BENCH_WARP_COMPILE=1` to also time Warp's cold compile (slow since FR6/FR9, so off in CI).
  `SLANG_BENCH_REF_CACHE=<dir>` keeps Warp's reference pictures between runs, keyed by the Warp sources and the scene
  (CI uses the runner's tool cache, so Obelisk renders them once per Warp change). `freeze_entry.py` + `freeze_check.spec`:
  the PyInstaller frozen-app check.

Gotcha: Slang's optimiser miscompiled `ix_find` with early returns inside its loop once inlined into the tile
filters (out-of-range rows, GPU crash on lavapipe). The loop now runs to the end and returns once.
