---
name: terrain-build
description: Read before extending the terrain generator (T0-T3b shipped)
---
Status: merged (PR 590, 2026-12-21)
- Built T0-T3b as ONE PR. Plan docs/plans/terrain.md (As built lists deviations), user doc docs/TERRAIN.md.
- Known gaps: viewport/renderer do not read the splat channel (tile shows clay); world paging; T4 meanders/coasts, T5 sim hero zones, T6 learned prior; canyon/mesas/island presets are look-only (not DEM-matched).
- Issue 591 (ci-broken): node-editor-scale 50k open ~5.5 s vs 5 s bar, not terrain's cause.
- Gotcha: Field EXTERNALS is a WeakValueDictionary (FieldModels hold shapes alive).
- Local shots: apt mesa-vulkan-drivers libvulkan1 libegl1, PYTHONPATH=src:experimental/orrun-render/src gives VulkanViewport on lavapipe.
- Owner reviews shots before merge.
