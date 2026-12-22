---
name: cloth-nedo-vs-vbd
description: NeDO learned cloth as preview backend over VBD: results and rules
---
Status: merged (PRs 457, 458, 2026-12-15); lineup later reshaped, see cloth-lineup
- Test (owner 2026-12-15): NeDO vs VBD as fast preview tier, ZOZO stays hero. Pod run: NeDO 8-15x faster per frame (tunic 55 vs 848 ms), 0 layer/self intersections, hood passes 1-way and 2-way; not deterministic; elastica (stiff bending) fails for both.
- Built: `solvers/cloth_nedo.py` + `nedo_worker.py` (subprocess in the `nedo` python-tool component, so the app has no torch). "auto" picks NeDO only when `Engine.preview`, fast, CUDA, installed and scene not refused (soft limits: stretch <=3e4, bend <=1e-4, mix <=10x). VBD fallback. 12 GPU gates `-m nedo` on PRs labelled gpu+nedo.
- Mapping facts: NeDO bending matches Newton VBD per hinge; ONE material per model; trained at mu ~10-20 N/m (our cotton ~1900, leather far higher). Refused: rigid hardware, drags/timed pins, springy attachments, laced seams, snaps. Sewing stays on VBD.
- Open: triton-windows on the Windows 4090 runner untested; if the first gpu-tests run fails, set component to `platforms = ["linux"]`.
- Status of lineup (2026-12-21): NeDO frozen as preview, retire if <~4x after the Slang port; replaced long-term by an own warm-start net (see unified-solid-solver).
