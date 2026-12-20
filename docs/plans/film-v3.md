# Film v3: hit-based reordering

Goal: film mode faster than Cycles at equal error on the gate's skin scenes (head, hand, body; 4090), building on
film v2 (PR 576, 0.56-0.73x Cycles). Lead: NVIDIA vk_gltf_renderer (docs/benchmarking.md) measured the RT
pipeline's TraceRay ~2x over ray query on divergent "scatter" scenes and Shader Execution Reordering 2.3-2.8x more,
reordering on the hit object (HitObject::TraceRay + ReorderThread); dxvk-remix shades materials in per-material
closest-hit shaders.

Scope: (1) scene_query traces triangle-only scenes through TraceRay / HitObject + ReorderThread (FILM_TRACE knob);
(2) skin / Principled shading in per-material hit shaders. Out of scope: fields, hair, shells (keep ray query).

Acceptance: equal-error >= 1.0x Cycles on all three scenes, same picture (brightness ratio 1.000), lavapipe tests.

## Results

Step 1 (run 50667017179, 4090): TraceRay is 5x SLOWER than the inline ray query in film's kernel, with or without
reordering (spp/s head 411 -> 71-77, hand 758 -> 115-133, body 650 -> 116-123; pictures identical). Likely cause:
every TraceRay is a call the driver resumes from, so all state live at the trace (film's whole path + walk state
machine, at its one trace site) is saved and restored around each of ~10 rays a sample, while a ray query keeps it
in registers. NVIDIA's renderer carries little state across a trace. SER cannot pay that back here.

Step 2, registers (tools/slang/film_v3_regs.py: the driver's own statistics through
VK_KHR_pipeline_executable_properties, on the 4090; SPIR-V dumped from lavapipe with MESA_SPIRV_DUMP_PATH):

| film shader variant | registers | local memory |
|---|---|---|
| film v2 (as shipped) | 255 (the maximum) | 112 B |
| no subsurface at all | 128 | 48 B |
| walk state slimmed (WalkState fields recomputed) | 252 | 112 B |
| skin as the path's last bounce | 252 | 112 B |
| layered epidermis code removed | 168 | 16 B |
| epidermis entry (slab) removed / exit removed | 168 / 168 | 16 / 128 B |
| skin coefficients removed / slab loop not unrolled | 255 / 252 | |
| back-walk reads sigma_t from the walk (no own copy) | 168 | 256 B |

Kept: (a) FEAT_SKIN: the layered-skin code is compiled only when a material uses biophysical skin (gate 50671559734:
hand +18%, body +28%, head within noise; 0.72 / 0.80 / 0.62x Cycles); (b) the back-walk's sigma_t from the walk
(exact; gate 50675039442 on head_bio / body_bio: +-5%, noise: the driver spills to local memory instead). Lesson: the
register count alone does not predict speed; removing work held across the walk does. Gate scenes "<scene>_bio"
(fair preset, ours only) time biophysical skin; the gate logs nvidia-smi load (GPULOAD) since another process
(an LLM) shared the 4090 during some earlier runs.

Step 3, skin methods (owner 2026-12-20 20:40 UTC: "I don't want to sacrifice quality"): Christensen-Burley disk
sampling was tried as a switchable mode (commit fb6f04a, reverted). 4090 gate 50676260818: Cycles' own Burley was
2.2-3.0x faster than Cycles' random walk at equal error on head/hand/body (brightness within 1-2%); ours was 1.3-1.5x
more samples per second but noisier. Rejected: diffusion profiles are exact only for thick flat slabs (ears, nostrils,
backlit fingers). Only unbiased, same-image methods from here: a separate walk pass, ReSTIR-style reuse of whole skin
paths, path guiding.

Step 4 (gate 50677479583): the path's state parked in memory during the walk (walk_spill): head -2%, hand 0%,
head_bio -5%, body +33% (the body's no-spill row read 404 spp/s against 536-580 in other runs: timing noise).
No real change: reverted. Timing noise between and within runs is about +-15% on the body.

Step 5, data-driven Dwivedi guiding (Gouder, Vorba, Droske, Wilkie, EGSR 2025; read, not built): the walk's guiding
"slab normal" comes from cached incident light at the boundary (BONO: an illuminated region's mean normal; BILL: a
vMF sample of its incident light). Their Fig. 7: with uniform light on a dense medium the classic point-of-entry
normal (what film does now) is best (relMSE 0.0141 vs BONO 0.0158 / BILL 0.0193); gains come with backlight and
thin translucent parts (backlit relMSE 0.035 PoE vs 0.031-0.035). Studio-lit skin is the PoE case: no gate gain
expected, so not built in this phase. Worth it later for backlit ears and fingers.

## Verify (fresh subagent, 2026-12-20 ~22:10 UTC)

Read-only review of the diff against main and this plan: the slimmed WalkState computes the same numbers with the
same random stream (draw order and count unchanged; the channel pdf sss_advance rebuilds equals the one sss_prepare
sampled, since thr and alpha do not change between them); FEAT_SKIN cannot be 0 while a material has biophysical
skin (field skin tiles only refine materials that have it; renderers without FEAT defines fall back to 1); the
back-walk's wk.sigma_t equals the old copy. No bugs, no rule issues; nits fixed or noted (a stray blank line; the
probe tool does nothing without probe files). Picture check: the final gate (50680401215) reproduces film v2's
noise constants exactly (0.65975 / 0.4145 / 0.33218) and its brightness vs Cycles (0.0019 / 0.0018 / 0.0016), and
lavapipe max diff was 0 for each kept change. Acceptance (>= 1.0x Cycles) is NOT met: 0.78 / 0.70 / 0.59x.
