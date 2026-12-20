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
