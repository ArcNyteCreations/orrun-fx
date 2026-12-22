---
name: slang-hair-bodies
description: Read for the Slang port of strands (FR8) and shell-posed bodies (FR9)
---
Status: merged (PR 454, 2026-12-15)
- strands.slang: round-cone pieces as procedural AABBs in own TLAS (g_hair_tlas); hair.slang is line-for-line port of hair.py (same PCG streams). Shell-carried instances under MASK_SHELL (plain 0x01); posed tets one BLAS per shell with nested ray query; SlangRenderer.pose_shell rebuilds maps.
- Field instance id = CandidateInstanceID() & 0xFFFFF (viewport LOD encoding).
- Verified vs Warp CPU same seed: <1% px differ, posed finger max 3e-7; 4090: groom 20k strands 28 ms/spp 1080p, posed finger 5.7 ms/spp.
- Gates in tools/slang/bench.py + gate.py (groom >= 5x, posed >= 2x Warp).
- CI: renderer-tests split into 2 matrix parts (core | light caches + Slang), 30 min each.
- Pod check script tools/slang/pod_fr8_fr9.py; pods lacked NVIDIA Vulkan libs on the old image; Warp reference compile cannot run on cold pods.
- Film-mode port of hair/shells came later (film-hair-shells).
