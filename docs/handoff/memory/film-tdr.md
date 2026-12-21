---
name: film-tdr
description: Read for Windows GPU-loss on second film render and lavapipe crash lead
---
Status: merged (PR 570, 2026-12-20); superseded in design by film v2
- Cause was Windows TDR, not a second renderer: unsliced denoise guide pass (now sliced), rare SSS walks up to 293 steps (Windows-only guard: roulette from 32 keep 0.9, cap 96; Linux keeps 256 for the Warp skin golden), body slices 2.6-3 s (floor only within budget + row interleave).
- Plan: docs/plans/film-second-render-tdr.md. Row interleave was not GPU-checked (owner then banned GPU film renders until v2).
- OPEN BUG to carry: test_motion_blur.py segfaults on CI lavapipe Mesa 26.2.4 (issue 527). Owner 2026-12-20: "drop it entirely" until film v2; job stays red but optional. Findings: crash only in whole-file runs at lavapipe's default 4 threads (0/5 with LP_NUM_THREADS=2); in JIT shader code or TLAS bind (heap corruption); not device churn alone.
- Gotcha: check "HEAD is now at" in dispatched run logs.
