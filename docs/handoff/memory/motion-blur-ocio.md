---
name: motion-blur-ocio
description: Read for motion blur and OCIO colour design and gotchas
---
Status: merged (PR 526, 2026-12-19)
- Per-sample shutter time (pbrt-v4/Cycles style) with 3 keys (prev/frame/next) from neighbour frames; moving things in swept-box BLAS hit at tau (res.slang inst_at/inst_ray, motion.py). NV motion extension and time-sliced TLAS rejected.
- OCIO 2.6 (opencolorio==2.6.0, BSD-3 licence override), built-in ACES 2.1 + our AgX as OCIO transform (matches display.py <0.004/255). GPU = OCIO's own HLSL compiled by Slang. Studio config only via $ORRUNFX_OCIO.
- Scene FORMAT 14. Plan: docs/plans/motion-blur-ocio.md. Real blur proof = motion_shots.py (fast crate fall + pan).
- Gotchas: Scene.with_lamp_geometry must pass shutter; camera basis (right, up, -fwd); AOV passes use g_time 0.5; render_final keeps neighbour snaps per sim.
- BUG to carry: tests/test_motion_blur.py segfaults on CI lavapipe (Mesa 26.2.4), see film-tdr. Fix idea: share one device (slang.renderer make_device, not bare spy.Device) across its renders; fix commit 62ec128 was never pushed.
- Merge-queue rule: a queued branch cannot be pushed; put fixes in their own PR.
