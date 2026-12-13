# Anatomical rig: handoff after A8 part 1 (Dec 13, 2026)

Thread "Rig: Continue the anatomical rig roadmap". Branch claude/project-thread-cbhwfe.

## Merged / open
- PR 280 MERGED: drag gate end to end. orrunfx.app.drag_bench (IK + reach + live flesh process round trip + body
  draw via headless NVIDIA EGL, 1080p MSAA4), notices on the char-gpu-tests run page. app/gl_body.py BodyBuffers:
  each body keeps its own GPU buffers, uploads only a new pose.
  **4090: 8.71 ms per mouse move, PASSED (gate 16)**: IK 1.72, reach 0.26, flesh 6.05 (pipe included), draw 0.68,
  redraw 0.05; UI thread 2.66 ms. Skin 2,461 points / 4,918 triangles (crowd tier).
- PR 282 (auto-merge): A8 part 1, engine only. rig/bvh.py, rig/walk.py, rig/retarget.py, control.solve_frames,
  tests/test_rig_retarget.py.

## A8 numbers (CPU)
- Slide: biped->biped 0.17 mm (gate 5), ->quadruped 1.1 mm (gate 8, planted 63-71 %), ->hexapod 8 mm,
  ->MHR human 0.8 mm. 0 limit violations. Root path exact.
- Speed gate MISSED: 1,000 frames quadruped 5.6 s, human ~80 ms/frame (gate 1 s for 150 joints).
  2/3 = limit checks (Warp CPU kernels, one core) + projection slides at limits.

## Lessons
- Batch IK from rest needs the projection slide too (else quadruped stalls 12-50 mm short).
- Arms pinned on limits blocked the legs' whole-frame step: solve legs and arms separately.
- Foot heights from the ground (not the pelvis) + lowering the body where a leg can't reach fixed 30-125 mm misses.
- Tip target = the target's own rest foot vector turned like the source foot (copying the source offset fought
  the effector on quadrupeds).
- Coarse-to-fine init (every 8th frame, interpolate) was WORSE (worse slides, not faster): dropped.
- write_bvh must emit channel columns in depth-first order.

## Open / next
- A8 part 2: app command to import a BVH onto a character as keys (Dope Sheet), mapping editor in the Pose Lens
  (Stage only), USD skeletal animation in, tails/wings follow-through, screenshots.
- Speed: limit check on GPU (JointLimits device=) for solve_frames; cheaper slide.
- Still open from A7: breakdown/hold marks, selection sets, tangent handles, Euler filter in Curves.
