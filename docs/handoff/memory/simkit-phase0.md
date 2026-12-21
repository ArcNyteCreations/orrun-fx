---
name: simkit-phase0
description: Why sims moved off Warp to Slang simkit; replay finding, gates, gotchas
---
Status: merged (2026-12-16; PRs 462, 468)
- Decision (owner 2026-12-15): all sims leave Warp/Newton for Slang compute (SlangPy/Vulkan), GPU route (not Rapier CPU). Judges 4/4 for it. Old sim nodes re-sim at the end. Slang CUDA fallback dropped.
- KEY FINDING: SlangPy 0.43.1 cannot resubmit a command buffer. Fix = `simkit/vkreplay.py` (ctypes Vulkan on SlangPy's device; kernels take ONE push-constant struct of device addresses). Replay kernels are replay-only; SlangPy-path kernels use globals.
- Gate 1: all-stage barriers cost 1.66x Warp graph (barriers are the whole cost). Fused-pass projection = 0.88x PASS. Owner 2026-12-16: "fusion required" (fuse per-colour passes, gated by `bench_replay`).
- Built: bit-exact rand/noise vs Warp, scatter, scan+radix sort, hash grid, LBVH, brick sampling (shared `brick_read.slang`), lavapipe component, simkit self-test. PR 468: dispatch >65535 groups uses rows; kernels MUST index via `thread_flat`.
- Gate 5: installer 287 MB, app 1.2 GB.
- Gotchas: Vulkan loader ignores VK_DRIVER_FILES in elevated processes (hosted Windows registers lavapipe in HKLM); null pointers crash lavapipe; nested pointer structs in push constants fault (pass struct pointers); lavapipe hid a real device-lost bug (reused memory).
- Windows pytest "worker crashed / not properly terminated" = pytest-timeout killing an xdist worker; faulthandler_timeout=570 shows the stack. Root cause once: fuzz passed path "con" (Windows console read); commands now refuse device paths.
- Dev env: `.svenv` (slangpy 0.43.1), `apt mesa-vulkan-drivers`, PYTHONPATH=src.
