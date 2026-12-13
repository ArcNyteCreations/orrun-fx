# Anatomical rig: handoff after A7 part 3 (Dec 13, 2026)

Status: A7 parts 1-3 merged (PRs 257, 261, 264). PR 270 is a small follow-up: it fixes the Lens layout so Flip and the pose library fit (auto-merge).
Design doc: docs/characters/anatomical-rig.md ("Built in A7 part 3"). Memory: anatomical-rig.md.

## What part 3 added
- splatchar.rig.control: `mirror_map` / `mirror(lim, q, "flip" | "left" | "right")`. Works on any skeleton: the sides come from the joint names, and the signs from a 20 degree probe.
  It is exact on the templates and 2e-6 off on the Z-Anatomy human. Only the centre bend and twist change sign.
- Commands: `char_rig_copy_key(mirror=)`, `char_rig_move_keys`, `char_rig_scale_keys(pivot, fps)`,
  `char_rig_delete_keys`, `char_rig_apply_pose(amount=, source=)` (blend; cross-body).
- Dope Sheet: Shift+click selects several keys, drag moves them, Alt+drag stretches around the playhead (whole frames), Delete removes them all,
  and the menu has "Paste mirrored at the playhead" and "Select all keys". Lens: Flip button and Blend slider.
- Live flesh runs in its own process: core/liveflesh.py, `--liveflesh` in app/__main__.py. There is one per app,
  `FleshProcess.pose()` builds and poses as one atomic step, and it is crash-isolated and runs on the scene's device.

## Numbers (CPU container)
- Flesh pose 44 ms (on a thread it was 130-440 ms from GIL waits). Settled after release in 63-77 ms (gate 0.5 s).
- Cross-body: 6 random poses from a big quadruped onto a small, long one: 0 limit violations.
- The 16 ms drag gate can't be measured here: software OpenGL takes about 0.4 s to draw the body. It needs a check on the 4090.

## Open (next phase)
Per-control rows, muscle channels (A3 activations as Dope Sheet/Curves channels), playblast,
posed-skin onion ghosts (cheap LBS skin per ghost?), the 4090 drag timing.
Frame All in the Animate workspace frames too close (seen in the screenshot; not looked into).
A stray remote branch `claude/rig-a7-3-lens-fit` is left over; the proxy can't delete it.

## Local test environment
.venv (pip install -e ".[dev]" -e packages/splatchar), apt libegl1 libgl1 libxkbcommon0, QT_QPA_PLATFORM=offscreen.
CI runs `ruff format --check` on packages/splatchar: run it before pushing.
