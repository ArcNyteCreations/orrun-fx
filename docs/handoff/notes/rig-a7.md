# Anatomical rig: handoff to A7 (Dec 13, 2026)

Status: A1, A2, A2b (parts 1-4), A3 first cut and A6 (PRs 246 + 249) are merged.
Design doc: docs/characters/anatomical-rig.md. Memory: anatomical-rig.md.

## Unmerged
Branch `claude/project-thread-jc8eis` = main + 1 commit: the Pose tool colours by
the room the pose used up beyond rest. Before this, joints resting at a range end
(knee, elbow) showed red at rest. Fold it into the A7 PR; there is no PR of its own.

## A6 in the app
- app/rig_controls.py `RigControls` / `RigGizmo` (handle layer).
  Hooks: MainWindow._refresh_handles / _on_handle / _cancel_handle.
- app/rig_lens.py: Pose section, called from _fill_params. Shelf tab "Rig".
- Engine: char_rig_pose(name, time), char_rig_key(name, time, pose),
  char_rig_ik / char_rig_reach.
  splatchar.rig.control: solve, two_bone, spline, look_at, reach, euler_of, dofs_of.
- The UI thread will gate the Rig tab (STAGE_SHELF_IN), move the labels to names.py,
  and remove Animate from the judges' not-ready list.
- Screenshots: orrun-fx/anatomical-rig/a6/.
  Body skin is not drawn while posing (character not cooked). A7 should show live flesh.

## A7 scope (from the doc)
Dope Sheet, onion skins, pose library, live flesh while posing, USD bake out.
Before long shots, add a crash-safe disk sim cache (today the sim cache is RAM-only per frame).
Keys are the truth; A3 activations are baked, deterministic channels.

## Open items
- Biped triceps 0.22 (gate 0.15).
- Knee past 95 deg: hamstring/calf lever flip.
- Warp kernels: levers, soft tissue.
- Human heavy-build gate 15 deg not met (needs skin contact, A9).
- Hair thread contract (A9 BodyQuery).

## Local test environment
- Use .venv/bin/python.
- Qt needs `apt-get install libegl1 libgl1 libxkbcommon0`.
- Only packages/splatchar is ruff-gated in CI.
