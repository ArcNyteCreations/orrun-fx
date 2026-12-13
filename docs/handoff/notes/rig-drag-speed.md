# Anatomical rig: handoff after drag speed (Dec 13, 2026)

Status: PR 278 MERGED 16:15Z Dec 13 (branch claude/project-thread-3yh6tj). Design doc: docs/characters/anatomical-rig.md ("Drag speed").

## What changed
- Cause found: the full limit check (1,919 columns on the human) ran 3x per drag update (solve start, solve end, reach). Not slow maths, so no Warp/Rust port.
- JointLimits keeps values of its last 4 single poses (`_pose_values`, RLock); a nearby pose recomputes only `columns_of(turned joints)`. LimitKernels.values is locked and returns copies (on CPU it returned a view of a shared buffer).
- `margin` vectorised (`_joint_columns`, old joint order kept); names/spans built once (structures are frozen after init).
- `control._descend` reuses each step's goal errors. Drag poses bit-identical to before.
- Flesh frame: `Skeleton.rest_local` memo; `PosedField.muscles` built lazily (`_States`).

## Numbers
- CPU, full human: IK 7.1 -> 3.4 ms, reach 1.8 -> 0.4 ms, flesh 45 -> 42 ms.
- 4090 (char-gpu run 49128447147): `test_drag_update_gate_on_cuda` raised no warning (it warns over 16 ms), so the gate passed. Exact ms not printed (pytest -q without -s). Before: 20.4 ms.

## Open
- The 16 ms gate counts the draw too: still needs a real GPU viewport measurement.
- Print the drag gate numbers as a CI notice so the 4090 value is readable.
- Breakdown/hold marks, selection sets, tangent handles, Euler filter in Curves; Frame All too close in Animate.
- Should new characters default to per-joint keys? (agent partial keys mean rest today)
