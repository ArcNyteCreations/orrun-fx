# Anatomical rig: handoff after A7 part 4 (Dec 13, 2026)

Status: PR 272 MERGED 15:06Z Dec 13. Screenshots: orrun-fx/anatomical-rig/a7-4/. Branch claude/project-thread-ic51tq.
Design doc: docs/characters/anatomical-rig.md ("Built in A7 part 4"). Scene format doc: docs/SCENE_FORMAT.md (format 4).

## What part 4 added
- Dope Sheet rows per control: `character.commands.rig_limbs(lim)` = non-branching chains of turning joints, on any skeleton.
  Rows are ("pose", None) | ("limb", name) | ("joint", name) | ("muscle", name). Click a limb's name to open it.
- Per-limb edits: `joints=` on char_rig_move_key(s)/copy_key/scale_keys/delete_key(s). Scene format 4 blend "channels"
  (each joint goes between the keys that name it). DEFAULT STAYS "limits": hand and agent keys like {"pose": {}} mean rest,
  and agent tests rely on that. The first limb edit converts the character losslessly in one undo step (every key names every
  DOF joint plus every joint any key names). Euler-blend characters refuse limb edits.
- Muscle channels: Character.muscles {muscle: [[t s, 0..1, interp]]}, Character.activation "keys" | "motion".
  Commands char_rig_muscles/_muscle_key/_muscle_keys/_muscle_delete_key/_activation (in SCENE_COMMANDS, so agents get them).
  solvers.character.activation_at(c, t, fps, wait) / motion_activation (A3 over frames 0 to last key + 12, cached by
  motion_signature). wait=False never solves (the UI thread uses it). Lens Muscles section, Dope Sheet muscle rows, Curves "muscle:<m>".
- Live flesh process holds up to 4 bodies (HOLD, LRU on both sides; body_key). Pose message is ("pose", euler, activation, key).
- Posed-skin onion ghosts: 1-3 keys each side, LiveFlesh.request_ghosts, cached by pose (and by motion signature in motion mode),
  drawn by GLViewport._draw_ghosts (veil uniform, no depth or normal write). The software viewport shows bones only.
- Playblast: app/playblast.py, MainWindow.playblast()/playblast_done, Esc stops it; PNGs + playblast.json under paths.renders.
- Drag gate: splatchar/rig/drag_gate.py + test_drag_update_gate_on_cuda (warns over 16 ms).

## Numbers (CPU container)
- Drag update, full human (127 joints), CPU: IK 7 ms, reach 1.7 ms, crowd flesh 43 ms; drawing not counted.
- 4090 (char-gpu run 49120991244): 20.4 ms total = IK 7.6 + reach 2.7 + flesh 10.1. Gate 16 ms MISSED; IK and reach
  run in numpy on the CPU, so a Warp or compiled IK is the next lever (about 10 ms of the 20).
- A3 motion, biped: 1 s for 40 frames. Human about 0.14 s a frame.

## Open
- The 16 ms gate counts the draw too: needs a real GPU viewport measurement.
- Breakdown and hold marks, selection sets, tangent handles and an Euler filter in Curves.
- Should new characters default to per-joint keys? Not done, because it would change what agent-written partial keys mean.
- Frame All in the Animate workspace frames too close (from part 3, still not looked into).
