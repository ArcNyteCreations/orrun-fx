# Known app bugs (2026-12-20)

Owner call: no new features until the known bugs are cleared. One PR.

## Goal
Clear the app bugs the ui-stress monkey and the main test pass found once lavapipe gave the sims a Vulkan device.

## Scope
- node editor: a wire to a node port that no longer exists raised `KeyError` in `NodeItem.socket_pos` (a subnet
  re-laid out before its old wires are dropped), then `_set_graph` failed on every refresh after it
  (`items[k]` KeyError). Seeds 46004 and others.
- `copy_from_numpy` TypeError in a sim step (PR 569 note). Reproduce, then fix. Not reproduced on 46000-46029 minus
  those listed in the PR if the run below stays green: then it is recorded as gone.
- audio `test_roundness_tells_balls_and_wheels_from_boxes` (main, Ubuntu 3.13): the test measured a sphere from its
  mesh vertices; with the view axis (1, 1, 0) which outline bins fill flips with the last bit of the axis (0.38 vs 0.99).

## Out of scope
Hair 58 TiB grid and numpy licence (fixed in PR 571); flaky quarantines (CI thread); motion-blur lavapipe crash
(renderer thread); film renderer; body shape.

## Acceptance
- monkey seeds 46004, 46006, 46007 pass on lavapipe (they failed before); the rest of the failing seeds run clean.
- `tests/app/test_node_editor.py` (new regression test) and `tests/audio/modal/test_bridge.py` pass.
- Fresh-subagent review of the diff against this plan, reported in the PR.
