# Animation tools: drag to pose, live in-betweens, physics ghost, dope sheet

Owner ask 2026-12-22 ("Start it", ONE PR), after 2026-12-21: Cascadeur-style features, "easy and fun for humans and
powerful for both human and AI in code mode". Research: project files `orrun-fx/rigging/RESEARCH.md` and the
film-rig write-up of 2026-12-22. Builds on `docs/plans/rig-foundation.md` (one store, one skeleton).

## Goal
A person drags a hand and the whole body follows believably; the frames between keys fill themselves in; a ghost
shows where the weight would really go; every key is in one sheet. Each of these is one typed command for an agent.

## Today (main b653c47)
- The Pose tool solves one limb (`chain` 2 or 1); the hips never move, nothing can be pinned.
- `character_store` returns no layers, so scene layers are ignored when a character plays.
- Two dope sheets (nodes, one character) that hide each other; no search, groups or breakdown keys.
- Nothing measures foot slide, balance or ballistic motion of keyed animation.

## Decisions
- **T1 Whole-body solver** `splatchar.rig.fullbody`: classical damped least squares over all joint DOFs plus the root
  (x, y, z), analytic Jacobian, any body plan. Terms: drag goal, pins, balance (centre of mass over the support
  polygon), stay near the start pose. Every accepted step passes `JointLimits`. No learned model: those need
  retraining per skeleton. The drag target gives way before a pin does.
- **T2 Mass** from the body itself (its muscles, fat and bones where the package has them, else its skin's volume);
  as built there is no table of published segment shares behind it. One function, `body_mass(lim)`, used by balance, ghost and scores.
- **T3 Layers play on characters** through a new optional `Character.layers` (same layer shape as the store, channel
  names without the owner). Scene layers that older files hold for a character stay ignored, so old shots play as
  saved. Scene format goes up one version (next free number at merge) with a no-op migration and a fixture.
- **T4 Live in-betweens**: a span between two keys can be marked live. Its frames are computed from the keys (joint
  curves, feet held where both keys plant them, a step where a foot moves, inside the limits) whenever they are asked
  for. As built: the spans are `Character.live`, not a layer, so nothing has to be rebuilt; solved spans are kept by
  their content. "Bake" turns them into ordinary keys. Sliders: tween, blend to neighbour, push/pull, ease; feet that
  stand in one spot at both keys stay on it. Contacts the animator states are `Character.contacts`.
- **T5 Physics ghost**: contacts from height and speed with per-span overrides; flight spans get the ballistic path
  through their take-off and landing; contact spans keep the centre of mass over the support. It never edits keys.
  Accept writes a layer `physics` with a weight. States are ok / off, shown by colour AND label (the window also says
  stale while a new check runs). Accept lowers an off-balance stand but does not always cure it: the lean it may add
  is capped (`LEAN_MOST`), a bigger fix is the animator's call.
- **T6 One dope sheet** model over the scene store: groups (character > limb > joint; node > channel), search,
  summary row, breakdown keys, physics bar.
- **T7 Interface to flesh and sims unchanged**: `pose_at`, `root_at` and `character_pose` keep their signatures. Layers
  only change their values, and edits report `dirty_range`. No jiggle is added in the rig.

## Scope
Commands (group `anim`): `pose_drag`, `pose_pin`, `anim_tween`, `anim_inbetween`, `anim_bake`, `anim_layer`,
`physics_ghost`, `physics_accept`, `anim_contacts`, `anim_score` (foot slide, balance, limits, jerk, flight error).
UI: Pose tool with pins and hips, slider row, ghost toggle and bar, the merged sheet, character curves with handles.
Docs: ANIMATION.md (RIG_MODE.md points there), SCENE_FORMAT.md, api stubs. New UI actions join the monkey test.

## Out of scope
Curve-driven face rig; learned in-betweens or correctives; Kimodo; root pitch/roll (flips: the root track has yaw
only, so the ghost corrects the path of the weight, not the spin); FBX/USD export; flesh.

## Acceptance (automated, each against a reference)
- **A1 drag:** on the stock biped and a quadruped, 200 seeded reachable targets: drag error < 5 mm on 95 %, pins move
  < 2 mm, every pose allowed. Unreachable targets: pins still < 2 mm.
- **A2 drag speed:** median mid-drag solve < 33 ms on CPU for the stock biped (`check_speed`).
- **A3 Jacobian** equals central differences to 1e-5; centre of mass equals a direct mass-weighted sum.
- **A4 old scenes:** every fixture plays the same pose before and after to 1e-9; a new fixture has a layered character.
- **A5 in-betweens:** planted feet slide < 2 mm on a two-key weight shift; moving a bounding key changes only the
  frames `dirty_range` reports; evaluating twice is bit-identical; bake matches the live span to 0.1 degrees.
- **A6 ghost:** a synthetic ballistic jump scores ok with < 5 mm correction; the same jump slowed 30 % is flagged off,
  and accepting brings its flight to g within 2 %. Scene keys are byte-identical until accept.
- **A7 sheet:** 500 channels x 2,000 keys repaint < 16.7 ms offscreen (`check_speed`); search, collapse, breakdown and
  drag of a group row work through real Qt events.
- **A8 code mode:** one script poses, pins, in-betweens, ghosts, accepts and scores, as one undo step.
- **A9 rig speed:** posing a stock rig (controls, no flesh sim) takes < 41.7 ms a frame.
- **A10 with the flesh:** bodies posed by drag, in-betweens and an accepted ghost layer go through the app's existing
  muscle layer with no new torn or inverted skin against the same poses keyed by hand. The same motion
  goes through the simulated muscle, fat and skin of one arm in the nightly run (owner question 2026-12-22 20:10 UTC).
- Shots of all four tools from the real app for the owner; a fresh check against this file in the PR.
