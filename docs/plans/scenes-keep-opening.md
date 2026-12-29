# Scenes keep opening

**Goal.** Arc builds in the app from December 29, 2026 on. A scene saved by that day's build (test-20261229-1f5cfb6,
scene format 67) or any later one opens in every later build, with everything in it.

**Scope.**
- `scene/upgrade.py`: one `Step` for every format, from 67 on. Steps run one after another, so a scene several builds old
  still opens. A step can rename or drop node types and settings (their keys, expressions, promoted settings and the wires'
  sockets with them), and run a function for anything else.
- What holds pieces of a scene goes through the same steps: layers and references, autosaves, bakes' scene copies, node
  assets, library items and setting presets.
- The first save over a scene of an older format keeps the old file beside it (`scene.orrun67`).
- A test that fails when a change takes away something a saved scene can hold without a new format and a step: node types,
  their settings, choices, limits and sockets, scene fields, render options, object settings and lighting.
- Scenes saved by the build of December 29 in the tests, opened by every later build.
- The rule in CLAUDE.md, REVIEW.md, SCENE_FORMAT.md and UPGRADE_PATH.md.

**Out of scope.** Formats before 67. Opening newer scenes in an older build. Keeping replaced nodes or solvers: they still
go at once, and the step moves a scene to what replaced them. The same simulation, frame for frame, after a solver changed.

**Acceptance.**
- Every scene in `tests/data/scenes/saved/` opens, and holds what its file holds.
- A made-up change of each kind (renamed type, setting and socket, dropped setting, a function) reaches nodes, keys,
  expressions, promoted settings, assets, layers, library items and presets, also over two formats.
- Taking a node, a setting, a choice, a socket or a field away without a step fails the test and says what to do.
- Saving over a format 67 file leaves the original beside it, and it still finds its brick stores.
