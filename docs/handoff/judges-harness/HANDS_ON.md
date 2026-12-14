# Hands-on judges on a real GPU (Windows, macOS or Linux)

Since Dec 14 2026 the judges can use the real app on the owner's 4090 (Obelisk) instead of a software-GL
container. The driver is `orrunfx-judge` (docs/AGENTS.md, "Hands-on AI judges"); it replaces `drive.sh` there.

- Before a round on Obelisk, check no GPU CI job is running: `Get-Process Runner.Worker` lists none.
- Each judge takes its own seat number and runs `orrunfx-judge N start`, then works text-first:
  `dump` after every action, `shot NAME --width 1024` at checkpoints only.
- Unlike the CPU container, judges MAY press Play, cook, bake, simulate and render: that is the point.
  `orrunfx-judge N stats` reads the app's memory and the GPU's use; `call TOOL ARGS` prints how long a tool took.
- Same command words as drive.sh (start, stop, shot, shot1k, dump, click, dclick, rclick, move, drag, key,
  type, scroll, resize, wait), so BRIEF.md and the missions work unchanged.
- Finish with `orrunfx-judge N stop` (removes the seat's autosave so the next start is not a "crash").
