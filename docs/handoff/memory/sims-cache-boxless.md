---
name: sims-cache-boxless
description: Shared sim cache + boxless gas/MPM in one PR (595): flaws, gates, next
---
Status: open (PR 595, auto-merge on, 2026-12-21)
- Scope (owner 2026-12-21): ONE PR = shared sim cache with K-frame checkpoints + gas B2b + MPM B1 (boxless). Plan `docs/plans/sims-cache-boxless.md`, branch `claude/project-thread-8l3ssx`.
- Owner 14:50: "I've made nothing": no keep-the-box mode for old scenes; delete saved test scenes that use boxes and make new ones.
- Flaws found (Sonnet research in project files `sims/cache-boxless/`): restore overwrites build-time tables derived from edited keys; first-changed-frame must evaluate curves per frame (graph keys in frames, object keys in seconds, expr reads F/T/noise); Activity view-freeze breaks resume determinism; MPM resume was untested; K=10 checkpoints heavy (budget + keep last N); `worker._live` needs resume_at; FORMAT_VERSION 19 at the time.
- Gates: plume with 1-tile halo vs 8-tile ref (top 2%, mass 1%, width 5%); resume-at-c == straight run byte-identical; sparse == dense MPM; stray particles leave grid; overflow error names the budget. MoonHome speed vs main: smoke 1.02x, sand 1.03x, gas pad 2 1.03x.
- GOTCHA: hash not cleared after grow hid on lavapipe (zeroed memory) but hung a 4080 (device lost). GPU timing needs clock settle + one config per process (first sim in a process ran ~9x slow).
- Next: rig PR 594's `scene_dirty_range` must be wired into `simcache.first_changed_frame` in the "sims work together" PR.
- 2026-12-21 19:54 UTC: owner holds net new work until the move; "sims work together" and weather are next steps for the receiving project.
- 2026-12-21 20:24 UTC: move called off, hold lifted; start "sims work together" and weather here once PR 595 merges.
