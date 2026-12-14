# Changes while the collaborator drives (Dec 13-17, 2026)

One line per merged PR (number, title, track), plus any new decision and who made it. The owner reads this on
Thursday to take back over.

| Date | PR | Track | What changed / decision |
|---|---|---|---|
| 2026-12-13 | 298 | CI | Test impact selection runs the full suite only when a changed module reaches >80% of test files (was 50%); Tora approved. Also live from Dec 13: PR 230 test impact, 235 doctor watchdog floor 60 min, 247 slowest tests first, 231/245 stack phases and one PR per phase. |
| 2026-12-13 | 315 | CI | Compact shelf tabs at 11px: main's `test_ui_lint` was red since #299 (shelf.py had 3 off-scale font sizes). |
| 2026-12-13 | phase 5 PR (number in its title bar) | UI | Stage judge bugs B20-B31 and Vael's B55-B56: Quick start link, start card focus and warnings, graph Frame all (button, A/H), edge cues, no slide on Tab-add, refused-wire message and glowing targets, undo names its step at once, Undo off after the first scene, whole-number select, search row text and plain-word search, resizable side drawers, Pattern bar labels, wrapped empty text, ☰ heading, boxes spawn beside each other, hint above the handle bar, one close style, verbs say what they closed. |
| 2026-12-14 | B47 PR (number in its title bar) | Core | Commands cost what they change, not the scene: graph edits fork the graph copy-on-write (`Graph.fork`), `get_node` describes one node, undo steps share unchanged nodes (graph kept by reference, the rest compressed; the memory limit counts each step's own graph bytes). set_node_param 0.2 ms at 400 and 2000 nodes (was 8 and ~12 ms); 2000-node build 0.5 s (was 13.7 s). Tests set `ORRUNFX_CHECK_FORKS=1` so every edit proves it wrote no shared node. Undo/redo itself still recooks the whole graph. |
