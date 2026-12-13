# Changes while the collaborator drives (Dec 13-17, 2026)

One line per merged PR (number, title, track), plus any new decision and who made it. The owner reads this on
Thursday to take back over.

| Date | PR | Track | What changed / decision |
|---|---|---|---|
| 2026-12-13 | 298 | CI | Test impact selection runs the full suite only when a changed module reaches >80% of test files (was 50%); Tora approved. Also live from Dec 13: PR 230 test impact, 235 doctor watchdog floor 60 min, 247 slowest tests first, 231/245 stack phases and one PR per phase. |
| 2026-12-13 | 313 | Review | Ranked backlog from the first deep review round (`docs/handoff/BACKLOG.md`: 4 code judges + 7 app judges, 45 items in 7 phases); judge `drive.sh` now exports its env. |
| 2026-12-13 | — | Decision | Tora declined all three repo-setting items (secrets in a GitHub Environment, approval for outside collaborators' workflows, PC runners under a separate account): "I trust them". Not to be raised again. |
| 2026-12-13 | — | Decision | Tora: at most 5 threads at once. Backlog phases 5 (Stage bugs) and 7 (supply chain/typing) run in their own threads. |
| 2026-12-13 | 315 | CI | Compact shelf tabs at 11px: main's `test_ui_lint` was red since #299 (shelf.py had 3 off-scale font sizes). |
| 2026-12-13 | phase 5 PR (number in its title bar) | UI | Stage judge bugs B20-B31 and Vael's B55-B56: Quick start link, start card focus and warnings, graph Frame all (button, A/H), edge cues, no slide on Tab-add, refused-wire message and glowing targets, undo names its step at once, Undo off after the first scene, whole-number select, search row text and plain-word search, resizable side drawers, Pattern bar labels, wrapped empty text, ☰ heading, boxes spawn beside each other, hint above the handle bar, one close style, verbs say what they closed. |
| 2026-12-13 | 314 | CI | Review phase 1: PR runs never quarantine tests or set usual times (only trusted main runs), `tests/cloud/` and `tests/components/` never quarantined, pod runners refuse jobs from other repos or runs, dispatch inputs reach scripts only via `env:`. |
