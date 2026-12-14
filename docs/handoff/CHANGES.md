# Changes while the collaborator drives (Dec 13-17, 2026)

One line per merged PR (number, title, track), plus any new decision and who made it. The owner reads this on
Thursday to take back over.

| Date | PR | Track | What changed / decision |
|---|---|---|---|
| 2026-12-13 | 298 | CI | Test impact selection runs the full suite only when a changed module reaches >80% of test files (was 50%); Tora approved. Also live from Dec 13: PR 230 test impact, 235 doctor watchdog floor 60 min, 247 slowest tests first, 231/245 stack phases and one PR per phase. |
| 2026-12-13 | 315 | CI | Compact shelf tabs at 11px: main's `test_ui_lint` was red since #299 (shelf.py had 3 off-scale font sizes). |
| 2026-12-13 | phase 5 PR (number in its title bar) | UI | Stage judge bugs B20-B31 and Vael's B55-B56: Quick start link, start card focus and warnings, graph Frame all (button, A/H), edge cues, no slide on Tab-add, refused-wire message and glowing targets, undo names its step at once, Undo off after the first scene, whole-number select, search row text and plain-word search, resizable side drawers, Pattern bar labels, wrapped empty text, ☰ heading, boxes spawn beside each other, hint above the handle bar, one close style, verbs say what they closed. |
| 2026-12-13 | Rust core hardening PR (number in its title bar) | Rust core | B46: every kernel body runs through `guard` (panic becomes ValueError), caller-given sizes checked before allocating; B48: `native.wants`/`TWINS`, mesh-levels twin moved into native.py, `orrunfx_core.pyi`, partial-wheel tests; B49: splatchar PLY reader no longer hangs or sizes from the header; B50/B53/B54 docs (twin tiers, Rust rules for agents, ARCHITECTURE current vs target); B51 `native/orrunfx-core/bench/kernels.py`. |
