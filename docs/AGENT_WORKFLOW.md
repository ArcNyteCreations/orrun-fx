# Lean agent workflow

Why: about 94% of a coding agent's tokens are context it re-sends every turn, so the cheapest token is the one
that never enters the context. Research and ranking: the project doc "Leaner agent workflow" (Dec 13, 2026).

## What the repo does for you (`.claude/`)

| Piece | What it does | Turn it off |
|---|---|---|
| `hooks/trim_bash.py` (PreToolUse, Bash) | Pipes pytest, cargo, maturin, pip/uv installs, npm, make/ninja and `gh run view --log` through `trim_output.py`. Exit codes are kept (`pipefail`). | `ORRUNFX_AGENT_FULL_OUTPUT=1`, or `#full` in one command |
| `hooks/trim_output.py` | Output over 150 lines keeps the first 15, every failure/warning line with 2 lines around it, and the last 60. The full log is saved and its path printed, so grep it instead of re-running. | as above |
| `hooks/ledger.py` (Stop) | Writes this session's token totals (input, cache write, cache read, output, calls, images, models) to `$ORRUNFX_LEDGER_DIR`, else `/mnt/project-files/agent-ledger/` in cloud threads. `ORRUNFX_LEDGER_LABEL` tags a session (e.g. `judge-r12-text`). | unset the dir |

Report: `python .claude/hooks/ledger.py --report [DIR]` (tokens per session, cache share, images).
Judge rounds already log their tokens in `judges/history.jsonl` (baseline: 4 judges ~340K, full 10 ~786K).

## Habits

- Read narrowly: `grep -n`, then line ranges. Don't re-read a file you haven't changed.
- Wait on CI with `gh run watch <id>` (one call), never sleep-and-check turns.
- One writer per code area. Subagents only for read-only search, on a small model, with a summary-only reply.
  Recent studies: subagent fan-out costs 2.6-5x for 1-5 points; a single agent told to test against a
  reference got most of that gain for +50%.
- Check against a reference before pushing (the old behaviour, a golden file, a second method), then one
  `/code-review` (reads REVIEW.md) so rule breaks are caught before a CI round.
- Effort: low or medium for rebases, small fixes, notes and status; high for design and hard bugs.
- Rotate instead of growing: at the end of a phase write the handoff (state, numbers, open decisions) to the
  phase's memory file and start the next phase in a fresh thread.

## Rust (the compiled core)

Full rules in [NATIVE_CORE.md](NATIVE_CORE.md); the ones agents break:

- Python reaches Rust only through `orrunfx/core/native.py` (cache classes: `core/framecache.py`). Never
  `import orrunfx_core` elsewhere.
- The compiled core is the only version of its loops: no numpy copy. Check a new kernel against a formula or a second
  method, then add its call and saved answer (`tests/core/native_cases.py`), the stub
  `native/orrunfx-core/orrunfx_core.pyi` and a case in `native/orrunfx-core/bench/kernels.py`. Call it through
  `native.core("<kernel>")`.
- Every `#[pyfunction]` body is `guard("name", || { ... })`. Check every size a caller or a file gives before
  allocating (`count`, `filled`, `try_reserve`): out of memory in Rust is an abort, not an error.
- `py.detach` borrows numpy buffers with the GIL released: never pass one another thread is writing; copy first.
- No `unsafe` without a `// SAFETY:` note on the line above. `cargo fmt`, `cargo clippy --all-targets -- -D
  warnings` and `pytest tests/core/test_native*.py` before pushing.

## Judges and the app's screen

`dump_ui` (live link / MCP) returns the app's visible UI as text: panels, buttons with on/disabled/FOCUS, fields,
sliders, tabs, open menus and dialogs. The whole main window is about 1.1K tokens and exact. Judges read it every
step and take `capture_view` only at checkpoints (one per task plus one per suspected visual bug), at 1024 px
or less. Exploration can run on a smaller model; the final scores stay on the strongest model.
