# Notes for contributors and coding agents

- **The app is called Orrastra** (formerly Orrun FX). Use that name in everything people see. Code names stay: `orrunfx`,
  `orrunrender`, `ORRUNFX_*`, `.orrun`, "orrun:" labels in files, the repo. Orrun alone is the story world. Folders in the
  user's profile come from `orrunfx/folders.py`, never a written-out name.
- **Outside tools and models are listed in `src/orrunfx/components/components.toml`.** When a change makes
  Orrastra download, install or depend on something outside this repo (a solver, a native library, an AI
  model, a release asset), add or update its entry in the same change, plus its row in
  `docs/COMPONENTS.md`. The installer, the setup window (per-tool progress bars) and
  `orrunfx-components` all read that list. `pytest tests/components` fails when a module downloads
  something the list does not name or a pinned version disagrees with the code.
- Only free tools. Ship a tool inside the installer (`bundle = true`) only if its licence allows
  redistribution; models with use rules get `accept_licence = true`.
- Tests: `pytest -q` (see docs/TESTING.md). UI actions added to the app also go into the UI monkey test.
- **CI heals itself; don't nurse it.** Failed jobs from outside causes are re-run once and stuck jobs are
  cancelled by the CI doctor; flaky tests are quarantined through `flaky` issues (docs/TESTING.md "Self-healing
  CI"). Every job needs `timeout-minutes`; speed limits in tests use `check_speed`/`assert_fast`, never a raw
  time assert. **One owner per shared failure:** if a failure isn't from your change, check the open
  `ci-broken` and `flaky` issues before fixing it. If one is assigned, wait or rebase; if none, open one, assign
  yourself, and fix it in its own small PR, so parallel PRs don't fix the same bug three times.
- **Scenes keep opening (owner 2026-12-29).** A scene saved since scene format 67 opens in every later build. A change
  that renames, removes or narrows a node, setting, socket, choice, scene field or render option bumps `FORMAT_VERSION`
  and adds the `Step` that converts scenes of the version before (`scene/upgrade.py`, docs/SCENE_FORMAT.md). After adding
  one, run `python tests/orrunfx_saved.py`. Formats before 67 stay unsupported.
- **Everything else replaced goes at once (owner 2026-12-26).** When something replaces code, the old code and its tests go
  in the same PR: no stand-ins, no second node versions. The step moves scenes to what replaced it.
- **Tests run on the compiled core only** (docs/NATIVE_CORE.md). Write none for the numpy fallback (owner 2026-12-25).
- **Don't merge main into your branch just to catch up.** Main doesn't require branches to be up to date, so a
  catch-up merge only re-runs the whole suite on main's changes (2026-12-12 audit: 29% of PR test time).
  Merge main only to fix a real conflict, or when your change needs something that just landed on main.
- **Don't wait for CI: stack the next phase.** Coding takes minutes, CI takes longer. While a PR's checks
  run (auto-merge on), start the next phase on a new branch made from that PR's branch, not from main, and
  keep committing there. When the first PR merges, merge main into the new branch (this is the "change needs
  something that just landed" case) and open its PR. If CI on the first PR fails, fix it there first and
  merge the fix up. Never open the stacked PR before its base has merged.
- **One PR per phase; fold follow-ups in.** Each PR costs a full CI round, whatever its size. Small fixes,
  follow-ups and review changes for a phase go into that phase's open PR (or the stacked next-phase branch),
  not into PRs of their own. Open a separate PR only for an urgent fix to main (red main, a shared CI break)
  or for work another thread is waiting on.
- **Push once per finished step, not every small commit.** Each push starts a full CI run and cancels the last
  one (17% of PR test time was cancelled runs). Batch commits locally, run the tests you touched, push once.
- On PRs the audio and Blender jobs run only when code they test changes (`where` job in tests.yml).
  If a new module is imported by audio or render code, add it to that job's pattern there.
- **Work lean (docs/AGENT_WORKFLOW.md).** Most agent tokens are context re-sent every turn, so keep it small:
  grep first and read line ranges, never re-read an unchanged file; long test/build/CI output is trimmed by the
  repo hook (full log path printed; add `#full` to a command to skip it); wait on CI with `gh run watch`, not
  sleep loops. One writer per area: subagents only for read-only search, on a small model, returning a summary.
  Before pushing, check the change against a reference (old behaviour, golden file, a second method) and run
  `/code-review` once (it reads REVIEW.md). For the app's UI, read `dump_ui` first; screenshots only when the
  look matters.
