# Review rules for Orrastra

Used by `/code-review` and by review agents. Flag only real breaks of these rules or real bugs; no style nits.

1. **Saved scenes keep opening, and nothing is kept as a stand-in** (docs/SCENE_FORMAT.md). A change to what a scene can
   hold bumps `FORMAT_VERSION` and has a `Step` in `scene/upgrade.py` that loses nothing the artist made; a new setting whose
   default changes how older scenes look or play needs one too. No second versions of the app's nodes, no replaced code left
   beside what replaced it.
2. **Outside tools and models are listed.** Anything the change downloads, installs or depends on outside this
   repo has an entry in `src/orrunfx/components/components.toml` and a row in `docs/COMPONENTS.md`, with a
   free licence; `bundle = true` only when redistribution is allowed.
3. **Timing in tests** uses `check_speed` / `assert_fast` (tests/orrunfx_testing.py), never a raw time assert.
   Every CI job has `timeout-minutes`.
4. **No test is skipped, loosened or deleted to get green.** Flaky tests go through a `flaky` issue.
5. **Commands keep the contract:** refusals are `CommandError`, edits are one undo step, read-only commands are
   listed as reads (agent_panel.READS / `_guarded(mutates=False)`).
6. **New UI is Stage UI** and its actions are added to the UI monkey test.
7. **Scale and safety:** no whole-scene Python loops where a kernel or array op fits; nothing that can lose
   the artist's work (writes go through autosave/checkpoint paths).
8. **New modules imported by audio, cloth/solvers or render code** are added to that job's `where` pattern in
   `.github/workflows/tests.yml`.
