# Review rules for orrun-fx

Used by `/code-review` and by review agents. Flag only real breaks of these rules or real bugs; no style nits.

1. **Shipped behaviour and the scene format never change in place.** A changed node needs a new node version;
   a changed file format needs a migration plus an old file in `tests/data/scenes/` (docs/SCENE_FORMAT.md).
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
