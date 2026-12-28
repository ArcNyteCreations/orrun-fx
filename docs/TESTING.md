# Testing

Everything is unit tested and CI runs on Windows and Linux with Python 3.12 and 3.13 (`.github/workflows/tests.yml`). GPU runs go to the local RTX 4090 first, then a RunPod pod (`gpu-tests.yml`, [CLOUD_GPU.md](CLOUD_GPU.md)).

## UI stress tests

`tests/stress/test_ui_monkey.py` drives the whole window the way a hurried user would, in seeded random sessions: viewport clicks and drags with every tool, keyboard shortcuts, undo and redo bursts, property edits (some past their limits), adding, wiring, dragging and deleting nodes, timeline scrubbing and cooking, resizing and moving the window, minimizing, workspaces (tabs and Ctrl+PgUp/PgDn/number keys), the character Show switch, importing and picking characters, panel juggling (floating, moving floating panels half off screen, re-docking to any side, tabbing, splitting, dragging splitters, closing and reopening panels), the command palette and loading scenes. `test_rearranging_panels_while_playing_and_cooking` does the panel juggling nonstop while the simulation plays and the graph cooks. Commands are queued faster than the worker runs them, so races between the UI and the engine show up.

A session fails on:

- any exception raised inside Qt (slots, paint events) or a direct call,
- a worker crash (a refused command is fine; it is a message to the user),
- any drift between the engine, the node editor, the outliner and the viewport, or a graph that no longer validates or re-cooks to the same scene.

The failure message names the seed and the last actions, so it reproduces:

```
ORRUNFX_STRESS_SEEDS=37 ORRUNFX_STRESS_STEPS=250 python -m pytest -q tests/stress
```

When the window never goes idle, the failure also prints the sim process's last output. The monkey sets
`ORRUNFX_LIVESIM_STACKS=240`, so a sim process still busy with one request after 240 s writes every thread's stack
into that output; no stack there means the process was idle and the time went elsewhere (December 2026: every edit
restarted the process, seconds each on a shared runner, until edits loaded the new scene into the running one).

The sessions and bursts in `test_ui_monkey.py` (rapid undo/redo, 60 nodes, keys hammered while cooking) run on every merge to main and nightly, not on PRs (the PR tier, below); `test_monkey_coverage.py` runs on every PR. `ui-stress.yml` runs 24 fresh seeds of 300 actions on Windows and Linux nightly, three to a machine and one at a time.
`ui-freezes.yml` runs the real window through what people do nightly and fails when it stopped answering for over a second, with what it was doing (packaging/freezes/README.md; on a PC with a graphics card run `fz.py` by hand: nothing there should pass a quarter of a second).

Bugs it found when it was added: a property field for an object that a queued undo had removed, a stale selection after a node edit, fast repeated adds picking the same name, the viewport drawing a scene the worker was changing, and `create_object` changing the graph and then reporting failure when the solver was cut off from the Output.

**Worker results (issue 388).** A background thread's result reaches the window only through
`app/ui_results.py` `UiResults`: queued to the GUI thread, dropped when a newer job of its kind started or the
window is gone. `tests/app/test_ui_results.py` checks that delivery and fails when a module of `orrunfx.app` starts
a thread or pool without it (unless its allow-list says the UI thread polls the result). The test suite sets
`ORRUNFX_CHECK_THREADS=1`, which makes a delivery off the GUI thread raise; the monkey test's `a_late_results`
and `test_late_worker_results_never_reach_what_is_gone` make answers stale before they land.

**Coverage of new actions.** `tests/stress/test_monkey_coverage.py` lists every `self.act_*`, `self.*_btn` and
`self.*_buttons` the app assigns and fails when the monkey test doesn't name one. Add a monkey step that presses a
new action (menu actions without a dialog go into `MENU_ACTIONS`), or an `exempt` entry with a reason in
`tests/stress/monkey_exempt.json`. Its `baseline` list (actions from before the check) may only shrink.

**Waiting in UI tests.** Wait with `orrunfx_testing.wait_until(cond, timeout, pump=app.processEvents)`, not a
copied `time.time() < end` loop: its timeout scales with `ORRUNFX_WAIT_SCALE` and its failure says what it waited
for. `tests/test_wait_loops.py` rejects new copies.

## What runs where (CI)

Pull requests run a **quick tier** that catches a broken change in about 10 minutes; the merge queue runs the
test files the queued change can reach (heavy tests included), the nightly runs **everything**, and a release is tagged only on a commit whose full runs passed. Owner 2026-12-14
(4x speed plan): "be aggressive".

| | Pull request (quick tier) | Merge to main, nightly, hand-started |
| --- | --- | --- |
| Linux tests | test files the change can affect (see below), Python 3.13, quick tier | full, Python 3.12 and 3.13, coverage (77% floor, a ratchet: owner 2026-12-20) |
| Windows tests | the same files, Python 3.13, quick tier | full, Python 3.12 and 3.13 |
| Timing tests (`serial`) | not run (their limits only warn on PRs) | run alone, limits enforced nightly |
| Static checks (ruff, ty ratchet, lock, pins) | yes | yes |
| Compiled core | every test job runs on it (prebuilt wheel, `.github/actions/native-core`) | the same; the merge queue also runs its timing tests |
| Rust checks and fuzz | only if `native/` changed (60 s fuzz) | always (10 min fuzz nightly) |
| Audio | Linux, only if audio code changed | Linux and Windows |
| Blender | only if code they test changed | always |
| UI stress (`ui-stress.yml`), GPU (`gpu-tests.yml`, `slang-render.yml`, `vk-viewport.yml`) | GPU only with the `gpu` label: the GPU tests the change can reach, split over up to 3 pods (docs/CLOUD_GPU.md) | nightly only (owner 2026-12-20): a merge starts no GPU or UI-stress run. None of them starts on Obelisk while an open issue has the label `pc-in-use` |
| Long cloth checks (`cloth-checks.yml`, GitHub's free machines) | not run; start it by hand on a branch that changes cloth | the slow cloth tests nightly, every costume on Sundays |
| Installer build, install, self-test | only if `packaging/`, `pyproject.toml`, `src/orrunfx/app/`, `src/orrunfx/components/` or the workflow changed | merge queue: the same rule on the queued change; tags and hand dispatches always |
| Path-filtered suites (`renderer-tests`, `simkit-tests`, `ui-shots`) | when their paths change | not again on the merge to main (since 2026-12-20) |

**The quick tier** (`src/orrunfx/cloud/pr_tier.py`, plugin `tests/orrunfx_tier.py`) leaves to main and the
nightly: `slow` tests, the UI monkey sessions, `tests/soak` and `tests/huge`, every test whose call took over 8 s
on main, and every module whose module or class fixture took over 8 s (all of it, since the fixture's cost moves
to whichever of its tests runs first). Times come from the nightly's Linux 3.13 run on main, which writes each test's setup, call and
teardown seconds (`ORRUNFX_DURATIONS_OUT`) to the Actions cache (`test-durations-v3-*`), on top of the map before, so a cancelled run
loses no test's time; the `where` job picks the newest and every part reads its heavy tests from it (`ORRUNFX_PR_MAP`). A test that gets slower drops out of the PR tier by itself.
`tests/cloud/` and `tests/components/` always run. Locally: `ORRUNFX_PR_TIER=1 pytest -m "not slow and not
serial"` is the PR tier without the measured list.

**Split over parallel runners** (GitHub Team, 60 concurrent jobs, Dec 14). On PRs the Linux and Windows tests
run as 4 and 6 parts, in the merge queue as 8 and 16 (repository variables `CI_PR_SHARDS`, `CI_PR_WIN_SHARDS`,
`CI_QUEUE_SHARDS`, `CI_QUEUE_WIN_SHARDS` override these; set them lower if the job cap drops again). On main and nightly Linux is 4 parts per Python
(`CI_MAIN_SHARDS`, 120-minute limit; the 3.13 parts record coverage and the test times, and the `linux-maps` job joins them,
checks the coverage floor and writes the maps; a part that was cut off leaves the old impact map in place) and Windows is 12
parts (`CI_MAIN_WIN_SHARDS`, 60-minute limit; it draws the graphics tests on the processor). Each part keeps whole
modules, balanced by their measured time on the same system (the nightly's Windows parts write their own map,
`test-durations-win-v1-*`, in the `windows-times` job, and no test counts less there than on Linux; `pr_tier.shards`, `ORRUNFX_SHARD=k/n`); every part reads the same
times map (the `where` job passes the exact cache key), so each test runs in exactly one part. A part starts its
longest modules first (`pr_tier.longest_first`, with xdist's `--no-loadscope-reorder`), so an 8-minute test never
starts last while the other workers sit idle. The required
checks keep their names: `ubuntu-latest / Python 3.13` and `windows-latest / Python 3.13` are small result jobs
that pass only when every part passed.

**Merge queue** (`merge_group` in tests.yml and windows-app.yml). Once the queue is on for main, a PR with
auto-merge joins it after its quick tier passes; the queue runs the test files the candidate's change can reach
(impact selection on the diff from main to the candidate; slow and heavy tests included, Python 3.13, 8 Linux and
16 Windows parts) plus the installer when its files changed, and only a green candidate lands. Owner 2026-12-20: "stop running
five million tests for things that don't need it"; the full suite runs nightly.
**No test twice on the same code** (Arc, 2026-12-25; `src/orrunfx/cloud/queue_reuse.py`): when nothing else landed since
the PR's checks ran, the candidate is the same git tree. The queue then leaves out every test that passed on the PR and
skips the Blender, Rust and installer jobs that passed there, so only the slow and heavy tests are left. Each PR part
uploads the tests it passed, named after the tree. A different tree, a fork, or anything skipped, cancelled, missing or
unreadable: the queue tests as before.
Threads never wait for it: they stack their next phase (CLAUDE.md).

**What catches what the PR left out.** The merge queue's run on the candidate (heavy tests the change reaches), then the nightly (merges to
main start no `tests` run of their own since 2026-12-15: the next merge replaced it anyway); a red main opens the `ci-broken` issue (CI doctor) and is fixed first. The release job runs
`python -m orrunfx.cloud.full_runs check --sha <tag commit> --dispatch <tag>`: `tests`, `gpu-tests` and
`ui-stress` must each have passed a full run (nightly or hand-started) on exactly that commit. A missing
one is started on the tag, and the release job fails until it has passed (then re-run the release job).

**Gates nobody runs by hand** (owner, Dec 14). Marker `gpu_repeat`: a CUDA gate whose result varies run to run;
the GPU nightly runs these 4 more times without reruns and every run must pass. Marker `look_still`: a test that
draws a still with `orrunfx_testing.look_still(name, image)`; the GPU nightly collects them, uploads them to
the rolling `look-tests` pre-release and rewrites the "Look check: gpu-nightly" issue (label `look-judge`,
`orrunfx.cloud.look_judge`). `pyro-look.yml` and `pod-crash-gate.yml` run nightly on the local 4090 and post
their stills the same way. A judge round reads the newest `look-judge` issues before a release and logs its
verdict as a decision file. The kill test runs on CUDA too (docs/handoff/KILL_TEST.md).

On pull requests the audio and Blender jobs run only when code they test (or code it imports) changes,
or shared test setup does (`where` job in tests.yml); merges to main and the nightly run them all. A skipped
required job counts as passed.

Pull requests that only touch docs or notes (`*.md`, `docs/`, `LICENSE`) skip every test job; the required
checks still report (as skipped), so they merge in about a minute.

**Static checks** (Linux Python 3.13 job, so they are part of a required check): `uv lock --check`, every
`uses:` pinned to a commit SHA (`python packaging/ci/pin_actions.py --check`), `ruff check src tests packaging`
(rules in pyproject.toml), and the type-check ratchet (`python packaging/ci/ty_ratchet.py`: `ty` may not
report more diagnostics in any file than `packaging/ci/ty-baseline.json` allows; after fixing some, run it
with `--update`). New actions: write `uses: owner/repo@vN`, then run `python packaging/ci/pin_actions.py`.

**Locked versions.** CI installs what `uv.lock` says: the `lock-constraints` action exports it as a pip
constraints file (`PIP_CONSTRAINT`) before `pip install`. After changing dependencies in pyproject.toml run
`uv lock`. Dependabot proposes lock, action and Cargo upgrades monthly (`.github/dependabot.yml`), and
`supply-chain.yml` runs pip-audit and cargo-deny weekly.

**Rust** (`rust` job, PRs that touch `native/`): `cargo fmt --check`, `clippy -D warnings`, `cargo test`,
`cargo deny check`, and 60 s of libFuzzer per target in `native/orrunfx-core/fuzz/` (10 min nightly). Locally:
`cargo +nightly-2026-12-13 fuzz run cache_scan fuzz/seeds/cache_scan -- -max_total_time=60` in `native/orrunfx-core`
(the Rust release itself is pinned in `native/orrunfx-core/rust-toolchain.toml`).

**Test impact selection** (`src/orrunfx/cloud/impact.py`, `where` job). A pull request runs only the test
files its change can reach. The nightly's Linux Python 3.13 job on main records which test files ran which source files
(`--cov-context=test`) and saves that map in the Actions cache (`test-impact-map-*`); PRs read the newest
one. A changed test file always runs. Files the map doesn't know (new modules, test helpers) fall back to the
static import graph. The whole suite runs instead when a shared file changes (pyproject, tests.yml, the root
conftest and helpers, `orrunfx/__init__.py`), when a changed module is used by more than 80% of the test files,
when a module is deleted, or when a changed file can't be mapped (native code, data folders with no module).
Coverage and its floor (77%, raised whenever a full run clears it by a point) are measured only on full runs. Something the selection misses is caught by the
nightly's full run, where the CI doctor reports it.

Windows tests run on GitHub's runners first, and on the PC's spare runner only when those are full (see docs/CLOUD_GPU.md). Main's branch
protection requires only the checks every pull request reports; a skipped installer job counts as passed.

## Running fast

CI runs the suite in parallel with pytest-xdist: 3 workers with 2 lavapipe threads each on Linux, one per real core elsewhere. Tests marked `serial` measure time or
speed (soak, huge scenes, "the UI never blocks"), so they run alone afterwards where nothing else slows them.
On pull requests their speed limits only warn (see "Self-healing CI").
Coverage is measured on
one CI job only (it slows a run by about a fifth), and compiled Warp kernels are cached between CI runs.
No test is skipped to save time.

Every night the whole suite also runs in a new shuffled order (pytest-randomly, seeded with the run
number), so a test that only passes after another one shows up. CI fails if line coverage drops
below the floor, 77% since 2026-12-20 (measured without the Blender and GPU jobs, which test their code separately).

**Memory.** A test process runs hundreds of files. After each file `tests/orrunfx_memory.py` empties the app's large
caches and gives freed memory back to the system, and `tests/app/conftest.py` deletes the windows a test made. A new
cache that keeps big things between scenes goes in the `CACHES` list there. The Linux parts' logs have a `[memory]`
line each minute: memory left, and each process's size and test (`tests/orrunfx_trail.py watch`). A job that ends in
"The runner has received a shutdown signal" ran out: read the last of those lines.

## Self-healing CI

CI should not need a person, or a Claude thread, to nurse it. What does the nursing instead:

- **Every job has `timeout-minutes`** (about 2-3x its usual time), and every CPU/GPU test run has
  pytest-timeout (10 minutes per test, thread method), so a hang fails instead of holding a runner for hours.
  The stuck test's stack comes from pytest's `faulthandler_timeout` (570 s, in pyproject.toml): under xdist,
  pytest-timeout kills the worker and its own stack dump is lost ("worker crashed", "node down"). On the PC the Windows CPU job hides the RTX 4090 (`CUDA_VISIBLE_DEVICES=-1`) so
  its workers never open CUDA contexts beside the GPU runner's job.
- **One rerun of a failed test** (pytest-rerunfailures, `--reruns 1`). A test that fails and then passes is
  reported as a `flaky test` warning on the job.
- **Flaky tests are quarantined, not retried forever.** The CI doctor turns each `flaky test` warning into an
  issue titled `Flaky test: <test id>` (label `flaky`). While it is open, the `tests` and `gpu-tests` workflows skip that test
  on pull requests and pushes (`ORRUNFX_QUARANTINE`); the nightly run still runs it. Fix the cause, close the
  issue, and the test is back. Only warnings from runs of this repository's own branches count (a fork's PR
  writes its own annotations), and the tests that guard CI itself (`tests/cloud/`, `tests/components/`) are
  never quarantined. The watchdog's usual job times come from main's runs only.
- **No wall-clock asserts in PR tests.** Shared runners slow a job 2-5x at random. Speed limits go through
  `check_speed` / `assert_fast` (`tests/orrunfx_testing.py`): they fail on the nightly run
  (`ORRUNFX_STRICT_TIMING=1`, or `--nightly`) on machines that are ours alone (the PC, a dev machine), and only
  warn on pull requests and on GitHub's hosted runners (`RUNNER_ENVIRONMENT=github-hosted`), whose shared VMs
  missed gates by 1.5x on speed alone. `tests/cloud/test_ci_health.py`
  rejects a raw `assert time.time() - t < N`. A loop that waits for something with a deadline is fine.
- **CI Python is 3.12/3.13 only**, from setup-python or uv, never a machine's own Python (the PC has 3.14,
  where some dependencies have no wheels). apt installs retry three times (mirrors sometimes answer 403).
- **The CI doctor** (`.github/workflows/ci-doctor.yml`, `src/orrunfx/cloud/ci_doctor.py`) runs on GitHub's
  runners every 15 minutes, on every merge to main, and at the end of every `tests` run (its last job wakes
  the doctor). GitHub's cron never fired in this repo until December 2026, so the schedule alone can't be
  trusted. Each tick it:
  - cancels a run whose job is far past its usual time (2.5x its median, at least 20 minutes over) and re-runs
    it once;
  - re-runs once a run that failed for an outside reason: a lost runner, apt or download errors, a pod that did
    not start, a crash (exit 137/139/134). A test that is still red after pytest's own rerun is a real failure
    and is not retried;
  - opens the `flaky` issues above, and one more kind: a test that knocked **two or more different pull
    requests out of the merge queue** within 6 hours is shared breakage, not theirs (2026-12-16: one Windows
    fuzz timeout dropped five PRs in three hours). It gets a `flaky` issue naming the dropped PRs, so later
    candidates skip it (still run nightly); re-queue the dropped PRs and fix it under that one issue. Hangs
    count too: a worker killed while running a test ("crashed while running 'tests/...'") names that test;
  - moves GPU jobs off an Obelisk that runs nothing: a `gpu-tests`, `slang-render` (target `auto`), look or
    bench job queued for the `local-gpu` runner for 25 minutes while no job runs there (PC off, runner paused,
    power cut) is cancelled and re-run once; its pick step then starts a RunPod pod. `vk-viewport` and
    `slang-render` runs with target `obelisk` (name ends "(obelisk only)") keep waiting: they need Windows;
  - keeps one `CI broken on main` issue (label `ci-broken`) while **any** workflow's newest finished run on
    main is red: failing tests, a failed build or install step, or a workflow file so invalid it never started
    (it then shows up under its path instead of its name). The issue lists each red workflow and why, and is
    closed when all of them are green again;
  - starts `nightly.yml` when its hours are open and no run of it is going or done, so a schedule that doesn't
    fire can't silently skip the nightly tests. It never re-runs a nightly outside those hours;
  - once a day writes a short report (green first try, green after retry, failures by cause, stuck jobs,
    queue wait, PR run time, quarantined tests) to the `CI health` issue.
- **Nightly runs stay between 03:00 and 09:00 Pacific**, summer and winter (owner 2026-12-22: Arc uses the PC the
  rest of the day). `nightly.yml` (`src/orrunfx/cloud/nightly.py`) starts them all: the ones on GitHub's runners at
  once, the ones on Obelisk one after another while they still fit, most important first. At 08:50 it cancels what
  is still going. The nightly and Monday workflows have no `schedule` of their own, because GitHub starts cron
  lines here 5 to 10 hours late. A new nightly workflow goes on the lists in `nightly.py`, with its usual minutes
  if it needs Obelisk; the lists hold more than fits in six hours, and the run's log says what was left out.
- **A running check on main always finishes.** On a pull request a newer commit cancels the older run; on main
  only a run still *waiting* is replaced by the newer merge (one at a time per workflow). Cancelling running
  main runs at every merge left main with no finished `tests` or `gpu-tests` result for hours.
- **Workflow files are checked before they land** (`tests/cloud/test_workflow_runs.py`): every workflow has a
  name, and expressions only use contexts GitHub allows at that key (for example no `runner.temp` in a job's
  `env`; set it in a step through `$GITHUB_ENV` instead).
  Try it by hand: `GITHUB_TOKEN=... python -m orrunfx.cloud.ci_doctor tick --repo ArcNyteCreations/orrun-fx --dry-run`
  or `... report --hours 24`.

**GPU results on the commit.** `gpu-tests`, `slang-render` and `vk-viewport` post a commit status
`gpu / <check>` on the exact commit they tested (also a thread's branch or `checkout_ref`), saying the card,
driver and machine ("RTX 4090, driver 591.44, Windows (obelisk)"; `orrunfx.cloud.gpu_stamp`). A pull request
shows them beside its CPU checks, so a passed 4090 gate is seen instead of run again, and a result that differs
between cards is visible. They are plain statuses: merging never waits for them.

**One owner per shared failure.** When a failure is not caused by your own change (it fails on main or on
other PRs too), check the open `ci-broken` and `flaky` issues first. If one exists and is assigned, do not fix
it again in your PR: wait for it, or rebase once it lands. If none exists, open one, assign yourself, and fix
it in a small PR of its own.

## Extreme tests

"A buggy tool is a bad tool." Besides the unit, UI and gate tests, Orrastra has
eight kinds of extreme tests. The fast versions run on every pull request
(Windows and Linux); the heavy versions run every night on the RTX 4090.

| Kind | Where | Every PR | Nightly (4090) |
|---|---|---|---|
| Fuzzing: commands, MCP calls, damaged scene files, cache export, whole simulations | `tests/fuzz` | ~1,500 random cases | x100 cases, failures remembered between nights |
| Property tests: random editing sessions; undo/redo exact, save/load identical, graph sound | `tests/property` | 60 sessions x 40 steps | x100 |
| Physics sanity: free fall, momentum, energy, still water, extreme settings, determinism | `tests/physics` | yes | + CPU vs GPU agreement |
| Golden images: viewport render (exact) and simulated reference shots | `tests/golden` | yes | + GPU viewport |
| Huge scenes: 1k objects edited one at a time, undo memory | `tests/huge` | yes | 10k objects, 10k rigid bodies and 1M-30M particles on the GPU |
| Node editor at 50k nodes: pan, zoom, drag, click, open, edit against the brief's bars (`node_editor_bench.py`) | `tests/huge`, workflow `node-editor-scale` (hosted Windows/Linux warn, the PC's CPU runner fails a missed bar; the one-node edit bar only warns until the engine sends change lists) | when the editor changes | the 50k gate |
| Crash safety: hard-kill mid-save, mid-edit, mid-simulation; autosave recovery | `tests/crash` | 6 kills each | 40 kills each |
| Soak: hours of scene switching, simulating, undo, export, save/load; memory and speed watched | `tests/soak` | 20 s | 30 min CPU + 30 min GPU on the 4090 nightly; 2 h each on Sundays (UTC) |
| AI agent tester: Claude drives the engine through MCP looking for bugs | `tests/agent` | harness only | 40 turns (needs the `ANTHROPIC_API_KEY` secret) |

### Running them

```bash
pytest                          # everything fast, one process
pytest -n auto --dist loadgroup -m "not serial" && pytest -m serial
                                # the same, in parallel (what CI runs; about 2.5x faster on 4 cores)
pytest --nightly                # add the heavy tests
pytest --gpu                    # add CUDA tests (CPU vs GPU, GPU limits, GPU viewport)
ORRUNFX_FUZZ_SCALE=100 pytest tests/fuzz tests/property   # fuzz harder
ORRUNFX_SOAK_MINUTES=120 pytest tests/soak --nightly
python tests/agent/agent_tester.py --turns 40             # AI tester (ANTHROPIC_API_KEY or `ant auth login`)
```

### Mutation testing

`mutmut` (free, `pip install mutmut`) changes one small thing at a time in the
core input checks (`core/validate.py`) and the coupling scheduler, then runs
the tests. A change that no test notices ("survived") marks code the tests run
but do not really check. The `mutation` workflow runs it every night on GitHub's
runners and lists survivors in the run summary; it never blocks a PR. Locally:
`python -m mutmut run --max-children 4 && python -m mutmut results`. The first
run (December 2026) found that nothing checked error messages, bools passed as
numbers, the scheduler's exact step order and clock, or a typo in a parameter
kind (which used to check nothing and now raises). `tests/core/test_validate_edges.py`
and `tests/coupling/test_scheduler_edges.py` pin those down. Mutants that only drop
`strict=True` from a `zip` survive on purpose: the lengths are already checked.

### CPU and GPU agreement (tolerance policy)

A test that compares a kernel's output across devices, or against a numpy reference, uses
`assert_close(kind, actual, expected)` from `tests/orrunfx_testing.py` and names the kind of kernel instead of
picking its own numbers:

| kind | rtol | atol | for |
| --- | --- | --- | --- |
| `exact` | 0 | 0 | integer kernels, index and graph builds, sorts, counts, `repeatable` mode runs |
| `elementwise` | 1e-6 | 1e-6 | float32 per-element maths (CUDA fuses a*b+c into one FMA, has its own sqrt/exp) |
| `reduction` | 1e-4 | 1e-5 | sums, norms, dot products, atomics (the order of float additions differs) |
| `solver` | 0 | 1e-3 | a few steps of a sim that is not chaotic (rigid bodies): about a millimetre |

Chaotic sims (Water, smoke, cloth contact) diverge particle by particle, so compare what the shot
depends on (volume, water level, where bodies end up), as `tests/physics/test_cpu_gpu.py` does. To run one
test on every device, parametrise it with `devices()` and start it with `device = on_device(device)`: the
CUDA case is a `gpu` test that runs with `--gpu` and skips without CUDA
(`tests/physics/test_tolerance_policy.py` is the example). A flaky CUDA comparison is a wrong kind, not a
test to quarantine.

### The GPU job

The GPU job (4090 or a pod) runs the suite in parallel with `--gpu`, minus tests
marked `cpu_heavy`: slow tests pinned to `device="cpu"` that the CPU jobs already
run on every PR (the list is `_CPU_HEAVY` in `tests/conftest.py`). The full sound
gate on the GPU (~12 minutes on a pod) runs in the nightly step only. Each run
prints its 30 slowest tests; add a test to `_CPU_HEAVY` or mark it `nightly` when
it grows past a minute there.

A Hypothesis failure prints the shortest input that breaks the rule and a
`@reproduce_failure(...)` line that replays it exactly.

### Golden images

References live in `tests/golden/images/<platform>/`. The viewport render must
match pixel for pixel on the platform that made it. Simulated shots allow a
tiny fraction of pixels to differ (CPUs round floats slightly differently and
water is chaotic); moving a box by 1 cm already fails them. On a failure the new
render and a red diff image go to `tests/golden/_out/` (uploaded by CI). When a
change is intended:

```bash
pytest tests/golden --update-goldens
```

### The engine's contract (what the tests enforce)

* A command either works or raises `CommandError` with a readable reason. It
  never crashes, and a refused command changes nothing (no half edits, no
  undo step). An unexpected failure inside a command is reported as
  `InternalError`, the scene is put back exactly as it was, and the tests fail.
* MCP agents always see the reason a call was refused.
* No NaN or infinity can enter a scene, a saved file or a result. If a solver
  ever goes unstable, stepping stops with a clear error instead of handing out
  NaN.
* Saves are atomic: a crash or a kill mid-save keeps the previous file.
* With autosave on (`Engine.enable_autosave(path)`), every finished edit
  survives a crash; `Engine.recover(path)` brings the scene and cooked frame back.
  A scene whose recovery copy is over 512 KB (`AUTOSAVE_SYNC_BYTES`, thousands of objects) is written on the autosave
  thread instead, newest first, so edits never wait on the disk (`tests/crash/test_autosave_thread.py`).
  Killing the app and its bake mid-bake, then recovering, bakes on from the last checkpoint
  (`tests/crash/test_kill_app_mid_bake.py`, on the CPU and on CUDA in `gpu-tests`; docs/handoff/KILL_TEST.md).
* App tests (`tests/app`) play sims in the app's process and cook node geometry inline
  (`tests/app/conftest.py`), so they can look at the engine's sim and the overlays at once. The shipped defaults
  (a sim process, geometry on its own thread) run in tests marked `shipped_defaults`, tests/crash and the UI
  monkey test.
  The app turns autosave on for every session (`app/recovery.py`: one
  `session-<pid>.json` in `%LOCALAPPDATA%\Orrastra\autosave`, deleted on a clean
  exit together with the session's baked frames, unless a saved scene
  uses them (kept as `kept-*` in the same folder and brought back when it is opened); `ORRUNFX_AUTOSAVE=0` turns it off) and, after a crash, offers the newest
  leftover back on launch (`tests/app/test_recovery.py`). The autosave's scene carries
  the format header; one from another build is not offered.
* Undo restores exactly the previous scene; save then load is identical.
* No solver drifts over a long run (`tests/physics/test_long_run_drift.py`): a bouncing body never gains energy and a
  resting one doesn't creep (480 frames), a dam break keeps its particles and volume and never gains energy, gas
  keeps its mass in a still closed box, a hanging strap loses energy, settles and doesn't stretch. Rising hot
  smoke keeps its mass to 1e-4 with conservative advection (every smoke domain's); the
  MacCormack advection of the Gas Step node is not conservative (at 5 cm voxels the total dips to about 64% before recovering), so its
  test only bounds the drift.
* Index arrays for Warp are cast with `orrunfx.core.limits.index32`, which refuses an index or a
  length past int32 instead of wrapping (`tests/core/test_limits.py` rejects raw `.astype(np.int32)` casts of
  mesh indices).
* Engine code never imports the Qt app (`tests/test_layering.py`).

### What these tests found and fixed (December 2026)

* ~15 inputs that crashed commands instead of being refused (wrong types,
  lists where names go, `inf` positions, empty tank corners, bad devices and
  seeds, preset options, node layouts) and fields that could be set to
  nonsense (`solver`), coupling of unknown solvers or a solver to itself.
* Loading a damaged or hand-edited scene file could crash or load invalid data.
* Saving was not atomic: killing the app mid-save destroyed the scene file.
* MCP agents only saw "Error executing tool" instead of the reason.
* Cache export wrote invalid USD for some names (non-ASCII, or two names that
  clean up the same).
* Very light or tiny boxes in water, very dense water and 1 fps exploded or
  went NaN (lagged coupling ignored the fluid's added mass; impacts treated the
  box as infinitely heavy; long frames broke the fluid's stability limit).
  Sideways or zero gravity froze the fluid. Overlapping light boxes spun up to NaN.
* Editing big scenes slowed down quadratically and the undo history would
  have used gigabytes at 10k objects; now ~200 KB per step and ~4x faster.

**A test that kills the GPU context** (`tests/orrunfx_gpu_guard.py`). An illegal memory access in one kernel (CUDA
error 700) breaks CUDA for the whole process, so later tests fail with "Failed to allocate 12 bytes". The guard checks
the context after every test: the one that broke it fails by name, and xdist starts a new worker for the rest.
