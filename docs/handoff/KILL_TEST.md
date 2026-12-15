# Kill test (pre-release gate, PRE_RELEASE.md 2.2): automated

What it proves: when the app **and** its simulation process die mid-bake (a power cut, a driver reset, a crash),
the next launch offers the scene back, and baking again carries on from the bake's last checkpoint instead of
frame 1. Nobody runs it by hand (owner, Dec 14): every step below is a test in CI.

| Check | Test | Where it runs |
| --- | --- | --- |
| Kill the app and its bake process mid-bake; the next launch recovers the scene; Bake carries on from the checkpoint and bakes every frame | `tests/crash/test_kill_app_mid_bake.py` `[cpu]` and `[cuda:0]` | CPU: Linux and Windows full runs (every merge and nightly). CUDA: `gpu-tests` on the 4090 (every merge and nightly) |
| Killed while saving: the file is never damaged | `tests/crash/test_crash_safety.py` | every full run |
| Sim crash while playing: red toast with a log path, play carries on from the checkpoint | `tests/crash/test_play_process.py::test_a_crash_in_play_is_reported_and_play_carries_on`, `tests/crash/test_livesim.py` | every full run, and CUDA in `gpu-tests` |
| Sim crash while baking: the app stays up, baking again carries on | `tests/crash/test_bake.py::test_a_crash_in_the_bake_leaves_the_app_up_and_baking_again_carries_on` | every full run |
| Cancel (Esc) stops the bake; Bake again carries on | `tests/crash/test_bake.py::test_cancel_stops_the_bake_and_baking_again_carries_on` | every full run |
| The UI never waits on a bake or cook (B16) | `tests/stress/test_ui_monkey.py::test_rearranging_panels_while_playing_and_cooking`, `ui-stress.yml` | every merge and nightly |
| The installed app starts and self-tests | `windows-app.yml` (build, install and self-test) | every merge |

The CUDA case loads the same preset on `cuda:0` (`ORRUNFX_KILL_DEVICE`, `tests/crash/app_bake_worker.py`). The
release job only tags a commit whose full runs (`tests`, `gpu-tests`, `ui-stress`) passed on it
(`python -m orrunfx.cloud.full_runs`), so the kill test is green on the candidate by construction.

**Done for PRE_RELEASE 2.2** when `test_kill_the_app_and_its_bake_then_recover_and_bake_on[cuda:0]` passed in a
`gpu-tests` run on the candidate commit. A failure opens the `ci-broken` issue through the CI doctor like any
other red main run.
