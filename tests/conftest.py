# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test setup: heavy-test switches and Hypothesis profiles.

Fast tests run on every PR. Heavy ones are marked and skipped unless asked for:

    pytest --nightly          # soak, huge-scene, long fuzz, AI agent (nightly on the 4090)
    pytest --gpu              # CUDA-only tests (CPU vs GPU agreement, GPU limits)
    pytest --update-goldens   # accept the current renders as the new golden images

Or set ORRUNFX_NIGHTLY=1 / ORRUNFX_GPU=1. ORRUNFX_FUZZ_SCALE multiplies the
number of Hypothesis examples (nightly uses 100).
"""

from __future__ import annotations

import os

import pytest

# every graph edit checks that it changed no node it shares with the live scene (core/commands.py _edit)
# (not on nightly runs, whose speed limits are strict: the check dumps the whole graph several times per edit)
if not any(os.environ.get(v, "") not in ("", "0") for v in ("ORRUNFX_STRICT_TIMING", "ORRUNFX_NIGHTLY")):
    os.environ.setdefault("ORRUNFX_CHECK_FORKS", "1")
# a worker result delivered off the GUI thread raises instead of touching widgets from a worker (app/ui_results.py)
os.environ.setdefault("ORRUNFX_CHECK_THREADS", "1")
# the numpy twins of the compiled core may run in tests (they are its reference); worker processes a test starts
# inherit this, since they do not import pytest (orrunfx.core.native.twins_allowed)
os.environ.setdefault("ORRUNFX_ALLOW_TWINS", "1")

# the nightly sim-kernels run: every Warp module the tests load is also compiled ahead of time for the installer
# (core/gpu_kernels.py), one folder per xdist worker, merged afterwards
if os.environ.get("ORRUNFX_RECORD_KERNELS"):
    from orrunfx.core import gpu_kernels as _gk

    _gk.record(os.path.join(os.environ["ORRUNFX_RECORD_KERNELS"], os.environ.get("PYTEST_XDIST_WORKER", "main")))

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # a job that installs only what its own tests need (e.g. the Blender render job)
    settings = None

if settings is not None:
    settings.register_profile(
        "orrunfx",
        deadline=None,  # first calls JIT-compile Warp kernels
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.function_scoped_fixture],
        print_blob=True,  # failures print a blob that replays them exactly
    )
    if os.environ.get("ORRUNFX_HYPOTHESIS_DB"):  # nightly: remember failing examples between runs
        from hypothesis.database import DirectoryBasedExampleDatabase

        settings.register_profile("orrunfx-db", settings.get_profile("orrunfx"),
                                  database=DirectoryBasedExampleDatabase(os.environ["ORRUNFX_HYPOTHESIS_DB"]))
        settings.load_profile("orrunfx-db")
    else:
        settings.load_profile("orrunfx")


@pytest.fixture(scope="session")
def vulkan():
    """The sims' Vulkan device, or a skip where there is none (a hosted Windows runner has no lavapipe). It is the
    process's one device (sim_device): each device made keeps about 175 MB until the process ends (issue 680)."""
    pytest.importorskip("slangpy")
    from orrunfx.simkit import device

    try:
        return device.sim_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


@pytest.fixture(scope="session")
def gas_runner(vulkan):
    """One gas engine runner for small solvers to share: each one made builds every gas kernel (10 s on a processor)."""
    from orrunfx.gas.vk import Runner

    r = Runner(vulkan)
    yield r
    r.close()


def pytest_addoption(parser):
    parser.addoption("--nightly", action="store_true", help="run heavy nightly tests (soak, huge scenes, agent)")
    parser.addoption("--gpu", action="store_true", help="run CUDA-only tests")
    parser.addoption("--update-goldens", action="store_true", help="rewrite golden images from this run")


def _on(config, opt: str, env: str) -> bool:
    return config.getoption(opt) or os.environ.get(env, "") not in ("", "0")


def pytest_configure(config):
    from orrunfx_tier import TierPlugin  # PR tier and main's durations map (orrunfx.cloud.pr_tier)
    config.pluginmanager.register(TierPlugin(), "orrunfx-tier")
    import orrunfx_trail  # ORRUNFX_TEST_TRAIL: which test each process was in when it died

    orrunfx_trail.register(config)
    from orrunfx_memory import MemoryPlugin  # each test file hands back the memory it took

    config.pluginmanager.register(MemoryPlugin(), "orrunfx-memory")
    # The memory guard stops a bake or play early, without an error, when the machine is short of RAM, and several test
    # workers on one 16 GB runner make it so (issue 655). Tests of the guard pass their own limits.
    os.environ.setdefault("ORRUNFX_RAM_RESERVE_GB", "0")
    from orrunfx_gpu_guard import GpuGuard  # a test that kills the CUDA context fails alone, by name

    config.pluginmanager.register(GpuGuard(), "orrunfx-gpu-guard")
    if _on(config, "--nightly", "ORRUNFX_NIGHTLY"):
        os.environ["ORRUNFX_STRICT_TIMING"] = "1"  # speed limits fail only nightly (orrunfx_testing.check_speed)


# Quarantine: CI passes the ids of tests with an open `flaky` issue (orrunfx.cloud.ci_doctor). They are skipped
# on pull requests so a flaky test cannot block unrelated work, and still run nightly until the issue is closed.
# The tests that guard CI itself are never skipped, whoever filed the issue (review 2026-12-13, SEC-1; the same
# list as orrunfx.cloud.ci_doctor.NEVER_QUARANTINE).
_NEVER_QUARANTINE = ("tests/cloud/", "tests/components/")
_QUARANTINE = {t.strip() for t in os.environ.get("ORRUNFX_QUARANTINE", "").splitlines()
               if t.strip() and not t.strip().startswith(_NEVER_QUARANTINE)}

# Flaky tests: CI reruns a failed test once (pytest-rerunfailures, --reruns 1). One that fails and then passes
# is reported as a GitHub warning titled "flaky test"; the CI doctor turns it into an issue (= quarantine).
_RERUN: dict[str, str] = {}  # nodeid -> the end of its first failure, printed beside it (the rerun hides it)
_FLAKY: set[str] = set()


def pytest_runtest_logreport(report):
    if report.outcome == "rerun":
        text = getattr(report, "longreprtext", "") or ""
        _RERUN[report.nodeid] = "\n".join(text.strip().splitlines()[-12:])
    elif report.when == "call" and report.passed and report.nodeid in _RERUN:
        _FLAKY.add(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    if not _FLAKY:
        return
    terminalreporter.section("flaky tests (failed, then passed on their rerun)")
    for nodeid in sorted(_FLAKY):
        terminalreporter.write_line(nodeid)
        for line in _RERUN.get(nodeid, "").splitlines():  # why it failed the first time: triage needs this
            terminalreporter.write_line(f"    {line}")
        if os.environ.get("GITHUB_ACTIONS"):
            msg = nodeid.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            terminalreporter.write_line(f"::warning title=flaky test::{msg}")


_ONE_WORKER_MODULES = {"test_cloth_gate.py", "test_fluid_tank_gate.py", "test_pod_crash_gate.py",
                       "test_modeling_modes.py", "test_sculpt_mode.py", "test_paint_mode.py", "test_scan_skin.py",
                       "test_rig_ui.py", "test_rig_mocap_ui.py"}
# The same, where only the tests that use this module fixture need its worker; the module's other slow tests run beside
# them (test_body_look's two own bakes waited for its shared one: 21 minutes on one worker, 2026-12-25).
_ONE_WORKER_FIXTURES = {"test_body_look.py": "baked", "test_person_skin.py": "baked", "test_import_skin_detail.py": "baked",
                        "test_dressing.py": "people"}

# Slow tests that run only on the CPU (device="cpu"). The CPU CI jobs run them on every PR; the GPU job
# deselects them (-m "not cpu_heavy") so its time goes to tests that touch CUDA.
_CPU_HEAVY = (
    "tests/coupling/test_cloth_gate.py::",
    "tests/coupling/test_fluid_tank_gate.py::test_gate_check",
    "tests/coupling/test_fluid_tank_gate.py::test_repeatable[cpu]",
    "tests/coupling/test_pod_crash_gate.py::test_hull_and_liquid_pass",
    "tests/coupling/test_pod_crash_gate.py::test_dust_and_fire_in_the_crash",
    "tests/coupling/test_pod_crash_gate.py::test_the_canopy_shatters_into_glued_shards",
    "tests/solvers/test_cloth_vbd.py::test_heavy_buckle_loads_its_strap",
    "tests/solvers/test_cloth_vbd.py::test_heavy_buckle_hangs_and_stays_pinned",
    "tests/solvers/test_cloth_vbd.py::test_reaction_forces_carry_the_cloth_weight",
    "tests/solvers/test_cloth_vbd.py::test_bending_stiffness_holds_a_cantilever",
    "tests/fuzz/test_fuzz_cloth.py::",
    "tests/audio/modal/test_phase2.py::test_dragging_makes_sound_only_while_it_slides",
    "tests/audio/foley/test_foley.py::test_ten_thousand_events_render_quickly",
)


# The slowest Linux CPU tests (--durations, December 2026), beyond _CPU_HEAVY: their modules run first.
_SLOW_FIRST = (
    "tests/destruction/test_metal_sheet.py::",
    "tests/destruction/test_destruction_gate.py::",
    "tests/core/test_checkpoint.py::",
    "tests/hair/test_hair_cloth.py::",
    "tests/destruction/test_field_shells.py::",
    "tests/cloth/test_lacing.py::",
    "tests/fuzz/test_fuzz_mcp.py::",
)


def pytest_collection_modifyitems(config, items):
    nightly = _on(config, "--nightly", "ORRUNFX_NIGHTLY")
    gpu = _on(config, "--gpu", "ORRUNFX_GPU")
    for item in items:
        if "nightly" in item.keywords and not nightly:
            item.add_marker(pytest.mark.skip(reason="heavy test: run with --nightly"))
        if item.nodeid in _QUARANTINE and not nightly:
            item.add_marker(pytest.mark.skip(reason="quarantined as flaky (open `flaky` issue); runs nightly"))
        if "gpu" in item.keywords and not gpu:
            item.add_marker(pytest.mark.skip(reason="CUDA test: run with --gpu"))
        if item.nodeid.startswith(_CPU_HEAVY):
            item.add_marker(pytest.mark.cpu_heavy)
        if "zozo" in item.keywords:
            # ZOZO runs one simulation per machine at a time: under pytest-xdist (-n auto --dist loadgroup)
            # all ZOZO tests go to the same worker, so they never run side by side
            item.add_marker(pytest.mark.xdist_group("zozo"))
        elif "nedo" in item.keywords:
            # each NeDO run starts its own PyTorch process with a CUDA context: one worker runs them, one at a time
            item.add_marker(pytest.mark.xdist_group("nedo"))
        elif item.path.name in _ONE_WORKER_MODULES:
            # these modules share one expensive module fixture (a whole gate or app run, 25-190 s); spread over
            # workers, every worker ran it again, so keep each module on one worker
            item.add_marker(pytest.mark.xdist_group(item.path.stem))
        elif _ONE_WORKER_FIXTURES.get(item.path.name) in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.xdist_group(item.path.stem))
    # Longest work first: xdist hands out work in collection order, so a 4-minute gate collected last ran alone
    # at the end while the other workers sat idle (December 2026: 84% -> 97% took 10-16 minutes). Whole
    # modules move, in their own order, so module fixtures are still built once.
    heavy = {item.path for item in items
             if item.path.name in _ONE_WORKER_MODULES or item.path.name in _ONE_WORKER_FIXTURES or item.nodeid.startswith(_CPU_HEAVY + _SLOW_FIRST)}
    items.sort(key=lambda item: 0 if item.path in heavy else 1)


@pytest.fixture(autouse=True, scope="session")
def _private_asset_library(tmp_path_factory):
    """Assets saved by tests (create_asset saves to the library) go to a temporary folder, never the asset
    library in the real home folder of the machine running the tests (the PC runners use Tora's)."""
    if not os.environ.get("ORRUNFX_ASSET_DIR"):
        os.environ["ORRUNFX_ASSET_DIR"] = str(tmp_path_factory.mktemp("asset-library"))
    if not os.environ.get("ORRUNFX_LIBRARY_DIR"):  # the Library (orrunfx.library)
        os.environ["ORRUNFX_LIBRARY_DIR"] = str(tmp_path_factory.mktemp("library"))
    # the disk node cache: never the real user cache folder, and off unless a run asks for it
    # (ORRUNFX_NODE_CACHE=1 runs the whole suite through it), so cooked/reused stay as each test expects
    if not os.environ.get("ORRUNFX_NODE_CACHE_DIR"):
        os.environ["ORRUNFX_NODE_CACHE_DIR"] = str(tmp_path_factory.mktemp("node-cache"))
    os.environ.setdefault("ORRUNFX_NODE_CACHE", "0")
    if not os.environ.get("ORRUNFX_SPILL_DIR"):  # spill files are nameless, but keep them off the user's disk
        os.environ["ORRUNFX_SPILL_DIR"] = str(tmp_path_factory.mktemp("spill"))
    if not os.environ.get("ORRUNFX_LOD_CACHE_DIR"):  # streamed LOD kept across runs: never the user's cache
        os.environ["ORRUNFX_LOD_CACHE_DIR"] = str(tmp_path_factory.mktemp("lod-cache"))
    if not os.environ.get("ORRUNFX_BAKE_DIR"):  # Bake nodes' frames (core/zones.py): never the user's cache
        os.environ["ORRUNFX_BAKE_DIR"] = str(tmp_path_factory.mktemp("bakes"))
    yield
