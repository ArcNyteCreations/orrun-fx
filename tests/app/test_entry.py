# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's entry point: command line, scene files and the self-test the installer CI runs."""

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import __main__ as M  # noqa: E402
from orrunfx.app.__main__ import main, parse  # noqa: E402
from orrunfx.folders import app_dir  # noqa: E402


def test_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("Orrastra ")


def test_parse_scene_argument():
    assert parse([r"C:\shots\pod.orrun"]).scene == r"C:\shots\pod.orrun"
    assert parse([]).scene is None


@pytest.fixture
def no_installed_components(tmp_path, monkeypatch):
    """The self-test as on a fresh machine: what this PC installed in its own components folder stays out."""
    monkeypatch.setenv("ORRUNFX_COMPONENTS_HOME", str(tmp_path / "components"))
    monkeypatch.setenv("ORRUNFX_BUNDLED_COMPONENTS", str(tmp_path / "bundled"))


def test_self_test_passes_and_reports(tmp_path, no_installed_components, vulkan):  # the four objects: three need it
    report = tmp_path / "report.json"
    assert main(["--self-test", str(report)]) == 0
    r = json.loads(report.read_text(encoding="utf-8"))
    assert r["ok"] and set(r["checks"]) == {"components", "warp", "native_core", "voice_fx", "simulate", "simulate_gpu",
                                        "character", "simkit", "render", "window", "self_contained"}
    assert r["checks"]["simulate"]["result"] == {"frame": 2, "objects": 4}
    assert r["checks"]["window"]["result"]["nodes"] == 0  # a fresh window has an empty graph
    pc = r["checks"]["window"]["result"]["pc_checks"]  # the start screen's lines; the clean-machine test reads them
    assert pc and all(state in ("ok", "warn", "bad") and text for state, text in pc)
    if not r["checks"]["warp"]["result"]["cuda"]:
        assert any("No CUDA GPU. You can carry on" in text for _, text in pc)
    assert r["checks"]["voice_fx"]["result"]["isolated"]  # Warp is loaded here, so voice FX ran in its own process
    assert r["checks"]["self_contained"]["result"] == {"skipped": "not the installed app"}
    # pictures through render_picture (the installer CI needs this on the bundled lavapipe, with no GPU)
    w, pic = r["checks"]["window"]["result"], r["checks"]["render"]["result"]
    if w["graphics"]["kind"] != "none" and "skipped" not in pic:
        assert pic["iou"] >= 0.85 and pic["sunlit"] > pic["shaded"], pic
        assert w["viewport"] == "VulkanViewport"


def test_self_test_reports_failures(tmp_path, monkeypatch, vulkan):
    import orrunfx.core.commands as C

    monkeypatch.setattr(C.Engine, "step", lambda *a, **k: 1 / 0)
    report = tmp_path / "report.json"
    assert main(["--self-test", str(report)]) == 1
    r = json.loads(report.read_text(encoding="utf-8"))
    assert not r["ok"] and "ZeroDivisionError" in r["checks"]["simulate"]["error"]


def test_open_a_scene_file(tmp_path):

    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1, device="cpu")
    path = tmp_path / "shot.orrun"
    e.save_scene(str(path))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.open_path(str(path))
    wait_until(lambda: not (w.pending or w.busy), 120, pump=app.processEvents, what="the scene never finished opening")
    assert w.engine.scene.object_names() == ["water"]
    w.close()


def test_a_scene_an_agent_opens_is_drawn_and_saved_to_its_own_file(tmp_path):
    """An agent's load_scene left the last scene's frames, and the new one undrawn until Play (Obelisk, 2026-12-28)."""
    from concurrent.futures import Future

    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1, device="cpu")
    paths = [tmp_path / "first.orrun", tmp_path / "second.orrun"]
    for p in paths:
        e.save_scene(str(p))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.open_path(str(paths[0]))
    wait_until(lambda: not (w.pending or w.busy) and 0 in w.frames, 120, pump=app.processEvents)
    old = w.frames[0]
    w.agentCommand.emit("load_scene", {"path": str(paths[1])}, Future())
    wait_until(lambda: w.scene_path == str(paths[1]), 120, pump=app.processEvents, what="the window never followed the agent")
    wait_until(lambda: not (w.pending or w.busy) and w.frames.get(0) is not None and w.frames[0] is not old, 120, pump=app.processEvents,
               what="the opened scene was never drawn")
    w.close()


def test_a_cancelled_opening_leaves_the_name_of_the_scene_that_stays(tmp_path):
    """Cancel while B opens: the window holds A again, and Ctrl+S must write A's file and not B's."""
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.scene_path = a = str(tmp_path / "a.orrun")
    bad = tmp_path / "b.orrun"
    bad.write_text("not a scene")
    w.open_path(str(bad))
    assert w.scene_path == str(bad)
    wait_until(lambda: not (w.pending or w.busy), 120, pump=app.processEvents)
    assert w.scene_path == a and not w._opened_from
    w.open_path(str(bad))  # and one opened before the first has failed
    w.new_scene()
    wait_until(lambda: not (w.pending or w.busy), 120, pump=app.processEvents)
    assert w.scene_path is None and not w._opened_from
    w.close()


def test_an_agents_opening_does_not_name_the_scene_the_artist_opens_after_it(tmp_path):
    """The artist opens B while an agent's opening of C runs: Ctrl+S must write B over B, and C over C when B can't be opened."""
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    good, bad, agents = (str(tmp_path / f"{n}.orrun") for n in ("good", "bad", "agents"))
    w.engine.save_scene(good)
    (tmp_path / "bad.orrun").write_text("not a scene")
    for path, at_end in ((good, good), (bad, agents)):
        w.open_path(path)
        w._on_agent_opened(agents)
        assert w.scene_path == path
        wait_until(lambda: not (w.pending or w.busy), 120, pump=app.processEvents)
        assert w.scene_path == at_end and not w._opened_from
    w.close()


def test_windowed_exe_without_streams_logs_to_a_file(tmp_path, monkeypatch):
    """A windowed orrunfx.exe has no stdout or stderr; Warp writes to them while it starts."""
    import sys

    from orrunfx.app import __main__ as M

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    M.ensure_streams()
    print("hello from the app")
    sys.stdout.flush()
    assert sys.stdout is sys.stderr
    assert "hello from the app" in (app_dir(tmp_path) / "orrunfx.log").read_text(encoding="utf-8")


def test_without_the_compiled_core_the_app_says_so_and_closes(monkeypatch, capsys):
    from orrunfx.app.stage import dialogs
    from orrunfx.core import native

    said = []
    monkeypatch.setattr(dialogs, "tell", lambda parent, title, text, **k: said.append(text))
    assert M.compiled_core_works() and not said
    monkeypatch.setattr(native, "_core", None)
    assert main([]) == 1
    assert len(said) == 1 and "compiled core is missing" in said[0]
    assert "orrunfx_core" in capsys.readouterr().err


@pytest.mark.gpu
def test_self_test_on_the_gpu_names_it_and_simulates_there(tmp_path, no_installed_components):
    """The GPU half of the clean-machine test (docs/handoff/CLEAN_MACHINE_TEST.md), on the 4090 runner: the start
    screen names the GPU, the two frames run on CUDA, and voice FX still runs in its own process."""
    import warp as wp

    report = tmp_path / "report.json"
    assert main(["--self-test", str(report)]) == 0
    r = json.loads(report.read_text(encoding="utf-8"))
    assert r["checks"]["warp"]["result"]["cuda"], "no CUDA device seen"
    name = wp.get_cuda_device(0).name
    assert ["ok", f"GPU: {name}"] in r["checks"]["window"]["result"]["pc_checks"]
    assert r["checks"]["simulate_gpu"]["result"]["frame"] == 2
    assert str(r["checks"]["simulate_gpu"]["result"]["device"]).startswith("cuda")
    assert r["checks"]["voice_fx"]["result"]["isolated"]
