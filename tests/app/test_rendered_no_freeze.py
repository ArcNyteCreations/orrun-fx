# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendered never freezes the window (docs/plans/rendered-no-freeze.md; owner 2026-12-19: clicking Rendered on
"Floating boxes" froze the window for minutes on a shared 4090).

The scene is prepared on a worker thread while the view draws Solid's look with a status line; Esc cancels; a GPU
without room or a renderer that fails says why instead of trying; frames are paced on the GPU's progress; the film
preview's pipe and close never block; and a stuck window writes its stacks to stall.log."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import assert_fast, wait_until  # noqa: E402
from orrunfx_windows import pool  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# -- GPU memory check ------------------------------------------------------------------------------------------------
def test_free_vram_reads_nvidia_smi(monkeypatch):
    from orrunfx.app.vk import rendered as RD

    out = "NVIDIA GeForce RTX 4090, 1200, 24564\nNVIDIA GeForce RTX 4080, 9000, 16376\n"
    monkeypatch.setattr("shutil.which", lambda name: "/x/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert RD.free_vram_mb("NVIDIA GeForce RTX 4090") == (1200.0, 24564.0)
    assert RD.free_vram_mb("NVIDIA GeForce RTX 4080") == (9000.0, 16376.0)
    assert RD.free_vram_mb(None) is None  # two GPUs, no name: unknown, no check
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out.splitlines()[0], ""))
    assert RD.free_vram_mb(None) == (1200.0, 24564.0)
    assert RD.free_vram_mb("AMD Radeon RX 7900 XTX") is None  # a full card beside the one in use stops nothing
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert RD.free_vram_mb("anything") is None  # no NVIDIA tool: no check


def test_vram_shortfall_says_how_much_is_free(monkeypatch):
    from types import SimpleNamespace

    from orrunfx.app.vk import rendered as RD

    sc = SimpleNamespace(fields=[SimpleNamespace(bricks=np.zeros(64 << 20, np.uint8))], meshes=[])
    assert RD.scene_bytes(sc) == 64 << 20
    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: (600.0, 24564.0))
    why = RD.vram_shortfall(sc, 1920, 1080)
    assert why and "0.6 of 24.0 GB is free" in why and "other programs" in why
    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: (20000.0, 24564.0))
    assert RD.vram_shortfall(sc, 1920, 1080) is None
    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: None)
    assert RD.vram_shortfall(sc, 1920, 1080) is None  # unknown: try
    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: (1.0, 24564.0))
    monkeypatch.setenv("ORRUNFX_RENDERED_VRAM_CHECK", "0")
    assert RD.vram_shortfall(sc, 1920, 1080) is None


# -- frame pacing ----------------------------------------------------------------------------------------------------
def test_frames_wait_for_the_gpu_without_blocking(app, monkeypatch):
    """A frame is recorded only once the last one's GPU work finished; meanwhile the tick asks again later."""
    from orrunfx.app.vk.surface import VkSurfaceWidget

    class Dev:
        done = False

        def is_submit_finished(self, sid):
            return self.done

    shown = []
    w = VkSurfaceWidget()
    w.resize(64, 48)
    w.show()
    monkeypatch.setattr(w, "_show_frame", lambda: shown.append(1))
    w._dev, w._inflight = Dev(), 7
    w._frame_tick()
    assert shown == [] and w.paced == 1 and w._pending  # put off, and asked again
    w._dev.done = True
    wait_until(lambda: shown, 5, pump=app.processEvents)
    assert w._inflight is None
    w._dev = None  # nothing real to drop
    w.close()


# -- film preview pipe -------------------------------------------------------------------------------------------------
def test_film_preview_never_blocks_its_caller(monkeypatch):
    """A worker that never reads (still starting, or hung): a big scene, a new scene and close all return at once,
    and the worker is killed after the close wait."""
    pytest.importorskip("orrunrender")
    from orrunrender.slang import film_preview as FP

    monkeypatch.setattr(FP, "CLOSE_WAIT_S", 0.5)
    big = SimpleNamespace(meshes=[], bricks=np.zeros(32 << 20, np.uint8))  # far more than a pipe holds
    t0 = time.perf_counter()
    fp = FP.FilmPreview(big, command=[sys.executable, "-c", "import time; time.sleep(120)"])
    fp.set_scene(big)
    p = fp._proc
    fp.close()
    assert_fast(time.perf_counter() - t0, 2.0, "a film preview with a worker that never reads")
    wait_until(lambda: p.poll() is not None, 10)


def test_the_preview_worker_loads_libraries_while_it_waits_for_jobs():
    """Glare loads scipy in the film preview's worker, whose other thread is reading the job pipe. On Windows that load
    waited for the read, so a scene with glare never got its finished picture (MoonHome, 2026-12-24)."""
    renderer = pytest.importorskip("orrunrender")
    # the renderer may be here only because another test put it on this process's path (test_blender_night)
    path = [str(Path(renderer.__file__).parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])]
    code = """if 1:
        import sys, threading
        from orrunrender.slang.film_preview import private_stdin
        fin = private_stdin()
        got = []
        t = threading.Thread(target=lambda: got.append(fin.read(4)), daemon=True)
        t.start()
        t.join(0.5)  # reading: nothing is sent yet
        assert t.is_alive() and "scipy.fft" not in sys.modules
        import numpy as np
        from orrunrender import glare
        glare.apply(np.ones((8, 8, 3), np.float32), glare.Glare(0.1, 0.02))
        print("loaded", flush=True)
        t.join(30)
        print(got, flush=True)
    """
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(path)})
    lines: list[str] = []
    reader = threading.Thread(target=lambda: lines.extend(iter(p.stdout.readline, "")), daemon=True)
    reader.start()
    try:
        wait_until(lambda: lines or p.poll() is not None, 90)
        assert lines[:1] == ["loaded\n"]
        p.stdin.write("job!")
        p.stdin.flush()
        reader.join(30)
        assert lines[1:] == ["[b'job!']\n"]  # the jobs still arrive
    finally:
        p.kill()
        p.wait()


# -- the stall log -----------------------------------------------------------------------------------------------------
def test_a_stuck_window_writes_its_stacks(app, tmp_path):
    from orrunfx.app.stall_log import StallLog

    log = StallLog(tmp_path, 0.3)
    try:
        time.sleep(1.0)  # the window's thread stuck
        wait_until(lambda: log.stalls >= 1, 10, pump=app.processEvents)
    finally:
        log.stop()
    text = (tmp_path / "stall.log").read_text(encoding="utf-8")
    assert "Timeout" in text and "test_a_stuck_window_writes_its_stacks" in text
    assert "the window answered again" in text


def test_a_window_that_answered_never_signs_anothers_stall(app, tmp_path):
    """Two open apps write to one stall.log: the one that kept answering must not say it was the one stuck."""
    from orrunfx.app.stall_log import StallLog

    log = StallLog(tmp_path, 30.0)
    try:
        with open(tmp_path / "stall.log", "a", encoding="utf-8") as other:
            other.write("Timeout (0:00:20)!\n")
        log._beat()
        assert log.stalls == 0
    finally:
        log.stop()
    assert "answered again" not in (tmp_path / "stall.log").read_text(encoding="utf-8")


def test_stall_log_off(monkeypatch, tmp_path, app):
    from orrunfx.app import stall_log

    monkeypatch.setenv("ORRUNFX_STALL_S", "0")
    assert stall_log.install(None, tmp_path) is None


# -- Rendered in the Vulkan view (lavapipe in CI) ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def vk_app(app):
    pytest.importorskip("slangpy")
    pytest.importorskip("orrunrender")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    from orrunfx.app import view_modes as VM
    from orrunfx.app.vk.rendered import register

    before = VM.renderer()
    VM.register_renderer(None)
    assert register()
    yield app
    VM.register_renderer(before)


def _tank_view(size=(64, 48)):
    """'Floating boxes' with a pool of water shown, in Solid."""
    from orrunfx.app.vk.viewport import VulkanViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = VulkanViewport()
    vp.resize(*size)
    vp.show()
    scene = fluid_tank_gate()
    vp.set_scene(scene)
    vp.set_snapshot(Snapshot(0, 0.0, **pool(scene)))
    vp.set_shading("solid")
    return vp


class Heartbeat:
    """Ticks every 20 ms on the window's thread; ``gap`` is the longest time it went without a tick."""

    def __init__(self):
        self.t = [time.perf_counter()]
        self.timer = QTimer()
        self.timer.setInterval(20)
        self.timer.timeout.connect(lambda: self.t.append(time.perf_counter()))
        self.timer.start()

    @property
    def gap(self) -> float:
        return float(np.diff(self.t).max()) if len(self.t) > 1 else 0.0


def test_entering_rendered_prepares_the_shot_off_the_window_thread(vk_app, monkeypatch):
    """Clicking Rendered on the tank returns at once; while the whole shot (boxes, liquid surface) is built on a
    worker thread the window keeps answering and the view says so; then one renderer is made (not two) and the
    view path-traces."""
    from orrunfx.app.vk import rendered as RD

    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: None)
    built = []
    beat: list = []  # the heartbeat, made once Rendered is chosen
    ticked = []  # heartbeat ticks while each build ran: none if the build blocked the window's thread
    real_build = RD.RenderedView._make

    def slow_make(self, build, width, height, **kw):
        n0 = len(beat[0].t) if beat else 0
        out = real_build(self, build, width, height, **kw)
        time.sleep(0.5)  # a slow build (a big liquid, a busy machine): the window must not wait for it
        ticked.append((len(beat[0].t) if beat else 0) - n0)
        built.append(out)
        return out

    monkeypatch.setattr(RD.RenderedView, "_make", slow_make)
    vp = _tank_view()
    vp.render_to_image(64, 48)  # Solid drawn once (programs compiled)
    t0 = time.perf_counter()
    vp.set_shading("rendered")
    assert_fast(time.perf_counter() - t0, 0.5, "choosing Rendered")  # the click returns at once
    beat.append(Heartbeat())
    wait_until(lambda: vp._rendered is not None and (vp._rendered.preparing or vp._rendered.sv is not None), 60,
               pump=vk_app.processEvents)
    assert vp.rendered_status() is None or "Preparing Rendered view" in vp.rendered_status()
    wait_until(lambda: vp._rendered.prepared >= 1, 600, pump=vk_app.processEvents)
    prep_gap = beat[0].gap
    beat[0].timer.stop()
    assert ticked and ticked[0] > 3, "the window's thread did not answer while the scene was built"
    assert_fast(prep_gap, 0.4, "the longest stop of the window while the scene was built")
    wait_until(lambda: vp._rendered.sv is not None, 600, pump=vk_app.processEvents)
    rv = vp._rendered
    assert rv.status is None and rv.prepared == 1 and len(built) == 1  # one build: the whole shot only
    sc = built[0][0]
    assert len(sc.meshes) >= 4 and sc.fields  # the boxes, the floor and the liquid's surface
    wait_until(lambda: rv.info is not None, 600, pump=vk_app.processEvents)
    vp.set_shading("solid")
    assert rv.sv is None and not rv.preparing
    vp.close()


def test_a_picture_of_the_view_never_builds_the_shot_on_the_window(vk_app, monkeypatch):
    """An agent's look at the view right after a person was imported built all of them on the window's thread: two and a half
    minutes without an answer. It gets what the view shows and is told so; only a film's frames wait."""
    from orrunfx.app.view_image import view_image
    from orrunfx.app.vk import rendered as RD

    monkeypatch.setattr(RD, "can_warm", lambda: False)
    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: None)
    _no_renderer(monkeypatch, [])
    go, on = threading.Event(), []

    def held(self, build, width, height, **_):
        on.append(threading.current_thread() is threading.main_thread())
        assert on[-1] or go.wait(60)
        return None, [], "held"

    monkeypatch.setattr(RD.RenderedView, "_make", held)
    vp = _tank_view()
    assert vp.picture_behind() is None
    vp.set_shading("rendered")
    assert not view_image(vp, 64, 48).isNull()
    assert on in ([], [False]) and "plain view" in vp.picture_behind()
    wait_until(lambda: on, 60, pump=vk_app.processEvents)
    go.set()
    wait_until(lambda: vp.rendered_status() == "held", 60, pump=vk_app.processEvents)
    assert vp.picture_behind() is None and on == [False]
    vp.hidden = {"something"}  # another shot
    view_image(vp, 64, 48, whole=True)
    assert on == [False, True] and vp.settle_pictures and not vp.plain
    vp.set_shading("solid")
    vp.close()


def test_a_shot_that_is_back_to_the_one_drawn_is_not_still_being_prepared(monkeypatch):
    """Hidden and shown again, or a frame on and back: what was on its way for the other shot is dropped."""
    from types import SimpleNamespace as NS

    from orrunfx.app.vk import rendered as RD

    view, key = RD.RenderedView(None), ("shot",)
    view.scene_spec = lambda *_a: (key, None, 0.0, 0.0)
    view.sv = NS(set_view=lambda *_a: None, set_grade=lambda *_a: None, set_camera=lambda _c: None, encode=lambda _e: "drawn", image_texture="picture")
    view.key, view._wait = key, (("other",), 0.0)
    assert view.behind
    monkeypatch.setattr(RD, "scene_camera", lambda *_a: None)
    assert view.encode(None, NS(camera=NS(pose=None), scene=None), 8, 8) == "picture" and not view.behind
    view.sv = None


def test_esc_cancels_rendered_while_it_prepares(vk_app, monkeypatch):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    from orrunfx.app.vk import rendered as RD

    gate = []

    def held(self, build, width, height):
        wait_until(lambda: gate, 60)
        return None, [], "never shown"

    monkeypatch.setattr(RD.RenderedView, "_make", held)
    vp = _tank_view()
    vp.set_shading("rendered")
    wait_until(lambda: vp._rendered is not None and vp._rendered.preparing, 60, pump=vk_app.processEvents)
    rv = vp._rendered
    res = rv.results
    dropped = res.dropped
    vp.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert vp.shading == "solid" and not rv.preparing
    gate.append(1)  # the job finishes after the cancel: its result is dropped
    wait_until(lambda: res.dropped > dropped, 30, pump=vk_app.processEvents)
    assert rv.sv is None and rv.status is None
    vp.close()


def test_low_vram_and_a_failing_renderer_fall_back_with_a_message(vk_app, monkeypatch):
    from orrunrender.slang import viewport as SV

    from orrunfx.app.vk import rendered as RD

    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: (300.0, 24564.0))
    vp = _tank_view()
    vp.set_shading("rendered")
    wait_until(lambda: vp._rendered is not None and vp._rendered.failed is not None, 600, pump=vk_app.processEvents)
    why = vp.rendered_status()
    assert why and "0.3 of 24.0 GB is free" in why and vp._rendered.sv is None
    for _ in range(3):  # later frames don't retry the same shot
        vp._frame_tick()
        vk_app.processEvents()
    assert vp._rendered.prepared == 1
    vp.set_shading("solid")

    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: None)

    def oom(*a, **k):
        raise RuntimeError("vkAllocateMemory failed: out of device memory")

    monkeypatch.setattr(SV, "SlangViewport", oom)
    vp.set_shading("rendered")  # a new click retries
    wait_until(lambda: vp._rendered.failed is not None, 600, pump=vk_app.processEvents)
    assert "could not start the renderer" in vp.rendered_status() and "out of device memory" in vp.rendered_status()
    vp.set_shading("solid")
    vp.close()


# -- the first compile (docs/plans/rendered-first-compile.md) -----------------------------------------------------------
def _fake_helper(monkeypatch, code: str):
    from orrunfx.app.vk import rendered as RD

    monkeypatch.setattr(RD, "free_vram_mb", lambda adapter=None: None)
    monkeypatch.setattr(RD, "can_warm", lambda: True)
    monkeypatch.setattr(RD, "_WARMER", [])
    monkeypatch.setattr(RD, "warm_command", lambda neural, view, display: [sys.executable, "-c", code])
    return RD


class _Started(Exception):
    pass


def _no_renderer(monkeypatch, made: list):
    """The renderer's construction, noted and refused: lavapipe would take half a minute to compile it."""
    from orrunrender.slang import viewport as SV

    class Refused(SV.SlangViewport):  # packs a scene like the real one
        def __init__(self, *a, **k):
            made.append(time.perf_counter())
            raise _Started("made")

    monkeypatch.setattr(SV, "SlangViewport", Refused)


def test_the_first_compile_never_runs_on_the_window(vk_app, monkeypatch, tmp_path):
    """Owner, 2026-12-21: Rendered's first compile held the window's thread until Windows closed the app. The
    renderer is made only once a helper process has compiled its programs, and the window answers meanwhile."""
    go = tmp_path / "go"
    RD = _fake_helper(monkeypatch, f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.02)")
    made: list = []
    _no_renderer(monkeypatch, made)
    vp = _tank_view()
    vp.render_to_image(64, 48)  # Solid drawn once
    vp.set_shading("rendered")
    wait_until(lambda: "compiling" in (vp.rendered_status() or ""), 600, pump=vk_app.processEvents)
    beat = Heartbeat()
    wait_until(lambda: len(beat.t) > 20, 60, pump=vk_app.processEvents)
    job = vp._rendered._prep["job"]
    vp.render_to_image(64, 48)  # Save's thumbnail, an agent's picture: Solid, never a compile on the window
    vp.hidden = {"something"}  # the shot changes (playback does each frame): no second scene is built beside it
    vp._frame_tick()
    vk_app.processEvents()
    assert vp._rendered._prep["job"] == job
    assert not made and vp._rendered.preparing, "the window made its renderer before the programs were compiled"
    beat.timer.stop()
    go.write_text("")
    wait_until(lambda: made, 60, pump=vk_app.processEvents)
    assert RD.shared_warmer().started == 1
    vp.set_shading("solid")
    made.clear()
    vp.set_shading("rendered")  # again in the same session: no second helper
    wait_until(lambda: made, 600, pump=vk_app.processEvents)
    assert RD.shared_warmer().started == 1
    vp.set_shading("solid")
    vp.close()


def test_a_failed_first_compile_says_why_and_is_tried_again(vk_app, monkeypatch):
    RD = _fake_helper(monkeypatch, "import sys; sys.exit('RuntimeError: the driver gave up')")
    made: list = []
    _no_renderer(monkeypatch, made)
    vp = _tank_view()
    for n in (1, 2):
        vp.set_shading("rendered")
        wait_until(lambda: vp._rendered is not None and vp._rendered.failed is not None, 600, pump=vk_app.processEvents)
        assert "could not compile" in vp.rendered_status() and "the driver gave up" in vp.rendered_status()
        assert RD.shared_warmer().started == n and not made
        vp.set_shading("solid")
    vp.close()


def _rising(monkeypatch, steps: int):
    """A RenderedView whose renderers take ``steps`` looks to be ready, and all of those it made."""
    import sys
    from types import SimpleNamespace as NS

    from orrunfx.app.vk import rendered as RD

    made = []

    class Slow:
        def __init__(self, sc, packed=None, instead_of=None, **_kw):
            self.name, self.left, self.film, self.gone, self.packed = sc, steps, None, False, packed
            self.image_texture, self.drawn_camera = f"picture of {sc}", None
            made.append(self)
            if instead_of is not None:
                instead_of.release()

        def close(self):
            pass

        def advance(self, seconds):
            self.left = 0 if seconds > 60 else self.left - 1
            if self.name == "broken":
                raise RuntimeError("no room")
            return self.left <= 0

        def release(self):
            self.gone = True

        def set_camera(self, cam):
            self.drawn_camera = cam

        def encode(self, _enc):
            return NS(still_n=RD.STILL_FRAMES, moving=False, film_spp=0)

        set_view = set_grade = retile = lambda self, *_a, **_k: None
        film_busy = lambda self: False  # noqa: E731

    for name in ("orrunrender", "orrunrender.slang"):  # (the main suite has no renderer, and these need none)
        monkeypatch.setitem(sys.modules, name, NS(__path__=[]))
    monkeypatch.setitem(sys.modules, "orrunrender.slang.viewport", NS(SlangViewport=Slow))
    monkeypatch.setattr(RD, "scene_camera", lambda camera, *_a: camera)
    monkeypatch.setattr(RD, "_camera_of", lambda viewport, *_a: viewport.camera)
    monkeypatch.setattr(RD, "grade_of", lambda *_a: (0.0, ()))
    monkeypatch.setattr(RD, "render_options", lambda *_a: {})
    view, vp = RD.RenderedView(None, film_preview=False, results=object()), NS(camera="here", scene=None)
    view.scene_spec = lambda *_a: (("shot", vp.shot), None, 0.0, 0.0)
    return view, vp, made


def test_a_renderer_goes_onto_the_gpu_a_little_every_frame(monkeypatch):
    """The window draws its frames meanwhile: the plain view at first, then the picture that was up while nobody moves."""
    view, vp, made = _rising(monkeypatch, 3)
    vp.shot = "one"
    view._ready = (("shot", "one"), "one", [], None, 0.0, None, "packed")
    draw = lambda: view.encode(None, vp, 8, 8)  # noqa: E731
    assert draw() is None and "graphics card" in view.status and view.preparing and view.behind and view.converging()
    assert draw() == "picture of one" and view.status is None and not view.preparing and not view.behind and not view.converging()
    assert made[0].packed == "packed"

    vp.shot = "two"
    view._ready = (("shot", "two"), "two", [], None, 0.0, None, "packed")
    made[0].left = 0
    assert draw() == "picture of one" and view.shows_last and made[0].gone and view.sv is None
    vp.camera = "there"
    view._rising[0].left = 5
    assert draw() is None and not view.shows_last  # that picture is of another place
    vp.camera = "here"
    assert draw() == "picture of one"
    assert view.encode(None, vp, 8, 8, sync=True) == "picture of two" and view._last is None  # a film's frame waits for its shot


def test_leaving_rendered_or_a_failure_lets_go_of_a_renderer_on_its_way(monkeypatch):
    view, vp, made = _rising(monkeypatch, 9)
    vp.shot = "one"
    view._ready = (("shot", "one"), "one", [], None, 0.0, None, "packed")
    assert view.encode(None, vp, 8, 8) is None
    view.drop()
    assert made[0].gone and not view.preparing and not view.behind and not view.converging() and view.status is None
    vp.shot = "broken"
    view._ready = (("shot", "broken"), "broken", [], None, 0.0, None, "packed")
    assert view.encode(None, vp, 8, 8) is None
    assert made[1].gone and view.failed == ("shot", "broken") and "no room" in view.status and not view.preparing
