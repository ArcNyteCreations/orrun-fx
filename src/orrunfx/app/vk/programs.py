# SPDX-License-Identifier: GPL-3.0-or-later
"""The GPU programs of the app's own views, made before they are needed and never on the window's thread
(docs/plans/app-freezes.md, part 2).

A program is named by a key that says all there is to it, so it can be made anywhere:

- ("raster", program, State, colour formats, depth format): a draw of ``raster.Raster``;
- ("quads", shader file, vertex entry, fragment entry, format): text and the pictures of the window's panels;
- ("compute", shader file, entry): a compute pass.

``AHEAD`` lists what the view modes draw with. The first time (a new version, a new graphics driver) each takes the driver up
to seconds, and Slang's part of that keeps the device to itself, so a helper process makes them into the shader cache on disk;
this process then reads them from there, one at a time, on a thread of its own. ``get`` hands out what is ready: a view leaves out
what isn't yet, or keeps the look it had, and is drawn again when it is.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import os
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from .raster import COLOR_FORMAT, DEPTH_FORMAT, NORMAL_FORMAT, ON_TOP, OPAQUE, OVERLAY, PROGRAMS, SHADERS, State

log = logging.getLogger(__name__)

HDR = "rgba16_float"  # Lit's own targets (film.py)
VIEW = ((COLOR_FORMAT, NORMAL_FORMAT), DEPTH_FORMAT)
LIT = ((HDR, HDR), DEPTH_FORMAT)
SHADOW = ((), DEPTH_FORMAT)
REST_S = 0.004  # between two programs, so the window gets the device in between
SLOW_S = 1.0  # a program that takes longer than this to read wasn't in the cache


def _raster(prog: str, st: State, formats: tuple = VIEW) -> tuple:
    return ("raster", prog, st, *formats)


def _quads(file: str, vs: str, fs: str) -> tuple:
    return ("quads", file, vs, fs, COLOR_FORMAT)


def _compute(file: str, entry: str) -> tuple:
    return ("compute", file, entry)


OVER_ALL = State(depth_test=False, depth_write=False)
TRACED = State(blend=True, cull="front")  # a field's bricks, traced from the back of their box
SEEN_THROUGH = State(blend=True, depth_test=False, depth_write=False)
FLAT = State(normals=False)
FRONT = (_raster("line", OVERLAY), _raster("line", ON_TOP))
SCENE = (_raster("bg", OVER_ALL), _raster("grid", OVERLAY), *FRONT)
TINTED = (*SCENE, _raster("mesh", OPAQUE), _raster("field", TRACED))
# what each view mode needs before the view changes to it
LOOKS: dict[str, tuple] = {
    "solid": (*TINTED, _compute("solid_fx.slang", "solid_fx")),
    "wire": (*SCENE, _raster("mesh", State(wire=True)), _raster("field", TRACED)),
    "xray": (*SCENE, _raster("mesh", SEEN_THROUGH), _raster("mesh", State(blend=True, depth_test=False, depth_write=False, wire=True)),
             _raster("field", State(blend=True, depth_test=False, depth_write=False, cull="front"))),
    "lit": (*FRONT, _raster("sky", State(depth_test=False, depth_write=False, normals=False), LIT), _raster("ground", FLAT, LIT),
            _raster("lit", FLAT, LIT), _raster("field", replace(TRACED, normals=False), LIT), _raster("depth", State(bias=2.0), SHADOW),
            _raster("field", State(cull="front", bias=2.0), SHADOW), _raster("tonemap", State(depth_func="always"))),
}
LOOKS |= dict.fromkeys(("color", "heatmap", "debug"), TINTED)
# ... and what only some scenes need
SOMETIMES = (
    _raster("mesh", State(bias=1.0)), _raster("mesh", State(bias=-4.0)), _raster("sphere", OPAQUE), _raster("outline", ON_TOP),
    *(_raster(sheet, SEEN_THROUGH, ((HDR,), None)) for sheet in ("sheet", "sheet_traced")), _raster("sheets_over", replace(ON_TOP, blend="over")),
    *(_raster("glass", State(blend=True, depth_write=False, cull=side, normals=False), LIT) for side in ("front", "back")),
    _raster("sphere_shadow", State(bias=2.0), SHADOW), _raster("sphere_lit", FLAT, LIT),
    _raster("night", State(blend="add", depth_test=False, depth_write=False, normals=False), LIT),
    _raster("falling", OVERLAY), _raster("falling", OVERLAY, LIT), _raster("haze", SEEN_THROUGH, ((HDR,), DEPTH_FORMAT)),
    # reference pictures: in front, behind, in place (solid and see-through); then what a camera's view adds
    *(_raster("picture", st) for st in (ON_TOP, OVERLAY, State(blend=True, normals=False, bias=1.0), replace(OVERLAY, bias=1.0))),
    _compute("camera_fx.slang", "camera_fx"),
    *(_compute("gas_view.slang", e) for e in ("gas_light", "gas_march", "gas_many")),
)
PANELS = (_quads("pictures.slang", "picture_vs", "picture_fs"), _quads("text.slang", "text_vs", "text_fs"))
AHEAD: tuple = tuple(dict.fromkeys((*PANELS, *LOOKS["solid"], *LOOKS["lit"], *LOOKS["wire"], *LOOKS["xray"], *SOMETIMES)))


def make(dev, key: tuple, loaded: dict | None = None):
    """The pipeline (or, for "compute", the kernel) ``key`` names, on ``dev``. ``loaded``: programs shared between keys."""
    import slangpy as spy

    loaded = {} if loaded is None else loaded

    def program(file: str, *entries: str):
        k = (file, entries)
        if k not in loaded:
            # (a session for each file: what Slang writes, and so its place in the shader cache, depends on what the session
            # loaded before, and two processes don't ask in the same order)
            if file not in loaded:
                loaded[file] = dev.create_slang_session(dev.slang_session.desc.compiler_options)
            loaded[k] = loaded[file].load_program(str(SHADERS / file), list(entries))
        return loaded[k]

    if key[0] == "compute":
        kernel = dev.create_compute_kernel(program(*key[1:]))
        kernel.pipeline  # noqa: B018 - made on first use
        return kernel
    no_input = dev.create_input_layout(input_elements=[], vertex_streams=[])
    triangles = spy.PrimitiveTopology.triangle_list
    if key[0] == "quads":
        _, file, vs, fs, fmt = key
        over = {"src_factor": spy.BlendFactor.one, "dst_factor": spy.BlendFactor.inv_src_alpha}
        return dev.create_render_pipeline(program=program(file, vs, fs), input_layout=no_input, primitive_topology=triangles,
                                          targets=[{"format": getattr(spy.Format, fmt), "enable_blend": True, "color": over, "alpha": over}],
                                          rasterizer={"cull_mode": spy.CullMode.none})
    _, prog, st, colours, depth_format = key
    add = st.blend == "add"
    src = spy.BlendFactor.one if add or st.blend == "over" else spy.BlendFactor.src_alpha
    dst = spy.BlendFactor.one if add else spy.BlendFactor.inv_src_alpha
    blend = {"enable_blend": True, "color": {"src_factor": src, "dst_factor": dst},
             "alpha": {"src_factor": spy.BlendFactor.one, "dst_factor": dst}} if st.blend else {}
    targets: list[dict[str, Any]] = []
    for i, fmt in enumerate(colours):
        t = {"format": getattr(spy.Format, fmt), **blend}
        if i == 1 and not st.normals:
            t["write_mask"] = spy.RenderTargetWriteMask.none
        targets.append(t)
    raster: dict[str, Any] = {"cull_mode": getattr(spy.CullMode, st.cull),
                              "fill_mode": spy.FillMode.wireframe if st.wire else spy.FillMode.solid}
    if st.bias:
        raster["depth_bias"] = int(st.bias)
        raster["slope_scaled_depth_bias"] = 1.0 if st.bias > 0 else -1.0
    depth = {"depth_stencil": {"format": getattr(spy.Format, depth_format), "depth_test_enable": st.depth_test,
                               "depth_write_enable": st.depth_write,
                               "depth_func": getattr(spy.ComparisonFunc, st.depth_func)}} if depth_format is not None else {}
    return dev.create_render_pipeline(program=program(*PROGRAMS[prog]), input_layout=no_input, primitive_topology=triangles,
                                      targets=targets, rasterizer=raster, **depth)


class Programs:
    """One device's programs. ``get`` is for the window's thread."""

    def __init__(self, dev, sync: bool | None = None):
        self._dev = weakref.ref(dev)
        self.sync = os.environ.get("ORRUNFX_UI_GEO_SYNC") == "1" if sync is None else sync
        self.used: set[tuple] = set()  # every key asked for (the test that AHEAD is complete)
        self._made: dict[tuple, Any] = {}
        self._loaded: dict = {}
        self._making = threading.Lock()  # one at a time: they share what they load
        self._cv = threading.Condition()
        self._asked: deque[tuple] = deque()
        self._ahead: deque[tuple] = deque()
        self._cold: set[tuple] = set()  # what the helper hasn't made yet
        self._thread: threading.Thread | None = None
        self._views: weakref.WeakSet = weakref.WeakSet()
        self._tell: Any = None
        self._now = 0
        self._closed = False

    # -- the window's side ----------------------------------------------------------------------------------------
    def watch(self, view) -> None:
        """Have ``view`` (a widget) drawn again whenever a program is ready."""
        from PySide6.QtCore import QCoreApplication

        from ..ui_results import UiResults

        if self._tell is None:
            self._tell = UiResults(QCoreApplication.instance(), "gpu-programs")
        self._views.add(view)

    def get(self, key: tuple):
        """The program, or None while it is being made. Raises what making it raised."""
        self.used.add(key)
        got = self._made.get(key)
        if got is None:
            if self.sync or self._now:
                got = self._make(key)
            else:
                self._ask(key)
                return None
        if isinstance(got, Exception):
            raise got
        return got

    def ready(self, look: str) -> bool:
        """Whether everything a view mode draws with is there; if not, that comes next."""
        if self.sync or self._now:
            return True
        missing = [k for k in LOOKS.get(look, ()) if k not in self._made]
        for k in missing:
            self._ask(k)
        return not missing

    @contextmanager
    def waiting(self):
        """While a picture that was asked for is drawn: what isn't there is made on the spot."""
        self._now += 1
        try:
            yield
        finally:
            self._now -= 1

    # -- making them ----------------------------------------------------------------------------------------------
    def _make(self, key: tuple):
        with self._making:
            got = self._made.get(key)
            dev = self._dev()
            if got is None and dev is not None and not self._closed:
                try:
                    got = make(dev, key, self._loaded)
                except Exception as e:  # noqa: BLE001 - raised where the program is used
                    got = e
                self._made[key] = got
            return got

    def _ask(self, key: tuple) -> None:
        with self._cv:
            if key in self._asked or self._closed:
                return
            self._asked.append(key)
            self._start()
            self._cv.notify_all()

    def _start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="orrunfx-programs", daemon=True)
            self._thread.start()
            atexit.register(self.stop)  # before SlangPy closes its devices (it registered first, so it goes last)

    def _next(self) -> tuple | None:
        """The key to make next (what a view waits for first); None: nothing can be made now."""
        for line in (self._asked, self._ahead):
            for k in list(line):
                if k in self._made:
                    line.remove(k)
                elif k not in self._cold:
                    line.remove(k)
                    return k
        return None

    def _run(self) -> None:
        while True:
            with self._cv:
                key = self._next()
                while key is None and not self._closed:
                    self._cv.wait()
                    key = self._next()
                if self._closed:
                    return
            assert key is not None
            t = time.perf_counter()
            self._make(key)
            if time.perf_counter() - t > SLOW_S:
                log.info("made late: %s, %.1f s", key[:3], time.perf_counter() - t)
            if self._tell is not None:
                self._tell.post(self._changed)
            time.sleep(REST_S)

    def _changed(self) -> None:
        from shiboken6 import isValid

        for v in list(self._views):
            if isValid(v):  # (a closed window's view can outlive its widget)
                v.update()

    # -- ahead of the first use -----------------------------------------------------------------------------------
    def start_ahead(self) -> None:
        """Make all of ``AHEAD``, through a helper process where the disk doesn't have them yet. Graphics cards only: a
        software device keeps nothing on disk."""
        from orrunrender.slang import backend

        if self.sync or backend.pick().kind != "vulkan":
            return
        with self._cv:
            if self._ahead or self._closed:
                return
            self._ahead.extend(AHEAD)
        made = marker()
        if made is not None and not made.exists():
            self._cold = set(AHEAD)
            threading.Thread(target=self._help, name="orrunfx-programs-help", daemon=True).start()
        with self._cv:
            self._start()
            self._cv.notify_all()

    def _help(self) -> None:
        try:
            for k in cold_run():
                with self._cv:
                    self._cold.discard(k)
                    self._cv.notify_all()
        except OSError as e:
            log.warning("graphics programs are not made ahead: %s", e)
        finally:
            with self._cv:
                self._cold = set()
                self._cv.notify_all()

    def stop(self) -> None:
        """The app ends: a program being made is finished first, because its device can't go from under it."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
            t = self._thread
        if t is not None:
            t.join(60.0)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._made.clear()
        self._loaded.clear()


_OF: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def of(dev) -> Programs:
    """``dev``'s programs, kept until it closes."""
    got = _OF.get(dev)
    if got is None:
        got = _OF[dev] = Programs(dev)
        dev.register_device_close_callback(lambda _dev, close=got.close: close())
    return got


# -- the helper process ---------------------------------------------------------------------------------------------------
def drivers() -> tuple[str, ...]:
    """The installed graphics drivers' versions: a new one starts with an empty shader cache."""
    if sys.platform != "win32":
        try:
            with open("/proc/driver/nvidia/version", encoding="utf-8") as f:
                return (f.readline(),)
        except OSError:
            return ()
    import winreg

    cards, out = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}", []
    for k in range(16):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{cards}\{k:04d}") as key:
                out.append(str(winreg.QueryValueEx(key, "DriverVersion")[0]))
        except OSError:
            continue
    return tuple(out)


def marker():
    """The file that says the shader cache holds ``AHEAD`` for this version, card and driver; None without a cache."""
    from orrunrender.slang import backend
    from orrunrender.slang.renderer import shader_cache_dir

    cache = shader_cache_dir()
    if cache is None:
        return None
    from importlib.metadata import version

    # (the card by name: its luid is a new one each time Windows starts. SlangPy's package version names our build of it)
    h = hashlib.sha1(repr((AHEAD, version("slangpy"), backend.pick().adapter, drivers())).encode())
    for f in sorted(SHADERS.glob("*.slang")):
        h.update(f.read_bytes())
    return cache / f"view-{h.hexdigest()[:16]}.made"


def cold_run():
    """Runs the helper; yields each key once it is in the shader cache."""
    from orrunrender.slang.renderer import worker_env

    head = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "orrunfx.app"]
    quiet = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    p = subprocess.Popen([*head, "--warmview"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=worker_env(),
                         encoding="utf-8", errors="replace", creationflags=quiet)
    atexit.register(p.kill)  # never outlives the app
    assert p.stdout is not None
    for line in p.stdout:
        if line.startswith("MADE "):
            yield AHEAD[int(line.split()[1])]
    if p.wait() != 0:
        log.warning("the helper that makes graphics programs ahead ended with code %s", p.returncode)
    atexit.unregister(p.kill)


def helper_main() -> int:
    from orrunrender.slang import backend
    from orrunrender.slang.renderer import make_device, shader_cache_dir

    b, cache = backend.pick(), shader_cache_dir()
    if not b.usable or cache is None:
        return 1
    cache.mkdir(parents=True, exist_ok=True)
    dev = make_device("vulkan", luid=b.luid, cache=cache)
    loaded: dict = {}
    keep = []
    for i, key in enumerate(AHEAD):
        keep.append(make(dev, key, loaded))
        dev.shader_cache_stats  # noqa: B018 - waits until it is on disk (it is written there in the background)
        print(f"MADE {i}", flush=True)
    dev.close()
    m = marker()
    if m is not None:
        m.touch()
    return 0
