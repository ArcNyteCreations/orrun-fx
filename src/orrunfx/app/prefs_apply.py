# SPDX-License-Identifier: GPL-3.0-or-later
"""What each preference does: one applier per key, run at start and again whenever the value changes.

``before_app(prefs)`` sets what must be in place before Qt or the maths libraries start (vsync, threads, the
components folder, the compute device); ``attach(window, prefs)`` wires the rest to a MainWindow and applies every
value at once. tests/app/test_prefs.py checks that every setting in prefs.SETTINGS has an applier here, so no
setting is ever a placeholder.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from . import prefs as P

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")  # fmt: skip


def folder(prefs: P.Preferences, key: str) -> Path:
    """A path setting, or its default folder while it is empty."""
    v = prefs.get(key)
    return Path(v).expanduser() if v else P.default_folder(key)


# -- before the app exists ---------------------------------------------------------------------------------------
def before_app(prefs: P.Preferences) -> None:
    """Settings read once at start: call before QApplication and before numpy loads."""
    n = prefs.get("system.threads")
    for var in THREAD_VARS:  # also reaches the tools the app starts (ZOZO, Blender, ComfyUI inherit them)
        if n > 0:
            os.environ[var] = str(n)
    if prefs.get("components.home"):
        os.environ["ORRUNFX_COMPONENTS_HOME"] = str(folder(prefs, "components.home"))
    _device(prefs.get("system.device"))
    try:
        from .gl_viewport import install_default_format

        install_default_format(vsync=prefs.get("viewport.vsync"))
    except ImportError:  # no OpenGL bindings: the software viewport has no swap interval
        pass


def _device(value: str) -> None:
    if value == "auto":
        os.environ.pop("ORRUNFX_DEVICE", None)
    else:
        os.environ["ORRUNFX_DEVICE"] = value


# -- crash recovery ------------------------------------------------------------------------------------------------
def pid_alive(pid: int) -> bool:
    """Is a process with this id running? (os.kill(pid, 0) would kill it on Windows.)"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_windows = iter(range(1, 1 << 30))


def autosave_file(prefs: P.Preferences, window_no: int) -> Path:
    """A window's recovery copy: autosave-<process>-<window>.json, so two apps, or two windows of one, never
    write over each other's."""
    return folder(prefs, "paths.autosave") / f"autosave-{os.getpid()}-{window_no}.json"


def leftover_autosaves(prefs: P.Preferences) -> list[Path]:
    """Recovery copies left by apps that are no longer running (a crash or a kill), newest first."""
    d = folder(prefs, "paths.autosave")
    out = []
    try:
        files = list(d.glob("autosave-*.json"))
    except OSError:
        return []
    for f in files:
        try:
            pid = int(f.stem.split("-")[1])
        except (ValueError, IndexError):
            continue
        if pid != os.getpid() and not pid_alive(pid):
            out.append(f)
    return sorted(out, key=lambda f: f.stat().st_mtime, reverse=True)


# -- the window ------------------------------------------------------------------------------------------------
def snapshot_bytes(obj: Any, _depth: int = 0) -> int:
    """Memory a cached frame holds (its numpy arrays, inside dicts, lists and dataclass fields)."""
    if _depth > 6:
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if isinstance(obj, dict):
        return sum(snapshot_bytes(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(snapshot_bytes(v, _depth + 1) for v in obj)
    if hasattr(obj, "__dataclass_fields__"):
        return sum(snapshot_bytes(getattr(obj, f), _depth + 1) for f in obj.__dataclass_fields__)
    return 0


class Link:
    """A MainWindow's preferences: applies each value and keeps the window's own state in step."""

    def __init__(self, window, prefs: P.Preferences):
        self.w, self.prefs = window, prefs
        self.frame_bytes: dict[int, int] = {}
        self.evicted = 0
        self._tooltip_filter = None
        self.pending_recovery: Path | None = None
        self.window_no = next(_windows)
        self.appliers = {
            "interface.scale": self._theme, "theme.preset": self._theme, "theme.colours": self._theme,
            "interface.tooltips": self._tooltips, "interface.mouse_hints": self._mouse_hints,
            "interface.animate_panels": self._animate_panels, "interface.start_screen": lambda v: None,  # read at start
            "interface.error_seconds": self._error_seconds,
            "viewport.msaa": lambda v: self._film(msaa=v), "viewport.shadow_size": lambda v: self._film(shadow=v),
            "viewport.supersample": self._supersample,
            "viewport.vsync": lambda v: None,  # before_app: needs a new GL context
            "viewport.start_shading": self._start_shading, "viewport.fov": self._fov,
            "viewport.grid": lambda v: window.viewport.set_display("grid", v),
            "viewport.solid_light": self._solid, "viewport.matcap": self._solid, "viewport.matcap_tint": self._solid,
            "viewport.cavity": self._solid, "viewport.outline": self._solid,
            "edit.precision": self._handles, "edit.snap_step": self._handles, "edit.snap_angle": self._handles,
            "edit.snap_scale": self._handles,
            "anim.end_frame": self._end_frame, "anim.loop": lambda v: window.loop_btn.setChecked(v),
            "anim.realtime": lambda v: window.realtime_btn.setChecked(v),
            "anim.auto_cook": lambda v: window.autocook_btn.setChecked(v),
            "nav.orbit_speed": self._nav, "nav.pan_speed": self._nav, "nav.zoom_speed": self._nav,
            "nav.invert_zoom": self._nav, "nav.zoom_to_mouse": self._nav, "nav.alt_orbit": self._nav,
            "components.home": lambda v: None,  # before_app: the components are found at start
            "sim.frame_cache_gb": lambda v: self.trim_frames(),
            "paths.scenes": lambda v: None, "paths.renders": lambda v: None,  # read when a dialog opens
            "paths.autosave": self._autosave, "paths.logs": self._logs,
            "save.auto_save": self._autosave, "save.sim_interval": self._sim_interval,
            "save.recover_prompt": lambda v: None,  # read at start
            "save.versions": self._versions, "save.recent_count": self._recent,
            "save.auto_save_prefs": lambda v: None,  # the store reads it on each change
            "system.device": self._system_device, "system.threads": lambda v: None,  # before_app
            "system.undo_steps": self._undo, "system.undo_memory_mb": self._undo,
        }  # fmt: skip
        self.unwatch = prefs.watch(self._on_change)
        self._starting = True
        for key in prefs.settings:
            self._apply(key, prefs.get(key))
        self._starting = False

    # -- plumbing ---------------------------------------------------------------------------------------------
    def _on_change(self, key: str, value: Any) -> None:
        self._apply(key, value)

    def _apply(self, key: str, value: Any) -> None:
        fn = self.appliers.get(key)
        if fn is not None:
            fn(value)

    def recovered(self) -> None:
        """The start-up recovery worked: its copy is not needed any more (this app keeps its own)."""
        f, self.pending_recovery = self.pending_recovery, None
        if f is not None:
            try:
                f.unlink()
            except OSError:
                pass

    def closing(self) -> None:
        """The window closes cleanly: the recovery copy is not needed (Blender keeps quit.blend; the scene
        file is the user's own save)."""
        self.unwatch()
        from . import theme as T

        T.set_tokens(T.FACTORY)  # the theme is per window here; the next window applies its own preferences
        if self._tooltip_filter is not None:
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self._tooltip_filter)
            self._tooltip_filter = None

    # -- interface and themes -----------------------------------------------------------------------------------
    def _theme(self, _v=None) -> None:
        from . import theme as T

        t = T.build_tokens(self.prefs.get("theme.preset"), self.prefs.get("theme.colours"),
                           self.prefs.get("interface.scale"))
        if T.set_tokens(t) or not self._starting:
            T.refresh_app_theme()
            self.w.setStyleSheet(T.stylesheet())
            self.w.show_mouse_hints(getattr(self.w, "hint_area", "viewport"))
            self.w.viewport.update()

    def _tooltips(self, on: bool) -> None:
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return
        if on and self._tooltip_filter is not None:
            app.removeEventFilter(self._tooltip_filter)
            self._tooltip_filter = None
        elif not on and self._tooltip_filter is None:
            class NoTips(QObject):
                def eventFilter(self, obj, e):  # noqa: N802 - Qt's name
                    return e.type() == QEvent.ToolTip

            self._tooltip_filter = NoTips(self.w)
            app.installEventFilter(self._tooltip_filter)

    def _mouse_hints(self, on: bool) -> None:
        self.w.hint_label.setVisible(on)

    def _animate_panels(self, on: bool) -> None:
        from PySide6.QtWidgets import QMainWindow

        opts = self.w.dockOptions()
        self.w.setDockOptions(opts | QMainWindow.AnimatedDocks if on else opts & ~QMainWindow.AnimatedDocks)

    def _error_seconds(self, s: int) -> None:
        from . import errors

        errors.TOAST_MS = int(s) * 1000

    # -- viewport -----------------------------------------------------------------------------------------------
    def _film(self, msaa=None, shadow=None) -> None:
        set_q = getattr(self.w.viewport, "set_film_quality", None)
        if set_q is not None:  # the software viewport has neither
            set_q(msaa=msaa, shadow=shadow)

    def _supersample(self, on: bool) -> None:
        from .gl_film import LOOK

        LOOK["supersample"] = bool(on)  # read each frame (FilmPipeline.render_scale)
        self.w.viewport.update()

    def _start_shading(self, mode: str) -> None:
        if mode != "last" and self._starting:
            self.w.set_shading(mode)

    def _fov(self, deg: float) -> None:
        import math

        self.w.viewport.camera.fov = math.radians(deg)
        self.w.viewport.update()

    def _solid(self, _v=None) -> None:
        g = self.prefs.get
        v = self.w.viewport
        v.set_solid(light=g("viewport.solid_light"), matcap=g("viewport.matcap"), tint=g("viewport.matcap_tint"),
                    cavity=g("viewport.cavity"), outline=g("viewport.outline"))
        if not self._starting and v.shading != "solid":
            self.w.set_shading("solid")  # Solid options only show in Solid, as from the shading menu

    def _handles(self, _v=None) -> None:
        from . import handles_view as HV
        from . import viewport as VP

        VP.HANDLE_FINE = self.prefs.get("edit.precision")
        HV.SNAP_STEP = self.prefs.get("edit.snap_step")
        HV.SNAP_ANGLE = self.prefs.get("edit.snap_angle")
        HV.SNAP_SCALE = self.prefs.get("edit.snap_scale")

    def _nav(self, _v=None) -> None:
        g = self.prefs.get
        self.w.viewport.nav.update(orbit=g("nav.orbit_speed"), pan=g("nav.pan_speed"), zoom=g("nav.zoom_speed"),
                                   invert_zoom=g("nav.invert_zoom"), zoom_to_mouse=g("nav.zoom_to_mouse"),
                                   alt_orbit=g("nav.alt_orbit"))

    # -- animation ----------------------------------------------------------------------------------------------
    def _end_frame(self, n: int) -> None:
        w = self.w
        w.end_frame = int(n)
        w.slider.setRange(0, w.end_frame)
        lo, hi = w.slider.range_in, w.slider.range_out
        w.set_play_range(min(lo, w.end_frame), min(max(hi, lo), w.end_frame) if not self._starting else w.end_frame)

    # -- frame cache --------------------------------------------------------------------------------------------
    def frame_added(self, frame: int, snap) -> None:
        self.frame_bytes[frame] = snapshot_bytes(snap)
        self.trim_frames()

    def trim_frames(self) -> None:
        w = self.w
        self.frame_bytes = {f: b for f, b in self.frame_bytes.items() if f in w.frames}
        budget = int(self.prefs.get("sim.frame_cache_gb") * 2**30)
        drop = P.evict(self.frame_bytes, budget, w.slider.value())
        for f in drop:
            w.frames.pop(f, None)
            self.frame_bytes.pop(f, None)
        if drop:
            self.evicted += len(drop)
            w.notice(f"Frame cache full: dropped {len(drop)} frames far from the playhead "
                     "(Preferences > Simulation & GPU > Frame Cache Limit)", 6000)

    # -- saving -------------------------------------------------------------------------------------------------
    def _autosave(self, _v=None) -> None:
        w = self.w
        # a window with no preferences file (tests, scripts) writes no recovery copy unless given a folder
        wanted = self.prefs.get("save.auto_save") and (self.prefs.path is not None or self.prefs.get("paths.autosave"))
        if wanted:
            path = autosave_file(self.prefs, self.window_no)
            if w.engine.autosave_path != path:
                if w.engine.autosave_path is not None:
                    w.send("disable_autosave")  # the copy in the old folder goes
                w.send("enable_autosave", path=str(path))
        elif w.engine.autosave_path is not None:
            w.send("disable_autosave")

    def _sim_interval(self, s: float) -> None:
        self.w.engine.autosave_seconds = float(s)

    def _versions(self, n: int) -> None:
        self.w.engine.save_versions = int(n)

    def _recent(self, n: int) -> None:
        from . import start_screen as SS

        SS.MAX_RECENT = int(n)

    def _logs(self, _v=None) -> None:
        from . import errors

        if errors._installed is not None:  # only once the app installed the hook (tests leave it alone)
            errors.install(self.w, folder(self.prefs, "paths.logs"))

    # -- system -------------------------------------------------------------------------------------------------
    def _system_device(self, value: str) -> None:
        _device(value)
        if not self._starting:
            self.w.notice("Compute device changes when the simulation next resets (Home)", 5000)

    def _undo(self, _v=None) -> None:
        steps, mb = self.prefs.get("system.undo_steps"), self.prefs.get("system.undo_memory_mb")
        e = self.w.engine
        if (steps, int(mb * 2**20)) != (e.undo_limit, e.undo_memory):
            self.w.send("set_undo_limits", steps=steps, memory_mb=mb)


def attach(window, prefs: P.Preferences) -> Link:
    return Link(window, prefs)


def recover_on_start(window, prefs: P.Preferences, ask=None) -> Path | None:
    """After a crash: offer the newest leftover recovery copy. ``ask(path, saved_at) -> bool`` (a dialog in the app,
    a stub in tests). Returns the file recovered from, or None."""
    if not prefs.get("save.recover_prompt"):
        return None
    files = leftover_autosaves(prefs)
    if not files:
        return None
    f = files[0]
    saved = time.localtime(f.stat().st_mtime)
    if ask is None:
        from PySide6.QtWidgets import QMessageBox

        r = QMessageBox.question(window, "Recover Last Session",
                                 f"Orrun FX did not close cleanly. Recover the scene saved at "
                                 f"{time.strftime('%H:%M on %d %b', saved)}?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        yes = r == QMessageBox.Yes
    else:
        yes = ask(f, saved)
    if not yes:  # kept under another name (File > Recover Auto Save still finds it), so it isn't offered again
        try:
            f.rename(f.with_name(f"declined-{time.strftime('%Y%m%d-%H%M%S', saved)}-{f.stem}.json"))
        except OSError:
            pass
        return None
    window.prefs_link.pending_recovery = f  # deleted once the scene is back (Link.recovered)
    window.send("recover_autosave", path=str(f))
    return f
