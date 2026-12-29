# SPDX-License-Identifier: GPL-3.0-or-later
"""Render Image (F12) and Render Animation (Ctrl+F12): final renders with Orrastra Render's film mode, in the app.

What the viewport shows is read as one :class:`orrunfx.render.orrun.Shot` per frame (:func:`shot_from_view`): the
cooked frame's objects, the displayed field or geometry, what is hidden, the Look Lit and Rendered use, the baked
smoke of the frame, and the camera (the render settings' own, else the viewport's view). Each frame is read into an
orrunrender Scene here and rendered in a child process (``python -m orrunfx.app --render``: SlangPy holds Python's
lock while it waits on the GPU, so a render on a thread would freeze the window), one after another, with progress on
the status line and Esc / Render > Stop Render to stop. Each frame writes a multilayer EXR with Blender's pass names
and a display PNG (``scene.render.output``; ``#`` = frame number). Render Settings sets size, samples, denoise,
spectral, bounces, output and camera (one undo step; never part of the simulation).
"""

from __future__ import annotations


import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QEventLoop, QObject, QTimer, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from ..core import render_options as RO
from ..core import scene_view
from ..core.camera_commands import take_output
from ..core.render_camera import camera_of
from ..audio.voice.onto_video import problem, sounds_of
from ..core.render_commands import frame_info, shot_cameras, video_sizes
from ..render import orrun as O
from .slider_field import slider
from .widgets import PropPanel
from .widgets import RealSpinBox


# -- the shot -------------------------------------------------------------------------------------------------------
def view_camera(viewport, size: tuple[int, int] | None = None) -> O.ShotCamera:
    """The free view's camera. ``size``: for a picture of that size, which takes the part of the view the panels leave
    (``viewport.view_picture``): the same lens, its picture slid to there, so nothing in it leans or moves."""
    cam = viewport.free_camera if hasattr(viewport.camera, "pose") else viewport.camera  # (a camera's own view is wider than its picture)
    out = O.ShotCamera(tuple(float(v) for v in cam.eye()), tuple(float(v) for v in cam.target), tuple(float(v) for v in cam.basis()[2]),
                       float(cam.fov))
    wide = 1.0 / cam.wide(1.0) if cam.ortho else 0.0  # metres the whole view is high
    if wide:
        out.lens = {"kind": "orthographic", "ortho_scale": wide * (size[0] / size[1] if size else 1.0)}
    if size is None or not hasattr(viewport, "view_picture"):
        return out
    x, y, w, h = viewport.view_picture(size[0] / size[1])
    W, H = (float(v) for v in viewport.view_rect()[2:])
    out.fov = 2.0 * math.atan(h / H * math.tan(0.5 * out.fov))
    if wide:
        out.lens["ortho_scale"] = wide * w / H
    sx, sy = (x + 0.5 * w - 0.5 * W) / w, (0.5 * H - y - 0.5 * h) / w  # in picture widths
    if max(abs(sx), abs(sy)) > 1e-4:
        out.lens |= {"shift_x": round(sx, 5), "shift_y": round(sy, 5)}
    return out


STOP_WAIT_MS = 15_000  # how long a stopped render may take to keep what it has; the first shader compile can't be asked to stop


def render_shape(scene) -> tuple[int, int]:
    """(width, height) of a render without a camera node, wider for pixels that aren't square."""
    w, h = RO.picture_size(scene.render)
    return max(1, round(w * float(RO.of(scene.render)["pixel_aspect"]))), h


def neighbour_snaps(frame_at, frame: int, on: bool) -> tuple:
    """(previous, next) recorded snapshots of ``frame`` for motion blur (None where not recorded or blur is off)."""
    if not on:
        return None, None
    return frame_at(frame - 1), frame_at(frame + 1)


def render_look(viewport, whole: bool = False):
    """The light of what ``viewport`` shows; ``whole``: with every lamp, also while one is on Solo (as files are rendered)."""
    f = (getattr(viewport, "_whole_look", None) if whole else None) or getattr(viewport, "render_look", None)
    if callable(f):
        return f()
    from ..look import studio_look

    return studio_look()


def textured_parts(live) -> list | None:
    """The textured stores a traced field is drawn from (Import Model, moved or joined), or None."""
    f = getattr(live, "field", None)
    if f is None or not hasattr(f, "cached"):
        return None

    def make():
        from ..core.import_nodes import store_instances, textured_parts as parts_of

        parts = parts_of(f, ground=True)
        if parts is None:
            return None
        return [x for st, m in parts for x in store_instances(st, m)]

    return f.cached(("textured_parts",), make)


def display_colour(viewport) -> tuple:
    try:
        from .vk.viewport import _rgb

        return _rgb("geo.display")
    except Exception:  # noqa: BLE001 - another viewport: the clay grey
        return (0.62, 0.60, 0.58)


def _solids(viewport, live, engine, frame, posed: bool) -> list:
    """An assembly's parts for the picture. ``posed``: as Parts mode has them in the view (pulled apart, one alone)."""
    from ..core.move_nodes import unmoved
    from .vk.rendered import parts_pose

    still, matrix = unmoved(live.field)
    near = O.field_near(engine, live.node, frame) if matrix is not None and engine is not None else None
    out = O.assembly_items(still, str(live.node), matrix, colour=display_colour(viewport), near=near) or []
    pose = parts_pose(viewport, live) if posed else None
    if pose is None:
        return out
    kept = []
    for item, at in zip(out, (q for part in pose for q in part), strict=True):
        if at != "":
            item.matrix = item.matrix if at is None else np.frombuffer(at).reshape(4, 4) @ item.matrix
            kept.append(item)
    return kept


def shot_from_view(viewport, engine=None, camera: O.ShotCamera | None = None, fine: bool = True, objects: bool = True) -> O.Shot:
    """What ``viewport`` shows now, as a Shot (the frame it has, its displayed field and geometry, hidden objects,
    its Look and camera). ``engine``: for the frame's baked smoke (finals read the bake's grids). ``fine``: paint shown
    as a quick picture is cooked in full first and every lamp shines (not for the view's own frames). ``objects``: with the scene's other objects."""
    snap = getattr(viewport, "snapshot", None)
    from ..core.effects import carried
    from ..core.move_nodes import unmoved
    from ..weather.cover import adapted
    from .field_store import VIEW_CELLS, bake

    shot = O.Shot(scene=viewport.scene, snap=snap, look=adapted(render_look(viewport, whole=fine), snap),
                  camera=camera if camera is not None else view_camera(viewport),
                  hidden=frozenset(getattr(viewport, "hidden", ()) or ()),
                  frame=int(getattr(snap, "frame", 0) or 0), tank=bool(getattr(viewport, "show_tank", True)))
    ground = getattr(viewport, "ground_height", None)
    shot.ground = float(ground()) if callable(ground) else 0.0
    live = getattr(viewport, "overlay_field", None)
    finer = getattr(live, "finer", None) if fine else None
    if finer is not None:
        live = finer()
        if live is None:
            raise ValueError("the paint could not be worked out in full detail; its node says why")
    if live is not None:
        parts = textured_parts(live)
        store, matrix = live.store, None
        if parts is None and live.fine:  # what Move carries is baked once for the whole shot and placed at each frame
            still, matrix = unmoved(live.field)
            if matrix is not None:
                store = bake(still, VIEW_CELLS, True)
        if live.pieces:
            shot.fields += _solids(viewport, live, engine, shot.frame, posed=not fine)
        else:
            shot.fields.append(O.FieldItem(str(getattr(live, "node", "field") or "field"),
                                       store=store if parts is None else None, parts=parts, matrix=matrix,
                                       near=O.field_near(engine, live.node, shot.frame) if matrix is not None and engine is not None else None,
                                       colour=display_colour(viewport)))
    else:
        m = getattr(viewport, "overlay_display", None)
        out = [e.geo for e in getattr(viewport, "overlay_effects", ()) if e.geo is not None]
        if m is not None and (m.geo is None or not carried(m.geo, out)):
            _display_mesh(shot, m)
    for m in getattr(viewport, "overlay_effects", ()):
        _display_mesh(shot, m)
    if objects:
        for lv in getattr(viewport, "overlay_object_fields", ()):
            if lv.pieces:
                shot.fields += _solids(viewport, lv, engine, shot.frame, posed=not fine)
                continue
            parts = textured_parts(lv)
            shot.fields.append(O.FieldItem(str(lv.node), store=lv.store if parts is None else None, parts=parts, colour=display_colour(viewport)))
    for name, (segs, _rgb) in (getattr(snap, "hair", None) or {}).items():
        if name not in shot.hidden and name not in (getattr(snap, "characters", None) or {}):  # (a character brings its own)
            st = O.strands_from_segments(segs, name=name)
            if st is not None:
                shot.strands.append(st)
    if engine is not None and engine._gas_domain() is not None:
        try:
            baked = engine._baked_gas_frames()
        except Exception:  # noqa: BLE001 - no bake: the notes say so
            baked = {}
        if shot.frame in baked:
            shot.gas_vdb = str(baked[shot.frame])
    if shot.gas_vdb is None:
        shot.gas_volume = getattr(snap, "gas_volume", None)  # the live sim's smoke and fire, as the viewport draws it
    shot.cloud_volume = getattr(snap, "cloud_volume", None)
    items = [w for w in getattr(viewport.scene, "weathers", ()) if not w.clouds]
    if snap is not None and shot.cloud_volume is not None and items:  # ready-made clouds: this very moment's, at full detail
        from ..weather.cover import plain

        q = snap.weather
        shot.cloud_volume = plain(items[0], q["time"] * items[0].time_scale, q["wind"], q["rain"], q["snow"], True, {})
    return shot


def shot_at(viewport, engine, camera=None, frame: int | None = None) -> O.Shot:
    """What a final render takes (:func:`_shown_at`), with the scene's other objects in full: the ones that are on for the
    render, whatever the view shows (core/scene_objects.py)."""
    from ..core import scene_objects as SO

    shot = _shown_at(viewport, engine, camera if camera is not None else view_camera(viewport, render_shape(engine.scene)), frame)
    g = engine.scene.graph or {}
    if not SO.records(g):
        return _coloured(shot, viewport)
    disp = g.get("display")
    if disp and not SO.display_shown(g, "render"):
        shot.fields = [f for f in shot.fields if f.name.split(".")[0] != disp]
        shot.meshes = [m for m in shot.meshes if m.name.split(".")[0] != disp]
    elif disp and disp in g["nodes"] and not SO.display_shown(g):  # hidden in the view only
        O.object_items(shot, disp, engine)
    for k in SO.shown(g, "render"):
        O.object_items(shot, k, engine)
    return _coloured(shot, viewport)


def _coloured(shot: O.Shot, viewport) -> O.Shot:
    """Fields without a material of their own in the view's colour, whether the view or the engine made them."""
    for f in shot.fields:
        f.colour = display_colour(viewport)
    return shot


def _shown_at(viewport, engine, camera=None, frame: int | None = None) -> O.Shot:
    """:func:`shot_from_view` with the displayed geometry and the effects cooked for the shot's own frame, not as the view
    last drew them (they reach it a moment later): what a final render takes. ``frame``: another frame than the view's, for
    a scene without a simulation."""
    from ..core import scene_objects as SO

    shot = shot_from_view(viewport, engine, camera, objects=False)
    disp = (engine.scene.graph or {}).get("display")
    at = getattr(viewport, "overlay_frame", None)
    seen = shot.frame if at is None else at  # without a simulation the snapshot stays at frame 0, whatever the view shows
    if frame is not None:
        shot.frame = int(frame)
    live = getattr(viewport, "overlay_field", None)
    was = {getattr(m, "label", "") for m in (getattr(viewport, "overlay_display", None), *getattr(viewport, "overlay_effects", ()))
           if m is not None}
    if disp and SO.display_shown(engine.scene.graph):
        g = engine.scene.graph
        if live is None:  # the view has nothing of it yet: a field's geometry is only the dots of its preview
            shot.fields = O.field_items(engine, disp, shot.frame) or []
        elif not live.fine and live.finer is None:  # the view still has its quick bake
            shot.fields = O.field_items(engine, disp, shot.frame) or shot.fields
        elif shot.frame != seen and engine.node_key(disp, float(shot.frame), g) != engine.node_key(disp, float(seen), g):
            shot.fields = O.field_items(engine, disp, shot.frame) or []  # a field that moves
        else:  # the view's own, with the blur of this frame
            for f in shot.fields:
                if f.near is not None and f.name == live.node:
                    f.near = O.field_near(engine, live.node, shot.frame)
    if not was and not engine.effect_outputs() and (live is not None or not disp):
        return shot
    shot.meshes = [m for m in shot.meshes if m.name.split(".")[0] not in was]
    shot.strands = [s for s in shot.strands if s.name not in was]
    shot.effects = []
    O.shot_outputs(shot, engine)
    if disp and live is None and not shot.fields and SO.display_shown(engine.scene.graph):
        try:
            O.displayed_items(shot, disp, engine)
        except Exception:  # noqa: BLE001 - a node without geometry: nothing to draw
            pass
    return shot


def _display_mesh(shot: O.Shot, m) -> None:
    if getattr(m, "geo", None) is not None:
        if m.geo.refs:  # copies the view shows as a light stand-in
            O.geometry_items(shot, m.label or "geometry", m.geo)
            return
        if m.geo.has_attrib("prim", "look"):  # looks made of nodes: with the attributes they read
            from ..render.look_scene import meshes

            shot.effects.append((m.label or "geometry", m.geo))
            shot.meshes += meshes(m.label or "geometry", m.geo)
            return
        shot.effects.append((m.label or "geometry", m.geo))
    tris = np.asarray(getattr(m, "tris", ()), np.int64).reshape(-1, 3)
    pts = np.asarray(getattr(m, "points", ()), np.float64).reshape(-1, 3)
    if len(tris) and len(pts):
        runs = list(getattr(m, "material_runs", ()) or ())
        names = list(getattr(m, "material_names", ()) or ())
        tagged = np.zeros(len(tris), bool)
        if sum(r[1] for r in runs) != len(tris):
            runs = []  # a streamed LOD's triangles: one material
        for k, run in enumerate(runs):  # (first, count, display rgb): tagged runs in their physical material
            first, count = int(run[0]), int(run[1])
            name = str(names[k]) if k < len(names) else None
            if name:
                shot.meshes.append(O.MeshItem(f"{m.label or 'geometry'}.{name}", pts, tris[first:first + count],
                                              name))
                tagged[first:first + count] = True
        if not tagged.all():
            shot.meshes.append(O.MeshItem(m.label or "geometry", pts, tris[~tagged], "plastic"))
    fib = np.asarray(getattr(m, "fibres", ()), np.float64)
    if len(fib):
        st = O.strands_from_segments(fib, name=m.label or "hair")
        if st is not None:
            O.own_pigment(st, m.geo)
            shot.strands.append(st)


# -- the worker -----------------------------------------------------------------------------------------------------
def worker_command(jobs: list[str]) -> list[str]:
    """The render worker: the app's own entry (components active; works frozen)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--render", *jobs]
    return [sys.executable, "-m", "orrunfx.app", "--render", *jobs]


class FinalRender(QObject):
    """Render Image / Render Animation for a main window: builds each frame's scene, runs the worker, reports."""

    progress = Signal(str)
    refused = Signal()  # nothing was started after all
    share = Signal(str, float)  # the same words, and how much of the whole job is done (0 to 1)
    finished = Signal(dict)
    _line = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.proc: subprocess.Popen | None = None
        self._pace: tuple[float, float] | None = None
        self.jobs: list[dict] = []
        self.results: list[dict] = []
        self.tmp: tempfile.TemporaryDirectory | None = None
        self.output = ""
        self._stopped = False
        self._line.connect(self._on_line)

    def busy(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def outputs(self, frame: int, many: bool = False) -> tuple[str | None, str]:
        return O.output_paths(self.output or self.win.engine.scene.render.output, frame, many, self.win._folder("paths.renders"))

    def start(self, frames: list[int] | None = None, camera: str = "", take: str = "") -> bool:
        """Render the frame on screen (``frames`` None) or these cooked frames, through ``camera`` (a Camera node) or the
        scene's own choice. ``take``: a name added to the files' names. False when nothing was started."""
        try:
            return self._start(frames, camera, take)
        finally:
            if not self.busy():
                self.refused.emit()

    def _start(self, frames: list[int] | None, camera: str, take: str) -> bool:
        win = self.win
        if self.busy():
            win.notice("A render is running: Esc stops it", 4000)
            return False
        rs = win.engine.scene.render
        settings = O.Settings.of(rs.__dict__)
        scene = win.engine.scene

        g = RO.of(rs)
        if not camera and hasattr(getattr(win.viewport, "camera", None), "pose") and not camera_of(scene, float(win.slider.value())):
            camera = win.viewport.camera.node  # no camera is in use, and the view looks through this one
        self.output = take_output(rs.output, take) if take else rs.output
        clip = O.video_path(self.output, win._folder("paths.renders"))
        if clip:
            from ..render.picture import video_problem

            shown = [f for _, f in RO.frame_pairs(rs, frames or [])]
            if why := (video_problem(clip, g) or video_sizes(scene, rs, shown, camera)
                       or problem(sounds_of(scene, shown), str(g.get("video_sound") or ""))):
                win.notice(f"Not rendered: {why}", 8000)
                return False
        motion = win.engine.motion
        if frames:
            pairs = RO.frame_pairs(rs, frames)
        else:  # without a simulation the snapshot is always frame 0's: the playhead says which frame it is
            pairs = [(None, int(win.slider.value()) if win._nothing_simulated() else None)]
        keep = win.slider.value() if frames else None
        self.tmp = tempfile.TemporaryDirectory(prefix="orrunfx-render-")
        self.jobs, self.results = [], []
        notes: set[str] = set()
        stills: list[str] = []
        something = False
        try:
            for i, (number, f) in enumerate(pairs):
                if len(pairs) > 1:  # each frame's scene is built here first: say so, and keep the window drawn
                    self.share.emit(f"Preparing frame {f} ({i + 1} of {len(pairs)})", 0.0)
                    QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                if f is not None and win.has_frame(f):  # a scene without a simulation has no cooked frames
                    win._show(win.frame_at(f))
                try:
                    now = f if f is not None else float(win.slider.value())
                    look, beside = shot_cameras(scene, now, camera or None, motion)
                    with scene_view.through(camera), scene_view.carried():
                        shot = shot_at(win.viewport, win.engine, look, f)
                    if look is not None:
                        shot.cameras = {shot.frame - 1: beside[now - 1], shot.frame + 1: beside[now + 1]}
                except ValueError as e:
                    win.notice(f"Not rendered: {e}", 8000)
                    return False
                # without a simulation nothing recorded moves, and the frame's own snapshot stands on both sides
                near = (neighbour_snaps(win.frame_at, shot.frame, settings.motion_blur) if scene.object_names()
                        else (shot.snap, shot.snap))
                w, h = RO.picture_size(rs, look.size if look is not None else None)
                opened, position = O.shutter_for(settings, look)
                exr, png = self.outputs(shot.frame if number is None else number, many=bool(frames) and len(pairs) > 1)
                lens = look.lens if look is not None else {}
                files = O.frame_files(exr, png, lens, g)
                if clip is None and not g["overwrite"] and RO.there(files):
                    notes.add("Frames that were there already were kept")
                    continue
                built, n = O.build_motion_scene(shot, w, h, opened, *near, position)
                notes.update(n)
                something = something or O.has_content(built)  # (one empty frame of an animation is a picture too)
                use = camera or camera_of(scene, now)
                whole = (w, h) if RO.region(rs, w, h) and not g["region_crop"] else None
                per_frame = replace(settings, seed=settings.seed + (shot.frame if number is None else number)) if g["animate_seed"] else settings
                more: dict = {"info": frame_info(scene, shot.frame if number is None else number, look, use, (w, h), getattr(win.engine, "scene_path", None)), "whole": whole}
                if clip is None:  # the worker marks a frame as taken when it comes to it
                    more["files"] = files
                stills.append(png)
                if clip and len(stills) == len(pairs):
                    more["video"] = {"path": clip, "frames": stills, "fps": float(scene.settings.fps),
                                     "lines": sounds_of(scene, [f for _, f in pairs])}
                path = Path(self.tmp.name) / f"job_{len(self.jobs):05d}.pkl"
                exposure = float(getattr(shot.look, "exposure", 0.0)) + float(lens.get("exposure", 0.0))
                O.write_job(path, built, per_frame, exr, png, exposure, **more)
                self.jobs.append({"frame": shot.frame, "path": str(path), "exr": exr, "png": png, "files": files, "look": {
                    "view": settings.view, "display": settings.display, "exposure": exposure, "options": dict(settings.options or {})}})
        finally:
            if keep is not None:
                win._scrub(keep)
        if not something:
            win.notice("Nothing to render: the scene shows nothing", 5000)
            return False
        if not self.jobs:
            win.notice("Nothing to render: every frame is there already (turn on Overwrite on the Output page)", 6000)
            return False
        self.notes = sorted(notes)
        self.spp, self.denoise = settings.spp, bool(settings.denoise)
        self.proc = subprocess.Popen(worker_command([j["path"] for j in self.jobs]), stdout=subprocess.PIPE,
                                     env=O.worker_env(),
                                     stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     encoding="utf-8", errors="replace")  # native code writes here too
        threading.Thread(target=self._read, args=(self.proc,), name="final-render", daemon=True).start()
        self._report(0, 0)
        return True

    def _read(self, proc) -> None:
        try:
            for line in proc.stdout:  # the worker's lines reach the window through a queued signal
                if line.startswith("RENDER_"):
                    self._line.emit(line.strip())
        finally:
            proc.wait()
            self._line.emit("RENDER_EXIT " + json.dumps({"code": proc.returncode}))

    def _report(self, job: int, done: int) -> None:
        text = self._status(job, done)
        share = (job + min(1.0, done / max(1, self.spp))) / max(1, len(self.jobs))
        if done < self.spp and (left := self._left(share)) is not None:
            text += f". About {left} left"
        self.progress.emit(text)
        self.share.emit(text, share)

    def _left(self, share: float) -> str | None:
        """How long the rest takes, from the pace since the first samples came back (the start-up before them is not counted)."""
        now = time.monotonic()
        if share <= 0.0:
            self._pace = None
            return None
        if self._pace is None:
            self._pace = (now, share)
            return None
        t0, s0 = self._pace
        if now - t0 < 3.0 or share - s0 < 0.01:
            return None
        return took((1.0 - share) * (now - t0) / (share - s0))

    def _status(self, job: int, done: int) -> str:
        n = len(self.jobs)
        frame = self.jobs[min(job, n - 1)]["frame"] if n else 0
        what = f"frame {frame}" if n == 1 else f"frame {frame} ({job + 1} of {n})"
        if job == 0 and done == 0:
            return f"Preparing {what}. The first render after the app starts can take a few minutes"
        if done >= self.spp:
            return f"Finishing {what}: {'denoising and ' if self.denoise else ''}saving"
        return f"Rendering {what}: {done} of {self.spp} samples"

    def _goes_on(self) -> bool:
        """Whether something is kept of the picture that was stopped: the next render starts from there."""
        from ..render.tiles import folder_for

        if len(self.results) >= len(self.jobs):
            return False
        job = self.jobs[len(self.results)]
        return any(folder_for(job["exr"] or job["png"]).glob("tile_*.npz"))

    def _on_line(self, line: str) -> None:
        kind, _, rest = line.partition(" ")
        if kind == "RENDER_PROGRESS":
            job, done, self.spp = (int(x) for x in rest.split())  # its count runs past Max Samples with Glass Samples
            self._report(job, done)
        elif kind in ("RENDER_DONE", "RENDER_FAILED"):
            self.results.append(json.loads(rest))
        elif kind == "RENDER_EXIT":
            code = json.loads(rest)["code"]
            self.proc = None
            if code != 0 and len(self.results) < len(self.jobs):  # stopped in the middle of a frame
                RO.unclaim(self.jobs[len(self.results)]["files"])
            out = {"jobs": self.jobs, "results": self.results, "notes": self.notes, "code": code,
                   "stopped": self._stopped, "goes_on": self._stopped and self._goes_on()}
            self._stopped = False
            if self.tmp is not None:
                self.tmp.cleanup()
                self.tmp = None
            self.finished.emit(out)

    def stop(self, now: bool = False) -> bool:
        """Stops the render: the worker keeps what it has of the picture first, within STOP_WAIT_MS. ``now``, or asked again: at once."""
        p = self.proc
        if p is None or p.poll() is not None:
            return False
        if self._stopped or now or self.tmp is None:
            self._stopped = True
            p.kill()
            return True
        self._stopped = True
        self.progress.emit("Stopping")
        try:
            (Path(self.tmp.name) / O.STOP_FILE).touch()
        except OSError:
            p.kill()
        QTimer.singleShot(STOP_WAIT_MS, self, lambda: p.kill() if p is self.proc and p.poll() is None else None)
        return True


def took(seconds: float) -> str:
    """A length of time as a person says it: 40 seconds, 12 minutes, 2 h 5 min."""
    s = max(1, round(seconds))
    if s < 90:
        return f"{s} second{'' if s == 1 else 's'}"
    m = round(s / 60)
    return f"{m} minutes" if m < 90 else f"{m // 60} h {m % 60} min"


def _three(v) -> tuple[float, float, float]:
    a = [float(x) for x in v] if isinstance(v, (list, tuple)) else [0.0, 0.0, 0.0]
    return a[0], a[1], a[2]


# -- dialogs --------------------------------------------------------------------------------------------------------
class RenderPage(QWidget):
    """The Render page of the sidebar: start a render, then how it is made, in Blender's boxes. ``output_page`` is the Output page beside
    it: the picture's size, its frames and its files. A change is in the scene at once, as one undo step."""

    SHUT = ("Time Stretching", "Rolling Shutter", "Fast GI Approximation", "Curves", "Glare", "Metadata", "Performance", "Clamping", "Caustics", "Lights", "Advanced")  # what few renders change

    def __init__(self, window):
        super().__init__(window)
        from .option_form import OptionForm
        from .render_box import RenderBox

        self.win = window
        self.setObjectName("renderPanel")
        outer = QVBoxLayout(self)
        self.box = RenderBox(window)
        outer.addWidget(self.box)
        self.form = OptionForm(RO.page(), self._scene(), self._set, name="renderOptions", shut=self.SHUT, inside=RO.INSIDE)
        outer.addWidget(self.form, 1)
        self.output_form = OptionForm(RO.page(output=True), self._scene(), self._set, name="outputOptions", shut=self.SHUT, inside=RO.INSIDE)
        self.output_page = OutputPage(self)
        self.format = QComboBox()
        self.format.setObjectName("renderFileFormat")
        for end, name in RO.FORMATS.items():
            self.format.addItem(name, end)
        self.format.setToolTip("What kind of file is written. The settings below follow it")
        self.format.activated.connect(lambda _i: self._set_format(self.format.currentData()))
        self.fps = self._number("Frame Rate", 1.0, 1000.0, 1.0, " fps", (12.0, 120.0), lambda v: window._edit("__settings__", "fps", None, v))
        self.exposure = self._number("Exposure", -32.0, 32.0, 0.1, " EV", (-5.0, 5.0), lambda v: window.send("set_lighting", exposure=v))
        self.exposure.setToolTip("How bright the picture is: 1 is twice as bright. The views show it too")
        self.first, self.last = (self._number(f"Frame {w}", 0.0, 100_000.0, 1.0, "", (0.0, 500.0), lambda _v: window.set_play_range(
            int(self.first.value()), int(max(self.first.value() + 1, self.last.value())))) for w in ("Start", "End"))
        for s, tip in ((self.first, "The first frame an animation renders and plays"), (self.last, "The last frame an animation renders and plays")):
            s.setDecimals(0)
            s.setToolTip(tip)
        for group, at, word, w in (("Frame Range", 0, "Frame Start", self.first), ("Frame Range", 1, "End", self.last), ("Output", 1, "File Format", self.format), ("Format", None, "Frame Rate", self.fps),
                                   ("Color Management", 3, "Exposure", self.exposure)):
            self._own_row(group, at, word, w)
        self._show_own()

    def forms(self) -> tuple:
        return self.form, self.output_form

    def values(self) -> dict:
        """What both pages show."""
        return {**self.form.values(), **self.output_form.values()}

    def camera_box(self) -> PropPanel:
        """What renders look through (Scene > Camera): the active camera, or the viewport, as it moves or as it was."""
        scene = self.win.engine.scene
        use = camera_of(scene, float(self.win.slider.value())) if hasattr(self.win, "slider") else ""
        fixed = scene.render.camera
        label = QLabel(str(scene.graph["nodes"][use]["params"].get("name") or use) if use else
                       "Viewport" if fixed is None else "View locked at {:.2f}, {:.2f}, {:.2f}".format(*_three(fixed["eye"])))
        label.setWordWrap(True)
        box = PropPanel("Camera")
        cameras = self.win.camera_view.cameras() if getattr(self.win, "camera_view", None) is not None else {}
        if cameras:  # Blender's Scene > Camera: the field that picks the active one
            pick = QComboBox()
            pick.setObjectName("sceneCamera")
            pick.setAccessibleName("Camera")
            pick.addItem("None (use the viewport)", "")
            for node, p in cameras.items():
                pick.addItem(str(p.get("name") or node), node)
            pick.setCurrentIndex(max(pick.findData(use), 0))
            pick.setToolTip("The active camera: what renders look through")
            pick.activated.connect(lambda _i: self.win.send("use_camera", camera=pick.currentData()))
            box.body_layout.addWidget(pick)
            if use:
                return box
        box.body_layout.addWidget(label)
        if use:
            label.setToolTip("The active camera (Cameras page)")
            return box
        row = QHBoxLayout()
        for name, word, tip, do in (("renderLockCamera", "Lock to Current View", "Every render uses the view as it is now, wherever the viewport goes next", self.lock_camera),
                                    ("renderFreeCamera", "Follow Viewport", "Each render uses the viewport's camera as it is at that moment", self.free_camera)):
            b = QPushButton(word)
            b.setObjectName(name)
            b.setToolTip(tip)
            b.clicked.connect(do)
            b.setEnabled(do != self.free_camera or fixed is not None)
            row.addWidget(b)
        box.body_layout.addLayout(row)
        return box

    def _number(self, name: str, lo: float, hi: float, step: float, unit: str, usual: tuple[float, float], send) -> QDoubleSpinBox:
        s = RealSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(3)
        s.setSingleStep(step)
        s.setSuffix(unit)
        s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        s.setAccessibleName(name)
        slider(s, *usual)

        def take() -> None:
            s.lineEdit().setModified(False)
            if s.value() != s.property("said"):  # (what the field showed: 23.976 stays the scene's own 23.976023...)
                s.setProperty("said", s.value())
                send(s.value())

        s.editingFinished.connect(take)
        return s

    def _own_row(self, group: str, at: int | None, word: str, field: QWidget) -> None:
        """A setting that isn't in the render options, as one more row of a box."""
        form = self.output_form if group in RO.OUTPUT else self.form
        lay = form.boxes[group].body_layout
        line = QHBoxLayout()
        line.setContentsMargins(2, 0, 0, 0)
        line.setSpacing(8)
        line.addSpacing(8)  # under the names of the rows, which have room for their changed bar
        name = QLabel(word)
        name.setFixedWidth(max(r.label.width() for r in form.rows.values()))
        line.addWidget(name)
        line.addWidget(field, 1)
        lay.insertLayout(lay.count() if at is None else at, line)

    def _show_own(self) -> None:
        scene = self.win.engine.scene
        self.format.setCurrentIndex(self.format.findData(RO.ending(self.output_form.values()["output"])))
        span = getattr(self.win, "slider", None)
        for s, v in (*(((self.first, span.range_in), (self.last, span.range_out)) if span is not None else ()), (self.fps, scene.settings.fps), (self.exposure, self.win.engine.get_lighting().get("exposure") or 0.0)):
            if not s.lineEdit().isModified() and not getattr(s, "dragging", False):  # not while it is being typed or dragged
                s.setValue(float(v))
                s.setProperty("said", s.value())

    def _set_format(self, end: str) -> None:
        path = Path(self.output_form.values()["output"])
        if RO.ending(str(path)) != end:
            stem = re.sub(r"[_.-]?#+$", "", path.stem) or "shot"
            self._send(output=path.with_name((stem if end in RO.VIDEOS else f"{stem}_####") + end).as_posix())  # one file, or one a frame
            self.reload()

    def _scene(self) -> dict:
        rs = self.win.engine.scene.render
        return {**{k: getattr(rs, k) for k in RO.FIELDS}, **RO.of(rs)}

    def _set(self, key: str, value) -> None:
        self._send(**{key: value})

    def _send(self, **values) -> bool:
        from ..core.commands import CommandError

        try:
            self.win.engine.set_render_settings(**values)
            self.win.camera_view.sync()  # the frame drawn in the view: its size, crop and look
        except CommandError as e:
            self.win.notice(str(e), 6000)
            self.reload()  # refused: the page says what the scene has
            return False
        return True

    def reload(self) -> None:
        """Show the scene's render settings (after an undo or a loaded scene)."""
        for form in self.forms():
            form.load(self._scene())
        self._show_own()

    def showEvent(self, e) -> None:
        self.reload()
        super().showEvent(e)

    def lock_camera(self, *_) -> None:
        w, h = render_shape(self.win.engine.scene)
        self._send(camera=self.win.viewport.view_aim(w / h))
        self.win.show_props("scene")

    def free_camera(self, *_) -> None:
        self._send(camera=None)
        self.win.show_props("scene")

    def commit(self) -> bool:
        """Before a render: a number still being typed counts. False: it was refused (and said)."""
        w = QApplication.focusWidget()
        if isinstance(w, (QAbstractSpinBox, QLineEdit)) and (self.isAncestorOf(w) or self.output_page.isAncestorOf(w)):
            if isinstance(w, QAbstractSpinBox):
                w.interpretText()
            w.editingFinished.emit()
        until = time.monotonic() + 10.0
        while self.win.pending and time.monotonic() < until:  # the frame rate and the exposure go through the window's queue
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents, 20)
        now = self._scene()
        return all(now[k] == v for k, v in self.values().items())


class OutputPage(QWidget):
    """The Output page of the sidebar: Blender's Output tab."""

    def __init__(self, page: RenderPage):
        super().__init__()
        self.page = page
        self.setObjectName("outputPanel")
        lay = QVBoxLayout(self)
        lay.addWidget(page.output_form)

    def showEvent(self, e) -> None:
        self.page.reload()
        super().showEvent(e)


def render_main(argv: list[str]) -> int:
    """``python -m orrunfx.app --render <jobs>``: the render worker."""
    return O.worker_main(argv)


__all__ = ["FinalRender", "RenderPage", "render_main", "shot_from_view"]
