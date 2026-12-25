# SPDX-License-Identifier: GPL-3.0-or-later
"""The window's cameras (docs/CAMERAS.md "The view"): looking through one, the others beside it, moving one by moving the view,
the picture behind the shot. Every change to the scene is one command (core/camera_commands.py), so it is one undo step."""

from __future__ import annotations

import math

import numpy as np

from ..camera import motion as M
from ..camera import solve as S
from ..core import render_options as RO
from ..core import view_options as VO
from ..core.nodegraph import GraphError
from ..core.render_camera import camera_at, camera_of
from .final_render import render_shape
from .shot_view import ShotCamera

IN_USE = ""  # look through whichever camera the shot uses, cuts included
SIDES = {"middle": "middle", "left": "left", "right": "right", "red cyan glasses": "glasses"}
PATH_POINTS = 2000


class CameraView:
    def __init__(self, window):
        self.win = window
        self.vp = window.viewport
        self.through: str | None = None  # None: the orbit camera; IN_USE; or a Camera node
        self.picture = BackPicture()
        self.problem = ""
        self._path_key: tuple = ()
        self._tell = None  # the panel's reload
        v = self.vp
        v.on_left_camera = self._left
        v.on_camera_moved = self._moved
        v.on_view_zoom = self._zoom
        v.on_view_pan = self._pan
        v.on_focus_pick = self._focus_pick
        v.camera_picture = self._picture
        v.one_view = self._one_view

    # -- what the scene holds ----------------------------------------------------------------------------------------------
    @property
    def scene(self):
        return self.win.engine.scene

    def frame(self) -> float:
        s = getattr(self.win, "slider", None)  # (the panel is built before the timeline)
        return float(s.value()) if s is not None else 0.0

    def strain(self, camera: str) -> list[str]:
        """What a 3D camera would strain eyes with (camera/optics.py), or nothing."""
        from ..camera import optics

        box = self.vp.scene_bounds()
        try:
            c = camera_at(self.win.engine.scene, self.frame(), camera, self.win.engine.motion) if camera else None
        except ValueError:
            return []
        if c is None or box is None or (c.get("lens") or {}).get("stereo", "off") == "off":
            return []
        r = self.win.engine.scene.render
        size = c.get("size") or (r.width, r.height)
        return optics.strain(c["lens"], math.tan(math.radians(0.5 * float(c["fov"]))) * size[0] / size[1], optics.nearest(c["eye"], np.subtract(c["target"], c["eye"]), *box))

    def cameras(self) -> dict[str, dict]:
        return S.cameras(self.scene)

    def _one_view(self) -> bool:
        w = self.win
        modes = [getattr(w, k, None) for k in ("sculpt_mode", "paint_mode", "rig_mode", "edit_mode", "curve_mode", "retopo_mode")]
        return any(getattr(m, "active", False) is True for m in modes) or getattr(getattr(w, "cut_mode", None), "cut", None) is not None

    def _shot(self, node: str, side: str = "middle") -> ShotCamera | None:
        scene = self.scene
        try:
            pose = camera_at(scene, self.frame(), node, self.win.engine.motion)
        except (GraphError, ValueError) as e:
            self.problem = str(e)
            return None
        if pose is None:
            return None
        w, h = RO.picture_size(scene.render, pose.get("size"))
        wide = round(w * float(RO.of(scene.render)["pixel_aspect"]))
        name = (self.cameras().get(node) or {}).get("name") or "Render camera"
        return ShotCamera(node, name, pose, (max(1, wide), h), VO.of(scene), side)

    # -- following the scene and the playhead -----------------------------------------------------------------------------------
    def sync(self) -> None:
        """The view's cameras at the frame on screen: after every edit and every move of the playhead."""
        v, scene, g = self.vp, self.scene, VO.of(self.scene)
        M.use(self.win.engine.motion)
        self.problem = ""
        known = self.cameras()
        v.view_options = g
        v.camera_in_use = use = camera_of(scene, self.frame())
        shots = {k: self._shot(k) for k in known}
        v.shot_cameras = [c for c in shots.values() if c is not None]
        v.camera_path = self._path(use) if g["paths"] else None
        if self.through is not None:
            node = use if self.through == IN_USE else self.through
            shot = self._shot(node, SIDES[g["eye"]]) if node in known or (not node and scene.render.camera is not None) else None
            if shot is None:
                self.through = None
                v.look_through(None)
            elif v._locked is None:  # (a locked drag is moving it now)
                shot.inset = getattr(v.camera, "inset", shot.inset) if v.looking_through() else shot.inset
                v.look_through(shot)
        had = len(v.side_cameras)
        v.side_cameras = self._beside(g, known, shots, use)
        if len(v.side_cameras) != had and getattr(v, "lift_now", None) is not None:
            v.set_view_lift(v.lift_now())
        v.update()

    def _beside(self, g: dict, known: dict, shots: dict, use: str) -> list[ShotCamera]:
        want = VO.PANES.index(g["panes"])
        if not want or not known:
            return []
        names = {p.get("name", ""): k for k, p in reversed(known.items())}
        here = getattr(self.vp.camera, "node", None) if self.vp.looking_through() else None
        spare = [k for k in ([use] if use else []) + [k for k in known if k != use] if k != here]
        picked = [names.get(g[f"pane_{i + 1}"]) for i in range(want)]
        spare = [k for k in spare if k not in picked]
        out = []
        for k in picked:
            k = k or (spare.pop(0) if spare else None)
            if k is not None and shots.get(k) is not None:
                out.append(shots[k])
        return out

    def _path(self, use: str) -> np.ndarray | None:
        """The line the camera in use takes over the play range (NaN-free; a cut starts a new camera, so only this one's part)."""
        scene = self.scene
        if not use and not (scene.anim and scene.render.camera):
            return None
        lo, hi = int(self.win.slider.range_in), int(self.win.slider.range_out)
        if hi <= lo:
            return None
        frames = np.unique(np.linspace(lo, hi, min(hi - lo + 1, PATH_POINTS)).round().astype(int))
        motion = self.win.engine.motion
        try:
            if use:
                p = S.path(scene, use, float(hi), motion)
                key = (id(p), lo, hi)
                if key == self._path_key[:3]:
                    return self._path_key[3]
                line = np.asarray(p.eye)[np.clip(frames - S.FIRST, 0, len(p.eye) - 1).astype(int)]
            else:
                key = (id(scene.anim), lo, hi)
                if key == self._path_key[:3]:
                    return self._path_key[3]
                line = np.array([c["eye"] for f in frames if (c := camera_at(scene, float(f), "", motion)) is not None])
        except (GraphError, ValueError):
            return None
        out = line if len(line) > 1 and np.ptp(line, 0).max() > 1e-4 else None
        self._path_key = (*key, out)
        return out

    # -- looking through ----------------------------------------------------------------------------------------------------------
    def look(self, node: str | None) -> bool:
        """Look through a Camera node, IN_USE (the shot's own, following its cuts) or None (the orbit camera)."""
        if node == IN_USE and not camera_of(self.scene, self.frame()) and self.scene.render.camera is None:
            known = self.cameras()
            if not known:
                self.win.notice("There is no camera yet: Cameras panel > New camera, or Ctrl+Alt+Num 0 makes one from this view", 6000)
                self._told()
                return False
            node = next(iter(known))
        self.through = node
        self.vp._locked = None
        if node is None:
            self.vp.look_through(None)
        self.sync()
        if node is not None and self.through is None and self.problem:
            self.win.notice(f"This camera can't be used yet: {self.problem}", 6000)
        self._told()
        return self.through == node

    def toggle(self) -> None:
        """Numpad 0: into the shot's camera and out again."""
        self.look(None if self.through is not None else IN_USE)

    def _left(self) -> None:
        self.through = None
        self.sync()
        self._told()

    def _told(self) -> None:
        if self._tell is not None:
            self._tell()

    # -- moving a camera with the view ---------------------------------------------------------------------------------------------
    def _aim(self, node: str, cam) -> None:
        args = {"camera": node, "eye": [round(float(x), 5) for x in cam.eye()], "target": [round(float(x), 5) for x in cam.target]}
        self.win.send("aim_camera", **args, frame=self.frame())

    def place(self, node: str) -> None:
        """Put a camera where the view is, turned to the middle of what a render of the view takes."""
        w, h = render_shape(self.scene)
        at = self.vp.view_aim(w / h)
        self.win.send("aim_camera", camera=node, eye=at["eye"], target=at["target"], frame=self.frame())

    def view_to_camera(self) -> None:
        """Ctrl+Alt+Numpad 0: put the camera where the view is now; with no camera, make one there."""
        v = self.vp
        w, h = render_shape(self.scene)
        at = v.view_aim(w / h)
        known = self.cameras()
        use = self.through or camera_of(self.scene, self.frame()) or next(iter(known), "")
        self.through = IN_USE
        if use:
            self.place(use)
            if not camera_of(self.scene, self.frame()):
                self.win.send("use_camera", camera=use)
        else:
            self.win.send("create_camera", **at)

    def add(self) -> None:
        """Add > Camera: a new camera that sees what the view shows now, and look through it."""
        w, h = render_shape(self.scene)
        self.show_new = True
        self.win.send("create_camera", **self.vp.view_aim(w / h))

    show_new = False  # the next camera made is looked through: a person asked for it here

    def _moved(self, shot, orbit, final: bool) -> None:
        """With the lock on: the camera follows the drag, and its place is set once it ends."""
        if final and shot.node:
            self._aim(shot.node, orbit)
        elif final:
            self.win.send("set_render_settings", camera={**(self.scene.render.camera or {}), "eye": orbit.eye().tolist(), "target": [float(x) for x in orbit.target],
                                                        "fov": math.degrees(shot.frame_fov)})

    def _set(self, **settings) -> None:
        self.win.send("set_view_settings", settings=settings)

    def _zoom(self, factor: float) -> None:
        g = VO.of(self.scene)
        self._live({"fill": round(float(np.clip(g["fill"] * factor, 0.1, 4.0)), 3)})

    def _pan(self, dx: float, dy: float) -> None:
        g = VO.of(self.scene)
        self._live({"offset_x": round(float(np.clip(g["offset_x"] + dx, -4, 4)), 4), "offset_y": round(float(np.clip(g["offset_y"] + dy, -4, 4)), 4)})

    def _live(self, new: dict) -> None:
        """How the frame sits in the view is not an edit: it is saved with the scene and never an undo step."""
        from dataclasses import replace

        r = self.scene.render
        self.scene.render = replace(r, viewing=VO.slim({**r.viewing, **new}))
        self.sync()

    def _focus_pick(self, point, cam) -> None:
        node = getattr(cam, "node", "") or camera_of(self.scene, self.frame())
        if not node:
            self.win.notice("Look through a camera to set what it focuses on", 4000)
            return
        self.win.send("focus_camera", camera=node, on=[round(float(x), 4) for x in point], frame=self.frame())
        self.win.notice("Focus set there", 2500)

    # -- the picture behind the shot -------------------------------------------------------------------------------------------------
    def _picture(self):
        g = self.vp.view_options
        if not g or not g["picture"] or not self.vp.looking_through():
            return None
        got = self.picture.at(g["picture"], self.frame() - g["picture_start"], float(self.scene.settings.fps))
        if self.picture.problem and self.picture.problem != getattr(self, "_said", ""):
            self._said = self.picture.problem
            self.win.notice(self.picture.problem, 6000)
        return got

    # -- the scene's commands ----------------------------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        if name in ("new_scene", "load_scene"):
            self.through, self._path_key = None, ()
            self.vp.look_through(None)
        if name == "create_camera" and self.show_new and isinstance(result, dict):
            self.show_new, self.through = False, result["camera"]
            self.win.notice(f"Looking through {result['name']}. Orbit to leave it, Numpad 0 to come back", 6000)
        self.sync()
        self._told()


class BackPicture:
    """A still, a numbered sequence (name_####.png) or a video, as (h, w, 4) uint8 pictures."""

    def __init__(self):
        self.key: tuple = ()
        self.last = None
        self.problem = ""
        self._video = None

    def at(self, path: str, frame: float, fps: float):
        from ..core.render_options import VIDEOS

        if path.lower().endswith(VIDEOS):
            key: tuple = (path, "video", max(0, round(frame)), fps)
        elif "#" in path:
            n = path.count("#")
            key = (path.replace("#" * n, f"{max(0, round(frame)):0{n}d}"), "still") if "#" * n in path else (path, "still")
        else:
            key = (path, "still")
        if key == self.key:
            return self.last
        self.key, self.problem = key, ""
        try:
            got = self._film(path, key[2] / fps) if key[1] == "video" else _still(key[0])
        except Exception as e:  # noqa: BLE001 - a missing or broken file must not stop the view
            got, self.problem = None, f"The picture behind the shot can't be shown: {e}"
        if got is not None or "#" not in path:  # a sequence's gap holds the last one
            self.last = got
        return self.last

    def _film(self, path: str, t: float):
        import av

        if self._video is None or self._video[0] != path:
            if self._video is not None:
                self._video[1].close()
            box = av.open(path)
            now: list = [None, -1.0]  # the picture last read and its time
            self._video = (path, box, box.streams.video[0], now)
        _p, box, stream, now = self._video
        if now[0] is None or not now[1] <= t <= now[1] + 1.0:  # a jump: from the key picture before it
            box.seek(int(max(t, 0.0) / stream.time_base), stream=stream)
        elif t == now[1]:
            return now[0]
        for f in box.decode(stream):
            now[0], now[1] = f, float(f.time or 0.0)
            if now[1] + 0.5 / float(stream.average_rate or 24) >= t:
                break
        return None if now[0] is None else now[0].to_ndarray(format="rgba")


def _still(path: str) -> np.ndarray:
    from PySide6.QtGui import QImage, QImageReader

    reader = QImageReader(path)
    reader.setAutoTransform(True)  # a phone's photo upright, as the Photo window reads it
    im = reader.read()
    if im.isNull():
        raise ValueError(f"{path} is not a picture this app can read")
    im = im.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * im.height()).reshape(im.height(), -1)[:, : 4 * im.width()].reshape(
        im.height(), im.width(), 4).copy()


__all__ = ["IN_USE", "BackPicture", "CameraView"]
