# SPDX-License-Identifier: GPL-3.0-or-later
"""Looking through a scene's camera in the viewport (docs/CAMERAS.md "The view"): the camera the view draws with, its frame with
surround, guides and safe areas, and the camera bodies drawn in the scene.

``ShotCamera`` stands in for the viewport's orbit camera, so every tool that picks, draws or drags through ``viewport.camera``
works through the lens too. The picture sits inside the view with room round it; ``layout`` says where."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor

from .. import lengths
from ..camera import optics as O
from ..core import view_options as VO
from .theme import TOKENS
from .viewport import OrbitCamera

SHARP = {"red": (1.0, 0.16, 0.12), "green": (0.2, 1.0, 0.3), "blue": (0.25, 0.5, 1.0), "yellow": (1.0, 0.85, 0.1), "white": (1.0, 1.0, 1.0)}


class ShotCamera(OrbitCamera):
    """``pose`` is core/render_camera.camera_at's answer, ``size`` the whole picture's (width, height) in pixels."""

    def __init__(self, node: str, name: str, pose: dict, size: tuple[int, int], view: dict | None = None, eye_side: str = "middle"):
        super().__init__()
        self.node, self.name, self.side = node, name, eye_side
        self.view = view or VO.DEFAULTS
        self.centred = False  # the lens's axis in the middle of the view, wherever that puts the frame (Rendered)
        self.inset = (0.0, 0.0, 0.0, 0.0)  # left, top, right, bottom pixels a drawer covers
        self.set_pose(pose, size)

    def set_pose(self, pose: dict, size: tuple[int, int]) -> None:
        self.pose, self.size = pose, (int(size[0]), int(size[1]))
        self.lens = pose.get("lens") or {}
        self._eye_at = np.asarray(pose["eye"], float)
        self._look = np.asarray(pose["target"], float)
        self._up = np.asarray(pose.get("up", (0.0, 0.0, 1.0)), float)
        self.frame_fov = math.radians(float(pose.get("fov", 40.0)))
        self._apart()
        d = self._look - self._eye_at
        self.distance = max(float(np.linalg.norm(d)), 1e-4)
        self.yaw, self.pitch = math.atan2(d[1], d[0]), -math.asin(float(np.clip(d[2] / self.distance, -1.0, 1.0)))
        self.fov = self.frame_fov

    def _apart(self) -> None:
        """One eye of a 3D pair (off-axis: the sensor's shift is in :attr:`shift`)."""
        self.shift = (float(self.lens.get("shift_x", 0.0)), float(self.lens.get("shift_y", 0.0)) * self.size[0] / self.size[1])
        g: dict = {**O.PLAIN, **self.lens}
        if self.side not in ("left", "right") or g["stereo"] == "off":
            return
        sign = -1.0 if self.side == "left" else 1.0
        h = 0.0005 * g["eye_distance"] * (sign + {"left": 1.0, "right": -1.0}.get(g["pivot"], 0.0))
        f, r, _u = self._axes()
        self._eye_at = self._eye_at + h * r
        if g["stereo"] == "toe_in":
            self._look = self._eye_at - h * r + f * g["converge"]
            return
        self._look = self._look + h * r
        if g["stereo"] == "off_axis":
            wide = 2.0 * g["converge"] * math.tan(0.5 * self.frame_fov) * self.size[0] / self.size[1]
            self.shift = (self.shift[0] - h / wide, self.shift[1])

    def eyes(self) -> tuple:
        """(left, right) of this view when it is to be looked at with red cyan glasses, else ()."""
        if self.side != "glasses" or {**O.PLAIN, **self.lens}["stereo"] == "off":
            return ()
        out = []
        for side in ("left", "right"):
            c = ShotCamera(self.node, self.name, self.pose, self.size, self.view, side)
            c.inset = self.inset
            out.append(c)
        return tuple(out)

    @property
    def target(self) -> np.ndarray:
        return self._look

    @target.setter
    def target(self, v) -> None:  # panning and drawers move the orbit camera only: a shot's camera stays where the shot has it
        if not hasattr(self, "pose"):
            self._look = np.asarray(v, float)

    def _key(self) -> tuple:
        return (*self._eye_at.tolist(), *self._look.tolist(), *self._up.tolist())

    def eye(self) -> np.ndarray:
        return self._eye_at.copy()

    def _axes(self):
        f = self._look - self._eye_at
        f = f / np.linalg.norm(f)
        r = np.cross(f, self._up)
        if np.linalg.norm(r) < 1e-9:  # straight up or down
            r = np.cross(f, [0.0, 1.0, 0.0])
        r = r / np.linalg.norm(r)
        return f, r, np.cross(r, f)

    def basis(self):
        return self._axes()

    # -- the frame inside the view ------------------------------------------------------------------------------------
    def layout(self, w: float, h: float) -> tuple[float, float, float, float]:
        """(x, y, width, height) of the camera's picture in a view of ``w`` by ``h`` pixels."""
        left, top, right, bottom = self.inset
        vw, vh = max(16.0, w - left - right), max(16.0, h - top - bottom)
        ratio = self.size[0] / self.size[1]
        fw = min(vw, vh * ratio) * self.view["fill"]
        fh = fw / ratio
        if self.centred:
            return 0.5 * w - (0.5 - self.shift[0]) * fw, 0.5 * h - (0.5 + self.shift[1]) * fh, fw, fh
        return left + 0.5 * (vw - fw) + self.view["offset_x"] * vw, top + 0.5 * (vh - fh) - self.view["offset_y"] * vh, fw, fh

    def fit(self, w: float, h: float) -> tuple[float, float, float]:
        """(x, y, s): the pixel the lens points at and how many pixels one unit of slope is. Sets ``fov`` to the whole view's."""
        x, y, fw, fh = self.layout(w, h)
        s = 0.5 * fh / math.tan(0.5 * self.frame_fov)
        self.fov = 2.0 * math.atan(0.5 * h / s)
        return x + (0.5 - self.shift[0]) * fw, y + (0.5 + self.shift[1]) * fh, s

    def off_centre(self, w: float, h: float) -> tuple[float, float]:
        x, y, _s = self.fit(w, h)
        return 2.0 * x / w - 1.0, 1.0 - 2.0 * y / h

    def project(self, p: np.ndarray, w: int, h: int):
        f, r, u = self.basis()
        x, y, s = self.fit(w, h)
        rel = np.atleast_2d(p) - self._eye_at
        z = rel @ f
        zc = np.maximum(z, 1e-4)
        return np.stack([x + (rel @ r) / zc * s, y - (rel @ u) / zc * s], 1), z

    def ray(self, x: float, y: float, w: int, h: int):
        f, r, u = self.basis()
        cx, cy, s = self.fit(w, h)
        d = f + ((x - cx) / s) * r + ((cy - y) / s) * u
        return self.eye(), d / np.linalg.norm(d)

    def set_view(self, name: str) -> None:
        pass

    def frame(self, lo, hi) -> bool:
        return False  # framing moves the orbit camera only

    # -- focus ------------------------------------------------------------------------------------------------------------
    def focus(self) -> float:
        return float(self.lens.get("focus", 0.0)) or float(np.linalg.norm(self._look - self._eye_at))

    def blur(self, px_per_slope: float) -> float:
        """The blur's diameter in pixels is this times |1 / depth - 1 / focus|."""
        f = float(self.lens.get("fstop", 0.0))
        return 0.0 if f <= 0.0 else px_per_slope * 0.001 * O.focal_of(self.lens, self.size[0] / self.size[1]) / f

    def orbit(self, low: bool = False) -> OrbitCamera:
        """An orbit camera at the same place, for leaving the shot without a jump. ``low``: it may look up as steeply as the camera does."""
        out = OrbitCamera()
        out.yaw, out.pitch, out.distance, out.fov = self.yaw, float(np.clip(self.pitch, -1.5 if low else -0.2, 1.5)), self.distance, self.frame_fov
        out.target = self._look.copy()
        return out

    def words(self) -> str:
        mm = O.focal_of(self.lens, self.size[0] / self.size[1]) if self.lens else O.focal_for({}, self.size[0] / self.size[1], math.degrees(self.frame_fov))
        kind = self.lens.get("kind", "perspective")
        out = f"{self.name}   {mm:.0f} mm" if kind == "perspective" else f"{self.name}   {kind.replace('_', ' ')}"
        if self.lens.get("fstop"):
            out += f"  f/{self.lens['fstop']:g}  focus {lengths.words(self.focus())}"
        return out + f"   {self.size[0]} × {self.size[1]}"


# -- what is drawn over the picture ------------------------------------------------------------------------------------
def outline(p, x: float, y: float, w: float, h: float, line: QColor, alpha: float) -> None:
    """A thin box: what a render of the free view takes."""
    c = QColor(line)
    c.setAlphaF(alpha)
    for a, b, a1, b1 in ((x, y, x + w, y), (x + w, y, x + w, y + h), (x + w, y + h, x, y + h), (x, y + h, x, y)):
        draw_line(p, a, b, a1, b1, c, 1.0)


def paint_frame(p, cam: ShotCamera, w: float, h: float, x0: float = 0.0, y0: float = 0.0, line: QColor | None = None) -> None:
    """Surround, outline, guides, safe areas, crop, sensor and the name over one view of a camera. ``p`` is a QPainter or the
    GPU text painter (both draw these calls)."""
    g = cam.view
    x, y, fw, fh = cam.layout(w, h)
    x, y = x + x0, y + y0
    line = QColor(line or "white")
    if g["surround"] > 0.0:
        dark = QColor(TOKENS["vp.matte"])
        dark.setAlphaF(float(g["surround"]))
        left, top = min(max(x, x0), x0 + w), min(max(y, y0), y0 + h)
        right, bottom = min(max(x + fw, x0), x0 + w), min(max(y + fh, y0), y0 + h)
        for r in (QRectF(x0, y0, w, top - y0), QRectF(x0, bottom, w, y0 + h - bottom), QRectF(x0, top, left - x0, bottom - top),
                  QRectF(right, top, x0 + w - right, bottom - top)):  # fmt: skip
            if r.width() > 0 and r.height() > 0:
                p.fillRect(r, dark)

    def stroke(pts, alpha: float, width: float = 1.0) -> None:
        c = QColor(line)
        c.setAlphaF(alpha)
        for a, b, c1, d in pts:
            draw_line(p, x + a * fw, y + b * fh, x + c1 * fw, y + d * fh, c, width)

    def box(b, alpha: float, width: float = 1.0) -> None:
        a0, b0, a1, b1 = b
        stroke(((a0, b0, a1, b0), (a1, b0, a1, b1), (a1, b1, a0, b1), (a0, b1, a0, b0)), alpha, width)

    aspect = cam.size[0] / cam.size[1]
    if g["border"]:
        box((0.0, 0.0, 1.0, 1.0), 0.7)
    stroke(VO.guide_lines(g, aspect), float(g["guide_strength"]))
    for b in VO.safe_boxes(g):
        box(b, 0.45)
    crop = VO.crop_box(g, aspect)
    if crop is not None:
        dark = QColor(TOKENS["vp.matte"])
        dark.setAlphaF(0.35)
        a0, b0, a1, b1 = crop
        for r in ((0.0, 0.0, 1.0, b0), (0.0, b1, 1.0, 1.0), (0.0, b0, a0, b1), (a1, b0, 1.0, b1)):
            if r[2] - r[0] > 1e-4 and r[3] - r[1] > 1e-4:
                p.fillRect(QRectF(x + r[0] * fw, y + r[1] * fh, (r[2] - r[0]) * fw, (r[3] - r[1]) * fh), dark)
        box(crop, 0.9)
    if g["sensor"]:
        got = sensor_box(cam)
        if got is not None:
            box(got, 0.35)
    if g["say"]:
        p.setPen(line)
        p.drawText(QRectF(x + 8, y + 6, max(60.0, fw - 16), 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, cam.words())


def draw_line(p, x0: float, y0: float, x1: float, y1: float, colour: QColor, width: float = 1.0) -> None:
    if hasattr(p, "line"):  # the GPU text painter
        p.line(x0, y0, x1, y1, colour, width)
        return
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPen

    p.setPen(QPen(colour, width))
    p.drawLine(QPointF(x0, y0), QPointF(x1, y1))


def sensor_box(cam: ShotCamera) -> tuple[float, float, float, float] | None:
    """The whole sensor round (or inside) the picture, in frame shares."""
    sw, sh = O.sensor_of(cam.lens)
    aspect = cam.size[0] / cam.size[1]
    size, wide = O.across(cam.lens, aspect)
    w, h = (sw / size, sh * aspect / size) if wide else (sw / (size * aspect), sh / size)
    return 0.5 - 0.5 * w, 0.5 - 0.5 * h, 0.5 + 0.5 * w, 0.5 + 0.5 * h


# -- cameras standing in the scene ---------------------------------------------------------------------------------------
def body_lines(cam: ShotCamera, size: float) -> np.ndarray:
    """(2 K, 3) line pairs: the camera as the pyramid of what it sees, with a mark on its upper side."""
    f, r, u = cam.basis()
    eye = cam.eye()
    half = math.tan(0.5 * cam.frame_fov)
    aspect = cam.size[0] / cam.size[1]
    k = size / max(half * max(aspect, 1.0), 0.3) * 0.5
    sx, sy = 2.0 * cam.shift[0] * half * aspect, 2.0 * cam.shift[1] * half
    corner = [eye + k * (f + (sx + a * half * aspect) * r + (sy + b * half) * u) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    top = eye + k * (f + sx * r + (sy + 1.35 * half) * u)
    out = []
    for i in range(4):
        out += [eye, corner[i], corner[i], corner[(i + 1) % 4]]
    return np.array([*out, corner[3], top, top, corner[2]])


def limit_lines(cam: ShotCamera, size: float) -> np.ndarray:
    """Line pairs: the line of sight from where the camera starts seeing to where it stops, and a cross where it focuses."""
    f, r, u = cam.basis()
    eye, near, far = cam.eye(), float(cam.lens.get("near", 0.0)), float(cam.lens.get("far", 0.0))
    d = cam.focus()
    at = eye + d * f
    k = 0.25 * size
    return np.array([eye + near * f, eye + (far or 1.5 * d) * f, at - k * r, at + k * r, at - k * u, at + k * u])


def stereo_faces(cam: ShotCamera, plane: bool, volume: bool) -> np.ndarray:
    """Line pairs of the depth-point plane and of the space both eyes of a 3D pair see."""
    g = {**O.PLAIN, **cam.lens}
    if g["stereo"] == "off" or not (plane or volume):
        return np.zeros((0, 3))
    f, r, u = cam.basis()
    half, aspect = math.tan(0.5 * cam.frame_fov), cam.size[0] / cam.size[1]
    out = []

    def ring(d: float, squeeze: float = 0.0):
        w, h = d * half * aspect - squeeze, d * half
        c = [cam.eye() + d * f + a * w * r + b * h * u for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            out.extend((c[i], c[(i + 1) % 4]))
        return c

    d = g["converge"]
    if plane:
        ring(d)
    if volume:
        lost = 0.0005 * g["eye_distance"]
        a, b = ring(0.5 * d, 0.5 * lost), ring(1.6 * d, 0.6 * lost)
        for p0, p1 in zip(a, b, strict=True):
            out.extend((p0, p1))
    return np.array(out)


__all__ = ["SHARP", "ShotCamera", "body_lines", "draw_line", "limit_lines", "paint_frame", "sensor_box", "stereo_faces"]
