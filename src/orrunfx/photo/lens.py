# SPDX-License-Identifier: GPL-3.0-or-later
"""The camera a photo was taken with, as numbers: where it stood, how it was turned, and its lens.

Places in a photo are pixels from its top left corner. The lens is the renderer's (``orrunrender.lens``), so a camera found here
renders the same picture: shift in picture widths, and distortion ``k1``, ``k2`` over half the picture's width."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class PhotoCamera:
    """``turn``: rows are the camera's right, up and forward in the world. ``focal``: in half picture widths."""

    size: tuple[int, int]
    eye: np.ndarray = field(default_factory=lambda: np.zeros(3))
    turn: np.ndarray = field(default_factory=lambda: np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]))
    focal: float = 2.0
    shift: tuple[float, float] = (0.0, 0.0)
    bend: tuple[float, float] = (0.0, 0.0)

    # -- pixels and slopes --------------------------------------------------------------------------------------------
    def slopes(self, px) -> np.ndarray:
        """(n, 2) pixels -> how far right and up of forward the light came from, per unit forward."""
        w, h = self.size
        p = np.asarray(px, float).reshape(-1, 2)
        f = np.stack([2.0 * p[:, 0] / w - 1.0, (h - 2.0 * p[:, 1]) / w], 1)
        return (bent(f, self.bend) + 2.0 * np.asarray(self.shift)) / self.focal

    def rays(self, px) -> np.ndarray:
        """(n, 3) unit directions in the world."""
        s = self.slopes(px)
        d = np.concatenate([s, np.ones((len(s), 1))], 1) @ self.turn
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """World points -> (n, 2) pixels, and how far in front of the camera each is (not seen at 0 and under)."""
        c = (np.asarray(points, float).reshape(-1, 3) - self.eye) @ self.turn.T
        z = c[:, 2]
        flat = c[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None] * self.focal - 2.0 * np.asarray(self.shift)
        f = straight(flat, self.bend)
        w, h = self.size
        return np.stack([(f[:, 0] + 1.0) * w / 2.0, (h - f[:, 1] * w) / 2.0], 1), z

    # -- as the app writes a camera -------------------------------------------------------------------------------------
    def fov(self) -> float:
        """The vertical angle in degrees."""
        w, h = self.size
        return math.degrees(2.0 * math.atan(h / w / self.focal))

    def pose(self, reach: float = 10.0) -> dict:
        """{eye, target, roll (degrees)} of a Camera Body."""
        right, _up, ahead = self.turn
        level = np.cross(ahead, [0.0, 0.0, 1.0])
        if np.linalg.norm(level) < 1e-6:
            level = np.cross(ahead, [0.0, 1.0, 0.0])
        level /= np.linalg.norm(level)
        over = np.cross(level, ahead)
        return {"eye": self.eye.tolist(), "target": (self.eye + reach * ahead).tolist(),
                "roll": math.degrees(math.atan2(float(right @ over), float(right @ level)))}

    def scaled(self, size: tuple[int, int]) -> PhotoCamera:
        """The same camera for the photo at another size."""
        return replace(self, size=(int(size[0]), int(size[1])))


def bent(p: np.ndarray, k: tuple[float, float]) -> np.ndarray:
    """Where an undistorted lens would show what the photo shows at ``p`` (half widths from the middle)."""
    if not any(k):
        return p
    r2 = (p * p).sum(-1, keepdims=True)
    return p * (1.0 + r2 * (k[0] + r2 * k[1]))


def straight(q: np.ndarray, k: tuple[float, float]) -> np.ndarray:
    """The inverse of :func:`bent`. Past the place where the lens folds back there is no answer: far outside the photo."""
    if not any(k):
        return q
    r = np.linalg.norm(q, axis=-1)
    grid = np.linspace(0.0, 3.0, 3001)
    g = grid * (1.0 + grid**2 * (k[0] + grid**2 * k[1]))
    fold = np.flatnonzero(np.diff(g) <= 0)
    n = int(fold[0]) + 1 if len(fold) else len(g)
    s = np.interp(r, g[:n], grid[:n], right=1e3)
    for _ in range(2):  # Newton: from the table's thousandth to exact
        ok = s < 3.0
        f = s * (1.0 + s**2 * (k[0] + s**2 * k[1])) - r
        d = 1.0 + s**2 * (3.0 * k[0] + 5.0 * s**2 * k[1])
        s = np.where(ok & (np.abs(d) > 1e-6), s - f / np.where(np.abs(d) > 1e-6, d, 1.0), s)
    return q * (s / np.maximum(r, 1e-12))[..., None]


def looking(eye, target, up=(0.0, 0.0, 1.0), roll: float = 0.0) -> np.ndarray:
    """The ``turn`` of a camera at ``eye`` that looks at ``target``, leaned by ``roll`` degrees (Camera Body's)."""
    f = np.subtract(target, eye).astype(float)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-9:
        r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    a = math.radians(roll)
    return np.stack([r * math.cos(a) + u * math.sin(a), u * math.cos(a) - r * math.sin(a), f])


def of_view(cam: dict, size: tuple[int, int]) -> PhotoCamera:
    """From what ``core.render_camera.camera_at`` says: {eye, target, up, fov, lens}."""
    lens = cam.get("lens") or {}
    w, h = size
    return PhotoCamera(size, np.asarray(cam["eye"], float), looking(cam["eye"], cam["target"], cam.get("up", (0, 0, 1))),
                       h / w / math.tan(math.radians(0.5 * float(cam["fov"]))),
                       (float(lens.get("shift_x", 0.0)), float(lens.get("shift_y", 0.0))), (float(lens.get("k1", 0.0)), float(lens.get("k2", 0.0))))
