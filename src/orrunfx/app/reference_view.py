# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference pictures in the 3D view (node ``reference_picture``): which picture shows at a frame, where its corners stand and from
where it is seen. The viewport keeps them in its list of empties, with a :class:`Shown` as how they are drawn."""

from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import dataclass

import numpy as np

from ..core.placing_nodes import picture_number
from ..core.render_options import VIDEOS
from .camera_view import BackPicture

STRAIGHT = math.cos(math.radians(5.0))  # Only Axis Aligned: the view's Top stops four degrees short of straight down


@dataclass(eq=False)
class Shown:
    """One picture as it stands: ``corners`` in its object's own place (lower left, lower right, upper right, upper left)."""

    image: np.ndarray | None  # (h, w, 4) uint8; None when the file can't be read
    corners: np.ndarray
    opacity: float
    depth: str
    side: str
    axis_aligned: bool

    def outline(self, M: np.ndarray) -> np.ndarray:
        """Its edge as line pairs in the world, with a cross when there is no picture to show."""
        k = [0, 1, 1, 2, 2, 3, 3, 0] + ([0, 2, 1, 3] if self.image is None else [])
        return self.placed(M)[k].astype(np.float32)

    def placed(self, M: np.ndarray) -> np.ndarray:
        return self.corners @ M[:3, :3].T + M[:3, 3]

    def seen(self, M: np.ndarray, cam) -> bool:
        """Whether a view shows it at all."""
        if self.image is None or self.opacity <= 0.0:
            return False
        P = self.placed(M)
        n = np.cross(P[1] - P[0], P[3] - P[0])
        size = float(np.linalg.norm(n))
        if size <= 0.0:
            return False
        if self.side != "both" and (float(n @ (cam.eye() - P.mean(0))) > 0.0) != (self.side == "front"):
            return False
        return not self.axis_aligned or abs(float(n @ cam.basis()[0])) >= STRAIGHT * size

    def hit(self, M: np.ndarray, o, d) -> float | None:
        """How far along a ray it is met, on a part of the picture that is not clear."""
        P = self.placed(M)
        u, v = P[1] - P[0], P[3] - P[0]
        det = float(np.cross(u, v) @ np.cross(u, v))
        n = np.cross(u, v)
        along = float(n @ np.asarray(d, float))
        if self.image is None or det <= 0.0 or abs(along) < 1e-12:
            return None
        t = float(n @ (P[0] - o)) / along
        q = np.asarray(o, float) + t * np.asarray(d, float) - P[0]
        a, b = float(np.cross(q, v) @ n) / det, float(np.cross(u, q) @ n) / det
        if t <= 0.0 or not (0.0 <= a < 1.0 and 0.0 <= b < 1.0):
            return None
        h, w = self.image.shape[:2]
        return t if self.image[min(int((1.0 - b) * h), h - 1), int(a * w), 3] > 12 else None


class ReferencePictures:
    """The pictures on show, each read once and again when its frame changes."""

    def __init__(self):
        self._files: dict[str, BackPicture] = {}
        self._first: dict[str, int] = {}

    def keep_only(self, keys) -> None:
        for k in set(self._files) - set(keys):
            del self._files[k]

    def shown(self, key: str, p: dict, frame: float, fps: float) -> Shown:
        path = str(p["picture"]).strip()
        number = picture_number(p, frame)
        if "#" in path and not path.lower().endswith(VIDEOS):
            number += self._first_of(path)
        img = self._files.setdefault(key, BackPicture()).at(path, number, fps) if path else None
        h, w = img.shape[:2] if img is not None else (1, 1)
        size = float(p["size"]) / max(w, h)
        x0, y0 = float(p["offset_x"]) * w * size, float(p["offset_y"]) * h * size
        x1, y1 = x0 + w * size, y0 + h * size
        return Shown(img, np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]), float(p["opacity"]), str(p["depth"]),
                     str(p["side"]), bool(p["axis_aligned"]))

    def _first_of(self, path: str) -> int:
        """The lowest number of a sequence's files: name_1001.png is its first picture, not its thousandth."""
        if path not in self._first:
            n = path.count("#")
            there = glob.glob(glob.escape(path).replace("#" * n, "[0-9]" * n)) if "#" * n in path else []
            at = path.find("#") - len(path)  # from the end
            got = [int(m.group()) for f in there if (m := re.fullmatch(r"\d+", f[at:at + n or None]))]
            if not got:
                return 0
            self._first[path] = min(got)
        return self._first[path]


def is_picture_file(path: str) -> bool:
    """A file that dropping into the view makes a reference picture of."""
    return os.path.splitext(path)[1].lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", *VIDEOS)
