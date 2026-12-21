# SPDX-License-Identifier: GPL-3.0-or-later
"""PNG in and out for the terrain (heights, map pictures, mask images), with Qt's QImage: Qt is a core dependency
and Pillow is not. Only QtGui's image classes are used, so no window or display is needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_png(path, arr: np.ndarray) -> Path:
    """uint8 grey or RGB, or uint16 grey (h, w[, 3]) as a PNG. Row 0 is the top of the picture."""
    from PySide6.QtGui import QImage

    a = np.ascontiguousarray(arr)
    h, w = a.shape[:2]
    c = 1 if a.ndim == 2 else a.shape[2]
    fmt = {(1, np.uint8): QImage.Format.Format_Grayscale8, (3, np.uint8): QImage.Format.Format_RGB888,
           (1, np.uint16): QImage.Format.Format_Grayscale16}[(c, a.dtype.type)]
    buf = a.tobytes()  # kept alive until the save
    img = QImage(buf, w, h, int(a.strides[0]), fmt)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not img.save(str(p)):  # format from the .png suffix
        raise OSError(f"could not write {p}")
    return p


def read_grey(path) -> np.ndarray:
    """An image as grey floats in [0, 1] (16-bit kept as 16-bit), row 0 at the top. Raises OSError."""
    from PySide6.QtGui import QImage

    im = QImage(str(path))
    if im.isNull():
        raise OSError("not an image Qt can read")
    deep = im.depth() >= 16 and im.isGrayscale()
    im = im.convertToFormat(QImage.Format.Format_Grayscale16 if deep else QImage.Format.Format_Grayscale8)
    h, w = im.height(), im.width()
    dt, scale = (np.uint16, 65535.0) if deep else (np.uint8, 255.0)
    rows = np.frombuffer(im.constBits(), dt, count=im.bytesPerLine() // np.dtype(dt).itemsize * h).reshape(h, -1)
    return rows[:, :w].astype(np.float64) / scale


def read_rgb(path) -> np.ndarray:
    """An image as (h, w, 3) uint8, row 0 at the top (for tests and tools)."""
    from PySide6.QtGui import QImage

    im = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    h, w = im.height(), im.width()
    rows = np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * h).reshape(h, -1)
    return rows[:, : w * 3].reshape(h, w, 3).copy()
