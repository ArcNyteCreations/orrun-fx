# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture channels: glTF keeps roughness and metal in one image (green and blue), FBX in two grey ones."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .model import Image, InterchangeError


def data_of(im: Image) -> bytes:
    """The image file's own bytes."""
    if im.data:
        return im.data
    try:
        return Path(im.path).read_bytes()
    except OSError as e:
        raise InterchangeError(f"texture {im.path or im.name}: {e.strerror or e}") from None


def kind_of(data: bytes) -> str:
    """"png" or "jpeg", else ""."""
    return "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpeg" if data[:3] == b"\xff\xd8\xff" else ""


def pixels(im: Image) -> np.ndarray:
    """(H, W, 4) uint8, top row first."""
    from PySide6.QtGui import QImage

    q = QImage.fromData(data_of(im))
    if q.isNull():
        raise InterchangeError(f"texture {im.name}: not an image this can read")
    q = q.convertToFormat(QImage.Format.Format_RGBA8888)
    a = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())
    return a[:, :q.width() * 4].reshape(q.height(), q.width(), 4).copy()


def png(a: np.ndarray, name: str) -> Image:
    """(H, W, 4) uint8 as a PNG held in memory."""
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage

    a = np.ascontiguousarray(a)
    q = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format.Format_RGBA8888)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    if not q.save(buf, "PNG"):  # ty: ignore[no-matching-overload]
        raise InterchangeError(f"texture {name}: could not be written")
    return Image(name, data=bytes(buf.data().data()))


def for_web(ims: dict[str, Image]) -> tuple[dict[str, Image], list[str]]:
    """The images as PNG or JPEG, the only kinds glTF holds, and a line for each that cannot be turned into one."""
    out, lost = {}, []
    for key, im in ims.items():
        try:
            out[key] = im if kind_of(data_of(im)) else png(pixels(im), Path(im.name).stem + ".png")
        except InterchangeError as e:
            lost.append(f"{e}; left out")
    return out, lost


def split(metal_rough: Image) -> tuple[Image, Image]:
    """glTF's packed image as (roughness, metal) grey images."""
    a = pixels(metal_rough)
    out = []
    for k, what in ((1, "roughness"), (2, "metallic")):
        g = np.repeat(a[..., k:k + 1], 4, -1)
        g[..., 3] = 255
        out.append(png(g, f"{metal_rough.name}_{what}"))
    return out[0], out[1]


def pack(rough: Image | None, metal: Image | None, name: str) -> Image:
    """Two grey images as glTF's packed one. A missing one counts as white, so its factor alone decides."""
    parts = [None if im is None else pixels(im)[..., 0] for im in (rough, metal)]
    have = [p for p in parts if p is not None]
    if not have:
        raise InterchangeError(f"{name}: there is nothing to pack")
    h, w = max(p.shape[0] for p in have), max(p.shape[1] for p in have)
    out = np.full((h, w, 4), 255, np.uint8)
    for k, p in zip((1, 2), parts, strict=True):
        if p is not None:  # nearest pixels when the two sizes differ
            out[..., k] = p[np.arange(h) * p.shape[0] // h][:, np.arange(w) * p.shape[1] // w]
    return png(out, name)
