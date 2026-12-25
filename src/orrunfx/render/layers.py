# SPDX-License-Identifier: GPL-3.0-or-later
"""A finished render, read back for looking at: its layers one by one (a 4K file with every layer is gigabytes, so each is read
when it is asked for), what a pixel holds, and two pictures compared. The Render window (app/render_view.py) draws them."""

from __future__ import annotations

import json
import struct
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

COMBINED = "Combined"
CHANNELS = ("Color", "Alpha", "Red", "Green", "Blue", "Luminance")
LUMA = np.array([0.2126, 0.7152, 0.0722])
KEPT = 6  # layers held in memory at once, a picture


class LayerError(ValueError):
    pass


class Rendered:
    """One picture with its layers. ``look``: how it is shown (view, display, exposure, options), as it was rendered."""

    def __init__(self, path, look: dict | None = None):
        self.path = Path(path)
        self.finished = False  # a display picture: its view is in its colours already
        self.look: dict = {"view": "AgX", "display": "sRGB", "exposure": 0.0, "options": {}, **(look or {})}
        self.names: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()  # layer -> (its letter, the file's channel)
        self.objects: dict[str, dict[int, str]] = {}  # Cryptomatte layer -> the names by number
        self.texts: dict[str, str] = {}
        self._held: OrderedDict[str, np.ndarray] = OrderedDict()
        self._file = None
        self._lock = threading.RLock()  # (layers are read on a thread of their own)
        if self.path.suffix.lower() == ".exr":
            self._open_exr()
        else:
            self._open_picture()

    # -- files ---------------------------------------------------------------------------------------------------------
    def _open_exr(self) -> None:
        try:
            import OpenEXR
        except ImportError as e:
            raise LayerError("looking at EXR files needs OpenEXR (pip install OpenEXR)") from e
        try:
            self._file = OpenEXR.InputFile(str(self.path))
            head = self._file.header()
        except Exception as e:  # noqa: BLE001 - the library raises plain errors of several kinds
            raise LayerError(f"can't read {self.path.name}: {e}") from e
        box = head["dataWindow"]
        self.width, self.height = box.max.x - box.min.x + 1, box.max.y - box.min.y + 1
        order = "RGBAXYZUVW"
        found: dict[str, list] = {}
        for chan in head["channels"]:
            layer, _, letter = chan.rpartition(".")
            layer = layer.partition(".")[2] or layer or COMBINED  # (the view layer's name goes)
            found.setdefault(layer, []).append((letter, chan))
        for k in sorted(found, key=lambda k: (k != COMBINED, k)):
            self.names[k] = sorted(found[k], key=lambda c: order.find(c[0]))
        for k, v in head.items():
            text = v.decode("utf-8", "replace") if isinstance(v, bytes) else v
            if not isinstance(text, str):
                continue
            if k.startswith("cryptomatte/") and k.endswith("/manifest"):
                full = head.get(k[: -len("manifest")] + "name", b"")
                full = full.decode() if isinstance(full, bytes) else str(full)
                try:
                    self.objects[full.partition(".")[2] or full] = {int(h, 16): n for n, h in json.loads(text).items()}
                except (ValueError, AttributeError):
                    continue
            elif k.startswith("orrun/"):
                self.texts[k[6:]] = text

    def _open_picture(self) -> None:
        """A display picture: its light is worked back from the sRGB curve, and it is shown with that curve alone."""
        from ..story.sources import read_picture

        try:
            a = np.array(read_picture(self.path), np.float32)
        except (OSError, ValueError, ImportError) as e:  # (StoryError is a ValueError)
            raise LayerError(f"can't show {self.path.name}: {e}") from e
        if a.shape[2] == 3:
            a = np.concatenate([a, np.ones((*a.shape[:2], 1), np.float32)], -1)
        rgb = a[..., :3]
        a[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        self.height, self.width = a.shape[:2]
        self.names[COMBINED] = [(c, c) for c in "RGBA"]
        self._held[COMBINED] = a
        self.finished = True
        self.look: dict = {"view": "Standard", "display": "sRGB", "exposure": 0.0, "options": {}}

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None
            self._held.clear()

    def rest(self) -> None:
        """Lets go of the layers in memory while the picture is not shown (the file has them)."""
        with self._lock:
            if self._file is not None:
                self._held.clear()

    # -- layers --------------------------------------------------------------------------------------------------------
    def layers(self) -> list[str]:
        """What there is to look at (Cryptomatte's number layers are not: ``object_at`` reads them)."""
        return [k for k in self.names if not k.startswith("Crypto")]

    def letters(self, layer: str) -> str:
        return "".join(c for c, _ in self.names[layer])

    def layer(self, name: str) -> np.ndarray:
        """(height, width, channels) float32, as in the file."""
        with self._lock:
            return self._layer(name)

    def held(self, name: str) -> bool:
        return name in self._held

    def beside(self) -> list[str]:
        """The layers that say what a pixel is: how far, which object, which material."""
        return [k for k in ("Depth", *(full + "00" for full in self.objects)) if k in self.names]

    def _layer(self, name: str) -> np.ndarray:
        if name not in self._held:
            if name not in self.names:
                raise LayerError(f"no layer {name!r} in {self.path.name}")
            if self._file is None:
                raise LayerError("this picture was closed")
            import Imath

            kind = Imath.PixelType(Imath.PixelType.FLOAT)
            parts = [np.frombuffer(self._file.channel(c, kind), np.float32).reshape(self.height, self.width) for _, c in self.names[name]]
            self._held[name] = np.stack(parts, -1)
            while len(self._held) > KEPT:
                self._held.popitem(last=False)
        self._held.move_to_end(name)
        return self._held[name]

    def is_light(self, name: str) -> bool:
        """Light and colors, shown through the view transform; the others are numbers (depth, normals)."""
        return self.letters(name)[:3] == "RGB"

    # -- one pixel -----------------------------------------------------------------------------------------------------
    def object_at(self, x: int, y: int) -> dict[str, str]:
        """The object and the material that cover most of the pixel, from the Cryptomatte layers."""
        out = {}
        for full, names in self.objects.items():
            first = full + "00"
            if self.held(first):
                r = self.layer(first)[y, x]
                who = names.get(struct.unpack("<I", struct.pack("<f", float(r[0])))[0]) if r[1] > 0.0 else None
                if who:
                    out["Material" if "aterial" in full else "Object"] = who
        return out

    def pixel(self, layer: str, x: int, y: int) -> dict | None:
        """The numbers of a pixel, and what is there as far as the layers that say so (``beside``) are in memory."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
        v = self.layer(layer)[y, x]
        out: dict = {"x": x, "y": y, "values": dict(zip(self.letters(layer), (float(c) for c in v), strict=True))}
        if self.held("Depth") and layer != "Depth":
            d = float(self.layer("Depth")[y, x, 0])
            if 0.0 < d < 1e9:
                out["depth"] = d
        return out | self.object_at(x, y)


def as_light(a: np.ndarray, letters: str, span: tuple[float, float] | None = None) -> np.ndarray:
    """A layer of numbers as grey or color from 0 to 1: directions from -1..1, other numbers from ``span``'s low to its high."""
    if letters == "XYZ" and span is None:
        return np.clip(0.5 * a[..., :3] + 0.5, 0.0, 1.0)
    lo, hi = span if span is not None else (0.0, 1.0)
    x = np.clip((np.nan_to_num(a, posinf=hi, neginf=lo) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    if x.shape[-1] == 1:
        return np.repeat(x, 3, -1)
    return x[..., :3] if x.shape[-1] >= 3 else np.concatenate([x[..., :2], np.zeros_like(x[..., :1])], -1)


def span_of(name: str, a: np.ndarray, letters: str) -> tuple[float, float] | None:
    """The low and high of a layer of numbers (without the sky's huge depth); None: directions, which need none."""
    if letters == "XYZ" and "osition" not in name:
        return None
    x = a[:: max(1, a.shape[0] // 512), :: max(1, a.shape[1] // 512)]
    x = x[np.isfinite(x) & (np.abs(x) < 1e9)]
    if name == "Depth":
        x = x[x > 0.0]
    if not x.size:
        return 0.0, 1.0
    lo, hi = np.quantile(x, (0.002, 0.998))
    return (float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1.0)


def shown(pic: Rendered, name: str, a: np.ndarray, channel: str = "Color", exposure: float = 0.0, gamma: float = 1.0,
          span: tuple[float, float] | None = None, view: str = "") -> np.ndarray:
    """Part ``a`` of a layer as display values (h, w, 3), 0 to 1. ``exposure`` (stops) and ``gamma`` come on top of the
    picture's own, and ``view`` in place of its view ("": the one it was rendered with), for looking only."""
    from .picture import to_display

    letters = pic.letters(name)
    if channel == "Alpha":
        return np.repeat(np.clip(a[..., letters.index("A")][..., None], 0.0, 1.0), 3, -1) if "A" in letters else np.ones((*a.shape[:2], 3))
    if pic.is_light(name):
        look = pic.look
        out = to_display(np.nan_to_num(a[..., :3], posinf=65504.0), view if view and not pic.finished else look["view"], float(look["exposure"]) + exposure, look["display"],
                         look["options"])
    else:
        out = np.clip(as_light(a, letters, span) * 2.0**exposure, 0.0, 1.0)
    if gamma != 1.0:
        out = np.power(np.clip(out, 0.0, 1.0), 1.0 / max(gamma, 1e-3))
    if channel == "Luminance":
        out = np.repeat((out @ LUMA)[..., None], 3, -1)
    elif channel in ("Red", "Green", "Blue"):
        out = np.repeat(out[..., CHANNELS.index(channel) - 2][..., None], 3, -1)
    return out


def halves(a: np.ndarray) -> np.ndarray:
    """The picture at half its size, each pixel the mean of four (an odd last line counts with the one before)."""
    if a.shape[0] % 2 or a.shape[1] % 2:
        a = np.pad(a, ((0, a.shape[0] % 2), (0, a.shape[1] % 2), (0, 0)), mode="edge")
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def histogram(img: np.ndarray, bins: int = 128) -> tuple[np.ndarray, float, float]:
    """((3, bins) how many pixels of each brightness in red, green and blue, the share at full white, the share at black) of
    display values."""
    x = np.clip(img.reshape(-1, 3), 0.0, 1.0)
    h = np.stack([np.histogram(x[:, k], bins, (0.0, 1.0))[0] for k in range(3)])
    return h, float((x.min(1) >= 254.5 / 255.0).mean()), float((x.max(1) <= 0.5 / 255.0).mean())


def difference(a: np.ndarray, b: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """How far two display pictures are apart, ``gain`` times over so that small steps show."""
    return np.clip(np.abs(a - b) * gain, 0.0, 1.0)


__all__ = ["CHANNELS", "COMBINED", "LayerError", "Rendered", "as_light", "difference", "halves", "histogram", "shown", "span_of"]
