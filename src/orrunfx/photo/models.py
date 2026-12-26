# SPDX-License-Identifier: GPL-3.0-or-later
"""The two networks that read a photo, on this computer's processor with ONNX Runtime (component ``photo-models``).

* SAM 2.1, base plus (Meta, Apache-2.0): the outline of what is clicked.
* Depth Anything V2 Small (Apache-2.0; its larger versions are non-commercial and not used): how near each place is.

Both are the ONNX conversions of onnx-community, Apache-2.0 like the originals."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

SAM = ("vision_encoder.onnx", "vision_encoder.onnx_data", "prompt_encoder_mask_decoder.onnx", "prompt_encoder_mask_decoder.onnx_data")
DEPTH = ("depth.onnx",)
SIDE = 1024  # SAM sees every picture at this size
DEPTH_SIDE = 518  # the shorter side for the depth network, in steps of 14
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
SIZES = ("auto", "small", "medium", "large")
MISSING = "the photo models aren't installed: Help > Components > Photo models, or orrunfx-components install photo-models"

_LOCK = threading.RLock()
_NETS: dict[str, object] = {}
_SEEN: OrderedDict = OrderedDict()  # what SAM made of the last pictures


class ModelsMissing(RuntimeError):
    def __init__(self):
        super().__init__(MISSING)


def folder() -> Path:
    """Where the models are: ORRUNFX_PHOTO_MODELS, else the installed ``photo-models`` component."""
    env = os.environ.get("ORRUNFX_PHOTO_MODELS")
    if env:
        return Path(env)
    from ..components.store import components_home

    return components_home() / "photo-models"


def available() -> bool:
    d = folder()
    return all((d / f).is_file() for f in (*SAM, *DEPTH))


def _net(name: str):
    with _LOCK:
        if name not in _NETS:
            if not available():
                raise ModelsMissing
            import onnxruntime as ort

            opt = ort.SessionOptions()
            opt.log_severity_level = 3
            _NETS[name] = ort.InferenceSession(str(folder() / name), opt, providers=["CPUExecutionProvider"])
        return _NETS[name]


def resized(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    """(h, w, 3) float32 0..1. Shrinking averages, so nothing flickers in."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    a = np.ascontiguousarray(rgb)
    im = QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format.Format_RGB888)
    im = im.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation).convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * h).reshape(h, -1)[:, : 3 * w].reshape(h, w, 3).astype(np.float32) / 255.0


def grown(v: np.ndarray, w: int, h: int) -> np.ndarray:
    """A small float picture at (h, w), smoothly."""
    from scipy.ndimage import map_coordinates

    y = (np.arange(h) + 0.5) * v.shape[0] / h - 0.5
    x = (np.arange(w) + 0.5) * v.shape[1] / w - 0.5
    rows = map_coordinates(v, np.meshgrid(y, np.arange(v.shape[1]), indexing="ij"), order=1, mode="nearest", output=np.float32)
    return map_coordinates(rows, np.meshgrid(np.arange(h), x, indexing="ij"), order=1, mode="nearest", output=np.float32)


def _input(a: np.ndarray) -> np.ndarray:
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def look(rgb: np.ndarray, key: str) -> dict:
    """What SAM makes of a picture (a few seconds; kept for the last few, by ``key``)."""
    with _LOCK:
        if key in _SEEN:
            _SEEN.move_to_end(key)
            return _SEEN[key]
        net = _net("vision_encoder.onnx")
        names = [o.name for o in net.get_outputs()]  # type: ignore[attr-defined]
        got = dict(zip(names, net.run(None, {"pixel_values": _input(resized(rgb, SIDE, SIDE))}), strict=True))  # type: ignore[attr-defined]
        _SEEN[key] = got
        while len(_SEEN) > 6:
            _SEEN.popitem(last=False)
        return got


def cut(rgb: np.ndarray, key: str, clicks=(), box=None, size: str = "auto") -> tuple[np.ndarray, float]:
    """The thing at ``clicks`` [(x, y, True to add or False to leave out)] or in ``box`` (x0, y0, x1, y1), in pixels: how sure SAM is
    of each place (256 x 256, over 0 is inside) and its own score."""
    h, w = rgb.shape[:2]
    to = np.array([SIDE / w, SIDE / h], np.float32)
    p = np.array([c[:2] for c in clicks], np.float32).reshape(-1, 2) * to
    feed = {"input_points": p[None, None].astype(np.float32), "input_labels": np.array([int(bool(c[2])) for c in clicks], np.int64).reshape(1, 1, -1),
            "input_boxes": np.zeros((1, 0, 4), np.float32) if box is None else (np.asarray(box, np.float32).reshape(2, 2) * to).reshape(1, 1, 4)}
    if not len(p):  # a box alone: one point that says nothing
        feed["input_points"], feed["input_labels"] = np.zeros((1, 1, 1, 2), np.float32), np.full((1, 1, 1), -10, np.int64)
    seen = look(rgb, key)
    with _LOCK:
        iou, masks, _there = _net("prompt_encoder_mask_decoder.onnx").run(["iou_scores", "pred_masks", "object_score_logits"], {**feed, **seen})  # type: ignore[attr-defined]
    iou, masks = iou[0, 0], masks[0, 0]
    if size == "auto":
        k = int(np.argmax(iou))
    else:  # SAM's three answers, by how large they came out
        k = int(np.argsort([(m > 0).sum() for m in masks])[SIZES.index(size) - 1])
    return masks[k], float(iou[k])


def outline(rgb: np.ndarray, key: str, clicks=(), box=None, size: str = "auto", fine: bool = True) -> tuple[np.ndarray, float]:
    """The clicked thing as a soft mask (0..1) at the photo's own size, its edge on the photo's edges, and SAM's score. A thing that is
    small in the photo is looked at a second time from close by."""
    from .outline import follow_edges

    h, w = rgb.shape[:2]
    m, score = cut(rgb, key, clicks, box, size)
    x0, y0, x1, y1 = 0, 0, w, h
    ys, xs = np.nonzero(m > 0)
    if fine and len(ys):
        lo = np.array([xs.min(), ys.min()]) * [w / 256, h / 256]
        hi = (np.array([xs.max(), ys.max()]) + 1) * [w / 256, h / 256]
        for c in clicks:
            lo, hi = np.minimum(lo, c[:2]), np.maximum(hi, c[:2])
        side = max(1.5 * float((hi - lo).max()), 256.0)
        if side < 0.6 * max(w, h):
            mid = 0.5 * (lo + hi)
            a, b = np.maximum(np.floor(mid - side / 2), 0).astype(int), np.minimum(np.ceil(mid + side / 2), [w, h]).astype(int)
            near = rgb[a[1] : b[1], a[0] : b[0]]
            m2, s2 = cut(near, f"{key}/{a.tolist()}/{b.tolist()}", [(c[0] - a[0], c[1] - a[1], c[2]) for c in clicks],
                         None if box is None else (np.asarray(box, float) - np.tile(a, 2)).tolist(), size)
            was = grown(m, w, h)[a[1] : b[1], a[0] : b[0]] > 0
            now = grown(m2, *(b - a)) > 0
            if (was & now).sum() > 0.5 * (was | now).sum():  # the same thing, seen better
                m, score, (x0, y0), (x1, y1) = m2, s2, a, b
    soft = 1.0 / (1.0 + np.exp(-np.clip(grown(m, x1 - x0, y1 - y0), -30, 30)))
    out = np.zeros((h, w), np.float32)
    step = max(x1 - x0, y1 - y0) / 256.0
    out[y0:y1, x0:x1] = follow_edges(soft, rgb[y0:y1, x0:x1], max(1, round(1.5 * step)))
    return out, score


def nearness(rgb: np.ndarray) -> np.ndarray:
    """How near each place of the photo is, at the photo's size: larger is nearer, 0 is the sky. It says what is in front of what and
    by about how much, not metres (land.py fits it to the land)."""
    h, w = rgb.shape[:2]
    k = DEPTH_SIDE / min(h, w)
    W, H = (max(14, round(v * k / 14) * 14) for v in (w, h))
    with _LOCK:
        d = _net("depth.onnx").run(None, {"pixel_values": _input(resized(rgb, W, H))})[0][0]  # type: ignore[attr-defined]
    return grown(d, w, h)


def forget() -> None:
    """Give the memory back."""
    with _LOCK:
        _NETS.clear()
        _SEEN.clear()


def sky(rgb: np.ndarray, key: str) -> np.ndarray:
    """The sky as a soft mask (0..1), zeros when there is none. The depth network says surely where some of it is (clouds low over a
    ridge it often takes for land); clicked there, SAM finds the rest and its true edge."""
    from scipy.ndimage import binary_erosion

    h, w = rgb.shape[:2]
    step = max(1, min(h, w) // 350)
    far = nearness(rgb)[::step, ::step] <= 0
    sure = binary_erosion(far, iterations=6)
    ys, xs = np.nonzero(sure if sure.sum() > 50 else far)
    if len(ys) < 20:
        return np.zeros((h, w), np.float32)
    clicks = []
    for q in np.linspace(0.05, 0.95, 8):
        x = int(np.quantile(xs, q, method="nearest"))
        clicks.append((x * step, int(np.median(ys[xs == x])) * step, True))
    return outline(rgb, key, clicks, None, "large")[0]
