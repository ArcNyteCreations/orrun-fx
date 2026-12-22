# SPDX-License-Identifier: GPL-3.0-or-later
"""Two plain made-up torsos for the Match Points tests: closed tubes with two mounds, whose true map is known because
every point comes from the same (angle, height) on both. Metres, y up, facing +z."""

from __future__ import annotations

from pathlib import Path

import numpy as np

KEEP = {"mound": 0.030, "wide": 0.150, "deep": 0.105, "twist": 0.0}
TAKE = {"mound": 0.055, "wide": 0.160, "deep": 0.112, "twist": 0.4}
NIPPLE = (0.62, 1.20)  # (angle, height)
# (angle, height) of every point on the chest list, left side
PLACES = {"neck_notch": (0.0, 1.38), "shoulder": (1.45, 1.40), "armpit": (1.35, 1.27), "nipple": NIPPLE,
          "fold_low": (0.62, 1.135), "side": (1.15, 1.19), "breastbone": (0.0, 1.11), "navel": (0.0, 0.98),
          "collarbone": (0.70, 1.36), "fold_inner": (0.28, 1.15), "fold_outer": (0.98, 1.145)}
MIDDLE = ("neck_notch", "breastbone", "navel")


def surface(angle, y, mound=0.03, wide=0.15, deep=0.105, twist=0.0, lump=0.0) -> np.ndarray:
    """Points of the torso; ``lump`` adds a small bump of that height above the left tip."""
    angle, y = np.broadcast_arrays(np.asarray(angle, float), np.asarray(y, float))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi  # the mounds are placed by angles from -pi to pi
    end = np.sqrt(np.clip(1 - ((y - 0.85) / 0.85) ** 8, 0, 1))
    waist = 1 - 0.10 * np.exp(-(((y - 1.03) / 0.10) ** 2))
    rise = np.zeros_like(y)
    for sign in (1.0, -1.0):
        across, over = (angle - sign * NIPPLE[0]) * 0.13, y - NIPPLE[1]
        r2 = (across / 0.050) ** 2 + (over / np.where(over < 0, 0.036, 0.060)) ** 2
        rise = rise + mound * np.exp(-r2) + 0.004 * np.exp(-((across / 0.006) ** 2) - (over / 0.006) ** 2)
    rise = rise - 0.004 * np.exp(-((angle / 0.05) ** 2) - ((y - PLACES["navel"][1]) / 0.008) ** 2)
    rise = rise + lump * np.exp(-((((angle - NIPPLE[0]) * 0.15) / 0.006) ** 2) - ((y - NIPPLE[1] - 0.03) / 0.006) ** 2)
    return np.stack([(wide * waist * end + rise) * np.sin(angle), y, (deep * waist * end + rise) * np.cos(angle)], -1)


def torso(step: float, **shape) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles), about ``step`` apart on the chest and coarser elsewhere. ``twist`` moves the grid's
    lines round the body, so two torsos never share their triangles."""
    s = {**KEEP, **shape}
    y = np.concatenate([np.linspace(0.002, 0.9, 40, endpoint=False), np.arange(0.9, 1.45, step),
                        np.linspace(1.45, 1.698, 14)])
    n = int(round(0.85 / step))
    a = (np.arange(n) + s["twist"]) * 2 * np.pi / n
    V = surface(a[None], y[:, None], **s).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(y) - 1), np.arange(n), indexing="ij")
    p, q, r, t = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
    F = np.concatenate([np.stack([p, q, r], -1).reshape(-1, 3), np.stack([p, r, t], -1).reshape(-1, 3)])
    low, high = len(V), len(V) + 1
    V = np.r_[V, [[0, 0.0, 0]], [[0, 1.7, 0]]]
    ring, nxt = np.arange(n), (np.arange(n) + 1) % n
    top = (len(y) - 1) * n
    F = np.r_[F, np.stack([nxt, ring, np.full(n, low)], 1), np.stack([top + ring, top + nxt, np.full(n, high)], 1)]
    return V, F


def places(**shape) -> dict[str, np.ndarray]:
    s = {**KEEP, **shape}
    out = {}
    for k, (a, y) in PLACES.items():
        if k in MIDDLE:
            out[k] = surface(a, y, **s)
        else:
            out[f"left_{k}"], out[f"right_{k}"] = surface(a, y, **s), surface(-a, y, **s)
    return out


def write(path: Path, V: np.ndarray, F: np.ndarray) -> Path:
    path.write_text("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in V)
                    + "".join(f"f {a} {b} {c}\n" for a, b, c in F + 1), encoding="utf-8")
    return path


def match(pa: dict, pb: dict) -> dict:
    side = {"path": "", "sha256": "", "scale": 1.0}
    return {"name": "m", "list": "chest", "a": dict(side), "b": dict(side),
            "points": {k: {"a": pa[k].tolist(), "b": pb[k].tolist()} for k in pa}}
