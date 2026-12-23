# SPDX-License-Identifier: GPL-3.0-or-later
"""Filters: blur, sharpen, warp, levels, hue and saturation, on the picture under a layer or on a mask so far.

A filter layer (``{"kind": "filter", "filter": {"op", ...}, "opacity", "masks"}``) reads the channels as they are under it
and lays the filtered ones over them. A filter mask (``{"kind": "filter", "params": {"op", ...}}``) does the same to the
masks before it. Blur, sharpen and warp work along the surface in 3D, on the samples themselves: no UVs, so nothing
shows at a brick's edge or where the surface turns.

Blur is heat spreading from sample to sample. A wide one first gathers the samples into clumps about half its width
across, spreads between those and reads them back smoothly, so its cost doesn't grow with its width.

These three read past the samples they write, so a cook of only some tiles (``surface.TileSamples``) needs what the
whole object had under the filter: the caller keeps it (``paint.replay``), and ``NeedsWhole`` asks for a whole cook.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing import Any

import numpy as np

from .pickup import WALL, Near, Spread
from .quick import breathe

DEFAULTS: dict[str, dict] = {
    "blur": {"size": 0.005},
    "sharpen": {"size": 0.002, "amount": 1.0},
    "warp": {"amount": 0.005, "scale": 0.03, "octaves": 3, "seed": 0},
    "levels": {"in_low": 0.0, "in_high": 1.0, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0},
    "hue": {"hue": 0.0, "saturation": 1.0, "brightness": 1.0},
}
MASK_OPS = ("blur", "sharpen", "warp", "levels")
SPATIAL = ("blur", "sharpen", "warp")
CHANNELS = ("albedo", "roughness", "metal")  # what a filter works on when it names none
RANGE = {"roughness": (0.0, 1.0), "metal": (0.0, 1.0), "specular": (0.0, 1.0), "anisotropy": (0.0, 1.0), "opacity": (0.0, 1.0),
         "coat": (0.0, 1.0), "albedo": (0.0, np.inf), "emission": (0.0, np.inf)}
FINE = 4.0  # a blur under this many sample spacings runs on the samples, a wider one on clumps


class NeedsWhole(Exception):
    """A filter has nothing kept from the whole object: cook all of it."""


@dataclass
class Filter:
    """A filter layer (its place in a stack is a Layer's)."""

    spec: dict
    name: str = "Filter"
    enabled: bool = True
    opacity: float = 1.0
    masks: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    channels: dict = field(default_factory=dict)  # a fill's sources: none here
    kind: str = "filter"


def check(spec, mask: bool = False) -> dict:
    """The filter's settings with their defaults; ValueError says what is wrong."""
    from .stack import CHANNELS as ALL

    if not isinstance(spec, dict) or spec.get("op") not in (MASK_OPS if mask else DEFAULTS):
        raise ValueError(f"a filter's op is one of {', '.join(MASK_OPS if mask else DEFAULTS)}")
    d = DEFAULTS[spec["op"]]
    extra = set(spec) - {"op", "channels", *d}
    if extra:
        raise ValueError(f"{spec['op']} has no setting {', '.join(sorted(extra))} (it has {', '.join(d)})")
    out: dict[str, Any] = {"op": spec["op"], **d, **{k: v for k, v in spec.items() if k in d}}
    for k in d:
        if isinstance(out[k], bool) or not isinstance(out[k], (int, float)) or not np.isfinite(out[k]):
            raise ValueError(f"filter setting {k} must be a number")
    for k in ("size", "scale", "gamma"):
        if k in out and not out[k] > 0:
            raise ValueError(f"filter setting {k} must be over 0")
    if out.get("amount", 0.0) < 0:
        raise ValueError("filter setting amount can't be under 0")
    if not mask:
        ch = spec.get("channels", CHANNELS)
        if not isinstance(ch, (list, tuple)) or any(c not in ALL for c in ch):
            raise ValueError(f"a filter's channels are some of {', '.join(ALL)}")
        out["channels"] = list(ch)
    return out


def reach(spec: dict, h: float) -> float:
    """How far from a change the filter's result can change (``h``: the samples' spacing)."""
    if spec["op"] == "warp":
        return float(np.sqrt(3.0)) * spec["amount"] + 4.0 * h
    return 3.5 * max(spec["size"], h) + 3.0 * h if spec["op"] in ("blur", "sharpen") else 0.0


# -- along the surface -----------------------------------------------------------------------------------------------------
class _Clumps:
    """The samples gathered into cells of ``size`` (one a facing), and spreading between them to blur by ``sigma``."""

    K = 14

    def __init__(self, P: np.ndarray, N: np.ndarray, sigma: float, size: float):
        from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

        face = 2 * np.abs(N).argmax(1)
        face += N[np.arange(len(N)), face // 2] < 0
        q = np.floor((P - P.min(0)) / size).astype(np.int64)
        _u, self.of = np.unique(np.concatenate([q, face[:, None]], 1), axis=0, return_inverse=True)
        self.of = self.of.ravel()
        self.count = np.bincount(self.of).astype(np.float64)
        self.p, n = self.mean(P), self.mean(N)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.size, self.tree = size, cKDTree(self.p)
        self.spread = Spread(self.p, self.n, size, self.count)
        own = float(((P - self.p[self.of]) ** 2).sum(1).mean()) / 2.0  # what the gathering itself spreads, an axis (m^2)
        at = np.arange(0, len(P), max(1, len(P) // 4000))
        i, w = self.weights(P[at], N[at])
        back = float(np.median((w * ((self.p[i] - P[at][:, None]) ** 2).sum(2)).sum(1))) / 2.0
        self.steps = max(0, int(round((sigma * sigma - own - back) / self.spread.var))) if self.spread.var > 0 else 0

    def mean(self, v: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(self.of, v[:, k]) for k in range(v.shape[1])], 1) / self.count[:, None]

    def weights(self, p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = min(self.K, len(self.p))
        d, i = self.tree.query(p, k=k, workers=-1)
        d, i = d.reshape(len(p), k), i.reshape(len(p), k)
        w = self.count[i] * np.exp(-0.5 * (d / (0.6 * self.size)) ** 2)
        if k == self.K:  # the last one counts for nothing, so no step shows where the nearest ones change
            w *= np.maximum(1.0 - (d / np.maximum(d[:, -1:], 1e-300)) ** 2, 0.0)
        side = (self.n[i] * n[:, None]).sum(2) > WALL
        w = np.where(side, w, 0.0)
        s = w.sum(1, keepdims=True)
        lost = s[:, 0] <= 0
        if lost.any():
            w[lost, 0], s = 1.0, np.where(s > 0, s, 1.0)
        return i, w / s


def _kept(W, key, make):
    """Something worked out once for the whole object's samples (the last few sizes)."""
    c = W.near_kept
    if key not in c:
        while len(c) >= 4:
            del c[next(iter(c))]
        c[key] = make()
    return c[key]


def blur(W, v: np.ndarray, sigma: float, rows: np.ndarray | None = None) -> np.ndarray:
    """``v`` (n, k) on all samples ``W`` blurred by ``sigma`` metres along the surface, on ``rows`` (None: all)."""
    h = 2.0 * W.median_radius
    if not len(v) or h <= 0:
        return v if rows is None else v[rows]
    if sigma < FINE * h:
        sp = _kept(W, "spread", lambda: Spread(W.positions, W.normals, h))
        steps = sp.steps(sigma) if sigma > 0.3 * h else 0
        if rows is None or not steps:
            out = sp.run(v, steps)
            return out if rows is None else out[rows]
        need = np.zeros(len(v), bool)  # just the samples these rows hear from in so many steps
        need[rows] = True
        for _ in range(steps):
            need[sp.i[need].ravel()] = True
        at = np.nonzero(need)[0]
        num = np.zeros(len(v), np.int64)
        num[at] = np.arange(len(at))
        i, w, x = num[sp.i[at]], sp.w[at], v[at]
        for _ in range(steps):  # the outermost go wrong a ring a step, and never as far as the rows
            x = np.einsum("nk,nkc->nc", w, x[i])
        return x[num[rows]]
    c = _kept(W, ("clumps", sigma), lambda: _Clumps(W.positions, W.normals, sigma, 0.5 * sigma))
    x = c.spread.run(c.mean(v), c.steps)
    out = np.empty((len(v) if rows is None else len(rows), v.shape[1]))
    for a in range(0, len(out), 1 << 18):
        r = np.arange(a, min(a + (1 << 18), len(out)))
        r = r if rows is None else rows[r]
        breathe()
        i, w = c.weights(W.positions[r], W.normals[r])
        out[a:a + len(r)] = (x[i] * w[:, :, None]).sum(1)
    return out


def read(W, v: np.ndarray, p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``v`` on all samples ``W`` read at points ``p`` facing ``n``."""
    near = _kept(W, "near", lambda: Near(W.positions, W.normals, 2.0 * W.median_radius))
    out = np.empty((len(p), v.shape[1]), np.result_type(v, np.float64))
    for a in range(0, len(p), 1 << 18):
        i, w = near.at(p[a:a + (1 << 18)], n[a:a + (1 << 18)])
        out[a:a + len(i)] = (v[i] * w[:, :, None]).sum(1)
    return out


def spatial(W, spec: dict, v: np.ndarray, rows: np.ndarray | None, push) -> np.ndarray:
    """Blur, sharpen or warp of ``v`` (n, k) over all samples ``W``, on ``rows``. ``push()``: a warp's (rows, 3) in -1..1."""
    if spec["op"] == "warp":
        at = slice(None) if rows is None else rows
        n, d = W.normals[at], spec["amount"] * push()
        d = d - (d * n).sum(1, keepdims=True) * n  # along the surface: under an edge the nearest paint jumps from side to side
        return read(W, v, W.positions[at] + d, n)
    soft = blur(W, v, float(spec["size"]), rows)
    if spec["op"] == "blur":
        return soft
    x = v if rows is None else v[rows]
    return x + spec["amount"] * (x - soft)


def point(spec: dict, v: np.ndarray) -> np.ndarray:
    """Levels, or hue and saturation, of values (n, 1 or 3)."""
    if spec["op"] == "hue":
        from .textures import hue

        return hue(v, spec["hue"], spec["saturation"], spec["brightness"]) if v.shape[1] == 3 else v
    span = spec["in_high"] - spec["in_low"]
    x = np.clip((v - spec["in_low"]) / (span if abs(span) > 1e-9 else 1e-9), 0.0, 1.0) ** (1.0 / spec["gamma"])
    return spec["out_low"] + (spec["out_high"] - spec["out_low"]) * x


def settle(ch: str, v: np.ndarray) -> np.ndarray:
    """A channel's filtered values as that channel can be: directions of length 1, amounts from 0 to 1."""
    if ch in ("normal", "tangent"):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return np.clip(v, *RANGE[ch]) if ch in RANGE else v
