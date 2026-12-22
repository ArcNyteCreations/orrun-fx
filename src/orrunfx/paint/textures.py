# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture graphs: a source built from others ({"tex": {"op", "a", "b", ...}}, the texture nodes' recipe), as values per
sample. The leaves (noise, marks, images) are the stack's own sources, evaluated by paint.slang or ``paint.fills``;
what combines them is arithmetic per sample here. A texture reads as the channel it feeds: an image gives colour to
``albedo`` and an amount to ``roughness``.
"""

from __future__ import annotations

import numpy as np

OPS = ("blend", "levels", "hue", "ramp", "warp", "cells", "math", "position", "direction", "mask")
VECTOR = ("normal", "tangent")
LUMA = np.array([0.2722287, 0.6740818, 0.0536895])  # ACEScg
MAX_DEPTH = 32


class Moved:
    """The samples with their points pushed elsewhere: a warped texture reads there; the rest stays the surface's."""

    def __init__(self, samples, positions: np.ndarray):
        self._s, self.positions = samples, positions

    def __len__(self) -> int:
        return len(self._s)

    def __getattr__(self, k):
        return getattr(self._s, k)


def check(s, depth: int = 0) -> None:
    """ValueError when ``s`` isn't a texture this file can evaluate."""
    if depth > MAX_DEPTH:
        raise ValueError(f"textures go at most {MAX_DEPTH} deep")
    if not isinstance(s, dict):
        raise ValueError("a texture is a dict with a source")
    if "tex" not in s:
        return
    t = s["tex"]
    if not isinstance(t, dict) or t.get("op") not in OPS:
        raise ValueError(f"a texture's op is one of {', '.join(OPS)}")
    for k in ("a", "b", "factor"):
        if k in t:
            check(t[k], depth + 1)


def leaves(s: dict):
    """Every source at the ends of a texture (itself when it is a plain one), and the masks inside it."""
    t = s.get("tex") if isinstance(s, dict) else None
    if not isinstance(t, dict):
        yield s
        return
    for k in ("a", "b", "factor"):
        if isinstance(t.get(k), dict):
            yield from leaves(t[k])
    for m in t.get("masks") or []:
        if m.get("kind") == "projection":
            yield {"projection": m["params"]}
        elif m.get("kind") == "texture":
            yield from leaves(m["params"]["source"])


def evaluate(samples, ch: str, spec: dict, call) -> tuple[np.ndarray, np.ndarray | None]:
    """(values (n, 3), alpha (n,) or None) of a texture for channel ``ch``. ``call``: the stack's callbacks (stack.Calls)."""
    if "tex" not in spec:
        return _leaf(samples, ch, spec, call)
    t = spec["tex"]
    op = t["op"]
    n = len(samples)

    def sub(k, c=ch, s=samples):
        return evaluate(s, c, t[k], call)

    if op == "position":
        return (samples.positions - np.asarray(t["origin"], np.float64)) / float(t["scale"]), None
    if op == "direction":
        return 0.5 + 0.5 * samples.normals, None
    if op == "cells":
        return cells(samples, t)[:, None].repeat(3, 1), None
    if op == "mask":
        return mask_values(samples, t.get("masks") or [], call)[:, None].repeat(3, 1), None
    if op == "warp":
        noise = {"scale": float(t["scale"]), "octaves": int(t["octaves"])}
        off = np.stack([call.run(samples, "height", {"noise": {**noise, "seed": int(t["seed"]) + 13 * k}, "lo": 0.0, "hi": 1.0})
                        for k in range(3)], 1)
        return sub("a", ch, Moved(samples, samples.positions + float(t["amount"]) * (2.0 * off - 1.0)))
    a, alpha = sub("a")
    if op == "blend":
        b, ab = sub("b")
        f = luma(sub("factor", "height")[0])
        w = np.clip(f, 0.0, 1.0) * (ab if ab is not None else 1.0)
        out = a + w[:, None] * (_mode(t["mode"], a, b) - a)
        if ch in VECTOR:
            out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        if alpha is not None:  # b shows where a has nothing
            alpha = np.clip(alpha + (1.0 - alpha) * w, 0.0, 1.0)
        return out, alpha
    if op == "levels":
        lo, hi = float(t["in_low"]), float(t["in_high"])
        span = hi - lo if abs(hi - lo) > 1e-9 else 1e-9
        x = np.clip((a - lo) / span, 0.0, 1.0) ** (1.0 / float(t["gamma"]))
        return float(t["out_low"]) + (float(t["out_high"]) - float(t["out_low"])) * x, alpha
    if op == "hue":
        return hue(a, float(t["hue"]), float(t["saturation"]), float(t["brightness"])), alpha
    if op == "ramp":
        x, at = np.clip(luma(a), 0.0, 1.0), float(t["at"])
        low, mid, high = (np.asarray(t[k], np.float64) for k in ("low", "middle", "high"))
        first = low + (mid - low) * (x / at)[:, None]
        second = mid + (high - mid) * ((x - at) / (1.0 - at))[:, None]
        return np.where((x < at)[:, None], first, second), alpha
    b, _ = sub("b")
    do = t["do"]
    if do == "power":
        out = np.maximum(a, 0.0) ** np.clip(b, -32.0, 32.0)
        out = np.where(np.isfinite(out), out, 0.0)
    elif do == "divide":
        out = np.divide(a, b, out=np.zeros((n, 3)), where=np.abs(b) > 1e-12)
    elif do == "absolute":
        out = np.abs(a)
    elif do == "step":
        out = (a >= b).astype(np.float64)
    else:
        out = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply, "min": np.minimum, "max": np.maximum}[do](a, b)
    return out, alpha


def luma(v: np.ndarray) -> np.ndarray:
    """How bright a texture is (its amount when it is grey)."""
    return v @ LUMA


def _mode(mode: str, a, b):
    if mode == "multiply":
        return a * b
    if mode == "add":
        return a + b
    if mode == "subtract":
        return a - b
    if mode == "screen":
        return 1.0 - (1.0 - a) * (1.0 - b)
    if mode == "overlay":
        return np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b))
    return b


def hue(v: np.ndarray, degrees: float, saturation: float, brightness: float) -> np.ndarray:
    """Colours turned about the grey axis, their distance from it and their size scaled (bright colours don't clip)."""
    g = luma(v)[:, None]
    d = v - g
    a = np.radians(degrees)
    k = 1.0 / np.sqrt(3.0)
    axis = np.array([k, k, k])
    turned = d * np.cos(a) + np.cross(axis, d) * np.sin(a) + (d @ axis)[:, None] * axis * (1.0 - np.cos(a))
    turned -= luma(turned)[:, None]  # turning keeps the brightness
    return np.maximum((g + turned * saturation) * brightness, 0.0)


def cells(samples, t: dict) -> np.ndarray:
    """3D cells about a jittered point a grid cell: 0 at the point (distance), 0 on the cracks (edges), or a shade a cell."""
    from splatchar.paint.noise import _hash3

    scale, rnd, seed = float(t["scale"]), float(t["random"]), int(t["seed"])
    out = np.zeros(len(samples))
    for at in range(0, len(samples), 1 << 18):  # a slice at a time: 27 neighbours each
        p = samples.positions[at:at + (1 << 18)] / scale
        c = np.floor(p).astype(np.int64)
        d1, d2 = np.full(len(p), 9.0), np.full(len(p), 9.0)
        shade = np.zeros(len(p))
        for o in np.ndindex(3, 3, 3):
            q = c + (np.array(o) - 1)
            jit = np.stack([_hash3(*q.T, seed + 7 * k) for k in range(3)], 1)
            d = np.linalg.norm(q + 0.5 + rnd * (jit - 0.5) - p, axis=1)
            near = d < d1
            d2 = np.where(near, d1, np.minimum(d2, d))
            shade = np.where(near, _hash3(*q.T, seed + 91), shade)
            d1 = np.where(near, d, d1)
        out[at:at + (1 << 18)] = shade if t["kind"] == "cells" else np.clip(d1 if t["kind"] == "distance" else d2 - d1, 0.0, 1.0)
    return out


def _leaf(samples, ch: str, spec: dict, call):
    n = len(samples)
    if "value" in spec:
        v = np.asarray(spec["value"], np.float64).ravel()
        return np.broadcast_to(v if v.size == 3 else np.repeat(v[:1], 3), (n, 3)).copy(), None
    if "noise" in spec or "grooves" in spec:
        if "noise" in spec or ch not in VECTOR:
            x = call.run(samples, "height", {**spec, "lo": 0.0, "hi": 1.0})  # unclamped, one number
            lo, hi = (np.asarray(spec.get(k, d), np.float64).ravel() for k, d in (("lo", 0.0), ("hi", 1.0)))
            return lo + (hi - lo) * x[:, None] * np.ones(3), None
        return call.run(samples, ch, spec), None
    if "bump" in spec:
        if ch != "normal":
            raise ValueError("a noise bump is for the normal channel")
        return call.run(samples, ch, spec), None
    if "projection" in spec:
        rgba = call.project(spec["projection"])
        return call.colour(ch, rgba), rgba[:, 3]
    v, a = call.fill(samples, ch, spec)
    v = np.asarray(v, np.float64).reshape(n, -1)
    return (v if v.shape[1] == 3 else v[:, :1].repeat(3, 1)), a


def mask_values(samples, masks: list, call) -> np.ndarray:
    """A mask chain (dicts) as one number a sample."""
    if not masks:
        return np.ones(len(samples))
    return call.masks(samples, masks)
