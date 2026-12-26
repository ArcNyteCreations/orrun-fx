# SPDX-License-Identifier: GPL-3.0-or-later
"""Plain rolling frames to try each kind of suspension on: boxes, rods and coils, no finished models (vehicle_sample)."""

from __future__ import annotations

import json
import math

import numpy as np

from ..rig.solve import min_rot, to_euler

R, W, X, Y = 0.36, 0.2, 1.3, 0.8  # wheel radius and width, half the wheelbase, half the track
KINDS = ("solid axle", "leaf springs", "trailing arm", "double wishbone", "strut", "motorcycle", "wagon")


def _rod(a, b, r: float) -> tuple[str, dict]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    turn = to_euler(min_rot(np.array([0.0, 0.0, 1.0]), b - a))
    return "field_cylinder", {"radius": r, "height": float(np.linalg.norm(b - a)), "center": (0.5 * (a + b)).round(6).tolist(), "rotation": [round(float(v), 4) for v in turn]}


def _box(size, center) -> tuple[str, dict]:
    return "field_box", {"size": list(size), "center": [float(v) for v in center]}


def _coil(a, b, r: float, wire: float = 0.018, turns: int = 4) -> tuple[str, dict]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    Q = min_rot(np.array([0.0, 0.0, 1.0]), b - a)
    t = np.linspace(0.0, 1.0, turns * 6 + 1)
    ring = np.c_[r * np.cos(2 * math.pi * turns * t), r * np.sin(2 * math.pi * turns * t), t * np.linalg.norm(b - a)]
    return "field_spline", {"points": json.dumps([{"co": [round(float(v), 5) for v in p], "handle": "auto"} for p in ring @ Q.T + a]), "radius": wire, "resolution": 4}


def _coilover(n: str, top, low) -> dict:
    """A shock with its rod and the coil round both."""
    top, low = np.asarray(top, float), np.asarray(low, float)
    d = low - top
    return {f"shock_{n}": _rod(top, top + 0.58 * d, 0.036), f"piston_{n}": _rod(top + 0.5 * d, low, 0.022),
            f"spring_{n}": _coil(top + 0.12 * d, top + 0.88 * d, 0.075)}  # fmt: skip


def _wheel(at) -> tuple[str, dict]:
    return "field_cylinder", {"radius": R, "height": W, "center": list(at), "rotation": [90.0, 0.0, 0.0]}


def parts(kind: str) -> tuple[dict[str, tuple[str, dict]], dict]:
    """({part: (node type, its settings)}, settings of the Vehicle node)."""
    out: dict[str, tuple[str, dict]] = {}
    if kind == "motorcycle":
        out["frame"] = _box((0.75, 0.16, 0.3), (0.0, 0.0, 0.72))
        out["wheel_front"], out["wheel_rear"] = _wheel((0.75, 0.0, R)), _wheel((-0.7, 0.0, R))
        lean = np.array([-0.45, 0.0, 1.0])
        for s, side in ((0.14, "l"), (-0.14, "r")):
            foot = np.array([0.75, s, R])
            out[f"fork_{side}"] = _rod(foot + 0.55 * lean, foot + 0.2 * lean, 0.03)
            out[f"fork_leg_{side}"] = _rod(foot + 0.3 * lean, foot, 0.022)
            out[f"swing_arm_{side}"] = _rod((-0.12, s, 0.45), (-0.7, s, R), 0.025)
        out |= _coilover("rear", (-0.25, 0.14, 0.8), (-0.5, 0.14, 0.41))
        return out, {}
    out["frame"] = _box((3.4, 0.5, 0.14) if kind != "wagon" else (3.2, 1.2, 0.2), (0.0, 0.0, 0.76 if kind != "wagon" else 0.85))
    for x, e in ((X, "front"), (-X, "rear")):
        if kind == "wagon":
            out[f"axle_{e}" + ("_pivot" if x > 0 else "")] = _box((0.12, 2 * Y - W, 0.12), (x, 0.0, R))
            out[f"post_{e}"] = _box((0.2, 0.2, 0.34), (x, 0.0, 0.6)) if x > 0 else _box((0.2, 0.9, 0.36), (x, 0.0, 0.59))
        elif kind in ("solid axle", "leaf springs"):
            out[f"axle_{e}"] = _rod((x, -(Y - 0.5 * W), R), (x, Y - 0.5 * W, R), 0.05)
        for s, side in ((1.0, "l"), (-1.0, "r")):
            n = f"{e}_{side}"
            hub = np.array([x, s * Y, R])
            out[f"wheel_{n}"] = _wheel(hub)
            inner = Y - 0.5 * W - 0.05
            if kind == "solid axle":
                out[f"spring_{n}"] = _coil((x, s * 0.42, 0.78), (x, s * 0.42, R + 0.04), 0.085)
                out[f"mount_{n}"] = _box((0.2, 0.36, 0.06), (x, s * 0.36, 0.8))
                out[f"shock_{n}"] = _rod((x - 0.3, s * 0.3, 0.8), (x - 0.13, s * 0.42, 0.55), 0.03)
                out[f"piston_{n}"] = _rod((x - 0.15, s * 0.4, 0.58), (x - 0.02, s * 0.5, R + 0.02), 0.022)
            elif kind == "leaf springs":
                out[f"leaf_{n}"] = _box((0.95, 0.07, 0.03), (x, s * 0.45, R + 0.07))
                for k, dx in (("a", 0.46), ("b", -0.46)):
                    out[f"hanger_{n}_{k}"] = _box((0.05, 0.08, 0.36), (x + dx, s * 0.45, 0.6))
                out[f"beside_{n}"] = _box((1.0, 0.3, 0.05), (x, s * 0.36, 0.78))
                out[f"shock_{n}"] = _rod((x - 0.25, s * 0.3, 0.76), (x - 0.12, s * 0.33, 0.56), 0.028)
                out[f"piston_{n}"] = _rod((x - 0.14, s * 0.325, 0.59), (x, s * 0.36, R + 0.03), 0.022)
            elif kind == "trailing arm":
                out[f"arm_{n}"] = _rod((x + 0.55, s * 0.55, 0.5), (x, s * 0.62, R), 0.04)
                out[f"stub_{n}"] = _rod((x + 0.55, s * 0.2, 0.62), (x + 0.55, s * 0.55, 0.56), 0.035)
                out |= _coilover(n, (x + 0.12, s * 0.55, 0.84), (x + 0.16, s * 0.6, 0.41))
                out[f"mount_{n}"] = _box((0.12, 0.42, 0.05), (x + 0.12, s * 0.4, 0.84))
            elif kind == "double wishbone":
                out[f"arm_lower_{n}"] = _box((0.3, inner - 0.22, 0.035), (x, s * 0.5 * (inner + 0.22), 0.22))
                out[f"arm_upper_{n}"] = _box((0.2, inner - 0.34, 0.03), (x, s * 0.5 * (inner + 0.34), 0.5))
                out[f"knuckle_{n}"] = _box((0.07, 0.06, 0.3), (x, s * inner, R))
                out[f"rail_{n}"] = _box((0.36, 0.2, 0.34), (x, s * 0.16, 0.38))
                out[f"tower_{n}"] = _box((0.16, 0.2, 0.05), (x + 0.2, s * 0.3, 0.86))
                out |= _coilover(n, (x + 0.2, s * 0.33, 0.84), (x + 0.12, s * 0.52, 0.24))
            elif kind == "strut":
                out[f"arm_{n}"] = _box((0.3, inner - 0.2, 0.035), (x, s * 0.5 * (inner + 0.2), 0.22))
                out[f"knuckle_{n}"] = _box((0.08, 0.06, 0.26), (x, s * inner, 0.34))
                out[f"rail_{n}"] = _box((0.36, 0.2, 0.5), (x, s * 0.12, 0.44))
                top, low = np.array([x - 0.03, s * 0.5, 1.02]), np.array([x, s * inner, 0.42])
                d = low - top
                out[f"strut_{n}"] = _rod(top, top + 0.6 * d, 0.035)
                out[f"strut_rod_{n}"] = _rod(top + 0.5 * d, low, 0.02)
                out[f"spring_{n}"] = _coil(top + 0.08 * d, top + 0.7 * d, 0.065)
                out[f"tower_{n}"] = _box((0.2, 0.4, 0.05), (x, s * 0.36, 1.03))
                out[f"post_{n}"] = _box((0.12, 0.08, 0.3), (x, s * 0.2, 0.9))
    return out, {"wheel_type": "hard", "grip": 0.6, "drive": "none", "steering": "none"} if kind == "wagon" else {}


def bumps(length: float) -> dict[str, tuple[str, dict]]:
    """A slab with low humps across it, by turns under the left and the right wheels."""
    out = {"slab": _box((length + 8.0, 5.0, 0.5), (0.5 * length, 0.0, -0.25))}
    for i in range(int((length - 6.0) / 2.6)):
        s = 1.0 if i % 2 else -1.0
        out[f"hump{i}"] = ("field_cylinder", {"radius": 0.6, "height": 1.3, "center": [5.0 + 2.6 * i, 0.85 * s, -0.5], "rotation": [90.0, 0.0, 0.0]})
    return out
