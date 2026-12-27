# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready skeletons for animals, beside the general ones in :mod:`.plans`: horse, cat, wolf, bird, fish, tail and tentacle.

Each is a plan like any other (joints as plain data, the left half mirrored), with the proportions of the animal standing
square. Heights and lengths follow published side views and body measures: a horse is about as long as it is tall at the
withers, a cat's trunk is longer than its legs, a bird's knee is hidden high at the belly and what looks like a backward
knee is its ankle. They are a starting place: laying one in a mesh (``character.creature``) moves every joint."""

from __future__ import annotations

import numpy as np

from .plans import Plan, _chain, _j, _scaled

SMALL = {"flex": [-60, 60]}


def _head(parent, at, muzzle, girth, jaw_drop=0.05) -> list[dict]:
    at, muzzle = np.asarray(at, float), np.asarray(muzzle, float)
    away = muzzle - at
    down = np.array([0.0, 0.0, -jaw_drop])
    return [_j("head", parent, at, "neck", "neck", girth, bone_radius=0.6 * girth), _j("head_end", "head", muzzle),
            _j("jaw", "head", at + 0.15 * away + down, "jaw", "jaw", 0.4 * girth, hinge=[1, 0, 0]),
            _j("jaw_end", "jaw", at + 0.92 * away + 1.2 * down)]  # fmt: skip


def _legs(rear, front, girths) -> list[dict]:
    """The left legs from side views: ``rear`` hip, stifle, hock, hindpaw and toe tip, ``front`` scapula, shoulder, elbow,
    carpus, forepaw and toe tip, each (x, y, z)."""
    g = girths
    out = [
        _j("hip.L", "pelvis", rear[0], "hip", "ball", g[0], mirror=True),
        _j("stifle.L", "hip.L", rear[1], "knee", "hinge", g[1], mirror=True, ranges=SMALL),
        _j("hock.L", "stifle.L", rear[2], "ankle", "hinge", g[2], mirror=True, ranges=SMALL),
        _j("hindpaw.L", "hock.L", rear[3], "toe", "wrist", g[3], mirror=True),
        _j("hindpaw_end.L", "hindpaw.L", rear[4], mirror=True),
        _j("scapula.L", "chest", front[0], "girdle", "girdle", g[1], mirror=True, hinge=[1, 0, 0]),
        _j("shoulder.L", "scapula.L", front[1], "shoulder", "ball", g[0], mirror=True),
        _j("elbow.L", "shoulder.L", front[2], "elbow", "hinge", g[1], mirror=True, ranges=SMALL),
        _j("carpus.L", "elbow.L", front[3], "wrist", "hinge", g[2], mirror=True, ranges={"flex": [-90, 90]}),
        _j("forepaw.L", "carpus.L", front[4], "toe", "wrist", g[3], mirror=True),
        _j("forepaw_end.L", "forepaw.L", front[5], mirror=True),
    ]
    return out


def _tail(points, parent, girths) -> list[dict]:
    n = len(points) - 1
    js = _chain([f"tail{i + 1:02d}" for i in range(n)], parent, points[:-1], "tail", "tail", list(np.linspace(*girths, n)))
    return [*js, _j("tail_end", js[-1]["name"], points[-1])]


def _trunk(points, girth) -> list[dict]:
    names = ["pelvis", *[f"spine{i + 1:02d}" for i in range(len(points) - 2)], "chest"]
    return [_j("root", None, (0, 0, 0)), *_chain(names, "root", points, "spine", "spine", girth)]


def _neck(points, girths) -> list[dict]:
    n = len(points)
    return _chain([f"neck{i + 1:02d}" for i in range(n)], "chest", points, "neck", "neck", list(np.linspace(*girths, n)))


def horse(scale: float = 1.0, tail: int = 4) -> Plan:
    """1.6 m at the withers: a long neck carried high, legs that end in one hoof, a tail that hangs."""
    js = _trunk([(0, 0.36, 0.90), (0, 0.18, 0.88), (0, 0.0, 0.86), (0, -0.17, 0.84)], 0.16)
    js += _neck([(0, -0.36, 0.86), (0, -0.48, 1.00), (0, -0.59, 1.15), (0, -0.68, 1.28)], (0.12, 0.07))
    js += _head("neck04", (0, -0.76, 1.37), (0, -1.02, 1.06), 0.075, 0.07)
    t = np.linspace(0, 1, tail + 1)
    js += _tail([(0, 0.50 + 0.08 * np.sin(1.5 * k), 0.90 - 0.55 * k) for k in t], "pelvis", (0.04, 0.02))
    js += _legs([(0.10, 0.34, 0.77), (0.11, 0.24, 0.58), (0.10, 0.42, 0.33), (0.10, 0.39, 0.12), (0.10, 0.34, 0.01)],
                [(0.06, -0.24, 0.93), (0.10, -0.40, 0.69), (0.10, -0.28, 0.55), (0.10, -0.29, 0.30), (0.10, -0.29, 0.12), (0.10, -0.34, 0.01)],
                (0.09, 0.06, 0.035, 0.03))  # fmt: skip
    return Plan("Horse", _scaled(js, 1.6 * scale))


def cat(scale: float = 1.0, tail: int = 7) -> Plan:
    """0.25 m at the shoulder: a long soft back, bent legs on toes, a long tail."""
    js = _trunk([(0, 0.50, 0.92), (0, 0.27, 0.95), (0, 0.03, 0.93), (0, -0.24, 0.89)], 0.17)
    js += _neck([(0, -0.48, 0.95), (0, -0.60, 1.04)], (0.11, 0.10))
    js += _head("neck02", (0, -0.70, 1.13), (0, -0.98, 1.05), 0.14, 0.08)
    t = np.linspace(0, 1, tail + 1)
    js += _tail([(0, 0.66 + 0.95 * k, 0.90 - 0.45 * k + 0.25 * k * k) for k in t], "pelvis", (0.05, 0.03))
    js += _legs([(0.11, 0.54, 0.80), (0.15, 0.34, 0.52), (0.13, 0.62, 0.27), (0.13, 0.52, 0.05), (0.13, 0.36, 0.02)],
                [(0.07, -0.36, 0.98), (0.12, -0.54, 0.72), (0.12, -0.34, 0.47), (0.12, -0.42, 0.14), (0.12, -0.46, 0.04), (0.12, -0.60, 0.02)],
                (0.11, 0.08, 0.05, 0.045))  # fmt: skip
    return Plan("Cat", _scaled(js, 0.25 * scale))


def wolf(scale: float = 1.0, tail: int = 5) -> Plan:
    """0.8 m at the shoulder: a deep chest, long legs on toes, a level back. Dogs start here too."""
    js = _trunk([(0, 0.44, 0.90), (0, 0.24, 0.91), (0, 0.03, 0.89), (0, -0.18, 0.84)], 0.16)
    js += _neck([(0, -0.40, 0.92), (0, -0.54, 1.03)], (0.12, 0.10))
    js += _head("neck02", (0, -0.66, 1.13), (0, -1.03, 1.02), 0.09, 0.06)
    t = np.linspace(0, 1, tail + 1)
    js += _tail([(0, 0.56 + 0.22 * k, 0.88 - 0.52 * k) for k in t], "pelvis", (0.05, 0.03))
    js += _legs([(0.09, 0.46, 0.79), (0.11, 0.33, 0.53), (0.10, 0.57, 0.27), (0.10, 0.50, 0.06), (0.10, 0.38, 0.02)],
                [(0.06, -0.24, 0.97), (0.10, -0.38, 0.71), (0.10, -0.22, 0.50), (0.10, -0.25, 0.18), (0.10, -0.29, 0.05), (0.10, -0.41, 0.02)],
                (0.10, 0.065, 0.04, 0.035))  # fmt: skip
    return Plan("Wolf", _scaled(js, 0.8 * scale))


def bird(scale: float = 1.0, neck: int = 3) -> Plan:
    """0.5 m tall, standing with its wings held out: hand, forearm and upper arm in each wing, a fan of a tail."""
    js = _trunk([(0, 0.16, 0.54), (0, 0.04, 0.58), (0, -0.10, 0.64)], 0.12)
    k = np.linspace(0, 1, neck)
    js += _neck([(0, -0.20 - 0.08 * i, 0.74 + 0.20 * i) for i in k], (0.07, 0.055))
    js += _head(f"neck{neck:02d}", (0, -0.31, 1.0), (0, -0.52, 0.96), 0.055, 0.025)
    js += _tail([(0, 0.27, 0.51), (0, 0.42, 0.47), (0, 0.66, 0.42)], "pelvis", (0.05, 0.03))
    js += [
        _j("thigh.L", "pelvis", (0.09, 0.08, 0.49), "hip", "ball", 0.07, mirror=True),
        _j("shin.L", "thigh.L", (0.11, -0.05, 0.37), "knee", "hinge", 0.045, mirror=True, hinge=[1, 0, 0]),
        _j("foot.L", "shin.L", (0.11, 0.08, 0.21), "ankle", "wrist", 0.02, mirror=True),
        _j("toe.L", "foot.L", (0.11, 0.0, 0.03), "toe", "digit", 0.02, mirror=True, ranges={"flex": [-50, 50]}),
        _j("toe_end.L", "toe.L", (0.11, -0.13, 0.01), mirror=True),
        _j("wingroot.L", "chest", (0.05, -0.12, 0.70), "girdle", "girdle", 0.05, mirror=True, hinge=[0, 1, 0]),
        _j("wing.L", "wingroot.L", (0.12, -0.09, 0.72), "wing", "wing", 0.05, mirror=True, hinge=[0, 0, 1], ranges={"flap": [-80, 80]}),
        _j("wingfore.L", "wing.L", (0.40, 0.03, 0.73), "wing", "hinge", 0.03, mirror=True, hinge=[0, 0, 1], ranges={"flex": [-20, 140]}),
        _j("winghand.L", "wingfore.L", (0.74, -0.09, 0.73), "wing", "wrist", 0.02, mirror=True, hinge=[0, 0, 1], ranges={"flex": [-140, 30]}),
        _j("winghand_end.L", "winghand.L", (1.35, 0.05, 0.73), mirror=True),
    ]  # fmt: skip
    return Plan("Bird", _scaled(js, 0.5 * scale))


def fish(scale: float = 1.0, tail: int = 5) -> Plan:
    """0.5 m long: a stiff head and trunk, a body that swings side to side, and a pair of front fins."""
    js = [_j("root", None, (0, 0, 0)), _j("trunk", "root", (0, -0.12, 0.25), "spine", "spine", 0.10)]
    js += [_j("head", "trunk", (0, -0.28, 0.25), "neck", "neck", 0.09, bone_radius=0.05), _j("head_end", "head", (0, -0.50, 0.24)),
           _j("jaw", "head", (0, -0.32, 0.20), "jaw", "jaw", 0.03, hinge=[1, 0, 0]), _j("jaw_end", "jaw", (0, -0.49, 0.22))]  # fmt: skip
    js += _tail([(0, y, 0.25) for y in np.linspace(0.0, 0.50, tail + 1)], "trunk", (0.09, 0.02))
    js += [_j("fin.L", "trunk", (0.06, -0.20, 0.19), "tail", "tail", 0.02, mirror=True), _j("fin_end.L", "fin.L", (0.16, -0.08, 0.14), mirror=True)]
    return Plan("Fish", _scaled(js, scale))


def tail(scale: float = 1.0, segments: int = 8) -> Plan:
    """A tail by itself, 1 m long, going back from where it is attached."""
    js = [_j("root", None, (0, 0, 0)), *_tail([(0, y, 0.5) for y in np.linspace(0, 1, segments + 1)], "root", (0.07, 0.02))]
    return Plan("Tail", _scaled(js, scale))


def tentacle(scale: float = 1.0, segments: int = 12) -> Plan:
    """A tentacle, trunk or rope of flesh, 1.5 m tall, standing on its base."""
    pts = [(0, 0, z) for z in np.linspace(0, 1.5, segments + 1)]
    js = _chain([f"tentacle{i + 1:02d}" for i in range(segments)], "root", pts[:-1], "tail", "tail", list(np.linspace(0.12, 0.03, segments)),
                ranges={"lift": [-40, 40], "swing": [-40, 40]})  # fmt: skip
    return Plan("Tentacle", _scaled([_j("root", None, (0, 0, 0)), *js, _j("tentacle_end", js[-1]["name"], pts[-1])], scale))


TEMPLATES = {"horse": horse, "cat": cat, "wolf": wolf, "bird": bird, "fish": fish, "tail": tail, "tentacle": tentacle}
