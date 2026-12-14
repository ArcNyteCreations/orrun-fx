# SPDX-License-Identifier: GPL-3.0-or-later
"""Click a pin, get a hinge: where a joint goes, read off the named feature that was clicked.

The field knows its shapes exactly, so the joint lands on the real axis, not on a guess from the mesh:

- a cylinder or cone (its wall, a cap, a rim or the whole part): a **hinge** on its axis, at its centre;
- a seam between a cylinder and a plate (``boss.wall|plate.+z``): a hinge on the cylinder's axis, at the seam;
- a straight seam between two flat faces (a hatch on a frame): a **hinge** along the seam, at its middle;
- a flat face: a **slider** along the face's normal, at the face's middle;
- a sphere or capsule: a **ball** at its centre;
- a box part: a **fixed** joint at its centre.
"""

from __future__ import annotations

import numpy as np

from ..fields import features as F


def _axis_of(r, shape: str) -> tuple[np.ndarray, np.ndarray] | None:
    n = r.nodes.get(shape)
    if n is None or n["kind"] not in ("cylinder", "cone", "torus", "capsule"):
        return None
    R, t, _ = F.frame(n)
    _, off = F.placement(r, shape)
    return off + t, R @ np.array([0.0, 0.0, 1.0])


def suggest(r, name: str) -> dict:
    """The joint a click on feature ``name`` of recipe ``r`` suggests: ``{kind, anchor, axis, shape, why}``."""
    feat = F.resolve(r, name)
    k = feat.kind
    owners = F.owners_of(name)
    round_ = next((o for o in owners if _axis_of(r, o) is not None), None)
    if round_ is not None:
        found = _axis_of(r, round_)
        assert found is not None  # round_ was picked because it has an axis
        c, ax = found
        anchor = c + ((feat.point - c) @ ax) * ax if k == "edge" else c  # a seam: where it meets; else the middle
        return _out("hinge", anchor, ax, round_, f"on {round_}'s axis")
    if k == "edge" and not feat.info.get("rim") and "d" in feat.info:
        d = np.asarray(feat.info["d"], np.float64)
        return _out("hinge", feat.point, d / np.linalg.norm(d), feat.owner, f"along the seam {name}")
    if k == "face" and feat.normal is not None:
        return _out("slider", feat.point, feat.normal, feat.owner, f"sliding along {name}'s normal")
    n = r.nodes.get(feat.owner, {})
    if n.get("kind") in ("sphere", "capsule"):
        return _out("ball", feat.point, np.array([0.0, 0.0, 1.0]), feat.owner, f"at {feat.owner}'s centre")
    return _out("fixed", feat.point, np.array([0.0, 0.0, 1.0]), feat.owner, f"at {feat.owner}'s centre")


def _out(kind: str, anchor, axis, shape: str, why: str) -> dict:
    a = np.asarray(axis, np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    # one spelling for a direction: the first non-zero component positive, so a pin's axis doesn't flip by click
    nz = np.nonzero(np.abs(a) > 1e-9)[0]
    if len(nz) and a[nz[0]] < 0:
        a = -a
    return {
        "kind": kind,
        "anchor": [round(float(v), 9) for v in anchor],
        "axis": [round(float(v), 9) for v in a],
        "shape": shape,
        "why": why,
    }
