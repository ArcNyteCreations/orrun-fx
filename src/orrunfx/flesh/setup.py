# SPDX-License-Identifier: GPL-3.0-or-later
"""Sets a character's flesh up by itself: fits the bones and muscles, builds the tissue, and keeps both beside the
character's package so it happens once (``<package folder>/flesh``)."""

from __future__ import annotations

import hashlib
import os
import zipfile
import zlib
from pathlib import Path

import numpy as np

from .breast import Chest
from .groin import Groin
from .model import TissueModel, TissueSettings, joint_weights
from .pose import DRIVER

VERSION = 5  # of the fit and the tissue builder: raise it when either gives other numbers


def folder(package: str) -> Path:
    return Path(os.path.abspath(package)).parent / "flesh"


def refusal(ch) -> str | None:
    """Why this character can't have simulated flesh (None = it can)."""
    if getattr(ch, "sheet", None) is not None:
        return "its skin is a sheet of points, not a mesh"
    if ch.body is None or ch.body.joint_indices is None:
        return "its body has no skin weights"
    missing = sorted({j for j in DRIVER.values() if j not in set(ch.skeleton.joints)})
    return f"its rig has no joints named {', '.join(missing[:4])}" if missing else None


def triangles(ch) -> np.ndarray:
    counts, idx = np.asarray(ch.body.face_counts), np.asarray(ch.body.face_indices)
    at = np.r_[0, np.cumsum(counts)[:-1]]
    return np.concatenate([np.stack([idx[at[counts > k + 1]], idx[at[counts > k + 1] + k], idx[at[counts > k + 1] + k + 1]], 1)
                           for k in range(1, counts.max() - 1)])


def _key(ch) -> str:
    h = hashlib.sha256(f"{VERSION}".encode())
    for a in (ch.body.points, ch.body.face_indices, ch.body.joint_indices, ch.body.joint_weights, ch.skeleton.bind):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")
    np.savez_compressed(part, **{k: (v.astype(np.float32) if getattr(v, "dtype", None) == np.float64 else v) for k, v in arrays.items()})
    os.replace(part, path)


def _load(path: Path) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):  # none yet, or half a file: make it again
        return None


def fitted(ch, package: str, log=None) -> dict:
    """name -> (vertices, faces) of the character's bones and muscles; key "" holds how well each lies inside."""
    from .fit import fit
    from .shapes import BONES, MUSCLES

    path = folder(package) / f"fit-{_key(ch)}.npz"
    d = _load(path)
    if d is None:
        got = fit(ch.body.points, triangles(ch), log=log)
        d = {"inside": np.array([got.report[n][0] for n in [*BONES, *MUSCLES]]), "gap_mm": np.float32(got.gap_mm)}
        for n, (v, f) in got.shapes.items():
            d[n + "|v"], d[n + "|f"] = v.astype(np.float32), f
        _save(path, **d)
    return d


def shapes_of(d: dict) -> dict:
    return {k[:-2]: (d[k].astype(np.float64), d[k[:-2] + "|f"]) for k in d if k.endswith("|v")}


def tissue_path(ch, package: str, cell: float, region: str = "body") -> Path:
    return folder(package) / f"tissue-{_key(ch)}-{round(cell * 1e4)}-{region.replace(' ', '-')}.npz"


def prepare(ch, package: str, settings: TissueSettings, log=None) -> TissueModel:
    """The character's tissue model, set up now if it was not yet. Raises ValueError for one that can't have it."""
    from . import tissue

    why = refusal(ch)
    if why:
        raise ValueError(f"no muscle and skin simulation for this character: {why}")
    d = fitted(ch, package, log)
    shapes = shapes_of(d)
    path = tissue_path(ch, package, settings.cell, settings.region)
    t = _load(path)
    if t is None:
        b, joints = ch.body, list(ch.skeleton.joints)
        ji, jw = np.asarray(b.joint_indices), np.asarray(b.joint_weights, float)
        bind = np.asarray(ch.skeleton.bind, float)
        t = tissue.build(shapes, b.points, triangles(ch), joints, bind, ji, jw, settings.cell, settings.region, log)
        t["rim_w"] = joint_weights(np.asarray(b.points, float), ji, jw, len(joints), t["x"][t["rim"]])
        t |= Chest(shapes, b.points, triangles(ch)).tissue(t)
        t |= Groin(shapes, b.points, triangles(ch)).tissue(t)
        _save(path, **t)
        t = _load(path)
        if t is None:
            raise RuntimeError(f"The flesh of this body could not be read back from {path}")
    return TissueModel(t, shapes, ch.skeleton.joints, ch.skeleton.bind, t["rim_w"], settings)
