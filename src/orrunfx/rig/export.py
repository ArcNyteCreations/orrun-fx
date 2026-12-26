# SPDX-License-Identifier: GPL-3.0-or-later
"""Skeleton export: the rig's bodies as a joint hierarchy with their motion, for Blender, Maya, Houdini or a game
engine.

- **BVH** (Blender: File > Import > Motion Capture): one joint per body, at the pivot of the joint it hangs on,
  in metres, with six channels each (``Xposition Yposition Zposition Zrotation Xrotation Yrotation``) so sliders
  and pistons export as well as hinges. Z is up, as in Orrastra.
- **JSON**: the same hierarchy plus the rig itself (kinds, axes, limits) and each body's world transform per
  frame (a quaternion and a translation), for tools that rebuild the joints.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import solve as K
from . import spec as S


def hierarchy(rig: dict) -> dict[str, dict]:
    """body -> {parent body or "", pivot (rest, m), joint id}. Barrels and rods hang on their piston's end."""
    out: dict[str, dict] = {}
    for b in rig["bodies"]:
        out[b] = {"parent": "", "pivot": [0.0, 0.0, 0.0], "joint": ""}
    for j in rig["joints"]:
        if j["kind"] in S.TREE:
            p = j.get("parent", S.WORLD)
            out[j["child"]] = {"parent": "" if p == S.WORLD else p, "pivot": [float(v) for v in j["anchor"]],
                               "joint": j["id"]}  # fmt: skip
        elif j["kind"] == "piston":
            for key, end in (("barrel", j["a"]), ("rod", j["b"])):
                if j.get(key):
                    p = end.get("body", S.WORLD)
                    out[j[key]] = {"parent": "" if p == S.WORLD else p, "pivot": [float(v) for v in end["point"]],
                                   "joint": j["id"]}  # fmt: skip
    return out


def zxy(R: np.ndarray) -> list[float]:
    """Degrees (z, x, y) with R = Rz(z) Rx(x) Ry(y): BVH's Zrotation Xrotation Yrotation."""
    x = np.arcsin(np.clip(R[2, 1], -1.0, 1.0))
    if abs(np.cos(x)) > 1e-9:
        y = np.arctan2(-R[2, 0], R[2, 2])
        z = np.arctan2(-R[0, 1], R[1, 1])
    else:
        y = 0.0
        z = np.arctan2(R[1, 0], R[0, 0])
    return [float(np.degrees(a)) for a in (z, x, y)]


def zxy_matrix(z: float, x: float, y: float) -> np.ndarray:
    return K.rot([0, 0, 1], z) @ K.rot([1, 0, 0], x) @ K.rot([0, 1, 0], y)


def _children(h: dict) -> dict[str, list[str]]:
    kids: dict[str, list[str]] = {"": []}
    for b in h:
        kids.setdefault(b, [])
    for b in sorted(h):
        kids[h[b]["parent"]].append(b)
    return kids


def bvh(rig: dict, frames: list[dict], fps: float) -> str:
    """BVH text for poses ``frames`` (each ``{body: (R, t)}``, a body missing stays at rest)."""
    h = hierarchy(rig)
    kids = _children(h)
    lines = [
        "HIERARCHY",
        "ROOT world",
        "{",
        "\tOFFSET 0.000000 0.000000 0.000000",
        "\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
    ]
    order: list[str] = []

    def write(b: str, depth: int) -> None:
        order.append(b)
        tab = "\t" * depth
        pp = np.asarray(h[h[b]["parent"]]["pivot"] if h[b]["parent"] else [0.0, 0.0, 0.0])
        off = np.asarray(h[b]["pivot"]) - pp
        lines.extend([f"{tab}JOINT {b}", f"{tab}{{", f"{tab}\tOFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}",
                      f"{tab}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"])  # fmt: skip
        if kids[b]:
            for c in kids[b]:
                write(c, depth + 1)
        else:
            lines.extend(
                [f"{tab}\tEnd Site", f"{tab}\t{{", f"{tab}\t\tOFFSET 0.000000 0.000000 0.100000", f"{tab}\t}}"]
            )
        lines.append(f"{tab}}}")

    for b in kids[""]:
        write(b, 1)
    lines.append("}")
    lines += ["MOTION", f"Frames: {len(frames)}", f"Frame Time: {1.0 / fps:.6f}"]
    for T in frames:
        vals = [0.0] * 6
        for b in order:
            R, t = T.get(b, K.IDENT)
            par = h[b]["parent"]
            Rp, tp = T.get(par, K.IDENT) if par else K.IDENT
            piv = np.asarray(h[b]["pivot"])
            ppiv = np.asarray(h[par]["pivot"]) if par else np.zeros(3)
            world = R @ piv + t
            pworld = Rp @ ppiv + tp
            local = Rp.T @ (world - pworld) - (piv - ppiv)
            vals += [*map(float, local), *zxy(Rp.T @ R)]
        lines.append(" ".join(f"{v:.6f}" for v in vals))
    return "\n".join(lines) + "\n"


def skeleton_json(rig: dict, frames: list[dict], fps: float, start: float) -> dict:
    from .physical import qfrom

    h = hierarchy(rig)
    out_frames = []
    for T in frames:
        row = {}
        for b in h:
            R, t = T.get(b, K.IDENT)
            row[b] = {"q": [round(float(v), 9) for v in qfrom(R)], "t": [round(float(v), 9) for v in t]}
        out_frames.append(row)
    return {"format": "orrunfx.skeleton/1", "fps": fps, "start": start, "units": "m", "up": "z",
            "bodies": h, "rig": rig, "frames": out_frames,
            "note": "q (w, x, y, z) and t map each body from the rest model to its pose: x' = R(q) x + t"}  # fmt: skip


def write(path: str | Path, rig: dict, frames: list[dict], fps: float, start: float) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".bvh":
        text = bvh(rig, frames, fps)
    elif p.suffix.lower() == ".json":
        text = json.dumps(skeleton_json(rig, frames, fps, start), indent=1)
    else:
        raise S.RigError("export to a .bvh or a .json file")
    from ..scene.scene import atomic_write_text

    atomic_write_text(p, text)
    return p
