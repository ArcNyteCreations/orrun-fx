# SPDX-License-Identifier: GPL-3.0-or-later
"""BVH motion capture: our own reader and writer (anatomical rig A8, orrun-fx docs/characters/anatomical-rig.md).

A BVH file is a joint tree (``OFFSET`` from the parent, ``CHANNELS`` per joint, ``End Site`` tips) and one line of
channel values per frame. Rotations apply in the order the channels are listed (``Zrotation Xrotation
Yrotation``: R = Rz Rx Ry, each about the parent-aligned joint frame), degrees; positions are in the file's unit.

``read_bvh`` returns a ``Clip``; ``Clip.motion()`` turns it into a ``Motion``: world joint positions per frame in
the package conventions (metres, Z up, facing -Y, left +X), which is all retargeting (``rig.retarget``) needs.
Most BVH files are Y up and face +Z (``up="y"``): (x, y, z) becomes (x, -z, y), a proper rotation, so left stays
left. ``End Site`` tips become joints named ``<parent>_end`` (a foot's toe tip is what touches the ground).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_AXES = {"x": 0, "y": 1, "z": 2}
Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # Y-up, +Z forward -> Z-up, -Y forward


@dataclass
class Motion:
    """World joint positions per frame (metres, Z up, facing -Y): what a retarget reads from any source."""

    names: list[str]
    parents: np.ndarray  # (J,) parent index, -1 for the root
    rest: np.ndarray  # (J, 3) rest (bind) positions
    positions: np.ndarray  # (F, J, 3)
    fps: float

    @property
    def frames(self) -> int:
        return len(self.positions)

    def index(self, name: str) -> int:
        return self.names.index(name)


@dataclass
class Clip:
    names: list[str]
    parents: list[int]
    offsets: np.ndarray  # (J, 3) from the parent, file units
    channels: list[list[str]]  # per joint, e.g. ["Xposition", ..., "Zrotation", "Xrotation", "Yrotation"]
    frames: np.ndarray  # (F, C) all channels of each frame, in file order
    frame_time: float
    ends: list[bool] = field(default_factory=list)  # True for End Site tips (no channels)

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time if self.frame_time > 0 else 30.0

    def _columns(self) -> list[slice]:
        out, c = [], 0
        for ch in self.channels:
            out.append(slice(c, c + len(ch)))
            c += len(ch)
        return out

    def world(self) -> tuple[np.ndarray, np.ndarray]:
        """Rotations (F, J, 3, 3) and positions (F, J, 3), file axes and units."""
        F, J = len(self.frames), len(self.names)
        R = np.empty((F, J, 3, 3))
        t = np.empty((F, J, 3))
        for j, (cols, ch) in enumerate(zip(self._columns(), self.channels, strict=True)):
            vals = self.frames[:, cols]
            Rl = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
            tl = np.broadcast_to(self.offsets[j], (F, 3)).copy()
            for k, name in enumerate(ch):
                axis = _AXES[name[0].lower()]
                if name.lower().endswith("position"):
                    tl[:, axis] += vals[:, k]
                else:
                    Rl = Rl @ _axis_rotation(axis, np.radians(vals[:, k]))
            p = self.parents[j]
            if p < 0:
                R[:, j], t[:, j] = Rl, tl
            else:
                R[:, j] = R[:, p] @ Rl
                t[:, j] = t[:, p] + np.einsum("fab,fb->fa", R[:, p], tl)
        return R, t

    def rest(self) -> np.ndarray:
        """(J, 3) positions with every channel at zero (the file's bind pose), file axes and units."""
        t = np.zeros((len(self.names), 3))
        for j, p in enumerate(self.parents):
            t[j] = self.offsets[j] + (t[p] if p >= 0 else 0.0)
        return t

    def motion(self, unit: float = 0.01, up: str = "y") -> Motion:
        """World positions in metres, Z up, facing -Y. ``unit``: metres per file unit (0.01 for centimetres,
        the usual mocap unit; 1 for metres). ``up``: "y" (most files) or "z"."""
        M = Y_UP if up == "y" else np.eye(3)
        _, t = self.world()
        return Motion(list(self.names), np.asarray(self.parents), unit * self.rest() @ M.T, unit * t @ M.T, self.fps)


def _axis_rotation(axis: int, a: np.ndarray) -> np.ndarray:
    """(N, 3, 3) right-handed turns by ``a`` radians about x, y or z (0, 1, 2)."""
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3  # cyclic (y: z then x), so all three axes turn the same way
    R[:, axis, axis] = 1.0
    R[:, i, i], R[:, j, j] = c, c
    R[:, i, j], R[:, j, i] = -s, s
    return R


def read_bvh(text: str) -> Clip:
    """Parse a BVH file's text. Raises ValueError with the line where it went wrong."""
    toks = text.split()
    i = 0
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    ends: list[bool] = []
    stack: list[int] = []

    def need(word: str) -> None:
        nonlocal i
        if i >= len(toks) or toks[i].upper() != word:
            raise ValueError(f"BVH: expected {word} at token {i} ({toks[i] if i < len(toks) else 'end of file'})")
        i += 1

    need("HIERARCHY")
    last = -1
    while i < len(toks) and toks[i].upper() != "MOTION":
        w = toks[i].upper()
        if w in ("ROOT", "JOINT"):
            name = toks[i + 1]
            i += 2
            names.append(name)
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            ends.append(False)
            last = len(names) - 1
        elif w == "END":  # End Site
            i += 2
            names.append(f"{names[stack[-1]]}_end")
            parents.append(stack[-1])
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            ends.append(True)
            last = len(names) - 1
        elif w == "{":
            stack.append(last)
            i += 1
        elif w == "}":
            stack.pop()
            i += 1
        elif w == "OFFSET":
            offsets[last] = [float(x) for x in toks[i + 1 : i + 4]]
            i += 4
        elif w == "CHANNELS":
            n = int(toks[i + 1])
            channels[last] = toks[i + 2 : i + 2 + n]
            i += 2 + n
        else:
            raise ValueError(f"BVH: unexpected {toks[i]!r} in the hierarchy")
    need("MOTION")
    need("FRAMES:")
    F = int(toks[i])
    i += 1
    need("FRAME")
    need("TIME:")
    dt = float(toks[i])
    i += 1
    C = sum(len(c) for c in channels)
    vals = np.asarray(toks[i : i + F * C], np.float64)
    if vals.size != F * C:
        raise ValueError(f"BVH: {F} frames of {C} channels need {F * C} values, the file has {vals.size}")
    return Clip(names, parents, np.asarray(offsets, np.float64), channels, vals.reshape(F, C), dt, ends)


def write_bvh(clip: Clip) -> str:
    """The clip as BVH text (round trips through ``read_bvh``; joints come back depth first)."""
    kids: dict[int, list[int]] = {}
    for j, p in enumerate(clip.parents):
        kids.setdefault(p, []).append(j)
    out = ["HIERARCHY"]
    order: list[int] = []  # joints in the order the file lists them (depth first): the channel columns follow it

    def emit(j: int, depth: int) -> None:
        order.append(j)
        pad = "  " * depth
        o = " ".join(f"{v:.6f}" for v in clip.offsets[j])
        if clip.ends and clip.ends[j]:
            out.extend([f"{pad}End Site", f"{pad}{{", f"{pad}  OFFSET {o}", f"{pad}}}"])
            return
        out.append(f"{pad}{'ROOT' if clip.parents[j] < 0 else 'JOINT'} {clip.names[j]}")
        out.append(f"{pad}{{")
        out.append(f"{pad}  OFFSET {o}")
        out.append(f"{pad}  CHANNELS {len(clip.channels[j])} {' '.join(clip.channels[j])}".rstrip())
        for c in kids.get(j, []):
            emit(c, depth + 1)
        out.append(f"{pad}}}")

    for r in kids.get(-1, []):
        emit(r, 0)
    cols = clip._columns()
    frames = np.concatenate([clip.frames[:, cols[j]] for j in order], 1) if order else clip.frames
    out += ["MOTION", f"Frames: {len(clip.frames)}", f"Frame Time: {clip.frame_time:.8f}"]
    out += [" ".join(f"{v:.6f}" for v in row) for row in frames]
    return "\n".join(out) + "\n"


__all__ = ["Y_UP", "Clip", "Motion", "read_bvh", "write_bvh"]
