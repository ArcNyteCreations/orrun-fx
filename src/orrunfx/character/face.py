# SPDX-License-Identifier: GPL-3.0-or-later
"""Faces that move: the 52 ARKit shapes of a character package, posed on top of the skeleton.

A package with a face has ``face.npz`` beside its root layer (``save``). ``Face.moves(weights)`` gives the rest-pose
moves of the points it touches: shapes add up, eyeballs turn as round balls with the eyeLook weights, and lids slide
over the eyeball instead of through it. ``turned`` takes those moves along with the skinned skeleton."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..core.limits import index32
from .person_eyes import clear
from .embers import OVER

FILE = "face.npz"
VERSION = 1
TURN = {"In": 32.0, "Out": 32.0, "Up": 25.0, "Down": 30.0}  # degrees of the eyeball at a full eyeLook weight
EYES_APART = 0.063 / 1.7  # of a person's height, for a face with neither eyeballs nor blinks
LID_GAP = 2e-4  # metres a lid stays off the eyeball
LID_OVER = 1.04  # of the eyeball's radius: the lids ride over the cornea too, and over glowing eyes (``embers.OVER``)


def save(package: str | Path, names: list[str], mesh, cornea: bool = False) -> None:
    arrays: dict[str, Any] = {"version": VERSION, "names": np.array(names), "ids": index32(mesh.face_ids, "face points"),
              "moves": mesh.face.astype(np.float32), "points": len(mesh.points)}  # fmt: skip
    for k, ((ids, centre, radius), lids) in enumerate(zip(mesh.eyes, mesh.lids, strict=True)):
        arrays |= {f"eye{k}": ids.astype(np.int32), f"centre{k}": centre, f"radius{k}": radius, f"lids{k}": lids.astype(np.int32)}
    if cornea:
        arrays["cornea"] = True
    arrays["rest"] = mesh.points.astype(np.float32)
    np.savez_compressed(Path(package).parent / FILE, **arrays)


class Face:
    def __init__(self, path: Path):
        with np.load(path) as z:
            if int(z["version"]) != VERSION:
                raise ValueError(f"{path}: face version {int(z['version'])} (this reads {VERSION})")
            self.names = [str(n) for n in z["names"]]
            self.index = {n: i for i, n in enumerate(self.names)}
            rest = z["rest"].astype(np.float64)
            eyes = [(z[f"eye{k}"], z[f"centre{k}"], float(z[f"radius{k}"]), z[f"lids{k}"]) for k in (0, 1)]
            ids = z["ids"]
            extra = set(z.files)
            self.ids = np.unique(np.concatenate([ids, *(e[0] for e in eyes), *(e[3] for e in eyes)]))
            shapes = np.zeros((len(self.names), len(self.ids), 3), np.float32)
            shapes[:, np.searchsorted(self.ids, ids)] = z["moves"]
        self.shapes = shapes.reshape(len(self.names), -1)
        self.rest = rest[self.ids]
        self.points = len(rest)
        self.tall = float(np.ptp(rest[:, 2]))
        self.cornea = bool("cornea" in extra)  # a real one, of a known shape, which the lids ride over
        self.radius = eyes[0][2]
        self.eyes = []
        self.above: list[Any] = []  # for each eye, how far out its lids stay as they move: (eyeball radius, which lie outside it, the least of those)
        for e, c, r, lids in eyes:
            at, ball = np.searchsorted(self.ids, lids), np.searchsorted(self.ids, e)
            out = np.linalg.norm(self.rest[at] - c, axis=1)
            proud = float(np.clip(np.linalg.norm(self.rest[ball] - c, axis=1).max() / r - 1, 0, 0.15)) if len(ball) and r > 0 else 0.0
            over = max(LID_OVER, OVER * (1 + proud)) * r + LID_GAP
            self.eyes.append((ball, c, at, np.minimum(out, over)))
            # (what lay deeper stays deeper, so the inner side of a lid doesn't show through the outer one)
            self.above.append((r, out > r, over + 0.25 * np.clip(out - r, 0, 0.1 * r)))

    def mouth(self):
        """The sizes of the shapes and what they do to the lips (audio/voice/mouth.py), for speech made on another head."""
        from ..audio.voice.mouth import measure

        return measure(self.names, self.rest, self.shapes.reshape(len(self.names), -1, 3), self.sockets())

    def sockets(self) -> np.ndarray:
        """(2, 3) where the left and the right eye are. An eyeball the import didn't find has no centre of its own (it is saved
        as 0, 0, 0): then the middle of what that eye's blink moves, else a person's usual distance round the middle of the jaw."""
        shapes = self.shapes.reshape(len(self.names), -1, 3)
        pull = lambda n: (shapes[self.index[n]].astype(np.float64) ** 2).sum(1) if n in self.index else np.zeros(len(self.rest))  # noqa: E731
        out: list = []
        for (ball, c, *_), side in zip(self.eyes, ("Left", "Right"), strict=True):
            w = pull("eyeBlink" + side)
            out.append(c if len(ball) else w @ self.rest / w.sum() if w.sum() > 0 else None)
        usual = EYES_APART * self.tall
        if any(c is None for c in out) or np.linalg.norm(out[0] - out[1]) < 0.3 * usual:  # (one shape may shut both eyes)
            jaw = pull("jawOpen")
            middle = jaw @ self.rest / jaw.sum() if jaw.sum() > 0 else self.rest.mean(0)
            return middle + 0.5 * usual * np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        return np.stack(out)

    def vector(self, weights: dict) -> np.ndarray:
        w = np.zeros(len(self.names))
        for n, v in weights.items():
            i = self.index.get(n)
            if i is not None:
                w[i] = v
        return np.clip(w, 0.0, 1.0)

    def moves(self, w: np.ndarray) -> np.ndarray:
        """(len(ids), 3) moves at rest for the 52 weights ``w``. mouthClose shuts what jawOpen opened and no more: beyond that it
        would fold the lower lip up over the nose, and lip sync and face capture both ask for it on an m, b or w."""
        w = np.array(w, np.float32)
        jaw, shut = self.index["jawOpen"], self.index["mouthClose"]
        w[shut] = min(w[shut], w[jaw])
        out = (np.asarray(w, np.float32) @ self.shapes).reshape(-1, 3).astype(np.float64)
        for k, (ball, c, lids, least) in enumerate(self.eyes):
            side, sign = ("Left", 1.0) if k == 0 else ("Right", -1.0)
            look = {d: w[self.index[f"eyeLook{d}{side}"]] * TURN[d] for d in TURN}
            yaw = np.radians(sign * (look["Out"] - look["In"]))  # towards +X, the person's left
            pitch = np.radians(look["Up"] - look["Down"])
            out[ball] = (self.rest[ball] - c) @ _gaze(yaw, pitch).T + c - self.rest[ball]
            x = self.rest[lids] + out[lids] - c
            r = np.linalg.norm(x, axis=1)
            size, outer, above = self.above[k]
            if self.cornea:
                pupil = _gaze(yaw, pitch) @ np.array([0.0, -1.0, 0.0])
                away = np.arccos(np.clip(x @ pupil / np.maximum(r, 1e-9), -1.0, 1.0))
                least = np.where(outer, np.maximum(least, clear(size, away) + LID_GAP), least)  # (glowing eyes fit in the gap)
            else:  # a lid that comes down goes over the cornea, however close to the ball it rested
                least = np.maximum(least, above * np.minimum(np.linalg.norm(out[lids], axis=1) / max(0.25 * size, 1e-9), 1))
            out[lids] += x * (np.maximum(least / np.maximum(r, 1e-9), 1.0) - 1.0)[:, None]
        return out


def _gaze(yaw: float, pitch: float) -> np.ndarray:
    """Turn of an eye that looks along -Y: up by ``pitch``, then towards +X by ``yaw``."""
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    up = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    out = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return out @ up


def turned(face: Face, moves: np.ndarray, body, skeleton, world: np.ndarray) -> np.ndarray:
    """The rest-pose moves carried by the skinned skeleton at ``world`` (J, 4, 4)."""
    ji, jw = np.asarray(body.joint_indices)[face.ids], np.asarray(body.joint_weights)[face.ids]
    m = np.asarray(world)[:, :3, :3] @ np.linalg.inv(np.asarray(skeleton.bind))[:, :3, :3]
    r = np.einsum("nk,nkab->nab", jw, m[ji])
    return np.einsum("nab,nb->na", r, moves)


@lru_cache(maxsize=16)
def _open(path: str, _stamp: int) -> Face:
    return Face(Path(path))


def find(package: str | Path) -> Face | None:
    """The face of a character package, or None when it has none."""
    f = Path(package).parent / FILE
    try:
        return _open(str(f), f.stat().st_mtime_ns)
    except FileNotFoundError:
        return None


# -- what a character's face does ------------------------------------------------------------------------------------
CHANNEL = "face:"  # a character channel (or layer channel) named face:jawOpen moves that shape, 0 to 1


def plays(c) -> bool:
    """Whether anything in the character's animation moves its face."""
    from .drivers import moves

    return bool(moves(c, CHANNEL)) or any(p.startswith(CHANNEL) for p in c.channels) or any(
        p.startswith(CHANNEL) for ly in c.layers if not ly.get("mute") for p in ly["channels"])  # fmt: skip


def weights_at(c, face: Face, t: float) -> np.ndarray:
    """The 52 weights at ``t`` seconds: the character's own face channels, then its layers in order."""
    from ..anim import layers as AL
    from ..anim.curve import value_at
    from .drivers import moves, value

    f = float(t) * float(c.fps)
    names = {p for p in c.channels if p.startswith(CHANNEL)} | {p for p in AL.targets(c.layers) if p.startswith(CHANNEL)} | set(moves(c, CHANNEL))
    out = {}
    for p in names:
        if (v := value(c, p, f)) is None:
            v = float(value_at(c.channels[p], f)) if p in c.channels else 0.0
        a, b = AL.affine(c.layers, p, f)
        out[p[len(CHANNEL):]] = a * v + b
    return face.vector(out)


def shown_at(c, face: Face, ch, t: float) -> np.ndarray:
    """The weight of every shape at ``t`` seconds, with what breathing hard does to the face."""
    from . import breath

    w = weights_at(c, face, t)
    for n, v in breath.face_weights(c, ch, t).items():
        if n in face.index:
            w[face.index[n]] = max(w[face.index[n]], v) if n == "jawOpen" else min(1.0, w[face.index[n]] + v)
    return w


def moves_at(c, face: Face, ch, t: float) -> np.ndarray | None:
    """(len(ids), 3) moves at rest of the face at ``t`` seconds, with what breathing hard does to it; None when it is still."""
    from . import breath

    if not plays(c) and not breath.settings(c):
        return None
    w = shown_at(c, face, ch, t)
    nose = breath.nostrils(c, ch, face, t)
    if not w.any():
        return nose
    return face.moves(w) if nose is None else face.moves(w) + nose
