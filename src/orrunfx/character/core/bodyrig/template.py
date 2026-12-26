# SPDX-License-Identifier: GPL-3.0-or-later
"""The measuring body: MHR's LOD 1 skin with its shape directions, artist skin weights and joints.

It is only fitted and wrapped onto an imported body to read off joints and weights; it never replaces a point of the
import. Units metres, Z up, facing -Y, left on +X."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from importlib import resources

import numpy as np

DATA = "data/mhr_lod1.npz"
FINGER = ("index", "middle", "ring", "pinky")


@dataclass
class Turn:
    """One fitted hinge: joint index, world axis at rest, spread of the prior in radians."""

    joint: int
    axis: np.ndarray
    sigma: float


@dataclass
class Template:
    points: np.ndarray  # (V, 3)
    faces: np.ndarray
    shapes: np.ndarray  # (45, V, 3)
    ji: np.ndarray  # (V, 8)
    jw: np.ndarray
    names: list[str]
    parents: np.ndarray
    bind: np.ndarray  # (J, 4, 4)
    turns: list[Turn] = field(default_factory=list)
    stretch: list[tuple[int, float]] = field(default_factory=list)  # (joint, prior spread of log size)
    joint_shapes: np.ndarray | None = None  # (45, J, 3) joint moves with the shape directions
    below: np.ndarray | None = None  # (J, J) bool: [j, k] j is k or hangs under it
    tips: dict[str, int] = field(default_factory=dict)  # l_thumb.. r_pinky, head, l_toe, r_toe -> point

    def index(self, name: str) -> int:
        return self.names.index(name)

    def dense_weights(self) -> np.ndarray:
        W = np.zeros((len(self.points), len(self.names)))
        np.add.at(W, (np.arange(len(W))[:, None], self.ji), self.jw)
        return W


def _unit(a):
    return a / np.linalg.norm(a)


def _turns(names, pos) -> tuple[list[Turn], list[tuple[int, float]]]:
    """The hinges and sizes the fit may use. Three-way joints turn about world x, y, z; fingers about their own."""
    rad = np.radians
    ix = names.index
    turns, size = [], []
    for j, s in (("c_spine0", 8), ("c_spine1", 8), ("c_spine2", 8), ("c_spine3", 8), ("c_neck", 12), ("c_head", 12)):
        turns += [Turn(ix(j), a, rad(s)) for a in np.eye(3)]
    size += [(ix("c_spine1"), 0.08), (ix("c_neck"), 0.1), (ix("c_head"), 0.08)]
    for sd in "lr":
        p = {n[2:]: pos[i] for i, n in enumerate(names) if n.startswith(sd + "_")}
        arm, fore = _unit(p["lowarm"] - p["uparm"]), _unit(p["wrist"] - p["lowarm"])
        hand, across = _unit(p["middle1"] - p["wrist"]), _unit(p["index1"] - p["pinky1"])
        palm = _unit(np.cross(hand, across)) * (1 if sd == "l" else -1)
        J = lambda n, sd=sd: ix(f"{sd}_{n}")  # noqa: E731
        turns += [Turn(J("clavicle"), a, rad(10)) for a in np.eye(3)]
        side = _unit(np.cross(arm, [0, 1, 0]))
        turns += [Turn(J("uparm"), a, rad(s)) for a, s in ((arm, 12), (side, 60), (np.cross(side, arm), 60))]
        bend = _unit(np.cross(arm, fore))
        turns += [Turn(J("lowarm"), a, rad(s)) for a, s in ((bend, 40), (np.cross(bend, fore), 4), (fore, 40))]
        turns += [Turn(J("wrist"), a, rad(s)) for a, s in ((across, 30), (palm, 20), (hand, 8))]
        for f in FINGER:
            nxt = {"1": "2", "2": "3", "3": "_null"}
            for k, s in (("1", 30), ("2", 25), ("3", 15)):
                seg = _unit(p[f + nxt[k]] - p[f + k])
                flex = _unit(np.cross(seg, palm))
                turns.append(Turn(J(f + k), flex, rad(s)))
                if k == "1":
                    turns += [Turn(J(f + k), palm, rad(12)), Turn(J(f + k), seg, rad(6))]
            size += [(J(f + "1"), 0.08), (J(f + "2"), 0.05), (J(f + "3"), 0.05)]
        turns += [Turn(J("thumb0"), a, rad(12)) for a in np.eye(3)]
        for k, n, s in (("1", "2", 20), ("2", "3", 20), ("3", "_null", 20)):
            seg = _unit(p["thumb" + n] - p["thumb" + k])
            flex = _unit(np.cross(seg, across))
            turns.append(Turn(J("thumb" + k), flex, rad(s)))
            if k == "1":
                turns += [Turn(J("thumb1"), _unit(np.cross(flex, seg)), rad(12))]
        size += [(J("thumb1"), 0.08), (J("thumb2"), 0.05), (J("thumb3"), 0.05)]
        turns += [Turn(J("upleg"), a, rad(20)) for a in np.eye(3)]
        shin = _unit(p["talocrural"] - p["lowleg"])
        turns += [Turn(J("lowleg"), _unit(np.cross(shin, [0, 1, 0])), rad(12)), Turn(J("lowleg"), shin, rad(6))]
        turns += [Turn(J("talocrural"), a, rad(12)) for a in np.eye(3)]
        turns.append(Turn(J("ball"), np.array([1.0, 0, 0]), rad(12)))
        size += [(J(n), s) for n, s in (("clavicle", 0.08), ("uparm", 0.1), ("lowarm", 0.08), ("wrist", 0.1),
                                        ("upleg", 0.1), ("lowleg", 0.08), ("talocrural", 0.08))]  # fmt: skip
    return turns, size


@cache
def template() -> Template:
    """The template, ready to fit (loaded once)."""
    with resources.files("orrunfx.character.core").joinpath(DATA).open("rb") as fh:
        z = np.load(fh)
        d = {k: z[k] for k in z.files}
    v = d["points"].astype(np.float64)
    names = [str(n) for n in d["joints"]]
    par = d["parents"].astype(np.int64)
    bind = np.tile(np.eye(4), (len(names), 1, 1))
    bind[:, :3, :] = d["bind"]
    jw = d["joint_weights"].astype(np.float64)
    jw /= jw.sum(1, keepdims=True)
    below = np.eye(len(names), dtype=bool)
    for j in range(len(names)):
        k = par[j]
        while k >= 0:
            below[j, k] = True
            k = par[k]
    pos = bind[:, :3, 3]
    turns, size = _turns(names, pos)
    t = Template(v, d["faces"].astype(np.int64), d["shapes"].astype(np.float64),
                 d["joint_indices"].astype(np.int64), jw, names, par, bind, turns, size, below=below)  # fmt: skip
    # a joint moves with the skin that blends across it
    W = t.dense_weights()
    R = ring_weights(W, below)
    t.joint_shapes = np.einsum("vj,bvd->bjd", R / np.maximum(R.sum(0), 1e-12), t.shapes)
    for j in range(len(names)):  # no ring: ride the parent
        if R[:, j].sum() < 1.0 and par[j] >= 0:
            t.joint_shapes[:, j] = t.joint_shapes[:, par[j]]
    dom = W.argmax(1)
    for sd in "lr":
        for f in ("thumb", *FINGER):
            m = np.flatnonzero(dom == t.index(f"{sd}_{f}_null"))
            ax = pos[t.index(f"{sd}_{f}_null")] - pos[t.index(f"{sd}_{f}3")]
            t.tips[f"{sd}_{f}"] = int(m[np.argmax(v[m] @ ax)])
        m = np.flatnonzero(dom == t.index(f"{sd}_ball"))
        t.tips[f"{sd}_toe"] = int(m[np.argmin(v[m, 1])])
    t.tips["head"] = int(np.argmax(v[:, 2]))
    return t


def ring_weights(W: np.ndarray, below: np.ndarray) -> np.ndarray:
    """(V, J): how much each skin point belongs to the ring around each joint: it follows both the part that hangs
    from the joint and the part above it."""
    D = np.clip(W @ below, 0.0, 1.0)
    return 4.0 * D * (1.0 - D)
