# SPDX-License-Identifier: GPL-3.0-or-later
"""A rigged file (FBX, glTF, USD) as a character that keeps the file's own bones, skin shares and motions (docs/POSING.md, "Files
that are rigged already").

Every joint turns three ways about its own bone (Bend, Sideways, Twist), so any turn the file holds comes back exactly. A body
here is moved by turning its joints and moving the whole: where a file also slides or stretches single bones, the whole body
takes the slide of its trunk and ``off_mm`` says how far any joint is then from the file's place.

``read_rig``   the file's figure: mesh, bones, shares, clips
``character``  the Character
``motion``     one clip as joint turns and places of the whole body
``CLIPS``      the file beside a package that keeps its clips, so that they can be played when the file is gone"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

CLIPS = "clips.npz"
TURNS = ("bend", "side", "twist")
MOST_JOINTS = 512


@dataclass
class Rig:
    points: np.ndarray  # metres, Z up
    tris: np.ndarray
    names: list[str]
    parents: list[int]
    bind: np.ndarray  # (J, 4, 4)
    joints: np.ndarray  # (N, K)
    weights: np.ndarray
    clips: dict[str, np.ndarray]  # (F, J, 4, 4) in the scene
    fps: float
    notes: list[str]


SIDE = re.compile(r"(?:^|(?<=[_.]))(?P<one>[LR]|left|right|LEFT|RIGHT)(?=[_.]|$)|(?P<word>Left|Right)(?=[A-Z0-9_.]|$)")


def clean(names) -> list[str]:
    """Joint names without a program's own prefix ("mixamorig:Hips"), only letters, digits, "_" and ".", each one once. The side, however
    the maker wrote it (LeftArm, rearLeg.L_04, L_hand), goes to the end as ".L" or ".R", where every control looks for it."""
    out: list[str] = []
    for n in names:
        s = re.sub(r"[^\w.]+", "_", str(n).rsplit("|", 1)[-1].rsplit(":", 1)[-1]).strip("_") or "bone"
        side, m = "", SIDE.search(s)
        rest = re.sub(r"[_.]{2,}", "_", s[: m.start()] + s[m.end() :]).strip("_.") if m else ""
        if m and rest:
            s, side = rest, "." + (m["one"] or m["word"])[0].upper()
        s = f"b{s}" if s[0].isdigit() else s
        k, base = 2, s
        while s + side in out:
            s, k = f"{base}_{k}", k + 1
        out.append(s + side)
    return out


def read_rig(path: str | Path, turn: int = 0, look: Path | None = None) -> tuple[Rig, object]:
    """(the figure with the most points in a file, how it looks). ``turn``: degrees about Z that make it face the front, 0, 90, 180 or
    270. ``look``: a folder to work in; None leaves the colours and textures out. A solid piece that hangs from a bone (an eye, a
    horn) goes along with that bone."""
    from ..interchange import read
    from ..interchange import usd_io
    from ..interchange.model import Doc, Mesh, Node, Skin, facing, moved, still, triangles
    from ..interchange.props import _at_rest, _figures, body_parts, through

    doc = read(path)
    first = doc.at(float(doc.frames[0]))
    figures = _figures(first)
    many: dict[int, int] = {}
    for n in first.nodes:
        if isinstance(n.data, Mesh) and n.data.skin is not None and n.data.skin.skeleton in figures:
            main = figures[n.data.skin.skeleton][0]
            many[main] = many.get(main, 0) + len(n.data.points)
    if not many:
        raise ValueError("no mesh in the file follows bones; set it up as a creature instead")
    main = max(many, key=lambda k: many[k])
    sized = figures[main][1]
    sk = first.nodes[main].skeleton()
    if len(sk.names) > MOST_JOINTS:
        raise ValueError(f"its skeleton has {len(sk.names)} bones; at most {MOST_JOINTS} can be posed here")
    G = np.eye(4)
    a = np.radians(turn)
    G[:2, :2] = np.round([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    held = {n: k for k, n in enumerate(sk.names)}
    shown = Doc(materials=first.materials)
    P, F, W, at = [], [], [], 0
    for n, x, m in body_parts(first):
        k = x.skin
        if k is None:
            up = n.parent
            while up >= 0 and first.nodes[up].name not in held:
                up = first.nodes[up].parent
            if up < 0:
                continue
            k = Skin(main, np.full((len(x.points), 1), held[first.nodes[up].name]), np.ones((len(x.points), 1)))
        elif figures.get(k.skeleton, (None,))[0] != main:
            continue
        one = facing(x, m if m.ndim == 2 else m[0])
        p = through(m, np.asarray(x.points, float))
        shown.add(Node(n.name, -1, np.eye(4), replace(one, points=p, skin=None, normals=None, shapes={})))
        x = one
        corner, _ = triangles(x.counts, x.indices)
        P.append(moved(G, p))
        F.append(np.asarray(x.indices)[corner] + at)
        w = np.zeros((len(x.points), 4))
        order = np.argsort(-k.weights, axis=1, kind="stable")[:, :4]
        got = np.take_along_axis(k.weights, order, 1)
        w[:, : got.shape[1]] = got
        j = np.zeros((len(x.points), 4), np.int64)
        j[:, : got.shape[1]] = np.take_along_axis(np.asarray(k.joints, np.int64), order, 1)
        W.append((j, w / np.maximum(w.sum(1, keepdims=True), 1e-12)))
        at += len(x.points)
    rest = G @ _at_rest(first, main, sized)
    clips = {}
    for name in doc.clips or [""]:
        d = doc if len(doc.clips) < 2 else read(path, None, name)
        s: Any = d.nodes[main].data
        if s.local.ndim == 3 or still(s.local):
            continue
        clips[name or "motion"] = G @ d.world(main) @ s.posed()
    notes = [n for n in doc.notes if "clip" not in n]
    P, F = np.concatenate(P), np.concatenate(F)
    got: object = None
    if look is not None:
        from .import_body import read_body
        from .look_read import read_look

        try:
            to = look / "look.usdc"
            usd_io.write(shown, to)
            v, f = read_body(to)
            if f.shape != F.shape or not np.allclose(moved(G, v)[f], P[F], atol=1e-4 * float(np.ptp(P))):
                raise ValueError("its parts are in another order")
            got = read_look(to)
        except Exception as e:  # noqa: BLE001 - an odd texture must not lose the figure
            got = f"its textures were not brought in: {e or type(e).__name__}"
    return Rig(P, F, clean(sk.names), [int(p) for p in sk.parents], rest,
               np.concatenate([j for j, _ in W]), np.concatenate([w for _, w in W]), clips, float(doc.fps), notes), got  # fmt: skip


def placed(rig: Rig, scale: float) -> Rig:
    """The same at another size, its feet on the ground and its middle over the origin."""
    used = rig.points[np.unique(rig.tris)]
    lo, hi = used.min(0), used.max(0)
    G = np.diag([scale, scale, scale, 1.0])
    G[:3, 3] = -scale * np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
    bind = G @ rig.bind
    return replace(rig, points=rig.points * scale + G[:3, 3], bind=bind, clips={k: G @ M for k, M in rig.clips.items()})


def _unit(v) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, 1.0)


def _turned(M: np.ndarray) -> np.ndarray:
    """The turn in each matrix, without sizes."""
    u, _, vt = np.linalg.svd(M[..., :3, :3])
    flip = np.sign(np.linalg.det(u @ vt))
    u = u.copy()
    u[..., :, 2] *= flip[..., None]
    return u @ vt


def whole(rig: Rig) -> Rig:
    """The same with one joint, "root" where one had to be made, that every other hangs from."""
    tops = [j for j, p in enumerate(rig.parents) if p < 0]
    if len(tops) == 1 and tops[0] == 0:
        return rig
    top = np.eye(4)
    top[:3, 3] = rig.bind[tops, :3, 3].mean(0)
    name = "root" if "root" not in rig.names else "all"
    clips = {}
    for k, M in rig.clips.items():
        still_ = np.broadcast_to(top, (len(M), 1, 4, 4)).copy()
        clips[k] = np.concatenate([still_, M], 1)
    return Rig(rig.points, rig.tris, [name, *rig.names], [-1, *[p + 1 if p >= 0 else 0 for p in rig.parents]],
               np.concatenate([top[None], rig.bind]), rig.joints + 1, rig.weights, clips, rig.fps, rig.notes)  # fmt: skip


def _role(joint: str) -> str:
    from .controls import group

    g = group(joint)
    return {"Body": "spine", "Head": "neck", "Tail": "tail", "Wings": "wing"}.get(g, "other")


def character(name: str, rig: Rig):
    """The Character of a rigged figure."""
    from .core.anatomy import Dof, JointSpec
    from .core.package import Body, Character
    from .core.rig.plans import joint_frame
    from .core.skeleton import Skeleton
    from .creature import ROOT, inside

    t = rig.bind[:, :3, 3]
    kids: dict[int, list[int]] = {}
    for c, p in enumerate(rig.parents):
        if p >= 0:
            kids.setdefault(p, []).append(c)
    size = np.ones(len(t))
    for j in range(len(t) - 1, -1, -1):
        size[j] += sum(size[c] for c in kids.get(j, ()))
    plan = [{"name": n, "parent": rig.names[p] if p >= 0 else None, "pos": t[j].tolist()} for j, (n, p) in enumerate(zip(rig.names, rig.parents, strict=True))]
    main = {rig.names[j]: rig.names[max(cs, key=lambda c: (np.linalg.norm(t[c] - t[j]) > 1e-5, size[c]))] for j, cs in kids.items()}
    room = inside(rig.points, rig.tris)
    specs = []
    for j, n in enumerate(rig.names):
        if rig.parents[j] < 0:
            specs.append(JointSpec(n, "other", [Dof(d, a, -180.0, 180.0) for d, a in ROOT]))
            continue
        d, h = joint_frame(plan, j, main)
        d = d if np.linalg.norm(d) > 0.5 else np.array([0.0, 0.0, 1.0])
        h = h - (h @ d) * d
        h = _unit(h) if np.linalg.norm(h) > 1e-3 else _unit(np.cross(d, [0.31, 0.72, 0.62]))
        axes = (h, np.cross(d, h), d)
        far = max((float(np.linalg.norm(t[c] - t[j])) for c in kids.get(j, ())), default=0.0)
        r = float(np.clip(min(0.3 * room.depth(t[j])[0], 0.09 * far + 0.004), 0.001, 0.05)) if far > 0 else None
        specs.append(JointSpec(n, _role(n), [Dof(k, tuple(a.tolist()), -180.0, 180.0) for k, a in zip(TURNS, axes, strict=True)], bone_radius=r))
    bind = np.stack([np.eye(4)] * len(t))
    bind[:, :3, 3] = t
    ch = Character(name, Body(rig.points, np.full(len(rig.tris), 3, np.int64), rig.tris.ravel().astype(np.int64), rig.joints, rig.weights),
                   Skeleton(list(rig.names), list(rig.parents), bind), [], body_model="custom",
                   source="A rigged file with its own bones (its own licence applies)", joint_specs=specs, body_plan="creature")  # fmt: skip
    ch.measurements = {"height_cm": 100.0 * float(np.ptp(rig.points[np.unique(rig.tris), 2]))}
    return ch


def motion(rig: Rig, ch, M: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """((F, D) turns in degrees, (F, 4) root [x, y, z, 0], the farthest any joint then is from the file's place, metres)."""
    from scipy.spatial.transform import Rotation

    R = _turned(M) @ np.swapaxes(_turned(rig.bind), -1, -2)  # each joint's turn from rest, in the scene
    F, J = R.shape[:2]
    out, local = [], np.empty_like(R)
    for j, s in enumerate(ch.joint_specs):
        p = rig.parents[j]
        local[:, j] = R[:, j] if p < 0 else np.swapaxes(R[:, p], -1, -2) @ R[:, j]
        B = np.array([d.axis for d in s.dofs]).T
        e = Rotation.from_matrix(B.T @ local[:, j] @ B).as_euler("XYZ")
        out.append(_smoothest(e))
    q = np.degrees(np.concatenate(out, 1))
    t = np.zeros((F, J, 3))
    rest = rig.bind[:, :3, 3]
    for j in range(J):
        p = rig.parents[j]
        t[:, j] = rest[j] if p < 0 else t[:, p] + np.einsum("fab,b->fa", R[:, p], rest[j] - rest[p])
    kids = np.bincount([p for p in rig.parents if p >= 0], minlength=J)
    hub = int(np.argmax(kids >= 2)) if (kids >= 2).any() else 0  # the trunk: the first joint limbs part from
    move = M[:, hub, :3, 3] - t[:, hub]
    off = np.linalg.norm(t + move[:, None] - M[:, :, :3, 3], axis=2)
    return q, np.c_[move, np.zeros(F)], float(off.max())


def _smoothest(e: np.ndarray) -> np.ndarray:
    """XYZ angles (radians) of a track without jumps: of the two ways to say each turn, the one nearest the frame before."""
    out = e.copy()
    for f in range(len(e)):
        a = e[f]
        b = np.array([a[0] + np.pi, np.pi - a[1], a[2] + np.pi])
        last = out[f - 1] if f else np.zeros(3)
        near = [c - 2 * np.pi * np.round((c - last) / (2 * np.pi)) for c in (a, b)]
        out[f] = min(near, key=lambda c: float(np.abs(c - last).sum()))
    return out


def save_clips(package: str | Path, fps: float, clips: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    names = list(clips)
    np.savez_compressed(Path(package).with_name(CLIPS), names=np.array(names), fps=float(fps),
                        **{f"q{k}": clips[n][0].astype(np.float32) for k, n in enumerate(names)},  # ty: ignore[invalid-argument-type]
                        **{f"root{k}": clips[n][1].astype(np.float32) for k, n in enumerate(names)})  # fmt: skip


def load_clips(package: str | Path) -> tuple[float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """(frames a second, {clip: (turns, roots)}) of a package; no clips where it has none."""
    p = Path(package).with_name(CLIPS)
    if not p.is_file():
        return 24.0, {}
    with np.load(p, allow_pickle=False) as z:
        return float(z["fps"]), {str(n): (z[f"q{k}"].astype(float), z[f"root{k}"].astype(float)) for k, n in enumerate(z["names"])}
