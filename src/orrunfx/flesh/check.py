# SPDX-License-Identifier: GPL-3.0-or-later
"""Test poses and the numbers a flesh setup is judged by (docs/plans/flesh-sim.md).

    python -m orrunfx.flesh.check body.npz points_key faces_key [--cell 8] [--moves side,front,...] [--out run.npz]

The FLESH screen's test poses are these moves; ``judge`` is what it shows for each."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from .elbow import sits
from .pose import rot
from .tissue import EDGE

# joint, axis (world, at rest; "hinge" = the elbow's own), degrees or what decides them (``_degrees``)
MOVES = {
    "side": ("Arms raised to the side", (("l_uparm", (0, -1, 0), 106), ("r_uparm", (0, 1, 0), 106))),
    "front": ("Arms forward", (("l_uparm", (1, 0, 0), -90), ("r_uparm", (1, 0, 0), -90))),
    "down": ("Arms hanging down", (("l_uparm", (0, 1, 0), 34), ("r_uparm", (0, -1, 0), 34))),
    "elbow": ("Elbows bent", (("l_lowarm", "hinge", 110), ("r_lowarm", "hinge", 110))),
    "squat": ("Squat", (("l_upleg", (1, 0, 0), -95), ("r_upleg", (1, 0, 0), -95), ("l_lowleg", (1, 0, 0), 110), ("r_lowleg", (1, 0, 0), 110))),
    "back": ("Lying on the back", (("root", (1, 0, 0), -90),)),
    "lying": ("Lying on one side", (("l_uparm", (0, 1, 0), "in"), ("l_uparm", (1, 0, 0), -90), ("l_upleg", (0, 1, 0), "beside"), ("root", (0, 1, 0), 90))),
}
FLEX = {"side": ("acromial_part_of_deltoid", "supraspinatus"),
        "front": ("clavicular_part_of_deltoid", "coracobrachialis"),
        "elbow": ("long_head_of_biceps_brachii", "short_head_of_biceps_brachii", "brachialis__s1", "brachialis__s2", "brachioradialis"),
        "squat": ("rectus_femoris", "vastus_lateralis", "vastus_medialis", "vastus_intermedius")}  # fmt: skip
THIN = 0.005  # [m] the least flesh left between a bone and the floor
LIES = {"back": 0.02, "lying": 0.02}  # [m] how deep these lie in the floor: what the flesh has to give
SHOWS = 5.0e-5  # [m^3] a smaller muscle is a piece or two thick: its volume is told but not judged, as it does not show in the skin
MARKS = {"inside_out_pct": 0.5, "crossed_pct": 0.5, "stretch_p99": 2.0, "longest": 20.0, "volume_pct": 2.0, "muscle_pct": 5.0, "arm_bend_deg": 5.0,
         "forearm_out_mm": 5.0, "elbow_out_mm": 3.0, "elbow_rest_mm": 5.0, "forearm_turn_deg": 30.0,
         "bone_out_mm": 10.0, "bone_in_mm": 8.0}
# [mm] new sharp folds a move may show. Real ones: behind the knees in a squat, in the crook of an elbow, and in an armpit that is shut, one
# line of up to 170 mm on a big body. Arms to the side should make next to none
FOLDS = {"side": 120, "front": 50, "down": 250, "elbow": 250, "squat": 450, "back": 50, "lying": 250}


def turned(world, parents, joint: int, axis, angle: float) -> np.ndarray:
    """The rig with one joint, and everything below it, turned about a world axis."""
    c = world[joint, :3, 3]
    T = np.eye(4)
    T[:3, :3] = rot(np.asarray(axis, float) / np.linalg.norm(axis), angle)
    T[:3, 3] = c - T[:3, :3] @ c
    out = world.copy()
    for k in range(len(parents)):
        q = k
        while q >= 0 and q != joint:
            q = parents[q]
        if q == joint:
            out[k] = T @ world[k]
    return out


def _degrees(skeleton, joint: str, how) -> float:
    """How far a joint turns when the move goes by the body: bodies are made with their arms and legs at different angles, and
    one fixed turn can put a forearm's bone through the floor and the shins into each other, which no flesh can do.
    "in": the arm from where it was made to 8 degrees past hanging straight down. "beside": the thigh toward the other leg, by at
    most 10 degrees and only until the ankles are 21 cm apart."""
    if not isinstance(how, str):
        return how
    at = lambda j: np.asarray(skeleton.bind, float)[list(skeleton.joints).index(j), :3, 3]  # noqa: E731
    if how == "in":
        d = at(joint.replace("uparm", "wrist")) - at(joint)
        return float(np.degrees(np.arctan2(abs(d[0]), -d[2]))) + 8.0
    side, other = joint[:2], {"l_": "r_", "r_": "l_"}[joint[:2]]
    foot, hip = at(side + "foot"), at(joint)
    sign = np.sign(foot[0] - at(other + "foot")[0])
    out, down = (foot[0] - hip[0]) * sign, hip[2] - foot[2]
    leg, room = np.hypot(out, down), abs(foot[0] - at(other + "foot")[0]) - 0.21
    return float(np.clip(np.degrees(np.arctan2(out, down) - np.arcsin(np.clip((out - room) / leg, -1, 1))), 0.0, 10.0))


def pose(skeleton, move: str, amount: float) -> np.ndarray:
    """Joint matrices of a test move, ``amount`` 0..1 of the way."""
    names, W = list(skeleton.joints), np.asarray(skeleton.bind, float).copy()
    for joint, axis, degrees in MOVES[move][1]:
        j, degrees = names.index(joint), _degrees(skeleton, joint, degrees)
        if axis == "hinge":
            axis = np.cross(W[j, :3, 3] - W[names.index(joint.replace("lowarm", "uparm")), :3, 3], (0, -1, 0))
        W = turned(W, skeleton.parents, j, axis, np.radians(degrees) * amount)
    from ..character.core.skinning import world_transforms

    # as the app poses it: a collarbone that rises with its arm does so here too
    return world_transforms(skeleton, np.stack([W[k] if q < 0 else np.linalg.inv(W[q]) @ W[k] for k, q in enumerate(skeleton.parents)]))


def judge(model, x) -> dict:
    """The numbers of one state of the tissue: ``x`` its nodes."""
    from ..solid.checks import crossings

    J, vol = model.J(x) / model.wanted, model.m.tet_p[:, 9].astype(float)  # against the volume each piece should have
    crossed = crossings(x, model.tri, which=True)
    e = np.unique(np.sort(np.concatenate([model.tet[:, [a, b]] for a in range(4) for b in range(a)]), 1), axis=0)
    long, was = (np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) for p in (x, model.x))
    size, now = (np.bincount(model.muscle + 1, v, len(model.names) + 1)[1:] for v in (vol, vol * J))
    change = {n: round(100 * (now[i] / size[i] - 1), 1) for i, n in enumerate(model.names) if size[i] > 0}
    big, small = ([n for i, n in enumerate(model.names) if size[i] > 0 and (size[i] >= SHOWS) == w] for w in (True, False))
    worst, thin = (max(k, key=lambda n: abs(change[n]), default="") for k in (big, small))
    out: dict[str, Any] = {"inside_out_pct": round(100 * float((J <= 0).mean()), 3), "crossed_pct": round(100 * len(crossed) / len(model.tri), 2),
           "stretch_p99": round(float(np.quantile(model.skin_stretch(x), 0.99)), 2), "longest": round(float((long / np.maximum(was, 1e-6)).max()), 1), "volume_pct": round(100 * (float(np.average(J, weights=vol)) - 1), 2),
           "muscle_pct": change.get(worst, 0.0), "muscle": worst,
           "small_muscle_pct": change.get(thin, 0.0), "small_muscle": thin}
    out["misses"] = [k for k, m in MARKS.items() if k in out and abs(out[k]) > m]
    return out


def folds(rest, faces, x, joints=None):
    """How long the new folds of the skin as it is seen (``x``) are, all together: edges bent more than 90 degrees sharper than
    at ``rest`` [mm]. A length, so that a finer skin doesn't count one fold many times. Only the largest piece counts, the body:
    clothes imported with it fold as they like. With ``joints`` (name -> place at rest): the three joints with the most of it near them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rest, x = np.asarray(rest, float), np.asarray(x, float)
    _, first, one = np.unique(np.round(rest, 6), axis=0, return_index=True, return_inverse=True)  # a seam does not part the skin
    rest, x, faces = rest[first], x[first], one.ravel()[np.asarray(faces)]
    links = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    piece = connected_components(coo_matrix((np.ones(len(links)), links.T), shape=(len(rest),) * 2), directed=False)[1][faces[:, 0]]
    area = np.linalg.norm(np.cross(rest[faces[:, 1]] - rest[faces[:, 0]], rest[faces[:, 2]] - rest[faces[:, 0]]), axis=1)
    faces = faces[piece == np.argmax(np.bincount(piece, area))]
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, t = e[o], np.tile(np.arange(len(faces)), 3)[o]
    k = np.flatnonzero((e[1:] == e[:-1]).all(1))  # the edges two triangles share

    def bend(p):
        n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        return np.degrees(np.arccos(np.clip((n[t[k]] * n[t[k + 1]]).sum(1), -1, 1)))

    new = bend(x) - bend(rest) > 90
    long = 1e3 * np.linalg.norm(rest[e[k, 0]] - rest[e[k, 1]], axis=1)[new]
    if joints is None:
        return round(float(long.sum()))
    at = (rest[e[k, 0]] + rest[e[k, 1]])[new] / 2
    near = np.linalg.norm(at[:, None] - np.array(list(joints.values()))[None], axis=2).argmin(1)
    each = {n: round(float(long[near == i].sum())) for i, n in enumerate(joints)}
    return dict(sorted(((n, v) for n, v in each.items() if v), key=lambda q: -q[1])[:3])


def faults(rest, faces, x) -> np.ndarray:
    """(T,) which triangles of the skin as it is seen are wrong: folded sharply where they were flat, pulled to more than
    three times their length, or passing through others."""
    from ..solid.checks import crossings

    rest, x, faces = np.asarray(rest, float), np.asarray(x, float), np.asarray(faces)
    side = lambda p: np.linalg.norm(p[faces] - p[np.roll(faces, 1, 1)], axis=2)  # noqa: E731
    bad = (side(x) > 3 * np.maximum(side(rest), 1e-6)).any(1)
    was = crossings(rest, faces, which=True)
    now = crossings(x, faces, which=True)
    bad[np.setdiff1d(now, was)] = True

    def normals(p):
        n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]

    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    o = np.lexsort((e[:, 1], e[:, 0]))
    t, k = np.tile(np.arange(len(faces)), 3)[o], np.flatnonzero((e[o][1:] == e[o][:-1]).all(1))
    a, b = t[k], t[k + 1]
    n0, n1 = normals(rest), normals(x)
    fold = ((n1[a] * n1[b]).sum(1) < 0) & ((n0[a] * n0[b]).sum(1) > 0.5)
    bad[a[fold]] = bad[b[fold]] = True
    return bad


def shown(rest, faces, x) -> dict:
    """The skin as it is seen (``x``), against ``rest``: how many edges are pulled past three times their length, and how far
    the worst of them grew."""
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    was, now = (np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) for p in (np.asarray(rest, float), np.asarray(x, float)))
    torn = (now > 3 * was) & (was > 1e-6)
    return {"shown_torn": int(torn.sum()), "shown_torn_mm": round(1e3 * float((now - was)[torn].max(initial=0.0)), 1)}


UPPER, FORE = ((0.6, 0.75), (0.75, 0.9)), ((0.5, 0.7), (0.7, 0.9))  # where the skin follows one bone, clear of armpit and elbow


def arm_bend(skeleton, W, rest, seen, world) -> tuple[float, float]:
    """How much more the arm as it is ``seen`` bends at the elbow than the rig's bones do in the pose ``world`` [degrees], and how
    far the middle of the upper arm then lies beside its bone [mm]; the worse side of each. The arm is cut across and each cut's
    skin (``W`` its weights) carries the bone's line with it. The upper arm runs from the shoulder's joint to the lowest cut: above,
    the skin hangs on the trunk too and says little about the arm. The forearm runs through its cuts."""
    names, bind, world, worst, beside = list(skeleton.joints), np.asarray(skeleton.bind, float), np.asarray(world, float), 0.0, 0.0
    for s in ("l_", "r_"):
        rig, got = [], []
        for keys, a, b, cuts in ((("uparm", "lowarm"), "uparm", "lowarm", UPPER), (("lowarm", "wrist_twist"), "lowarm", "wrist", FORE)):
            own = W[:, [n.startswith(tuple(s + k for k in keys)) for n in names]].sum(1) > 0.5
            j = names.index(s + a)
            at, d = bind[j, :3, 3], bind[names.index(s + b), :3, 3] - bind[j, :3, 3]
            M = world[j] @ np.linalg.inv(bind[j])
            t, way, line = (rest - at) @ d / (d @ d), M[:3, :3] @ d, []
            for lo, hi in cuts:
                m = own & (t > lo) & (t < hi)
                line.append(_turn(rest[m], seen[m]) @ (at + (lo + hi) / 2 * d - rest[m].mean(0)) + seen[m].mean(0))
            if a == "uparm":
                off = line[0] - world[j][:3, 3]
                beside = max(beside, 1e3 * float(np.linalg.norm(off - off @ way * way / (way @ way))))
                line[0] = world[j][:3, 3]
            rig.append(way / np.linalg.norm(way))
            got.append((line[1] - line[0]) / np.linalg.norm(line[1] - line[0]))
        told, is_ = (np.degrees(np.arccos(np.clip(k[0] @ k[1], -1, 1))) for k in (rig, got))
        worst = max(worst, float(is_ - told), key=abs)
    return round(worst, 1), round(beside, 1)


def elbow_out(solver) -> tuple[float, float]:
    """How much farther a bone's end at an elbow comes through the skin as it is seen in the solver's pose than at rest, and how
    far it is out at rest, which is up to how the bones were fitted [mm]."""
    from .geom import outsides

    B, R, ends = solver.model.bones(solver.world), solver._root, solver.model.elbows.values()
    x = np.concatenate([v @ B[part][0].T + B[part][1] for part, v in ends]) @ R[:3, :3].T + R[:3, 3]
    rest = outsides((solver.rest, solver.faces), np.concatenate([v for _part, v in ends]))
    return round(1e3 * float((outsides((solver.points(), solver.faces), x) - rest).max(initial=0.0)), 1), round(1e3 * float(rest.max(initial=0.0)), 1)


class BonesSeen:
    """Whether bones come out through the skin, or into each other, more than they do in the body at rest: how well they fit there was
    settled when they were fitted. ``package``: the character's, with its flesh fitted."""

    MANY = 600  # points looked at of each bone

    def __init__(self, ch, package: str):
        from .view import Anatomy

        a = self.anatomy = Anatomy(ch, package)
        self.names, of, tris = a.names["bones"], a.of["bones"], a.tris["bones"]
        self.meshes = []
        for i in range(len(self.names)):
            w = np.nonzero(of == i)[0]
            self.meshes.append((w, tris[of[tris[:, 0]] == i] - w[0], w[:: max(1, len(w) // self.MANY)]))
        self.faces = a.faces
        x = a.at(ch.skeleton.bind, want=("bones",))["bones"].astype(float)
        self.out0 = 0.0
        self.out0, self.in0 = self._out(x, a.skin), self._within(x)

    def _out(self, x, skin) -> np.ndarray:
        """How far each bone's points are outside the skin, bone by bone [m]."""
        from .geom import outsides

        pts = np.concatenate([x[p] for _w, _f, p in self.meshes])
        far = outsides((skin, self.faces), pts)
        size = [len(p) for _w, _f, p in self.meshes]
        self.at = pts[(far - np.repeat(np.broadcast_to(self.out0, len(size)), size)).argmax()]  # the point that came out farthest
        return np.array([k.max(initial=0.0) for k in np.split(far, np.cumsum(size)[:-1])])

    def _within(self, x) -> dict:
        """{(bone, the bone it is in): how deep [m]}."""
        from ..character.core.bodyrig.mesh import Surface
        from .geom import inside

        box = [(x[w].min(0), x[w].max(0)) for w, _f, _p in self.meshes]
        out = {}
        for i, (w, f, _p) in enumerate(self.meshes):
            for j, (_w, _f, p) in enumerate(self.meshes):
                if i == j or (box[i][0] > box[j][1]).any() or (box[j][0] > box[i][1]).any():
                    continue
                q = x[p]
                q = q[inside((x[w], f), q)]
                if len(q):
                    out[j, i] = float(Surface(x[w], f).closest(q, np.zeros_like(q))[2].max())
        return out

    def near(self, skin) -> np.ndarray:
        """(T,) the triangles of ``skin`` round the point that was farthest out of it in the last ``judge``."""
        return (np.linalg.norm(np.asarray(skin)[self.faces] - self.at, axis=2) < max(0.03, 1.2 * np.linalg.norm(skin - self.at, axis=1).min())).any(1)

    def judge(self, world, skin) -> dict:
        """For the joints at ``world`` and the skin as it is seen, both in the scene [mm]."""
        x = self.anatomy.at(world, want=("bones",))["bones"].astype(float)
        out, within = self._out(x, np.asarray(skin, float)) - self.out0, self._within(x)
        deeper = {k: v - self.in0.get(k, 0.0) for k, v in within.items()}
        i, pair = int(np.argmax(out)), max(deeper, key=lambda k: deeper[k], default=None)
        return {"bone_out_mm": round(1e3 * max(0.0, float(out[i])), 1), "bone_out": self.names[i] if out[i] > 0 else "",
                "bone_in_mm": round(1e3 * max(0.0, deeper[pair]), 1) if pair else 0.0,
                "bone_in": " in ".join(self.names[k] for k in pair) if pair and deeper[pair] > 0 else ""}  # fmt: skip


def _turn(p, q) -> np.ndarray:
    """The rotation that takes points p nearest to q."""
    U, _, Vt = np.linalg.svd((q - q.mean(0)).T @ (p - p.mean(0)))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def run(solver, move: str, frames: int = 24, progress=None) -> dict:
    """Play a test move (0.8 of the frames moving, the rest settling) and judge the end; ``worst_inside_out_pct`` is over all frames."""
    solver.reset()
    sk = solver.character.skeleton
    act = {f"{m}.{s}": 1.0 for m in FLEX.get(move, ()) for s in "LR"}
    solver.floor, first = None, sk.bind
    if move in LIES:  # the shot starts lying down: gravity and the floor do the rest
        first = pose(sk, move, 1.0)
        root = solver._follow(first)
        x = solver.model.pose(np.linalg.inv(root) @ first)[0] @ root[2, :3] + root[2, 3]
        bone = np.unique(solver.model.tet)
        bone = bone[(solver.model.hold[bone] > 0) & (solver.model.hold[bone] != EDGE)]
        solver.floor = float(min(x.min() + LIES[move], x[bone].min() - THIN))  # flesh thinner than that gives what it can
    solver.set_pose(first)
    solver.step_frame()
    worst, ms = 0.0, []
    for k in range(frames):
        t = time.perf_counter()
        w = min(1.0, (k + 1) / (0.8 * frames)) if move not in LIES else 1.0
        w = w * w * (3 - 2 * w)
        solver.set_pose(pose(sk, move, w), {m: a * w for m, a in act.items()})
        solver.step_frame()
        ms.append(1e3 * (time.perf_counter() - t))
        worst = max(worst, 100 * float((solver.model.J(solver.nodes) <= 0).mean()))
        if progress:
            progress(k + 1, frames)
    own = np.unique(solver.model.tet)
    moved = (solver.nodes - solver.placed[0])[own] @ solver._root[2, :3]  # up and down, against where the bones carry it
    bent, beside = arm_bend(sk, solver.W, solver.rest, solver.points(), pose(sk, move, 1.0))
    out = judge(solver.model, solver.nodes)
    lies = sits(solver.model.forearms, solver.rest, solver.faces, sk.joints, sk.bind).values()
    poke, was = elbow_out(solver)
    out |= {"arm_bend_deg": bent, "arm_beside_mm": beside, "elbow_out_mm": poke, "elbow_rest_mm": was, "folds_mm": folds(solver.rest, solver.faces, solver.points()), "folds_at": folds(solver.rest, solver.faces, solver.points(), dict(zip(sk.joints, np.asarray(sk.bind)[:, :3, 3], strict=True))), "forearm_out_mm": max(k[0] for k in lies), "forearm_turn_deg": max(k[1] for k in lies)}
    out["misses"] += [k for k in ("arm_bend_deg", "elbow_out_mm", "elbow_rest_mm", "forearm_out_mm", "forearm_turn_deg") if abs(out[k]) > MARKS[k]] + ["folds_mm"] * (out["folds_mm"] > FOLDS[move])
    return {"move": move, "sinks_mm": round(-1e3 * float(np.quantile(moved, 0.02)), 1), "gives_mm": round(1e3 * float(moved.max()), 1), "ms_frame": round(float(np.median(ms))), "worst_inside_out_pct": round(worst, 3), **out, **shown(solver.rest, solver.faces, solver.points())}


def main(argv=None) -> None:
    import argparse
    import tempfile
    from pathlib import Path

    a = argparse.ArgumentParser()
    a.add_argument("body")
    a.add_argument("points")
    a.add_argument("faces")
    a.add_argument("--cell", type=float, default=8.0)
    a.add_argument("--region", default="body")
    a.add_argument("--moves", default=",".join(MOVES))
    a.add_argument("--frames", type=int, default=24)
    a.add_argument("--set", nargs="*", default=[], help="settings, as volume=4e6")
    a.add_argument("--keep", default="")
    a.add_argument("--out", default="")
    a = a.parse_args(argv)
    from ..character.import_body import build_character
    from .model import TissueSettings
    from .setup import prepare
    from .solver import TissueSolver

    d = np.load(a.body)
    t0 = time.perf_counter()
    say = lambda s: print(f"FLESH {time.perf_counter() - t0:.0f} s: {s}", flush=True)  # noqa: E731
    ch, _ = build_character("body", d[a.points].astype(float), d[a.faces])
    keep = Path(a.keep or tempfile.mkdtemp()) / "body.usda"
    whole = {"substeps", "newton", "cg"}
    sets: dict[str, Any] = {k: int(v) if k in whole else float(v) for k, v in (s.split("=") for s in a.set)}
    model = prepare(ch, str(keep), TissueSettings(cell=a.cell * 1e-3, region=a.region, **sets), say)
    s = TissueSolver(model, ch)
    say(f"{len(model.tet):,} pieces, {len(model.tri):,} skin triangles, ready")
    out = {}
    for m in a.moves.split(","):
        r = run(s, m, a.frames)
        print("FLESH " + json.dumps(r), flush=True)
        out[m], out[m + "_nodes"], out[m + "_world"] = s.points(), s.nodes, s.goal
        if a.out:
            np.savez_compressed(a.out, **out)
    s.close()


if __name__ == "__main__":
    main()
