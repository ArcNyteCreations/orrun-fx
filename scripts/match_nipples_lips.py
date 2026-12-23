# SPDX-License-Identifier: GPL-3.0-or-later
"""Nipples, then lips, from one body onto another without a window, for bodies that must stay on their owner's PC.

    python scripts/match_nipples_lips.py <scene.orrun with a finished chest match> <folder> <name for the new files> [lips] [other.obj ...]

Reads the chest match in the scene, writes ``<name>-nipples.obj`` and, from that, ``<name>-nipples-lips.obj``. With the
word ``lips`` it leaves the nipples out and writes only ``<name>-lips.obj``. Other files of the same body named after
that get their lips judged by the same numbers. The 7 lip
points are found by the script (``find_points``), so nobody clicks them; it writes nothing when the proportions it
finds are not a face's. Prints numbers only, makes no pictures and never overwrites a file."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from orrunfx.character.match import mesh as MM  # noqa: E402
from orrunfx.character.match import surface as S  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

STEP = 0.0003  # m between the rays down the middle of the face
# where a point lies between two others, the middle over 40 free faces: the upper lip's edge from the line to the nose's
# foot, the lower lip's edge and the chin between the line and the jaw
UPPER, LOWER, CHIN = 0.65, 0.28, 0.38
PAST = {1: 0.00005, -1: 0.0010}  # m behind its foremost place the upper and the lower lip have reached their edge


def _front(q, x, y, z: float) -> np.ndarray:
    """How far forward the skin is at (x, y), seen from ``z`` in front; nan where there is none."""
    o, best = np.stack([x, y, np.full(len(x), z)], 1), np.full(len(x), np.nan)
    for side in (0.0, 7e-5, -7e-5):  # a ray right along the middle edge of a mesh can slip through it
        t, f, _ = q.ray(o + [side, 0.6 * side, 0.0], np.tile([0.0, 0.0, -1.0], (len(o), 1)), 0.4)
        best = np.fmax(best, np.where(f >= 0, z - t, np.nan))
    return best


def find_points(q, x0: float, low: float, high: float, z: float) -> dict[str, np.ndarray]:
    """The 7 points of a lips match, and ``_line`` and ``_jaw``, on an upright face: metres, y up, z to the front, ``x0``
    its middle, the nose's tip and the chin between ``low`` and ``high``. On 16 free faces the median error was
    0.4 to 2 mm for each point but the lower lip's edge (3.5 to 5 mm)."""
    y = np.arange(low, high, STEP)
    d = _front(q, np.full(len(y), x0), y, z)
    d = np.where(np.isnan(d), np.nanmin(d) - 0.05, d)
    nose = int(np.argmax(d))
    # the jaw: below it nothing within 4 mm up or down is less than 5 cm behind the nose
    a, b, w = max(nose - int(0.085 / STEP), 0), nose - int(0.012 / STEP), int(0.004 / STEP)
    near = np.array([d[max(k - w, 0):k + w + 1].max() for k in range(a, nose)])
    far = np.flatnonzero(near < d[nose] - 0.05)
    jaw = a + (int(far[-1]) + 1 if len(far) else 0)
    # the line between the lips: the deepest narrow groove, by the middle of seven columns, so no single one decides
    w, grooves = int(0.0035 / STEP), []
    for off in (-0.009, -0.006, -0.003, 0.0, 0.003, 0.006, 0.009):
        e = _front(q, np.full(len(y), x0 + off), y, z)
        e = np.where(np.isnan(e), -9.0, e)
        up = np.array([e[k:k + w].max() - e[k] for k in range(jaw, b)])
        down = np.array([e[max(k - w, 0):k + 1].max() - e[k] for k in range(jaw, b)])
        grooves.append(np.minimum(np.minimum(up, down), 0.004))
    k, chin = int(0.002 / STEP), int(0.02 / STEP)  # the line may arch by 2 mm; no mouth is 2 cm from the jaw
    near = np.array([[g[max(i - k, 0):i + k + 1].max() for i in range(len(g))] for g in grooves])
    line = jaw + chin + int(np.argmax((np.median(near, 0) + np.mean(grooves, 0))[chin:]))
    # under the nose: furthest behind the straight line from the upper lip's front to the nose's tip
    lip = line + int(np.argmax(d[line:line + int(0.010 / STEP)]))
    P = np.stack([y, d], 1)
    k = np.arange(lip + 1, nose)
    t, v = P[nose] - P[lip], P[k] - P[lip]
    under = int(k[np.argmax(np.abs(v[:, 0] * t[1] - v[:, 1] * t[0]))])
    def edge(way: int, reach: int, share: float) -> int:
        """Just past where the lip stands furthest out; by the face's proportions when it does not stand out."""
        e = d[line + way * np.arange(reach)]
        top = int(np.argmax(e))
        past = np.flatnonzero(e[top:] < e[top] - PAST[way])
        return line + way * (top + int(past[0]) if 2 < top < reach - 2 and len(past) else int(share * reach))

    rows = {"nose_tip": nose, "under_nose": under, "upper_lip": edge(1, under - line, UPPER),
            "lower_lip": edge(-1, int(0.42 * (line - jaw)), LOWER / 0.42), "chin": jaw + int(CHIN * (line - jaw)), "_line": line, "_jaw": jaw}
    out = {name: np.array([x0, y[i], d[i]]) for name, i in rows.items()}
    for name, side in (("left_corner", 1), ("right_corner", -1)):  # follow the groove outwards until it is gone
        at, trail = y[line], []
        for x in np.arange(0.0005, 0.042, 0.0005):
            h = np.arange(at - 0.009, at + 0.00901, 0.0002)
            e = _front(q, np.full(len(h), x0 + side * x), h, z)
            e = np.where(np.isnan(e), -1e3, e)
            deep = np.minimum(np.maximum.accumulate(e[::-1])[::-1], np.maximum.accumulate(e)) - e
            m = np.flatnonzero(np.abs(h - at) < 0.0014)
            i = int(m[np.argmax(np.minimum(deep[m], 0.004))])
            trail.append((x, h[i], e[i], deep[i]))
            if deep[i] > 0.0002:
                at = 0.6 * at + 0.4 * h[i]
        r = np.array(trail)
        gone = r[:, 3] < 0.00025
        j = next((i for i in range(20, len(r) - 4) if gone[i:i + 4].all()), len(r) - 1)
        out[name] = np.array([x0 + side * r[j, 0], r[j - 1, 1], r[j, 2]])
    return out


def proportions(p: dict[str, np.ndarray]) -> dict:
    """Sizes in mm of the face the points describe, and whether they can be a grown person's."""
    up = {k: 1e3 * v[1] for k, v in p.items()}
    mouth = 1e3 * float(np.linalg.norm(p["left_corner"] - p["right_corner"]))
    nose, jaw, under = up["nose_tip"] - up["_line"], up["_line"] - up["_jaw"], up["under_nose"] - up["_line"]
    uneven = 1e3 * abs(float((p["left_corner"] + p["right_corner"])[0] / 2 - p["nose_tip"][0]))
    ok = 35 < mouth < 70 and 18 < nose < 48 and 28 < jaw < 62 and 9 < under < 30 and uneven < 4
    return {"mouth": round(mouth, 1), "nose_to_line": round(nose, 1), "line_to_jaw": round(jaw, 1),
            "under_nose_to_line": round(under, 1), "uneven": round(uneven, 1), "ok": bool(ok)}


class Side:
    """One body of the chest match, turned so that y is up and z the front, in metres."""

    def __init__(self, m: dict, side: str):
        self.at = {k: np.array(p[side], float) for k, p in m["points"].items() if side in p}
        self.path, self.scale = m[side]["path"], m[side]["scale"]
        x, y = (self._axis(self.at[p] - self.at[q]) for p, q in (("left_nipple", "right_nipple"), ("neck_notch", "navel")))
        self.turn = np.stack([x, y, np.cross(x, y)])

    @staticmethod
    def _axis(d: np.ndarray) -> np.ndarray:
        k = int(np.argmax(np.abs(d)))
        return np.eye(3)[k] * np.sign(d[k])

    def point(self, name: str) -> np.ndarray:
        return self.turn @ (self.at[name] * self.scale)

    def skin(self, path=None) -> tuple[np.ndarray, np.ndarray]:
        b = MM.load_body(Path(path or self.path))
        first, wid = MM.weld(b.V)
        V, F = b.V[first] * self.scale @ self.turn.T, wid[b.F]
        return V, F[MM.parts_under(V, F, S.query(V, F).closest(self.point("left_nipple")[None])[1])]

    def nipples(self, size: float, path=None) -> list[dict[str, float]]:
        """Left and right, mm: how far the nipple's top stands out of the ring of skin round it, and how far to the side
        of the clicked point it is. The top is looked for: measured from the point alone, one beside it reads as flat."""
        V, F = self.skin(path)
        X, out = V[np.unique(F)], []
        for w in ("left", "right"):
            p = self.point(f"{w}_nipple")
            r = np.linalg.norm(X - p, axis=1)
            ring = X[np.abs(r - 0.030 * size) < 0.002]
            n = np.linalg.svd(ring - ring.mean(0), full_matrices=False)[2][2]
            n = n * np.sign((p - ring.mean(0)) @ n)
            near = X[r < 0.020 * size]
            top = near[np.argmax((near - p) @ n)]
            foot = X[np.abs(np.linalg.norm(X - top, axis=1) - 0.0145 * size) < 0.0015].mean(0)
            side = top - p - n * ((top - p) @ n)
            out.append({"height": round(1e3 * float((top - foot) @ n), 1), "beside": round(1e3 * float(np.linalg.norm(side)), 1)})
        return out

    def face(self) -> tuple[dict, dict]:
        V, F = self.skin()
        X, neck = V[np.unique(F)], self.point("neck_notch")
        X = X[(X[:, 1] > neck[1] + 0.06) & (X[:, 1] < neck[1] + 0.30) & (np.abs(X[:, 0] - neck[0]) < 0.04)]
        nose = X[np.argmax(X[:, 2])]
        p = find_points(S.query(V, F), nose[0], nose[1] - 0.10, nose[1] + 0.04, nose[2] + 0.1)
        return {k: self.turn.T @ v / self.scale for k, v in p.items() if k[0] != "_"}, proportions(p)


def say(what: str, value) -> None:
    if isinstance(value, dict) and "check" in value:
        c = value["check"]
        value = {**value, "check": {k: c[k] for k in ("worst_mm", "passed", "unchecked", "doubts")}}
    print(what, json.dumps(value, default=float), flush=True)


def lips_look(m: dict, path) -> dict:
    """The numbers of ``mouth.look`` for a body already written, against a lips match's own two faces."""
    from orrunfx.character.match import mouth as MO

    side = {s: {k: p[s] for k, p in m["points"].items()} for s in ("a", "b")}
    a, b, new = (MO.Front(MM.load_body(Path(f), images=False), m[s]["scale"], side[s])
                 for s, f in (("a", m["a"]["path"]), ("b", m["b"]["path"]), ("a", path)))
    return MO.look(a, new, b)


def main(scene: str, folder: str, name: str, *only: str, size: float = 0.85) -> None:
    lips_only, others = "lips" in only, [x for x in only if x != "lips"]
    nipples, lips = (Path(folder) / f"{name}-{x}.obj" for x in ("nipples", "lips" if lips_only else "nipples-lips"))
    for p in (lips,) if lips_only else (nipples, lips):
        if p.exists():
            sys.exit(f"{p} exists already")
    e = Engine()
    e.load_scene(scene)
    m = next(x for x in e.scene.matches if x["list"] == "chest")
    keep, take = Side(m, "a"), Side(m, "b")
    faces = {}
    for s, side in (("a", keep), ("b", take)):  # first of all: this is what can fail
        faces[s], sizes = side.face()
        say(f"face {s}", sizes)
        if not sizes["ok"]:
            sys.exit("these are not a face's proportions: nothing is written")
    t = time.time()
    if not lips_only:
        say("nipples", e.match_transfer(m["name"], str(nipples), part="nipples", size=size, smooth=2))
        say("nipples mm", {"source": take.nipples(1.0), "before": keep.nipples(size), "new": keep.nipples(size, nipples)})
        say("seconds", round(time.time() - t))
    t = time.time()
    e.match_start("lips", keep.path if lips_only else str(nipples), take.path, points="mouth")
    at = e.scene.matches[-1]
    at["a"]["scale"], at["b"]["scale"] = keep.scale, take.scale
    for s, points in faces.items():
        for k, p in points.items():
            e.match_set_point("lips", k, s, p.tolist())
    say("lips", e.match_transfer("lips", str(lips)))
    for f in others:
        say(f"look of {Path(f).name}", lips_look(e.scene.matches[-1], f))
    say("seconds", round(time.time() - t))


if __name__ == "__main__":
    main(*sys.argv[1:])
