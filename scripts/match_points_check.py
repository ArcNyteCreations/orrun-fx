# SPDX-License-Identifier: GPL-3.0-or-later
"""How well Match Points finds the true map between two different free bodies (docs/plans/match-points.md).

MakeHuman's adult bodies (CC0) share their vertex numbers, so the true partner of every point is known. Two women
(MakeHuman's "young", 25 years, never younger) get their own build, face group, cup and firmness; the second is
turned, sized and cut into different triangles, so the fit sees two unrelated meshes. "Clicks" are true pairs with a
hand's scatter added.

    git clone --depth 1 https://github.com/makehumancommunity/makehuman
    python scripts/match_points_check.py --data makehuman/makehuman/data [--pairs 4] [--scatter 1.5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from orrunfx.character.match import points as PT
from orrunfx.character.match import surface as S
from orrunfx.character.match import transfer as TR
from orrunfx.character.match import wrap as W
from orrunfx.character.match.mesh import BodyMesh
from orrunfx.character.scan_skin import loop_subdivide

LEVELS = ("min", "average", "max")


class Makehuman:
    """The body part of MakeHuman's base mesh and its adult female shape targets, in metres (y up, facing +z)."""

    def __init__(self, data: Path):
        self.targets = data / "targets"
        V, F, group = [], [], ""
        for ln in (data / "3dobjs" / "base.obj").read_text(encoding="utf-8").splitlines():
            if ln.startswith("v "):
                V.append([float(x) for x in ln.split()[1:4]])
            elif ln.startswith("g "):
                group = ln[2:].strip()
            elif ln.startswith("f ") and group == "body":
                q = [int(w.split("/")[0]) - 1 for w in ln.split()[1:]]
                F += [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)]
        self.V, self.F = 0.1 * np.array(V), np.array(F)
        self.used, inv = np.unique(self.F, return_inverse=True)
        self.F = inv.reshape(-1, 3)
        self.marks = self._marks()

    def target(self, name: str) -> np.ndarray:
        out = np.zeros_like(self.V)
        for ln in (self.targets / f"{name}.target").read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#"):
                i, *d = ln.split()
                out[int(i)] = [0.1 * float(x) for x in d]
        return out

    def body(self, muscle: float, weight: float, cup: float, firm: float, group: str) -> np.ndarray:
        """Each dial 0 to 1, 0.5 the average; MakeHuman's own way of mixing (products of the dials' shares)."""
        def share(x):
            return {"min": max(0.0, 1 - 2 * x), "average": 1 - abs(2 * x - 1), "max": max(0.0, 2 * x - 1)}

        V = self.V + self.target(f"macrodetails/{group}-female-young")
        mu, we, cu, fi = share(muscle), share(weight), share(cup), share(firm)
        for m in LEVELS:
            for w in LEVELS:
                k = mu[m] * we[w]
                if k <= 0:
                    continue
                stem = f"female-young-{m}muscle-{w}weight"
                V = V + k * self.target(f"macrodetails/universal-{stem}")
                for c in LEVELS:
                    for f in LEVELS:
                        if k * cu[c] * fi[f] > 0 and (c, f) != ("average", "average"):
                            V = V + k * cu[c] * fi[f] * self.target(f"breast/{stem}-{c}cup-{f}firmness")
        return V[self.used]

    def _marks(self) -> dict[str, int]:
        """A vertex for each named spot, found once on a body with a clear fold (left is +x)."""
        V = self.body(0.5, 0.5, 0.8, 0.5, "caucasian")
        n = len(V)
        P, F, _ = loop_subdivide(*loop_subdivide(V, self.F, np.zeros((n, 2))))
        V, N, bend = P[:n], S.vertex_normals(P, F)[:n], W.shape_marks(P, F, 0.012)[:n, 3]
        h = np.ptp(V[:, 1])
        y = (V[:, 1] - V[:, 1].min()) / h
        front = V[:, 2] > np.median(V[:, 2])

        def best(mask, score):
            i = np.flatnonzero(mask)
            return int(i[np.argmin(score[i])])

        nip = best(front & (y > 0.66) & (y < 0.8) & (V[:, 0] > 0.04) & (V[:, 0] < 0.15), -V[:, 2])
        X, Y, Z = (V - V[nip]).T
        chest = (Z < -0.03) & (Z > -0.17) & (N[:, 2] > -0.8)  # behind the tip, not the back

        def crease(x0, x1, y0, y1, back=-0.08):
            return best(chest & (Z < back) & (X > x0) & (X < x1) & (Y > y0) & (Y < y1), bend)

        mid = (N[:, 2] > 0) & (abs(V[:, 0]) < 0.004)
        out = {"nipple": nip, "side": crease(0.0, 0.06, -0.015, 0.015),
               "navel": best(mid & (y > 0.55) & (y < 0.66), bend),
               "shoulder": best((N[:, 1] > 0.5) & (y > 0.76) & (y < 0.86) & (V[:, 0] > V[nip, 0] + 0.03), -bend),
               "armpit": best((Z > -0.17) & (X > 0.01) & (X < 0.09) & (Y > 0.04) & (Y < 0.12), bend)}
        # the notch lies level with the bones' inner heads (the deepest hollow on the midline is the throat, higher up)
        head = best((N[:, 2] > 0.5) & (abs(V[:, 0] - 0.035) < 0.012) & (y > 0.79) & (y < 0.83), -bend)
        out["neck_notch"] = best(mid & (y > 0.78) & (y < 0.86), abs(V[:, 1] - V[head, 1]))
        out["collarbone"] = best(N[:, 2] > 0, np.linalg.norm(V - (V[head] + V[out["shoulder"]]) / 2, axis=1))
        if len(set(out.values())) < len(out):
            raise RuntimeError(f"two spots share a vertex, a check would be an anchor: {out}")
        tree: dict[str, int] = {}
        for k, i in out.items():
            if k in ("neck_notch", "navel"):
                tree[k] = i
            else:
                tree[f"left_{k}"], tree[f"right_{k}"] = i, int(
                    np.argmin(np.linalg.norm(V - V[i] * [-1, 1, 1], axis=1)))
        return tree


def recut(V: np.ndarray, F: np.ndarray, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The same surface in other triangles: split finer, then every vertex slid a random way along its skin."""
    P, _, G, *_ = S.split_long(V, np.arange(len(V)), F, np.ones(len(F), bool), 0.0042)
    q, tri = S.query(V, F), G[r.permutation(len(G))]
    Q = P.copy()
    w = r.dirichlet((1.0, 1.0, 1.0), len(tri))
    Q[tri[:, 0]] = 0.75 * P[tri[:, 0]] + 0.25 * np.einsum("mk,mkc->mc", w, P[tri])
    return q.closest(Q)[0], G


def make_pair(mh: Makehuman, seed: int, scatter_mm: float):
    r = np.random.default_rng(seed)
    dials = [[*r.uniform(0.15, 0.85, 2), r.uniform(0.55, 1.0), r.uniform(0.1, 0.9),
              r.choice(["african", "asian", "caucasian"])] for _ in range(2)]
    A, B = (mh.body(*d) for d in dials)
    none = np.zeros((len(A), 2))
    A, Fa, _ = loop_subdivide(A, mh.F, none)
    B, Fb, _ = loop_subdivide(*loop_subdivide(B, mh.F, none))
    B = B @ rotation(r.normal(0, 0.15, 3)).T * r.uniform(0.9, 1.1) + r.normal(0, 0.1, 3)
    Vb, Gb = recut(B, Fb, r)
    qa, qb = S.query(A, Fa), S.query(Vb, Gb)
    pts = {}
    for key, i in mh.marks.items():
        a, b = (V[i:i + 1] + r.normal(0, scatter_mm / 1e3 / 3**0.5, 3) for V in (A, B))
        pts[key] = {"a": qa.closest(a)[0][0], "b": qb.closest(b)[0][0]}
    n = len(A)  # subdividing keeps the old points' numbers
    return plain(A, Fa), plain(Vb, Gb), pts, A, B[:n]


def rotation(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(w).as_matrix()


def plain(V: np.ndarray, F: np.ndarray) -> BodyMesh:
    return BodyMesh("", V, np.zeros((0, 2)), F, np.full_like(F, -1), np.full(len(F), -1), [], [])


def run(mh, seed: int, scatter: float, bad: str = "") -> dict:
    a, b, pts, A, B = make_pair(mh, seed, scatter)
    if bad == "moved":  # one anchor 30 mm off along the skin
        d = S.walk(b.V, b.F, np.array([np.argmin(np.linalg.norm(b.V - pts["left_nipple"]["b"], axis=1))]), 0.04)
        ring = np.flatnonzero(abs(d - 0.03) < 0.002)
        pts["left_nipple"]["b"] = b.V[np.random.default_rng(seed).choice(ring)]
    if bad == "swapped":
        pts["left_nipple"]["b"], pts["right_nipple"]["b"] = pts["right_nipple"]["b"], pts["left_nipple"]["b"]
    match = {"list": "chest", "a": {"scale": 1.0}, "b": {"scale": 1.0},
             "points": {k: {s: list(map(float, p)) for s, p in v.items()} for k, v in pts.items()}}
    t0 = time.perf_counter()
    m = W.lay_match(a, b, match)
    ck = W.check(m)
    collar = [mh.marks[f"{w}_collarbone"] for w in ("left", "right")]  # never asked for: a look above the breast
    above = 1e3 * np.linalg.norm(m(A[collar]) - B[collar], axis=1) / m.scale
    out = {"seed": seed, "doubts": [f"{d['side']}: {d['why']}" for d in PT.doubts(match)], "worst_check_mm": ck["worst_mm"], "passed": ck["passed"],
           "checks_mm": {r["name"]: r["off_mm"] for r in ck["points"]},
           "warp_only_mm": max((r["warp_mm"] for r in ck["points"]), default=None), "guides": len(m.guides[0]), "collarbones_mm": above.round(1).tolist(),
           "gap_mm": round(m.stats["gap_median_mm"], 3),
           "seconds": round(time.perf_counter() - t0, 1)}
    # the whole region against the true map
    start = [int(np.argmin(np.linalg.norm(A - pts[k]["a"], axis=1))) for k in ("left_nipple", "right_nipple")]
    near = np.flatnonzero(np.isfinite(S.walk(A, a.F, np.array(start), 0.11)))
    e = 1e3 * np.linalg.norm(m(A[near]) - B[near], axis=1) / m.scale
    out |= {"region_median_mm": round(float(np.median(e)), 2), "region_p95_mm": round(float(np.percentile(e, 95)), 2),
            "region_worst_mm": round(float(e.max()), 2)}
    if not bad:
        _, rep = TR.transfer(a, m, match)
        out["transfer"] = rep
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, type=Path, help="MakeHuman's data folder")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--scatter", type=float, default=1.5, help="scatter of a click, mm")
    ap.add_argument("--bad", choices=("moved", "swapped"), default="", help="spoil an anchor: the check must fail")
    args = ap.parse_args()
    mh = Makehuman(args.data)
    good = True
    for seed in range(args.first, args.first + args.pairs):
        r = run(mh, seed, args.scatter, args.bad)
        print(json.dumps(r), flush=True)
        good &= (r["passed"] and not r["doubts"]) != bool(args.bad)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
