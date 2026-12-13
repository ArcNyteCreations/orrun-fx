# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto sewing: find which panel edges to sew, from where the panels sit around the body and their lengths.

Marvelous Designer's Auto Sewing finds seams once the pieces are arranged; this does the same with no AI.
Each free outline edge (one no seam uses yet) is laid in 3D the way the garment starts, and every pair of
free edges is scored:

* gap: how far apart the two edges' ends are (the better of the two ways round, which also gives
  ``reverse``), against the shorter edge's length;
* facing: a seam joins two panels across the gap, so the other edge must lie *outside* each panel, past its
  edge, not beside it (a front's hem and a back's hem are as close as their side edges, but each hem's
  outside points down, away from the other);
* length: edges of the same length sew flat; a longer one gathers, so a mismatch costs more the larger it is.

The best pairs are taken first, each edge used once. An edge may sew to another edge of its own panel (a
sleeve's underarm), never to its neighbours. Panels not yet placed apart in 3D (all at one spot) fall back to
length alone, and the result says so: arrange them first for good guesses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pattern as PT

MAX_RATIO = 1.6  # longest gather auto sewing proposes (longer edge / shorter edge)
MAX_GAP = 1.5  # a pair whose ends are further apart than this many shorter-edge lengths is never proposed
SHORT = 0.08  # gaps are judged against the shorter edge's length, but never less than this (m)
OVER_MAX = 0.6  # ... except over the body (a shoulder), where the body lies between them: at most this far (m)
OVER_COST = 0.8  # what a seam over the body costs: surer than a far pair, less sure than one facing across
UNPLACED_SCORE = 0.09  # top score of a guess by length alone: under the Auto sew button's 0.1, so it never sews them
MIN_EDGE = 0.01  # edges shorter than this (m) are notches and corners, not seams


@dataclass
class Suggestion:
    a: str
    a_edge: int
    b: str
    b_edge: int
    reverse: bool
    score: float  # 0..1, higher is surer
    gap: float | None  # mean distance between the edges' matched ends in 3D (m); None if not placed
    lengths: tuple[float, float]
    why: str

    def as_dict(self) -> dict:
        return {"a": self.a, "a_edge": self.a_edge, "b": self.b, "b_edge": self.b_edge, "reverse": self.reverse,
                "score": round(self.score, 3), "gap": None if self.gap is None else round(self.gap, 4),
                "lengths": [round(self.lengths[0], 4), round(self.lengths[1], 4)], "why": self.why}  # fmt: skip


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def _edge_frames(garment, gm: PT.GarmentMesh) -> list[dict]:
    """Per free edge: panel, edge, rest length, 3D ends, 3D middle and its outward direction (off the panel)."""
    used = {(s.a, s.a_edge) for s in garment.seams} | {(s.b, s.b_edge) for s in garment.seams}
    out = []
    hulls = [_hull(gm.rest[gm.vertex_panel == pi]) for pi in range(len(garment.panels))]
    for pi, p in enumerate(garment.panels):
        lengths = PT.edge_lengths(p.outline, getattr(p, "curves", None))
        pidx = np.flatnonzero(gm.vertex_panel == pi)
        rest = gm.rest[pidx]
        for e, ids in enumerate(gm.panel_edges[pi]):
            if (p.name, e) in used or lengths[e] < MIN_EDGE or len(ids) < 2:
                continue
            ids = np.asarray(ids)
            uv, xyz = gm.rest[ids], gm.positions[ids]
            k = len(ids) // 2
            mid_uv, mid = uv[k], xyz[k]
            # the vertex just inside the panel from the middle of the edge, carried into 3D, points inward
            ring = np.linalg.norm(rest - mid_uv, axis=1)
            near = (ring > 1e-9) & ~np.isin(pidx, ids)
            if not near.any():
                continue
            j = int(np.argmin(np.where(near, ring, np.inf)))
            inward = _unit(gm.positions[pidx[j]] - mid)
            # keep only the part of `inward` across the edge (not along it)
            along = _unit(xyz[-1] - xyz[0])
            inward = _unit(inward - along * float(inward @ along))
            out.append({"panel": p.name, "pi": pi, "edge": e, "n": len(p.outline), "length": lengths[e],
                        "a": xyz[0], "b": xyz[-1], "mid": mid, "out": -inward, "along": along,
                        "hull": _on_hull(uv, hulls[pi], lengths[e]),
                        "joined": _joined(gm, pi, xyz[[0, -1]])})  # fmt: skip
    return out


def _joined(gm: PT.GarmentMesh, pi: int, ends: np.ndarray, tol: float = 0.01) -> bool:
    """True if an end of the edge already touches another panel (it is part of a ring, as a waist is)."""
    other = gm.positions[gm.vertex_panel != pi]
    if not len(other):
        return False
    return bool(min(np.linalg.norm(other - q, axis=1).min() for q in ends) < tol)


def _turn(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    p = np.unique(np.round(pts, 9), axis=0)
    if len(p) < 3:
        return p

    def half(seq):
        h: list[np.ndarray] = []
        for q in seq:
            while len(h) >= 2 and _turn(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, hi = half(p), half(p[::-1])
    return np.array(lo[:-1] + hi[:-1])


def _on_hull(uv: np.ndarray, hull: np.ndarray, length: float) -> bool:
    """True if the edge runs along the panel's convex outline: a cut-in curve (neckline, armhole) is not."""
    if len(hull) < 3:
        return True
    a, b = hull, np.roll(hull, -1, axis=0)
    d = np.min(np.stack([PT._dist_to_segment(uv, a[i], b[i]) for i in range(len(a))]), axis=0)
    return bool(np.mean(d < 0.003 + 0.03 * length) > 0.8)


def _placed_apart(gm: PT.GarmentMesh, n_panels: int) -> bool:
    """True if the panels sit apart in 3D (arranged), not all stacked at one spot."""
    if n_panels < 2:
        return True
    centres = np.array([gm.positions[gm.vertex_panel == i].mean(0) for i in range(n_panels)])
    spread = np.linalg.norm(centres - centres.mean(0), axis=1).max()
    size = max(np.ptp(gm.positions[gm.vertex_panel == i], axis=0).max() for i in range(n_panels))
    return bool(spread > 0.05 * size)


def pair(ea: dict, eb: dict, placed: bool, max_ratio: float = MAX_RATIO) -> dict | None:
    """Score sewing two free edges (as ``_edge_frames`` gives them); None if they should never be sewn."""
    if ea["pi"] == eb["pi"] and abs(ea["edge"] - eb["edge"]) in (1, ea["n"] - 1):
        return None  # neighbours share a corner: a dart's job, not a seam's
    la, lb = ea["length"], eb["length"]
    lmin, ratio = min(la, lb), max(la, lb) / min(la, lb)
    if ratio > max_ratio:
        return None
    if not placed:
        if ea["pi"] == eb["pi"]:
            return None  # with nothing to go on but lengths, a panel's hem would sew to its own top
        return {"cost": 4.0 * (ratio - 1.0), "reverse": True, "gap": None, "ratio": ratio, "face": 0.0}
    ends_f = (float(np.linalg.norm(ea["a"] - eb["a"])), float(np.linalg.norm(ea["b"] - eb["b"])))
    ends_r = (float(np.linalg.norm(ea["a"] - eb["b"])), float(np.linalg.norm(ea["b"] - eb["a"])))
    reverse = sum(ends_r) <= sum(ends_f)
    ends = ends_r if reverse else ends_f
    gap = 0.5 * sum(ends)
    span = eb["mid"] - ea["mid"]
    apart = float(np.linalg.norm(span))
    d = _unit(span)
    near = max(0.03, 0.2 * lmin)
    if apart > 2.0 * gap + near:
        return None  # ends together, middles apart: the two bow round a hole (a waist, a cuff), not a seam
    out = {"reverse": bool(reverse), "gap": gap, "ratio": ratio, "over": False}
    if gap < near and apart < near:
        return {**out, "face": 1.0, "cost": gap / max(lmin, SHORT) + 1.5 * (ratio - 1.0)}  # side by side already
    face = 0.5 * (float(ea["out"] @ d) + float(eb["out"] @ -d))
    if face >= 0.2 and (ea["hull"] or eb["hull"]):
        rel = gap / max(lmin, SHORT)
        if rel > MAX_GAP:
            return None
        return {**out, "face": face, "cost": rel * (2.0 - face) + 1.5 * (ratio - 1.0)}
    # over the body (a shoulder over the top, a hood's middle over the back of the head): two panels whose
    # edges point the same way, side by side across the body, the same distance apart at both ends
    oa, ob = ea["out"], eb["out"]
    over = (ea["pi"] != eb["pi"] and float(oa @ ob) > 0.7 and abs(float(d @ oa)) < 0.35 and abs(float(d @ ob)) < 0.35
            and min(oa[2], ob[2]) > -0.5 and (ea["hull"] or eb["hull"]) and not (ea["joined"] or eb["joined"]) and abs(ends[0] - ends[1]) < 0.3 * max(ends) + near and gap < OVER_MAX)  # fmt: skip
    if not over:
        return None  # beside or behind the other panel, not across from it, or two cut-in curves (a hole)
    return {**out, "over": True, "face": 0.0, "cost": OVER_COST + gap / OVER_MAX + 1.5 * (ratio - 1.0)}


REWARD = 1.5  # what one more seam is worth against a pair's cost, when choosing between ways to pair edges


def _match(cands: list) -> list:
    """Pick pairs, each edge once: cheapest first, then swap one pair for two where that sews more for less
    (a front and a back armhole look alike to each other, but the sleeve between them takes both)."""
    key = lambda e: (e["pi"], e["edge"])
    by = {}
    for c in cands:
        by.setdefault(key(c[1]), []).append(c)
        by.setdefault(key(c[2]), []).append(c)
    cands = sorted(cands, key=lambda c: c[0])
    taken: dict = {}
    chosen: list = []
    for c in cands:
        ka, kb = key(c[1]), key(c[2])
        if ka not in taken and kb not in taken:
            taken[ka] = taken[kb] = c
            chosen.append(c)
    for _ in range(len(chosen)):
        better = False
        for c in list(chosen):
            ka, kb = key(c[1]), key(c[2])

            def other(cc, k):
                return key(cc[2]) if key(cc[1]) == k else key(cc[1])

            fa = [x for x in by.get(ka, []) if x is not c and other(x, ka) not in taken]
            fb = [x for x in by.get(kb, []) if x is not c and other(x, kb) not in taken]
            best = None
            for x in fa:
                for y in fb:
                    if other(x, ka) != other(y, kb):
                        gain = (2 * REWARD - x[0] - y[0]) - (REWARD - c[0])
                        if gain > 1e-9 and (best is None or gain > best[0]):
                            best = (gain, x, y)
            if best:
                _, x, y = best
                chosen.remove(c)
                del taken[ka], taken[kb]
                for n in (x, y):
                    chosen.append(n)
                    taken[key(n[1])] = taken[key(n[2])] = n
                better = True
        if not better:
            break
    return sorted(chosen, key=lambda c: c[0])


def suggest(garment, max_ratio: float = MAX_RATIO, limit: int | None = None) -> tuple[list[Suggestion], list[str]]:
    """Seams to add, best first, and notes. The garment is not changed."""
    notes: list[str] = []
    if not garment.panels:
        return [], ["the garment has no panels"]
    h = max(float(garment.resolution), 0.01)
    gm = PT.build_garment(garment.panels, [], h)
    edges = _edge_frames(garment, gm)
    placed = _placed_apart(gm, len(garment.panels))
    if not placed:
        notes.append("the panels are not arranged around the body yet, so these guesses go by edge length "
                     "alone; arrange the panels (arrange_panel) and ask again for better ones")  # fmt: skip
    cands = []
    for i, ea in enumerate(edges):
        for eb in edges[i + 1:]:
            c = pair(ea, eb, placed, max_ratio)
            if c is not None:
                cands.append((c["cost"], ea, eb, c["reverse"], c["gap"], c["ratio"], c["face"]))
    chosen = _match(cands)
    out: list[Suggestion] = []
    for cost, ea, eb, reverse, gap, ratio, face in chosen:
        score = float(np.exp(-cost)) if placed else UNPLACED_SCORE * float(np.exp(-cost))
        bits = []
        if placed:
            bits.append(f"ends {gap * 100:.1f} cm apart")
            bits.append("facing each other" if face > 0.7 else "partly facing")
        bits.append("same length" if ratio < 1.03 else f"{(ratio - 1) * 100:.0f}% longer one gathers")
        out.append(Suggestion(ea["panel"], ea["edge"], eb["panel"], eb["edge"], reverse, score, gap,
                              (ea["length"], eb["length"]), ", ".join(bits)))  # fmt: skip
        if limit is not None and len(out) >= limit:
            break
    return out, notes
