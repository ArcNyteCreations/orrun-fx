# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase H1 gate: grooms grow where the field says, stay out of the body, part, keep their length,
and stay fast and small (docs/HAIR.md, "H1").

    python -m orrunfx.hair.gate                 # full size: 100k hairs on a head, 50k fur on a creature
    python -m orrunfx.hair.gate --fibres 20000  # smaller
    python -m orrunfx.hair.gate --json out.json

Scenes: a head (sphere mesh, checked against the exact sphere) with a centre parting and a comb
stroke, and a four-legged creature (a body field: torso, legs, neck, head and tail), on which every
fibre kind grows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc

import numpy as np

from .field import GroomField, MeshSurface, SdfSurface, Stroke, _unit
from .grow import grow, scatter_roots
from .kinds import KINDS, kind
from .strands import Strands

HEAD_R = 0.1
LIMITS = {
    "follow_deg": 5.0,  # mean angle between a fibre and the field
    "inside_mm": -0.5,  # lowest signed distance of any fibre point
    "parting_ok": 0.95,  # share of fibre pairs across a parting that point away from each other
    "length_err": 0.02,  # worst relative arc-length error
    "grow_s_100k": 10.0,  # seconds to grow 100k fibres x 16 points (scaled for other counts)
    "peak_mb_100k": 400.0,  # peak extra memory growing them (scaled)
}


def icosphere(radius: float = 1.0, subdiv: int = 5, center=(0.0, 0.0, 0.0)):
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(p, float) / np.linalg.norm(p) for p in v]
    F = f
    for _ in range(subdiv):
        cache: dict = {}

        def mid(a, b, cache=cache):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        nf = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = nf
    return np.array(V) * radius + np.asarray(center), np.array(F, np.int64)


# -- the creature's body field ---------------------------------------------------------------------
def _capsule(x, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((x - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(x - (a + t[:, None] * ab), axis=1) - r


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1 - h)


def creature_sdf(x: np.ndarray) -> np.ndarray:
    """A four-legged creature, 1.3 m long, facing +Y, standing on z = 0."""
    x = np.asarray(x, float)
    q = (x - [0.0, 0.0, 0.75]) / [0.22, 0.45, 0.2]  # torso ellipsoid (approximate distance)
    d = (np.linalg.norm(q, axis=1) - 1.0) * 0.2
    for sx in (-0.13, 0.13):
        for sy in (-0.3, 0.3):
            d = _smin(d, _capsule(x, (sx, sy, 0.7), (sx, sy, 0.05), 0.05), 0.06)
    d = _smin(d, _capsule(x, (0, 0.38, 0.85), (0, 0.55, 1.1), 0.08), 0.08)  # neck
    d = _smin(d, np.linalg.norm(x - [0, 0.62, 1.15], axis=1) - 0.12, 0.05)  # head
    d = _smin(d, _capsule(x, (0, -0.42, 0.8), (0, -0.75, 0.6), 0.035), 0.05)  # tail
    return d


def creature_mesh(voxel: float = 0.015):
    from splatchar.model.contour import (
        contour,  # the field modeller's mesher (no second engine)
    )

    surf = SdfSurface(creature_sdf)
    return contour(creature_sdf, lambda p: surf.query(p)[1], (-0.4, -0.95, -0.05), (0.4, 0.9, 1.4), voxel)


# -- measures --------------------------------------------------------------------------------------
def follow_angle_deg(st: Strands, field: GroomField, lift: float, volume: float) -> float:
    """Mean angle between each segment and the field at the segment's middle."""
    P = st.grid().astype(np.float64)
    seg = P[:, 1:] - P[:, :-1]
    mid = 0.5 * (P[:, 1:] + P[:, :-1])
    d = field.direction(mid.reshape(-1, 3), lift=lift, volume=volume)
    c = np.einsum("nd,nd->n", _unit(seg.reshape(-1, 3)), d)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))).mean())


def parting_share(st: Strands, normals: np.ndarray, line_x: float = 0.0, band: float = 0.01) -> tuple[float, int]:
    """Pairs of fibres rooted within ``band`` of the parting plane x = line_x on opposite sides: the share
    whose first-segment directions along the skin point away from each other (dot <= -0.5)."""
    from scipy.spatial import cKDTree

    P = st.grid().astype(np.float64)
    root, first = P[:, 0], _unit(P[:, 2] - P[:, 0])
    t = _unit(first - np.einsum("nd,nd->n", first, normals)[:, None] * normals)
    near = (np.abs(root[:, 0] - line_x) < band) & (root[:, 2] > HEAD_R * np.cos(np.radians(40)))  # not its ends
    left = np.nonzero(near & (root[:, 0] < line_x))[0]
    right = np.nonzero(near & (root[:, 0] >= line_x))[0]
    if not len(left) or not len(right):
        return 0.0, 0
    dist, j = cKDTree(root[right]).query(root[left], k=1)
    ok = dist < 2 * band
    dots = np.einsum("nd,nd->n", t[left[ok]], t[right[j[ok]]])
    return float((dots <= -0.5).mean()) if ok.any() else 0.0, int(ok.sum())


def head_groom(fibres: int, seed: int = 0):
    V, F = icosphere(HEAD_R, 5)
    surf = MeshSurface(V, F)
    theta = np.radians(np.linspace(-50, 50, 21))
    parting = np.stack([np.zeros_like(theta), HEAD_R * np.sin(theta), HEAD_R * np.cos(theta)], 1)
    comb_t = np.radians(np.linspace(30, 80, 11))  # a comb stroke on the right side, sweeping forward
    comb = np.stack([HEAD_R * np.sin(comb_t) * 0.8, HEAD_R * np.cos(comb_t) * 0.6 - 0.02,
                     HEAD_R * np.cos(comb_t) * 0.5], 1)
    field = GroomField(surf, flow=(0.0, 0.0, -1.0), flow2=(0.0, 1.0, 0.0),
                       strokes=[Stroke(parting, radius=0.03, parting=True), Stroke(comb, radius=0.03, strength=0.7)])
    scalp = F[V[F].mean(1)[:, 2] > -0.2 * HEAD_R]  # a scalp: not under the chin
    roots = scatter_roots(V, scalp, fibres, seed=seed)
    return V, scalp, field, roots


def run(fibres: int = 100_000, creature_fibres: int = 50_000, kinds_each: int = 500, seed: int = 0,
        voxel: float = 0.015) -> dict:
    res: dict = {"fibres": fibres, "creature_fibres": creature_fibres}
    hair = kind("hair")
    length, lift, volume = 0.15, hair.lift, hair.volume
    V, F, field, roots = head_groom(fibres, seed)

    t0 = time.perf_counter()
    st = grow(roots, field, hair, length=length, length_jitter=0.0, seed=seed)
    res["grow_s"] = time.perf_counter() - t0
    tracemalloc.start()
    grow(roots, field, hair, length=length, length_jitter=0.0, seed=seed)
    res["peak_mb"] = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    res["bytes_per_fibre"] = st.nbytes / max(len(st), 1)

    P = st.grid().astype(np.float64)
    res["follow_deg"] = follow_angle_deg(st, field, lift, volume)
    res["inside_mm"] = float((np.linalg.norm(P[:, 1:], axis=2) - HEAD_R).min() * 1000)
    res["parting_ok"], res["parting_pairs"] = parting_share(st, roots.normals)
    res["length_err"] = float(np.abs(st.arc_lengths() / length - 1).max())

    small = scatter_roots(V, F, 2000, seed=seed + 1)
    a = grow(small, field, hair, length=length, clump_size=20, clump=0.6, curl_radius=0.004, curl_turns=3,
             frizz=0.002, seed=seed)
    b = grow(small, field, hair, length=length, clump_size=20, clump=0.6, curl_radius=0.004, curl_turns=3,
             frizz=0.002, seed=seed)
    res["deterministic"] = bool(a.points.tobytes() == b.points.tobytes())
    res["inside_mm_styled"] = float((np.linalg.norm(a.grid()[:, 1:].astype(float), axis=2) - HEAD_R).min() * 1000)

    # creature: every kind on the body field
    cv, cf = creature_mesh(voxel)
    body = SdfSurface(creature_sdf)
    cfield = GroomField(body, flow=(0.0, -1.0, -0.3), flow2=(0.0, 0.0, -1.0))
    kinds = {}
    worst = np.inf
    round_trip = True
    for name, k in KINDS.items():
        n = creature_fibres if name == "fur" else kinds_each
        r = scatter_roots(cv, cf, n, seed=seed + 2)
        t0 = time.perf_counter()
        s = grow(r, cfield, k, clump_size=12 if name in ("fur", "mane") else 0, clump=0.4, seed=seed)
        dt = time.perf_counter() - t0
        g = s.grid().astype(np.float64)
        low = float(creature_sdf(g[:, 1:].reshape(-1, 3)).min() * 1000)
        worst = min(worst, low)
        back = Strands.from_geometry(s.to_geometry())
        same = (np.array_equal(back.points, s.points) and np.array_equal(back.counts, s.counts)
                and list(back.kind) == list(s.kind) and np.array_equal(back.root_tri, s.root_tri)
                and np.allclose(back.width, s.width) and np.allclose(back.normal, s.normal))
        round_trip &= same
        kinds[name] = {"fibres": len(s), "points": int(s.counts[0]), "seconds": round(dt, 3), "inside_mm": round(low, 3),
                       "round_trip": same, "mean_length_m": round(float(s.arc_lengths().mean()), 4)}
    res["kinds"] = kinds
    res["creature_inside_mm"] = worst
    res["round_trip"] = round_trip

    scale = fibres / 100_000
    res["checks"] = {
        "follows the field": res["follow_deg"] <= LIMITS["follow_deg"],
        "never inside (head)": min(res["inside_mm"], res["inside_mm_styled"]) >= LIMITS["inside_mm"],
        "never inside (creature, every kind)": worst >= LIMITS["inside_mm"],
        "partings part": res["parting_ok"] >= LIMITS["parting_ok"] and res["parting_pairs"] >= 5,
        "keeps its length": res["length_err"] <= LIMITS["length_err"],
        "fast": res["grow_s"] <= LIMITS["grow_s_100k"] * max(scale, 0.05),
        "small": res["peak_mb"] <= LIMITS["peak_mb_100k"] * max(scale, 0.25),
        "deterministic": res["deterministic"],
        "every kind round-trips": round_trip,
    }
    res["passed"] = all(res["checks"].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fibres", type=int, default=100_000)
    ap.add_argument("--creature-fibres", type=int, default=50_000)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = run(a.fibres, a.creature_fibres)
    print(f"head: {a.fibres:,} hairs x 17 points in {res['grow_s']:.2f} s, peak {res['peak_mb']:.0f} MB, "
          f"{res['bytes_per_fibre']:.0f} bytes per fibre")
    print(f"  follow {res['follow_deg']:.2f} deg, lowest point {res['inside_mm']:+.3f} mm "
          f"(styled {res['inside_mm_styled']:+.3f}), parting {res['parting_ok']:.1%} of {res['parting_pairs']} pairs, "
          f"length error {res['length_err']:.2%}")
    for name, k in res["kinds"].items():
        print(f"  {name:8s} {k['fibres']:>7,} fibres x {k['points']:>2} pts  {k['seconds']:6.2f} s  "
              f"lowest {k['inside_mm']:+.3f} mm  mean length {k['mean_length_m'] * 100:.1f} cm")
    for name, ok in res["checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
