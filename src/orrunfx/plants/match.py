# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants seen from far away look like the plants they stand for (docs/PLANTS.md "Distance").

A plant made simply has no twigs and fewer, larger leaves, which by itself covers less of the picture and has another colour. So
each species and level is measured against the full plant, as points looked at from the side: first bare, to find how much
thicker the twigs that are left must be, then in leaf, for how much wider its leaves are and what tint they need. The
answers for the plants that come with the app are kept in data/levels.json (``python -m orrunfx.plants.match`` makes it); a
plant of your own is measured when it is first drawn far away."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files

import numpy as np

from .species import Species, to_dict

WOODY = ("tree", "palm", "vine")
ACROSS = 420  # points over the plant's height or width
AT_ONCE = 2_000_000
MOST_WIDE, MOST_TWIG = 4.0, 2.5


@dataclass(frozen=True)
class Fit:
    wide: float = 1.0  # times the width of leaves
    twig: float = 1.0  # times the radius of the twigs that stand for the ones left out
    tint: tuple = (1.0, 1.0, 1.0)  # over the leaves' colour


PLAIN = Fit()


def full(s: Species) -> str:
    """The level a species is measured against."""
    return "near" if s.form in WOODY else "close"


def seen(P: np.ndarray, T: np.ndarray, C: np.ndarray, px: float, ways=(0.0, 1.1, 2.2)) -> tuple[float, np.ndarray]:
    """(area covered, mean colour) of triangles looked at from the side, at points ``px`` apart. ``C``: a colour a point."""
    areas, cols = [], []
    for way in ways:
        e, d = np.array([np.cos(way), np.sin(way)]), np.array([-np.sin(way), np.cos(way)])
        x, z, far = P[:, :2] @ e / px + 0.37, P[:, 2] / px + 0.61, P[:, :2] @ d
        X, Z = x[T], z[T]
        x0, z0 = np.ceil(X.min(1)).astype(np.int64), np.ceil(Z.min(1)).astype(np.int64)
        w, h = np.maximum(np.floor(X.max(1)).astype(np.int64) - x0 + 1, 0), np.maximum(np.floor(Z.max(1)).astype(np.int64) - z0 + 1, 0)
        left, low = int(np.floor(x.min())), int(np.floor(z.min()))
        W, H = int(np.ceil(x.max())) - left + 1, int(np.ceil(z.max())) - low + 1
        deep, colour = np.full(W * H, np.inf), np.zeros((W * H, 3))
        some = np.flatnonzero(w * h)
        total = np.cumsum((w * h)[some])
        for part in np.split(some, np.searchsorted(total, np.arange(AT_ONCE, total[-1], AT_ONCE))) if len(some) else ():
            n = (w * h)[part]
            t = np.repeat(part, n)
            i = np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
            gx, gz = x0[t] + i % w[t], z0[t] + i // w[t]
            ax, az, bx, bz, cx, cz = X[t, 0], Z[t, 0], X[t, 1], Z[t, 1], X[t, 2], Z[t, 2]
            det = (bx - ax) * (cz - az) - (cx - ax) * (bz - az)
            det = np.where(np.abs(det) < 1e-12, np.inf, det)
            u = ((gx - ax) * (cz - az) - (cx - ax) * (gz - az)) / det
            v = ((bx - ax) * (gz - az) - (gx - ax) * (bz - az)) / det
            ok = (u >= 0) & (v >= 0) & (u + v <= 1) & np.isfinite(det)
            q, k = T[t[ok]], (gz[ok] - low) * W + gx[ok] - left
            b = np.stack([1 - u[ok] - v[ok], u[ok], v[ok]], 1)
            away = (far[q] * b).sum(1)
            o = np.lexsort((away, k))
            o = o[np.r_[True, k[o][1:] != k[o][:-1]]] if len(o) else o
            o = o[away[o] < deep[k[o]]]
            deep[k[o]] = away[o]
            colour[k[o]] = np.einsum("ij,ijk->ik", b[o], C[q[o]])
        hit = np.isfinite(deep)
        areas.append(hit.sum() * px * px)
        if hit.any():
            cols.append(colour[hit].mean(0))
    return float(np.mean(areas)), np.mean(cols, 0) if cols else np.zeros(3)


def _look_one(p, L, fit: Fit, px: float, organs: bool = True) -> tuple[float, np.ndarray]:
    from .mesh import pieces

    Ps, Ts, Cs, n = [], [], [], 0
    W = p.species.wood
    for q in pieces(p, L.sides, twigs=L.twigs, budget=L.wood, organs=organs, fit=fit):
        if "wood" in q.attrs:
            r = np.clip((np.linalg.norm(np.asarray(q.attrs["wood"])[:, 1:], axis=1, keepdims=True) - 0.006) / 0.074, 0, 1)
            c = np.asarray(W.young) * (1 - r) + np.asarray(W.old) * r
        else:
            c = np.asarray(q.attrs["reflect"], float)
        Ps.append(q.P)
        Ts.append(q.T + n)
        Cs.append(np.broadcast_to(c, (len(q.P), 3)))
        n += len(q.P)
    if not n:
        return 0.0, np.zeros(3)
    return seen(np.concatenate(Ps), np.concatenate(Ts), np.concatenate(Cs), px)


def _look_at(ps, L, fit: Fit, px: float, organs: bool = True) -> tuple[float, np.ndarray]:
    each = [_look_one(p, L, fit, px, organs) for p in ps]
    area = sum(a for a, _ in each)
    return area / len(each), np.sum([a * c for a, c in each], 0) / max(area, 1e-12)


def _solve(cover, want: float, lo: float, hi: float) -> float:
    """The setting at which a rising ``cover`` reaches ``want``."""
    if cover(lo) >= want:
        return lo
    if cover(hi) <= want:
        return hi
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cover(mid) < want else (lo, mid)
    return 0.5 * (lo + hi)


def measure(s: Species, level: str, quick: bool = False) -> tuple[Fit, dict]:
    """How plants of ``s`` made at ``level`` have to differ, and how well that does: covered area and colour over the full plant's.
    ``quick``: with fewer points and tufts, for a plant somebody is changing."""
    from .plant import plant, summer
    from .shape import LEVELS

    full_, L = LEVELS[full(s)], LEVELS[level]
    px = max(s.tall(s.age), 2.0 * s.reach(s.age), 0.02) / (ACROSS // 3 if quick else ACROSS)
    age, state = s.age, summer(s)
    seeds = (1,) if s.form in WOODY else range(1, 3 if quick else 7)  # (one tuft has few blades: several say more)
    whole = [plant(s, age, k, state, full_.detail, full_.budget) for k in seeds]
    low = [plant(s, age, k, state, L.detail, L.budget) for k in seeds]
    fit = PLAIN
    if s.form == "tree":
        winter = replace(state, open=0.0, left=0.0)  # (a bare tree has other twigs than one in leaf)
        many = (1,) if quick else (1, 2, 3)
        bare, _ = _look_at([plant(s, age, k, winter, full_.detail, full_.budget) for k in many], full_, PLAIN, px, organs=False)
        thin = [plant(s, age, k, winter, L.detail, L.budget) for k in many]
        fit = replace(fit, twig=_solve(lambda k: _look_at(thin, L, replace(fit, twig=k), px, organs=False)[0], bare, 0.2, MOST_TWIG))
    area, colour = _look_at(whole, full_, PLAIN, px)
    fit = replace(fit, wide=_solve(lambda k: _look_at(low, L, replace(fit, wide=k), px)[0], area, 0.4, MOST_WIDE))
    for _ in range(3):
        _, c = _look_at(low, L, fit, px)
        fit = replace(fit, tint=tuple(float(np.clip(t * a / max(b, 1e-6), 0.4, 2.5)) for t, a, b in zip(fit.tint, colour, c, strict=True)))
    a, c = _look_at(low, L, fit, px)
    return fit, {"cover": a / max(area, 1e-12), "colour": float(np.abs(c / np.maximum(colour, 1e-6) - 1).max())}


def name_of(s: Species) -> str:
    """A name for exactly these numbers (its words and sources left out)."""
    d = {k: v for k, v in to_dict(s).items() if k not in ("name", "latin", "source", "tags", "measured", "needs")}
    if not s.herb.worn:  # a newer setting: without it a plant keeps the name it was measured under
        d["herb"] = {k: v for k, v in d["herb"].items() if k != "worn"}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=float).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def _kept() -> dict:
    at = files("orrunfx.plants") / "data" / "levels.json"
    return json.loads(at.read_text(encoding="utf-8")) if at.is_file() else {}


_FOUND: dict = {}


def fit_for(s: Species, level: str) -> Fit:
    if level == full(s) or level == "close" or (level == "near" and s.form in WOODY):
        return PLAIN
    k = (name_of(s), level)
    if k not in _FOUND:
        v = _kept().get(k[0], {}).get(level)
        _FOUND[k] = measure(s, level, quick=True)[0] if v is None else Fit(v[0], v[1], tuple(v[2:5]))
        while len(_FOUND) > 2000:
            _FOUND.pop(next(iter(_FOUND)))
    return _FOUND[k]


def levels_of(s: Species) -> tuple[str, ...]:
    return ("middle", "far") if s.form in WOODY else ("near", "middle", "far")


def _one(kind: str) -> tuple[str, dict, str]:
    from ..core import nodegraph  # noqa: F401
    from .presets import preset

    s, out, said = preset(kind), {}, []
    for level in levels_of(s):
        f, how = measure(s, level)
        out[level] = [round(x, 5) for x in (f.wide, f.twig, *f.tint)]
        said.append(f"{level} x{f.wide:.2f} twigs x{f.twig:.2f}, covers {100 * how['cover']:.0f} %, colour off {100 * how['colour']:.1f} %")
    return name_of(s), out, f"{kind}: " + "; ".join(said)


def main() -> None:
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from pathlib import Path

    from .presets import presets

    all_ = list(presets())
    which = [k for k in all_ if not sys.argv[1:] or k in sys.argv[1:]]  # python -m orrunfx.plants.match oak pine: only these
    out = {name_of(s): _kept()[name_of(s)] for s in presets().values() if name_of(s) in _kept()}
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:  # (says so when a worker dies)
        for name, fits, said in pool.map(_one, which):
            out[name] = fits
            sys.stdout.write(said + "\n")
            sys.stdout.flush()
    at = Path(__file__).with_name("data") / "levels.json"
    at.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
