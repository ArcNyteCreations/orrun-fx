# SPDX-License-Identifier: GPL-3.0-or-later
"""The fit check: does the assembly go together as real parts would? It measures the solids, it doesn't trust the settings.

Each pair of neighbouring panels gets its measured gap. Each hinge is swung through its whole range against everything that
stays. What is wrong comes back as findings, each with the part, the place, a sentence and, where there is one clear way
out, a fix (``repair``)."""

from __future__ import annotations

import numpy as np

from ..fields.model import FieldModel
from . import edit as E
from . import spec as S
from .build import Build, layers, normals, on_hull

CLOSE = 0.0001  # m: a gap this near the set one is right
TOUCH = 0.00005  # m: parts deeper in each other than this are in the way
TURN = 2.5  # deg between two looks at a swing


def mm(x: float) -> str:
    return f"{1000.0 * x:.1f} mm"


def _rim(b: Build, key: str, step: float = 0.004) -> np.ndarray:
    """Points on a panel's sides, half way through its thickness."""
    g, hull = b.regions[key], b.hull
    pts = np.asarray(b.panels[key]["corners"], float)
    outer, inner = layers(b.panels[key])
    out = []
    for i in range(len(pts)):
        a, c = pts[i], pts[(i + 1) % len(pts)]
        n = max(8, int(np.linalg.norm(c - a) / step))
        x = on_hull(hull, a + (np.arange(n) + 0.5)[:, None] / n * (c - a))
        x = x + 0.5 * (outer + inner) * normals(hull, x)
        x = x - ((x @ g.m[i]) - g.c[i])[:, None] * g.m[i]
        out.append(x[g.depth(x) > -1e-6])
    return np.concatenate(out)


def _faces(b: Build, key: str, step: float = 0.012) -> np.ndarray:
    """Points all over a panel: its sides at both faces, and across them."""
    rim, hull, g = _rim(b, key), b.hull, b.regions[key]
    outer, inner = layers(b.panels[key])
    n = normals(hull, on_hull(hull, rim))
    mid = 0.5 * (outer + inner)
    sides = [rim + (d - mid) * n for d in (outer, mid, inner)]
    u = np.arange(-g.half[0], g.half[0], step)
    v = np.arange(-g.half[1], g.half[1], step)
    q = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    x = E.drop(hull, g.centre + g.half[2] * g.axes[:, 2] + q @ g.axes[:, :2].T, g.axes[:, 2])
    x = x[g.depth(x) > 0]
    n = normals(hull, x)
    return np.concatenate([*sides, x + outer * n, x + inner * n])


def _skin(f: FieldModel, cell: float = 0.001) -> np.ndarray:
    """Points on a small solid's surface."""
    from ..unified.bricks import BrickStore
    from ..unified.views import surface

    return f.cached(("fit_points",), lambda: np.asarray(surface(BrickStore.from_field(f, cell, edges=None), 0).P, float))


def _close(a, b, pad: float) -> bool:
    """Whether two regions' round outlines come near each other."""
    return bool(np.linalg.norm(a.centre - b.centre) < np.linalg.norm(a.half) + np.linalg.norm(b.half) + pad)


def gaps(b: Build) -> list[dict]:
    """The measured gap of each pair of neighbours: {a, b, gap, ok, at}. Overlapping panels have a negative one."""
    out = []
    keys = [k for k, p in b.panels.items() if not p["off"]]
    reach = 3.0 * max(b.a["gap"], 0.001)
    rims = {k: _rim(b, k) for k in keys}
    solid = {k: b.solid(k, drilled=False) for k in keys}
    for i, k in enumerate(keys):
        for q in keys[i + 1:]:
            if not _close(b.regions[k], b.regions[q], reach):
                continue
            d1, d2 = solid[q].distance(rims[k]), solid[k].distance(rims[q])
            at, d = (rims[k][np.argmin(d1)], d1.min()) if d1.min() <= d2.min() else (rims[q][np.argmin(d2)], d2.min())
            if d <= reach:
                out.append({"a": k, "b": q, "gap": float(d), "ok": bool(abs(d - b.a["gap"]) <= CLOSE), "at": at.tolist()})
    return out


def swings(b: Build, key: str, turn: float = TURN) -> dict:
    """A hinged panel opened to its limit against all that stays: {"clear": deg it opens freely, "hits": the part it meets or
    None, "at"}."""
    p = b.panels[key]
    limit = p["hinge"]["limit"]
    own, leaf = b.hinge(key)
    pts = np.concatenate([_faces(b, key), _skin(own)])
    still: list[tuple[str, FieldModel]] = [(k, b.solid(k)) for k, q in b.panels.items() if k != key and not q["off"]]
    still += [(k, b.solid(k)) for k in b.ribs] + [(key, leaf)]
    for q in b.panels:
        if q != key and b.panels[q]["hinge"] is not None and not b.panels[q]["off"]:
            still += [(q, f) for f in b.hinge(q)]
    from .build import whole

    bolts = [x for x in b.pieces() if x.kind == "bolt"]
    if bolts:
        still.append(("bolts", whole("bolts", bolts)))
    boxes = [(k, f, *f.bounds()) for k, f in still]
    angles = np.unique(np.concatenate([np.arange(0.0, min(5.0, limit), 0.5), np.arange(0.0, limit, turn), [limit]]))
    clear = 0.0
    for deg in angles:
        M = b.swing(key, float(deg))
        x = pts @ M[:3, :3].T + M[:3, 3]
        for k, f, lo, hi in boxes:
            near = x[np.all((x > lo - 0.001) & (x < hi + 0.001), 1)]
            if not len(near):
                continue
            d = f.distance(near)
            if d.min() < -TOUCH:
                at = near[np.argmin(d)]
                if k == "bolts":
                    k = min(b.held, key=lambda h: float(np.linalg.norm(b.held[h]["at"] - at)))
                return {"clear": clear, "hits": k, "deg": float(deg), "at": at.tolist()}
        clear = float(deg)
    return {"clear": float(limit), "hits": None, "deg": float(limit), "at": None}


def check(b: Build, swing: bool = True) -> dict:
    """{"gaps": every measured pair, "swings": each hinge's, "findings": what is wrong}. A finding: {kind, part, text, at,
    fix} with ``fix`` the words on its button, or "" when a person has to choose."""
    a, found = b.a, []

    def say(kind, part, text, at, fix="", **more):
        found.append({"kind": kind, "part": part, "text": text, "at": np.asarray(at, float).tolist(), "fix": fix, **more})

    def name(k):
        return S.label(a, k)

    pairs = gaps(b)
    for g in pairs:
        if g["ok"]:
            continue
        if g["gap"] < 0:
            say("overlap", g["b"], f"{name(g['a'])} and {name(g['b'])} overlap by {mm(-g['gap'])}", g["at"], "Set the gap", other=g["a"])
        else:
            word = "only " if g["gap"] < a["gap"] else ""
            say("gap", g["b"], f"{name(g['a'])} and {name(g['b'])} are {word}{mm(g['gap'])} apart; the gap is {mm(a['gap'])}", g["at"], "Set the gap",
                other=g["a"])
    by_panel: dict[str, list] = {k: [] for k in b.panels}
    for x in a["bolts"]:
        h = b.held[x["id"]]
        d = 0.001 * S.SIZES[x["size"]].d
        if h["panel"] is None:
            say("loose bolt", x["id"], "A bolt goes through no panel", h["at"], "Remove it")
            continue
        by_panel[h["panel"]].append(x)
        if not h["ribs"]:
            say("no rib", x["id"], f"A bolt in {name(h['panel'])} reaches nothing behind it", h["at"], "Move it to the rib" if b.ribs else "Remove it")
            continue
        if h["edge"] < 1.3 * d:
            say("near edge", x["id"], f"A bolt sits {mm(h['edge'])} from the edge of {name(h['panel'])}; it needs {mm(1.3 * d)}", h["at"], "Move it in")
        if x["length"] > 0:
            top = layers(b.panels[h["panel"]])[0]
            need = min(top - b.tops[r] for r in h["ribs"]) + d - (x["sink"] if x["head"] != "countersunk" else 0.0)
            if x["length"] < need:
                say("short", x["id"], f"A {mm(x['length'])} bolt in {name(h['panel'])} is too short: it needs {mm(need)}", h["at"], "Set its length by itself")
    at = np.array([b.held[x["id"]]["at"] for x in a["bolts"]]).reshape(-1, 3)
    for i, x in enumerate(a["bolts"]):
        w = 0.001 * max(S.SIZES[x["size"]].sunk[0], S.SIZES[x["size"]].hexagon[0])
        for j in np.nonzero(np.linalg.norm(at[i + 1:] - at[i], axis=1) < w)[0]:
            say("crowded", a["bolts"][i + 1 + j]["id"], "Two bolts are in each other's way", at[i], "Remove one")
    for k, p in b.panels.items():
        if p["off"]:
            continue
        mid = on_hull(b.hull, np.mean(p["corners"], 0))[0]
        if p["hinge"] is None and not by_panel[k]:
            say("not held", k, f"Nothing holds {name(k)}", mid, "Bolt it on")
        deep = max((S.sink_depth(x) for x in by_panel[k]), default=0.0)
        if deep > p["t"]:
            say("thin", k, f"{name(k)} is {mm(p['t'])} thick; its bolt heads need {mm(deep)}", mid, "Use smaller bolts")
        for r in b.ribs:
            low = layers(p)[1] - b.tops[r]
            over = b.regions[r].depth(np.array([b.held[x["id"]]["at"] for x in by_panel[k]]).reshape(-1, 3))
            if np.any(over > 0) and low > 0.0005:
                say("off rib", k, f"{name(k)} stands {mm(low)} off {name(r)}: a thicker panel sits on the same rib", mid, "Match the thickness", other=r)
                break
    turned = {}
    for k, p in b.panels.items():
        if p["hinge"] is None or p["off"] or not swing:
            continue
        s = turned[k] = swings(b, k)
        if s["hits"] is not None:
            what = "its own hinge" if s["hits"] == k else name(s["hits"])
            say("swing", k, f"{name(k)} hits {what} at {s['deg']:.0f}°", s["at"], f"Stop it at {s['clear']:.0f}°" if s["clear"] >= 1 else "", limit=s["clear"])
    return {"gaps": pairs, "swings": turned, "findings": found}


def _facing(b: Build, key: str, other: str) -> tuple[int, int]:
    """The edges of two neighbours that face each other."""
    A, B = b.regions[key], b.regions[other]
    pa, pb = (np.asarray(b.panels[k]["corners"], float) for k in (key, other))
    best = (np.inf, 0, 0)
    for i in range(len(pa)):
        for j in range(len(pb)):
            if A.m[i] @ B.m[j] > -0.7:
                continue
            u, w = 0.5 * (pa[i] + pa[(i + 1) % len(pa)]), 0.5 * (pb[j] + pb[(j + 1) % len(pb)])
            d = abs((u - w) @ B.m[j]) + 0.05 * np.linalg.norm(u - w)
            best = min(best, (d, i, j))
    if not np.isfinite(best[0]):
        raise S.AssemblyError("those two panels have no edges that face each other: move one by hand")
    return best[1], best[2]


def repair(b: Build, f: dict) -> None:
    """Put one finding right, in the assembly's data."""
    a, k = b.a, f["part"]
    kind = f["kind"]
    if kind in ("gap", "overlap"):
        i, j = _facing(b, k, f["other"])
        E.align(b, k, i, *E.plane(b, f["other"], j))
    elif kind == "not held":
        try:
            E.ring(b, k)
        except S.AssemblyError:  # nothing behind it yet: its ribs too
            E.ribs_behind(b, [k])
            E.ring(Build(b.hull, a), k)
    elif kind == "swing":
        p = b.panels[k]
        p["hinge"]["limit"] = max(1.0, float(f["limit"]))
        p["open"] = min(p["open"], p["hinge"]["limit"])
    elif kind == "off rib":
        p = b.panels[k]
        p["t"] = round(p["t"] + layers(p)[1] - b.tops[f["other"]] - 0.0001, 6)
    elif kind == "thin":
        t = b.panels[k]["t"]
        fits = [s for s in S.SIZES if S.sink_depth({"size": s, "head": "countersunk"}) <= t]
        if not fits:
            b.panels[k]["t"] = round(S.sink_depth({"size": "M3", "head": "countersunk"}) + 0.0005, 4)
            fits = ["M3"]
        for x in a["bolts"]:
            if b.held[x["id"]]["panel"] == k and S.sink_depth(x) > t:
                x["size"] = fits[-1] if x["head"] == "countersunk" else x["size"]
                x["sink"] = min(x["sink"], 0.5 * t)
    elif kind in ("loose bolt", "crowded") or (kind == "no rib" and not b.ribs):
        E.remove(a, k)
    elif kind == "short":
        S.find(a, k)[1]["length"] = 0.0
    elif kind == "near edge":
        _, x = S.find(a, k)
        g = b.regions[b.held[k]["panel"]]
        e = 2.0 * 0.001 * S.SIZES[x["size"]].d
        at = on_hull(b.hull, x["at"])[0]
        on = [(m, m * (c - e)) for m, c in zip(g.m, g.c, strict=True) if c - at @ m < e]
        x["at"] = E.onto(b.hull, at, on).tolist()
    elif kind == "no rib":
        _, x = S.find(a, k)
        at, g = on_hull(b.hull, x["at"])[0], b.regions[b.held[k]["panel"]]
        e = 2.0 * 0.001 * S.SIZES[x["size"]].d
        spots = []
        for r, rib in b.ribs.items():  # the nearest place on each rib's middle line that is under this panel
            u, w = np.asarray(rib["a"], float), np.asarray(rib["b"], float)
            line = on_hull(b.hull, u + np.linspace(0.02, 0.98, 97)[:, None] * (w - u))
            spots += [q for q, ok in zip(line, (g.depth(line) > e) & (b.regions[r].depth(line) > 0), strict=True) if ok]
        if spots:
            x["at"] = min(spots, key=lambda q: float(np.linalg.norm(q - at))).tolist()
        else:
            E.remove(a, k)
    else:
        raise S.AssemblyError(f"no fix for {kind!r}")


def repair_all(hull: FieldModel, a: dict, rounds: int = 6) -> tuple[dict, list[dict]]:
    """Fix all that has a fix, looking again after each round. Returns the assembly and what is left."""
    import copy

    a = S.check(copy.deepcopy(a))
    for _ in range(rounds):
        b = Build(hull, a)
        todo = [f for f in check(b, swing=False)["findings"] if f["fix"]] or [f for f in check(b)["findings"] if f["fix"]]
        if not todo:
            break
        done = set()
        for f in todo:
            if f["part"] in done or f.get("other") in done:
                continue  # its part has moved: seen again next round
            try:
                repair(Build(hull, a), f)
            except S.AssemblyError:
                continue
            done.add(f["part"])
        if not done:
            break
        a = S.check(a)
    return a, check(Build(hull, a))["findings"]


__all__ = ["check", "gaps", "repair", "repair_all", "swings"]
