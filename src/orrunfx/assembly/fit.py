# SPDX-License-Identifier: GPL-3.0-or-later
"""The fit check: does the assembly go together as real parts would? It measures the solids, it doesn't trust the settings.

Each pair of neighbouring panels gets its measured gap. Each hinge is swung through its whole range against everything that
stays. What is wrong comes back as findings, each with the part, the place, a sentence and, where there is one clear way
out, a fix (``repair``)."""

from __future__ import annotations

import copy

import numpy as np

from ..fields.model import FieldModel
from . import edit as E
from . import spec as S
from .build import BARREL, LIFT, Build, layers, normals, on_hull, slope_from

CLOSE = 0.0001  # m: a gap this near the set one is right
TOUCH = 0.00005  # m: parts deeper in each other than this are in the way
TURN = 2.5  # deg between two looks at a swing
STRETCH = 0.06  # how far a part's facing may spread two ways at once (a solid angle) before flat metal has to stretch to it


def mm(x: float) -> str:
    return f"{1000.0 * x:.1f} mm"


def _rim(b: Build, key: str, levels=None, step: float = 0.004) -> np.ndarray:
    """Points on a panel's sides at these heights off the hull; by default at the one where its gap is measured: half way
    through, or where sloped sides begin."""
    g, hull, p = b.regions[key], b.hull, b.panels[key]
    pts = np.asarray(p["corners"], float)
    lean, start = np.tan(np.radians(p["slope"])), slope_from(p)
    if levels is None:
        levels = [start if lean else 0.5 * sum(layers(p))]
    out = []
    for i in range(len(pts)):
        a, c = pts[i], pts[(i + 1) % len(pts)]
        n = max(8, int(np.linalg.norm(c - a) / step))
        at = on_hull(hull, a + (np.arange(n) + 0.5)[:, None] / n * (c - a))
        up = normals(hull, at)
        for h in levels:
            x = at + h * up
            x = x - ((x @ g.m[i]) - g.c[i])[:, None] * g.m[i]
            less = lean * max(0.0, start - h)
            x = x - less * g.m[i]
            out.append(x[g.depth(x) > less - 1e-6])
    return np.concatenate(out)


def _faces(b: Build, key: str, step: float = 0.012) -> np.ndarray:
    """Points all over a panel: its sides at both faces, and across them."""
    hull, g, p = b.hull, b.regions[key], b.panels[key]
    outer, inner = layers(p)
    u = np.arange(-g.half[0], g.half[0], step)
    v = np.arange(-g.half[1], g.half[1], step)
    q = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    x = E.drop(hull, g.centre + g.half[2] * g.axes[:, 2] + q @ g.axes[:, :2].T, g.axes[:, 2])
    deep = g.depth(x)
    n = normals(hull, x)
    under = deep > np.tan(np.radians(p["slope"])) * (slope_from(p) - inner)
    return np.concatenate([_rim(b, key, (outer, 0.5 * (outer + inner), inner)), (x + outer * n)[deep > 0], (x + inner * n)[under]])


def domed(b: Build, key: str, n: int = 9) -> tuple[float, np.ndarray]:
    """How far a panel or a rib bends two ways at once, as flat metal can't without stretching: the solid angle its facing
    sweeps over the hull (0 for a flat, rolled or folded part, whatever the size), and where it does so most."""
    g, hull = b.regions[key], b.hull
    u, v = (np.linspace(-0.98 * h, 0.98 * h, n) for h in g.half[:2])
    q = np.stack(np.meshgrid(u, v, indexing="ij"), -1).reshape(-1, 2)
    x = E.drop(hull, g.centre + g.half[2] * g.axes[:, 2] + q @ g.axes[:, :2].T, g.axes[:, 2])
    N, ok = normals(hull, x).reshape(n, n, 3), (g.depth(x) > -0.002).reshape(n, n)
    x = x.reshape(n, n, 3)
    A, B, C, D = N[:-1, :-1], N[1:, :-1], N[1:, 1:], N[:-1, 1:]

    def area(p, q, r):  # of the triangle between three directions, on the unit ball
        return 2.0 * np.arctan2(np.einsum("ijk,ijk->ij", p, np.cross(q, r)), 1.0 + (p * q).sum(-1) + (q * r).sum(-1) + (r * p).sum(-1))

    w = np.abs(area(A, B, C) + area(A, C, D)) * (ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:])
    i, j = divmod(int(np.argmax(w)), n - 1)
    return float(w.sum()), 0.5 * (x[i, j] + x[i + 1, j + 1])


def slope_to_clear(b: Build, key: str, other: str) -> float | None:
    """The least edge slope (whole half degrees) that lets a hinged panel swing past ``other``, alone and, for two doors that
    meet, opened together; None where no slope helps. The inner corner of a thick door swings wide of its outer one."""
    pair = b.panels[other]["hinge"] is not None
    p = b.panels[key]
    at, d, n, _ = b.axis(key)
    way = np.cross(n, d)
    g = b.regions[key]
    far = int(np.argmax(g.m @ way))
    ends = on_hull(b.hull, [p["corners"][far], p["corners"][(far + 1) % len(p["corners"])]])
    wide = float(np.max((ends - at) @ way)) - 0.5 * b.a["gap"]
    room = b.a["gap"] * (0.5 if pair else 1.0)
    (outer, inner), start = layers(p), slope_from(p)
    pivot = outer + LIFT + BARREL
    s = np.linspace(start, inner, 65)[1:]
    past = (wide + room) ** 2 - (pivot - s) ** 2
    if g.m[far] @ way < 0.5 or past.min() <= 0:
        return None
    lean = np.degrees(np.arctan(np.max((wide - np.sqrt(past)) / (start - s))))
    slope = max(p["slope"], np.ceil(2.0 * lean + 0.2) / 2.0)
    if not p["slope"] < slope <= 45.0:
        return None
    a = copy.deepcopy(b.a)
    for k in (key, other) if pair else (key,):
        S.find(a, k)[1]["slope"] = float(slope)
    trial = Build(b.hull, a)
    if any(swings(trial, key, pair=q)["hits"] is not None for q in (("", other) if pair else ("",))):
        return None
    return float(slope)


def _skin(f: FieldModel, cell: float = 0.001) -> np.ndarray:
    """Points on a small solid's surface."""
    from ..unified.bricks import BrickStore
    from ..unified.views import surface

    return f.cached(("fit_points",), lambda: np.asarray(surface(BrickStore.from_field(f, cell, edges=None), 0).P, float))


def _close(a, b, pad: float) -> bool:
    """Whether two regions' round outlines come near each other."""
    return bool(np.linalg.norm(a.centre - b.centre) < np.linalg.norm(a.half) + np.linalg.norm(b.half) + pad)


def crossing(b: Build, k: str, q: str) -> np.ndarray | None:
    """A point of the hull where the outlines of two panels lie over each other, or None."""
    for one, other in ((k, q), (q, k)):
        x = on_hull(b.hull, _rim(b, one))
        d = b.regions[other].depth(x)
        if d.max() > 1e-4:
            return x[np.argmax(d)]
    return None


def _along(b: Build, k: str, q: str) -> bool:
    """Whether some edges of two panels run beside each other: each has a stretch of its outline that faces the other's."""
    try:
        i, j = _facing(b, k, q)
    except S.AssemblyError:
        return False
    g = b.regions[k]
    way = np.cross(g.m[i], normals(b.hull, on_hull(b.hull, g.centre))[0])

    def span(key, e):
        c = np.asarray(b.panels[key]["corners"], float)
        return sorted((c[e] @ way, c[(e + 1) % len(c)] @ way))

    (a0, a1), (b0, b1) = span(k, i), span(q, j)
    return min(a1, b1) - max(a0, b0) > 2.0 * b.a["gap"]


def gaps(b: Build) -> list[dict]:
    """The measured gap of each pair of neighbours: {a, b, gap, ok, at}. Panels that run into each other have a negative one;
    where one lies over the other ("over") it is the room between their faces, and none is needed."""
    out = []
    keys = [k for k, p in b.panels.items() if not p["off"]]
    reach = 3.0 * max(b.a["gap"], 0.001)
    rims = {k: _rim(b, k) for k in keys}
    solid = {k: b.solid(k, drilled=False) for k in keys}
    for i, k in enumerate(keys):
        for q in keys[i + 1:]:
            if not _close(b.regions[k], b.regions[q], reach):
                continue
            (o1, i1), (o2, i2) = layers(b.panels[k]), layers(b.panels[q])
            room = max(i1 - o2, i2 - o1)
            if room > -1e-6 and (at := crossing(b, k, q)) is not None:
                out.append({"a": k, "b": q, "gap": max(room, 0.0), "ok": True, "over": True, "at": at.tolist()})
                continue
            d1, d2 = solid[q].distance(rims[k]), solid[k].distance(rims[q])
            at, d = (rims[k][np.argmin(d1)], d1.min()) if d1.min() <= d2.min() else (rims[q][np.argmin(d2)], d2.min())
            if d > b.a["gap"] + CLOSE and not _along(b, k, q):  # they only meet corner to corner
                continue
            if d <= reach:
                out.append({"a": k, "b": q, "gap": float(d), "ok": bool(abs(d - b.a["gap"]) <= CLOSE), "at": at.tolist()})
    return out


def swings(b: Build, key: str, turn: float = TURN, pair: str | None = None) -> dict:
    """A hinged panel opened to its limit against all that stays: {"clear": deg it opens freely, "hits": the part it meets or
    None, "at"}. The panel it opens together with (``pair``, or the one its hinge names) opens by the same angle."""
    p = b.panels[key]
    pair = p["hinge"]["with"] if pair is None else pair
    if pair and b.panels[pair]["off"]:
        pair = ""
    limit = p["hinge"]["limit"]
    own, leaf = b.hinge(key)
    pts = np.concatenate([_faces(b, key), _skin(own)])
    still: list[tuple[str, FieldModel]] = [(k, b.solid(k)) for k, q in b.panels.items() if k not in (key, pair) and not q["off"]]
    still += [(k, b.solid(k)) for k in b.ribs] + [(key, leaf)]
    for q in b.panels:
        if q != key and b.panels[q]["hinge"] is not None and not b.panels[q]["off"]:
            still += [(q, f) for f in b.hinge(q)[q == pair:]]
    from .build import whole

    bolts = [x for x in b.pieces() if x.kind == "bolt"]
    if bolts:
        still.append(("bolts", whole("bolts", bolts)))
    boxes = [(k, f, *f.bounds()) for k, f in still]
    along = [(pair, f, *f.bounds()) for f in (b.solid(pair), b.hinge(pair)[0])] if pair else []
    angles = np.unique(np.concatenate([np.arange(0.0, min(5.0, limit), 0.5), np.arange(0.0, limit, turn), [limit]]))
    clear = 0.0
    for deg in angles:
        M = b.swing(key, float(deg))
        x = pts @ M[:3, :3].T + M[:3, 3]
        y = x
        if pair:  # as the other door sees it, itself turned
            Q = np.linalg.inv(b.swing(pair, min(float(deg), b.panels[pair]["hinge"]["limit"])))
            y = x @ Q[:3, :3].T + Q[:3, 3]
        for i, (k, f, lo, hi) in enumerate(boxes + along):
            z = y if i >= len(boxes) else x
            on = np.all((z > lo - 0.001) & (z < hi + 0.001), 1)
            near = z[on]
            if not len(near):
                continue
            d = f.distance(near)
            if d.min() < -TOUCH:
                at = x[on][np.argmin(d)]
                if k == "bolts":
                    k = min(b.held, key=lambda h: float(np.linalg.norm(b.held[h]["at"] - at)))
                return {"clear": clear, "hits": k, "deg": float(deg), "at": at.tolist()}
        clear = float(deg)
    return {"clear": float(limit), "hits": None, "deg": float(limit), "at": None}


def check(b: Build, swing: bool = True) -> dict:
    """{"gaps": every measured pair, "swings": each hinge's, "findings": what is wrong}. A finding: {kind, part, text, at,
    fix} with ``fix`` the words on its button, or "" when a person has to choose. ``warning``: it may be meant."""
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
        if not h["ribs"] and not h["under"]:
            say("no rib", x["id"], f"A bolt in {name(h['panel'])} reaches nothing behind it", h["at"], "Move it to the rib" if b.ribs else "Remove it")
            continue
        if h["edge"] < 1.3 * d:
            say("near edge", x["id"], f"A bolt sits {mm(h['edge'])} from the edge of {name(h['panel'])}; it needs {mm(1.3 * d)}", h["at"], "Move it in")
        if x["length"] > 0:
            top = layers(b.panels[h["panel"]])[0]
            need = (min(top - b.tops[r] for r in h["ribs"]) if h["ribs"] else max(top - layers(b.panels[q])[0] for q in h["under"])) + d - (x["sink"] if x["head"] != "countersunk" else 0.0)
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
        if p["hinge"] is None and not by_panel[k] and not any(k in h["under"] for h in b.held.values()):
            say("not held", k, f"Nothing holds {name(k)}", mid, "Bolt it on")
        deep = max((S.sink_depth(x) for x in by_panel[k]), default=0.0)
        if deep > p["t"]:
            say("thin", k, f"{name(k)} is {mm(p['t'])} thick; its bolt heads need {mm(deep)}", mid, "Use smaller bolts")
        for r in b.ribs:
            low = layers(p)[1] - b.tops[r]
            over = b.regions[r].depth(np.array([b.held[x["id"]]["foot"] for x in by_panel[k] if not b.held[x["id"]]["under"]]).reshape(-1, 3))
            if np.any(over > 0) and low > 0.0005:
                say("off rib", k, f"{name(k)} stands {mm(low)} off {name(r)}: a thicker panel sits on the same rib", mid,
                    "Match the thickness" if p["side"] == "in" else "", other=r)
                break
    for k, p in (*b.panels.items(), *b.ribs.items()):
        if p["formed"] or p.get("off"):
            continue
        bent, where = domed(b, k)
        if bent > STRETCH:
            say("bent", k, f"{name(k)} bends two ways at once: flat metal would have to stretch. Lay it where the base shape is flat or curves one way, or keep it as a formed part",
                where, "Keep it as a formed part", warning=True)
    turned = {}
    for k, p in b.panels.items():
        if p["hinge"] is None or p["off"] or not swing:
            continue
        s = turned[k] = swings(b, k)
        if s["hits"] is not None:
            twin = next((f["slope"] for f in found if f["kind"] == "slope" and (f["part"], f["other"]) == (s["hits"], k)), None)
            slope = twin if twin is not None or s["hits"] not in b.panels or s["hits"] == k else slope_to_clear(b, k, s["hits"])
            if slope is not None:
                q = s["hits"]
                both = b.panels[q]["hinge"] is not None
                say("slope", k, f"{name(k)} hits {name(q)} at {s['deg']:.0f}°: its thick edge needs a slope to swing past", s["at"],
                    f"Slope {'both' if both else 'its'} edges by {slope:g}°", other=q if both else "", slope=slope)
                continue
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
    elif kind == "slope":
        for q in filter(None, (k, f["other"])):
            b.panels[q]["slope"] = max(b.panels[q]["slope"], f["slope"])
    elif kind == "bent":
        S.find(a, k)[1]["formed"] = True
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
        todo = next((t for s in (False, True) if (t := [f for f in check(b, swing=s)["findings"] if f["fix"] and not f.get("warning")])), None)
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
