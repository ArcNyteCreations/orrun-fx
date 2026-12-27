# SPDX-License-Identifier: GPL-3.0-or-later
"""Sewn clothes and plate armor on one person (docs/ARMOR.md "Over sewn clothes").

A gambeson, mail or a tabard hangs loose, centimetres off the body, where plates strapped over it would press it flat. The cloth is not
simulated against them; instead it is drawn pressed in under every plate it lies beneath, fading out beside it, at each frame from
where both are then. A scarf or a cloak goes over the breastplate, lifted off it the same way, and under the pauldrons, though a scarf
lies on their edges beside the neck."""

from __future__ import annotations

import logging

import numpy as np

from .plates import normals, unit

log = logging.getLogger(__name__)

REACH = 0.12  # [m] cloth standing out through a plate by more than this is not what the plate lies on
SUNK = 0.045  # [m] and what goes over the plates is lifted off them from no deeper than this
LAYER = 0.004  # [m] between one layer of clothes under a plate and the next
AIR = 0.002  # [m] between a plate and the cloth
FADE = 0.86  # how much of the press is left one point farther from the plate
QUICK = 0.5  # the same for a scarf, or it would come down off the neck
LAP = 0.03  # [m] how far a scarf lies over the edge of a pauldron before it goes under
BESIDE = 0.12  # [m] and that is only this near to the middle of the neck
BULGE = 0.04  # [m] an inner layer that comes out through the next one by no more than this is put back
ROUNDS = 5
ARM = (" shoulder", " upper arm", " elbow", " forearm", " cuff", " wrist", " hand", " glove", " thumb", " index", " middle", " ring", " pinky")
LEG = (" thigh", " knee", " shin", " ankle", " foot", " toes", " toe", " sole")


def goes_over(garment) -> bool:
    """Is it worn over plate armor? Capes, cloaks and scarves are; all else is padding under it."""
    return garment.name.endswith("_scarf") or any(p.name in ("cloak", "cape") and p.material not in ("mail", "mail_light") for p in garment.panels)


def sheets(armor, entries: dict, name: str) -> tuple[np.ndarray, ...]:
    """Where the middles of ``name``'s stiff plates are in the drawn ``entries``: (points, normals facing out, half the thickness, which
    plate group each is of, by its place in ``groups_of``, how far it is to the plate's edge). Each
    plate's place is read off its drawn points, so a baked frame does as well as a simulated one."""
    xs, ns, ts, gs, ds = [], [], [], [], []
    number = {g: k for k, g in enumerate(groups_of(armor))}
    for piece in armor.pieces:
        e = entries.get(f"{name}.{piece}")
        if e is None or len(e["points"]) != len(armor.rest[piece]):
            continue
        now, rest, which = np.asarray(e["points"], float), np.asarray(armor.rest[piece], float), armor._which[piece]
        for i in np.unique(which):
            p = armor.plates[i]
            if p.weights is not None or not len(p.solid.skin):
                continue
            at = np.flatnonzero(which == i)
            at = at[:: max(len(at) // 200, 1)]
            a, b = rest[at].mean(0), now[at].mean(0)
            u, _s, vt = np.linalg.svd((rest[at] - a).T @ (now[at] - b))
            r = (u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt).T
            xs.append((p.solid.skin - a) @ r.T + b)
            ns.append(p.solid.normal @ r.T)
            ts.append(np.full(len(p.solid.skin), 0.5 * armor.settings["pieces"][piece]["thickness"] * armor.scale))
            gs.append(np.full(len(p.solid.skin), number[p.group]))
            ds.append(p.solid.deep)
    if not xs:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int), np.zeros(0)
    return np.concatenate(xs), np.concatenate(ns), np.concatenate(ts), np.concatenate(gs), np.concatenate(ds)


def groups_of(armor) -> list[str]:
    return sorted({p.group for p in armor.plates})


def limbs(points: np.ndarray, body, sleeves: list[np.ndarray]) -> np.ndarray:
    """Which part of the ``body`` (``wardrobe._body``) cloth sewn on it at rest lies round, per point: 0 the trunk and head, 1 and 2 the
    left and right arm, 3 and 4 the legs. ``sleeves``: the points of each sleeve's pattern piece, which hang nearer the hip in places."""
    from scipy.spatial import KDTree

    i = KDTree(body.skin).query(points)[1]
    side = (body.side[i] < 0).astype(int)
    out = np.where(body.arm[i] > 0.6, 1 + side, 0)
    out = np.where((out == 0) & (body.down_leg[i] > 0.12), 3 + side, out)
    for at in sleeves:
        out[at] = 1 + int(side[at].mean() > 0.5)
    return out


def answers(group: str, limb: int) -> bool:
    """Does cloth round ``limb`` lie under or over plates of ``group``? A sleeve beside the breastplate has nothing to do with it."""
    arm, leg = group.endswith(ARM), group.endswith(LEG)
    if group.endswith(" shoulder"):
        return limb in (0, 1 + (group[0] == "r"))
    if arm or leg:
        return limb == (1 if arm else 3) + (group[0] == "r")
    return limb == 0 or (limb >= 3 and group not in ("head", "neck", "mantle"))


def lay(points: np.ndarray, tris: np.ndarray, plates: tuple, up: np.ndarray, gap: float = 0.0, limb: np.ndarray | None = None, known: dict | None = None,
        fade: float = FADE, outer: list | None = None) -> np.ndarray:
    """Cloth ``points`` pressed in under the plates, at least ``gap`` metres clear of their surface. ``up``: per plate group +1 where the
    cloth goes over it, -1 where it goes under, 2 where it goes over the edge and under the rest. ``limb`` (``limbs``) and ``known`` ({limb: the groups it answers to}) keep a sleeve from
    the plates beside it. ``outer``: layers over this one (``sheet_of``) to stay beneath where either was moved."""
    from scipy.spatial import KDTree

    from .armory import _neighbours

    q, n, half, group, deep = plates
    x0 = np.asarray(points, float)
    jobs = []  # (cloth points, plate points, their tree, +1 over or -1 under)
    for part in known if limb is not None and known is not None else (None,):
        mine = np.arange(len(x0)) if part is None else np.flatnonzero(limb == part)
        for how in (1.0, -1.0, 2.0):
            on = np.flatnonzero((up[group] == how) & (True if part is None or known is None else np.isin(group, known[part])))
            if not len(mine) or not len(on):
                continue
            tree = KDTree(q[on])
            edge = np.full(len(mine), how > 0)
            if how == 2.0:  # beside the neck, which it goes round
                edge = (deep[on[tree.query(x0[mine])[1]]] < LAP) & (np.linalg.norm(x0[mine, :2] - x0[:, :2].mean(0), axis=1) < BESIDE)
            for way, some in ((1.0, mine[edge]), (-1.0, mine[~edge])):
                if len(some):
                    jobs.append((some, q[on], n[on], half[on] + AIR + gap + (LAYER if how == 2.0 and way < 0 else 0.0), tree, way, SUNK if way > 0 else REACH))
    for cloth, facing, moved_by, part in outer or ():
        for k in np.unique(part):
            on, mine = np.flatnonzero((part == k) & (moved_by > 0.001)), np.arange(len(x0)) if limb is None else np.flatnonzero(limb == k)
            if len(mine) and len(on):
                jobs.append((mine, cloth[on], facing[on], np.full(len(on), LAYER), KDTree(cloth[on]), -1.0, BULGE))
    by, fixed, mean = np.zeros_like(x0), np.zeros(len(x0), bool), None
    for _ in range(ROUNDS):
        moved = False
        for mine, a, facing, clear, tree, way, reach in jobs:
            far, i = tree.query(x0[mine] + by[mine], distance_upper_bound=reach)
            near = np.isfinite(far)
            at, i = mine[near], i[near]
            v = x0[at] + by[at] - a[i]
            high = np.einsum("ij,ij->i", v, facing[i])
            side = np.linalg.norm(v - high[:, None] * facing[i], axis=1)
            short = clear[i] - way * high  # how far it still has to go
            move = (short > 1e-5) & (side < 0.004 + 0.6 * np.abs(high))  # beside a rim nothing presses
            by[at[move]] += way * short[move, None] * facing[i[move]]
            fixed[at[move]] = True
            moved |= bool(move.any())
        if not moved:
            break
        mean = _neighbours(tris, len(x0)) if mean is None else mean
        want = by.copy()
        for _k in range(14):
            by = np.where(fixed[:, None], want, fade * (mean @ by))
    return x0 + by


def sheet_of(points: np.ndarray, tris: np.ndarray, by: np.ndarray, limb: np.ndarray, body) -> tuple:
    """A laid layer for the next one in to stay beneath: (points close together, normals away from the body, how far each was moved,
    its limb)."""
    from scipy.spatial import KDTree

    x, t = np.asarray(points, float), np.asarray(tris)
    n = normals(x, t)
    n = n * np.sign(np.einsum("ij,ij->i", n, x - body[KDTree(body).query(x)[1]]).mean() or 1.0)
    w = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)], float) / 4.0
    far = np.linalg.norm(by, axis=1)
    part = limb[t][:, np.argmax(w, 1)].ravel()
    return (np.einsum("wk,tkd->twd", w, x[t]).reshape(-1, 3), unit(np.einsum("wk,tkd->twd", w, n[t]).reshape(-1, 3)), (far[t] @ w.T).ravel(), part)


def sewn_at(r: dict, garment, name: str, entry: dict) -> np.ndarray | None:
    """Where a piece hangs round the person at rest, in metres from their own place: as it was fitted, or, for one sewn in the shot
    itself, where its panels start. None for a buckle and for panels that are not sewn yet."""
    from ..cloth.worn import _points
    from ..core.cloth_view import garment_mesh

    kept = (r["fit"].get("rest") or {}).get(name)
    if kept is not None:
        return _points(kept) if "points" in kept else None
    if garment is None or not entry.get("simulated", True):
        return None
    start = garment_mesh(garment)
    return None if start is None else np.asarray(start.positions, float) - np.asarray(r["at"], float)


def together(scene, characters: dict, cloth: dict) -> None:
    """Press what each armored person wears sewn in under their plates, in a frame's drawn ``cloth`` (``core.cloth_view`` entries, changed
    in place). A cloak or scarf alone was simulated resting on the plates and stays as it is. ``characters``: ``core.character_view``'s,
    with the plates in "outfit". Cloth stays as simulated where the person's files are gone: a bake still plays without them."""
    from ..cloth.worn import over_armor

    for r in getattr(scene, "outfits", None) or []:
        c = next((c for c in scene.characters if c.name == r["character"]), None)
        drawn = characters.get(r["character"]) or {}
        if c is None or not c.armor or over_armor(scene, r) or not any(e.get("kind") == "armor" for e in (drawn.get("outfit") or {}).values()):
            continue
        try:
            _press(scene, r, c, drawn, cloth)
        except (OSError, ValueError) as err:
            log.warning("the clothes of %r are drawn as simulated, not under the plates: %s", c.name, err)


def _press(scene, r: dict, c, drawn: dict, cloth: dict) -> None:
    from pathlib import Path

    from ..core.cloth_view import trims
    from . import armory
    from .wardrobe import _body

    armor = armory.make(c.package, c.armor, c.outfit)
    plates = sheets(armor, drawn["outfit"], c.name)
    if not len(plates[0]):
        return
    groups = groups_of(armor)
    known = {k: np.array([i for i, g in enumerate(groups) if answers(g, k)], int) for k in range(5)}
    under = np.full(len(groups), -1.0)
    cloak = np.array([-1.0 if g.endswith(" shoulder") else 1.0 for g in groups])
    scarf = np.where(np.array(groups) == "head", 0.0, np.where(cloak < 0, 2.0, cloak))  # it ends inside the helm
    mine = {g.name: g for g in scene.garments if g.name in r["pieces"]}
    beneath = sorted((g for g in mine.values() if not goes_over(g)), key=lambda g: -g.layer)
    deep = {g.name: LAYER * (k + 1) for k, g in enumerate(beneath)}
    body = _body(str(c.package), Path(c.package).stat().st_mtime_ns)
    skin = np.asarray(drawn["mesh"]["points"], float) if drawn.get("mesh") else None
    laid: list = []
    inside = {g.name for g in beneath}
    for name in [*(n for n in r["pieces"] if n not in inside), *(g.name for g in beneath)]:  # from the outside in
        e, garment = cloth.get(name), mine.get(name)
        rest = None if e is None else sewn_at(r, garment, name, e)
        if e is None or rest is None:
            continue
        own = len(rest)
        if len(e["points"]) == 2 * own:  # cloth that can tear carries its spare points after its own
            rest = np.concatenate([rest, rest])
        if len(rest) != len(e["points"]):
            continue
        tris = np.asarray(e["triangles"])
        sleeves = [np.unique(tris[ids]) for what, _fabric, ids in e["panels"] if "sleeve" in what and len(ids)]
        limb = limbs(rest, body, sleeves)
        if garment is not None and goes_over(garment):
            is_scarf = name.endswith("_scarf")
            x = lay(e["points"], tris, plates, scarf if is_scarf else cloak, 0.002, limb, known, QUICK if is_scarf else FADE)
        else:
            x = lay(e["points"], tris, plates, under, deep.get(name, 0.0), limb, known, outer=laid)
        if skin is not None:
            laid.append(sheet_of(x, tris, x - e["points"], limb, skin))
        e["points"] = x.astype(np.float32)
        if garment is not None and (e.get("stitches") or e.get("fasteners")):
            e["stitches"], e["fasteners"] = trims(garment, x[:own])  # buttons and thread go in with the cloth


__all__ = ["goes_over", "lay", "sheets", "together"]
