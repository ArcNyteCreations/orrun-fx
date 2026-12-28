# SPDX-License-Identifier: GPL-3.0-or-later
"""Tops, skirts and cloaks with real construction: open fronts, several layers, collars that fold over, cuffs, pockets, pleats,
hoods on cloaks. ``cloth/outfit.py`` measures the body and drafts the plain blocks; this cuts them into what a tailor would sew.

Everything starts laid out round the body without touching anything and is drawn together by its seams, all layers at once: a coat's
sleeve starts as a tube round the shirt's, so what is under stays under.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..scene.scene import Attachment, Fastener, Garment, Panel, Seam, Tack
from . import materials as mats
from . import outfit as O
from .pattern import build_garment, place

BUTTON_RES = 0.03  # a buttoned front is meshed at least this finely, or the line its buttons sit on is lost [m]
LAP = 0.02  # a buttoned front reaches this far past the middle [m]
TATTER = 0.09  # how wide a tatter of a torn hem is, about [m]
AJAR = 0.012  # an open front's edges start this far either side of it
COLLAR = 5.0  # how many times stiffer than its fabric a collar is, as it is sewn double with interfacing between
EASE = 1.08  # how much more than the waist a pleated skirt is cut: the outer folds run round a wider circle than the waist
PLY = 0.0035  # from one ply of a pleat to the next at the waist [m]
SCARF = 0.22  # [m] a scarf's height on its slant, for someone 1.75 m tall
SCARF_ROUND = 1.35  # how far round it is, over the neck
PINNED = 60.0  # [N/m] how hard each pin of a thrown-back cloak's neckband holds
OVER = 0.02  # [m] how much further round a top is than the one under it, at least
HELD = 0.02  # [m] how much wider a piece is cut that a closer one over it, or its own padding, keeps from sliding round to where it is needed
SLOPE = 0.45  # how much lower collars lie at the throat than at the back of the neck, along the way between
GATHER = 1.25  # a sleeve's hem over the cuff it is gathered into
PLIES = (PLY, 0.004, 0.0045, 0.003)  # the one that keeps the plies furthest apart is used


def tailored(o: O.Outfit) -> bool:
    """Whether an outfit's tops need this module (one plain top is cut as it always was)."""
    tops = [p for p in o.pieces if p.kind == "top"]
    return len(tops) > 1 or any(
        p.opening != "none" or p.sides == "open" or p.cuffs != "none" or p.pockets or p.collar == "shirt" for p in tops
    )


def _front(b: O.Block, p: O.Piece, u0: float, depth: float, v_split: float | None, sign: float) -> tuple[list, list[str]]:
    """Half a front, from ``u0`` past (negative) or short of the middle out to the side, and its edges' names."""
    neck = [(u, v) for u, v in O._neck(b.neck_half, b.h, depth, p.neckline) if u > max(u0, 0.0) + 0.004]
    low = b.h - depth
    if u0 > 0:  # the neckline where the open front cuts it
        full = np.array([(b.neck_half, b.h), *O._neck(b.neck_half, b.h, depth, p.neckline)])
        low = float(np.interp(u0, full[::-1, 0], full[::-1, 1]))
        inner = [(u0, low)]
    else:
        inner = [(0.0, low), (u0, low)] if u0 < 0 else [(0.0, low)]
    pts = [(u0, 0.0), *b.seam(1)[0], b.tip, (b.neck_half, b.h), *neck, *inner]
    names = ["hem", *b.seam(1)[1], "arm", "shoulder", *[f"neck{i}" for i in range(len(neck) + 1)]]
    if u0 < 0:
        names.append("lap")
    if v_split is not None and 0.03 < v_split < low - 0.03:
        pts.append((u0, v_split))
        names += ["centre", "centre_low"]
    else:
        names.append("centre")
    return [(sign * u, v) for u, v in pts], names


def _lengths(outline, names: list[str]) -> list[tuple[int, float]]:
    pts = np.asarray(outline, float)
    return [(i, float(np.linalg.norm(pts[(i + 1) % len(pts)] - pts[i]))) for i, n in enumerate(names) if n.startswith("neck")]


def _tabard(b: O.Block, p: O.Piece, f: O.Frame, depth: float) -> tuple[list, list[str]]:
    """A front or back that hangs from the shoulders with open sides."""
    w = b.neck_half + 0.03 * b.scale  # a narrow one: a strip down the front that leaves the sides of what is under it to be seen
    if p.fit != "fitted":
        w = max(b.neck_half + 0.05, 0.85 * f.torso[0])  # inside the shoulders: past them it lies on the arms and hides them
    neck = O._neck(b.neck_half, b.h, depth, p.neckline)
    pts = [(-w - b.fh, 0.0), (w + b.fh, 0.0), (w, b.h - b.drop), (b.neck_half, b.h), *neck, (-b.neck_half, b.h), (-w, b.h - b.drop)]
    return pts, ["hem", "side_p", "shoulder_p", *[f"neck{i}" for i in range(len(neck) + 1)], "shoulder_n", "side_n"]


def belted(f: O.Frame, prof: O.Profile, out: O.Built) -> None:
    """Note how far a belt and what hangs from it stand out, for the coat that goes over them."""
    for h in out.hardware:
        x, y, z = h.position
        r = math.hypot(x - f.cx, y - f.cy) + math.hypot(*h.half_extents[:2])
        half = max(h.half_extents)
        prof.add(lambda vv, z=z, half=half: z - half + np.asarray(vv), lambda vv, r=r: np.full(np.shape(vv), r), np.linspace(0.0, 2 * half, 5))


def thick(p: O.Piece) -> float:
    """How thick a piece is as worn: quilting's padding and mail's rings, not only its cloth [m]."""
    if p.quilt:
        return 0.008
    return 0.005 if (p.material or "").startswith("mail") else mats.sheet(p.material or O.DEFAULT_SHEET[p.kind]).thickness + 0.001  # (and its folds)


def _padding(o: O.Outfit, p: O.Piece, out: O.Built) -> tuple[float, float]:
    """How thick the tops already made are, one on the other, round the trunk and round the arms [m]. A person's only: a mannequin's outfits
    keep the cut they always had."""
    if not o.character:
        return 0.0, 0.0
    made = {g.name for g in out.garments}
    trunk = arm = 0.5 * thick(p) if p.quilt or (p.material or "").startswith("mail") else 0.0  # its own thickness lies inside its cut
    if p.quilt:
        arm += HELD / (2 * math.pi)
    for q in o.pieces:
        if q is p or q.kind != "top" or f"{o.name}_{q.name or 'top'}" not in made:
            continue
        trunk += thick(q)
        if q.sleeves != "none" and q.sides != "open":
            # quilting bunches up under the arm: the armhole over it is cut for half as much again (mail gives way by itself)
            arm += 1.5 * thick(q) + HELD / (2 * math.pi) if q.quilt and not (p.material or "").startswith("mail") else thick(q)
    return trunk, arm


def _as_close(p: O.Piece, over: list[O.Piece]) -> O.Piece:
    """What is worn under a closer piece is cut as close: a loose shirt can't lie flat inside a fitted coat."""
    fits = [p.fit, *(q.fit for q in over if q.sides != "open")]
    arms = [p.sleeve_fit or p.fit, *(q.sleeve_fit or q.fit for q in over if q.sides != "open" and q.sleeves != "none")]
    return replace(p, fit=min(fits, key=O.FITS.index), sleeve_fit=min(arms, key=O.FITS.index))


def _outside(p: O.Piece, b: O.Block, f: O.Frame) -> Callable[[float], float]:
    """How far round a piece over this top has to be at a height, so this one doesn't push out through its seams [m]."""
    more = 2 * math.pi * thick(p) + OVER
    opens = O.MAIL_OPENS if (p.material or "").startswith("mail") else 1.0
    waist = b.v_waist or 0.0

    def girth(z: float) -> float:
        v = z - f.z_waist + waist
        return opens * b.sewn(v) + more if 0.0 <= v <= b.va else 0.0

    return girth


def _round_the_sleeve(p: O.Piece, b: O.Block) -> Callable[[float], float]:
    """The same for a sleeve over this one, ``down`` from the armpit [m]."""
    more = 2 * math.pi * thick(p) + OVER
    opens = O.MAIL_OPENS if (p.material or "").startswith("mail") else 1.0
    return lambda down: opens * (b.wc + (b.wrist - b.wc) * min(down / b.sleeve, 1.0)) + more


def tops(o: O.Outfit, pieces: list[O.Piece], f: O.Frame, prof: O.Profile, out: O.Built, under: float = 0.0) -> float:
    """Tops, inner ones first. ``under``: the radius of the widest sleeve already there. Returns the widest now."""
    worn: list[Callable] = []
    arms: list[Callable] = []
    for i, p in enumerate(pieces):
        below = (lambda z, worn=tuple(worn): max(w(z) for w in worn)) if worn else None
        close = _as_close(p, pieces[i + 1 :]) if o.character else p
        trunk, arm = _padding(o, p, out)
        sleeves = p.sleeve_fit or p.fit
        if (close.sleeve_fit or sleeves) != sleeves:
            arm += 2 * HELD / (2 * math.pi)  # (a bent elbow is much further round than a straight one)
        if close.fit != p.fit:
            trunk += HELD / (2 * math.pi)
        b = O.block(o, close, f, trunk, arm, below)
        if o.character and p.sides != "open" and b.v_waist is not None:
            worn.append(_outside(p, b, f))
        if o.character and p.sleeves != "none":  # nor can a cuff be sewn shut over one as wide as it is
            opens = O.MAIL_OPENS if (p.material or "").startswith("mail") else 1.0
            b.wrist = min(max(b.wrist, *(a(b.sleeve) / opens for a in arms), 0.0), max(b.wc, b.wrist))
            arms.append(_round_the_sleeve(p, b))
        own = 0.0
        if p.sleeves != "none":
            own = max(*(O.lay_sleeve(p, f, b, s)[2] for s in ("l", "r")), under + O.LAYER_GAP if under else 0.0)
            if p.cuffs == "turned":
                own += PLY
        gap = 2 * max(own, under) + 0.02 if max(own, under) else 0.0
        _one(o, p, f, b, prof, out, gap, under)
        # a person's clothes go on one after the other: what the next goes over has been sewn to the arm by then
        under = max(under, b.wc / (2 * math.pi) + 0.006 if own and getattr(f, "wearer", None) is not None else own)
    return under


def _one(o, p, f, b, prof, out, gap: float, under: float) -> None:
    mat = p.material or O.DEFAULT_SHEET["top"]
    name = f"{o.name}_{p.name or 'top'}"
    if p.sides == "open":
        gap = 0.0
        least = (0.02 if p.fit == "fitted" else 0.09) * b.h  # wider at the hem, it falls in folds and not as a board; a narrow one hangs straight
        b.fh = max(0.5 * b.fh, least) if p.flare is None else 0.5 * b.fh
    R, r_of, z_of = O.wrap_top(b, prof, gap)
    z_hem = float(z_of(np.array([0.0]))[0])
    if z_hem < 0.02:
        raise O.OutfitError(f"{p.name or 'top'}: length {p.length!r} reaches the floor on this body")
    v_at = lambda z: float(np.interp(z, z_of(np.linspace(0, b.h, 50)), np.linspace(0, b.h, 50)))  # noqa: E731
    v_waist = b.v_waist if b.v_waist is not None else v_at(f.z_waist)
    panels: list[Panel] = []
    seams: list[Seam] = []
    tacks: list[Tack] = []
    fasteners: list[Fastener] = []
    closures: list[dict] = []
    nn = len(O._neck(b.neck_half, b.h, b.depth_f, p.neckline))
    opened = p.opening == "front"
    # -- the body: a back, and a front in one piece or two
    if p.sides == "open":
        back, bn = _tabard(b, p, f, b.depth_b)
    else:
        whole = lambda depth: [b.seam(-1)[0][-1], *b.seam(1)[0], b.tip, (b.neck_half, b.h), *O._neck(b.neck_half, b.h, depth, p.neckline),  # noqa: E731
                               (-b.neck_half, b.h), (-b.tip[0], b.tip[1]), *b.seam(-1)[0][:-1]]  # fmt: skip
        back = whole(b.depth_b)
        bn = ["hem", *b.seam(1, "_p")[1], "arm_p", "shoulder_p", *[f"neck{i}" for i in range(nn + 1)], "shoulder_n", "arm_n", *b.seam(-1, "_n")[1]]
    B = O._edges(bn)
    run: list[tuple[str, int, float, bool]] = []  # the neckline from the middle of the front over the wearer's left shoulder and round
    sides: dict[str, tuple[str, dict]] = {}
    if opened:
        u0 = {"buttons": -LAP, "zipper": 0.004, "clasp": 0.002}.get(p.closure, AJAR)
        v_low = v_waist - 0.06 if p.closed_to == "waist" else 0.05
        left, fn = _front(b, p, u0, b.depth_f, v_low if p.closure in ("buttons", "zipper") else None, 1.0)
        right, _ = _front(b, p, u0, b.depth_f, v_low if p.closure in ("buttons", "zipper") else None, -1.0)
        F = O._edges(fn)
        over = PLY + (0.008 if p.quilt else 0.0) if p.closure == "buttons" else 0.0  # quilted plies are thick
        panels.append(O._wrap_panel("front_l", left, mat, f, True, R + over, b.apex, b.h, b.z_top))
        panels.append(O._wrap_panel("front_r", right, mat, f, True, R, b.apex, b.h, b.z_top))
        if p.closure == "buttons":  # a line of mesh points down the middle of both plies, for the buttons to go through
            top_v = b.h - b.depth_f
            for q, sg in zip(panels, (1.0, -1.0), strict=True):
                q.folds = [(sg * 0.0, 0.0, sg * 0.0, top_v, 0.0)]
        sides = {"l": ("front_l", {k: F[k] for k in (*b.seam(1)[1], "shoulder", "arm")}), "r": ("front_r", {k: F[k] for k in (*b.seam(1)[1], "shoulder", "arm")})}
        ln = _lengths(left, fn)
        run = [("front_l", e, d, False) for e, d in ln[::-1]]
        after = [("front_r", e, d, True) for e, d in ln]
    else:
        if p.sides == "open":
            front, fn = _tabard(b, p, f, b.depth_f)
        else:
            front = whole(b.depth_f)
            fn = bn
        F = O._edges(fn)
        panels.append(O._wrap_panel("front", front, mat, f, True, R, b.apex, b.h, b.z_top))
        sides = {s: ("front", {k: F[f"{k}_{x}"] for k in ("side_low", "side", "shoulder", "arm") if f"{k}_{x}" in F}) for s, x in (("l", "p"), ("r", "n"))}
        ln = _lengths(front, fn)
        k = len(ln) // 2
        run = [("front", e, d, False) for e, d in ln[:k][::-1]]
        after = [("front", e, d, False) for e, d in ln[k:][::-1]]
    run += [("back", e, d, False) for e, d in _lengths(back, bn)[::-1]] + after
    panels.append(O._wrap_panel("back", back, mat, f, False, R, b.apex, b.h, b.z_top))
    for q in panels:
        q.curves = b.bends(bn if q.name == "back" else fn)
        q.inner_darts = b.darts(q.name)
        if q.name == "front_r":
            q.curves = [(e, -c, vc, -a, va) for e, c, vc, a, va in q.curves]  # (mirrored)
    if o.character and out.garments and p.sides != "open":
        round_what_is_under(f, b, panels, z_of, max(under, 0.5 * gap - 0.01))  # (clear of its own sleeves too)
    back_of = {"l": "n", "r": "p"}  # the back's +u is the wearer's right
    for s, (pn, e) in sides.items():
        if p.sides != "open":
            seams += [Seam(pn, e[k], "back", B[f"{k}_{back_of[s]}"]) for k in b.seam(1)[1]]
        seams.append(Seam(pn, e["shoulder"], "back", B[f"shoulder_{back_of[s]}"]))
    # -- sleeves and cuffs
    if p.sleeves != "none" and p.sides != "open":
        band = 0.0
        if p.cuffs == "band":
            band = _band(p, f, b)
            b.wrist = min(b.wc, GATHER * band)  # gathered into the band, no more than it can fold: past that it stretches the band
        holes = {s: ((pn, e["arm"]), ("back", B[f"arm_{back_of[s]}"])) for s, (pn, e) in sides.items()}
        laid = O._sleeves(p, f, b, mat, holes, panels, seams, least=under + O.LAYER_GAP if under else 0.0, under_arm=_padding(o, p, out)[0] + 0.04 * b.scale)
        if p.cuffs != "none":
            _cuffs(p, f, b, mat, laid, panels, seams, b.scale, band, o.resolution)
    O._orient(panels, seams)
    # -- what closes the front
    if opened and p.closure in ("buttons", "zipper"):
        pts = np.asarray(panels[0].outline, float)
        v_hi, v_lo = float(pts[F["centre"]][1]), float(pts[(F["centre"] + 1) % len(pts)][1])
        if p.closure == "buttons":
            n = p.buttons or max(2, round((v_hi - v_lo) / 0.085))
            vs = np.linspace(v_hi - 0.018, v_lo + 0.018, n)
            for i, v in enumerate(vs, 1):
                fasteners.append(Fastener(f"button{i}", "button", "front_l", 0.0, round(float(v), 5), p.button_style or "", to=("front_r", 0.0, round(float(v), 5))))
            closures.append({"name": "front", "kind": "buttons", "fasteners": [f.name for f in fasteners], "opens": None, "closes": None})
        else:
            seams.append(Seam("front_l", F["centre"], "front_r", F["centre"], reverse=False))
            closures.append({"name": "front", "kind": "zipper", "a": "front_l", "a_edge": F["centre"], "b": "front_r", "b_edge": F["centre"],
                             "opens": None, "closes": None})  # fmt: skip
    elif opened and p.closure == "clasp":
        v = float(np.asarray(panels[0].outline, float)[F["centre"]][1])
        tacks.append(Tack(f"front_l:{F['centre']}:0", f"front_r:{F['centre']}:0"))
        fasteners.append(Fastener("clasp", "stud", "front_l", 0.012, round(v - 0.006, 5), p.button_style or "brass_clasp"))
    # -- neckline
    r_neck = float(r_of(np.array([b.h]))[0])
    if p.collar != "none":
        _collar(o, p, f, mat, run, r_neck, b.z_top, panels, seams)
    if p.hood:
        _hood(o, f, mat, run, b.z_top, panels, seams, prof)
    # -- pockets
    if p.pockets:
        _pockets(p, b, f, mat, panels, seams, tacks, R + 2 * PLY, v_waist, o, float(front[2][0]) if p.sides == "open" else b.hw)
    fine = min(o.resolution, BUTTON_RES) if opened and p.closure == "buttons" else o.resolution
    g = Garment(name, panels, seams, resolution=fine, sew_time=1.0 if (p.hood or under or p.collar == "shirt") else 0.7, tacks=tacks,
                fasteners=fasteners, closures=closures)  # fmt: skip
    trim(g, p)
    out.garments.append(g)
    v = np.linspace(0.0, b.h, 60)
    opening = O.MAIL_OPENS if mat.startswith("mail") else 1.0
    prof.add(z_of, lambda vv: r_of(vv) + (2 * PLY if opened or p.pockets else 0.0), v, np.array([opening * b.sewn(x) for x in v]))


def _collar(o, p, f, mat, run, r_neck: float, z_top: float, panels: list, seams: list) -> None:
    """A band round the neck that meets at the middle of the front, and for a shirt collar the part that turns down over it."""
    sc = o.body.height / 1.75
    L = sum(d for _, _, d, _ in run)
    hc = (0.045 if p.collar == "stand" else 0.032) * sc
    Lt = 0.9 * L
    cuts = np.concatenate([[0.0], np.cumsum([d for _, _, d, _ in run])]) - L / 2
    outline = [(float(u), 0.0) for u in cuts] + [(Lt / 2, hc), (-Lt / 2, hc)]
    r = max(r_neck, L / (2 * math.pi * 0.93))
    z = z_top + 0.015 + hc
    panels.append(O._wrap_panel("collar", outline, mat, f, False, r, None, hc, z))
    panels[-1].stiffness = COLLAR
    for j, (pn, e, _, along) in enumerate(run):
        seams.append(Seam("collar", j, pn, e, reverse=not along))
    if p.collar == "shirt":
        hf = 0.062 * sc
        wide = 1.22 * L  # turned down it lies outside the band and out on the shoulders: cut shorter, it is strained and pulls the band over
        fall = [(-wide / 2, 0.0), (wide / 2, 0.0), (Lt / 2, hf), (-Lt / 2, hf)]
        panels.append(O._wrap_panel("collar_fall", fall, mat, f, False, max(r + PLY, wide / (2 * math.pi * 0.95)), None, hf, z + 0.002))
        panels[-1].stiffness = COLLAR
        seams.append(Seam("collar_fall", 2, "collar", len(run) + 1, reverse=False))


def _hood(o, f, mat, run, z_top: float, panels: list, seams: list, prof, gap: float = 0.02) -> None:
    """Two halves, sewn to the neckline from the middle of the front to the middle of the back, and to each other over the head."""
    sc = o.body.height / 1.75
    head = next(pt for pt in f.parts if pt[0] == "head")
    (_hx, hy, hz), (ha, hb, hh) = head[1], head[2]
    half = len(run) // 2
    halves = {"l": run[:half], "r": run[half:][::-1]}
    Lh = sum(d for _, _, d, _ in halves["l"])
    D = max(0.30 * sc, 2 * hb + 0.08, Lh + 0.05)
    Hh = max(0.40 * sc, hz + hh - f.z_shoulder + 0.14)
    back = [(Lh + 0.02, 0.08 * sc), (D, 0.20 * sc), (D, Hh - 0.12 * sc), (0.75 * D, Hh - 0.015), (0.40 * D, Hh), (0.03, Hh - 0.04)]
    y_face, xh = hy - hb - 0.025, ha + 0.03
    rot = O._frame_matrix(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    for side, sx in (("l", 1.0), ("r", -1.0)):
        cuts = np.concatenate([[0.0], np.cumsum([d for _, _, d, _ in halves[side]])])
        panels.append(Panel(f"hood_{side}", [(float(u), 0.0) for u in cuts] + back,
                            position=(float(f.cx + sx * xh), float(y_face), float(z_top + gap)), rotation=rot, material=mat))  # fmt: skip
        for j, (pn, e, _, along) in enumerate(halves[side]):
            seams.append(Seam(f"hood_{side}", j, pn, e, reverse=(not along) if side == "l" else along))
    for e in range(half, half + len(back)):
        seams.append(Seam("hood_l", e, "hood_r", e, reverse=False))
    r_hood = float(np.hypot(xh, max(abs(y_face - f.cy), abs(y_face + D - f.cy)))) + 0.01
    prof.add(lambda vv: z_top + gap + np.asarray(vv), lambda vv: np.full(np.shape(vv), r_hood), np.linspace(0.0, Hh, 20))


ROOM = 0.01  # between a top's open sides and the arm outside them as it starts [m]


def round_what_is_under(f, b, panels: list[Panel], z_of, under: float = 0.0) -> None:
    """Start a top's front and back all but meeting at the sides, or, where an arm comes out between them, reaching as far round as the
    inner side of the arm, or of the sleeve round it (``under``: how thick that is). Wide trousers would hang out through the open sides,
    and be sewn in outside. Sewing draws them in, mail too: it eases from the size it starts at."""
    at = np.linspace(0.0, b.va, 13)
    z = np.asarray(z_of(at))
    inner = np.full(len(at), np.inf)  # how far out the arms' inner sides are at each height
    for side in ("l", "r"):
        path = f.arm_path(side)
        if path is None:
            return
        thick = np.maximum(path[:, 4], under) + ROOM
        round_it = thick**2 - (z[:, None] - path[None, :, 3]) ** 2  # the arm as balls along its middle, cut level
        inner = np.minimum(inner, np.where(round_it > 0.0, np.abs(path[:, 1] - f.cx) - np.sqrt(np.maximum(round_it, 0.0)), np.inf).min(axis=1))
    for q in panels:
        rows = []
        for v, reach in zip(at, inner):
            half, r = b.half(float(v)), float(O._cone_r(q.wrap_radius, b.apex)(v))
            turn = half / r if b.apex is None else math.atan2(half, b.apex - v) * b.apex / q.wrap_radius
            most = min(0.5 * math.pi - 0.5 * O.SLIT / r, math.asin(min(max(reach / r, 0.0), 1.0)))
            rows.append((round(float(v), 5), round(max(1.0, most / turn), 4)))
        rows[-1] = (rows[-1][0], 1.0)  # the armpit starts as it is cut
        q.wide = rows


def _band(p, f, b) -> float:
    """How far round a band cuff is: both arms' wrists go in, and the arm where the cuff starts, with room to move."""
    tall, most = O.CUFF * b.scale, 0.0
    for side in ("l", "r"):
        path = f.arm_path(side)
        t0, push, _ = O.lay_sleeve(p, f, b, side)
        hem = t0 + push * (b.sleeve + b.cap_h)
        wrist = 2 * math.pi * float(path[np.argmin(np.abs(path[:, 0] - f.arm_len)), 4]) if path is not None else 8 * f.arm_r * 0.8
        most = max(most, wrist, O.round_limb(f, path, hem, hem + tall + 0.02))
    return most + 0.07


def _cuffs(p, f, b, mat, laid: dict, panels: list, seams: list, sc: float, band: float, grid: float) -> None:
    tall = O.CUFF * sc
    for side, (r, hem) in laid.items():
        sleeve = next(q for q in panels if q.name == f"sleeve_{side}")
        path = f.arm_path(side)
        over = bool(sleeve.wide)  # it starts all but closed, and its cuff with it
        if p.cuffs == "turned":  # a second tube outside the sleeve, sewn to its hem
            w0, w1 = b.wrist + 0.012, b.wrist + (b.wc - b.wrist) * tall / b.sleeve + 0.025
            q = [(-w0 / 2, 0.0), (w0 / 2, 0.0), (w1 / 2, tall), (-w1 / 2, tall)]
            outer = r + PLY
            if over:  # opened that wide, its flat triangles (``grid`` long as cut) reach further in than the round they are laid on
                outer += 0.002 + 1.7 * (grid * O.round_tube(outer, w0)) ** 2 / (8 * r)  # (a triangle's height is up to 1.3 of its base there)
            cuff = Panel(f"cuff_{side}", q, position=sleeve.position, rotation=sleeve.rotation, wrap_radius=outer, material=mat, spine=sleeve.spine)
            if over:
                cuff.wide = [(0.0, O.round_tube(outer, w0)), (tall, O.round_tube(outer, w1))]
            if sleeve.spine is None:
                n = O.euler_matrix(sleeve.rotation)[:, 2]
                cuff.position = _v3(np.asarray(sleeve.position, float) + n * PLY)
            panels.append(cuff)
            seams.append(Seam(cuff.name, 0, sleeve.name, 0, reverse=False))
        else:  # a band the sleeve is gathered into
            q = [(-band / 2, 0.0), (band / 2, 0.0), (band / 2, tall), (-band / 2, tall)]
            d = f.arm_dir[side]
            cuff = Panel(f"cuff_{side}", q, position=_v3(np.asarray(sleeve.position, float) + d * (tall + 0.008)), rotation=sleeve.rotation,
                         wrap_radius=r, material=mat, stiffness=4.0)  # fmt: skip
            if path is not None:
                cuff.spine = O.spine(path, hem + tall + 0.008, hem - 0.02)
                # narrow as it is, it would start half open: it slid off the wrist sideways and was sewn shut beside it
                cuff.wide = [(0.0, O.round_tube(r, band)), (tall, O.round_tube(r, band))]
            panels.append(cuff)
            seams.append(Seam(cuff.name, 2, sleeve.name, 0, reverse=True))
        seams.append(Seam(cuff.name, 1, cuff.name, 3))


def _v3(x) -> tuple[float, float, float]:
    return float(x[0]), float(x[1]), float(x[2])


def _pockets(p, b, f, mat, panels: list, seams: list, tacks: list, R: float, v_waist: float, o, wide: float) -> None:
    """Patch pockets on the front (``wide``: half its width), held along their sides and bottom."""
    sc = o.body.height / 1.75
    w, tall = 0.13 * sc, 0.15 * sc
    spots = [(1, v_waist - 0.06 * sc - tall), (-1, v_waist - 0.06 * sc - tall)][: min(p.pockets, 2)]
    if p.pockets > 2:  # and on the chest
        spots += [(1, b.va - 0.02 - 0.12 * sc), (-1, b.va - 0.02 - 0.12 * sc)][: p.pockets - 2]
    for i, (side, v0) in enumerate(spots, 1):
        if v0 < 0.03:
            raise O.OutfitError(f"{p.name or 'top'}: too short for pockets there")
        chest = i > 2
        ww, hh = (0.10 * sc, 0.12 * sc) if chest else (w, tall)
        u = 0.5 * wide
        on = ("front_l" if side > 0 else "front_r") if p.opening == "front" else "front"
        front = next(q for q in panels if q.name == on)
        lo, hi = side * u - ww / 2, side * u + ww / 2
        n_side, n_low = max(1, round(hh / o.resolution)), max(1, round(ww / o.resolution))  # as the pocket's own edges are meshed
        pocket = O._wrap_panel(f"pocket{i}", [(lo, v0), (hi, v0), (hi, v0 + hh), (lo, v0 + hh)], mat, f, True, R, b.apex, b.h, b.z_top)
        panels.append(pocket)
        front.folds = [*(front.folds or []), (lo, v0 + hh, lo, v0, 0.0, 0.0), (lo, v0, hi, v0, 0.0, 0.0), (hi, v0, hi, v0 + hh, 0.0, 0.0)]
        for e, n, at in ((0, n_low, lambda t: (lo + t * ww, v0)), (1, n_side, lambda t: (hi, v0 + t * hh)), (3, n_side, lambda t: (lo, v0 + (1 - t) * hh))):  # noqa: B023
            for k in range(n + 1):
                uu, vv = at(k / n)
                ref = f"{pocket.name}@{uu:.9f},{vv:.9f}"
                if not any(t.a == ref for t in tacks):
                    tacks.append(Tack(ref, f"{on}@{uu:.9f},{vv:.9f}"))


# -- skirts and cloaks ------------------------------------------------------------------------------------------------
def pleated_skirt(o, p, f, prof, out, waist_box: str) -> None:
    """A skirt pleated into its waistband: knife pleats (all one way) or box pleats (in pairs that face each other)."""
    mat = p.material or O.DEFAULT_SHEET["skirt"]
    z_top = f.z_hip + O.RISES[p.rise or "mid"]
    h = z_top - f.hem_z(p.length if p.length != "waist" else "hip")
    if h < 0.15:
        raise O.OutfitError("skirt: too short")
    # each half of the waist is n pleats; a pleat of width w takes 3 w of cloth
    off = 0.014 + 2 * PLY  # the middle of the folds' thickness, so the cloth is cut long enough to lie there
    path = {s: np.vstack([f.waist_quarter(off, -1.0, s, z_top)[::-1], f.waist_quarter(off, 1.0, s, z_top)[1:]]) for s in (-1.0, 1.0)}
    arc = {s: float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()) for s, q in path.items()}
    n = int(p.pleat_count or max(4, 2 * round(max(arc.values()) / 0.09)))
    n += n % 2
    v = np.linspace(0.0, h, 60)
    panels = []
    r_in = float(np.max(np.interp(np.linspace(z_top - h, z_top, 60), prof.z, prof.r))) + O.LAYER_GAP
    R = r_in
    for side, front in (("front", True), ("back", False)):
        w = EASE * arc[-1.0 if front else 1.0] / n
        L = 3 * n * w
        line, creases, ways = _folded(n, w, p.pleats, r_in, f, front)
        R = max(R, float(np.hypot(line[:, 0] - f.cx, line[:, 1] - f.cy).max()))
        panel = O._wrap_panel(side, [(-L / 2, 0.0), (L / 2, 0.0), (L / 2, h), (-L / 2, h)], mat, f, front, r_in, None, h, z_top)
        panel.path = [(round(float(x), 6), round(float(y), 6)) for x, y in line]
        panel.folds = [(round(c - L / 2, 5), h, round(c - L / 2, 5), 0.0, way * 165.0, way * 70.0) for c, way in zip(creases, ways, strict=True)]
        panels.append(panel)
    seams = [Seam("front", 1, "back", 3), Seam("front", 3, "back", 1)]
    O._orient(panels, seams)
    fine = 0.42 * EASE * min(arc.values()) / n  # a point between a pleat's folds too: a ply drawn straight would cut a round waist's corner
    g = Garment(f"{o.name}_{p.name or 'skirt'}", panels, seams, resolution=min(o.resolution, 0.025, fine), sew_time=1.0)
    trim(g, p)
    out.garments.append(g)
    _pleat_waist(g, f, p.pleats, n, path, arc, waist_box, out)
    prof.add(lambda vv: z_top - h + np.asarray(vv), lambda vv: np.full(np.shape(vv), R), v)


def _folded(n: int, w: float, kind: str, r_in: float, f, front: bool) -> tuple[np.ndarray, list[float], list[float]]:
    """The line half a skirt starts along, seen from above: already folded into its pleats, a little open, at no stretch.

    It runs between two circles ``depth`` apart: forward along the outer one, back across to the inner one, forward again.
    Returns the line, where along the cloth its creases are, and which way each folds (1 = outer crease).
    """
    ways: list[float] = []
    for i in range(n):
        ways += [-1.0, 1.0] if kind == "box" and i % 2 else [1.0, -1.0]
    creases = [w * (3 * (i // 2) + 1 + i % 2) for i in range(2 * n)]
    stops = [0.0, *creases, 3 * n * w]

    def lay(r: float, depth: float) -> tuple[np.ndarray, np.ndarray]:
        radius = [r + depth / 2, *[r + depth * (way > 0) for way in ways], r + depth / 2]
        at, turn = [0.0], 0.0
        for k in range(1, len(stops)):
            a, b, length = radius[k - 1], radius[k], stops[k] - stops[k - 1]
            step = math.acos(min(1.0, max(-1.0, (a * a + b * b - length**2) / (2 * a * b))))
            turn += -step if k % 2 == 0 and k < len(stops) - 1 else step  # the ply between a pleat's two creases runs back
            at.append(turn)
        return np.array(at), np.array(radius)

    depth, room = 0.5 * w, 0.485 * 2 * math.pi  # each half goes just under half way round, so the side seams start open
    r = r_in
    while lay(r, depth)[0][-1] > room:
        r *= 1.01
    turn, radius = lay(r, depth)
    turn = turn - turn[-1] / 2
    s = 1.0 if front else -1.0  # u runs to the wearer's left in front and to their right behind
    line = np.column_stack([f.cx + s * radius * np.sin(turn), f.cy - s * radius * np.cos(turn)])
    line[-1] += (line[-1] - line[-2]) / np.linalg.norm(line[-1] - line[-2]) * 1e-4  # so rounding never leaves it short
    return line, creases, ways


EASE = 1.08  # how much more than the waist a pleated skirt is cut: the outer folds run round a wider circle than the waist
PLIES = (PLY, 0.004, 0.0045, 0.003)  # the one that keeps the plies furthest apart is used
CREASE = 0.08  # of a pleat's width: how far its folds stop from its ends


def _unstretched(line: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """The line with every piece drawn in to its cut length: pins hold the waist, so a piece they stretch can't give."""
    q = line.copy()
    for _ in range(400):
        d = np.diff(q, axis=0)
        now = np.linalg.norm(d, axis=1)
        over = np.maximum(now - rest, 0.0)
        if over.max() < 0.002 * rest.max():
            break
        step = 0.25 * d * (over / np.maximum(now, 1e-9))[:, None]  # half of the full correction, shared by the two ends
        q[:-1] += step
        q[1:] -= step
        q[0], q[-1] = line[0], line[-1]
    return q


def _clearance(line: np.ndarray) -> float:
    """How near a folded line comes to itself [m], not counting pieces that meet. 0 where it crosses itself."""
    a, b = line[:-1], line[1:]
    n = len(a)
    i, j = np.triu_indices(n, 2)

    def side(p, q, r):
        return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])

    if np.any((side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) < 0) & (side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) < 0)):
        return 0.0
    away = np.abs(np.arange(n + 1)[:, None] - np.arange(n)[None] - 0.5) > 1.0  # points against the pieces they aren't an end of
    u = np.clip(np.einsum("pnk,nk->pn", line[:, None] - a[None], b - a) / np.maximum(((b - a) ** 2).sum(1), 1e-18), 0.0, 1.0)
    d = np.linalg.norm(line[:, None] - a[None] - u[..., None] * (b - a)[None], axis=2)
    return float(d[away].min()) if away.any() else math.inf


def _pleat_waist(g, f, kind: str, n: int, path: dict, arc: dict, box: str, out) -> None:
    """Pin each waist point where the folded pleats put it: along the waist, and further out the more plies lie under it."""
    from .pattern import build_garment

    gm = build_garment(g.panels, g.seams, g.resolution)
    z_box = f.box_z("waist")
    for i, side in enumerate(("front", "back")):
        s = -1.0 if side == "front" else 1.0
        w = EASE * arc[s] / n
        ids = np.asarray(gm.panel_edges[i][2])
        cut = gm.rest[ids, 0]
        t = cut - cut.min()
        k = np.minimum((t / (3 * w)).astype(int), n - 1)
        a = t - 3 * w * k  # into this pleat's cloth
        ply = np.minimum((a / w).astype(int), 2)
        flip = (kind == "box") & (k % 2 == 1)
        a2 = np.where(flip, 3 * w - a, a)
        ply = np.where(flip, np.minimum((a2 / w).astype(int), 2), ply)
        for j in np.flatnonzero((np.abs(a - w) < 1e-4) | (np.abs(a - 2 * w) < 1e-4)):  # on a fold: the step to the next ply goes into the
            q, r = (j - 1, j + 1) if abs(t[j] - t[j - 1]) > abs(t[j + 1] - t[j]) else (j + 1, j - 1)  # shorter piece, so the plies beside
            ply[j] = ply[q] if ply[q] != ply[r] else ply[j]  # it stay a ply apart: drawn as a V they touch before they reach the fold
        along = np.where(ply == 0, a, np.where(ply == 1, 2 * w - a, a - 2 * w))
        along = np.where(flip, w - np.where(ply == 0, a2, np.where(ply == 1, 2 * w - a2, a2 - 2 * w)), along)
        if kind == "box":
            # neighbors fold toward each other: their folds stop a little short of the line where they meet
            near, far = CREASE * w * (ply > 0), CREASE * w * (ply < 2)
            near, far = np.where(flip, far, near), np.where(flip, near, far)
            along = near + along * (1.0 - (near + far) / w)
            tier = 1.0 - ply
        else:
            tier = 2.0 * along / w - ply  # each pleat leans on the next like roof tiles, so the cloth runs on without a step
        q = path[s]
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        x0 = gm.positions[ids, 0] - f.cx
        at = (k * w + along) / EASE
        if (x0[np.argmax(t)] - x0[np.argmin(t)]) * (q[-1, 0] - q[0, 0]) < 0:  # (the edge's own points may run against u)
            at = arc[s] - at
        px, py = np.interp(at, run, q[:, 0]), np.interp(at, run, q[:, 1])
        nrm = np.stack([px, py], 1) / np.maximum(np.hypot(px, py), 1e-9)[:, None]
        rest = np.linalg.norm(np.diff(gm.rest[ids], axis=0), axis=1)
        tries = []
        for gap in PLIES:
            line = _unstretched(np.stack([px, py], 1) + nrm * (gap * tier)[:, None], rest)
            for end, by in ((0, 1), (-1, -2)):  # the side seams' ends come along, a stitch apart: left loose they would be sewn far ahead of the rest
                d = line[by] - line[end]
                line[end] += d / max(float(np.linalg.norm(d)), 1e-9) * 0.0015
            tries.append((_clearance(line), line))
        room, at2 = max(tries, key=lambda v: v[0])
        if room <= 0.0:
            raise O.OutfitError("skirt: the pleats don't fit the waist; use fewer or wider pleats")
        for j in range(len(ids)):
            goal = (float(at2[j, 0]), float(at2[j, 1]), float(gm.positions[ids[j], 2] - z_box))
            out.attachments.append(Attachment(g.name, f"{side}:2:{j}", box, slide_to=(round(goal[0], 5), round(goal[1], 5), round(goal[2], 5))))


def cloak(o, p, f, prof, out, skin: np.ndarray | None) -> None:
    """A cloak all round the shoulders, open down the front, gathered into a neckband that a clasp holds shut, with or without a hood. A plain
    cape is the same with less of the front covered, and one that is thrown back hangs from the back of the neckband, behind the arms.
    Nothing pins it unless it is thrown back: it hangs from the neck and rests on the shoulders."""
    mat = p.material or O.DEFAULT_SHEET["cape"]
    sc = o.body.height / 1.75
    z_hem = max(f.hem_z(p.length if p.length != "waist" else "hip"), 0.03)
    lean = math.radians(52.0)  # of the cone from upright: over arms held out, with its top still under the chin
    k = math.sin(lean)
    r_top = 0.15 * sc
    # the lowest it can start and still clear everything under it: the body with its arms, and every layer so far
    reach, coif = [(prof.z, prof.r)], None
    if skin is not None:
        reach.append((skin[:, 2], np.hypot(skin[:, 0] - f.cx, skin[:, 1] - f.cy)))
    for g in out.garments:
        x = build_garment(g.panels, g.seams, g.resolution).positions
        r = np.hypot(x[:, 0] - f.cx, x[:, 1] - f.cy)
        if any(q.name == "neckband" for q in g.panels):  # a coif: this goes round its hood, over its shoulders
            head = np.array([q.name != "cloak" for q in g.panels])[build_garment(g.panels, g.seams, g.resolution).vertex_panel]
            r_top, coif = max(r_top, float(r[head].max()) + 0.02), (x[:, 2], r)
        else:
            reach.append((x[:, 2], r))
    z_top = f.z_shoulder + 0.03
    if coif is not None:
        z, r = coif
        out_ = r > r_top - 0.02
        z_top = max(z_top, float(np.max(z[out_] + (r[out_] + 0.02 - r_top) / math.tan(lean), initial=z_top)))
    for z, r in reach:
        near = (z < f.z_shoulder + 0.05 * sc) & (r > 0)
        if near.any():
            z_top = max(z_top, float(np.max(z[near] + (r[near] + 0.02 - r_top) / math.tan(lean))))
    slant = (z_top - z_hem) / math.cos(lean)
    slant = min(slant, (f.z_shoulder - z_hem) + 0.16 * sc)  # as long as it will hang, not as far as the cone reaches
    rho_t, half = r_top / k, math.radians(78.0 if p.swept else 140.0 if p.around else 110.0)
    rho_b = rho_t + slant
    phi = k * half
    m, held = 16, 8 if p.swept else 16  # the neckband's edges, and how many of them, about the middle of the back, hold the cloak
    hem = [(rho_b * math.sin(a), rho_b - rho_b * math.cos(a)) for a in np.linspace(-phi, phi, held + 1)]
    top = [(rho_t * math.sin(a), rho_b - rho_t * math.cos(a)) for a in np.linspace(phi, -phi, held + 1)]
    body = O._wrap_panel("cloak", hem + top, mat, f, False, k * rho_b, rho_b, slant, z_top)
    panels, seams = [body], []
    # the neckband: as long as the neck, the cloak's top gathered into it. It closes round the collars under it, each as thick as it is
    pinned = p.swept and getattr(f, "wearer", None) is not None
    neck = 2 * math.pi * ((f.neck_base() or 0.06) * 0.95 + (_padding(o, p, out)[0] if pinned else 0.0)) + (0.05 if coif is None else 0.10)
    tall, step = 0.03 * sc, neck / m
    band = [(-neck / 2 + i * step, 0.0) for i in range(m + 1)] + [(neck / 2 - i * step, tall) for i in range(m + 1)]
    r_band = max(r_top - (0.008 if pinned else 0.0), neck / (2 * math.pi * 0.93))  # tipped, it dips below the cloak's top: inside it, not through it
    panels.append(O._wrap_panel("neckband", band, mat, f, False, r_band, None, tall, z_top + 0.012 + tall))
    panels[-1].stiffness = 3.0
    if pinned:
        _under_the_chin(panels[-1], f, r_band)
    for i in range(held):  # the cloak's top runs from +u to -u, the band's lower edge from -u to +u
        seams.append(Seam("neckband", (m - held) // 2 + i, "cloak", held + 1 + (held - 1 - i), reverse=True))
    tacks = [Tack(f"neckband:{m}:0", f"neckband:{2 * m + 1}:-1"), Tack(f"neckband:{m}:-1", f"neckband:{2 * m + 1}:0")]
    if p.hood:
        # the band's upper edge runs from the wearer's right to their left; the hood's run the other way
        _hood(o, f, mat, [("neckband", 2 * m - i, step, False) for i in range(m)], z_top + 0.012 + tall, panels, seams, prof, 0.012)
    g = Garment(f"{o.name}_{p.name or 'cape'}", panels, seams, resolution=max(o.resolution, 0.035), sew_time=1.0, tacks=tacks,
                fasteners=[Fastener("clasp", "stud", "neckband", round(neck / 2 - 0.012, 5), round(tall / 2, 5), p.button_style or "brass_clasp")])  # fmt: skip
    trim(g, p)
    out.garments.append(g)
    if pinned:
        _pinned_round_the_neck(g, f, f"{o.name}_torso", m, neck, sc, out)


def _under_the_chin(band: Panel, f, r: float) -> None:
    """Tip a neckband about the back of the neck, its ends down: level, they start beside the jaw, are drawn in through it and catch there."""
    a = math.atan(SLOPE)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    at = np.array([f.cx, f.cy + r, band.position[2]])
    band.position = _v3(at + turn @ (np.asarray(band.position, float) - at))
    band.rotation = O.euler_from_matrix(turn @ O.euler_matrix(band.rotation))


def _pinned_round_the_neck(g: Garment, f, torso: str, m: int, neck: float, sc: float, out) -> None:
    """Nothing of a cloak that is thrown back lies in front, so it would drag its neckband off the back before the band is shut, and later
    whenever the wearer bends. The band is drawn round the neck while it is sewn and stays pinned there lightly, as a costumer pins it to
    the collar beneath. It lies along the collars: high at the back of the neck, and at the throat below the chin."""
    gm = build_garment(g.panels, g.seams, g.resolution)
    k = [q.name for q in g.panels].index("neckband")
    box = next(c for name, c, *_ in f.parts if name == "torso")
    r = neck / (2 * math.pi)
    lies = math.cos(math.atan(SLOPE))
    for i in range(m):  # its upper edge; the lower one is sewn to the cloak
        at = gm.panel_edges[k][m + 1 + i][0]
        turn = 2 * math.pi * abs(float(gm.rest[at, 0])) / neck  # from the middle of the back
        x = math.copysign(r * math.sin(turn), float(gm.positions[at, 0]) - f.cx)
        y = r * lies * math.cos(turn)
        goal = (f.cx + x - box[0], f.cy + 0.005 * sc + y - box[1], f.z_shoulder + 0.095 * sc + SLOPE * (y - r * lies) - box[2])
        out.attachments.append(Attachment(g.name, f"neckband:{m + 1 + i}:0", torso, stiffness=PINNED, slide_to=tuple(round(v, 5) for v in goal)))


def scarf(o, p, f, out) -> None:
    """A band of cloth all round, far taller than the neck is long. It starts wide enough for the chin, its lower edge on the shoulders. Then
    its upper edge is drawn in and down round the neck, below the chin, and stays pinned there lightly: the cloth between folds over
    outwards and bunches up. Left to fall by itself it would stand on the shoulders as a smooth cone and catch on the chin."""
    sc = o.body.height / 1.75
    skin = f.skin if f.skin is not None else np.zeros((0, 3))
    x = np.concatenate([skin, *(build_garment(g.panels, g.seams, g.resolution).positions for g in out.garments)])
    r = np.hypot(x[:, 0] - f.cx, x[:, 1] - f.cy)
    lean = math.radians(20.0)  # of the cone from upright
    k, slant = math.sin(lean), SCARF * sc
    chin = (skin[:, 2] > f.z_shoulder + 0.06 * sc) & (skin[:, 2] < f.z_shoulder + max(0.22 * sc, slant)) & (r[: len(skin)] < 0.25 * sc)
    r_top = max(0.10 * sc, float(np.max(r[: len(skin)][chin], initial=0.0)) + 0.02)
    # as low as it clears the shoulders and what is worn on them; a person's clothes are sewn on one by one, a mannequin's all at once, a cloak's tall start too
    r_low = r_top + slant * k
    near = ((x[:, 2] < f.z_shoulder + 0.08 * sc) | (getattr(f, "wearer", None) is None)) & (r > r_top - 0.03) & (r < r_low + 0.03)
    z_top = f.z_shoulder + slant * math.cos(lean)
    if near.any():
        z_top = max(z_top, float(np.max(x[near, 2] + (np.clip(r[near], r_top, r_low) + 0.02 - r_top) / math.tan(lean))) + 0.012)
    neck = 2 * math.pi * (f.neck_base() or 0.06 * sc)
    rho_t = r_top / k
    rho_b = rho_t + slant
    phi, m = k * 0.49 * math.pi, 8
    hem = [(rho_b * math.sin(a), rho_b - rho_b * math.cos(a)) for a in np.linspace(-phi, phi, m + 1)]
    top = [(rho_t * math.sin(a), rho_b - rho_t * math.cos(a)) for a in np.linspace(phi, -phi, m + 1)]
    mat = p.material or O.DEFAULT_SHEET["scarf"]
    panels = [O._wrap_panel(n, hem + top, mat, f, n == "front", k * rho_b, rho_b, slant, z_top) for n in ("front", "back")]
    side = {"right": m, "left": 2 * m + 1}
    g = Garment(f"{o.name}_{p.name or 'scarf'}", panels, [Seam("front", side["right"], "back", side["left"]), Seam("front", side["left"], "back", side["right"])],
                resolution=min(o.resolution, 0.02), sew_time=0.5)  # fmt: skip
    g.shrink_weft = min(1.0, SCARF_ROUND * neck / (2 * math.pi * r_top))
    O._orient(g.panels, g.seams)
    trim(g, p)
    out.garments.append(g)
    gm = build_garment(g.panels, g.seams, g.resolution)
    box = next(c for name, c, *_ in f.parts if name == "torso")
    ring = SCARF_ROUND * neck / (2 * math.pi)
    for q, edges in zip(g.panels, gm.panel_edges, strict=True):
        for i in range(m):
            at = gm.positions[edges[m + 1 + i][0]]
            d = np.array([at[0] - f.cx, at[1] - f.cy]) / math.hypot(at[0] - f.cx, at[1] - f.cy)
            goal = (f.cx + ring * d[0] - box[0], f.cy + ring * d[1] - box[1], f.z_shoulder + 0.05 * sc + 0.2 * ring * d[1] - box[2])  # a neck leans: lower in front
            to = (round(float(goal[0]), 5), round(float(goal[1]), 5), round(float(goal[2]), 5))
            out.attachments.append(Attachment(g.name, f"{q.name}:{m + 1 + i}:0", f"{o.name}_torso", stiffness=PINNED, slide_to=to))


# -- finishing touches ------------------------------------------------------------------------------------------------
def trim(g: Garment, p) -> None:
    """Quilting, bound edges and how the garment is drawn."""
    if p.quilt:
        g.quilt = {"spacing": float(p.quilt), "pattern": "channels"}
        g.subdivisions = 3
        g.contact_offset = max(g.contact_offset, 0.003)
    if g.closures:
        g.interfacing = 0.08 if p.interfacing is None else float(p.interfacing)
    if p.binding:
        g.bindings = [{"panel": q, "edge": e, "width": 0.012, "material": p.binding} for q, e in free_edges(g)]


def topstitch(g: Garment, colour=None) -> None:
    """The thread along each seam, a shade darker than its fabric. Leather is sewn with a heavy one; linked rings with none."""
    from ..look import LIBRARY, srgb_to_linear

    material = {q.name: q.material for q in g.panels}
    zips = {(c["a"], c["a_edge"]) for c in g.closures if c["kind"] == "zipper"}
    for s in g.seams:
        m = mats.sheet(material[s.a])
        if s.stitch is None and not m.lock and (s.a, s.a_edge) not in zips:
            look = LIBRARY.get(m.look or material[s.a])
            rgb = [srgb_to_linear(float(v)) for v in colour] if colour is not None else look.base_color if look is not None else (0.5, 0.45, 0.38)
            s.stitch = {"style": "heavy_thread" if material[s.a] == "leather" else "thread", "color": [round(0.6 * float(v), 4) for v in rgb]}


def ragged(g: Garment, attachments: list) -> None:
    """Tear the lowest edges into tatters: many short ones and here and there a long rip. The same garment always tears the same way."""
    from . import edit

    built = build_garment(g.panels, g.seams, g.resolution)
    low, tall = float(built.positions[:, 2].min()), float(np.ptp(built.positions[:, 2]))
    rng = np.random.default_rng(zlib.crc32(g.name.encode()))
    for q in g.panels:
        if q.name == "neckband":
            continue
        free = sorted((e for n, e in free_edges(g) if n == q.name), reverse=True)  # from the last, so the numbers before it stand
        for e in free:
            a, b = (np.asarray(q.outline[(e + k) % len(q.outline)], float) for k in (0, 1))
            ends = place(np.array([a, b]), q.position, q.rotation, q.wrap_radius, q.cone_apex)
            size = float(np.linalg.norm(b - a))
            if ends[:, 2].max() > low + 0.25 * tall or abs(ends[0, 2] - ends[1, 2]) > 0.5 * size:
                continue
            n = 2 * max(1, round(size / TATTER))  # in and out, the ends where they were
            inward = np.array([a[1] - b[1], b[0] - a[0]]) / size * (1.0 if _area(q.outline) > 0 else -1.0)
            for k in range(n - 1, 0, -1):  # split off the end piece by piece
                edit.insert_point(g, q.name, e, k / (k + 1), attachments, [])
            line = list(q.outline)
            for k in range(1, n, 2):
                deep = float(rng.uniform(0.02, 0.06) if rng.random() < 0.7 else rng.uniform(0.10, 0.22))
                if k in (1, n - 1):  # beside the corner a long rip would cut the next edge
                    deep = min(deep, 0.03)
                at = a + (b - a) * ((k + float(rng.uniform(-0.3, 0.3))) / n) + inward * min(deep, 0.35 * tall)
                line[e + k] = (float(at[0]), float(at[1]))
            for k in range(2, n, 2):
                at = a + (b - a) * (k / n) + inward * float(rng.uniform(0.0, 0.03))
                line[e + k] = (float(at[0]), float(at[1]))
            q.outline = line


def _area(outline) -> float:
    x, y = np.asarray(outline, float).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def free_edges(g: Garment) -> list[tuple[str, int]]:
    """Every edge that shows as an edge: not sewn to another, and not stitched down as a pocket is."""
    sewn = {(s.a, s.a_edge) for s in g.seams} | {(s.b, s.b_edge) for s in g.seams}
    for c in g.closures:  # an opened zipper's edges are put aside, not free
        if c["kind"] == "zipper":
            sewn |= {(c["a"], c["a_edge"]), (c["b"], c["b_edge"])}
    return [(q.name, e) for q in g.panels if q.name != "neckband" for e in range(len(q.outline)) if (q.name, e) not in sewn and not _held(q, e)]


def _held(q: Panel, e: int) -> bool:
    """A patch pocket's sides and bottom are stitched down: only its mouth is bound."""
    return q.name.startswith("pocket") and e != 2
