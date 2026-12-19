# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 exit test of "grow bodies from anatomy": a family founder's left hand grown from its traits, at rest and
clenched into a fist (docs/characters/grown/README.md).

    python -m orrunrender.bench.grown_hand [--out docs/characters/grown] [--no-fist]

(the fist is posed through the FR9 shell, so the command lives with the renderer; ``run`` takes its ShellMap)

Writes ``grown.json`` and labelled whole-hand pictures. Gates:

- **Shape** (``grown_hand.shape_gate``): the grown skin measured as ANSUR II measures a hand (hand length,
  breadth, circumference, palm length and its share of the hand, 2D:4D), each inside the survey's 1st-99th
  percentile for the member's sex. A wrong shape can't pass on mechanics alone.
- **Containment**: no skin vertex comes nearer a bone than the skin's own thickness (1.2 mm), at rest and in the
  fist.
- **Knuckles**: in the fist each metacarpal head lifts the skin over it: the soft tissue over the head (along the
  metacarpal, the way a knuckle points in a fist) is 1.5-5 mm, and the valleys between neighbouring knuckles are
  at least 0.8 mm deep on average, as in the shallowest of the four real fists in the USC hand MRI scans
  (``packages/splatchar/tools/grown_hand/mri/knuckle_valleys.py``: their averages are 0.80-0.90 mm; no real fist
  has every valley at 1.5 mm).
- **Fist**: the fingertips reach the palm (pad skin within 1.5 mm of palm skin) and, after C3's contact, no skin is
  left more than 0.05 mm inside other skin.
- **Regrowth**: the time to grow the bones (the live path) and the skin (the full path) from new traits.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import grown_hand as G
from . import posing as P

OUT = Path(__file__).resolve().parents[3] / "docs" / "characters" / "grown"
MIN_SKIN = 0.0012
KNUCKLE_TISSUE = (0.0015, 0.005)
KNUCKLE_VALLEYS = 0.0008  # the mean valley depth of the shallowest real fist in the USC scans
# the posing cage's flat triangles sit up to 0.9 mm inside the measured skin on a fingertip and on the palm's
# pads (5th percentile of triangle centres), so two skins that touch read up to about 1.8 mm apart on the cage
TIP_TO_PALM = 0.002


def founder():
    """A family founder's skin source (the one C3's bench poses)."""
    from splatchar.family import Family, human_species

    from .skin_surface import source_from_family

    fam = Family(human_species())
    fam.add_founder("a", melanin=0.05)
    return source_from_family(fam, "a")


def bone_clearance(model: G.GrownHandModel, skin_hand: np.ndarray, maps=None) -> dict:
    """Least distance from skin vertices to any (posed) bone, and how many come nearer than ``MIN_SKIN``."""
    h = model.hand
    X = h.bone_transforms(maps)
    d = np.full(len(skin_hand), np.inf)
    for b in h.bones:
        if b in ("radius", "ulna"):  # the forearm's skin eases onto the member's: gated with the body
            continue
        d = np.minimum(d, h.bone_distance(b, skin_hand, X[b]))
    keep = skin_hand[:, 0] > G.SEAM[0]  # the grown part (proximal of it the member's forearm skin takes over)
    d = d[keep]
    return {"min_mm": round(float(d.min()) * 1e3, 3), "below_skin": int((d < MIN_SKIN - 1e-5).sum()),
            "pass": bool(d.min() >= MIN_SKIN - 1e-5)}


def knuckles(model: G.GrownHandModel, skin_hand: np.ndarray, maps) -> dict:
    """In the fist: soft tissue over each metacarpal head, out between its axis and the back of the hand (where a
    fist's knuckles show), and how deep the valley between neighbouring knuckles is: the skin's profile from one
    top to the next, its dip below the lower of the highs either side (the knuckles sit on an arc, so a fixed
    direction would compare one knuckle with another's flank)."""
    h = model.hand
    tops, dirs, tissue = {}, {}, {}
    ys = {f: h.joint_pos[h.joints.index(f"{f}1"), 1] for f in G_FINGERS}
    for f in G_FINGERS:
        mc = h.bones[f"mc_{f}"]
        fr = h.frames[f"mc_{f}"]
        a = fr.axes[0] + fr.axes[1]
        a = a / np.linalg.norm(a)
        head = float((mc @ a).max())
        near = skin_hand[(np.abs(skin_hand[:, 1] - ys[f]) < 0.0025) & (skin_hand @ a > head - 0.01)]
        if not len(near):
            tops[f], dirs[f], tissue[f] = None, a, np.nan
            continue
        k = int(np.argmax(near @ a))
        tops[f], dirs[f], tissue[f] = near[k], a, float(near[k] @ a - head)
    dips = {}
    for f, g in zip(G_FINGERS[:-1], G_FINGERS[1:], strict=True):
        if tops[f] is None or tops[g] is None:
            dips[(f, g)] = np.nan
            continue
        # the skin's height profile from one knuckle top to the next (above their chord, out along the mean of the
        # two directions); the valley's depth is how far the profile drops below the lower of the highs either
        # side of it (a knuckle's prominence, so knuckles on an arc compare fairly)
        n = dirs[f] + dirs[g]
        n = n / np.linalg.norm(n)
        ts = np.linspace(0.0, 1.0, 41)
        prof = np.full(len(ts), np.nan)
        for i, t in enumerate(ts):
            c = tops[f] + (tops[g] - tops[f]) * t
            r = skin_hand - c
            along = r @ n
            perp = np.linalg.norm(r - np.outer(along, n), axis=1)
            on = (perp < 0.0015) & (np.abs(along) < 0.01)
            if on.any():
                prof[i] = along[on].max()
        best = 0.0 if np.isfinite(prof).sum() >= 3 else np.nan  # nothing measured: NaN, never a flat valley
        for i in range(1, len(ts) - 1):
            if np.isnan(prof[i]):
                continue
            best = max(best, min(np.nanmax(prof[:i + 1]), np.nanmax(prof[i:])) - prof[i])
        dips[(f, g)] = best
    out = {}
    for i, f in enumerate(G_FINGERS):
        d = [dips[p] for p in dips if f in p]
        proud = float(np.nanmin(d))
        out[f] = {"tissue_mm": round(tissue[f] * 1e3, 2), "proud_mm": round(proud * 1e3, 2),
                  "pass": bool(KNUCKLE_TISSUE[0] <= tissue[f] <= KNUCKLE_TISSUE[1])}
    mean = float(np.nanmean(list(dips.values())))
    out["valleys_mm"] = {"mean": round(mean * 1e3, 2), "each": [round(float(v) * 1e3, 2) for v in dips.values()],
                         "pass": bool(mean >= KNUCKLE_VALLEYS)}
    out["pass"] = all(bool(v["pass"]) for v in out.values() if isinstance(v, dict))
    return out


G_FINGERS = ("index", "middle", "ring", "pinky")


def tips_reach_palm(model: G.GrownHandModel, skin_hand: np.ndarray) -> dict:
    """Each fingertip pad's nearest palm skin (skin bound to the palm's bones), in the pose. The ball of the thumb
    counts as palm: on the measured skin the index and middle fingertips come to rest against it, as they do in
    a real fist."""
    from scipy.spatial import KDTree

    h = model.hand
    names = list(h.bones)
    first = model.bind[0][:, 0]
    palm_ids = [names.index(b) for b in names if b.startswith(("mc_", "capitate", "hamate", "pisiform",
                                                                "trapez", "scaphoid", "lunate", "triquetrum"))
                ]
    on_palm = np.isin(first, palm_ids) & (model.skin[:, 0] > 0.01)
    # the cage's vertices lie millimetres apart, so both skins are sampled across their triangles (a point every
    # quarter edge): vertex to vertex would read a gap where the surfaces touch
    k = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)], float) / 4.0

    def spread(tris):
        return (skin_hand[tris][:, None] * k[None, :, :, None]).sum(2).reshape(-1, 3)

    tree = KDTree(spread(model.faces[on_palm[model.faces].all(1)]))
    out = {}
    for f in G_FINGERS:
        pad = spread(model.faces[(first[model.faces] == names.index(f"dp_{f}")).all(1)])
        d = float(tree.query(pad)[0].min())
        out[f] = {"mm": round(d * 1e3, 2), "pass": bool(d <= TIP_TO_PALM)}
    out["pass"] = all(bool(v["pass"]) for v in out.values() if isinstance(v, dict))
    return out


def pictures(out: Path, model, rest_world: np.ndarray, faces, fist_world=None, fist_maps=None, px: int = 360):
    """Labelled clay views of the whole hand: rest palm / back / thumb side, the fist's back / side / front, and
    the posed bones."""
    from splatchar.preview import rasterize, write_png

    ax = model.xf[:3, :3].T  # rows: hand x, y, z in world
    o = model.xf[:3, 3]
    c = o + ax[0] * 0.07
    skin = (0.86, 0.72, 0.62)
    views = {"palm": ((0, 0, -1), (1, 0, 0)), "back": ((0, 0, 1), (1, 0, 0)), "thumb side": ((0, -1, 0), (1, 0, 0)),
             "front": ((-1, 0, 0), (0, 0, -1))}

    def shot(pts, tris, view, label, extra=()):
        fw = np.asarray(views[view][0], float) @ ax
        up = np.asarray(views[view][1], float) @ ax
        img = rasterize([(pts, tris, skin), *extra], (fw, up), size=px, center=c, extent=0.115)
        return label_image(img, label)

    row = [shot(rest_world, faces, v, f"REST {v.upper()}") for v in ("palm", "back", "thumb side")]
    write_png(out / "rest_hand.png", np.concatenate(row, 1))
    if fist_world is not None:
        h = model.hand
        X = h.bone_transforms(fist_maps)
        bones = [(model.to_world(h.bones[b] @ X[b][:3, :3].T + X[b][:3, 3]), h.faces[b], (0.95, 0.93, 0.86))
                 for b in h.bones]
        row = [shot(fist_world, faces, v, f"FIST {v.upper()}") for v in ("back", "thumb side", "front")]
        fw = np.asarray(views["thumb side"][0], float) @ ax
        up = np.asarray(views["thumb side"][1], float) @ ax
        row.append(label_image(rasterize(bones, (fw, up), size=px, center=c, extent=0.115), "FIST BONES"))
        write_png(out / "fist_hand.png", np.concatenate(row, 1))


# a 5x7 bitmap font for picture labels (capitals, digits, a few marks)
_FONT = {
    "A": "01110100011000111111100011000110001", "B": "11110100011000111110100011000111110",
    "C": "01110100011000010000100001000101110", "D": "11110100011000110001100011000111110",
    "E": "11111100001000011110100001000011111", "F": "11111100001000011110100001000010000",
    "G": "01110100011000010111100011000101111", "H": "10001100011000111111100011000110001",
    "I": "01110001000010000100001000010001110", "K": "10001100101010011000101001001010001",
    "L": "10000100001000010000100001000011111", "M": "10001110111010110001100011000110001",
    "N": "10001110011010110011100011000110001", "O": "01110100011000110001100011000101110",
    "P": "11110100011000111110100001000010000", "R": "11110100011000111110101001001010001",
    "S": "01111100001000001110000010000111110", "T": "11111001000010000100001000010000100",
    "U": "10001100011000110001100011000101110", "V": "10001100011000110001100010101000100",
    "W": "10001100011000110101101011101110001", "Y": "10001100010101000100001000010000100",
    " ": "0" * 35, "-": "00000000000000011111000000000000000", ".": "0" * 30 + "00100",
}
for _d, _g in zip("0123456789", ("01110100011001110101110011000101110", "00100011000010000100001000010001110",
                                 "01110100010000100010001000100011111", "11111000100010000010000011000101110",
                                 "00010001100101010010111110001000010", "11111100001111000001000011000101110",
                                 "00110010001000011110100011000101110", "11111000010001000100010000100001000",
                                 "01110100011000101110100011000101110", "01110100011000101111000010001001100"),
                  strict=True):
    _FONT[_d] = _g


def label_image(img: np.ndarray, text: str, scale: int = 3) -> np.ndarray:
    """Write ``text`` in the top-left corner of an RGB image (0..1 floats)."""
    img = img.copy()
    x0 = y0 = 8
    for ch in text.upper():
        g = _FONT.get(ch, _FONT[" "])
        bits = np.array([int(b) for b in g], bool).reshape(7, 5)
        big = np.kron(bits, np.ones((scale, scale), bool))
        h, w = big.shape
        if x0 + w >= img.shape[1]:
            break
        img[y0:y0 + h, x0:x0 + w][big] = (0.95, 0.95, 0.95)
        x0 += w + scale
    return img


def run(out: Path = OUT, fist: bool = True, shell_map=None) -> dict:
    """The gates and pictures; ``shell_map`` (``orrunrender.shell.ShellMap``) is needed for the fist."""
    from splatchar.grown import GrownHand

    out.mkdir(parents=True, exist_ok=True)
    src = founder()
    params = G.member_params(src)
    t = time.time()
    GrownHand.grow(params)
    t_bones = time.time() - t
    t = time.time()
    model = G.grow_member_hand(src)
    t_skin = time.time() - t
    gs = G.grown_source(src, model)
    sex = params.sex
    rep: dict = {"member": src.name, "params": {"hand_length_mm": round(params.hand_length * 1e3, 1),
                                                "hand_breadth_mm": round(params.hand_breadth * 1e3, 1),
                                                "digit_ratio": round(params.digit_ratio, 3), "sex": sex},
                 "regrow_s": {"bones": round(t_bones, 3), "skin": round(t_skin, 1)},
                 "skin": {"vertices": int(len(model.skin)), "triangles": int(len(model.faces))}}
    rep["shape"] = G.shape_gate(model, sex)
    rep["containment"] = {"rest": bone_clearance(model, model.skin)}
    fist_world = fist_maps = None
    if fist:
        cp = G.GrownHandPose.for_model(gs, model, shell_map=shell_map)
        W = G.fist(gs, model)
        t = time.time()
        ps = cp.pose(W)
        rep["fist_pose_s"] = round(time.time() - t, 1)
        fist_maps = cp.hand_world(W)
        posed_ctrl = cp.last_ctrl
        rep["containment"]["fist"] = bone_clearance(model, posed_ctrl, fist_maps)
        sheet = model.to_hand(ps.closed)
        far = model.to_hand(cp.surface.points)[:, 0] > G.SHELL_REACH  # the seam to the unposed forearm aside
        rep["containment"]["fist_sheet"] = bone_clearance(model, sheet[far], fist_maps)
        rep["knuckles"] = knuckles(model, model.to_hand(ps.closed), fist_maps)  # the sheet: finer than the cage
        # an independent check with a wide reach (the contact passes search only a few mm): skin anywhere still
        # inside other skin, on the whole closed sheet
        faces = np.asarray(cp.surface.faces, np.int64)
        deep = P.penetration(ps.closed, faces, reach=0.02)[0]
        deep[cp.rest_inside] = 0.0
        rep["fist_check"] = {"inside_other_skin_mm": round(float(deep.max()) * 1e3, 4),
                             "vertices": int((deep > 0.00005).sum()), "pass": bool(deep.max() <= 0.00005 + 1e-9)}
        tips = tips_reach_palm(model, posed_ctrl)
        rep["fist"] = {"tips_to_palm": tips,
                       "crease_left_mm": round(float(ps.solver.get("crease_left_mm", 0.0)), 4),
                       "left_inside_other_skin_mm": round(ps.residual * 1e3, 4),
                       "contact_iterations": int(ps.iterations),
                       "pass": bool(ps.residual <= 0.00005 + 1e-9 and ps.solver.get("crease_left_mm", 0.0) <= 0.05)}
        fist_world = model.to_world(posed_ctrl)
    pictures(out, model, model.to_world(model.skin), model.faces, fist_world, fist_maps)
    gates = [rep["shape"]["pass"], *[v["pass"] for v in rep["containment"].values()]]
    if fist:
        gates += [rep["knuckles"]["pass"], rep["fist"]["pass"], tips["pass"], rep["fist_check"]["pass"]]
    rep["pass"] = all(gates)
    (out / "grown.json").write_text(json.dumps(rep, indent=1))
    return rep
