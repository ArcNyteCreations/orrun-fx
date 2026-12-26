# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``src/orrunfx/character/core/data/grown_hand_bones.npz``: the bones a grown hand is made from (P1 of "grow bodies from
anatomy", docs/characters/grown/README.md).

    python -I scripts/anatomy/grown_hand/build_hand_bones.py zhand.npz OpenHands_data_v4.mat \
        src/orrunfx/character/core/data/grown_hand_bones.npz

Inputs:

- ``zhand.npz`` from ``dump_hand.py``: Z-Anatomy's left hand and wrist bones (CC BY-SA 4.0, based on BodyParts3D,
  CC BY-SA 2.1 JP). They give the carpals, the five metacarpals, the thumb's phalanges and the end of the radius
  and ulna, and where everything sits (one real body).
- ``OpenHands_data_v4.mat`` from https://github.com/abel-research/OpenHands (CC BY-SA 4.0; Munyebvu et al. 2024,
  Annals of Biomedical Engineering, doi:10.1007/s10439-024-03560-7): the mean shape and principal modes of the
  phalanges of the index to little fingers, from CT scans of ten adults. These replace Z-Anatomy's coarse phalanges
  (1.5-2.4 mm edges; OpenHands 0.7-0.9 mm).

Each OpenHands phalanx is placed by fitting it (rigid plus scale, both ways nearest point) onto Z-Anatomy's
phalanx of the same finger: 0.9-1.6 mm RMS, about Z-Anatomy's own edge length. That fit gives each finger's frame
(OpenHands x is across the finger, y towards the back, z along it) and the subject's size against the OpenHands
mean. The fingers are then laid out straight as OpenHands assembles them, from their knuckle (MCP) centre along
their metacarpal: the rest hand is flat, the pose MHR's rig uses.

Output (metres, the left hand's rest frame: origin at the wrist's centre of rotation, x along the hand to the
middle finger's knuckle, y across the palm towards the index finger, z = x cross y):

- ``bones``: names; ``v_<bone>``/``f_<bone>``: each bone's closed triangle mesh;
- ``modes_<bone>`` (6, n, 3) float16: OpenHands principal modes 1-6 at one standard deviation, in the rest frame
  (fingers 2-5 only);
- ``joints`` (names), ``joint_parent`` (index, -1 for the wrist), ``joint_pos`` (J, 3), ``joint_axes`` (J, 3, 3)
  rows = flexion axis (positive flexion curls toward the palm), abduction axis, long axis of the bone it moves;
  ``joint_bones``: the bone each joint moves.
"""

import sys

import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

FINGERS = {
    "index": ("Index", "second"),
    "middle": ("Middle", "third"),
    "ring": ("Ring", "fourth"),
    "pinky": ("Little", "fifth"),
}
ORDINAL = {"thumb": "first", "index": "second", "middle": "third", "ring": "fourth", "pinky": "fifth"}
MC = {"thumb": "First", "index": "Second", "middle": "Third", "ring": "Fourth", "pinky": "Fifth"}
CARPALS = ("Capitate", "Hamate", "Lunate", "Pisiform", "Scaphoid", "Trapezium", "Trapezoid", "Triquetrum")
FOREARM_KEEP = 0.07  # keep the last 7 cm of the radius and ulna (the wrist's shape and the ulnar head)
N_MODES = 6


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def weld(v, f):
    u, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    return u, inv.reshape(-1)[f].reshape(-1, 3), inv.reshape(-1)


def kabsch(a, b):
    """Similarity (s, R, t) taking points a onto b (least squares)."""
    ca, cb = a.mean(0), b.mean(0)
    a0, b0 = a - ca, b - cb
    u, s, vt = np.linalg.svd(a0.T @ b0)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = (u @ d @ vt).T
    sc = (s * np.diag(d)).sum() / (a0**2).sum()
    return sc, r, cb - sc * r @ ca


def icp(src, dst, iters=60):
    """Both-ways nearest point similarity fit of src onto dst, from the best of the principal-axis starts."""
    tree = cKDTree(dst)
    c = dst.mean(0)
    _u, _s, vt = np.linalg.svd(dst - c, full_matrices=False)
    best = None
    for sx in (1, -1):
        for sy in (1, -1):
            for swap in (False, True):
                a, b = (vt[2], vt[1]) if swap else (vt[1], vt[2])
                r0 = np.stack([sx * a, sy * b, np.cross(sx * a, sy * b)], 1)
                for flip in (1, -1):
                    r = r0 @ np.diag([flip, 1.0, flip])
                    s, t = 1.0, c - r @ src.mean(0)
                    for _ in range(iters):
                        p = s * src @ r.T + t
                        _d, i = tree.query(p)
                        _d2, i2 = cKDTree(p).query(dst)
                        s, r, t = kabsch(np.vstack([src, src[i2]]), np.vstack([dst[i], dst]))
                    p = s * src @ r.T + t
                    e = np.sqrt((tree.query(p)[0] ** 2).mean() / 2 + (cKDTree(p).query(dst)[0] ** 2).mean() / 2)
                    if best is None or e < best[3]:
                        best = (s, r, t, e)
    return best


def sphere_fit(p):
    """Least-squares sphere through points: centre, radius."""
    a = np.c_[2 * p, np.ones(len(p))]
    b = (p**2).sum(1)
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))


def head(v, axis, frac=0.18, base=False):
    """The vertices of a long bone's distal (or proximal) end, ``frac`` of its length."""
    s = v @ axis
    lo, hi = s.min(), s.max()
    return v[s < lo + frac * (hi - lo)] if base else v[s > hi - frac * (hi - lo)]


def long_axis(v, toward):
    c = v.mean(0)
    ax = np.linalg.svd(v - c, full_matrices=False)[2][0]
    return ax if ax @ toward > 0 else -ax


def main(zpath, mpath, out):
    z = np.load(zpath)
    names = [str(n) for n in z["meta"]]

    def zb(name):
        k = names.index(name)
        v, f = weld(z[f"v{k}"].astype(np.float64), z[f"t{k}"].astype(np.int64))[:2]
        # the left side's objects are mirrored in Blender (negative scale): their triangles wind inward
        vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
        return v, (f[:, ::-1] if vol < 0 else f)

    mat = sio.loadmat(mpath, squeeze_me=True, struct_as_record=False)
    bones: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    modes: dict[str, np.ndarray] = {}
    for c in CARPALS:
        bones[c.lower()] = zb(f"{c} bone.l")
    for f, m in MC.items():
        bones[f"mc_{f}"] = zb(f"{m} metacarpal bone.l")
    bones["pp_thumb"] = zb("Proximal phalanx of first finger of hand.l")
    bones["dp_thumb"] = zb("Distal phalanx of first finger of hand.l")

    # the wrist's centre of rotation: the head of the capitate (its proximal pole)
    cap = bones["capitate"][0]
    mc3 = bones["mc_middle"][0]
    hand_dir = unit(mc3.mean(0) - cap.mean(0))
    wrist = sphere_fit(head(cap, hand_dir, 0.3, base=True))[0]

    # knuckle centres: spheres through each metacarpal head's distal cap
    mcp, mc_axis = {}, {}
    for f in MC:
        v = bones[f"mc_{f}"][0]
        a = long_axis(v, v.mean(0) - wrist)
        mc_axis[f] = a
        mcp[f] = sphere_fit(head(v, a, 0.15))[0]

    # rest frame: x wrist -> middle knuckle, y towards the index (pinky -> index), z = x cross y
    x = unit(mcp["middle"] - wrist)
    y = mcp["index"] - mcp["pinky"]
    y = unit(y - x * (y @ x))
    zax = np.cross(x, y)
    rot = np.stack([x, y, zax])  # rows: world -> rest frame

    def to_rest(p):
        return (np.asarray(p) - wrist) @ rot.T

    for k in list(bones):
        v, f = bones[k]
        bones[k] = (to_rest(v), f)
    mcp = {k: to_rest(v) for k, v in mcp.items()}
    mc_axis = {k: v @ rot.T for k, v in mc_axis.items()}

    # the palm faces the side the curled Z-Anatomy fingertips lie on
    tips = np.mean([to_rest(zb(f"Distal phalanx of {ORDINAL[f]} finger of hand.l")[0]).mean(0) for f in FINGERS], 0)
    knuck = np.mean([mcp[f] for f in FINGERS], 0)
    palm = np.sign((tips - knuck) @ np.array([0, 0, 1.0])) * np.array([0, 0, 1.0])  # +-z

    jn, jp, jpos, jax, jbone = [], [], [], [], []

    def joint(name, parent, pos, palmar, along, bone):
        """A joint turning ``bone``: flexion about cross(along, palmar) moves the bone's tip towards ``palmar``."""
        along = unit(along)
        flex = unit(np.cross(along, palmar))
        jn.append(name)
        jp.append(jn.index(parent) if parent else -1)
        jpos.append(pos)
        jax.append(np.stack([flex, np.cross(along, flex), along]))  # rows: flexion, back (dorsal), long axis
        jbone.append(bone)

    joint("wrist", None, np.zeros(3), palm, np.array([1.0, 0, 0]), "palm")

    fit_report = {}
    for f, (oh, ordn) in FINGERS.items():
        F = mat[oh]
        segs = [F.meanPP, F.meanMP, F.meanDP]
        soup = np.concatenate([s.vertices for s in segs])
        ev = F.eigenVect.reshape(len(soup), 3, -1)  # interleaved xyz, segments in PP, MP, DP order
        sd = np.asarray(F.stdev, np.float64)
        # placement: OpenHands PP onto Z-Anatomy's PP (mm -> m)
        zpp = to_rest(zb(f"Proximal phalanx of {ordn} finger of hand.l")[0])
        pv, _pf, _ = weld(F.meanPP.vertices / 1000.0, F.meanPP.faces.astype(np.int64) - 1)
        s, r, t, e = icp(pv, zpp)
        fit_report[f] = (s, e)
        # straighten: the finger's long axis (OpenHands z) along its metacarpal, its back (OpenHands +y, decided
        # from the palm side) away from the palm, its across axis (OpenHands x) kept in the palm's plane
        along = mc_axis[f]
        back = -palm - along * (-palm @ along)
        back = unit(back)
        oy = r[:, 1]
        sign_y = 1.0 if oy @ back > 0 else -1.0  # OpenHands +y is the back of the finger if this is +1
        across = np.cross(back * sign_y, along)  # OpenHands x direction in the rest frame
        R = np.stack([across, back * sign_y, along], 1)  # OpenHands axes -> rest frame
        # keep the fitted PP base's offset from the knuckle centre (the MCP joint gap), in the finger's frame
        base_local = r.T @ (mcp[f] - t) / s  # knuckle centre in OpenHands PP coordinates (m)
        T = mcp[f] - s * R @ base_local
        off = 0
        for seg, bn in zip(segs, ("pp", "mp", "dp"), strict=True):
            n = len(seg.vertices)
            v, fa, inv = weld(seg.vertices / 1000.0, seg.faces.astype(np.int64) - 1)
            vv = s * v @ R.T + T
            bones[f"{bn}_{f}"] = (vv, fa)
            # modes at one standard deviation (soup rows -> welded vertices), in the rest frame
            mo = ev[off : off + n, :, :N_MODES] * sd[:N_MODES] / 1000.0 * s  # (n, 3, k) metres
            acc = np.zeros((len(v), 3, N_MODES))
            np.add.at(acc, inv, mo)
            acc /= np.bincount(inv, minlength=len(v))[:, None, None]
            modes[f"{bn}_{f}"] = np.einsum("ij,njk->knj", R, acc).astype(np.float16)
            off += n
        # joints: MCP at the knuckle centre; PIP and DIP at the centre of the proximal bone's head
        pp, mp = bones[f"pp_{f}"][0], bones[f"mp_{f}"][0]
        pip = sphere_fit(head(pp, along, 0.12))[0]
        dip = sphere_fit(head(mp, along, 0.12))[0]
        # joint centres sit on the bone's axis line (the sphere fit of a condyle drifts sideways)
        pip = _on_axis(pp, along, pip)
        dip = _on_axis(mp, along, dip)
        tip = bones[f"dp_{f}"][0][np.argmax(bones[f"dp_{f}"][0] @ along)]
        joint(f"{f}1", "wrist", mcp[f], palm, along, f"pp_{f}")
        joint(f"{f}2", f"{f}1", pip, palm, along, f"mp_{f}")
        joint(f"{f}3", f"{f}2", dip, palm, along, f"dp_{f}")
        joint(f"{f}_null", f"{f}3", _on_axis(bones[f"dp_{f}"][0], along, tip), palm, along, "")

    # the thumb: Z-Anatomy's own bones and posture
    m1 = bones["mc_thumb"][0]
    a1 = long_axis(m1, m1.mean(0))
    a1 = a1 if (m1 @ a1).max() - (bones["trapezium"][0].mean(0) @ a1) > 0 else -a1
    cmc = m1[np.argsort(m1 @ a1)[: max(8, len(m1) // 10)]].mean(0)
    p1 = bones["pp_thumb"][0]
    ap = long_axis(p1, p1.mean(0) - mcp["thumb"])
    d1 = bones["dp_thumb"][0]
    ad = long_axis(d1, d1.mean(0) - p1.mean(0))
    ip = _on_axis(p1, ap, sphere_fit(head(p1, ap, 0.15))[0])
    ttip = d1[np.argmax(d1 @ ad)]
    # the thumb's pad faces half way between the palm and the fingers (it is turned about 90 degrees against them
    # at the carpometacarpal joint); flexion curls it that way
    tpalm = unit(palm - np.array([0, 1.0, 0]))
    joint("thumb1", "wrist", cmc, tpalm, a1, "mc_thumb")
    joint("thumb2", "thumb1", mcp["thumb"], tpalm, ap, "pp_thumb")
    joint("thumb3", "thumb2", ip, tpalm, ad, "dp_thumb")
    joint("thumb_null", "thumb3", ttip, tpalm, ad, "")

    # the end of the forearm bones
    for b, zn in (("radius", "Radius.l"), ("ulna", "Ulna.l")):
        v, f = zb(zn)
        v = to_rest(v)
        keep = v[:, 0] > -FOREARM_KEEP
        tri = f[keep[f].all(1)]
        used, inv = np.unique(tri, return_inverse=True)
        bones[b] = _cap(v[used], inv.reshape(-1, 3))

    data = {
        "bones": np.array(list(bones)),
        "joints": np.array(jn),
        "joint_parent": np.array(jp, np.int32),
        "joint_pos": np.array(jpos, np.float32),
        "joint_axes": np.array(jax, np.float32),
        "joint_bones": np.array(jbone),
        "palm": palm.astype(np.float32),
    }
    for k, (v, f) in bones.items():
        data[f"v_{k}"] = v.astype(np.float32)
        data[f"f_{k}"] = f.astype(np.int32)
    for k, m in modes.items():
        data[f"modes_{k}"] = m
    np.savez_compressed(out, **data)
    for f, (s, e) in fit_report.items():
        print(f"{f}: OpenHands -> Z-Anatomy proximal phalanx scale {s:.3f}, RMS {e * 1000:.2f} mm")
    print(f"{len(bones)} bones, {len(jn)} joints -> {out}")


def _cap(v, f):
    """Close a cut mesh: each boundary loop gets a fan to its centroid (wound like the mesh)."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = {tuple(x) for x in e.tolist()}
    border = [(a, b) for a, b in e.tolist() if (b, a) not in key]  # half-edges with no twin
    nxt = dict(border)
    seen, faces, verts = set(), [f], [v]
    n = len(v)
    for start in list(nxt):
        if start in seen:
            continue
        loop, a = [], start
        while a not in seen:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        c = v[loop].mean(0)
        verts.append(c[None])
        faces.append(np.array([[b, a, n] for a, b in zip(loop, loop[1:] + loop[:1], strict=True)]))
        n += 1
    return np.concatenate(verts), np.concatenate(faces)


def _on_axis(v, axis, p):
    """``p`` moved onto the bone's central line (through its centroid along ``axis``)."""
    c = v.mean(0)
    return c + axis * ((p - c) @ axis)


if __name__ == "__main__":
    main(*sys.argv[1:4])
