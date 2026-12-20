# SPDX-License-Identifier: GPL-3.0-or-later
"""Real bone surfaces for the grown body's detail layer: every Z-Anatomy bone mesh (not the round-cone chains of
``zanatomy_mhr.json``), retargeted onto MHR's neutral body with the same map as tools/zanatomy/build_body.py and
stored in its carrying MHR joint's bind frame, so a member's grown skeleton carries it like the skin.

    python -I tools/grown_body/build_bone_surfaces.py zdump.npz src/splatchar/data/mhr_neutral.json out.npz

Z-Anatomy (CC BY-SA 4.0, from BodyParts3D CC BY-SA 2.1 JP); the output is CC BY-SA 4.0 too.
Owner rule 2026-12-20: bone shape comes from real bone surfaces only, never cones or rods."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zanatomy"))
import build_body as B  # noqa: E402

# bones the skin can show (superficial somewhere on an adult); deep ones (ossicles, sinuses, carpals' palm side)
# stay out to keep the file small
SHOW = (
    "clavicle",
    "sternum",
    "manubrium",
    "scapula",
    "hip bone",
    "sacrum",
    "coccyx",
    "femur",
    "patella",
    "tibia",
    "fibula",
    "humerus",
    "ulna",
    "radius",
    "rib",
    "costal cartilage",
    "vertebra",
    "skull",
    "mandible",
    "frontal",
    "parietal",
    "occipital",
    "temporal",
    "zygomatic",
    "maxilla",
    "nasal bone",
    "calcaneus",
    "talus",
    "metatarsal",
    "cuboid",
    "navicular",
    "cuneiform",
    "metacarpal",
    "phalan",
    "hyoid",
    "thyroid cartilage",
)


def decimate(v, t, cell):
    """Vertex clustering on a ``cell`` grid: keeps the surface's shape at that scale, drops tiny triangles."""
    key = np.floor(v / cell).astype(np.int64)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    nv = inv.max() + 1
    vv = np.zeros((nv, 3))
    np.add.at(vv, inv, v)
    vv /= np.bincount(inv, minlength=nv)[:, None]
    tt = inv[t]
    keep = (tt[:, 0] != tt[:, 1]) & (tt[:, 1] != tt[:, 2]) & (tt[:, 0] != tt[:, 2])
    tt = tt[keep]
    return vv, tt


# soft tissue the skin can show: every muscle, tendon and aponeurosis except wrappers that only follow other parts
# (fasciae, bursae, tendon sheaths, retinacula) and the parts of the head and hand (face phase; no hand work)
MUSCLE_SKIP = (
    "fascia",
    "bursa",
    "sheath",
    "retinacul",
    "ligament",
    "of hand",
    "pollicis",
    "digiti minimi",
    "lumbrical",
    "interosse",
    "orbicularis",
    "levator labii",
    "zygomaticus",
    "masseter",
    "temporalis",
    "buccinator",
    "mentalis",
    "nasalis",
    "depressor",
    "risorius",
    "procerus",
    "frontal belly",
    "occipital belly",
    "auricular",
    "tongue",
    "glossus",
    "pharyn",
    "laryn",
    "aryten",
    "palat",
    "uvula",
    "stapedius",
    "tensor tympani",
    "epicranial",
)


def muscles(dump, mhr, out, cell=0.002):
    """Muscle surfaces in the rest (MHR neutral) world frame, metres; a member carries them with the skin's weights."""
    B.load(dump, mhr)
    R = B.Retarget()
    R.build_correction()
    names, verts, faces = [], [], []
    for _i, r in enumerate(B.META):
        n = str(r[1])
        eye = n.split(" muscle")[0] in [
            f"{a} {b}" for a in ("Superior", "Inferior", "Medial", "Lateral") for b in ("oblique", "rectus")
        ]
        if str(r[0]) != "muscle" or eye or any(k in n.lower() for k in MUSCLE_SKIP):
            continue
        v = R.correct(R.map(B.V(n), B.skin_classes(n)))
        v, t = decimate(v, np.asarray(B.T(n), np.int64), cell)
        if len(t) < 4:
            continue
        names.append(n)
        verts.append(v.astype(np.float32))
        faces.append(t.astype(np.int32))
    off = np.cumsum([0] + [len(v) for v in verts])
    foff = np.cumsum([0] + [len(f) for f in faces])
    np.savez_compressed(
        out,
        names=np.array(names),
        vert_offsets=off,
        face_offsets=foff,
        verts=np.vstack(verts),
        faces=np.vstack(faces),
        license=np.array("CC-BY-SA-4.0 (Z-Anatomy, BodyParts3D)"),
    )
    print(len(names), "muscles", off[-1], "verts", foff[-1], "faces")


def main(dump, mhr, out, cell=0.0015):
    B.load(dump, mhr)
    R = B.Retarget()
    R.build_correction()
    inv = {j: np.linalg.inv(b) for j, b in B.MBIND.items()}
    names, joints, verts, faces = [], [], [], []
    for b in B.bone_names():
        if not any(k in b.lower() for k in SHOW):
            continue
        j = B.bone_joint(b, R.L)
        if j is None:
            continue
        v = R.correct(R.map(B.V(b), B.joint_classes(j)))
        v, t = decimate(v, np.asarray(B.T(b), np.int64), cell)
        if len(t) < 4:
            continue
        names.append(b)
        joints.append(j)
        verts.append((v @ inv[j][:3, :3].T + inv[j][:3, 3]).astype(np.float32))
        faces.append(t.astype(np.int32))
    off = np.cumsum([0] + [len(v) for v in verts])
    foff = np.cumsum([0] + [len(f) for f in faces])
    np.savez_compressed(
        out,
        names=np.array(names),
        joints=np.array(joints),
        vert_offsets=off,
        face_offsets=foff,
        verts=np.vstack(verts),
        faces=np.vstack(faces),
        license=np.array("CC-BY-SA-4.0 (Z-Anatomy, BodyParts3D)"),
    )
    print(len(names), "bones", off[-1], "verts", foff[-1], "faces")


if __name__ == "__main__":
    if sys.argv[1] == "--muscles":
        muscles(*sys.argv[2:5])
    else:
        main(*sys.argv[1:4])
