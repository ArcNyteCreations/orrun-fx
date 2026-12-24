# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes ``src/orrunfx/character/data/people.npz`` from MakeHuman's own files (all CC0, MakeHuman team; face shapes
"faceunits01", CC0). The files sit in the ``anny`` wheel on PyPI (0.6.2):

    pip download anny==0.6.2 --no-deps && unzip anny-*.whl -d anny && python scripts/people_data.py anny/anny/data

What is kept: the body, eyes, lashes, teeth and tongue of the base mesh; the artists' age, sex, weight, face-type and
height shapes at average muscle; the 52 ARKit face shapes. What is not: MakeHuman's genital, breast and buttock shapes
and helper pieces, and anything Anny itself fitted to body scans (its ``shape_calibration``)."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np

AGES, SEXES, WEIGHTS = ("baby", "child", "young", "old"), ("female", "male"), ("minweight", "averageweight", "maxweight")
FACES, HEIGHTS = ("african", "asian", "caucasian"), ("minheight", "maxheight")
PARTS = {"body": "body", "helper-tongue": "tongue", "helper-l-eye": "eye", "helper-r-eye": "eye",
         "helper-l-eyelashes-1": "lashes", "helper-l-eyelashes-2": "lashes", "helper-r-eyelashes-1": "lashes",
         "helper-r-eyelashes-2": "lashes", "helper-lower-teeth": "teeth", "helper-upper-teeth": "teeth"}  # fmt: skip
MASKS = ("lips", "eyelids", "ears", "inside-mouth", "fingernails", "toenails")
OUT = Path(__file__).parents[1] / "src/orrunfx/character/data/people.npz"


def target(path: Path, n: int) -> np.ndarray:
    """A MakeHuman target file (index dx dy dz a line) as (n, 3) moves."""
    text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
    rows = np.array([[float(x) for x in ln.split()] for ln in text.splitlines() if ln.strip() and ln[0] != "#"])
    out = np.zeros((n, 3))
    if not len(rows):  # the base mesh already is this one
        return out
    out[rows[:, 0].astype(int)] = rows[:, 1:]
    return out


def squeeze(shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """16-bit moves and the size of one step per shape (a grown body's largest move is 0.8 m: steps of 0.03 mm)."""
    k = np.maximum(np.abs(shapes).max(axis=(1, 2)), 1e-6) / 32767
    return np.round(shapes / k[:, None, None]).astype(np.int16), k.astype(np.float32)


def masks(folder: Path, uv: np.ndarray, uv_quads: np.ndarray, quads: np.ndarray, body: np.ndarray, n: int) -> np.ndarray:
    """(len(MASKS), n) 0..255: how much of each painted region a point is in, on the body's points."""
    from PIL import Image

    out = np.zeros((len(MASKS), n), np.uint8)
    for k, name in enumerate(MASKS):
        im = np.asarray(Image.open(folder / f"mpfb_{name}.jpg").convert("L"), float)
        at = uv[uv_quads[body]].reshape(-1, 2)
        x = np.clip((at * [im.shape[1], im.shape[0]]).astype(int), 0, np.array(im.shape[::-1]) - 1)
        np.maximum.at(out[k], quads[body].ravel(), im[im.shape[0] - 1 - x[:, 1], x[:, 0]].astype(np.uint8))
    return out


def main(root: Path) -> None:
    v, vt, faces, part_of = [], [], [], []
    group = ""
    for ln in (root / "mpfb2/3dobjs/base.obj").read_text().splitlines():
        w = ln.split()
        if ln.startswith("v "):
            v.append([float(x) for x in w[1:4]])
        elif ln.startswith("vt "):
            vt.append([float(x) for x in w[1:3]])
        elif ln.startswith("g "):
            group = w[1]
        elif ln.startswith("f ") and group in PARTS:
            c = [x.split("/") for x in w[1:]]
            assert len(c) == 4
            faces.append([[int(x[0]) - 1, int(x[1]) - 1] for x in c])
            part_of.append(PARTS[group])
    v, faces = np.array(v), np.array(faces)
    names = sorted(set(PARTS.values()), key=["body", "eye", "teeth", "tongue", "lashes"].index)
    keep, inv = np.unique(faces[..., 0], return_inverse=True)
    used_uv, inv_uv = np.unique(faces[..., 1], return_inverse=True)

    def mm(d: np.ndarray) -> np.ndarray:  # decimetres, Y up, facing +Z -> metres, Z up, facing -Y
        return 0.1 * np.stack([d[:, 0], -d[:, 2], d[:, 1]], 1)

    d = root / "mpfb2/targets/macrodetails"

    def read(p: Path) -> np.ndarray:
        return mm(target(p, len(v)))[keep]

    kind = np.stack([read(d / f"{r}-{s}-{a}.target.gz") for r in FACES for s in SEXES for a in AGES])
    build = np.stack([read(d / f"universal-{s}-{a}-averagemuscle-{w}.target.gz")
                      for s in SEXES for a in AGES for w in WEIGHTS])  # fmt: skip
    tall = np.stack([read(d / f"height/{s}-{a}-averagemuscle-averageweight-{h}.target.gz")
                     for s in SEXES for a in AGES for h in HEIGHTS])  # fmt: skip
    face_files = sorted((root / "faceunits01/targets/faceunits").glob("*.target"))
    face = np.stack([read(p) for p in face_files])
    moved = np.nonzero(np.linalg.norm(face, axis=2).max(0) > 1e-6)[0]
    out = {"points": mm(v)[keep].astype(np.float32), "quads": inv.reshape(-1, 4).astype(np.int32),
           "uv": np.array(vt, np.float32)[used_uv], "uv_quads": inv_uv.reshape(-1, 4).astype(np.int32),
           "part": np.array([names.index(p) for p in part_of], np.uint8), "part_names": np.array(names),
           "face_names": np.array([p.stem for p in face_files]), "face_ids": moved.astype(np.int32),
           "source_ids": keep.astype(np.int32)}  # fmt: skip
    for k, a in (("kind", kind), ("build", build), ("tall", tall), ("face", face[:, moved])):
        out[k], out[k + "_step"] = squeeze(a)
    out["mask_names"] = np.array(MASKS)
    out["masks"] = masks(root / "mpfb2/textures", out["uv"], out["uv_quads"], out["quads"], out["part"] == 0, len(keep))
    np.savez_compressed(OUT, **out)
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB", len(keep), "points", len(faces), "faces", len(moved), "in the face")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
