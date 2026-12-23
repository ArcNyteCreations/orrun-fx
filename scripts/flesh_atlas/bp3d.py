# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads named shapes [mm] out of a BodyParts3D 4.0 zip of OBJ files."""
import zipfile

import numpy as np


def load(path, names):
    """name -> (vertices, faces); pieces that share a name are joined."""
    want, out = set(names), {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if not n.endswith(".obj"):
                continue
            with z.open(n) as f:
                head = f.read(2000).decode("utf8", "replace")
            name = next((ln.split(":", 1)[1].strip() for ln in head.splitlines() if "English name" in ln), "")
            if name not in want:
                continue
            lines = z.read(n).decode("utf8", "replace").splitlines()
            v = np.array([ln.split()[1:4] for ln in lines if ln.startswith("v ")], float)
            f = np.array([[p.split("/")[0] for p in ln.split()[1:4]] for ln in lines if ln.startswith("f ")], int) - 1
            out.setdefault(name, []).append((v, f))
    missing = want - set(out)
    if missing:
        raise SystemExit(f"not in the zip: {sorted(missing)}")
    return {k: (np.concatenate([v for v, _ in p]), np.concatenate([f + o for (_, f), o in zip(p, np.cumsum([0] + [len(v) for v, _ in p]))]))
            for k, p in out.items()}
