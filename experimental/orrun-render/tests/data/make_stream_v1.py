"""Writes stream_v1.zip (an orrunfx.stream/1 folder of splats, kind "splats") and stream_v1_expected.npz for
test_streamed.py. Run from the main repo (with orrunfx.core.stream that takes attrs, PR 281 on):
python experimental/orrun-render/tests/data/make_stream_v1.py experimental/orrun-render/tests/data

The splat attributes per level (scale, rot, opacity, Cd, center, material, shell; names agreed with the
compiled core for stream.build_splats) are lod.SplatLOD's, written beside a one-bucket stream.build, whose
tree is the same as SplatLOD's (asserted)."""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from orrunfx.core import stream
from orrunfx.core.lod import SplatLOD

rng = np.random.default_rng(7)
# a wavy ground of surfels (+z up) and a ball of surfels on it
g = 96
u, v = np.meshgrid(np.linspace(-2, 2, g), np.linspace(-2, 2, g))
z = 0.08 * np.sin(2.5 * u) * np.cos(2.0 * v)
pg = np.stack([u.ravel(), v.ravel(), z.ravel()], 1)
nb = 3000
d = rng.normal(size=(nb, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
pb = np.array([0.4, 0.3, 0.55]) + 0.45 * d
p = np.concatenate([pg, pb]).astype(np.float32)
n = len(p)
nrm = np.concatenate([np.tile([0, 0, 1.0], (len(pg), 1)), d])
# rotation taking +z to the normal (wxyz)
axis = np.cross([0, 0, 1.0], nrm); s = np.linalg.norm(axis, axis=1); c = nrm[:, 2]
half = np.arctan2(s, c) / 2
ax = np.where(s[:, None] > 1e-9, axis / np.maximum(s, 1e-12)[:, None], [1, 0, 0])
rot = np.concatenate([np.cos(half)[:, None], ax * np.sin(half)[:, None]], 1).astype(np.float32)
sig = np.concatenate([np.full(len(pg), 4.0 / g * 0.6), np.full(nb, 0.45 * np.sqrt(4 * np.pi / nb) * 0.6)])
scale = np.stack([sig, sig, np.zeros(n)], 1).astype(np.float32)
col = np.concatenate([np.tile([0.55, 0.5, 0.4], (len(pg), 1)), np.tile([0.2, 0.45, 0.7], (nb, 1))])
col = (col * rng.uniform(0.85, 1.15, (n, 1))).astype(np.float32)
op = rng.uniform(0.85, 1.0, n).astype(np.float32)
mat = np.where(np.arange(n) < len(pg), 0, 1).astype(np.int32)
shell = np.where(np.arange(n) < len(pg), 0, 1).astype(np.int32)
chunk = 1024
radius = 3.0 * scale.max(1)
out = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "stream_v1"
    lod = stream.build(p, radius, chunk=chunk, folder=folder, attrs={"Cd": col})
    sl = SplatLOD(p, scale, rot, col, op, mat, shell, chunk=chunk).surface
    assert len(lod.levels) >= len(sl.lod.levels)
    meta = json.loads((folder / "meta.json").read_text())
    top = len(sl.lod.levels) - 1
    files = {"center": ("f32", "<f4"), "scale": ("f32", "<f4"), "rot": ("f32", "<f4"), "opacity": ("f32", "<f4"),
             "Cd": ("f16", "<f2"), "material": ("i32", "<i4"), "shell": ("u8", "|u1")}
    src = {"center": "center", "scale": "scale", "rot": "rot", "opacity": "opacity", "Cd": "color",
           "material": "material", "shell": "shell"}
    for lev in range(meta["levels"]):
        s_lv, at = sl.lod.levels[min(lev, top)], sl.attrs[min(lev, top)]
        assert np.array_equal(np.asarray(lod.levels[lev].P), s_lv.P), "stream tree != SplatLOD tree"
        for name, (suf, dt) in files.items():
            a = np.asarray(at[src[name]]).astype(dt)
            (folder / f"L{lev}.{name}.{suf}").write_bytes(np.ascontiguousarray(a).tobytes())
    meta["kind"] = "splats"
    meta["attrs"] = {k: {"width": (1 if k in ("opacity", "material", "shell") else 4 if k == "rot" else 3),
                         "dtype": dt} for k, (suf, dt) in files.items()}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    with zipfile.ZipFile(out / "stream_v1.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(folder.iterdir()):
            zf.write(f, f"stream_v1/{f.name}")
np.savez_compressed(out / "stream_v1_expected.npz", positions=p, scales=scale, rotations=rot, albedos=col,
                    opacities=op, material=mat, shell=shell)
