# SPDX-License-Identifier: GPL-3.0-or-later
"""Atlas skin (BodyParts3D 4.0, thin double wall with holes) as one closed surface: python atlas_skin.py isa.zip atlas_skin.npz.

The wall is thickened by two 2.5 mm voxels, flooded from outside and thinned again (72.5 litres, an adult body)."""
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as nd
import trimesh
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flesh-arm"))
from build_arm import load  # noqa: E402

H, CLOSE = 2.5, 2  # mm, voxels


def main(path, out):
    v, f = load(path, ["Skin"])["Skin"]
    lo = v.min(0) - 12
    dims = np.ceil((v.max(0) + 12 - lo) / H).astype(int)
    t = trimesh.Trimesh(v, f, process=False)
    wall = np.zeros(dims, bool)
    wall[tuple(((t.sample(int(t.area / (H * H / 6)), seed=0) - lo) / H).astype(int).T)] = True
    lab, _ = nd.label(nd.distance_transform_edt(~wall) > CLOSE)
    solid = nd.distance_transform_edt(lab != lab[0, 0, 0]) > CLOSE
    lab, _ = nd.label(solid)
    solid = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    mc = wp.MarchingCubes(*solid.shape)
    mc.surface(wp.array(nd.gaussian_filter(solid.astype(np.float32), 1.0), dtype=float, device="cpu"), 0.5)
    m = trimesh.Trimesh(mc.verts.numpy() * H + lo + H / 2, mc.indices.numpy().reshape(-1, 3)).simplify_quadric_decimation(face_count=60000)
    x = np.asarray(m.vertices) * 1e-3
    floor = x[:, 2].min()
    x[:, 2] -= floor  # feet on the ground, as the rig wants; add ``floor`` back for atlas coordinates
    np.savez_compressed(out, v=x.astype(np.float32), f=np.asarray(m.faces, np.int32), floor=floor)
    print("litres", round(float(solid.sum()) * H**3 * 1e-6, 1), "closed", m.is_watertight, "floor", floor)


if __name__ == "__main__":
    main(*sys.argv[1:3])
