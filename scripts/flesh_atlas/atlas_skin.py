# SPDX-License-Identifier: GPL-3.0-or-later
"""Atlas skin (BodyParts3D 4.0, thin double wall with holes) as one closed surface.

The wall is thickened by two 2.5 mm voxels, flooded from outside and thinned again (72.5 litres, an adult body)."""
import numpy as np
import scipy.ndimage as nd
import trimesh
from bp3d import load
from skimage.measure import marching_cubes

H, CLOSE = 2.5, 2  # mm, voxels


def closed_skin(path):
    """(vertices [m], faces, height of the floor in the atlas [m])"""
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
    verts, faces, _, _ = marching_cubes(nd.gaussian_filter(solid.astype(np.float32), 1.0), 0.5)
    m = trimesh.Trimesh(verts * H + lo + H / 2, faces)
    if m.volume > 0:
        m.invert()  # the skin faces inward, as forearm.py expects
    m = m.simplify_quadric_decimation(face_count=60000)
    x = np.asarray(m.vertices) * 1e-3
    floor = x[:, 2].min()
    x[:, 2] -= floor  # feet on the ground, as the rig wants; add ``floor`` back for atlas coordinates
    print("litres", round(float(solid.sum()) * H**3 * 1e-6, 1), "closed", m.is_watertight)
    return x, np.asarray(m.faces, np.int32), float(floor)
