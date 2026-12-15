"""Test assets: Khronos SciFiHelmet (CC0, glTF-Sample-Assets), fetched into a cache folder, never committed.

Shape: a level-0..top brick store from the exact mesh distance (Warp BVH closest point, winding-number sign),
built by orrunrender.field.from_sdf (the U1 writer's stand-in: same arrays and rules). Colour: the four 2048^2
material maps (base colour, normal, metal/rough, occlusion).
"""

from __future__ import annotations

import json
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/SciFiHelmet/glTF/"
FILES = ["SciFiHelmet.gltf", "SciFiHelmet.bin", "SciFiHelmet_BaseColor.png", "SciFiHelmet_MetallicRoughness.png",
         "SciFiHelmet_Normal.png", "SciFiHelmet_AmbientOcclusion.png"]


def cache_dir() -> Path:
    d = Path(os.environ.get("NB_ASSETS", Path.home() / ".cache" / "orrun-neural-bricks")) / "scifi"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch() -> Path:
    d = cache_dir()
    for f in FILES:
        p = d / f
        if not p.exists() or p.stat().st_size == 0:
            urllib.request.urlretrieve(BASE + f, p)
    return d


def helmet_mesh():
    d = fetch()
    g = json.loads((d / "SciFiHelmet.gltf").read_text())
    buf = (d / "SciFiHelmet.bin").read_bytes()

    def acc(i):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.frombuffer(buf, dt, a["count"] * k, off).reshape(a["count"], k)

    prim = g["meshes"][0]["primitives"][0]
    v = acc(prim["attributes"]["POSITION"]).astype(np.float64)
    f = acc(prim["indices"]).reshape(-1, 3).astype(np.int32)
    return v, f


def helmet_maps() -> dict:
    from PIL import Image

    d = fetch()
    rd = lambda n: np.asarray(Image.open(d / f"SciFiHelmet_{n}.png").convert("RGB"))  # noqa: E731
    base, mr, nrm, ao = rd("BaseColor"), rd("MetallicRoughness"), rd("Normal"), rd("AmbientOcclusion")
    # glTF: roughness in G, metal in B; occlusion in R
    return {"base": base, "normal": nrm[..., :2], "rough_metal": mr[..., 1:3], "ao": ao[..., :1]}


def mesh_distance(v: np.ndarray, f: np.ndarray, device: str):
    """distance(points (m, 3)) -> (m,) signed (negative inside), exact closest point on a Warp BVH."""
    import warp as wp

    wp.init()
    mesh = wp.Mesh(points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
                   indices=wp.array(f.ravel().astype(np.int32), dtype=wp.int32, device=device))

    @wp.kernel
    def dist(mid: wp.uint64, pts: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        p = pts[i]
        q = wp.mesh_query_point_sign_winding_number(mid, p, 1.0e6, 2.0, 0.5)
        if q.result:
            c = wp.mesh_eval_position(mid, q.face, q.u, q.v)
            out[i] = q.sign * wp.length(p - c)
        else:
            out[i] = 1.0e6

    def distance(p: np.ndarray) -> np.ndarray:
        pts = wp.array(np.ascontiguousarray(p, np.float32), dtype=wp.vec3, device=device)
        out = wp.zeros(len(p), dtype=wp.float32, device=device)
        wp.launch(dist, dim=len(p), inputs=[mesh.id, pts, out], device=device)
        return out.numpy().astype(np.float64)

    distance._keep = mesh
    return distance


def helmet_store(res: int, device: str):
    """The helmet as a brick store with ``res`` level-0 cells along its longest side."""
    from orrunrender.field import from_sdf

    v, f = helmet_mesh()
    lo, hi = v.min(0), v.max(0)
    cell = float((hi - lo).max() / res)
    return from_sdf(mesh_distance(v, f, device), lo, hi, cell)


def edit_sphere(bs_apron: np.ndarray, blo: np.ndarray, cell: float, centre: np.ndarray, radius: float, band: float):
    """Subtract a sphere from a store's level-0 corners (cells): returns the new apron and the changed bricks.
    New bricks a real edit would add are not modelled (subtracting only moves the surface inward, inside
    bricks that exist)."""
    g = np.arange(9) * cell
    gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
    loc = np.stack([gx.transpose(2, 1, 0).ravel(), gy.transpose(2, 1, 0).ravel(), gz.transpose(2, 1, 0).ravel()], 1)
    near = np.linalg.norm(blo + 4 * cell - centre, axis=1) < radius + 8 * cell
    idx = np.flatnonzero(near)
    p = blo[idx, None, :] + loc[None]
    ds = (radius - np.linalg.norm(p - centre, axis=-1)) / cell  # >0 inside the sphere
    new = bs_apron.copy()
    new[idx] = np.clip(np.maximum(bs_apron[idx], ds), -band, band)
    changed = idx[np.any(np.abs(new[idx] - bs_apron[idx]) > 1e-6, axis=1)]
    return new, changed
