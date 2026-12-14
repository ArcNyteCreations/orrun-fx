"""FR1 bench: the unified field rendered as bricks against the same object rendered as a mesh.

``field_vs_mesh`` renders one object three ways under the same camera, light and material: as level-0 bricks
with central-difference normals (the default), as bricks with the faceted trilinear-gradient normals, and as a
triangle mesh of the exact field (the reference: sharp dual contouring several times finer than the bricks). It
reports FLIP against the reference for each, both for a diffuse and a glossy material (glossy highlights show
normal error far more than diffuse shading), and the share of pixels whose first hit disagrees (the rays that
graze a sharp edge the bricks round off). The brick sets are the U0 test objects of ``tests/data/bricks_u0.npz``;
the meshes come from the main repo (``orrunfx.fields.mesh.mesh_field``), so this bench runs from there:

    PYTHONPATH=src:experimental/orrun-render/src python -m orrunrender.bench.field out_dir --mesh-res 512
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .. import metrics as M
from ..field import BrickSet, from_arrays
from ..principled import Principled
from ..render import Renderer
from ..scene import Camera, Scene, quat_from_axis_angle

DATA = Path(__file__).resolve().parents[3] / "tests" / "data"
VIEWS = {"hard": ([1.3, -1.1, 0.9], [0.0, 0.0, 0.0]), "smooth": ([0.9, -1.2, 0.8], [0.05, 0.0, 0.0])}
MATERIALS = {"diffuse": None, "glossy": Principled(metallic=1.0, roughness=0.15)}


def u0_bricks(name: str) -> BrickSet:
    z = np.load(DATA / "bricks_u0.npz")
    return from_arrays({k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(name + "/")})


def scene_for(name: str, res: int, material: str, bricks: BrickSet | None = None, mesh=None) -> Scene:
    """The bench scene: the object on its own under a sun and a dim sky, seen from the U0 probe camera."""
    eye, target = VIEWS[name]
    s = Scene(camera=Camera(position=tuple(eye), target=tuple(target), fov_deg=34.0, width=res, height=res),
              environment=(0.15, 0.17, 0.2), max_bounces=3)
    s.add_lamp("sun", power=3.0, rotation=tuple(quat_from_axis_angle([1.0, 0.6, 0.0], math.radians(40))),
               angle=math.radians(2.0))
    m = s.add_material((0.7, 0.55, 0.4), bsdf=MATERIALS[material])
    if bricks is not None:
        s.add_field(name, bricks, m)
    if mesh is not None:
        s.add_mesh(name, mesh[0], mesh[1], m)
    return s


def render_case(scene: Scene, spp: int, device: str | None, seed: int = 3, **kw) -> np.ndarray:
    r = Renderer(scene, device=device, **kw)
    return r.render(spp, seed=seed)


def first_hit_mask(scene: Scene, device: str | None) -> np.ndarray:
    """Which pixel centres hit the object (one ray per pixel, no jitter)."""
    import warp as wp  # noqa: PLC0415

    from .. import field_gpu as G  # noqa: PLC0415

    cam = scene.camera
    pos, right, up, fwd = cam.basis()
    th = math.tan(math.radians(cam.fov_deg) / 2)
    aspect = cam.height / cam.width
    sx = ((np.arange(cam.width) + 0.5) / cam.width * 2 - 1) * th
    sy = (1 - (np.arange(cam.height) + 0.5) / cam.height * 2) * th * aspect
    gx, gy = np.meshgrid(sx, sy)
    d = fwd + gx[..., None] * right + gy[..., None] * up
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    o = np.broadcast_to(pos, d.shape)
    if scene.fields:
        up_ = G.FieldUpload(scene.fields, wp.get_device(device))
        t, _, _ = G.trace_rays(up_, o, d, device=device)
        return np.isfinite(t).reshape(cam.height, cam.width)
    v, tr, _ = scene.merged_triangles()
    mesh = wp.Mesh(points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
                   indices=wp.array(tr.astype(np.int32).ravel(), dtype=int, device=device))
    return _mesh_mask(mesh, o, d, device).reshape(cam.height, cam.width)


def _mesh_mask(mesh, o, d, device):
    import warp as wp  # noqa: PLC0415

    @wp.kernel
    def k(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), out: wp.array(dtype=int)):
        i = wp.tid()
        q = wp.mesh_query_ray(m, o[i], d[i], 1.0e30)
        out[i] = 0
        if q.result:
            out[i] = 1

    oo = wp.array(np.asarray(o, np.float32), dtype=wp.vec3, device=device)
    dd = wp.array(np.asarray(d, np.float32), dtype=wp.vec3, device=device)
    out = wp.zeros(len(d), dtype=int, device=device)
    wp.launch(k, dim=len(d), inputs=[mesh.id, oo, dd, out], device=device)
    return out.numpy() > 0


def field_vs_mesh(name: str, mesh, res: int = 256, spp: int = 256, device: str | None = None,
                  out: Path | None = None, view_mesh=None) -> dict:
    """``mesh``: the reference (fine) mesh; ``view_mesh``, if given, a mesh at the bricks' own cell (what a mesh
    view of the same field shows), scored against the reference the same way for comparison."""
    bricks = u0_bricks(name)
    row: dict = {"object": name, "res": res, "spp": spp, "cell": bricks.cell, "bricks": len(bricks.levels[0])}
    ref_scene = scene_for(name, res, "diffuse", mesh=mesh)
    fm = first_hit_mask(scene_for(name, res, "diffuse", bricks=bricks), device)
    mm = first_hit_mask(ref_scene, device)
    row["hit_mismatch_px"] = int((fm != mm).sum())
    row["hit_px"] = int(mm.sum())
    row["field_extra_px"] = int((fm & ~mm).sum())
    for mat in MATERIALS:
        ref = render_case(scene_for(name, res, mat, mesh=mesh), spp, device)
        ref2 = render_case(scene_for(name, res, mat, mesh=mesh), spp, device, seed=11)  # noise floor: two mesh renders
        row[f"{mat}_noise_floor"] = M.flip(ref2, ref)
        if view_mesh is not None:
            img = render_case(scene_for(name, res, mat, mesh=view_mesh), spp, device)
            row[f"{mat}_meshview_flip"] = M.flip(img, ref)
            if out is not None:
                M.write_png(out / f"{name}_{mat}_meshview.png", M.to_srgb8(img))
        for normals in ("smooth", "cell"):
            img = render_case(scene_for(name, res, mat, bricks=bricks), spp, device, field_normals=normals)
            row[f"{mat}_{normals}_flip"] = M.flip(img, ref)
            if out is not None:
                M.write_png(out / f"{name}_{mat}_field_{normals}.png", M.to_srgb8(img))
        if out is not None:
            M.write_png(out / f"{name}_{mat}_mesh.png", M.to_srgb8(ref))
    if out is not None:
        diff = np.zeros((*fm.shape, 3), np.uint8)
        diff[fm & mm] = 90
        diff[mm & ~fm] = (255, 60, 40)  # the mesh hits, the bricks miss (rounded edges)
        diff[fm & ~mm] = (40, 160, 255)
        M.write_png(out / f"{name}_hit_mismatch.png", diff)
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--mesh-res", type=int, default=512)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--mesh-npz", type=Path, default=None, help="meshes saved earlier ({name}/v, {name}/t)")
    ap.add_argument("--view-npz", type=Path, default=None, help="meshes at the bricks' cell, scored for comparison")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in VIEWS:
        if a.mesh_npz is not None:
            z = np.load(a.mesh_npz)
            mesh = (z[f"{name}/v"].astype(np.float64), z[f"{name}/t"].astype(np.int64))
        else:
            from orrunfx.fields.mesh import mesh_field  # noqa: PLC0415  (main repo, bench only)
            from orrunfx.unified.baseline import reference_field  # noqa: PLC0415

            f = reference_field(name)
            lo, hi = (np.asarray(b) for b in f.bounds())
            p, q, _ = mesh_field(f.distance, f.gradient, lo - 0.02, hi + 0.02, a.mesh_res, lipschitz=f.lipschitz())
            mesh = (p, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
        view = None
        if a.view_npz is not None:
            z = np.load(a.view_npz)
            view = (z[f"{name}/v"].astype(np.float64), z[f"{name}/t"].astype(np.int64))
        row = field_vs_mesh(name, mesh, a.res, a.spp, a.device, a.out, view)
        print(json.dumps(row), flush=True)
        rows.append(row)
    (a.out / "field_vs_mesh.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
