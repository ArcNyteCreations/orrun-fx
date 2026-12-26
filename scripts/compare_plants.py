# SPDX-License-Identifier: GPL-3.0-or-later
"""The same plants drawn by Orrastra's film mode and by Blender's Cycles: same mesh, copies, sky, camera and samples (docs/PLANTS.md).

    python scripts/compare_plants.py [branch tree wood] [--size 640] [--spp 256] [--device GPU]

Writes ours | Cycles side by side and prints how long each took, preparing included, and how far apart the mean colours are. Leaves have
the same two layers in both (a rough gloss over paint, and light let through); bark is the same colours at the mesh's points, so its
fine cracks show in ours only. Cycles runs from ``bpy`` (``pip install bpy==5.3.1``; on a CI runner the script fetches it)."""

from __future__ import annotations

import argparse
import base64
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experimental" / "orrun-render" / "src"), str(ROOT / "experimental" / "orrun-render" / "tools" / "slang"), str(ROOT / "scripts")]
SPECIES = "oak"
# where the camera looks, how far from, yaw, pitch
VIEW = {"branch": (None, 2.2, 30.0, 4.0), "tree": ((0.0, 0.0, 6.5), 34.0, 24.0, 4.0), "wood": ((0.0, 0.0, 4.5), 62.0, 24.0, 5.0)}


def scene_of(case: str, w: int, h: int):
    """The renderer's scene of a case, with how bright to show it."""
    from library_pictures import look

    from orrunfx.core import instances as I
    from orrunfx.core.commands import Engine
    from orrunfx.core.render_commands import shot_camera
    from orrunfx.render import orrun as O

    e = Engine()
    e.create_node("plant", "kind", {"species": SPECIES})
    if case == "wood":
        e.create_node("grid", "land", {"size": [120.0, 120.0, 0.0]})
        e.create_node("grow_plants", "shown", {"per_ha": 90.0, "by_camera": False})
        e.connect("land", "geometry", "shown", "surface")
        e.connect("kind", "plant", "shown", "plants")
    else:
        e.create_node("grow_plant", "shown", {"level": "close" if case == "branch" else "near", "trunk": False})
        e.connect("kind", "plant", "shown", "plant")
    e.set_node_flag("shown", "display")
    at, far, yaw, pitch = VIEW[case]
    if at is None:  # the outermost leaves on the side of the camera, at eye level or a little over it
        P = 0.5 * sum(np.asarray(x, float) for x in I.bounds(e.geometry("shown")))
        y = math.radians(yaw)
        side = P[:, 0] * math.sin(y) - P[:, 1] * math.cos(y) - 3.0 * np.abs(P[:, 2] - np.quantile(P[:, 2], 0.3))
        at = P[int(np.argmax(side))].tolist()
    look(e, at, far, yaw, pitch)
    e.apply_light_preset("partly_cloudy")
    shot = O.shot_from_engine(e, shot_camera(e.scene.render.camera))
    sc, notes = O.build_scene(shot, w, h)
    sc.max_bounces = 8
    return sc, notes, float(e.scene.lighting["exposure"] or 0.0)


def with_bark(sc) -> None:
    """Bark's colours worked out at the mesh's points, for a renderer that can't read the look."""
    from orrunfx.core import nodegraph as G
    from orrunfx.core import value_geo_nodes as N
    from orrunfx.core.geometry import Geometry
    from orrunfx.plants import bark
    from orrunfx.plants.presets import preset

    s = preset(SPECIES)
    for m in sc.meshes:
        if m.attrs and "wood" in m.attrs and "reflect" not in m.attrs:
            g = Geometry.from_points(m.vertices)
            for k, v in m.attrs.items():
                g.set_attrib("point", k, np.asarray(v, float))
            got = N.U.store(g, "point", {"painted": bark.colour(s, bark.height(s))}, None, G.Ctx("bark"))
            m.attrs = {**m.attrs, "painted": np.asarray(got.attrib("point", "painted"), np.float32).reshape(-1, 3)}


def into_blender(meshes, ground):
    """A hook for ``bench.cycles``: the meshes with their colours, each copy an object that shares the mesh."""

    def add(bpy, sc):
        from mathutils import Matrix

        def paint(kind, own):
            mat = bpy.data.materials.new(kind)
            mat.use_nodes = True
            t = mat.node_tree
            t.nodes.clear()
            out, bsdf = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeBsdfPrincipled")
            surface = bsdf.outputs[0]
            bsdf.inputs["IOR"].default_value = 1.42 if kind == "leaf" else 1.45
            bsdf.inputs["Roughness"].default_value = 0.55 if kind == "leaf" else 0.85
            colour = t.nodes.new("ShaderNodeAttribute")
            colour.attribute_name = "reflect" if kind == "leaf" else "painted"
            colour.attribute_type = "OBJECT" if colour.attribute_name in own else "GEOMETRY"
            if kind == "ground":
                bsdf.inputs["Base Color"].default_value = (*ground, 1.0)
            else:
                t.links.new(colour.outputs["Color"], bsdf.inputs["Base Color"])
            if kind == "leaf":
                through, glass, both = t.nodes.new("ShaderNodeAttribute"), t.nodes.new("ShaderNodeBsdfTranslucent"), t.nodes.new("ShaderNodeAddShader")
                through.attribute_name = "through"
                through.attribute_type = "OBJECT" if "through" in own else "GEOMETRY"
                t.links.new(through.outputs["Color"], glass.inputs["Color"])
                t.links.new(surface, both.inputs[0])
                t.links.new(glass.outputs[0], both.inputs[1])
                surface = both.outputs[0]
            t.links.new(surface, out.inputs["Surface"])
            return mat

        mats: dict = {}
        for m in meshes:
            at, own = m["attrs"], {k: v for k, v in m["own"].items() if k in ("reflect", "through")}  # own: a value for each copy
            kind = "leaf" if "reflect" in {**at, **own} else "bark" if "painted" in at else "ground"
            me = bpy.data.meshes.new(m["name"])
            V, T = m["V"], m["T"]
            me.vertices.add(len(V))
            me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
            me.loops.add(3 * len(T))
            me.loops.foreach_set("vertex_index", np.asarray(T, np.int32).ravel())
            me.polygons.add(len(T))
            me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(T), 3, dtype=np.int32))
            for k in ("reflect", "through", "painted"):
                if k in at:
                    a = me.color_attributes.new(k, "FLOAT_COLOR", "POINT")
                    a.data.foreach_set("color", np.c_[np.asarray(at[k], np.float32).reshape(len(V), 3), np.ones(len(V), np.float32)].ravel())
            me.update(calc_edges=True)
            me.polygons.foreach_set("use_smooth", np.full(len(T), kind == "bark"))
            look = (kind, *sorted(own))
            if look not in mats:
                mats[look] = paint(kind, own)
            me.materials.append(mats[look])
            for i, M in enumerate(m["copies"] if m["copies"] is not None else [np.eye(4)[:3]]):
                ob = bpy.data.objects.new(f"{m['name']}.{i}", me)
                ob.matrix_world = Matrix([*np.asarray(M, float).tolist(), [0.0, 0.0, 0.0, 1.0]])
                for k, v in own.items():
                    ob[k] = [float(x) for x in v[i]]
                sc.collection.objects.link(ob)

    return add


def cycles(sc, spp: int, device: str) -> tuple[np.ndarray, float, float]:
    from orrunrender.bench import cycles as C

    meshes = [{"name": m.name, "V": m.vertices, "T": m.triangles, "attrs": m.attrs or {}, "copies": m.copies, "own": m.copy_attrs or {}} for m in sc.meshes]
    ground = next((tuple(sc.materials[m.material].albedo) for m in sc.meshes if not m.attrs and not m.copy_attrs), (0.18, 0.18, 0.18))
    kept, sc.meshes = sc.meshes, []
    t0 = time.perf_counter()
    try:
        r = C.render(sc, spp, device=device, seed=1, extra=into_blender(meshes, ground))
    finally:
        sc.meshes = kept
    if device == "GPU" and "cpu" in str(r.device).lower():
        raise SystemExit(f"Cycles fell back to {r.device}: its time would say nothing")
    return np.asarray(r.image, np.float32), r.seconds, time.perf_counter() - t0


def ours(sc, spp: int) -> tuple[np.ndarray, float, float]:
    from orrunrender.slang import FilmRenderer

    t0 = time.perf_counter()
    with FilmRenderer(sc, os.environ.get("ORRUN_SLANG_DEVICE", "vulkan")) as r:
        t1 = time.perf_counter()
        r.render(spp, seed=1)
        img = np.asarray(r.image("srgb"), np.float32)
        return img, time.perf_counter() - t1, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="*", default=list(VIEW))
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--device", default="GPU")
    a = ap.parse_args()
    if os.environ.get("GITHUB_ACTIONS"):
        try:
            import bpy  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bpy==5.3.1"], check=True)
    from lighting_check import display
    from library_pictures import skies
    from PIL import Image

    skies()
    out = Path(os.environ.get("ORRUNFX_COMPARE_OUT") or tempfile.mkdtemp(prefix="compare-plants-"))
    out.mkdir(parents=True, exist_ok=True)
    for case in a.cases or VIEW:
        sc, notes, exposure = scene_of(case, a.size, a.size)
        with_bark(sc)
        n = sum(len(m.triangles) * (1 if m.copies is None else len(m.copies)) for m in sc.meshes)
        mine, t1, all1 = ours(sc, a.spp)
        ref, t2, all2 = cycles(sc, a.spp, a.device)
        A, B = display(mine, exposure, "Standard"), display(ref, exposure, "Standard")
        p = out / f"{case}.png"
        Image.fromarray(np.concatenate([A, B], 1)[..., :3].astype(np.uint8)).save(p)
        c = np.abs(mine.reshape(-1, 3).mean(0) / np.maximum(ref.reshape(-1, 3).mean(0), 1e-9) - 1.0).max()
        print(f"{case}: {n:,} triangles; render ours {t1:.1f} s, Cycles {t2:.1f} s; with preparing {all1:.1f} s, {all2:.1f} s; mean colour {100 * c:.1f} % apart {notes or ''}", flush=True)
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"VK_SHOT compare/{case}.png {base64.b64encode(p.read_bytes()).decode()}", flush=True)
    print(out)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # the GPU's worker threads are not waited for
