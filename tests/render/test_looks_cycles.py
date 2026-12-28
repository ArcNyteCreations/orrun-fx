# SPDX-License-Identifier: GPL-3.0-or-later
"""Material nodes in the film renderer against Cycles, one ball a node (tests/data/looks/make_cycles_reference.py)."""

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("orrunrender")

from orrunfx.core import looks as L
from orrunfx.core import nodegraph as N
from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry

DATA = Path(__file__).parents[1] / "data" / "looks"
REF = json.loads((DATA / "cycles_looks.json").read_text())
spec = importlib.util.spec_from_file_location("make_cycles_reference", DATA / "make_cycles_reference.py")
MAKE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MAKE)
C = (0.8, 0.4, 0.2)


def cook(name, /, **kw):
    t = N.NODE_TYPES[name]
    ins = {s.name: s.type for s in t.inputs}
    wired = {k: v for k, v in kw.items() if k in ins and isinstance(v, (V.Value, V.Matrix, L.Shader, Geometry))}
    p = {**t.defaults, **{k: v for k, v in kw.items() if k not in wired}}
    ctx = SimpleNamespace(node_id="n", frame=0, fps=24.0, dt=None, step=1 / 24, time=0.0, iteration=0)
    out = t.cook(ctx, {k: wired.get(k) for k in ins}, p)
    return next(iter(out.values())) if len(out) == 1 else out


def lobe(kind, **kw):
    return cook("look_lobe", kind=kind, **kw)


def shader(name):
    glassy = dict(colour=(0.8, 0.9, 1.0), roughness=0.3, ior=1.45)
    plain = {
        "matt": lambda: lobe("matt", colour=C, roughness=0.0), "matt_rough": lambda: lobe("matt", colour=C, roughness=0.7),
        "glossy": lambda: lobe("glossy", colour=(0.8, 0.6, 0.4), roughness=0.4),
        "metal": lambda: lobe("metal", colour=(0.9, 0.6, 0.3), edge=(0.6, 0.8, 1.0), roughness=0.4),
        "glass": lambda: lobe("glass", **glassy), "refraction": lambda: lobe("refraction", **glassy),
        "translucent": lambda: lobe("translucent", colour=C), "transparent": lambda: lobe("transparent", colour=C),
        "sheen": lambda: lobe("sheen", colour=C, roughness=0.5), "toon": lambda: lobe("toon", colour=C, size=0.5, smooth=0.2),
        "toon_glossy": lambda: lobe("toon_glossy", colour=C, size=0.3, smooth=0.1),
        "subsurface": lambda: lobe("subsurface", colour=C, scale=0.1, radius=(1.0, 0.5, 0.25), ior=1.4),
        "glow": lambda: lobe("glow", colour=C, strength=2.0),
        "surface": lambda: cook("look_surface", colour=C, roughness=0.4, coat=0.5, sheen=0.3),
    }  # fmt: skip
    if name in plain:
        return plain[name]()
    red, blue = dict(colour=(0.8, 0.1, 0.1), roughness=0.0), lobe("glossy", colour=(0.2, 0.4, 0.9), roughness=0.3)
    if name == "bump":
        h = cook("value_noise", scale=4.0, detail=0.0)["value"]
        return lobe("matt", **red, normal=cook("look_bump", height=h, strength=1.0, distance=0.2))
    if name == "bevel":
        return lobe("matt", **red, normal=cook("look_bevel", radius=0.3)["normal"])
    if name == "ao":
        return lobe("matt", roughness=0.0, colour=cook("look_ao", distance=1.0, inside=True)["colour"])
    how = {"mix": 0.3, "add": 0.0}.get(name)
    if name == "fresnel":
        how = cook("look_fresnel", ior=1.8)["fresnel"]
    if name == "facing":
        how = cook("look_fresnel", blend=0.3)["facing"]
    if name == "noise":
        how = cook("value_noise", scale=3.0, detail=2.0)["value"]
    return cook("look_mix", a=lobe("matt", **red), b=blue, factor=how, mode="add" if name == "add" else "mix")


def ball():
    from orrunrender.scene import uv_sphere

    v, t = uv_sphere((0.0, 0.0, 0.0), 1.0, rings=48, segments=96)
    g = Geometry.from_polys(v, t)
    g.set_attrib("point", "N", v / np.linalg.norm(v, axis=1, keepdims=True))
    return g


@pytest.fixture(scope="module")
def pictures():
    """Every case's picture: one program holds all of the looks, the ball changes its material."""
    pytest.importorskip("slangpy")
    from orrunfx.render import look_scene
    from orrunfx.render.orrun import Shot, ShotCamera, _Builder, render_camera
    from orrunrender.scene import Lamp
    from orrunrender.slang import FilmRenderer

    b = _Builder(Shot(scene=None), REF["size"], REF["size"])
    b.sc.materials = []
    for name in REF["cases"]:
        g = cook("look_output", geometry=ball(), shader=shader(name))
        (m,) = look_scene.meshes(name, g)
        if not b.sc.meshes:
            b.mesh(m.name, m.points, m.triangles, b.sc.add_material(), m.look, m.attrs)
        else:  # the same ball: only its material counts
            b.look(m.look, name, (-1, -1, -1), (1, 1, 1), {k: 1 if np.ndim(v) == 1 else v.shape[1] for k, v in m.attrs.items()})
    b.sc.environment = (0.3, 0.3, 0.3)
    a, c = math.radians(40), math.radians(-35)  # Blender's Euler angles: about x, then y
    q = (math.cos(a / 2) * math.cos(c / 2), math.sin(a / 2) * math.cos(c / 2), math.cos(a / 2) * math.sin(c / 2), -math.sin(a / 2) * math.sin(c / 2))
    b.sc.lamps.append(Lamp("sun", power=3.0, rotation=q, angle=math.radians(2.0)))
    b.sc.camera = render_camera(ShotCamera((0, -4, 0), (0, 0, 0), fov=math.radians(35.0)), REF["size"], REF["size"])
    look_scene.finish(b)
    assert all("N" in m.graph.attrs for m in b.sc.materials if m.graph)
    b.sc.max_bounces = 12
    out = {}
    with FilmRenderer(b.sc, "vulkan") as r:
        tris = r.bufs["g_tris"].to_numpy().view(np.int32).reshape(-1, 4).copy()
        own = [i for i, m in enumerate(b.sc.materials) if m.graph is not None]
        for name, i in zip(REF["cases"], own, strict=True):
            tris[:, 3] = i
            r.bufs["g_tris"].copy_from_numpy(tris.ravel().view(np.uint8))
            r.reset()
            out[name] = np.asarray(r.render(256, seed=1))[..., :3].copy()
    return out


@pytest.mark.parametrize("name", list(REF["cases"]))
def test_ball_is_as_bright_as_in_cycles(pictures, name):
    got, want = np.array(MAKE.summary(pictures[name])), np.array(REF["cases"][name])
    assert got == pytest.approx(want, rel=0.05, abs=0.004), f"{name}: {np.round(got, 4).tolist()} / {np.round(want, 4).tolist()}"


def test_only_looks_that_let_light_through_stand_in_the_see_through_step():
    """A look's code stands again wherever it is called, with its rays (Bevel, AO): an opaque one stays out of mg_through."""
    from orrunrender import matgraph

    def graph(name, passes):
        return SimpleNamespace(material=None, graph=matgraph.MatGraph(f"// {name} @", 1, np.zeros(0), passes=passes))

    _, code, which = matgraph.program(SimpleNamespace(materials=[graph("metal", False), graph("veil", True)]))
    through = code.split("float3 mg_pass_of")[1].split("void mg_lobe(")[0]
    assert f"mg_cover_{which[1]}(" in through and f"mg_cover_{which[0]}(" not in through
