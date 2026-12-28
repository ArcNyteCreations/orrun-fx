# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks made of nodes, from the graph to the renderer's scene (docs/VALUES.md "Materials")."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core import looks as L
from orrunfx.core import nodegraph as N
from orrunfx.core import values as V
from orrunfx.core.commands import Engine
from orrunfx.core.look_nodes import looks_on
from orrunfx.core.pictures import source
from orrunfx.render import look_scene
from orrunfx.render import orrun as O
from orrunfx.render.look_code import matgraph


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    return e


def ball_with_look(e, out="look", **params):
    e.create_node("sphere_mesh", "ball", {})
    e.create_node("value_noise", "noise", {"scale": 4.0})
    e.create_node("look_surface", "paint", {"metallic": 0.5, **params})
    e.create_node("look_output", out, {})
    e.connect("noise", "colour", "paint", "colour")
    e.connect("ball", "geometry", out, "geometry")
    e.connect("paint", "shader", out, "shader")
    e.set_node_flag(out, "display", True)


def scene_of(e, **kw):
    s = O.shot_from_engine(e, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)))
    return O.build_scene(s, 48, 32)


def graph_of(sc):
    (m,) = [m for m in sc.materials if m.graph is not None]
    return m


def test_a_look_goes_from_the_nodes_to_the_renderer(engine):
    ball_with_look(engine)
    sc, notes = scene_of(engine)
    m = graph_of(sc)
    assert "tx_noise" in m.graph.code and m.graph.lobes == 1 and not notes
    assert m.bsdf.metallic == pytest.approx(0.5)  # what the other views show
    assert any(sc.materials[x.material] is m for x in sc.meshes)


def test_a_slider_changes_numbers_only(engine):
    ball_with_look(engine)
    a = graph_of(scene_of(engine)[0]).graph
    engine.set_node_param("paint", "roughness", 0.9)
    engine.set_node_param("noise", "scale", 9.0)
    b = graph_of(scene_of(engine)[0]).graph
    assert a.key == b.key and np.any(a.uniforms != b.uniforms)


# leaving 0 (or 1 for opacity) brings a part's code in, as it does for the renderer's other materials; from there on it is numbers
PARTS = {"metallic", "coat", "sheen", "transmission", "subsurface", "anisotropy", "film_thickness", "diffuse_roughness", "opacity"}


def test_every_slider_of_a_surface_changes_numbers_only(engine):
    ball_with_look(engine)
    key = lambda: graph_of(scene_of(engine)[0]).graph.key  # noqa: E731
    spec = N.NODE_TYPES["look_surface"]
    sliders = [k for k, s in spec.params.items() if not (s.choices or s.toggle or s.text)]
    assert len(sliders) > 20 and set(sliders) >= PARTS
    for k in sliders:
        s, at = spec.params[k], []
        for x in (0.31, 0.62):
            v = float(np.clip(x, s.min, s.max)) if x < s.max else s.max * x
            if k == "ior" or k.endswith("_ior"):
                v = 1.2 + x
            engine.set_node_param("paint", k, [v, v * 0.9, v * 0.8] if s.vector else v)
            at.append(key())
        assert at[0] == at[1], k
        plain = spec.defaults[k]
        if k in PARTS:
            engine.set_node_param("paint", k, 1.0 if k == "opacity" else 0.0)
            off = key()
            assert off != at[0], k
        engine.set_node_param("paint", k, list(plain) if s.vector else plain)
        if k not in PARTS:
            assert key() == at[0], k


def test_a_named_look_dresses_what_uses_that_material(engine):
    engine.create_node("look_lobe", "glow", {"kind": "glow", "colour": [1.0, 0.5, 0.0], "strength": 3.0})
    engine.create_node("look_output", "out", {"name": O.BOX_MATERIAL})
    engine.connect("glow", "shader", "out", "shader")
    s = O.shot_from_engine(engine, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)))
    assert list(s.looks) == [O.BOX_MATERIAL]
    b = O._Builder(s, 32, 32)
    b.sc.materials = []
    b.mesh("crate", O._CUBE_V, O._CUBE_T, b.material(O.BOX_MATERIAL))
    b.sc.camera = O.render_camera(s.camera, 32, 32)
    look_scene.finish(b)
    m = graph_of(b.sc)
    assert m.emission == pytest.approx((3.0, 1.5, 0.0)) and b.sc.materials[b.sc.meshes[0].material] is m


def test_the_denoiser_sees_a_look_that_only_glows(engine):
    """A screen's glow is its colour in the denoiser's guides, and its faces keep their directions."""
    from orrunrender.slang import FilmRenderer

    engine.create_node("sphere_mesh", "ball", {})
    engine.create_node("look_lobe", "glow", {"kind": "glow", "colour": [1.0, 0.5, 0.0], "strength": 3.0})
    engine.create_node("look_output", "out", {})
    engine.connect("ball", "geometry", "out", "geometry")
    engine.connect("glow", "shader", "out", "shader")
    engine.set_node_flag("out", "display", True)
    with FilmRenderer(scene_of(engine)[0], "vulkan", guides=True) as r:
        on = r.render(4, seed=1)[..., 0] > 2.99
        alb, nrm = r.guides()
    assert on.sum() > 20
    assert np.allclose(alb[on], (3.0 / 4.0, 1.5 / 4.0, 0.0), atol=0.02)
    assert np.linalg.norm(nrm[on], axis=-1).min() > 0.6  # (a pixel at the rim holds many directions)


def test_a_look_survives_merge_and_save(engine, tmp_path):
    ball_with_look(engine)
    engine.create_node("box_mesh", "box", {})
    engine.create_node("merge_geometry", "both", {})
    engine.connect("look", "geometry", "both", "geometry")
    engine.connect("box", "geometry", "both", "geometry")
    g = engine.geometry("both")
    keys = set(map(str, g.read("prim", "look")))
    assert len(keys) == 2 and "" in keys and set(looks_on(g)) == keys - {""}
    sc, _ = O.build_scene(O.Shot(scene=engine.scene, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)), meshes=look_scene.meshes("m", g)), 32, 32)
    sc.save(tmp_path / "s")
    back = type(sc).load(tmp_path / "s")
    assert graph_of(back).graph.code == graph_of(sc).graph.code


def test_every_material_node_cooks_and_its_look_can_be_written_down():
    seen = 0
    for name, t in N.NODE_TYPES.items():
        if t.category != "material" or name == "look_output":
            continue
        ctx = SimpleNamespace(node_id="n", frame=0, fps=24.0, dt=None, step=1 / 24, time=0.0, iteration=0)
        out = t.cook(ctx, dict.fromkeys(s.name for s in t.inputs), dict(t.defaults))
        for v in out.values() if isinstance(out, dict) else [out]:
            s = v if isinstance(v, L.Shader) else L.Shader([L.Lobe(V.to(v, 3))])
            text = L.dump(s)
            assert L.dump(L.load(text)[0]) == text
            assert matgraph(s, {}).code
            seen += 1
        assert t.help and t.summary
    assert seen > 40


def test_a_bump_stands_up_where_the_height_grows():
    from orrunfx.core.look_nodes import N as NORMAL
    from orrunfx.core.look_nodes import bumped

    h = V.attr("P", 3).x * 1.0
    n = V.evaluate([bumped(h, V.const(1.0), V.const(1.0), NORMAL())], 1, {"P": np.zeros((1, 3)), "N": np.array([[0.0, 0.0, 1.0]])})[0][0]
    assert n == pytest.approx(np.array([-1, 0, 1]) / np.sqrt(2), abs=1e-3)


def test_edges_are_more_pointed_than_faces():
    from orrunrender.scene import uv_sphere

    v, t = uv_sphere((0, 0, 0), 1.0, 12, 24)
    assert (look_scene.pointiness(v, t) > 0.5).mean() > 0.95  # a ball is pointed everywhere, a hollow nowhere
    assert (look_scene.pointiness(v, t[:, ::-1]) < 0.5).mean() > 0.95
    part = look_scene.islands(6, np.array([[0, 1, 2], [3, 4, 5]]))
    assert len(set(part.tolist())) == 2 and part[0] == part[2]


def test_extra_passes_hold_the_values_of_a_look(engine):
    engine.create_node("box_mesh", "box", {})
    engine.create_node("value_position", "place", {})
    engine.create_node("look_surface", "paint", {})
    engine.create_node("look_pass", "layer", {"name": "place"})
    engine.create_node("look_output", "look", {})
    for a, b, c, d in (("place", "position", "layer", "value"), ("paint", "shader", "layer", "shader"), ("layer", "shader", "look", "shader"),
                       ("box", "geometry", "look", "geometry")):
        engine.connect(a, b, c, d)
    engine.set_node_flag("look", "display", True)
    s = O.shot_from_engine(engine, camera=O.ShotCamera((0, -4, 0.2), (0, 0, 0.2)))
    sc, _ = O.build_scene(s, 16, 16)
    top = np.concatenate([m.vertices for m in sc.meshes if sc.materials[m.material].graph is not None])
    got = O.extra_passes(sc, 16)["place"]
    seen = got[7, 8]
    assert seen[1] == pytest.approx(top[:, 1].min(), rel=0.02) and abs(seen[0]) < 0.2  # below 0 too
    assert np.abs(got[0, 0]).max() < 1e-6


def test_a_filling_works_out_gas_at_every_voxel():
    from orrunrender.volume import Grid, Volume

    from orrunfx.core import look_nodes  # noqa: F401 - its natives

    x = V.attr("P", 3).x
    s = L.Shader(volume={"density": V.attr("density", 1) * 2.0, "colour": V.vec(V.where(x > 0.0, 1.0, 0.2), 0.5, 0.5), "absorb": V.const((0.1, 0.2, 0.3)),
                         "anisotropy": V.lit(0.4), "glow": V.vec(V.attr("temperature", 1) * 0.001, 0.0, 0.0)})
    t = np.array([[-1, 0, 0], [0, 0, 0]])
    d = np.full((2, 8, 8, 8), 3.0, np.float32)
    vol = Volume(Grid(t, d, 0.1, (0.05, 0.05, 0.05)), Grid(t, d * 100, 0.1, (0.05, 0.05, 0.05)), temperature=290.0, blackbody=2.0)
    look_scene.fill(vol, L.dump(s), 290.0)
    assert np.allclose(vol.density.blocks, 6.0) and vol.blackbody == 0.0 and vol.anisotropy == pytest.approx(0.4)
    assert np.allclose(vol.color_grid.blocks[0, ..., 0], 0.2) and np.allclose(vol.color_grid.blocks[1, ..., 0], 1.0)
    assert np.allclose(vol.glow_rgb.blocks[..., 0], 0.59) and vol.absorption_color == pytest.approx((0.1, 0.2, 0.3))


def test_gas_made_with_nodes_takes_a_filling(vulkan, engine):
    engine.create_node("gas_volume", "gas", {})
    engine.create_node("gas_emit", "smoke", {})
    engine.connect("gas", "geometry", "smoke", "geometry")
    engine.create_node("look_volume", "fill", {"density": 3.0})
    engine.create_node("look_output", "look", {})
    engine.connect("smoke", "geometry", "look", "geometry")
    engine.connect("fill", "shader", "look", "shader")
    from orrunfx.core import effects as E

    vol = E.gas_volume(engine.geometry("look"))
    assert L.load(vol["nodes"])[0].volume is not None


def test_a_picture_is_on_the_surface_the_right_way_up(engine, tmp_path):
    from orrunrender.slang import FilmRenderer

    from orrunfx.terrain.images import write_png

    px = np.zeros((2, 2, 3), np.uint8)
    px[0, 0], px[0, 1], px[1, 0], px[1, 1] = (255, 0, 0), (0, 255, 0), (0, 0, 255), (188, 188, 188)  # the top row first
    write_png(tmp_path / "p.png", px)
    v = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    c = V.image(source("image", str(tmp_path / "p.png"), "colour"), V.attr("uv", 2), 1, 0)
    s = O.Shot(scene=engine.scene, camera=O.ShotCamera((0, -4, 0), (0, 0, 0), fov=math.radians(20)),
               meshes=[O.MeshItem("m", v, np.array([[0, 1, 2], [0, 2, 3]]), "plastic", look=L.dump(L.Shader(emit=V.to(c, 3))), attrs={"uv": uv})])
    sc, _ = O.build_scene(s, 8, 8)
    r = FilmRenderer(sc, "vulkan")
    r.render(16)
    img = r.image("srgb")
    r.close()
    assert np.allclose(img[2, 2], (1, 0, 0), atol=0.01) and np.allclose(img[2, 5], (0, 1, 0), atol=0.01)
    assert np.allclose(img[5, 2], (0, 0, 1), atol=0.01) and np.allclose(img[5, 5], 0.503, atol=0.01)


@pytest.mark.parametrize("wrap, space, alpha, bits", [(0, "colour", True, 8), (1, "colour", False, 8), (2, "data", True, 8), (3, "data", False, 8), (0, "colour", True, 16)])
def test_the_renderer_reads_a_packed_picture_as_numpy_does(tmp_path, wrap, space, alpha, bits):
    """Two looks share the picture; one of them asks for its see-through part."""
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer
    from PySide6.QtGui import QImage

    from orrunfx.core import look_nodes  # noqa: F401
    from orrunfx.core import pictures

    h, w = 5, 7
    px = np.random.default_rng(3).integers(0, 2**bits, (h, w, 4), np.uint16 if bits == 16 else np.uint8)
    if not alpha:
        px[..., 3] = 255
    f = QImage.Format.Format_RGBA64 if bits == 16 else QImage.Format.Format_RGBA8888
    assert QImage(px.tobytes(), w, h, px.strides[0], f).save(str(tmp_path / "p.png"))
    src = source("image", str(tmp_path / "p.png"), space)
    numbers, how = pictures.packed(src)
    assert how == (0 if bits == 16 else 1 + 2 * alpha + 4 * (space == "colour"))
    if bits == 8:
        assert numbers.nbytes <= pictures.texels(src).nbytes / (3 if alpha else 4) + 8
    c = V.image(src, V.attr("P", 3, "vector") * 1.7, wrap, 1)
    sc = Scene(camera=Camera(position=(0.0, 0.0, 2.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_deg=20.0, width=24, height=24), max_bounces=1)
    sc.materials = []
    for x, part in ((-1, V.vec(c.x, c.y, c.z)), (0, V.vec(c.w, c.w, c.x))):
        from orrunrender.principled import Principled

        m = sc.add_material(bsdf=Principled())
        sc.materials[m].graph = matgraph(L.Shader(emit=part), {})
        sc.add_mesh(f"s{x}", [[x, -1, 0], [x + 1, -1, 0], [x + 1, 1, 0], [x, 1, 0]], [[0, 1, 2], [0, 2, 3]], m)
    from orrunrender import matgraph as RM

    held = RM.arrays(sc, [0, 1])["g_mg_u"].size
    assert held < numbers.size + 40  # once, not twice
    with FilmRenderer(sc, "vulkan") as r:
        r.render(256, seed=3)
        got = np.asarray(r.image("srgb"), float)
    half = np.tan(np.radians(10)) * 2
    k = ((np.arange(24 * 8) + 0.5) / (24 * 8) * 2 - 1) * half
    X, Y = np.meshgrid(k, -k)
    want = pictures.read(src, wrap, 1, np.column_stack([X.ravel(), Y.ravel()]) * 1.7)
    want = np.where(X.ravel()[:, None] < 0, want[:, :3], want[:, [3, 3, 0]]).reshape(192, 192, 3).reshape(24, 8, 24, 8, 3).mean((1, 3))
    off = np.abs(got[..., :3] - want)
    assert off.mean() < 0.012 and np.percentile(off, 90) < 0.03


@pytest.mark.parametrize("wrap", range(4))
def test_pictures_read_between_their_pixels(tmp_path, wrap):
    from orrunfx.core import pictures
    from orrunfx.terrain.images import write_png

    write_png(tmp_path / "p.png", np.array([[0, 100], [200, 50]], np.uint8))
    src = source("image", str(tmp_path / "p.png"), "data")
    at = np.array([[0.25, 0.25], [0.5, 0.25], [0.5, 0.5], [1.25, 0.25], [-0.25, 0.75]])
    got = pictures.read(src, wrap, 1, at)[:, 0] * 255
    assert np.allclose(got[:3], (200, 125, 87.5), atol=0.01)
    assert np.allclose(got[3:], {0: (200, 100), 1: (50, 0), 2: (0, 0), 3: (50, 0)}[wrap], atol=0.01)


def test_light_profiles_match_cycles(tmp_path):
    from orrunfx.core import value_nodes  # noqa: F401 - registers the nodes

    rows = "100 100 100 100\n100 200 300 400\n"
    (tmp_path / "t.ies").write_text(f"IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 4 2 1 2 0 0 0\n1 1 100\n0 45 90 180\n0 90\n{rows}")
    want = {(0, 0, -1): 7.0665, (1, 0, 0): 21.1995, (0, 1, 0): 7.0665, (-1, 0, 0): 21.1995, (0, 1, -1): 7.0665, (1, 0, -1): 14.133,
            (1, 1, 0): 14.133, (0.3, 0.8, -0.4): 8.4189}  # Blender 5.3.1, Cycles
    ctx = SimpleNamespace(node_id="n", frame=0, fps=24.0, dt=None, step=1 / 24, time=0.0, iteration=0)
    t = N.NODE_TYPES["value_ies"]
    k = t.cook(ctx, {"direction": None}, {**t.defaults, "file": str(tmp_path / "t.ies")})["value"]
    got = V.evaluate([k], len(want), {"P": np.array(list(want), float)})[0]
    assert got == pytest.approx(np.array(list(want.values())), rel=0.03)


def sheet_of(*lobes):
    """A sheet under a high sun, seen from above, with a look of these lobes: 24 x 24 pixels, 8 samples each."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer

    g = matgraph(L.Shader(list(lobes)), {})
    sc = Scene(camera=Camera(position=(0.0, 0.0, 2.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_deg=20.0, width=24, height=24), max_bounces=2)
    sc.materials = []
    m = sc.add_material(bsdf=Principled())
    sc.materials[m].graph = g
    sc.add_mesh("sheet", [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]], m)
    sc.add_lamp(kind="sun", power=3.0)  # straight down
    with FilmRenderer(sc, "vulkan") as r:
        r.render(8, seed=3)
        return np.asarray(r.image("srgb"), float)


def test_every_layer_of_a_leaf_gets_its_light_in_every_sample():
    """A leaf is a reflecting and a translucent layer. Lit in turns, half its samples would be dark and the rest twice as bright."""
    from orrunfx.core import look_nodes  # noqa: F401

    one = V.const((1.0, 1.0, 1.0))
    top = L.Lobe(one, {"base": V.const((0.1, 0.3, 0.05)), "roughness": V.const(0.6), "ior": V.const(1.4)})
    through = L.Lobe(one, {"base": V.const((0.2, 0.4, 0.1))}, "translucent")
    alone, both = sheet_of(top), sheet_of(top, through)
    assert both.mean((0, 1)) == pytest.approx(alone.mean((0, 1)), rel=0.02)  # the sun is on this side: nothing comes through
    assert alone.mean() > 0.01
    assert both.std((0, 1)).max() < 0.05 * both.mean()


def test_a_window_room_looks_the_same_in_the_renderer():
    """The graph's room (NumPy) and the film's are the same picture, seen from the side."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang.film import FilmRenderer

    from orrunfx.core import room_nodes as R

    s = {k: V.const(v) for k, v in dict(width=4.0, height=2.8, depth=4.5, seed=0.0, variety=0.6, daylight=0.3, lamps=1.0, lit=0.5, warmth=2800.0,
                                        curtains=0.35).items()}
    s |= {"at": None, "move": V.const((0.0, 0.0, 0.0), "vector"), "walls": V.const((0.7, 0.7, 0.6), "colour"), "floor": V.const((0.3, 0.2, 0.1), "colour")}
    outs = R._room(s, {"furniture": True}, None)
    one = V.const((1.0, 1.0, 1.0))
    shader = L.Shader([L.Lobe(one, {"base": V.const((0.0, 0.0, 0.0)), "roughness": V.const(1.0), "ior": V.const(1.0)})])
    shader.emit = outs[0]
    w, h, eye = 96, 54, np.array([5.0, -7.0, 3.4])
    sc = Scene(camera=Camera(position=tuple(eye), target=(8.0, 0.0, 3.4), width=w, height=h, fov_deg=40), environment=(0, 0, 0), max_bounces=1)
    sc.materials = []
    m = sc.add_material(bsdf=Principled())
    sc.materials[m].graph = matgraph(shader, {})
    sc.add_mesh("wall", np.array([[-20, 0, -9], [40, 0, -9], [40, 0, 20], [-20, 0, 20]], float), np.array([[0, 1, 2], [0, 2, 3]]), m)
    with FilmRenderer(sc, "vulkan") as r:
        r.render(16, seed=1)
        film = np.asarray(r.image("srgb"), float)
    f = np.array([3.0, 7.0, 0.0]) / np.hypot(3.0, 7.0)
    right = np.cross(f, [0, 0, 1])
    y, x = np.mgrid[0:h, 0:w]
    k = np.tan(np.radians(20.0))  # (the angle is the picture's width)
    d = f + (((x + 0.5) * 2 - w) / w * k)[..., None] * right + ((h - (y + 0.5) * 2) / w * k)[..., None] * np.array([0, 0, 1.0])
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    p = eye + d * (-eye[1] / d[:, 1])[:, None]
    n = np.broadcast_to([0.0, -1.0, 0.0], p.shape)
    want = V.evaluate([outs[0]], len(p), {"P": p, "N": n, "sh_ng": n, "sh_view": -d})[0].reshape(h, w, 3)
    off = np.abs(film - want).max(-1)
    assert np.median(off) < 0.01 * want.mean() and (off < 0.1 * want.mean()).mean() > 0.7, (np.median(off), want.mean(), film.mean())


def test_a_window_rooms_edges_stand_where_a_built_rooms_would():
    """From three places: the floor and ceiling of the flat room cover the pixels a real box's would, within one pixel."""
    from PIL import Image, ImageDraw, ImageFilter

    from orrunfx.core import room_nodes as R

    W, H, D, n = 4.0, 2.8, 4.5, 200
    s = {k: V.const(v) for k, v in dict(width=W, height=H, depth=D, seed=0.0, variety=0.0, daylight=1.0, lamps=0.0, lit=0.0, warmth=6500.0,
                                        curtains=0.0).items()}
    s |= {"at": None, "move": V.const((0.0, 0.0, 0.0), "vector"), "walls": V.const((0.02, 0.02, 0.7), "colour"), "floor": V.const((0.7, 0.02, 0.02), "colour")}
    glow = R._room(s, {"furniture": False}, None)[0]
    y, x = np.mgrid[0:n, 0:n]
    p = np.stack([(x + 0.5) / n * W, 0 * x, (1 - (y + 0.5) / n) * H], -1).reshape(-1, 3)  # one window, its room behind it (+y)
    for eye in ([2.0, -3.0, 1.4], [-1.0, -4.0, 2.6], [6.0, -2.5, 0.6]):
        d = p - eye
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out = V.evaluate([glow], len(p), {"P": p, "N": np.broadcast_to([0.0, -1.0, 0.0], p.shape), "sh_ng": np.broadcast_to([0.0, -1.0, 0.0], p.shape),
                                          "sh_view": -d})[0].reshape(n, n, 3)
        red, blue = out[..., 0], out[..., 2]
        for z, got in ((0.0, red > 3 * blue), (H, (np.abs(red / np.maximum(blue, 1e-9) - 0.8 / 0.78) < 0.3) & (y < 0.45 * n))):  # (lower down: skirting)
            corners = np.array([(0, 0, z), (W, 0, z), (W, D, z), (0, D, z)], float)
            t = -eye[1] / (corners[:, 1] - eye[1])
            q = np.array(eye) + t[:, None] * (corners - eye)  # where the pane shows each corner
            im = Image.new("L", (n, n))
            ImageDraw.Draw(im).polygon([(a / W * n - 0.5, (1 - b / H) * n - 0.5) for a, b in q[:, [0, 2]]], fill=255)
            least, most = (np.asarray(im.filter(k(3))) > 0 for k in (ImageFilter.MinFilter, ImageFilter.MaxFilter))
            edge = np.zeros((n, n), bool)
            edge[2:-2 if z == 0.0 else int(0.45 * n), 2:-2] = True
            assert least.sum() > 200 and not (least & ~got & edge).any() and not (got & ~most & edge).any(), (eye, z)
