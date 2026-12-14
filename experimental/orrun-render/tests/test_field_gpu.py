"""FR1: the unified field as a primitive of the Warp path tracer (orrunrender.field_gpu and its use in render.py).

The CPU reference of FR0 (``field.intersect``) defines a field hit; the Warp kernel must find the same hits. Then
the field must render like the mesh of the same surface: a white furnace on a field sphere, and a field sphere in
the Cornell box against a finely tessellated mesh sphere, path traced, cached (real-time) and spectral."""
import inspect
from pathlib import Path

import numpy as np
import pytest

from orrunrender import Renderer
from orrunrender import field as F
from orrunrender import field_gpu as G
from orrunrender import metrics as M
from orrunrender.bench import scenes as S
from orrunrender.scene import FieldInstance, Scene, uv_sphere

DATA = Path(__file__).parent / "data"


def u0(name):
    z = np.load(DATA / "bricks_u0.npz")
    return {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(name + "/")}


def upload(bs, device, matrix=None, smooth=True):
    m = np.eye(4)[:3] if matrix is None else np.asarray(matrix)[:3]
    return G.FieldUpload([FieldInstance("f", bs, m, 0)], device, smooth=smooth)


@pytest.mark.parametrize("name", ["hard", "smooth"])
def test_warp_hits_match_cpu_reference(device, name):
    sub = u0(name)
    bs = F.from_arrays(sub)
    o, d = sub["rays.o"], sub["rays.d"]
    ref = F.intersect(bs, o, d)
    t, inst, n = G.trace_rays(upload(bs, device, smooth=False), o, d, device=device)
    hit = np.isfinite(t)
    assert np.array_equal(hit, ref.hit)
    assert np.all(inst[hit] == 0)
    assert np.max(np.abs(t[hit] - ref.t[hit])) / bs.cell < 0.003  # float32 vs float64, f16 apron
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[hit], ref.normal[hit]), -1, 1)))
    assert ang.max() < 0.2  # the same faceted normal


def test_smooth_normals_are_the_default_and_4x_better(device):
    """Central differences across brick faces: the smooth U0 object's p99 normal error drops from ~5.3 to ~1.2
    degrees, the same as the CPU reference's ``BrickSet.gradient``."""
    sub = u0("smooth")
    bs = F.from_arrays(sub)
    o, d = sub["rays.o"], sub["rays.d"]
    ref = F.intersect(bs, o, d)
    res = {}
    for smooth in (False, True):
        t, _, n = G.trace_rays(upload(bs, device, smooth=smooth), o, d, device=device)
        h = F.FieldHit(t, n, ref.brick, ref.cell, ref.entering)
        res[smooth] = F.compare(h, sub["true.t"], sub["true.n"], d, bs.cell)
    assert res[True]["normal_err_deg_p99"] < 1.5
    assert res[True]["normal_err_deg_p99"] * 4 < res[False]["normal_err_deg_p99"]
    p = o + d * np.where(ref.hit, ref.t, 0)[:, None]
    g = bs.gradient(p[ref.hit])
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    t, _, n = G.trace_rays(upload(bs, device), o, d, device=device)
    assert np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[ref.hit], g), -1, 1))).max() < 0.5
    assert inspect.signature(Renderer).parameters["field_normals"].default == "smooth"


def test_instances_transform_rays_and_normals(device):
    """One store under two transforms (rotation, non-uniform scale, translation): hits equal the reference on the
    rays taken into each instance's space, and normals follow the inverse transpose."""
    sub = u0("smooth")
    bs = F.from_arrays(sub)
    c, s = np.cos(0.7), np.sin(0.7)
    a = np.array([[c, -s, 0, 3.0], [s, c, 0, -1.0], [0, 0, 1, 0.5]]) @ np.diag([1.5, 0.8, 1.2, 1.0])
    b = np.array([[1, 0, 0, -4.0], [0, 1, 0, 0], [0, 0, 1, 0]], float)
    up = G.FieldUpload([FieldInstance("a", bs, a, 0), FieldInstance("b", bs, b, 0)], device)
    assert up.n_bricks == len(bs.levels[0])  # the store is uploaded once
    for k, m in enumerate((a, b)):
        m4 = np.vstack([m, [0, 0, 0, 1]])
        o_l, d_l = F.camera_rays([0.9, -1.2, 0.8], [0.05, 0, 0], 16)
        o_w = o_l @ m4[:3, :3].T + m4[:3, 3]
        d_w = d_l @ m4[:3, :3].T  # not unit: t is the same number in both spaces
        ref = F.intersect(bs, o_l, d_l)
        t, inst, n = G.trace_rays(up, o_w, d_w, device=device)
        hit = np.isfinite(t)
        assert np.array_equal(hit, ref.hit) and ref.hit.sum() > 50
        assert np.all(inst[hit] == k)
        assert np.max(np.abs(t[hit] - ref.t[hit])) / bs.cell < 0.003
        g = bs.gradient(o_l[hit] + d_l[hit] * ref.t[hit, None])
        gw = g @ np.linalg.inv(m4[:3, :3])  # inverse transpose
        gw /= np.linalg.norm(gw, axis=1, keepdims=True)
        assert np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[hit], gw), -1, 1))).max() < 0.5


def test_inside_and_window(device):
    bs = S.field_sphere((0, 0, 0), 0.5, 1 / 32)
    up = upload(bs, device)
    t, _, n = G.trace_rays(up, [[0, 0, 0]], [[0, 0, 1.0]], device=device)
    assert abs(t[0] - 0.5) < 0.05 / 32 and n[0, 2] > 0.99  # the exit, outward normal
    t, _, _ = G.trace_rays(up, [[0, 0, -2.0]], [[0, 0, 1.0]], tmax=1.4, device=device)
    assert np.isinf(t[0])
    t, _, _ = G.trace_rays(up, [[0, 0, -2.0]], [[0, 0, 1.0]], tmin=1.6, device=device)
    assert abs(t[0] - 2.5) < 0.05 / 32  # past the front: the back
    t, _, _ = G.trace_rays(upload(bs, device), [[0, 0, -2.0], [3.0, 0, -2.0]], [[0, 0, 1.0], [0, 0, 1.0]],
                           device=device)
    assert np.isfinite(t[0]) and np.isinf(t[1])


def test_scene_refuses_lights_and_subsurface_and_round_trips(tmp_path):
    bs = S.field_sphere((0, 0, 0), 0.3, 1 / 32)
    s = Scene()
    with pytest.raises(ValueError, match="light"):
        s.add_field("x", bs, s.add_material(emission=(1, 1, 1)))
    with pytest.raises(ValueError, match="FR6"):
        s.add_field("x", bs, s.add_material(subsurface=1.0))
    m = s.add_material((0.2, 0.4, 0.6))
    s.add_field("a", bs, m, np.diag([2.0, 1, 1, 1]))
    s.add_field("b", bs, m)
    s.save(tmp_path / "sc")
    back = Scene.load(tmp_path / "sc")
    assert [f.name for f in back.fields] == ["a", "b"]
    assert back.fields[0].bricks is back.fields[1].bricks  # still one store
    assert np.array_equal(back.fields[0].matrix, s.fields[0].matrix)
    assert np.array_equal(back.fields[0].bricks.levels[0].sdf, bs.levels[0].sdf)


@pytest.mark.parametrize("albedo", [0.8, 1.0])
def test_field_furnace(device, albedo):
    from orrunrender.bench.run import FURNACE_MAX_ERR, furnace_case

    r = furnace_case("field", albedo, 24, 256, device)
    assert r["error"] <= FURNACE_MAX_ERR, r


def cornell_ball(width, height, field: bool) -> Scene:
    """The Cornell box with its short box swapped for a ball: a field ball, or a fine mesh of the same ball."""
    s = S.cornell(width, height, max_bounces=4)
    s.meshes = [m for m in s.meshes if m.name != "short_box"]
    white = s.meshes[0].material
    c, r = (0.35, -0.3, 0.3), 0.3
    if field:
        s.add_field("ball", S.field_sphere(c, r, r / 24), white)
    else:
        s.add_mesh("ball", *uv_sphere(c, r, 128, 256), white)
    return s


@pytest.mark.parametrize("mode", ["path", "cache", "spectral"])
def test_field_ball_renders_like_a_mesh_ball(device, mode):
    """Shading, shadows, inter-reflection and NEE on a field ball match the mesh ball. Both renders use the same
    seed, so their noise mostly cancels and FLIP shows the difference itself (FR1 target <= 0.03; measured
    0.009, against 0.12 between two seeds of the mesh). The real-time cache has no field entries until FR4: its
    field hits are path traced on, so the light is the same but noisier there; only the mean is compared."""
    kw = {"cache": True} if mode == "cache" else {"spectral": True} if mode == "spectral" else {}
    imgs = []
    for field in (False, True):
        r = Renderer(cornell_ball(48, 48, field), device=device, **kw)
        img = r.render(64, seed=5)
        imgs.append(r.image("srgb") if mode == "spectral" else img)
    mesh, fld = imgs
    assert abs(fld.mean() / mesh.mean() - 1) < (0.02 if mode == "cache" else 0.005)
    f = M.flip(fld, mesh)
    if f is not None and mode != "cache":
        assert f < 0.03


def test_aov_names_the_field_object(device):
    from orrunrender.aov import render_layers

    L = render_layers(cornell_ball(24, 24, True), 4, device=device)
    _, manifest = L.crypto["CryptoObject"]
    assert "ball" in manifest
    n = L["Normal"]
    assert np.isfinite(n).all()
