"""Passes for compositing in Blender: light passes and light groups, data passes, Cryptomatte, and the
multilayer OpenEXR read back by OpenEXR and by Blender's own compositor."""

import json
import math
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from orrunrender import Camera, Renderer, Scene
from orrunrender.aov import crypto_hash, murmur3_32, render_layers, write_blender_exr
from orrunrender.bench import scenes as S
from orrunrender.scene import quad


def lit_hybrid(w=40, h=28):
    s = S.hybrid(width=w, height=h)
    for i, m in enumerate(s.materials):
        if m.is_emissive:
            m.lightgroup = "key"
    s.environment = (0.05, 0.05, 0.06)
    s.environment_lightgroup = "sky"
    return s


def test_murmur3_known_values():
    assert murmur3_32(b"") == 0
    assert murmur3_32(b"hello") == 0x248BFA47
    assert murmur3_32(b"Hello, world!") == 0xC0363E43
    for name in ("box", "hero/body", "splats"):  # ids are never inf, NaN or denormal as float32
        f = np.array([crypto_hash(name)], dtype=np.uint32).view(np.float32)[0]
        assert np.isfinite(f) and (f == 0 or abs(f) >= np.finfo(np.float32).tiny)


@pytest.mark.parametrize("spectral", [False, True])
def test_light_passes_add_up_to_combined(device, spectral):
    """DiffCol * (DiffDir + DiffInd) + Emit + Env is the beauty image, and so is the sum of the light
    groups when every light is in one."""
    L = render_layers(lit_hybrid(), 32, device=device, spectral=spectral)
    c = L["Combined"][..., :3]
    rec = L["DiffCol"] * (L["DiffDir"] + L["DiffInd"]) + L["Emit"] + L["Env"]
    assert np.allclose(rec, c, atol=1e-5)
    assert np.allclose(L["Combined_key"] + L["Combined_sky"], c, atol=1e-5)
    assert L["DiffDir"].max() > 0 and L["DiffInd"].max() > 0 and L["Combined_key"].max() > 0


def test_light_passes_match_renderer_split(device):
    """Direct light alone: with no bounces allowed there is no indirect light at all."""
    s = lit_hybrid()
    s.max_bounces = 0
    r = Renderer(s, device=device, passes=True)
    r.render(16)
    lp = r.light_passes()
    assert all(lp[k].max() == 0 for k in ("diff_indirect", "gloss_indirect", "trans_indirect"))
    assert lp["diff_direct"].max() > 0


BALL_ROWS = slice(11, 22)  # S.materials(48, 32): the balls' middle rows


def ball_cols(k, w=48):
    x0 = int(round((k - 2) * 1.3 / 6.5 / (2 * np.tan(np.radians(27.5))) * w + w / 2))
    return slice(x0 - w // 24, x0 + w // 24)


@pytest.mark.parametrize("spectral", [False, True])
def test_glossy_and_transmission_passes(device, spectral):
    """Every light pass times its colour pass, plus Emit and Env, is the beauty image; metal is glossy only,
    glass is glossy reflection + transmission, the plain floor is diffuse only."""
    L = render_layers(S.materials(48, 32, max_bounces=4), 16, device=device, spectral=spectral)
    c = L["Combined"][..., :3]
    rec = sum(L[f"{k}Col"] * (L[f"{k}Dir"] + L[f"{k}Ind"]) for k in ("Diff", "Gloss", "Trans")) + L["Emit"] + L["Env"]
    assert np.allclose(rec, c, atol=1e-5)
    mean = lambda name, k: L[name][BALL_ROWS, ball_cols(k)].mean()  # noqa: E731
    assert mean("GlossCol", 0) > 0.3 and mean("GlossDir", 0) > 0.1 and mean("TransCol", 0) == 0  # gold metal
    assert mean("TransCol", 1) > 0.4 and mean("TransInd", 1) > 0.05 and mean("GlossCol", 1) > 0  # glass
    for k in (0, 2, 3, 4):
        assert L["TransDir"][BALL_ROWS, ball_cols(k)].max() == 0 and L["TransInd"][BALL_ROWS, ball_cols(k)].max() == 0
    floor = (slice(-4, None), slice(None))
    assert L["GlossCol"][floor].max() == 0 and L["TransCol"][floor].max() == 0 and L["DiffCol"][floor].min() > 0.4


def test_hair_is_glossy(device):
    """Principled Hair is a glossy closure in Cycles: its light and colour go to the Gloss passes."""
    s = S.groom(24, 24, strands=1500, max_bounces=2)
    L = render_layers(s, 4, device=device)
    assert L["GlossCol"].max() > 0.2 and L["GlossDir"].max() > 0
    assert L["TransCol"].max() == 0


@pytest.mark.cycles
def test_passes_agree_with_cycles():
    """Each ball's colour passes within 1% of Cycles' and each light pass x colour within 4% (Filter
    Glossy off; 512 samples, the rest is noise, mostly caustics through the glass ball)."""
    pytest.importorskip("bpy")
    pytest.importorskip("OpenEXR")
    from orrunrender.bench import cycles

    s = S.materials(96, 64)
    ref = cycles.render_passes(s, spp=512, device="CPU", seed=1)
    L = render_layers(s, 512, device="cpu", seed=1)
    rows = slice(22, 44)
    for k in range(5):
        cols = ball_cols(k, 96)
        for kind in ("Diff", "Gloss", "Trans"):
            a, b = L[f"{kind}Col"][rows, cols].mean((0, 1)), ref[f"{kind}Col"][rows, cols].mean((0, 1))
            np.testing.assert_allclose(a, b, rtol=0.01, atol=1e-3, err_msg=f"ball {k} {kind}Col")
            light = lambda P: (P[f"{kind}Col"] * (P[f"{kind}Dir"] + P[f"{kind}Ind"]))[rows, cols].mean((0, 1))  # noqa: E731
            np.testing.assert_allclose(light(L), light(ref), rtol=0.04, atol=2e-3, err_msg=f"ball {k} {kind} light")


def plane_scene(w=16, h=12):
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), up=(0, 0, 1), fov_deg=60, width=w, height=h),
              environment=(1, 1, 1), max_bounces=2)
    m = s.add_material(albedo=(0.5, 0.4, 0.3), name="wall")
    s.add_mesh("hero/wall", *quad((-10, 3, -10), (20, 0, 0), (0, 0, 20)), m)
    return s


def test_data_passes(device):
    L = render_layers(plane_scene(), 8, device=device)
    assert np.allclose(L["Depth"], 3.0, atol=1e-4)  # distance along the view axis, not along the ray
    n = L["Normal"]
    assert np.allclose(n[..., 1], -1.0, atol=1e-5)  # world space, facing the camera
    assert np.allclose(L["Position"][..., 1], 3.0, atol=1e-4)
    assert np.allclose(L["DiffCol"], (0.5, 0.4, 0.3), atol=1e-6)
    assert np.allclose(L["AO"], 1.0)  # nothing in front of the wall
    assert np.allclose(L["Combined"][..., 3], 1.0)
    assert np.allclose(L["Vector"], 0.0)


def test_sky_depth_and_transparent_film(device):
    s = plane_scene()
    s.meshes.clear()
    L = render_layers(s, 4, device=device, transparent=True)
    assert np.all(L["Depth"] == 1.0e10)
    assert np.allclose(L["Combined"], 0.0)  # sky left out, alpha 0


def test_vector_pass_follows_cycles_layout(device):
    """Camera moved 0.1 to the left since the previous frame: the wall was further right in raster
    space then, so XY (previous - current) is positive x; the next frame continues the move."""
    s = plane_scene(w=20, h=10)
    s.camera_prev = Camera(position=(0.1, 0, 0), target=(0.1, 1, 0), up=(0, 0, 1), fov_deg=60, width=20, height=10)
    s.camera_next = Camera(position=(-0.1, 0, 0), target=(-0.1, 1, 0), up=(0, 0, 1), fov_deg=60, width=20, height=10)
    L = render_layers(s, 4, device=device)
    px = -0.1 / (3.0 * math.tan(math.radians(30))) * 0.5 * 20  # raster pixels per 0.1 sideways at depth 3
    v = L["Vector"]
    assert np.allclose(v[..., 0], px, atol=1e-3) and np.allclose(v[..., 1], 0, atol=1e-4)
    assert np.allclose(v[..., 2], px, atol=1e-3) and np.allclose(v[..., 3], 0, atol=1e-4)


def test_cryptomatte_coverage(device):
    s = S.hybrid(width=32, height=24)
    L = render_layers(s, 32, device=device)
    ranks, manifest = L.crypto["CryptoObject"]
    assert set(manifest) == {m.name for m in s.meshes} | {"splats"}
    cov = ranks[..., 1].sum(-1)
    assert np.all(cov <= 1 + 1e-6)
    splat_id = np.array([crypto_hash("splats")], dtype=np.uint32).view(np.float32)[0]
    splat_cov = np.where(ranks[..., 0] == splat_id, ranks[..., 1], 0).sum(-1)
    # the data pass and the matte count the same first hits (separate samples, so only on average)
    assert abs(splat_cov.mean() - L["SplatCoverage"].mean()) < 0.03
    assert set(L.crypto["CryptoAsset"][1]) == {nm.split("/")[0] for nm in manifest}


def test_exr_round_trip(tmp_path, device):
    OpenEXR = pytest.importorskip("OpenEXR")
    L = render_layers(lit_hybrid(24, 16), 8, device=device, space="acescg")
    write_blender_exr(tmp_path / "f.exr", L)
    f = OpenEXR.File(str(tmp_path / "f.exr"))
    ch = f.channels()
    assert np.array_equal(ch["ViewLayer.Combined"].pixels, L["Combined"])
    assert np.array_equal(ch["ViewLayer.Depth.Z"].pixels if "ViewLayer.Depth.Z" in ch else ch["ViewLayer.Depth"].pixels,
                          L["Depth"][..., 0])
    hdr = f.header()
    assert np.allclose(np.asarray(hdr["chromaticities"]), (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767))
    names = [v for k, v in hdr.items() if k.endswith("/name")]
    assert sorted(names) == ["ViewLayer.CryptoAsset", "ViewLayer.CryptoMaterial", "ViewLayer.CryptoObject"]
    manifests = [json.loads(v) for k, v in hdr.items() if k.endswith("/manifest")]
    assert any("splats" in m for m in manifests)


BLENDER_COMPOSITE = textwrap.dedent('''
    import sys, json
    import bpy, numpy as np
    path, out, matte, w, h = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    img = bpy.data.images.load(path)
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.render.compositor_device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    tree = bpy.data.node_groups.new("Comp", "CompositorNodeTree")
    sc.compositing_node_group = tree
    im = tree.nodes.new("CompositorNodeImage")
    im.image = img
    sockets = [o.name for o in im.outputs]
    cm = tree.nodes.new("CompositorNodeCryptomatteV2")
    cm.source = "IMAGE"
    cm.image = img
    cm.layer_name = "ViewLayer.CryptoObject"  # an error here = Blender did not find our Cryptomatte layers
    cm.matte_id = matte
    tree.links.new(im.outputs["Combined"], cm.inputs["Image"])
    go = tree.nodes.new("NodeGroupOutput")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    tree.links.new(cm.outputs["Matte"], go.inputs[0])
    sc.render.filepath = out + ".exr"
    sc.render.image_settings.file_format = "OPEN_EXR"
    bpy.ops.render.render(write_still=True)
    r = bpy.data.images.load(out + ".exr")
    px = np.array(r.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, 0]
    np.save(out + ".npy", px)
    open(out + ".json", "w").write(json.dumps({"sockets": sockets}))
''')


def test_blender_compositor_reads_it(tmp_path, device):
    """Blender's own compositor opens the file as a render layer with every pass as a socket, and its
    Cryptomatte node picks a matte equal to our coverage of that object."""
    pytest.importorskip("bpy")
    w, h = 32, 20
    L = render_layers(lit_hybrid(w, h), 16, device=device)
    exr = tmp_path / "f.exr"
    write_blender_exr(exr, L)
    script = tmp_path / "comp.py"
    script.write_text(BLENDER_COMPOSITE)
    out = tmp_path / "comp"
    subprocess.run([sys.executable, str(script), str(exr), str(out), "box", str(w), str(h)], check=True,
                   capture_output=True, timeout=300)
    info = json.loads((tmp_path / "comp.json").read_text())
    for p in ("Combined", "Alpha", "Depth", "Normal", "Vector", "Position", "AO", "DiffDir", "DiffInd", "DiffCol",
              "Emit", "Env", "Combined_key", "Combined_sky", "SplatCoverage", "CryptoObject00"):
        assert p in info["sockets"], (p, info["sockets"])
    ranks, _ = L.crypto["CryptoObject"]
    box = np.array([crypto_hash("box")], dtype=np.uint32).view(np.float32)[0]
    expect = np.where(ranks[..., 0] == box, ranks[..., 1], 0).sum(-1)
    matte = np.load(str(out) + ".npy")
    assert expect.max() > 0.5
    assert np.allclose(matte, expect, atol=1e-6)


def test_passes_off_by_default(device):
    """The beauty render alone skips the pass bookkeeping (real-time budget), and gives the same image (up to
    float rounding: the two are separately compiled kernels, and the GPU compiler fuses multiply-adds
    differently in each)."""
    s = lit_hybrid(16, 12)
    plain = Renderer(s, device=device)
    a = plain.render(8, seed=2)
    assert all(v.max() == 0 for v in plain.light_passes().values())
    b = Renderer(s, device=device, passes=True).render(8, seed=2)
    close = np.isclose(a, b, rtol=1e-4, atol=1e-6)
    assert close.mean() > 0.97  # a rounding difference can flip a rare Russian-roulette decision
    np.testing.assert_allclose(a.mean(), b.mean(), rtol=2e-3)
