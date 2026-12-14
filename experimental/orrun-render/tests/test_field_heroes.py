"""FR6: hero instances (bricks store version 2, Characters C1): a hero store replaces the plain instances below it
inside its cover box, blended across the box's inner band (w = smoothstep(inside / band)). field_store is the CPU
reference; the GPU walk must stop on its blended surface."""
import numpy as np
import pytest

from orrunrender import Camera, Renderer, Scene
from orrunrender import field_gpu as G
from orrunrender import field_store as FS
from orrunrender.bench import scenes as S


def _assembly(band=0.15, r_hero=1.06):
    body = S.field_sphere((0, 0, 0), 1.0, 0.05)
    hand = S.field_sphere((0, 0, 0), r_hero, 0.02)  # a finer, slightly larger "hero" over the top cap
    return FS.Store("asm", None, {}, refs=[FS.Store("body", body, {}), FS.Store("hand", hand, {})],
                    inst_ref=np.array([0, 1]), inst_xf=np.tile(np.eye(4)[:3], (2, 1, 1)),
                    inst_priority=np.array([0, 1]),
                    inst_cover=np.array([[0.0] * 6, [-0.6, 0.5, -0.6, 0.6, 1.3, 0.6]]), inst_band=np.array([0.0, band]))


def test_cpu_blend_follows_the_spec():
    asm = _assembly()
    p = np.array([[0.0, 1.03, 0.0], [0.59, 0.8, 0.0], [0.9, 0.3, 0.0]])
    w = asm.hero_weight(p, 1)
    assert w[0] == 1.0 and 0 < w[1] < 0.05 and w[2] == 0.0
    body, hand = asm.refs[0].distance(p), asm.refs[1].distance(p)
    assert np.allclose(asm.distance(p), body + w * (hand - body))
    _d, who = asm.distance(p, nearest=True)
    assert list(who) == [1, 0, 0]  # material pick: the hero from w >= 0.5


@pytest.mark.parametrize("r_hero", [1.06, 1.25])  # 1.25: the hero stands out past the body's bricks
def test_gpu_hits_lie_on_the_blended_surface(device, r_hero):
    asm = _assembly(r_hero=r_hero)
    sc = Scene()
    asm.add_to(sc)
    assert sc.fields[1].priority == 1 and sc.fields[0].priority == 0
    xs = np.linspace(-0.93, 0.93, 160) + 0.0013  # off the brick planes (rays lying in one can slip through)
    o = np.stack([xs, np.full_like(xs, 3.0), np.full_like(xs, 0.1)], 1)
    d = np.tile([0.0, -1.0, 0.0], (len(xs), 1))
    t = G.trace_rays(G.FieldUpload(sc.fields, device), o, d, device=device)[0]
    assert np.isfinite(t).all()
    x = o + d * t[:, None]
    # 1/20 of the hero's cell; where a store has no level-0 brick both sides read its coarser levels (the GPU's
    # coarse aprons are f16: 1/4 cell)
    assert np.abs(asm.distance(x)).max() < (1e-3 if r_hero < 1.1 else 5e-3)
    w = asm.hero_weight(x, 1)
    assert ((w > 0) & (w < 1)).sum() > 10 and (w == 0).sum() > 10
    if r_hero < 1.1:
        assert (w == 1).sum() > 10  # all three regions
    assert (x[:, 1] > 0).all()  # never the far side


def test_heroes_must_not_overlap_and_field_instances_refuses():
    asm = _assembly()
    with pytest.raises(ValueError, match="add_to"):
        asm.field_instances()
    sc = Scene()
    asm.add_to(sc)
    sc.add_field("hand2", sc.fields[1].bricks, 0, None, (2, (0.0, 0.0, 0.0, 0.5, 1.2, 0.5), 0.1))
    with pytest.raises(ValueError, match="overlap"):
        G.FieldUpload(sc.fields, "cpu")


def test_hero_scene_renders_and_round_trips(tmp_path):
    asm = _assembly()
    sc = Scene(camera=Camera(position=(0, 4, 0.2), target=(0, 0, 0.2), fov_deg=35, width=12, height=12))
    sc.environment = (1.0, 1.0, 1.0)
    asm.add_to(sc)
    sc.save(tmp_path / "h")
    back = Scene.load(tmp_path / "h")
    assert back.fields[1].priority == 1 and back.fields[1].band == pytest.approx(0.15)
    a = Renderer(sc, device="cpu").render(4, seed=1)
    b = Renderer(back, device="cpu").render(4, seed=1)
    assert np.array_equal(a, b) and 0 < a.mean() < 1
