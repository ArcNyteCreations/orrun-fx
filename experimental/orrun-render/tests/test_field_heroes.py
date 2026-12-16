"""FR6: hero instances (bricks store version 2, Characters C1): a hero store replaces the plain instances below it
inside its cover box, blended across the box's inner band (w = smoothstep(inside / band)). field_store is the CPU
reference; the GPU walk must stop on its blended surface."""
import numpy as np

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


