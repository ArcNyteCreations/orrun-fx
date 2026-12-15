"""FR1: the unified field as a primitive of the Slang path tracer.

The CPU reference of FR0 (``field.intersect``) defines a field hit; the Slang trace (``orrunrender.slang.probe``,
the same ``scene_query`` film mode traces with) must find the same hits. How the field renders is in test_slang.py."""
from pathlib import Path

import numpy as np
import pytest

from orrunrender import field as F
from orrunrender.bench import scenes as S
from orrunrender.scene import FieldInstance, Scene

DATA = Path(__file__).parent / "data"


def test_scene_refuses_lights_and_round_trips(tmp_path):
    bs = S.field_sphere((0, 0, 0), 0.3, 1 / 32)
    s = Scene()
    with pytest.raises(ValueError, match="light"):
        s.add_field("x", bs, s.add_material(emission=(1, 1, 1)))
    s.add_field("sss", bs, s.add_material(subsurface=1.0))  # FR6: subsurface walks inside the field
    s.fields.clear()
    m = s.add_material((0.2, 0.4, 0.6))
    s.add_field("a", bs, m, np.diag([2.0, 1, 1, 1]))
    s.add_field("b", bs, m)
    s.save(tmp_path / "sc")
    back = Scene.load(tmp_path / "sc")
    assert [f.name for f in back.fields] == ["a", "b"]
    assert back.fields[0].bricks is back.fields[1].bricks  # still one store
    assert np.array_equal(back.fields[0].matrix, s.fields[0].matrix)
    assert np.array_equal(back.fields[0].bricks.levels[0].sdf, bs.levels[0].sdf)




def u0(name):
    z = np.load(DATA / "bricks_u0.npz")
    return {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(name + "/")}


@pytest.mark.parametrize("name", ["hard", "smooth"])
def test_slang_hits_match_cpu_reference(name):
    from orrunrender.slang.probe import trace_rays

    sub = u0(name)
    bs = F.from_arrays(sub)
    o, d = sub["rays.o"], sub["rays.d"]
    ref = F.intersect(bs, o, d)
    t, inst, n = trace_rays([FieldInstance("f", bs, np.eye(4)[:3], 0)], o, d, field_normals="cell")
    hit = np.isfinite(t)
    assert np.array_equal(hit, ref.hit)
    assert np.all(inst[hit] == 0)
    assert np.max(np.abs(t[hit] - ref.t[hit])) / bs.cell < 0.003  # float32 vs float64, f16 apron
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[hit], ref.normal[hit]), -1, 1)))
    assert ang.max() < 0.2  # the same faceted normal
