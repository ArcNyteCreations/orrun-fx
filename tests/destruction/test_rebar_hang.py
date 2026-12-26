# SPDX-License-Identifier: GPL-3.0-or-later
"""FS5 gate (docs/FIELD_MODELING.md): broken reinforced concrete hangs on its rebar."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.scene.scene import Joint


def _beam(bonded: bool) -> tuple[float, int]:
    """A 1.2 m concrete beam with four 16 mm bars, the bars cast into walls at both ends, its concrete broken
    (glue a ten-thousandth of real): the share of its mass still in place after a second, and pieces."""
    e = Engine()
    e.create_node("field_box", "beam_shape", {"size": [1.2, 0.2, 0.2], "center": [0, 0, 1.0]})
    e.create_node("field_material", "beam", {"material": "concrete"})
    e.connect("beam_shape", "field", "beam", "field")
    e.create_node("field_inside", "rebar", {"kind": "rebar", "spacing": 0.1, "size": 0.016, "wall": 0.03})
    e.connect("beam", "field", "rebar", "field")
    e.field_to_physical("rebar", resolution=96, pieces=24)
    bars = [b for b in e.scene.breakables if b.material == "steel"]
    assert len(bars) == 4
    if not bonded:  # the same beam with nothing joining the concrete to its bars
        e.scene.joints = []
    for b in bars:
        ends = np.asarray(b.points)[:, 0] + b.position[0]
        for x in (ends.min(), ends.max()):
            e.scene.joints.append(Joint(f"{b.name}@{x:+.2f}", b.name, "world", kind="fixed",
                                        point=(float(x), b.position[1], b.position[2])))
    e.scene.breakables = [replace(b, strength=1e-4) if b.material == "concrete" else b for b in e.scene.breakables]
    e.step(24)
    r = e.sim.solvers["rigid"]
    bb = next(x for x in r.breakables if x.material.name == "concrete")
    q = r.state_0.body_q.numpy()
    z = np.array([q[bb.first_body + p.index, 2] for p in bb.fracture.pieces])
    z0 = np.array([p.centre[2] for p in bb.fracture.pieces])
    vol = np.array([p.volume for p in bb.fracture.pieces])
    broken = r.stats()["breakables"]["rebar_beam"]["broken"]
    assert broken == r.stats()["breakables"]["rebar_beam"]["bonds"]  # every glue bond in the concrete broke
    held = np.abs(z0 - z) < 0.05
    return float((vol * held).sum() / vol.sum()), len(z)


@pytest.mark.usefixtures("vulkan")
def test_broken_reinforced_concrete_hangs_on_its_rebar():
    held, pieces = _beam(bonded=True)
    assert pieces >= 12
    assert held >= 0.9  # the pieces the bars run through hang on them; only loose cover can drop
    loose, _ = _beam(bonded=False)
    assert loose <= 0.1  # without the bond the same broken concrete falls off the bars
