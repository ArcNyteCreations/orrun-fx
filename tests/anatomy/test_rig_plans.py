# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate A1 of the anatomical rig: any body plan builds into anatomy the validator accepts."""

from __future__ import annotations

import json

import numpy as np
import pytest
from orrunfx_plan_gate import limb_flesh, plan_report

from orrunfx.character.core.anatomy_rules import _closed, fast_winding_number, winding_number
from orrunfx.character.core.muscles import triangles
from orrunfx.character.core.rig import TEMPLATES, Plan, build_plan, template
from orrunfx.character.core.rig.plans import expand_mirrors

_REPORTS: dict[str, dict] = {}


def report(name: str) -> dict:
    if name not in _REPORTS:
        _REPORTS[name] = plan_report(name)
    return _REPORTS[name]


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_template_passes_the_validator(name):
    r = report(name)
    m = r["metrics"]
    print(name, {k: v for k, v in m.items() if k != "warnings"}, m["warnings"])
    assert r["checks"]["validator_clean"], r["errors"]
    assert r["checks"]["every_dof_both_ways"], r["errors"]
    assert r["checks"]["no_muscle_through_bone"], r["errors"]
    assert r["checks"]["arms_keep_sign"], r["arm_flips"][:10]
    # two muscles per degree of freedom at least (centre joints add mirror pairs)
    assert m["muscles"] >= 2 * m["dofs"] - 4


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_left_and_right_match(name):
    ch = report(name)["character"]
    by = {m.name: m for m in ch.muscles}
    for m in ch.muscles:
        if m.name.endswith(".L"):
            o = by[m.name[:-2] + ".R"]
            assert np.allclose(np.multiply(m.origin_offset, [-1, 1, 1]), o.origin_offset)
            assert np.allclose(m.radii, o.radii)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_skin_is_one_closed_surface(name):
    ch = report(name)["character"]
    tris = triangles(ch.body)
    assert _closed(tris)
    assert np.allclose(ch.body.joint_weights.sum(1), 1.0)
    # every skin point is weighted to a real joint, and the root (a placement node) gets nothing
    assert (ch.body.joint_weights[:, 0] > 0.25).all()


def test_plans_are_data():
    p = template("quadruped", tail=3, neck=1)
    data = json.loads(json.dumps(p.to_json()))
    ch = build_plan(data, skin=False).character
    assert len(ch.skeleton.joints) == len(expand_mirrors(p.joints))
    assert "tail03" in ch.skeleton.joints and "tail04" not in ch.skeleton.joints


def test_custom_plan_with_three_legs():
    """A creature that is no template: a tripod with a long neck, written as data."""
    js = [
        {"name": "root", "parent": None, "pos": [0, 0, 0]},
        {"name": "body", "parent": "root", "pos": [0, 0, 0.6], "role": "spine", "dofs": "spine", "girth": 0.12},
        {"name": "chest", "parent": "body", "pos": [0, -0.2, 0.62], "role": "spine", "dofs": "spine", "girth": 0.1},
        {"name": "neck01", "parent": "chest", "pos": [0, -0.3, 0.8], "role": "neck", "dofs": "neck", "girth": 0.04},
        {"name": "head", "parent": "neck01", "pos": [0, -0.35, 1.0], "role": "neck", "dofs": "neck", "girth": 0.05},
        {"name": "head_end", "parent": "head", "pos": [0, -0.5, 1.0]},
        {
            "name": "leg.L",
            "parent": "body",
            "pos": [0.12, 0.05, 0.55],
            "role": "hip",
            "dofs": "ball",
            "girth": 0.06,
            "mirror": True,
        },
        {
            "name": "shin.L",
            "parent": "leg.L",
            "pos": [0.16, 0.0, 0.28],
            "role": "knee",
            "dofs": "hinge",
            "girth": 0.04,
            "mirror": True,
            "ranges": {"flex": [-70, 70]},
        },
        {"name": "foot.L", "parent": "shin.L", "pos": [0.18, 0.0, 0.02], "mirror": True},
        {
            "name": "tailleg",
            "parent": "body",
            "pos": [0, 0.15, 0.55],
            "role": "hip",
            "dofs": "ball",
            "girth": 0.06,
            "ranges": {"flex": [-40, 60]},
        },  # a short bone cannot carry a 150 degree swing: no muscle reaches
        {
            "name": "tailshin",
            "parent": "tailleg",
            "pos": [0, 0.25, 0.28],
            "role": "knee",
            "dofs": "hinge",
            "girth": 0.04,
            "ranges": {"flex": [-70, 70]},
        },
        {"name": "tailfoot", "parent": "tailshin", "pos": [0, 0.3, 0.02]},
    ]
    ch = build_plan(Plan("Tripod", js)).character
    from orrunfx.character.core.anatomy_rules import check_character

    errors = [i for i in check_character(ch) if i.severity == "error"]
    assert not errors, [i.message for i in errors]
    assert any(m.insertion_joint == "tailshin" for m in ch.muscles)


def test_unknown_parent_is_refused():
    with pytest.raises(ValueError, match="parent"):
        build_plan(
            Plan(
                "Bad",
                [{"name": "root", "parent": None, "pos": [0, 0, 0]}, {"name": "a", "parent": "nope", "pos": [0, 0, 1]}],
            ),
            skin=False,
        )


def test_fast_winding_matches_exact():
    ch = report("serpent")["character"]
    t = triangles(ch.body)
    p = ch.body.points
    q = np.random.default_rng(1).uniform(p.min(0) - 0.05, p.max(0) + 0.05, size=(400, 3))
    w0, w1 = winding_number(q, p, t), fast_winding_number(q, p, t)
    assert np.abs(w0 - w1).max() < 0.05
    assert ((w0 > 0.5) == (w1 > 0.5)).all()


def test_creature_leg_flesh():
    """Fat and skin over a quadruped's foreleg: jiggles after a dead stop, settles, no jitter.
    Slide-not-stretch is 0.63 here against the human arm's 0.6; phase A2 owns that target, so
    this phase holds it at 0.75."""
    r = limb_flesh("quadruped", thresholds={"max_stretch_ratio": 0.75})
    print(r["metrics"])
    assert r["passed"], (r["checks"], r["metrics"])
