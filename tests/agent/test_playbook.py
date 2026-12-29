# SPDX-License-Identifier: GPL-3.0-or-later
"""The field playbook (src/orrunfx/agent/playbook.md): its scripts run, and every tool and node it names is real."""

from __future__ import annotations

import re

import pytest

from orrunfx.agent import codemode, playbook, playbook_md
from orrunfx.agent.cli import install
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, Engine

pytest.importorskip("pydantic_monty")


@pytest.fixture(scope="module")
def alcove():
    """Every step's script, in order, with quick pictures: (engine, what each answered)."""
    e = Engine()
    said = []
    for s in playbook.steps():
        assert s.makes not in e.scene.graph["nodes"]
        said.append(e.run_script(re.sub(r"detail=\d+", "detail=96", playbook.script(s)), label=s.title))
        assert s.makes in e.scene.graph["nodes"], s.title
    return e, said


def test_every_step_runs_and_shows_its_work(alcove):
    e, said = alcove
    assert len(said) == 6 and all(len(r["pictures"]) == 1 for r in said)
    assert "nothing wrong" in said[3]["log"], "the bolted cover passes its fit check"
    assert len(e.parts_list("cover_seat_parts")["bolts"]) > 12
    look = e.scene_image(focus="trim_hit_paint", frame=20)
    assert "10 models" in look["caption"] and "frame 20" in look["caption"] and not look["warnings"]


@pytest.mark.usefixtures("vulkan")
def test_the_soot_is_seen_from_its_frame_through_the_camera(alcove, tmp_path):
    from PySide6.QtGui import QImage

    e, _ = alcove
    e.create_camera(name="down", eye=[0, -0.5, 3.0], target=[0, -0.45, 0.13], fov=20)

    def grey(frame):
        im = QImage(e.scene_image(width=320, camera="down", paint=True, labels=False, frame=frame, path=str(tmp_path / f"{frame}.png"))["image"])
        return sum(im.pixelColor(x, y).lightness() for x in range(130, 190, 6) for y in range(70, 130, 6)) / 100

    assert grey(20) < 0.8 * grey(0)


def test_the_launch_leaves_its_marks_from_their_frame_on(alcove):
    e, _ = alcove
    at = [[-1.17, -0.05, 0.75]]  # a centimetre under the trim's clean face, in the middle of the first dent
    assert e.field("trim_hit", 0.0).distance(at)[0] < 0 < e.field("trim_hit", 20.0).distance(at)[0]


def test_one_undo_takes_a_step_away():
    e = Engine()
    e.run_script(playbook.script(playbook.steps()[0], pictures=False))
    assert "frame" in e.scene.graph["nodes"]
    e.undo()
    assert "frame" not in (e.scene.graph or {"nodes": {}})["nodes"]


def test_the_playbook_names_only_real_tools_nodes_and_parts():
    text = playbook_md()
    called = set(re.findall(r"\b((?:field|parts|paint|object|scene|render|set|create|add|show)_\w+)\(", text))
    helpers = set(re.findall(r"def (\w+)\(", text))
    assert called - helpers <= set(COMMANDS), called - helpers - set(COMMANDS)
    assert set(re.findall(r'create_node\("(\w+)"', text)) <= set(G.NODE_TYPES)
    labels = {t.label for t in G.NODE_TYPES.values()}
    named = {"Outline", "Boolean", "Spline", "Cube", "Cylinder", "Damage", "Interior", "Physical Material"}  # as its "By hand" lines say them
    assert named <= labels, named - labels
    assert all(re.search(rf"\b{n}\b", text) for n in named) and not re.search(r"\bField (?:Outline|Boolean|Spline|Box|Damage|Inside|Material)\b", text)


def test_an_agent_gets_the_playbook_with_the_skill_and_from_the_docs(tmp_path):
    (skill,) = install([tmp_path])
    assert (skill.parent / "playbook.md").read_text(encoding="utf-8") == playbook_md()
    got = codemode.docs(["playbook", "field_dent"])
    assert got["docs"].startswith("# Model with Unified Fields") and "def field_dent" in got["docs"] and "unknown" not in got
    assert "orrunfx://playbook" in skill.read_text(encoding="utf-8")
