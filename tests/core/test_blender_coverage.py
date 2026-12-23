# SPDX-License-Identifier: GPL-3.0-or-later
"""Every node of Blender's that was missing on 2026-12-22 has a node or setting here that does its job (docs/plans/blender-nodes.md, 1)."""

import re
from pathlib import Path

import pytest

from orrunfx.core.commands import COMMANDS
from orrunfx.core.nodegraph import NODE_TYPES

LIST = Path(__file__).parents[1] / "data" / "blender_nodes.txt"
ONE = re.compile(r"(\w+)(?:\[(\w+)(?:=([^\]]+))?\])?(?:>(\w+))?")


def rows():
    kind = ""
    for line in LIST.read_text(encoding="utf-8").splitlines():
        if line in ("# geometry", "# shader"):
            kind = line[2:]
        elif line and line[0] != "#":
            name, _, ours = line.partition(": ")
            yield kind, name, ours


ROWS = list(rows())


def test_the_list_is_whole():
    assert [sum(k == kind for k, _n, _o in ROWS) for kind in ("geometry", "shader")] == [151, 76]
    assert len({(k, n) for k, n, _o in ROWS}) == 227


@pytest.mark.parametrize("kind, name, ours", ROWS, ids=[f"{k}-{n}" for k, n, _o in ROWS])
def test_something_does_its_job(kind, name, ours):
    for part in ours.split(" + "):
        if part.startswith("command "):
            assert part.split()[1] in COMMANDS
            continue
        m = ONE.fullmatch(part)
        assert m, f"can't read {part!r}"
        node, setting, choices, output = m.groups()
        assert node in NODE_TYPES, f"there is no node {node}"
        t = NODE_TYPES[node]
        if setting:
            assert setting in t.params or setting in {s.name for s in t.inputs}, f"{node} has no {setting}"
        for c in choices.split(",") if choices else ():
            assert c in t.params[setting].choices, f"{node}'s {setting} has no {c}"
        if output:
            assert output in {s.name for s in t.outputs}, f"{node} has no output {output}"
