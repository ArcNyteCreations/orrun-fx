# SPDX-License-Identifier: GPL-3.0-or-later
"""Laying the node graph out again (app/node_tidy.py) and typed lengths (lengths.py)."""

import random

import pytest

from orrunfx import lengths
from orrunfx.app import node_tidy as T


def apart(at, boxes):
    ks = list(at)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            (ax, ay), (bx, by) = at[a], at[b]
            assert ax + boxes[a][2] <= bx + 1e-6 or bx + boxes[b][2] <= ax + 1e-6 or ay + boxes[a][3] <= by + 1e-6 \
                or by + boxes[b][3] <= ay + 1e-6, f"{a} lies on {b}"


def test_a_shuffled_graph_flows_left_to_right_and_nothing_overlaps():
    rng = random.Random(4)
    for n in (2, 7, 40):
        boxes = {f"n{i}": (rng.uniform(0, 900), rng.uniform(0, 900), 200.0, rng.uniform(40, 220)) for i in range(n)}
        links = [(f"n{rng.randrange(i)}", f"n{i}") for i in range(1, n) for _ in range(2)]
        at = T.tidy(boxes, links)
        apart(at, boxes)
        assert set(at) == set(boxes)
        assert all(at[a][0] + 200.0 < at[b][0] for a, b in links)
        assert min(p[0] for p in at.values()) == pytest.approx(min(b[0] for b in boxes.values())), "it stays where it was"


def test_crossed_wires_are_uncrossed_and_a_chain_is_straight():
    box = (0.0, 0.0, 100.0, 50.0)
    boxes = {"a": box, "b": (0, 100, 100, 50), "c": (300, 0, 100, 50), "d": (300, 100, 100, 50)}
    at = T.tidy(boxes, [("a", "d"), ("b", "c"), ("a", "e")])
    assert (at["a"][1] < at["b"][1]) == (at["d"][1] < at["c"][1])
    chain = {k: (0.0, i * 90.0, 100.0, 40.0 + 10 * i) for i, k in enumerate("vwxyz")}
    at = T.tidy(chain, list(zip("vwxy", "wxyz", strict=True)))
    assert len({round(at[k][1] + chain[k][3] / 2, 3) for k in at}) == 1


def test_wires_into_one_node_come_in_the_order_of_its_inputs():
    box = (0.0, 0.0, 100.0, 50.0)
    boxes = {"dome": box, "wall": (0, 100, 100, 50), "house": (300, 0, 100, 90)}
    at = T.tidy(boxes, [("dome", "house", 0.5), ("wall", "house", 0.0)])
    assert at["wall"][1] < at["dome"][1]


def test_loops_and_loose_nodes_are_no_trouble():
    boxes = {k: (0.0, 0.0, 100.0, 50.0) for k in "abcdefg"}
    at = T.tidy(boxes, [("a", "b"), ("b", "c"), ("c", "a")])
    apart(at, boxes)
    assert T.tidy({}, []) == {}


def test_lengths_are_metres_unless_a_unit_says_otherwise():
    for text, m in (("0.5", 0.5), ("5mm", 0.005), ("5 cm", 0.05), ("-2,5cm", -0.025), ("1m", 1.0), ("2in", 0.0508), (".5", 0.5)):
        assert lengths.parse(text) == pytest.approx(m), text
    for text in ("", "mm", "5q", "1e999", "nan", "-"):
        assert lengths.parse(text) is None, text
    assert all(lengths.begun(t) for t in ("5c", "-", "5m", "1.", "2 ", "")) and not lengths.begun("5q")
    assert [lengths.words(v) for v in (0.005, 0.05, 1.5)] == ["5.00 mm", "5.00 cm", "1.500 m"]
