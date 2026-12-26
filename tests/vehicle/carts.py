"""Simple test shapes for the vehicle tests: boxes on cylinders, no finished models."""

import json

import numpy as np
from orrunfx.fields.model import FieldModel
from orrunfx.vehicle import model as M
from orrunfx.vehicle import nodes as N
from orrunfx.vehicle import parts as P
from orrunfx.vehicle import solve as S

FPS = 24.0


def shape(s=1.0, xs=(1.3, -1.3), ys=(0.8, -0.8), body=(4.0, 1.6, 0.8), z=0.9, r=0.35, w=0.22) -> FieldModel:
    nodes = {"body": {"kind": "box", "size": list(body), "transform": {"translate": [0, 0, z]}}}
    for x in xs:
        for y in ys:
            nodes[f"wheel{len(nodes) - 1}"] = {"kind": "cylinder", "radius": r, "height": w,
                                               "transform": {"translate": [x, y, r], "rotate": [90, 0, 0]}}  # fmt: skip
    nodes["root"] = {"kind": "union", "children": list(nodes), "transform": {"scale": s}}
    return FieldModel(nodes, "root")


def settings(**kw) -> dict:
    return {**{k: v[1] for k, v in N.VEHICLE.items()}, **kw}


def vehicle(f=None, pulls=0.0, **kw) -> M.Vehicle:
    f = f or shape()
    sh, ws = P.measure(f, [M.Wheel(k) for k in P.find_wheels(f)], "+X")
    return M.build("v", sh, ws, settings(**kw), pulls)


def cart(**kw) -> M.Vehicle:
    return vehicle(shape(xs=(0.0,), body=(2.0, 1.2, 0.5)), **{"coupling": (2.2, 0.0, 0.5), **kw})


def standing(v: M.Vehicle, xy=(0.0, 0.0), yaw=0.0) -> S.Car:
    return S.Car(v, [xy[0], xy[1], v.com[2]], S.quat_z(yaw))


def roll(train: S.Train, seconds: float, orders, each=None) -> None:
    n = train.steps()
    h = 1.0 / FPS / n
    for i in range(int(round(seconds * FPS)) * n):
        o = orders(i * h) if callable(orders) else orders
        train.step(h, o if isinstance(o, list) else [o])
        if each:
            each((i + 1) * h)


def told(**kw):
    """A Drive node's keyed settings as numbers, or as functions of the frame."""
    d = {**{k: v[1] for k, v in N.DRIVE.items()}, "speed": 8.0, **kw}
    d["motor"] = d["motor"] if callable(d["motor"]) else float(d["motor"])
    return lambda name, frame: d[name](frame) if callable(d[name]) else d[name]


def scene(name="veh", points=((0, 0, 0), (10, 6, 0), (20, 0, 0), (30, -6, 0), (40, 0, 0)), trailer=False, **drive):
    """An app scene with a test vehicle on a curve: the engine."""
    from orrunfx.core.commands import Engine

    e = Engine()

    def make(n, xs, body, **p):
        e.create_node("field_box", f"{n}_body", {"size": list(body), "center": [0, 0, 0.9]})
        e.create_node("field_boolean", f"{n}_model", {"mode": "union"})
        e.connect(f"{n}_body", "field", f"{n}_model", "a")
        for i, (x, y) in enumerate((x, y) for x in xs for y in (0.8, -0.8)):
            e.create_node("field_cylinder", f"{n}_wheel{i}", {"radius": 0.35, "height": 0.22, "center": [x, y, 0.35], "rotation": [90, 0, 0]})
            e.connect(f"{n}_wheel{i}", "field", f"{n}_model", "b")
        e.create_node("vehicle", n, p)
        e.connect(f"{n}_model", "field", n, "field")

    make(name, (1.3, -1.3), (4.0, 1.4, 0.8))
    if trailer:
        make("cart", (0.0,), (2.0, 1.2, 0.5), coupling=[2.2, 0, 0.5])
        e.connect("cart", "field", name, "trailer")
    e.create_node("field_spline", "road", {"points": json.dumps([{"co": list(p), "handle": "auto"} for p in points])})
    e.create_node("vehicle_drive", "go", drive)
    e.connect(name, "field", "go", "field")
    e.connect("road", "field", "go", "curve")
    e.set_node_flag("go", "display")
    return e


def field_at(e, frame, node="go", cache=None):
    from orrunfx.core.nodegraph import Graph

    return Graph(e.scene.graph).evaluate(node, cache=cache if cache is not None else {}, frame=frame, fps=FPS)["field"]


def flat(v) -> np.ndarray:
    return np.asarray(v, float)[:2]
