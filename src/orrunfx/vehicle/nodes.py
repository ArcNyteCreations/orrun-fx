# SPDX-License-Identifier: GPL-3.0-or-later
"""The Vehicle and Drive nodes (docs/VEHICLES.md).

``field -> Vehicle -> Drive -> display``. Vehicle finds and measures the wheels and holds how the thing is built: weight,
springs, steering, tires, hitch. The field passes through at rest, a trailer (another Vehicle) hung on its hitch. Drive moves
it: exactly along a curve, or by its own wheels on the ground. Both stay exact fields, so a driven vehicle is a collider like
any other."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from ..anim.curve_path import Path
from ..core.nodegraph import KEY_EXTRA, RUN_COOKS, RUN_DEPS, GraphError, ParamSpec, Socket, node
from ..fields.model import FieldError, FieldModel
from ..rig.physical import qmat
from ..rig.solve import min_rot
from . import drive as D
from . import ground as GR
from . import linkage as L
from . import model as M
from . import parts as P
from . import undercarriage as UC

FIELD_IN = Socket("field", "field")
FIELD_OUT = Socket("field", "field")
_RUNS: OrderedDict = OrderedDict()  # run key -> (D.Run, its lock); a few kept, the oldest dropped
_RUNS_MAX = 6
_LOCK = threading.Lock()


@dataclass
class Unit:
    """One vehicle of a train: how it is built and the field it is made of."""

    v: M.Vehicle
    field: FieldModel


def train_of(f: FieldModel | None) -> list[Unit]:
    """The vehicles a Vehicle node put on its field, the puller first ([] for any other field)."""
    return [] if f is None else f.cached("vehicle", list)


def driven_of(f: FieldModel | None) -> dict | None:
    """What a Drive node knows of its frame: speed, wanted speed, share of the grip, m along the path, wheels."""
    return None if f is None else f.cached("vehicle_drive", lambda: None)


def _num(label, unit="", lo=0.0, hi=1e6, soft=(0.0, 1.0), step=0.01, dec=3, help="", **k) -> ParamSpec:
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help, **k)


def _pick(label, choices, help="") -> ParamSpec:
    return ParamSpec(label, choices=choices, help=help)


def _yes(label, help="") -> ParamSpec:
    return ParamSpec(label, toggle=True, help=help)


def _place(label, help="") -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-5.0, soft_max=5.0, step=0.01, vector=True, help=help)


def _parts(label, help="") -> ParamSpec:
    return ParamSpec(label, text=True, max_len=20_000, help=f"{help}. Part names with commas between (empty: found by name; none: there are none)")


VEHICLE = {
    "wheels": (ParamSpec("Wheels", text=True, max_len=200_000, help="The parts that are wheels, as data (empty: parts called wheel or tire, or round shapes standing on the ground)"), ""),
    "forward": (_pick("Forward", ("auto", "+X", "-X", "+Y", "-Y"), "The way it drives. Auto: square to its axles; for a model that stands at an angle, the end nearest the axis chosen"), "auto"),
    "mass": (_num("Mass", "kg", soft=(0.0, 3000.0), step=1.0, dec=1, help="Of the body, without its wheels (0: from its size)"), 0.0),
    "center_of_mass": (_place("Center of Mass", "Moved from the body's middle, in the vehicle's own directions: forward, left, up. Lower leans less in corners"), (0.0, 0.0, 0.0)),
    "wheel_mass": (_num("Wheel Mass", "kg", soft=(0.0, 60.0), step=0.5, dec=2, help="Of each wheel (0: from its size)"), 0.0),
    "suspension": (_yes("Suspension", "Off: the wheels sit fast in the body, as on a farm cart, and every bump goes straight into it"), True),
    "stiffness": (_num("Stiffness", "N/m", soft=(0.0, 100000.0), step=100.0, dec=0, help="Of the spring at each wheel (0: from the weight on it)"), 0.0),
    "damping": (_num("Damping", hi=5.0, help="How soon it stops swinging: 0 swings on, 1 comes back without swinging"), 0.35),
    "travel": (_num("Travel", "m", soft=(0.0, 0.5), help="How far a wheel can go up or down (0: from its size)"), 0.0),
    "anti_roll": (_num("Anti-Roll", hi=20.0, soft=(0.0, 2.0), help="Ties the two wheels of an axle: more leans less in corners"), 0.0),
    "steering": (_pick("Steering", ("front", "rear", "all", "none", "drawbar"), "Which wheels steer. Drawbar: the front axle turns with the bar it is pulled by"), "front"),
    "max_steering": (_num("Max Steering", "°", hi=85.0, soft=(0.0, 60.0), step=1.0, dec=1), 35.0),
    "ackermann": (_num("Ackermann", hi=1.5, help="1: the inner wheel turns further in, so that all roll cleanly round one middle; 0: both alike"), 1.0),
    "drive": (_pick("Drive", ("front", "rear", "all", "none"), "Which wheels the motor turns. None: it only rolls or is pulled"), "rear"),
    "differential": (_pick("Differential", ("open", "limited slip", "locked"), "How far the two driven wheels of an axle may turn at different speeds"), "open"),
    "pull": (_num("Max Acceleration", "m/s²", hi=1000.0, soft=(0.0, 15.0), step=0.1, dec=2), 4.0),
    "braking": (_num("Max Braking", "m/s²", hi=1000.0, soft=(0.0, 20.0), step=0.1, dec=2, help="As far as the grip allows"), 9.0),
    "top_speed": (_num("Top Speed", "m/s", soft=(0.0, 80.0), step=0.5, dec=2, help="0: no limit"), 0.0),
    "grip": (_num("Tire Grip", hi=10.0, soft=(0.0, 2.0), help="Friction with the ground: about 1 on dry road, 0.7 wet, 0.3 snow, 0.1 ice"), 1.0),
    "wheel_type": (_pick("Wheel Type", ("tire", "hard"), "Tire: air or rubber, presses flat under its load. Hard: wood, iron or solid plastic, always stays round and passes every bump on"), "tire"),
    "softness": (_num("Tire Softness", hi=0.3, soft=(0.0, 0.2), step=0.005, help="How far its own weight presses a tire flat, as a share of its radius"), 0.05),
    "tire_bounce": (_num("Tire Bounce", hi=1.0), 0.1),
    "rolling_resistance": (_num("Rolling Resistance", hi=1.0, soft=(0.0, 0.1), step=0.001, help="About 0.01 on road, 0.05 on grass, 0.2 in sand"), 0.012),
    "camber": (_num("Camber", "°", lo=-45.0, hi=45.0, soft=(-10.0, 10.0), step=0.1, dec=2, help="Plus tips the tops of the wheels outward"), 0.0),
    "caster": (_num("Caster", "°", lo=-45.0, hi=45.0, soft=(-10.0, 20.0), step=0.1, dec=2, help="How far the steering axis leans back"), 0.0),
    "wobble": (_num("Wobble", "°", hi=30.0, soft=(0.0, 8.0), step=0.1, dec=2, help="How crooked the wheels sit on their axles; each turns out of step with the others"), 0.0),
    "balance": (_pick("Balance", ("auto", "on", "off"), "Holds it upright and leans it into turns. Auto: when its wheels are in one line, as on a bicycle"), "auto"),
    "hitch": (_place("Hitch", "Where it pulls what comes behind, in its own directions (0, 0, 0: the back of the body, at axle height)"), (0.0, 0.0, 0.0)),
    "coupling": (_place("Hitch Type", "Where it is pulled, in its own directions (0, 0, 0: the front of the body, at axle height)"), (0.0, 0.0, 0.0)),
    "drawbar_parts": (ParamSpec("Drawbar Parts", text=True, max_len=4096, help="Parts that turn with the drawbar, with commas between"), ""),
}  # fmt: skip


SUSPENSION = {
    "type": (_pick("Type", L.TYPES, "What carries the wheels. Auto: from the parts there are. Fixed: the axle sits fast on the body, as on a farm cart. "
                   "Pivot axle: it rocks round one pin, as a wagon's or a tractor's front axle. Arm: a trailing arm or a swing axle"), "auto"),
    "axle": (_pick("Axle", ("all", "front", "rear", "1", "2", "3", "4", "5", "6"), "Which axle this is for, counted from the front. One node can do all; add another for an axle that is built differently"), "all"),
    "axle_parts": (_parts("Axle Parts", "The beam both wheels sit on, and what is fast on it"), ""),
    "arms": (_parts("Arms", "Lower or only arms"), ""),
    "upper_arms": (_parts("Upper Arms", "The upper ones of a double wishbone"), ""),
    "uprights": (_parts("Uprights", "What goes with a wheel and steers, but doesn't roll: knuckles, brakes"), ""),
    "springs": (_parts("Springs", "Coils get shorter; a leaf spring, that lies flat, bends"), ""),
    "shocks": (_parts("Shocks", "Shock absorbers, struts and forks: their upper half when the lower one is under Rods"), ""),
    "rods": (_parts("Rods", "The lower halves that slide into the shocks"), ""),
    "links": (_parts("Links", "Rods and shafts that keep their length: tie rods, drive shafts, Panhard rods"), ""),
    "points": (ParamSpec("Points", text=True, max_len=200_000, help="Where parts are joined, as data, for those found wrong: {part: [[x, y, z] on the body, [x, y, z] at the wheel]}"), ""),
    "stiffness": (_num("Stiffness", "N/m", soft=(0.0, 200000.0), step=100.0, dec=0, help="Of each spring itself; its leverage decides what the wheel feels (0: from the weight on it)"), 0.0),
    "damping": (_num("Damping", hi=5.0, help="Of the shocks, or of the springs when there are none: 0 swings on, 1 comes back without swinging"), 0.35),
    "travel": (_num("Travel", "m", soft=(0.0, 0.5), help="How far a wheel can go up or down (0: from its size and its arms)"), 0.0),
}  # fmt: skip


def suspension_of(f: FieldModel | None) -> list[L.Spec]:
    """What the Suspension nodes before a Vehicle say, the first one first."""
    return [] if f is None else f.cached("suspension", list)


@node("suspension", "Suspension", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={k: v[0] for k, v in SUSPENSION.items()}, defaults={k: v[1] for k, v in SUSPENSION.items()},
      summary="{type}, {axle}")  # fmt: skip
def _suspension(ctx, inputs, p):
    """Lets a vehicle's own axles, arms, springs and shocks carry its wheels. Put it before the Vehicle node. Parts are found by
    name (axle, arm, spring, shock, rod, link) where none are named here. The spring pushes where it is mounted and gets shorter, the
    shock slides, and the wheel moves and tips as the arms make it."""
    f = inputs.get("field")
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'field'")
    try:
        parts = {"axle": UC.names(p["axle_parts"]), **{r: UC.names(p[r]) for r in L.ROLES if r != "axle"}}
        spec = L.Spec(ctx.node_id, p["type"], p["axle"], parts, UC.points_of(p["points"]), float(p["stiffness"]), float(p["damping"]), float(p["travel"]))
    except M.VehicleError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    out = FieldModel(f.nodes, f.root, f.tags)
    before = suspension_of(f)
    out.cached("suspension", lambda: [*before, spec])
    return {"field": out}


@node("vehicle", "Vehicle", "field", "field", inputs=[FIELD_IN, Socket("trailer", "field")], outputs=[FIELD_OUT],
      params={k: v[0] for k, v in VEHICLE.items()}, defaults={k: v[1] for k, v in VEHICLE.items()},
      summary="Wheels with {steering} steering and {drive} drive")  # fmt: skip
def _vehicle(ctx, inputs, p):
    """Makes a vehicle of a model: finds its wheels, gives them springs, steering and grip. Any number of wheels, any size.
    Wire another Vehicle into Trailer to hitch it on; a Drive node after this one moves them all."""
    f = inputs.get("field")
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'field'")
    try:
        behind = train_of(inputs.get("trailer"))
        if inputs.get("trailer") is not None and not behind:
            raise M.VehicleError("what is wired into Trailer is not a vehicle: put a Vehicle node on it")
        wheels = M.wheels_of(p["wheels"]) or P.companions(f, [M.Wheel(k) for k in P.find_wheels(f)])
        if not wheels:
            raise M.VehicleError("no wheels found: select two wheels or more and the body, then Make Vehicle, or name its wheel parts in Wheels")
        bar = tuple(x.strip() for x in p["drawbar_parts"].split(",") if x.strip())
        specs = suspension_of(f)
        lost = set(ctx.above("field", "suspension", "vehicle") if ctx.above else ()) - {sp.name for sp in specs}
        if lost:
            raise M.VehicleError(f"{sorted(lost)[0]!r} doesn't reach it: put Suspension nodes right before the Vehicle, with nothing between")
        shape, wheels = P.measure(f, wheels, p["forward"], bar + UC.carried(f, wheels, specs, bar))
        links = UC.rig(f, shape, wheels, specs) if specs else None
        v = M.build(ctx.node_id, shape, wheels, p, M.coupling_load(behind[0].v) if behind else 0.0, links)
        units = [Unit(v, f), *behind]
        if len(units) > 1:
            units = _own_names(units)
        out = _at_rest(units, ctx.node_id)
    except (M.VehicleError, FieldError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    out.cached("vehicle", lambda: units)
    return {"field": out}


def _own_names(units: list[Unit]) -> list[Unit]:
    """The same train with the parts of a later vehicle renamed where an earlier one has the name (one cart hitched twice)."""
    taken: set[str] = set()
    out = []
    for u in units:
        nodes = u.field.nodes
        if taken & set(nodes):
            i = 2
            while taken & {f"{k}.{i}" for k in nodes}:
                i += 1
            name = {k: f"{k}.{i}" for k in nodes}
            u = Unit(_renamed(u.v, name), _named(u.field, name))
        taken |= set(u.field.nodes)
        out.append(u)
    return out


def _named(f: FieldModel, name: dict[str, str]) -> FieldModel:
    from ..fields.core.recipe import children_of

    nodes = {}
    for k, n in f.nodes.items():
        kids = set(children_of(n))
        for key, val in list(n.items()):
            if key in ("kind", "transform"):
                continue
            if isinstance(val, str) and val in kids:
                n[key] = name[val]
            elif isinstance(val, list) and val and all(isinstance(x, str) for x in val) and set(val) <= kids:
                n[key] = [name[x] for x in val]
        nodes[name[k]] = n
    tags = {f"{k}.{name[f.root].rsplit('.', 1)[1]}": {**t, "root": name.get(t["root"], t["root"])} for k, t in f.tags.items()}
    return FieldModel(nodes, name[f.root], tags)


def _renamed(v: M.Vehicle, name: dict[str, str]) -> M.Vehicle:
    ws = [replace(w, part=name[w.part], tire=name.get(w.tire, w.tire), more=[name[x] for x in w.more]) for w in v.wheels]
    return replace(v, wheels=ws, bar=tuple(name[b] for b in v.bar), links=v.links.renamed(name) if v.links is not None else None)


def _at_rest(units: list[Unit], node_id: str) -> FieldModel:
    """The train as it was modelled: each trailer behind what pulls it."""
    first = units[0].field
    if len(units) == 1:
        return FieldModel(first.nodes, first.root, first.tags)
    parts = [first]
    F = units[0].v.shape.frame
    at = F @ (units[0].v.com + units[0].v.hitch)
    for i, u in enumerate(units[1:], 1):
        Q = F @ u.v.shape.frame.T
        t = at - Q @ (u.v.shape.frame @ (u.v.com + u.v.coupling))
        t[2] = _foot(units[0].v) - _foot(u.v)  # its wheels on the same ground, whatever the heights of the two hitches
        parts.append(P.posed(u.field, f"{node_id}:{i}", (Q, t), {}, {}))
        at = Q @ (u.v.shape.frame @ (u.v.com + u.v.hitch)) + t
    return _joined(parts, node_id)


def _foot(v: M.Vehicle) -> float:
    return float((v.shape.hub[:, 2] - v.radius).min())


def _joined(parts: list[FieldModel], name: str) -> FieldModel:
    if len(parts) == 1:
        return parts[0]
    nodes: dict = {}
    tags: dict = {}
    for f in parts:
        nodes |= f.nodes
        tags |= f.tags
    nodes[name] = {"kind": "union", "children": [f.root for f in parts]}
    return FieldModel(nodes, name, tags)


DRIVE = {
    "mode": (_pick("Mode", D.MODES, "Follow path: exactly along the curve. Simulate: it steers itself along the curve by its wheels, and can slip, slide and tip over. With no curve it rolls by its weight, motor and keys"), "follow path"),
    "along": (_pick("Animate By", ("speed", "offset"), "Speed: in m/s. Offset: the place on the curve is keyed"), "speed"),
    "speed": (ParamSpec("Speed", "m/s", -1000.0, 1000.0, 0.0, 40.0, 0.1, 2, help="Below 0 it goes backwards"), 8.0),
    "offset": (ParamSpec("Offset Factor", "", -1000.0, 1000.0, 0.0, 1.0, 0.001, 4, help="With Move By offset: how far along the curve, 0 to 1; key it"), 0.0),
    "start": (ParamSpec("Start Frame", "", -1e6, 1e6, 0.0, 240.0, 1.0, 1), 1.0),
    "start_at": (ParamSpec("Start Distance", "m", -1e6, 1e6, 0.0, 100.0, 0.1, 2, help="How far along the curve it starts"), 0.0),
    "moving": (_yes("Start in Motion", "It has its speed on the first frame; off, it starts standing still"), True),
    "limits": (_yes("Slow for Corners", "Never faster than its tires hold and its motor and brakes allow"), True),
    "end": (_pick("At the End", ("stop", "go on"), "What it does where an open curve ends"), "stop"),
    "response": (_num("Response Time", "s", hi=10.0, soft=(0.05, 2.0), help="Simulate: how far ahead it looks when it steers. Longer cuts corners, shorter weaves"), 0.4),
    "motor": (_yes("Motor", "Off: it rolls freely (a cart let go on a hill)"), True),
    "steer": (ParamSpec("Steering", "", -1.0, 1.0, -1.0, 1.0, 0.01, 3, help="By hand: 1 is all the way left, -1 right"), 0.0),
    "steer_blend": (_num("Manual Steering", hi=1.0, help="0: the curve steers; 1: Steering does"), 0.0),
    "brake": (_num("Brake", hi=1.0), 0.0),
    "hand_brake": (_num("Hand Brake", hi=1.0, help="Simulate: locks the rear wheels"), 0.0),
    "drift": (_num("Drift", hi=1.0, help="How far it slides in corners, tail out. In Simulate it takes grip from the rear wheels"), 0.0),
    "overshoot": (_num("Overshoot", hi=3.0, soft=(0.0, 1.0), help="Follow path: how wide it runs out of corners"), 0.0),
    "banking": (ParamSpec("Banking", "", -10.0, 10.0, 0.0, 2.0, 0.01, 2, help="Follow path: how strongly its body leans in corners, 1 as its springs do"), 1.0),
    "grip": (_num("Ground Grip", hi=10.0, soft=(0.0, 1.5), help="Times the tires' own: key it for a patch of ice"), 1.0),
    "wheel_spin": (ParamSpec("Wheel Spin", "", -100.0, 100.0, 0.0, 3.0, 0.01, 2, help="Follow path: times how fast the wheels roll; 0 is locked, 2 spins"), 1.0),
    "bulge": (_num("Tire Bulge", hi=4.0, soft=(0.0, 2.0), help="How far a pressed tire bulges to its sides"), 1.0),
    "stick": (_num("Stick to Ground", hi=1.0, help="Follow path: 0 follows the curve through the air"), 1.0),
    "ground": (_pick("Ground", ("auto", "path", "floor"), "What it drives on. Auto: what is wired into Ground, or the curve itself"), "auto"),
    "floor": (ParamSpec("Floor Height", "m", -1e6, 1e6, -5.0, 5.0, 0.01, 3), 0.0),
    "floor_on": (_yes("Floor Under the Ground", "A level floor below what is wired into Ground as well"), False),
    "move": (_place("Location Offset", "Added at the end, in its own directions: forward, left, up"), (0.0, 0.0, 0.0)),
    "turn": (ParamSpec("Rotation Offset", "°", soft_min=-180.0, soft_max=180.0, step=1.0, decimals=1, vector=True, help="Added at the end about the ground under its middle: roll, pitch, yaw"), (0.0, 0.0, 0.0)),
    "substeps": (_num("Substeps", hi=2000, soft=(0, 60), step=1, dec=0, integer=True, help="Per frame (0: as many as its springs need)"), 0),
}  # fmt: skip


@node("vehicle_drive", "Drive", "field", "field",
      inputs=[FIELD_IN, Socket("curve", "field"), Socket("path", "geometry"), Socket("ground", "field")], outputs=[FIELD_OUT],
      params={k: v[0] for k, v in DRIVE.items()}, defaults={k: v[1] for k, v in DRIVE.items()}, time_dependent=True,
      summary="{mode} at {speed}")  # fmt: skip
def _drive(ctx, inputs, p):
    """Moves a Vehicle and what is hitched to it: exactly along a curve, or by its own wheels. Wire a Spline into Curve
    (or drawn curves into Path) and the terrain into Ground. A cart without a motor is pulled along the curve by its hitch."""
    raise GraphError(f"node {ctx.node_id!r}: a Drive node can't be used inside a function")  # (cooked by _drive_cook)


def _upstream(run, node_id: str, socket: str):
    links = run.incoming(node_id, socket)
    if not links:
        return None
    out = run.value(links[0]["from"])[links[0]["out"]]
    if socket == "path":
        from ..core.instances import real

        out = real(out)
    return out


def path_of(curve: FieldModel | None, geometry=None) -> Path | None:
    """The path in a field curve (Spline, moved or not) or in the first curve of a geometry."""
    try:
        if curve is not None:
            tr = P.Tree(curve)
            lines = [k for k in tr.order if tr.nodes[k]["kind"] in ("sweep", "polyline")]
            if len(lines) != 1 or lines[0] in tr.blocked:
                raise M.VehicleError("wire one Spline into Curve")
            n = tr.nodes[lines[0]]
            R, t, s = tr.above[lines[0]]
            R1, t1, s1 = P._frame(n)
            pts = (np.asarray(n["points"], np.float64) * s1 @ R1.T + t1) * s @ R.T + t
            return Path.of(pts, bool(n.get("cyclic")), tilt=n.get("tilts"))
        if geometry is not None and geometry.count("prim"):
            from ..core.path_nodes import _curves

            g, idx, at = _curves(type("C", (), {"node_id": ""}), {"geometry": geometry})
            idx = idx[: at[1]]
            tilt = np.asarray(g.read("point", "tilt"))[idx] if "tilt" in g.attribs["point"] else None
            return Path.of(np.asarray(g.P)[idx], bool(g.prim_closed[0]), tilt=tilt)
    except ValueError as e:
        raise M.VehicleError(f"its path: {e}") from None
    return None


def _start_run(run, node_id: str):
    return run.fork(frame=float(run.g.nodes[node_id]["params"]["start"]))


def _drive_cook(run, node_id: str, value_of):
    p = run.params_of(node_id)
    links = run.incoming(node_id, "field")
    if not links:
        raise GraphError(f"node {node_id!r}: nothing is wired into 'field'")
    first = _start_run(run, node_id)
    p0 = first.params_of(node_id)
    try:
        now = train_of(value_of(links[0]["from"])[links[0]["out"]])
        start = train_of(_upstream(first, node_id, "field"))
        if not now or not start:
            raise M.VehicleError("the field is not a vehicle: put a Vehicle node before Drive")
        sim, lock = _run_of(run, first, node_id, start, p0)
        with lock:
            fr = sim.at(float(run.frame))
        parts = [pose_unit(u, s.v, c, f"{node_id}:{i}" if len(now) > 1 else node_id, float(p["bulge"]))
                 for i, (u, s, c) in enumerate(zip(now, start, fr.cars, strict=True))]  # fmt: skip
        out = _joined(parts, node_id)
    except (M.VehicleError, FieldError) as e:
        raise GraphError(f"node {node_id!r}: {e}") from None
    run.res.cooked.extend(k for k in first.res.cooked if k not in run.res.cooked)
    c = fr.cars[0]
    info = {"speed": c.speed, "wanted": fr.wanted, "metres": fr.metres, "corner": fr.corner, "off": fr.off,
            "length": sim.path.length if sim.path is not None else 0.0, "steps": sim.n,
            "vehicles": [{"name": u.v.name, "place": (s.x - qmat(s.q) @ u.v.com).tolist(), "speed": s.speed,
                          "steering": np.degrees(s.steer).tolist(), "load": s.load.tolist(), "slip": s.slip.tolist(),
                          "up": s.u.tolist(), "press": s.press.tolist(), "body_on_ground": s.touch > 0.0} for u, s in zip(start, fr.cars, strict=True)]}  # fmt: skip
    out.cached("vehicle_drive", lambda: info)
    return {"field": out}


def _run_of(run, first, node_id: str, units: list[Unit], p0: dict):
    key = hashlib.sha1(_drive_key(run, node_id, told_too=False).encode()).hexdigest()
    with _LOCK:
        got = _RUNS.get(key)
        if got is not None and got[2].still(run):
            _RUNS.move_to_end(key)
            return got[:2]
        _RUNS.pop(key, None)
    path = path_of(_upstream(first, node_id, "curve"), _upstream(first, node_id, "path"))
    land = _upstream(first, node_id, "ground")
    r = min(float(u.v.radius.min()) for u in units)
    if p0["ground"] == "path" and path is None:
        raise M.VehicleError("Ground is the path, but no curve is wired in")
    if p0["ground"] == "auto" and land is not None:
        ground = GR.Field(land, r / 8.0, float(p0["floor"]) if p0["floor_on"] else None)
    elif p0["ground"] != "floor" and path is not None:
        ground = GR.Along(path, 0.25 * r)
    else:
        ground = GR.Flat(float(p0["floor"]))
    st = D.Settings(mode=p0["mode"], along=p0["along"], start=float(p0["start"]), start_at=float(p0["start_at"]), moving=bool(p0["moving"]),
                    limits=bool(p0["limits"]), response=float(p0["response"]), end=p0["end"], steps=int(p0["substeps"]))  # fmt: skip
    told = _Told(run, node_id)
    made = (D.Run([u.v for u in units], ground, path, st, told, run.fps), threading.Lock(), told)
    with _LOCK:
        got = _RUNS.setdefault(key, made)
        while len(_RUNS) > _RUNS_MAX:
            _RUNS.popitem(last=False)
    return got[:2]


class _Told:
    """A Drive node's keyed settings frame by frame, remembering what it answered: an expression may read anything in the
    scene, so a shot already worked out holds only while every answer would still be the same."""

    def __init__(self, run, node_id: str):
        self.run, self.node_id = run, node_id
        self.seen: dict[float, dict] = {}

    def _read(self, frame: float) -> dict:
        p = self.run.g.params_at(self.node_id, frame, self.run.fps)
        return {k: p[k] for k in D.KEYED}

    def __call__(self, name: str, frame: float):
        if frame not in self.seen:
            self.seen[frame] = self._read(frame)
        return self.seen[frame][name]

    def still(self, run) -> bool:
        self.run = run
        return not run.g.nodes[self.node_id].get("expr") or all(self._read(f) == v for f, v in list(self.seen.items()))


def pose_unit(u: Unit, v: M.Vehicle, s: D.Snap, name: str, bulge: float) -> FieldModel:
    """The vehicle's field as it stands in ``s``. ``v``: as it was measured at the start (its field may move by itself)."""
    F = v.shape.frame
    R = qmat(s.q)
    B, b = R @ F.T, s.x - R @ v.com
    moves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tires: dict[str, dict] = {}
    k = np.array([-math.sin(v.caster), 0.0, math.cos(v.caster)])
    hubs, tip = v.hub + s.u[:, None] * np.array([0.0, 0.0, 1.0]), None
    gives: dict[str, dict] = {}
    if v.links is not None:
        hubs, tip = v.links.state(s.u)[:2]
        for part, q in v.links.drawn(s.u, s.steer, lambda _i, a: _about(k, a)).items():
            Q, t = q["move"]
            moves[part] = (R @ Q @ F.T, s.x + R @ (t - v.com))
            if "stretch" in q:
                at, way, factor = q["stretch"]
                gives[part] = {"stretch": (F @ at, F @ way, factor)}
            elif "bend" in q:
                mid, way, half, rise = q["bend"]
                gives[part] = {"bend": (F @ mid, F @ way, half, F[:, 2], rise)}
    for i, w in enumerate(v.wheels):
        lean = v.camber * float(np.sign(v.hub[i, 1]))
        off = math.radians(v.wobble)
        W = (np.eye(3) if tip is None else tip[i]) @ _about(k, float(s.steer[i])) @ _about([1.0, 0.0, 0.0], -lean)
        spin = _about([0.0, 1.0, 0.0], float(s.turn[i]) + 2.4 * i * (off != 0.0)) @ _about([1.0, 0.0, 0.0], off)
        if off:
            spin = spin @ _about([0.0, 1.0, 0.0], -2.4 * i)
        Q = R @ W @ spin @ F.T
        mid = s.x + R @ hubs[i]
        t = mid - Q @ (F @ v.shape.hub[i])
        for part in (w.part, *w.more):
            moves[part] = (Q, t)
        up = s.normal[i] / np.linalg.norm(s.normal[i])
        axle = R @ W @ np.array([0.0, 1.0, 0.0])
        r, rim = float(v.radius[i]), float(v.shape.rim[i])
        low = r * math.sqrt(max(1.0 - float(axle @ up) ** 2, 0.0)) + 0.5 * float(v.width[i]) * abs(float(axle @ up))  # its reach down
        high = max(float(s.high[i]), rim + 0.05 * (r - rim))
        if s.press[i] > 0.0 and high < low - 1e-5 * r:
            tires[w.tire] = {"owner": _owner(u.field, w), "middle": mid, "axle": axle, "ground": up, "radius": r,
                             "width": float(v.width[i]), "high": high, "press": low - high, "bulge": bulge, "rim": rim}
            if s.edge[i, 3] > 0.0:
                tires[w.tire]["edge"] = (s.edge[i, :3] / np.linalg.norm(s.edge[i, :3]), max(float(s.edge[i, 3]), rim))  # fmt: skip
    if v.bar:
        turn = min_rot(v.coupling - v.pivot, s.bar)
        Q = R @ turn @ F.T
        t = s.x + R @ v.pivot - Q @ (F @ (v.com + v.pivot))
        for part in v.bar:
            moves[part] = (Q, t)
    return P.posed(u.field, name, (B, b), moves, tires, gives)


def _owner(f: FieldModel, w: M.Wheel) -> str:
    tr = f.cached("vehicle_tree", lambda: P.Tree(f))
    for part in (w.part, *w.more):
        if w.tire in tr.under(part):
            return part
    return w.part


def _about(axis, a: float) -> np.ndarray:
    from ..rig.solve import rot

    return rot(axis, math.degrees(a))


def _drive_key(run, node_id: str, told_too: bool = True) -> str:
    n = run.g.nodes[node_id]
    first = _start_run(run, node_id)
    ups = [[s, [[first.key(e["from"]), e["out"]] for e in first.incoming(node_id, s)]] for s in ("field", "curve", "path", "ground")]
    own = {k: v for k, v in n["params"].items() if k != "bulge"}
    told: list = [n.get("anim") or {}, n.get("expr") or {}]
    if n.get("expr") and told_too:  # what it was told on every frame so far may read anything in the scene
        a, z = float(first.frame), float(run.frame)
        told.append([[f, run.g.params_at(node_id, f, run.fps)] for f in np.arange(a - 1.0, max(z, a) + 4.0)])
    return json.dumps([ups, own, told, run.fps], sort_keys=True)


RUN_COOKS["vehicle_drive"] = _drive_cook
RUN_DEPS["vehicle_drive"] = lambda run, node_id: [e["from"] for e in run.incoming(node_id, "field")]
KEY_EXTRA["vehicle_drive"] = _drive_key
