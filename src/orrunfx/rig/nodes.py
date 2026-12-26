# SPDX-License-Identifier: GPL-3.0-or-later
"""The Rig and Pose nodes (hands-on modelling R1).

``field -> Rig -> Pose -> display``. Rig holds the bodies and joints and passes the field through untouched, with
the rig riding on it; Pose sets the joints (keyed channels, per frame) and moves the field itself: Kinematic
poses it exactly, Physical runs the same joints as a sim (motors, limits, stall, break, falling rocks).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict

from ..anim import curve as C
from ..core.nodegraph import GraphError, ParamSpec, Socket, node
from ..fields.model import FieldError, FieldModel
from . import deform as D
from . import solve as K
from . import spec as S

FIELD_IN = Socket("field", "field")
FIELD_OUT = Socket("field", "field")
MODES = ("kinematic", "physical")
_SIMS: OrderedDict = OrderedDict()  # run key -> (Sim, [frame results]); a few runs kept, oldest dropped
_SIMS_MAX = 4


def rig_of(f: FieldModel | None) -> dict | None:
    """The rig a Rig node put on its field (None for any other field)."""
    return None if f is None else f.cached("rig", lambda: None)


def pose_of(f: FieldModel | None):
    """The Pose node's result on its field: ``{"mode", "rows", "values", "T"}`` (None for any other field)."""
    return None if f is None else f.cached("rig_pose", lambda: None)


def solver_of(f: FieldModel) -> K.Solver:
    """The kinematic solver for the rig on ``f`` (made once per field)."""
    rig = rig_of(f)
    if rig is None:
        raise S.RigError("this field carries no rig: wire a Rig node in")
    return f.cached("rig_solver", lambda: K.Solver(rig, K.rest_of(rig, D.radius_reader(f))))


def _rig_timed(p: dict) -> bool:
    """A Rig with a driver joint can read F and T, so it changes by frame (and so does the Pose after it)."""
    text = p.get("rig")
    return isinstance(text, str) and '"driver"' in text


@node(
    "rig",
    "Rig",
    "field",
    "field",
    inputs=[FIELD_IN],
    outputs=[FIELD_OUT],
    params={
        "rig": ParamSpec(
            "Rig",
            text=True,
            max_len=2_000_000,
            help="Bodies (owner shapes that move together) and joints as data: hinge, slider, "
            "ball, piston, gear and the rest (docs/RIG_MODE.md)",
        )
    },
    defaults={"rig": json.dumps(S.empty())},
    timed=_rig_timed,
    summary="Joints on the parts: hinges, pistons, gears; the field passes through at rest",
)
def _rig(ctx, inputs, p):
    """Mechanical rig (R1): bodies are groups of owner shapes, joints hold them together. The field passes through
    as modelled; a Pose node after this one moves it."""
    f = inputs.get("field")
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'field'")
    try:
        rig = S.parse(p["rig"])
        f = D.flat(f)
        D.check_parts(f, rig)
        out = FieldModel(f.nodes, f.root, f.tags)
        out.cached("rig", lambda: rig)
        K.rest_of(rig, D.radius_reader(out))  # gear radii read now, so a bad gear shape says so here
    except (S.RigError, FieldError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"field": out}


def _timed(p: dict) -> bool:
    if p.get("mode") == "physical":
        return True
    text = p.get("channels")
    return isinstance(text, str) and '"keys"' in text


def channels(text) -> dict:
    try:
        ch = json.loads(text or "{}") if not isinstance(text, dict) else text
    except ValueError as e:
        raise S.RigError(f"the channels are not valid JSON: {e}") from None
    if not isinstance(ch, dict) or not all(isinstance(v, dict) for v in ch.values()):
        raise S.RigError('channels are {"joint": {"value": v, "keys": [[frame, v, interp], ...]}}')
    for j, c in ch.items():
        if c.get("modifiers") or c.get("extrapolation"):  # (scene format 41)
            try:
                C.check_channel({k: c[k] for k in ("extrapolation", "modifiers") if k in c} | {"keys": [[0.0, 0.0, "linear"]]})
            except (C.CurveError, TypeError, ValueError) as e:
                raise S.RigError(f"{j}: {e}") from None
    return ch


@node(
    "rig_pose",
    "Pose",
    "field",
    "field",
    inputs=[FIELD_IN],
    outputs=[FIELD_OUT],
    params={
        "channels": ParamSpec(
            "Channels",
            text=True,
            max_len=2_000_000,
            help="Each joint's value and keys: degrees for hinges, metres for sliders and "
            "pistons, a point for an IK target",
        ),
        "mode": ParamSpec(
            "Mode",
            choices=MODES,
            help="kinematic: the rig goes exactly where it is keyed; physical: the same joints "
            "as a sim, motors pulling to the keys (stall, break, rocks)",
        ),
        "physics": ParamSpec(
            "Physics",
            text=True,
            max_len=200_000,
            help="Physical mode's settings: substeps, gravity, floor, start, rocks",
        ),
    },
    defaults={"channels": "{}", "mode": "kinematic", "physics": "{}"},
    timed=_timed,
    summary="Posed {mode}",
)
def _pose(ctx, inputs, p):
    """Poses the rig on the incoming field: every bound part moves with its body, so the posed model is still an
    exact field. Physical mode simulates the same joints from the start frame to this one."""
    f = inputs.get("field")
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'field'")
    rig = rig_of(f)
    if rig is None:
        raise GraphError(f"node {ctx.node_id!r}: the field has no rig: put a Rig node before the Pose node")
    try:
        sv = solver_of(f)
        ch = channels(p["channels"])
        if p["mode"] == "physical":
            out, info = _physical(ctx, f, rig, sv, ch, p)
        else:
            pose = sv.pose(K.values_at(ch, ctx.frame), ctx.frame, ctx.fps)
            out = D.posed(f, rig, pose, ctx.node_id)
            info = {
                "soft": D.soft_info(out),
                "mode": "kinematic",
                "rows": pose.rows,
                "values": pose.values,
                "T": pose.T,
                "extra": pose.extra,
                "loop_error": pose.loop_error,
            }
    except (S.RigError, FieldError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    out.cached("rig", lambda: rig)
    out.cached("rig_pose", lambda: info)
    return {"field": out}


def _physical(ctx, f: FieldModel, rig: dict, sv: K.Solver, ch: dict, p: dict):
    from . import physical as P

    try:
        st = P.Settings.of(json.loads(p.get("physics") or "{}"))
    except (ValueError, TypeError, KeyError) as e:
        raise S.RigError(f"physics settings: {e}") from None
    frame = float(ctx.frame)
    if frame <= st.start:
        pose = sv.pose(K.values_at(ch, frame), frame, ctx.fps)
        return D.posed(f, rig, pose, ctx.node_id), {"mode": "physical", "rows": pose.rows, "values": pose.values,
                                                     "T": pose.T, "extra": pose.extra, "loop_error": 0.0}  # fmt: skip
    key = hashlib.sha1(
        json.dumps([f.key(), S.dumps(rig), p["channels"], p.get("physics"), ctx.fps], sort_keys=True).encode()
    ).hexdigest()
    run = _SIMS.get(key)
    if run is None:
        geo = f.cached("rig_bodies", lambda: D.Bodies(f, rig))
        pose0 = sv.pose(K.values_at(ch, st.start), st.start, ctx.fps)
        run = (P.Sim(rig, sv, geo, pose0, st, ctx.fps), [])
        _SIMS[key] = run
        while len(_SIMS) > _SIMS_MAX:
            _SIMS.popitem(last=False)
    _SIMS.move_to_end(key)
    sim, frames = run
    want = max(1, int(math.ceil(frame - st.start - 1e-9)))
    while len(frames) < want:
        nxt = sim.frame + 1
        sim.step_frame(sv.pose(K.values_at(ch, nxt), nxt, ctx.fps))
        frames.append(
            {
                "T": sim.transforms(),
                "rows": sim.rows(),
                "rocks": sim.rock_nodes(),
                "values": P.measured(sim),
                "target": dict(sim.target),
            }
        )
    got = frames[want - 1]
    target = sv.pose(K.values_at(ch, frame), frame, ctx.fps)
    pose = K.Pose({**got["T"]}, {**target.values, **got["values"]}, got["rows"])
    pose.extra = sv._piston_parts({**{b: K.IDENT for b in rig["bodies"]}, **got["T"]})
    out = D.posed(f, rig, pose, ctx.node_id, got["rocks"])
    return out, {
        "soft": D.soft_info(out),
        "mode": "physical",
        "rows": got["rows"],
        "values": pose.values,
        "T": pose.T,
        "extra": pose.extra,
        "target": got["target"],
        "rocks": len(got["rocks"]),
    }
