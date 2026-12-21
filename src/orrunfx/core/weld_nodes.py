# SPDX-License-Identifier: GPL-3.0-or-later
"""Weld nodes: Field Weld Bead (a fillet weld in the seam where two parts meet, with process ripples, craters
and spatter) and Field Spot Weld (resistance spot weld dimples). Data and sources: docs/WELDING.md. (Field Weld,
the older node, is the fuse simulation.)"""

from __future__ import annotations

import json

import numpy as np

from ..fields import weld as WD
from .field_nodes import FIELD_IN, FIELD_OUT, _build, _len, _need
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

_SEAMS: dict = {}  # (a key, b key, cell, near) -> seam points: finding a seam is a grid search, do it once


@node("field_weld_bead", "Field Weld Bead", "field", "field",
      inputs=[Socket("a", "field"), Socket("b", "field")], outputs=[FIELD_OUT],
      params={"process": ParamSpec("Process", choices=tuple(WD.PRESETS),
                                   help="mig, tig or stick: ripple spacing and height, spatter"),
              "leg": _len("Leg", "Fillet leg: how far the weld reaches up each part (throat = 0.707 leg)", 1e-4,
                          (0.002, 0.02)),
              "convexity": ParamSpec("Crown", "m", 0.0, 0.01, 0.0, 0.004, 0.0001, 4,
                                     help="Bulge above the flat 45 degree face (AWS D1.1 allows 2 mm up to an 8 mm "
                                          "face, 3 mm to 25 mm, 5 mm past); -1 uses the process's share of the leg"),
              "pitch": ParamSpec("Ripple pitch", "m", 0.0, 0.02, 0.0, 0.005, 0.0001, 4,
                                 help="Spacing of the ripples (0: the process preset, an estimate)"),
              "ripple": ParamSpec("Ripple height", "m", 0.0, 0.003, 0.0, 0.001, 0.00001, 5,
                                  help="Height of the ripples (0 with pitch 0: the process preset)"),
              "crater": ParamSpec("End crater", "m", 0.0, 0.005, 0.0, 0.002, 0.0001, 4,
                                  help="Depth of the dip where the weld stopped"),
              "spatter": ParamSpec("Spatter", "", -1, 500, -1, 200, 1, 0, integer=True,
                                   help="Spatter drops beside the bead (-1: the process preset)"),
              "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another spatter"),
              "near": ParamSpec("Near", **dict(unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True),
                                help="Where parts meet along several lines: the seam nearest this point"),
              "join": ParamSpec("Join parts", toggle=True, help="Output the parts and the weld together")},
      defaults={"process": "mig", "leg": 0.006, "convexity": -1.0, "pitch": 0.0, "ripple": 0.0, "crater": 0.0005,
                "spatter": -1, "seed": 0, "near": (0.0, 0.0, 0.0), "join": True},
      summary="A {process} fillet weld, {leg} leg")  # fmt: skip
def _bead(ctx, inputs, p):
    """A fillet weld laid in the inside corner where A meets B, found on the fields themselves: flat 45 degree
    face (throat 0.707 x leg) lifted by the crown, solidification ripples ("stacked dimes") of the process, a ramp
    at the start, a crater at the end and spatter drops. The bead is its own part (paint it: weld_bead smart
    material, weld_heat_tint)."""
    a, b = _need(ctx, inputs, "a"), _need(ctx, inputs, "b")
    leg = float(p["leg"])
    pre = WD.PRESETS[p["process"]]
    cell = max(leg / 4, 1e-4)
    near = None if not any(p["near"]) else [float(v) for v in p["near"]]
    key = (a.key(), b.key(), cell, json.dumps(near))
    seam = _SEAMS.get(key)
    if seam is None:
        try:
            seam = WD.find_seam(a, b, cell, near)
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        if len(_SEAMS) > 32:
            _SEAMS.pop(next(iter(_SEAMS)))
        _SEAMS[key] = seam
    conv = float(p["convexity"])
    if conv < 0:
        conv = min(pre["convexity_share"] * leg, WD.aws_convexity_limit(leg * np.sqrt(2.0)))
    pitch, ripple = float(p["pitch"]), float(p["ripple"])
    if pitch == 0.0:
        pitch = pre["pitch"]
        ripple = ripple or pre["ripple"]
    me = ctx.node_id
    parts = {f"{me}:bead": {"kind": "weld", "children": [a.root, b.root], "seam": seam.tolist(), "leg": leg,
                            "convexity": conv, "pitch": pitch, "ripple": ripple, "crater": float(p["crater"]),
                            "ramp": 1.5 * leg}}  # fmt: skip
    pieces = [f"{me}:bead"]
    count = pre["spatter"] if int(p["spatter"]) < 0 else int(p["spatter"])
    if count and pre["wire"] > 0:
        from ..fields.model import FieldModel

        union = FieldModel.build(f"{me}:u", {"kind": "union", "children": [a.root, b.root]}, [a, b])
        inst = WD.spatter(seam, union, count, pre["wire"], leg, int(p["seed"]))
        if inst:
            parts[f"{me}:drop"] = {"kind": "sphere", "radius": 1.0}
            parts[f"{me}:spatter"] = {"kind": "scatter", "child": f"{me}:drop", "instances": inst}
            pieces.append(f"{me}:spatter")
    kids = ([a.root, b.root] if p["join"] else []) + pieces
    return _build(ctx, {"kind": "union", "children": kids}, [a, b], parts=parts)


@node("field_spot_weld", "Field Spot Weld", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"points": ParamSpec("Points", text=True, max_len=100_000,
                                  help="Where the welds go, JSON [[x, y, z], ...] (moved onto the surface)"),
              "thickness": _len("Sheet", "Sheet thickness t (nugget diameter 5 t, I-CAR)", 1e-5, (0.0005, 0.004)),
              "diameter": ParamSpec("Diameter", "m", 0.0, 0.05, 0.0, 0.02, 0.0001, 4,
                                    help="Dimple diameter (0: 5 x the sheet thickness)"),
              "depth": ParamSpec("Indent", "", 0.0, 0.5, 0.0, 0.3, 0.01, 2,
                                 help="Electrode indentation as a share of the sheet (an estimate: 0.1)")},
      defaults={"points": "", "thickness": 0.001, "diameter": 0.0, "depth": 0.1},
      summary="Spot welds, {thickness} sheet")  # fmt: skip
def _spot(ctx, inputs, p):
    """Resistance spot welds: shallow round dimples where the electrodes pressed, nugget diameter 5 x the sheet
    thickness unless set (I-CAR). Points are moved onto the surface."""
    f = _need(ctx, inputs)
    try:
        pts = json.loads(p["points"]) if p["points"].strip() else []
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: points are not JSON ({e})") from None
    if not pts:
        return {"field": f}
    P = np.asarray(pts, np.float64).reshape(-1, 3)
    if len(P) > 5000:
        raise GraphError(f"node {ctx.node_id!r}: at most 5000 spot welds")
    for _ in range(6):
        g = f.gradient(P)
        gn = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
        P = P - (f.distance(P) / gn)[:, None] * (g / gn[:, None])
    nrm = f.gradient(P)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    D = float(p["diameter"]) or WD.nugget_diameter(float(p["thickness"]))
    delta = max(float(p["depth"]) * float(p["thickness"]), 1e-6)
    R = (D * D / 4 + delta * delta) / (2 * delta)  # a sphere whose cap is D wide and delta deep
    C = P + nrm * (R - delta)
    me = ctx.node_id
    parts = {f"{me}:tip": {"kind": "sphere", "radius": 1.0},
             f"{me}:tips": {"kind": "scatter", "child": f"{me}:tip",
                            "instances": [[*map(float, c), float(R), 0.0, 0.0, 0.0] for c in C]}}  # fmt: skip
    return _build(ctx, {"kind": "subtract", "children": [f.root, f"{me}:tips"]}, [f], parts=parts)
