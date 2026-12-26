# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt nodes (M3, docs/SCULPT_MODE.md): Character Body and Sculpt Layer.

Character Body puts a character's field body (bones, muscles, organs, fat and skin, ``orrunfx.character.core.body``) on a field
wire, posed, flexed and with its bones' lengths changed. Sculpt Layer holds one layer of Sculpt mode's strokes: on a
plain field they become a correction the field reads; on a Character Body each stroke lands on the layer's tissue and
rides that tissue's frames when the body moves. A chain of Sculpt Layer nodes is the layer stack.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np

from ..fields.model import FieldError, FieldModel
from .field_nodes import FIELD_IN, FIELD_OUT, _need
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

TEMPLATES = ("arm", "full_body")
TEMPLATE_HELP = ("arm: a left arm with biceps and triceps (quick to try); full_body: the full anatomy body (bones, "
                 "about 700 muscles, organs; slow on the CPU)")  # fmt: skip


@lru_cache(maxsize=4)
def template(name: str):
    """The character behind a Character Body template (made once)."""
    if name == "arm":
        from ..character.core.stub import stub_arm

        return stub_arm("SculptArm", splats=False)
    if name == "full_body":
        from ..character.core.full_body import zanatomy_body

        return zanatomy_body("SculptBody")
    raise GraphError(f"unknown body template {name!r}; one of {', '.join(TEMPLATES)}")


def _json(text: str, what: str, who: str) -> dict:
    try:
        v = json.loads(text or "{}")
    except json.JSONDecodeError as e:
        raise GraphError(f"node {who!r}: {what} is not JSON ({e.msg})") from None
    if not isinstance(v, dict):
        raise GraphError(f"node {who!r}: {what} is an object such as {{\"lowerarm01.L\": [0, 0, 90]}}")
    return v


class BodyShape:
    """A sculpted body as an ``external`` recipe shape."""

    def __init__(self, body):
        self.body = body
        self.ref = "body-" + hashlib.sha1(body.key().encode()).hexdigest()[:20]

    def distance(self, p):
        return self.body.sdf(p)

    def bounds(self):
        lo, hi = self.body.bounds()
        return lo - 0.01, hi + 0.01

    def lipschitz(self) -> float:
        return self.body.lipschitz()

    def register(self) -> BodyShape:
        """The registered shape for this content: a live twin when there is one (the ref names the content), else
        this one. Replacing a twin would leave the fields holding it without a shape once this one's fields go, as
        the registry holds shapes only weakly; the caller keeps the result alive until a field holds it."""
        from ..fields.core.recipe import EXTERNALS

        return EXTERNALS.setdefault(self.ref, self)


def body_of(f: FieldModel):
    """The sculpted body a field is, or None when it is not a Character Body (or one a Sculpt Layer made)."""
    from ..fields.core.recipe import EXTERNALS

    n = f.nodes[f.root]
    if n.get("kind") != "external":
        return None
    shape = EXTERNALS.get(n["ref"])
    return getattr(shape, "body", None)


def _body_field(name: str, body) -> FieldModel:
    shape = BodyShape(body).register()
    return FieldModel({name: {"kind": "external", "ref": shape.ref}}, name)  # it holds the shape alive


@node("character_body", "Character Body", "field", "field", outputs=[FIELD_OUT],
      params={"template": ParamSpec("Body", choices=TEMPLATES, help=TEMPLATE_HELP),
              "pose": ParamSpec("Pose", text=True, max_len=200_000,
                                help='Joint turns from rest, {"joint": [x, y, z] degrees} (joint-local XYZ)'),
              "lengths": ParamSpec("Bone lengths", text=True, max_len=100_000,
                                   help='Bones made longer or shorter, {"joint": scale}: a joint\'s bone runs to its '
                                        "children, and sculpt layers stretch with it"),
              "activations": ParamSpec("Flex", text=True, max_len=200_000,
                                       help='Muscle activation 0..1, {"muscle": 0.8}: a flexed muscle shortens its '
                                            "belly and bulges")},
      defaults={"template": "arm", "pose": "{}", "lengths": "{}", "activations": "{}"},
      summary="A character's field body (bones, muscles, fat and skin), posed and flexed, ready to sculpt")
def _character_body(ctx, inputs, p):
    """A character's field body: bones, organs and muscles under fat and skin, as one field Sculpt mode can work
    on. Pose and flex it here; sculpt layers after it follow."""
    from ..sculpt.body import BodyState, SculptedBody

    who = ctx.node_id
    pose = _json(p["pose"], "Pose", who)
    lengths = _json(p["lengths"], "Bone lengths", who)
    acts = _json(p["activations"], "Flex", who)
    ch = template(p["template"])
    for j in list(pose) + list(lengths):
        if j not in ch.skeleton.joints:
            raise GraphError(f"node {who!r}: the body has no joint {j!r}; joints: {', '.join(ch.skeleton.joints[:40])}")
    try:
        pose = {j: [float(x) for x in v] for j, v in pose.items()}
        lengths = {j: float(np.clip(float(v), 0.25, 4.0)) for j, v in lengths.items()}
        acts = {m: float(np.clip(float(v), 0.0, 1.0)) for m, v in acts.items()}
    except (TypeError, ValueError):
        raise GraphError(f"node {who!r}: pose is [x, y, z] degrees per joint, lengths and flex are numbers") from None
    state = BodyState(ch, lengths, pose, acts)
    return {"field": _body_field(who, SculptedBody(state))}


@node("sculpt_layer", "Sculpt Layer", "field", "field",
      inputs=[FIELD_IN, Socket("project onto", "field", multi=True)], outputs=[FIELD_OUT],
      params={"strokes": ParamSpec("Strokes", text=True, max_len=20_000_000,
                                   help="Sculpt mode's strokes as data, in order (brush, radius, strength, dabs); "
                                        "they re-apply whenever anything upstream changes (docs/SCULPT_MODE.md)"),
              "tissue": ParamSpec("Tissue", choices=("surface", "bone", "muscle", "fat", "skin", "detail"),
                                  help="On a Character Body: the tissue the strokes land on (surface: the skin, as on "
                                       "any field)"),
              "opacity": ParamSpec("Opacity", "", -2.0, 2.0, 0.0, 1.0, 0.01, 2,
                                   help="How much of the layer shows (key it, or drive it, to make a blend shape)"),
              "cell": ParamSpec("Detail", "m", 0.0, 0.1, 0.0, 0.01, 0.0001, 5,
                                help="Grid cell of the layer (0: automatic)"),
              "driver": ParamSpec("Driver joint", text=True, max_len=200,
                                  help="Pose corrective: the joint whose angle blends in the strokes sculpted with a "
                                       "key (0 at rest, full at the key)"),
              "frames": ParamSpec("Rest frames", text=True, max_len=5_000_000,
                                  help="The bones and muscles the layer rides, as they were when it was made"),
              "gens": ParamSpec("Stored bricks", text=True, max_len=100_000,
                                help="The brick generations the strokes made (content hashes), kept by undo and "
                                     "saved beside the scene so the layer opens without replaying; set by Sculpt "
                                     "mode, ignored when anything upstream changed")},
      defaults={"strokes": "[]", "tissue": "surface", "opacity": 1.0, "cell": 0.0, "driver": "", "frames": "",
                "gens": ""},
      summary="A sculpt layer: brush strokes that land on a tissue and re-apply when anything upstream changes")
def _sculpt_layer(ctx, inputs, p):
    """One layer of Sculpt mode strokes. On a plain field, the strokes become a correction to its distance; on a
    Character Body, they land on the layer's tissue and follow it when the body is posed, flexed or resized. Project
    strokes go to the surface of the fields wired into "project onto" (the nearest one), and follow them."""
    from ..sculpt import layer as LY
    from ..sculpt.brushes import StrokeError

    f = _need(ctx, inputs)
    who = ctx.node_id
    try:
        spec = LY.parse(p["strokes"])
    except StrokeError as e:
        raise GraphError(f"node {who!r}: {e}") from None
    body = body_of(f)
    opacity = float(p["opacity"])
    onto = [t for t in inputs.get("project onto") or [] if t is not None]
    if not onto and any(getattr(s, "brush", "") == "project" for s in spec.strokes):
        raise GraphError(f"node {who!r}: what its Project strokes went to is gone: undo that, or wire a field into "
                         "'project onto'")  # fmt: skip
    if body is None:
        if not spec.strokes:
            return {"field": f}
        state, _key, _cell = plain_state(f, p, spec, onto)
        made = LY.band_node(f.root, state, opacity)
        if made is None:
            return {"field": f}
        nd, _store = made  # _store: alive until the field holds it
        try:
            return {"field": FieldModel.build(who, nd, [f])}
        except FieldError as e:
            raise GraphError(f"node {who!r}: {e}") from None
    return {"field": _body_field(who, body.with_layer(_body_layer(who, body, spec, p, opacity, onto)))}


def onto_fn(spec, onto):
    """The distance to the nearest of the fields the layer's Project strokes go to (world points -> metres), named in
    ``spec.onto``; None when it has no Project strokes or nothing to project onto."""
    if not onto or not any(getattr(s, "brush", "") == "project" for s in spec.strokes):
        return None
    spec.onto = "|".join(t.key() for t in onto)
    return lambda q: np.min([np.asarray(t.distance(q), np.float64).reshape(-1) for t in onto], axis=0)


def plain_state(f: FieldModel, p: dict, spec, onto=()):
    """A Sculpt Layer's state on a plain field ``f`` with params ``p``: (LayerGens, base key, cell)."""
    from ..sculpt import layer as LY

    lo, hi = f.bounds()
    cell = float(p.get("cell") or 0.0) or LY.auto_cell(lo, hi, p.get("tissue", "surface"))
    key = f.key()
    return LY.cook(spec, key, f.distance, cell, stored=p.get("gens", ""), target=onto_fn(spec, onto)), key, cell


def body_state(who: str, body, p: dict, spec, onto=()):
    """A Sculpt Layer's state on a body: (LayerGens, base key, cell, frames, tissue). Strokes are kept in the
    layer's rest frames, so they are replayed on the body at rest (its lengths, no pose, no flex): a new pose or
    flex then only moves the layer (BodyLayer.sample), it never replays it."""
    from ..sculpt import layer as LY
    from ..sculpt.body import CELLS, BodyState, Frames, SculptedBody, tissue_gate

    tissue = p.get("tissue", "surface")
    tissue = tissue if tissue != "surface" else "skin"
    cell = float(p.get("cell") or 0.0) or CELLS[tissue]
    state = body.state
    if p.get("frames"):
        try:
            frames = Frames.from_dict(json.loads(p["frames"]))
        except (json.JSONDecodeError, AttributeError, TypeError):
            raise GraphError(f"node {who!r}: Rest frames are not readable; clear them to take the body's") from None
    else:
        frames = Frames.capture(state, tissue)
    rest = SculptedBody(state if not state.pose and not state.activations else
                        BodyState(state.template, state.lengths, {}, {}), body.layers)
    same = frames.identity(rest.state)
    to_now = (lambda q: q) if same else (lambda q: frames.map(rest.state, q, to_rest=False))
    gate = tissue_gate(rest.state, tissue, posed=True)
    gate_fn = None if gate is None else (lambda q: gate(to_now(q)))
    fkey = hashlib.sha1(json.dumps(frames.to_dict(), sort_keys=True).encode()).hexdigest()
    from ..sculpt.gens import BODY_BAND

    key = f"{rest.key()}|{tissue}|{fkey}|band{BODY_BAND:g}"
    to = onto_fn(spec, onto)
    st = LY.cook(spec, key, lambda q: rest.sdf(to_now(q)), cell, gate_fn, stored=p.get("gens", ""), band=BODY_BAND,
                 target=None if to is None else (lambda q: to(to_now(q))))
    return st, key, cell, frames, tissue


def _body_layer(who, body, spec, p, opacity, onto=()):
    from ..sculpt import layer as LY
    from ..sculpt.body import BodyLayer

    state, _key, cell, frames, tissue = body_state(who, body, p, spec, onto)
    grids = {k: g for k, g in state.grids().items() if not g.empty()}
    reach = max((g.extent() for g in grids.values()), default=0.0)
    return BodyLayer(who, tissue, grids, frames, opacity, str(p["driver"]), LY.support(spec, cell, reach))


EXTRACT_MODES = ("extract", "slice_out", "slice_rest")


@node("sculpt_extract", "Sculpt Extract", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"mode": ParamSpec("Mode", choices=EXTRACT_MODES,
                                help="extract: a shell over the region, Thickness thick, outward; slice_out: the part "
                                     "of the field inside the region; slice_rest: the field with the region cut away"),
              "region": ParamSpec("Region", text=True, max_len=4_000_000,
                                  help="The masked or face set area as [[x, y, z], ...] surface points (Sculpt mode "
                                       "fills it in from the mask or a face set)"),
              "spacing": ParamSpec("Spacing", "m", 1e-5, 1.0, 0.0005, 0.02, 0.0001, 5,
                                   help="Distance between region points; the region reaches 1.5 spacings around each"),
              "thickness": ParamSpec("Thickness", "m", 1e-5, 1.0, 0.0005, 0.05, 0.0001, 5,
                                     help="Extract: how thick the new shell is")},
      defaults={"mode": "extract", "region": "[]", "spacing": 0.004, "thickness": 0.004},
      summary="{mode} of a masked region")  # fmt: skip
def _sculpt_extract(ctx, inputs, p):
    """A new part from a masked area or face set (Sculpt mode's Extract and Slice): a shell over the area, the area
    on its own, or the field with the area cut away. The region is a union of balls round the area's surface
    points, so its rim is as smooth as the spacing."""
    f = _need(ctx, inputs)
    who = ctx.node_id
    try:
        pts = np.asarray(json.loads(p["region"] or "[]"), np.float64).reshape(-1, 3)
    except (json.JSONDecodeError, ValueError):
        raise GraphError(f"node {who!r}: Region is not a list of [x, y, z] points") from None
    if not len(pts) or not np.isfinite(pts).all():
        raise GraphError(f"node {who!r}: the region is empty (mask an area first)")
    if len(pts) > 100_000:
        raise GraphError(f"node {who!r}: the region holds at most 100000 points; use a larger spacing")
    rad = 1.5 * float(p["spacing"])
    ball, region = f"{who}:ball", f"{who}:region"
    parts = {ball: {"kind": "sphere", "radius": 1.0},
             region: {"kind": "scatter", "child": ball,
                      "instances": [[float(x), float(y), float(z), rad, 0.0, 0.0, 0.0] for x, y, z in pts]}}
    mode = p["mode"]
    if mode == "extract":
        t = float(p["thickness"])
        parts[f"{who}:out"] = {"kind": "offset", "child": f.root, "amount": t}
        parts[f"{who}:shell"] = {"kind": "subtract", "children": [f"{who}:out", f.root]}
        root = {"kind": "intersect", "children": [f"{who}:shell", region]}
    elif mode == "slice_out":
        root = {"kind": "intersect", "children": [f.root, region]}
    else:
        root = {"kind": "subtract", "children": [f.root, region]}
    try:
        return {"field": FieldModel.build(who, root, [f], parts)}
    except FieldError as e:
        raise GraphError(f"node {who!r}: {e}") from None
