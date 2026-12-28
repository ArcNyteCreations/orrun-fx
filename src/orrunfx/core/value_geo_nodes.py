# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes where values meet geometry (docs/VALUES.md): set an attribute, move points, make a group."""

from __future__ import annotations

import numpy as np

from . import instances
from . import value_nodes as VN
from . import value_use as U
from . import values as V
from .geometry import CLASSES, Geometry
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

GEO = Socket("geometry", "geometry")
_WHERE = VN.free("yes/no")
_ON = {"on": (VN.choice("Domain", CLASSES, help="point, vertex (a face's corner), prim (a face or curve), or detail: one value for all of it"), "point")}
NAME = ParamSpec("Name", text=True, max_len=60, help="The attribute's name: Cd, pscale, v, or your own")


def need(ctx, inputs, name: str = "geometry") -> Geometry:
    g = inputs.get(name)
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return g


def geo_node(name: str, label: str, sockets: dict | None = None, options: dict | None = None, geos=(GEO,), outs=(GEO,), category="attribute",
             cls="attribute", summary="", wanted=True, copies=False, texts=(), **kw):
    """Register a node with geometry and value inputs: ``fn(G, S, p, ctx)`` with ``G`` its geometry by name, ``S`` its values and
    ``p`` its settings. It gives the first output, or one for each; an output of type ``value`` may be a number. ``copies``: it is
    given copies as they are, not as real geometry. ``texts``: settings that a text wire can give too."""
    if copies:
        instances.TAKES.add(name)
    sockets, options = sockets or {}, options or {}
    params = {k: s for k, (s, _d) in options.items()} | {k: s.spec for k, s in sockets.items() if s.spec is not None}
    defaults = {k: d for k, (_s, d) in options.items()} | {k: s.default for k, s in sockets.items() if s.spec is not None}

    def register(fn):
        def cook(ctx, inputs, p):
            if wanted and geos:
                need(ctx, inputs, geos[0].name)
            p = VN.by_wire(p, inputs, texts)
            try:
                got = fn({s.name: inputs.get(s.name) for s in geos}, VN.read_inputs(ctx, sockets, inputs, p), p, ctx)
            except V.ValueError_ as e:
                raise GraphError(f"node {ctx.node_id!r}: {e}") from None
            got = got if isinstance(got, tuple) else (got,)
            return {s.name: V.const(v) if s.type == "value" and not V.is_value(v) else v for s, v in zip(outs, got, strict=True)}

        cook.__doc__ = fn.__doc__
        node(name, label, category, cls, inputs=[*geos, *(VN.wire(k, s) for k, s in sockets.items()), *(Socket(k, "text") for k in texts)], outputs=list(outs), params=params,
             defaults=defaults, summary=summary, **kw)(cook)
        NAMES.append(name)
        return fn

    return register


NAMES: list[str] = []


@geo_node("value_store", "Store Named Attribute", {"value": VN.free("any"), "where": _WHERE},
          {"name": (NAME, "Cd"), **_ON, "number": (VN.vec3("Value", help="Used when nothing is wired in").spec, (1.0, 1.0, 1.0))},
          texts=("name",), summary="{name} on each {on}", copies=True)  # fmt: skip
def _store(G, S, p, ctx):
    """Works a value out on every point, corner or face and keeps it as an attribute. A matrix becomes four attributes, its rows."""
    v = S["value"] if S["value"] is not None else V.const(p["number"], "vector")
    return U.store(G["geometry"], p["on"], {p["name"].strip().removeprefix("@"): v}, S["where"], ctx)


@geo_node("value_position_set", "Set Position", {"position": VN.place(), "offset": VN.vec3("Offset", unit="m"), "where": _WHERE},
          summary="Points moved by values", copies=True)  # fmt: skip
def _set_position(G, S, p, ctx):
    """Puts points where a value says, plus an offset: displace along the normal, bend, project."""
    return U.store(G["geometry"], "point", {"P": S["position"] + S["offset"]}, S["where"], ctx)


@geo_node("value_group", "Group by Attribute", {"where": _WHERE}, {"name": (ParamSpec("Group Name", text=True, max_len=60, help="The group's name"), "picked"),
                                                              "on": (VN.choice("Domain", ("point", "vertex", "prim")), "point")},
          texts=("name",), summary="{name}: each {on} that fits", copies=True)  # fmt: skip
def _group(G, S, p, ctx):
    """A group of the points or faces where a value is yes. Every node that takes a group can use it: delete, move, colour."""
    g = G["geometry"].copy()
    here = U.Here(g, p["on"], ctx)
    m = here.mask(S["where"])
    g.set_group(p["on"], p["name"].strip(), np.ones(here.n, bool) if m is None else m)
    return g


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in NAMES:
        parallel_safe(k)


_register_parallel()
