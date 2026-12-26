"""Vehicles on real suspension for the tests, from the plain samples."""

from carts import settings
from orrunfx.fields.model import FieldModel
from orrunfx.vehicle import linkage as L
from orrunfx.vehicle import model as M
from orrunfx.vehicle import parts as P
from orrunfx.vehicle import samples as SA
from orrunfx.vehicle import undercarriage as UC


def field(kind: str) -> FieldModel:
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_boolean", "model", {"mode": "union"})
    for i, (name, (t, p)) in enumerate(SA.parts(kind)[0].items()):
        e.create_node(t, name, p)
        e.connect(name, "field", "model", "b" if i else "a")
    return e._cooks("model")


def rigged(kind: str, *specs: L.Spec, f: FieldModel | None = None, forward="+X", **kw) -> M.Vehicle:
    f = f or field(kind)
    ws = P.companions(f, [M.Wheel(k) for k in P.find_wheels(f)])
    specs = list(specs) or [L.Spec()]
    sh, ws = P.measure(f, ws, forward, UC.carried(f, ws, specs))
    return M.build("v", sh, ws, settings(**{**SA.parts(kind)[1], **kw}), 0.0, UC.rig(f, sh, ws, specs))
