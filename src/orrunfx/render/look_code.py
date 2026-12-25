# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks made of nodes for the film renderer (docs/VALUES.md "Materials"): from a :class:`orrunfx.core.looks.Shader` to an
``orrunrender.matgraph.MatGraph``.

Each lobe's settings are one function and all the weights, the glow and what passes are another, so a hit works out only the
lobe it keeps. Settings are numbers in a buffer: moving a slider changes no code."""

from __future__ import annotations

import re

import numpy as np

from ..core import nodegraph as _G  # noqa: F401  (first: the node modules load through it)
from ..core import look_nodes, looks
from ..core import pointprog as PP
from ..core import values as V
from ..core.pictures import Picture, packed
from ..core.values import Value

# what a hit knows without the geometry's help: size and where it is in matgraph.slang's MgIn
SEEN = {
    "P": (3, "s.P"), "N": (3, "s.N"), "sh_view": (3, "s.V"), "sh_ng": (3, "s.G"), "sh_back": (1, "s.back"), "sh_dist": (1, "s.dist"),
    "sh_step": (1, "s.step"), "sh_camera": (1, "(s.kind == 0 ? 1.0 : 0.0)"), "sh_shadow": (1, "(s.kind == 8 ? 1.0 : 0.0)"),
    "sh_diffuse": (1, "(s.kind == 1 ? 1.0 : 0.0)"), "sh_glossy": (1, "(s.kind == 2 || s.kind == 3 ? 1.0 : 0.0)"),
    "sh_sharp": (1, "(s.kind == 3 ? 1.0 : 0.0)"), "sh_transmission": (1, "(s.kind == 4 ? 1.0 : 0.0)"), "sh_volume": (1, "(s.kind == 5 ? 1.0 : 0.0)"),
    "sh_depth": (1, "float(s.depth.x)"), "sh_diffuse_depth": (1, "float(s.depth.y)"), "sh_glossy_depth": (1, "float(s.depth.z)"),
    "sh_transmission_depth": (1, "float(s.depth.w)"), "sh_passed": (1, "float(s.passed)"), "sh_bary": (3, "s.bary"), "sh_edge": (1, "mg_edge(s)")}  # fmt: skip
FIELD = {"Cd": (3, "s.cd"), "roughness": (1, "s.rm.x"), "metallic": (1, "s.rm.y")}  # a field's painted tiles
_LOBE_BITS = {"metallic": 1, "transmission": 2, "coat_w": 4, "sheen_w": 8, "tf_w": 16, "aniso": 32, "coat_aniso": 32, "diff_rough": 64, "disp_vd": 128}
_NAME = {"coat_w": "coat_w"}
_T = {1: "float", 2: "float2", 3: "float3", 4: "float4"}
_SWIZ = {1: ".x", 2: ".xy", 3: ".xyz", 4: ""}


class _Writer:
    def __init__(self, sizes: dict[str, int], own: dict[str, tuple[int, str]], slots: dict[str, int]):
        self.sizes, self.own, self.slots = sizes, own, slots
        self.numbers: list[np.ndarray] = []
        self.count = 0
        self.shared: dict[int, tuple[int, np.ndarray]] = {}  # pictures by address: (where the number that says where it stands is, its pixels)
        self.rays = False
        self.lamps = False

    def add(self, v) -> int:
        self.numbers.append(np.asarray(v, np.float32).ravel())
        self.count += self.numbers[-1].size
        return self.count - self.numbers[-1].size

    def body(self, outs: dict[str, Value]) -> str:
        """Statements that work out ``outs`` into locals ``A_<name>``."""
        known = {**self.sizes, **{k: n for k, (n, _s) in self.own.items()}}
        for k in V.attrs_of(outs.values()):  # places a step to the side
            if k.endswith(("__du", "__dv")) and k[:-4] in self.slots:
                known[k] = self.sizes[k[:-4]]
        t, params = V.program(outs, known, pixels=False)
        big = {k for k, v in params.items() if isinstance(v, Picture)}
        at = {k: self.add(v) for k, v in params.items() if k not in big}

        def table(name, n, x, picture=None):
            if picture is None:
                return f"mg_table(s.u + {at[name]}, {n}, {x})"
            src, wrap, smooth = picture
            h, w = params[name].shape
            a, how = packed(src)
            if id(a) not in self.shared:
                self.shared[id(a)] = (self.add([0.0, 0.0]), a)
            return f"mg_image(mg_where(s.u + {self.shared[id(a)][0]}), {how}, int2({w}, {h}), {wrap}, {smooth}, {x})"

        code = PP.slang(t, "U_", table)
        out = []
        for k in t.reads:
            n = known[k]
            if k in self.own:
                src = self.own[k][1]
            elif k in self.slots:
                src = f"mg_attr(s, {self.slots[k]}){_SWIZ[n]}"
            else:
                src = f"mg_attr_step(s, {self.slots[k[:-4]]}, {int(k.endswith('v'))}){_SWIZ[n]}"
            out.append(f"        {_T[n]} A_{k} = {src};")
        for k, v in params.items():
            if k in at and len(v) <= 4 and re.search(rf"\bU_{k}\b", code):
                out.append(f"        {_T[len(v)]} U_{k} = mg_u{len(v)}(s.u + {at[k]});")
        out += [f"        {_T[n]} A_{k} = {_T[n]}(0.0f);" for k, n in t.writes.items() if k not in t.reads]
        self.rays |= any(f"{r}(s," in code for r in ("mg_ao", "mg_bevel", "mg_ray4", "mg_lamp"))
        self.lamps |= "MG_LAMPS" in code
        return "\n".join(out) + "\n" + code


def matgraph(s: looks.Shader, sizes: dict[str, int], lamps=(), field: bool = False, given: dict | None = None):
    """The renderer's graph of a look. ``sizes``: the attributes the mesh has, by name; ``given``: values that stand for
    attributes here (the object's place, the camera's), as numbers. ``lamps``: rows of 12 numbers (matgraph.slang mg_lamp)."""
    from orrunrender.matgraph import MatGraph

    roots: dict[str, Value] = {}
    for i, x in enumerate(s.lobes):
        roots |= {f"{i}.weight": x.weight, **{f"{i}.{k}": v for k, v in x.has.items()}}
    zero = V.lit(0.0)
    roots |= {"emit": s.emit if s.emit is not None else zero, "through": s.through if s.through is not None else zero}
    vals = V.with_attrs(list(roots.values()), {k: V.const(v) for k, v in (given or {}).items() if k not in sizes}) if given else list(roots.values())
    r = dict(zip(roots, vals, strict=True))
    own = {**SEEN, **(FIELD if field else {"Cd": FIELD["Cd"]} if "Cd" not in sizes else {})}
    wants = {k[:-4] if k.endswith(("__du", "__dv")) else k for k in V.attrs_of(vals)}
    attrs = [] if field else sorted((wants & set(sizes)) - (set(own) - {"Cd"}))
    if "N" in sizes and not field:
        attrs.append("N")
    slots = {k: i for i, k in enumerate(attrs) if k != "N"}
    w = _Writer({k: sizes[k] for k in slots}, own, slots)
    n = len(s.lobes)
    outs = {f"w{i}": V.to(r[f"{i}.weight"], 3) for i in range(n)}
    cover = w.body({**outs, "e_": V.to(r["emit"], 3), "t_": V.to(r["through"], 3)})
    picks = "".join(f"        w[{i}] = A_w{i};\n" for i in range(n))
    free = any(x.mode in ("translucent", "refraction") or {"n", "transmission"} & set(x.has) for x in s.lobes)
    together = f"""#if MG_MANY >= {n}
        c.n = {n};
        c.free = {int(free)};
        for (int i = 0; i < {n}; i++) c.all[i] = max(w[i], float3(0.0));
#endif
""" if n > 1 else ""
    funcs = [f"""MgCover mg_cover_@(MgIn s, float u)
{{
{cover}
        float3 w[MG_MOST];
        for (int i = 0; i < MG_MOST; i++) w[i] = float3(0.0);
{picks}        MgCover c = {{}};
        c.pick = mg_choose(w, {n}, u, c.w);
        c.emit = max(A_e_, float3(0.0));
        c.through = clamp(A_t_, 0.0, 1.0);
{together}        return c;
}}"""]
    bits = 0
    for i, x in enumerate(s.lobes):
        outs = {}
        for k in sorted(x.has):
            outs[f"o_{k}"] = V.to(r[f"{i}.{k}"], 3 if k in looks.THREES else 1)
            bits |= _LOBE_BITS.get(k, 0)
        put = []
        for k in sorted(x.has):
            if k in looks.NUMBERS:
                put.append(f"        l.pm.{k} = A_o_{k};")
            elif k == "axis":
                put.append("        l.pm.ax_x = A_o_axis.x; l.pm.ax_y = A_o_axis.y; l.pm.ax_z = A_o_axis.z;")
            elif k == "absorb":
                put.append("        l.pm.sig_r = A_o_absorb.x; l.pm.sig_g = A_o_absorb.y; l.pm.sig_b = A_o_absorb.z;")
            else:
                put.append(f"        l.{k} = A_o_{k};")
        funcs.append(f"void mg_lobe_@_{i}(MgIn s, inout MgLobe l)\n{{\n{w.body(outs)}\n" + "\n".join(put) + f"\n        l.mode = {looks.MODES[x.mode]};\n}}")
    cases = "".join(f"        case {i}: mg_lobe_@_{i}(s, l); break;\n" for i in range(n))
    funcs.append(f"void mg_lobe_@(MgIn s, int pick, inout MgLobe l)\n{{\n    switch (pick)\n    {{\n{cases}        default: break;\n    }}\n}}")
    code = "\n".join(funcs)
    if w.lamps:
        code = code.replace("MG_LAMPS", f"(s.u + {w.count})")
        rows = np.asarray(lamps, float).reshape(-1, 12)
        w.add([float(len(rows)), *rows.ravel()])
    d = PP.defined_slang(code)
    for name in PP.DEFINED:  # two looks may both bring one
        d, code = re.sub(rf"\bdf_{name}\b", f"df_{name}_@", d), re.sub(rf"\bdf_{name}\b", f"df_{name}_@", code)
    if "pp_heat(" in code:
        d = PP.heat_slang().replace("pp_heat(", "pp_heat_@(").replace("PP_HEAT", "PP_HEAT_@") + "\n" + d
        code = code.replace("pp_heat(", "pp_heat_@(")
    for g in ("time", "frame", "dt", "index", "count"):
        code = code.replace(f"G_{g}", "0.0f")
    return MatGraph((d + "\n" + code) if d else code, n, np.concatenate([np.zeros(0, np.float32), *w.numbers]), attrs, bits, any("sss" in x.has for x in s.lobes), w.rays, s.through is not None,
                    "N" if "N" in attrs else "", [*w.shared.values()])  # fmt: skip


def plain(v: Value, given: dict, spare) -> np.ndarray:
    """A value as one set of numbers, seen straight on."""
    v = V.with_attrs([v], {k: V.const(x) for k, x in given.items()})[0]
    got = np.asarray(V.evaluate([v], 1)[0][0], float)
    return got if np.isfinite(got).all() else np.broadcast_to(np.asarray(spare, float), got.shape)


RAYS = look_nodes.RAYS
