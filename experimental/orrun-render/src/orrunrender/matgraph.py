# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks made of nodes (film mode, ``slang/matgraph.slang``): a material whose surface is worked out by code written for it.

Whoever makes the graph writes two functions, ``mg_cover_@`` (each lobe's weight, the light it gives, what it lets through)
and ``mg_lobe_@`` (one lobe's settings), ``@`` standing for the program's number in the scene. The numbers a slider moves are
in ``uniforms``, not in the code, so materials that differ in those alone share one program and nothing compiles."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

MOST_LOBES = 24
TOGETHER = 4  # looks with up to this many lobes have all of them lit by each light sample


@dataclass
class MatGraph:
    code: str
    lobes: int
    uniforms: list | np.ndarray = field(default_factory=list)
    attrs: list = field(default_factory=list)  # names of the mesh attributes the code reads, by slot
    lobe_bits: int = 0  # principled.slang PRIN_LOBES bits its lobes can use
    subsurface: bool = False
    rays: bool = False  # it asks for rays (matgraph.slang MG_RAYS)
    passes: bool = False  # some light goes straight through
    normal: str = ""  # the attribute that holds smooth normals
    shared: list = field(default_factory=list)  # [(a uniform, numbers)]: the uniform and the next say where the numbers stand, held once for all looks

    def as_dict(self) -> dict:
        return {**self.__dict__, "uniforms": np.asarray(self.uniforms, float).ravel().tolist(),
                "shared": [[int(k), np.asarray(a, float).ravel().tolist()] for k, a in self.shared]}

    @property
    def key(self) -> str:
        return hashlib.sha256(self.code.encode()).hexdigest()


def graphs(scene) -> list:
    return [getattr(m, "graph", None) for m in scene.materials]


def program(scene) -> tuple[str, str, list[int]]:
    """(name, code to stand after film.slang, each material's program or -1)."""
    seen: dict[str, int] = {}
    which, code = [], []
    gs = graphs(scene)
    for g in gs:
        if g is None:
            which.append(-1)
            continue
        if g.lobes > MOST_LOBES:
            raise ValueError(f"a look can have at most {MOST_LOBES} lobes; this one has {g.lobes}")
        if g.key not in seen:
            seen[g.key] = len(seen)
            code.append(g.code.replace("@", str(seen[g.key])))
        which.append(seen[g.key])
    if not seen:
        return "", "", which
    cover = "".join(f"        case {k}: return mg_cover_{k}(s, u);\n" for k in range(len(seen)))
    lobe = "".join(f"        case {k}: mg_lobe_{k}(s, pick, l); break;\n" for k in range(len(seen)))
    text = "\n".join(code) + f"""
MgCover mg_cover(MgIn s, float u)
{{
    switch (R.g_mg_m[s.m].x)
    {{
{cover}        default: break;
    }}
    MgCover c = {{}};
    c.pick = -1;
    return c;
}}
void mg_lobe(MgIn s, int pick, inout MgLobe l)
{{
    switch (R.g_mg_m[s.m].x)
    {{
{lobe}        default: break;
    }}
}}
"""
    head = f"#define FEAT_GRAPH 1\n#define MG_RAYS {int(any(g is not None and g.rays for g in gs))}\n"
    many = max((g.lobes for g in gs if g is not None and g.lobes <= TOGETHER), default=1)
    head += f"#define MG_MANY {many}\n"
    head += f"#define MG_MOST {max(1, *(g.lobes for g in gs if g is not None))}\nimport pointlib;\nimport texlib;\n"
    return "mg" + hashlib.sha256((head + text).encode()).hexdigest()[:16], head + "//@@\n" + text, which


def arrays(scene, which: list[int], per_copy_out: list | None = None) -> dict[str, np.ndarray]:
    """The buffers of matgraph.slang; ``scene.merged_triangles`` gives the same vertices in the same order. ``per_copy_out``
    gets, for each mesh, where the attributes of its copies stand."""
    gs = graphs(scene)
    info = np.full((max(len(gs), 1), 4), -1, np.int32)
    nums: list[np.ndarray] = []
    at = 0
    asks: list[tuple] = []
    for i, g in enumerate(gs):
        if g is None:
            continue
        u = np.asarray(g.uniforms, np.float32).ravel()
        info[i] = (which[i], at, 0, g.attrs.index(g.normal) if g.normal in g.attrs else -1)
        nums.append(u.copy() if g.shared else u)
        asks += [(nums[-1], k, a) for k, a in g.shared]
        at += len(u)
    stands: dict[int, int] = {}
    for u, k, a in asks:
        if id(a) not in stands:
            stands[id(a)] = at
            nums.append(np.asarray(a, np.float32).ravel())
            at += nums[-1].size
        u[k], u[k + 1] = divmod(stands[id(a)], 1 << 20)
    first, rows, n = [], [], 0
    per_copy: list[tuple] = []  # by mesh: (first row of its copies, rows a copy, slots they hold)
    for m in scene.meshes:
        nv = len(m.vertices)
        g = gs[m.material]
        if g is None or not g.attrs:
            first.append(np.zeros(nv, np.int32))
            per_copy.append((0, 0, 0))
            continue
        k = len(g.attrs)
        a = np.zeros((nv, k, 4), np.float32)
        own = (getattr(m, "copy_attrs", None) or {}) if getattr(m, "copies", None) is not None else {}
        for j, name in enumerate(g.attrs):
            if name in own:
                continue
            v = np.asarray(m.attrs[name], np.float32).reshape(nv, -1)
            a[:, j, :v.shape[1]] = v[:, :4]
        first.append(n + k * np.arange(nv, dtype=np.int32))
        rows.append(a.reshape(-1, 4))
        n += k * nv
        mask = sum(1 << j for j, name in enumerate(g.attrs) if name in own)
        per_copy.append((n, k, mask))
        if mask:
            c = np.zeros((len(m.copies), k, 4), np.float32)
            for j, name in enumerate(g.attrs):
                if name in own:
                    v = np.asarray(own[name], np.float32).reshape(len(m.copies), -1)
                    c[:, j, :v.shape[1]] = v[:, :4]
            rows.append(c.reshape(-1, 4))
            n += k * len(m.copies)
    if per_copy_out is not None:
        per_copy_out[:] = per_copy
    return {"g_mg_m": info, "g_mg_u": np.concatenate([*nums, np.zeros(1, np.float32)]).astype(np.float32),
            "g_mg_v": np.concatenate([*first, np.zeros(1, np.int32)]).astype(np.int32),
            "g_mg_a": np.concatenate(rows) if rows else np.zeros((1, 4), np.float32)}
