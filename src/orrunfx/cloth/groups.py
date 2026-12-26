# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth solver per contact group (docs/plans/cloth-contact-groups.md).

Garments, straps and hardware that can touch share one *contact group*, and a group runs on one solver. ``plan``
finds the groups, picks a tier for each ("auto" or a pin), says why, and orders the hand-over between groups that
sit on different solvers. Nothing here imports Qt, Warp or a solver: it reads the scene only, so it runs anywhere.

Tiers (what the user sees) and the solver behind each:
    Preview = NeDO (learned, soft garments, live view only), Fast = VBD (two-way with rigid bodies, hair, fields),
    Hero = ZOZO (stiff leather, guaranteed contact; every ZOZO group goes into ONE ZOZO scene).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

TIER = {"nedo": "Preview", "vbd": "Fast", "zozo": "Hero", "unified": "Unified"}
BACKEND_OF = {v.lower(): k for k, v in TIER.items()} | {k: k for k in TIER}
PINS = ("vbd", "zozo", "nedo", "unified")
NEAR_TOUCH = 0.15  # [m] bounds this close can touch once cloth moves
NEAR_HANDOVER = 0.5  # [m] groups this close on different solvers are handed over one way
ORDER = ("zozo", "unified", "vbd", "nedo")  # nearest option when a pin is unsupported: Hero, Unified, Fast, Preview
# hero groups (no two-way coupling) go to Unified instead of ZOZO once it is trusted (two green nightlies in a row)
UNIFIED_HERO = False


@dataclass
class Group:
    name: str
    garments: list[str] = field(default_factory=list)
    straps: list[str] = field(default_factory=list)
    hardware: list[str] = field(default_factory=list)
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    weight: float = 0.0  # rough particle count: the heavier group is solved first
    backend: str = "vbd"
    pinned: str = ""  # the item pin (or scene-wide setting) that forced the backend
    reason: str = ""
    tissue: list[str] = field(default_factory=list)  # later: body tissue regions a tight garment pulls in

    @property
    def items(self) -> list[str]:
        return [*self.garments, *self.straps, *self.hardware]

    @property
    def tier(self) -> str:
        return TIER[self.backend]

    @property
    def label(self) -> str:
        return f"Auto -> {self.tier}" if not self.pinned else f"{self.tier} (pinned)"


@dataclass
class ClothPlan:
    groups: list[Group]
    legacy: bool = False  # scene saved before format 18: the scene-wide setting decides, one solver
    handover: list[tuple[str, str]] = field(default_factory=list)  # (first group, group that sees it as a collider)
    notes: list[str] = field(default_factory=list)  # unsupported picks, with the nearest option

    @property
    def backends(self) -> list[str]:
        """Solver kinds in use, solved in this order (heavier first, so a hand-over reads the finished one)."""
        seen: dict[str, float] = {}
        for g in self.groups:
            seen[g.backend] = seen.get(g.backend, 0.0) + g.weight
        return sorted(seen, key=lambda b: (-seen[b], ORDER.index(b)))

    def group_of(self, item: str) -> Group | None:
        return next((g for g in self.groups if item in g.items), None)

    def view(self, backend: str) -> dict[str, set[str]]:
        """The items one solver kind builds: names by kind."""
        out = {"garments": set(), "straps": set(), "hardware": set()}
        for g in self.groups:
            if g.backend == backend:
                out["garments"].update(g.garments)
                out["straps"].update(g.straps)
                out["hardware"].update(g.hardware)
        return out


# -- finding the groups ------------------------------------------------------------------------------------------

def _bounds_of(scene) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (lo, hi) for every object the scene map can place (garment panels where they were put, straps from
    end to end, hardware and boxes at their position). Objects with no place yet are missing."""
    try:
        from ..scene.scene_map import proxies

        return {p.name: (np.asarray(p.lo, float), np.asarray(p.hi, float)) for p in proxies(scene)}
    except Exception:  # a scene the map cannot place: every group then counts as touching everything near it
        return {}


def _grow(b, m):
    return b[0] - m, b[1] + m


def _overlap(a, b, margin: float) -> bool:
    return bool(np.all(a[0] - margin <= b[1]) and np.all(b[0] - margin <= a[1]))


def _weight(scene, name: str, kind: str) -> float:
    if kind == "garment":
        g = next(x for x in scene.garments if x.name == name)
        area = 0.0
        for p in g.panels:
            o = np.asarray(p.outline, float)
            if len(o) > 2:
                area += 0.5 * abs(float(np.dot(o[:, 0], np.roll(o[:, 1], -1)) - np.dot(o[:, 1], np.roll(o[:, 0], -1))))
        return area / max(g.resolution, 1e-3) ** 2
    if kind == "strap":
        s = next(x for x in scene.straps if x.name == name)
        return float(np.linalg.norm(np.subtract(s.end, s.start))) * s.width / max(s.resolution, 1e-3) ** 2
    return 1.0


def contact_groups(scene, bounds: dict | None = None) -> list[Group]:
    """Union garments, straps and hardware that can touch. Deterministic: groups in order of their first item."""
    items: list[tuple[str, str, object]] = ([(g.name, "garment", g) for g in scene.garments]
                                            + [(s.name, "strap", s) for s in scene.straps]
                                            + [(h.name, "hardware", h) for h in scene.hardware])
    names = [n for n, _k, _o in items]
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb, key=names.index)] = min(ra, rb, key=names.index)

    for a in scene.attachments:  # pinned to another item (a strap on a buckle)
        union(a.object, a.target)
    by_label: dict[str, str] = {}
    for n, _k, o in items:
        lab = getattr(o, "group", "")
        if lab:
            union(n, by_label.setdefault(lab, n))
    b = _bounds_of(scene) if bounds is None else bounds
    placed = [n for n in names if n in b]
    for i, x in enumerate(placed):  # near each other: can touch
        for y in placed[i + 1:]:
            if _overlap(b[x], b[y], NEAR_TOUCH):
                union(x, y)
    for n in names:
        if n not in b:  # no place known: cannot tell it apart from its neighbours, so it joins the first group
            union(n, names[0])
    groups: dict[str, Group] = {}
    for n, kind, _o in items:
        g = groups.setdefault(find(n), Group(name=""))
        {"garment": g.garments, "strap": g.straps, "hardware": g.hardware}[kind].append(n)
        g.weight += _weight(scene, n, kind)
        if n in b:
            lo, hi = b[n]
            g.lo = lo if g.lo is None else np.minimum(g.lo, lo)
            g.hi = hi if g.hi is None else np.maximum(g.hi, hi)
    out = list(groups.values())
    for i, g in enumerate(out, 1):
        first = g.items[0]
        g.name = f"group {i}" if len(out) > 1 else "cloth"
        g.name = getattr(next(o for n, _k, o in items if n == first), "group", "") or g.name
    return out


# -- picking the tier ------------------------------------------------------------------------------------------

def _pins(scene, g: Group) -> list[tuple[str, str]]:
    """(item, pin) of every pinned item in the group, in order."""
    out = []
    for n in g.items:
        o = next(x for x in [*scene.garments, *scene.straps, *scene.hardware] if x.name == n)
        if o.pin:
            out.append((n, o.pin))
    return out


def tears(scene, g: Group) -> str:
    """The first garment or strap of this group that can rip or be cut, or ''."""
    return next((o.name for o in (*scene.garments, *scene.straps) if o.name in g.items and (o.tear > 0 or o.cut_by.strip())), "")


def with_blades(scene):
    """The scene with a one-way coupling to the cloth for every solver whose boxes cut it (``cut_by``) and that has none."""
    names = {b.strip() for o in (*scene.garments, *scene.straps) for b in o.cut_by.split(",")}
    have = {r["source"] for r in scene.coupling if r["target"] == "cloth"}
    need = sorted({o.solver for o in (*scene.animated_boxes, *scene.rigid_boxes) if o.name in names} - have)
    if not need:
        return scene
    return replace(scene, coupling=[*scene.coupling, *({"source": s, "target": "cloth", "mode": "one_way"} for s in need)])


def _force_on(scene, g: Group) -> str:
    """The first force object that acts on cloth of this group, or ''."""
    from ..coupling.forces import feels

    mine = [o for o in (*scene.garments, *scene.straps) if o.name in g.items]
    return next((f.name for f in getattr(scene, "forces", ()) if f.cloth and feels(f, mine)), "")


def _two_way_reason(scene, g: Group) -> str:
    """Why this group needs the two-way solver (VBD), or ''. Rigid hardware rides on it; a rigid body, hair, field
    part or gas domain that can reach its bounds pushes on it or is pushed back."""
    if g.hardware:
        return f"rigid parts ride on it ({g.hardware[0]})"
    force = _force_on(scene, g)
    if force:
        return f"the force {force} acts on it"
    rules = [r for r in scene.coupling if r["target"] == "cloth" or r["source"] == "cloth"]
    if not rules:
        return ""
    srcs = {r["source"] if r["target"] == "cloth" else r["target"] for r in rules}
    b = _bounds_of(scene)
    reach = NEAR_HANDOVER
    two_way = []
    for r in rules:
        other = r["source"] if r["target"] == "cloth" else r["target"]
        one_way_in = r["target"] == "cloth" and r.get("mode", "lagged") == "one_way" and r.get("mode") != "field"
        if other in ("anim",) and one_way_in:
            continue  # keyframed bodies drive cloth in one way: ZOZO takes them
        two_way.append((other, r))
    if not two_way:
        return ""
    if g.lo is None or not b:
        return f"coupled to {sorted(srcs)[0]} (place unknown)"
    mine = (g.lo, g.hi)
    for other, r in two_way:
        objs = {"rigid": [x.name for x in scene.rigid_boxes], "hair": [x.name for x in getattr(scene, "hair", [])],
                "field": [x.name for x in getattr(scene, "field_colliders", []) or []],
                "gas": [x.name for x in scene.gas_domains], "fluid": [x.name for x in scene.fluids],
                "mpm": [x.name for x in getattr(scene, "mpm_bodies", [])]}.get(other, [])
        if not objs or any(o not in b for o in objs):
            return f"coupled to {other} (place unknown)"
        if any(_overlap(mine, b[o], reach) for o in objs):
            return f"coupled to {other} it can reach"
    return ""


def _flesh_reason(scene) -> str:
    """Why cloth belongs on the unified solver, or '': the scene has a character with simulated flesh under it, and only
    that solver presses into flesh (solvers/cloth_unified.py press_on)."""
    if not any(r["source"] == "character" and r["target"] == "cloth" for r in scene.coupling):
        return ""
    name = next((c.name for c in getattr(scene, "characters", []) if c.tier == "tissue"), "")
    return f"it presses on the simulated flesh of {name}" if name else ""


def _worn_reason(scene, g: Group) -> str:
    """Why an outfit sewn onto a person goes to ZOZO, or '': it alone starts cloth from its fitted shape on a moving body."""
    from .worn import wearer_of

    r = next((r for r in (wearer_of(scene, n) for n in g.items) if r is not None), None)
    return f"it is fitted to {r['character']}, who moves" if r else ""


def _nedo_ok(scene, g: Group, preview: bool) -> bool:
    if not preview or scene.settings.repeatable:
        return False
    if _force_on(scene, g):
        return False
    from ..core.simulation import default_device

    if not default_device(scene.settings.device).startswith("cuda"):
        return False
    from ..solvers import cloth_nedo

    if not cloth_nedo.available()[0]:
        return False
    return cloth_nedo.scene_refusal(restrict(scene, g)) is None


def _unified_ok(scene, g: Group) -> bool:
    """The unified solver may take this group: the scene is format 20+ and the solver takes everything in it."""
    if not getattr(scene.settings, "cloth_unified", False):
        return False
    from ..solvers import cloth_unified

    return cloth_unified.auto_refusal(restrict(scene, g)) is None


def restrict(scene, group_or_names):
    """A copy of ``scene`` holding only some garments, straps and hardware (a Group, or a dict from ``ClothPlan.view``)."""
    import dataclasses

    if isinstance(group_or_names, Group):
        v = {"garments": set(group_or_names.garments), "straps": set(group_or_names.straps),
             "hardware": set(group_or_names.hardware)}
    else:
        v = group_or_names
    return dataclasses.replace(scene, garments=[g for g in scene.garments if g.name in v["garments"]],
                               straps=[s for s in scene.straps if s.name in v["straps"]],
                               hardware=[h for h in scene.hardware if h.name in v["hardware"]])


def plan(scene, requested: str | None = None, preview: bool = False, available=None) -> ClothPlan:
    """The cloth plan for ``scene``. ``requested``: a scene-wide pick for this run (default the scene's setting).
    ``available``: ``{"zozo": bool, ...}`` of the solvers that can run here (tests; default asks the solvers)."""
    s = scene.settings
    asked = requested or s.cloth_backend
    if not getattr(s, "cloth_groups", True):
        from ..core.simulation import resolve_cloth_backend

        be = resolve_cloth_backend(scene, requested, preview)
        g = Group(name="cloth", garments=[x.name for x in scene.garments], straps=[x.name for x in scene.straps],
                  hardware=[x.name for x in scene.hardware], backend=be,
                  pinned="" if asked == "auto" else asked,
                  reason="scene-wide setting (older file)" if asked != "auto" else "picked for the whole scene")
        return ClothPlan([g], legacy=True)
    avail = available if available is not None else _availability()
    groups = contact_groups(scene)
    notes: list[str] = []
    for g in groups:
        pins = _pins(scene, g)
        if pins:
            item, pin = pins[0]
            for item2, pin2 in pins[1:]:
                if pin2 != pin:
                    notes.append(f"{item2} wants {TIER.get(pin2, pin2)} but touches {item}, pinned to {TIER[pin]}: "
                                 f"the group runs on {TIER[pin]}")
            if pin not in TIER:
                notes.append(f"{item}: unknown solver {pin!r}; use vbd, zozo, nedo or unified")
                pin = "vbd"
            g.pinned, g.backend, g.reason = pin, pin, f"{item} is pinned to {TIER[pin]}"
        elif asked != "auto":
            g.pinned, g.backend, g.reason = asked, asked, f"the scene is set to {TIER.get(asked, asked)}"
        else:
            why = _two_way_reason(scene, g)
            uni = avail.get("unified", False) and _unified_ok(scene, g)
            flesh = uni and _flesh_reason(scene)
            on = _worn_reason(scene, g)
            torn = tears(scene, g)
            if on and avail.get("zozo", False):
                g.backend, g.reason = "zozo", on
            elif torn and uni:
                g.backend, g.reason = "unified", f"{torn} can tear"
            elif flesh:
                g.backend, g.reason = "unified", flesh
            elif why:
                g.backend, g.reason = ("unified" if uni else "vbd"), f"{why}: needs two-way contact"
            elif _nedo_ok(scene, g, preview):
                g.backend, g.reason = "nedo", "soft garments in a live preview"
            elif uni and UNIFIED_HERO:
                g.backend, g.reason = "unified", "no two-way coupling: guaranteed contact"
            elif avail.get("zozo", False):
                g.backend, g.reason = "zozo", "no two-way coupling: guaranteed contact"
            else:
                g.backend, g.reason = ("unified", "Hero solver not installed") if uni else ("vbd", "Hero solver not installed")
        if not avail.get(g.backend, True):
            def can(b):
                if b == "unified":
                    return avail.get("unified", False) and _unified_ok(scene, g)
                return avail.get(b, True)

            alt = next((b for b in ORDER if can(b) and b != g.backend), "vbd")
            notes.append(f"{g.name}: {TIER[g.backend]} is not available here ({_why_not(g.backend)}); "
                         f"nearest option: {TIER[alt]}")
            g.backend, g.reason = alt, f"{TIER[g.backend]} not available; using {TIER[alt]}"
        if g.backend != "unified" and (torn := tears(scene, g)):
            notes.append(f"{torn} will not tear: only the Unified solver tears cloth, and this group runs on {TIER[g.backend]}")
        if g.backend == "zozo" and g.pinned and _two_way_reason(scene, g):
            notes.append(f"{g.name}: Hero is one-way, so rigid parts and fields will not be pushed back; "
                         f"Fast does that")
    out = ClothPlan(groups, notes=notes)
    rank = {b: i for i, b in enumerate(out.backends)}  # the solve order: a hand-over reads the finished solver
    ranked = sorted(groups, key=lambda g: (rank[g.backend], -g.weight))
    for i, a in enumerate(ranked):
        for b in ranked[i + 1:]:
            if a.backend != b.backend and a.lo is not None and b.lo is not None and _overlap(
                    (a.lo, a.hi), (b.lo, b.hi), NEAR_HANDOVER):
                out.handover.append((a.name, b.name))
    return out


def _availability() -> dict[str, bool]:
    from ..solvers import cloth_vbd, cloth_zozo

    from ..solvers import cloth_unified

    return {"vbd": True, "zozo": bool(cloth_zozo.available()[0]), "nedo": True,
            "unified": bool(cloth_unified.available()[0]),
            "_vbd": cloth_vbd.backend_available("vbd")[0] if hasattr(cloth_vbd, "backend_available") else True}


def _why_not(backend: str) -> str:
    if backend == "zozo":
        from ..solvers import cloth_zozo

        return cloth_zozo.available()[1]
    return "not installed"


def plan_text(p: ClothPlan, group: str | None = None) -> str:
    """The cloth node's line: ``Auto -> Hero: no two-way coupling...`` for one group, or one line per group."""
    gs = [g for g in p.groups if group is None or g.name == group]
    lines = [f"{g.label}: {g.reason}" if len(p.groups) == 1 else f"{g.name} ({', '.join(g.items[:3])}"
             f"{'...' if len(g.items) > 3 else ''}): {g.label}: {g.reason}" for g in gs]
    return "\n".join(lines + ([] if group else p.notes))
