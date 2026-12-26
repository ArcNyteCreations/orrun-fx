# SPDX-License-Identifier: GPL-3.0-or-later
"""The version of the ``.orrun`` scene format, and the steps that bring older files up to it.

Promise to artists (docs/UPGRADE_PATH.md): old scenes always open. Every saved scene carries
``"format": {"name": "orrun-scene", "version": N, "app": "<Orrun FX version>"}``. Loading runs every
migration step from the file's version up to ``FORMAT_VERSION``, in order; a file from a newer build is
refused with a clear message instead of being half read. Files saved before versions existed are version 0.

To change the format: bump ``FORMAT_VERSION``, add ``MIGRATIONS[old] = step`` that turns a version ``old``
dict into a version ``old + 1`` dict (pure data, no imports of app code that may change later).
"""

from __future__ import annotations

import copy
from collections.abc import Callable

FORMAT_NAME = "orrun-scene"
FORMAT_VERSION = 54


class FormatError(ValueError):
    pass


def _list(d: dict, key: str) -> list:
    """``d[key]`` when it is a list, else nothing: a hand-edited file may hold anything there, and the scene
    check after loading refuses it with a clear message, so a migration step must not trip over it first."""
    v = d.get(key)
    return v if isinstance(v, list) else []


def _v0_to_v1(d: dict) -> dict:
    """Version 1 adds node type versions: every node of an older file is version 1 of its type."""
    g = d.get("graph")
    if isinstance(g, dict) and isinstance(g.get("nodes"), dict):
        for n in g["nodes"].values():
            if isinstance(n, dict):
                n.setdefault("version", 1)
    return d


def _v1_to_v2(d: dict) -> dict:
    """Version 2 lets still parts sleep (settings.sleep, on for new scenes). Older shots keep every part awake,
    so they replay exactly as they were saved."""
    st = d.get("settings")
    if isinstance(st, dict):
        st.setdefault("sleep", False)
    elif st is None:
        d["settings"] = {"sleep": False}
    return d


def _v2_to_v3(d: dict) -> dict:
    """Version 3 blends character in-betweens in the joints' degrees of freedom, kept inside the body's
    limits (``blend: "limits"``). Older characters keep blending each Euler angle on its own, so they play
    exactly as they were saved."""
    for c in _list(d, "characters"):
        if isinstance(c, dict):
            c.setdefault("blend", "euler")
    return d


def _v3_to_v4(d: dict) -> dict:
    """Version 4 lets each joint go between its own keys (``blend: "channels"``, so a limb can be retimed on its
    own) and adds hand-keyed muscle channels (``muscles``) and where activation comes from (``activation``).
    Older characters keep their blend, no muscle keys and no effort from motion, so they play as they were saved."""
    for c in _list(d, "characters"):
        if isinstance(c, dict):
            c.setdefault("blend", "limits")
            c.setdefault("muscles", {})
            c.setdefault("activation", "keys")
    return d


def _v4_to_v5(d: dict) -> dict:
    """Version 5 lets a character's keys move the whole body (``root`` per key: an imported walk travels and
    turns). Older keys have none, so the body stays where ``position`` puts it, as it was saved."""
    return d


def _v5_to_v6(d: dict) -> dict:
    """Version 6 carries smoke, heat and fuel so they keep their mass (``gas_domains[].advection``
    ``"conservative"``). Older gas domains keep the MacCormack backtrace, so they bake as they were saved."""
    for g in _list(d, "gas_domains"):
        if isinstance(g, dict):
            g.setdefault("advection", "maccormack")
    return d


def _v6_to_v7(d: dict) -> dict:
    """Version 7 may hold network boxes and sticky notes (``graph.boxes``, ``graph.notes``) and reroute dots on
    wires (``graph.links[].via``): drawing aids that never cook. Older files have none, so nothing changes; the
    bump keeps an older build from opening a newer file and silently dropping them on save."""
    return d


def _v7_to_v8(d: dict) -> dict:
    """Format 8: nodes may live in subnets (``graph.nets`` and a node's ``net``, core/nets.py). Older files have
    none, so every node stays at the top level; nothing to change. The bump keeps older builds from opening a
    file with subnets as one flat network."""
    return d


def _v8_to_v9(d: dict) -> dict:
    """Format 9: ``bricks``, brick objects whose stores are saved next to the scene by content hash
    (docs/BRICK_EDITS.md). Older files have none."""
    d.setdefault("bricks", [])
    return d


def _v9_to_v10(d: dict) -> dict:
    """Format 10: ``mpm_domains`` and ``mpm_bodies``, sand, snow and mud for the MPM solver (docs/MPM.md). Older
    files have none."""
    d.setdefault("mpm_domains", [])
    d.setdefault("mpm_bodies", [])
    return d


def _v10_to_v11(d: dict) -> dict:
    """Format 11 runs smoke and fire on the sims' Vulkan device (``gas_domains[].engine`` ``"simkit"``). Older gas
    domains keep the Warp engine, so they bake as they were saved."""
    for g in _list(d, "gas_domains"):
        if isinstance(g, dict):
            g.setdefault("engine", "warp")
    return d


def _v11_to_v12(d: dict) -> dict:
    """Format 12: ``render``, the final render settings (resolution, samples, denoise, output, camera). Older files
    have none: they get the defaults, which change nothing they hold."""
    d.setdefault("render", {})
    return d


def _v12_to_v13(d: dict) -> dict:
    """Format 13: scene composition (``compose``: sublayers, references, payloads; docs/COMPOSITION.md) and brick
    store sequences (``bricks[].frames``). Older files have neither: they are one flat layer, as they were. A file
    with a ``compose`` block holds only its opinions over its arcs, so later steps must only touch keys that are
    there (a layer is sparse)."""
    return d


def _v13_to_v14(d: dict) -> dict:
    """Format 14: motion blur and colour management in the render settings (``render.motion_blur``, ``shutter``,
    ``view``, ``display``; orrunrender.motion / orrunrender.ocio). Older files have none: they get motion blur off,
    AgX on sRGB, the look they were saved with. Nothing is written (a sparse layer keeps only its own opinions)."""
    return d


def _v14_to_v15(d: dict) -> dict:
    """Format 15: ``liquid_bodies``, water for the FLIP liquid solver (docs/LIQUID.md). Older files have none (their
    fluid blocks stay on the SPH solver)."""
    if "liquid_bodies" in d or "compose" not in d:
        d.setdefault("liquid_bodies", [])
    return d


def _v15_to_v16(d: dict) -> dict:
    """Format 16: adaptive sampling, time limit and clamping in the render settings (``render.noise_threshold``,
    ``min_samples``, ``time_limit``, ``clamp_direct``, ``clamp_indirect``). Older files have none: adaptive sampling,
    the limit and clamping off, every pixel the samples it was saved with. Nothing is written (sparse layers)."""
    return d


def _v16_to_v17(d: dict) -> dict:
    """Format 17: ``graph.props``, each object's small settings (relations, sets, visibility, viewport display,
    custom properties; scene/object_props.py), stored only where changed. Older files have none: every setting at
    its default, the scene as it was saved. Nothing is written."""
    return d


def _v17_to_v18(d: dict) -> dict:
    """Format 18: the cloth solver is picked per contact group (``settings.cloth_groups``, items' ``pin`` and ``group``).
    Older files keep the scene-wide ``cloth_backend`` for every garment, exactly as saved."""
    st = d.get("settings")
    if isinstance(st, dict):
        st.setdefault("cloth_groups", False)
    elif st is None:
        d["settings"] = {"cloth_groups": False}
    return d


def _v18_to_v19(d: dict) -> dict:
    """Format 19: ``lighting``, the shot's lights, world, sweep and exposure (docs/plans/lighting.md). Older files have
    none: they keep the viewport studio they were made with. Nothing is written."""
    return d


def _v19_to_v20(d: dict) -> dict:
    """Format 20: the unified cloth solver (``settings.cloth_unified``) takes the groups "auto" gave the Fast (VBD)
    solver. Older files keep VBD for them, so their shots replay as they were."""
    st = d.get("settings")
    if isinstance(st, dict):
        st.setdefault("cloth_unified", False)
    elif st is None:
        d["settings"] = {"cloth_unified": False}
    return d


def _v20_to_v21(d: dict) -> dict:
    """Format 21 (docs/plans/rig-foundation.md D9): a character's animation is ``channels`` in frames at ``fps`` (the
    scene's): each joint a pose key names gets keys on ``<joint>.rx|ry|rz`` at ``time * fps`` (interpolation "ease",
    the old smoothstep in-between), a key's root on ``root.x|y|z|yaw`` ("linear"), each muscle key on
    ``muscle:<name>`` (its interpolation kept). Nothing else changes: the blend mode is kept, so a shot plays exactly
    as saved (the old in-betweens and the anatomical projection stay the character's own post step). The seconds
    keys stay too, as the view the char_rig_* commands read. A frozen copy of anim/character.py's conversion."""
    st = d.get("settings")
    try:
        fps = float((st if isinstance(st, dict) else {}).get("fps", 24.0) or 24.0)
    except (TypeError, ValueError):
        return d  # a broken file: the scene check after migration says what is wrong
    chars = d.get("characters")
    for c in chars if isinstance(chars, list) else []:
        if not isinstance(c, dict) or c.get("channels"):
            continue
        try:
            _character_channels(c, fps)
        except (TypeError, ValueError, KeyError, AttributeError, IndexError):
            continue  # left as it was: the scene check refuses it with a message
    return d


def _character_channels(c: dict, fps: float) -> None:
    """One character's channels from its keys and muscle keys (raises on malformed data)."""
    ch: dict[str, list] = {}
    for k in sorted(c.get("keys", []) or [], key=lambda k: float(k["time"])):
        f = float(k["time"]) * fps
        for j, v in dict(k.get("pose", {})).items():
            for comp, x in zip(("rx", "ry", "rz"), v, strict=False):
                ch.setdefault(f"{j}.{comp}", []).append([f, float(x), "ease"])
        if k.get("root") is not None:
            for comp, x in zip(("x", "y", "z", "yaw"), k["root"], strict=True):
                ch.setdefault(f"root.{comp}", []).append([f, float(x), "linear"])
    for m, ks in dict(c.get("muscles", {}) or {}).items():
        ch[f"muscle:{m}"] = sorted(([float(k[0]) * fps, k[1], k[2] if len(k) > 2 else "smooth"] for k in ks),
                                   key=lambda k: k[0])  # fmt: skip
    c["channels"] = dict(sorted(ch.items()))
    c["fps"] = fps


def _v21_to_v22(d: dict) -> dict:
    """Format 22: ``matches``, matched points between two body files (docs/plans/match-points.md). Older files have
    none. Nothing is written."""
    return d


def _v22_to_v23(d: dict) -> dict:
    """Format 23: ``graph.library``, which library asset and version a placed object came from (docs/LIBRARY.md).
    Older files have none. Nothing is written."""
    return d


def _v23_to_v24(d: dict) -> dict:
    """Format 24: sand, water and smoke act on each other (``settings.sims_together``). In older files they passed
    through each other; those keep doing so. Their hair stays on the solver the shot was made with
    (``settings.hair_engine``)."""
    st = d.setdefault("settings", {}) if d.get("settings") is None else d["settings"]
    if st is None:
        st = d["settings"] = {}
    if isinstance(st, dict):
        st.setdefault("sims_together", False)
        st.setdefault("hair_engine", "warp")
    return d


def _v24_to_v25(d: dict) -> dict:
    """Format 25: ``weathers``, the shot's clouds, rain, snow and wet ground (docs/WEATHER.md). Older files have none."""
    if "weathers" in d or "compose" not in d:
        d.setdefault("weathers", [])
    return d


def _v25_to_v26(d: dict) -> dict:
    """Format 26: a character's tier may be ``tissue`` (simulated muscle, fat and skin, docs/plans/flesh-sim.md). Older
    files have none and keep their tiers. Nothing is written."""
    return d


def _v26_to_v27(d: dict) -> dict:
    """Format 27: glare in the render settings (``render.glare``, ``glare_size``, ``glare_streaks``, ``glare_angle``)
    and the energy effects' nodes (docs/EFFECTS.md). Older files have none: glare off. Nothing is written."""
    return d


def _v27_to_v28(d: dict) -> dict:
    """Format 28: a character's ``layers``, ``contacts`` and ``live`` spans (docs/plans/animation-tools.md). Older files
    have none, and scene-level layers that name a character's channels stay unplayed as before. Nothing is written."""
    return d


def _v28_to_v29(d: dict) -> dict:
    """Format 29: free hardware the cloth holds (a buckle at a strap's end) is solved together with it, so "auto" gives
    those groups to the unified cloth solver too (``settings.cloth_unified_hung``). Older files keep VBD for them."""
    st = d.get("settings")
    if st is None:
        st = d["settings"] = {}
    if isinstance(st, dict):
        st.setdefault("cloth_unified_hung", False)
    return d


def _v29_to_v30(d: dict) -> dict:
    """Format 30: value, text and material nodes with their wires (docs/VALUES.md), and ``graph.view``, the render camera for a
    graph that reads it. Older files have none. Nothing is written."""
    return d


def _v30_to_v31(d: dict) -> dict:
    """Format 31: ``forces``, the shot's force objects (docs/FORCES.md). Older files have none."""
    if "forces" in d or "compose" not in d:
        d.setdefault("forces", [])
    return d


def _v31_to_v32(d: dict) -> dict:
    """Format 32: the sea's full water places itself round what is in it, with the faster pressure solve
    (``settings.open_water``). In older files the Water's box was the piece of sea simulated; there it stays so."""
    if d.get("settings") is None:
        d["settings"] = {}
    if isinstance(d["settings"], dict):
        d["settings"].setdefault("open_water", False)
    old = {"ocean_chop": 0.0, "most_steps": 0}  # round waves, and as many steps as the water asks for
    g = d.get("graph")
    nodes = g.get("nodes") if isinstance(g, dict) else None
    nodes = list(nodes.values()) if isinstance(nodes, dict) else nodes if isinstance(nodes, list) else []
    rows = [n.get("params") for n in nodes if isinstance(n, dict) and n.get("type") == "liquid_body"]
    for b in (*rows, *_list(d, "liquid_bodies")):
        if isinstance(b, dict):
            for k, v in old.items():
                b.setdefault(k, v)
    return d


def _v32_to_v33(d: dict) -> dict:
    """Format 33: camera nodes, ``render.active_camera``, ``render.options`` and ``render.viewing`` (docs/CAMERAS.md), a render camera's ``lens``, and
    the object settings that renders read from now on (WAKING). Older files stored those while they did nothing, so what they
    hold is taken out: an old shot renders as it always did. Settings of the viewport stay."""
    r = d.get("render")
    if isinstance(r, dict):
        r.setdefault("active_camera", "")
        r.setdefault("options", {})
        r.setdefault("viewing", {})
    g = d.get("graph")
    props = g.get("props") if isinstance(g, dict) else None
    if isinstance(props, dict):
        for name in list(props):
            if isinstance(props[name], dict):
                props[name] = {k: v for k, v in props[name].items() if k not in WAKING}
                if not props[name]:
                    del props[name]
    return d


def _v33_to_v34(d: dict) -> dict:
    """Format 34: sand stays inside a tank's corners, and a wet bed has no false air pockets (``settings.tight_beds``).
    Older files keep the sand they were saved with."""
    if d.get("settings") is None:
        d["settings"] = {}
    if isinstance(d["settings"], dict):
        d["settings"].setdefault("tight_beds", False)
    return d


def _v34_to_v35(d: dict) -> dict:
    """Format 35: water that comes in or goes out through a shape (taps, hoses, drains). Older files have none; a build
    that reads up to 34 would take one for a river."""
    return d


def _v35_to_v36(d: dict) -> dict:
    """Format 36: several shapes in the scene at once, each with a name and a look (``graph.objects``), shapes that collide, boxes
    that start turned, cloth stiffness, and a switch for the floor. Older files have none of them: they show the one node they
    showed, and keep their floor."""
    return d


def _v36_to_v37(d: dict) -> dict:
    """Format 37: ``characters[].speech``, the lines a character says, ``hairstyle``, and ``face:`` channels. Older files have none."""
    return d


def _v37_to_v38(d: dict) -> dict:
    """Format 38: ``lighting.night`` (moons, stars and the milky band) and the Move nodes. Older files have neither."""
    return d


def _v38_to_v39(d: dict) -> dict:
    """Format 39: objects hang on other ones and lie in groups (docs/ATTACH.md): ``graph.sets``, and the object settings ``parent``,
    ``parent_type``, ``sets`` and ``selectable`` do what they say. Older files stored those while nothing read them, so they are taken
    out: an old shot stays as it was."""
    g = d.get("graph")
    if not isinstance(g, dict):
        return d
    g.pop("sets", None)
    props = g.get("props")
    for name in list(props) if isinstance(props, dict) else ():
        if isinstance(props[name], dict):
            props[name] = {k: v for k, v in props[name].items() if k not in ("parent", "parent_type", "sets", "selectable")}
            if not props[name]:
                del props[name]
    return d


def _v39_to_v40(d: dict) -> dict:
    """Format 40: ``characters[].outfit``, a ready outfit's choices, and more hairstyles, brows and beards in ``hairstyle``.
    Older files have none."""
    return d


def _v40_to_v41(d: dict) -> dict:
    """Format 41: modifiers and extrapolation on node and rig channels (a node's ``curves``), more modifiers and settings on all of
    them, ``constraints`` in objects' settings, ``sounds`` of the scene (docs/plans/motion-cleanup.md). Older files have none."""
    return d


def _v41_to_v42(d: dict) -> dict:
    """Format 42: painted areas (My Map's ``area`` marks), Terrain Snow and Terrain Cover nodes, and sand, snow and mud of any shape
    or poured from it (``mpm_bodies[].flow`` and its settings); cloth that tears (``tear`` and ``cut_by`` of garments and straps);
    gas sources of any shape, aimed and with trails; ``breakables[].cracks``, Hits and Burst from Hits nodes. Older files have none."""
    return d


def _views(d: dict) -> dict:
    """Format 46: ``views``, saved places to look from (core/view_commands.py). Older files have none."""
    d.setdefault("views", [])
    return d


def _v44_to_v45(d: dict) -> dict:
    """Format 45: what a lamp has on it (``lighting.lights[]``: gel, pattern, flaps, photometric file, how much it lights by kind of
    surface, whether the camera sees it, portal) and ``lighting.blockers``. Older files have none; an older build would leave them out.
    ``cast_shadow`` does what it says in renders now. Older files stored it while nothing read it: they are lit as they were."""
    lighting = d.get("lighting")
    lights = lighting.get("lights") if isinstance(lighting, dict) else None
    for li in lights if isinstance(lights, list) else ():
        if isinstance(li, dict) and li.get("cast_shadow") is False:
            li["cast_shadow"] = True
    return d


def _v50_to_v51(d: dict) -> dict:
    """Format 51: ``characters[].armor``, the choices of the plate armor a character wears. Older files have none."""
    return d


# settings that change a render, which format 32 kept and nothing read (scene/object_props.py)
WAKING = ("show_render", "ray_camera", "ray_diffuse", "ray_glossy", "ray_transmission", "ray_volume", "ray_shadow", "holdout", "shadow_catcher")


def _v46_to_v47(d: dict) -> dict:
    """Format 47: ``settings.rigid_engine`` and ``settings.hair_engine`` are gone, and the old Newton rigid engine and
    Warp hair engine with them, and so is ``gas_domains[].engine`` with the Warp gas engine. Every file's rigid bodies,
    breakables, hair and smoke run on the one solver each has, so a shot made with an old engine can move differently
    when it is simulated again."""
    st = d.get("settings")
    if isinstance(st, dict):
        st.pop("rigid_engine", None)
        st.pop("hair_engine", None)
    # the Warp gas engine had no flame vorticity and no outward push: what was set for them did nothing, and still does
    domains = [g for g in _list(d, "gas_domains") if isinstance(g, dict)]
    old = [g for g in domains if g.pop("engine", None) == "warp"]
    for g in old:
        g["flame_vorticity"] = 0.0
    if old and len(old) == len(domains):
        for g in _list(d, "gas_sources"):
            if isinstance(g, dict):
                g["push_out"] = 0.0
    graph = d.get("graph")
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    nodes = [n for n in nodes.values() if isinstance(n, dict)] if isinstance(nodes, dict) else []
    airs = [n for n in nodes if n.get("type") in ("gas_domain", "pyro_preset")]
    old = [n for n in airs if n.get("version") in (1, 2)]
    for n in (*old, *(n for n in nodes if n.get("type") == "gas_source" and old and len(old) == len(airs))):
        for key in ("flame_vorticity", "push_out"):
            if isinstance(n.get("params"), dict) and key in n["params"]:
                n["params"][key] = 0.0
    return d


# what one liquid solver's bodies must have in common (solvers/liquid.py ONE_WATER)
_ONE_WATER = ("density", "flip", "viscosity", "tension", "contact_angle", "foam", "foam_life", "foam_speed", "foam_rise", "foam_most",
              "foam_spray", "foam_bubbles", "step_cells", "most_steps", "surface_radius", "surface_smooth", "surface_detail",
              "least_steps", "material", "temperature", "ambient", "convection", "emissivity", "contact")


def _fluid_as_water(f: dict, water: dict | None) -> dict:
    """The old particle fluid's settings as the Water's. ``water``: the scene's own water, which it joins."""
    out = {k: v for k, v in f.items() if k not in ("spacing", "emit", "solver")}
    if isinstance(f.get("spacing"), (int, float)):  # 8 particles a cell: two along each side
        out["cell"] = min(max(2.0 * f["spacing"], 0.002), 2.0)
    if isinstance(f.get("viscosity"), (int, float)) and f["viscosity"] <= 0.02:
        out["viscosity"] = 0.0  # the old solver needed that much to stay calm: it stood for water
    if water is not None:  # (what the water leaves at its default is left there here too)
        out = {k: v for k, v in out.items() if k not in _ONE_WATER} | {
            k: v for k, v in water.items() if k in (*_ONE_WATER, "cell", "ground", "kill_height")}
    return out


def _fluid_joins(f: dict, waters: list[dict]) -> bool:
    """Whether the scene's own waters can share their solver with an old fluid: not a sea or a river, and not metal and water."""
    if any(w.get("flow", "body") in ("spring", "drain", "rain", "lake") or (w.get("ocean_wind") or 0) for w in waters):
        return False

    def metal(b):
        return (b.get("material") or "none") if (b.get("temperature") or 0) else "none"

    return all(metal(w) == metal(f) for w in waters)


# what a Liquid Solver meets with no rule of its own (solvers/liquid.py default_rules)
_WATER_MEETS = {("rigid", "lagged"), ("anim", "one_way"), ("field", "one_way"), ("character", "one_way")}


def _v51_to_v52(d: dict) -> dict:
    """Format 52: ``fluids`` and the old particle fluid (SPH) are gone; the Water simulates every liquid, melted metal too
    (``liquid_bodies[].drops`` and its heat settings). A file's fluid becomes Water in the same place with the same detail, and
    its Fluid Solver the Liquid Solver. It moves differently when it is simulated again. A fluid that cannot share a solver with
    the file's own water (a sea, a river, metal beside water) stays as a bypassed node. Its coupling rules are the Water's; those
    that say what the Water does by itself are left out. Coupling rules of the Water with the other solvers of the node graph
    become wires there."""
    waters = [b for b in _list(d, "liquid_bodies") if isinstance(b, dict)]
    fluids = [f for f in _list(d, "fluids") if isinstance(f, dict)]
    d.pop("fluids", None)
    if fluids:
        d["liquid_bodies"] = [*waters, *(
            {**_fluid_as_water(f, waters[0] if waters else None), "solver": "liquid",
             **({"flow": "drops", "drops": f["emit"]} if f.get("emit") else {})} for f in fluids if _fluid_joins(f, waters))]
    graph = d.get("graph")
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if not isinstance(graph, dict) or not isinstance(nodes, dict):
        graph, nodes = {}, {}
    kinds = {k: n.get("type") for k, n in nodes.items() if isinstance(n, dict)}
    links = [e for e in _list(graph, "links") if isinstance(e, dict)]

    # -- coupling
    def ends(r: dict) -> tuple:
        """(source, target, mode) of a rule or of a coupling wire (solver names)."""
        if r.get("out") == "coupled out" and r.get("in") == "coupled in":
            a, b = (str(kinds.get(r.get(side))).removesuffix("_solver") for side in ("from", "to"))
        else:
            a, b = r.get("source"), r.get("target")
        return a, b, r.get("mode", "lagged")

    rules = [r for r in _list(d, "coupling") if isinstance(r, dict)]
    said = [ends(r) for r in (*rules, *links)]
    own = bool(waters) or "liquid_body" in kinds.values()  # the file's water keeps what it meets
    special = not own and any(b == "fluid" and (a, mode) not in _WATER_MEETS for a, b, mode in said)
    taken = {b for a, b, _mode in said if a == "liquid"}

    def stays(r: dict) -> bool:
        a, b, _mode = ends(r)
        return special if b == "fluid" else a != "fluid" or b not in taken

    if isinstance(d.get("coupling"), list):
        d["coupling"] = [{**r, **{k: "liquid" for k in ("source", "target") if r.get(k) == "fluid"}} for r in rules if stays(r)]
        if special and d.get("field_colliders") and not any(a == "field" for a, _b, _mode in said):
            d["coupling"].append({"source": "field", "target": "liquid", "mode": "one_way"})  # (walls it met without a rule)
    links = [e for e in links if stays(e)]
    if not nodes:
        return d

    # -- nodes
    mine = [n.get("params") or {} for n in nodes.values() if isinstance(n, dict) and n.get("type") == "liquid_body"]
    water = mine[0] if mine else None
    for key, t in kinds.items():
        n = nodes[key]
        if t in ("fluid_block", "fluid_emitter"):
            old = n.get("params") or {}
            n["type"], n["version"] = ("liquid_body" if t == "fluid_block" else "liquid_points"), 1
            joins = _fluid_joins(old, mine)
            as_water = _fluid_as_water(old, water if joins else None)
            if t == "fluid_block":
                n["params"] = {"shape": "box", "flip": 0.9, "ground": True, "kill_height": -100.0, "seed": 0, **as_water}
            else:
                n["params"] = {k: v for k, v in as_water.items() if k in _fluid_as_water(old, None)}
            if not joins:
                n["flags"] = {**(n.get("flags") or {}), "bypass": True}
            for moving in ("anim", "expr", "curves"):  # the detail cannot change on the way
                if isinstance(n.get(moving), dict):
                    n[moving].pop("spacing", None)
        elif t in ("set_density", "objects_to_points") and not own and {"fluid_block", "fluid_emitter"} & set(kinds.values()):
            n["version"] = 2  # they took the old fluid, and take Water from version 2 on
    for key in [k for k, t in kinds.items() if t == "fluid_solver"]:
        solver = next((k for k, t in kinds.items() if t == "liquid_solver"), None)
        if solver is None:
            nodes[key]["type"], nodes[key]["version"] = "liquid_solver", 1
            kinds[key] = "liquid_solver"
            continue
        del nodes[key], kinds[key]  # its fluid and walls go to the Liquid Solver there is
        for e in links:
            e.update({side: solver for side in ("from", "to") if e.get(side) == key})
        links = [e for i, e in enumerate(links) if e not in links[:i]]
    of = {t: k for k, t in reversed(kinds.items())}
    for r in _list(d, "coupling"):  # what the Water touches is a wire between solver nodes now, as for the other solvers
        pair = (r.get("source"), r.get("target")) if isinstance(r, dict) else ()
        at = [of.get(f"{k}_solver") for k in pair if k in ("rigid", "liquid", "gas", "hair", "mpm")]
        if "liquid" in pair and len(at) == 2 and all(at):
            wire = {"from": at[0], "out": "coupled out", "to": at[1], "in": "coupled in", "mode": r.get("mode", "lagged")}
            if not any({**e, "mode": wire["mode"]} == wire for e in links):
                links.append(wire)
    graph["links"] = links
    return d


def _v53_to_v54(d: dict) -> dict:
    """Format 54: characters have no ``output`` any more; the posed mesh is what is drawn and rendered. (Finals never rendered
    the other choice, posed surfels.) The older skin and fat simulation is gone: skin follows the skeleton unless the
    character has simulated flesh (tier ``tissue``), so the older one's settings are dropped."""
    for c in _list(d, "characters"):
        if isinstance(c, dict):
            c.pop("output", None)
            flesh = c.get("flesh")
            if c.get("tier") != "tissue":
                c["flesh"] = {}
            elif isinstance(flesh, dict) and isinstance(flesh.get("before"), dict):  # what flesh_remove goes back to
                flesh["before"].pop("flesh", None)
    return d


MIGRATIONS: dict[int, tuple[str, Callable[[dict], dict]]] = {
    0: ("node type versions", _v0_to_v1),
    1: ("sleeping parts off for older shots", _v1_to_v2),
    2: ("character in-betweens keep Euler blending for older shots", _v2_to_v3),
    3: ("characters keep whole-pose keys for older shots", _v3_to_v4),
    4: ("character keys without a root track", _v4_to_v5),
    5: ("gas domains keep MacCormack advection for older shots", _v5_to_v6),
    6: ("network boxes, sticky notes and wire dots (none in older files)", _v6_to_v7),
    7: ("subnets: every node of an older shot stays at the top level", _v7_to_v8),
    8: ("brick objects (none in older files)", _v8_to_v9),
    9: ("sand, snow and mud bodies (none in older files)", _v9_to_v10),
    10: ("gas domains keep the Warp engine for older shots", _v10_to_v11),
    11: ("final render settings (defaults for older files)", _v11_to_v12),
    12: ("scene composition and brick store frames (none in older files)", _v12_to_v13),
    13: ("motion blur off, AgX on sRGB for older files", _v13_to_v14),
    14: ("water bodies for the liquid solver (none in older files)", _v14_to_v15),
    15: ("adaptive sampling, time limit and clamping off for older files", _v15_to_v16),
    16: ("object settings at their defaults (none stored in older files)", _v16_to_v17),
    17: ("cloth solver per contact group off for older files (the scene-wide setting stays)", _v17_to_v18),
    18: ("lighting: older files keep the viewport studio (nothing stored)", _v18_to_v19),
    19: ("unified cloth solver off for older files (their Fast groups stay on VBD)", _v19_to_v20),
    20: ("character keys become frame channels (same playback)", _v20_to_v21),
    21: ("matched points between bodies (none in older files)", _v21_to_v22),
    22: ("where placed library assets came from (none in older files)", _v22_to_v23),
    23: ("sand, water and smoke pass through each other in older files", _v23_to_v24),
    24: ("weather: clouds, rain, snow, wet ground (none in older files)", _v24_to_v25),
    25: ("simulated muscle, fat and skin (no character of an older file has it)", _v25_to_v26),
    26: ("glare and energy effects (none in older files)", _v26_to_v27),
    27: ("character animation layers and live in-betweens (none in older files)", _v27_to_v28),
    28: ("buckles hanging on cloth keep the solver of older files (VBD)", _v28_to_v29),
    29: ("value and material nodes (none in older files)", _v29_to_v30),
    30: ("force objects: wind, vortex, magnet, push... (none in older files)", _v30_to_v31),
    31: ("the sea in older files is simulated in the Water's box, as saved", _v31_to_v32),
    32: ("cameras and render options at their defaults, object settings renders used to ignore are cleared", _v32_to_v33),
    33: ("sand in older files lies as it was saved", _v33_to_v34),
    34: ("taps, hoses and drains for water (none in older files)", _v34_to_v35),
    35: ("objects with names and looks, shapes that collide, cloth stiffness (none in older files); the floor stays on", _v35_to_v36),
    36: ("lines that characters say, and hairstyles (none in older files)", _v36_to_v37),
    37: ("a night sky, and moves from here to there (none in older files)", _v37_to_v38),
    38: ("nothing is attached or grouped: older files only noted it", _v38_to_v39),
    39: ("characters' ready outfits (none in older files)", _v39_to_v40),
    40: ("modifiers on every channel, look at and follow path, sounds on the timeline (none in older files)", _v40_to_v41),
    41: ("painted snow and ground, and sand that pours (none in older files)", _v41_to_v42),
    **{v: ("nothing: the number was never used", lambda d: d) for v in range(42, 44)},
    44: ("patterns, gels, flaps and portals on lamps, and blockers (none in older files)", _v44_to_v45),
    45: ("saved views (none in older files)", _views),
    46: ("rigid bodies, breakables, hair and smoke each run on their one solver (the old engines are gone)", _v46_to_v47),
    **{v: ("nothing: the number was never used", lambda d: d) for v in range(47, 50)},
    50: ("characters' plate armor (none in older files)", _v50_to_v51),
    51: ("the old particle fluid becomes Water", _v51_to_v52),
    52: ("nothing: the number was never used", lambda d: d),
    53: ("characters are drawn as their mesh and their skin follows the skeleton (no splat skin, no older skin and fat simulation)", _v53_to_v54),
}


def header(app_version: str) -> dict:
    return {"name": FORMAT_NAME, "version": FORMAT_VERSION, "app": app_version}


def file_version(data: dict) -> int:
    f = data.get("format")
    if f is None:
        return 0
    if not isinstance(f, dict) or f.get("name") != FORMAT_NAME:
        raise FormatError(f"not an Orrun FX scene (format {f!r})")
    v = f.get("version")
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise FormatError(f"scene format version must be a whole number, got {v!r}")
    return v


def migrate(data: dict) -> tuple[dict, list[str]]:
    """Bring a scene dict up to FORMAT_VERSION. Returns (new dict, what was done); never changes ``data``."""
    if not isinstance(data, dict):
        raise FormatError("a scene file holds a JSON object")
    v = file_version(data)
    if v > FORMAT_VERSION:
        app = (data.get("format") or {}).get("app", "a newer build")
        raise FormatError(f"this scene was saved by Orrun FX {app} (scene format {v}); this build reads up to "
                          f"format {FORMAT_VERSION}. Update Orrun FX to open it")
    if v == FORMAT_VERSION:
        return data, []
    out = copy.deepcopy(data)
    done = []
    while v < FORMAT_VERSION:
        what, step = MIGRATIONS[v]
        out = step(out)
        done.append(f"format {v} → {v + 1}: {what}")
        v += 1
    out["format"] = {**(out.get("format") or {}), "name": FORMAT_NAME, "version": FORMAT_VERSION}
    return out, done
