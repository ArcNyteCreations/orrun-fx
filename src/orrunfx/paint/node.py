# SPDX-License-Identifier: GPL-3.0-or-later
"""Painting a field (P1): ``paint_field`` evaluates a layer stack on a field's brick tiles and returns the painted
store; the Paint Surface node (``field_paint``) wraps it. The stack is data in the node (the paint core's layer JSON), so
every cook re-evaluates it on whatever comes in: a bigger hull upstream gets the same paint, named-feature masks
re-resolve, strokes are dab lists in world space (no per-texel arrays to lose)."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import quick

MAX_LAYERS = 256  # layers and folders, all depths
MAX_STACK_CHARS = 20_000_000  # paint layers keep their strokes (a Sculpt Layer's limit)


def parse(text) -> list:
    """The node's stack (JSON list, bottom first) as Layer and Folder objects; ValueError says what is wrong.

    Items: fill layers (the paint core's layer dicts), ``{"kind": "paint", ..., "strokes": [...]}`` (paint.strokes)
    and ``{"kind": "folder", "name", "opacity", "enabled", "masks", "layers": [...]}``. A mask may be a
    ``generator`` (paint.generators), expanded here."""
    if isinstance(text, str):
        if len(text) > MAX_STACK_CHARS:
            raise ValueError(f"the paint stack is over {MAX_STACK_CHARS} characters")
        try:
            data = json.loads(text or "[]")
        except json.JSONDecodeError as e:
            raise ValueError(f"the paint stack is not JSON: {e}") from None
    else:
        data = text
    if not isinstance(data, list):
        raise ValueError("the paint stack is a list of layers")
    count = [0]
    return _parse_items(data, "", count, 0)


def _parse_items(data: list, where: str, count: list, depth: int) -> list:
    from .core.layers import Mask, layer_from_dict

    from .generators import expand_masks
    from .stack import DEPTH, Folder

    out = []
    for i, d in enumerate(data):
        at = f"{where}{i}"
        count[0] += 1
        if count[0] > MAX_LAYERS:
            raise ValueError(f"at most {MAX_LAYERS} paint layers and folders")
        if not isinstance(d, dict):
            raise ValueError(f"layer {at}: a layer is a dict (name, channels, masks, ...)")
        kind = d.get("kind", "fill")
        try:
            masks = expand_masks(d.get("masks", []))
        except ValueError as e:
            raise ValueError(f"layer {at}: {e}") from None
        if kind == "folder":
            if depth + 1 > DEPTH:
                raise ValueError(f"layer {at}: folders go at most {DEPTH} deep")
            kids = d.get("layers", [])
            if not isinstance(kids, list):
                raise ValueError(f"layer {at}: a folder's layers are a list")
            try:
                fm = [Mask(**m) for m in masks]
            except (TypeError, ValueError) as e:
                raise ValueError(f"layer {at}: mask: {e}") from None
            f = Folder(str(d.get("name", "Folder")), bool(d.get("enabled", True)), float(d.get("opacity", 1.0)), fm,
                       _parse_items(kids, f"{at}.", count, depth + 1), dict(d.get("meta", {})))
            for m in fm:
                _check_mask(m, at)
            out.append(f)
            continue
        if kind == "paint":
            from .strokes import MAX_STROKES, check_stroke

            st = d.get("strokes", [])
            if not isinstance(st, list) or len(st) > MAX_STROKES:
                raise ValueError(f"layer {at}: strokes is a list of at most {MAX_STROKES}")
            for j, s in enumerate(st):
                try:
                    check_stroke(s, j)
                except ValueError as e:
                    raise ValueError(f"layer {at}: {e}") from None
            body = {k: v for k, v in d.items() if k not in ("strokes", "frames", "kind", "masks", "path")}
            try:
                ly = layer_from_dict({**body, "kind": "paint", "masks": masks})
            except (TypeError, ValueError, KeyError) as e:
                raise ValueError(f"layer {at}: {e}") from None
            ly.meta = {**ly.meta, "strokes": st, "frames": d.get("frames", "")}
            for m in ly.masks:
                _check_mask(m, at)
            out.append(ly)
            continue
        if kind == "filter":
            from . import filters as FL

            try:
                spec = FL.check(d.get("filter"))
                fl = FL.Filter(spec, str(d.get("name", "Filter")), bool(d.get("enabled", True)) and bool(spec["channels"]),
                               float(d.get("opacity", 1.0)), [Mask(**m) for m in masks], dict(d.get("meta", {})))
            except (TypeError, ValueError) as e:
                raise ValueError(f"layer {at}: {e}") from None
            for m in fl.masks:
                _check_mask(m, at)
            out.append(fl)
            continue
        if kind != "fill":
            raise ValueError(f"layer {at}: kind is fill, paint, filter or folder")
        try:
            ly = layer_from_dict({**d, "masks": masks})
        except (TypeError, ValueError, KeyError) as e:
            raise ValueError(f"layer {at}: {e}") from None
        _check(ly, at)
        out.append(ly)
    return out


SOURCES = ("value", "noise", "bump", "grooves", "projection", "triplanar", "planar", "cylindrical", "text", "tex")
BRICK_MASKS = ("paint", "constant", "curvature", "ao", "cavity", "thickness", "bake", "noise", "height", "facing",
               "region", "strokes", "feature", "projection", "texture", "flood", "filter")


def _check_mask(m, i) -> None:
    if m.kind not in BRICK_MASKS:
        raise ValueError(f"layer {i}: {m.kind} masks aren't on bricks (bricks have no UVs; parts are feature "
                         "masks with the part's name)")
    if m.kind == "flood":
        q = m.params
        if q.get("by", "angle") not in ("angle", "flat", "connected") or np.asarray(q.get("point", []), np.float64).shape != (3,):
            raise ValueError(f"layer {i}: a flood mask is {{point: [x, y, z], by: angle, flat or connected, angle}}")
    if m.kind == "filter":
        from .filters import check as check_filter

        try:
            check_filter(m.params, mask=True)
        except ValueError as e:
            raise ValueError(f"layer {i}: mask: {e}") from None
    if m.kind == "texture":
        from .textures import check

        try:
            check(m.params.get("source"))
        except ValueError as e:
            raise ValueError(f"layer {i}: mask texture: {e}") from None


def _check(ly, i) -> None:
    """What brick paint can evaluate (the rest is refused here, before any GPU work)."""
    from .stack import CHANNELS

    for ch, spec in ly.channels.items():
        if ch not in CHANNELS:
            raise ValueError(f"layer {i}: channel {ch!r} isn't painted on bricks (use {', '.join(CHANNELS)})")
        if not isinstance(spec, dict) or not any(k in spec for k in SOURCES):
            raise ValueError(f"layer {i}: channel {ch!r} needs a source ({', '.join(SOURCES)})")
        if "bump" in spec and ch != "normal":
            raise ValueError(f"layer {i}: bump is a normal-channel source")
        for k in ("triplanar", "planar", "cylindrical"):
            if k in spec and (not isinstance(spec[k], dict) or not isinstance(spec[k].get("image"), str)):
                raise ValueError(f"layer {i}: {k} needs an image path")
        if "tex" in spec:
            from .textures import check

            try:
                check(spec)
            except ValueError as e:
                raise ValueError(f"layer {i}: {ch}: {e}") from None
        if "text" in spec and (not isinstance(spec["text"], dict) or not str(spec["text"].get("text", ""))):
            raise ValueError(f"layer {i}: a text fill needs its text")
        if "grooves" in spec:
            from .core.noise import groove_spec

            if not isinstance(spec["grooves"], dict):
                raise ValueError(f"layer {i}: grooves is a dict (pattern, axis, pitch, ...)")
            try:
                groove_spec(spec["grooves"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"layer {i}: grooves: {e}") from None
    for m in ly.masks:
        _check_mask(m, i)


DETAILS = (8, 16, 32)  # texels a tile side the Paint Surface node can paint at (``detail``)
TEXEL_BUDGET = 16_000_000  # auto detail stays under this many texels
_SAMPLES: list = []  # (key, BrickSamples): the last fields painted, so a new stroke skips the surface and bakes
_KEEP = 2
_BARE: list = []  # ((field, resolution), its bricks with no tiles, its mesh) of the last fields baked


def instances_of(field, resolution: int, r: int | None = None):
    """The stores to paint and their 3x4 matrices: an import's parts as they are placed, else the field baked
    into bricks (``resolution`` cells along its longest side) with a tile layout (``r`` texels a side) from its
    mesh."""
    from ..core.import_nodes import store_instances, textured_parts
    from ..unified.bricks import BrickStore
    from ..unified.budget import surface_mesh
    from .surface import DEFAULT_R, _copy_store, ensure_layout

    parts = textured_parts(field)
    if parts is not None:
        out = []
        for st, m in parts:
            out += store_instances(st, m)
        return out
    lo, hi = field.bounds()
    ext = float(np.max(np.asarray(hi) - np.asarray(lo)))
    if not ext > 0:
        raise ValueError("the field is empty")
    # the bricks and the mesh are the same at every detail: kept bare, so changing the detail only lays out tiles
    key = (field.key(), int(resolution)) if callable(getattr(field, "key", None)) else None
    had = next((x for x in _BARE if key is not None and x[0] == key), None)
    if had is None:
        bare = BrickStore.from_field(field, ext / int(resolution), name="paint")
        had = (key, bare, surface_mesh(field, bare) if not bare.levels[0].ntiles else None)
        if key is not None:
            _BARE.insert(0, had)
            del _BARE[_KEEP:]
    st = _copy_store(had[1])
    ensure_layout(st, field, int(r) if r else DEFAULT_R, had[2])
    return [(st, np.eye(3, 4))]


def _walk(items: list):
    from .stack import Folder

    for it in items:
        if isinstance(it, Folder):
            yield it
            yield from _walk(it.children)
        else:
            yield it


def projections_of(samples, layers: list) -> dict:
    """rgba per sample of every projected image in the stack (paint.slang ``ps_project``), folders included."""
    from .stack import Folder, _pkey
    from .textures import leaves

    out = {}
    for ly in _walk(layers):
        srcs = [] if isinstance(ly, Folder) else list(ly.channels.values())
        srcs += [m.params["source"] for m in ly.masks if m.kind == "texture"]
        specs = [s["projection"] for src in srcs for s in leaves(src) if "projection" in s]
        specs += [m.params for m in ly.masks if m.kind == "projection"]
        for p in specs:
            k = _pkey(p)
            if k not in out:
                out[k] = samples.project(p)
    return out


def smallest_dab(layers: list) -> float | None:
    """The smallest brush radius any stroke in the stack uses (paint layers and stroke masks), or None."""
    from .stack import Folder
    from .strokes import dabs_of

    rs = []
    for ly in _walk(layers):
        if isinstance(ly, Folder):
            continue
        for s in ly.meta.get("strokes", []) if ly.kind == "paint" else []:
            d = dabs_of(s)
            if len(d):
                rs.append(float(d[:, 3].min()))
        for m in ly.masks:
            if m.kind == "strokes" and m.params.get("dabs"):
                rs.append(float(min(float(x[3]) for x in m.params["dabs"])))
    return min(rs) if rs else None


def detail_r(detail: int, inst_cell: float, ntiles: int, layers: list) -> int | None:
    """Texels a tile side for the node's ``detail``: 0 keeps each store's own (None), 8/16/32 as given, -1 auto
    (the smallest stroke at least 3 texels across, under TEXEL_BUDGET)."""
    from ..unified.bricks import BRICK

    d = int(detail)
    if d == 0:
        return None
    if d in DETAILS:
        return d
    rmin = smallest_dab(layers)
    want = DETAILS[0]
    if rmin is not None:
        for r in DETAILS:
            want = r
            if BRICK * inst_cell / r <= 2.0 * rmin / 3.0:
                break
    while want > DETAILS[0] and ntiles * want * want > TEXEL_BUDGET:
        want //= 2
    return want


def _samples_for(field, resolution: int, detail: int, layers: list, make: bool = True):
    """(instances, BrickSamples, cell) of the field at the texel size ``detail`` asks for, kept for the last few
    fields: a new stroke re-cooks the same field, and skips the bake, the surface search and the SDF bakes. None when
    they are not there and ``make`` is off."""
    from ..core.import_nodes import store_instances, textured_parts
    from .surface import BrickSamples

    parts = textured_parts(field)
    if parts is not None:
        inst = []
        for st, m in parts:
            inst += store_instances(st, m)
        cell = min(float(st.cell) for st, _ in inst)
        ntiles = sum(st.levels[0].ntiles for st, _ in inst)
    else:
        inst = None
        lo, hi = field.bounds()
        ext = float(np.max(np.asarray(hi) - np.asarray(lo)))
        if not ext > 0:
            raise ValueError("the field is empty")
        cell = ext / int(resolution)
        ntiles = int(3 * (int(resolution) / 8) ** 2)  # about a cube's six faces of tiles
    r = detail_r(detail, cell, ntiles, layers)
    fk = field.key() if callable(getattr(field, "key", None)) else f"id{id(field)}"
    key = hashlib.sha256(f"{fk}|{int(resolution)}|{r}".encode()).hexdigest()
    for k, hit in _SAMPLES:
        if k == key:
            return hit
    if not make:
        return None
    if inst is None:
        inst = instances_of(field, resolution, r)
        cell = min(float(st.cell) for st, _ in inst)
    hit = (inst, BrickSamples(inst, r=r if parts is not None else None), cell)
    _SAMPLES.insert(0, (key, hit))
    del _SAMPLES[_KEEP:]
    return hit


REST_CELLS = 256  # bricks' cells along a body for its regions, at rest
_REGIONS: list = []  # (what was asked, the rest pose's samples, 1 where the region is), newest first


def body_region(field, q: dict, p: np.ndarray, keep: int = 8) -> np.ndarray | None:
    """1 where points ``p`` on the posed body ``field`` are in region ``q`` (a flood mask's settings with ``frames``).
    The region is walked on the body at rest, once, so no pose changes it; None when ``field`` is no body."""
    from ..core.sculpt_nodes import _body_field, body_of
    from ..sculpt.body import BodyState, Frames, SculptedBody
    from .surface import BrickSamples

    try:
        body = body_of(field)
    except Exception:  # noqa: BLE001 - not a field the sculpt core knows
        return None
    if body is None:
        return None
    now = body.state
    still = _body_field("rest", SculptedBody(BodyState(now.template, now.lengths, {}, {}), body.layers))
    asked = (still.key(), json.dumps(q, sort_keys=True))
    hit = next((h for h in _REGIONS if h[0] == asked), None)
    if hit is None:
        rest = next((h[1] for h in _REGIONS if h[0][0] == asked[0]), None)
        if rest is None:
            rest = BrickSamples(instances_of(still, REST_CELLS, None))
        state = body_of(still).state
        at = Frames.from_dict(json.loads(q["frames"])).map(state, np.array([q["point"]], np.float64), to_rest=False)[0]
        hit = (asked, rest, rest.flood(at, float(q.get("angle", 30.0)), str(q.get("by", "angle"))))
        _REGIONS.insert(0, hit)
        del _REGIONS[keep:]
    return hit[2][hit[1].nearest(Frames.capture(now, "skin").map(now, np.asarray(p, np.float64), to_rest=True))]


def dab_mapper(field):
    """``(stroke, dabs) -> dabs`` for paint layers on ``field``: a body's rest frames to the pose now, else the
    stroke's anchor to its shape now (paint.anchors)."""
    from .anchors import follow

    body = None
    try:
        from ..core.sculpt_nodes import body_of

        body = body_of(field)
    except Exception:  # noqa: BLE001 - not a field the sculpt core knows
        body = None

    def mapper(layer_frames: str):
        frames = None
        if body is not None and layer_frames:
            from ..sculpt.body import Frames

            frames = Frames.from_dict(json.loads(layer_frames))

        def run(stroke: dict, d: np.ndarray) -> np.ndarray:
            if frames is not None and body is not None:
                d = np.array(d, copy=True)
                d[:, :3] = frames.map(body.state, d[:, :3], to_rest=False)
                return snap(field, d) if stroke.get("snap") else d
            d = follow(field, stroke.get("anchor"), d)
            return snap(field, d) if stroke.get("snap") else d

        return run

    return mapper


def snap(field, d: np.ndarray) -> np.ndarray:
    """Dabs moved onto the surface nearest them (a path's: the curve between two points cuts through a round shape)."""
    try:
        p = np.array(d[:, :3], np.float64)
        for _ in range(8):
            dist, g = np.asarray(field.distance(p), np.float64), np.asarray(field.gradient(p), np.float64)
            p -= dist[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 0.25)
    except (AttributeError, TypeError, NotImplementedError):  # a field that has no distance to ask (an import's store)
        return d
    if not np.isfinite(p).all():
        return d
    d = np.array(d, np.float64, copy=True)
    d[:, :3] = p
    return d


def paint_field(field, layers: list, resolution: int = 256, detail: int = 0, stack=None):
    """The painted store of ``field`` (a FieldModel): one store, or an assembly of the import's painted parts
    placed as before. ``detail``: texels a tile side (0 the store's own, 8, 16, 32, -1 auto). ``stack``: the layers
    as data (the node's JSON list); with it, a stack that differs from the last one on this field only in brush
    strokes repaints only the tiles those strokes reach."""
    images = _stamps(stack) if stack is not None else None
    with quick.alone():
        inst, s, cell = _samples_for(field, resolution, detail, layers)
        return _fine(field, inst, s, layers, cell, stack, images)


def _fine(field, inst: list, s, layers: list, cell: float, stack, images):
    with quick.cooking(s, images, stack):
        return _placed(_cook(field, s, layers, cell, stack, images, _DONE), inst, cell)


def _cook(field, s, layers: list, cell: float, stack, images, done: list) -> list:
    """``paint_field`` on the samples ``s``: the painted stores. ``done``: where the last results are kept."""
    from .fills import read_ahead
    from .filters import NeedsWhole
    from .replay import Replay
    from .stack import flat_layers
    from .surface import TileSamples

    read_ahead(flat_layers(layers))
    stores = None
    replay = None
    if stack is not None:
        # what is kept per layer is of the last cook on these samples: only that one can be brought up to date
        was = next((d for d in done if d[0] is s), None)
        dirty = changed_strokes(was[1], stack) if was is not None and was[2] == images else None
        if was is not None and dirty is not None:
            _move_kept(s, _aligned(was[1], stack))
        replay = Replay(s, stack, images)
        if was is not None and dirty is not None:
            mapper = dab_mapper(field)
            tiles = _with_pickups(s, replay.pending(), s.tiles_near(_reach(dirty, mapper)), mapper, _filter_reach(s, layers))
            if not len(tiles):
                stores = was[3]
            elif len(tiles) <= PARTIAL * len(s.tile_starts()):
                part = TileSamples(s, tiles)
                replay.index = part.index
                try:
                    with quick.to_the_end():
                        stores = s.patch(was[3], tiles, _evaluate(field, part, layers, cell, mapper, replay))
                except NeedsWhole:
                    pass
                replay.index = None
    if stores is None and replay is not None and s.ours() and not reads_past(stack):
        try:
            stores = _in_batches(field, s, layers, cell, dab_mapper(field), replay)
        except NeedsWhole:
            pass
        replay.index = replay.ahead = replay.rows = None
    if stores is None:
        try:
            ch = _evaluate(field, s, layers, cell, dab_mapper(field), replay, quick.breathe)
            stores = s.write(ch) if stack is None else _stored(s, ch)
        except quick.Superseded:
            if replay is not None:
                replay.forget()
            raise
        s.gpu.settle()  # here, not in the next brush stroke
    if stack is not None:
        done.insert(0, (s, stack, images, stores))
        del done[_KEEP:]
    return stores


BATCH = 1 << 19  # texels cooked at a time (every step of a batch may wait for the window's thread: not too small)


def reads_past(d) -> bool:
    """Whether a stack (as data) cannot be cooked a run of texels at a time: a filter that reads past the texel it
    writes, a filtered mask, or a mask or layer that brings its own numbers for all of the object's texels."""
    from .filters import SPATIAL

    if isinstance(d, list):
        return any(reads_past(x) for x in d)
    if not isinstance(d, dict):
        return False
    if d.get("kind") == "filter" and not ("filter" in d and d["filter"].get("op") not in SPATIAL):
        return True
    if d.get("values") is not None or d.get("painted"):
        return True
    return any(reads_past(v) for k, v in d.items() if k != "strokes")


def _in_batches(field, s, layers: list, cell: float, mapper, replay) -> list:
    """The stores of a whole cook, made a run of tiles at a time: a layer costs only the runs it reaches, and no array
    is as long as the object. One batch is encoded on another thread while the next is worked out."""
    from .filters import NeedsWhole
    from .surface import Batches, TileSamples

    first = None  # the tiles of the strokes that move paint: played on those before the batches
    if moving := replay.pending():
        tiles = _with_pickups(s, moving, s.tiles_near(_reach(moving, mapper)), mapper)
        if len(tiles) > PARTIAL * len(s.tile_starts()):
            raise NeedsWhole
        first = TileSamples(s, tiles) if len(tiles) else None  # (they may miss the object)
    s.filtered.clear()  # as a whole cook does: an image may have changed on disk
    s.under.clear()
    where: dict = {}

    def once(frames: str):
        """Where a stroke's dabs lie now: the same for every batch."""
        move = mapper(frames)

        def run(stroke: dict, d: np.ndarray) -> np.ndarray:
            k = (id(stroke), frames, d.tobytes())
            if k not in where:
                where[k] = move(stroke, d)
            return where[k]

        return run

    out = Batches(s)
    s.hold = True
    try:
        if first is not None:
            replay.play_ahead(first.index, lambda: _evaluate(field, first, layers, cell, mapper, replay))
        try:
            _run_batches(field, s, layers, cell, once, replay, out)
        finally:
            s.let_go()
            del _REGIONS[8:]
        replay.collected()
        s.gpu.settle()  # here, not in the next brush stroke
        return out.stores()
    except quick.Superseded:
        replay.forget()  # some layers may be ahead of the picture
        raise
    finally:
        s.let_go()


def _stored(s, ch: dict) -> list:
    """``s.write(ch)``, giving way as it goes."""
    from .surface import Batches

    if not s.ours():
        return s.write(ch)
    out = Batches(s)
    for j, (pt, o) in enumerate(zip(s.parts, s.offsets(), strict=False)):
        r2 = pt.r * pt.r
        step = max(1, BATCH // r2)
        for a in range(0, len(pt.bi), step):
            b = min(a + step, len(pt.bi))
            quick.breathe()
            out.add(j, a, b, {c: x[o + a * r2:o + b * r2] for c, x in ch.items()})
    return out.stores()


def _run_batches(field, s, layers: list, cell: float, once, replay, out) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from .surface import TileSamples

    waiting: list = []
    with ThreadPoolExecutor(2, thread_name_prefix="paint-store") as pool:
        for j, (pt, o) in enumerate(zip(s.parts, s.offsets(), strict=False)):
            r2 = pt.r * pt.r
            step = max(1, BATCH // r2)
            for a in range(0, len(pt.bi), step):
                b = min(a + step, len(pt.bi))
                quick.breathe()
                part = TileSamples(s, slice(o + a * r2, o + b * r2))
                replay.index = part.index
                got = _evaluate(field, part, layers, cell, once, replay)
                waiting.append(pool.submit(out.add, j, a, b, got))
                if len(waiting) > 2:
                    waiting.pop(0).result()
        for w in waiting:
            w.result()


PARTIAL = 0.5  # more of the tiles than this: the whole stack is as quick
_DONE: list = []  # the last results: (samples, stack as data, image stamps, stores), newest first


def _evaluate(field, s, layers: list, cell: float, mapper, replay=None, step=lambda: None) -> dict:
    """The painted channels of the samples ``s``. ``step`` is called between layers."""
    from . import fills as F
    from .anchors import follow
    from .features import resolver
    from .stack import evaluate, over_all
    from .strokes import dab_rows, rasterise

    named = resolver(field, s.positions, cell)
    keep = 8 if replay is None or not isinstance(replay.index, slice) else 1 << 10  # every batch asks for the same ones

    def features(p: dict) -> dict:
        step()
        if "flood" not in p:
            return named(p)
        q = p["flood"]
        if q.get("frames") and (on := body_region(field, q, s.positions, keep)) is not None:
            return {"values": on}
        at = follow(field, q.get("anchor"), np.array([[*map(float, q["point"]), 1.0]]))[0, :3]
        return {"values": s.flood(at, float(q.get("angle", 30.0)), str(q.get("by", "angle")))}

    def filters(ly, below, push):
        step()
        return replay.filter(at[id(ly.meta)], ly.spec, below, push) if replay is not None else over_all(s, ly.spec, below, None, push)

    at = {id(ly.meta): k for k, ly in _paths(layers)} if replay is not None else {}  # (the stack copies layers, not meta)

    def strokes(ly, below):
        step()
        move = mapper(ly.meta.get("frames", ""))
        if replay is None or id(ly.meta) not in at:
            return rasterise(s, ly.meta.get("strokes", []), move, below)
        begin, rest = replay.start(at[id(ly.meta)])
        painted, alpha = rasterise(s, replay.alone(at[id(ly.meta)], rest), move, below, begin)
        replay.join(at[id(ly.meta)], painted, alpha, len(s))
        replay.done(at[id(ly.meta)], painted, alpha)
        return painted, alpha

    try:
        if replay is not None and replay.index is not None:  # a stroke's few tiles: all layers' strokes in one GPU pass
            todo = [(st, mapper(ly.meta.get("frames", ""))) for k, ly in _paths(layers) if ly.kind == "paint" and ly.enabled
                    for st in replay.todo(k)]
            s.cover([r for r in (dab_rows(st, m) for st, m in todo) if r is not None])
        got = evaluate(s, layers, features, projections_of(s, layers), strokes=strokes, filters=filters,
                       fills=lambda c, spec, at=None: F.evaluate(s if at is None else at, c, spec))
        if replay is not None:
            replay.finish()
        return got
    except Exception:
        if replay is not None:
            replay.forget()  # some layers may be ahead of the picture
        raise
    finally:
        s._covered, s._ahead = {}, []


def _paths(layers: list, pre: str = ""):
    from .stack import Folder

    for i, ly in enumerate(layers):
        if isinstance(ly, Folder):
            yield from _paths(ly.children, f"{pre}{i}.")
        elif ly.kind in ("paint", "filter"):
            yield f"{pre}{i}", ly


def _placed(stores: list, inst: list, cell: float):
    from ..unified.bricks import BrickStore

    if len(stores) == 1 and np.allclose(inst[0][1], np.eye(3, 4)):
        return stores[0]
    asm = BrickStore(np.zeros(3), cell, dense_top=False, name="painted")
    for st, (_, m) in zip(stores, inst, strict=True):
        asm.instance(st, np.asarray(m, np.float64).reshape(1, 3, 4))
    return asm


def _stamps(stack) -> list:
    """Every image the stack reads with its time and size: one edited on disk repaints everything."""
    out = []
    for img in sorted(set(_images(stack))):
        try:
            stt = os.stat(img)
            out.append((img, stt.st_mtime_ns, stt.st_size))
        except OSError:
            out.append((img, None, None))
    return out


def changed_strokes(old: list, new: list) -> list | None:
    """The strokes that make stack ``new`` (data, bottom first) differ from ``old``, as (stroke, the layer's frames):
    outside their reach both paint the same. None when more than brush strokes changed (a fill, a mask on a folder)."""
    if old == new:
        return []
    a = 0
    while a < min(len(old), len(new)) and old[a] == new[a]:
        a += 1
    b = 0
    while b < min(len(old), len(new)) - a and old[-1 - b] == new[-1 - b]:
        b += 1
    o, n = old[a:len(old) - b], new[a:len(new) - b]
    out: list = []
    if len(o) == len(n):
        for x, y in zip(o, n, strict=True):
            got = _changed_item(x, y)
            if got is None:
                return None
            out += got
        return out
    for x in o + n:
        if x.get("kind") != "paint":
            return None
        out += [(s, x.get("frames", "")) for s in x.get("strokes", [])]
    return out


def _move_kept(s, places: list[tuple[str, str]]) -> None:
    """What is kept of each layer goes where the layer went; what is kept of one that is gone goes."""
    for name in ("kept", "under"):
        have, now = getattr(s, name), {}
        for was, at in places:
            for k in [k for k in have if k == was or k.startswith(was + ".")]:
                now[at + k[len(was):]] = have.pop(k)
        have.clear()
        have.update(now)


def _aligned(old: list, new: list, a: str = "", b: str = "") -> list[tuple[str, str]]:
    """(where a layer was, where it is now) as ``changed_strokes`` matches the layers of the two stacks; a folder's
    stands for all in it. A layer that is not here has nothing of its own from before."""
    p = 0
    while p < min(len(old), len(new)) and old[p] == new[p]:
        p += 1
    q = 0
    while q < min(len(old), len(new)) - p and old[-1 - q] == new[-1 - q]:
        q += 1
    out = [(f"{a}{i}", f"{b}{i}") for i in range(p)]
    out += [(f"{a}{len(old) - 1 - i}", f"{b}{len(new) - 1 - i}") for i in range(q)]
    if len(old) == len(new):
        for i in range(p, len(old) - q):
            if old[i].get("kind") == new[i].get("kind") == "folder":
                out += _aligned(old[i].get("layers", []), new[i].get("layers", []), f"{a}{i}.", f"{b}{i}.")
            else:
                out.append((f"{a}{i}", f"{b}{i}"))
    return out


def _changed_item(x: dict, y: dict) -> list | None:
    names = ("name", "meta", "path")  # what no texel depends on
    kind = x.get("kind", "fill")
    if kind != y.get("kind", "fill"):
        return None
    inner = {"paint": "strokes", "folder": "layers"}.get(kind)
    rest = [{k: v for k, v in d.items() if k not in (*names, inner)} for d in (x, y)]
    if kind == "folder":
        return changed_strokes(x.get("layers", []), y.get("layers", [])) if rest[0] == rest[1] else None
    if kind != "paint":
        return [] if rest[0] == rest[1] else None
    p, q = x.get("strokes", []), y.get("strokes", [])
    k = 0
    if rest[0] == rest[1]:  # else its opacity or a mask changed: everywhere it is painted
        while k < min(len(p), len(q)) and p[k] == q[k]:
            k += 1
    return [(s, x.get("frames", "")) for s in p[k:]] + [(s, y.get("frames", "")) for s in q[k:]]


def _filter_reach(s, layers: list) -> float:
    """How far a stroke's change can travel through the filter layers of a stack."""
    from .filters import reach

    return sum(reach(ly.spec, 2.0 * s.median_radius) for ly in _walk(layers) if ly.kind == "filter" and ly.enabled)


def _with_pickups(s, strokes: list, tiles: np.ndarray, mapper, far: float = 0.0) -> np.ndarray:
    """``tiles`` and those of every smudge, soften and clone stroke in ``strokes`` (the ones to play again) that meets
    them, over and over: such a stroke carries a change from one end to the other, and is played back on all it reads. ``far``: filters carry it on this much."""
    todo = [set(s.tiles_near(_reach([x], mapper)).tolist()) for x in strokes]
    have = set(s.tiles_within(tiles, far).tolist())
    while have:
        hit = [bool(t & have) for t in todo]
        if not any(hit):
            break
        new = set().union(*(t for t, h in zip(todo, hit, strict=True) if h)) - have
        have |= set(s.tiles_within(np.array(sorted(new), np.int64), far).tolist())
        todo = [t for t, h in zip(todo, hit, strict=True) if not h]
    return np.array(sorted(have), np.int64)


def _reach(strokes: list, mapper) -> np.ndarray:
    """[x, y, z, reach] of every dab of (stroke, frames) pairs where the paint lands now: mirrored, then moved."""
    from .pickup import reach
    from .strokes import placed
    from .surface import REACH

    out = []
    for s, frames in strokes:
        for d, src in placed(s, mapper(frames)):
            if s.get("op"):
                out.append(reach(d, src, s["op"]))
            out.append(np.concatenate([d[:, :3], d[:, 3:4] * REACH], 1))
    return np.concatenate(out) if out else np.zeros((0, 4))


def content_key(field, stack: str, resolution: int, detail: int = 0) -> str:
    from ..unified import bricks

    h = hashlib.sha256(f"bricks{bricks.VERSION}|".encode())  # a store kept from before a format change is made again
    h.update(field.key().encode() if callable(getattr(field, "key", None)) else str(field.key).encode())
    h.update(json.dumps(json.loads(stack or "[]"), sort_keys=True).encode())
    h.update(str(int(resolution)).encode())
    if int(detail):
        h.update(f"detail{int(detail)}".encode())
    for img in sorted(set(_images(json.loads(stack or "[]")))):  # an image edited on disk re-projects
        try:
            stt = os.stat(img)
            h.update(f"{img}:{stt.st_mtime_ns}:{stt.st_size}".encode())
        except OSError:
            h.update(f"{img}:missing".encode())
    return "paint-" + h.hexdigest()[:24]


def _images(v) -> list[str]:
    """Every projection's image path in a stack's JSON."""
    if isinstance(v, dict):
        out = [str(v["image"])] if isinstance(v.get("image"), str) else []
        for x in v.values():
            out += _images(x)
        return out
    if isinstance(v, list):
        return [p for x in v for p in _images(x)]
    return []
