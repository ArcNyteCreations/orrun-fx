# SPDX-License-Identifier: GPL-3.0-or-later
"""Painting a field (P1): ``paint_field`` evaluates a layer stack on a field's brick tiles and returns the painted
store; the Field Paint node (``field_paint``) wraps it. The stack is data in the node (splatchar's layer JSON), so
every cook re-evaluates it on whatever comes in: a bigger hull upstream gets the same paint, named-feature masks
re-resolve, strokes are dab lists in world space (no per-texel arrays to lose)."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

MAX_LAYERS = 256  # layers and folders, all depths
MAX_STACK_CHARS = 20_000_000  # paint layers keep their strokes (a Sculpt Layer's limit)


def parse(text) -> list:
    """The node's stack (JSON list, bottom first) as Layer and Folder objects; ValueError says what is wrong.

    Items: fill layers (splatchar's layer dicts), ``{"kind": "paint", ..., "strokes": [...]}`` (paint.strokes)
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
    from splatchar.paint.layers import Mask, layer_from_dict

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
            body = {k: v for k, v in d.items() if k not in ("strokes", "frames", "kind", "masks")}
            try:
                ly = layer_from_dict({**body, "kind": "paint", "masks": masks})
            except (TypeError, ValueError, KeyError) as e:
                raise ValueError(f"layer {at}: {e}") from None
            ly.meta = {**ly.meta, "strokes": st, "frames": d.get("frames", "")}
            for m in ly.masks:
                _check_mask(m, at)
            out.append(ly)
            continue
        if kind != "fill":
            raise ValueError(f"layer {at}: kind is fill, paint or folder")
        try:
            ly = layer_from_dict({**d, "masks": masks})
        except (TypeError, ValueError, KeyError) as e:
            raise ValueError(f"layer {at}: {e}") from None
        _check(ly, at)
        out.append(ly)
    return out


SOURCES = ("value", "noise", "bump", "grooves", "projection", "triplanar", "planar", "cylindrical", "text")
BRICK_MASKS = ("paint", "constant", "curvature", "ao", "cavity", "thickness", "bake", "noise", "height", "facing",
               "region", "strokes", "feature", "projection")


def _check_mask(m, i) -> None:
    if m.kind not in BRICK_MASKS:
        raise ValueError(f"layer {i}: {m.kind} masks aren't on bricks (bricks have no UVs; parts are feature "
                         "masks with the part's name)")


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
        if "text" in spec and (not isinstance(spec["text"], dict) or not str(spec["text"].get("text", ""))):
            raise ValueError(f"layer {i}: a text fill needs its text")
        if "grooves" in spec:
            from splatchar.paint.noise import groove_spec

            if not isinstance(spec["grooves"], dict):
                raise ValueError(f"layer {i}: grooves is a dict (pattern, axis, pitch, ...)")
            try:
                groove_spec(spec["grooves"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"layer {i}: grooves: {e}") from None
    for m in ly.masks:
        _check_mask(m, i)


DETAILS = (8, 16, 32)  # texels a tile side the Field Paint node can paint at (``detail``)
TEXEL_BUDGET = 16_000_000  # auto detail stays under this many texels
_SAMPLES: list = []  # (key, BrickSamples): the last fields painted, so a new stroke skips the surface and bakes
_KEEP = 2


def instances_of(field, resolution: int, r: int | None = None):
    """The stores to paint and their 3x4 matrices: an import's parts as they are placed, else the field baked
    into bricks (``resolution`` cells along its longest side) with a tile layout (``r`` texels a side) from its
    mesh."""
    from ..core.import_nodes import store_instances, textured_parts
    from ..unified.bricks import BrickStore
    from .surface import DEFAULT_R, ensure_layout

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
    st = BrickStore.from_field(field, ext / int(resolution), name="paint")
    ensure_layout(st, field, int(r) if r else DEFAULT_R)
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

    out = {}
    for ly in _walk(layers):
        specs = [] if isinstance(ly, Folder) else [s["projection"] for s in ly.channels.values() if "projection" in s]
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


def _samples_for(field, resolution: int, detail: int, layers: list):
    """(instances, BrickSamples, cell) of the field at the texel size ``detail`` asks for, kept for the last few
    fields: a new stroke re-cooks the same field, and skips the bake, the surface search and the SDF bakes."""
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
    if inst is None:
        inst = instances_of(field, resolution, r)
        cell = min(float(st.cell) for st, _ in inst)
    hit = (inst, BrickSamples(inst, r=r if parts is not None else None), cell)
    _SAMPLES.insert(0, (key, hit))
    del _SAMPLES[_KEEP:]
    return hit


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
                return d
            return follow(field, stroke.get("anchor"), d)

        return run

    return mapper


def paint_field(field, layers: list, resolution: int = 256, detail: int = 0):
    """The painted store of ``field`` (a FieldModel): one store, or an assembly of the import's painted parts
    placed as before. ``detail``: texels a tile side (0 the store's own, 8, 16, 32, -1 auto)."""
    from ..unified.bricks import BrickStore
    from . import fills as F
    from .features import resolver
    from .stack import evaluate
    from .strokes import rasterise

    inst, s, cell = _samples_for(field, resolution, detail, layers)
    mapper = dab_mapper(field)
    ch = evaluate(s, layers, resolver(field, s.positions, cell), projections_of(s, layers),
                  strokes=lambda ly: rasterise(s, ly.meta.get("strokes", []), mapper(ly.meta.get("frames", ""))),
                  fills=lambda c, spec: F.evaluate(s, c, spec))
    stores = s.write(ch)
    if len(stores) == 1 and np.allclose(inst[0][1], np.eye(3, 4)):
        return stores[0]
    asm = BrickStore(np.zeros(3), cell, dense_top=False, name="painted")
    for st, (_, m) in zip(stores, inst, strict=True):
        asm.instance(st, np.asarray(m, np.float64).reshape(1, 3, 4))
    return asm


def content_key(field, stack: str, resolution: int, detail: int = 0) -> str:
    h = hashlib.sha256()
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
