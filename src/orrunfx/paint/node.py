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

MAX_LAYERS = 64
MAX_STACK_CHARS = 2_000_000


def parse(text) -> list:
    """The node's stack (JSON list of splatchar layer dicts) as Layer objects; ValueError says what is wrong."""
    from splatchar.paint.layers import layer_from_dict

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
    if len(data) > MAX_LAYERS:
        raise ValueError(f"at most {MAX_LAYERS} paint layers")
    out = []
    for i, d in enumerate(data):
        if not isinstance(d, dict):
            raise ValueError(f"layer {i}: a layer is a dict (name, channels, masks, ...)")
        if d.get("kind", "fill") != "fill":
            raise ValueError(f"layer {i}: brick paint layers are fill layers (strokes are a 'strokes' mask)")
        try:
            ly = layer_from_dict(d)
        except (TypeError, ValueError, KeyError) as e:
            raise ValueError(f"layer {i}: {e}") from None
        _check(ly, i)
        out.append(ly)
    return out


SOURCES = ("value", "noise", "bump", "grooves", "projection")
BRICK_MASKS = ("paint", "constant", "curvature", "ao", "cavity", "thickness", "bake", "noise", "height", "facing",
               "region", "strokes", "feature", "projection")


def _check(ly, i: int) -> None:
    """What brick paint can evaluate (the rest is refused here, before any GPU work)."""
    from .stack import CHANNELS

    for ch, spec in ly.channels.items():
        if ch not in CHANNELS:
            raise ValueError(f"layer {i}: channel {ch!r} isn't painted on bricks (use {', '.join(CHANNELS)})")
        if not isinstance(spec, dict) or not any(k in spec for k in SOURCES):
            raise ValueError(f"layer {i}: channel {ch!r} needs a source ({', '.join(SOURCES)})")
        if "bump" in spec and ch != "normal":
            raise ValueError(f"layer {i}: bump is a normal-channel source")
        if "grooves" in spec:
            from splatchar.paint.noise import groove_spec

            if not isinstance(spec["grooves"], dict):
                raise ValueError(f"layer {i}: grooves is a dict (pattern, axis, pitch, ...)")
            try:
                groove_spec(spec["grooves"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"layer {i}: grooves: {e}") from None
    for m in ly.masks:
        if m.kind not in BRICK_MASKS:
            raise ValueError(f"layer {i}: {m.kind} masks aren't on bricks (bricks have no UVs; parts are feature "
                             "masks with the part's name)")


def instances_of(field, resolution: int):
    """The stores to paint and their 3x4 matrices: an import's parts as they are placed, else the field baked
    into bricks (``resolution`` cells along its longest side) with a tile layout from its mesh. Also the
    import's StoreShape (to keep its exact meshes), or None."""
    from ..core.import_nodes import store_instances, textured_parts
    from ..unified.bricks import BrickStore
    from .surface import ensure_layout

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
    ensure_layout(st, field)
    return [(st, np.eye(3, 4))]


def projections_of(samples, layers: list) -> dict:
    """rgba per sample of every projected image in the stack (paint.slang ``ps_project``)."""
    from .stack import _pkey

    out = {}
    for ly in layers:
        specs = [s["projection"] for s in ly.channels.values() if "projection" in s]
        specs += [m.params for m in ly.masks if m.kind == "projection"]
        for p in specs:
            k = _pkey(p)
            if k not in out:
                out[k] = samples.project(p)
    return out


def paint_field(field, layers: list, resolution: int = 256):
    """The painted store of ``field`` (a FieldModel): one store, or an assembly of the import's painted parts
    placed as before."""
    from ..unified.bricks import BrickStore
    from .features import resolver
    from .stack import evaluate
    from .surface import BrickSamples

    inst = instances_of(field, resolution)
    s = BrickSamples(inst)
    cell = min(float(st.cell) for st, _ in inst)
    ch = evaluate(s, layers, resolver(field, s.positions, cell), projections_of(s, layers))
    stores = s.write(ch)
    if len(stores) == 1 and np.allclose(inst[0][1], np.eye(3, 4)):
        return stores[0]
    asm = BrickStore(np.zeros(3), cell, dense_top=False, name="painted")
    for st, (_, m) in zip(stores, inst, strict=True):
        asm.instance(st, np.asarray(m, np.float64).reshape(1, 3, 4))
    return asm


def content_key(field, stack: str, resolution: int) -> str:
    h = hashlib.sha256()
    h.update(field.key().encode() if callable(getattr(field, "key", None)) else str(field.key).encode())
    h.update(json.dumps(json.loads(stack or "[]"), sort_keys=True).encode())
    h.update(str(int(resolution)).encode())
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
