# SPDX-License-Identifier: GPL-3.0-or-later
"""The layer stack on brick samples, evaluated by paint.slang's ``ps_stack``.

The stack is splatchar's (``splatchar.paint.layers``: fill and paint layers, blend modes, mask stacks, smart
materials, same JSON), compiled here into fixed 32-float instructions. ``evaluate_reference`` runs splatchar's own
numpy ``evaluate`` on the same samples: the GPU path is checked against it (tests/paint).

Brick paint adds to the stack:

- channels ``metal`` (bare metal 0..1), ``anisotropy`` (OpenPBR specular_roughness_anisotropy) and ``tangent``
  (the anisotropic highlight's direction). A layer that sets ``specular`` and not ``metal`` gets a metal fill that
  follows it (1 at specular 1, 0 at 0.5 and below): the older smart materials mark metal by their specular.
- mask kinds ``strokes`` (brush dabs, resolution free, so they survive a re-bake), ``feature`` (a named feature of
  Edit mode: ``hull.+z``, ``hull.+z|hull.-y``, ``hull.+x+y+z``, a part), ``projection`` (where a projected image
  lands) and the ``projection`` fill source (its colour).
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .surface import BAKES, NB0

INS = 32
CHANNELS = ("albedo", "roughness", "specular", "metal", "normal", "anisotropy", "tangent", "emission", "height",
            "opacity", "coat")
WIDTH = {"albedo": 3, "normal": 3, "tangent": 3, "emission": 3}
SLOT = {"albedo": 0, "roughness": 3, "specular": 4, "metal": 5, "normal": 6, "anisotropy": 9, "tangent": 10,
        "emission": 13, "height": 16, "opacity": 17, "coat": 18}
CH = 19
DEPTH = 4  # paint.slang DEPTH: folders inside folders
BLEND = ("normal", "multiply", "add", "subtract", "screen", "overlay", "detail")
MASK_OP = ("multiply", "add", "subtract", "max", "min", "replace")
PATTERNS = ("linear", "turned", "milled", "weld")
CPU_SOURCES = ("triplanar", "planar", "cylindrical", "text", "tex")  # paint.fills, paint.textures: read on the CPU
PROFILES = ("noise", "periodic")


class StackError(ValueError):
    """A stack this path can't evaluate (the message says what and why)."""


@dataclass
class Folder:
    """A group of layers (Substance's folder): its children are composited over what lies below, then the result
    is mixed back over it by the folder's opacity times its masks."""

    name: str = "Folder"
    enabled: bool = True
    opacity: float = 1.0
    masks: list = field(default_factory=list)  # splatchar Masks
    children: list = field(default_factory=list)  # Layers and Folders, bottom first
    meta: dict = field(default_factory=dict)
    kind: str = "folder"


def flat_layers(items: list) -> list:
    """Every layer in a tree of layers and folders, bottom first."""
    out = []
    for it in items:
        out += flat_layers(it.children) if isinstance(it, Folder) else [it]
    return out


def with_metal(layers: list) -> list:
    """Copies of ``layers`` where a fill that sets specular but not metal also sets metal from it (folders too)."""
    out = []
    for ly in layers:
        if isinstance(ly, Folder):
            out.append(dataclasses.replace(ly, children=with_metal(ly.children)))
            continue
        ly = copy.copy(ly)
        if ly.kind == "fill" and "specular" in ly.channels and "metal" not in ly.channels:
            sp = ly.channels["specular"]
            m = None
            if "value" in sp:
                m = {"value": float(np.clip((_one(sp["value"]) - 0.5) * 2.0, 0.0, 1.0))}
            elif "noise" in sp:
                m = {"noise": sp["noise"], "lo": float(np.clip((_one(sp.get("lo", 0.0)) - 0.5) * 2, 0, 1)),
                     "hi": float(np.clip((_one(sp.get("hi", 1.0)) - 0.5) * 2, 0, 1))}
            if m is not None:
                ly.channels = {**ly.channels, "metal": m}
        out.append(ly)
    return out


def _one(v) -> float:
    """A one-number channel's amount from a source that may give three (a texture node's range)."""
    return float(np.ravel(v)[0])


def _octaves(radius: float, scale: float, octaves: int) -> int:
    if radius <= 0:
        return int(octaves)
    keep = int(np.floor(np.log2(max(scale / (3.0 * radius), 1.0)))) + 1
    return max(1, min(int(octaves), keep))


def _fade(radius: float, scale: float) -> float:
    return (scale / (3.0 * radius)) ** 2 if radius > 0 and scale < 3.0 * radius else 1.0


def _v3(x, default=0.0) -> list:
    a = np.asarray(x if x is not None else default, np.float64).ravel()
    return [float(a[0])] * 3 if a.size == 1 else [float(v) for v in a[:3]]


DATA_ALIGN = 256  # paint.slang DATA_ALIGN


class Compiled:
    """A stack as instructions (``code``, (k, 32) float32) and the per-sample arrays they read (``data``)."""

    def __init__(self, samples, layers: list, features=None, projections=None, strokes=None, fills=None,
                 filters=None, fresh=None):
        self.s = samples
        self.filters = filters  # (filter layer, below, push) -> channel -> values (paint.replay keeps what it reads)
        self.strokes = strokes  # paint layer -> (painted, alpha) per sample (paint.strokes.rasterise), or None
        self.fills = fills  # (channel, source spec) -> (values, alpha) for the CPU fill sources (paint.fills)
        self.rows: list[list[float]] = []
        self.data: list[np.ndarray] = []
        self.size = 0
        self.fresh: list = [] if fresh is None else fresh  # samples whose kept masks this cook has cleared
        self.extra: list[np.ndarray] = []  # bake slots past the four SDF bakes (parts, curved faces)
        self.want: set[str] = set()
        self.features = features  # name -> feature mask spec (paint.features), resolved by the caller
        self.projections = projections or {}  # id(spec) -> (n, 4) rgba per sample
        self.radius = samples.median_radius
        base = samples.base()
        self.base = base
        self._row([5, self._put(np.concatenate([np.asarray(base[c], np.float32).reshape(len(samples), -1)
                                                for c in CHANNELS], 1))])
        self._emit(with_metal(layers), 0)

    def _emit(self, items: list, depth: int) -> None:
        for ly in items:
            if not ly.enabled or ly.opacity <= 0:
                continue
            if isinstance(ly, Folder):
                if depth >= DEPTH:
                    raise StackError(f"folders go at most {DEPTH} deep")
                if not ly.children:
                    continue
                self._row([6])
                self._emit(ly.children, depth + 1)
                self._row([1, float(ly.opacity)])
                self._masks(ly.masks)
                self._row([7])
                continue
            got = self._filter(ly) if ly.kind == "filter" else None
            self._row([1, float(ly.opacity)])
            self._masks(ly.masks)
            if got is not None:
                for ch, v in got.items():
                    self._row([4, CHANNELS.index(ch), BLEND.index("normal"), self._put(v), v.shape[1], -1.0])
            elif ly.kind == "fill":
                for ch, spec in ly.channels.items():
                    self._fill(ch, spec, ly.blend_mode(ch))
            else:
                if "strokes" in ly.meta and not ly.painted:
                    if self.strokes is None:
                        raise StackError("a paint layer's strokes need the field's samples (a Field Paint node)")
                    kept: list = []

                    def below(kept=kept):  # what lies under the layer, when a stroke asks
                        if not kept:
                            kept.append(self.run())
                        return kept[0]

                    ly.painted, ly.alpha = self.strokes(ly, below)
                for ch, vals in ly.painted.items():
                    self._check_channel(ch)
                    v = np.asarray(vals, np.float64).reshape(len(self.s), -1)
                    a = ly.alpha.get(ch)
                    self._row([4, CHANNELS.index(ch), BLEND.index(ly.blend_mode(ch)), self._put(v), v.shape[1],
                               self._put(np.asarray(a, np.float64)) if a is not None else -1.0])

    def _filter(self, ly) -> dict[str, np.ndarray]:
        """What filter layer ``ly`` makes of the picture under it."""
        from . import filters as F

        spec = ly.spec
        now = self.run()
        n = len(self.s)
        below = {c: np.asarray(now[c]).reshape(n, -1) for c in spec["channels"]}
        if spec["op"] not in F.SPATIAL:
            got = {c: F.point(spec, v) for c, v in below.items()}
        elif self.filters is not None:
            got = self.filters(ly, below, lambda: self._push(spec))
        else:
            got = over_all(self.s, spec, below, None, lambda: self._push(spec))
        return {c: F.settle(c, v) for c, v in got.items()}

    def _push(self, spec: dict) -> np.ndarray:
        """A warp's push at every sample, each axis -1 to 1."""
        noise = {"scale": float(spec["scale"]), "octaves": int(spec["octaves"])}
        calls = Calls(self)
        off = [calls.run(self.s, "height", {"noise": {**noise, "seed": int(spec["seed"]) + 13 * k}, "lo": 0.0, "hi": 1.0})
               for k in range(3)]
        return np.clip(2.0 * np.stack(off, 1) - 1.0, -1.0, 1.0)

    def _masks(self, masks: list) -> None:
        on = [m for m in masks if m.enabled]
        last = max((i for i, m in enumerate(on) if m.kind == "filter"), default=-1)
        if last >= 0:  # what comes before a filter is worked out on its own, filtered, and starts the mask
            self._row([2, 0, MASK_OP.index("replace"), 0.0, 1.0, 0.0, 0.0, 1.0, self._put(self._filtered(on[: last + 1]))])
        for m in on[last + 1:]:
            self._mask(m)

    def _filtered(self, masks: list) -> np.ndarray:
        """The value of masks that end in a filter, per sample. No brush stroke changes them, so a cook of only some
        tiles reads what the last whole one made."""
        import json

        from . import filters as F
        from .textures import Moved

        s = self.s
        moved = isinstance(s, Moved)  # inside a warped texture: the surface's own, read where the warp points
        while isinstance(s, Moved):
            s = s._s
        rows = getattr(s, "index", None)
        W = s if rows is None else s.whole
        key = json.dumps([[m.kind, m.params, m.op, m.lo, m.hi, m.contrast, m.invert, m.opacity] for m in masks],
                         sort_keys=True, default=str)
        if rows is None and s not in self.fresh:
            s.filtered.clear()  # a whole cook: an image may have changed on disk
            self.fresh.append(s)
        if key not in W.filtered:
            if rows is not None:
                raise F.NeedsWhole
            sub = Compiled(s, _flat(masks[:-1]), self.features, self.projections, self.strokes, self.fills,
                           None, self.fresh)
            v = np.clip(sub.run()["height"], 0.0, 1.0)[:, None]
            f = masks[-1]
            spec = F.check(f.params, mask=True)
            out = F.spatial(s, spec, v, None, lambda: sub._push(spec)) if spec["op"] in F.SPATIAL else F.point(spec, v)
            out = np.clip(out[:, 0], 0.0, 1.0)
            out = np.clip((out - f.lo) / max(f.hi - f.lo, 1e-9), 0.0, 1.0)
            out = 1.0 - out if f.invert else out
            W.filtered[key] = (v[:, 0] + f.opacity * (out - v[:, 0])).astype(np.float32)
        got = W.filtered[key]
        if moved:
            return F.read(W, got[:, None], self.s.positions, self.s.normals)[:, 0]
        return got if rows is None else got[rows]

    # -- building ------------------------------------------------------------------------------------------------
    def _row(self, vals: list) -> None:
        if len(vals) > INS:
            raise StackError("an instruction longer than 32 floats")
        self.rows.append([float(v) for v in vals] + [0.0] * (INS - len(vals)))

    def _put(self, a: np.ndarray) -> int:
        """Append a per-sample array; its offset in units of DATA_ALIGN floats (offsets travel as float32, exact
        below 2^24 units: 4G floats)."""
        a = np.asarray(a, np.float32).ravel()
        pad = -len(a) % DATA_ALIGN
        off = self.size // DATA_ALIGN
        self.data.append(np.concatenate([a, np.zeros(pad, np.float32)]) if pad else a)
        self.size += len(a) + pad
        if self.size >= (1 << 31) - 1:  # the shader indexes with int
            raise StackError("the stack's per-sample data is too big (more than 2G floats)")
        return off

    def _slot(self, a: np.ndarray) -> int:
        self.extra.append(np.asarray(a, np.float64))
        return NB0 + len(self.extra) - 1

    @staticmethod
    def _check_channel(ch: str) -> None:
        if ch not in CHANNELS:
            raise StackError(f"channel {ch!r} isn't painted on bricks (use {', '.join(CHANNELS)})")

    def _mask(self, mk) -> None:
        head = [2, 0, MASK_OP.index(mk.op), mk.lo, mk.hi, mk.contrast, 1.0 if mk.invert else 0.0, mk.opacity]
        p, k = mk.params, mk.kind
        if k == "constant" and p.get("group") == "start":
            return self._row([8])
        if k == "constant" and p.get("group") == "end":
            return self._row([9, MASK_OP.index(mk.op), 1.0 if mk.invert else 0.0, mk.opacity])
        if k == "paint":
            if mk.values is None:
                q = [0.0]
                head[1] = 1
            else:
                v = np.asarray(mk.values, np.float64).ravel()
                if len(v) != len(self.s):  # values belong to one sampling: use strokes on bricks
                    raise StackError(f"paint mask has {len(v)} values for {len(self.s)} samples; "
                                     "paint with strokes instead")
                q = [self._put(v)]
        elif k == "constant":
            head[1], q = 1, [float(p.get("value", 1.0))]
        elif k == "curvature":
            self.want.add("curvature")
            head[1], q = 2, [("convex", "concave", "both", "signed").index(p.get("side", "convex"))]
        elif k == "ao":
            self.want.add("ao")
            head[1], q = 3, [1.0 if p.get("occluded", True) else 0.0]
        elif k in ("cavity", "thickness"):
            self.want.add(k)
            head[1], q = 4, [BAKES.index(k)]
        elif k == "bake":
            name = p.get("name")
            if name not in BAKES:
                raise StackError(f"bake {name!r}: brick samples have {', '.join(BAKES)}")
            self.want.add(name)
            head[1], q = 4, [BAKES.index(name)]
        elif k == "noise":
            scale = float(p.get("scale", 0.05))
            head[1] = 6
            q = [scale, _octaves(self.radius, scale, int(p.get("octaves", 4))), float(p.get("roughness", 0.5)),
                 int(p.get("seed", 0)), _fade(self.radius, scale)]
        elif k == "height":
            axis = np.asarray(p.get("axis", (0, 0, 1)), np.float64)
            axis = axis / max(np.linalg.norm(axis), 1e-12)
            lo, hi = self.s.heights(axis)
            head[1], q = 7, [*axis, float(p.get("start", lo)), float(p.get("end", hi))]
        elif k == "facing":
            d = np.asarray(p.get("direction", (0, 0, 1)), np.float64)
            d = d / max(np.linalg.norm(d), 1e-12)
            head[1], q = 8, [*d, float(p.get("power", 1.0))]
        elif k == "region":
            head[1] = 9
            if "radius" in p:
                q = [*_v3(p["center"]), float(p["radius"]), 0, 0, 0, float(p.get("falloff", 0.0)), 0.0]
            else:
                q = [*_v3(p["min"]), *_v3(p["max"]), 0.0, float(p.get("falloff", 0.0)), 1.0]
        elif k == "strokes":
            from splatchar.paint.layers import stroke_coverage

            cov = self.s.coverage(p.get("dabs", [])) if hasattr(self.s, "coverage") else \
                stroke_coverage(self.s.positions, p.get("dabs", []))
            q = [self._put(cov)]
        elif k == "feature":
            if self.features is None:
                raise StackError("feature masks need the field's named features (a Field Paint node's input)")
            spec = self.features(p)
            head[1] = 12
            if "slot" in spec:  # a part or curved face: membership baked per sample
                spec = dict(spec)
                spec["q"] = [*spec["q"][:2], self._slot(spec.pop("slot")), *spec["q"][3:]]
            q = spec["q"]
        elif k == "projection":
            rgba = self.projections.get(_pkey(p))
            if rgba is None:
                raise StackError("a projection mask without its image (paint_project_image makes both)")
            q = [self._put(rgba[:, 3])]
        elif k == "flood":
            if self.features is None:
                raise StackError("a flood mask needs the field (a Field Paint node's input)")
            head[1], q = 0, [self._put(self.features({"flood": p})["values"])]
        elif k == "texture":
            from .textures import luma

            v, a = self._texture("albedo", p["source"])
            head[1], q = 0, [self._put(luma(v) * (a if a is not None else 1.0))]
        elif k == "part":
            raise StackError("part masks on bricks: use a feature mask with the part's name")
        else:  # udim: bricks have no UVs
            raise StackError(f"{k} masks need UVs; bricks have none (project an image instead)")
        self._row([*head, *q] if len(head) == 8 else head)

    def _fill(self, ch: str, spec: dict, mode: str) -> None:
        self._check_channel(ch)
        head = [3, CHANNELS.index(ch), BLEND.index(mode)]
        if "value" in spec:
            v = np.asarray(spec["value"], np.float64).ravel()
            self._row([*head, 0, *([float(v[0])] * 3 if v.size == 1 else list(v[:3]))])
        elif "noise" in spec:
            p = spec["noise"]
            scale = float(p.get("scale", 0.05))
            self._row([*head, 1, scale, _octaves(self.radius, scale, int(p.get("octaves", 4))),
                       float(p.get("roughness", 0.5)), int(p.get("seed", 0)), _fade(self.radius, scale),
                       *_v3(spec.get("lo", 0.0)), *_v3(spec.get("hi", 1.0))])
        elif "bump" in spec:
            if ch != "normal":
                raise StackError("bump is a normal-channel source")
            p = spec["bump"]
            scale = max(float(p.get("scale", 0.01)), 3.0 * self.radius)
            self._row([*head, 2, scale, _octaves(self.radius, scale, int(p.get("octaves", 3))),
                       float(p.get("strength", 0.3)), int(p.get("seed", 0))])
        elif "grooves" in spec:
            from splatchar.paint.noise import groove_spec

            s = groove_spec(spec["grooves"])
            g = [PATTERNS.index(s["pattern"]), PROFILES.index(s["profile"]), *s["axis"], *s["feed"], *s["centre"],
                 s["radius"], s["pitch"], s["streak"], s["jitter"], s["seed"]]
            self._row([*head, 3, *g, _fade(self.radius, s["pitch"]), float(spec.get("strength", 0.1)),
                       *_v3(spec.get("lo", 0.0)), *_v3(spec.get("hi", 1.0)), s["bands"], s["band"],
                       _fade(self.radius, s["pitch"] * s["band"])])
        elif "projection" in spec:
            rgba = self.projections.get(_pkey(spec["projection"]))
            if rgba is None:
                raise StackError("a projection fill without its image")
            from splatchar.paint.colors import srgb_to_acescg

            col = srgb_to_acescg(rgba[:, :3]) if ch == "albedo" else rgba[:, :1].repeat(3, 1)
            self._row([4, CHANNELS.index(ch), BLEND.index(mode), self._put(col), 3, -1.0])
        elif any(k in spec for k in CPU_SOURCES):
            if self.fills is None and "tex" not in spec:
                raise StackError("image fills need the field's samples (a Field Paint node)")
            v, a = self._texture(ch, spec) if "tex" in spec else self.fills(ch, spec)  # ty: ignore[not-callable]
            v = np.asarray(v, np.float64).reshape(len(self.s), -1)
            if v.shape[1] == 3 and WIDTH.get(ch, 1) == 1:
                v = v[:, :1]
            self._row([4, CHANNELS.index(ch), BLEND.index(mode), self._put(v), v.shape[1],
                       self._put(np.asarray(a, np.float64)) if a is not None else -1.0])
        else:
            raise StackError(f"channel {ch!r}: {sorted(spec)} isn't a source brick paint has (value, noise, bump, "
                             f"grooves, projection, {', '.join(CPU_SOURCES)})")

    def _texture(self, ch: str, spec: dict):
        from .textures import evaluate as tex

        try:
            return tex(self.s, ch, spec, Calls(self))
        except (KeyError, TypeError) as e:
            raise StackError(f"a texture's settings: {e!r}") from None

    # -- running -------------------------------------------------------------------------------------------------
    def run(self) -> dict[str, np.ndarray]:
        s = self.s
        n = len(s)
        g = s.gpu
        nb = NB0 + len(self.extra)
        bk = np.zeros((n, nb), np.float32)
        if self.want:
            for name, v in s.bakes(sorted(self.want)).items():
                bk[:, BAKES.index(name)] = v
        for j, a in enumerate(self.extra):
            bk[:, NB0 + j] = a
        smp = np.zeros((max(n, 1), 8), np.float32)
        smp[:n, :3] = s.positions
        smp[:n, 4:7] = s.normals
        code = np.asarray(self.rows, np.float32)
        data = np.concatenate(self.data) if self.data else np.zeros(1, np.float32)
        out = g.buffer(nbytes=4 * CH * max(n, 1))
        if n:
            g.run("ps_stack", n, None, [g.buffer(smp), g.buffer(bk), g.buffer(code), g.buffer(data), out],
                  [len(code), nb])
        o = g.read(out, np.float32, (n, CH)).astype(np.float64)
        return {c: (o[:, SLOT[c]:SLOT[c] + 3] if WIDTH.get(c, 1) == 3 else o[:, SLOT[c]]) for c in CHANNELS}


def _flat(masks: list) -> list:
    """Layers whose height is what ``masks`` come to."""
    from splatchar.paint.layers import Layer

    return [Layer(channels={"height": {"value": v}}, blend={"height": "normal"}, masks=m) for v, m in ((0.0, []), (1.0, masks))]


def over_all(W, spec: dict, below: dict, rows, push) -> dict[str, np.ndarray]:
    """A blur, sharpen or warp of channels ``below`` (channel -> (n, w) on all samples ``W``), on ``rows``."""
    from .filters import spatial

    v = np.concatenate([np.asarray(x, np.float64) for x in below.values()], 1)
    got, out, k = spatial(W, spec, v, rows, push), {}, 0
    for c, x in below.items():
        out[c] = got[:, k:k + x.shape[1]]
        k += x.shape[1]
    return out


class Calls:
    """What a texture graph (paint.textures) asks of the stack it sits in: its plain sources, masks and images."""

    def __init__(self, c: Compiled):
        self.c = c

    def _stack(self, samples, layers: list, ch: str) -> np.ndarray:
        c = self.c
        sub = Compiled(samples, layers, c.features, c.projections, c.strokes, c.fills, c.filters, c.fresh)
        return sub.run()[ch]

    def run(self, samples, ch: str, spec: dict) -> np.ndarray:
        """A plain source laid flat on channel ``ch``."""
        from splatchar.paint.layers import Layer

        return self._stack(samples, [Layer(channels={ch: spec}, blend={ch: "normal"})], ch)

    def masks(self, samples, masks: list) -> np.ndarray:
        from splatchar.paint.layers import Mask

        from .generators import expand_masks

        return self._stack(samples, _flat([Mask(**m) for m in expand_masks(masks)]), "height")

    def project(self, spec: dict) -> np.ndarray:
        rgba = self.c.projections.get(_pkey(spec))
        if rgba is None:
            raise StackError("a projected image without its samples")
        return rgba

    @staticmethod
    def colour(ch: str, rgba: np.ndarray) -> np.ndarray:
        from splatchar.paint.colors import srgb_to_acescg

        return srgb_to_acescg(rgba[:, :3]) if ch == "albedo" else rgba[:, :1].repeat(3, 1)

    def fill(self, samples, ch: str, spec: dict):
        if self.c.fills is None:
            raise StackError("image fills need the field's samples (a Field Paint node)")
        return self.c.fills(ch, spec, samples)


def _pkey(p: dict) -> str:
    import json

    return json.dumps({k: p[k] for k in sorted(p) if k != "rgba"}, sort_keys=True, default=str)


def evaluate(samples, layers: list, features=None, projections=None, strokes=None, fills=None,
             filters=None) -> dict[str, np.ndarray]:
    """The stack's channels per sample, on the GPU (``layers``: Layers and Folders, bottom first)."""
    return Compiled(samples, layers, features, projections, strokes, fills, filters).run()


def evaluate_reference(samples, layers: list) -> dict[str, np.ndarray]:
    """splatchar's numpy ``evaluate`` on the same samples (bakes from the same SDF bakes): the GPU's reference.
    Folders: the children evaluated over what lies below, mixed back by the folder's opacity x its masks."""
    from splatchar.paint.layers import evaluate as np_evaluate
    from splatchar.paint.layers import mask_stack

    sc = reference_scene(samples)
    every = flat_layers(layers)
    folders = _folders(layers)
    need = {m.kind if m.kind != "bake" else m.params.get("name") for ly in every + folders for m in ly.masks}
    for b in BAKES:
        if b in need:
            sc.bakes[b] = samples.bakes([b])[b]

    def run(base: dict, items: list) -> dict:
        cur, seg = base, []

        def flush(cur):
            if not seg:
                return cur
            sc.base, sc.layers = cur, list(seg)
            seg.clear()
            return np_evaluate(sc)

        for it in with_metal(items):
            if not isinstance(it, Folder):
                seg.append(it)
                continue
            if not it.enabled or it.opacity <= 0 or not it.children:
                continue
            cur = flush(cur)
            inner = run(cur, it.children)
            m = mask_stack(sc, [mk for mk in it.masks if mk.enabled])
            w = it.opacity * (np.ones(len(samples)) if m is None else np.asarray(m, np.float64))
            out = {}
            for c, v in cur.items():
                v, iv = np.asarray(v, np.float64), np.asarray(inner[c], np.float64)
                ww = w[:, None] if v.ndim == 2 else w
                o = v + ww * (iv - v)
                if c in ("normal", "tangent"):
                    o = o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
                out[c] = o
            cur = out
        return flush(cur)

    return run({k: np.asarray(v, np.float64).copy() for k, v in sc.base.items()}, layers)


def _folders(items: list) -> list:
    out = []
    for it in items:
        if isinstance(it, Folder):
            out += [it, *_folders(it.children)]
    return out


def reference_scene(samples):
    """A splatchar PaintScene of the samples: surfels whose frame is paint.slang's (normal, helper-axis tangent),
    radius = the texel footprint, base = the tiles."""
    from splatchar.paint.texels import matrix_to_quat

    from splatchar.paint.scene import PaintScene

    n = samples.normals
    hp = np.where(np.abs(n[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t = np.cross(hp, n)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
    R = np.stack([t, b, n], 2)
    q = matrix_to_quat(R) if len(R) else np.zeros((0, 4))
    r = samples.radius
    sc = PaintScene(samples.positions.copy(), q, np.stack([r, r, 0.01 * r], 1), np.ones(len(r)))
    sc.base = {k: np.asarray(v, np.float64).copy() for k, v in samples.base().items()}
    return sc
