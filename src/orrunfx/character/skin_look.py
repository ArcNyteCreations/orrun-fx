# SPDX-License-Identifier: GPL-3.0-or-later
"""How a character made in the creator is drawn with its skin (docs/characters/SKIN.md): what ``character_view.gather`` puts
beside its mesh as ``look``. The live view reads ``rgb``; a render asks for ``posed`` and ``material``."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import skin_recipe as R
from .skin_nodes import Worn, worn

TIER_MM = {"background": 2.0, "crowd": 3.0, "far": 4.0}  # the finest skin a character of a lesser tier is given
NOT_OURS = "skin nodes dress characters made in the creator; an imported body has its file's skin"
FILE = "skin.json"  # in a published package: the skin it wears where no node says otherwise


class SkinLook:
    """One character's skin. Small and picklable (a frame may cross to another process): the bakes are found by name."""

    def __init__(self, package: str, on: Worn):
        self.package, self.on = str(package), on
        self.world: np.ndarray | None = None  # this frame's joints (J, 4, 4), for the eyes

    def made_from(self) -> tuple:
        """What ``rgb`` depends on."""
        return self.package, os.stat(self.package).st_mtime_ns, self._key()

    @property
    def points(self) -> int:
        """How many points the body has that ``rgb`` colours."""
        return _wearable(self.package, os.stat(self.package).st_mtime_ns)

    @property
    def rgb(self) -> np.ndarray:
        # one colour a vertex is too coarse for what Definition adds: it would only be speckle
        skin = replace(self.on.skin, surface={**self.on.skin.surface, "definition": 0.0})
        return _colours(*self.made_from(), skin)

    def _key(self) -> str:
        s = {**R.SURFACE, **self.on.skin.surface}
        return f"{self.on.skin.key(self.on.extra)}:{s['scatter']}"

    @staticmethod
    def live(triangles: np.ndarray) -> np.ndarray:
        return triangles

    def posed(self, points, shell_map, hidden=None) -> tuple:
        """(the skin's store, the shell that carries it to ``points``). ``hidden``: (P,) points under clothes, whose skin is left out. Bakes what isn't baked yet."""
        from .skin_body import body

        b = body(self.package, self.on.detail_mm)
        return b.store(self.on.skin, self.on.seed, self.on.extra), b.posed_shell(np.asarray(points, np.float64), shell_map, hidden)

    def eyes(self) -> tuple[Any, list[np.ndarray]]:
        """(the eyeball's store, where each eye is); no places when the joints aren't known."""
        from .skin_body import body
        from .skin_eyes import ball

        return ball(self.on.skin.eyes), [] if self.world is None else body(self.package, self.on.detail_mm).eyes(self.world)

    def material(self) -> dict:
        """The renderer's settings: ``skin`` (SkinParams) and ``bsdf`` (Principled), as keywords."""
        s = {**R.SURFACE, **self.on.skin.surface}
        tone = self.on.skin.base("tone")
        sk = R.layer_skin(tone) if tone is not None else R.SO.Skin()
        skin = {k: float(getattr(sk, k)) for k in R.SO.NAMES}
        skin["pigment"] = 1.0 if any(y.kind == "pigment" for y in self.on.skin.layers) else 0.0
        film = float(s["film"])
        return {"skin": skin, "bsdf": {
            "roughness": float(s["roughness"]), "ior": float(s["ior"]), "specular_ior_level": float(s["specular"]),
            "specular_tint": tuple(map(float, s["specular_tint"])), "anisotropy": float(np.clip(s["anisotropic"], 0, 0.99)),
            "coat_weight": float(s["coat"]), "coat_roughness": float(s["coat_roughness"]), "coat_ior": float(s["coat_ior"]),
            "coat_tint": tuple(map(float, s["coat_tint"])), "sheen_weight": float(s["sheen"]),
            "sheen_roughness": float(s["sheen_roughness"]), "sheen_tint": tuple(map(float, s["sheen_tint"])),
            **({"thin_film_weight": 1.0, "thin_film_thickness": film * 1e-3, "thin_film_ior": float(s["film_ior"])} if film > 0 else {})}}  # fmt: skip


_last: dict[tuple, np.ndarray] = {}


def _colours(package: str, stamp: int, key: str, skin: R.Skin) -> np.ndarray:
    from .skin_body import vertex_colours

    k = (package, stamp, key)
    if k not in _last:
        while len(_last) >= 64:
            _last.pop(next(iter(_last)), None)
        _last[k] = vertex_colours(package, skin)
    return _last[k]


@lru_cache(maxsize=64)
def _kept(file: str, _stamp: int) -> R.Skin:
    import json

    return R.Skin.from_json(json.loads(Path(file).read_text(encoding="utf-8")))


@lru_cache(maxsize=64)
def _wearable(package: str, _stamp: int) -> int:
    from .core.package import read_character

    from .skin_body import is_creator_body

    ch = read_character(package)
    return len(ch.body.points) if is_creator_body(ch) else 0


def wearable(package: str | Path) -> bool:
    """Whether skin nodes can dress this body."""
    return _wearable(str(package), os.stat(package).st_mtime_ns) > 0


class NotOurs(ValueError):
    """The body has a look of its own."""


def kept(package: str | Path) -> R.Skin | None:
    """The skin a package was published with."""
    f = Path(package).parent / FILE
    return _kept(str(f), f.stat().st_mtime_ns) if package and f.is_file() else None


def write(package: str | Path, skin: R.Skin) -> Path:
    """Keeps a skin beside a package's root layer (masks stay behind: they belong to a graph)."""
    import json

    out = Path(package).parent / FILE
    out.write_text(json.dumps(skin.to_json(), indent=1), encoding="utf-8")
    return out


def looks(engine) -> dict[str, SkinLook | Exception]:
    """Every character of the scene that wears a skin: by its Character Skin node, or else by its package."""
    scene, sim = engine.scene, engine.sim
    chars = {c.name: getattr(c, "package", "") for c in getattr(scene, "characters", None) or []}
    tiers = {c.name: getattr(c, "tier", "hero") for c in getattr(scene, "characters", None) or []}
    if not chars:
        return {}
    fps = float(scene.settings.fps)
    frame = float(sim.time) * fps if sim is not None else 0.0
    found = worn(getattr(scene, "graph", None), list(chars), round(frame, 6), fps)
    out: dict[str, SkinLook | Exception] = {}
    for name, package in chars.items():
        on = found.get(name)
        if isinstance(on, Exception):
            out[name] = on
            continue
        try:
            if on is None:
                own = kept(package)
                if own is None:
                    continue
                on = Worn(own)
            if not package or not wearable(package):
                raise NotOurs(NOT_OURS)
            out[name] = SkinLook(package, replace(on, detail_mm=max(on.detail_mm, TIER_MM.get(tiers[name], 0.0))))
        except (OSError, ValueError, KeyError) as e:
            out[name] = e
    return out
