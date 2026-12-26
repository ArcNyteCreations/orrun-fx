# SPDX-License-Identifier: GPL-3.0-or-later
"""A bake's frames as the viewport shows them.

A bake runs in its own process and writes each frame to the scene's cache file (core/cache.py). ``BakedFrames``
reads one back as a :class:`~orrunfx.core.snapshot.Snapshot`, so a baked scene plays and scrubs without
simulating it again. The cache holds rigid bodies, debris, fluid particles, characters, metal sheets and cloth;
``not_kept`` names what a scene simulates that it does not hold."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import character_view, cloth_view
from .cache import STATIC_FRAME, _unflatten, _unflatten_statics, outfit_pieces, read_splats
from .snapshot import VIEW_POINTS, Snapshot


class _Skins:
    """A frame's characters, answering what character_view.gather asks the character solver."""

    def __init__(self, path: Path, frame: dict, faces: dict):
        self.path, self.f, self.faces = path, frame, faces

    def skin(self, name: str):
        return self.f["skins"][name], None

    def skin_faces(self, name: str):
        return self.faces.get(name)

    def splat_store(self, name: str):
        return read_splats(self.path, self.f["frame"], name)


class _Cloth:
    """A frame's cloth, answering what cloth_view.gather asks the cloth solver."""

    def __init__(self, frame: dict, faces: dict):
        self.f, self.faces = frame, faces

    def positions(self, name: str):
        return self.f["cloth"][name]

    def triangles(self, name: str):
        torn = self.f.get("cloth_tris", {}).get(name)
        return self.faces[name] if torn is None else torn


class BakedFrames:
    """The frames a finished (or stopped) bake left in the cache file at ``path``."""

    def __init__(self, path: str | Path):
        from .checkpoint import checkpoints
        from .framecache import open_reader

        self.path = Path(path)
        self._r = open_reader(self.path)
        self.fps = next((float(m["fps"]) for m in reversed(self._r.metas()) if "fps" in m), 24.0)
        numbers = sorted(int(f) for f in self._r.frames() if f != STATIC_FRAME)
        kept = checkpoints(self._r)
        if kept:  # simulating on starts at the last checkpoint, so later frames would mix two runs
            numbers = [f for f in numbers if f <= kept[-1]]
        self.numbers = numbers
        self._have = set(numbers)
        self._statics: tuple[dict, dict, dict, dict, dict] | None = None

    @property
    def last(self) -> int:
        return self.numbers[-1] if self.numbers else 0

    def __contains__(self, frame: int) -> bool:
        return frame in self._have

    def snapshot(self, engine, frame: int) -> Snapshot:
        """Frame ``frame`` for the viewport. Raises KeyError when the bake has no such frame."""
        if frame not in self._have:
            raise KeyError(frame)
        r = self._r
        if self._statics is None:
            st = {n: r.read_array(STATIC_FRAME, n) for n in r.names(STATIC_FRAME)} if STATIC_FRAME in r.frames() else {}
            self._statics = _unflatten_statics(st)
        skin_faces, sheet_faces, cloth_faces, parts, still = self._statics
        f = _unflatten(frame, {n: r.read_array(frame, n) for n in r.names(frame) if not n.startswith(("ckpt/", "splats/"))})
        s = Snapshot(frame, frame / self.fps, bodies=f.get("bodies"))
        if "points" in f:
            p = f["points"]
            s.points_total = len(p)
            s.points = p[:: max(1, -(-len(p) // VIEW_POINTS))].astype(np.float32)
            s.speeds = np.zeros(len(s.points), np.float32)
        if "debris" in f:
            x, rad = f["debris"]
            s.debris, s.debris_size, s.dust = x, float(rad.mean()) if len(rad) else 0.0, f.get("dust")
        s.sheets = {n: (p, f.get("sheet_tris", {}).get(n, sheet_faces[n])) for n, p in f.get("sheets", {}).items() if n in sheet_faces}
        solvers: dict = {}
        if "skins" in f:
            solvers["character"] = _Skins(self.path, f, skin_faces)
        if "cloth" in f:
            solvers["cloth"] = _Cloth(f, cloth_faces)
        there = SimpleNamespace(scene=engine.scene, sim=SimpleNamespace(time=s.time, frame=frame, solvers=solvers))
        s.characters, s.cloth = character_view.gather(there), cloth_view.gather(there)
        for name, x in _worn(engine.scene, f.get("cloth", {}), cloth_faces, parts, still).items():
            if (c := s.characters.get(x["of"])) is not None:
                c.setdefault("outfit", {})[name] = x
                s.cloth[name] = x
        return s


def _worn(scene, points: dict, faces: dict, parts: dict, still: dict) -> dict[str, dict]:
    """What the characters wear ready made in a frame, in its colours now, as the views draw it (``core.cloth_view``)."""
    from ..character import armor as AR
    from ..character.plates import normals

    finish = {f"{c.name}.{n}": p["finish"] for c in scene.characters if c.armor for n, p in AR.settings_of(c.armor)["pieces"].items()}
    out = {}
    for name, looks in outfit_pieces(scene).items():
        if name not in points or name not in parts:
            continue  # put on after the bake
        x, tris = points[name], faces[name]
        of = {what: looks.get(what, looks[""]) for what in parts[name]}
        out[name] = {"points": x, "triangles": tris, "panels": [(what, of[what][0], ids) for what, ids in parts[name].items()],
                     "colours": {what: look[1] for what, look in of.items()}, "kind": "outfit", "of": name.rpartition(".")[0], "simulated": True}  # fmt: skip
        if name in still and name in finish:
            out[name] |= {"kind": "armor", "rest": still[name], "finish": finish[name], "rough": {what: look[2] for what, look in of.items()},
                          "normals": normals(np.asarray(x, float), tris).astype(np.float32)}  # fmt: skip
    return out


def not_kept(scene) -> list[str]:
    """What ``scene`` simulates that a bake does not keep, in plain words."""
    words = {"gas_domains": "smoke and fire", "mpm_bodies": "sand, snow and jelly", "liquid_bodies": "water",
             "hair": "hair", "weathers": "weather"}
    return [w for k, w in words.items() if getattr(scene, k, None)]
