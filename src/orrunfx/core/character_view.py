# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewports draw for characters: the posed mesh and the posed surfels of each one.

Gathered on the worker thread into each frame's snapshot, so the viewports only draw arrays.
Two sources, the same shape for both:

- a **character** object (``scene.characters``, the shared character core): its solver gives the
  skin (``skin`` / ``skin_faces``) and the surfels (``surfels``) at the current frame;
- a **character package** imported as a body (``mesh_collider`` with a USD ``source``): its collision
  mesh, posed with UsdSkel at the nearest authored time code. It has no surfels.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .limits import index32

# Each entry: {"mesh": {"points": (P,3) f4, "triangles": (T,3) i4} | None,
#              "surfels": core.splatstore.SplatStore | None, "source": "core" | "package"}
# An imported body with its file's textures also has "look" (character.body_look.BodyLook), and a character wearing a skin
# (character.skin_look.SkinLook); a look with moving wrinkles gets the "face" ({shape: 0 to 1}) and "wrinkles" (settings) that crease it; "look_error" says why one could not be drawn.
# One that wears a ready outfit has "outfit" (its pieces as cloth_view's entries) and "hidden" ((P,) points under it), or
# "outfit_error" (why it can't wear it). Armor (character.armory) is drawn the same way and is in "outfit" too; "armor_error".
# A person with hair, brows or lashes has "hair" (character.hairdo.HairPose).


def triangulate_faces(counts, indices) -> np.ndarray:
    """Fan-triangulate polygons given as face vertex counts and a flat index list."""
    counts = np.asarray(counts, int)
    indices = np.asarray(indices, int)
    tris = []
    start = 0
    for n in counts:
        f = indices[start:start + n]
        tris.extend((f[0], f[k], f[k + 1]) for k in range(1, n - 1))
        start += n
    return index32(tris, "character triangles").reshape(-1, 3)


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (float32). ``np.bincount`` per axis (about twice as fast as ``np.add.at``)."""
    p = np.asarray(points, np.float64)
    t = np.asarray(tris, np.intp)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    idx = t.ravel()
    fn3 = np.repeat(fn, 3, axis=0)  # each face's normal once per corner, in idx order
    n = np.stack([np.bincount(idx, fn3[:, k], minlength=len(p)) for k in range(3)], axis=1)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(length, 1e-12)).astype(np.float32)


@lru_cache(maxsize=8)
def _package_body(source: str, prim: str, start: float | None):
    from ..scene.usd_character import read_body

    return read_body(source, prim, start)


def _add_look(entry: dict, package: str) -> None:
    from ..character import body_look

    try:
        look = body_look.find(package, entry["mesh"]["triangles"])
    except (OSError, ValueError, KeyError) as e:
        entry["look_error"] = str(e)
        return
    if look is not None:
        entry["look"] = look


def _add_creases(entry: dict, c, t: float) -> None:
    """The face shapes that crease the character's skin at ``t`` seconds, for a look with moving wrinkles."""
    from ..character import face as F

    if getattr(entry.get("look"), "creases", False) and F.plays(c) and (face := F.find(c.package)) is not None:
        w = F.weights_at(c, face, t)
        entry["face"] = {n: float(x) for n, x in zip(face.names, w, strict=True) if x > 0.0}
        entry["wrinkles"] = c.wrinkles


def _dress(entry: dict, name: str, solver) -> None:
    """The outfit's and the armor's pieces as cloth (``entry["outfit"]``, drawn with the scene's cloth), and what of the body lies under it
    taken out of the drawing: it can't come through a sleeve then."""
    if not hasattr(solver, "outfit"):
        return
    from ..character.armory import dressed

    for what in ("outfit", "armor"):
        if why := getattr(solver, f"{what}_error")(name):
            entry[f"{what}_error"] = why
    outfit, armor = solver.outfit(name), solver.armor(name)
    if outfit is None and armor is None:
        return
    entry["outfit"], hidden = dressed(name, outfit, armor)
    if entry["mesh"] is not None and hidden is not None:
        entry["hidden"] = hidden
        tris, look = entry["mesh"]["triangles"], entry.get("look")
        entry["mesh"]["triangles"] = shown_triangles(tris if look is None else look.live(tris), hidden)


def outfits(characters: dict[str, dict]) -> dict[str, dict]:
    """Every character's ready outfit, as ``cloth_view.gather``'s entries."""
    return {k: v for c in characters.values() for k, v in (c.get("outfit") or {}).items()}


def shown_triangles(tris: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """The triangles with a point that isn't hidden; the same array each frame (the viewports keep what they made of it)."""
    key = (tris.shape, hash(tris.tobytes()), hash(hidden.tobytes()))
    if key not in _SHOWN:
        if len(_SHOWN) > 16:
            _SHOWN.clear()
        _SHOWN[key] = tris[~hidden[tris].all(1)]
    return _SHOWN[key]


_SHOWN: dict = {}


def _skins(engine) -> dict:
    """The skins the scene's characters wear (character.skin_look.looks); none when that fails as a whole."""
    from ..character.skin_look import NotOurs, looks

    try:
        return {k: v for k, v in looks(engine).items() if not isinstance(v, NotOurs)}
    except Exception:  # noqa: BLE001 - a view never fails for a skin
        return {}


def _wear(entry: dict, skin, joints=None) -> None:
    if skin is None:
        return
    try:
        if isinstance(skin, Exception):
            raise skin
        if len(skin.rgb) != len(entry["mesh"]["points"]):
            raise ValueError("its skin has other points than its body")
        skin.world = joints
        entry["look"] = skin
    except Exception as e:  # noqa: BLE001 - drawn plain, and the render's notes say why
        entry["look_error"] = str(e)


def gather(engine) -> dict[str, dict]:
    """Posed character geometry at the engine's current time. Never raises: a character that cannot be
    read is left out (its import already told the user why)."""
    scene = engine.scene
    sim = engine.sim
    t = float(sim.time) if sim is not None else 0.0
    out: dict[str, dict] = {}
    solver = sim.solvers.get("character") if sim is not None else None
    previews = getattr(engine, "character_preview", None) or {}
    skins = _skins(engine)
    for c in getattr(scene, "characters", []) or []:
        entry = {"mesh": None, "surfels": None, "source": "core"}
        if c.name in previews:  # a creator slider being dragged: the grown skeleton's preview, drawn at once
            entry["mesh"] = previews[c.name]
            entry["source"] = "preview"
            _wear(entry, skins.get(c.name))
            out[c.name] = entry
            continue
        if solver is not None:
            try:
                pts, _ = solver.skin(c.name)
                faces = solver.skin_faces(c.name)
                if faces is not None:
                    entry["mesh"] = {"points": np.asarray(pts, np.float32),
                                     "triangles": triangulate_faces(*faces)}  # fmt: skip
                    if c.name in skins:
                        _wear(entry, skins[c.name], solver.joints(c.name))
                    else:
                        _add_look(entry, getattr(c, "package", ""))
                        _add_creases(entry, c, t)
            except Exception:  # noqa: BLE001 - a character that fails to pose draws nothing
                pass
            try:
                _dress(entry, c.name, solver)
            except Exception:  # noqa: BLE001 - an outfit that can't be posed isn't drawn
                pass
            try:
                entry["hair"] = solver.hair(c.name) if hasattr(solver, "hair") else None
            except Exception:  # noqa: BLE001 - hair that can't be posed isn't drawn
                pass
            try:  # the compact store (32 bytes a splat): the GL viewport decodes its records on the GPU
                entry["surfels"] = solver.splat_store(c.name) if hasattr(solver, "splat_store") else None
            except Exception:  # noqa: BLE001
                pass
        out[c.name] = entry
    for m in scene.mesh_colliders:
        if not m.source:
            continue
        try:
            body = _package_body(m.source, m.prim, m.start)
        except Exception:  # noqa: BLE001
            continue
        k = int(np.clip(np.searchsorted(body.times, max(0.0, t - m.hold), side="right") - 1, 0, len(body.times) - 1))
        pts = (body.frames[k] + np.asarray(m.position, float)).astype(np.float32)
        out[m.name] = {"mesh": {"points": pts, "triangles": index32(body.triangles, "body triangles")}, "surfels": None,
                       "source": "package"}  # fmt: skip
    return out


def surfel_arrays(store) -> dict[str, np.ndarray]:
    """A SplatStore's splats decoded for drawing on the CPU (the viewport without OpenGL): ``centres``,
    ``normals`` (each splat's local z), ``radii`` (mean of its two disc axes) and ``albedo``, float32."""
    parts = [b.unpack() for b in store.blocks()]
    if not parts:
        z = np.zeros((0, 3), np.float32)
        return {"centres": z, "normals": z, "radii": np.zeros(0, np.float32), "albedo": z}
    u = {k: np.concatenate([p[k] for p in parts]) for k in ("center", "scale", "rot", "color")}
    w, x, y, z = u["rot"].T
    normals = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)
    return {"centres": u["center"], "normals": normals.astype(np.float32),
            "radii": u["scale"][:, :2].mean(axis=1), "albedo": u["color"]}


def bounds(characters: dict[str, dict]) -> tuple[np.ndarray, np.ndarray] | None:
    pts = [c["mesh"]["points"] for c in characters.values() if c.get("mesh")]
    pts += [b.points() for c in characters.values() if c.get("surfels") for b in c["surfels"].blocks()]
    pts = [p for p in pts if len(p)]
    if not pts:
        return None
    allp = np.concatenate(pts)
    return allp.min(0), allp.max(0)


def shows(mode: str) -> tuple[tuple[str, ...], ...]:
    """The views a show mode splits the viewport into, each a tuple of what it draws."""
    return {"mesh": (("mesh",),), "surfels": (("surfels",),), "compare": (("mesh",), ("surfels",))}[mode]
