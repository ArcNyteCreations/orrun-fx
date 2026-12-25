# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made models: free (CC0) furniture, household things, tools and animals, fetched from their makers' sites on demand.

``props.json`` lists every one of them: what it is, how large, who made it, its licence, and each file's address, size and
sha256 (``scripts/library_props.py`` writes it). Nothing is downloaded until a model is placed or asked for (:func:`fetch`),
and then it is kept on this computer. What a scene keeps is the item's name, never a path, so it opens on any computer that has
fetched the item.

A model's pictures are packed when it arrives: colour with roughness in its alpha, and the normal map with metal in its alpha,
so a model holds two pictures in memory and not three."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import urllib.parse
from functools import lru_cache
from pathlib import Path
from typing import Any

RESOLUTIONS = ("1k", "2k", "4k")
DETAIL = "2k"
SITES = {"polyhaven": ("Poly Haven", "https://dl.polyhaven.org/file/ph-assets/Models/"), "grab3d": ("Grab3D", "https://grab3d.com/dl/")}
KIND_WORDS = {"seat", "table", "bed", "storage", "container", "kitchen", "food", "light", "fire", "tool", "weapon", "building", "book", "decoration", "boat",
              "animal", "monster"}  # what a thing is, for those who furnish by rule
PACKED = "looks.json"
FORMAT = 1  # of what fetch() leaves on disk
_LOCK = threading.Lock()


class PropError(ValueError):
    """A model that can't be had; the message says why in plain words."""


def folder() -> Path:
    """Where fetched models are kept (``ORRUNFX_PROPS_DIR`` moves it)."""
    from .store import user_root

    return Path(os.environ.get("ORRUNFX_PROPS_DIR") or user_root().parent / "models")


@lru_cache(maxsize=1)
def _catalogue() -> dict:
    return json.loads(Path(__file__).with_name("props.json").read_text(encoding="utf-8"))


def props() -> dict[str, dict]:
    """Every model by its name: ``name``, ``group``, ``what`` (one of KIND_WORDS), ``size`` (width, depth, height in metres as it
    stands, its front towards -y and its foot at 0), ``tags``, ``about``, ``by``, ``page``, ``licence``, ``clips``."""
    return _catalogue()["items"]


def prop(key: str) -> dict:
    try:
        return props()[key]
    except KeyError:
        raise PropError(f"there is no ready-made model called {key!r} (library_search(kind='model') lists them)") from None


def _set(key: str) -> tuple[str, dict]:
    """(name, entry) of the download that holds an item: several items may be parts of one."""
    name = prop(key)["files"]
    return name, _catalogue()["files"][name]


def site_of(key: str) -> str:
    return SITES[_set(key)[1]["site"]][0]


def bytes_of(key: str, res: str = DETAIL) -> int:
    """How much fetching a model takes."""
    return sum(f[2] for f in _files(_set(key)[1], res)[1])


def _files(entry: dict, res: str) -> tuple[str, list]:
    res = "4k" if res == "8k" else res  # (the free materials have 8k; no model does)
    if res not in RESOLUTIONS:
        raise PropError(f"detail is {', '.join(RESOLUTIONS)}")
    have = [r for r in RESOLUTIONS if r in entry["res"]]
    r = res if res in have else have[-1]
    return r, entry["res"][r]


def fetched_as(key: str, res: str) -> str:
    """The detail that asking for ``res`` gives: the largest there is when the model has no ``res``."""
    return _files(_set(key)[1], res)[0]


def _home(key: str, res: str) -> Path:
    name, entry = _set(key)
    return folder() / f"{name}_{_files(entry, res)[0]}"


def here(key: str) -> list[str]:
    """The details of a model that are on this computer."""
    entry = _set(key)[1]
    return [r for r in RESOLUTIONS if r in entry["res"] and _ready(_home(key, r))]


def on_disk() -> set[str]:
    """The fetched downloads by folder name (one look at the disk, for a list of them all)."""
    try:
        return set(os.listdir(folder()))
    except OSError:
        return set()


def _ready(home: Path) -> bool:
    """Whether a download is whole: every file it had when it arrived is there, at its size. (One that isn't is fetched again.)"""
    try:
        d = json.loads((home / PACKED).read_text(encoding="utf-8"))
        return d["format"] == FORMAT and all((home / f).stat().st_size == n for f, n in d["files"].items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _finish(home: Path, looks: dict) -> None:
    files = {p.relative_to(home).as_posix(): p.stat().st_size for p in sorted(home.rglob("*")) if p.is_file() and p.name != PACKED}
    (home / PACKED).write_text(json.dumps({"format": FORMAT, "looks": looks, "files": files}), encoding="utf-8")


def path(key: str, res: str = DETAIL) -> Path | None:
    """The model's file on this computer, or None before it was fetched."""
    home = _home(key, res)
    return home / _files(_set(key)[1], res)[1][0][0] if _ready(home) else None


def missing(graph: dict | None) -> list[tuple[str, str]]:
    """(name, detail) of the models that a scene's node network uses and this computer lacks."""
    nodes = (graph or {}).get("nodes", {}).values()
    want = [(str(n["params"].get("item", "")).strip(), n["params"].get("detail", DETAIL)) for n in nodes if n["type"] == "library_model"]
    if any(n["type"] in ("building", "village_build") and n["params"].get("models") for n in nodes):
        from ..village.kit import MODEL_DETAIL, MODELS

        want += [(k, MODEL_DETAIL) for k in MODELS.values() if k]
    return [(k, r) for k, r in dict.fromkeys(want) if k in props() and path(k, r) is None]


def nearest(key: str, res: str = DETAIL) -> tuple[str, Path] | None:
    """The fetched detail closest to ``res``: a scene shows a coarser model rather than none."""
    have = here(key)
    if not have:
        return None
    at = RESOLUTIONS.index(res)
    r = min(have, key=lambda x: abs(RESOLUTIONS.index(x) - at))
    p = path(key, r)
    return (r, p) if p is not None else None


def fetch(key: str, res: str = DETAIL, progress=None, cancel=None) -> Path:
    """Download a model once and get it ready; returns its file. ``progress(done, total)`` in bytes; ``cancel``: a
    threading.Event. Every file is checked against the list's sha256."""
    from ..components.fetch import DownloadError, download

    have = path(key, res)
    if have is not None:
        return have
    name, entry = _set(key)
    r, files = _files(entry, res)
    base = SITES[entry["site"]][1]
    home, total, before = _home(key, r), sum(f[2] for f in files), 0
    home.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=home.parent))
    try:
        for rel, tail, size, sha in files:
            to = (tmp / rel).resolve()
            if not to.is_relative_to(tmp.resolve()):
                raise PropError(f"the list names a file outside its folder: {rel!r}")
            try:
                download(base + urllib.parse.quote(tail), to, size=size, sha256=sha, cancel=cancel, retries=2,
                         progress=progress and (lambda d, _t, b=before: progress(b + d, total)))
            except DownloadError as e:
                raise PropError(f"could not fetch {prop(key)['name']} from {SITES[entry['site']][0]} (offline?): {e}") from None
            before += size
        _finish(tmp, pack(tmp / files[0][0], tmp, entry.get("looks")))
        with _LOCK:
            if _ready(home):  # another window was quicker
                return home / files[0][0]
            if home.exists():
                shutil.rmtree(home, ignore_errors=True)
            try:
                os.replace(tmp, home)
            except OSError:  # another program of ours put it there in this moment, or has it open
                if not _ready(home):
                    raise PropError(f"{home} is in use by another program: close it and try again") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return home / files[0][0]


# -- pictures ----------------------------------------------------------------------------------------------------------------------
def _json_of(file: Path) -> dict:
    if file.suffix == ".glb":
        with open(file, "rb") as f:
            head = f.read(20)
            return json.loads(f.read(int.from_bytes(head[12:16], "little")))
    return json.loads(file.read_text(encoding="utf-8"))


def pack(file: Path, into: Path, extra: dict | None = None) -> dict[str, dict]:
    """{material: how it looks} of a glTF model, its pictures written beside it two a material. ``extra`` ({material: ...}, of
    ``props.json``) has what the file leaves out: ``alpha``, the picture that says where it is see-through ("bright": where its colour
    is dark), ``opacity``, and ``glow`` for a flame, how many times its colour it shines."""
    from ..interchange import read

    g, doc = _json_of(file), read(file)
    out: dict[str, dict] = {}
    for i, (raw, m) in enumerate(zip(g.get("materials", ()), doc.materials, strict=False)):
        ext = raw.get("extensions", {})
        of = lambda name, key, d, ext=ext: float(ext.get(f"KHR_materials_{name}", {}).get(key, d))  # noqa: E731
        d: dict[str, Any] = {"colour": list(m.colour), "metallic": m.metallic, "roughness": m.roughness, "opacity": m.opacity, "emission": list(m.emission),
             "transmission": of("transmission", "transmissionFactor", 0.0), "ior": of("ior", "ior", 1.5), "specular": 0.5 * of("specular", "specularFactor", 1.0),
             "coat": of("clearcoat", "clearcoatFactor", 0.0), "coat_roughness": of("clearcoat", "clearcoatRoughnessFactor", 0.0),
             "normal": float(raw.get("normalTexture", {}).get("scale", 1.0)), "alpha": {"MASK": "cut", "BLEND": "clear"}.get(raw.get("alphaMode", ""), "")}  # fmt: skip
        ims = {k: _image(v) for k, v in m.images.items()}
        colour, mr, normal = ims.get("colour"), ims.get("metal_rough"), ims.get("normal")
        more = (extra or {}).get(m.name, {})
        if "opacity" in more:
            d["opacity"] *= more["opacity"]
        if "alpha" in more and colour is not None:
            colour = _with_alpha(colour, (colour, None) if more["alpha"] == "bright" else (_read(into / f"{more['alpha']}.jpg"), 0))
        if more.get("glow"):
            d["emission"], d["glows"] = [more["glow"]] * 3, True
        see_through = bool(d["alpha"]) and colour is not None and colour.hasAlphaChannel()
        d["pictures"] = {}

        def keep(kind: str, rgb, alpha, i=i, d=d) -> None:
            _with_alpha(rgb, alpha).save(str(into / f"{i}_{kind}.png"), "PNG", 60)  # (quick: a picture is written once)
            d["pictures"][kind] = f"{i}_{kind}.png"

        # colour + roughness, normal + metal; a colour picture whose own alpha counts leaves roughness a picture of its own
        if see_through:
            keep("clear", colour, None)
            if mr is not None:
                keep("rough", mr, None)
        elif colour is not None:
            keep("colour", colour, (mr, 1) if mr is not None else None)
        elif mr is not None:
            keep("rough", mr, None)
        if normal is not None:
            keep("normal", normal, (mr, 2) if mr is not None else None)
        elif mr is not None and "rough" not in d["pictures"]:
            keep("rough", mr, None)
        d["packed"] = ["rough"] * (mr is not None and "colour" in d["pictures"]) + ["metal"] * (mr is not None and normal is not None)
        if "emission" in ims:
            keep("emission", ims["emission"], None)
        out[m.name] = d
    return out


def _image(im):
    from ..interchange.images import data_of

    return _picture(data_of(im), im.name)


def _read(file: Path):
    return _picture(file.read_bytes(), file.name)


def _picture(data: bytes, name: str):
    from PySide6.QtGui import QImage

    q = QImage.fromData(data)
    if q.isNull():
        raise PropError(f"the picture {name!r} can't be read")
    return q


def _with_alpha(rgb, alpha):
    """``rgb`` with channel ``alpha[1]`` of the picture ``alpha[0]`` as its alpha (None: its brightest
    colour); without one, as it is."""
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    if alpha is None:
        return rgb
    im, ch = alpha
    if im.size() != rgb.size():
        im = im.scaled(rgb.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    F = QImage.Format.Format_RGBA8888
    rgb, im = rgb.convertToFormat(F), im.convertToFormat(F)  # (named: their arrays below look into them)
    out, b = (np.frombuffer(x.constBits(), np.uint8, count=x.sizeInBytes()).reshape(x.height(), x.width(), 4) for x in (rgb, im))
    out = out.copy()
    out[..., 3] = b[..., :3].max(-1) if ch is None else b[..., ch]
    return QImage(out.data, out.shape[1], out.shape[0], 4 * out.shape[1], F).copy()


def looks_of(file: Path) -> dict[str, dict]:
    """How each material of a fetched model looks, with its pictures' paths."""
    d = json.loads((file.parent / PACKED).read_text(encoding="utf-8"))["looks"]
    return {k: {**m, "pictures": {n: str(file.parent / p) for n, p in m["pictures"].items()}} for k, m in d.items()}


__all__ = ["DETAIL", "KIND_WORDS", "RESOLUTIONS", "PropError", "bytes_of", "fetch", "fetched_as", "folder", "here", "looks_of", "missing", "nearest", "on_disk", "path", "prop", "props", "site_of"]
