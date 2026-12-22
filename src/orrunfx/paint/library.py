# SPDX-License-Identifier: GPL-3.0-or-later
"""The free material library: Poly Haven and ambientCG, both CC0 (no credit needed, any use).

``search`` reads each site's own list of materials, kept on disk for a week, so it costs one small request and works
offline after that. Nothing else is fetched until a material is picked: ``fetch`` then downloads its maps once and
checks them. What lands in a scene is an ordinary Fill Layer node with an Image node a channel (``commands``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path

from ..components.fetch import Cancelled, DownloadError, download

SOURCES = {"polyhaven": "Poly Haven", "ambientcg": "ambientCG"}
RESOLUTIONS = ("1k", "2k", "4k", "8k")
FRESH = 7 * 86400.0  # seconds a site's list is good for
MAX_BYTES = 2_000_000_000  # a material bigger than this is refused
_POLY = "https://api.polyhaven.com"
_AMBIENT = "https://ambientcg.com/api/v2/full_json"
_HOSTS = ("polyhaven.com", "polyhaven.org", "ambientcg.com", "struffelproductions.com")  # and under them (the last: ambientCG's files)
_MAPS = {"Diffuse": "color", "Rough": "roughness", "Metal": "metalness", "nor_gl": "normalgl", "Displacement": "displacement",
         "diffuse": "color", "rough": "roughness", "metal": "metalness"}
PICTURES = (".png", ".jpg", ".jpeg")


class LibraryError(ValueError):
    """The library can't do this (the message says why)."""


def folder() -> Path:
    return Path(os.environ.get("ORRUNFX_PAINT_LIBRARY") or Path.home() / ".orrunfx" / "paint" / "library")


def _get(url: str, into: Path, size=None, progress=None, cancel=None) -> Path:
    host = urllib.parse.urlparse(url)
    if host.scheme != "https" or not any(host.hostname == h or (host.hostname or "").endswith("." + h) for h in _HOSTS):
        raise LibraryError(f"the library doesn't fetch from {url[:80]!r}")
    try:
        return download(url, into, size=size, progress=progress, cancel=cancel, retries=2)
    except DownloadError as e:
        raise LibraryError(f"could not fetch it (offline?): {e}") from None


def _json(url: str):
    with tempfile.TemporaryDirectory() as tmp:
        f = _get(url, Path(tmp) / "answer.json")
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            raise LibraryError(f"{urllib.parse.urlparse(url).hostname} sent something that isn't its list") from None


def _poly_list() -> list[dict]:
    now, out = time.time(), []
    for k, a in _json(f"{_POLY}/assets?type=textures").items():
        if float(a.get("date_published") or 0) > now:
            continue  # announced, not out yet
        d = a.get("dimensions") or [1000.0]
        out.append({"id": k, "name": a.get("name") or k, "tags": [*(a.get("categories") or []), *(a.get("tags") or [])],
                    "size_m": round(float(d[0]) / 1000.0, 4), "used": int(a.get("download_count") or 0),
                    "picture": a.get("thumbnail_url") or ""})
    return out


def _ambient_list() -> list[dict]:
    out, at, page = [], 0, 250
    while True:
        q = {"type": "Material", "limit": page, "offset": at, "sort": "Popular", "include": "tagData,displayData,dimensionsData,imageData"}
        got = _json(f"{_AMBIENT}?{urllib.parse.urlencode(q)}").get("foundAssets") or []
        for a in got:
            cm = float(a.get("dimensionX") or 0)
            pic = a.get("previewImage") or {}
            out.append({"id": a["assetId"], "name": a.get("displayName") or a["assetId"], "tags": list(a.get("tags") or []),
                        "size_m": round(cm / 100.0, 4) if cm > 0 else 1.0, "used": 1_000_000 - len(out),  # it comes sorted
                        "picture": pic.get("256-PNG") or pic.get("256-JPG-FFFFFF") or ""})
        at += page
        if len(got) < page or at > 20_000:
            return out


def _list(source: str, refresh: bool = False) -> list[dict]:
    """A site's materials; the kept list when it is under a week old, or when the site can't be reached."""
    f = folder() / f"{source}.json"
    old = None
    try:
        old = json.loads(f.read_text(encoding="utf-8"))
        if not refresh and time.time() - f.stat().st_mtime < FRESH:
            return old
    except (OSError, ValueError):
        pass
    try:
        new = _poly_list() if source == "polyhaven" else _ambient_list()
    except (LibraryError, KeyError, TypeError, ValueError, AttributeError) as e:
        if old is not None:
            return old
        raise e if isinstance(e, LibraryError) else LibraryError(f"{SOURCES[source]} changed its list: {e!r}") from None
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_name(f.name + f".{os.getpid()}.part")
    part.write_text(json.dumps(new), encoding="utf-8")
    os.replace(part, f)
    return new


def kept(source: str) -> dict[str, dict]:
    """A site's materials by id from the list kept on this computer, however old ({} when there is none yet)."""
    f = folder() / f"{_check(source)}.json"
    try:
        stamp = (str(f), f.stat().st_mtime_ns)
        if _KEPT.get(source, (None,))[0] != stamp:
            _KEPT[source] = (stamp, {a["id"]: a for a in json.loads(f.read_text(encoding="utf-8"))})
        return _KEPT[source][1]
    except (OSError, ValueError, TypeError, KeyError):
        return {}


_KEPT: dict[str, tuple] = {}  # source: (its file and time, the materials by id)


def _check(source: str) -> str:
    if source not in SOURCES:
        raise LibraryError(f"source is {' or '.join(SOURCES)}")
    return source


def search(words: str = "", source: str = "", limit: int = 40, refresh: bool = False) -> dict:
    """Materials whose name or tags hold every word, the best first: {"found", "materials", "offline": sites that could
    not be reached and have no kept list}."""
    want = [w for w in str(words).lower().replace("_", " ").split() if w]
    hits, away = [], {}
    for s in [_check(source)] if source else SOURCES:
        try:
            items = _list(s, refresh)
        except LibraryError as e:
            away[s] = str(e)
            continue
        ranks = sorted((-a["used"], a["id"]) for a in items)
        place = {k: i / max(len(ranks), 1) for i, (_u, k) in enumerate(ranks)}
        for a in items:
            name, tags = f"{a['name']} {a['id']}".lower().replace("_", " "), " ".join(a["tags"]).lower()
            if all(w in name or w in tags for w in want):
                hits.append((-sum(w in name for w in want), place[a["id"]], a["id"], s, a))
    if away and len(away) == (1 if source else len(SOURCES)):
        raise LibraryError(next(iter(away.values())))
    hits.sort(key=lambda h: h[:4])
    return {"found": len(hits), "offline": away,
            "materials": [{"source": s, "id": k, "name": a["name"], "tags": a["tags"][:12], "size_m": a["size_m"],
                           "picture": a["picture"], "here": here(s, k)} for _n, _p, k, s, a in hits[: max(0, int(limit))]]}


def here(source: str, name: str) -> list[str]:
    """The resolutions of a material that are already downloaded."""
    return [r for r in RESOLUTIONS if (folder() / source / f"{name}_{r}" / "material.json").is_file()]


def picture(source: str, name: str) -> Path | None:
    """A small picture of a material for the browser (kept once fetched), or None."""
    item = next((a for a in _list(_check(source)) if a["id"] == name), None)
    if item is None or not item["picture"]:
        return None
    f = folder() / "pictures" / f"{source}_{hashlib.sha256(name.encode()).hexdigest()[:16]}"
    return f if f.is_file() else _get(item["picture"], f)


def _poly_files(name: str, res: str) -> list[tuple[str, str, int, str]]:
    files = _json(f"{_POLY}/files/{urllib.parse.quote(name, safe='')}")
    out = {}
    for k, word in _MAPS.items():
        by = files.get(k)
        if not isinstance(by, dict) or not by or word in out:
            continue
        have = [r for r in RESOLUTIONS if r in by]
        if not have:
            continue
        r = res if res in have else have[-1]
        f = by[r].get("jpg") or by[r].get("png")
        if f:
            out[word] = (f"{word}{Path(urllib.parse.urlparse(f['url']).path).suffix}", f["url"], int(f["size"]), f.get("md5", ""))
    return list(out.values())


def _ambient_zip(name: str, res: str) -> tuple[str, int | None]:
    q = {"id": name, "include": "downloadData"}
    got = _json(f"{_AMBIENT}?{urllib.parse.urlencode(q)}").get("foundAssets") or []
    zips = got[0]["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"] if got else []
    by = {str(z.get("attribute", "")).upper(): z for z in zips}
    have = [r for r in RESOLUTIONS if f"{r.upper()}-JPG" in by]
    if not have:
        raise LibraryError(f"ambientCG has no JPG maps of {name!r}")
    z = by[f"{(res if res in have else have[-1]).upper()}-JPG"]
    return z.get("fullDownloadPath") or z["downloadLink"], int(z["size"]) if z.get("size") else None


def fetch(source: str, name: str, res: str = "2k", progress=None, cancel=None) -> dict:
    """Download material ``name`` once: {"folder", "source", "id", "name", "size_m", "res"}. ``progress(done, total)`` in
    bytes; ``cancel``: a threading.Event."""
    _check(source)
    if res not in RESOLUTIONS:
        raise LibraryError(f"resolution is {', '.join(RESOLUTIONS)}")
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "_-" for c in name):
        raise LibraryError(f"no material {name!r} (paint_library_search lists them)")
    to = folder() / source / f"{name}_{res}"
    try:
        return {**json.loads((to / "material.json").read_text(encoding="utf-8")), "folder": str(to)}
    except (OSError, ValueError):
        pass
    item = next((a for a in _list(source) if a["id"] == name), None)
    if item is None:
        raise LibraryError(f"{SOURCES[source]} has no material {name!r} (paint_library_search lists them)")
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=to.parent))
    try:
        if source == "polyhaven":
            files = _poly_files(name, res)
            total, before = sum(f[2] for f in files), 0
            if total > MAX_BYTES:
                raise LibraryError(f"{name} is over {MAX_BYTES // 10**9} GB")
            for file, url, size, md5 in files:
                f = _get(url, tmp / file, size, progress and (lambda d, _t, b=before: progress(b + d, total)), cancel)
                if md5 and hashlib.md5(f.read_bytes(), usedforsecurity=False).hexdigest() != md5:
                    raise LibraryError(f"{file} of {name} arrived damaged: try again")
                before += size
        else:
            url, size = _ambient_zip(name, res)
            if size and size > MAX_BYTES:
                raise LibraryError(f"{name} is over {MAX_BYTES // 10**9} GB")
            z = _get(url, tmp / "maps.zip", size, progress, cancel)
            _unpack(z, tmp)
            z.unlink()
        if not any(f.suffix in PICTURES for f in tmp.iterdir()):
            raise LibraryError(f"{name} has no maps the painter can read")
        info = {"source": source, "id": name, "name": item["name"], "size_m": item["size_m"], "res": res, "licence": "CC0-1.0"}
        (tmp / "material.json").write_text(json.dumps(info), encoding="utf-8")
        if to.exists():  # left half made by an older version, or another window was quicker
            shutil.rmtree(to, ignore_errors=True)
        os.replace(tmp, to)
    except (KeyError, TypeError, AttributeError) as e:
        raise LibraryError(f"{SOURCES[source]} changed how it lists files: {e!r}") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {**info, "folder": str(to)}


def _unpack(z: Path, into: Path) -> None:
    """A zip's maps, by their bare names (never a path from inside the zip)."""
    try:
        with zipfile.ZipFile(z) as f:
            maps = [i for i in f.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in PICTURES]
            if sum(i.file_size for i in maps) > MAX_BYTES:
                raise LibraryError(f"the maps are over {MAX_BYTES // 10**9} GB")
            for i in maps:
                name = i.filename.replace("\\", "/").rsplit("/", 1)[-1]
                with f.open(i) as src, open(into / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile:
        raise LibraryError("the download is not a zip: try again") from None


__all__ = ["Cancelled", "LibraryError", "fetch", "here", "picture", "search"]
