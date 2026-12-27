# SPDX-License-Identifier: GPL-3.0-or-later
"""Real places by latitude and longitude: heights from the US Geological Survey's 3D Elevation Program, which are in the public
domain (docs/TERRAIN.md "Real places").

Its seamless 1/3 arc-second survey (about 10 m between samples) covers the United States as one file a degree. Only the blocks round the
place are fetched. What comes back is kept as a small GeoTIFF of its own, so a scene needs no network once a place was loaded, and
opens on another machine by fetching it again.
"""

from __future__ import annotations

import re
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..core import progress
from .geotiff import Survey, SurveyError, write

URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{tile}/USGS_13_{tile}.tif"
CREDIT = "Elevation: U.S. Geological Survey, 3D Elevation Program (public domain)"
WIDEST = 40_000.0
TIMEOUT = 60


def folder() -> Path:
    from ..library.store import user_root

    return Path(user_root()) / "places"


def tile_of(lat: float, lon: float) -> str:
    """The survey's file for a place, named after its north-west corner."""
    return f"{'n' if lat >= 0 else 's'}{abs(int(np.ceil(lat))):02d}{'w' if lon < 0 else 'e'}{abs(int(np.floor(lon))):03d}"


def parse(text: str) -> tuple[float, float]:
    """(latitude, longitude) as maps write them: ``44.75, -110.64``, ``44.75 N 110.64 W`` or with degrees, minutes and seconds."""
    parts = re.findall(r"([-+]?\d+(?:\.\d+)?)\s*(?:°|º|deg|d)?\s*(?:(\d+(?:\.\d+)?)\s*['′’m])?\s*(?:(\d+(?:\.\d+)?)\s*[\"″”s](?![a-z]))?\s*([NSEWnsew])?", text)
    out = []
    for d, m, s, way in parts:
        v = abs(float(d)) + float(m or 0) / 60 + float(s or 0) / 3600
        out.append((-v if d.startswith("-") or way.upper() in ("S", "W") else v, way.upper()))
    if len(out) != 2:
        raise SurveyError("write the place as latitude and longitude, such as 44.75, -110.64")
    if out[0][1] in ("E", "W"):
        out.reverse()
    lat, lon = out[0][0], out[1][0]
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise SurveyError("latitude runs from -90 to 90 and longitude from -180 to 180")
    return lat, lon


class NotCovered(SurveyError):
    """The survey has no file there."""


class NotHere(SurveyError):
    """The place is not on this computer yet, and whoever asked can't wait for it."""


_ASKS = threading.local()


@contextmanager
def without_waiting():
    """Inside, :func:`fetch` gives only what is on this computer already (``NotHere`` otherwise): for the window's own thread. Gives a list that
    is not empty afterwards when something was missing."""
    prev, _ASKS.missing = getattr(_ASKS, "missing", None), []
    try:
        yield _ASKS.missing
    finally:
        _ASKS.missing = prev


def _ranged(url: str):
    """Read parts of a file on a server."""

    def read(at: int, n: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={at}-{at + n - 1}", "User-Agent": "terrain-import"})  # noqa: S310 - https, fixed host
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # noqa: S310
                return r.read(n)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise NotCovered("the US survey has no heights there: it covers the United States only. Load a survey file of your own for other places") from None
            raise SurveyError(f"the survey's server answered with error {e.code}; try again later") from None
        except (OSError, urllib.error.URLError) as e:
            raise SurveyError(f"can't reach the survey's server: {getattr(e, 'reason', e)}") from None

    return read


def fetch(lat: float, lon: float, wide: float = 8000.0, opener=_ranged) -> Path:
    """The place as a GeoTIFF of ``wide`` metres across on this computer; fetched the first time."""
    wide = float(wide)
    if not 200.0 <= wide <= WIDEST:
        raise SurveyError(f"a place is 200 m to {WIDEST / 1000:g} km across")
    out = folder() / f"usgs_{lat:.5f}_{lon:.5f}_{wide:.0f}.tif"
    if out.is_file():
        return out
    wider = []
    for f in folder().glob(f"usgs_{lat:.5f}_{lon:.5f}_*.tif"):
        across = f.stem.rpartition("_")[2]
        if across.isdigit() and float(across) >= wide:
            wider.append((float(across), f))
    if wider:  # a smaller piece of a place that is here
        return min(wider)[1]
    missing = getattr(_ASKS, "missing", None)
    if missing is not None:
        missing.append(out)
        raise NotHere("the place is being fetched")
    half = 0.5 * wide * 1.02 / 111_000.0
    corners = {tile_of(lat + a, lon + b / max(np.cos(np.radians(lat)), 0.05)) for a in (-half, half) for b in (-half, half)}
    parts = []
    for t in sorted(corners):
        progress.report(0, 0, "Asking the US survey for the place")
        progress.check()
        try:
            parts.append(Survey.of(opener(URL.format(tile=t)), f"USGS {t}"))
        except NotCovered:  # beside the coast or the border; anything else that fails is not kept as land
            if len(corners) == 1:
                raise
    if not parts:
        raise SurveyError("the US survey has no heights there: it covers the United States only. Load a survey file of your own for other places")
    h, step = _join(parts, lat, lon, wide)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    write(tmp, h, step)
    tmp.replace(out)
    return out


def _join(parts: list[Survey], lat: float, lon: float, wide: float) -> tuple[np.ndarray, float]:
    """One square out of up to four neighbouring files."""
    if len(parts) == 1:
        return parts[0].land((lon, lat), wide)
    from .geotiff import metres_per_degree

    step = max(min(p.step() for p in parts), wide / 4096.0)
    n = int(round(wide / step)) + 1
    q = (np.arange(n) / (n - 1) - 0.5) * wide
    east, north = np.meshgrid(q, q)
    la = lat + north / metres_per_degree(lat)[1]
    lo = lon + east / metres_per_degree(la)[0]
    out = np.full((n, n), np.nan)
    from scipy.ndimage import map_coordinates

    for p in parts:
        cx, cy, sx, sy = p.corner()
        ny, nx = p.shape
        gi, gj = (lo - cx) / sx, (cy - la) / sy
        on = (gi >= 0) & (gi <= nx - 1) & (gj >= 0) & (gj <= ny - 1) & ~np.isfinite(out)
        if not on.any():
            continue
        i0, j0 = int(gi[on].min()) - 2, int(gj[on].min()) - 2
        a = p.window(j0, i0, int(gj[on].max()) + 4 - j0, int(gi[on].max()) + 4 - i0)
        if np.isnan(a).any() and np.isfinite(a).any():
            from scipy.ndimage import distance_transform_edt

            a = a[tuple(distance_transform_edt(np.isnan(a), return_distances=False, return_indices=True))]
        out[on] = map_coordinates(a, [gj[on] - j0, gi[on] - i0], order=3, mode="nearest")
    if np.isnan(out).any():
        from scipy.ndimage import distance_transform_edt

        out = out[tuple(distance_transform_edt(np.isnan(out), return_distances=False, return_indices=True))]
    return out, wide / (n - 1)
