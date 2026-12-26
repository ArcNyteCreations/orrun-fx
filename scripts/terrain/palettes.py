# SPDX-License-Identifier: GPL-3.0-or-later
"""The ground colours in src/orrunfx/terrain/palettes.json, measured from aerial photos of real land.

The US Geological Survey's US Topo maps are PDF files that carry the aerial photo of the area they show (public domain: a work of the
US government, or of its National Agriculture Imagery Program). For each place this lays that photo over the survey's heights, finds
the sun that lights it, takes that light and the haze off, and reads the colour of what is steep and bare (rock), less steep (scree), level
(dirt), low and level (sand) and what grows (grass).

    python scripts/terrain/palettes.py [--only NAME ...] [--sheets FOLDER]

Needs pypdf (BSD licence), which the app itself does not.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/orrunfx/terrain/palettes.json"
MAPS = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/USTopo/PDF/"
PLACES: dict[str, tuple] = {  # name: (label, map, and where a material's colour is read from another kind of ground)
    "rockies": ("Rocky Mountains", "CO/CO_Maroon_Bells_20130814_TM_geo.pdf"),
    "red rock": ("Red rock desert", "UT/UT_Musselman_Arch_20140220_TM_geo.pdf"),
    "red sand": ("Red sand desert", "AZ/AZ_Mitten_Buttes_20141119_TM_geo.pdf"),
    "canyon": ("Grand Canyon", "AZ/AZ_Phantom_Ranch_20141119_TM_geo.pdf"),
    "dunes": ("Pale dunes", "CO/CO_Liberty_20130805_TM_geo.pdf", {"sand": "scree"}),
    "badlands": ("Badlands", "SD/SD_Wall_SW_20150814_TM_geo.pdf"),
    "forest": ("Green hills", "NC/NC_Clingmans_Dome_20130517_TM_geo.pdf"),
    "coast": ("Pacific coast", "CA/CA_Big_Sur_20150227_TM_geo.pdf"),
    "prairie": ("Prairie", "NE/NE_Hyannis_North_20141112_TM_geo.pdf", {"grass": "dirt"}),  # dry grass
    "lava": ("Dark lava", "ID/ID_Inferno_Cone_20131125_TM_geo.pdf", {"rock": "dirt", "scree": "dirt"}),
}
WIDE, STEP = 9000.0, 10.0


# -- the photo in the map ------------------------------------------------------------------------------------------------
def _mul(a, b):
    """PDF matrices: first ``a``, then ``b``."""
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5])


def photo_parts(page, reader):
    """(picture, matrix from its unit square to the page) for the map's aerial photo, piece by piece."""
    from pypdf.generic import ContentStream

    names = {k: v.get_object().get("/Name", "") for k, v in page["/Resources"]["/Properties"].get_object().items()}

    def walk(stream, resources, m, on):
        stack, marks = [], []
        for args, op in ContentStream(stream, reader).operations:
            if op == b"q":
                stack.append(m)
            elif op == b"Q" and stack:
                m = stack.pop()
            elif op == b"cm":
                m = _mul(tuple(float(v) for v in args), m)
            elif op in (b"BDC", b"BMC"):
                marks.append(op == b"BDC" and "ortho" in str(names.get(str(args[1]), "")).lower())
            elif op == b"EMC" and marks:
                marks.pop()
            elif op == b"Do" and (on or any(marks)):
                o = resources["/XObject"].get_object()[args[0]].get_object()
                if o["/Subtype"] == "/Image":
                    yield o, m
                else:
                    inner = tuple(float(v) for v in o.get("/Matrix", (1, 0, 0, 1, 0, 0)))
                    yield from walk(o, o.get("/Resources", resources), _mul(inner, m), True)

    yield from walk(page.get_contents(), page["/Resources"], (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), False)


def _utm(lat, lon, zone: int):
    """Easting and northing on NAD 83 (Snyder 1987, equations 8-9 to 8-15)."""
    a, f, k0 = 6378137.0, 1 / 298.257222101, 0.9996
    e2 = f * (2 - f)
    ep = e2 / (1 - e2)
    p, dl = np.radians(lat), np.radians(np.asarray(lon) - (zone * 6 - 183))
    N, T, C, A = a / np.sqrt(1 - e2 * np.sin(p) ** 2), np.tan(p) ** 2, ep * np.cos(p) ** 2, np.cos(p) * dl
    M = a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * p - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * p)
             + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * p) - (35 * e2**3 / 3072) * np.sin(6 * p))
    E = k0 * N * (A + (1 - T + C) * A**3 / 6 + (5 - 18 * T + T**2 + 72 * C - 58 * ep) * A**5 / 120) + 500000.0
    No = k0 * (M + N * np.tan(p) * (A**2 / 2 + (5 - T + 9 * C + 4 * C**2) * A**4 / 24 + (61 - 58 * T + T**2 + 600 * C - 330 * ep) * A**6 / 720))
    return E, No


def pieces(pdf: Path) -> tuple[list, int, float, float]:
    """The photo's pieces, each with the matrix from its unit square to metres, their UTM zone, and the latitude and longitude of the middle."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    page = reader.pages[0]
    all_ = page["/LGIDict"].get_object()
    all_ = [g.get_object() for g in (all_ if isinstance(all_, list) else [all_])]
    geo = next((g for g in all_ if g.get("/Description") == "Map Layers"), all_[0])
    to_utm = tuple(float(v) for v in geo["/CTM"])
    zone = int(geo["/Projection"].get_object()["/Zone"])
    got = [(o, _mul(m, to_utm)) for o, m in photo_parts(page, reader) if int(o["/Width"]) >= 32]
    mid = np.mean([[g[4] + (g[0] + g[2]) / 2, g[5] + (g[1] + g[3]) / 2] for _o, g in got], 0)
    lat, lon = mid[1] / 110_600.0, zone * 6 - 183.0
    for _ in range(8):
        e, n = _utm(lat, lon, zone)
        lat, lon = lat + (mid[1] - n) / 110_900.0, lon + (mid[0] - e) / (111_300.0 * math.cos(math.radians(lat)))
    return got, zone, float(lat), float(lon)


def photo(got: list, zone: int, lat, lon) -> np.ndarray:
    """The aerial photo's colours (linear, NaN outside) at places given by latitude and longitude."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    E, N = _utm(lat, lon, zone)
    out = np.full((*np.shape(lat), 3), np.nan)
    for o, g in got:
        d = g[0] * g[3] - g[1] * g[2]
        u = ((E - g[4]) * g[3] - (N - g[5]) * g[2]) / d
        v = (-(E - g[4]) * g[1] + (N - g[5]) * g[0]) / d
        on = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        if not on.any():
            continue
        w, h = int(o["/Width"]), int(o["/Height"])
        kind = o.get("/Filter")
        kind = kind[-1] if isinstance(kind, list) and len(kind) == 1 else kind
        raw = o._data if kind in ("/DCTDecode", "/JPXDecode") else None
        im = (Image.open(io.BytesIO(raw)) if raw else Image.frombytes("RGB", (w, h), o.get_data())).convert("RGB")
        px = STEP / (math.hypot(g[0], g[1]) / w)
        if px > 1.5:  # the mean over each of our samples, not one pixel of it
            im = im.resize((max(int(w / px), 1), max(int(h / px), 1)), Image.Resampling.BOX)
        a = np.asarray(im, np.float32) / 255.0
        a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
        out[on] = a[np.clip(((1 - v[on]) * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((u[on] * a.shape[1]).astype(int), 0, a.shape[1] - 1)]
    return out


# -- its colours by material ---------------------------------------------------------------------------------------------
def _sun_fit(C: np.ndarray, n: np.ndarray, sky: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """The sun's direction that explains the photo's light and dark best, and how light every place is under it (mean 1)."""
    lum = np.log(np.maximum(C.mean(-1), 1e-4))
    best = (-2.0, np.zeros(3), np.ones(len(C)))
    for az in range(90, 271, 10):  # the northern half of the world has its sun in the south
        for el in (35, 45, 55, 65):
            a, e = math.radians(az), math.radians(el)
            s = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
            lit = sky * (0.5 + 0.5 * n[:, 2]) + (1 - sky) * np.maximum(n @ s, 0.0) / s[2]
            r = float(np.corrcoef(np.log(lit), lum)[0, 1])
            if r > best[0]:
                best = (r, s, lit)
    print(f"  sun {np.degrees(np.arctan2(best[1][0], best[1][1])) % 360:.0f} deg, {np.degrees(np.arcsin(best[1][2])):.0f} up, explains r = {best[0]:.2f}")
    return best[1], best[2]


def measure(name: str, keep: Path, sheets: Path | None) -> dict:
    from orrunfx.terrain import places
    from orrunfx.terrain.core import Terrain
    from orrunfx.terrain.geotiff import Survey, metres_per_degree
    from orrunfx.terrain.heightmap import stamp

    label, sheet, *more = PLACES[name]
    instead = more[0] if more else {}
    pdf = keep / Path(sheet).name
    if not pdf.is_file():
        with urllib.request.urlopen(urllib.request.Request(MAPS + sheet, headers={"User-Agent": "terrain-palettes"}), timeout=300) as r:  # noqa: S310
            pdf.write_bytes(r.read())
    got, zone, lat, lon = pieces(pdf)
    path = str(places.fetch(round(lat, 3), round(lon, 3), WIDE))
    lat, lon = round(lat, 3), round(lon, 3)
    n = int(WIDE / Survey.open(path).step())
    t = Terrain({"seed": 1, "size": n, "cell": WIDE / (n - 1)}, {"steps": 1, "uplift": 0.0, "base_relief": 0.0, "years": 0.0}).with_stage(
        {"kind": "place", "path": path, "stamp": stamp(path), "wide": WIDE})
    half = int(0.48 * WIDE / STEP)
    R = t.raster(-half, -half, 2 * half + 1, 2 * half + 1, STEP, surface=False)
    la = lat + R["y"] / metres_per_degree(lat)[1]
    lo = lon + R["x"] / metres_per_degree(la)[0]
    C = photo(got, zone, la, lo)
    seen = np.isfinite(C).all(-1)
    dry = seen & ~(np.isfinite(R["water"]) & (R["water"] - R["height"] > 0.3)) & (R["height"] > 2.0)
    C = np.maximum(C - 0.9 * np.quantile(C[seen], 0.004, axis=0), 0.003)  # the haze between the plane and the land
    P, nrm, slope = C[dry], R["normal"][dry], R["slope"][dry]
    print(f"{name}: {lat}, {lon}; {seen.mean():.0%} of the area is in the photo; relief {np.ptp(R['height']):.0f} m")
    sun, lit = _sun_fit(P, nrm)
    A = P / (lit / lit.mean())[:, None]
    lum = P.mean(-1)
    ok = (lit > 1.05 * lit.mean()) & (lum > np.quantile(lum, 0.05)) & (lum < np.quantile(lum, 0.995))  # not in shade, not a cloud, a roof or snow
    green = (A[:, 1] - A[:, 0]) / (A[:, 1] + A[:, 0])
    grows = green > max(0.02, float(np.quantile(green, 0.6)) if np.quantile(green, 0.95) < 0.05 else 0.02)
    if grows[ok].mean() < 0.02:  # a desert's plants are grey: the greenest there is
        grows = green > np.quantile(green[ok], 0.96)
    steep = max(27.0, float(np.quantile(slope, 0.9)) if np.quantile(slope, 0.95) < 30 else 27.0) if np.quantile(slope, 0.95) > 14 else 12.0
    bare = ok & ~grows
    low = R["height"][dry] < np.quantile(R["height"][dry], 0.35)
    kinds = {"rock": bare & (slope > steep), "scree": bare & (slope > 0.6 * steep) & (slope <= steep), "dirt": bare & (slope <= 0.45 * steep), "grass": ok & grows,
             "sand": bare & (slope < 0.35 * steep) & low}  # fmt: skip
    colour = {}
    for mat in kinds:
        on = kinds[instead.get(mat, mat)]
        if on.sum() < max(0.004 * ok.sum(), 200):
            continue  # there is none: the land keeps the scan's own colour
        a = A[on]
        if mat == "sand" and mat not in instead:  # washed ground: the paler half
            a = a[a.mean(-1) >= np.median(a.mean(-1))]
        colour[mat] = [round(float(v), 4) for v in np.clip(np.median(a, 0), 0.004, 0.9)]
    print("  share", {m: round(float(on.sum() / ok.sum()), 3) for m, on in kinds.items()}, "\n  ", colour)
    if sheets is not None:
        from PIL import Image, ImageDraw

        show = lambda c: (np.clip(np.nan_to_num(c) * 1.4, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)  # noqa: E731
        im = Image.new("RGB", (C.shape[1] + 260, C.shape[0]))
        im.paste(Image.fromarray(show(C)[::-1]), (0, 0))
        d = ImageDraw.Draw(im)
        for i, (m, c) in enumerate(colour.items()):
            d.rectangle((C.shape[1] + 10, 10 + 160 * i, C.shape[1] + 250, 160 * i + 160), fill=tuple(int(v) for v in show(np.array(c))))
            d.text((C.shape[1] + 16, 16 + 160 * i), m, fill=(255, 255, 255))
        im.save(sheets / f"{name.replace(' ', '_')}.jpg", quality=88)
    return {"label": label, "source": f"US Topo {Path(sheet).stem.removesuffix('_TM_geo').replace('_', ' ')}", "colours": colour}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="*", choices=tuple(PLACES), help="these places")
    ap.add_argument("--keep", type=Path, default=Path("/tmp/ustopo"), help="where the maps are kept (15 to 30 MB each)")
    ap.add_argument("--sheets", type=Path, help="save the photo beside our colours here")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    for d in (a.keep, a.sheets):
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
    data = json.loads(a.out.read_text()) if a.out.is_file() else {}
    for name in a.only or PLACES:
        data[name] = measure(name, a.keep, a.sheets)
    a.out.write_text(json.dumps(data, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
