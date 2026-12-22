# SPDX-License-Identifier: GPL-3.0-or-later
"""The free material library (docs/plans/painter-2.md gate C1), against recorded answers: no test uses the network."""

import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.paint import library as L
from orrunfx.terrain.images import write_png


def _png(rgb) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        return write_png(Path(d) / "a.png", np.full((8, 8, 3), rgb, np.uint8)).read_bytes()


MAPS = {"diff": _png((200, 30, 30)), "rough": _png((64, 64, 64)), "nor_gl": _png((128, 128, 255)), "disp": _png((128, 128, 128)),
        "metal": _png((255, 255, 255))}


@pytest.fixture
def web(tmp_path, monkeypatch):
    """Both sites, as they answer: every address asked for is noted."""
    asked: list[str] = []
    state = {"down": False, "asked": asked, "bad": False}
    poly = {"rusty_metal_02": {"name": "Rusty Metal 02", "categories": ["metal"], "tags": ["rust"], "dimensions": [2000, 2000],
                               "download_count": 50, "date_published": 1, "thumbnail_url": "https://cdn.polyhaven.com/t/rusty.png"},
            "oak": {"name": "Oak", "categories": ["wood"], "tags": [], "dimensions": [1000, 1000], "download_count": 90, "date_published": 1},
            "later": {"name": "Later Metal", "categories": ["metal"], "tags": [], "date_published": 9e12}}
    keys = {"Diffuse": "diff", "Rough": "rough", "nor_gl": "nor_gl", "Displacement": "disp", "Metal": "metal"}

    def files():
        return {k: {r: {"jpg": {"url": f"https://dl.polyhaven.org/file/{r}/rusty_metal_02_{w}_{r}.png", "size": len(MAPS[w]),
                                "md5": "0" * 32 if state["bad"] else hashlib.md5(MAPS[w]).hexdigest()}} for r in ("1k", "2k")}
                for k, w in keys.items()}

    def zipped() -> bytes:
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("../../Metal032_1K-JPG_Color.png", MAPS["diff"])
            z.writestr("Metal032_1K-JPG_Roughness.png", MAPS["rough"])
            z.writestr("Metal032.usda", "x")
        return b.getvalue()

    def fake(url, target, *, size=None, progress=None, cancel=None, retries=0, **_kw):
        asked.append(url)
        if state["down"]:
            raise L.DownloadError(f"{url}: no network")
        if "assets?type" in url:
            data = json.dumps(poly).encode()
        elif "/files/" in url:
            data = json.dumps(files()).encode()
        elif "full_json" in url and "downloadData" in url:
            zips = [{"attribute": "1K-JPG", "fullDownloadPath": "https://ambientcg.com/get?file=Metal032_1K-JPG.zip", "size": len(zipped())}]
            data = json.dumps({"foundAssets": [{"assetId": "Metal032", "downloadFolders": {"default": {
                "downloadFiletypeCategories": {"zip": {"downloads": zips}}}}}]}).encode()
        elif "full_json" in url:
            data = json.dumps({"foundAssets": [{"assetId": "Metal032", "displayName": "Metal 032", "tags": ["metal", "scratched"],
                                                "dimensionX": 50}]}).encode()
        elif url.endswith(".zip"):
            data = zipped()
        else:
            data = MAPS[url.split("rusty_metal_02_")[1].rsplit("_", 1)[0]]
        if progress:
            progress(len(data), len(data))
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_bytes(data)
        return Path(target)

    monkeypatch.setenv("ORRUNFX_PAINT_LIBRARY", str(tmp_path / "lib"))
    monkeypatch.setattr(L, "download", fake)
    return state


def test_c1_search_downloads_no_material_and_works_offline_after(web):
    e = Engine()
    got = e.paint_library_search("metal")
    assert [(m["source"], m["id"]) for m in got["materials"]] and {m["id"] for m in got["materials"]} == {"rusty_metal_02", "Metal032"}
    assert got["materials"][0]["size_m"] in (2.0, 0.5) and not any(m["here"] for m in got["materials"])
    assert [m["id"] for m in e.paint_library_search("metal rust")["materials"]] == ["rusty_metal_02"]
    assert e.paint_library_search("", "polyhaven")["materials"][0]["id"] == "oak"  # the most used first
    assert len(web["asked"]) == 2 and all("assets?type" in u or "full_json" in u for u in web["asked"])
    web["down"] = True
    assert e.paint_library_search("wood")["found"] == 1 and len(web["asked"]) == 2
    shutil.rmtree(L.folder())
    with pytest.raises(CommandError, match="offline"):
        e.paint_library_search("wood")


def test_c1_a_pick_downloads_once_lands_as_nodes_and_reopens_offline(web):
    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1]})
    r = e.paint_library_add("it", "polyhaven", "rusty_metal_02")
    ly = e.paint_layers("it")["layers"][0]
    assert ly["name"] == "Rusty Metal 02" and set(ly["channels"]) == {"albedo", "roughness", "normal", "metal"}
    assert ly["channels"]["albedo"]["triplanar"]["scale"] == 2.0 and ly["meta"]["library"]["licence"] == "CC0-1.0"
    kinds = [n["type"] for n in e.scene.graph["nodes"].values()]
    assert kinds.count("tex_image") == 4 and kinds.count("paint_fill") == 1
    n = len(web["asked"])
    web["down"] = True
    r2 = e.paint_library_add("it", "polyhaven", "rusty_metal_02", scale=0.1, height_mm=1.0)
    assert len(web["asked"]) == n and "height" in e.paint_layers("it")["layers"][1]["channels"]
    assert r["node"] == r2["node"]
    assert e.paint_library_search("rust")["materials"][0]["here"] == ["2k"]
    try:
        from orrunfx.paint.gpu import gpu

        gpu()
    except Exception:  # noqa: BLE001 - no Vulkan device: the rest needs one
        return
    e.set_node_param(r["node"], "resolution", 32)
    from orrunfx.core.import_nodes import textured_parts

    c = textured_parts(e.field(r["node"]))[0][0].levels[0]
    assert len(c.tiles["colour"])


def test_c1_a_zip_is_unpacked_by_bare_names_only(web, tmp_path):
    got = L.fetch("ambientcg", "Metal032", "1k")
    names = {f.name for f in Path(got["folder"]).iterdir()}
    assert names == {"Metal032_1K-JPG_Color.png", "Metal032_1K-JPG_Roughness.png", "material.json"}
    assert got["size_m"] == 0.5 and not (tmp_path / "Metal032_1K-JPG_Color.png").exists()


def test_what_goes_wrong_is_said_and_leaves_nothing_behind(web, monkeypatch):
    e = Engine()
    e.create_node("field_box", "it", {})
    for a in (("polyhaven", "nope"), ("polyhaven", "../x"), ("elsewhere", "oak"), ("polyhaven", "oak", "3k")):
        with pytest.raises(CommandError):
            e.paint_library_add("it", *a)
    web["bad"] = True
    with pytest.raises(CommandError, match="damaged"):
        e.paint_library_add("it", "polyhaven", "rusty_metal_02")
    assert not list((L.folder() / "polyhaven").iterdir())
    assert not [n for n in e.scene.graph["nodes"].values() if n["type"] == "field_paint"]
    with pytest.raises(L.LibraryError, match="doesn't fetch"):
        L._get("https://polyhaven.com.evil.example/x", L.folder() / "x")
