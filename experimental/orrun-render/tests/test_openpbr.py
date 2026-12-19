"""OpenPBR Surface 1.1 schema (orrunrender.openpbr): the specification's node definition and example materials
(tests/data/openpbr, Apache-2.0) against our parameter set, the mapping onto the renderer's material, and MaterialX
read/write."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from orrunfx.look import openpbr as LO
from orrunrender import openpbr as O

DATA = Path(__file__).parent / "data" / "openpbr"
EXAMPLES = sorted(p for p in DATA.glob("open_pbr_*.mtlx") if p.name != "open_pbr_surface.mtlx")


def _nodedef():
    root = ET.parse(DATA / "open_pbr_surface.mtlx").getroot()
    return root.find("nodedef")


def test_inputs_and_defaults_match_the_specification():
    nd = _nodedef()
    assert nd.get("version") == O.VERSION
    spec = {}
    for i in nd.findall("input"):
        if i.get("value") is not None:
            spec[i.get("name")] = LO._parse(i.get("type"), i.get("value"))
        else:
            spec[i.get("name")] = None  # geometry vectors: bound by the renderer
    ours = {k: getattr(O.OpenPBR(), k) for k in O.INPUTS}
    assert set(ours) == {k for k, v in spec.items() if v is not None}
    assert {k for k, v in spec.items() if v is None} == {"geometry_normal", "geometry_coat_normal", "geometry_tangent",
                                                        "geometry_coat_tangent"}
    for k, v in ours.items():
        assert v == pytest.approx(spec[k]), k


def test_every_example_reads_and_maps():
    assert len(EXAMPLES) >= 80
    for p in EXAMPLES:
        (mm,) = O.read_mtlx(p)
        m = O.to_material(mm.surface)
        assert m.bsdf is not None and m.bsdf.openpbr
        assert all(0.0 <= c <= 1.0 for c in m.albedo), p.name
        back = O.from_material(m)
        for k in ("base_metalness", "specular_roughness", "specular_ior", "specular_weight", "coat_weight",
                  "coat_ior", "coat_darkening", "fuzz_weight", "thin_film_weight", "thin_film_thickness",
                  "transmission_weight", "specular_roughness_anisotropy", "geometry_opacity"):
            assert getattr(back, k) == pytest.approx(getattr(mm.surface, k), rel=1e-5, abs=1e-6), (p.name, k)


def test_known_examples():
    by = {p.stem: O.read_mtlx(p)[0].surface for p in EXAMPLES}
    gold = by["open_pbr_gold"]
    assert gold.base_metalness == 1.0 and gold.specular_roughness == pytest.approx(0.02)
    bubble = O.to_material(by["open_pbr_soapbubble"]).bsdf
    assert bubble.thin_film_weight > 0 and bubble.thin_walled
    brushed = O.to_material(by["open_pbr_aluminum_brushed"]).bsdf
    assert brushed.anisotropy > 0
    bulb = O.to_material(by["open_pbr_light_bulb_2700k"])
    assert max(bulb.emission) > 0


def test_mtlx_round_trip_with_textures(tmp_path):
    o = O.OpenPBR(base_color=(0.2, 0.3, 0.4), specular_roughness=0.45, coat_weight=1.0, thin_film_weight=0.5,
                  geometry_thin_walled=True, name="Car Paint")
    p = O.write_mtlx(tmp_path / "m.mtlx", [O.MtlxMaterial(o, {"base_color": "tex/car_base_color.1001.png",
                                                               "specular_roughness": "tex/car_rough.png"})])
    (back,) = O.read_mtlx(p)
    assert back.surface.name == "Car_Paint"
    assert back.textures == {"base_color": "tex/car_base_color.1001.png", "specular_roughness": "tex/car_rough.png"}
    assert back.surface.coat_weight == 1.0 and back.surface.geometry_thin_walled
    root = ET.parse(p).getroot()
    assert root.find("open_pbr_surface") is not None and root.find("surfacematerial") is not None


def test_unknown_input_is_refused():
    with pytest.raises(KeyError):
        O.with_inputs(O.OpenPBR(), metallic=1.0)
