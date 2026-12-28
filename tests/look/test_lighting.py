# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx.look.lighting: presets placed around a subject, fog, and the dict the film renderer reads
(docs/plans/lighting.md)."""

import math

import pytest

from orrunfx import look as L
from orrunfx.look import lighting as LT

BODY = dict(lo=(-0.3, -0.2, 0.0), hi=(0.3, 0.2, 1.8), eye=(0.0, -4.0, 1.5))


def test_every_preset_builds_around_a_subject_and_saves():
    """Every preset makes a valid Look for a standing body, in one of the four groups, and round-trips as JSON."""
    names = [p.name for p in LT.presets()]
    assert len(names) == len(set(names)) >= 30
    assert {p.group for p in LT.presets()} == set(LT.GROUPS)
    for p in LT.presets():
        lk = LT.build(p.name, **BODY)
        assert lk.preset == p.name
        assert any(li.enabled for li in lk.lights) or lk.world.kind in ("hdri", "sky"), p.name
        back = L.look_from_dict(lk.to_dict())
        assert back.to_dict() == lk.to_dict(), p.name


def test_portrait_is_a_three_light_softbox_studio():
    """The brief's portrait: a big soft key in front and to the side, a fill and a rim, on a grey sweep, Standard."""
    lk = LT.build("portrait", **BODY)
    kinds = {li.name: li.kind for li in lk.lights}
    assert kinds == {"key": "area", "fill": "area", "rim": "area"}
    assert lk.backdrop is not None and lk.view == "Standard"
    towards, rgb = lk.key_light((0.0, 0.0, 1.6))
    assert towards[1] < 0 < towards[2]  # in front of the subject (camera side) and above
    key = next(li for li in lk.lights if li.name == "key")
    assert key.size * key.size_y > 0.3  # a softbox, not a point
    # auto exposure puts the key near TARGET_E on the face
    assert sum(rgb) / 3 * 2 ** lk.exposure == pytest.approx(LT.TARGET_E, rel=0.25)


def test_presets_follow_the_subject():
    """Presets are placed relative to the subject: twice the size, twice the distance."""
    a = LT.build("rembrandt", **BODY)
    big = {k: tuple(2 * x for x in v) for k, v in BODY.items()}
    b = LT.build("rembrandt", **big)
    for la, lb in zip(a.lights, b.lights):
        assert lb.position == pytest.approx(tuple(2 * x for x in la.position), abs=1e-6)


def test_light_irradiance_matches_cycles_units():
    """Cycles: a point lamp of P watts gives E = P / (4 pi^2 d^2) facing it; a sun's strength is W/m^2."""
    p = L.Light(name="p", kind="point", power=1000.0, position=(0.0, 0.0, 2.0))
    assert p.irradiance_at((0.0, 0.0, 0.0)) == pytest.approx(1000.0 / (4 * math.pi**2 * 4.0))
    s = L.Light(name="s", kind="sun", power=3.0, direction=(0.0, 0.0, -1.0))
    assert s.irradiance_at((5.0, 1.0, 0.0)) == pytest.approx(3.0)


def test_blackbody_is_warm_to_cold_and_constant_outside_the_fit():
    warm, d65, cold = L.blackbody_rgb(2000), L.blackbody_rgb(6500), L.blackbody_rgb(12000)
    assert warm[0] > warm[1] > warm[2]
    assert cold[2] > cold[1] > cold[0]
    assert max(d65) / min(d65) < 1.1  # near white
    assert L.blackbody_rgb(20000) == pytest.approx(cold)


def test_fog_box_and_density_follow_the_subject():
    lk = LT.build("god_rays", **BODY)
    a = lk.atmosphere
    assert a is not None and a.anisotropy > 0.5  # forward scattering: shafts read from the camera
    h = 1.8
    assert a.lo[2] < 0.0 < a.hi[2]  # the box starts just below the floor (no face shared with it)
    assert a.hi[0] - a.lo[0] == pytest.approx(2 * 6 * h)
    with pytest.raises(ValueError):
        L.Atmosphere(visibility=-1.0)
    with pytest.raises(ValueError):
        L.Atmosphere(anisotropy=1.5)


def test_render_dict_fills_the_fog_box_and_drops_disabled_fog():
    lk = LT.build("portrait", **BODY)
    lk = L.look_from_dict({**lk.to_dict(), "atmosphere": {"visibility": 20.0}})
    d, _ = LT.render_dict(lk)
    assert d["atmosphere"]["lo"] and d["atmosphere"]["hi"]
    assert d["floor"] is None  # the sweep replaces the floor
    off = L.look_from_dict({**lk.to_dict(), "atmosphere": {"visibility": 20.0, "enabled": False}})
    assert LT.render_dict(off)[0]["atmosphere"] is None


def test_physical_sky_becomes_an_image_and_one_sun():
    lk = LT.build("golden_hour", **BODY)
    assert lk.world.kind == "sky"
    d, _ = LT.render_dict(lk)
    assert d["world"]["kind"] == "hdri" and d["world"]["image"].shape[1] == 2 * d["world"]["image"].shape[0]
    suns = [x for x in d["lights"] if x["kind"] == "sun"]
    assert [x["name"] for x in suns] == ["sky_sun"]
    assert suns[0]["direction"][2] < 0  # shining down


def test_missing_hdri_falls_back_to_a_grey_sky(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_HDRI_DIR", str(tmp_path))
    d, notes = LT.render_dict(LT.build("overcast", **BODY))
    assert d["world"]["kind"] == "gradient" and "hdri-overcast" in notes[0]
    # a flat 16 x 8 RGBE image of 0.5 (mantissa 128, exponent 128)
    (tmp_path / LT.HDRIS["overcast"]).write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8 +X 16\n"
                                                  + bytes([128, 128, 128, 128]) * 128)
    d, notes = LT.render_dict(LT.build("overcast", **BODY))
    assert d["world"]["kind"] == "hdri" and d["world"]["hdri"].endswith(LT.HDRIS["overcast"]) and not notes


def test_the_fallback_hdr_reader_matches_orrun_render(tmp_path):
    """Without Orrastra Render the app reads HDRIs itself (auto exposure); both readers agree on flat and RLE files."""
    np = pytest.importorskip("numpy")
    envmap = pytest.importorskip("orrunrender.envmap")
    from orrunrender.bench.cycles import write_hdr  # noqa: PLC0415

    img = np.random.default_rng(1).random((6, 40, 3)).astype(np.float32) * 50
    write_hdr(str(tmp_path / "a.hdr"), img)
    assert LT._read_rgbe(tmp_path / "a.hdr") == pytest.approx(envmap.read_hdr(tmp_path / "a.hdr"))


def test_a_head_and_a_body_get_the_same_light():
    """Acceptance 1: positions scale with the subject's height and power with its square, so a 0.25 m head and a
    1.75 m body get the same key irradiance at their middle (within 1%)."""
    head = LT.build("portrait", lo=(-0.1, -0.1, 1.5), hi=(0.1, 0.1, 1.75), eye=(0.0, -2.0, 1.6))
    body = LT.build("portrait", lo=(-0.3, -0.2, 0.0), hi=(0.3, 0.2, 1.75), eye=(0.0, -6.0, 1.0))
    eh = sum(head.key_light((0.0, 0.0, 1.625))[1])
    eb = sum(body.key_light((0.0, 0.0, 0.875))[1])
    assert eh == pytest.approx(eb, rel=0.01)
    k_head = next(li for li in head.lights if li.name == "key")
    k_body = next(li for li in body.lights if li.name == "key")
    assert k_body.power / k_head.power == pytest.approx((1.75 / 0.25) ** 2, rel=0.01)


def test_beams_and_haze_leave_the_subject_clear():
    """Fog between the camera (3 H away) and the subject hides at most a third of it, and a rim is the strongest light."""
    for name in ("scifi_hangar", "stormy", "god_rays", "stage_beams"):
        p = LT.PRESETS[name]
        assert math.exp(-3.912 / p.fog.visibility * 3.0) > 0.66, name
        rim = max(p.lamps, key=lambda lp: lp.e)
        assert abs(rim.az) > 90.0 and rim.e >= 3.0 * max((lp.e for lp in p.lamps if abs(lp.az) <= 90.0), default=0.0), name
