# SPDX-License-Identifier: GPL-3.0-or-later
"""components.toml: the shipped list is valid, and the rules catch the mistakes people make."""

import pytest

from orrunfx.components import manifest

GOOD = """
[[component]]
id = "x"
name = "X"
purpose = "p"
group = "G"
product = "orrun-fx"
licence = "MIT"
licence_url = "https://example.org"
source = "url"
dest = "{components}/x"
redistribute = true
bundle = true
[[component.files]]
url = "https://example.org/x.bin"
sha256 = "%s"
size = 10
path = "x.bin"
""" % ("a" * 64)


def test_shipped_manifest_is_valid():
    m = manifest.load()
    assert {"zozo", "steam-audio"} <= {c.id for c in m}
    for c in m:
        assert c.size > 0, c.id
        assert not c.bundle or c.redistribute, c.id


def test_good_entry_parses():
    c = manifest.parse("schema = 1\n" + GOOD).components[0]
    assert c.size == 10 and c.bundle and c.platforms == manifest.PLATFORMS


@pytest.mark.parametrize("change, why", [
    (("redistribute = true", "redistribute = false"), "bundle = true needs redistribute"),
    (("https://example.org/x.bin", "http://example.org/x.bin"), "not https"),
    (('sha256 = "' + "a" * 64, 'sha256 = "' + "A" * 64), "sha256"),
    (("size = 10", "size = 0"), "size"),
    (('path = "x.bin"', 'path = "../x.bin"'), "inside dest"),
    (('dest = "{components}/x"', 'dest = "C:/x"'), "dest must start"),
    (('dest = "{components}/x"', 'dest = "{comfyui}/x"'), "dest must start"),  # ComfyUI dropped (PRE_RELEASE 2.5)
    (('group = "G"', 'group = "G"\nhidden = ""'), "hidden must say why"),
    (('group = "G"', 'group = "G"\nhidden = "paused"\nrequired = true'), "hidden component can't be required"),
    (('product = "orrun-fx"', 'product = "houdini"'), "product"),
    (('source = "url"', 'source = "ftp"'), "source"),
    (('licence = "MIT"', 'licence = ""'), "licence is required"),
    (('group = "G"', 'group = "G"\nsize_mb = 3'), "unknown fields"),
    (('id = "x"', 'id = "X Y"'), "ids are"),
])
def test_rules(change, why):
    with pytest.raises(manifest.ManifestError, match=why):
        manifest.parse("schema = 1\n" + GOOD.replace(*change))


def test_duplicate_ids():
    with pytest.raises(manifest.ManifestError, match="duplicate"):
        manifest.parse("schema = 1\n" + GOOD + GOOD)


def test_github_release_needs_a_picker():
    text = GOOD.split("[[component.files]]")[0].replace('source = "url"', 'source = "github-release"\nrepo = "a/b"')
    with pytest.raises(manifest.ManifestError, match="asset"):
        manifest.parse("schema = 1\n" + text)


def test_override_file(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"
    p.write_text("schema = 1\n" + GOOD)
    monkeypatch.setenv("ORRUNFX_COMPONENTS_MANIFEST", str(p))
    assert [c.id for c in manifest.load()] == ["x"]


def test_what_the_candidate_offers():
    """PRE_RELEASE.md 2.5: no ComfyUI/SDXL/IP-Adapter set, and the paused film-audio models are hidden."""
    m = manifest.load()
    ids = {c.id for c in m}
    assert not ids & {"comfyui", "comfyui-ipadapter-plus", "realvisxl-v5", "controlnet-union-sdxl",
                      "ip-adapter-plus-sdxl", "clip-vision-vit-h"}
    paused = {"qwen3-tts", "humaneness-vc", "meanvc", "stable-audio-3-sfx"}
    assert {c.id for c in m if c.hidden} == paused
    for plat in manifest.PLATFORMS:
        offered = {c.id for c in m.for_platform(plat)}
        assert not offered & paused
        assert paused & {c.id for c in m.for_platform(plat, include_hidden=True)} == {
            c.id for c in m if c.id in paused and c.supported(plat)}


def test_hidden_entry_parses():
    c = manifest.parse("schema = 1\n" + GOOD.replace('group = "G"', 'group = "G"\nhidden = "paused"'))
    assert c.components[0].hidden == "paused" and c.for_platform() == []
