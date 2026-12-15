# SPDX-License-Identifier: GPL-3.0-or-later
"""Installing components: unpacking, markers, ComfyUI models, bundled copies, environment, GitHub releases."""

import json
import os
import threading
from pathlib import Path

import pytest

from orrunfx.components import fetch, manifest, store

from .conftest import make_zip


def archive_component(server, keep='["lib/{steam_platform}/*", "NOTICE"]', extra=""):
    data = make_zip({"pkg/lib/windows-x64/phonon.dll": b"win", "pkg/lib/linux-x64/libphonon.so": b"lin",
                     "pkg/lib/osx/libphonon.dylib": b"mac", "pkg/NOTICE": b"n", "pkg/docs/big.pdf": b"x" * 100})
    name, sha, size = server.add("pkg.zip", data)
    text = f"""schema = 1
[[component]]
id = "tool"
name = "Tool"
purpose = "p"
group = "G"
product = "orrun-fx"
licence = "Apache-2.0"
licence_url = "https://example.org/l"
source = "url"
version = "1.0"
dest = "{{components}}/tool/1.0"
env = {{ TOOL_HOME = "{{components}}/tool", TOOL_ROOT = "{{found:NOTICE}}" }}
{extra}
[[component.files]]
url = "https://example.org/pkg.zip"
sha256 = "{sha}"
size = {size}
extract = {{ strip = "pkg/", keep = {keep} }}
"""
    c = manifest.parse(text).components[0]
    from dataclasses import replace

    return replace(c, files=(replace(c.files[0], url=f"{server.url}/{name}"),))


def model_component(server, data=b"weights" * 1000, cid="model", fname="m.safetensors"):
    name, sha, size = server.add(fname, data)
    return manifest.Component(id=cid, name="M", purpose="p", group="AI", product="insideout", licence="MIT",
                              licence_url="https://example.org", source="url", dest="{comfyui}/models/checkpoints",
                              files=(manifest.FileSpec(f"{server.url}/{name}", sha, size, path=fname),))


def test_archive_keeps_only_this_platform(server, home):
    c = archive_component(server)
    events = []
    st = store.install(c, events.append)
    sub = manifest.platform_tokens()["steam_platform"]
    dest = home / "tool" / "1.0"
    kept = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert kept == sorted([f"lib/{sub}/" + {"windows-x64": "phonon.dll", "linux-x64": "libphonon.so",
                                             "osx": "libphonon.dylib"}[sub], "NOTICE"])
    assert st.installed and st.where == "user" and st.version == "1.0"
    assert [e.state for e in events][0] == "resolving" and events[-1].state == "done"
    assert not (home / ".cache" / "tool").exists()  # the archive is deleted once unpacked
    marker = json.loads((home / ".markers" / "tool.json").read_text())
    assert marker["dest"] == "tool/1.0"  # relative, so a bundled copy still works after it moves


def test_environment_points_at_the_install(server, home, monkeypatch):
    c = archive_component(server)
    st = store.install(c)
    env = store.env_for(c, st)
    assert env == {"TOOL_HOME": str(home / "tool"), "TOOL_ROOT": str(home / "tool" / "1.0")}
    m = manifest.Manifest((c,), {})
    monkeypatch.delenv("TOOL_HOME", raising=False)
    monkeypatch.setenv("TOOL_ROOT", "/mine")
    set_now = store.activate(m)
    assert set_now == {"TOOL_HOME": str(home / "tool")}
    assert os.environ["TOOL_ROOT"] == "/mine"  # what the user set wins


def test_deleted_files_mean_not_installed(server, home):
    c = archive_component(server)
    store.install(c)
    (home / "tool" / "1.0" / "NOTICE").unlink()
    assert not store.status(c).installed


def test_models_go_into_comfyui_and_leave_other_files_alone(server, home, tmp_path):
    other = tmp_path / "ComfyUI" / "models" / "checkpoints" / "mine.safetensors"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"keep me")
    c = model_component(server)
    st = store.install(c)
    assert st.installed and (other.parent / "m.safetensors").read_bytes() == b"weights" * 1000
    assert store.uninstall(c)
    assert other.read_bytes() == b"keep me" and not (other.parent / "m.safetensors").exists()
    assert not store.status(c).installed


def test_bundled_copy_counts_and_survives_a_move(server, home, tmp_path, monkeypatch):
    c = archive_component(server)
    build = tmp_path / "build" / "components"
    store.install(c, home=build)
    shipped = tmp_path / "Program Files" / "orrun-fx" / "components"
    shipped.parent.mkdir(parents=True)
    build.rename(shipped)
    monkeypatch.setenv("ORRUNFX_BUNDLED_COMPONENTS", str(shipped))
    st = store.status(c)
    assert st.installed and st.where == "bundled" and st.dest == str(shipped / "tool" / "1.0")
    assert store.env_for(c, st)["TOOL_HOME"] == str(shipped / "tool")
    assert not store.uninstall(c)  # never removes what the installer shipped
    assert store.status(c).installed


def test_one_failure_does_not_stop_the_others(server, home):
    good = model_component(server)
    bad = model_component(server, cid="bad", fname="bad.safetensors")
    from dataclasses import replace

    bad = replace(bad, files=(replace(bad.files[0], sha256="1" * 64),))
    events = []
    res = store.install_many([good, bad], events.append, workers=2)
    assert res["model"] is None and "sha256" in res["bad"]
    assert {e.id for e in events if e.state == "failed"} == {"bad"}
    assert store.status(good).installed and not store.status(bad).installed


def test_cancel_reports_cancelled(server, home, monkeypatch):
    monkeypatch.setattr(fetch, "CHUNK", 1024)
    c = model_component(server, data=os.urandom(2_000_000))
    cancel = threading.Event()

    def emit(e):
        if e.state == "downloading" and e.done > 10_000:
            cancel.set()

    res = store.install_many([c], emit, cancel)
    assert res == {"model": "cancelled"}
    assert not store.status(c).installed


def test_zip_that_climbs_out_is_refused(server, home):
    data = make_zip({"pkg/../../evil.txt": b"x"})
    name, sha, size = server.add("evil.zip", data)
    c = manifest.Component(id="evil", name="E", purpose="p", group="G", product="orrun-fx", licence="MIT",
                           licence_url="https://e.org", source="url", dest="{components}/evil",
                           files=(manifest.FileSpec(f"{server.url}/{name}", sha, size,
                                                    extract={"strip": "pkg/", "keep": ["*"]}),))
    with pytest.raises(fetch.DownloadError, match="outside"):
        store.install(c)
    assert not (home.parent / "evil.txt").exists()


def _latest(c):
    """The zozo entry following the newest release (the shipped list pins a tag and its hashes)."""
    from dataclasses import replace

    return replace(c, tag="latest", asset_sha256=None)


def test_release_files_without_a_hash_are_refused_and_pins_win():
    """SEC-5 (review 2026-12-13): a release asset with no sha256 used to download unchecked."""
    c = manifest.load().get("zozo")
    name, pin = next(iter(c.asset_sha256.items()))
    assert store.release_sha256(c, name, {"digest": ""}) == pin
    with pytest.raises(fetch.DownloadError, match="not the one components.toml pins"):
        store.release_sha256(c, name, {"digest": "sha256:" + "0" * 64})
    with pytest.raises(fetch.DownloadError, match="pins no sha256"):
        store.release_sha256(c, "other.zip", {"digest": "sha256:" + "0" * 64})
    with pytest.raises(fetch.DownloadError, match="none pinned, none published"):
        store.release_sha256(_latest(c), name, {})
    assert store.release_sha256(_latest(c), name, {"digest": "sha256:" + "a" * 64}) == "a" * 64


def test_a_pinned_tag_needs_its_hashes():
    import re

    text = re.sub(r"^asset_sha256 = .*$", "", manifest.manifest_text(), count=1, flags=re.M)
    with pytest.raises(manifest.ManifestError, match="needs asset_sha256"):
        manifest.parse(text)


def test_github_release_picks_the_asset_and_trusts_its_digest(server, home, monkeypatch):
    data = make_zip({"zozo-win/frontend/__init__.py": b"", "zozo-win/target/x": b"bin"})
    name, sha, size = server.add("zozo-win64.zip", data)
    releases = [
        {"tag_name": "addon-1", "draft": False, "assets": [{"name": "addon.zip"}]},
        {"tag_name": "2026-12-11", "draft": False, "assets": [
            {"name": "zozo-win64.zip", "size": size, "digest": f"sha256:{sha}",
             "browser_download_url": f"{server.url}/{name}"},
            {"name": "zozo-linux-x86_64.tar.gz", "size": 1, "browser_download_url": "x"}]},
    ]
    monkeypatch.setattr(store, "_github_json", lambda url: releases)
    c = _latest(manifest.load().get("zozo"))
    monkeypatch.setattr(store, "_picker", lambda spec: lambda names: "zozo-win64.zip")
    st = store.install(c)
    assert st.version == "2026-12-11"
    assert store.env_for(c, st) == {"ORRUNFX_ZOZO_ROOT": str(Path(st.dest) / "zozo-win")}


def test_zozo_picker_is_the_solver_one():
    from orrunfx.solvers import cloth_zozo

    assert store._picker(manifest.load().get("zozo").asset) is cloth_zozo.pick_asset


def test_settings_remember_the_comfyui_folder(home, monkeypatch, tmp_path):
    monkeypatch.delenv("ORRUNFX_COMFYUI")
    store.write_settings({"comfyui": str(tmp_path / "C")})
    store.write_settings({"first_run_offered": True})
    assert store.comfyui_dir() == tmp_path / "C"
    assert store.read_settings()["first_run_offered"] is True


def test_missing_required_lists_what_the_app_needs(home):
    m = manifest.load()
    ids = {c.id for c in store.missing_required(m)}
    assert ids == {c.id for c in m.for_platform() if c.required and c.product == "orrun-fx"}


def test_zozo_self_contained_marker_is_dropped(server, home, monkeypatch):
    data = make_zip({"zozo-win/frontend/__init__.py": b"", "zozo-win/.ppf-selfcontained": b"",
                     "zozo-win/target/x": b"bin"})
    name, sha, size = server.add("zozo-win64.zip", data)
    monkeypatch.setattr(store, "_github_json", lambda url: [{"tag_name": "t", "draft": False, "assets": [
        {"name": name, "size": size, "digest": f"sha256:{sha}", "browser_download_url": f"{server.url}/{name}"}]}])
    monkeypatch.setattr(store, "_picker", lambda spec: lambda names: name)
    c = _latest(manifest.load().get("zozo"))
    st = store.install(c)
    root = Path(st.dest) / "zozo-win"
    assert (root / "frontend" / "__init__.py").exists() and not (root / ".ppf-selfcontained").exists()
    assert store.status(c).installed  # the marker's file list no longer names the dropped file


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_settings_are_written_whole_and_private(home):
    """PRI-8/9 (review 2026-12-13): settings.json holds the Hugging Face token; a torn write lost it, and it was
    readable by every user on the machine."""
    store.write_settings({"hf_token": "hf_test_not_a_real_token"})
    p = store.settings_path()
    assert p.stat().st_mode & 0o077 == 0
    assert store.read_settings()["hf_token"] == "hf_test_not_a_real_token"
    assert not [x for x in p.parent.iterdir() if x.name.endswith(".tmp")]


def test_a_7z_that_py7zr_cannot_read_unpacks_with_7zip(tmp_path, monkeypatch):
    """mesa-dist-win packs with BCJ2, which py7zr refuses: 7-Zip's own program unpacks it (CI runners have it)."""
    py7zr = pytest.importorskip("py7zr")
    if store.seven_zip_program() is None:
        pytest.skip("no 7-Zip program here")
    archive = tmp_path / "mesa.7z"
    with py7zr.SevenZipFile(archive, "w") as z:
        z.writestr(b"gl", "x64/opengl32.dll")
        z.writestr(b"gallium", "x64/libgallium_wgl.dll")
        z.writestr(b"other", "x86/opengl32.dll")

    def refuse(self, *a, **k):
        raise py7zr.exceptions.UnsupportedCompressionMethodError(b"\x03\x03\x01\x1b", "BCJ2 filter is not supported")

    monkeypatch.setattr(py7zr.SevenZipFile, "extract", refuse)
    out = tmp_path / "out"
    rules = {"strip": "x64/", "keep": ["opengl32.dll", "libgallium_wgl.dll"]}
    assert sorted(store._unpack(archive, out, rules)) == ["libgallium_wgl.dll", "opengl32.dll"]
    assert (out / "opengl32.dll").read_bytes() == b"gl" and not (out / "x86").exists()
