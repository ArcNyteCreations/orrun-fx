# SPDX-License-Identifier: GPL-3.0-or-later
"""Installing components: unpacking, markers, models, bundled copies, environment, GitHub releases."""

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
                              licence_url="https://example.org", source="url", dest="{components}/models/" + cid,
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


def test_a_program_using_the_old_copy_keeps_it_whole(server, home, monkeypatch):
    """Windows refuses to move a folder with an open DLL in it: the reinstall fails, the old copy still works."""
    c = archive_component(server)
    st = store.install(c)
    dest, real = Path(st.dest), os.replace

    def in_use(a, b):
        if Path(a) == dest:
            raise PermissionError(5, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(store.os, "replace", in_use)
    with pytest.raises(PermissionError, match="is in use"):
        store.install(c)
    assert store.status(c).installed
    assert sorted(p.name for p in dest.parent.iterdir()) == ["1.0"]


def test_a_failed_swap_puts_the_old_copy_back(tmp_path, monkeypatch):
    dest, staging, real = tmp_path / "1.0", tmp_path / "1.0.staging", os.replace
    for d, text in ((dest, "old"), (staging, "new")):
        (d / "models").mkdir(parents=True)
        (d / "lib").write_text(text)
    (dest / "models" / "mine").write_text("mine")

    def fails(a, b):
        if Path(a) == staging:
            raise OSError("disk")
        return real(a, b)

    monkeypatch.setattr(store.os, "replace", fails)
    with pytest.raises(OSError, match="disk"):
        store._swap_in(staging, dest, ["models"])
    assert (dest / "lib").read_text() == "old" and (dest / "models" / "mine").read_text() == "mine"
    monkeypatch.setattr(store.os, "replace", real)
    (staging / "models").mkdir(exist_ok=True)
    store._swap_in(staging, dest, ["models"])
    assert (dest / "lib").read_text() == "new" and (dest / "models" / "mine").read_text() == "mine"
    assert not dest.with_name("1.0.old").exists()


def test_install_missing_skips_what_is_there(server, home, monkeypatch):
    from orrunfx.components import cli

    c = archive_component(server)
    monkeypatch.setattr(cli, "load", lambda: manifest.Manifest((c,), {}))
    asked = []
    monkeypatch.setattr(cli, "install_many", lambda comps, *a, **k: asked.append([x.id for x in comps]) or {})
    assert cli.main(["install", "--missing", c.id]) == 0
    store.install(c)
    assert cli.main(["install", "--missing", c.id]) == 0
    assert asked == [[c.id], []]


def test_bundled_copy_counts_and_survives_a_move(server, home, tmp_path, monkeypatch):
    c = archive_component(server)
    build = tmp_path / "build" / "components"
    store.install(c, home=build)
    shipped = tmp_path / "Program Files" / "Orrastra" / "components"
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


def test_settings_merge(home):
    store.write_settings({"last_tab": "Tools"})
    store.write_settings({"first_run_offered": True})
    assert store.read_settings() == {"last_tab": "Tools", "first_run_offered": True}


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


def test_a_7z_unpacks_with_7zip(tmp_path):
    """mesa-dist-win packs with BCJ2, which no Python library reads: 7-Zip's own program unpacks .7z (CI has it)."""
    import subprocess

    exe = store.seven_zip_program()
    if exe is None:
        pytest.skip("no 7-Zip program here")
    src = tmp_path / "src"
    for rel, data in (("x64/opengl32.dll", b"gl"), ("x64/libgallium_wgl.dll", b"gallium"), ("x86/opengl32.dll", b"o")):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
    archive = tmp_path / "mesa.7z"
    subprocess.run([exe, "a", "-mf=BCJ2", str(archive), "x64", "x86"], cwd=src, check=True, capture_output=True)
    out = tmp_path / "out"
    rules = {"strip": "x64/", "keep": ["opengl32.dll", "libgallium_wgl.dll"]}
    assert sorted(store._unpack(archive, out, rules)) == ["libgallium_wgl.dll", "opengl32.dll"]
    assert (out / "opengl32.dll").read_bytes() == b"gl" and not (out / "x86").exists()


def test_update_keeps_preserved_folders(server, home):
    """`preserve` (folders an update keeps, such as models the user added) on a plain zip tool."""
    c = archive_component(server)
    from dataclasses import replace

    c = replace(c, preserve=("user",), version="1.0", dest="{components}/tool/keep")
    store.install(c)
    mine = home / "tool" / "keep" / "user" / "mine.bin"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"mine")
    data = make_zip({"pkg/lib/windows-x64/phonon.dll": b"win2", "pkg/lib/linux-x64/libphonon.so": b"lin2",
                     "pkg/lib/osx/libphonon.dylib": b"mac2", "pkg/NOTICE": b"n2"})
    name, sha, size = server.add("pkg2.zip", data)
    c = replace(c, version="2.0", files=(replace(c.files[0], url=f"{server.url}/{name}", sha256=sha, size=size),))
    st = store.install(c)
    assert st.installed and (home / "tool" / "keep" / "NOTICE").read_bytes() == b"n2"
    assert mine.read_bytes() == b"mine"
