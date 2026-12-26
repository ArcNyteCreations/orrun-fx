"""SEC-5 (review 2026-12-13): the ZOZO installer used to unpack (and the app import) whatever "latest" served."""
import hashlib
import io
import json
import zipfile

import pytest

from orrunfx.components import fetch
from orrunfx.solvers import cloth_zozo


def _zip() -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("zozo/frontend/__init__.py", "")
    return b.getvalue()


def _serve(monkeypatch, data: bytes, digest: str):
    name = "ppf-contact-solver-orrunfx-zozo-test-win64.zip"
    rel = {"tag_name": "zozo-test", "draft": False, "assets": [
        {"name": name, "size": len(data), "digest": f"sha256:{digest}", "browser_download_url": "https://x/" + name}]}

    def urlopen(req, timeout=None):
        assert timeout, "every download has a timeout"
        url = req.full_url
        return io.BytesIO(json.dumps(rel).encode() if "api.github.com" in url else data)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(cloth_zozo, "pick_asset", lambda names: name)


def test_a_file_with_the_wrong_hash_is_never_unpacked(tmp_path, monkeypatch):
    data = _zip()
    _serve(monkeypatch, data, "0" * 64)
    with pytest.raises(fetch.DownloadError, match="sha256"):
        cloth_zozo.install(str(tmp_path), tag="zozo-test")
    assert not (tmp_path / "zozo").exists() and not (tmp_path / ".orrunfx-zozo").exists()


def test_a_file_with_the_published_hash_installs(tmp_path, monkeypatch):
    data = _zip()
    _serve(monkeypatch, data, hashlib.sha256(data).hexdigest())
    root = cloth_zozo.install(str(tmp_path), tag="zozo-test")
    assert root.endswith("zozo") and (tmp_path / ".orrunfx-zozo").read_text().endswith(".zip")


def test_the_pinned_release_is_fetched_without_asking_githubs_api(tmp_path, monkeypatch):
    """GitHub answers 403 to an address that asks its API too often; the list already names the pinned files."""
    asked = []

    def urlopen(req, timeout=None):
        asked.append(req.full_url)
        return io.BytesIO(_zip())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(fetch.DownloadError, match="nothing was unpacked"):  # the pinned hash still holds
        cloth_zozo.install(str(tmp_path))
    assert len(asked) == 1 and "/releases/download/zozo-" in asked[0] and "api.github.com" not in asked[0]
