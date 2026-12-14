# SPDX-License-Identifier: GPL-3.0-or-later
"""The update check (orrunfx/updates.py, docs/RELEASES.md): SemVer order, channels, and GitHub's release list."""

import pytest

from orrunfx import updates as U
from orrunfx.updates import Version as V


def rel(tag, prerelease=None, draft=False):
    pre = ("-" in tag) if prerelease is None else prerelease
    return {"tag_name": tag, "prerelease": pre, "draft": draft, "html_url": f"https://example.invalid/{tag}"}


def test_semver_order():
    order = ["0.1.0-alpha.1", "0.1.0-rc.1", "0.1.0-rc.2", "0.1.0-rc.10", "0.1.0", "0.1.1", "0.2.0-rc.1", "1.0.0"]
    parsed = [V.parse(t) for t in order]
    assert parsed == sorted(parsed)
    assert [str(v) for v in parsed] == order
    assert V.parse("v0.1.0-rc.1") == V.parse("0.1.0-rc.1+ci.42")  # tag prefix and build metadata don't count
    assert V.parse("0.1.0-rc.1").prerelease and not V.parse("0.1.0").prerelease
    for bad in ("0.1", "zozo-0.9", "0.1.0rc1", ""):
        with pytest.raises(ValueError):
            V.parse(bad)


def test_default_channel_follows_the_build():
    assert U.default_channel(V.parse("0.1.0-rc.1")) == "preview"
    assert U.default_channel(V.parse("0.1.0")) == "stable"


def test_newest_per_channel():
    items = [rel("v0.1.0-rc.1"), rel("v0.1.0-rc.2"), rel("v0.0.9"), rel("zozo-0.9.3", True), rel("v0.2.0-rc.1", draft=True),
             rel("v9.0.0", prerelease=False) | {"tag_name": "nightly"}, "not a dict"]
    here = V.parse("0.1.0-rc.1")
    assert U.newest(items, "preview", here).tag == "v0.1.0-rc.2"
    assert U.newest(items, "stable", here) is None  # 0.0.9 is older; pre-releases are not on stable
    assert U.newest(items, "stable", V.parse("0.0.1")).tag == "v0.0.9"
    assert U.newest(items, "preview", V.parse("0.1.0-rc.2")) is None  # up to date
    with pytest.raises(ValueError):
        U.newest(items, "nightly", here)


def test_tag_and_prerelease_flag_must_agree():
    # a "v0.2.0-rc.1" published as a full release, or a "v0.2.0" marked pre-release, is skipped
    items = [rel("v0.2.0-rc.1", prerelease=False), rel("v0.2.0", prerelease=True)]
    assert U.newest(items, "preview", V.parse("0.1.0")) is None


def test_check_never_says_up_to_date_when_it_failed(monkeypatch):
    monkeypatch.delenv("ORRUNFX_NO_UPDATE_CHECK", raising=False)

    def offline(url):
        raise OSError("no network")

    r = U.check("preview", fetch=offline)
    assert r.error and r.newer is None and "Could not check" in r.message()
    r = U.check("preview", fetch=lambda url: {"message": "API rate limit exceeded"})
    assert r.error
    seen = []
    r = U.check("preview", fetch=lambda url: seen.append(url) or [rel("v99.0.0-rc.1")])
    assert seen[0].startswith(U.RELEASES) and r.newer.tag == "v99.0.0-rc.1" and "99.0.0-rc.1" in r.message()
    r = U.check("stable", fetch=lambda url: [rel("v99.0.0-rc.1")])
    assert not r.error and r.newer is None and "newest on the stable channel" in r.message()
    monkeypatch.setenv("ORRUNFX_NO_UPDATE_CHECK", "1")
    assert U.check("preview", fetch=lambda url: pytest.fail("must not ask GitHub")).error


def test_reads_past_a_page_of_zozo_builds(monkeypatch):
    monkeypatch.delenv("ORRUNFX_NO_UPDATE_CHECK", raising=False)
    pages = {1: [rel(f"zozo-0.{i}", True) for i in range(U.PER_PAGE)], 2: [rel("v99.0.0-rc.1")] + [rel("zozo-x", True)] * 5}
    asked = []

    def fetch(url):
        page = int(url.rsplit("page=", 1)[1])
        asked.append(page)
        return pages.get(page, [])

    r = U.check("preview", fetch=fetch)
    assert asked == [1, 2] and r.newer.tag == "v99.0.0-rc.1"
