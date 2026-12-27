# SPDX-License-Identifier: GPL-3.0-or-later
"""Is there a newer Orrastra on my release channel? (docs/RELEASES.md)

Releases are GitHub releases of this repository tagged ``v<version>`` (SemVer). Two channels:

* **preview**: every release, pre-releases (``-rc.N``, ``-beta.N``) included. Pre-release builds use it.
* **stable**: releases that are not marked pre-release.

The same repository also publishes other builds (the compiled core's wheels, say); anything not tagged ``v<version>``
is ignored. The check reads GitHub's public release list once, with a short timeout, and never downloads or
installs anything: it only says which version is newer and links its release page.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from . import __version__

RELEASES = "https://api.github.com/repos/ArcNyteCreations/orrun-fx/releases"
RELEASES_PAGE = "https://github.com/ArcNyteCreations/orrun-fx/releases"
TAG_PREFIX = "v"
CHANNELS = ("preview", "stable")
TIMEOUT = 10  # seconds: a check must never hold the app up
PER_PAGE = 100
PAGES = 5  # at most this many pages of releases are read
USER_AGENT = "orrunfx-update-check"

_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")


@dataclass(frozen=True, order=False)
class Version:
    """A SemVer version, compared the SemVer way: 0.1.0-rc.1 < 0.1.0-rc.2 < 0.1.0 < 0.1.1."""

    major: int
    minor: int
    patch: int
    pre: tuple = ()  # ("rc", 1); () for a final release

    @classmethod
    def parse(cls, text: str) -> Version:
        m = _SEMVER.match(text.strip().removeprefix(TAG_PREFIX))
        if not m:
            raise ValueError(f"not a SemVer version: {text!r}")
        pre = tuple(int(p) if p.isdigit() else p for p in m.group(4).split(".")) if m.group(4) else ()
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)), pre)

    @property
    def prerelease(self) -> bool:
        return bool(self.pre)

    def _key(self) -> tuple:
        # a final release sorts after its pre-releases; numeric identifiers sort before text ones (SemVer 11.4)
        pre = tuple((0, p, "") if isinstance(p, int) else (1, 0, p) for p in self.pre)
        return (self.major, self.minor, self.patch, not self.pre, pre)

    def __lt__(self, other: Version) -> bool:
        return self._key() < other._key()

    def __le__(self, other: Version) -> bool:
        return self._key() <= other._key()

    def __gt__(self, other: Version) -> bool:
        return self._key() > other._key()

    def __ge__(self, other: Version) -> bool:
        return self._key() >= other._key()

    def __str__(self) -> str:
        core = f"{self.major}.{self.minor}.{self.patch}"
        return core + ("-" + ".".join(map(str, self.pre)) if self.pre else "")


def current() -> Version:
    return Version.parse(__version__)


def default_channel(version: Version | None = None) -> str:
    """A pre-release build follows the preview channel; a stable build the stable one."""
    return "preview" if (version or current()).prerelease else "stable"


@dataclass(frozen=True)
class Release:
    version: Version
    tag: str
    url: str  # its release page
    name: str = ""


def _release(item: dict) -> Release | None:
    tag = str(item.get("tag_name") or "")
    if not tag.startswith(TAG_PREFIX) or item.get("draft"):
        return None
    try:
        v = Version.parse(tag)
    except ValueError:
        return None
    if v.prerelease != bool(item.get("prerelease")):
        return None  # a tag that disagrees with its own release page is not trusted either way
    return Release(v, tag, str(item.get("html_url") or f"{RELEASES_PAGE}/tag/{tag}"), str(item.get("name") or ""))


def newest(releases: list[dict], channel: str, than: Version | None = None) -> Release | None:
    """The newest release on ``channel`` that is newer than ``than`` (default: this build), or None."""
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}; one of {', '.join(CHANNELS)}")
    than = than or current()
    best = None
    for item in releases:
        r = _release(item) if isinstance(item, dict) else None
        if r is None or (channel == "stable" and r.version.prerelease):
            continue
        if r.version > than and (best is None or r.version > best.version):
            best = r
    return best


def _fetch(url: str) -> Any:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as r:  # noqa: S310
        return json.loads(r.read(4 << 20))


@dataclass(frozen=True)
class Result:
    channel: str
    current: str
    newer: Release | None = None
    error: str = ""  # the check failed (offline, rate limited): say so, never as "up to date"

    def message(self) -> str:
        if self.error:
            return f"Could not check for updates ({self.error})."
        if self.newer:
            return f"Orrastra {self.newer.version} is out on the {self.channel} channel (you have {self.current})."
        return f"Orrastra {self.current} is the newest on the {self.channel} channel."


def check(channel: str | None = None, fetch: Callable[[str], Any] = _fetch) -> Result:
    """Ask GitHub for the release list and say whether a newer version is out on ``channel``."""
    channel = channel or default_channel()
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}; one of {', '.join(CHANNELS)}")
    if os.environ.get("ORRUNFX_NO_UPDATE_CHECK"):
        return Result(channel, __version__, error="turned off by ORRUNFX_NO_UPDATE_CHECK")
    items: list = []
    for page in range(1, PAGES + 1):  # newest first; other builds share the list, so read on to the app's own
        try:
            got = fetch(f"{RELEASES}?per_page={PER_PAGE}&page={page}")
        except Exception as e:  # noqa: BLE001 (offline, proxy, rate limit, bad JSON: all are "could not check")
            return Result(channel, __version__, error=f"{type(e).__name__}: {e}"[:200])
        if not isinstance(got, list):
            return Result(channel, __version__, error="GitHub sent an unexpected answer")
        items += got
        if len(got) < PER_PAGE or any(_release(i) for i in got if isinstance(i, dict)):
            break
    return Result(channel, __version__, newest(items, channel))


__all__ = ["CHANNELS", "RELEASES", "Release", "Result", "Version", "check", "current", "default_channel", "newest"]
