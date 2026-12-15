# SPDX-License-Identifier: GPL-3.0-or-later
"""docs/CACHE_FORMATS.md names the version mark of every cache and stream format, as the code writes it.

A format change must come with a new mark (and a reader for the old one), which then fails here until the page
says so too (PRE_RELEASE 2.4)."""

from pathlib import Path

DOC = (Path(__file__).resolve().parents[1] / "docs" / "CACHE_FORMATS.md").read_text(encoding="utf-8")


def test_every_version_mark_is_on_the_page():
    from orrunfx.core import framecache, meshstream, nodecache, stream

    assert f"`{framecache.MAGIC.decode()}`" in DOC
    assert f"`{stream.FORMAT}`" in DOC and "| **Stable** |" in DOC.split(stream.FORMAT, 1)[1].split("\n", 1)[0]
    assert f"`{meshstream.FORMAT}`" in DOC
    assert nodecache.MAGIC.startswith(b"ORNC\x00\x01") and "`ORNC\\x00\\x01`" in DOC
