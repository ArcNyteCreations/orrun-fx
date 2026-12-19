# SPDX-License-Identifier: GPL-3.0-or-later
"""Download the prebuilt orrunfx-core wheel of one release (core-wheel-<tree hash>) into a folder.

usage: fetch_wheel.py TAG PLATFORM_KEY OWNER/REPO DEST_DIR   (exit 1 when there is none: the caller builds)
Standard library only, so it runs in any venv. GH_TOKEN is optional (the repository is public)."""

from __future__ import annotations

import json
import os
import sys
import urllib.request


def main(tag: str, key: str, repo: str, dest: str) -> int:
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "orrunfx-ci"},
    )
    if os.environ.get("GH_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            assets = json.load(r)["assets"]
    except Exception as e:  # no release yet, offline, rate limit: the caller builds instead
        print(f"no prebuilt wheel for {tag}: {e}")
        return 1
    hit = [a for a in assets if a["name"].endswith(".whl") and key in a["name"]]
    if not hit:
        print(f"release {tag} has no wheel for {key}")
        return 1
    name = hit[0]["name"]
    urllib.request.urlretrieve(hit[0]["browser_download_url"], os.path.join(dest, name))
    print("downloaded", name)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
