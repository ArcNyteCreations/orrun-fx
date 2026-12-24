# SPDX-License-Identifier: GPL-3.0-or-later
"""Subtitle files, .srt and .vtt, both ways: [(start, end, text)] in seconds."""

from __future__ import annotations

import html
import re
from pathlib import Path

from .model import StoryError

_TIME = re.compile(r"\s*(?:(\d+):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})")
_KEEP = re.compile(r"<(/?)([bBiIuU])(?:\.[^>]*)?>")
_TAG = re.compile(r"</?(?:[bius]|font|c|v|lang|ruby|rt)(?:[ .=][^>]*)?/?>|<\d[\d:.]*>|\{\\[^}]*\}", re.IGNORECASE)
MOST = 16 * 2**20


def _stamp(t: float, dot: str) -> str:
    ms = int(round(max(t, 0.0) * 1000))
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}{dot}{ms % 1000:03d}"


def _seconds(h, m, s, f) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(f.ljust(3, "0")) / 1000


def text_of(rows, kind: str) -> str:
    """A subtitle file's text. ``[b]`` and its kind become the file's own marks."""
    web = kind == "vtt"
    out = ["WEBVTT\n"] if web else []
    for i, (a, b, text) in enumerate(rows, 1):
        lines = [ln for ln in text.replace("\r", "").split("\n") if ln.strip()]  # (an empty line would end it)
        t = "\n".join(lines).replace("-->", "→")
        if web:
            t = html.escape(t, quote=False)
        t = re.sub(r"\[(/?)([biu])\]", r"<\1\2>", t)
        t = re.sub(r"\[/?sc\]", "", t)
        dot = "." if web else ","
        out.append(("" if web else f"{i}\n") + f"{_stamp(a, dot)} --> {_stamp(b, dot)}\n{t}\n")
    return "\n".join(out)


def parse(text: str) -> list[tuple[float, float, str]]:
    web = text.lstrip("\ufeff \n").startswith("WEBVTT")
    rows = []
    for block in re.split(r"\n[ \t]*\n", text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")):
        lines = block.strip("\n").split("\n")
        at, found = next(((i, m) for i, ln in enumerate(lines[:3]) if (m := _TIME.match(ln))), (0, None))
        if found is None:
            continue
        g = found.groups()
        a, b = _seconds(*g[:4]), _seconds(*g[4:])
        t = _TAG.sub("", _KEEP.sub(lambda m: f"[{m[1]}{m[2].lower()}]", "\n".join(lines[at + 1 :]))).strip()
        t = html.unescape(t) if web else t
        if t and b > a:
            rows.append((a, b, t))
    return sorted(rows)


def read(path) -> list[tuple[float, float, str]]:
    path = Path(path).expanduser()
    try:
        if path.stat().st_size > MOST:
            raise StoryError(f"{path.name} is too large for a subtitle file")
        raw = path.read_bytes()
    except OSError as e:
        raise StoryError(f"could not read {path}: {e.strerror or e}") from None
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", "replace")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", "replace")
    rows = parse(text)
    if not rows:
        raise StoryError(f"{path.name} holds no subtitles (.srt or .vtt)")
    return rows


def write(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text_of(rows, "vtt" if path.suffix.lower() == ".vtt" else "srt"), "utf-8", newline="\n")
    return path
