# SPDX-License-Identifier: GPL-3.0-or-later
"""The field playbook (``playbook.md``): how to use Unified Fields in a film scene, with one worked example.

One source, three readers: people (the lesson in the app, ``orrunfx.app.lesson``), AI agents (the MCP resource
``orrunfx://playbook`` and a file beside the installed skill) and the tests, which run every step's script in order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources

_MAKES = re.compile(r"\*\*Makes:\*\* `(\w+)`")
_PICTURE = re.compile(r"!\[[^\]]*\]\((\w+\.jpg)\)\n+")
_CODE = re.compile(r"```python\n(.*?)```\n?", re.S)


@dataclass(frozen=True)
class Step:
    title: str
    text: str  # markdown, without the script, the picture and the line that lists what it makes
    picture: str  # file name of what it should look like
    makes: str  # a node that is there once the step is built
    code: str  # runs as it is with run_script, after :func:`helpers`


def _source() -> str:
    return resources.files("orrunfx.agent").joinpath("playbook.md").read_text(encoding="utf-8")


def markdown() -> str:
    """The playbook as agents read it: without the pictures, which are for people."""
    return _PICTURE.sub("", _source())


def picture(name: str) -> bytes:
    """A picture beside the playbook, by its file name."""
    return resources.files("orrunfx.agent").joinpath(name).read_bytes()


def _sections() -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^## (.+)\n", _source())
    return list(zip(parts[1::2], parts[2::2], strict=True))


def section(title: str) -> str:
    """The text under heading ``title``."""
    return next(b for t, b in _sections() if t == title).strip()


def _find(pattern: re.Pattern, text: str) -> str:
    """What ``pattern`` names in ``text``; every step has one of each."""
    m = pattern.search(text)
    if m is None:
        raise ValueError(f"the playbook has no {pattern.pattern!r} in: {text[:80]!r}")
    return m[1]


def helpers() -> str:
    """The small functions the steps share. Each script starts fresh, so they go at the top of every one."""
    return _find(_CODE, section("The helpers") + "\n")


def _text(body: str) -> str:
    return "\n\n".join(x for x in re.split(r"\n\n+", _PICTURE.sub("", _CODE.sub("", body)).strip()) if not _MAKES.match(x))


def steps() -> list[Step]:
    """The worked example, in order."""
    out = []
    for title, body in _sections():
        if m := re.match(r"Step \d+: (.+)", title):
            out.append(Step(m[1], _text(body), _find(_PICTURE, body), _find(_MAKES, body), _find(_CODE, body)))
    return out


def script(step: Step, pictures: bool = True) -> str:
    """The step as one script. Without ``pictures`` it only builds (the app shows the result itself)."""
    code = step.code if pictures else "".join(x for x in step.code.splitlines(True) if not x.startswith("look("))
    return helpers() + "\n" + code
