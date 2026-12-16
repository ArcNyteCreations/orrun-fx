# SPDX-License-Identifier: GPL-3.0-or-later
"""A file or folder argument that names a device is refused at once: reading the Windows console ("con") waits for
keyboard input forever, which hung the command fuzzer on Windows (issue 463); /dev/zero never ends."""

from __future__ import annotations

import inspect
import os
import sys

import pytest

from orrunfx.core.commands import COMMANDS, FILE_ARGS, CommandError, Engine

DEVICE = "con" if sys.platform == "win32" else "/dev/zero"
CALLS = sorted((c, a) for c in COMMANDS for a in inspect.signature(getattr(Engine, c)).parameters if a in FILE_ARGS)


def test_file_arguments_are_found():
    assert ("assembly_elements", "assembly") in CALLS
    assert len(CALLS) > 20


@pytest.mark.skipif(sys.platform != "win32" and not os.path.exists("/dev/zero"), reason="no device file here")
@pytest.mark.parametrize(("cmd", "arg"), CALLS)
def test_a_device_is_refused_as_a_file_argument(cmd, arg):
    e = Engine()
    with pytest.raises(CommandError, match="names a device"):
        getattr(e, cmd)(**{arg: DEVICE})


def test_files_and_folders_still_pass(tmp_path):
    from orrunfx.core.commands import _is_device

    f = tmp_path / "a.json"
    f.write_text("{}")
    assert not _is_device(str(f)) and not _is_device(tmp_path) and not _is_device(str(tmp_path / "missing"))
    assert not _is_device("") and not _is_device(3)
