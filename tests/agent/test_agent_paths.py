"""SEC-11 (review 2026-12-13): agents may not point the app's file commands at hidden or system folders."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

from orrunfx.agent import paths as P


@pytest.mark.parametrize("bad", ["~/.ssh/authorized_keys", "~/.bashrc", "~/.config/autostart/x.desktop",
                                 "~/work/../.ssh/id_ed25519.pub",
                                 # POSIX system roots; on Windows "/etc" is just C:\etc (its own test is below)
                                 *[pytest.param(p, marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX roots"))
                                   for p in ("/etc/cron.d/x", "/usr/lib/python3/x.py")]])
def test_hidden_and_system_paths_are_refused(bad):
    assert P.refusal(bad)
    with pytest.raises(P.AgentPathError, match="agents may not use the path"):
        P.check_args("save_scene", {"path": bad})


@pytest.mark.skipif(sys.platform != "win32", reason="Windows folders")
def test_windows_startup_and_system_folders_are_refused():
    assert P.refusal(os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\x.bat"))
    assert P.refusal(r"C:\Windows\System32\x.dll")


def test_normal_places_stay_open(tmp_path):
    for ok in ["~/Documents/shot1.orrun", str(tmp_path / "out" / "frame.exr"),
               str(Path(tempfile.gettempdir()) / "x.orc"), "relative/shot.orrun", "", None, 3]:
        assert P.refusal(ok) is None, ok
    P.check_args("set_expression", {"expression": "F/.5 + ch(\"a/.b\")"})  # free text is not a path
    P.check_args("create_node", {"type": "box", "pos": [0, 1]})
    with pytest.raises(P.AgentPathError):  # any argument that holds a path, a node's file parameter included
        P.check_args("set_param", {"node": "import1", "param": "file", "value": "~/.ssh/x"})
    with pytest.raises(P.AgentPathError):  # and each item of a list
        P.check_args("acoustics_bake", {"sources": [str(tmp_path / "a.wav"), "~/.config/b.wav"]})
    assert P.refusal("renders/../../.ssh/x") and P.refusal("projects/.git/config")


def test_a_symlink_into_a_hidden_folder_is_refused(tmp_path):
    hidden = tmp_path / ".secret"
    hidden.mkdir()
    link = tmp_path / "innocent"
    try:
        link.symlink_to(hidden, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    assert P.refusal(str(link / "key"))


def test_mcp_tools_refuse_them_and_change_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    from orrunfx.mcp.server import _wrap

    calls = []

    def save_scene(path: str) -> dict:
        calls.append(path)
        return {"ok": True}

    tool = _wrap(save_scene)
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="hidden"):
        tool(path=str(tmp_path / ".ssh" / "authorized_keys"))
    assert calls == []
    assert tool(path=str(tmp_path / "shot.orrun")) == {"ok": True}


def test_the_live_link_refuses_them_for_every_tool(tmp_path):
    """Commands and the app's extra tools (capture_view writes a PNG wherever it is told) alike."""
    from orrunfx.mcp.live import LiveServer

    seen = []
    srv = LiveServer(lambda n, a: seen.append(n), port=0, path=tmp_path / "live.json",
                     extra={"capture_view": lambda width=0, path="": seen.append(path)})
    try:
        bad = str(tmp_path / ".ssh" / "authorized_keys")
        for name, args in (("save_scene", {"path": bad}), ("capture_view", {"path": bad})):
            out = srv.call(name, args)
            assert not out["ok"] and "hidden" in out["error"]
        assert seen == []
        assert srv.call("capture_view", {"path": str(tmp_path / "view.png")})["ok"]
    finally:
        srv.httpd.server_close()
