# SPDX-License-Identifier: GPL-3.0-or-later
"""The progress card (app/progress_card.py), and what feeds it: steps, node steps and Cancel (core/progress.py)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from orrunfx.app import progress_card as PC  # noqa: E402
from orrunfx.app import start_picture  # noqa: E402
from orrunfx.app.worker import STOPPED, SimWorker, nothing_to_play  # noqa: E402
from orrunfx.core import progress  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def card(app):
    host = QWidget()
    host.resize(900, 600)
    host.show()
    c = PC.ProgressCard(host, lambda: (450, 500))
    yield c
    c._tick.stop()
    host.close()


def _older(card, key, seconds):
    card.rows[key].t0 -= seconds
    card.refresh()


def test_a_short_job_never_shows_and_a_long_one_shows_its_step_and_time(card):
    card.start("a", "Importing Kestrel")
    card.say("a", 3, 8, "the arms", (2, 5, "Reading the skin"))
    card.refresh()
    assert not card.card.isVisible()
    _older(card, "a", 75)
    row = card.rows["a"]
    assert card.card.isVisible() and row.time.text() == "1 min 15 s"
    assert row.line.text() == "Step 2 of 5 · Reading the skin: the arms"
    assert row.bar.isVisible() and (row.bar.value(), row.bar.maximum()) == (3, 8)
    assert card.card.geometry().center().x() in (449, 450) and card.card.geometry().bottom() < 500


def test_a_step_that_counts_nothing_shows_no_bar(card):
    card.start("a", "Opening the scene")
    card.say("a", 0, 0, "", (1, 3, "Rock"))
    _older(card, "a", 5)
    assert not card.rows["a"].bar.isVisible()


def test_cancel_shows_once_the_job_can_be_stopped_and_asks_once(card):
    asked = []
    card.start("a", "Importing Kestrel")
    _older(card, "a", 5)
    row = card.rows["a"]
    assert not row.cancel.isVisible()
    card.allow_stop("a", lambda: asked.append(1))
    row.cancel.click()
    assert asked == [1] and not row.cancel.isEnabled() and "stopping" in row.head.text()


def test_how_a_job_ended_stays_while_the_next_one_runs_and_then_goes(card):
    card.start("command", "Importing Kestrel")
    _older(card, "command", 9)
    card.end("command", "Importing Kestrel: done")
    card.start("command", "Updating the scene")
    card.refresh()
    said = [r.head.text() for r in card.rows.values()]
    assert said == ["Importing Kestrel: done", "Updating the scene"] and card.card.isVisible()
    next(iter(card.rows.values())).ended -= PC.STAYS_S + 1
    card.refresh()
    assert list(card.rows) == ["command"] and not card.card.isVisible()


def test_a_short_job_leaves_no_ending(card):
    card.start("a", "Moving it")
    card.end("a", "Moving it: done")
    assert not card.rows


# -- steps and stopping ---------------------------------------------------------------------------------------------------
def test_steps_tell_which_of_how_many_and_stop_between_them():
    heard, stop = [], threading.Event()
    steps = progress.Steps(["Read", "Fit", "Save"])
    with progress.reporting(lambda d, n, m: heard.append((d, n, m, progress.where())), stop.is_set):
        steps.next()
        progress.report(4, 9, "bones")
        stop.set()
        with pytest.raises(progress.Stopped):
            steps.next()
    assert heard == [(0, 3, "Read", (1, 3, "Read")), (4, 9, "bones", (1, 3, "Read"))]
    assert progress.where() is None


def test_the_nodes_a_scene_cooks_are_its_steps():
    e = Engine()
    e.add_shape("field_box")
    d = e.scene.to_dict()
    heard = []
    from orrunfx.core import nodegraph as G

    with progress.reporting(lambda *_: heard.append(progress.where()), nodes=True):
        G.Graph(d["graph"]).evaluate(d["graph"]["display"], {})
    assert heard and heard[-1][0] == heard[-1][1] == len(heard)
    assert progress.where() is None
    heard.clear()
    with progress.reporting(lambda *_: heard.append(1)):  # an agent, or a command that says itself how far it is: not told
        G.Graph(d["graph"]).evaluate(d["graph"]["display"], {})
    assert not heard


@pytest.mark.parametrize("own_process", [False, True])
def test_a_build_of_shapes_alone_is_told_from_a_failure(app, own_process):
    e, failed = Engine(), []
    w = SimWorker(e, sim_process=own_process)
    w.failed.connect(failed.append)
    e.add_shape("field_box")
    w.run_command("build", {})
    w.shutdown()
    assert len(failed) == 1 and nothing_to_play(failed[0])  # the window leaves no "failed" on the card for this one


def test_a_new_person_is_read_before_the_window_hears_of_them(app):
    from orrunfx.character.core import package

    e = Engine()
    w = SimWorker(e, sim_process=False)
    held = []
    w.commandDone.connect(lambda name, r: held.extend(c.package in {k[0] for k in package._HELD} for c in e.scene.characters))
    w.failed.connect(held.append)
    w.run_command("new_character", {"name": "Ann"})
    assert held == [True]


def test_a_stopped_command_changes_nothing(app):
    e = Engine()
    e.add_shape("field_box")
    before, undo = e.scene.to_dict(), len(e._undo)
    follow = e._refresh_follow
    e._refresh_follow = lambda: (follow(), progress.check())  # a place to stop after the shape was already added
    w = SimWorker(e, sim_process=False)
    failed, done = [], []
    w.failed.connect(failed.append)
    w.commandDone.connect(lambda n, r: done.append(n))
    w.began.connect(lambda n, a: w.stop_command(n))  # Cancel, as soon as it starts
    w.run_command("add_shape", {"type": "field_sphere"})
    assert failed == [f"add_shape: {STOPPED}"] and not done
    assert e.scene.to_dict() == before and len(e._undo) == undo and e._before is None
    w.began.disconnect()
    w.run_command("add_shape", {"type": "field_sphere"})
    assert done == ["add_shape"]


def test_a_stopped_import_takes_its_package_back(tmp_path):
    from orrunfx.character.core.full_body import zanatomy_body
    from orrunfx.character.core.package import load_versions, publish, unpublish

    ch = zanatomy_body(name="Ann", ligaments=False)
    first = publish(ch, tmp_path)
    second = publish(ch, tmp_path)
    folder = first.path.parent.parent
    unpublish(second.path)
    assert [v["version"] for v in load_versions(folder)] == [first.version]
    assert first.path.exists() and not second.path.parent.exists()
    unpublish(first.path)
    assert not folder.exists()


def test_a_person_stopped_after_the_package_was_made_leaves_none(tmp_path, monkeypatch):
    """Cancel once the new person is in the scene: the files on disk go with the scene's change."""
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "home"))
    e = Engine()
    made = e.new_character("Ann", people="")["package"]
    was = sorted(p for p in (tmp_path / "home").rglob("*") if p.is_file())
    before = e.scene.to_dict()

    def stopped_here(*_args) -> None:
        assert len(list((tmp_path / "home").rglob("versions.json"))) == 2
        progress.check()

    monkeypatch.setattr(e, "_one_step", stopped_here)
    with progress.reporting(None, lambda: True), pytest.raises(progress.Stopped):
        e.new_character("Ben", people="")
    assert sorted(p for p in (tmp_path / "home").rglob("*") if p.is_file()) == was and Path(made).exists()
    assert e.scene.to_dict() == before


# -- the picture while the app starts --------------------------------------------------------------------------------------
def test_the_start_picture_follows_the_steps_and_goes_when_the_window_has_drawn(app):
    p = start_picture.show("1.0")
    start_picture.say("Building the panels")
    assert p.foot.k == 2 and p.isVisible()
    drew = []
    window = QWidget()
    window.show()
    p.finish(window, lambda: bool(drew))
    app.processEvents()
    assert start_picture._UP
    drew.append(1)
    wait_until(lambda: not start_picture._UP, 10, pump=app.processEvents)
    start_picture.say("Building the panels")  # no picture: nothing happens
    window.close()


@pytest.mark.usefixtures("vulkan")
def test_a_picture_made_off_screen_does_not_end_the_start_picture(app):
    pytest.importorskip("orrunrender")
    from orrunfx.app.vk.viewport import VulkanViewport

    vp = VulkanViewport()
    vp.render_to_image(16, 16)
    assert not vp.drew
    vp.close()
