# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's bone tools in the app (R2a exit test), with clicks and keys only. Run by
tests/app/test_rig_bones_ui.py in its own process; prints one JSON line.

The robot (rig.examples.robot): Rig mode, E and click the chest then the head top (a root bone, two clicks), E and
click again (a bone from its tail), E and drag along the left arm (a chain down its middle, mirrored to the right
arm), Shift+I (IK on it), 2 (Pose): drag the hand's IK end, F (FK, keeping the pose), drag the forearm bone,
3 (Weights): A (auto bind), Alt+click a part (unbind), click it (bind to the picked bone). Undo walks back.
``ORRUNFX_RIG_SHOT`` saves a screenshot per sub-tool there (``<path>-build.png`` ...).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QPointF, Qt  # noqa: E402

from rig_excavator_ui import app, click, frame_view, inputs, key, move, press, screen, wait  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.rig import examples as X  # noqa: E402
from orrunfx.rig import spec as S  # noqa: E402


def stroke(vp, pts: list[QPointF], label: str) -> None:
    inputs.append(label)
    press(vp, pts[0])
    for p in pts[1:]:
        move(vp, p, Qt.LeftButton)
    from PySide6.QtCore import QEvent

    press(vp, pts[-1], QEvent.MouseButtonRelease)


def shot(w, rm, name: str) -> None:
    base = os.environ.get("ORRUNFX_RIG_SHOT")
    if not base:
        return
    rm.refresh()
    for _ in range(6):
        app.processEvents()
    w.grab().save(f"{base}-{name}.png")


def rig_of(w, rm) -> dict:
    return S.parse(w.engine.scene.graph["nodes"][rm.rig_node]["params"]["rig"])


def robot(w) -> dict:
    e = Engine()
    X.robot(e)
    path = os.path.join(tempfile.mkdtemp(), "robot.json")
    e.save_scene(path)
    w.send("load_scene", path=path)
    wait(w)
    frame_view(w, "bot_model", yaw=float(os.environ.get("ORRUNFX_RIG_YAW", "90")), pitch=8.0)
    vp, rm = w.viewport, w.rig_mode
    vp.setFocus()
    inputs.append("Rig")
    w.stage.mode_actions["rig"].trigger()
    wait(w)
    rm.refresh()
    assert rm.active and not rm.pose_node, rm.describe()  # its nodes come with the first bone
    out: dict = {"tool": rm.tool}
    # a root bone: E, click the chest low, click it high
    key(vp, Qt.Key_E, label="E")
    wait(w)  # the first E makes the model's Rig and Pose nodes, and the tool starts once they are there
    assert rm.bone_placing
    click(vp, screen(rm, [0.0, -0.13, 1.14]), "click chest low")
    click(vp, screen(rm, [0.0, -0.13, 1.46]), "click chest high")
    wait(w)
    rm.refresh()
    root = rm.bone
    out["root"] = rm.bones().get(root)
    # a bone from its tail: E, click the head
    key(vp, Qt.Key_E, label="E")
    click(vp, screen(rm, [0.0, -0.11, 1.7]), "click head")
    wait(w)
    rm.refresh()
    out["head_bone"] = {"name": rm.bone, **(rm.bones().get(rm.bone) or {})}
    # a chain along the left arm: pick the root, E, drag from shoulder to wrist
    rm.bone = root
    w.rig_panel.xmirror_btn.click()
    inputs.append("X-Axis Mirror")
    key(vp, Qt.Key_E, label="E")
    pts = [screen(rm, [x, -0.06, 1.43]) for x in [0.29 + 0.55 * t / 11 for t in range(12)]]
    stroke(vp, pts, "drag along the left arm")
    wait(w)
    rm.refresh()
    rig = rig_of(w, rm)
    out["bones"] = sorted(S.bones(rig))
    out["arm_end"] = rm.bone
    key(vp, Qt.Key_I, Qt.ShiftModifier, label="Shift+I")
    wait(w)
    rm.refresh()
    out["chains"] = {k: v["mode"] for k, v in rm.chains().items()}
    shot(w, rm, "build")
    # Pose: 2, drag the hand's IK end up
    key(vp, Qt.Key_2, label="2")
    end = out["arm_end"]
    chain = rm.chain_of(end)
    a = rm.bone_ends(end)
    tip = screen(rm, 0.5 * (a[0] + a[1]))
    before = list(rm.ik_target(chain))
    stroke(vp, [tip, QPointF(tip.x() - 15, tip.y() - 20), QPointF(tip.x() - 30, tip.y() - 40)], "drag the IK end")
    wait(w)
    rm.refresh()
    out["ik"] = {"chain": chain, "before": before, "after": list(rm.ik_target(chain)),
                 "state": rm.row(chain).get("state")}  # fmt: skip
    rm.bone = end
    key(vp, Qt.Key_F, label="F")
    wait(w)
    rm.refresh()
    out["fk"] = rm.chains()[chain]
    a = rm.bone_ends(end)
    mid = screen(rm, 0.5 * (a[0] + a[1]))
    v0 = (rm.info.get("values") or {}).get(end)
    stroke(vp, [mid, QPointF(mid.x() + 10, mid.y() + 25), QPointF(mid.x() + 20, mid.y() + 50)], "turn the forearm")
    wait(w)
    rm.refresh()
    out["fk_turn"] = [v0, (rm.info.get("values") or {}).get(end)]
    rm.bone = end  # R, a number, Return
    was = rm.row(end).get("value")
    key(vp, Qt.Key_R, label="R")
    for k in (Qt.Key_4, Qt.Key_5):
        key(vp, k, label="45")
    out["typed_preview"] = rm.bone_drag["value"]
    key(vp, Qt.Key_Return, label="Return")
    wait(w)
    rm.refresh()
    out["typed_turn"] = [was, rm.row(end).get("value")]
    key(vp, Qt.Key_R, label="R")
    key(vp, Qt.Key_9, label="9")
    key(vp, Qt.Key_Escape, label="Esc")
    wait(w)
    rm.refresh()
    out["dropped_turn"] = rm.row(end).get("value")
    shot(w, rm, "pose")
    # Weights: 3, A, then the hand by hand
    key(vp, Qt.Key_3, label="3")
    key(vp, Qt.Key_A, label="A")
    wait(w)
    rm.refresh()
    owner = S.owner_of(rig_of(w, rm))
    out["bound"] = owner
    hand = [0.0, 0.0, 0.0]
    T = rm._T(owner.get("bot_hand_L"))
    hand = list(T[0] @ [0.955, 0.0, 1.42] + T[1])
    click(vp, screen(rm, [hand[0], hand[1] - 0.03, hand[2]]), "Alt+click the left hand", Qt.AltModifier)
    wait(w)
    out["unbound"] = "bot_hand_L" not in S.owner_of(rig_of(w, rm))
    rm.refresh()
    rm.bone = root
    rm.refresh()
    click(vp, screen(rm, [0.955, -0.03, 1.42]), "click the left hand")
    wait(w)
    out["rebound"] = S.owner_of(rig_of(w, rm)).get("bot_hand_L")
    shot(w, rm, "weights")
    w.undo()
    wait(w)
    out["undone"] = "bot_hand_L" not in S.owner_of(rig_of(w, rm))
    key(vp, Qt.Key_Tab, label="Tab")
    out["left"] = not rm.active
    return out


def main() -> dict:
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    for _ in range(5):
        app.processEvents()
    out = {"robot": robot(w), "inputs": inputs}
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("BONES " + json.dumps(main(), default=str) + "\n")
