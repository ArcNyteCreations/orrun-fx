# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of plate armor from the real app (docs/plans/plate-armor.md P8), not collected by pytest:

    python tests/app/armor_shots.py [OUT_FOLDER]

``ARMOR_SHOTS`` picks what is drawn: "name[:finish][:motion@seconds][:close]" by spaces, or "page" for the Person tab's Armor page
in the whole window; ``ARMOR_SIZE`` the pictures' height, ``ARMOR_SPP`` the samples. On a PC's card: slang-render.yml with
target=moonhome, app=true and this file as cmd. Everyone is dressed under the plates."""

from __future__ import annotations

import base64
import os
import sys
import tempfile
import time
from pathlib import Path

SHOTS = "wandering_knight::stand_proud@1 wandering_knight:close paladin:close knight elven dark_lord::walk@0.6 dwarven fluted_knight royal_guard crusader page"
CLOTHES = {"wandering_knight": ("villager", {"tunic": "charcoal", "tunic skirt": "charcoal", "trousers": "black", "boots": "black", "belt": "black"})}


def main(out: Path) -> int:
    from orrunfx.character import person as P
    from orrunfx.core.commands import Engine

    out.mkdir(parents=True, exist_ok=True)
    shots = os.environ.get("ARMOR_SHOTS", SHOTS).split()
    high, spp = int(os.environ.get("ARMOR_SIZE", 1100)), int(os.environ.get("ARMOR_SPP", 192))
    man = os.environ.get("ARMOR_PACKAGE") or P.build("Man", P.Spec(age=34, sex="male"), Path(tempfile.mkdtemp()), look=False)[0]

    def shot(path: Path) -> None:
        from PIL import Image

        small = path.with_suffix(".jpg")  # the log carries it
        Image.open(path).convert("RGB").save(small, quality=92)
        print(f"VK_SHOT {path.stem} " + base64.b64encode(small.read_bytes()).decode(), flush=True)

    def scene(e, name: str, finish: str, motion: str) -> None:
        e.create_object("character", "Man", package=man, tier="far", output="mesh")
        outfit, colours = CLOTHES.get(name, ("villager", None))
        e.character_outfit("Man", outfit, colours=colours)
        e.character_armor("Man", name.replace("_", " "), settings={"finish": finish} if finish else None)
        if motion:
            e.character_motion("Man", motion.split("@")[0], seconds=3)

    for what in shots:
        if what == "page":
            continue
        name, *more = what.split(":")
        close = "close" in more
        finish, motion = [*(m for m in more if m != "close"), "", ""][:2]
        t = time.time()
        e = Engine()
        e.new_scene()
        scene(e, name, finish, motion)
        lo, hi = ([-0.3, -0.3, 1.15], [0.3, 0.3, 1.9]) if close else ([-0.5, -0.4, 0.0], [0.5, 0.4, 1.95])
        mid = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
        far = (hi[2] - lo[2]) * 3.1
        eye = [mid[0] + 0.5 * far, mid[1] - 0.86 * far, mid[2] + 0.06 * far]
        e.apply_light_preset(os.environ.get("ARMOR_LIGHT", "portrait"), subject="Man", eye=eye)
        e.set_render_settings(camera={"eye": eye, "target": mid, "up": [0, 0, 1], "fov": 21.0}, floor=True)
        frame = round(float(motion.split("@")[1]) * 24) if "@" in motion else 0
        path = out / f"{what.replace(':', '-').replace('@', '-')}.png"
        got = e.render_final(frames=str(frame), output=str(path), spp=spp, width=int(high * (0.95 if close else 0.62)), height=high)
        print(what, round(time.time() - t, 1), "s", got.get("notes"), flush=True)
        shot(Path(got["image"]))
    if "page" in shots:
        page(out / "page.png", scene)
        shot(out / "page.png")
    return 0


def page(path: Path, scene) -> None:
    if sys.platform != "win32":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    w.resize(1920, 1080)
    w.show()

    def settle(seconds: float) -> None:
        end = time.time() + 240
        quiet = time.time()
        while time.time() < end and time.time() - quiet < seconds:
            app.processEvents()
            if w.pending:
                quiet = time.time()
            time.sleep(0.01)

    settle(1)
    scene(w.engine, "paladin", "", "")
    w.send("select_object", name="Man") if hasattr(w.engine, "select_object") else None
    w.send("build")
    settle(3)
    w.show_person_tab(5)
    w.person_panel.pick("Man")
    settle(3)
    w.viewport.frame_object("Man")
    settle(8)
    w.grab().save(str(path))
    w.close()


if __name__ == "__main__":
    code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("armor-out"))
    sys.stdout.flush()
    os._exit(code)
