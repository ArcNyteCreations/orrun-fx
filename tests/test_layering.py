# SPDX-License-Identifier: GPL-3.0-or-later
"""Layering: the engine never reaches up into the Qt app (review 2026-12-13, ARCH-2/ARCH-6).

Code outside ``orrunfx/app`` runs headless (MCP agents, CI, the sim subprocess, render pods), so it must not
import ``orrunfx.app``, not even inside a function, and nothing in ``src`` may import the isolated renderer
(``orrunrender``, experimental/orrun-render) until the owner promotes it. The few imports that broke the rule
when this test was written are listed in ``KNOWN``; the list may only shrink (move the shared code out of
``app`` and delete the line).
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "orrunfx"
# module -> app modules it still imports (2026-12-13); fix by moving them out of app, then drop the line
# Promoted (owner 2026-12-15, decision card): the Vulkan viewport draws Rendered with Orrastra Render's Slang path
# tracer and shares its device. Only these app modules may import it; the rest of src stays isolated.
# render_check: the self-test's picture through that same renderer (render_picture), so the no-GPU installer CI
# proves Rendered's path on the bundled lavapipe (rc.1).
PROMOTED = {"orrunfx.app.vk.rendered", "orrunfx.app.vk.surface", "orrunfx.app.vk.render_check"}
PROMOTED |= {"orrunfx.app.vk.programs"}  # (the part of surface.py that makes the view's programs, on that same shared device)
# PRE_RELEASE 2.7 "Promotion" (the owner's rc.1 list: Cycles is no longer needed for a final): the final render path,
# headless too (MCP render_final, render pods), reads scenes into Orrastra Render here.
PROMOTED |= {"orrunfx.render.orrun", "orrunfx.render.effects"}  # (effects: the part of orrun.py that reads effect nodes)
PROMOTED |= {"orrunfx.render.look_code", "orrunfx.render.look_scene"}  # (the part of orrun.py that reads materials made of nodes)
# The camera's lens and film, which rays see an object, and the picture after the render: parts of orrun.py too.
PROMOTED |= {"orrunfx.camera.optics", "orrunfx.render.object_settings", "orrunfx.render.picture", "orrunfx.render.tiles"}
KNOWN = {
    "orrunfx.render.preview": {"orrunfx.app.matcap"},
}


def _imports(path: Path, mod: str):
    pkg = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                parts = pkg.split(".")
                base = ".".join(parts[:len(parts) - (n.level - 1)])
                target = f"{base}.{n.module}" if n.module else base
            else:
                target = n.module or ""
            yield target
            for a in n.names:
                yield f"{target}.{a.name}"


def _module_of(name: str) -> str:
    """`orrunfx.app.snapshot.snapshot` (a function) -> `orrunfx.app.snapshot` (its module)."""
    parts = name.split(".")
    while len(parts) > 1:
        rel = Path(*parts[1:])
        if (SRC / rel).with_suffix(".py").exists() or (SRC / rel / "__init__.py").exists():
            return ".".join(parts)
        parts.pop()
    return name


def _modules():
    for p in sorted(SRC.rglob("*.py")):
        yield p, ".".join(("orrunfx", *p.relative_to(SRC).with_suffix("").parts)).removesuffix(".__init__")


def test_engine_code_never_imports_the_app():
    found = {}
    for p, mod in _modules():
        if mod.startswith("orrunfx.app"):
            continue
        hits = {t for t in _imports(p, mod) if t == "orrunfx.app" or t.startswith("orrunfx.app.")}
        hits = {_module_of(h) for h in hits}
        hits = {h for h in hits if not any(k.startswith(h + ".") for k in hits)}  # the module, not its package
        if hits:
            found[mod] = hits
    new = {m: h - KNOWN.get(m, set()) for m, h in found.items() if h - KNOWN.get(m, set())}
    assert not new, f"engine code imports the Qt app (move the shared part out of orrunfx/app): {new}"
    fixed = {m: KNOWN[m] - found.get(m, set()) for m in KNOWN if KNOWN[m] - found.get(m, set())}
    assert not fixed, f"these imports are gone: delete them from KNOWN in {Path(__file__).name}: {fixed}"


def test_nothing_imports_the_isolated_renderer():
    bad = [mod for p, mod in _modules()
           if mod not in PROMOTED and any(t.split(".")[0] == "orrunrender" for t in _imports(p, mod))]
    assert not bad, f"Orrastra Render stays isolated until the owner promotes it (TRACKS.md): {bad}"
