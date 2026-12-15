# PyInstaller spec for the frozen-app check (freeze_entry.py): the same packaging rules as packaging/orrunfx.spec
# (Warp kernel modules ship as .py) plus what the Slang renderer adds: slangpy's native library and its
# bundled Slang modules (collect_all), and this renderer's own .slang files next to slang_render.
# Build: pyinstaller --noconfirm experimental/slang-render/freeze_check.spec   (any working directory)
import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

here = os.path.dirname(os.path.abspath(SPEC))  # noqa: F821  (PyInstaller defines SPEC)
root = os.path.abspath(os.path.join(here, "..", ".."))
datas, binaries, hidden = [], [], []
for pkg in ("slangpy", "warp"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
# Slang looks for its glslang helper next to the executable's libraries (_internal/), not in slangpy/
import glob
import importlib.util

spy_dir = os.path.dirname(importlib.util.find_spec("slangpy").origin)
binaries += [(f, ".") for f in glob.glob(os.path.join(spy_dir, "*slang-glslang*"))]
datas += [(f, ".") for f in glob.glob(os.path.join(here, "*.slang"))]  # every shader module the renderer imports
datas += [(os.path.join(root, "experimental", "orrun-render", "src", "orrunrender", "data"), "orrunrender/data")]
hidden += collect_submodules("orrunrender") + collect_submodules("orrunfx.unified") + ["slang_render"]

a = Analysis(  # noqa: F821
    [os.path.join(here, "freeze_entry.py")],
    pathex=[here, os.path.join(root, "src"), os.path.join(root, "experimental", "orrun-render", "src")],
    datas=datas, binaries=binaries, hiddenimports=hidden,
    module_collection_mode={"warp": "py", "orrunrender": "py", "orrunfx": "py"},
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="orrun_frozen_check", console=True)  # noqa: F821
coll = COLLECT(exe, a.binaries, a.datas, name="orrun_frozen_check")  # noqa: F821
