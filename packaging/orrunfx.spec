# -*- mode: python -*-
# SPDX-License-Identifier: GPL-3.0-or-later
# PyInstaller recipe for orrunfx.exe (one folder, no console) and orrunfx-mcp.exe (the same app, console, for AIs).  pyinstaller packaging/orrunfx.spec
import importlib.util
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

here = os.path.dirname(os.path.abspath(SPEC))  # noqa: F821
datas, binaries, hidden = [], [], []
# Warp ships its native runtime and kernel sources; Newton loads solver modules and data by name.
for pkg in ("warp", "newton"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
datas += collect_data_files("orrunfx")  # icons, themes, components.toml
# the NeDO cloth worker runs as a script in NeDO's own Python (solvers/cloth_nedo.py), so it ships as a file
datas += collect_data_files("orrunfx", include_py_files=True, includes=["solvers/nedo_worker.py"])
# Warp loads its runtime (warp.dll / warp-clang.dll, or .so on Linux) from warp/bin by path, so
# PyInstaller's import analysis never sees it: copy the folder as it is.
warp_bin = os.path.join(os.path.dirname(importlib.util.find_spec("warp").origin), "bin")
datas += [(warp_bin, os.path.join("warp", "bin"))]
# The ZOZO cloth solver (downloaded by the setup window, not frozen in) imports these from our Python,
# so they ship with the app when the build environment has them (pip install .[zozo]).
for pkg in ("cbor2", "tqdm", "psutil", "PIL", "yaml", "tomli", "IPython", "ipywidgets", "pythreejs", "traitlets"):
    if importlib.util.find_spec(pkg) is not None:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hidden += h
# OpenColorIO (opencolorio, BSD-3): the renderer's colour views (orrunrender/ocio.py); its native library and
# the built-in ACES config are inside the PyOpenColorIO package
d, b, h = collect_all("PyOpenColorIO")
datas += d
binaries += b
hidden += h
# OpenUSD (usd-core, a core dependency): the cache export and every USD reader. Its plugins load plugInfo.json
# by path, so the whole package goes.
d, b, h = collect_all("av")  # PyAV with its FFmpeg libraries: video and picture files of renders (render/picture.py)
datas += d
binaries += b
hidden += [*h, "OpenEXR", "Imath"]
d, b, h = collect_all("onnxruntime")  # the lip sync network (audio/voice/lipsync.py)
datas += d
binaries += b
hidden += h
d, b, h = collect_all("pxr")
datas += d
binaries += b
hidden += h
# Characters (packages/splatchar, the light core only: numpy, Warp, USD). Its kernels compile from
# source like Orrun FX's, so it ships as .py; its data JSON files, the body that measures
# imported ones (character/import_body.py) and their licence notice go too.
# The extras (torch, gsplat) never go into the app: they run in a python-tool component.
if importlib.util.find_spec("splatchar") is not None:
    datas += collect_data_files("splatchar", includes=["data/*.json", "data/mhr_lod1.npz", "data/NOTICE.md"])
    hidden += collect_submodules("splatchar", filter=lambda n: not n.startswith("splatchar.mcp_server"))
# Simulated muscle, fat and skin (flesh/): the bones and muscles it fits into a character, with their licence notice
datas += collect_data_files("orrunfx", includes=["flesh/data/*.npz", "flesh/data/NOTICE.md"])
# Orrun Render (experimental/orrun-render) and SlangPy: the Slang renderer and viewport. orrunrender ships as
# .py (its Warp kernels compile from source) with its data tables and the .slang shaders next to
# orrunrender/slang/renderer.py; slangpy brings the Slang compiler and its own Slang modules. Slang looks for
# its glslang helper next to the app's libraries, not inside slangpy/, so that one is copied up as well.
# (Checked by experimental/orrun-render/tools/slang/freeze_check.spec on the 4090.)
if importlib.util.find_spec("orrunrender") is not None:
    import glob

    rr = os.path.dirname(importlib.util.find_spec("orrunrender").origin)
    datas += [(os.path.join(rr, "data"), os.path.join("orrunrender", "data"))]
    datas += [(f, os.path.join("orrunrender", "slang")) for f in glob.glob(os.path.join(rr, "slang", "*.slang"))]
    hidden += collect_submodules("orrunrender", filter=lambda n: not n.startswith("orrunrender.bench"))
    d, b, h = collect_all("slangpy")
    datas += d
    binaries += b
    hidden += h
    spy_dir = os.path.dirname(importlib.util.find_spec("slangpy").origin)
    binaries += [(f, ".") for f in glob.glob(os.path.join(spy_dir, "*slang-glslang*"))]
# Precompiled GPU kernels for the solvers (core/gpu_kernels.py, recorded nightly by sim-kernels.yml and put in
# packaging/build/kernels by windows-app.yml): copied into Warp's cache on first start, so a first simulation
# loads machine code instead of compiling. The sources still ship: Warp finds a binary by their hash.
kernels = os.path.join(here, "build", "kernels")
if os.path.isfile(os.path.join(kernels, "manifest.json")):
    datas += [(kernels, "kernels")]
# The compiled core (native/orrunfx-core): a small Rust extension; without it the app uses numpy twins.
if importlib.util.find_spec("orrunfx_core") is not None:
    d, b, h = collect_all("orrunfx_core")
    datas += d
    binaries += b
    hidden += h
# code mode (orrunfx/core/script_commands.py): scripts run in Monty's worker program, which pydantic-monty-runtime
# installs into the scripts folder, not the package; it ships beside orrunfx.exe, where the frozen app looks for it
if importlib.util.find_spec("pydantic_monty") is not None:
    from pydantic_monty._binary import find_monty_binary

    binaries += [(find_monty_binary(), ".")]
    hidden += collect_submodules("pydantic_monty")
hidden += collect_submodules("orrunfx") + collect_submodules("mcp", filter=lambda n: not n.startswith("mcp.cli")) + ["manifold3d"]

icon = os.path.join(here, "build", "orrunfx.ico")

a = Analysis(  # noqa: F821
    [os.path.join(here, "launch.py")],
    pathex=[os.path.join(here, "..", "src")],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "pytest"],
    # Warp compiles kernels from their Python source, so packages that define kernels ship as .py files
    module_collection_mode={"warp": "py", "newton": "py", "orrunfx": "py", "splatchar": "py", "orrunrender": "py"},
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="orrunfx",
    console=False,
    icon=icon if os.path.exists(icon) else None,
    version=os.path.join(here, "build", "version.txt") if os.path.exists(os.path.join(here, "build", "version.txt")) else None,
)
# the same app as a console program: launch.py runs the MCP server when started as orrunfx-mcp.exe (stdio needs a
# console program; orrunfx.exe has none). Claude Desktop / Hermes start it; artists never see its window.
mcp_exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="orrunfx-mcp",
    console=True,
    icon=icon if os.path.exists(icon) else None,
    version=os.path.join(here, "build", "version.txt") if os.path.exists(os.path.join(here, "build", "version.txt")) else None,
)
coll = COLLECT(exe, mcp_exe, a.binaries, a.datas, name="orrunfx")  # noqa: F821
