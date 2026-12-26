# The Windows app

Orrastra installs like any Windows program. Every PR and every merge to main builds it in CI (`.github/workflows/windows-app.yml`):

1. **orrunfx.exe**: PyInstaller freezes the app into one folder with its own Python, Warp, Newton and Qt (`packaging/orrunfx.spec`). No separate Python install is needed. Warp compiles kernels from Python source, so the packages that define kernels ship as `.py` files, and Warp's native runtime (`warp/bin`) is copied as it is. The solvers' GPU kernels also ship precompiled (`_internal/kernels`, recorded nightly by `sim-kernels.yml` from the solver tests: CUBIN for sm_86/89/120 plus PTX for sm_75). Each process that simulates copies what its GPU uses into Warp's cache on start (`core/gpu_kernels.py`), so a first simulation loads machine code instead of compiling. A kernel changed since the recording compiles on first use, as before.
2. **Self-test**: the built app runs `orrunfx.exe --self-test report.json`. That checks Warp, simulates two frames of the gate scene on the CPU, and opens and closes the window.
3. **Installer**: Inno Setup (`packaging/orrunfx.iss`) makes `orrastra-<version>-setup.exe`. It installs per user without an admin prompt (all users is offered), and adds a Start menu entry, an optional desktop shortcut, the `.orrun` scene file association and an uninstaller.
4. **Components**: the tools whose licences let us ship them (Steam Audio today) are put in
   `components\` beside the exe and go into the installer. The installer's last page starts Orrastra with the
   **Components** window on top, which downloads the rest (the ZOZO cloth solver, optional InsideOut AI
   models) with a progress bar per tool. See [COMPONENTS.md](COMPONENTS.md).
5. **Installed check**: CI installs it silently, checks the file association, runs the installed app's self-test, then uninstalls and checks nothing is left.
   CI also downloads ZOZO through the installed app (`orrunfx.exe --install-components zozo`) and checks
   the frozen app loads it.
6. The installer is attached to the workflow run as an artifact for 30 days. A `v*` tag also publishes it as a
   GitHub release with its SBOM, attestations and checksums ([RELEASES.md](RELEASES.md)).

The icon is drawn by `packaging/make_icon.py` (Orrastra's own mark: a ringed planet).

## Using it

- Download the installer from the [Releases page](https://github.com/ArcNyteCreations/orrun-fx/releases) (release candidates are on the preview channel and are not code-signed yet: SmartScreen asks once, see [RELEASES.md](RELEASES.md)). Builds of every merge are under Actions → windows-app → Artifacts.
- Double-click a `.orrun` file to open it, or run `orrunfx.exe path\to\scene.orrun`.
- `orrunfx.exe --version` prints the version. **Help > Check for Updates…** says whether a newer release is out on your channel.
- **Help > Components…** (or `orrunfx.exe --components`) shows every outside tool, its licence and whether
  it is installed, and downloads what you tick. `orrunfx.exe --install-components required` does it with no
  window, for silent installs.

## Later

- Code signing, so Windows SmartScreen does not warn.
- Nuitka build for faster start-up.
- A clear first-run message when no NVIDIA GPU is found (the app already falls back to the CPU).
