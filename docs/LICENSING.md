# Licensing: what ships, under which licence, and how we keep it right

Orrun FX is **GPL-3.0-or-later** (`LICENSE`) with one **additional permission under GPLv3 section 7**
(`LICENSE-CUDA-EXCEPTION.txt`): you may combine it with NVIDIA's CUDA libraries. The character core
(`src/orrunfx/character/core`) carries the same licence and permission.

This page is the licence audit for the Windows installer (PRE_RELEASE 2.5). The audit is not a one-off: the
installer build re-runs it on every build and fails when something ships under a licence the policy does not
allow.

## How the audit runs

| Piece | What it does |
| --- | --- |
| `packaging/release/licences.toml` | The policy: allowed SPDX licences, licences accepted with a note, build-only tools, per-package overrides (checked by hand against the licence files), and extras that are not packages (CPython, PyInstaller's bootloader, Qt). |
| `packaging/release/notices.py` | Finds what ships, checks it, writes `THIRD_PARTY_NOTICES.txt`. Python packages: those whose modules PyInstaller froze into `dist/orrunfx` (the `_internal` folder plus the PYZ archive inside `orrunfx.exe`). Rust: the crates linked into the compiled core (`cargo metadata`, normal dependencies, proc-macros left out). Components: `components.toml` entries with `bundle = true`, with the licence files the installer bundled beside them. |
| `.github/workflows/windows-app.yml` | Runs `notices.py --frozen dist/orrunfx --cargo native/orrunfx-core/Cargo.toml` after PyInstaller and the component bundle. The Start menu gets a "Third-party notices" shortcut; the `clean-machine` job fails if it, `THIRD_PARTY_NOTICES.txt`, `LICENSE.txt` or `LICENSE-CUDA-EXCEPTION.txt` is missing after install (docs/handoff/CLEAN_MACHINE_TEST.md). |
| `tests/test_third_party_notices.py` | The same check on the test environment, plus the SPDX logic and the policy file itself. |

**Adding a dependency.** If its metadata has an SPDX `License-Expression` on the allowed list, nothing to do.
Otherwise read its licence files and add an `[override.<name>]` with the expression and why. A licence that is
not on the list is a decision for the owner, not a policy edit.

`python packaging/release/notices.py --table` prints the current environment as a markdown table.

## Result (Dec 14, 2026, rc.1 candidate dependencies from uv.lock)

About 110 parts ship: ~70 Python distributions, 29 Rust crates, 4 bundled components, CPython, the PyInstaller
bootloader and Qt. All pass the policy except one licence accepted with a note (Warp's NVIDIA parts, below).

| Licence family | Examples | Count (approx.) |
| --- | --- | --- |
| MIT / MIT OR Apache-2.0 / ISC / 0BSD / Unlicense | mcp, pydantic, PyYAML, most Rust crates | 55 |
| BSD-2/3-Clause | numpy, scipy, IPython, starlette, zstd | 30 |
| Apache-2.0 | Newton, manifold3d, OpenTimelineIO, Steam Audio, uv | 12 |
| MPL-2.0 | tqdm (MPL-2.0 AND MIT), pytetwild | 2 |
| LGPL-3.0 | PySide6-Essentials, shiboken6, Qt | 3 |
| GPL-3.0 | pedalboard (GPL-3.0-only), praat-parselmouth | 3 |
| OFL-1.1 | Rajdhani, JetBrains Mono (bundled fonts) | 2 |
| Other free | CPython (Python-2.0), typing_extensions (PSF-2.0), OpenUSD (TOST-1.0), PyInstaller bootloader (GPL-2.0+ with bootloader exception), pydantic-monty (code mode's script sandbox: MIT; its worker `monty.exe` MIT AND Python-2.0.1 AND Apache-2.0, shipped beside orrunfx.exe; added Dec 18) | 5 |
| **Not free, accepted with a note** | warp-lang's NVIDIA parts | 1 |

### Findings and what was done

1. **Warp links NVIDIA's non-free CUDA libraries.** The `warp-lang` wheel is Apache-2.0, but its native library
   statically links NVRTC, libmathdx and CUDA runtime parts, which NVIDIA licenses under its own EULA
   (redistributable, not free; the texts are in the wheel's `licenses/` folder and in the notices). Shipping
   GPL code combined with them needs a permission from the GPL code's copyright holders; reading them as a GPL
   "System Library" is a weak argument. **Decided (owner, Dec 14, with the original author's agreement):** add
   the section 7 permission in `LICENSE-CUDA-EXCEPTION.txt` (the FSF's template wording for linking exceptions).
2. **GPL-only libraries cannot share a process with those NVIDIA parts.** Our permission covers only our code.
   pedalboard (Spotify, bundles JUCE; GPL-3.0-only) and Praat (praat-parselmouth; GPL-3.0-or-later) are used by
   the creature voice effects. **Done:** voice FX runs in its own process (`orrunfx.exe --voicefx`,
   `src/orrunfx/audio/voice/fxworker.py`). `fx.apply` hands the take over whenever Warp or Newton is loaded,
   the voice FX process refuses to import Warp or Newton, and pedalboard/Praat refuse to load in a process that
   has Warp. The app self-test (`voice_fx`) and `tests/audio/voice/test_fx_isolation.py` check it.
3. **Qt (LGPL-3.0).** PySide6 is taken under LGPL-3.0. Qt stays separate DLLs in the app folder, unmodified,
   so users can replace them (LGPL-3 section 4). The notices carry the LGPL text, where Qt's source is and the
   list of Qt's own third-party parts. PySide6's wheel ships no licence file, so the standard LGPL-3.0 text from
   `packaging/release/licence-texts/` goes in.
4. **OpenUSD (TOST-1.0)** is Apache-2.0 with Pixar's trademark section changed. Free, and Blender ships it in a
   GPL program; accepted.
5. **PyInstaller's bootloader** is inside `orrunfx.exe`: GPL-2.0-or-later with an exception that allows any
   licence for the program it starts. Listed in the notices.
6. **Packages with no licence metadata or no licence file** (scipy, manifold3d, PySide6, pedalboard and a few
   classifier-only ones) are pinned by hand in `licences.toml` with the reason. A package with no licence text
   at all gets the standard text of its SPDX licence.
7. **Data inside the character core** (`src/orrunfx/character/core/data/NOTICE.md`): MHR neutral and the LOD 1
   cut that measures imported bodies (Apache-2.0),
   Anny skeleton (CC0-1.0), Z-Anatomy-derived chains (CC-BY-SA-4.0, attribution kept). CC-BY-SA-4.0 is one-way
   compatible with GPLv3. The NOTICE ships in the app.
8. **Anatomy inside Orrun FX** (`src/orrunfx/flesh/data/NOTICE.md`): bones and muscles from BodyParts3D (CC-BY-4.0)
   and six trunk muscles from Z-Anatomy (CC-BY-SA-4.0, attribution kept), in two files so each keeps its own licence.
   The NOTICE ships in the app.

9. **FFmpeg inside PyAV** (`av`): the wheels build FFmpeg with x264 and x265, so the whole library is GPL-2.0-or-later, which
   GPLv3 allows. H.264 and H.265 are patented in some countries; PNG and EXR frames, ProRes, AV1 and VP9 need neither. The
   exact build recipe is the `pyav-ffmpeg` repository of the PyAV project.
10. **Shake recordings** (`src/orrunfx/camera/data`): curves from Camera Shakify, given to the public domain (CC0-1.0) by Ian
   Hubert and Nathan Vegdahl. Its Blender add-on is GPL-3.0-or-later; none of its code is used.
11. **People** (`src/orrunfx/character/data`, NOTICE.md there): body, age and face shapes by the MakeHuman team and its ARKit
   face set, all CC0-1.0; the standing motion is cut from the 100STYLE dataset (Ian Mason, Sebastian Starke, Taku Komura;
   CC-BY-4.0, credited in `motions.json`, which `list_character_motions` shows). The NOTICE ships in the app.
12. **Stars and the Moon** (`experimental/orrun-render/src/orrunrender/data`): the Moon from NASA's CGI Moon Kit (public domain);
   `stars.npz`: positions, brightness and colours from the d3-celestial
   catalogue (BSD-3-Clause, Olaf Frohn). The `NOTICE.md` beside it holds the licence and ships in the app.
13. **Ready motions** (`src/orrunfx/character/data/motions/shelf.*` and `going.npz`, same NOTICE): walks, runs and standing idles from 100STYLE
   (CC-BY-4.0, credited); actions, and people starting, turning, stopping and running, from the CMU Graphics Lab Motion Capture Database, free for all uses, commercial products
   included, but the motion data itself may not be resold, converted or not. So nobody may sell these files on their own.
   The hug is ours.

### Components downloaded after install (not in the installer)

These are fetched by the Components window, on the user's machine, with their licence shown first. They are
not part of the installer's notices; `components.toml` records each licence and `docs/COMPONENTS.md` lists them.

| Component | Licence | Note |
| --- | --- | --- |
| ZOZO contact solver (our build) | Apache-2.0 | Carries its own Python and CUDA runtime (NVIDIA EULA, redistributable). We publish it as a separate download, under `zozo-*` release tags. |
| Audio2Face-3D v3.0 | NVIDIA Open Model License | Optional, for lip sync. Commercial use allowed; the user accepts its terms first. |
| Blender | GPL-3.0-or-later | Optional, for comp/export checks. |
| Paused film-audio models (Qwen3-TTS, Humaneness VC, MeanVC, Stable Audio 3 SFX) | Apache-2.0 / CC-BY-4.0 / Stability Community | `hidden`: not offered in rc.1. Stable Audio needs `accept_licence`. |

## Corresponding source

- **Orrun FX and splatchar:** this repository at the release tag (`v<version>`), linked from the release page.
- **GPL and LGPL parts we ship unmodified:** pedalboard, praat-parselmouth, PyAV's FFmpeg with x264 and x265, PySide6/shiboken6 and Qt, the
  PyInstaller bootloader. Their exact versions are in `THIRD_PARTY_NOTICES.txt` and the release SBOM; their
  source is on PyPI (sdists), the projects' repositories, and `download.qt.io` for Qt. On request (a GitHub
  issue on this repository) we provide the source of any of them for the shipped version, for three years
  after the release.

Not legal advice: this is the project's own audit. A lawyer's read is recommended before a stable (1.0) release.
