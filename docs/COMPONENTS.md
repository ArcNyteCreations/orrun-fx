# Components: the outside tools and models

Orrastra and InsideOut lean on free tools other people make: a cloth solver, an acoustics library, image
models. Nobody should have to hunt for them. They are listed once, in
[`src/orrunfx/components/components.toml`](../src/orrunfx/components/components.toml), and everything
else reads that list:

- **The installer** ships the small ones whose licences allow it (`bundle = true`) inside `setup.exe`.
- **The setup window** fetches the rest. It opens by itself the first time Orrastra starts with a
  required tool missing, from **Help > Components…** at any time, and from the installer's last page
  ("Download the cloth solver and other tools now"). Each tool gets its own progress bar with percent,
  speed and time left, and the footer shows the total. Up to three download at once.
- **`orrunfx-components`** does the same from a terminal (`list`, `install`, `uninstall`, `check-links`).
- **The app** points its solvers at whatever is installed when it starts (it sets `ORRUNFX_ZOZO_ROOT`,
  `ORRUNFX_STEAMAUDIO_HOME` and so on, unless you set them yourself).

## What is in the list

| id | What it is | Used by | Licence | How it arrives | Size |
| --- | --- | --- | --- | --- | --- |
| `steam-audio` | Steam Audio 4.8.1 (Valve): set acoustics | Orrastra sound | Apache-2.0 | inside the installer (this platform's library only, about 53 MB) | 181 MB download |
| `zozo` | ZOZO contact solver (st-tech), Orrastra's own build: the hero cloth solver, plus buckling (`packaging/zozo/*.patch`) | Orrastra cloth | Apache-2.0 | setup downloads it (the `zozo-...` release of this repo that components.toml pins, with its sha256 per file; built by `zozo-release.yml`, and a PR bumps `tag`, `version` and `asset_sha256` after a new build) | large; it carries its own Python and CUDA runtime |
| `nedo` | NeDO (NVIDIA's learned cloth optimizer, pinned commit with its weights), in its own Python 3.13 environment with PyTorch (cu128) and Triton (triton-windows on Windows) | Orrastra cloth: fast previews of soft garments (`solvers/cloth_nedo.py`; VBD takes over for the rest) | Apache-2.0 | optional download (Windows, Linux); runs as a subprocess, so the app carries no PyTorch | about 4 GB with PyTorch |
| `blender` | Blender 5.3.1 (official build from blender.org) | compositing, reference renders (Cycles) in tests, the InsideOut add-on | GPL-3.0-or-later | a Blender you already have is found and used (shown as "found on this PC"); otherwise an optional download (Windows, Linux) | about 400 MB |
| `uv` | uv (Astral): makes the audio tools' private Python environments | Orrastra film audio | MIT or Apache-2.0 | inside the installer | about 25 MB |
| `qwen3-tts` | Qwen3-TTS 1.7B VoiceDesign + Base (pinned revisions), in its own environment | Orrastra: what characters say (`character_say`, docs/PEOPLE.md), background voices | Apache-2.0 | optional download | about 12 GB with PyTorch |
| `photo-models` | SAM 2.1 (base plus) and Depth Anything V2 Small as ONNX files, run with ONNX Runtime on the processor. Only the Small depth model: the larger ones may not be used commercially | Orrastra: Match Photo (docs/PHOTO.md) | Apache-2.0 | optional download | 427 MB |
| `audio2face` | NVIDIA Audio2Face-3D v3.0: the network and the face it was made on, run with ONNX Runtime on the processor | Orrastra: lip sync (`character_say`, docs/PEOPLE.md) | NVIDIA Open Model License (commercial use allowed; use rules: you tick "I accept") | optional download | 741 MB |
| `humaneness-vc` | LAION Humaneness Voice Converter (0.3B), in its own Python 3.13 environment | Orrastra film audio (the default voice converter) | CC-BY-4.0 (credit LAION), Chatterbox parts MIT | **hidden for now** (paused with film audio, B12): `orrunfx-components install humaneness-vc` still works; otherwise an optional download | about 5 GB with PyTorch |
| `meanvc` | MeanVC voice conversion (pinned commit) with its checkpoints | Orrastra film audio (optional, for non-English lines) | Apache-2.0 | **hidden for now** (paused with film audio, B12): `orrunfx-components install meanvc` still works; otherwise an optional download; one file (`wavlm_large_finetune.pth`) you fetch from Google Drive and add with "Add file…" | about 6 GB with PyTorch |
| `stable-audio-3-sfx` | Stable Audio 3 Small SFX, in its own environment | Orrastra film audio (foley) | Stability AI Community License (free under US$1M revenue; you tick "I accept") | **hidden for now** (paused with film audio, B12): `orrunfx-components install stable-audio-3-sfx` still works; otherwise an optional download; gated, so it needs a Hugging Face token from an account that accepted the licence | about 8 GB with PyTorch |
| `paint-ai-sdxl` | SDXL base 1.0 + depth ControlNet + fp16-fixed VAE, in its own Python 3.12 environment | Orrastra Paint: AI texture with the local backend (`paint/ai_local.py`). Not needed for a hosted API or your own ComfyUI server | CreativeML Open RAIL++-M (use rules: you tick "I accept"); VAE fix MIT | optional download only, never forced | about 13 GB with PyTorch |
| `font-rajdhani` | Rajdhani typeface (Medium, SemiBold, Bold; Indian Type Foundry), pinned google/fonts commit | Orrastra labels, buttons and headings (the Gamma look) | OFL-1.1 | inside the installer; without it the app falls back to a system font | 1.2 MB |
| `font-jetbrains-mono` | JetBrains Mono variable typeface, pinned google/fonts commit | Orrastra numbers and readouts | OFL-1.1 | inside the installer; without it the app falls back to a system monospace font | 0.2 MB |
| `mesa-lavapipe` | Mesa 26.3.1 lavapipe for Windows (pal1000/mesa-dist-win): software Vulkan, `vulkan_lvp.dll` + `lvp_icd.x86_64.json` | the Slang renderer and the GPU sims (`orrunfx.simkit`) on PCs without a Vulkan driver; the loader adds it after the hardware drivers (`ORRUNFX_LAVAPIPE_ICD`, `orrunrender.slang.backend`) | MIT | inside the installer (Windows) | 66 MB download (shared with `mesa-llvmpipe`), about 56 MB installed |
| `vulkan-loader` | Vulkan-Loader 1.4.336 for Windows, `vulkan-1.dll` (Silk.NET's NuGet build; Khronos publishes no Windows binaries) | `mesa-lavapipe` on PCs with no graphics driver at all, which also lack the loader every GPU driver installs; loaded only when Windows has none (`orrunfx.core.vulkan_backend`) | Apache-2.0 | inside the installer (Windows) | 1.4 MB download, 0.7 MB installed |
| `oidn` | Intel Open Image Denoise 2.5.1 (RenderKit/oidn release): `OpenImageDenoise` + core, CPU, CUDA and HIP devices, oneTBB | film mode's denoiser (`orrunrender.oidn`, `FilmRenderer.denoised`): a clean picture from a few dozen samples a pixel, guided by the first hit's albedo and normal (`ORRUNFX_OIDN_DIR`) | Apache-2.0 | inside the installer (Windows); a download on Linux | 57 MB download (Windows), 67 MB (Linux); about 70 MB installed |
| `hdri-overcast` | Kloofendal Overcast (Pure Sky) 2k, Radiance .hdr (Poly Haven, Greg Zaal) | film mode's default HDRI world (`orrunrender.envmap.default_hdri`, `Scene.set_env_map`): soft outdoor light for photographic look checks (`ORRUNFX_HDRI_DIR`) | CC0-1.0 | inside the installer | 4.3 MB |
| `hdri-set` | Kloofendal 48d Partly Cloudy (Pure Sky), Qwantani Dusk 2 (Pure Sky), Studio Small 09, Photo Studio Loft Hall; 2k Radiance .hdr (Poly Haven: Greg Zaal, Jarod Guest, Sergej Majboroda) | the lighting presets' HDRI worlds (`orrunfx.look.lighting.HDRIS`; partly cloudy, dusk, small studio, loft studio; `ORRUNFX_HDRI_DIR`) | CC0-1.0 | downloaded on demand | 22.8 MB |
| `ground-textures` | 15 photo-scanned surfaces and 2 whole cliff faces, 2k JPEG colour, normal, roughness and height (Poly Haven) | what terrain and rocks are made of, drawn and built into their bricks as real depth (`orrunrender.ground`, `ORRUNFX_GROUND_DIR`); without them plain procedural ones of the same colour | CC0-1.0 | downloaded on demand | 155 MB |

Already inside the app or the add-on, so not in the list: Python, NVIDIA Warp, Newton, Qt, numpy, scipy,
manifold3d (Apache-2.0, exact mesh cuts for fracture), SlangPy (`slangpy`, Apache-2.0, with the Slang compiler, Apache-2.0 WITH
LLVM-exception; about 84 MB: Slang on Vulkan for the renderer, the sims' GPU kit and the mesh queries of
`orrunfx.unified.meshquery`), OpenUSD (`usd-core`, Tomorrow Open Source Technology
License 1.0, a modified Apache-2.0: writes the cache export as .usda or .usdc and reads USD files) and
OpenColorIO (`opencolorio`, BSD-3-Clause, about 10 MB: the renderer's colour views, ACES 2.0 and AgX, with the
official ACES config built in), PyAV (`av`, BSD-3-Clause, about 35 MB with its FFmpeg, which is built with x264 and x265 and so is
GPL-2.0-or-later: video, JPEG, WebP, AVIF, DPX and JPEG 2000 files of renders, and video behind a camera), OpenEXR (`OpenEXR`,
BSD-3-Clause, 1 MB: EXR files in every compression), the shake recordings of Camera Shakify (Ian Hubert and Nathan Vegdahl, CC0-1.0, 41 kB in
`orrunfx/camera/data`; its code is GPL-3.0 and is not used), fontTools (`fonttools`, MIT: reads fonts for Text to Shape), the typefaces Inter (the default), Rajdhani, Cinzel and EB Garamond (SIL Open Font
License 1.1, about 400 kB with their licences in `orrunfx/core/data/fonts`: Text to Shape and the windows in the scene), fTetWild (`pytetwild`, MPL-2.0, fills modeled cloth hardware with tetrahedra; frozen into `orrunfx.exe`), and InsideOut's Anny body data (Apache-2.0 code, CC0 data; it is baked
into the InsideOut extension zip).

The Slang renderer (`orrunrender.slang`, `experimental/orrun-render`) and the sims' GPU kit (`orrunfx.simkit`) run on
SlangPy (above) on Vulkan; the Vulkan
driver comes with the graphics driver, and Mesa lavapipe (`mesa-lavapipe` above on Windows) is the software
fallback. It goes into `orrunfx.exe` with the renderer. The installer CI (`windows-app.yml`, a runner with no GPU)
proves the fallback in the built app: the self-test's `simkit`, `render` (a picture through `render_picture`,
`app/vk/render_check.py`) and `window` (the Vulkan viewport is picked) checks must run on the bundled lavapipe.

Compiled into Orrastra's own core, so not in the list: the Rust crates of the compiled core
(`native/orrunfx-core`: PyO3, rayon, crc32fast, serde_json and sha2, MIT or Apache-2.0; rust-numpy, BSD-2-Clause; zstd, MIT, with the zstd C library, BSD-3-Clause; ufbx, MIT or Unlicense, which reads FBX files). They are built into
the small `orrunfx-core` wheel and frozen into `orrunfx.exe`; nothing is downloaded at run time. Building it
needs a Rust toolchain (rustup) and maturin; the app does not run without the wheel
([NATIVE_CORE.md](NATIVE_CORE.md)).

Only for training, so not in the list: PyTorch (BSD-3-Clause), which `orrunfx-drape train` uses to train
Orrastra Drape, our own drape network (`pip install -e .[train]`, see [NEURAL_CLOTH.md](NEURAL_CLOTH.md)). The app
runs the trained network with numpy, so users never download PyTorch for it. The weights are ours; they get
an entry here (shipped inside the installer) in the change that first ships them.

Not yet in the list, because no code uses them yet: the other models in the film audio
plan. Each gets an entry in the same change that starts using it.

**Python tools** (`source = "python-tool"`): the audio tools pin clashing PyTorch versions, so each gets
its own environment made by `uv` under the components folder, and Orrastra runs it as a subprocess
through the variable in `env` (`ORRUNFX_TTS_PYTHON`, `ORRUNFX_MEANVC_PYTHON`, `ORRUNFX_SA3_PYTHON`).
Their Hugging Face models are fetched ahead of time, file by file with sha256 checks, into the shared
cache (`HF_HOME`, default `components/huggingface`), so the first use needs no network. Files nobody may
fetch for you (behind a click-through page) are listed under `manual`: the window links to them and has
an "Add file…" button. For gated models, give the window a Hugging Face read token (or set `HF_TOKEN`).

**Hidden components** (`hidden = "why"`) belong to paused work: the setup window, the installer, the
first-run offer and `orrunfx-components list` leave them out, but `orrunfx-components install <id>` still
installs one and the app still uses one that is installed. For 0.1 three film-audio models are hidden
(their Hugging Face requirements are not pinned yet, backlog B12).

ComfyUI and the SDXL painting set (RealVisXL, ControlNet Union, IP-Adapter Plus, CLIP ViT-H) were dropped
before 0.1 (owner decision): the AI character painter will run its chosen model inside Orrastra
([handoff/ROADMAP_FULL.md](handoff/ROADMAP_FULL.md) 2.13) and gets its entry when that code lands.

**Free paint materials** are content, not a component: the Library's Materials (also Paint > Free Materials) reads the public lists of
Poly Haven and ambientCG (both CC0) and downloads a material's maps only when someone picks it, into
`~/.orrunfx/paint/library` (`ORRUNFX_PAINT_LIBRARY` overrides). Nothing is fetched before that. The code is
`orrunfx.paint.library`, under `[network]` in `components.toml`.

**Ready-made models** (Library > Models: furniture, household things, tools, food, building parts) are content too: CC0 models from Poly
Haven and Grab3D (animals and monsters), listed with every file's address, size and sha256 in `src/orrunfx/library/props.json`. One is downloaded when it is first placed, into
`orrastra/models` in the app data folder (`ORRUNFX_PROPS_DIR` overrides). The code is `orrunfx.library.props`.

**Real places** (Terrain > Get this place) are data too: the heights of a place in the United States, read from the US Geological Survey's 3D
Elevation Program (public domain) when someone asks for that place. Only the piece asked for is fetched, and kept in `places` in the app data
folder. The code is `orrunfx.terrain.places`.

## Where things go

| What | Where |
| --- | --- |
| Downloads | `%LOCALAPPDATA%\Orrastra\components` on Windows, `~/.local/share/orrastra/components` on Linux (`ORRUNFX_COMPONENTS_HOME` overrides) |
| Shipped by the installer | `components` beside `orrunfx.exe` (read only) |
| Settings | `settings.json` in the downloads folder |

Every install writes a marker (`.markers/<id>.json`) only after the files are checked and unpacked, so
a half-finished install never counts. Removing a component (`orrunfx-components uninstall ID`) deletes
its folder; a bundled copy or one you installed yourself (Blender) is never touched.

## How downloads stay safe and resumable

- Each file has a pinned size and sha256 in the list. A file that does not match is deleted, never used.
  GitHub releases are checked against the sha256 the list pins per file (`asset_sha256`, required with a pinned
  tag: ZOZO) or, for a release that follows the newest (uv), the one GitHub publishes; a file with neither
  is refused, never downloaded unchecked. Source from a GitHub repo (`github-commit`) is pinned to a full
  commit id instead.
  Blender is checked against the sha256 list blender.org publishes beside each release (`checksums`
  instead of `sha256`); a file the list does not name is refused.
- A component with `locate` (Blender) first looks for a copy the user installed; when one is found the
  window shows it as found, `ORRUNFX_BLENDER` points at it, and setup never downloads or removes it.
- Files arrive as `name.part` and are renamed only when complete. Stopping (the Stop button, closing the
  window, a dropped connection) keeps the `.part`; the next try asks the server for the rest.
- Network errors are retried four times with a growing wait. A missing file (404) fails at once with a
  clear message on its row.
- Archives are unpacked beside the old version and swapped in at the end, so a failed update leaves the
  old one working. Paths that would land outside the folder are refused.

## Updates

"Check for updates" in the setup window (and `orrunfx-components updates [--install]`) compares each tool
setup downloaded with what it would fetch now: the newest release for tools that follow releases
(uv), or the version the list pins (it changes when Orrastra itself updates). Tools with a newer
version get ticked with "update: old → new"; downloading them swaps the new version in and keeps what
`preserve` names (such as models you added). Tools inside the installer update with the installer, and a copy you
installed yourself (Blender) is never touched. With no network the check just finds nothing.

## Adding a tool (keep this list up to date)

When code starts to download anything, the same change adds it here. `tests/components/test_drift.py`
enforces it:

1. Add a `[[component]]` to `components.toml`: id, name, a one-line purpose, group, product, licence and
   its link, `redistribute` (does the licence let us ship it?), `bundle`, size and sha256 of each file,
   where it goes (`dest`) and the environment variable the code reads (`env`).
2. List the module that uses it under `modules`, and any version constants under `pins`.
3. Add a row to the table above.
4. Run `pytest tests/components`. It fails if a module downloads something no entry lists, if a pinned
   constant disagrees with the code, or if this page misses a component.

Licence rules: free tools only. Ship a tool inside the installer only when its licence allows
redistribution; models whose licences set use rules get `accept_licence = true`, so the user ticks
"I accept" (with the licence one click away) before the download starts. Models we may not redistribute
are still fine as downloads: the user fetches them from the maker's server through the setup window.

## CI

- `tests.yml` runs the component tests (a local server that drops connections, ignores ranges and sends
  bad bytes on cue) on every PR.
- `windows-app.yml` bundles the `bundle = true` components into the installer, installs it, and the
  installed app's self-test fails if a bundled component is missing. It also downloads ZOZO through the
  installed app (`orrunfx.exe --install-components zozo`) and checks the frozen app can load it.
- `components.yml` runs `orrunfx-components check-links` every Monday and whenever `components.toml`
  changes: every file must still be on its server with the same size and sha256.
- `components-clean-install.yml` (Mondays, by hand, and when it changes) is a clean-machine run on
  Windows and Linux: it downloads Blender (checked against blender.org's sha256 list) and a pinned, hashed
  typeface into an empty folder, checks `ORRUNFX_BLENDER` points at it and Blender starts, that the update
  check finds nothing, and that uninstalling leaves nothing behind.
