# Orrastra

*Formerly Orrun FX. The code, commands and repository keep the names `orrunfx` and `orrun-fx`; scenes are still `.orrun` files.*

An original, open-source, node-based simulation and VFX engine for film work, with its own Slang/Vulkan renderer. Its simulations run on Slang compute too.

> **Status: getting ready for the first release candidate, 0.1.0-rc.1** (Windows, not code-signed). Start with [Getting started](docs/GETTING_STARTED.md). Downloads are on the [Releases page](https://github.com/ArcNyteCreations/orrun-fx/releases).

## What it is

Orrastra is a GPU simulation engine with a node graph on top. Artists build effects as graphs of nodes; AI agents build and run the same graphs through an MCP API. Cloth, rigid bodies, destruction, smoke, fire, liquids and storms all run in **one shared scene** and interact through a common coupling layer.

The first target shot is a **cryo pod crashing on the planet Orrun**: a rigid hull tearing through terrain, debris, a pilot's cryosuit and straps, then fire, smoke, lightning and a storm.

## The bar

Better than Houdini for simulation and better than Marvelous Designer for garments. That means film-quality results, a UI artists enjoy, and AI agents as first-class users. Quality comes before speed in every phase: a phase is done when its gate shot looks right, not when the code merely runs.

## Key decisions

| Area | Decision |
| --- | --- |
| Platform | Windows 10/11 first |
| GPU | NVIDIA RTX (Turing or newer) is the primary path; simulations and rendering use Vulkan, with Mesa lavapipe as the software fallback where there is no card |
| Engine | Python + Slang/Vulkan for rendering; sims on Slang compute, the rest in a compiled Rust core; shipped as its own library (`orrunfx`) |
| Agent API | MCP server over the same command API the UI uses |
| Front end | Standalone Qt 6 app (PySide6) with our own node editor and GPU viewport, built to studio standard from day one. Not a Blender add-on or fork |
| Rendering | Orrastra Render (own Slang/Vulkan path tracer, film and viewport); USD + VDB export for Blender compositing; Blender code may be reused under the GPL |
| Formats | OpenUSD scenes, OpenVDB / NanoVDB volumes, Alembic and OpenEXR caches |
| License | GPL-3.0-or-later |

## Clean-room policy

Orrastra is an original work. It is built from published papers, public documentation and permissively or GPL-compatibly licensed open-source code. **No Houdini code, binaries, decompiled or reverse-engineered material** may be used or referenced in this repository.

## Documents

- [Getting started](docs/GETTING_STARTED.md): install, a first scene, a first render
- [Try it](docs/TRY_IT.md): three short exercises and how to report problems
- [Field playbook](src/orrunfx/agent/playbook.md): how to use Unified Fields in any film scene, with an alcove built from first curve to damage
- [Architecture](docs/ARCHITECTURE.md): layers, coupling framework, command and MCP API
- [Roadmap](docs/ROADMAP.md): phases and the test shot that gates each one
- [Phase 1 spec](docs/PHASE1_SPEC.md): the multi-solver coupling framework
- [Moving shots between tools](docs/INTERCHANGE.md): USD, Alembic, glTF and FBX in and out, and rendering without the app
- [UI design](docs/UI_DESIGN.md): goals and standards for the interface
- [Cloth engine](docs/CLOTH.md): garments from sewing patterns, straps, hardware and the phase-2 cloth gate
- [Characters](docs/characters/orrun-fx-merge-plan.md): inside-out anatomical characters (`src/orrunfx/character/core`), one core
- [Sim-ready modeling](docs/SIM_READY_MODELING.md): modeling houses, mechanisms and props with physical materials, thickness and joints for destruction

## Layout

```
src/orrunfx/
  core/       command API, node graph, parameters
  scene/      shared scene state, clock, USD I/O
  coupling/   collider, force and field interfaces; coupler and scheduler
  solvers/    solver adapters
  mcp/        MCP server exposing the command API
  app/        standalone Qt 6 application (UI, node editor, viewport)
tests/        unit tests and coupling regression shots
```

## Running from source

```
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -e .[dev]
python -m orrunfx.gate --seconds 10 --usd gate.usda   # runs the phase-1 gate
python -m orrunfx.cloth.gate                         # runs the phase-2 cloth gate
python -m pytest                                      # add -m "not slow" to skip simulations
python -m orrunfx.mcp                                 # MCP server on stdio
python -m orrunfx.app                                 # the app
```

`gate.usda` opens in Blender (File > Import > Universal Scene Description).

## Testing

Every PR runs unit, UI and fast extreme tests (fuzzing, property tests, physics sanity, golden images, crash safety, huge scenes, soak) on Windows and Linux; the heavy versions and an AI agent tester run nightly on the RTX 4090. See [docs/TESTING.md](docs/TESTING.md).

## Requirements

- Windows 10/11 x64, Python 3.11+ (tested with 3.13)
- NVIDIA RTX GPU with a recent driver (CPU-only works, slower)

## Credits

The interface look and icons come from [Blender](https://www.blender.org)'s default theme and icon set (GPL-2.0-or-later, Blender Authors); see `src/orrunfx/app/icons/blender/README.md`. Orrastra is not affiliated with or endorsed by the Blender Foundation.

## License

Copyright (C) 2026 the Orrastra contributors.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE).

Testing, including the UI stress tests: [docs/TESTING.md](docs/TESTING.md).
Windows installer, built and tested on every PR: [docs/WINDOWS_APP.md](docs/WINDOWS_APP.md).
Driving it from Claude, Hermes or any MCP agent: [docs/AGENTS.md](docs/AGENTS.md).
