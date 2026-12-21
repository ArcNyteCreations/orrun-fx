---
name: slang-fr1-port
description: Read for why the renderer is SlangPy on Vulkan and its gotchas
---
Status: merged (2026-12-19; PRs 423, 431, 446, 483, 496 all merged)
- Decision (owner 2026-12-15): SlangPy is the Vulkan host; no Rust/ash. Vulkan only ships; D3D12/Metal are compile-checks in CI. Software fallback = Mesa lavapipe (same correctness tests must pass there). Rust core API = bytes + dirty list + generation, no Vulkan handles.
- Gates passed (4090): FLIP at Warp noise floor, 96x Warp at 10k instances, 69x one object, cold compile 4-6 s, Qt 1080p surface 4.1 ms.
- App integration: render_picture replaces grabs, shared device per API with retry on new device; real Windows TDR verified (device rebuilt, same image in 1.6 s).
- Windows lavapipe package shipped (mesa-lavapipe + vulkan-loader components, self-test "render" check).
- Gotchas: Slang optimiser miscompiled early returns in loop (ix_find); frozen app needs collect_all("slangpy"), glslang lib, .slang files; Warp-reference bench sections cannot run on cold RunPod pods (NVRTC OOM, exit 137): pods = Slang-only checks, Warp-ref gates on Obelisk.
- slangpy (Apache-2.0, ~84 MB wheel) must be in components.toml + docs/COMPONENTS.md when it ships.
- Dispatch pattern: slang-render.yml ref main, target=runpod|obelisk, checkout_ref=<full sha>, cmd=<tool path>.
