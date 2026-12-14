# Orrun FX: what has to happen before a pre-release candidate

As of Sunday Dec 13, 2026, 10:30 PM Pacific. Companion to [ROADMAP_FULL.md](ROADMAP_FULL.md).
Nothing here is decided by the owner yet unless it says "owner". Items are ordered by what blocks what, not by
effort (no time estimates, by the owner's rule).

"Pre-release candidate" here means the first build handed to people outside the project: a versioned,
installable Windows build on the **preview channel** (`docs/UPGRADE_PATH.md` "Releases"), e.g. `0.1.0-rc.1`.
It is not 1.0 and not LTS.

---

## 1. Scope: what the candidate contains (needs the owner's yes)

Proposed **in**: the Stage app; node graph and Houdini-class core; rigid bodies + SPH liquid + coupler; cloth
(VBD + our ZOZO build), pattern window C1-C4, describe-an-outfit, straps/hardware; destruction D1-D5; smoke and
fire; field modeling F1-F4b + FS1-FS6; hair H1-H8b; anatomical rig + animation through A8; characters (create,
families, mesh output); caches/export (USD, VDB, Export menu); bake process, checkpoints, autosave/recovery;
MCP + live link + Agent panel; Components window; finals rendered in Cycles through Blender.

Proposed **out** (marked experimental or hidden): Orrun Render (isolated until the owner promotes it); unified
field (U1 approved Dec 14 and being built, not in the candidate); neural cloth preview (no shipped weights yet); Paint window (phase 2 not
built); AI character painter (bake-off not run); physical sound engine and film-audio model components (paused,
B12 unpinned requirements); splats as final hero close-up look (go/no-go said "not yet"); liquids phase 4,
storm/space phase 5.

Decide also: Windows only for the candidate? (Only Windows has an installer; Linux/macOS run from source and
fall back to slow numpy twins of the Rust core without abi3 wheels, B50.)

## 2. Hard blockers (must be true before tagging)

### 2.1 Main is green and stays green
- [ ] Close **#259 CI broken on main**: (a) **#221** ZOZO CUDA fold test (1.053 vs limit 1.06; set the limit or
  duration from a measured CUDA spread, cloth owns it); (b) **ui-stress** `test_ui_monkey` seeds failing on
  Windows and Ubuntu after Gamma phase 1 (PR 333) / gas v2 (PR 334) - find the real bug, don't widen.
- [ ] Triage the 14 open `flaky` issues. Each one is either fixed or explicitly accepted as a test problem (not
  an app bug). Especially: #239/#251 hood-on-hair (kept the GPU run red), #292/#296 handle drags, #134 live-link
  token refusal, #166/#167 runner security guard, #275 node cache across processes, #159 monkey.
- [ ] One full run on main of every workflow including the nightly-only/slow ones (Linux 3.12, gpu-tests on the
  4090, ui-stress, windows-app clean install, components check-links, Rust, pip-audit, cargo-deny) all green on
  the same commit.

### 2.2 Crash safety ("never lose hours of work")
- [x] **PR 344** (review phase 4, crash-safe writes) merged.
- [ ] **B15:** sims run in a separate process by default (`ORRUNFX_SIM_PROCESS` default flipped), with the Stage
  side finished (crash toast with frame and log path, Cancel wired to `Engine.cancel_bake`, no `engine.sim.frame`
  reads in process mode).
- [ ] **B16** UI-thread stalls on scrub/flag toggles/handle drags; **B17** autosave throttled off the engine
  thread; **B18** atomic writes of settings/user data, HF token not in plaintext with default permissions;
  **B19** no full fluid particle copy to host every frame. (Check which of these PR 344 already covers.)
- [ ] Kill test: kill the app and the sim process mid-bake on the 4090; recovery reopens the scene and the bake
  resumes from the last checkpoint.
- [ ] Hostile file test (PR 332, fuzz) clean at release settings; Rust readers return errors, never abort
  (B10, PR 343 fuzz target merged).

### 2.3 Versioning and the release itself
- [x] Set a real version (`0.1.0-rc.1`, one source; docs/RELEASES.md); `orrunfx.exe --version`, installer file name and the scene
  file's writer version all agree.
- [x] A **release workflow** (windows-app.yml job `release`): on a tag, build the installer, run self-test + silent install/uninstall check,
  attach installer + SBOM + attestation + sha256 to a GitHub pre-release (today the installer is only a 30-day CI
  artifact).
- [x] The in-app update check points at the preview channel (Help > Check for Updates; channels in docs/RELEASES.md).
- [x] Release notes generated from merged PRs since the last tag (packaging/release/notes.py) (CHANGES.md is the collaborator log only).
- [x] Decide on code signing (owner 2026-12-14: on hold, unsigned preview, notes say so) (SmartScreen warns without it). Unsigned is acceptable for a preview if the notes
  say so; signing is required before a stable release.

### 2.4 Formats and API frozen for the candidate
- [ ] Scene format: current version has a migration from every earlier version, and an old-scene file from
  each format version (1-5) is in `tests/data/scenes/`. **B32** (corpus covers 18 of 76 node types and only checks
  that files open): golden output per node version for the shipped nodes.
- [ ] Every shipped node has a version; nothing changed in place since its last version (CLAUDE.md rule).
- [ ] MCP/command API reports a version; deprecation path written in the agent skill (UPGRADE_PATH checklist).
- [ ] Cache formats (`.orc` frame cache, `orrunfx.stream/1`, `orrunfx.meshstream/1`, USD caches) documented as
  stable or marked experimental.

### 2.5 Licences and components
- [ ] Licence audit of everything bundled: GPL-3.0-or-later for our code; Z-Anatomy subset (CC BY-SA);
  Rajdhani + JetBrains Mono (OFL); Steam Audio (Apache); ZOZO build (Apache); MHR assets; Warp/Newton; Qt
  (LGPL via PySide6). Third-party notices file in the installer.
- [x] `components.toml` matches what the candidate ships: ComfyUI/SDXL/IP-Adapter set dropped (owner decided),
  paused audio models hidden (`hidden`, B12), every remaining download pinned and hashed (B11/B13 done).
- [ ] Clean-machine install test on Windows without Python, CUDA toolkit or Blender: app starts, no-GPU message
  is clear and CPU fallback works, Components window installs ZOZO.

### 2.6 Gates re-run on the candidate commit (4090)
- [ ] Phase 1 gate (rigid bodies in a tank).
- [ ] Cloth gate and outfit gate (ZOZO CUDA and CPU).
- [ ] Destruction gate (glass into curtain, welded hull plate dented).
- [ ] Pod crash gate, single frame (by hand; it uses pods).
- [ ] Pyro look test (by hand).
- [ ] Hair gates (H1-H8, fur gate on GPU: the 2M-fibre limit was never measured on a GPU).
  Owner 2026-12-14: the two hood-over-hair gates may stay red for rc.1 if #369 isn't merged; #365 then ships
  as a known GPU limitation (packaging/release/known-issues.md puts it in the notes). The one accepted exception.
- [ ] Rig gates (drag 16 ms, range of motion, mocap retarget).
- [ ] Field modeling gates F2/F3/FS1-FS6.
- [ ] Performance check with `check_speed` strict (nightly mode) on the 4090; numbers recorded in the notes.

## 3. Should be done (strongly recommended for the candidate)

### 3.1 UI
- [ ] Gamma phase 2 (PR 340) merged, then **one deep judge round** on the candidate build (owner rule: deep
  rounds only after a big UI change; text-first for function judges, screenshots for look judges). Fix what it
  finds; P1/P2 bugs block.
- [ ] Classic dead code removed (B43, main_window.py ~5.9k lines).
- [ ] Every Stage verb either works or is hidden; the BRIEF "Not ready yet" list is empty or hidden in the
  candidate (poly modelling, render settings, etc.).
- [ ] 1366x768, 1920x1080 and 4K screenshots of every workspace attached to the release notes.
- [ ] "Simulate only what's in view (preview)" toggle exists and is off by default, or is not shipped.
- [ ] Non-streamed big meshes: ~2.1 s CPU per repaint (normals + thick wires) cached.

### 3.2 Docs a new user needs
- [ ] Refresh stale docs: `docs/ROADMAP.md` progress lines, `ARCHITECTURE.md` (target vs current, B54),
  `FEATURE_PARITY.md` scope rule (Blender = compositing only), `SIM_READY_MODELING.md` (no Blender add-on),
  `RENDERING.md`; parity checked against Blender 5.2/5.3 and Houdini 22.
- [ ] A short getting-started guide (install, Components, first scene from the start card, bake, export to
  Blender for comp and Cycles render).
- [ ] Known limitations page (see section 5).
- [ ] Agent skill and MCP resource match the shipped commands.

### 3.3 Upgrade-path items (from UPGRADE_PATH "Before 1.0", worth doing now)
- [ ] Project pinning of components and solver versions.
- [ ] Release channels written down (stable vs preview) and how the update check uses them.
- [ ] (1.0, not the candidate) Viewport backend interface, then Vulkan beside OpenGL.

## 4. Can wait until after the candidate

Orrun Render promotion (R8), S2b, N4/N5; unified field U1-U6; Open4DGS importer (queued after Thursday);
compiled-core LOD items on the hold list; F5-F8; A9/A10; Preferences P2/P3; Paint phases 2-5; AI painter;
neural cloth N2-N4; sound phase 5; liquids/MPM phase 4; storm/space phase 5; Poly P2-P4 and Splat S3/S4;
parity "Add" items; Nuitka; abi3 wheels for Linux/macOS (B50); merge queue.

## 5. Known limitations to state in the notes (unless fixed first)

- Windows + NVIDIA RTX is the supported target; CPU fallback is slow for big sims.
- Sim cache is RAM-only for some solvers; Warp arrays cap at 2.1B elements.
- ZOZO cloth takes keyframed colliders only (no two-way cloth vs debris); hood/hair contact is not reliable yet.
- Metal sheets don't tear through the plate or collide sheet-to-sheet.
- Splats are not the final hero close-up look; characters render as meshes in Cycles.
- Finals render in Cycles via Blender; Orrun Render is experimental and not in the app.
- Rig: knee past ~95 degrees can flip hamstring/calf; heavy bodies' skin contact gate open.
- Hair: many Smooth brush strokes slow cooking (not cached).

## 6. Suggested order

1. Owner confirms scope (section 1).
2. Green main (2.1) and crash safety (2.2), in parallel with Gamma phase 2 and PR 307 landing.
3. Versioning + release workflow (2.3), formats/API (2.4), licences/components (2.5).
4. Deep judge round and its fixes (3.1), docs (3.2).
5. Gates on the 4090 at one commit (2.6) -> tag `0.1.0-rc.1` as a GitHub pre-release on the preview channel.
