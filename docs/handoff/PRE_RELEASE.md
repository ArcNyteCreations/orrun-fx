# Orrun FX: what has to happen before a pre-release candidate

As of Monday Dec 14, 2026, 6:30 AM Pacific. Companion to [ROADMAP_FULL.md](ROADMAP_FULL.md) and
[TRACKS.md](TRACKS.md). Items are ordered by what blocks what, not by effort (no time estimates, by the owner's
rule). Live tree page (owner only): https://claude.ai/artifact/8G1z3FymowkBRqFiyogeob.

**Owner decisions so far:** scope exactly as section 1, Windows only (Dec 13, 10:34 PM); code signing on
hold, the preview ships unsigned and the notes say so (Dec 14); the `v0.1.0-rc.1` tag is pushed when every hard
blocker in section 2 is done and green on one commit, including the 4090 gates; the hand-run gates (pod crash,
pyro look) need the owner (Dec 14).

**How the candidate fits the locked-in direction (Dec 14):** the candidate ships what exists today. The unified
field, Orrun Render on bricks, node networks N2+, hands-on modelling and characters on bricks are the work after
it and are not rushed into it. Nothing new is built on the candidate's interim paths (Cycles via Blender for
finals, characters as meshes): they are what 0.1 has until Orrun Render is promoted, not new stopgaps.

"Pre-release candidate" here means the first build handed to people outside the project: a versioned,
installable Windows build on the **preview channel** (`docs/UPGRADE_PATH.md` "Releases"), e.g. `0.1.0-rc.1`.
It is not 1.0 and not LTS.

---

## 1. Scope: what the candidate contains (owner: confirmed, Windows only)

Proposed **in**: the Stage app; node graph and Houdini-class core; rigid bodies + SPH liquid + coupler; cloth
(VBD + our ZOZO build), pattern window C1-C4, describe-an-outfit, straps/hardware; destruction D1-D5; smoke and
fire; field modeling F1-F4b + FS1-FS6; hair H1-H8b; anatomical rig + animation through A8; characters (create,
families, mesh output); caches/export (USD, VDB, Export menu); bake process, checkpoints, autosave/recovery;
MCP + live link + Agent panel; Components window; finals rendered in Cycles through Blender. The UI is Stage in
the Gamma look (phases 1-7).

Proposed **out** (marked experimental or hidden): Orrun Render (isolated until the owner promotes it); unified
field U1+ (being built, not in the candidate: no user-facing brick tools yet); node networks N2/N3 land if merged
(they are Graph editing, in scope as part of the node graph) but N4+ are not in; hands-on Edit mode M1 lands with
the Gamma chain if merged, later modes are not in; neural cloth preview (no shipped weights yet); Paint window
(phase 2 not built); AI character painter (bake-off not run); physical sound engine and film-audio model
components (paused, hidden); splats as a look (dropped: splats are import/export only); liquids phase 4,
storm/space phase 5.

Windows only (owner). Linux/macOS run from source and fall back to slow numpy twins of the Rust core without
abi3 wheels (B50).

## 2. Hard blockers (must be true before tagging)

### 2.1 Main is green and stays green
- [ ] Close **#259 CI broken on main**: (a) **#221** ZOZO CUDA fold test (1.053 vs limit 1.06; set the limit or
  duration from a measured CUDA spread, cloth owns it); (b) **ui-stress** `test_ui_monkey` seeds failing on
  Windows and Ubuntu after Gamma phase 1 (PR 333) / gas v2 (PR 334) - find the real bug, don't widen;
  (c) a raw wait loop in `test_groom_stage.py` (fixed by PR 340, merged). Re-check after Gamma PR 359.
- [ ] Triage the 16 open `flaky` issues. Each one is either fixed or explicitly accepted as a test problem (not
  an app bug). Especially: #239/#251 hood-on-hair (kept the GPU run red), #292/#296 handle drags, #134 live-link
  token refusal, #166/#167 runner security guard, #275 node cache across processes, #159 monkey, #357 Gamma
  layout at 200% zoom.
- [ ] One full run on main of every workflow including the nightly-only/slow ones (Linux 3.12, gpu-tests on the
  4090, ui-stress, windows-app clean install, components check-links, Rust, pip-audit, cargo-deny) all green on
  the same commit.

### 2.2 Crash safety ("never lose hours of work")
- [x] **PR 344** (review phase 4, crash-safe writes) merged; it did B18 only.
- [ ] **B15:** sims run in a separate process by default (`ORRUNFX_SIM_PROCESS` default flipped), with the Stage
  side finished (crash toast with frame and log path, Cancel wired to `Engine.cancel_bake`, no `engine.sim.frame`
  reads in process mode).
- [ ] **B16** UI-thread stalls on scrub/flag toggles/handle drags; **B17** autosave throttled off the engine
  thread; **B19** no full fluid particle copy to host every frame.
- [x] **B18** atomic writes of settings/user data, HF token user-only (PR 344).
- [ ] Kill test: kill the app and the sim process mid-bake on the 4090; recovery reopens the scene and the bake
  resumes from the last checkpoint.
- [x] Hostile file test (PR 332, fuzz) clean; Rust readers return errors, never abort (B10 in PR 321, fuzz
  target PR 343). Re-run at release settings with the gates (2.6).

### 2.3 Versioning and the release itself (all in **PR 360**; tick when it merges)
- [ ] Set a real version (pyproject is `0.0.0`); `orrunfx.exe --version`, installer file name and the scene
  file's writer version all agree.
- [ ] A **release workflow**: on a tag, build the installer, run self-test + silent install/uninstall check,
  attach installer + SBOM + attestation + sha256 to a GitHub pre-release (today the installer is only a 30-day CI
  artifact).
- [ ] The in-app update check points at the preview channel.
- [ ] Release notes generated from merged PRs since the last tag (CHANGES.md is the collaborator log only).
- [x] Code signing decided (owner, Dec 14): on hold; the preview ships unsigned and the notes say so (SmartScreen
  warns). Signing is required before a stable release.

### 2.4 Formats and API frozen for the candidate
- [ ] Scene format: current version has a migration from every earlier version, and an old-scene file from
  each earlier format version is in `tests/data/scenes/` (0-5 today; format 6 is current, and N2/N3 bring 7 and 8,
  so a format-6 file and a format-7 file go in with them). **B32** (corpus covers 18 of 76 node types and only checks
  that files open): golden output per node version for the shipped nodes.
- [ ] Every shipped node has a version; nothing changed in place since its last version (CLAUDE.md rule).
- [ ] MCP/command API reports a version; deprecation path written in the agent skill (UPGRADE_PATH checklist).
- [ ] Cache formats (`.orc` frame cache, `orrunfx.stream/1`, `orrunfx.meshstream/1`, USD caches) documented as
  stable or marked experimental. The `stream/1` "bricks" kind (U1) is experimental in the candidate.

### 2.5 Licences and components
- [ ] Licence audit of everything bundled: GPL-3.0-or-later for our code; Z-Anatomy subset (CC BY-SA);
  Rajdhani + JetBrains Mono (OFL); Steam Audio (Apache); ZOZO build (Apache); MHR assets; Warp/Newton; Qt
  (LGPL via PySide6). Third-party notices file in the installer.
- [ ] `components.toml` matches what the candidate ships: ComfyUI/SDXL/IP-Adapter set dropped (owner), paused
  audio models hidden (B12), every remaining download pinned and hashed (B11/B13 done). In **PR 360**.
- [ ] Clean-machine install test on Windows without Python, CUDA toolkit or Blender: app starts, no-GPU message
  is clear and CPU fallback works, Components window installs ZOZO.

### 2.6 Gates re-run on the candidate commit (4090)
- [ ] Phase 1 gate (rigid bodies in a tank).
- [ ] Cloth gate and outfit gate (ZOZO CUDA and CPU).
- [ ] Destruction gate (glass into curtain, welded hull plate dented).
- [ ] Pod crash gate, single frame (by hand; it uses pods).
- [ ] Pyro look test (by hand).
- [ ] Hair gates (H1-H8, fur gate on GPU: the 2M-fibre limit was never measured on a GPU).
- [ ] Rig gates (drag 16 ms, range of motion, mocap retarget).
- [ ] Field modeling gates F2/F3/FS1-FS6.
- [ ] Performance check with `check_speed` strict (nightly mode) on the 4090; numbers recorded in the notes.

## 3. Should be done (strongly recommended for the candidate)

### 3.1 UI
- [ ] The whole Gamma chain merged (phases 1-4 done: PRs 333, 340, 356, 358; phases 5-7 in PR 359), then **one
  deep judge round** on the candidate build (owner rule: deep rounds only after a big UI change; text-first for
  function judges, screenshots for look judges). Fix what it finds; P1/P2 bugs block.
- [ ] Classic dead code removed (B43, main_window.py ~5.9k lines).
- [ ] Every Stage verb either works or is hidden; the BRIEF "Not ready yet" list is empty or hidden in the
  candidate (poly modelling, render settings, etc.).
- [ ] 1366x768, 1920x1080 and 4K screenshots of every workspace attached to the release notes.
- [ ] "Simulate only what's in view (preview)" toggle exists and is off by default, or is not shipped.
- [ ] Non-streamed big meshes: ~2.1 s CPU per repaint (normals + thick wires) cached.

### 3.2 Docs a new user needs
- [ ] Refresh stale docs: handoff roadmap, tracks and this file rewritten to the locked-in direction (Dec 14);
  still to do: `docs/ROADMAP.md` progress lines, `FEATURE_PARITY.md` scope rule (Blender = compositing only),
  `SIM_READY_MODELING.md` (no Blender add-on), `RENDERING.md` (renderer thread); parity checked against Blender
  5.2/5.3 and Houdini 22. (`ARCHITECTURE.md` current vs target done in PR 322.)
- [ ] A short getting-started guide (install, Components, first scene from the start card, bake, export to
  Blender for comp and Cycles render).
- [ ] Known limitations page (see section 5).
- [ ] Agent skill and MCP resource match the shipped commands.

### 3.3 Upgrade-path items (from UPGRADE_PATH "Before 1.0", worth doing now)
- [ ] Project pinning of components and solver versions.
- [ ] Release channels written down (stable vs preview) and how the update check uses them (`docs/RELEASES.md`,
  PR 360).
- [ ] (1.0, not the candidate) Viewport backend interface, then Vulkan beside OpenGL.

## 4. Can wait until after the candidate

The priority tracks, in order: Orrun Render on the field (FR3-FR9, then FR7 hero gate and promotion), node
networks N4-N6, hands-on modelling and rigging (R1 onward), characters on bricks (C1-C6); with the unified field
U2-U6 under them. Then: F6 clean quads; A9/A10; Preferences P2/P3; Paint phases 2-5; AI painter; neural cloth
N2-N4; sound phase 5; liquids/MPM phase 4; storm/space phase 5; parity "Add" items; Nuitka; abi3 wheels for
Linux/macOS (B50); merge queue; Open4DGS importer (import only, owner's go).

Not coming (dropped Dec 14): S2b and other splat-only renderer work, splat LOD, F5 splat output, character Splat
S3/S4 and Poly P2-P4 as separate paths. Held: F7, Rust mesh LOD, field-to-solver bridges (until U3).

## 5. Known limitations to state in the notes (unless fixed first)

- Windows + NVIDIA RTX is the supported target; CPU fallback is slow for big sims.
- Sim cache is RAM-only for some solvers; Warp arrays cap at 2.1B elements.
- ZOZO cloth takes keyframed colliders only (no two-way cloth vs debris); hood/hair contact is not reliable yet.
- Metal sheets don't tear through the plate or collide sheet-to-sheet.
- Characters render as meshes in Cycles; photoreal characters on bricks come after the candidate.
- Finals render in Cycles via Blender; Orrun Render is experimental and not in the app.
- Splats are import/export only.
- The installer is unsigned, so Windows SmartScreen warns on first run.
- Rig: knee past ~95 degrees can flip hamstring/calf; heavy bodies' skin contact gate open.
- Hair: many Smooth brush strokes slow cooking (not cached).

## 6. Suggested order

1. Owner confirms scope (section 1). **Done.**
2. Green main (2.1) and crash safety (2.2), in parallel with the Gamma chain (PR 359) and PR 307 landing.
   **Now.**
3. Versioning + release workflow (2.3), formats/API (2.4), licences/components (2.5).
4. Deep judge round and its fixes (3.1), docs (3.2).
5. Gates on the 4090 at one commit (2.6) -> tag `0.1.0-rc.1` as a GitHub pre-release on the preview channel.
