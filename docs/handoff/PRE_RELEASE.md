> **STALE BANNER (2026-12-21).** As of 2026-12-14. Lines naming the Warp/splat-era renderer are history; the finger gate is no longer a blocker. Current state: STATE.md.

# Orrun FX: what has to happen before a pre-release candidate

As of Monday Dec 14, 2026, 10:30 AM Pacific. Companion to [ROADMAP_FULL.md](ROADMAP_FULL.md) and
[TRACKS.md](TRACKS.md). Items are ordered by what blocks what, not by effort (no time estimates, by the owner's
rule). Live tree page (owner only): https://claude.ai/artifact/8G1z3FymowkBRqFiyogeob.

**Owner decisions so far:** scope exactly as section 1, Windows only (Dec 13, 10:34 PM); code signing on
hold, the preview ships unsigned and the notes say so (Dec 14); the `v0.1.0-rc.1` tag is pushed when every hard
blocker in section 2 is done and green on one commit, including the 4090 gates (Dec 14). **The owner runs no
tests by hand (Dec 14):** every gate runs in CI on the 4090 (every merge or nightly), look checks go to a judge
round from the stills in the `look-judge` issues, and the release job checks the full runs on the tag's commit
(`orrunfx.cloud.full_runs`). **Scope change (owner, Dec 14, 10:19 AM): the renderer and the unified field
must be in rc.1, "or it's not a real app test".**

**The cut (owner chose "Everything to the finger gate", Dec 14, 10:20 AM):** rc.1 ships objects and characters on
the unified field (U1 store + U2 views in the app), **Orrun Render promoted into the app** for the viewport and
finals, real strand hair (FR8), posed characters through shell maps (FR9), photoreal characters on bricks (C1-C6),
and the tag waits for the **finger gate** and the **head-skin judges** as the look bar (section 2.7). FR7 (renderer vs
Cycles/Mitsuba) is no longer a blocker: owner, Dec 18, 10:07 PM UTC; it runs weekly as a regression check.
Cycles via Blender is no longer how rc.1 renders. This is now the longest path to the tag.

"Pre-release candidate" here means the first build handed to people outside the project: a versioned,
installable Windows build on the **preview channel** (`docs/UPGRADE_PATH.md` "Releases"), e.g. `0.1.0-rc.1`.
It is not 1.0 and not LTS.

---

## 1. Scope: what the candidate contains (owner: confirmed Dec 13, Windows only; renderer + field added Dec 14)

Proposed **in**: the Stage app; node graph and Houdini-class core; rigid bodies + SPH liquid + coupler; cloth
(VBD + our ZOZO build), pattern window C1-C4, describe-an-outfit, straps/hardware; destruction D1-D5; smoke and
fire; field modeling F1-F4b + FS1-FS6; hair H1-H8b; anatomical rig + animation through A8; characters (create,
families; on bricks per 2.7); caches/export (USD, VDB, Export menu); bake process, checkpoints, autosave/recovery;
MCP + live link + Agent panel; Components window. **Added Dec 14:** the unified field (objects stored as bricks,
U1 + U2 views; quads for Blender export) and **Orrun Render in the app** for viewport and finals (multilayer EXR
with Blender pass names). The UI is Stage in the Gamma look (phases 1-7, merged); node networks N2/N3 (merged) and
hands-on Edit mode M1 (merged) are in.

**Added Dec 14 (full cut):** characters on bricks (C1-C6) with biophysical skin, strand hair (FR8) and shell
posing (FR9).

**Not in this build** (marked experimental or hidden): unified field U3-U6; node networks
N4+ and hands-on modes after M1/R1 unless merged by the candidate commit; neural cloth preview (no shipped weights yet); Paint window
(phase 2 not built); AI character painter (bake-off not run); physical sound engine and film-audio model
components (paused, hidden); splats as a look (dropped: splats are import/export only); liquids phase 4,
storm/space phase 5.

Windows only (owner). Linux/macOS run from source and fall back to slow numpy twins of the Rust core without
abi3 wheels (B50).

## 2. Hard blockers (must be true before tagging)

### 2.1 Main is green and stays green
- [ ] Close **#259 CI broken on main** (**PR 368** open: #259, #221, flaky triage): (a) **#221** ZOZO CUDA fold test (1.053 vs limit 1.06; set the limit or
  duration from a measured CUDA spread, cloth owns it); (b) **ui-stress** `test_ui_monkey` seeds failing on
  Windows and Ubuntu after Gamma phase 1 (PR 333) / gas v2 (PR 334) - find the real bug, don't widen;
  (c) a raw wait loop in `test_groom_stage.py` (fixed by PR 340, merged). Re-check now that Gamma PR 359 merged.
- [ ] Triage the 16 open `flaky` issues. Each one is either fixed or explicitly accepted as a test problem (not
  an app bug). Especially: #239/#251 hood-on-hair (kept the GPU run red), #292/#296 handle drags, #134 live-link
  token refusal, #166/#167 runner security guard, #275 node cache across processes, #159 monkey, #357 Gamma
  layout at 200% zoom.
- [ ] One full run on main of every workflow including the nightly-only/slow ones (Linux 3.12, gpu-tests on the
  4090, ui-stress, windows-app clean install, components check-links, Rust, pip-audit, cargo-deny) all green on
  the same commit.

### 2.2 Crash safety ("never lose hours of work")
- [x] **PR 344** (review phase 4, crash-safe writes) merged; it did B18 only.
- [x] **B15:** sims run in a separate process by default, with the Stage side (PR 363).
- [x] **B16** UI-thread stalls, **B17** autosave throttled, **B19** no full fluid copy every frame (PR 363).
- [x] **B18** atomic writes of settings/user data, HF token user-only (PR 344).
- [x] Kill test in CI: `tests/crash/test_kill_app_mid_bake.py` (PR 363).
- [ ] Kill test on the 4090: automated (`tests/crash/test_kill_app_mid_bake.py` on CUDA in `gpu-tests`, every
  merge and nightly; `docs/handoff/KILL_TEST.md`). Done when it is green in a full GPU run on the candidate.
- [x] Hostile file test (PR 332, fuzz) clean; Rust readers return errors, never abort (B10 in PR 321, fuzz
  target PR 343). Re-run at release settings with the gates (2.6).

### 2.3 Versioning and the release itself (PR 360)
- [x] Set a real version (`0.1.0-rc.1`, one source; docs/RELEASES.md); `orrunfx.exe --version`, installer file name and the scene
  file's writer version all agree.
- [x] A **release workflow** (windows-app.yml job `release`): on a tag, build the installer, run self-test + silent install/uninstall check,
  attach installer + SBOM + attestation + sha256 to a GitHub pre-release (today the installer is only a 30-day CI
  artifact).
- [x] The in-app update check points at the preview channel (Help > Check for Updates; channels in docs/RELEASES.md).
- [x] Release notes generated from merged PRs since the last tag (packaging/release/notes.py; known limitations
  from packaging/release/known-issues.md).
- [x] Code signing decided (owner, Dec 14): on hold; the preview ships unsigned and the notes say so (SmartScreen
  warns). Signing is required before a stable release.

### 2.4 Formats and API frozen for the candidate
- [ ] Scene format: current version has a migration from every earlier version, and an old-scene file from
  each earlier format version is in `tests/data/scenes/` (format 8 is current since N2/N3; check files for 6 and 7
  are there). Bricks in a scene need their own format step if 2.7 changes the scene file. **B32** (corpus covers 18 of 76 node types and only checks
  that files open): golden output per node version for the shipped nodes.
- [ ] Every shipped node has a version; nothing changed in place since its last version (CLAUDE.md rule).
- [x] MCP/command API reports a version; deprecation path written in the agent skill (UPGRADE_PATH checklist).
- [ ] Cache formats (`.orc` frame cache, `orrunfx.stream/1`, `orrunfx.meshstream/1`, USD caches) documented as
  stable or marked experimental. The `stream/1` "bricks" kind (U1) ships in the candidate, so it is frozen (versioned, golden file) too.

### 2.5 Licences and components
- [x] Licence audit of everything bundled: GPL-3.0-or-later for our code; Z-Anatomy subset (CC BY-SA);
  Rajdhani + JetBrains Mono (OFL); Steam Audio (Apache); ZOZO build (Apache); MHR assets; Warp/Newton; Qt
  (LGPL via PySide6). Third-party notices file in the installer.
- [x] `components.toml` matches what the candidate ships: ComfyUI/SDXL/IP-Adapter set dropped (owner decided),
  paused audio models hidden (`hidden`, B12), every remaining download pinned and hashed (B11/B13 done).
- [x] Clean-machine install test on Windows without Python, CUDA toolkit or Blender: app starts, no-GPU message
  is clear and CPU fallback works, Components window installs ZOZO. Automatic: windows-app job clean-machine, green
  on run 49399162089; GPU path in the 4090 suite.

### 2.6 Gates re-run on the candidate commit (4090)
- [ ] Phase 1 gate (rigid bodies in a tank).
- [ ] Cloth gate and outfit gate (ZOZO CUDA and CPU).
- [ ] Destruction gate (glass into curtain, welded hull plate dented).
- [ ] Pod crash gate, single frame (`pod-crash-gate.yml`, nightly on the 4090; the numeric gate passes and a judge
  round passes the stills in the "Look check: pod-crash-gate" issue).
- [ ] Pyro look test (`pyro-look.yml`, nightly on the 4090; a judge round passes the "Look check: pyro-look" stills).
- [ ] GPU repeat gates (`gpu_repeat` tests, e.g. hood over hair #365: 4 extra CUDA runs nightly, all pass) and the
  `look_still` stills judged from the "Look check: gpu-nightly" issue.
- [ ] Hair gates (H1-H8, fur gate on GPU: the 2M-fibre limit was never measured on a GPU).
  Owner 2026-12-14: the two hood-over-hair gates may stay red for rc.1 if #369 isn't merged; #365 then ships
  as a known GPU limitation (packaging/release/known-issues.md puts it in the notes). The one accepted exception.
- [ ] Rig gates (drag 16 ms, range of motion, mocap retarget).
- [ ] Field modeling gates F2/F3/FS1-FS6.
- [ ] Performance check with `check_speed` strict (nightly mode) on the 4090; numbers recorded in the notes.

### 2.7 Renderer and unified field in the app (owner, Dec 14)
Status refreshed Dec 17 (the renderer moved to Slang on Vulkan on Dec 15; the Warp renderer is retired).
- [x] **U1** brick store merged (PR 354).
- [x] **U2** views from bricks merged (PR 397): quads for Blender export, particles, strands, export splats, deform
  views, Field Views node.
- [ ] Objects live in the app as brick stores: field-modelled objects and imported meshes (textured props) become
  stores; edits (M1 Edit mode) and the scene file keep them; sims read their views until U3. In: viewport from
  stores (PR 405), Rust brick generations and scene format 9 (PR 422), Field Import of textured meshes (PRs 477,
  482). Check: every sim reads the store's views.
- [x] **FR3** U1 reader (edge cells, facing-frame normals, judge asks): PR 398, on Slang since PR 423.
- [x] **FR4** brick-glued light caches, denoiser, motion vectors: on Slang in PR 443.
- [ ] **FR5** viewport straight from bricks, 1080p 30 fps on the 4090 (no splat fallback): done for field objects
  (PR 443: Rendered 1080p 2.5 ms a frame on the 4090; film preview when still, PR 493). **Open:** meshes
  (characters, cloth, sim output) drawn in the same renderer; the Rendered view traces one field object today
  (the real-time core takes field instances and the sun only).
- [x] **No mesh-preview fallback:** every viewport mode draws from the brick store; the mesher runs only for export
  (PR 405; the Vulkan viewport replaced the GL one in PR 443). Software fallback is Mesa lavapipe (one code path);
  its Windows package is being added as a component.
- [x] **FR6** film mode for finals: SSS, volumes (smoke and fire), multilayer EXR with Blender pass names,
  Cryptomatte, light groups (PR 411, on Slang in PR 432; Open Image Denoise in PR 491).
- [ ] **Promotion:** Orrun Render moves out of `experimental/` into the app (the isolation rule ends at rc.1);
  Stage's Rendered view mode and the render/export path use it; Cycles is no longer needed to make a final.
  **Open:** the app's Render menu saves viewport images and flipbooks only; final frames still go through Blender
  (`src/orrunfx/render/blender*.py`). Needed: the scene into film mode, Render Image / Animation to multilayer EXR.
- [x] **FR8** strand hair primitive (Huang near-field BSDF with melanin, vellus): PR 406, on Slang in PR 454.
  **Open:** film mode doesn't take strands yet (the real-time core does).
- [x] **FR9** posed bodies through shell maps: PR 418, on Slang in PR 454. **Open:** film mode doesn't take shells yet.
- [ ] **Characters on bricks C0-C6:** C0 (PR 307), C1 stores + skin channels (PR 403), C2 detail recipe (PR 430)
  merged; C3 shell posing rides in PR 453 (hands grown from anatomy); C4 strand hair with vellus, C5 live blood,
  C6 finger gate open. Character creation in the app makes brick characters.
- **FR7 hero gate + finger macro gate: NOT a blocker** (owner, Dec 18: real scans in Orrun Render already score
  7-7.5 with the judges, so the renderer isn't what limits realism). Kept as a **weekly regression check**, not
  gating the tag (automated, `orrunrender.bench.fr7`, weekly `slang-render` (Sundays 02:00 UTC) with
  `only=fr7` on the 4090, stills in the "Look check: fr7" issue): hero = Khronos sample props as U1 stores vs
  Cycles rendering their mesh + textures (FLIP over frame and edges within 0.03 of Cycles' own noise floor, edge
  specks) and the props in one scene within 16 GB of GPU memory (24 GB with 8 spare); finger = skin vs Mitsuba 3
  on the same skin media with a real epidermis layer (FLIP <= 0.03 and mean-colour dE <= 1 per region), vellus vs
  Cycles' Huang hair (within 0.03 of its noise floor) in film mode; free macro photos give texture statistics to
  the judges. Then the owner's blind A/B (`orrunrender.bench.fr7_ab` page from the same run; ours preferred in 2 of
  3 shots). The owner's own polarised macro photo is not used (owner rule: no finger photos of the owner).
- [ ] Gates in 2.6 re-run with Orrun Render as the renderer (pyro look in Orrun Render).

## 3. Should be done (strongly recommended for the candidate)

### 3.1 UI
- [x] The whole Gamma chain merged (PRs 333, 340, 356, 358, 359).
- [ ] Then **one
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
  Blender for comp, render in Orrun Render).
- [ ] Known limitations page (see section 5).
- [ ] Agent skill and MCP resource match the shipped commands.

### 3.3 Upgrade-path items (from UPGRADE_PATH "Before 1.0", worth doing now)
- [ ] Project pinning of components and solver versions.
- [ ] Release channels written down (stable vs preview) and how the update check uses them (`docs/RELEASES.md`,
  PR 360).
- [ ] (1.0, not the candidate) Viewport backend interface, then Vulkan beside OpenGL.

## 4. Can wait until after the candidate

Node networks N4-N6 and hands-on modelling and rigging (R1 onward) where not merged by the candidate commit; the
unified field U3-U6; renderer N4 inverse skin from photos (photo-to-skin), N5, R6 path guiding / ReSTIR. Then: F6 clean quads; A9/A10; Preferences P2/P3; Paint phases 2-5; AI painter; neural cloth
N2-N4; sound phase 5; liquids/MPM phase 4; storm/space phase 5; parity "Add" items; Nuitka; abi3 wheels for
Linux/macOS (B50); merge queue; Open4DGS importer (import only, owner's go).

Not coming (dropped Dec 14): S2b and other splat-only renderer work, splat LOD, F5 splat output, character Splat
S3/S4 and Poly P2-P4 as separate paths. Held: F7, Rust mesh LOD, field-to-solver bridges (until U3).

## 5. Known limitations to state in the notes (unless fixed first)

`packaging/release/known-issues.md` carries these into the release notes; keep the two in step.

- Windows + NVIDIA RTX is the supported target; CPU fallback is slow for big sims.
- Sim cache is RAM-only for some solvers; Warp arrays cap at 2.1B elements.
- ZOZO cloth takes keyframed colliders only (no two-way cloth vs debris); hood/hair contact is not reliable yet.
- Metal sheets don't tear through the plate or collide sheet-to-sheet.
- Splats are import/export only.
- The installer is unsigned, so Windows SmartScreen warns on first run.
- Rig: knee past ~95 degrees can flip hamstring/calf; heavy bodies' skin contact gate open.
- Hair: many Smooth brush strokes slow cooking (not cached).

## 6. Suggested order

1. Owner confirms scope (section 1). **Done.**
2. Green main (2.1, PR 368) and crash safety (2.2, done; the CUDA kill test runs in gpu-tests). **Now**, in parallel with U1/U2
   and the whole of 2.7 (U1/U2, renderer FR3-FR9, characters C1-C6), which is now the longest path to the tag.
3. Versioning + release workflow (2.3), formats/API (2.4), licences/components (2.5).
4. Deep judge round and its fixes (3.1), docs (3.2).
5. Finger gate + head-skin judges (2.7; FR7 is a weekly regression check, not a blocker), then all gates on the 4090 at one commit (2.6) -> tag `0.1.0-rc.1` as a GitHub pre-release on the preview channel.
