> **STALE BANNER (2026-12-21).** Written for work until Dec 17. The owner rules in START_HERE.md win where they differ.

# Rules and decisions (from the owner, Dec 11-14, 2026)

These are Tora's standing rules from the project memory. Repo rules in `CLAUDE.md` still apply on top. When a
rule here and something you'd do by default disagree, the rule wins. If a rule seems to conflict with the work,
say so plainly instead of quietly working around it.

## Direction

- **Locked in (Dec 14): "No more temp tech."** One unified material field per object (sparse 8^3 bricks), read
  and written by modeller, solvers and renderer. Orrun Render traces bricks directly, both real-time (1080p30 on
  the 4090) and film quality (replaces Cycles). Splats are import/export only (no viewport, fallback, storage,
  LOD or look work). Hair is real strands. Priority: renderer, node networks, hands-on modelling and rigging,
  characters on bricks. The hold list is in TRACKS.md "Held and dropped".
- **While the owner is away**, a call that would need them goes to a judge round and its advice is taken; log
  it as one file in `docs/handoff/decisions/` (CHANGES.md explains; never edit a shared table). Exception: the
  release tag (only when every pre-release blocker is green and the full runs passed on that commit).
- **The owner runs no tests by hand (Dec 14).** Every gate runs in CI (the 4090 runner or nightly); a look check
  goes to a judge round from rendered images.
- **CI tiers (Dec 14, 4x speed plan).** PRs run the quick tier; main and the nightly run everything
  (docs/TESTING.md "What runs where"). Don't add PR-only workarounds for slow tests: they are measured and left
  to main automatically. A red main is fixed first (one owner per failure, CLAUDE.md).
- **Bold is the north star.** Don't follow well-trodden paths unless they're the only way. Judge options on
  merit, never by effort.
- **Never estimate in human dev time** (weeks, months). Past estimates steered the project wrong.
- **Future-proof for huge scenes and crash safety**: out-of-core and streaming, crash isolation,
  autosave/checkpoints. Benchmark scene = the "living town". Known limit: Warp 2.1B-element array cap.
- **Blender is only for compositing.** Everything else lives in Orrun FX (modeling, rig, animation, hair,
  sculpting). Final frames come from Orrun Render as multilayer EXR with Blender pass names (Cycles via Blender
  until it is promoted). No deep EXR. Quads go out for Blender export.
- **Research must be current**: prefer 2024-2026 papers and products. Old work only as background, labelled so.
- **Only free tools.** Licences checked from the raw LICENSE file. No SMPL/SKEL/FLAME or other non-commercial
  data. Every outside tool or model goes into `src/orrunfx/components/components.toml` and
  `docs/COMPONENTS.md` in the same PR (`pytest tests/components` enforces it).
- **AI helps, never forced.** Every AI feature is optional; the app never starts an agent on its own.

## UI

- **Stage is the only UI.** Classic is removed. All new UI goes into Stage and follows the design system
  (tokens only from `theme.py` TOKENS; `test_ui_lint` bans raw colours; names in `app/names.py`). Look: light
  frosted glass, thin metal edge, cut corners, crisp buttons, cyberpunk sci-fi but clean, uncluttered.
- **Screenshots after every UI-changing merge** (1366 and 1920 wide), so the owner can see it.
- New UI actions go into the UI monkey test.
- **UI judges** (`judges-harness/`): no routine rounds, no nightly run. A deep round only after a big UI change.
  Function judges (Theo, Mira, Sam, Yuna, Diego, Sola, Vael) read `dump_ui` text; look judges (Rafe, Priya, Kade,
  Ingrid for contrast) get screenshots. The output is the bugs found, not scores. Small fixes never trigger a
  round. Judges don't score tools still being built ("not ready" list in BRIEF.md).
- Sims sleep by **activity** by default. Freezing what's out of view is an opt-in preview toggle only.

## PRs and CI

- **Never wait on the owner to finish PRs.** Open PRs **ready (not draft)**, turn on **auto-merge**, move on.
  (PR description starts with a line naming who asked for it.)
- **One PR per phase.** Fold small follow-ups, review fixes and screenshot fixes into the phase's open PR or the
  stacked next branch. Separate PRs only for a red main, a shared CI break, or work another thread waits on.
- **CI is the pace-setter; never idle on it.** While a PR's checks run, start the next phase on a branch made
  from that PR's branch. When the first PR merges, merge main into the new branch and open its PR. Never open the
  stacked PR before its base merged.
- **No catch-up merges of main.** Merge main only for a real conflict or when you need something that just landed.
- **Push once per finished step**, not every commit (each push restarts the full CI run).
- **One owner per shared CI failure.** Check open `ci-broken` and `flaky` issues first; if none, open one,
  assign yourself, and fix it in its own small PR. Never skip, disable or quarantine a test by hand to get green
  (flaky quarantine is automatic through `flaky` issues).
- Speed limits in tests use `check_speed`/`assert_fast`, never raw time asserts. Every job needs
  `timeout-minutes`.
- **Never change a shipped node's behaviour or the scene format in place**: add a node version or a format
  migration, plus an old file in `tests/data/scenes/`.
- Tests must never read real credentials (point HOME, HF_HOME etc. at tmp_path); never print secrets in logs.
  The repo is public.

## GPU and money

- Local 4090 runner first (the owner's PC, label `local-gpu`); if busy or unreachable, a RunPod 4090 pod. Faster
  cards (5090, PRO 6000) only for jobs that would take over an hour on a 4090. Routing is automatic in
  `src/orrunfx/cloud/runpod.py`; don't hand-pick.
- RunPod is prepaid credit (about $80 at last count, partly spent). **Ask the owner before any large cloud job**
  (multi-pod renders, anything over 30 min on a fast card). Pod-heavy gates (`pyro-look`, `pod-crash-gate`) run
  nightly on the local 4090 (they wait for it rather than start a pod) and on pushes that touch them. The pod cap is 8 concurrent GPUs.
- When you start a long job on the owner's PC runners (not routine PR CI), note it in your PR or handoff.
- Test assets may go to rented pods; the film's finished characters never do.

## Lean agent work (adopted Dec 13)

Most agent tokens are context re-sent every turn, so:

- A finished phase writes a short handoff (state, numbers, open decisions) and the **next phase starts in a
  fresh thread**.
- **One writer per code area.** No writing subagents or agent teams. Search subagents only, on a small model,
  returning a summary.
- Low/medium effort for rebases, small fixes, notes and status; high only for design and hard bugs.
- grep first and read line ranges; never re-read an unchanged file. Long test/CI output is trimmed by the hook
  (`#full` in a command skips it). Wait on CI with `gh run watch`, not sleep loops.
- Before pushing: check the change against a reference (old behaviour, golden file, second method) and run
  `/code-review` once (it reads REVIEW.md).
- For the app's UI, read `dump_ui` text first; screenshots only at checkpoints and when the look matters
  (<= 1024 px).

## Thread naming (if you use a Claude project with threads)

Character work: "Splat:", "Poly:" or "Splat+Poly:" then a clear description. Renderer: "Renderer:". Others use
area tags: "UI:", "Cloth:", "Rig:", "CI:", "Installer:", "Sound:". Titles name the deliverable.

## Paused

- **Sound** work is paused (2-week reminder from Dec 12). Don't start sound phases.
- **InsideOut** is frozen.
- Preferences window, neural cloth (Orrun Drape): paused, not urgent.
- Renderer item queued, needs the owner's go: Open4DGS importer (import only; see TRACKS.md).
