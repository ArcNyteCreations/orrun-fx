# TRELLIS.2 body test (one-off)

Owner approved 2026-12-20 10:31 UTC despite the feature freeze ("Can you set up trellis 2 on obelisk?"). Follows
`orrun-fx/characters/pivot/BRIEF.md` (project files): can a generated body be a base for grown characters?

## Goal

Generate one body from a photo of a consenting adult with TRELLIS.2 (microsoft/TRELLIS.2-4B, MIT) on the Obelisk
4090, then see whether our skeleton fits it and it poses on CPU.

## Scope

1. Install path on Obelisk (Windows), installed by hand into `%USERPROFILE%\trellis2-test` (2026-12-20). Upstream is Linux-only and builds CUDA extensions; the Windows fork
   IgorAherne/TRELLIS.2-stableprojectorz (MIT, Python 3.11, torch 2.8 cu128, prebuilt wheels) is the pick.
   Runs in its own folder on the PC (`%USERPROFILE%\trellis2-test`). It is a test of generated base meshes, not
   part of the app design, so it is NOT a component (no components.toml entry; owner 2026-12-20 10:34 UTC).
2. One workflow, `workflow_dispatch` only, pinned to the `local-gpu` runner (Obelisk). Input: a photo (full body,
   plain background, supplied by the owner or a consenting adult) in a private runner folder, never in the repo.
3. Output mesh (GLB/PLY) written to the runner and copied to project files for the owner only.
4. CPU analysis (no GPU renderer): mesh health (manifold, holes, vertex count), height/proportion check vs the photo
   subject, surface lumpiness (curvature spread vs the MHR scan base), skeleton fit (our grown skeleton landmarks
   registered to the mesh; joint-in-body test, bone-inside-skin depth), simple pose (bend elbow and knee by
   skinning to nearest bones) on CPU, CPU views (lavapipe / matplotlib) of rest and posed.

## Out of scope

- Any GPU render with the current renderer (owner hold until film v2). No GPU while film v2 runs need the 4090.
- Production import, retopology, textures/PBR, hands/face quality, anything in the app UI.
- RunPod or any paid compute (ask the owner first).
- Photos of anyone without consent; no photo or output goes in the repo.

## Acceptance

- Install result known: works on Obelisk, or the exact blocker (wheel, gated model, CUDA) written down.
- If it runs: one body mesh plus its health numbers, CPU views of rest and posed, and a verdict on skeleton fit
  (landmark residuals in cm, joints inside the body) with the lumpiness number next to the MHR base.
- Verdict written in the thread: usable as a base / needs registration to our template / not usable, with why.
- Nothing of it ships: no app code, no components entry (owner: not part of the app design).
- Fresh-subagent verify against this plan, reported.

## Known risks / owner inputs

- RMBG-2.0 (background removal, bundled by the fork) is CC BY-NC 4.0 and DINOv3 has Meta's own licence: fine for
  this test, not shippable. We can pre-matte the photo to skip RMBG.
- Needs a photo from the owner (consenting adult, full body).
- Obelisk must be free of film v2 runs; reboot leaves the login screen; no Rust core there (CPU analysis runs
  on the hosted side or here, not on Obelisk).
