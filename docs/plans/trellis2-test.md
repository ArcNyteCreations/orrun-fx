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

## Results (2026-12-20)

- Install: Windows fork e725261 installed by hand on Obelisk (Remote Control) in `%USERPROFILE%\trellis2-test`:
  24.3 GB (8.3 GB env, 15.9 GB models), torch 2.8 cu128 sees the 4090, xformers (no flash_attn). App served at
  127.0.0.1:7860 (8080 clashed with an old local chat page). Generation is fast (seconds). Stopped after the test.
- Owner made 4 meshes from one photo. Best for the test: `sample_2026-12-20T110047.189.glb`, 849k triangles at
  decimation 1M, 63 pieces (16 after merging UV seams; one main piece keeps 838k), 631 non-manifold edges,
  12 open edges, **double-walled** (outer wall = 53% of the surface).
- Look (grey CPU views): believable proportions, clean back, limbs clear of the body; fists with fused fingers,
  tiptoe feet with little toe detail, exaggerated uneven ribs, small crotch bulge, shallow eyes, rough ears/hair.
- Fit (`scripts/trellis2_fit.py`, MHR LOD1 identity 45 + 18-joint pose + yaw/shift, outer wall only, height
  assumed 1.70 m), run d: median/p95 cm arms 0.64/1.84, legs 0.55/1.32, torso 0.74/3.33, neck 0.69/2.00,
  head 0.69/1.76, feet 0.96/4.72, hands 1.62/5.82 (hands/feet/head down-weighted). Identity coefficients hit the
  +-4 bound: chest stays much flatter and the head generic (MHR's averaged space can't reach this shape).
- Skeleton: joints inside (5 mm voxel solid) except both shoulders (0.5 and 1.5 cm outside); root 9.6 cm, thighs
  7.3 cm, knees 2.7-2.9, ankles 2.4-2.6, wrists 1.8-2.9 cm deep.
- Pose test (left elbow 90 deg, right knee 60 deg by skinning): wrist 24 cm forward/24 cm up, foot 35 cm back/
  22 cm up, volume -0.81%, edge stretch p99 1.146, no visible tearing.
- Lumpiness (p90 umbrella, torso/arms/legs, MHR LOD1 points): plain fit 5.61 mm; generated surface 7.30 mm,
  ratio 1.30 (references from synthetic checks: perfect smooth target 1.12, MHR + 2 mm noise 1.36).
- Script bugs found and fixed on the way (each checked on a synthetic MHR body): trimesh split out of memory,
  UV-seam vertices splitting the body into 18,994 pieces, auto-yaw picking the back, nearest-normal inside test
  fooled by the inner wall, bend axes from a near-straight kink.

Fresh-subagent verify (2026-12-20): no out-of-scope breaches; acceptance met except the height/proportion check
against the real subject (height assumed 1.70 m, owner can give it). Caveats it raised, kept as limits of this test:
distances are model-to-target only against ~7 mm-spaced samples (no target-to-model term, so the flat-chest mismatch
does not show in the table); the 1-voxel dilation before the flood fill makes joint depth read ~5 mm deep, so the
shoulders are likely 1-2 cm outside; the lumpiness ratio is against the plain MHR fit with synthetic references, so
"about 2 mm of noise" is approximate; `trellis2_generate.py` and the workflow were never run (meshes came from the
fork's own UI).

**Verdict:** needs registration to our template. The skeleton fit and posing hold on a generated body, so it works
as a proportion and pose target. It is not usable as a base mesh by itself (inner wall, fused hands, tiptoe feet),
and it is not a source of real surface detail: at our body's scale it is lumpier than MHR by about as much as 2 mm
of noise. Carrying the person's own shape (chest, face) needs a looser non-rigid fit than the capped, smoothed refine
here, which brings some of the lumps along. One photo, one person, assumed height: not a general result.
