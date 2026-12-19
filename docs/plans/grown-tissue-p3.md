# Plan: grown bodies P3, muscle, fat and the whole-body skin, shaped in the creator

Parent plan: [docs/characters/grown/README.md](../characters/grown/README.md) (phase table, P3 row). Thread
"Characters: grow muscle, fat and body skin (P3)", 2026-12-19. Branch `claude/project-thread-va02jj`, made from P2
(`claude/project-thread-2x4fcg`, 7c5750a), which sits on skin detail, D1 and the grown hand (PR 453). One PR for the
phase, opened after its bases merge. CPU only: builds, gates and real-app shots (offscreen Qt grabs).

Owner, 2026-12-19: "making a full character that works with our character creator", "Let's not get stuck in another
hand gate situation", then "merge it and move on" (P2 done, go on P3).

## Goal

A grown character has muscle and fat that come from its own heritable traits, sized against measured people, and
its whole-body skin sits over that tissue. In the creator, sliders (and a drag on the body) change bone, muscle or
fat by region, Black Desert style: waist, belly, chest, hips, thighs, calves, arms, neck, plus overall muscle and
body fat. A small, clamped skin-sculpt layer sits on top. Everything stays a stack on the genome, never baked.

## What exists (reused)

- P2: `grown.skeleton` (20 ANSUR measures, `z = L u`, heritable own parts), `grown.creator` (14 sliders, solve,
  presets, genome in the package), `full_body.zanatomy_body(grown=)` (Z-Anatomy muscles, organs, fat layer on the
  grown bones), `full_body.grown_skin` (the MHR reference skin carried by the bones), Create area commands.
- The field body (`body.BodyField`): bones, organs and 645 muscle strands as round-cone rows, grown outward by a
  per-row fat thickness (`FatLayer`) and blended into the outer surface. `fit.py` sizes muscles and fat to a target.
- C1 stores bake the body skin from the member mesh's Loop limit surface (`character.skin_surface`); the mesh is an
  internal cage on the species topology, never rendered or exported as is.

## Data picked (free for commercial use)

- **ANSUR II** (US Army 2012, public domain; 4,082 men, 1,986 women): girths (neck, chest, waist, buttock, thigh,
  calf, biceps flexed, forearm flexed) and weight, with their regression on the 20 P2 skeleton measures and the
  residual covariance. Same GitHub mirror of the public CSVs as P2.
- **Subcutaneous fat by body segment**: Störchle et al. 2018, Sci Rep 8:16268 (CC BY 4.0), ultrasound at 216
  random sites in 10 men: mean SAT thickness per body segment (head, neck, anterior and posterior trunk, upper arm,
  forearm, hand, buttock, thigh, leg, foot), and SAT about 80% of total body fat (as cited there).
- **Sex ratio of SAT per site**: Sengeis et al. 2019, Scand J Med Sci Sports 29:1774 (open access): female/male
  median SAT ratio at the eight standard sites (upper and lower abdomen, erector spinae, distal triceps,
  brachioradialis, lateral and front thigh, medial calf).
- **Body density**: Siri two-compartment model (fat 0.9007, fat-free 1.100 kg/L), standard physiology constants.
- **Heritability**: published twin estimates for BMI/fat and lean mass (cited in the data notes with values).

## Scope

1. **Tissue data** (`tools/grown_body/build_ansur.py` extended, build-time): girths and weight per sex (mean, SD),
   their regression on the skeleton measures, and a two-factor model of the girth residuals (fat and muscle
   factors, varimax; the factor loading most on waist is fat) with each girth's unique part. SAT by segment and the
   female/male ratios in `data/grown_body_tissue.json` (NOTICE row).
2. **Tissue traits** (`grown/tissue.py`): own parts `tissue_fat`, `tissue_muscle` and one per girth region, added
   to the species after the skeleton's traits (seeded founders keep older draws), with heritabilities.
   `tissue_targets(genome)` gives each region's target girth.
3. **Grow muscle and fat**: per region (neck, chest, waist, belly, hips, thigh, calf, upper arm, forearm), a fat
   thickness (segment SAT pattern x the member's fat level, by sex) and a muscle scale (radius scale of the muscles
   in that region). They go into the anatomical body (`Muscle.radii`, `FatLayer.by_owner`), so sims, deep stores and
   rig use the same tissue as the skin. A per-sex calibration (build-time constant) makes the average woman and man
   hit ANSUR's mean girths.
4. **Whole-body skin**: the reference skin carried by the bones (P2) is moved out along its normals by each
   region's tissue change (smooth region weights from the skin's bone weights), then kept at least 1.5 mm outside
   the muscle and bone field. Fast analytic proxy for drags (< 100 ms); the release adds the field clamp. The
   member mesh then feeds C1 stores unchanged.
5. **Creator**: a "Physique" panel: Muscle, Body fat, Neck, Chest girth, Waist, Belly, Hips, Thighs, Calves, Arms,
   Forearms (SD units, like P2). Each moves its own parts; others held. Presets (athletic, heavy, slim, curvy).
   Commands go through `set_character_sliders` (one undo step per release). A drag in the viewport on a body
   region in the Create area moves that region's slider (B1); drag rules: belly and waist = fat, arms and calves =
   muscle then fat, hips = fat (bone stays a body slider).
6. **Skin sculpt (L2, clamped)**: per-vertex normal offsets on the species skin, clamped to +-8 mm, smoothed over
   a brush radius, stored in the package (never inherited); command `sculpt_character_skin`.
7. **Shots**: once, real-app (offscreen Qt) shots: average woman and man, physique extremes, a slider drag.

## Out of scope

Muscle bulge and fat jiggle in motion (P4), strain-driven detail and the face (P5), visceral fat as its own organ
(waist covers it as fat), ageing curves and children, new judge rounds. Look notes from the shots go to a list for
later, not into this phase.

## No look loop

Every pass/fail gate is a CPU number against published data. Real-app shots are taken once, for the owner.

## Acceptance

- **Average girths**: the average woman and man (grown, tissue at trait 0), measured on the skin (tape = convex
  hull perimeter of the cross-section at the ANSUR landmark height), within 0.25 SD of ANSUR's mean for all eight
  girths.
- **Population**: 150 sampled members per sex: each girth's mean within 0.3 SD and SD within 25% of ANSUR's;
  girth-girth correlations within 0.15 (max abs) of ANSUR's.
- **Weight**: body mass from the skin's enclosed volume (Siri density from the member's fat share, lung air
  subtracted) within 7% of ANSUR's mean weight per sex; population weight SD within 25%.
- **Fat pattern**: on the average man, mean fat per body segment within the range of Störchle's ten men for each
  of the 11 segments; the average woman's fat thicker than the man's at all eight standard sites, ratio within a
  factor 2 of the published female/male ratio.
- **Anatomy**: no muscle or bone outside the skin (`muscle_outside_skin` = 0 on the average and slider-extreme
  bodies, fixes P2's carried-skin leftover); the anatomy validator adds no new kind of error.
- **Sliders**: each physique slider lands within 0.05 SD over -3..3 and moves no other physique slider by more than
  0.05 SD; body sliders unchanged (P2 tests pass). Proxy skin within 3 mm (p95) of the released skin.
- **Heredity**: simulated families give each tissue trait's mid-parent slope within 0.05 (+ 2/sqrt(n)) of its h2.
- **Sculpt**: offsets clamp at 8 mm; a sculpt survives a trait change (stored in rest-skin coordinates).
- **Speed (CPU)**: proxy < 100 ms; release (body + skin) < 5 s.
- **App**: Physique sliders and a viewport drag regrow tissue end to end (window test + UI monkey ops); undo restores
  the previous body exactly.
- **Data**: new data files in `data/NOTICE.md`; no NC data; no download at install or run time.
- A fresh subagent checks the result against this plan; its report goes in the PR.
