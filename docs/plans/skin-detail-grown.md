# Scan-level skin detail on grown bodies

Thread "Characters: scan-level skin detail on grown bodies" (2026-12-18). Follows docs/plans/skin-detail-scan.md
(scans: our skin fitted to a scan's colour) and docs/plans/hand-relief-mottle.md (hands: fitted fine mottle).
Built on the merge of both branches (jvzqb3 + xah6te).

## Goal

A grown face (no scan to fit) should carry the melanin, blood, pore, stubble and roughness variation a real
face has, at the scales it has it, so that its film-mode close-ups read as human next to the three fitted scan heads
(Lee Perry-Smith, Digital Reality Lab Marcus, 3D Scan Store). Grown faces and hands scored 3-4.5 / 10 against scan
heads at 6-7.5 / 10.

## Scope

1. **Measure** on the three fitted heads (the fit's per-sample melanin, blood, epidermis thickness, hair cover and
   the roughness tile): per face zone (forehead, cheek, nose, chin, upper lip, lips, eyelid-brow band) the mean and
   spread of ln melanin and ln blood, and their variogram by distance (0.5-40 mm) so each spatial scale's share is
   known; where hair cover and stubble sit; the roughness spread. Tool: `tools/slang/head_measure.py`, result
   `src/orrunfx/character/data/face_detail.json` (numbers only, with the scan name; no scan data).
2. **Published data first**: pore density/size (Flament 2015, CCID 8:85, cheeks, five ethnic groups), beard
   density (Bouabbache 2019, IJCS), epidermal thickness by site (existing `epidermis_mm.*` look). Measured scan
   numbers fill what the papers do not give (scale spectrum, zone contrast).
3. **Generate** on grown faces in `skin_maps.values_at` (face zone weights from `regions`): zone-dependent
   melanin/blood octaves (fine 0.75 / 1.5 / 4 / 15 mm) with the measured amplitudes, blood concentrated on cheeks,
   nose and lips, thin-epidermis lips and eyelids (exists), roughness tile by zone (T-zone, lips, stubble),
   stubble/brow hair cover for adult male founders (facial-hair trait), pore openings by the Flament density.
   Hands keep the hand-relief-mottle fits: face terms are gated on `w["face"]`, hand values bit-identical (test).
4. **Judge** grown face against the three scans: CPU/lavapipe measure (same variogram on a CPU patch of the grown
   skin vs the scans) as the gate; film shots on the pinned obelisk 4090 only for the final look; 2 judges.

## Out of scope

- Vellus on fingers (owner rule: vellus only where it really grows: back of hand, arms, face).
- Hand mottling and fingertip relief (other thread owns them), skin physics, renderer changes, eyes and lashes,
  hair on the scalp, face shape.
- Merging head_check tooling into the product.

## Acceptance

- `face_detail.json` carries zone stats and variograms from all three scans (Lee measured here; the others by an
  obelisk-pinned job) and its source is written in the file.
- Grown face skin patch (CPU): per zone, ln melanin and ln blood spread and variogram within +-30 % of the scans'
  band (min..max over the three heads) at 1.5, 4 and 15 mm.
- Pore density on grown cheeks inside Flament's range for the founder's group; stubble only on adult-male trait.
- Hand skin values bit-identical to the merge base (test); no vellus on fingers.
- `pytest` of touched tests green; components list unchanged (no new download).
- Real-app film shots (face close-ups, hand back) pinned to obelisk 4090 beside a scan row; 2 judges: grown face
  within 2 points of the scan rows, or the remaining gap named. Fresh-subagent verify reported in the PR. One PR.

## Status (2026-12-19): parked at the owner's call ("done with skin quality for now")

Done on branch `claude/project-thread-r45ord` (no PR opened): plan; `tools/slang/head_measure.py` (+ Marcus / Scan Store
wrappers) and the measurements of all three heads; `fit/face_detail.py` (variogram, octave fit, grown-face gate);
face melanin/blood octaves in `skin_maps` fitted to the pooled scans (`data/fitted/face_detail_scans.json`), the hands'
fine octave replaced only where the face weight is 1 (hand values bit-identical, test); cheek visible pores from
Flament 2015 (`recipe_maps.FOLLICLES[cheek]`); `bench/grown_face.py` (brows, stubble) and `tools/slang/grown_face_shots.py`;
`tests/character/test_face_detail.py` (4 pass). The full `tests/character` run was not finished.

Not done (follow-ups if skin quality is picked up again):
- No film shots of the grown face yet (lavapipe cheek shot rendered at 8 spp only): run `grown_face_shots.py` pinned to
  the 4090 (cheek, mouth, brow), put it beside the scan rows, 2 judges, fresh-subagent verify, then one PR.
- Finish `pytest tests/character` and the components/catalogue board checks (new `face.*` and `flament_2015`,
  `scan_heads` entries); the cheek pore change may move a recipe test.
- Stubble cover 0.03 comes from one head (Lee); brow cover 0.45 is judged; Marcus's colours lie outside the skin model
  (fit dE 7.3), so his numbers are saturated.
- Zone gains (cheek/nose/lips) not fitted: the scans disagree with each other more than zones differ.
- Eyes, lashes, tear line and the scalp are out of scope; hair on the face store is only brows and stubble.
