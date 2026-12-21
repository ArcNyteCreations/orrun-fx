---
name: grown-bodies-bent-poses
description: Read for how bones were fitted in bent-hand MRI scans and why it failed to give valleys
---
Status: superseded (2026-12-16); results merged in PR 453
- CPU-only bent-pose bone fit (no SAM): find palm block by rotation search + FFT NCC, then fit each bone proximal to distal by joint-angle search on tight-patch NCC; joints turn about the parent head centre. Only scans with bone NCC median >= 0.6 and min >= 0.4 used (41 of 44).
- Root cause of flat knuckle valleys: pose change was learned against smooth-weight carry but posing used bind-weight carry. Fix: start posing from the field carry.
- Hidden fault: contact pushed the posed sheet into bones; gate containment on the sheet, not the cage.
- Gotcha: sandbox pauses when a turn ends, so nohup jobs die; run long jobs inside one turn.
- Gel-block scans (s01p07/p08) unusable for skin threshold.
