# Faster cloth, then a trained first guess

**Goal:** layered clothes on a moving person at a speed you can work with, without the cloth getting worse.
**Out of scope:** new cloth behaviour, other solvers' speed (they gain where they share code), anything that needs PyTorch or CUDA in the app.

## What was measured (RTX 4080, 2026-12-28)

- A frame is 24 substeps, each with 2 Newton steps of up to 30 rounds of the linear solve and 5 contact searches: 14,500 dispatches for a
  tunic (1,410 points), about 30,000 for four layers and a belt (5,623 points). Most take the same time however small they are, so the
  number of dispatches is the cost, not their work.
- The card dozes through it: 450 of 3,105 MHz (P8), since the driver takes many tiny dispatches for idling. 3.5 s a tunic frame;
  0.3 s was measured on 12-26 with another engine's CUDA context open.
- With layers and a belt, remaking the coarse matrix after a substep took a sixth to a half of the frame.
- How far one run is from another after a few frames says little: leaving out one round of 30 moves a drape by as much as stopping at half.
  Judge by stretch, crossings, seams, momentum and the costume checks.

## Steps

| | What | State |
| --- | --- | --- |
| 1 | The coarse matrix in two dispatches for all its columns (`nt_co_rows`, `nt_co_many`) instead of three each | done, same matrix to 1e-7 |
| 2 | Rounds and line search trials end once they are done (`go`, `SolidCore.near`) | done: 6 to 19 rounds where it was 30 |
| 3 | Keep the card at its clock while a sim runs | testing |
| 4 | Fewer dispatches a round: one sum instead of two, coarse level folded in | if 1 to 3 leave rounds as the largest part |
| 5 | Trained first guess | see below |

## The trained first guess

NeDO's network (Zhou et al. 2026, Apache-2.0) proposes the next move from the forces and its last moves; one round of it costs as many
dispatches as one round of ours. So it can only pay by needing fewer rounds, and never by being cheap.

- First measure what a perfect guess would save: start a step's solve from its own solution and count rounds. Train only if that is at
  least a third of the frame at full clock.
- If so: own small network in Slang, trained on our solver's energy (no simulations needed as answers), stiffness as an input, used as the
  start of the Newton step only. The solver still has the last word, so a bad guess costs time and never quality.

## Accepted when

- Tunic and four layers on MoonHome at least 3 times faster than before at the same clock-keeping, both numbers in this table.
- Every cloth, flesh, metal and costume check passes unchanged.
