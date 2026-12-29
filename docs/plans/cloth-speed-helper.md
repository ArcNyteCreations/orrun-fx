# Faster cloth, and whether a trained first guess is worth it

**Goal:** layered clothes on a moving person at a speed you can work with, without the cloth getting worse.
**Out of scope:** new cloth behaviour, other solvers' speed (they gain where they share code), anything that needs PyTorch or CUDA in the app.

## What was measured (RTX 4080 with 24 processors, 2026-12-28 and 29)

- A frame is 24 substeps, each with 2 Newton steps of up to 30 rounds of the linear solve and 5 contact searches: 14,500 dispatches for a
  tunic (1,410 points), about 30,000 for four layers and a belt (5,623 points). Most take the same time however small they are.
- The card dozed through it: 450 of 3,105 MHz, since the driver takes many tiny dispatches for idling.
- With layers and a belt the coarse matrix is made again up to 20 times a frame, and its inverse took 100 ms each: numpy's OpenBLAS ran on
  24 threads that mostly wait for each other (490 ms by itself, 11 ms on 4 threads).
- Stopping rounds 0.2 um from solved saved no time on dressed people and let heavy mail stretch 4.7 to 6.3 % where it was 4.2 to 4.6 % (3.7 %
  with far more of everything), so they stop at 0.02 um.
- How far one run is from another after a few frames says little: leaving out one round of 30 moves a drape by as much as stopping at half.
  Judge by stretch, crossings, seams, momentum and the costume checks.

## What was done

| | What | Gain |
| --- | --- | --- |
| 1 | The coarse matrix in two dispatches for all its columns (`nt_co_rows`, `nt_co_many`) instead of three each | same matrix to 1e-7 |
| 2 | Rounds and line search trials end once they are done (`go`, `SolidCore.near`) | drapes only: dressed people use all 30 |
| 3 | The card is kept at its clock while a sim runs (`simkit/awake.py`) | tunic 3.46 s to 0.73 s a frame by itself |
| 4 | Points stitched together are solved together (`nt_stitch`) | 20 to 23 rounds as near as 30 before |
| 5 | One table of numbers a substep, a body's way between two frames worked out once | about 0.3 s a tunic frame |
| 6 | numpy's matrix maths on 4 threads at most, in the whole app | 11 ms an inverse instead of 100 to 490 |

One walking frame on MoonHome (settings unchanged: 24 substeps, 2 Newton steps, up to 30 rounds):

| | Before | After |
| --- | ---: | ---: |
| Tunic (1,410 points) | 3.5 s | 0.49 to 0.52 s |
| Shirt, padded coat, belt and wool coat (5,623 points) | 6 to 8 s | 1.25 to 1.34 s |

## The trained first guess: not now

NeDO's network (Zhou et al. 2026, Apache-2.0) proposes the next move from the forces and its last moves. It can only save rounds of the
linear solve, and the rule was to train only if a perfect guess saved a third of a frame.

- Stopping at 8 rounds instead of 30, more than a good guess could save, takes 20 to 30 % off a tunic frame (0.35 to 0.39 s against
  0.49 to 0.52 s) and 13 to 26 % off four layers (0.97 to 1.09 s against 1.25 to 1.34 s).
- What is left is spread over contact searches, the processor and the rounds. Look again if the rounds become the largest part.
- A costume check of four layers takes 85 minutes on GitHub's free machines where it took 95 to 287.

## Accepted when

- Tunic and four layers on MoonHome at least 3 times faster than before, the clock printed beside the numbers.
- Every cloth, flesh, metal and costume check passes unchanged.
