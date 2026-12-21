# Rust audit: what is slow, and what Rust would really buy (2026-12-21)

## The short version
1. **Rust will not make the whole app faster.** The heavy work is already on the graphics card or already in Rust.
2. **Some specific waits would get much shorter.** A few take 5 to 90 seconds today and could take well under 3.
3. **Several of those don't need Rust.** A better piece of Python gets most of the gain.
4. **Three earlier claims of mine were wrong** once measured (see "Corrections").

## How to read this
Each row is **one step inside the app**: how long it takes now, and how long after the change. It does not mean
the whole app gets that much faster.
- **Measured** = I ran it. "After" comes from a throwaway test version of the change, which is not in the app.
- **Estimate** = my judgement from reading and profiling. Not tested.
- Test machine: 4 processor cores, no graphics card. Your PC will give different seconds; the before/after
  ratio should be similar, not identical.

## Waits worth fixing: measured
| What you're doing | Test size | Now | After, Python fix | After, Rust | Verdict |
|---|---|---|---|---|---|
| Fracturing a detailed mesh (finding which points are inside it) | 8,000 points, 40k triangles | **92 s** | not tried | **2.6 s** | Rust. Simple boxes are already instant |
| Matching cloth points after building a ZOZO sim | 200k points | **24 s** | **0.5 s** | no need | Python fix |
| Preparing a mesh for sound (filling it with small solids) | 40k triangles | **13 s** | not tried | about 0.3 s (half measured, half estimate) | Rust |
| Sculpt "expand" selection | 370k surface cells | **11 s** | **0.5 s** | **0.1 s** | Python fix is enough |
| Cloth sheet setup, every time a garment sim is rebuilt | 100k points | **5 s** | about 0.3 s (estimate) | about 0.2 s (estimate) | Python fix |
| Building fold/hinge lists (crumpling, crumple sound) | 500k triangles | **4 s** | **0.15 s** | **0.08 s** | Python fix |
| Merging duplicate points in a mesh | 1.5M corners | **1.3 to 1.9 s** | not tried | **0.1 s** | Rust, but see Corrections |
| Surface directions (normals) | 500k triangles | **0.4 s** | **0.1 s** | **0.01 s** | Small; fix when touching it |
| Drawing lines in the old software viewport | 100k lines | **0.38 s per redraw** | **0.23 s** | not Rust | Delete that viewport |

## Waits worth fixing: estimated (profiled "now", guessed "after")
| What you're doing | Test size | Now (measured) | After (estimate) | Note |
|---|---|---|---|---|
| **Retopology** (rebuilding a model as clean quads) | 5,000 / 30,000 quads | **38 s / 101 s** | about 20 s / 50 s | Biggest wait found. About 10 s of the 101 s is a maths library that Rust won't beat |
| Terrain noise | 2048 x 2048 | **8.5 s** | about 1 s | Uses one core today |
| River routing on terrain | 2048 x 2048 | **3 s** | about 0.5 s | |
| Measuring a body scan to fit clothes | 500k triangles, 150 slices | **6 s** | under 0.5 s | |
| Smoothing a scanned head (subdivide) | 500k to 2M triangles | **2.5 s** | about 0.3 s | |

Not timed (read only, so treat as leads): audio collision search on baked animations, sound events from large
rubble piles, fracture face splitting, fluid-freeze splatting, hover picking with many features, pose-time brick
rebuild, field "redistance" filter.

## Already in Rust, and still slow
**Importing a mesh as a field model: 18.6 s** (500k triangles, 0.5 mm cells). **18.3 s of that is already Rust**, and it
already uses all cores (71 s on one core, 21 s on four). Porting more of the Python around it gains nothing here.
To go faster it needs a smarter method inside the Rust, or the work moved to the graphics card. I have not tested
either. **This is the one I'd investigate after retopology.**

## Editing big scenes
With 1,500 objects one edit takes about 35 ms and undo about 70 ms. That is fine today. The largest part is Python
working out what changed; it would only matter at many thousands of objects.

## What you gain and what you lose
| Change | Speed gain | Other gain | What you lose or risk |
|---|---|---|---|
| Python fixes (ZOZO match, sculpt expand, cloth setup, hinge lists) | Large, listed above | Very low effort | Nearly nothing |
| Rust ports (inside test, sound mesh, retopology, terrain) | Large | Uses all cores | More Rust to maintain; tiny rounding differences can change saved results, so each needs a compare test |
| **Drop the Python copies of the Rust code** | **None.** The installer already ships the Rust | Each kernel written once; less test time; a missing Rust build fails loudly instead of running slowly | People running from source must have Rust or a prebuilt file; the Python copy no longer double-checks the Rust, so keep saved expected results |
| Rewrite the whole app in Rust | Little to none | None for you | Months of work and new bugs |

## Where having two or more versions of the same thing hurts
This costs maintenance and bugs, mostly not speed.
- **Every Rust kernel has a Python copy** that must give the same result (39 of them). The 10 to 20 minute head import happened
  because the slow copy ran without saying so (CI now blocks that).
- **The brick data layout** is written in Rust, Python and several graphics-card shader files.
- **Shape maths** is evaluated three ways (Python, Rust, shader), and Python and Rust differ by rounding.
- **Surface directions** code is written 10 times, **point merging** 7 times, **edge lists** 5 times.
- **Four cloth solvers** each prepare the cloth their own way, so a fix in one leaves the bug in the others.
- **Two sound-event builders** with their own thresholds will drift apart.
- **Two graphics toolkits** (Warp and Slang) and **two viewports**. Neither is a Rust job; finish the Slang move.

## Port plan for the next owner of this work (in order)
Nothing here has been ported. Days are agent days, estimated.
| # | Step | Gain | Days |
|---|---|---|---|
| 1 | Python fixes: ZOZO match, sculpt expand, cloth setup, hinge lists | 24 s, 11 s, 5 s, 4 s steps all drop under 0.5 s | 1.5 |
| 2 | Rust: fracture inside test | 92 s to 3 s | 1 |
| 3 | Rust: sound mesh filling | 13 s to under 1 s | 1.5 |
| 4 | Profile retopology further, then port its smoothing loops | about half the wait | 5 to 7 |
| 5 | Investigate the Rust mesh import itself (method or graphics card) | unknown | 2 to investigate |
| 6 | One shared Rust mesh toolkit (merge points, edges, normals) replacing the 22 copies | 1 to 4 s per use; mainly less code | 4 to 5 |
| 7 | Terrain noise and routing | 8.5 s to 1 s, 3 s to 0.5 s | 4 |
| 8 | Drop the Python copies (**needs the owner's yes**) | no speed; less code | 2 to 3 |

## Not worth Rust
Graphics-card work (rendering, cloth, fluids, smoke), the maths libraries already in use, window and button code,
the node editor, saving files, checksums, and the AI-control layer.

## Corrections to my earlier versions
- I called the shared mesh toolkit "the best value per day". **Wrong for mesh import:** merging points is 0.03 s of
  that 18.6 s. It helps other steps, by a second or two each.
- I said retopology was slow because of Python lists. **Profiling says** it is mostly repeated smoothing passes,
  plus sampling and a maths-library solve.
- I described the Python copies as a speed issue in places. Dropping them **makes nothing faster**.

## Coverage
Timed: the rows marked measured, on generated test shapes (spheres, grids), not your real files. Cloth setup,
sculpt expand and ZOZO matching were timed with a copy of the same loop, not the app function. Read but not timed:
the rest of modeling, app, core, audio, destruction, cloth and simulation setup code. Not read: third-party
solvers and graphics-card shader internals.
