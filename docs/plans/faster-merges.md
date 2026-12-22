# Faster merges

Owner, 2026-12-22: keep 4 test parts; fix what makes merges slow. All in PR 610.

## Goal
A merge waits for its slowest required job. Make those jobs shorter without dropping a check.

## Scope
1. **Installer self-test picture.** A PC without a GPU compiles the whole path tracer on one thread to draw one 48 px
   picture (3-10 or 44-51 minutes on GitHub). Link-time switches in `pt.slang` leave out what a still picture's scene
   has none of (`SlangRenderer(still=True)`, used by `render_picture`).
2. **Order inside a test part.** xdist put single tests after grouped ones in file order, so an 8-minute test could
   start last (the last tenth of a part took up to 12 minutes). The longest modules now start first.
3. **Open-air gas tests.** Since the gas has no box (#595), smoke tests simulate far more air than they check, up to 8x
   slower. The slow ones get a tile budget (`max_tiles`); what they check is unchanged.
4. **Compiled core job.** Its tests run in parallel instead of one by one.

## Out of scope
More test parts (the owner said no). The app's gas defaults. Tests that were as slow before #595 (snow drops,
crash scene, cloth gate): the snow solver itself is only ~10 % slower per step.

## Acceptance
- Old and new still pictures are the same bits for plain, principled, glass, subsurface, skin, thin-glass, hair scenes (compared by hand on 2026-12-22, 48 px, 8 samples: all 7 identical; CI repeats principled and hair).
- The installer check's picture takes under 5 minutes on GitHub, whichever machine it lands on.
- No test is removed, skipped or given a weaker assertion.
- Tests about how the gas spreads (resume, the jet and its block) assert that the budget never bound.
- The bounded gas tests pass, and the plume's measured heat flux and spread match the run in the old box.

## Measured here (4 cores, no GPU)
| Step | Before | Now |
|---|---|---|
| Installer picture, first run | 471 s, 6.2 GB | 25 s, 1.3 GB |
| Compiled core tests (GitHub) | over 25 min (cancelled) | 11-13 min |
| Plume heat gate, one run | 31 s in the old box | 70 s; heat 5.88-5.94 kW both, spread 0.0461 against 0.0459 |

## Found after PR 610
The first merge queue run with the change was still uneven: every part held exactly 1,438 tests. A main run cancelled
on 2026-12-21 at 21:18 UTC had saved a test-times map of no tests, and the newest map wins, so parts were split by test
count, the longest could not go first, and PRs no longer left the tests over 8 s to main. Now a run writes its times
every minute, new times go on top of the map before, and a map of no tests is never saved. The last
good map had gone from the Actions cache, so `tests/test-times-seed.json` holds the slowest tests' times (medians from
about 60 queue logs) for when there is no map.
