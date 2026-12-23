# Fire that looks real

Owner (2026-12-22): "Why is the flame simulations so lackluster"; asked for the upgrade with an oxygen model because
Weta does it. Brief with sources: Claude Doc "Fire brief: how film studios make flames look real". One PR, built on the
small-flames fix.

## Cause (read from the code)
1. `gas_combust` burns fuel anywhere hot, so a fire is a solid soft blob: no thin sheets, no hollow core.
2. New nodes cap flames near 1490 K, a plume's time average. Soot in a candle glows at 1700 to 1850 K.
3. The look scales a luminance-1 colour by T^4. Visible light follows Planck, ~T^14 at these temperatures.
4. The flame channel fades on a timer; a real flame ends where air burns the soot off.
5. Voxels are too coarse for sheets, and swirls come at one size.

## Goal
A candle, a torch, a campfire and a wreck fire that a person takes for real fire footage in motion and in stills.

## Scope
1. **Burning with oxygen** (`GasDomain.combustion = "oxygen"`, simkit): new channel `burnt` (share of the air used up; 0 in
   fresh air, so empty tiles need no fill). Fuel and air burn at stoichiometric proportion at the turbulent mixing rate
   (FDS, NIST SP 1018), stop when the air runs out, and swell the gas by the real dT/T. Soot (`flame` channel, parts per
   million) forms in hot rich gas, burns off in air, cools by its own radiation and leaves as smoke. No oxygen control.
2. **`GasSource.fire_power`** [kW]: fuel by the heat it can give. Default 0.
3. **Colour and contrast**: Planck luminance of soot, soot's own absorption, in the viewport, Rendered, finals and the
   Blender export. Only for domains with `combustion = "oxygen"`.
4. **Detail**: finer preset voxels, molecular and turbulent mixing, swirls at several sizes.
5. Gas Domain and Pyro Preset get new versions; old versions and saved scenes cook and draw as before.
6. Gates against measured fires, comparison with real footage, docs, real-app shots.

## Out of scope
Liquid sprays, shock waves, the blue base (needs its own channel), the Warp twin (without Vulkan the domain runs
the old burning and says so), learned upres, the magic presets' look.

## Acceptance
- Old scenes and old node versions: same objects, same channels, same picture.
- Fuel burned never exceeds the air's oxygen; a sealed box of rich gas stops burning with fuel left.
- Burning is a sheet: in a steady fire's core there is fuel and no air.
- Flame height within 25 % of Heskestad (0.235 Q^0.4 - 1.02 D) at two powers.
- Puffing frequency within 25 % of 1.5 / sqrt(D).
- Candle: luminous part 2 to 4 cm tall, hottest gas 1600 to 2100 K.
- Emission against Planck: 1850 K / 1480 K luminance ratio within 5 %, viewport and film agree within 5 %.
- Step time on the 4080 recorded beside the old presets; no preset slower than 2 s a frame at detail 1.
- Side by side with real footage, shown to the owner before merge.

## Speed (owner 2026-12-22: "Do everything you can to get speed with that quality")
- Measure first: per-kernel GPU time of a step on the 4080, old presets against new, before choosing.
- Main lever, from Weta's Kora: heat, fuel, oxygen and soot on voxels half the size of the air's. The pressure solve, the
  dearest part, then stays on the coarse grid instead of growing 8 times.
- Then what the timing shows: passes merged, tiles that hold no fire skipped, mixing substeps only where hot.
- Quality is not traded: every speed change is checked against the plain fine-grid run (flame height, peak
  temperature, picture).
- Found on the 4080 (2026-12-22): a step took 250-320 ms whether the fire had 1400 tiles or a few, while the GPU worked
  about 80 ms. The rest went on some 30 small round trips a step. Uploads and read-backs now ride in the submit that
  uses them (`simkit/mailbox.py`): 8 submits a step, same results.
- The card also drops to idle clocks between small dispatches: the same campfire step was 44 ms in one sample and 180 in
  the next (0.01 against 0.2 ms for an almost empty dispatch). The pressure cycle now writes the matrix's rows once a
  solve, fuses neighbouring passes and solves its coarsest level in one group: 190 dispatches a step instead of 348 on
  the small test fire, bit for bit the same result.
- The app's first timing (2026-12-23) was 2.1 s a frame for the campfire, 4.1 torch, 2.6 candle: over the limit. Half of a
  step was the processor listing 7,500 to 10,000 awake tiles. One tile of margin round the fire instead of two, and
  lists rebuilt only when the gas has moved.
- Reading the fields back for the viewport was half of what was left (uncached memory; `simkit/readback.fetch` now).
  Final on the 4080: campfire 0.99 s a frame, torch 0.73, candle 0.58, wreckage fire 0.51. Limit 2 s: met.

## Merging with several volumes per scene

Branch `claude/project-thread-hulqvr` (energy effects; its PR opens after 628 and 609) adds several volumes per scene and a free
glow colour. It uses `VolInfo.dim.w` from bit 8 up and adds its glow around `vol_emit`; temperature to colour stays here. The
soot's absorption also has to go into its `vol_run_many` and `vol_tr_one`: whichever of the two PRs merges second does that.
