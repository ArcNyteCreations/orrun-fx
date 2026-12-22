# Weather

One **Weather** object gives a scene clouds, rain, snow and the ground they fall on. Add it from *Add > Weather*, as a
Weather node wired into a Weather Solver, or with `create_weather(preset=...)`.

| Preset | What it gives |
|---|---|
| `rain`, `downpour` | Falling rain, wet ground, puddles. No simulated air, so it is quick |
| `after_rain` | Wet ground and puddles, nothing falling |
| `snowfall`, `blizzard` | Falling snow that piles up (60 times faster than real time), drifting in the blizzard |
| `fair` | Simulated small cumulus over sunny ground |
| `storm` | A dark sky to the horizon with lightning, and in it a simulated thunderstorm: a cluster of towers 12 km high, with the rain it drops |
| `storm_sky` | The same sky without the simulated storm: ready-made clouds, lightning, rain on wet ground. Quick |
| `clouds` | Only ready-made moving clouds; pick the kind under *Sky cover* |

## The whole sky
A real storm covers the sky, and simulating all of that would be a waste: most of it is far off. Film studios fill their skies
from a library of cloud pieces and simulate the one storm the shot is about. So does **Sky cover** (`cover`, or
`set_sky_cover`): one patch of moving clouds up to 38 km wide that joins up with itself and is repeated to the horizon. It is
held in memory once, and none of it is simulated.

| Cover | |
|---|---|
| `storm` | A dark, heaving ceiling with torn scraps and showers under it |
| `pouches` | Rows of round pouches hanging from the underside of a storm's top (mammatus) |
| `grey` | The even layer that steady rain or snow falls from |
| `broken`, `fair` | Banks of cloud with blue between them; small white clouds |
| `high` | Thin streaks of ice far up |

- **It moves**: the clouds ride on the wind at their height and slowly turn into others. Any frame can be drawn first. While you
  work it moves in small steps; final renders draw every frame exactly. With simulated clouds too, a render started in
  the window has the viewport's detail; one made by a script has twice that.
- **Simulated clouds stand in it**, in an opening whose size and clearness `cover_gap` sets (0: none). Rain or snow set under
  *Falling* hangs under the cover as a veil down to the ground.
- **`cover_amount`, `cover_thickness`, `cover_height`** are times the cover's own. Thicker clouds let less light through.
- **`eye_adjusts`** opens the camera up under a dark cover, by a third of the stops of light it takes away (Lit: a little over half, as
  it leaves out some of the light under a cloud). Turn it off to
  set the exposure yourself.
- The cover uses the voxels of the simulated clouds. Where those are small (under 150 m) the patch repeats sooner.
- It needs a sun: use a light preset with a physical sky (*Under a storm* is made for it), not one with a sky picture,
  whose own clouds would shine on it.

### Lightning
`lightning` is flashes a minute. A third strike the ground, with branches; the rest run inside the cloud and light it up from
within. Each is one to six strokes down the same channel, which is the flicker. When and where depends only on the seed, and a
higher rate adds flashes without moving the others. `lightning_power` sets how bright they are.

## Clouds
The air starts as a still, layered sky (`sky`) and only its *differences* from that sky are simulated, on the same
sparse grid as smoke: undisturbed air costs nothing. Rising air expands and cools, its vapour condenses into cloud, and
the heat that sets free lifts it further. Cloud water gathers into rain, or snow where it is cold, which falls,
evaporates under the cloud and lands on the ground.

- **`cell` is the cost.** Halving it is 8 times the voxels and twice the steps. 100 m shows fair-weather clouds, 300 m a
  storm. `detail` cuts billows finer than the voxels into the cloud when it is drawn; it moves water by a few voxels at most, and only in the picture.
- **A storm is a cluster.** `trigger_count` warm lumps start it: one big one and smaller ones round it, whose towers merge.
  With 1 you get a lone tower. Its flat top of ice spreads after 30 to 40 minutes (`head_start`); with little
  `wind_shear` it spreads all round, with much it is blown out to one side.
  It starts upwind, so that it stands over the middle of the sky when the shot opens.
- **Water billows, ice does not.** Cloud droplets are drawn crisp and lumpy, falling snow (which an anvil is made of) and
  rain as soft streaks, and the underside of a cloud flat.
- **`darkness`** makes thick cloud dark and leaves thin edges bright, as storm clouds look (0.15 in `storm`, which stands under a cover). It is a look:
  real water takes no light away, a real storm is dark because you stand under it or the sun is behind it.
- **`head_start`** is simulated before the first frame, so a grown storm takes a while to appear.
- **`time_scale`** runs the weather faster than the shot. Drops near the camera always fall in real time.
- **Miniatures.** Weather is simulated at full size. For a cloud the size of a room, simulate it at its real size and
  scale what you export: a cloud `s` times smaller has to move `sqrt(s)` times slower to look the same.
- The box `lo`..`hi` says where clouds may be and where rain is counted; it is not a wall sideways. Its floor and top are.
  A storm sails on with the wind and is still drawn; past the box, dry air is only simulated within 1.5 km of a cloud.
- **`land`** makes the surface part of the ground the wind flows over. Moist wind over a ridge rains mostly on the near
  side; behind a narrow ridge real rain spills over, and so does this.
- `export_clouds_vdb` writes the clouds as a fog volume: `density` in 1/m; draw it with density 1, white scattering, no
  absorption and anisotropy 0.6.

## Ground
`surface` names the field model (a terrain, a street, a set) that the weather lies on. It is read from above, column by
column (`ground_cell`), so what stands under a roof stays dry and clear of snow, also when the wind slants the rain in.

- Rain first wets the surface (0.4 mm), then runs down into hollows, which fill level and spill over. On flat ground
  `hollows` sets how deep the dips are that puddles stand in.
- Snow lands where the sky reaches, slides off slopes steeper than it can hold, drifts into the lee of obstacles in strong
  wind and melts above freezing.
- Snow and water in real hollows are field models, drawn like every other surface. Puddles on a flat floor are part of the
  wet floor: soaked where it dips, damp on its crowns, a level mirror where water stands.
- **Animated objects give no shelter** and catch no snow; only `surface` or field colliders without keys do.
- On a flat floor the wet or snowy ground goes on past the patch. Over a model it ends with the patch.

## What you see
- **Lit** and **Rendered** draw clouds as volumes, wet ground (darker, smoother), puddles, snow, and the drops and flakes
  round the camera. Drops too far off to be seen one by one are haze (under a sky cover only a thin veil, so the clouds stay visible).
  No drops are drawn more than 4 km from the scene's middle. Rain throws up small splashes where it lands and
  rings the puddles.
- **Rain is drawn stronger than real.** A real drop smeared over an exposure is only a few percent opaque, and filmed rain is
  lit from behind to show at all. Here every drop is a clear streak as long as it falls in 1/100 s, or in the shutter's
  time with motion blur on. `streaks` sets how thick the streaks are in renders and how far off they are seen (1: the real
  drop's width).
- Lit dims the key light where clouds cover the sun, by one number for the whole view; final renders cast real shadows.
- A scene has one volume in final renders: smoke wins over clouds, clouds over fog. The render notes say what was left out.
- While the view moves, Rendered shows the ground dry and without clouds; both come with the still picture.

## How far to trust it
Checked in `tests/weather` (the gates are in [plans/sims-weather.md](plans/sims-weather.md)): water is conserved, cloud base
sits where the sky's moisture puts it, drops carry the asked rate, and clouds are as bright in Lit as in final renders within
10 % (a thin, front-lit cloud comes out up to a quarter bright in Lit). Against the published rising-bubble tests (Bryan and
Fritsch 2002; run with `python -m orrunfx.weather.benchmark`), the updraught is 10 % slow at 104 m voxels (1 % at 52 m) and the warm cap's peak 15 % cool (8 % at 52 m): peaks a few voxels
wide are softened. Ice is simple: cloud ice and snow, which falls as fast as rain where it is packed (soft hail). There is no Coriolis force and no sunlight heating.

## Sources
Lipps and Hemler 1982 (air whose density falls with height); Kessler 1969 (rain); Khairoutdinov and Randall 2003 (soft
hail's share); Gayet et al. 2012 (ice crystal sizes in storms); Stull, *Practical Meteorology* ch. 14 (what a storm looks like); Weisman and Klemp 1982, Siebesma et al.
2003 (skies); Thunderscapes, arXiv 2412.00703 (falling at fixed speeds); Marshall and Palmer 1948, Atlas et al. 1973,
Gunn and Marshall 1958, Locatelli and Hobbs 1974 (drops and flakes); Fearing 2000 (snow cover); Lekner and Dorf 1988
(wet surfaces). All reimplemented from the papers.
