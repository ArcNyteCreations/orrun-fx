# Night sky, and "move from here to there"

One PR (Arc 2026-12-23, 9:44 PM Pacific, "lets do it!"; gap 9 of the feature judges' list). Two asks: a night sky
with a moon you can see and stars, and moving a thing across a shot without setting keys by hand.

## Goal

1. Any world (sky, HDRI, colour, gradient) can carry **stars, a milky way and any number of moons**. Arc's stories are
   set in an invented world, so each moon has its own size, colour, phase, surface and place, and the star field is
   invented from a seed; Earth's real stars are a choice.
2. **Move**: pick a thing, give it a start, an end and a time. It stays editable: drag either end later.

## Scope

**Night sky** (`look.Night`, `look.Moon`, in `Look.night`; None = no night, so older files draw as before)

- Stars: invented (seed, how many, milky way direction) or Earth's (Hipparcos to magnitude 8, with latitude and sidereal
  time); brightness, faintest star, size, colour, twinkle, turning with time, fading into the horizon haze, shown under
  the horizon or not (space).
- Milky way: brightness, dust, direction, colour.
- Moons (up to 8): direction, elevation, apparent size, phase, tilt of the lit side, colour, brightness, surface (the
  real Moon from NASA's maps, cratered, smooth, banded, ice, lava), seed, turn, contrast, relief, glow round it, light
  on its dark side, and how much light it throws on the scene. set_sky_time puts the real Moon, Sun and stars where they stood.
- A moon lights the scene as a sun lamp with its own angular size; further moons light it too.
- Drawn in film mode (final and the still Rendered view), seen by the camera, mirrors, glass and bent paths; in the
  moving Rendered view and Lit; exported to Blender as an environment image.
- Real place and time: `set_sky_time(latitude, longitude, date, time)` puts sun, Moon (place, phase, tilt) and stars
  where they are.
- Presets: Moonlit gains its moon and stars; new: Starry night, Two moons, Giant moon, Deep space.

**Move** (nodes `geometry_move`, `field_move`; command `animate_move`)

- Start, end, a bend (drag the middle of the path), start frame, seconds, easing (all of `anim.curve`'s), once / there
  and back / repeat, turn on the way, face the way it goes, bob.
- `animate_move(name, to, start, seconds, ...)` adds or changes the move of anything: geometry and fields through a Move
  node after everything that shapes them; cameras and characters through their own keys. A simulated body is refused
  with what to do instead.
- Start, end and middle are viewport handles, and the path is drawn.

**In the app** (after "Make the app's UI truly usable" merges): a Night section in the World tab, moons to drag on the
stage, a "Move from here to there" action. UI monkey steps for each.

## Blender's settings for this area, and what we have

| Blender | Here |
| --- | --- |
| Sky Texture (sun disc, size, intensity, elevation, rotation, altitude, air, aerosol, ozone) | already in `World` |
| Sun Position add-on: latitude, longitude, date, time, UTC offset, north offset | `set_sky_time` |
| Sun Position: refraction, sun distance, sun object, "bind to world texture" | refraction yes; distance and objects not needed (the sun is a direction) |
| Sun Position: diagrams and analemmas in the view | not planned (site survey tool) |
| Stars, moon, milky way: none built in (node groups or paid add-ons) | this plan |
| Environment Texture for a photographed night | already in `World` (`hdri`), and night adds to it |
| Follow Path: offset, follow curve, forward axis | Move: bend, face the way it goes, forward axis |
| Keyframe easing and extrapolation | Move: the same easings; once, back and forth, repeat |
| Motion paths | the move's path is drawn; `motion_path` display exists |

RenderMan and Arnold ship a day sky only (PxrDayLight; `physical_sky`), no stars or moon.

## Data

- Stars: `stars.8.json` of d3-celestial 0.7.35 (BSD-3, Olaf Frohn; from the Hipparcos catalogue), packed to about 330 KB.
- Moon: NASA's CGI Moon Kit (LRO colour and LOLA height, public domain), reduced to 2048 x 1024.
- Both are in the repo with their notices; nothing is downloaded.

## Out of scope

Aurora, comets, shooting stars, planets seen from orbit, rings, eclipses, moving clouds in front of the moon beyond what
Weather's clouds already do, walking characters (a character glides: said in the note), paths along a drawn curve.

## Acceptance

1. The shader and a separate numpy version agree (mean within 2%, every moon and star at its place) on sky, moon and
   star pixels, on software Vulkan and on the 4080.
2. A star's total light does not change with the picture's size; a still of the same sky at 2 sample counts agrees.
3. Moon: lit fraction at phases 0, 1/4, 1/2 within 1% of (1 - cos a)/2; its light on a floor matches the asked W/m2
   within 2%, for the first moon and for a second one.
4. Earth sky: known stars (Polaris, Sirius, Vega, Orion's belt) within 0.1 degree of their catalogue place; sun and
   Moon by place and time within 0.3 degree (sun) and 0.5 degree (Moon) of published ephemeris values; phase within 1%.
5. Night off: pictures are the same as before, bit for bit; old files load unchanged. The scene format gets the next
   free number just before merging.
6. Move: at the start frame the thing is at the start, at the end frame at the end, exactly; the bend passes through its
   middle; speed is zero at both ends with ease; the same command again changes the move and adds no second node; undo is
   one step. Motion blur follows it.
7. Arc sees real app pictures before it merges.
8. A fresh agent checks the PR against this plan.
