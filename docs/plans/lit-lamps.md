# Lit shows every lamp, and copies that hold up in the view

Asked by Arc, 2026-12-27: an indoor set (76 m hall, ceiling lamps, no sky) was black in Lit.

## Cause
Lit lit surfaces with one lamp, the strongest at the middle of the scene, as if it were a sun. Inside a room the
ceiling shadows it and every other lamp was skipped.

## Goal
What Blender's EEVEE does with the lamps of a scene: every lamp lights surfaces by its own kind, size, cone, distance
and colour, with soft shadows.

## How
- `app/vk/lamps.py`: each lamp is a row for `shaders/film.slang`; the strongest sun or moon keeps the large shadow map.
- Area lamps: the exact share of the surface's view that the rectangle fills for the dull part, the nearest point
  for the shine. A long one is cut into up to four parts, so that its shadow isn't that of its middle alone.
- Shadow views: point six, area five, spot one, other suns one; at most 96, 1024 px (512 px past 24). Kept until a
  lamp or something that casts changes. While the window is live about 20 million triangles of them are drawn a frame,
  so a heavy scene stays usable and its shadows fill in. Pictures wait for all.
- The big soft light that shiny things mirror shows only under a studio (gradient) sky, not in a room with a plain one.
- Edges of faces are drawn in Wire and X-ray only (they covered Solid, Lit and Rendered).

## EEVEE's lamp settings and Lit
| Setting | Lit |
| --- | --- |
| Color, temperature, power, exposure, normalize | yes |
| Radius, size, shape (disk and ellipse as a rectangle of the same area) | yes |
| Spot size and blend | yes |
| Diffuse and specular factors | yes |
| Cast shadow, soft shadows | yes (past 96 views the weakest lamps shine without a shadow) |
| Spread, IES, patterns, flaps, blockers | no: Rendered and renders show them |
| Light bounced off walls | no, as EEVEE without its probes: Rendered |

## Checks
- A closed room with an area, a point and a spot lamp, against Cycles 5.3 with direct light only, in linear light: the median
  pixel within 3 % for each lamp and for all three.
- Tests: `tests/app/test_vk_lamps.py`.

# Copies of hard things in the view
Asked by Arc the same day, with 192 copies of a pod of 850,000 triangles in that hall: none could be clicked, they lost their shape as
the camera moved away, wires covered them, and Color showed them gray.

- **Click**: a ray goes through every copy near it (`CopyDraw.hit`). The node is selected and that copy, with the others that stand
  exactly on it, gets the outline. Node geometry that no object holds is listed under *From Nodes*.
- **Shape**: small loose pieces were all taken for leaves and became flat sheets, and the rest had near points joined on a grid. Now
  pieces count as leaves only where they are open sheets on the whole (`copies_view.OPEN`: plants have 0.45 to 2 open edges a triangle,
  the parts of the pod 0.001 to 0.26). Everything else goes through `simplify` in the compiled core: edges joined by quadric error
  (Garland and Heckbert 1997), with open edges and colour borders held and sharp edges kept sharp. Each level knows how far it strays,
  and a copy gets the lightest one within half a pixel. A lamp's
  shadow view chooses for itself, as fine as it sees them, so its map doesn't depend on where the camera was. The grid joining is gone; trunks use the same method.
- **Color** shows everything's own colour without light (*Own Colours*); by object and by solver are still in Color Options.

Checked on the pod, 1200 x 700, against drawing every copy at its finest: pixels off by more than 24 of 255 went from 3.0 % to 0.8 %,
with 0.55 million triangles in place of 3.3 million. Tests: `tests/core/test_copies_draw.py`, `tests/app/test_selection_outline.py`.
