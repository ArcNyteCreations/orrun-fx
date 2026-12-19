# Scene map (owner priority 4: "Map has to work")

Owner 2026-12-19: the map is "a map of the objects in the scene around you"; it is missing from the app. Source:
the owner's "Orrun FX one stage" mockup (shared folder `orrun-fx/scene-map/original-mockup.jpg`, spec beside it).

## Goal

A **Map** drawer in the Stage that shows every object in the scene as a cheap proxy, from above (Plan), from the
side (Side) or in its own orbit view (3D), with the shot camera and its frustum drawn in, so an artist can find,
pick and fly to anything in a big set without moving the shot camera. The same map is reachable from code mode.

## Scope

1. **Core, Qt-free** (`src/orrunfx/scene/scene_map.py`):
   - `proxies(scene, ...)`: one proxy per object (name, kind, box `lo`/`hi`, optional points) for every object
     kind the scene holds, plus brick objects. Boxes from what the object's data says (position + half size,
     lo/hi, centre + size, points, keys); the app passes the shown frame's boxes (sim positions) where it has
     them. Brick objects add **brick-occupancy points** (centres of the occupied bricks at the finest level
     with at most N bricks), never meshes or splats.
   - Rough shape (owner 2026-12-19 18:26 UTC: one box per object is too hard to read): `shape_boxes` fits up to 8
     axis-aligned boxes round an object's points (meshes, posed characters, draped cloth, brick centres), greedily
     cutting where most empty space goes (quantile cuts and the widest gap), then grows them over every point.
     Drawing and picking use these boxes; a plain box stays one box. Gate: a T-posed person gets 4-8 boxes holding
     every point at under 40% of its single box's volume, and a click under its arm picks nothing.
   - `parse_query` / `matches`: the Find filter grammar shared by the map and the Find page:
     bare words match the name, `type:<kind>` (e.g. `type:rigid_box`, `type:fluid`, short aliases),
     `near:<name>[,<metres>]` (box distance, default 10 m), `above:<m>`, `below:<m>`. Terms AND together.
   - `height_slice(lo, hi)`: hide what is wholly above or below.
   - `MapCamera`: the map's own camera (plan / side / 3D orbit), independent of the shot camera; `fit`, `orbit`,
     `zoom`, `pan`, `project`, `pick` (ray vs proxy boxes, nearest wins).
   - `shot_frustum(eye, target, fov, aspect, length)`: the shot camera's apex and four far corners.
2. **Drawing** (`src/orrunfx/render/scene_map_draw.py`, QPainter on any paint device): grid, boxes (back faces
   culled, painter's order), brick points, selected object in orange-red, labels on picked/selected objects with
   height ("Ship · 300 m up"), shot camera dot + frustum lines, slice band, object count. One function used by
   the widget and by the headless picture, so both look the same.
3. **App** (`src/orrunfx/app/scene_map.py` + Stage wiring): a `Map` drawer (left side, like Pattern; its button sits on the bottom arm by the camera readout, the top arm being full at 1366) holding
   the map panel: Plan / Side / 3D buttons, a two-handle height slice with its range in metres, a Find box,
   the object count, Peek and Fly buttons, and the map canvas. Drag orbits (3D) or pans (Plan/Side) the map,
   never the shot; wheel zooms; click selects (the app's selection, Lens follows); double-click or **F** flies
   the main view there; **P** toggles a small peek inset (the shot camera's view drawn with the same proxies).
   Window menu + palette entry + keymap row. The Find page gets the same query box; one query drives both.
4. **Minimap** (owner 2026-12-19 17:12 UTC: "a minimap that can be opened when you don't want the full map"):
   a small Plan-view card in the shot's corner (same drawing, same Find filter and slice, shot camera and
   selection shown), toggled by `Shift+M` (`M` is Add Marker), a Window-menu entry and the Map drawer's Minimap button; clicking an object
   on it selects it, double-click flies there, and its expand button opens the full Map drawer. It shows the set and the
   shot camera; a set wider than 300 m shows the 300 m round the shot camera and follows it. It stays clear of the
   drawers (re-placed when they open or the window resizes).
5. **Code mode**: commands `scene_map` (proxies as data + optional picture, with view, query and slice) in the
   engine (headless works), and `map_select`, `map_fly_to`, which reach the open window through the engine's `view_hook` (a queued
   Qt signal), so they work from the live link and from `run_script` alike (headless they check the name and
   say no app is open). In COMMANDS, `api.pyi` regenerated.
6. **Tests / gates** (all automated, CPU):
   - unit: proxies for every object kind; query grammar; slice; plan/side/3D projection round trip; pick returns
     the nearest box; frustum math vs the app's own orbit camera (second method).
   - speed: proxies + one full draw of a 5,000-object town at 1024 px in under the `check_speed` limit (limit 0.6 s,
     warn-only on PR runs, strict nightly; ~0.2-0.3 s measured in a cloud container).
   - app: open the Map drawer, switch views, slice, type a query, click an object -> app selection is it,
     F -> viewport camera framed on it and shot camera unchanged until then, map drag leaves the viewport
     camera unchanged, P shows the inset; M shows/hides the minimap, a click on it selects, its expand button opens the Map.
   - UI monkey: every new button/action pressed by `tests/stress/test_ui_monkey.py` (monkey coverage check).
   - code mode: `scene_map` headless returns proxies + a PNG; `map_select`/`map_fly_to` through the live link.

## Out of scope

- Streaming/out-of-core detail ("detail streams in"): the map draws what the scene holds; paging comes with the
  town bench (scene-composition follow-ups); the brick level shown does not change with zoom yet.
- GPU drawing of the map (QPainter on CPU is enough for the gate's 5,000 objects).
- Splat dots (owner decision card: boxes + brick points recommended, under the splats import/export-only rule).
- Renaming bricks to "Field models" in the UI (own later thread).

## Acceptance

- All tests above pass on CPU (`pytest tests/scene/test_scene_map.py tests/app/test_scene_map_ui.py
  tests/stress/test_monkey_coverage.py tests/agent`); UI monkey includes the map.
- Real-app shots of the Map drawer in Plan, Side and 3D at 1366 and 1920 wide, posted for owner review before merge
  (auto-merge off until the owner OKs them).
- A fresh subagent checks the diff against this plan; its report goes into the PR.
