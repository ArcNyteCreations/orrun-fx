# Preferences

Every user setting of Orrastra, Blender-style: one store, versioned, applied live, with search, per-setting reset,
factory reset, import and export. The model is `src/orrunfx/app/prefs.py` (plain data, no Qt); what each setting
does is `src/orrunfx/app/prefs_apply.py`; what each one is called is `src/orrunfx/app/prefs_names.py`, which moves
into `app/names.py` when that lands (design system "Stage", phase S1). The window is `src/orrunfx/app/preferences_window.py`.

## Where it is stored

`prefs.json`, in `%APPDATA%\Orrastra\` on Windows and `$XDG_CONFIG_HOME/orrastra/` (or `~/.config/orrastra/`)
elsewhere; `ORRUNFX_PREFS` names another file. It holds only the values that differ from the defaults, so a better
default in a new release reaches everyone who never changed it. Each save keeps the previous file as `prefs.json.bak`.

```json
{"orrunfx_prefs": 1, "version": 1, "app": "0.0.0", "saved_at": 1765584000.0,
 "values": {"nav.zoom_to_mouse": true, "viewport.fov": 50.0}}
```

* **Versions.** `PREFS_VERSION` is the file format. A release that renames or re-scales a setting bumps it and adds
  `MIGRATIONS[old] = fn(values) -> values`; old files load through every step. A file from a newer release loads the
  settings this release knows and reports the rest.
* **Never fatal.** A broken file, an unknown key or a bad value is skipped and reported (printed to the log at start);
  that setting keeps its default.
* **Auto-Save Preferences** (Save & Load) on: each change is written at once. Off: changes apply live and are written
  by Save Preferences (`Preferences.save()`); turning it off is itself saved.
* **Export / import**: `export(path)` writes the same format; `import_file(path)` merges it over the current values.
* **From older versions**: on the first start with no `prefs.json`, the shading, Solid options and start screen
  choice kept in QSettings are taken over once.

## Adding a setting

1. A `Setting` row in `prefs.SETTINGS` (key, section, kind, default, limits or choices, `restart=True` only when it
   truly cannot apply live).
2. Its name, help line, and the names of its group and choices in `prefs_names.py`.
3. Its applier in `prefs_apply.Link.appliers` (or `before_app` for what must be set before Qt and numpy start).

`tests/app/test_prefs.py` fails when any of the three is missing, so no setting is ever a placeholder.

## Keymap overrides

`keymap.overrides` maps a row of `app/keymap.py` to the user's key: `"window|Save Scene|Ctrl+S": "Ctrl+Alt+S"` (the
id is context, action and factory key, so rows that share an action, like Redo on Ctrl+Shift+Z and Ctrl+Y, stay
apart; `""` unbinds). `keymap.override_problems()` refuses a set that makes a clash, and then the old keys stay.
The window's keys are QActions and are rebound directly. A key inside an editor is read by that
editor as it came: `app/own_keys.py` turns the pressed key into the factory one before the editor sees it, and the key that was given up
goes quiet. Mouse gestures, two presses in a row and the search box's own keys stay as they are.

## Crash recovery

Autosave and the recover-after-crash prompt are `app/recovery.py` (one implementation; see its docstring). The
preferences drive it: **Auto Save** off sets `ORRUNFX_AUTOSAVE=0` (live: the session copy is deleted, so it is never
offered as a crash); the **Auto Save** folder sets `ORRUNFX_AUTOSAVE_DIR` (live: the copy moves); **Offer Recovery
After a Crash** decides whether the app asks at start; **Save While Simulating Every** is `Engine.autosave_seconds`.
A recovered scene opens as `Recovered <date>.orrun` through File > Open.

## Settings

| Section | Setting | Key | Default | Range | Applies |
|---|---|---|---|---|---|
| Interface | Resolution Scale | `interface.scale` | 1.0 | 0.5–3 × | live |
| Interface | Tooltips | `interface.tooltips` | True |  | live |
| Interface | Mouse Hints in Status Bar | `interface.mouse_hints` | True |  | live |
| Interface | Animate Panels | `interface.animate_panels` | True |  | live |
| Interface | View Name | `interface.view_name` | True |  | live |
| Interface | Object Info | `interface.object_info` | True |  | live |
| Interface | Navigation Gizmo | `interface.nav_gizmo` | True |  | live |
| Interface | Gizmo Size | `interface.nav_size` | 96 | 64–200 px | live |
| Interface | Show Start Screen | `interface.start_screen` | True |  | live |
| Interface | Error Message Time | `interface.error_seconds` | 12 | 3–120 s | live |
| Themes | Theme | `theme.preset` | classic | classic, high_contrast (stage with S0) | live |
| Themes | Appearance | `theme.appearance` | dark | dark, light, system | live (Light: a mid-grey stage and, in Stage, light gray panels, menus and buttons; Lit keeps the scene's own studio) |
| Themes | Custom Colours | `theme.colours` | {} |  | live |
| Viewport | Anti-Aliasing Samples | `viewport.msaa` | 8 | 0, 2, 4, 8, 16 | live |
| Viewport | Supersampling | `viewport.supersample` | True |  | live |
| Viewport | Shadow Resolution | `viewport.shadow_size` | 4096 | 1024, 2048, 4096, 8192 | live |
| Viewport | Surface Textures | `viewport.textures` | auto | auto, full, neural | live |
| Viewport | Texture Memory Budget | `viewport.texture_budget` | 2048 | 64–65536 MB | live |
| Viewport | Film Preview When Still | `viewport.film_preview` | True |  | live |
| Viewport | Shading at Start | `viewport.start_shading` | last | last, solid, lit, debug | live |
| Viewport | Field of View | `viewport.fov` | 40.0 | 10–120 ° | live |
| Viewport | Show Grid | `viewport.grid` | True |  | live |
| Lights & MatCaps | Solid Lighting | `viewport.solid_light` | studio | studio, matcap, flat | live |
| Lights & MatCaps | MatCap | `viewport.matcap` | Clay |  | live |
| Lights & MatCaps | Tint MatCap by Object Colour | `viewport.matcap_tint` | False |  | live |
| Lights & MatCaps | Cavity | `viewport.cavity` | False |  | live |
| Lights & MatCaps | Outline | `viewport.outline` | False |  | live |
| Editing | Precision Drag (Shift) | `edit.precision` | 0.1 | 0.01–1 × | live |
| Editing | Gizmo Size | `edit.handle_size` | 90 | 40–240 px | live |
| Editing | Drag Threshold | `edit.drag_threshold` | 5 | 1–50 px | live |
| Editing | Enter Edit Mode | `edit.enter_edit` | False |  | live |
| Editing | Snap Distance (Ctrl) | `edit.snap_step` | 0.1 | 0.001–10 m | live |
| Editing | Snap Angle (Ctrl) | `edit.snap_angle` | 5.0 | 0.1–90 ° | live |
| Editing | Snap Scale Step (Ctrl) | `edit.snap_scale` | 0.1 | 0.01–1 × | live |
| Editing | Snap Nodes to Grid | `edit.node_snap` | False |  | live |
| Editing | Wire Style | `edit.node_wires` | curved | curved, straight, angled | live |
| Animation | End Frame | `anim.end_frame` | 240 | 1–1e+06 | live |
| Animation | Loop Playback | `anim.loop` | True |  | live |
| Animation | Real-time Playback | `anim.realtime` | False |  | live |
| Animation | Sync | `anim.sync` | audio | every_frame, drop, audio | live |
| Animation | Play Audio | `anim.play_audio` | True |  | live |
| Animation | Audio Scrubbing | `anim.audio_scrub` | True |  | live |
| Animation | Auto-cook After Edits | `anim.auto_cook` | True |  | live |
| Animation | Key Interpolation | `anim.interpolation` | smooth | constant, linear, smooth, ease | live |
| Animation | Default Key Channels | `anim.key_channels` | all | all, location, rotation, scale | live |
| Keymap | Changed Keys | `keymap.overrides` | {} |  | live |
| Navigation | Orbit Speed | `nav.orbit_speed` | 1.0 | 0.1–5 × | live |
| Navigation | Pan Speed | `nav.pan_speed` | 1.0 | 0.1–5 × | live |
| Navigation | Auto Perspective | `nav.auto_perspective` | True |  | live |
| Navigation | Auto Depth | `nav.auto_depth` | True |  | live |
| Navigation | Orbit Around Selection | `nav.orbit_selection` | False |  | live |
| Navigation | Smooth View | `nav.smooth_view` | 200 | 0–1000 ms | live |
| Navigation | Zoom Speed | `nav.zoom_speed` | 1.0 | 0.1–5 × | live |
| Navigation | Invert Zoom Direction | `nav.invert_zoom` | False |  | live |
| Navigation | Zoom Axis | `nav.zoom_axis` | vertical | vertical, horizontal | live |
| Navigation | Zoom to Mouse Position | `nav.zoom_to_mouse` | True |  | live |
| Navigation | Emulate 3 Button Mouse (Alt+LMB) | `nav.alt_orbit` | True |  | live |
| Navigation | Emulate Numpad | `nav.emulate_numpad` | False |  | live |
| Add-ons & Components | Components Folder | `components.home` | "" (default folder) |  | next start |
| Add-ons & Components | Release Channel | `updates.channel` | auto | auto, preview, stable, off | live |
| Add-ons & Components | Check for Updates at Start | `updates.check_on_start` | True |  | live |
| Simulation & GPU | Frame Cache Limit | `sim.frame_cache_gb` | 0.0 | 0–4096 GB | live |
| File Paths | Scenes | `paths.scenes` | "" (default folder) |  | live |
| File Paths | Renders & Flipbooks | `paths.renders` | "" (default folder) |  | live |
| File Paths | Auto Save | `paths.autosave` | "" (default folder) |  | live |
| File Paths | Logs | `paths.logs` | "" (default folder) |  | live |
| File Paths | Temporary Files | `paths.temp` | "" (default folder) |  | live |
| Save & Load | Auto Save | `save.auto_save` | True |  | live |
| Save & Load | Save While Simulating Every | `save.sim_interval` | 5.0 | 1–600 s | live |
| Save & Load | Offer Recovery After a Crash | `save.recover_prompt` | True |  | live |
| Save & Load | Save Versions | `save.versions` | 1 | 0–32 | live |
| Save & Load | Save Prompt | `save.prompt` | True |  | live |
| Save & Load | Recent Files | `save.recent_count` | 6 | 1–50 | live |
| Save & Load | Auto-Save Preferences | `save.auto_save_prefs` | True |  | live |
| System | Compute Device | `system.device` | auto | auto, cpu | live |
| System | CPU Threads | `system.threads` | 0 | 0–1024 | next start |
| System | Undo Steps | `system.undo_steps` | 200 | 1–10000 | live |
| System | Undo Memory Limit | `system.undo_memory_mb` | 0 | 0–1.04858e+06 MB | live |

## The window

`app/preferences_window.py` (Edit > Preferences, Ctrl+,): sections on the left, one section or a search on the right, a white bar and an
arrow on what was changed, and Import, Export, Load Factory Preferences and Reset Section below. It draws each row from `prefs.SETTINGS`,
so a new setting needs no code there. Add-ons & Components opens the setup window.

## Blender settings left out, and why

| Blender | Why not here |
|---|---|
| Orbit Method: Trackball | the view has no roll |
| Zoom Style (Scale, Continue) | Dolly only |
| Open Menus on Mouse Over, menu delay | menus open on a click |
| Status bar statistics | the view's own overlay and the Render page show them |
| Only Insert Needed, Visual Keying, Auto-Keying options | a key always holds the value on screen; nothing is keyed by itself |
| Undo: Global Undo off | undo is always on |
| Grease Pencil, Video Sequencer, translation, NDOF, OpenGL limits | no such editor, language, tested device or renderer here |

