# SPDX-License-Identifier: GPL-3.0-or-later
"""What the Preferences page calls each setting, section, group and choice, and its one-line help.

Same format as app/names.py (design system "Stage", S1): ids with a kind prefix ("setting.viewport.msaa",
"section.viewport", "group.viewport.quality", "choice.viewport.msaa.8"), so these rows move there as a straight
copy when it lands. Until then this table is the only place a preference's words are written;
tests/app/test_prefs.py fails when a setting, section, group or choice has no name here.
"""

from __future__ import annotations

NAMES: dict[str, str] = {
    "section.interface": "Interface",
    "section.themes": "Themes",
    "section.viewport": "Viewport",
    "section.lights": "Lights & MatCaps",
    "section.editing": "Editing",
    "section.animation": "Animation",
    "section.keymap": "Keymap",
    "section.navigation": "Navigation",
    "section.components": "Add-ons & Components",
    "section.sim": "Simulation & GPU",
    "section.paths": "File Paths",
    "section.save": "Save & Load",
    "section.system": "System",
    "group.interface.display": "Display",
    "group.interface.startup": "Start-up",
    "group.interface.messages": "Messages",
    "group.viewport.quality": "Quality",
    "group.viewport.defaults": "Defaults",
    "group.editing.handles": "Handles",
    "group.editing.snapping": "Snapping",
    "group.animation.timeline": "Timeline",
    "group.animation.playback": "Playback",
    "group.animation.keys": "New Keys",
    "group.editing.nodes": "Node Editor",
    "group.navigation.orbit": "Orbit & Pan",
    "group.navigation.zoom": "Zoom",
    "group.navigation.mouse": "Mouse",
    "group.sim.memory": "Memory",
    "group.save.autosave": "Auto Save",
    "group.save.files": "Files",
    "group.save.preferences": "Preferences",
    "group.system.compute": "Compute",
    "group.system.memory": "Memory & Limits",
    "setting.interface.scale": "Resolution Scale",
    "setting.interface.tooltips": "Tooltips",
    "setting.interface.mouse_hints": "Mouse Hints in Status Bar",
    "setting.interface.animate_panels": "Animate Panels",
    "setting.interface.start_screen": "Show Start Screen",
    "setting.interface.error_seconds": "Error Message Time",
    "setting.theme.preset": "Theme",
    "choice.theme.preset.high_contrast": "High Contrast",
    "setting.theme.appearance": "Appearance",
    "choice.anim.sync.every_frame": "Play Every Frame",
    "choice.anim.sync.drop": "Frame Dropping",
    "choice.anim.sync.audio": "Sync to Audio",
    "choice.theme.appearance.dark": "Dark (the default look)",
    "choice.theme.appearance.light": "Light",
    "choice.theme.appearance.system": "Follow system",
    "setting.theme.colours": "Custom Colours",
    "setting.viewport.msaa": "Anti-Aliasing Samples",
    "choice.viewport.msaa.0": "Off",
    "choice.viewport.msaa.2": "2×",
    "choice.viewport.msaa.4": "4×",
    "choice.viewport.msaa.8": "8×",
    "choice.viewport.msaa.16": "16×",
    "setting.viewport.supersample": "Supersampling",
    "setting.viewport.shadow_size": "Shadow Resolution",
    "choice.viewport.shadow_size.1024": "1024 px",
    "choice.viewport.shadow_size.2048": "2048 px",
    "choice.viewport.shadow_size.4096": "4096 px",
    "choice.viewport.shadow_size.8192": "8192 px",
    "setting.viewport.film_preview": "Film Preview When Still",
    "setting.viewport.textures": "Surface Textures",
    "choice.viewport.textures.auto": "Auto",
    "choice.viewport.textures.full": "Full",
    "choice.viewport.textures.neural": "Neural (Low Memory)",
    "setting.viewport.texture_budget": "Texture Memory Budget",
    "setting.viewport.vsync": "Vertical Sync",
    "setting.viewport.start_shading": "Shading at Start",
    "choice.viewport.start_shading.last": "Last Used",
    "choice.viewport.start_shading.solid": "Solid",
    "choice.viewport.start_shading.lit": "Lit",
    "choice.viewport.start_shading.debug": "Debug",
    "setting.viewport.fov": "Field of View",
    "setting.viewport.grid": "Show Grid",
    "setting.viewport.solid_light": "Solid Lighting",
    "choice.viewport.solid_light.studio": "Studio",
    "choice.viewport.solid_light.matcap": "MatCap",
    "choice.viewport.solid_light.flat": "Flat",
    "setting.viewport.matcap": "MatCap",
    "setting.viewport.matcap_tint": "Tint MatCap by Object Colour",
    "setting.viewport.cavity": "Cavity",
    "setting.viewport.outline": "Outline",
    "setting.edit.precision": "Precision Drag (Shift)",
    "setting.edit.snap_step": "Snap Distance (Ctrl)",
    "setting.edit.snap_angle": "Snap Angle (Ctrl)",
    "setting.edit.snap_scale": "Snap Scale Step (Ctrl)",
    "setting.anim.end_frame": "End Frame",
    "setting.anim.loop": "Loop Playback",
    "setting.anim.realtime": "Real-time Playback",
    "setting.anim.sync": "Sync",
    "setting.anim.play_audio": "Play Audio",
    "setting.anim.audio_scrub": "Audio Scrubbing",
    "setting.anim.auto_cook": "Auto-cook After Edits",
    "setting.anim.interpolation": "Key Interpolation",
    "choice.anim.interpolation.constant": "Constant",
    "choice.anim.interpolation.linear": "Linear",
    "choice.anim.interpolation.smooth": "Smooth",
    "choice.anim.interpolation.ease": "Ease",
    "setting.edit.node_snap": "Snap Nodes to Grid",
    "setting.edit.node_wires": "Wire Style",
    "choice.edit.node_wires.curved": "Curved",
    "choice.edit.node_wires.straight": "Straight",
    "choice.edit.node_wires.angled": "Angled",
    "setting.keymap.overrides": "Changed Keys",
    "setting.nav.orbit_speed": "Orbit Speed",
    "setting.nav.pan_speed": "Pan Speed",
    "setting.nav.zoom_speed": "Zoom Speed",
    "setting.nav.invert_zoom": "Invert Zoom Direction",
    "setting.nav.zoom_to_mouse": "Zoom to Mouse Position",
    "setting.nav.auto_depth": "Auto Depth",
    "setting.nav.alt_orbit": "Emulate 3 Button Mouse (Alt+LMB)",
    "setting.components.home": "Components Folder",
    "group.components.updates": "Updates",
    "setting.updates.channel": "Release Channel",
    "choice.updates.channel.auto": "Automatic (this build's channel)",
    "choice.updates.channel.preview": "Preview (release candidates)",
    "choice.updates.channel.stable": "Stable",
    "choice.updates.channel.off": "Off (never check)",
    "setting.updates.check_on_start": "Check for Updates at Start",
    "setting.sim.frame_cache_gb": "Frame Cache Limit",
    "setting.paths.scenes": "Scenes",
    "setting.paths.renders": "Renders & Flipbooks",
    "setting.paths.autosave": "Auto Save",
    "setting.paths.logs": "Logs",
    "setting.save.auto_save": "Auto Save",
    "setting.save.sim_interval": "Save While Simulating Every",
    "setting.save.recover_prompt": "Offer Recovery After a Crash",
    "setting.save.versions": "Save Versions",
    "setting.save.recent_count": "Recent Files",
    "setting.save.auto_save_prefs": "Auto-Save Preferences",
    "setting.system.device": "Compute Device",
    "choice.system.device.auto": "Automatic (best GPU)",
    "choice.system.device.cpu": "CPU",
    "setting.system.threads": "CPU Threads",
    "setting.system.undo_steps": "Undo Steps",
    "setting.system.undo_memory_mb": "Undo Memory Limit",
    "choice.theme.preset.classic": "Stage (the default look)",
    "choice.theme.preset.stage": "Stage",
}

TIPS: dict[str, str] = {
    "setting.keymap.overrides": "Your own keys over the Orrun keymap (Blender's keys, Houdini's in the network)",
    "setting.interface.scale": "Scale text, spacing and controls (for high-DPI screens and reading distance)",
    "setting.interface.tooltips": "Show help when the mouse rests over a control",
    "setting.interface.mouse_hints": "Show what each mouse button does in the area under the mouse",
    "setting.interface.animate_panels": "Slide panels when they dock, float or tab",
    "setting.interface.start_screen": "Open the start screen when the app starts",
    "setting.interface.error_seconds": "How long an error message stays before it fades",
    "setting.theme.preset": "The colour set the whole app wears",
    "setting.theme.appearance": "Dark glass on a dark stage, or pale blue glass on a lighter stage. Follow system "
                                "uses the computer's dark or light setting",
    "setting.theme.colours": "Your own colours over the theme, one per design token",
    "setting.viewport.msaa": "Smooth mesh edges in Lit shading (capped by the GPU; more costs GPU memory)",
    "setting.viewport.supersample": "Render small views at twice the size and average down (Lit, real GPUs)",
    "setting.viewport.shadow_size": "Sharper shadows in Lit shading at a higher GPU memory cost",
    "setting.viewport.film_preview": "Rendered: once the view stops, the final film look (skin, relief, lamps) refines "
                                     "over the real-time frame, denoised",
    "setting.viewport.textures": "Rendered: auto keeps full textures until the budget, then compresses the biggest "
                                 "props neurally (baked in the background); neural compresses every textured prop",
    "setting.viewport.texture_budget": "GPU memory surface textures may take before Auto compresses them",
    "setting.viewport.vsync": "Show whole frames only, never a torn one (may cap the frame rate at the screen's)",
    "setting.viewport.start_shading": "The viewport shading the app opens with",
    "setting.viewport.fov": "Field of view of the viewport camera (40° is about a 50 mm lens on full frame)",
    "setting.viewport.grid": "Draw the floor grid in the viewport",
    "setting.viewport.solid_light": "How Solid shading lights objects",
    "setting.viewport.matcap": "The lit sphere picture Solid uses in MatCap lighting",
    "setting.viewport.matcap_tint": "Multiply the MatCap by each object's own colour",
    "setting.viewport.cavity": "Ridges and hard edges lighter, creases darker (Solid)",
    "setting.viewport.outline": "A dark line around each object (Solid)",
    "setting.edit.precision": "How far a handle moves for each pixel of mouse while Shift is held",
    "setting.edit.snap_step": "Moves and sizes snap to this while Ctrl is held",
    "setting.edit.snap_angle": "Rotations snap to this while Ctrl is held",
    "setting.edit.snap_scale": "Scale factors snap to this while Ctrl is held",
    "setting.anim.end_frame": "The last frame of the timeline",
    "setting.anim.loop": "Start again from the beginning when playback reaches the end",
    "setting.anim.sync": "What gives way when frames are drawn too slowly: Play Every Frame leaves none out, Frame Dropping and Sync to Audio "
                         "skip frames to keep the time",
    "setting.anim.play_audio": "Hear characters' lines and the timeline's sounds",
    "setting.anim.audio_scrub": "Hear a short piece at each frame you drag the playhead over",
    "setting.anim.realtime": "Play at the scene's frame rate instead of as fast as frames arrive",
    "setting.anim.auto_cook": "After an edit, re-simulate up to the frame you were looking at",
    "setting.anim.interpolation": "How the curve leaves a key you add from the app: Constant holds, Linear goes "
    "straight, Smooth eases without overshoot, Ease slows in and out",
    "setting.edit.node_snap": "When you let go of dragged nodes, they line up on the Node Editor's dot grid",
    "setting.edit.node_wires": "How wires between nodes are drawn: Curved, Straight, or Angled (right angles)",
    "setting.nav.orbit_speed": "How far the view turns for each pixel of mouse",
    "setting.nav.pan_speed": "How far the view slides for each pixel of mouse",
    "setting.nav.zoom_speed": "How far each wheel notch zooms",
    "setting.nav.invert_zoom": "Wheel up zooms out instead of in",
    "setting.nav.auto_depth": "Turn, slide and zoom the view by what is under the mouse, so that point stays put; over empty space the view turns round its centre",
    "setting.nav.zoom_to_mouse": "Zoom towards the point under the mouse, not the centre of the view",
    "setting.nav.alt_orbit": "Alt+left drag orbits and Alt+Shift+left drag pans, for mice and pens without a middle button",
    "setting.components.home": "Where outside tools and models are installed (empty = the default folder)",
    "setting.updates.channel": "Which releases Help > Check for Updates looks at: Preview includes release "
    "candidates, Stable only final releases. Nothing is downloaded or installed",
    "setting.updates.check_on_start": "The installed app asks GitHub once at start whether a newer release is out "
    "on your channel and says so in the status bar",
    "setting.sim.frame_cache_gb": "Most memory cooked frames may use; frames furthest from the playhead go first (0 = no limit)",
    "setting.paths.scenes": "Where Open and Save start (empty = your home folder)",
    "setting.paths.renders": "Where viewport images and flipbooks go (empty = your home folder)",
    "setting.paths.autosave": "Where the crash-recovery copy of the scene is kept (empty = the default folder)",
    "setting.paths.logs": "Where the error log is written (empty = the default folder)",
    "setting.save.auto_save": "Keep a crash-recovery copy of the scene, rewritten after every change",
    "setting.save.sim_interval": "While simulating, also refresh the recovery copy this often",
    "setting.save.recover_prompt": "After a crash, offer to bring back the scene from the recovery copy at start",
    "setting.save.versions": "Keep this many older copies (scene.orrun1, scene.orrun2…) each time you save",
    "setting.save.recent_count": "How many scenes the start screen remembers",
    "setting.save.auto_save_prefs": "Save preferences as soon as one changes",
    "setting.system.device": "Where simulations run; a change applies when the simulation next resets",
    "setting.system.threads": "CPU threads for maths libraries and background jobs (0 = all cores)",
    "setting.system.undo_steps": "How many steps Undo can go back",
    "setting.system.undo_memory_mb": "Most memory the undo history may use; the oldest steps go first (0 = no limit)",
}


def label(name_id: str) -> str:
    """The name for an id (falls back to the id itself, which the name test catches)."""
    if name_id in NAMES:
        return NAMES[name_id]
    if name_id.startswith("choice.system.device.cuda"):
        return "GPU " + name_id.rsplit(".", 1)[-1]  # GPUs are found at run time: "GPU cuda:0"
    if name_id.startswith("choice.viewport.matcap."):
        return name_id.split(".", 3)[3]  # matcap names are their own labels (matcap.py)
    return name_id


def setting(key: str) -> str:
    return label(f"setting.{key}")


def tip(key: str) -> str:
    return TIPS.get(f"setting.{key}", "")


def choice(key: str, value) -> str:
    return label(f"choice.{key}.{value}")


def section(name: str) -> str:
    return label(f"section.{name}")


def group(sec: str, name: str) -> str:
    return label(f"group.{sec}.{name}")
