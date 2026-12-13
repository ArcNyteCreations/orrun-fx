# SPDX-License-Identifier: GPL-3.0-or-later
"""What the Preferences page calls each setting, section, group and choice, and its one-line help.

These rows move into app/names.py (the app's one name list, design system "Stage") when it lands in S1; until
then this table is the only place a preference's words are written. tests/app/test_prefs.py fails when a
setting, a section, a group or a choice has no name here.
"""

from __future__ import annotations

NAMES: dict[str, str] = {
    # sections
    "section.interface": "Interface", "section.themes": "Themes", "section.viewport": "Viewport",
    "section.lights": "Lights & MatCaps", "section.editing": "Editing", "section.animation": "Animation",
    "section.keymap": "Keymap", "section.navigation": "Navigation", "section.components": "Add-ons & Components",
    "section.sim": "Simulation & GPU", "section.paths": "File Paths", "section.save": "Save & Load",
    "section.system": "System",
    # groups
    "group.interface.display": "Display", "group.interface.startup": "Start-up",
    "group.interface.messages": "Messages",
    "group.viewport.quality": "Quality", "group.viewport.defaults": "Defaults",
    "group.editing.handles": "Handles", "group.editing.snapping": "Snapping",
    "group.animation.timeline": "Timeline", "group.animation.playback": "Playback",
    "group.navigation.orbit": "Orbit & Pan", "group.navigation.zoom": "Zoom", "group.navigation.mouse": "Mouse",
    "group.sim.memory": "Memory",
    "group.save.autosave": "Auto Save", "group.save.files": "Files", "group.save.preferences": "Preferences",
    "group.system.compute": "Compute", "group.system.memory": "Memory & Limits",
    # interface
    "interface.scale": "Resolution Scale", "interface.tooltips": "Tooltips",
    "interface.mouse_hints": "Mouse Hints in Status Bar", "interface.animate_panels": "Animate Panels",
    "interface.start_screen": "Show Start Screen", "interface.error_seconds": "Error Message Time",
    # themes
    "theme.preset": "Theme", "theme.preset.orrun_dark": "Orrun Dark", "theme.preset.high_contrast": "High Contrast",
    "theme.colours": "Custom Colours",
    # viewport
    "viewport.msaa": "Anti-Aliasing Samples", "viewport.msaa.0": "Off", "viewport.msaa.2": "2×",
    "viewport.msaa.4": "4×", "viewport.msaa.8": "8×", "viewport.msaa.16": "16×",
    "viewport.supersample": "Supersampling", "viewport.shadow_size": "Shadow Resolution", "viewport.shadow_size.1024": "1024 px",
    "viewport.shadow_size.2048": "2048 px", "viewport.shadow_size.4096": "4096 px",
    "viewport.shadow_size.8192": "8192 px",
    "viewport.vsync": "Vertical Sync", "viewport.start_shading": "Shading at Start",
    "viewport.start_shading.last": "Last Used", "viewport.start_shading.solid": "Solid",
    "viewport.start_shading.lit": "Lit", "viewport.start_shading.debug": "Debug",
    "viewport.fov": "Field of View", "viewport.grid": "Show Grid",
    # lights and matcaps
    "viewport.solid_light": "Solid Lighting", "viewport.solid_light.studio": "Studio",
    "viewport.solid_light.matcap": "MatCap", "viewport.solid_light.flat": "Flat",
    "viewport.matcap": "MatCap", "viewport.matcap_tint": "Tint MatCap by Object Colour",
    "viewport.cavity": "Cavity", "viewport.outline": "Outline",
    # editing
    "edit.precision": "Precision Drag (Shift)", "edit.snap_step": "Snap Distance (Ctrl)",
    "edit.snap_angle": "Snap Angle (Ctrl)", "edit.snap_scale": "Snap Scale Step (Ctrl)",
    # animation
    "anim.end_frame": "End Frame", "anim.loop": "Loop Playback", "anim.realtime": "Real-time Playback",
    "anim.auto_cook": "Auto-cook After Edits",
    # navigation
    "nav.orbit_speed": "Orbit Speed", "nav.pan_speed": "Pan Speed", "nav.zoom_speed": "Zoom Speed",
    "nav.invert_zoom": "Invert Zoom Direction", "nav.zoom_to_mouse": "Zoom to Mouse Position",
    "nav.alt_orbit": "Emulate 3 Button Mouse (Alt+LMB)",
    # components
    "components.home": "Components Folder",
    # sim
    "sim.frame_cache_gb": "Frame Cache Limit",
    # paths
    "paths.scenes": "Scenes", "paths.renders": "Renders & Flipbooks", "paths.autosave": "Auto Save",
    "paths.logs": "Logs",
    # save
    "save.auto_save": "Auto Save", "save.sim_interval": "Save While Simulating Every",
    "save.recover_prompt": "Offer Recovery After a Crash", "save.versions": "Save Versions",
    "save.recent_count": "Recent Files", "save.auto_save_prefs": "Auto-Save Preferences",
    # system
    "system.device": "Compute Device", "system.device.auto": "Automatic (best GPU)", "system.device.cpu": "CPU",
    "system.threads": "CPU Threads", "system.undo_steps": "Undo Steps", "system.undo_memory_mb": "Undo Memory Limit",
}  # fmt: skip

TIPS: dict[str, str] = {
    "interface.scale": "Scale text, spacing and controls (for high-DPI screens and reading distance)",
    "interface.tooltips": "Show help when the mouse rests over a control",
    "interface.mouse_hints": "Show what each mouse button does in the area under the mouse",
    "interface.animate_panels": "Slide panels when they dock, float or tab",
    "interface.start_screen": "Open the start screen when the app starts",
    "interface.error_seconds": "How long an error message stays before it fades",
    "theme.preset": "The colour set the whole app wears",
    "theme.colours": "Your own colours over the theme, one per design token",
    "viewport.msaa": "Smooth mesh edges in Lit shading (capped by the GPU; more costs GPU memory)",
    "viewport.supersample": "Render small views at twice the size and average down (Lit, real GPUs)",
    "viewport.shadow_size": "Sharper shadows in Lit shading at a higher GPU memory cost",
    "viewport.vsync": "Show whole frames only, never a torn one (may cap the frame rate at the screen's)",
    "viewport.start_shading": "The viewport shading the app opens with",
    "viewport.fov": "Field of view of the viewport camera (40° is about a 50 mm lens on full frame)",
    "viewport.grid": "Draw the floor grid in the viewport",
    "viewport.solid_light": "How Solid shading lights objects",
    "viewport.matcap": "The lit sphere picture Solid uses in MatCap lighting",
    "viewport.matcap_tint": "Multiply the MatCap by each object's own colour",
    "viewport.cavity": "Ridges and hard edges lighter, creases darker (Solid)",
    "viewport.outline": "A dark line around each object (Solid)",
    "edit.precision": "How far a handle moves for each pixel of mouse while Shift is held",
    "edit.snap_step": "Moves and sizes snap to this while Ctrl is held",
    "edit.snap_angle": "Rotations snap to this while Ctrl is held",
    "edit.snap_scale": "Scale factors snap to this while Ctrl is held",
    "anim.end_frame": "The last frame of the timeline",
    "anim.loop": "Start again from the beginning when playback reaches the end",
    "anim.realtime": "Play at the scene's frame rate instead of as fast as frames arrive",
    "anim.auto_cook": "After an edit, re-simulate up to the frame you were looking at",
    "nav.orbit_speed": "How far the view turns for each pixel of mouse",
    "nav.pan_speed": "How far the view slides for each pixel of mouse",
    "nav.zoom_speed": "How far each wheel notch zooms",
    "nav.invert_zoom": "Wheel up zooms out instead of in",
    "nav.zoom_to_mouse": "Zoom towards the point under the mouse, not the centre of the view",
    "nav.alt_orbit": "Alt+left drag orbits and Alt+Shift+left drag pans, for mice and pens without a middle button",
    "components.home": "Where outside tools and models are installed (empty = the default folder)",
    "sim.frame_cache_gb": "Most memory cooked frames may use; frames furthest from the playhead go first "
                          "(0 = no limit)",
    "paths.scenes": "Where Open and Save start (empty = your home folder)",
    "paths.renders": "Where viewport images and flipbooks go (empty = your home folder)",
    "paths.autosave": "Where the crash-recovery copy of the scene is kept (empty = the default folder)",
    "paths.logs": "Where the error log is written (empty = the default folder)",
    "save.auto_save": "Keep a crash-recovery copy of the scene, rewritten after every change",
    "save.sim_interval": "While simulating, also refresh the recovery copy this often",
    "save.recover_prompt": "After a crash, offer to bring back the scene from the recovery copy at start",
    "save.versions": "Keep this many older copies (scene.orrun1, scene.orrun2…) each time you save",
    "save.recent_count": "How many scenes the start screen remembers",
    "save.auto_save_prefs": "Save preferences as soon as one changes",
    "system.device": "Where simulations run; a change applies when the simulation next resets",
    "system.threads": "CPU threads for maths libraries and background jobs (0 = all cores)",
    "system.undo_steps": "How many steps Undo can go back",
    "system.undo_memory_mb": "Most memory the undo history may use; the oldest steps go first (0 = no limit)",
}  # fmt: skip


def label(key: str) -> str:
    """The name for an id (falls back to the id itself, which the name test catches)."""
    if key in NAMES:
        return NAMES[key]
    if key.startswith("system.device.cuda"):
        return "GPU " + key.rsplit(".", 1)[-1]  # cuda:0 -> "GPU cuda:0" (devices are found at run time)
    if key.startswith("viewport.matcap."):
        return key.split(".", 2)[2]  # matcap names are their own labels (matcap.py)
    return key


def tip(key: str) -> str:
    return TIPS.get(key, "")
