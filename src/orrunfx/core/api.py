# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API's version and deprecations (docs/UPGRADE_PATH.md, "Promises" 3; PRE_RELEASE 2.4).

The commands in ``core.commands.COMMANDS`` are the API: MCP tools, the app's agent link and scripts all call
them. Within one API major version a command keeps its name and every argument it has (new optional arguments
and new commands are fine: that is a minor bump). A command that is going away is listed in ``DEPRECATED`` for
at least two minor app releases first; its MCP description and the agent skill then say what to use instead.

``tests/agent/test_api_freeze.py`` holds the API to this: it compares the commands with the snapshot in
``tests/data/api/commands.json`` and fails when a command or an argument disappears, or an argument becomes
required, without a major bump. New commands and optional arguments are fine; at each minor bump refresh the
snapshot with ``python tests/agent/test_api_freeze.py --update`` so they are held too.
"""

from __future__ import annotations

API_VERSION = "1.47"  # major.minor; 1.4 adds the animation core and skeleton schema (anim_*, skel_*); 1.0 = the command set frozen for 0.1.0-rc.1; 1.1 adds code mode (run_script...); 1.2 adds set_keyframes_many, set_object_props and get_object_props; 1.3 adds cloth_plan; 1.5 adds NURBS (nurbs_*), sculpt_health, sculpt_remeasure, live cutters (field_cut_*) and bevel editing (field_bevel_at, _edit, _all); 1.6 adds the library (library_*); 1.7 adds sim_report; 1.8 adds weather (create_weather, set_sky_cover, lists); 1.9 lets field_cut_edit raise a cutter and its top; 1.10 adds ready effects (list_effects, create_effect); 1.11 adds the animation tools (pose_*, anim_tween, anim_inbetween, anim_bake, anim_layer, anim_edit_keys, anim_contacts, anim_score, physics_*); 1.12 adds scene files (describe_file, import_scene, export_scene); 1.13 adds force objects (list_force_presets, create_force); 1.14 adds windows (list_windows, create_window, add_to_window, move_in_window, take_from_window); 1.15 adds cameras (create_camera, use_camera, direct_camera, render_takes and the rest of the cameras group); 1.16 adds create_fissure, set_joint, join_nearest and what add_joint and solids can be set to; 1.17 adds plants and maps of the user's own (plants_*, plant_set, plant_shape, plants_wind, own_map_*, land_draw); 1.18 adds taps and drains (list_tap_presets, create_tap, water_from_model); 1.19 adds terrain_follow_view and terrain_build's fine, at, follow_camera and follow_view; 1.20 adds whole objects (list_objects, add_shape, place_object, combine_objects and the rest of the objects group) and set_fabric; 1.21 adds people (new_person, character_hair, character_motion, character_look_at, character_say, face_*); 1.22 adds animate_move and the night sky (add_moon, set_moon, remove_moon, set_sky_time); 1.23 adds skins (character_skin, set_character_skin, list_peoples, apply_people, save_people); 1.24 adds stories (story_*); 1.25 adds library_fetch and ready-made models (library_place of prop:...); 1.26 adds stop_moving; 1.27 adds poses and directions (list_character_poses, character_pose, character_walk_to, character_turn_to, character_sit_on, character_stand_up) and what character_motion can be told; 1.28 adds ready outfits, beards and ages (character_outfit, character_facial_hair, change_person, list_outfits, list_ages); 1.29 adds several objects at once, attaching and groups (attach_object, group_objects, transform_objects...); 1.30 adds animate_objects; 1.31 adds join_objects and rig_set_keys; 1.32 adds import_body's bump, micro_bump and skin_roughness; 1.33 adds villages, buildings and ruins (village_*, building_add, building_change); 1.34 adds modifiers on every channel (anim_set_channel), the clean-up commands (anim_smooth, anim_decimate, anim_fix_flips, anim_clean_up...), look at and follow path for any object (add_constraint...) and sounds on the timeline; 1.35 adds terrain_lay, pour_from_model, smoke_from_model, crack_along, effect_at_hits, find_hits and create_pyro's aim, blast and trails; 1.36 adds matching a camera to a photo and laying what is traced in it on the land (photo_*); 1.37 adds placing things (settle_objects, drop_copies, add_reference_pictures, hang_cable, hang_on_cable); 1.38 adds blockers, light portals and what set_light can put on a lamp (add_blocker, set_blocker, remove_blocker, add_portals); 1.39 adds defaults, presets of the user's own (reset_params, list_, save_, apply_ and delete_setting_preset) and saved views (list_views, save_view, rename_view, remove_view); 1.40 adds vehicles (vehicle_*) and rig parts (rig_part_*); 1.41 adds feathers (add_feathers, add_wing) and lets groom_stroke paint a Feather Paint node; 1.44 adds plate armor (list_armors, character_armor, armor_to_objects); 1.45 replaces the object kind "fluid_block" with "liquid_body" (water, and molten metal that cools and hardens); 1.46 adds sewn outfits on people (dress's character, fit_outfit, list_worn, take_off_outfit) and body guides of your own (add_body_guide, remove_body_guide, list_body_guides), set_cloth_finish, set_garment_trim, buttons and zippers that open (list_closures, set_closure) and outfit files (save_outfit, load_outfit); 1.47 takes out the char_* commands that worked on character files outside the scene (owner 2026-12-25: building bodies by hand, family trees, painting and modeling on splats, fitting splats to pictures)

# command -> {"since": app version it was deprecated in, "use": what replaces it, "removed_in": app version}
DEPRECATED: dict[str, dict[str, str]] = {
    # FR8: Orrun Render renders hair as strands; .usda/.usdc paths forward to export_hair, .npz is refused
    "export_hair_splats": {"since": "0.1.0-rc.1", "use": "export_hair", "removed_in": "0.3.0"},
}


def deprecation_note(name: str) -> str:
    """The line an agent sees in front of a deprecated tool's description ("" when not deprecated)."""
    d = DEPRECATED.get(name)
    if not d:
        return ""
    return (f"DEPRECATED since orrun-fx {d['since']}, removed in {d['removed_in']}: use {d['use']} instead. ")
