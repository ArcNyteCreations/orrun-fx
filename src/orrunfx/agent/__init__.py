# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent skill: a guide for any AI agent driving Orrastra, shipped with the app.

The same text is served by the MCP server (resource ``orrunfx://skill``), installed as a
Claude or Hermes skill (``orrunfx-skill install``), and kept current: the reference half is
generated from the command API and the node registry, and tests check the hand-written half
against them.
"""

from __future__ import annotations

import inspect
from importlib import resources

from .. import __version__
from ..character.commands import CHAR_GROUPS

NAME = "orrastra"
OLD_NAME = "orrun-fx"  # the skill's name until 2026-12-26
DESCRIPTION = ("Drive the Orrastra simulation engine through its MCP tools: build scenes from nodes, couple "
               "rigid bodies and fluids, run frames and read results. Use when working with Orrastra scenes, "
               "nodes or simulations.")

# Tool groups for clients that want to load fewer tools at once (small context windows). This is a loading
# option only: every group together is the full API, and the full API is the default.
GROUPS: dict[str, tuple[str, ...]] = {
    "scene": ("api_info", "new_scene", "list_presets", "describe_presets", "describe_scene", "set_settings", "sim_report", "set_tank",
              "create_object", "delete_object", "get_object", "set_param", "get_param", "translate_object",
              "set_object_props", "get_object_props",
              "set_coupling", "remove_coupling", "describe_params", "save_scene", "load_scene"),
    "nodes": ("describe_node_types", "describe_graph", "graph_status", "profile_graph", "node_cache_info",
              "clear_node_cache", "create_node", "delete_node", "get_node",
              "set_node_param", "connect", "disconnect", "set_node_layout", "set_node_flag", "get_node_status",
              "get_handles", "move_handle", "upgrade_node"),
    "network": ("copy_nodes", "paste_nodes", "delete_nodes", "insert_node", "create_wired_node", "swap_node",
                "set_wire_dots", "set_network_box", "delete_network_box", "set_sticky_note", "delete_sticky_note",
                "move_network_items"),
    "assets": ("create_asset", "explode_asset", "list_assets", "describe_asset", "install_asset", "save_asset",
               "look_inside_asset", "edit_asset", "finish_asset_edit"),
    "library": ("library_search", "library_info", "library_place", "library_save", "library_edit", "library_remove",
                "library_restore", "library_export", "library_import", "library_folders", "library_uses", "library_fetch"),
    "subnets": ("create_subnet", "set_subnet_output", "explode_subnet", "set_subnet", "move_to_subnet", "promote_param", "set_promoted",
                "unpromote_param", "describe_subnet", "node_help", "add_node_example"),
    "zones": ("create_zone", "describe_zone", "bake_node", "clear_node_bake"),
    "geometry": ("describe_geometry", "get_geometry"),
    "animation": ("set_keyframe", "delete_keyframe", "set_keyframes", "set_keyframes_many", "set_expression", "clear_animation",
                  "get_animation", "evaluate_param", "sample_channel"),
    "cloth": ("plan_outfit", "dress", "fit_outfit", "list_worn", "take_off_outfit", "save_outfit", "load_outfit",
              "import_character", "attach", "drag", "detach", "list_materials"),
    "pattern": ("describe_pattern", "add_panel", "remove_panel", "set_panel", "set_fabric", "set_cloth_finish", "set_garment_trim", "list_closures", "set_closure", "duplicate_panel", "transform_panel",
                "move_pattern_points", "set_pattern_point", "insert_pattern_point", "delete_pattern_point",
                "set_edge_curve", "bend_edge", "add_dart", "add_hole", "add_fold", "add_notch", "remove_pattern_item",
                "add_seam", "remove_seam", "flip_seam", "arrangement_points", "arrange_panel", "set_edge_length",
                "add_body_guide", "remove_body_guide", "list_body_guides",
                "list_stitch_styles", "set_seam_stitch", "list_fastener_styles", "add_fastener", "set_fastener",
                "remove_fastener", "add_tack", "remove_tack", "rip_seam", "remove_fray", "pinch", "add_size", "set_size", "remove_size", "place_hardware",
                "pattern_image", "auto_sew", "trace_pattern"),
    "hair": ("groom_stroke", "groom_clear", "export_hair", "add_feathers", "add_wing"),
    "destruction": ("create_fissure", "crack_along", "add_joint", "set_joint", "join_nearest", "remove_joint", "list_joints", "import_sim_ready", "field_to_physical", "field_to_hardware",
                    "destruction_sound"),
    "fields": ("field_shoot", "field_cut", "field_dent", "field_scorch", "field_damage_list", "field_damage_remove",
               "field_damage_from_sim", "field_pull", "field_bevel", "field_slot", "field_loopcut",
               "field_shapes", "field_reorder", "field_draw_cut",
               "field_plug", "field_plugs", "field_repeat", "field_bevel_edge",
               "field_bevel_all", "field_bevel_at", "field_bevel_edit", "field_cut_open", "field_cut_edit",
               "field_cut_live",
               "field_panel_line", "field_torch", "field_melt_report", "field_jet", "field_acid",
               "field_pour", "field_heat_from_sim", "field_harden_from_sim", "field_collider", "field_grow"),
    "parts": ("parts_add", "parts_panel", "parts_split", "parts_bolt", "parts_bolt_ring", "parts_rib", "parts_ribs_behind", "parts_hinge", "parts_open", "parts_lay_over",
              "parts_set", "parts_move", "parts_remove", "parts_mirror", "parts_list", "parts_check", "parts_fix", "parts_ruler"),
    "bricks": ("bricks_from_field", "brick_edit", "brick_stroke", "brick_info", "list_bricks", "remove_bricks"),
    "paint": ("paint_layers", "paint_describe", "paint_shelf", "paint_add_layer", "paint_add_folder", "paint_set_layer",
              "paint_move_layer", "paint_remove_layer", "paint_add_mask", "paint_set_mask", "paint_remove_mask",
              "paint_smart_material", "paint_save_smart", "paint_stroke", "paint_erase", "paint_project_image",
              "paint_fill_image", "paint_text", "paint_material_folder", "paint_detail", "paint_export", "paint_ai_views",
              "paint_ai_texture", "paint_add_filter", "paint_duplicate_layer", "paint_show", "paint_path",
              "paint_set_path", "paint_fill_region", "paint_library_search", "paint_library_add"),
    "compose": ("describe_composition", "add_sublayer", "remove_sublayer", "add_reference", "set_reference",
                "remove_reference", "set_brick_frames", "bake_brick_frames", "export_usd_layers"),
    "edit": ("field_pick", "field_select", "field_features", "field_edit_op", "field_edit_ops", "field_edit_set",
             "field_edit_repair", "field_edit_key", "field_edit_expand", "field_edit_collapse", "field_measure",
             "field_to_cage", "field_cage_import", "field_import", "field_export", "field_import_scan",
             "field_skin_adjust", "field_health"),
    "sculpt": ("sculpt_stroke", "sculpt_layers", "sculpt_layer_add", "sculpt_layer_set", "sculpt_body",
               "sculpt_op", "sculpt_marks", "sculpt_trim", "sculpt_extract", "sculpt_health"),
    "curves": ("curve_new", "curve_edit", "curve_points", "nurbs_new", "nurbs_edit", "nurbs_points"),
    "welding": ("weld_heat_tint",),
    "retopo": ("retopo_new", "retopo_edit", "retopo_export", "uv_seam_add", "uv_seams_clear", "uv_report"),
    "rig": ("rig_add", "rig_body", "rig_parent", "rig_joint", "rig_joint_set", "rig_joint_remove", "rig_snap", "rig_pose_set",
            "rig_key", "rig_set_keys", "rig_clear", "rig_mode", "rig_rocks", "rig_report", "rig_export", "rig_medial", "rig_bone",
            "rig_chain", "rig_bone_remove", "rig_bone_mirror", "rig_bind", "rig_bind_auto", "rig_ik", "rig_ik_fk",
            "rig_soft", "rig_weights", "rig_weight_paint", "rig_weight_transfer", "rig_weight_probe"),
    "rig_parts": ("rig_part_save", "rig_part_list", "rig_part_add"),  # joints saved once, fitted to any model (docs/RIG_MODE.md)
    "vehicles": ("vehicle_add", "vehicle_wheels", "vehicle_suspension", "vehicle_sample", "vehicle_hitch", "vehicle_report"),  # any model on wheels (docs/VEHICLES.md)
    # the one animation core and skeleton schema (docs/plans/rig-foundation.md): channels in frames, keys with
    # handles and easing, extrapolation and modifiers, evaluate at any time, dirty frames per edit
    "anim": ("anim_channels", "anim_evaluate", "anim_set_key", "anim_delete_key", "anim_set_channel", "anim_clean_up",
             "anim_smooth", "anim_decimate", "anim_fix_flips", "anim_bake_channels", "skel_info",
             "skel_export", "pose_drag", "pose_key", "pose_pin", "list_controls", "pose_joint", "pose_hand", "pose_foot",
             "limb_ik", "limb_aim", "bone_constraints", "add_bone_constraint", "set_bone_constraint", "remove_bone_constraint", "skin_weights", "weight_paint", "weight_tool", "list_creatures", "make_creature", "creature_joints", "move_creature_joint", "fit_creature", "import_rigged", "own_motions", "play_own_motion", "list_drivers", "add_driver",
             "set_driver", "remove_driver", "skin_shapes", "add_skin_shape", "key_skin_shape", "remove_skin_shape", "save_body_mesh", "rig_setup", "bone_settings", "set_bone", "list_bone_curves", "add_bone_curve", "pull_bone_curve", "remove_bone_curve", "breathing_at", "character_breathing", "anim_tween", "anim_inbetween", "anim_bake",
             "anim_layer", "anim_edit_keys", "physics_ghost", "physics_accept", "anim_contacts", "anim_score"),
    "run": ("build", "step", "reset", "get_scene_stats", "sim_health"),
    "cache": ("start_recording", "bake", "export_cache"),
    # USD, Alembic, glTF and FBX files of other tools, both ways (docs/INTERCHANGE.md)
    "files": ("describe_file", "import_scene", "export_scene"),
    "gas": ("list_pyro_presets", "create_pyro", "list_weather_presets", "create_weather", "list_sky_covers", "set_sky_cover",
            "export_clouds_vdb", "export_gas_vdb", "export_gas_sequence", "export_baked_gas"),
    "move": ("animate_move", "animate_objects", "stop_moving"),  # from here to there, without keys (docs/MOVE.md)
    "effects": ("list_effects", "create_effect", "effect_at_hits", "find_hits"),  # ready energy effects as nodes (docs/EFFECTS.md)
    "windows": ("list_windows", "create_window", "add_to_window", "move_in_window", "take_from_window"),  # game windows in the scene (docs/WINDOWS.md)
    "forces": ("list_force_presets", "create_force"),  # wind, vortex, magnet (docs/FORCES.md)
    "taps": ("list_tap_presets", "create_tap", "water_from_model", "pour_from_model", "smoke_from_model"),  # taps, hoses, drains, water or sand from a model (docs/LIQUID.md, docs/MPM.md)
    "history": ("undo", "redo", "get_history"),
    "code": ("search_api", "api_docs", "run_script"),  # code mode: find commands, run a script as one undo step
    "images": ("dump_ui", "capture_view", "scene_image", "contact_sheet", "compare_images", "graph_image"),
    "map": ("scene_map", "map_select", "map_fly_to"),  # the scene map: list/plot objects, select, fly the view
    "terrain": ("terrain_info", "terrain_preview", "terrain_build", "terrain_export", "terrain_follow_view", "terrain_lay", "terrain_start", "terrain_draw", "terrain_add", "terrain_remove"),  # the terrain generator
    "villages": ("village_lists", "village_add", "village_set", "village_read", "building_add", "building_change"),  # docs/VILLAGES.md
    "plants": ("plants_list", "plants_add", "life_add", "plant_set", "plant_shape", "plants_wind", "scatter_edit", "own_map_add", "own_maps", "land_draw", "own_map_picture"),  # docs/PLANTS.md
    # settings back to their defaults, presets of the user's own, places to look from
    "settings_and_views": ("reset_params", "list_setting_presets", "save_setting_preset", "apply_setting_preset", "delete_setting_preset",
                           "list_views", "save_view", "rename_view", "remove_view"),
    "render": ("get_render_settings", "set_render_settings", "render_final"),
    # people by age, their hair, a face that acts, gaze, lines with lip sync (docs/PEOPLE.md)
    "people": ("new_person", "list_hairstyles", "character_hair", "character_wrinkles", "list_character_motions", "character_motion",
               "list_character_poses", "character_pose", "character_walk_to", "character_turn_to", "character_sit_on",
               "character_stand_up", "list_face_expressions",
               "face_expression", "face_mouth", "save_face_expression", "delete_face_expression", "face_shapes", "face_blink", "character_face", "character_look_at", "character_say",
               "character_stop_saying", "list_outfits", "character_outfit", "character_facial_hair", "list_ages", "change_person",
               "list_armors", "character_armor", "armor_to_objects"),  # plate armor (docs/ARMOR.md)
    # stones on skin and marble in it: patterns read from pictures, grown or copied onto a body (docs/PATTERNS.md)
    "stone_hides": ("list_patterns", "pattern_info", "pattern_read", "pattern_edit", "pattern_set", "pattern_remove", "character_hide", "hide_stone", "hide_info"),
    # film cameras made of nodes: ready shots, focus, moves, cuts, takes, what the view shows (docs/CAMERAS.md)
    "cameras": ("list_cameras", "list_shots", "create_camera", "use_camera", "aim_camera", "focus_camera", "direct_camera", "cut_to_camera",
                "get_view_settings", "set_view_settings", "render_takes"),
    # match a camera to a photo, trace things in it, lay them on the land (docs/PHOTO.md)
    "photo": ("photo_match", "photo_info", "photo_known", "photo_solve", "photo_outline", "photo_remove_outline", "photo_paint", "photo_picture"),
    "lighting": ("list_light_presets", "apply_light_preset", "get_lighting", "set_lighting", "add_light", "set_light",
                 "remove_light", "add_blocker", "set_blocker", "remove_blocker", "add_portals", "add_moon", "set_moon", "remove_moon", "set_sky_time"),  # ... moons, a real place's sky; presets, lamps, world, sweep (docs/plans/lighting.md)
    # whole objects: add, name, place, copy, key; several at once; attach to another object or a hand; groups (docs/ATTACH.md)
    "objects": ("list_objects", "add_shape", "add_empty", "rename_object", "show_object", "show_objects", "object_look", "object_collides",
                "activate_object", "object_place", "place_object", "transform_object", "transform_objects", "duplicate_object",
                "duplicate_objects", "remove_object", "remove_objects", "key_object", "key_objects", "clear_transforms", "apply_transforms", "set_origins", "snap_objects", "object_modifiers", "add_modifier", "move_modifier", "duplicate_modifier", "turn_modifier", "remove_modifier", "find_objects", "attach_object",
                "detach_object", "object_attachment", "character_joints", "group_objects", "ungroup_objects", "set_group", "remove_group",
                "list_groups", "combine_objects", "join_objects", "joint_objects",
                # aim at, travel along, trail behind (docs/CONSTRAINTS.md)
                "add_constraint", "set_constraint", "remove_constraint", "object_constraints"),
    # let things fall and settle, drop piles, reference pictures, ropes, cables and chains (docs/PLACING.md)
    "placing": ("settle_objects", "drop_copies", "add_reference_pictures", "hang_cable", "hang_on_cable"),
    # simulated muscle, fat and skin of a character: set-up, feel, test poses (docs/plans/flesh-sim.md)
    "flesh": ("flesh_info", "flesh_setup", "flesh_set", "flesh_part", "flesh_test", "flesh_remove"),
    # matched points on two bodies, their check and moving a region across (docs/plans/match-points.md)
    "match": ("match_start", "match_set_point", "match_remove_point", "match_remove", "match_set_height", "get_match",
              "match_check", "match_transfer"),
    "markers": ("add_marker", "remove_marker", "list_markers"),
    # sounds on the timeline, then what a simulation sounds like (docs/SOUND.md)
    "sound": ("add_sound", "set_sound", "remove_sound", "list_sounds", "list_sound_materials", "object_modes", "render_sound", "panel_modes", "strike_panel", "crumple_sound"),
    "acoustics": ("acoustics_status", "acoustics_fetch_steam_audio", "acoustics_load", "acoustics_export_blend",
                  "acoustics_box", "acoustics_add_box", "acoustics_place", "acoustics_remove",
                  "acoustics_set_material", "acoustics_materials", "acoustics_estimate", "acoustics_bake",
                  "acoustics_convolve"),
    "foley": ("foley_spot", "foley_render", "foley_build_dataset", "foley_train_plan"),
    "voice": ("voice_fx", "voice_clean", "voice_profiles", "voice_lines", "voice_design_reference", "voice_a2f_importer"),
    "assembly": ("assembly_new", "assembly_elements", "assembly_render", "assembly_change", "assembly_edit", "assembly_undo"),
    # shots of any scenes, videos, pictures and titles as one film with sound and subtitles (docs/STORY.md)
    "story": ("story_new", "story_open", "story_save", "story_info", "story_options", "story_add", "story_text", "story_sound", "story_subtitle", "story_read_subtitles",
              "story_set", "story_change", "story_exchange", "story_move", "story_split", "story_duplicate", "story_remove", "story_undo", "story_redo",
              "story_picture", "story_export"),
    # anatomical characters
    **CHAR_GROUPS,
}  # fmt: skip


def guide() -> str:
    return resources.files(__package__).joinpath("guide.md").read_text(encoding="utf-8")


def _signature(method) -> str:
    parts = []
    for p in inspect.signature(method).parameters.values():
        if p.kind is p.VAR_KEYWORD:
            parts.append("params={...}")
        elif p.default is p.empty:
            parts.append(p.name)
        else:
            parts.append(f"{p.name}={p.default!r}")
    return ", ".join(parts)


def reference() -> str:
    """Every tool (by group) and every node type, from the code."""
    from ..core.commands import PRESETS, Engine
    from ..core.nodegraph import NODE_TYPES

    from ..core.api import API_VERSION, DEPRECATED, deprecation_note

    out = ["# Reference", "", f"Generated from Orrastra {__version__}, command API {API_VERSION}.", ""]
    if DEPRECATED:
        out += ["## Deprecated tools", "", "Still work, but stop using them; each is removed in the version named.", ""]
        out += [f"- `{n}`: {deprecation_note(n).strip()}" for n in sorted(DEPRECATED)] + [""]
    out += ["## Tools", ""]
    for group, names in GROUPS.items():
        out += [f"### {group}", ""]
        for n in names:
            m = getattr(Engine, n)
            doc = deprecation_note(n) + " ".join((inspect.getdoc(m) or "").split())
            out.append(f"- `{n}({_signature(m)})`" + (f": {doc}" if doc else ""))
        out.append("")
    out += ["## Node types", ""]
    from ..core import node_help

    for t in list(NODE_TYPES.values()):
        out += node_help.markdown(node_help.card(t.name))  # the editor's help card (F1), same source
        for k, spec in t.params.items():
            lim = f"{_num(spec.min)} to {_num(spec.max)}"
            unit = f" {spec.unit}" if spec.unit else ""
            kind = "x, y, z" if spec.vector else ("whole number" if spec.integer else "number")
            if spec.choices:
                kind, lim, unit = "one of " + ", ".join(spec.choices), "", ""
            elif spec.text:
                kind, lim, unit = "text", "", ""
            elif spec.toggle:
                kind, lim, unit = "true or false", "", ""
            rng = f"{kind}, {lim}{unit}" if lim else kind
            out.append(f"- `{k}` ({rng}, default {_plain(t.defaults[k])}): {spec.label}"
                       + (f". {spec.help}" if spec.help else ""))
        out.append("")
    out += ["## Presets", ""] + [f"- `{k}`: {p.description}" for k, p in PRESETS.items()]
    return "\n".join(out) + "\n"


def _num(v: float) -> str:
    return "any" if abs(v) == float("inf") else f"{v:g}"


def _plain(v):
    return list(v) if isinstance(v, tuple) else v


def code_guide() -> str:
    return resources.files("orrunfx.agent").joinpath("code_mode.md").read_text(encoding="utf-8")


def code_skill_md() -> str:
    """The code-mode skill (orrunfx-mcp --code-mode): how to search the API and write scripts, with recipes.
    No generated reference: search_api and api_docs serve it on demand."""
    head = (f"---\nname: {NAME}-code-mode\ndescription: Drive Orrastra by writing Python scripts against its command "
            "API (search_api, api_docs, run_script). Use when the Orrastra MCP server runs in code mode.\n---\n\n")
    return head + code_guide().rstrip() + "\n"


def playbook_md() -> str:
    """How to use Unified Fields in any scene, with one example built from first curve to damage (``playbook.md``)."""
    from .playbook import markdown

    return markdown()


def skill_md() -> str:
    """The skill as a SKILL.md file (agentskills.io format, read by Claude and Hermes)."""
    head = f"---\nname: {NAME}\ndescription: {DESCRIPTION}\n---\n\n"
    return head + guide().rstrip() + "\n\n" + reference()
