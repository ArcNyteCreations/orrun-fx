"""The one hotkey map for the whole app (docs/DESIGN_SYSTEM.md, "Hotkeys").

Every shortcut in Orrastra is listed here, live or planned, with the editor it works in and what Blender and
Houdini use for the same job. Threads that add an editor add its keys here first; tests/app/test_keymap.py
fails on a clash, on a live MainWindow shortcut missing from this table, and on a planned key taken by
something else. Plain data: no Qt, so docs and tests read it without a display.

Precedence is Blender's: the editor under the mouse first (``viewport.sculpt`` before ``viewport`` before
``window``), so an editor may reuse a window key on purpose. ``shadow`` marks those reuses: the editor key
wins there and the window key still works everywhere else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# editor contexts, most general first; a dotted name refines its parent (viewport.sculpt is inside viewport)
CONTEXTS = (
    "window", "viewport", "viewport.model", "viewport.edit", "viewport.parts", "viewport.rig", "viewport.sculpt", "viewport.pose", "viewport.paint", "viewport.groom", "viewport.cloth",
    "node_editor", "scene_map", "timeline", "graph_editor", "pattern", "spreadsheet", "outliner", "palette",
)  # fmt: skip


@dataclass(frozen=True)
class Key:
    context: str
    keys: str  # Qt's portable text, e.g. "Ctrl+Shift+Z"; several alternatives are separate rows
    action: str  # what the user sees in menus and tooltips (Title Case)
    blender: str = ""  # Blender 5.3's key for the same job ("" = none, "=" = the same)
    houdini: str = ""  # Houdini 22's key for the same job
    status: str = "live"  # live | planned
    owner: str = "UI"  # the thread that builds it
    shadow: bool = False  # deliberately reuses a parent context's key (the editor's meaning wins there)


K = Key
KEYMAP: tuple[Key, ...] = (
    # -- window: works everywhere unless the editor under the mouse uses the key --------------------------------
    K("window", "Ctrl+N", "New Scene", "="),
    K("window", "Ctrl+Shift+N", "New Character…", "", "", owner="Workspaces"),
    K("window", "Ctrl+O", "Open Scene…", "=", "Ctrl+O"),
    K("window", "Ctrl+S", "Save Scene", "=", "Ctrl+S"),
    K("window", "Ctrl+Shift+S", "Save Scene As…", "=", "Ctrl+Shift+S"),
    K("window", "Ctrl+Q", "Quit", "="),
    K("window", "Ctrl+Z", "Undo", "=", "Ctrl+Z"),
    K("window", "Ctrl+Shift+Z", "Redo", "=", "Ctrl+Shift+Z"),
    K("window", "Ctrl+Y", "Redo", "", "Ctrl+Y"),
    K("window", "Ctrl+K", "Search…", "F3", "Tab (network)"),
    K("window", "F3", "Search…", "="),
    K("window", "F6", "Next Area", "Ctrl+Tab (cycle areas)"),
    K("window", "Shift+F6", "Previous Area", "Ctrl+Shift+Tab (cycle areas)"),
    K("window", "F10", "Menus", "F10 (menu bar, Windows)"),
    K("window", "Ctrl+Alt+Z", "Undo History…", "="),
    K("window", "F9", "Adjust Last Operation", "=", status="planned"),
    K("window", "Space", "Play / Pause", "="),
    K("window", ".", "Next Frame", "Right", "Right"),
    K("window", ",", "Previous Frame", "Left", "Left"),
    K("window", "Shift+Left", "Jump to Start", "=", "Shift+Left"),
    K("window", "Shift+Right", "Jump to End", "=", "Shift+Right"),
    K("window", "Home", "Frame All", "=", "Space+A"),
    K("window", "Shift+Home", "Reset Simulation", "", ""),
    K("window", "Esc", "Escape", "=", "Esc"),
    K("window", "M", "Add Marker", "="),
    K("window", "Ctrl+M", "Scene Map", "", "", owner="Scene map"),
    K("window", "Ctrl+Shift+L", "Library", "", "", owner="Library"),
    K("window", "Shift+M", "Minimap", "", "", owner="Scene map"),
    K("window", "L", "Loop Playback", ""),
    K("window", "Ctrl+Space", "Toggle Maximize Area", "=", "Ctrl+B"),
    K("window", "Z", "Viewport Shading…", "="),
    K("window", "W", "Select Tool", "="),
    K("window", "G", "Move Tool", "=", "T"),
    K("window", "Shift+A", "Add Box Tool", "Shift+A (Add menu)"),
    K("window", "X", "Delete", "="),
    K("window", "Del", "Delete", "=", "Del"),
    K("window", "Ctrl+I", "Import Character…", "", "", owner="Workspaces"),
    K("window", "Ctrl+PgDown", "Next Workspace", "=", ""),
    K("window", "Ctrl+PgUp", "Previous Workspace", "=", ""),
    K("window", "H", "Hide Selected", "="),
    K("window", "Alt+H", "Show Hidden Objects", "="),
    K("window", "Alt+A", "Select None", "="),
    K("window", "Ctrl+`", "Show Handles", "Ctrl+` (Show Gizmos)", "Enter (Show Handles)", owner="Houdini core"),
    K("window", "]", "Next Handle", "", "", owner="Houdini core"),
    K("window", "[", "Previous Handle", "", "", owner="Houdini core"),
    K("window", "F11", "View Render", "="),
    K("window", "F12", "Render Image", "=", "Ctrl+F12"),
    K("window", "Ctrl+F12", "Render Animation", "="),
    K("window", "Ctrl+1", "Layout Workspace"),
    K("window", "Ctrl+2", "Character Workspace", owner="Workspaces"),
    K("window", "Ctrl+3", "Poly Workspace", owner="Workspaces"),
    K("window", "Ctrl+5", "FX Workspace"),
    K("window", "Ctrl+6", "Review Workspace"),
    K("window", "Ctrl+7", "Cloth Workspace", owner="Cloth"),
    K("window", "Ctrl+8", "Animate Workspace", owner="Animate"),
    K("window", "Ctrl+9", "Groom Workspace", owner="Groom"),
    K("window", "Ctrl+,", "Preferences…", "Ctrl+,"),
    K("window", "F1", "Help for This", "=", "F1"),
    # -- the 3D viewport --------------------------------------------------------------------------------------
    K("viewport", "F", "Frame Selected", "Numpad .", "F"),
    K("window", "Num+.", "Frame Selected", "="),
    K("window", "Num+/", "Local View", "="),
    K("window", "Num+1", "Front View", "="),
    K("window", "Ctrl+Num+1", "Back View", "="),
    K("window", "Num+3", "Right View", "="),
    K("window", "Ctrl+Num+3", "Left View", "="),
    K("window", "Num+5", "Perspective/Orthographic", "="),
    K("window", "Num+7", "Top View", "="),
    K("window", "Ctrl+Num+7", "Bottom View", "="),
    # the same number pad keys with Num Lock off
    *[K("window", keys, word, "=") for keys, word in (
        ("Num+End", "Front View"), ("Ctrl+Num+End", "Back View"), ("Num+PgDown", "Right View"), ("Ctrl+Num+PgDown", "Left View"), ("Num+Home", "Top View"),
        ("Ctrl+Num+Home", "Bottom View"), ("Num+Del", "Frame Selected"), ("Num+Clear", "Perspective/Orthographic"))],
    K("viewport", "Right-click", "Object Menu (Add Menu on nothing)", "="),
    K("viewport", "Alt+G", "Clear Location", "="),
    K("viewport", "Ctrl+A", "Apply…", "="),
    K("viewport", "Shift+S", "Snap…", "="),
    K("viewport", "Alt+R", "Clear Rotation", "="),
    K("viewport", "Alt+S", "Clear Scale", "="),
    K("viewport", "Shift+H", "Hide Unselected", "="),
    K("viewport", "R", "Rotate", "=", "R"),
    K("viewport", "S", "Scale", "=", "E"),
    K("viewport", "N", "Sidebar", "="),
    K("viewport", "T", "Toolbar", "="),
    K("window", "Num+0", "Active Camera", "=", owner="Cameras"),
    *[K("window", f"Alt+{i}", f"Go to Saved View {i}") for i in range(1, 10)],
    K("window", "Ctrl+Alt+Num+0", "Align Active Camera to View", "=", owner="Cameras"),
    K("viewport", "Ctrl+Alt+Click", "Focus There (looking through a camera)", "", owner="Cameras"),
    K("window", "Ctrl+Alt+Q", "Toggle Quad View", "="),
    K("viewport", "Shift+D", "Duplicate", "="),
    K("viewport", "I", "Insert Keyframe", "="),
    K("viewport", "Shift+Click", "Select One More", "=", "Shift+Click"),
    K("viewport", "A", "Select All", "=", "N"),
    K("viewport", "B", "Box Select", "="),
    K("viewport", "Shift+G", "Select Grouped…", "="),
    K("viewport", "Ctrl+P", "Parent…", "=", "P (Parent)"),
    K("viewport", "Alt+P", "Clear Parent…", "=", ""),
    K("viewport", "Ctrl+G", "Group…", "="),
    K("viewport", "F2", "Rename Object", "="),
    K("viewport", "Ctrl+J", "Join", "="),
    K("viewport", "Tab", "Edit Mode", "=", owner="Modeling"),
    K("viewport", "Ctrl+Tab", "Mode Pie", "=", owner="Modeling"),
    K("viewport", "Q", "Quick Favorites", "=", status="planned"),
    # model: Blender's subdivision levels win over the workspace keys while the mouse is in the viewport
    K("viewport.model", "Ctrl+1", "Subdivision Level 1", "=", status="planned", owner="Modeling", shadow=True),
    K("viewport.model", "Ctrl+2", "Subdivision Level 2", "=", status="planned", owner="Modeling", shadow=True),
    K("viewport.model", "Ctrl+3", "Subdivision Level 3", "=", status="planned", owner="Modeling", shadow=True),
    K("viewport.model", "E", "Extrude", "=", status="planned", owner="Modeling"),
    K("viewport.model", "Ctrl+R", "Loop Cut", "=", status="planned", owner="Modeling"),
    K("viewport.model", "Ctrl+B", "Bevel", "=", status="planned", owner="Modeling"),
    K("viewport.model", "K", "Knife", "=", status="planned", owner="Modeling"),
    K("viewport.model", "C", "Bevel Profile: Round / Chamfer (Bevel tools)", "", "", owner="Modeling"),
    K("viewport.model", "L", "Pull a Cutter Back Up (Draw Cut)", "", "", owner="Modeling", shadow=True),
    K("viewport.model", "Y", "Take a Cutter's Outline as the Custom Shape (Draw Cut)", "", "", owner="Modeling"),
    # Edit mode on fields (M1): its keys win over Object mode's while Edit mode is on
    K("viewport.edit", "Tab", "Object Mode", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "1", "Vertex Select", "=", "1", owner="Modeling"),
    K("viewport.edit", "2", "Edge Select", "=", "2", owner="Modeling"),
    K("viewport.edit", "3", "Face Select", "=", "3", owner="Modeling"),
    K("viewport.edit", "4", "Part Select", "", "4 (primitive)", owner="Modeling"),
    K("viewport.edit", "G", "Move", "=", "T", owner="Modeling", shadow=True),
    K("viewport.edit", "G, G", "Edge Slide", "=", "", owner="Modeling"),
    K("viewport.edit", "R", "Rotate", "=", "R", owner="Modeling"),
    K("viewport.edit", "S", "Scale", "=", "E", owner="Modeling"),
    K("viewport.edit", "X / Y / Z", "Constrain to Axis (while moving)", "=", "", owner="Modeling"),
    K("viewport.edit", "E", "Extrude", "=", "", owner="Modeling"),
    K("viewport.edit", "I", "Inset", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "I, O", "Outset (outwards instead)", "=", "", owner="Modeling"),
    K("viewport.edit", "Ctrl+B", "Bevel", "=", "", owner="Modeling"),
    K("viewport.edit", "Ctrl+R", "Loop Cut", "=", "", owner="Modeling"),
    K("viewport.edit", "V", "Rip", "=", "", owner="Modeling"),
    K("viewport.edit", "F", "Grid Fill", "Ctrl+F (Grid Fill)", "", owner="Modeling", shadow=True),
    K("viewport.edit", "X", "Delete Part (Dissolve on a Cage)", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Del", "Delete Part", "X", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Ctrl+X", "Dissolve", "=", "", owner="Modeling"),
    K("viewport.edit", "K", "Knife", "=", "", owner="Modeling"),
    K("viewport.edit", "M", "Merge Pie", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Ctrl+E", "Edge Pie (Bridge, Slide, Crease, Dissolve)", "=", "", owner="Modeling"),
    K("viewport.edit", "Shift+E", "Crease", "=", "", owner="Modeling"),
    K("viewport.edit", "Alt+E", "Extrude Pie (Extrude, Spin, Convert to Cage)", "=", "", owner="Modeling"),
    K("viewport.edit", "O", "Proportional Editing", "=", "", owner="Modeling"),
    K("viewport.edit", "Shift+O", "Proportional Falloff", "=", "", owner="Modeling"),
    K("viewport.edit", "Wheel / Page Up / Page Down", "Proportional Size (while moving)", "=", "", owner="Modeling"),
    K("viewport.edit", "A", "Select All", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Alt+A", "Select None", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Alt+Click", "Select Loop", "=", "", owner="Modeling"),
    K("viewport.edit", "Ctrl+Alt+Click", "Select Ring", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Ctrl+=", "Grow Selection", "Ctrl+Numpad +", "", owner="Modeling"),
    K("viewport.edit", "Ctrl+-", "Shrink Selection", "Ctrl+Numpad -", "", owner="Modeling"),
    K("viewport.edit", "Shift+G", "Select Similar…", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "L", "Select Linked Under Mouse", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Ctrl+L", "Select Linked", "=", "", owner="Modeling"),
    K("viewport.edit", "B", "Box Select", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "C", "Paint Select", "C (circle select)", "", owner="Modeling"),
    K("viewport.edit", "W", "Cycle Drag Select (Box, Lasso, Paint)", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "H", "Hide Selected", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Shift+H", "Hide Unselected", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Alt+H", "Unhide All", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Alt+Z", "X-Ray", "=", "", owner="Modeling"),
    K("viewport.edit", "Shift+S", "Snap Pie", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", ".", "Pivot Pie", "=", "", owner="Modeling", shadow=True),
    K("viewport.edit", "Ctrl+Wheel", "Paint Select Size", "", "", owner="Modeling"),
    # Parts mode: building with panels, bolts, ribs and hinges (docs/plans/parts-tab.md)
    K("viewport.parts", "Tab", "Object Mode", "=", "", owner="Modeling", shadow=True),
    K("viewport.parts", "P", "Panel Tool", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "K", "Split Tool", "K (Knife)", "", owner="Modeling", shadow=True),
    K("viewport.parts", "F", "Bolt Tool (Shift+Click: All Round)", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "R", "Rib Tool; Turn a Cut Square", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "H", "Hinge Tool", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "C", "Fit Check", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "T", "Pull Off Tool", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "M", "Ruler Tool", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "S", "Select Tool", "W", "", owner="Modeling", shadow=True),
    K("viewport.parts", "A", "Pick All / Nothing", "=", "", owner="Modeling", shadow=True),
    K("viewport.parts", "X", "Delete Parts", "=", "", owner="Modeling", shadow=True),
    K("viewport.parts", "Del", "Delete Parts", "X", "", owner="Modeling", shadow=True),
    K("viewport.parts", "[", "Turn the Next Panel or Cut Back 15°", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "]", "Turn the Next Panel or Cut 15°", "", "", owner="Modeling", shadow=True),
    K("viewport.parts", "Esc", "Cancel / Pick Nothing", "=", "", owner="Modeling", shadow=True),
    K("viewport.parts", "0-9", "Type a Size While Drawing", "=", "", owner="Modeling", shadow=True),
    # Rig mode (R1): joints on a field model's parts, posed in the viewport (Pose keys as in Blender)
    K("viewport.rig", "Tab", "Object Mode", "=", "", owner="Rigging", shadow=True),
    K("viewport.rig", "Click", "Pick Part (Shift adds) or Joint", "=", "", owner="Rigging"),
    K("viewport.rig", "B", "Bind Parts Into a Body", "Ctrl+P (Parent)", "", owner="Rigging", shadow=True),
    K("viewport.rig", "J", "Add Joint at a Pin, Seam or Face", "", "", owner="Rigging"),
    K("viewport.rig", "Drag Needle", "Pose the Joint (Shift fine)", "R (Pose mode)", "", owner="Rigging"),
    K("viewport.rig", "I", "Key the Joint (or All)", "=", "K", owner="Rigging", shadow=True),
    K("viewport.rig", "Alt+R", "Clear Rotation", "=", "", owner="Rigging"),
    K("viewport.rig", "Alt+G", "Clear Location", "=", "", owner="Rigging"),
    K("viewport.rig", "P", "Kinematic / Physical", "", "", owner="Rigging"),
    K("viewport.rig", "X", "Remove the Joint", "=", "", owner="Rigging", shadow=True),
    K("viewport.rig", "Del", "Remove the Joint", "X", "", owner="Rigging", shadow=True),
    K("viewport.rig", "L", "Show / Hide Part Tags", "", "", owner="Rigging", shadow=True),
    K("viewport.rig", "Esc", "Cancel / Pick Nothing", "=", "", owner="Rigging", shadow=True),
    # R2b soft weights (Rig mode's Weights sub-tool, on soft parts)
    K("viewport.rig", "Shift+Click", "Make a Part Soft or Hard (Weights)", "", "", owner="Rigging", shadow=True),
    K("viewport.rig", "Drag", "Paint the Bone's Weight (Ctrl Down, Alt Blur)", "=", "", owner="Rigging"),
    K("viewport.rig", "K", "Lock the Bone's Weights", "", "", owner="Rigging"),
    K("viewport.rig", "S", "Smooth the Weight Map", "", "", owner="Rigging", shadow=True),
    K("viewport.rig", "D", "Linear Blend / Dual Quaternion", "", "", owner="Rigging", shadow=True),
    K("viewport.rig", "[", "Smaller Weight Brush", "", "", owner="Rigging", shadow=True),
    K("viewport.rig", "]", "Bigger Weight Brush", "", "", owner="Rigging", shadow=True),
    # Sculpt mode (M3): its keys win while Sculpt mode is on (docs/SCULPT_MODE.md)
    K("viewport.sculpt", "Tab", "Object Mode", "Ctrl+Tab (mode pie)", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "F", "Brush Radius", "=", owner="Modeling", shadow=True),
    K("viewport.sculpt", "Shift+F", "Brush Strength", "=", owner="Modeling"),
    K("viewport.sculpt", "Ctrl+F", "Brush Angle", "=", status="planned", owner="Modeling"),
    K("viewport.sculpt", "Shift+Space", "Brush Pie", "=", owner="Modeling"),
    K("viewport.sculpt", "M", "Mask Brush", "A (mask pie)", owner="Modeling", shadow=True),
    K("viewport.sculpt", "X", "Mirror X On / Off", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "N", "New Sculpt Layer", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "1", "Tissue: Bone", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "2", "Tissue: Muscle", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "3", "Tissue: Fat", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "4", "Tissue: Skin", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "5", "Tissue: Detail", "", "", owner="Modeling", shadow=True),
    K("viewport.sculpt", "Ctrl+Drag", "Invert the Brush", "=", "", owner="Modeling"),
    K("viewport.sculpt", "Shift+Drag", "Smooth", "=", "", owner="Modeling"),
    K("viewport.sculpt", "D", "Dyntopo / Remesh", "Ctrl+D", status="planned", owner="Modeling"),
    K("viewport.pose", "I", "Insert Keyframe", "=", "K (Houdini: key)", status="planned", owner="Animation"),
    K("viewport.pose", "Alt+I", "Delete Keyframe", "=", status="planned", owner="Animation"),
    K("viewport.pose", "Alt+R", "Clear Rotation", "=", status="planned", owner="Animation"),
    K("viewport.pose", "Alt+G", "Clear Location", "=", status="planned", owner="Animation"),
    K("viewport.pose", "Ctrl+C", "Copy Pose", "=", status="planned", owner="Animation"),
    K("viewport.pose", "Ctrl+V", "Paste Pose", "=", status="planned", owner="Animation"),
    K("viewport.pose", "Ctrl+Shift+V", "Paste Pose Mirrored", "=", status="planned", owner="Animation"),
    K("viewport.paint", "F", "Brush Radius", "=", status="planned", owner="Paint", shadow=True),
    K("viewport.paint", "Shift+F", "Brush Strength", "=", status="planned", owner="Paint"),
    K("viewport.paint", "S", "Sample Color", "=", status="planned", owner="Paint", shadow=True),
    K("viewport.paint", "[", "Smaller Brush", "", status="planned", owner="Paint", shadow=True),
    K("viewport.paint", "]", "Bigger Brush", "", status="planned", owner="Paint", shadow=True),
    K("viewport.groom", "F", "Brush Radius", "=", owner="Groom", shadow=True),
    K("viewport.groom", "Shift+F", "Brush Strength", "=", owner="Groom"),
    K("viewport.groom", "Ctrl+LMB", "Invert Brush (hold while stroking)", "=", owner="Groom"),
    K("viewport.groom", "Shift+LMB", "Smooth (hold while stroking)", "=", owner="Groom"),
    K("viewport.groom", "Esc", "Cancel Stroke", "", owner="Groom", shadow=True),
    K("viewport.groom", "RMB", "Cancel Stroke", "", owner="Groom"),
    K("viewport.groom", "C", "Comb", "", status="planned", owner="Groom"),
    # cloth: in the Cloth workspace, or while a 3D cloth tool is on (the keys are cloth.tools CLOTH_TOOLS shortcuts)
    K("viewport.cloth", "D", "Drag Cloth Tool", "", "", owner="Cloth"),
    K("viewport.cloth", "P", "Pin Tool", "", "", owner="Cloth"),
    K("viewport.cloth", "C", "Pinch Brush", "", "", owner="Cloth"),
    K("viewport.cloth", "T", "Tack Tool", "", "", owner="Cloth", shadow=True),
    K("viewport.cloth", "U", "Seam Rip Tool", "", "", owner="Cloth"),
    K("viewport.cloth", "K", "Fold Line Tool", "", "", owner="Cloth"),
    K("viewport.cloth", "Esc", "Cancel Drag, Stroke or First Click", "", owner="Cloth", shadow=True),
    K("viewport.cloth", "RMB", "Cancel Drag or Stroke", "", owner="Cloth"),
    # -- node network (Houdini's keys: this is the Houdini half of the app) ------------------------------------
    K("node_editor", "Tab", "Add Node…", "Shift+A", "Tab", shadow=True),
    K("node_editor", "Shift+A", "Add Node…", "=", "Tab", shadow=True),
    K("node_editor", "F", "Frame All", "Home", "H", shadow=True),
    K("node_editor", "Home", "Frame All", "=", "H", shadow=True),
    K("node_editor", "H", "Frame All", "Home", "=", shadow=True),
    K("node_editor", "A", "Frame All", "Home", "H"),
    K("node_editor", "Q", "Bypass Flag", "M (mute)", "Q (bypass)", shadow=True),
    K("node_editor", "W", "Template Flag", "", "W (template)", shadow=True),
    K("node_editor", "R", "Display Flag", "", "R (display)", shadow=True),
    # node networks N2: editing speed
    K("node_editor", "Ctrl+C", "Copy Nodes", "=", "=", owner="Node networks"),
    K("node_editor", "Ctrl+X", "Cut Nodes", "", "=", owner="Node networks"),
    K("node_editor", "Ctrl+V", "Paste Nodes", "=", "=", owner="Node networks"),
    K("node_editor", "Shift+D", "Duplicate Nodes", "=", "Alt+drag", shadow=True, owner="Node networks"),
    K("node_editor", "Shift+O", "Network Box", "Ctrl+J (frame)", "Shift+O", owner="Node networks"),
    K("node_editor", "Shift+P", "Sticky Note", "", "Shift+P", owner="Node networks"),
    K("node_editor", "Ctrl+F", "Find Node…", "=", "=", owner="Node networks"),
    K("node_editor", "L", "Arrange Nodes", "", "=", shadow=True, owner="Node networks"),
    K("node_editor", "Shift+S", "Swap Node…", "Shift+S (Node Wrangler)", "", owner="Node networks"),
    K("node_editor", "Ctrl+G", "Make Subnet", "=", "Shift+C", owner="Node networks"),
    K("node_editor", "Shift+C", "Make Subnet", "Ctrl+G", "=", owner="Node networks"),
    K("node_editor", "U", "Up a Level", "Tab (exit group)", "U", owner="Node networks"),
    K("node_editor", "Return", "Into Subnet or Asset", "Tab (enter group)", "I / Enter", owner="Node networks"),
    K("node_editor", "I", "Info Card (hold)", "", "Middle-click (info)", owner="Node networks"),
    K("node_editor", "P", "Node Preview", "", "", owner="Node networks"),
    K("node_editor", "E", "Edit Asset in Place", "", "Allow Editing of Contents", owner="Node networks"),
    K("node_editor", "F1", "Node Help Card", "", "F1 (help)", owner="Node networks", shadow=True),
    K("node_editor", "Ctrl+Space", "Graph Full View", "Ctrl+Space", "Ctrl+B", owner="Node networks", shadow=True),
    # -- timeline and curves -----------------------------------------------------------------------------------
    K("graph_editor", "F", "Frame All", "Home", "F", shadow=True),
    K("graph_editor", "Home", "Frame All", "=", "H", shadow=True),
    K("graph_editor", "N", "Normalise", "Ctrl+N (normalize toggle)", "", shadow=True),
    K("graph_editor", "X", "Delete Key", "=", "Del", shadow=True),
    K("graph_editor", "Del", "Delete Key", "=", "Del", shadow=True),
    # the Dope Sheet under the timeline ruler (A7): a selected pose key
    K("timeline", "X", "Delete Pose Key", "=", "Del", shadow=True),
    K("timeline", "Del", "Delete Pose Key", "=", "Del", shadow=True),
    K("graph_editor", "T", "Interpolation…", "=", "", status="planned", owner="Animation"),
    K("graph_editor", "V", "Handle Type…", "=", "", status="planned", owner="Animation"),
    # -- the 2D pattern window (Marvelous Designer artists know these jobs, Blender keys for them) ------------
    K("pattern", "Home", "Frame All", "=", "", shadow=True),
    K("pattern", "F", "Frame All", "Home", "", shadow=True),
    K("pattern", "Shift+F", "Flip Seam", "", "", owner="Cloth"),
    K("pattern", "B", "Fastener Tool", "", "", owner="Cloth"),
    K("pattern", "X", "Delete", "=", "", owner="Cloth", shadow=True),
    K("pattern", "Del", "Delete", "=", "", owner="Cloth", shadow=True),
    K("pattern", "Backspace", "Delete", "", "", owner="Cloth"),
    K("pattern", "Return", "Finish Shape", "=", "", owner="Cloth"),
    K("pattern", "Esc", "Cancel Shape", "=", "", owner="Cloth", shadow=True),
    # -- the scene map (Map drawer and minimap; docs/plans/scene-map.md) ----------------------------------------
    K("scene_map", "F", "Fly To", "", "", owner="Scene map"),
    K("scene_map", "P", "Peek", "", "", owner="Scene map"),
    K("scene_map", "Home", "Fit Map", "", "", owner="Scene map", shadow=True),
    # -- the search palette --------------------------------------------------------------------------------------
    K("palette", "Up", "Previous Result", "="),
    K("palette", "Down", "Next Result", "="),
    K("palette", "Return", "Run Result", "="),
    K("palette", "Esc", "Close", "=", shadow=True),
)

# Known issues the design review found; each has an owner and is checked off by removing it.
REVIEW_NOTES: dict[tuple[str, str], str] = {}


def parents(context: str) -> list[str]:
    """``viewport.sculpt`` -> [viewport.sculpt, viewport, window]: where a key is looked up, in order."""
    parts = context.split(".")
    chain = [".".join(parts[:i]) for i in range(len(parts), 0, -1)]
    return chain + ([] if context == "window" else ["window"])


def lookup(context: str, keys: str) -> Key | None:
    """What a key does with the mouse over ``context`` (Blender's precedence)."""
    for c in parents(context):
        for k in KEYMAP:
            if k.context == c and k.keys == keys:
                return k
    return None


def clashes(keymap: tuple[Key, ...] = KEYMAP) -> list[str]:
    """Two different actions on one key in one context, or an unmarked reuse of a parent's key."""
    out = []
    seen: dict[tuple[str, str], Key] = {}
    for k in keymap:
        prev = seen.get((k.context, k.keys))
        if prev and prev.action != k.action:
            out.append(f"{k.context} {k.keys}: {prev.action!r} and {k.action!r}")
        seen[(k.context, k.keys)] = k
    for k in keymap:
        for c in parents(k.context)[1:]:
            p = seen.get((c, k.keys))
            if p and p.action != k.action and not k.shadow:
                out.append(f"{k.context} {k.keys} ({k.action!r}) hides {c}'s {p.action!r}: mark it shadow=True "
                           "if that is on purpose")
                break
    return out


_GESTURE = re.compile(r"[Cc]lick|Drag|Wheel|LMB|RMB|MMB| / |, ")


def key_text(qt: str) -> str:
    """Qt's words for a pressed key as this table writes them: Enter and Return are one key."""
    return re.sub(r"(^|(?<!Num)\+)Enter$", r"\1Return", qt)


# -- user overrides (Preferences > Keymap): one row's key changed, stored as "context|action|factory keys" -> keys --
def row_id(k: Key) -> str:
    return f"{k.context}|{k.action}|{k.keys}"


def rebindable(k: Key) -> bool:
    """Rows the user can rebind: every live key press. What the mouse does, two presses in a row and the search box's own
    keys stay as they are. The window's keys are QActions; an editor's are turned back into its factory keys by own_keys.py."""
    return k.status == "live" and k.context != "palette" and not _GESTURE.search(k.keys)


def with_overrides(overrides: dict[str, str], keymap: tuple[Key, ...] = KEYMAP) -> tuple[Key, ...]:
    """The keymap with the user's keys in place ("" unbinds a row); unknown or fixed rows are ignored."""
    out = []
    for k in keymap:
        new = overrides.get(row_id(k))
        if new is not None and rebindable(k):
            if not new:
                continue  # unbound
            k = Key(k.context, new, k.action, k.blender, k.houdini, k.status, k.owner, k.shadow)
        out.append(k)
    return tuple(out)


def taken_by(rid: str, overrides: dict[str, str], keymap: tuple[Key, ...] = KEYMAP) -> Key | None:
    """Which other action has the key a set of overrides gives row ``rid``, where both would answer: in the same editor, or one
    of them everywhere. A narrower editor's own key (Edit Mode's R under the view's) is not in the way: it goes first there."""
    keys, me = overrides[rid], next(k for k in keymap if row_id(k) == rid)
    for o in keymap:
        if (keys and overrides.get(row_id(o), o.keys) == keys and o.action != me.action and o.status == "live" and o.context != "palette"
                and (o.context == me.context or "window" in (o.context, me.context))):
            return o
    return None


def override_problems(overrides: dict[str, str], keymap: tuple[Key, ...] = KEYMAP) -> list[str]:
    """Why a set of overrides can't be used: rows that don't exist or can't be rebound, and keys two actions would share."""
    ids = {row_id(k): k for k in keymap}
    bad = [f"{rid}: no such row" if rid not in ids else f"{rid}: this key can't be changed"
           for rid in overrides if rid not in ids or not rebindable(ids[rid])]
    if bad:
        return bad
    return [f"{overrides[rid]} is already {o.action}" for rid in overrides if (o := taken_by(rid, overrides, keymap)) is not None]


def as_markdown(keymap: tuple[Key, ...] = KEYMAP) -> str:
    """The table in docs/DESIGN_SYSTEM.md is generated from this (python -m orrunfx.app.keymap)."""
    rows = ["| Editor | Key | Action | Blender 5.3 | Houdini 22 | Status | Owner |", "|---|---|---|---|---|---|---|"]
    for k in keymap:
        b = k.keys if k.blender == "=" else k.blender
        h = k.keys if k.houdini == "=" else k.houdini
        rows.append(f"| {k.context} | `{k.keys}` | {k.action} | {b} | {h} | {k.status} | {k.owner} |")
    return "\n".join(rows)


if __name__ == "__main__":  # pragma: no cover
    print(as_markdown())
