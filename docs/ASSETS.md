# Assets

An asset is a network of nodes packaged as one reusable node with its own parameters, like a Houdini
Digital Asset. Use it to share a setup between shots and people, or to tidy a big network.

The [Library](LIBRARY.md) lists node assets beside everything else you can reuse.

## In the app

- Select nodes in the node editor, open the Add menu (Shift A or right-click) and choose **Package as an
  asset…**. Give it a name. The nodes are replaced by one asset node, wired the same way: wires coming in
  become its inputs, wires going out its outputs.
- Parameters you changed from their defaults (or keyed) are **promoted**: they show on the asset node, keep
  their keyframes and expressions, and drive the nodes inside. Everything else is frozen inside.
- The asset appears under **Assets** in the Add menu, and is saved to the asset library
  (`%LOCALAPPDATA%\orrun-fx\assets` on Windows, `~/.local/share/orrun-fx/assets` on Linux, or
  `ORRUNFX_ASSET_DIR`) as `<name>-v<version>.orrunasset`.
- **Unpack Asset** puts the inner nodes back, with the asset node's values on them. Edit, then package again
  under the same name: that saves **version 2**. Asset nodes made from version 1 keep version 1 (an amber `v1`
  badge and an Upgrade button), so finished shots never change by surprise. Upgrading keeps promoted values
  whose names match.

## Look inside and edit in place (node networks N3)

- **Enter** (or a double-click) on an asset node shows the network inside it, read only, with this node's
  promoted values in place. The path bar says `… › Rock scatter v2 · read only`; **U** goes back up.
- **E** (or **Edit in place** in the path bar, or **Edit Asset in Place** in the Add menu) opens it to change:
  the node becomes a subnet with the same name, wires and promoted settings, and the Graph stays inside it.
  Edit freely; the path bar then offers **Save as v3** and **Put back**.
- **Save as v3** packages the subnet as the asset's next version and this node uses it (also written to the
  library). Every other node of the asset keeps its version, so other shots do not change. **Put back**
  restores the node exactly as it was. Inputs and outputs come from the wires crossing the subnet's edge, as
  when an asset is first made.
- Agents: `look_inside_asset(node)`, `edit_asset(node)`, `finish_asset_edit(net, save=True, library=True)`.

## What can go inside

Geometry, attribute, modify and other asset nodes. Objects (they are named per scene), solvers and the Output
stay in the scene. Animation inside an asset is kept: the asset recooks per frame.

## Files and scenes

The definition is plain JSON (`format: "orrun-asset"`): label, help, version, the inner nodes and wires,
inputs, outputs and promoted parameters. Every scene that uses an asset stores its definition too, so a
scene opens anywhere, with or without the library. Loading the same name and version with different contents
is refused: changes are always a new version.

## For agents and scripts

`create_asset(nodes, name, label, help, promote, save)`, `explode_asset(node)`, `list_assets()`,
`describe_asset(type)`, `install_asset(path)`, `save_asset(type, path)`. `promote` takes `"node.param"` or
`{"param": "node.param", "name": "...", "label": "..."}`.
