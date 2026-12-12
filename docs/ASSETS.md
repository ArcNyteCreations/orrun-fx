# Assets

An asset is a network of nodes packaged as one reusable node with its own parameters, like a Houdini
Digital Asset. Use it to share a setup between shots and people, or to tidy a big network.

## In the app

- Select nodes in the node editor, open the Add menu (Shift A or right-click) and choose **Package as an
  asset…**. Give it a name. The nodes are replaced by one asset node, wired the same way: wires coming in
  become its inputs, wires going out its outputs.
- Parameters you changed from their defaults (or keyed) are **promoted**: they show on the asset node, keep
  their keyframes and expressions, and drive the nodes inside. Everything else is frozen inside.
- The asset appears under **Assets** in the Add menu, and is saved to the asset library
  (`%LOCALAPPDATA%\orrun-fx\assets` on Windows, `~/.local/share/orrun-fx/assets` on Linux, or
  `ORRUNFX_ASSET_DIR`) as `<name>-v<version>.orrunasset`.
- **Unpack asset** puts the inner nodes back, with the asset node's values on them. Edit, then package again
  under the same name: that saves **version 2**. Asset nodes made from version 1 keep version 1 (an amber `v1`
  badge and an Upgrade button), so finished shots never change by surprise. Upgrading keeps promoted values
  whose names match.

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
