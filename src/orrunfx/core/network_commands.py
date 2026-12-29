"""Engine commands for editing a node network quickly (node networks N2; the graph work is core/network_edit.py).
Each edit is one undo step; boxes, notes and dots are layout only and keep the simulation."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from . import network_edit as NE
from . import nodegraph as G

NETWORK_EDIT_COMMANDS = (
    "copy_nodes", "paste_nodes", "delete_nodes", "insert_node", "create_wired_node", "swap_node", "set_wire_dots",
    "set_network_box", "delete_network_box", "set_sticky_note", "delete_sticky_note", "move_network_items",
)  # fmt: skip
NETWORK_READS = ("copy_nodes",)


def _names(v, what: str) -> list[str]:
    from .commands import CommandError

    if not isinstance(v, list) or not v or not all(isinstance(k, str) for k in v):
        raise CommandError(f"{what} is a list of node names")
    return v


class NetworkEditCommands:
    if TYPE_CHECKING:  # provided by core.commands.Engine
        scene: Any
        _as_one: Any
        field: Any
        geometry: Any
        _delete_nodes_letting_go: Any

        def _edit(self, *a: Any, **k: Any) -> Any: ...

        def get_node(self, *a: Any, **k: Any) -> Any: ...

    def copy_nodes(self, nodes: list) -> dict:
        """The nodes as a clipboard for paste_nodes: their settings, keys and flags, the wires between them and the
        network boxes wholly inside. Plain JSON (the app keeps it on the system clipboard)."""
        from .commands import CommandError

        try:
            return NE.copy_nodes(self.scene.graph, _names(nodes, "nodes"))
        except G.GraphError as e:
            raise CommandError(str(e)) from None

    def paste_nodes(self, clipboard: dict, at: list | None = None, net: str | None = None) -> dict:
        """Add the nodes of a copy_nodes clipboard with their wires and boxes. Taken names get the next number.
        at: where the copy's top-left node lands (graph units; default: next to the original). net: the subnet
        to paste into. Returns {"pasted": {copied name: new name}}. One undo step."""
        got: dict = {}
        self._edit(f"paste {len(clipboard.get('nodes', {})) if isinstance(clipboard, dict) else 0} nodes",
                   lambda g: got.update(NE.paste_nodes(g, clipboard, at, net)))
        return {"pasted": got}

    def delete_nodes(self, nodes: list) -> dict:
        """Delete several nodes and their wires in one undo step."""
        names = _names(nodes, "nodes")
        self._delete_nodes_letting_go(f"delete {len(names)} nodes", lambda g: NE.delete_nodes(g, names))
        return {"deleted": names}

    def insert_node(self, node: str, source: str, output: str, target: str, input: str,
                    pos: list | None = None) -> dict:
        """Put an existing node on the wire source.output -> target.input (what dropping a node on a wire does):
        the wire enters its first input of that type and leaves by its first output of the target's type. pos
        also moves the node there, in the same undo step."""
        from .commands import CommandError

        if pos is not None and (not isinstance(pos, (list, tuple)) or len(pos) != 2 or not all(NE._num(c) for c in pos)):
            raise CommandError("pos is [x, y]")
        made: list = []

        def change(g: G.Graph):
            made.extend(NE.insert_node(g, node, source, output, target, input))
            if pos is not None:
                g.edit_node(node)["pos"] = [float(pos[0]), float(pos[1])]

        self._edit(f"insert {node}", change)
        return {"node": node, "wires": [dict(e) for e in made]}

    def create_wired_node(self, type: str, pos: list | None = None, source: str | None = None,
                          output: str | None = None, target: str | None = None, input: str | None = None,
                          name: str | None = None, show: bool = False) -> dict:
        """Add a node already wired, in one undo step: from source.output into its first input of that type
        and/or from its first matching output into target.input. With both and a wire between them, the new
        node goes on that wire. What a wire dropped on empty space, or the add menu with a node selected, does.
        ``show``: when the source is what the view shows, the new node is shown in its place, if it makes a shape;
        when nothing is shown yet, the new node is. One that can't work before something else is wired into it too is not shown: the answer's
        ``waits`` names that input."""
        from .commands import CommandError

        if (source is None) != (output is None) or (target is None) != (input is None):
            raise CommandError("give source with output, and target with input")
        got: list = []
        was, waits = self.scene.graph.get("display"), None
        with self._as_one(f"add {name or type}"):
            self._edit(f"add {name or type}", lambda g: got.extend(NE.create_wired(g, type, pos, source, output,
                                                                                   target, input, name, show)))
            if was in self.scene.graph["nodes"] and self.scene.graph.get("display") == got[0] and (waits := self._waits_for(got[0])):
                self._edit(f"add {name or type}", lambda g: g.set_flag(was, "display"))  # the object would vanish (judges, 2026-12-28)
        return {"node": self.get_node(got[0]), "wires": [dict(e) for e in got[1]], **({"waits": waits} if waits else {})}

    def _waits_for(self, node: str) -> str | None:
        """The input a new node can't work without, when nothing is wired into it."""
        graph = self.scene.graph
        t = G.type_for(graph["nodes"][node])
        wired = {e["in"] for e in graph["links"] if e["to"] == node}
        if all(s.multi or s.name in wired for s in t.inputs):
            return None
        try:
            if not any(s.type == "field" for s in t.outputs) or self.field(node) is None:  # (a field that fails is None, without the reason)
                self.geometry(node)
        except Exception as e:  # noqa: BLE001 - whatever else is wrong with it shows on the node
            m = re.search(r"wire.* into '(\w+)'", str(e))
            return m.group(1) if m else None
        return None

    def swap_node(self, node: str, type: str) -> dict:
        """Make a node another type in place, keeping its name, position, flags, the settings both types share
        and its wires (same socket name, else the first of the same kind). Returns the wires that had no place."""
        got: dict = {}
        self._edit(f"swap {node} for {type}", lambda g: got.update(NE.swap_node(g, node, type)))
        return {**got, "params": self.get_node(node)["params"]}

    def set_wire_dots(self, source: str, output: str, target: str, input: str, dots: list) -> dict:
        """Reroute dots on a wire: points [x, y] (graph units) it passes through, in order. [] removes them."""
        got: dict = {}
        self._edit("wire dots", lambda g: got.update(NE.set_dots(g, source, output, target, input, dots)))
        return got

    def set_network_box(self, box: str | None = None, title: str | None = None, nodes: list | None = None,
                        rect: list | None = None, colour: str | None = None, folded: bool | None = None,
                        net: str | None = None) -> dict:
        """Make (box omitted) or change a network box: a named, coloured frame around nodes that moves them
        together and folds to a bar. nodes: the nodes it holds (a new box fits around them); rect: [x, y, w, h]
        in graph units; colour: one of none, geometry, objects, solver, field, coupling, amber, red."""
        got: dict = {}
        self._edit(f"box {box or title or ''}".strip(), lambda g: got.update(NE.set_box(g, box, title, nodes, rect,
                                                                                       colour, folded, net)))
        return got

    def delete_network_box(self, box: str, with_nodes: bool = False) -> dict:
        """Remove a network box; its nodes stay unless with_nodes."""
        got: dict = {}
        self._edit(f"delete box {box}", lambda g: got.update(NE.delete_box(g, box, with_nodes)))
        return {"deleted": box, "nodes_deleted": got["nodes"] if with_nodes else []}

    def set_sticky_note(self, note: str | None = None, text: str | None = None, rect: list | None = None,
                        colour: str | None = None, net: str | None = None) -> dict:
        """Make (note omitted) or change a sticky note in the network: text, rect [x, y, w, h] in graph units,
        colour one of paper, amber, cyan, grey."""
        got: dict = {}
        self._edit("note", lambda g: got.update(NE.set_note(g, note, text, rect, colour, net)))
        return got

    def delete_sticky_note(self, note: str) -> dict:
        self._edit(f"delete note {note}", lambda g: NE.delete_note(g, note))
        return {"deleted": note}

    def move_network_items(self, positions: dict | None = None, boxes: dict | None = None,
                           notes: dict | None = None, dots: list | None = None) -> dict:
        """Lay out nodes and subnets ({name: [x, y]}), boxes and notes ({id: [x, y, w, h]}) and wire dots
        ([[from, out, to, in, [[x, y], ...]]]) in one undo step: dragging a box moves what it holds. Layout
        only; the simulation is kept."""
        from . import nets as N
        from .commands import CommandError

        subs = N.nets(self.scene.graph)
        if positions:
            if not isinstance(positions, dict):
                raise CommandError("positions is {node name: [x, y]}")
            nodes = self.scene.graph["nodes"]
            for k, v in positions.items():
                if k not in nodes and k not in subs:
                    raise CommandError(f"no node {k!r}")
                if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(NE._num(c) for c in v):
                    raise CommandError(f"{k}: a node position is [x, y]")

        def change(g: G.Graph):
            rec = N.editable(g) if any(k in subs for k in positions or ()) else {}
            for k, v in (positions or {}).items():
                (rec[k] if k in rec else g.edit_node(k))["pos"] = [float(v[0]), float(v[1])]
            NE.move(g, boxes, notes, dots)

        self._edit("move", change)
        return {"moved": len(positions or {}) + len(boxes or {}) + len(notes or {}) + len(dots or ())}
