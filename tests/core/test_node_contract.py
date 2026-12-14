# SPDX-License-Identifier: GPL-3.0-or-later
"""Shipped nodes keep their contract (CLAUDE.md: never change a shipped node's behaviour in place).

tests/data/node_contract.json records, for every node type and version that ever shipped, its parameters with
their defaults and its sockets. A version that is still shipped must keep them: a default that changes, a
parameter or socket that disappears, or a new parameter not listed in ``ADDED_PARAMS`` (added with a default
that keeps old files behaving as before) fails here. A behaviour change is a new node version instead
(docs/SCENE_FORMAT.md). Review 2026-12-13, PRI-2: the old-scene corpus covered 18 of 76 node types.

After adding a node type, a new version, or an ADDED_PARAMS entry, record it with:
    ORRUNFX_UPDATE_NODE_CONTRACT=1 pytest tests/core/test_node_contract.py
(only new entries and listed added parameters are written; a changed shipped entry still fails).
"""
import json
import os
from pathlib import Path

import pytest

from orrunfx.core import commands  # noqa: F401  registers every node type
from orrunfx.core import nodegraph as G

PATH = Path(__file__).resolve().parents[1] / "data" / "node_contract.json"


def _now() -> dict:
    from orrunfx.core.assets import PREFIX

    out = {}
    for name, versions in sorted(G.NODE_VERSIONS.items()):
        if name.startswith(PREFIX):  # a scene's own asset types, registered by an earlier test that loaded it
            continue
        for v, t in sorted(versions.items()):
            out[f"{name}@{v}"] = {
                "params": {k: G._plain(t.defaults[k]) for k in sorted(t.params)},
                "inputs": [s.name for s in t.inputs],
                "outputs": [s.name for s in t.outputs],
            }
    return json.loads(json.dumps(out))  # tuples -> lists, as stored


def _problems(old: dict, now: dict) -> tuple[list[str], dict]:
    bad, merged = [], dict(old)
    for key, cur in now.items():
        was = old.get(key)
        if was is None:
            merged[key] = cur
            bad.append(f"{key}: not recorded yet (new type or version)")
            continue
        name = key.split("@")[0]
        added = set(G.ADDED_PARAMS.get(name, ()))
        for p, d in was["params"].items():
            if p not in cur["params"]:
                bad.append(f"{key}: parameter {p!r} was removed")
            elif cur["params"][p] != d:
                bad.append(f"{key}: default of {p!r} changed from {d!r} to {cur['params'][p]!r}")
        for p in set(cur["params"]) - set(was["params"]):
            if p in added:
                merged[key] = {**merged[key], "params": {**merged[key]["params"], p: cur["params"][p]}}
                bad.append(f"{key}: added parameter {p!r} (in ADDED_PARAMS) not recorded yet")
            else:
                bad.append(f"{key}: new parameter {p!r} is not in ADDED_PARAMS: list it there (with a default that "
                           "keeps old files behaving as before) or make a new node version")
        for side in ("inputs", "outputs"):
            gone = [s for s in was[side] if s not in cur[side]]
            if gone:
                bad.append(f"{key}: {side} {gone} were removed")
    for key in sorted(set(old) - set(now)):
        bad.append(f"{key}: this shipped node type version was removed; old scenes that use it would no longer cook")
    return bad, merged


def test_shipped_nodes_keep_their_parameters_defaults_and_sockets():
    old = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    bad, merged = _problems(old, _now())
    if bad and os.environ.get("ORRUNFX_UPDATE_NODE_CONTRACT"):
        fixable = [b for b in bad if "not recorded yet" in b]
        if len(fixable) == len(bad):
            PATH.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            pytest.skip(f"recorded {len(bad)} new entries in {PATH.name}")
    assert not bad, "\n".join(bad)


def test_the_check_catches_an_in_place_change():
    now = _now()
    key = next(k for k, v in now.items()
               if any(q not in G.ADDED_PARAMS.get(k.split("@")[0], ()) for q in v["params"]))
    p = next(iter(now[key]["params"]))
    changed = json.loads(json.dumps(now))
    changed[key]["params"][p] = "something else"
    assert any("default of" in b for b in _problems(changed, now)[0])
    removed = json.loads(json.dumps(now))
    removed[key]["params"]["ghost"] = 1
    assert any("'ghost' was removed" in b for b in _problems(removed, now)[0])
    fewer = json.loads(json.dumps(now))
    name = key.split("@")[0]
    extra = next(q for q in now[key]["params"] if q not in G.ADDED_PARAMS.get(name, ()))
    del fewer[key]["params"][extra]
    assert any("not in ADDED_PARAMS" in b for b in _problems(fewer, now)[0])
    retired = json.loads(json.dumps(now))
    retired["ghost_node@1"] = now[key]
    assert any("ghost_node@1: this shipped node type version was removed" in b for b in _problems(retired, now)[0])
