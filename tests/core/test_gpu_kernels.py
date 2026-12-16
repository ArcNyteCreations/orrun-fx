# SPDX-License-Identifier: GPL-3.0-or-later
"""Precompiled solver kernels (core/gpu_kernels.py): a recording compiles what a run loads, with no GPU, into a
folder Warp reads as its own cache; install copies only what this PC's GPUs use and picks CUBIN or PTX."""

import json

import numpy as np
import warp as wp

from orrunfx.core import gpu_kernels as G


@wp.kernel
def _twice(a: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = a[i] * 2.0


def test_record_merge_and_install(tmp_path, monkeypatch):
    G.record(tmp_path / "w0", archs=(89,), ptx_arch=75)
    try:
        a = wp.array(np.ones(4, np.float32), device="cpu")
        wp.launch(_twice, dim=4, inputs=[a], device="cpu")  # an ordinary run: the module loads, so it is recorded
        assert a.numpy().tolist() == [2.0] * 4
    finally:
        man = G.stop()
    ident = _twice.module.get_module_identifier()
    assert ident in man["modules"] and not man["failed"]
    merged = G.merge([tmp_path / "w0", tmp_path / "missing"], tmp_path / "ship")
    files = {f.name for f in (tmp_path / "ship" / merged["warp"] / ident).iterdir()}
    assert {f"{ident}.sm89.cubin", f"{ident}.sm75.ptx", f"{ident}.meta"} == files  # no sources, no CPU objects

    monkeypatch.setenv(G.ENV_DIR, str(tmp_path / "ship"))
    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(wp.config, "cuda_output", None)
    monkeypatch.setattr(G, "_cuda_archs", lambda: [89])
    rep = G.install()
    assert rep["copied"] == 3 and wp.config.cuda_output == "cubin"
    assert (tmp_path / "cache" / ident / f"{ident}.sm89.cubin").is_file()
    assert G.install()["copied"] == 0  # already there

    monkeypatch.setattr(wp.config, "cuda_output", None)
    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "cache2"))
    monkeypatch.setattr(G, "_cuda_archs", lambda: [75])  # no CUBIN shipped for it: the PTX, Warp picks
    assert G.install()["copied"] == 2 and wp.config.cuda_output is None

    monkeypatch.setattr(G, "_cuda_archs", lambda: [])
    assert G.install()["skipped"] == "no CUDA GPU"
    (tmp_path / "ship" / G.MANIFEST).write_text(json.dumps({**merged, "warp": "0.0.1"}), encoding="utf-8")
    assert "Warp 0.0.1" in G.install()["skipped"]  # built for another Warp: never mixed in


def test_ship_uses_short_paths_and_install_restores_names(tmp_path, monkeypatch):
    long = "wp_create_accumulate_body_body_contacts_per_body__locals__accumulate_body_body_contacts_per_body_9f0861"
    ver = wp.config.version  # the real one: wp.init() checks it against the native library
    rec = tmp_path / "rec" / ver / long
    rec.mkdir(parents=True)
    for ext in ("meta", "sm89.cubin", "sm75.ptx"):
        (rec / f"{long}.{ext}").write_bytes(ext.encode())
    man = {"warp": ver, "archs": [89], "ptx_arch": 75, "modules": [long], "failed": {}, "seconds": 0.0}
    (tmp_path / "rec" / G.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    shipped = G.ship(tmp_path / "rec", tmp_path / "ship")
    assert shipped["short"] == {"m0": long}
    longest = max(len(str(p.relative_to(tmp_path / "ship"))) for p in (tmp_path / "ship").rglob("*"))
    assert longest < 30  # a fixed, short tail under the app folder, whatever Warp names a module

    wp.init()  # first, or install()'s own init (when this test runs alone) resets the cache dir patched below
    monkeypatch.setenv(G.ENV_DIR, str(tmp_path / "ship"))
    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(wp.config, "cuda_output", None)
    monkeypatch.setattr(G, "_cuda_archs", lambda: [89])
    assert G.install()["copied"] == 3
    got = {f.name: f.read_bytes() for f in (tmp_path / "cache" / long).iterdir()}
    assert got == {f"{long}.{ext}": ext.encode() for ext in ("meta", "sm89.cubin", "sm75.ptx")}
