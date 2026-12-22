# SPDX-License-Identifier: GPL-3.0-or-later
"""The Library: everything reusable in one list (docs/LIBRARY.md, docs/plans/asset-browser.md).

- ``store``: assets the person saves, a folder each with numbered versions, the index and ``.orrunlib`` bundles;
- ``files``: which files a node, prop or USD layer reads, and copying them into an asset;
- ``sources``: one listing of the saved assets and of what every other part of the app already keeps (lighting,
  smoke and fire, terrain, smart and free materials, node assets...), each in its own store;
- ``commands``: the engine commands (``library_search``, ``library_place``, ``library_save``...).

Qt-free: the panel is ``orrunfx.app.library_panel``.
"""
