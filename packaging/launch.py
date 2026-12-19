# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry script that PyInstaller freezes into orrunfx.exe and orrunfx-mcp.exe.

orrunfx.exe is a windowed program (no console), so it cannot talk to an AI over stdin/stdout. orrunfx-mcp.exe is
the same frozen app built as a console program: started under that name it runs the MCP server instead of the
window (``orrunfx-mcp.exe --code-mode`` for code mode), so an installed app works with Claude Desktop or Hermes.
"""

import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if os.path.splitext(os.path.basename(sys.executable))[0].lower() == "orrunfx-mcp":
        from orrunfx.mcp.server import main as mcp_main

        sys.exit(mcp_main())
    from orrunfx.app.__main__ import main

    sys.exit(main())
