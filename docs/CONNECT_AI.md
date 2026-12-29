# Connect an AI to Orrastra

Any AI app that speaks MCP can drive Orrastra: Claude Desktop, Claude Code, or a local model through Hermes. It
works on the scene you have open in the app, so you watch every change land, and you can undo it.

## Two ways to connect

- **Code mode (try this first).** The AI gets four tools and writes short Python scripts that call the app's
  commands. Each script is **one undo step** (Ctrl+Z takes the whole thing back) and all-or-nothing: if anything in
  it fails, nothing changes. Its tool list costs about 900 tokens instead of about 98,000, so even small local
  models have room to think. Add `--code-mode` to the command.
- **Classic.** Every command is its own tool (over 300). Leave out `--code-mode`.

## 1. Find the command for your machine

In the app's **Agent** panel, **Copy Claude setup** copies the exact `claude mcp add` line for this install.
Or use these paths:

| You have | Command |
| --- | --- |
| The installed app (Windows, default "just me" install) | `%LOCALAPPDATA%\Programs\Orrastra\orrunfx-mcp.exe` (beside `orrunfx.exe`) |
| The installed app, "all users" install | `C:\Program Files\Orrastra\orrunfx-mcp.exe` |
| A Python install (`pip install`) | `orrunfx-mcp` |

**Updated from Orrun FX** (the app's name until 26 December 2026)? The app stays in its old folder: write `orrun-fx`
where these paths say `Orrastra`. Take out the old entry when you add the new one, or your AI starts the app's tools
twice: `claude mcp remove orrun-fx`, or delete the `orrun-fx` block from the config file.

`orrunfx-skill mcp-config --code-mode` prints the Claude Desktop block for your machine, `--claude-code` the
Claude Code line, `--hermes` the Hermes block.

## 2. Add it to your AI app

**Claude Desktop.** Settings > Developer > Edit Config opens `claude_desktop_config.json`. Add (or merge into)
`mcpServers`, save, and restart Claude Desktop. JSON needs the full path with doubled backslashes; replace
`YOU` with your Windows user name (or paste what **Copy Claude setup** or `orrunfx-skill mcp-config` gives you):

```json
{
  "mcpServers": {
    "orrastra": {
      "command": "C:\\Users\\YOU\\AppData\\Local\\Programs\\Orrastra\\orrunfx-mcp.exe",
      "args": ["--code-mode"]
    }
  }
}
```

**Claude Code.** In a terminal:

```
claude mcp add orrastra -- "%LOCALAPPDATA%\Programs\Orrastra\orrunfx-mcp.exe" --code-mode
```

**Hermes (local models).** Open `%LOCALAPPDATA%\hermes\config.yaml` (or `$HERMES_HOME\config.yaml`), back it
up, and add this under `mcp_servers:` (merge it if you already have an `orrastra` entry; replace `YOU`):

```yaml
mcp_servers:
  orrastra:
    command: "C:\\Users\\YOU\\AppData\\Local\\Programs\\Orrastra\\orrunfx-mcp.exe"
    args: ["--code-mode"]
    timeout: 600
    connect_timeout: 120
```

Then `hermes gateway restart` (chat gateways such as Discord pick it up; `hermes -z` sees it at once). Ask Hermes
"what Orrastra tools do you have?": it should list `search_api`, `api_docs`, `run_script` and `undo`. From a source
checkout instead of the installer, `orrunfx-skill mcp-config --hermes --code-mode` prints the same block with your
venv's `orrunfx-mcp`. See "A local model" below for the model side.

## A local model (no API key, no cost per call)

A model on your own GPU can drive Orrastra the same way. Tested setup: Qwen 4 35B-A3B in llama.cpp on a 4090,
with Hermes Agent as the chat app.

1. **Serve the model** with llama.cpp's `llama-server` (any OpenAI-compatible server works: LM Studio, Ollama,
   vLLM):

   ```
   llama-server -m D:\models\Qwen-35B-A3B-Q4_K_M.gguf --mmproj D:\models\mmproj-F16.gguf -c 65536 -ngl 99 --jinja --port 8080
   ```

   - `--jinja` turns on tool calls. Without it the model cannot call Orrastra's tools.
   - `--mmproj` (the model's vision file, from the same download page as the model) lets it see the pictures
     `scene_image` returns. Without it the AI still works but is blind, so it cannot check its own work.
   - `-c 65536` is the context. Code mode fits easily in 16k. Classic mode's full tool list alone is about 98k tokens,
     so use code mode with local models.
2. **Point Hermes at it** (its model settings: base URL `http://127.0.0.1:8080/v1`, any API key text) and add the
   Orrastra block from `orrunfx-skill mcp-config --hermes --code-mode`. If the model's chat template rejects
   `reasoning_effort: medium`, set Hermes' reasoning effort to `low` or `high`.
3. Start Orrastra and ask, as above.

**The benchmark** (code mode against classic, graded by pictures) also runs on this server, with no API key:
`python tests/agent/vision_eval.py --backend local --base-url http://127.0.0.1:8080/v1 --mode both --tasks all`.
In CI it is the `agent-bench` workflow on the Obelisk runner: it uses your running `llama-server`, or starts one
from its `server_cmd` input, and waits for the GPU lock behind other GPU jobs.

## 3. Open the app, then ask

1. Start Orrastra. The **Agent** panel says "Live: agents share this scene" once an AI connects.
2. Ask in plain words, for example:
   - "Model a 1.2 m block with rounded corners and a 24 cm port through the long side, with a filleted rim.
     Show me."
   - "Make a capsule pod as a brick object, carve a groove along one side and add three bumps on top."
   - "Drop 24 boxes of random sizes onto the floor with the node graph and show me how they land."
3. The AI looks at its own work (it gets pictures back) and tells you what it made.

**Modeling a set, a prop or a machine?** The AI has a [field playbook](../src/orrunfx/agent/playbook.md) for that: six rules, the traps and an
alcove built step by step, from first curve to damage. It is told to read it first; if it doesn't, say "read the field playbook".
You can read or build the same alcove in the app: **Help > Lesson: Build an Alcove**.

## Staying in control

- **Undo:** Ctrl+Z, or **Undo last agent change** in the Agent panel, takes back the AI's last script whole.
- **Pause:** untick **Let agents work on this scene**. The AI's calls are refused, and a script that is running
  stops at its next step and is rolled back.
- The AI's scripts run in a sandbox (Monty): no files, network or settings on your PC. Files it saves or loads go
  through the same folder rules as every agent call (no hidden or system folders).
- If the app is closed, the AI works on a private scene of its own. Open the app and ask it to "attach live".

## If something goes wrong

- **The AI says the Orrastra tools are missing:** restart the AI app after editing its config; check the path.
- **"code mode needs the Monty sandbox":** the install is missing `monty.exe` beside `orrunfx.exe` (or, for a
  Python install, `pip install pydantic-monty`). Classic mode (without `--code-mode`) still works.
- **Calls are refused with "paused":** tick **Let agents work on this scene** in the Agent panel.
