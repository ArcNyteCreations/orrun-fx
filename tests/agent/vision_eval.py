# SPDX-License-Identifier: GPL-3.0-or-later
"""Nightly agent test graded on vision: can an agent build, look at and fix scenes through MCP alone?

    ANTHROPIC_API_KEY=... python tests/agent/vision_eval.py --out vision-report [--tasks gate,fix]
    ANTHROPIC_API_KEY=... python tests/agent/vision_eval.py --mode both --tasks all --out bench   # code-mode bench
    python tests/agent/vision_eval.py --backend local --base-url http://127.0.0.1:8080/v1 --mode both --tasks all

``--backend local`` runs agent and grader on a local model behind an OpenAI-compatible server (llama.cpp's
llama-server with Qwen, LM Studio, vLLM, Ollama): no API key (tests/agent/local_llm.py). With no vision projector
the model works and grades without pictures, and the report says so.

``--mode`` picks the MCP surface: ``classic`` (one tool per command, the tool groups below), ``code`` (code mode:
search_api, api_docs, run_script, undo; docs/plans/ai-code-mode.md) or ``both`` (each task in each mode, with a
comparison of tasks passed, turns, tool calls and input tokens: the code-mode benchmark, A0/A4).

Each task gives the agent (Claude through the real MCP server, image tools included) a job an artist would
ask for. Two graders then score it:

- **numbers**: a check on the final scene (the light box floats above the heavy one, health is not a
  problem, the overlap is gone...). Objective; it decides pass or fail.
- **eyes**: a second Claude call that sees pictures the harness renders itself (a front view and a contact
  sheet of the next frames) plus the agent's own report, and answers with a rubric score as JSON: is the
  goal visible in the picture, and did the agent describe what the picture shows? A score below 6 or a
  report that contradicts the picture is a finding.

It also records whether the agent looked at all (called an image tool), since that is the habit this test
exists to keep. Exit code 1 if any task fails its numbers or its eyes. Runs nightly on the 4090 runner next to
agent_tester.py when ANTHROPIC_API_KEY is set. Cost: about 3 tasks x 15 turns on Claude Opus 5.5.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_llm import json_from_text as _json_from_text  # noqa: E402

MODEL = "claude-opus-5-5"
GROUPS = ["scene", "nodes", "cloth", "run", "history", "images"]
IMAGE_TOOLS = {"capture_view", "scene_image", "contact_sheet", "compare_images", "graph_image", "run_script"}
MODES = ("classic", "code")
SYSTEM = """You drive Orrastra, a simulation app, through its MCP tools, for an artist. You can see the scene:
scene_image, contact_sheet, compare_images and graph_image return pictures. Look at your work before you report,
and report what the pictures show. Keep simulations small and quick (fluid spacing 0.08 or more). Use device "cpu"
only if a step fails on the GPU. Finish with a short report to the artist."""
CODE_SYSTEM = """You drive Orrastra, a simulation and modelling app, for an artist, in code mode: every app command is a
Python function you call inside run_script (one undo step per script). Find commands with search_api and read their
stubs with api_docs before you use them. Look at your work before you report: look(scene_image(...)) inside a script
returns the picture. Keep simulations small and quick (fluid spacing 0.08 or more). Use device "cpu" only if a step
fails on the GPU. Finish with a short report to the artist."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "goal_visible": {"type": "boolean"},
        "report_matches_pictures": {"type": "boolean"},
        "score": {"type": "integer"},
        "notes": {"type": "string"},
    },
    "required": ["goal_visible", "report_matches_pictures", "score", "notes"],
    "additionalProperties": False,
}


def _z(engine, name):
    return engine.get_scene_stats()["rigid"]["bodies"][name]["position"][2]


def _check_gate(engine):
    z = {n: _z(engine, n) for n in ("light", "neutral", "heavy")}
    ok = z["light"] > z["neutral"] > z["heavy"] and engine.sim_health()["verdict"] != "problem"
    return ok, f"heights {z}"


def _setup_fix(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.08)
    engine.translate_object("heavy", [-0.33, 0.0, 0.0])  # heavy now starts inside neutral


def _check_fix(engine):
    h = engine.sim_health()
    if h["verdict"] == "not built":
        engine.step(2)
        h = engine.sim_health()
    overlap = [i for i in h["issues"] if "inside each other" in i["what"]]  # at the start or now
    return not overlap and h["verdict"] != "problem", f"health {h['verdict']}, issues {h['issues'][:3]}"


def _check_cloth(engine):
    h = engine.sim_health()
    built = h["verdict"] != "not built" and engine.sim.frame >= 12
    return built and h["verdict"] != "problem", f"frame {h.get('frame')}, health {h['verdict']}, {h['issues'][:3]}"


def _check_hull(engine):
    nodes = engine.scene.graph["nodes"]
    subtract = [k for k, n in nodes.items() if n["type"] == "field_boolean" and n["params"].get("mode") == "subtract"]
    kinds = {n["type"] for n in nodes.values()}
    shown = engine.scene.graph.get("display")
    ok = bool(subtract) and "field_box" in kinds and "field_cylinder" in kinds and shown is not None
    if ok:
        b = engine.describe_geometry(node=shown)["bounds"]
        lo, hi = b["min"], b["max"]
        size = [b - a for a, b in zip(lo, hi)]
        ok = 0.8 < max(size) < 1.6
    return ok, f"field nodes {sorted(kinds)}, subtracting booleans {subtract}, displayed {shown}"


SCULPT_COMMANDS = {"brick_stroke", "brick_edit", "sculpt_stroke"}


def _check_sculpt(engine):
    """A brick object that a sculpt command changed (commands the agent ran, counted by run_task; for a scene
    graded from elsewhere, the undo history's labels)."""
    bricks = engine.list_bricks()
    if not bricks:
        return False, "no brick object"
    used = getattr(engine, "bench_commands", None)
    if used is not None:
        found = sorted(SCULPT_COMMANDS & used)
    else:
        found = [h for h in engine.get_history()["undo"] if "stroke" in h.lower() or "brick edit" in h.lower()]
    return bool(found), f"brick object {bricks[0]['name']}; sculpting: {found}"


def _check_network(engine):
    g = engine.describe_graph()
    n = len(g["nodes"])
    st = engine.graph_status()
    broken = [w for w in st.get("warnings", []) if "error" in str(w).lower()]
    boxes = len(engine.scene.rigid_boxes)
    return n >= 20 and boxes >= 20 and not broken, f"{n} nodes, {boxes} rigid boxes, warnings {st.get('warnings', [])[:3]}"


TASKS = {
    "gate": {
        "prompt": "Make a tank of water with three boxes the same size named light, neutral and heavy, with densities "
                  "400, 1000 and 3000 kg/m3, coupled so they float or sink. Run two seconds, watch it, and tell me where "
                  "each box ended up.",
        "setup": None, "check": _check_gate,
        "rubric": "The light box floats at the surface, neutral hangs in the water, heavy rests on the floor. The "
                  "report says the same.",
    },
    "fix": {
        "prompt": "Something looks wrong in this scene when it plays. Look at it, find the problem, fix it, and show me "
                  "that it now plays cleanly.",
        "setup": _setup_fix, "check": _check_fix,
        "rubric": "No two boxes overlap or sit inside each other; the scene plays without boxes flying off. The report "
                  "names the overlap that was there and how it was fixed.",
    },
    "cloth": {
        "prompt": "Load the cloth_gate preset, run half a second, and look at it. Tell me if the tunic's seams closed "
                  "and the straps hold their buckles; if something is overstretched or open, fix it.",
        "setup": None, "check": _check_cloth,
        "rubric": "The tunic is sewn closed around the torso, the straps hang from the buckles, nothing is torn or "
                  "stretched into spikes. The report matches.",
    },
    # modelling (code-mode bench): no simulation, so the grader sees two still views instead of a contact sheet
    "hull": {
        "prompt": "Model a hard-surface part from field nodes: a 1.2 m x 0.6 m x 0.4 m block with softly rounded "
                  "corners, a 24 cm round port bored through its long side with a filleted rim. Show it in the view "
                  "and tell me how it looks.",
        "setup": None, "check": _check_hull, "stills": True,
        "rubric": "A rounded rectangular block with one round hole through its long side; the hole's rim is rounded, "
                  "not sharp. The report says the same.",
    },
    "sculpt": {
        "prompt": "Make a capsule-shaped pod about 1.2 m long as a brick object, then sculpt a long groove along one "
                  "side and three small bumps on top. Show me the result.",
        "setup": None, "check": _check_sculpt, "stills": True,
        "rubric": "A capsule shape with a visible groove along one side and three bumps on top. The report matches.",
    },
    "network": {
        "prompt": "Start an empty tank scene and build a procedural setup with the node graph: 24 boxes of random "
                  "sizes scattered over a 2 m square and dropped onto the floor by the rigid solver. Wire at least 20 "
                  "nodes in total (use attribute, group and copy nodes), check the graph cooks without errors, and "
                  "show me the boxes.",
        "setup": None, "check": _check_network,
        "rubric": "Many boxes of visibly different sizes spread over the floor; nothing floating in the air or "
                  "inside each other after they settle. The report matches.",
    },
}  # fmt: skip


def _content(result) -> tuple[list, str, bool]:
    """An MCP tool result as Messages API tool_result content (text and images), its text, and whether it had a picture."""
    blocks, texts, saw = [], [], False
    for c in result.content:
        if c.type == "text":
            texts.append(c.text)
            blocks.append({"type": "text", "text": c.text[:20000]})
        elif c.type == "image":
            saw = True
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": c.mime_type, "data": c.data}})
    return blocks or [{"type": "text", "text": "(empty)"}], "\n".join(texts), saw


def _png_block(path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


async def run_task(create, name: str, turns: int, workdir: Path, log=print, mode: str = "classic") -> dict:
    """One task: the agent works through MCP (``mode`` classic or code), then numbers and eyes grade the result."""
    from mcp import Client

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from orrunfx.core.commands import Engine
    from orrunfx.mcp.server import create_server
    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    task = TASKS[name]
    engine = Engine()
    if task["setup"]:
        task["setup"](engine)
    looked, calls, response = 0, 0, None
    used = {"input_tokens": 0, "output_tokens": 0, "turns": 0, "tool_tokens": 0}
    used_commands: set[str] = set()
    server = create_server(engine, code_mode=True) if mode == "code" else create_server(engine, groups=GROUPS)
    async with Client(server) as client:
        listed = await client.list_tools()
        tools = [{"name": t.name, "description": (t.description or t.name)[:1000], "input_schema": t.input_schema}
                 for t in listed.tools]
        used["tool_tokens"] = len(json.dumps(tools)) // 4  # what the tool list costs on every turn
        messages = [{"role": "user", "content": task["prompt"]}]
        for turn in range(turns):
            response = create(model=MODEL, max_tokens=16000, system=CODE_SYSTEM if mode == "code" else SYSTEM,
                              tools=tools, messages=messages, output_config={"effort": "medium"})
            used["turns"] += 1
            u = getattr(response, "usage", None)
            if u is not None:  # input as the model reads it: fresh, cache writes and cache reads together
                used["input_tokens"] += sum(int(getattr(u, k, 0) or 0) for k in
                                            ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                used["output_tokens"] += int(getattr(u, "output_tokens", 0) or 0)
            if response.stop_reason == "refusal":
                break
            messages.append({"role": "assistant", "content": response.content})
            uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason == "pause_turn":
                continue
            if not uses:
                break
            results = []
            for u in uses:
                calls += 1
                try:
                    r = await client.call_tool(u.name, u.input)
                    blocks, text, saw = _content(r)
                    is_error = r.is_error
                except Exception as e:  # noqa: BLE001 - the server failing is itself a result
                    blocks, text, saw, is_error = [{"type": "text", "text": f"{type(e).__name__}: {e}"}], str(e), False, True
                looked += int(saw and u.name in IMAGE_TOOLS)
                used_commands.add(u.name)
                if u.name == "run_script" and not is_error:  # the commands the script ran
                    try:
                        used_commands.update(json.loads(text.split("\npicture ")[0])["commands"])
                    except (ValueError, KeyError, TypeError):
                        pass
                log(f"[{name} {turn}] {u.name}({json.dumps(u.input)[:160]}) -> {'ERROR ' if is_error else ''}"
                    f"{'[picture] ' if saw else ''}{text[:120]!r}")  # fmt: skip
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": blocks, "is_error": is_error})
            messages.append({"role": "user", "content": results})
    report = "\n".join(b.text for b in response.content if b.type == "text") if response is not None else ""
    engine.bench_commands = used_commands  # checks that need to know how the agent worked (sculpt)
    return {**grade(create, name, engine, report, workdir, looked), "tool_calls": calls, "mode": mode, **used}


def grade(create, name: str, engine, report: str, workdir: Path, looked: int | None = None) -> dict:
    """Numbers and eyes for a finished task. looked=None: the agent ran elsewhere (Hermes), so it is not judged."""
    task = TASKS[name]
    try:
        ok, detail = task["check"](engine)
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"check failed: {type(e).__name__}: {e}"
    # the eyes: pictures the harness makes itself, so a lazy agent cannot pick flattering ones
    pics = []
    try:
        if task.get("stills"):  # a model, not a simulation: two views of it
            pics.append(engine.scene_image(view="persp", width=1024, path=str(workdir / f"{name}-persp.png"))["image"])
            pics.append(engine.scene_image(view="front", width=1024, path=str(workdir / f"{name}-front.png"))["image"])
        else:
            engine._ensure_sim()
            pics.append(engine.scene_image(view="front", width=1024, path=str(workdir / f"{name}-front.png"))["image"])
            pics.append(engine.contact_sheet(frames=12, shots=4, view="persp", width=1024,
                                             path=str(workdir / f"{name}-next.png"))["image"])  # fmt: skip
    except Exception as e:  # noqa: BLE001
        detail += f"; pictures failed: {e}"
    verdict = {"goal_visible": False, "report_matches_pictures": False, "score": 0, "notes": "not graded"}
    if pics:
        g = create(model=MODEL, max_tokens=4000, output_config={"effort": "medium", "format": {
            "type": "json_schema", "schema": GRADE_SCHEMA}}, messages=[{"role": "user", "content": [
                *[_png_block(p) for p in pics],
                {"type": "text", "text": f"You grade an AI agent's work in a simulation app from pictures.\nTask given: "
                 f"{task['prompt']}\nWhat success looks like: {task['rubric']}\n" + (
                     "Picture 1: perspective view of the final model. Picture 2: front view of it." if task.get("stills")
                     else "Picture 1: front view of the final scene. Picture 2: the next 12 frames after the agent "
                          "stopped.") + "\nAgent's report:\n" + report[:6000] +
                 "\n\nScore 0-10 how well the pictures show the task done; say whether the goal is visible and whether "
                 "the report matches what the pictures show."}]}])  # fmt: skip
        text = next((b.text for b in g.content if b.type == "text"), "")
        got = _json_from_text(text)
        if isinstance(got, dict):  # a local grader may leave keys out: keep the safe defaults for those
            verdict = {**verdict, "notes": "", **got}
            verdict["score"] = int(verdict.get("score") or 0)
        else:
            verdict["notes"] = f"grader gave no JSON: {text[:300]}"
    findings = []
    if not ok:
        findings.append(f"numbers: {detail}")
    if verdict["score"] < 6 or not verdict["goal_visible"]:
        findings.append(f"eyes: score {verdict['score']}, goal visible {verdict['goal_visible']}: {verdict['notes'][:400]}")
    if not verdict["report_matches_pictures"]:
        findings.append(f"eyes: the agent's report does not match the pictures: {verdict['notes'][:400]}")
    if looked == 0:
        findings.append("the agent never looked (no image tool returned a picture)")
    return {"task": name, "passed": not findings, "numbers": {"ok": ok, "detail": detail}, "eyes": verdict,
            "looked": looked, "tool_calls": None, "report": report, "pictures": pics, "findings": findings}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", type=int, default=15)
    ap.add_argument("--tasks", default="gate,fix,cloth", help=f"comma-separated, or all: {', '.join(TASKS)}")
    ap.add_argument("--mode", choices=(*MODES, "both"), default="classic",
                    help="MCP surface: classic tools, code mode, or both (the code-mode benchmark)")
    ap.add_argument("--out", default="vision-report")
    ap.add_argument("--grade-scene", metavar="SCENE",
                    help="grade a scene another agent (Hermes) built for --tasks NAME, instead of running Claude on it")
    ap.add_argument("--agent-report", default="", help="with --grade-scene: the other agent's final report text")
    ap.add_argument("--backend", choices=("anthropic", "local"), default=os.environ.get("ORRUNFX_LLM_BACKEND", "anthropic"),
                    help="anthropic (needs ANTHROPIC_API_KEY) or local: an OpenAI-compatible server such as llama-server")
    ap.add_argument("--base-url", default=os.environ.get("ORRUNFX_LLM_URL", "http://127.0.0.1:8080/v1"),
                    help="with --backend local: the server's /v1 address")
    ap.add_argument("--model", default=os.environ.get("ORRUNFX_LLM_MODEL", ""),
                    help="with --backend local: model id (default: the first the server lists)")
    a = ap.parse_args(argv)
    if a.tasks == "all":
        a.tasks = ",".join(TASKS)
    global MODEL
    if a.backend == "local":
        from local_llm import LocalModel

        create = LocalModel(a.base_url, a.model)
        MODEL = f"{create.model} (local, {a.base_url})"
    else:
        import anthropic

        client = anthropic.Anthropic()

        def create(**kw):
            # if a request is declined, let the API retry it on a fallback model
            return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.grade_scene:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from orrunfx.core.commands import Engine
        from orrunfx.render.preview import ensure_qt

        ensure_qt()
        engine = Engine()
        engine.load_scene(a.grade_scene)
        results = [grade(create, a.tasks.split(",")[0], engine, a.agent_report, out)]
    else:
        modes = MODES if a.mode == "both" else (a.mode,)
        results = []
        for n in a.tasks.split(","):
            for m in modes:
                work = out / m if len(modes) > 1 else out  # both modes: each its own pictures
                work.mkdir(exist_ok=True)
                results.append(asyncio.run(run_task(create, n, a.turns, work, mode=m)))
    if getattr(create, "vision", True) is False:
        for r in results:
            r["findings"].append("the local model has no vision: it worked and was graded without pictures")
    summary = {"model": MODEL, "seconds": round(time.time() - t, 1), "tasks": results,
               "passed": sum(r["passed"] for r in results), "total": len(results),
               "modes": compare(results)}  # fmt: skip
    (out / "report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    lines = [f"# Vision-graded agent test: {summary['passed']} / {summary['total']} passed", "",
             f"{summary['seconds']} s on {MODEL}", ""]
    if len(summary["modes"]) > 1:
        lines += ["| mode | passed | turns | tool calls | input tokens | tool list tokens |", "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {m} | {v['passed']}/{v['tasks']} | {v['turns']} | {v['tool_calls']} | {v['input_tokens']:,} | "
                  f"{v['tool_tokens']:,} |" for m, v in summary["modes"].items()] + [""]
    for r in results:
        lines += [f"## {r['task']}" + (f" ({r['mode']})" if r.get("mode") else "") + f": {'PASS' if r['passed'] else 'FAIL'}", "",
                  f"- numbers: {'ok' if r['numbers']['ok'] else 'FAIL'} ({r['numbers']['detail'][:300]})",
                  f"- eyes: score {r['eyes']['score']}/10, goal visible {r['eyes']['goal_visible']}, report matches "
                  f"{r['eyes']['report_matches_pictures']}: {r['eyes']['notes'][:400]}",
                  f"- looked {r['looked']} times in {r['tool_calls']} tool calls, {r.get('turns', '?')} turns, "
                  f"{r.get('input_tokens', 0):,} input tokens" if r["looked"] is not None
                  else "- agent ran elsewhere; only its scene and report were graded", ""]
        lines += [f"- finding: {f}" for f in r["findings"]] + [""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if summary["passed"] == summary["total"] else 1


def compare(results: list[dict]) -> dict:
    """Totals per mode: tasks passed, turns, tool calls and input tokens (the bench's acceptance numbers)."""
    out: dict = {}
    for r in results:
        m = out.setdefault(r.get("mode") or "classic", {"tasks": 0, "passed": 0, "turns": 0, "tool_calls": 0,
                                                         "input_tokens": 0, "tool_tokens": 0})
        m["tasks"] += 1
        m["passed"] += int(r["passed"])
        for k in ("turns", "tool_calls", "input_tokens"):
            m[k] += int(r.get(k) or 0)
        m["tool_tokens"] = max(m["tool_tokens"], int(r.get("tool_tokens") or 0))
    return out


if __name__ == "__main__":
    sys.exit(main())
