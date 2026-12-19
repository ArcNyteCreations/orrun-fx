# SPDX-License-Identifier: GPL-3.0-or-later
"""The local-model backend of the agent bench, against a scripted OpenAI-compatible server (no model, no network)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from local_llm import LocalError, LocalModel, json_from_text  # noqa: E402

GOOD = {"goal_visible": True, "report_matches_pictures": True, "score": 8, "notes": "boxes apart, clean"}


def server(turns, *, vision=True, schema=True, log=None):
    """A stand-in for POST /chat/completions: answers tool calls in order, then a report; grades as JSON."""
    it = iter(turns)
    log = [] if log is None else log

    def post(path, body):
        assert path == "/chat/completions"
        log.append(body)
        has_img = any(isinstance(m.get("content"), list) and any(p["type"] == "image_url" for p in m["content"])
                      for m in body["messages"])  # fmt: skip
        if has_img and not vision:
            raise LocalError('HTTP 500: {"error":"image input is not supported - hint: you may need to provide the mmproj"}')
        if "response_format" in body and not schema:
            raise LocalError("HTTP 400: response_format json_schema not supported")
        if "tools" not in body:  # the grader
            text = json.dumps(GOOD) if schema else "<think>hm</think>Here you go:\n```json\n" + json.dumps(GOOD) + "\n```"
            return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 40}}  # fmt: skip
        step = next(it, None)
        if step is None:
            return {"choices": [{"message": {"content": "<think>done</think>Heavy was inside neutral; moved it."},
                                 "finish_reason": "stop"}], "usage": {"prompt_tokens": 1000, "completion_tokens": 20}}
        calls = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                 for i, (n, a) in enumerate(step)]  # fmt: skip
        return {"choices": [{"message": {"content": None, "tool_calls": calls}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50}}

    return post


def test_messages_shape_becomes_chat_completions_and_back():
    log = []
    m = LocalModel("http://x/v1", post=server([[("step", {"frames": 2})]], log=log))
    r = m.create(model="ignored", max_tokens=16000, system="sys", messages=[{"role": "user", "content": "go"}],
                 tools=[{"name": "step", "description": "d", "input_schema": {"type": "object"}}])
    body = log[-1]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["tools"][0]["function"]["name"] == "step" and body["max_tokens"] == 8192
    assert r.stop_reason == "tool_use" and r.content[0].name == "step" and r.content[0].input == {"frames": 2}
    assert r.usage.input_tokens == 1000
    # the next turn carries the assistant call and its result (text in a tool message, the picture after it)
    png = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    m.create(model="x", max_tokens=100, messages=[
        {"role": "user", "content": "go"}, {"role": "assistant", "content": r.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c0", "is_error": False,
                                      "content": [{"type": "text", "text": "stepped"}, png]}]}],
             tools=[{"name": "step", "input_schema": {}}])  # fmt: skip
    msgs = log[-1]["messages"]
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == '{"frames": 2}'
    assert msgs[2]["role"] == "tool" and msgs[2]["tool_call_id"] == "c0" and msgs[2]["content"].startswith("stepped")
    assert msgs[3]["role"] == "user" and msgs[3]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"


def test_no_vision_and_no_schema_fall_back_instead_of_failing():
    m = LocalModel("http://x/v1", post=server([], vision=False, schema=False))
    png = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    r = m.create(model="x", max_tokens=10, output_config={"format": {"type": "json_schema", "schema": {}}},
                 messages=[{"role": "user", "content": [png, {"type": "text", "text": "grade"}]}])
    assert m.vision is False and json_from_text(r.content[0].text) == GOOD


def test_json_from_text():
    assert json_from_text('{"a": 1}') == {"a": 1}
    assert json_from_text('<think>x</think> sure: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    assert json_from_text("no json here") is None


def test_endpoint_down_says_start_the_server():
    with pytest.raises(LocalError, match="start llama-server"):
        LocalModel("http://127.0.0.1:9/v1")


def test_code_mode_bench_runs_on_a_local_model(tmp_path):
    """The whole bench loop (agent turns, script pictures, grader) over the local backend."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pydantic_monty")
    spec = importlib.util.spec_from_file_location("vision_eval", Path(__file__).with_name("vision_eval.py"))
    vision_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vision_eval)
    script = ("set_settings(device='cpu')\ntranslate_object(name='heavy', offset=[0.33, 0.0, 0.0])\n"
              "look(scene_image(view='front', width=300))\n'moved'")
    log = []
    m = LocalModel("http://x/v1", post=server([[("search_api", {"query": "move an object"})],
                                               [("run_script", {"code": script, "label": "fix"})]], log=log))
    r = asyncio.run(vision_eval.run_task(m, "fix", 10, tmp_path, log=lambda *_: None, mode="code"))
    assert r["passed"], r["findings"]
    assert r["looked"] == 1 and r["turns"] == 3 and r["input_tokens"] == 3000
    # the script's picture reached the model as an image after the tool message
    assert any(isinstance(msg.get("content"), list) and any(p["type"] == "image_url" for p in msg["content"])
               for body in log if "tools" in body for msg in body["messages"])  # fmt: skip
