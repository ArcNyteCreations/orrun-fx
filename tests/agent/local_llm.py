"""A local model for the agent bench: an OpenAI-compatible chat endpoint behind the Messages-API shape vision_eval uses.

The bench (vision_eval.py) is written against Anthropic's Messages API: ``create(**kw)`` takes ``system``, ``tools``
and ``messages`` with content blocks and returns ``content`` blocks (text, tool_use), ``stop_reason`` and ``usage``.
:class:`LocalModel` gives it that same call over ``POST {base_url}/chat/completions``, which llama.cpp's
``llama-server``, LM Studio, vLLM and Ollama all serve, so the bench runs on a local model (Qwen on the 4090) with no
API key. Standard library only (urllib), so the bench job needs no extra package.

Translation, both ways:
- ``system`` -> a system message; ``tools`` -> ``{"type": "function", "function": {...}}``.
- assistant content (text and tool_use blocks) -> one assistant message with ``tool_calls``.
- user tool_result blocks -> one ``tool`` message each (text only: most local servers take no images there), and the
  pictures they carried follow in one user message as ``image_url`` data URLs, captioned with the call they belong to.
- user image blocks (the grader) -> ``image_url`` parts. A server without a vision projector refuses images: the call
  is then retried once without them and every later call drops them too (``vision`` turns False, shown in the report).
- ``output_config.format`` json_schema -> ``response_format`` json_schema; refused -> retried without it (the grader
  then pulls the JSON out of the text with :func:`json_from_text`).
- the reply: ``<think>...</think>`` is cut from the text, ``finish_reason`` tool_calls/stop/length -> tool_use/end_turn/
  max_tokens, ``usage.prompt_tokens``/``completion_tokens`` -> ``input_tokens``/``output_tokens``.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from types import SimpleNamespace

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
STOP = {"tool_calls": "tool_use", "function_call": "tool_use", "stop": "end_turn", "length": "max_tokens"}


class LocalError(RuntimeError):
    """The endpoint refused a request or could not be reached."""


def _get(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


def json_from_text(text: str):
    """The first JSON object in a model's text (bare, fenced or after a preamble), or None."""
    text = _THINK.sub("", text or "").strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                return obj
            except ValueError:
                continue
    return None


class LocalModel:
    """``create(**kw)`` with the Messages-API shape, served by an OpenAI-compatible endpoint."""

    def __init__(self, base_url: str, model: str = "", timeout: float = 900.0, max_tokens: int = 8192, post=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens  # local context is small: cap what each reply may take
        self.vision = True  # turns False once the server refuses a picture
        self._post = post or self._http_post  # tests pass a stand-in
        self.model = model or (self.models()[0] if post is None else "local")

    # -- transport -------------------------------------------------------------------------------------------------
    def _http_post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise LocalError(f"HTTP {e.code}: {e.read()[:600].decode(errors='replace')}") from e
        except (urllib.error.URLError, OSError) as e:
            raise LocalError(f"cannot reach {self.base_url}: {e}") from e

    def models(self) -> list[str]:
        """Model ids the endpoint serves (GET /models); raises LocalError when it is down."""
        try:
            with urllib.request.urlopen(self.base_url + "/models", timeout=30) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise LocalError(f"no OpenAI-compatible server at {self.base_url} ({e}); start llama-server first") from e
        ids = [m["id"] for m in data.get("data", []) if m.get("id")]
        if not ids:
            raise LocalError(f"{self.base_url}/models lists no model")
        return ids

    # -- request ---------------------------------------------------------------------------------------------------
    def _image(self, block) -> dict | None:
        src = _get(block, "source") or {}
        if not self.vision or _get(src, "type") != "base64":
            return None
        return {"type": "image_url", "image_url": {"url": f"data:{_get(src, 'media_type')};base64,{_get(src, 'data')}"}}

    def _messages(self, system: str | None, messages: list) -> list[dict]:
        out = [{"role": "system", "content": system}] if system else []
        for m in messages:
            role, content = m["role"], m["content"]
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            if role == "assistant":
                texts = [_get(b, "text") for b in content if _get(b, "type") == "text"]
                calls = [{"id": _get(b, "id"), "type": "function", "function": {
                    "name": _get(b, "name"), "arguments": json.dumps(_get(b, "input") or {})}}
                         for b in content if _get(b, "type") == "tool_use"]  # fmt: skip
                msg = {"role": "assistant", "content": "\n".join(t for t in texts if t) or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
                continue
            parts, pictures = [], []
            for b in content:
                kind = _get(b, "type")
                if kind == "tool_result":
                    inner = _get(b, "content")
                    inner = [{"type": "text", "text": inner}] if isinstance(inner, str) else (inner or [])
                    text = "\n".join(_get(c, "text") for c in inner if _get(c, "type") == "text")
                    if _get(b, "is_error"):
                        text = "ERROR: " + text
                    imgs = [i for i in (self._image(c) for c in inner if _get(c, "type") == "image") if i]
                    if imgs:
                        text += f"\n[{len(imgs)} picture(s) follow in the next user message]"
                        pictures += [{"type": "text", "text": f"Pictures from tool call {_get(b, 'tool_use_id')}:"}, *imgs]
                    out.append({"role": "tool", "tool_call_id": _get(b, "tool_use_id"), "content": text or "(empty)"})
                elif kind == "text":
                    parts.append({"type": "text", "text": _get(b, "text")})
                elif kind == "image":
                    img = self._image(b)
                    parts.append(img or {"type": "text", "text": "[picture left out: this model has no vision]"})
            if pictures:
                out.append({"role": "user", "content": pictures})
            if parts:
                out.append({"role": "user", "content": parts})
        return out

    def _body(self, kw: dict) -> dict:
        body = {"model": self.model, "messages": self._messages(kw.get("system"), kw["messages"]),
                "max_tokens": min(int(kw.get("max_tokens") or self.max_tokens), self.max_tokens)}
        if kw.get("tools"):
            body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                               "parameters": t.get("input_schema") or {"type": "object"}}}
                             for t in kw["tools"]]  # fmt: skip
        fmt = (kw.get("output_config") or {}).get("format")
        if fmt and fmt.get("type") == "json_schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": fmt["schema"]}}
        return body

    @staticmethod
    def _has_images(body: dict) -> bool:
        return any(isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
                   for m in body["messages"])  # fmt: skip

    def create(self, **kw):
        body = self._body(kw)
        try:
            data = self._post("/chat/completions", body)
        except LocalError as e:
            msg = str(e).lower()
            if self._has_images(body) and ("image" in msg or "vision" in msg or "mmproj" in msg or "multimodal" in msg):
                self.vision = False  # no vision projector: work blind from here on, and say so in the report
            elif "response_format" in body:
                pass
            else:
                raise
            body = self._body(kw)
            body.pop("response_format", None)
            data = self._post("/chat/completions", body)
        return self._reply(data)

    __call__ = create

    # -- reply -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _reply(data: dict):
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = []
        text = _THINK.sub("", msg.get("content") or "").strip()
        if text:
            content.append(SimpleNamespace(type="text", text=text))
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function") or {}
            args = fn.get("arguments") or "{}"
            if isinstance(args, str):
                args = json_from_text(args) if args.strip() else {}
            content.append(SimpleNamespace(type="tool_use", id=c.get("id") or f"call_{i}", name=fn.get("name"),
                                           input=args if isinstance(args, dict) else {}))  # fmt: skip
        stop = "tool_use" if msg.get("tool_calls") else STOP.get(choice.get("finish_reason") or "stop", "end_turn")
        u = data.get("usage") or {}
        usage = SimpleNamespace(input_tokens=int(u.get("prompt_tokens") or 0), output_tokens=int(u.get("completion_tokens") or 0))
        return SimpleNamespace(content=content, stop_reason=stop, usage=usage, model=data.get("model"))
