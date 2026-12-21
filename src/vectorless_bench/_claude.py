"""Claude on Anthropic's Messages API, behind the same complete/generate
interface the Gemini path has.

Why: Vertex's shared Gemini quota refused about nine calls in ten at
benchmark pace (2026-10-17) and voided every PageIndex question, so the
benchmark's generative calls move to Claude (owner decision, 2026-12-20:
Claude Haiku 5.5). Every rival, the shared answer step and the engine use
the same model and the same thinking setting, so the comparison stays fair.
Embeddings stay on Vertex: Anthropic has no embedding model and the
embedding quota never refused.

The callers were written against google-genai: they build `types.Content`
lists, `types.Tool` function declarations, `Part.from_bytes` PDFs and
`Part.from_function_response` tool results, and a tool loop appends the
model's turn (`Completion.raw_content`) back into the conversation as-is.
This module translates all of that to Messages API blocks and the reply
back to a genai `Content`, so no caller changes shape:

- A model turn's function calls carry the Anthropic tool_use id
  (`FunctionCall.id`). A function response has no id field the callers set,
  so responses are matched to the previous turn's calls by name, in order.
- `json_mode` asks for a single JSON object in the system prompt and strips
  a Markdown fence from the reply; Gemini's `response_mime_type` has no
  schema-free equivalent on the Messages API.
- `cache_first_part` puts a cache breakpoint after the first part of the
  first user turn: the full-context ceiling's document, re-read by every
  question on that document at a tenth of the input rate.
- Thinking follows VLBENCH_THINKING_BUDGET as the Gemini path does: "0"
  (the default) turns it off, empty leaves the model's default. Effort
  follows VLBENCH_EFFORT (empty: the model's default).
- No sampling parameters are sent: Claude 4.7 and later reject them.
"""

from __future__ import annotations

import base64
import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from .pricing import compute
from .schema import Usage

_client = None
_client_lock = threading.Lock()


def is_claude(model: str) -> bool:
    return bool(model) and model.startswith("claude")


def client():
    """One shared Anthropic client. The SDK's own retries (429, 529, 5xx,
    connection errors, honouring retry-after) run inside each call; the
    caller's patience loop in _llm handles a refusal that outlasts them."""
    global _client
    with _client_lock:
        if _client is None:
            import anthropic  # type: ignore

            _client = anthropic.Anthropic(max_retries=int(os.environ.get("VLBENCH_ANTHROPIC_RETRIES", "4")),
                                          timeout=float(os.environ.get("VLBENCH_ANTHROPIC_TIMEOUT", "600")))
        return _client


def thinking_param() -> Optional[Dict[str, str]]:
    raw = os.environ.get("VLBENCH_THINKING_BUDGET", "0").strip()
    if raw == "":
        return None
    if int(raw) == 0:
        return {"type": "disabled"}
    # A positive budget has no Claude 4.7+ equivalent (budget_tokens is a
    # 400); adaptive thinking with VLBENCH_EFFORT is the control there.
    return {"type": "adaptive"}


def effort() -> Optional[str]:
    e = os.environ.get("VLBENCH_EFFORT", "").strip()
    return e or None


# --- request translation ----------------------------------------------------

def _get(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _schema(s: Any) -> Dict[str, Any]:
    """A genai Schema (types.Schema, enum types such as Type.STRING) or a
    plain dict, as JSON Schema."""
    if s is None:
        return {"type": "object", "properties": {}}
    if isinstance(s, dict):
        d = dict(s)
    else:
        d = s.model_dump(exclude_none=True) if hasattr(s, "model_dump") else dict(vars(s))
    out: Dict[str, Any] = {}
    t = d.get("type")
    if t is not None:
        out["type"] = str(getattr(t, "value", t)).lower()
    for key in ("description", "enum", "format", "minimum", "maximum"):
        if d.get(key) not in (None, [], ""):
            out[key] = d[key]
    if d.get("properties"):
        out["properties"] = {k: _schema(v) for k, v in d["properties"].items()}
    if d.get("required"):
        out["required"] = list(d["required"])
    if d.get("items") is not None:
        out["items"] = _schema(d["items"])
    if d.get("nullable"):
        out["type"] = [out.get("type", "string"), "null"]
    return out


def tools_param(tools: Optional[List[Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for tool in tools or []:
        for fd in _get(tool, "function_declarations") or []:
            schema = _get(fd, "parameters_json_schema")
            schema = dict(schema) if isinstance(schema, dict) else _schema(_get(fd, "parameters"))
            schema.setdefault("type", "object")
            entry: Dict[str, Any] = {"name": _get(fd, "name"), "input_schema": schema}
            desc = _get(fd, "description")
            if desc:
                entry["description"] = desc
            out.append(entry)
    return out


def _part_blocks(part: Any, pending: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
    """One genai Part as Messages API content blocks. `pending` holds the
    (name, id) of the previous model turn's calls not yet answered."""
    text = _get(part, "text")
    if text is not None and not _get(part, "thought"):
        return [{"type": "text", "text": text}] if text else []
    fc = _get(part, "function_call")
    if fc is not None:
        call_id = _get(fc, "id") or f"toolu_bench_{len(pending)}"
        pending.append((_get(fc, "name"), call_id))
        return [{"type": "tool_use", "id": call_id, "name": _get(fc, "name"), "input": dict(_get(fc, "args") or {})}]
    fr = _get(part, "function_response")
    if fr is not None:
        name = _get(fr, "name")
        call_id = _get(fr, "id")
        if not call_id:
            for i, (n, cid) in enumerate(pending):
                if n == name:
                    call_id = cid
                    del pending[i]
                    break
        elif any(cid == call_id for _, cid in pending):
            pending[:] = [(n, c) for n, c in pending if c != call_id]
        if not call_id:
            raise ValueError(f"function response {name!r} answers no pending tool call")
        resp = _get(fr, "response") or {}
        if isinstance(resp, dict) and set(resp) == {"result"} and isinstance(resp["result"], str):
            content = resp["result"]
        else:
            content = json.dumps(resp, default=str)
        return [{"type": "tool_result", "tool_use_id": call_id, "content": content}]
    blob = _get(part, "inline_data")
    if blob is not None:
        mime = _get(blob, "mime_type") or ""
        data = _get(blob, "data") or b""
        if isinstance(data, str):
            data = data.encode()
        b64 = base64.standard_b64encode(data).decode()
        if mime == "application/pdf":
            return [{"type": "document", "source": {"type": "base64", "media_type": mime, "data": b64}}]
        if mime.startswith("image/"):
            return [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}]
        raise ValueError(f"inline data of type {mime!r} has no Claude block")
    return []


def messages_param(contents: List[Any], cache_first_part: bool = False) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    pending: List[Tuple[str, str]] = []
    first_user = True
    for c in contents:
        role = "assistant" if _get(c, "role") == "model" else "user"
        if role == "assistant":
            pending = []
        blocks: List[Dict[str, Any]] = []
        for p in _get(c, "parts") or []:
            blocks.extend(_part_blocks(p, pending))
        if role == "user" and first_user and cache_first_part and blocks:
            blocks[0] = dict(blocks[0], cache_control={"type": "ephemeral"})
        if role == "user":
            first_user = False
        if not blocks:
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"].extend(blocks)
        else:
            msgs.append({"role": role, "content": blocks})
    return msgs


# --- the call ----------------------------------------------------------------

_JSON_ONLY = "Reply with a single JSON object and nothing else: no prose, no Markdown fence."


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


_FINISH = {"end_turn": "STOP", "tool_use": "STOP", "stop_sequence": "STOP",
           "max_tokens": "MAX_TOKENS", "refusal": "SAFETY", "pause_turn": "STOP",
           "model_context_window_exceeded": "MAX_TOKENS"}


def usage_from(model: str, u: Any) -> Usage:
    """Anthropic reports uncached input, cache writes and cache reads as
    disjoint counts; each bills at its own rate."""
    plain = int(getattr(u, "input_tokens", 0) or 0)
    write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
    out = int(getattr(u, "output_tokens", 0) or 0)
    return Usage(
        input_tokens=plain + write + read,
        output_tokens=out,
        total_tokens=plain + write + read + out,
        cost_usd=compute(model, plain, out, cached_tokens=read, cache_write_tokens=write),
        llm_calls=1,
    )


def generate(model: str, *, system: str = "", contents: List[Any], max_tokens: int = 1024,
             json_mode: bool = False, tools: Optional[List[Any]] = None,
             cache_first_part: bool = False):
    """One Messages API call; returns the _llm.Completion the callers use."""
    from google.genai import types  # type: ignore

    from ._llm import Completion

    params: Dict[str, Any] = {"model": model, "max_tokens": max_tokens,
                              "messages": messages_param(contents, cache_first_part)}
    sys_text = system
    if json_mode:
        sys_text = (sys_text + "\n\n" + _JSON_ONLY) if sys_text else _JSON_ONLY
    if sys_text:
        params["system"] = sys_text
    th = thinking_param()
    if th is not None:
        params["thinking"] = th
    eff = effort()
    if eff:
        params["output_config"] = {"effort": eff}
    tl = tools_param(tools)
    if tl:
        params["tools"] = tl

    r = client().messages.create(**params)

    text_parts: List[str] = []
    calls: List[Dict[str, Any]] = []
    raw_parts: List[Any] = []
    for block in r.content:
        if block.type == "text":
            text_parts.append(block.text)
            raw_parts.append(types.Part(text=block.text))
        elif block.type == "tool_use":
            fc = types.FunctionCall(id=block.id, name=block.name, args=dict(block.input or {}))
            part = types.Part(function_call=fc)
            raw_parts.append(part)
            calls.append({"name": block.name, "args": dict(block.input or {}), "part": part})
    text = "".join(text_parts)
    if json_mode:
        text = _strip_fence(text)
    stop = str(r.stop_reason or "")
    return Completion(
        text=text,
        usage=usage_from(model, r.usage),
        tool_calls=calls,
        finish_reason=_FINISH.get(stop, stop.upper()),
        raw_content=types.Content(role="model", parts=raw_parts) if raw_parts else None,
    )


def count_tokens(model: str, contents: List[Any], system: str = "") -> int:
    """The model's own count for a prompt (free; no tokens billed)."""
    params: Dict[str, Any] = {"model": model, "messages": messages_param(contents)}
    if system:
        params["system"] = system
    return int(client().messages.count_tokens(**params).input_tokens)
