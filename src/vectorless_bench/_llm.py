"""Model calls for the baselines that use a generative model (full-context,
PageIndex, the agentic rivals, the answer step): Gemini through Google Cloud
Vertex AI, or Claude through Anthropic's Messages API (see _claude.py).

2026-12-20: the benchmark's generative calls move to Claude Haiku 5.5. Vertex's
shared Gemini quota refused about nine calls in ten at benchmark pace and
voided every PageIndex question on 2026-10-17. A `claude-*` model name routes a
call to _claude; the interface, the concurrency gate and the patience loop are
the same for both. Embeddings stay on Vertex. The rule that keeps the
comparison fair is unchanged: every system answers with the SAME model and the
SAME thinking setting, which config.validate enforces.

What follows describes the Vertex path.

Why Vertex only: the benchmark's model spend is paid by Google Cloud credits,
which cover Gemini on Vertex and nothing else, and the comparison is only fair
if every system answers with the SAME model and the SAME thinking cap
(owner decision, 2026-10-16: "everything vertex ai gemini models or bge
models"). `require_model` enforces it; a config naming anything else
fails before a run starts rather than half-way through.

It mirrors what llmgate's provider/vertex does for the engine — real token
usage from usageMetadata (cached prompt tokens and thinking tokens included),
priced from the same book — so a baseline's cost is computed exactly like
Vectorless's.

Authentication is Application Default Credentials: the benchmark VM's service
account, or `gcloud auth application-default login` on a laptop. The project
and location come from GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION
(VLBENCH_GCP_PROJECT / VLBENCH_GCP_LOCATION override them).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import _claude
from .pricing import compute
from .schema import Usage

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # HAL-3048: 2.5 Flash-Lite is refused by Vertex shared capacity at benchmark pace

_client = None
_client_lock = threading.Lock()

# Gemini 2.x/3.x text models on Vertex run on Dynamic Shared Quota: no
# per-project limit to raise, and 429 RESOURCE_EXHAUSTED when the shared pool
# is busy (measured 2026-10-16: 2.5 Flash-Lite refused 46 of 48 calls at 16
# in flight; 3.5 Flash-Lite took 16 cleanly, 32 with 8 of 96 refused). One
# gate bounds calls in flight across every system in the process, and a
# refused call is retried with jittered backoff. Retries are counted on the
# completion so latency the provider caused is visible in the record.
_GATE = threading.BoundedSemaphore(int(os.environ.get("VLBENCH_LLM_CONCURRENCY", "8")))
_MAX_RETRIES = int(os.environ.get("VLBENCH_LLM_RETRIES", "10"))
_MAX_DELAY = float(os.environ.get("VLBENCH_LLM_MAX_DELAY", "60"))

# A refusal means the shared pool is busy for everyone in this process, not
# just the caller that hit it. Every caller waits out the latest backoff
# before its next attempt, so eight threads do not keep hammering a pool
# that has just said no (measured 2026-10-16: MemWalker's 360-summary build
# exhausted six independent retries).
_COOL_LOCK = threading.Lock()
_COOL_UNTIL = 0.0


def _cooldown(seconds: float) -> None:
    import time as _t

    global _COOL_UNTIL
    with _COOL_LOCK:
        _COOL_UNTIL = max(_COOL_UNTIL, _t.monotonic() + seconds)


def _wait_cooldown() -> None:
    import time as _t

    while True:
        with _COOL_LOCK:
            left = _COOL_UNTIL - _t.monotonic()
        if left <= 0:
            return
        _t.sleep(min(left, 5.0))


def _busy(e: Exception) -> bool:
    """A refusal for load: decided by the API error's status code, and only
    for an error with no code by its text. A permanent 400 whose message
    happens to contain "429" (a token count, a request id) is not retried."""
    code = getattr(e, "code", None)
    if code is None:
        code = getattr(e, "status_code", None)
    if isinstance(code, int):
        return code in (429, 503, 529)  # 529: Anthropic overloaded
    msg = str(e)
    return "RESOURCE_EXHAUSTED" in msg or "UNAVAILABLE" in msg


def project() -> str:
    p = os.environ.get("VLBENCH_GCP_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or ""
    if not p:
        raise RuntimeError("set GOOGLE_CLOUD_PROJECT (or VLBENCH_GCP_PROJECT) to the Vertex project to bill")
    return p


def location() -> str:
    return os.environ.get("VLBENCH_GCP_LOCATION") or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"


def thinking_budget() -> Optional[int]:
    """The thinking cap every generative call uses, from VLBENCH_THINKING_BUDGET
    (default 0: no thinking, on the models that allow it). An empty value
    leaves the model's own default, which on Gemini 3 is to think."""
    raw = os.environ.get("VLBENCH_THINKING_BUDGET", "0").strip()
    if raw == "":
        return None
    return int(raw)


def genai_client():
    """One shared google-genai client in Vertex mode."""
    global _client
    with _client_lock:
        if _client is None:
            from google import genai  # type: ignore

            _client = genai.Client(vertexai=True, project=project(), location=location())
        return _client


def require_model(model: str) -> None:
    """Refuse anything that is not Gemini on Vertex or Claude on Anthropic."""
    if not model or not (model.startswith("gemini") or model.startswith("claude")):
        raise ValueError(
            f"model {model!r} is neither a Gemini model on Vertex nor a Claude model; this "
            "benchmark runs every generative call on one of the two (see _llm.py)"
        )


@dataclass
class Completion:
    text: str
    usage: Usage
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    # The model's turn exactly as returned; a tool loop appends it to the
    # conversation unchanged (it carries Gemini 3's thought signatures).
    raw_content: Any = None
    retries: int = 0


def usage_from(model: str, um: Any) -> Usage:
    """Normalise Vertex usageMetadata: cached prompt tokens are part of
    prompt_token_count and bill at the cached rate; thinking tokens are
    reported beside candidate tokens and bill as output (measured 2026-10-16:
    prompt 14 + candidates 3 + thoughts 56 = total 73)."""
    prompt = int(getattr(um, "prompt_token_count", 0) or 0)
    cached = min(int(getattr(um, "cached_content_token_count", 0) or 0), prompt)
    cand = int(getattr(um, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(um, "thoughts_token_count", 0) or 0)
    tool_prompt = int(getattr(um, "tool_use_prompt_token_count", 0) or 0)
    in_tok = prompt - cached + tool_prompt
    out_tok = cand + thoughts
    return Usage(
        input_tokens=in_tok + cached,
        output_tokens=out_tok,
        total_tokens=int(getattr(um, "total_token_count", 0) or (prompt + out_tok + tool_prompt)),
        cost_usd=compute(model, in_tok, out_tok, cached_tokens=cached),
        llm_calls=1,
    )


def complete(
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    json_mode: bool = False,
    cached_content: Optional[str] = None,
) -> Completion:
    """One call with a single user turn."""
    return generate(
        model,
        system=system,
        contents=[{"role": "user", "parts": [{"text": user}]}],
        max_tokens=max_tokens,
        temperature=temperature,
        json_mode=json_mode,
        cached_content=cached_content,
    )


def generate(
    model: str,
    *,
    system: str = "",
    contents: List[Any],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    json_mode: bool = False,
    tools: Optional[List[Any]] = None,
    cached_content: Optional[str] = None,
    cache_first_part: bool = False,
) -> Completion:
    """One call with full control: multi-turn contents, function tools and a
    cache (a Vertex context cache by name, or on Claude a breakpoint after the
    first user part). Used directly by the agentic rivals. Temperature is not
    sent to Claude, which rejects sampling parameters."""
    require_model(model)
    if _claude.is_claude(model):
        return _with_retries(lambda: _claude.generate(
            model, system=system, contents=contents, max_tokens=max_tokens,
            json_mode=json_mode, tools=tools, cache_first_part=cache_first_part))
    from google.genai import types  # type: ignore

    cfg: Dict[str, Any] = {"max_output_tokens": max_tokens, "temperature": temperature}
    if system and not cached_content:
        # A cached context carries its own system instruction.
        cfg["system_instruction"] = system
    tb = thinking_budget()
    if tb is not None:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=tb)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    if tools:
        cfg["tools"] = tools
    if cached_content:
        cfg["cached_content"] = cached_content

    import random
    import time as _time

    retries = 0
    delay = 1.0
    while True:
        try:
            _wait_cooldown()
            with _GATE:
                r = genai_client().models.generate_content(
                    model=model, contents=contents, config=types.GenerateContentConfig(**cfg)
                )
            break
        except Exception as e:
            busy = _busy(e)
            if not busy or retries >= _MAX_RETRIES:
                raise
            retries += 1
            wait = delay * (0.5 + random.random())
            _cooldown(wait * 0.5)  # everyone eases off; this caller waits the full jittered delay
            _time.sleep(wait)
            delay = min(delay * 2, _MAX_DELAY)
    calls: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    finish = ""
    raw = None
    if r.candidates:
        cand = r.candidates[0]
        finish = str(getattr(cand, "finish_reason", "") or "")
        raw = cand.content
        for p in (cand.content.parts if cand.content and cand.content.parts else []):
            if getattr(p, "function_call", None) is not None:
                calls.append({"name": p.function_call.name, "args": dict(p.function_call.args or {}), "part": p})
            elif getattr(p, "text", None) and not getattr(p, "thought", False):
                text_parts.append(p.text)
    return Completion(
        text="".join(text_parts),
        usage=usage_from(model, getattr(r, "usage_metadata", None)),
        tool_calls=calls,
        finish_reason=finish,
        raw_content=raw,
        retries=retries,
    )


def count_tokens(model: str, text: str) -> int:
    """The model's own token count: Vertex's countTokens, or Anthropic's."""
    require_model(model)
    if _claude.is_claude(model):
        return _claude.count_tokens(model, [{"role": "user", "parts": [{"text": text}]}])
    r = genai_client().models.count_tokens(model=model, contents=text)
    return int(r.total_tokens or 0)


def count_content_tokens(model: str, contents: List[Any]) -> int:
    """The model's own token count for genai-shaped contents (PDF parts
    included)."""
    require_model(model)
    if _claude.is_claude(model):
        return _claude.count_tokens(model, contents)
    r = genai_client().models.count_tokens(model=model, contents=contents)
    return int(r.total_tokens or 0)


def _with_retries(call: Any) -> Completion:
    """Run one model call under the shared gate, retrying a refusal for
    load with the same jittered backoff the Vertex path uses."""
    import random
    import time as _time

    retries = 0
    delay = 1.0
    while True:
        try:
            _wait_cooldown()
            with _GATE:
                out = call()
            out.retries = retries
            return out
        except Exception as e:
            if not _busy(e) or retries >= _MAX_RETRIES:
                raise
            retries += 1
            wait = delay * (0.5 + random.random())
            _cooldown(wait * 0.5)
            _time.sleep(wait)
            delay = min(delay * 2, _MAX_DELAY)


def patience_seconds() -> float:
    """How long a refused call keeps being retried before it counts as
    failed: VLBENCH_PATIENCE_SECONDS, default two hours. Under Vertex's
    shared quota a refusal costs time, not a question (HAL-3284)."""
    try:
        return float(os.environ.get("VLBENCH_PATIENCE_SECONDS", "7200"))
    except ValueError:
        return 7200.0


def complete_patient(*args: Any, attempts: Optional[int] = None, pause: float = 90.0, **kwargs: Any):
    """complete() for calls that must not be lost to Vertex's shared
    capacity being busy: index builds (hundreds of calls in a burst) and,
    since HAL-3284, every rival's question-time call. complete() already
    retries a refusal for about two minutes; past that this keeps waiting
    and retrying until patience_seconds() runs out (or `attempts`, when
    given). One refused summary used to void a whole system's setup (the
    pilot's MemWalker on FinanceBench, 2026-10-16), and refused question-time
    calls voided all 150 of PageIndex's pilot questions (2026-10-17)."""
    return _patiently(complete, *args, attempts=attempts, pause=pause, **kwargs)


def generate_patient(*args: Any, attempts: Optional[int] = None, pause: float = 90.0, **kwargs: Any):
    """generate() with the same patience as complete_patient."""
    return _patiently(generate, *args, attempts=attempts, pause=pause, **kwargs)


# The longest single wait between patient retries.
_MAX_PAUSE = 300.0


def _patiently(fn: Any, *args: Any, attempts: Optional[int] = None, pause: float = 90.0,
               budget: Optional[float] = None, **kwargs: Any):
    """Call fn. A refusal for load that outlasts fn's own retries waits
    min(pause*attempt, 300) seconds and tries again, until `budget` seconds
    (default patience_seconds()) have passed, or `attempts` calls when
    given. Anything that is not a refusal for load is raised at once."""
    import time as _t

    deadline = _t.monotonic() + (patience_seconds() if budget is None else budget)
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            out_of_tries = attempts is not None and attempt >= attempts
            if not _busy(e) or out_of_tries or _t.monotonic() >= deadline:
                raise
            wait = min(pause * attempt, _MAX_PAUSE, max(0.0, deadline - _t.monotonic()))
            _cooldown(wait * 0.5)
            _t.sleep(wait)
