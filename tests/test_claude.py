"""The Claude path: genai-shaped requests in, Messages API calls out, genai
Content back (no network; a fake client records each request)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

genai_types = pytest.importorskip("google.genai.types")

from vectorless_bench import _claude, _llm, pricing  # noqa: E402
from vectorless_bench.config import RunConfig, validate  # noqa: E402


class _FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **params):
        self.calls.append(params)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def count_tokens(self, **params):
        self.calls.append(params)
        return SimpleNamespace(input_tokens=4242)


def _usage(inp=100, out=20, write=0, read=0):
    return SimpleNamespace(input_tokens=inp, output_tokens=out,
                           cache_creation_input_tokens=write, cache_read_input_tokens=read)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _tool_use(id_, name, inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


def _reply(blocks, stop="end_turn", **u):
    return SimpleNamespace(content=blocks, stop_reason=stop, usage=_usage(**u))


@pytest.fixture
def fake(monkeypatch):
    def install(*replies):
        msgs = _FakeMessages(replies)
        monkeypatch.setattr(_claude, "_client", SimpleNamespace(messages=msgs))
        return msgs
    monkeypatch.delenv("VLBENCH_THINKING_BUDGET", raising=False)
    monkeypatch.delenv("VLBENCH_EFFORT", raising=False)
    return install


def test_no_sampling_fields_and_thinking_off_by_default(fake):
    msgs = fake(_reply([_text("Paris")]))
    out = _llm.complete("claude-haiku-5-5", "be brief", "capital of France?", max_tokens=64, temperature=0.0)
    p = msgs.calls[0]
    for k in ("temperature", "top_p", "top_k"):
        assert k not in p
    assert p["thinking"] == {"type": "disabled"}
    assert "output_config" not in p
    assert p["system"] == "be brief" and p["max_tokens"] == 64
    assert p["messages"] == [{"role": "user", "content": [{"type": "text", "text": "capital of France?"}]}]
    assert out.text == "Paris" and out.finish_reason == "STOP"


def test_thinking_and_effort_follow_the_environment(fake, monkeypatch):
    monkeypatch.setenv("VLBENCH_THINKING_BUDGET", "")
    monkeypatch.setenv("VLBENCH_EFFORT", "low")
    msgs = fake(_reply([_text("x")]))
    _llm.complete("claude-haiku-5-5", "", "q")
    assert "thinking" not in msgs.calls[0]
    assert msgs.calls[0]["output_config"] == {"effort": "low"}


def test_json_mode_asks_in_the_prompt_and_strips_a_fence(fake):
    msgs = fake(_reply([_text('```json\n{"passages": []}\n```')]))
    out = _llm.complete("claude-haiku-5-5", "sys", "q", json_mode=True)
    assert out.text == '{"passages": []}'
    assert msgs.calls[0]["system"].startswith("sys") and "single JSON object" in msgs.calls[0]["system"]


def _grep_tools():
    S, T = genai_types.Schema, genai_types.Type
    return [genai_types.Tool(function_declarations=[
        genai_types.FunctionDeclaration(
            name="grep", description="search the document",
            parameters=S(type=T.OBJECT, properties={"pattern": S(type=T.STRING, description="regex"),
                                                   "max": S(type=T.INTEGER)},
                         required=["pattern"])),
        genai_types.FunctionDeclaration(
            name="read", description="read a page",
            parameters=S(type=T.OBJECT, properties={"page": S(type=T.INTEGER)}, required=["page"])),
    ])]


def test_tool_schemas_translate_from_genai_enums():
    tl = _claude.tools_param(_grep_tools())
    assert tl[0] == {"name": "grep", "description": "search the document", "input_schema": {
        "type": "object", "properties": {"pattern": {"type": "string", "description": "regex"},
                                         "max": {"type": "integer"}}, "required": ["pattern"]}}
    assert tl[1]["input_schema"]["properties"]["page"] == {"type": "integer"}


def test_a_tool_loop_round_trips_by_id(fake):
    """The agentic_grep shape: append raw_content, answer every call with
    Part.from_function_response (no id), call again."""
    msgs = fake(
        _reply([_text("Looking."), _tool_use("toolu_A", "grep", {"pattern": "revenue"}),
                _tool_use("toolu_B", "read", {"page": 3})], stop="tool_use"),
        _reply([_text("Revenue was 36,500.")]),
    )
    contents = [genai_types.Content(role="user", parts=[genai_types.Part(text="find revenue")])]
    out = _llm.generate("claude-haiku-5-5", system="s", contents=contents, tools=_grep_tools())
    assert [c["name"] for c in out.tool_calls] == ["grep", "read"]
    assert out.tool_calls[0]["args"] == {"pattern": "revenue"}
    assert out.raw_content.role == "model" and out.finish_reason == "STOP"

    contents.append(out.raw_content)
    contents.append(genai_types.Content(role="user", parts=[
        genai_types.Part.from_function_response(name="grep", response={"result": "p.3: revenue 36,500"}),
        genai_types.Part.from_function_response(name="read", response={"result": "page 3 text", "chars": 11}),
    ]))
    out2 = _llm.generate("claude-haiku-5-5", system="s", contents=contents, tools=_grep_tools())
    assert out2.text == "Revenue was 36,500."

    sent = msgs.calls[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert [b["type"] for b in sent[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert sent[1]["content"][1]["id"] == "toolu_A"
    results = sent[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_A", "toolu_B"]
    assert results[0]["content"] == "p.3: revenue 36,500"  # a bare result travels as text
    assert '"chars": 11' in results[1]["content"]          # anything richer as JSON


def test_a_response_with_no_pending_call_is_refused():
    contents = [genai_types.Content(role="user", parts=[
        genai_types.Part.from_function_response(name="grep", response={"result": "x"})])]
    with pytest.raises(ValueError):
        _claude.messages_param(contents)


def test_pdf_parts_become_document_blocks_and_the_first_part_caches(fake):
    msgs = fake(_reply([_text('{"passages": []}')]))
    pdf = genai_types.Part.from_bytes(data=b"%PDF-1.7 tiny", mime_type="application/pdf")
    q = genai_types.Part(text="QUESTION:\nwhat?")
    _llm.generate("claude-haiku-5-5", system="s", contents=[genai_types.Content(role="user", parts=[pdf, q])],
                  json_mode=True, cache_first_part=True)
    blocks = msgs.calls[0]["messages"][0]["content"]
    assert blocks[0]["type"] == "document" and blocks[0]["source"]["media_type"] == "application/pdf"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in blocks[1]


def test_count_tokens_uses_the_models_own_count(fake):
    msgs = fake()
    assert _llm.count_tokens("claude-haiku-5-5", "hello") == 4242
    assert msgs.calls[0]["model"] == "claude-haiku-5-5"


def test_usage_is_priced_with_cache_reads_writes_and_the_long_prompt_tier(fake):
    fake(_reply([_text("a")], inp=2000, out=500, write=3000, read=10000),
         _reply([_text("b")], inp=120000, out=400))
    a = _llm.complete("claude-haiku-5-5", "", "q")
    assert a.usage.input_tokens == 15000 and a.usage.output_tokens == 500
    assert a.usage.cost_usd == pytest.approx((2000 * 0.10 + 500 * 0.50 + 3000 * 0.125 + 10000 * 0.01) / 1e6)
    b = _llm.complete("claude-haiku-5-5", "", "long")
    assert b.usage.cost_usd == pytest.approx((120000 * 0.50 + 400 * 2.50) / 1e6)


class _Overloaded(Exception):
    status_code = 529


def test_an_overloaded_reply_is_retried_under_the_gate(fake, monkeypatch):
    monkeypatch.setattr(_llm, "_MAX_DELAY", 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    msgs = fake(_Overloaded("overloaded"), _reply([_text("ok")]))
    out = _llm.complete("claude-haiku-5-5", "", "q")
    assert out.text == "ok" and out.retries == 1 and len(msgs.calls) == 2


def test_pricing_resolves_claude_models():
    assert pricing.compute("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert pricing.compute("claude-sonnet-5-5", 0, 0, cached_tokens=1_000_000) == pytest.approx(0.10)
    assert pricing.compute("claude-haiku-5-5", 99_000, 0) == pytest.approx(99_000 * 0.10 / 1e6)


def test_a_run_on_claude_validates_and_a_mixed_run_does_not():
    validate(RunConfig(model="claude-haiku-5-5", gen_model="claude-haiku-5-5", judge=True))
    with pytest.raises(ValueError, match="mixes"):
        validate(RunConfig(model="claude-haiku-5-5", gen_model="gemini-3.5-flash-lite"))
    with pytest.raises(ValueError, match="mixes"):
        validate(RunConfig(model="claude-haiku-5-5", gen_model="claude-haiku-5-5",
                           system_params={"pageindex": {"model": "gemini-3.5-flash-lite"}}))
