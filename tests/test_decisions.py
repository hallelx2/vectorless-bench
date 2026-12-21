"""Gemini Decision 2 as the grader: the same closed-set verdict as Jev, on
Google's Decisions API wire."""

import io
import json

import pytest

from vectorless_bench import config as cfgmod
from vectorless_bench import decisions as dmod
from vectorless_bench import judge as jmod
from vectorless_bench.schema import Question, RetrievedSection


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


class _Out:
    def __init__(self, text):
        from vectorless_bench.schema import Usage
        self.text, self.usage = text, Usage()


@pytest.fixture
def google(monkeypatch):
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "vectorless-test")
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "quota-proj")
    monkeypatch.delenv("DECISIONS_LOCATION", raising=False)
    monkeypatch.delenv("DECISIONS_PRIORITY", raising=False)


def _answer(choice="correct", tokens=1000):
    return {"answers": {"verdict": {"type": "choice", "choice": choice,
                                    "probabilities": {choice: 0.9}, "confidence": 0.9}},
            "usage": {"total_input_tokens": tokens, "total_output_tokens": 0}}


def test_the_grader_grades_on_gemini_decision_with_the_decisions_wire(monkeypatch, google):
    seen = {}

    def fake_urlopen(req, timeout=0):
        seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
        return _Resp(json.dumps(_answer()).encode())

    monkeypatch.setattr(dmod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(jmod, "complete", lambda *a, **k: _Out("$1,577 million"))
    j = jmod.Judge("claude-haiku-5-5", "gemini-decision-2")
    res = j.evaluate(Question(qid="q", doc_id="d", question="capex?", answer="$1577.00"), [RetrievedSection(content="x")])

    assert seen["url"] == "https://aiplatform.us.rep.googleapis.com/v1beta1/projects/vectorless-test/locations/us/decisions"
    assert seen["headers"]["Authorization"] == "Bearer test-token"
    assert seen["headers"]["X-goog-user-project"] == "quota-proj"
    body = seen["body"]
    assert body["model"] == "gemini-decision-2"
    assert "state" not in body
    assert json.loads(body["input"])["gold_answer"] == "$1577.00"
    q = body["questions"]["verdict"]
    assert q["type"] == "choice"
    assert set(q["criteria"]) == {"correct", "partially_correct", "incorrect", "abstained"}
    assert res.verdict == "correct" and res.correct == 1.0
    # 1,000 input tokens on the us endpoint: $0.11 per million
    assert res.usage.cost_usd == pytest.approx(1000 * 0.11 / 1e6)


def test_a_429_is_waited_out_not_graded_around(monkeypatch, google):
    import urllib.error
    calls = {"n": 0}

    def flaky(req, timeout=0):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Resource exhausted", {}, io.BytesIO(b"{}"))
        return _Resp(json.dumps(_answer("incorrect")).encode())

    monkeypatch.setattr(dmod.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(dmod.time, "sleep", lambda s: None)
    answers, _, _ = dmod.Decisions().choose({"a": 1}, {"verdict": ("grade", [("correct", "c"), ("incorrect", "i")])})
    assert calls["n"] == 3 and answers["verdict"].choice == "incorrect"


def test_bad_answers_and_blocks_are_errors_not_verdicts(monkeypatch, google):
    q = {"verdict": ("grade", [("correct", "c"), ("incorrect", "i")])}
    d = dmod.Decisions()
    for body, match in [
        ({"answers": {}}, "no choice answer"),
        ({"answers": {"verdict": {"type": "choice", "choice": "maybe"}}}, "not one of the offered"),
        ({"answers": {"verdict": {"type": "noul", "noul": 0.4}}}, "no choice answer"),
        ({"prompt_feedback": {"block_reason": "safety"}}, "blocked"),
    ]:
        monkeypatch.setattr(dmod.urllib.request, "urlopen", lambda req, timeout=0, b=body: _Resp(json.dumps(b).encode()))
        with pytest.raises(RuntimeError, match=match):
            d.choose({}, q)


def test_priority_and_location_set_the_endpoint_header_and_price(monkeypatch, google):
    seen = {}

    def fake(req, timeout=0):
        seen["url"], seen["headers"] = req.full_url, dict(req.header_items())
        return _Resp(json.dumps(_answer(tokens=1_000_000)).encode())

    monkeypatch.setattr(dmod.urllib.request, "urlopen", fake)
    _, usage, _ = dmod.Decisions(location="global", priority=True).choose(
        {}, {"verdict": ("grade", [("correct", "c"), ("incorrect", "i")])})
    assert seen["url"].startswith("https://aiplatform.googleapis.com/")
    assert seen["headers"]["X-vertex-ai-llm-shared-request-type"] == "priority"
    assert usage.cost_usd == pytest.approx(0.18)
    with pytest.raises(ValueError):
        dmod.Decisions(location="us-central1")


def test_a_claude_run_may_be_graded_on_gemini_decision():
    cfg = cfgmod.RunConfig(model="claude-haiku-5-5", gen_model="claude-haiku-5-5",
                           judge=True, judge_model="gemini-decision-2")
    cfgmod.validate(cfg)  # a decision model generates nothing: no family clash
    bad = cfgmod.RunConfig(model="claude-haiku-5-5", gen_model="gemini-3.5-flash-lite")
    with pytest.raises(ValueError):
        cfgmod.validate(bad)


def test_the_judge_model_flag_sets_the_grader():
    from vectorless_bench import cli
    args = cli.build_parser().parse_args(
        ["run", "--config", "configs/pilot/cuad.yaml", "--judge-model", "gemini-decision-2"])
    cfg = cli.config_from_args(args)
    assert cfg.judge_model == "gemini-decision-2"
