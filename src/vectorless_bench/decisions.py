"""A minimal client for Google's Decisions API (Gemini Decision 2), the same
endpoint and wire shape llmgate's judge/gemini uses: POST
{endpoint}/v1beta1/projects/P/locations/L/decisions with an input, a model and
named questions; each answer comes back typed.

It has Jev's `choose` signature, so the grader can grade on either model
without knowing which. Only the choice primitive is used, for the same reason
as jev.py: every verdict is picked from a closed set, never written.

Auth is Google's: Application Default Credentials (a VM's service account),
or GOOGLE_OAUTH_ACCESS_TOKEN. User credentials also need a quota project,
read from GOOGLE_CLOUD_QUOTA_PROJECT or the ADC file.

Endpoint: the us multi-region by default. On 2026-12-20 the global endpoint
answered every call from vectorless-prod with 429 while us and eu answered.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from .jev import ChoiceAnswer
from .pricing import compute
from .schema import Usage

DEFAULT_MODEL = "gemini-decision-2"
DEFAULT_LOCATION = "us"
_HOSTS = {
    "global": "https://aiplatform.googleapis.com",
    "us": "https://aiplatform.us.rep.googleapis.com",
    "eu": "https://aiplatform.eu.rep.googleapis.com",
}
_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def price_factor(location: str, priority: bool) -> float:
    """Google lists us/eu at 10% over global and Priority PayGo at 1.8x
    ($0.10 / $0.11 / $0.18 / $0.198 per 1M input tokens, read 2026-12-21)."""
    f = 1.0 if location == "global" else 1.1
    return f * 1.8 if priority else f


class _Token:
    """A refreshed Google access token, shared across grader threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._static = os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN") or ""
        self._creds = None
        self.project = ""
        self.quota_project = os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT") or ""
        if not self._static:
            import google.auth  # type: ignore

            self._creds, self.project = google.auth.default(scopes=[_SCOPE])
            self.project = self.project or ""
            if not self.quota_project:
                self.quota_project = getattr(self._creds, "quota_project_id", None) or ""

    def get(self) -> str:
        if self._static:
            return self._static
        with self._lock:
            if not self._creds.valid:  # type: ignore[union-attr]
                import google.auth.transport.requests  # type: ignore

                self._creds.refresh(google.auth.transport.requests.Request())  # type: ignore[union-attr]
            return self._creds.token  # type: ignore[union-attr]


class Decisions:
    def __init__(self, model: Optional[str] = None, project: Optional[str] = None,
                 location: Optional[str] = None, priority: Optional[bool] = None,
                 timeout: float = 60.0, retries: int = 6) -> None:
        self.model = model or DEFAULT_MODEL
        self.location = location or os.environ.get("DECISIONS_LOCATION") or DEFAULT_LOCATION
        if self.location not in _HOSTS:
            raise ValueError(f"Decisions API location {self.location!r}: use us, eu or global")
        if priority is None:
            priority = os.environ.get("DECISIONS_PRIORITY", "").lower() in ("1", "true", "yes")
        self.priority = priority
        self._token = _Token()
        self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT") or self._token.project
        if not self.project:
            raise RuntimeError("Gemini Decision needs a project: set GOOGLE_CLOUD_PROJECT")
        self.url = (f"{_HOSTS[self.location]}/v1beta1/projects/{self.project}"
                    f"/locations/{self.location}/decisions")
        self.timeout, self.retries = timeout, retries

    def choose(self, state: object, questions: Dict[str, Tuple[str, List[Tuple[str, str]]]]) -> Tuple[Dict[str, ChoiceAnswer], Usage, str]:
        """questions: id -> (instructions, [(option, description), ...]).
        Returns the answers, the priced usage, and the model that answered."""
        for qid in questions:
            if not _KEY.match(qid):
                raise ValueError(f"question id {qid!r} breaks the Decisions API key rule")
        body = {
            "model": self.model,
            # structured state goes as JSON text, as Google's docs prescribe
            "input": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
            "questions": {qid: {"type": "choice", "instructions": instr,
                                "criteria": {k: (v or k) for k, v in opts}}
                          for qid, (instr, opts) in questions.items()},
        }
        raw = json.dumps(body).encode()
        delay = 1.0
        data: dict = {}
        for attempt in range(self.retries + 1):
            headers = {"Authorization": "Bearer " + self._token.get(), "Content-Type": "application/json"}
            if self._token.quota_project:
                headers["X-Goog-User-Project"] = self._token.quota_project
            if self.priority:
                headers["X-Vertex-AI-LLM-Shared-Request-Type"] = "priority"
            req = urllib.request.Request(self.url, data=raw, method="POST", headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - fixed provider URL
                    data = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                # 429 is shared capacity running short, which the Decisions
                # API does in bursts: it is waited out, never graded around.
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise RuntimeError(f"decisions {e.code}: {e.read()[:300]!r}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.retries:
                    raise RuntimeError(f"decisions transport: {e}") from e
            time.sleep(delay * (0.5 + random.random()))
            delay = min(delay * 2, 30.0)
        fb = data.get("prompt_feedback") or {}
        if fb.get("block_reason"):
            raise RuntimeError(f"decisions: input blocked ({fb.get('block_reason')}): {fb.get('block_reason_message', '')}")
        answers: Dict[str, ChoiceAnswer] = {}
        got = data.get("answers") or {}
        for qid, (_, opts) in questions.items():
            a = got.get(qid)
            if not isinstance(a, dict) or a.get("type") != "choice":
                raise RuntimeError(f"decisions: no choice answer for {qid!r}")
            choice = str(a.get("choice", ""))
            if choice not in {k for k, _ in opts}:
                raise RuntimeError(f"decisions: {qid!r} answered {choice!r}, not one of the offered options")
            answers[qid] = ChoiceAnswer(choice=choice, probabilities=a.get("probabilities") or {},
                                        confidence=a.get("confidence"))
        u = data.get("usage") or {}
        in_tok = int(u.get("total_input_tokens") or 0)
        out_tok = int(u.get("total_output_tokens") or 0)
        cost = compute(DEFAULT_MODEL, in_tok, out_tok) * price_factor(self.location, self.priority)
        usage = Usage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=in_tok + out_tok,
                      cost_usd=cost, llm_calls=1)
        return answers, usage, self.model
