"""feedback.ollama_feedback with httpx mocked: accept, retry, fall back. No network.

The wording rules (validator, template text) belong to another agent and change;
"valid" replies here are the template's own output for a judged clip (which
test_invariants checks the validator accepts), and "invalid" replies use an
unknown cue id or an empty summary, which any version must reject.

Tests marked `llm` talk to a real Ollama server and are skipped unless --run-llm.
"""
from __future__ import annotations

import json

import httpx
import pytest

from gaitcoach import feedback as fb
from gaitcoach.pipeline import build_findings
from synth import make_runner

MODEL = "fake-model:1b"


@pytest.fixture(scope="module")
def judged():
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.35, cadence=150.0)[0], speed_ms=3.0, height_cm=175.0)
    assert f["verdict"]["level"] in ("possible", "likely")
    return f


@pytest.fixture(scope="module")
def refused():
    f, _ = build_findings(make_runner(view="front")[0])
    assert f["verdict"]["level"] == "inconclusive"
    return f


def _valid(f, rule):
    """The template's own sentences, traced to their facts: a reply in the format the model is asked for."""
    t = fb.template(f, rule)
    return {"sentences": fb.auto_trace(t["summary"], f, rule), "cue_ids": t["cue_ids"]}


def _text(reply):
    return " ".join(s["text"] for s in reply["sentences"])


INVALID_CUE = {"sentences": [{"text": "Your foot lands ahead of your hips.", "facts": ["reach"]}],
               "cue_ids": ["barefoot_drills"]}
INVALID_EMPTY = {"sentences": [], "cue_ids": []}


class FakeResponse:
    def __init__(self, content: str | None = None, status: int = 200, body=None):
        self.status_code, self._content, self._body = status, content, body

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request("POST", fb.OLLAMA_URL)
            raise httpx.HTTPStatusError(f"Server error '{self.status_code}'", request=req,
                                        response=httpx.Response(self.status_code, request=req))

    def json(self):
        if self._body is not None:
            return self._body
        return {"model": MODEL, "message": {"role": "assistant", "content": self._content}, "done": True}


class FakeOllama:
    """Replays a script of replies (dicts are JSON-encoded, exceptions are raised, FakeResponse returned as is)."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def __call__(self, url, timeout=None, json=None, **kw):
        self.calls.append({"url": url, "timeout": timeout, "json": json})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, FakeResponse):
            return item
        return FakeResponse(item if isinstance(item, str) else __import__("json").dumps(item))


@pytest.fixture
def ollama(monkeypatch):
    def install(*script):
        fake = FakeOllama(*script)
        monkeypatch.setattr(httpx, "post", fake)
        return fake
    return install


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access in a unit test")
    monkeypatch.setattr(httpx, "post", refuse)


# ---------------------------------------------------------------- accept

def test_valid_reply_is_accepted(ollama, judged, rule):
    reply = _valid(judged, rule)
    fake = ollama(reply)
    out = fb.ollama_feedback(judged, rule, MODEL, timeout=7.0)
    assert out["source"] == f"ollama:{MODEL}"
    assert out["summary"] == _text(reply) and out["cue_ids"] == reply["cue_ids"]
    assert out["trace"] == reply["sentences"]
    assert out["rejected"] == []
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"] == fb.OLLAMA_URL and call["timeout"] == 7.0
    body = call["json"]
    assert body["model"] == MODEL and body["stream"] is False and body["format"] == "json"
    assert [m["role"] for m in body["messages"]] == ["user"]


def test_prompt_carries_only_engine_facts(ollama, judged, rule):
    fake = ollama(_valid(judged, rule))
    fb.ollama_feedback(judged, rule, MODEL)
    prompt = fake.calls[0]["json"]["messages"][0]["content"]
    level = judged["verdict"]["level"]
    assert level in prompt
    # the facts are offered by id, with the engine's sentence for each
    for fid, fact in fb.fact_table(judged, rule).items():
        assert f'"{fid}": {json.dumps(fact["about"])}' in prompt, fid
    assert '"sentences"' in prompt and '"facts"' in prompt
    # the model is offered exactly the cues that fit the verdict, never the others
    for c in rule["cues"]:
        assert (f'"{c["id"]}"' in prompt) == (level in c["when"]), c["id"]


def test_whitespace_around_summary_is_trimmed(ollama, judged, rule):
    reply = _valid(judged, rule)
    padded = {**reply, "sentences": [{**s, "text": "  " + s["text"] + "\n"} for s in reply["sentences"]]}
    ollama(padded)
    assert fb.ollama_feedback(judged, rule, MODEL)["summary"] == _text(reply)


# ---------------------------------------------------------------- retry

@pytest.mark.parametrize("first", [INVALID_CUE, INVALID_EMPTY, {"text": "wrong keys"},
                                   {"sentences": [{"text": "Overstriding is possible.", "facts": ["verdict"]}],
                                    "cue_ids": "cadence_up"},
                                   {"summary": "Overstriding is possible in this clip.", "cue_ids": ["cadence_up"]}],
                         ids=["unknown_cue", "empty", "wrong_keys", "cue_ids_not_list", "untraced_summary"])
def test_invalid_then_valid_uses_the_retry(ollama, judged, rule, first):
    good = _valid(judged, rule)
    fake = ollama(first, good)
    out = fb.ollama_feedback(judged, rule, MODEL)
    assert out["source"] == f"ollama:{MODEL}" and out["summary"] == _text(good)
    assert len(out["rejected"]) == 1 and out["rejected"][0] and all(isinstance(e, str) for e in out["rejected"][0])
    assert len(fake.calls) == 2
    second = fake.calls[1]["json"]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert json.loads(second[1]["content"]) == first               # the model sees its own rejected reply
    assert any(err in second[2]["content"] for err in out["rejected"][0])   # and the reasons


# ---------------------------------------------------------------- fall back

def test_invalid_twice_falls_back_to_the_template(ollama, judged, rule):
    fake = ollama(INVALID_CUE, INVALID_EMPTY)
    out = fb.ollama_feedback(judged, rule, MODEL)
    t = fb.template(judged, rule)
    assert out["source"] == "template"
    assert out["summary"] == t["summary"] and out["cue_ids"] == t["cue_ids"]
    assert len(out["rejected"]) == 2 and all(out["rejected"])
    assert len(fake.calls) == 2                                      # one retry only


@pytest.mark.parametrize("error", [
    httpx.ConnectError("[Errno 61] Connection refused"),
    httpx.ReadTimeout("timed out"),
    FakeResponse(status=500),
    FakeResponse(status=404),
    FakeResponse(body={"error": "model not found"}),                 # no "message" key
    "this is not json",
], ids=["refused", "timeout", "http500", "http404", "no_message", "bad_json"])
def test_server_problems_fall_back_without_retrying(ollama, judged, rule, error):
    fake = ollama(error, _valid(judged, rule))
    out = fb.ollama_feedback(judged, rule, MODEL)
    assert out["source"] == "template"
    assert out["summary"] == fb.template(judged, rule)["summary"]
    assert len(fake.calls) == 1
    assert len(out["rejected"]) == 1 and len(out["rejected"][0]) == 1
    assert len(out["rejected"][0][0]) <= 200


def test_refused_clip_falls_back_to_refilm(ollama, refused, rule):
    ollama({"sentences": [{"text": "You are overstriding.", "facts": ["verdict"]}], "cue_ids": ["cadence_up"]},
           INVALID_CUE)
    out = fb.ollama_feedback(refused, rule, MODEL)
    assert out["source"] == "template" and out["cue_ids"] == ["refilm"]
    assert any("does not apply" in e or "cadence_up" in e for e in out["rejected"][0])


def test_llm_feedback_through_build_findings(ollama, rule):
    pose = make_runner(gait="treadmill", reach_ic=0.35)[0]
    plain, _ = build_findings(pose, speed_ms=3.0, height_cm=175.0)
    ollama(INVALID_CUE, _valid(plain, rule))
    f, _ = build_findings(pose, speed_ms=3.0, height_cm=175.0, llm_model=MODEL)
    assert f["feedback"]["source"] == f"ollama:{MODEL}"
    assert len(f["feedback"]["rejected"]) == 1
    assert [c["id"] for c in f["feedback"]["cues"]] == [c["id"] for c in plain["feedback"]["cues"]]
    json.dumps(f, allow_nan=False)


def test_server_down_through_build_findings(ollama, rule):
    ollama(httpx.ConnectError("refused"))
    f, _ = build_findings(make_runner(gait="treadmill")[0], llm_model=MODEL)
    assert f["feedback"]["source"] == "template" and f["feedback"]["rejected"]


# ---------------------------------------------------------------- the validator guarding the model

@pytest.mark.parametrize("text", ["Your foot lands 50 centimetres ahead of your hips.",
                                  "Your foot lands 500 mm ahead of your hips.",
                                  "Your foot lands 750 mm ahead of your hips."])
def test_validator_rejects_invented_round_numbers(judged, rule, text):
    errs = fb.validate({"summary": text, "cue_ids": ["cadence_up"]}, judged, rule)
    assert errs


def test_validator_rejects_an_invented_number(judged, rule):
    assert fb.validate({"summary": "Your foot lands 0.77 leg lengths ahead.", "cue_ids": []}, judged, rule)


# ---------------------------------------------------------------- live model (opt-in)

@pytest.fixture
def live_ollama(llm_model, monkeypatch):
    """Real httpx, a reachable server and an installed model, or a clear failure (these tests are opt-in)."""
    monkeypatch.undo()                     # restore the real httpx.post
    base = fb.OLLAMA_URL.rsplit("/api/", 1)[0]
    try:
        tags = httpx.get(f"{base}/api/tags", timeout=3.0).json()
    except Exception as e:                 # noqa: BLE001
        pytest.fail(f"--run-llm was given but Ollama is not reachable at {base}: {e}")
    names = {m.get("name") for m in tags.get("models", [])}
    if llm_model not in names:
        pytest.fail(f"model {llm_model!r} is not installed in Ollama (have: {sorted(names)}); use --llm-model")
    return llm_model


def _not_a_transport_error(out):
    flat = [e for errs in out.get("rejected", []) for e in errs]
    assert not any(e.startswith(("ConnectError", "ReadTimeout", "HTTPStatusError")) for e in flat), flat


@pytest.mark.llm
def test_live_model_output_is_validated_or_replaced(judged, rule, live_ollama):
    out = fb.ollama_feedback(judged, rule, live_ollama, timeout=180.0)
    _not_a_transport_error(out)
    assert out["summary"].strip()
    assert set(out["cue_ids"]) <= {c["id"] for c in rule["cues"]}
    if out["source"] == "template":
        assert out["rejected"], "a fallback must say why"
    else:
        assert out["source"] == f"ollama:{live_ollama}"
        assert fb.trace({"sentences": out["trace"], "cue_ids": out["cue_ids"]}, judged, rule) == []


@pytest.mark.llm
def test_live_model_on_a_refused_clip(refused, rule, live_ollama):
    out = fb.ollama_feedback(refused, rule, live_ollama, timeout=180.0)
    _not_a_transport_error(out)
    assert set(out["cue_ids"]) <= {"refilm"}
