"""llm.py: choosing a language-model backend, and what goes over the wire. httpx is mocked; no network, no keys."""
from __future__ import annotations

import json

import httpx
import pytest

from gaitcoach import feedback as fb
from gaitcoach import llm
from gaitcoach.cli import main
from gaitcoach.llm import LLMConfig, LLMConfigError, config_from
from gaitcoach.pipeline import build_findings
from synth import make_runner

KEY = "sk-test-not-a-real-key-0123456789"
MSGS = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi as JSON."},
        {"role": "assistant", "content": "{}"}, {"role": "user", "content": "Again."}]


class Resp:
    def __init__(self, body: dict, status: int = 200):
        self.status_code, self.body = status, body

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request("POST", "https://example.invalid/x")
            raise httpx.HTTPStatusError(f"Client error '{self.status_code}' (key {KEY})", request=req,
                                        response=httpx.Response(self.status_code, request=req))

    def json(self):
        return self.body


class Wire:
    """Records every request; answers from a script."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, url, json=None, headers=None, timeout=None, **kw):
        self.calls.append({"url": url, "json": json, "headers": headers or {}, "timeout": timeout})
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        return a


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access in a unit test")
    monkeypatch.setattr(httpx, "post", refuse)


@pytest.fixture
def wire(monkeypatch):
    def install(*answers):
        w = Wire(*answers)
        monkeypatch.setattr(httpx, "post", w)
        return w
    return install


# ---------------------------------------------------------------- choosing a backend

def test_default_is_still_ollama():
    assert config_from({}) is None                                 # nothing asked for: the fixed template
    cfg = config_from({}, model="llama3.1:8b")
    assert cfg == LLMConfig("ollama", "llama3.1:8b", "http://127.0.0.1:11434", None)
    assert cfg.label == "ollama:llama3.1:8b" and not cfg.hosted


def test_environment_chooses_a_hosted_provider():
    env = {"GAITCOACH_LLM_PROVIDER": "OpenAI", "GAITCOACH_LLM_MODEL": "some-model", "GAITCOACH_LLM_API_KEY": KEY}
    cfg = config_from(env)
    assert (cfg.provider, cfg.model, cfg.base_url, cfg.api_key) == ("openai", "some-model", "https://api.openai.com/v1", KEY)
    assert cfg.hosted and cfg.label == "openai:some-model"
    assert config_from(env, provider="anthropic").base_url == "https://api.anthropic.com"
    assert config_from(env, model="other").model == "other"               # flags win over the environment
    assert config_from({**env, "GAITCOACH_LLM_BASE_URL": "https://llm.example/v1/"}).base_url == "https://llm.example/v1"


@pytest.mark.parametrize("env, provider, model, match", [
    ({}, "openai", "m", "API key"),
    ({"GAITCOACH_LLM_PROVIDER": "anthropic", "GAITCOACH_LLM_MODEL": "m"}, None, None, "API key"),
    ({"GAITCOACH_LLM_API_KEY": KEY}, "openai", None, "no model"),
    ({"GAITCOACH_LLM_PROVIDER": "ollama"}, None, None, "no model"),
    ({}, "gemini-direct", "m", "unknown"),
])
def test_incomplete_settings_are_refused_in_one_sentence(env, provider, model, match):
    with pytest.raises(LLMConfigError, match=match) as e:
        config_from(env, provider=provider, model=model)
    assert "\n" not in str(e.value) and KEY not in str(e.value)


def test_key_is_not_in_repr():
    cfg = LLMConfig("openai", "m", "https://api.openai.com/v1", KEY)
    assert KEY not in repr(cfg) and KEY not in str(cfg)


# ---------------------------------------------------------------- the wire

def test_ollama_request(wire):
    w = wire(Resp({"message": {"role": "assistant", "content": '{"a": 1}'}}))
    out = llm.chat(LLMConfig("ollama", "llama3.1:8b", "http://127.0.0.1:11434"), MSGS[1:2], timeout=5)
    assert out == '{"a": 1}'
    c = w.calls[0]
    assert c["url"] == "http://127.0.0.1:11434/api/chat" and c["timeout"] == 5
    assert c["json"]["model"] == "llama3.1:8b" and c["json"]["format"] == "json" and c["json"]["stream"] is False
    assert c["json"]["messages"] == MSGS[1:2]
    assert c["json"]["options"]["num_predict"] == llm.MAX_TOKENS          # a runaway reply is cut off at the source
    assert "Authorization" not in c["headers"] and "x-api-key" not in c["headers"]


def test_openai_compatible_request(wire):
    w = wire(Resp({"choices": [{"message": {"role": "assistant", "content": '{"a": 1}'}}]}))
    out = llm.chat(LLMConfig("openai", "some-model", "https://llm.example/v1", KEY), MSGS, timeout=5)
    assert out == '{"a": 1}'
    c = w.calls[0]
    assert c["url"] == "https://llm.example/v1/chat/completions"
    assert c["headers"]["Authorization"] == f"Bearer {KEY}"
    assert c["json"]["model"] == "some-model" and c["json"]["messages"] == MSGS
    assert c["json"]["response_format"] == {"type": "json_object"}
    assert c["json"]["max_tokens"] == llm.MAX_TOKENS


def test_anthropic_request(wire):
    w = wire(Resp({"content": [{"type": "text", "text": '{"a": '}, {"type": "text", "text": "1}"}],
                   "stop_reason": "end_turn"}))
    out = llm.chat(LLMConfig("anthropic", "some-model", "https://api.anthropic.com", KEY), MSGS, timeout=5)
    assert out == '{"a": 1}'
    c = w.calls[0]
    assert c["url"] == "https://api.anthropic.com/v1/messages"
    assert c["headers"]["x-api-key"] == KEY and c["headers"]["anthropic-version"] == "2023-06-01"
    assert c["json"]["model"] == "some-model" and c["json"]["max_tokens"] > 0
    assert c["json"]["system"] == "Be brief."
    assert c["json"]["messages"] == MSGS[1:]                      # the system text is not a message


@pytest.mark.parametrize("text, expect", [
    ('{"summary": "x"}', {"summary": "x"}),
    ('```json\n{"summary": "x"}\n```', {"summary": "x"}),
    ('Here you go:\n{"summary": "x"} Thanks.', {"summary": "x"}),
])
def test_reply_json_tolerates_fences_and_chatter(text, expect):
    assert llm.reply_json(text) == expect


def test_reply_json_rejects_non_objects():
    with pytest.raises(ValueError):
        llm.reply_json("no json here")
    with pytest.raises(ValueError):
        llm.reply_json("[1, 2]")


def test_http_errors_never_carry_the_key(wire):
    wire(Resp({}, status=401))
    with pytest.raises(httpx.HTTPStatusError) as e:
        llm.chat(LLMConfig("openai", "m", "https://llm.example/v1", KEY), MSGS[1:2], timeout=5)
    assert KEY not in str(e.value)


# ---------------------------------------------------------------- through the feedback and the CLI

@pytest.fixture(scope="module")
def judged():
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.35)[0], speed_ms=3.0, height_cm=175.0)
    return f


def _openai(content: str) -> Resp:
    return Resp({"choices": [{"message": {"role": "assistant", "content": content}}]})


def test_hosted_reply_goes_through_the_same_checker(wire, judged, rule):
    bad = {"sentences": [{"text": "Your foot lands 40 cm ahead of your hips.", "facts": ["reach"]}],
           "cue_ids": ["barefoot_drills"]}
    t = fb.template(judged, rule)
    good = {"sentences": fb.auto_trace(t["summary"], judged, rule), "cue_ids": t["cue_ids"]}
    w = wire(_openai(json.dumps(bad)), _openai(json.dumps(good)))
    out = fb.llm_feedback(judged, rule, LLMConfig("openai", "some-model", "https://llm.example/v1", KEY))
    assert out["source"] == "openai:some-model" and out["summary"] == t["summary"]
    assert len(out["rejected"]) == 1 and any("barefoot_drills" in r for r in out["rejected"][0])
    assert "rejected for" in w.calls[1]["json"]["messages"][-1]["content"]


def test_api_key_never_reaches_findings_or_errors(wire, judged, rule):
    wire(Resp({}, status=401))
    out = fb.llm_feedback(judged, rule, LLMConfig("openai", "some-model", "https://llm.example/v1", KEY))
    assert out["source"] == "template" and out["rejected"]
    assert KEY not in json.dumps(out)
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.35)[0], speed_ms=3.0,
                          llm_model=LLMConfig("openai", "some-model", "https://llm.example/v1", KEY))
    assert KEY not in json.dumps(f)


def test_cli_hosted_provider_without_key_is_a_usage_error(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GAITCOACH_LLM_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        main(["analyze", str(tmp_path / "clip.mov"), "--llm", "some-model", "--llm-provider", "openai"])
    assert e.value.code == 2
    assert "GAITCOACH_LLM_API_KEY" in capsys.readouterr().err


# ---------------------------------------------------------------- a key with a stray line ending (finding 6)

def _header_error(value: str) -> httpx.LocalProtocolError:
    """The error httpx raises for an illegal header value, built by h11 itself (no socket needed)."""
    import h11
    try:
        h11.Request(method="POST", target="/v1/chat/completions", headers=[("Host", "llm.example"),
                                                                           ("Authorization", value)])
    except h11.LocalProtocolError as e:
        return httpx.LocalProtocolError(str(e))
    raise AssertionError("h11 accepted the header")


@pytest.mark.parametrize("raw", [KEY + "\r", KEY + "\n", KEY + "\r\n", " " + KEY + " "])
def test_a_key_read_from_a_crlf_file_is_stripped(raw):
    env = {"GAITCOACH_LLM_PROVIDER": "openai", "GAITCOACH_LLM_MODEL": "m", "GAITCOACH_LLM_API_KEY": raw}
    assert config_from(env).api_key == KEY


@pytest.mark.parametrize("raw", [KEY[:10] + "\r" + KEY[10:], KEY[:10] + " " + KEY[10:], KEY + "é", "\r\n"])
def test_a_key_that_cannot_be_a_header_value_is_refused_without_quoting_it(raw):
    env = {"GAITCOACH_LLM_PROVIDER": "openai", "GAITCOACH_LLM_MODEL": "m", "GAITCOACH_LLM_API_KEY": raw}
    with pytest.raises(LLMConfigError) as e:
        config_from(env)
    assert "GAITCOACH_LLM_API_KEY" in str(e.value) and KEY[:10] not in str(e.value) and "\n" not in str(e.value)


@pytest.mark.parametrize("bad", ["\r", "\n"])
def test_a_header_error_quoting_the_key_is_scrubbed(wire, bad):
    cfg = LLMConfig("openai", "m", "https://llm.example/v1", KEY + bad)   # built directly, past config_from
    err = _header_error(f"Bearer {KEY}{bad}")
    assert KEY in str(err)                                              # h11 quotes it, escaped
    wire(err)
    with pytest.raises(httpx.LocalProtocolError) as e:
        llm.chat(cfg, MSGS[1:2], timeout=5)
    assert KEY not in str(e.value) and KEY[:12] not in str(e.value)


def test_hosted_transport_errors_keep_only_their_type_and_status(wire, judged, rule):
    cfg = LLMConfig("openai", "some-model", "https://llm.example/v1", KEY + "\r")
    wire(_header_error(f"Bearer {KEY}\r"))
    out = fb.llm_feedback(judged, rule, cfg)
    assert out["source"] == "template" and out["rejected"] == [["LocalProtocolError"]]
    assert KEY[:12] not in json.dumps(out)
    wire(Resp({}, status=401))
    assert fb.llm_feedback(judged, rule, cfg)["rejected"] == [["HTTPStatusError: HTTP 401"]]
    wire(_openai("not json"))
    assert fb.llm_feedback(judged, rule, cfg)["rejected"][0][0].startswith("ValueError: ")
    f, _ = build_findings(make_runner(gait="treadmill", reach_ic=0.35)[0], speed_ms=3.0, llm_model=cfg)
    assert KEY[:12] not in json.dumps(f)


def test_a_huge_rejected_reply_is_not_sent_back_whole(wire, judged, rule):
    huge = json.dumps({"sentences": [{"text": "x" * 50000, "facts": ["verdict"]}], "cue_ids": []})
    w = wire(_openai(huge), _openai(huge))
    out = fb.llm_feedback(judged, rule, LLMConfig("openai", "some-model", "https://llm.example/v1", KEY))
    assert out["source"] == "template" and out["rejected"] == [["summary too long"], ["summary too long"]]
    echoed = [m["content"] for m in w.calls[1]["json"]["messages"] if m["role"] == "assistant"]
    assert echoed and all(len(c) <= fb.MAX_REPLY_ECHO for c in echoed)
