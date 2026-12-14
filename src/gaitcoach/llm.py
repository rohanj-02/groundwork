"""Which language model words the feedback: a local Ollama model (the default) or a hosted API.

Only the wording comes from a model. The findings are computed on this machine, and a reply is shown only if
the checker in feedback.py passes it; otherwise the fixed template is used. A hosted provider receives the
prompt: the findings' numbers and the engine's own sentences. It never receives the video or any frame.

Settings, from flags first and then the environment:
  GAITCOACH_LLM_PROVIDER   ollama (default), openai or anthropic
  GAITCOACH_LLM_MODEL      the model name at that provider (or --llm)
  GAITCOACH_LLM_API_KEY    needed for openai and anthropic; read only from the environment
  GAITCOACH_LLM_BASE_URL   optional; "openai" speaks the OpenAI chat-completions format, so any server that
                           offers it (a hosted gateway, a local vLLM or llama.cpp server) works by its URL
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Mapping

ENV_PROVIDER, ENV_MODEL = "GAITCOACH_LLM_PROVIDER", "GAITCOACH_LLM_MODEL"
ENV_KEY, ENV_BASE = "GAITCOACH_LLM_API_KEY", "GAITCOACH_LLM_BASE_URL"
PROVIDERS = {
    "ollama": {"base_url": "http://127.0.0.1:11434", "needs_key": False},
    "openai": {"base_url": "https://api.openai.com/v1", "needs_key": True},
    "anthropic": {"base_url": "https://api.anthropic.com", "needs_key": True},
}
ANTHROPIC_VERSION = "2023-06-01"
MAX_TOKENS = 1024
TEMPERATURE = 0.2


class LLMConfigError(ValueError):
    """Settings that cannot work, said in one sentence (the CLI shows it as a usage error)."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    base_url: str
    api_key: str | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def hosted(self) -> bool:
        return self.provider != "ollama"


def config_from(env: Mapping[str, str] = os.environ, provider: str | None = None,
                model: str | None = None) -> LLMConfig | None:
    """The backend to use, or None for the fixed template (no provider and no model asked for)."""
    asked = provider or env.get(ENV_PROVIDER)
    name = (asked or "ollama").strip().lower()
    if name not in PROVIDERS:
        raise LLMConfigError(f"unknown language-model provider {name!r}; use one of {', '.join(PROVIDERS)}")
    model = model or env.get(ENV_MODEL)
    if not model:
        if not asked:
            return None
        raise LLMConfigError(f"no model named for {name}: pass --llm MODEL or set {ENV_MODEL}")
    # A key sourced from a file saved with CRLF line endings ends in "\r": strip it. Anything else that cannot go
    # in an HTTP header is refused here, because the transport's error would quote the header, key and all.
    key = (env.get(ENV_KEY) or "").strip() or None
    if PROVIDERS[name]["needs_key"] and not key:
        raise LLMConfigError(f"{name} needs an API key: set {ENV_KEY} in the environment")
    if PROVIDERS[name]["needs_key"] and not _HEADER_SAFE.fullmatch(key):
        raise LLMConfigError(f"{ENV_KEY} holds a space, a control character or a non-ASCII character; set it to "
                             "the key alone")
    base = (env.get(ENV_BASE) or PROVIDERS[name]["base_url"]).rstrip("/")
    return LLMConfig(name, model, base, key if PROVIDERS[name]["needs_key"] else None)


_HEADER_SAFE = re.compile(r"[\x21-\x7e]+")          # printable ASCII, no spaces: what a key can be


class LLMCallError(Exception):
    """Stands in for an exception whose message held the key and could not be cleaned."""


def _key_forms(key: str) -> list[str]:
    """The key as an error message may show it: as set, stripped, or escaped ("...\\r", b'...'), longest first."""
    forms = {key, key.strip(), repr(key)[1:-1], repr(key.encode("utf-8", "backslashreplace"))[2:-1]}
    return sorted((f for f in forms if f.strip()), key=len, reverse=True)


def _scrub(cfg: LLMConfig, e: Exception) -> Exception:
    """The same exception with the key cut out of its message, whatever the server or the transport quoted."""
    if not cfg.api_key:
        return e
    forms = _key_forms(cfg.api_key)

    def cut(text: str) -> str:
        for f in forms:
            text = text.replace(f, "[key]")
        return text
    if any(f in str(e) for f in forms) or any(f in str(a) for a in e.args for f in forms):
        e.args = tuple(cut(str(a)) for a in e.args) or ("[key]",)
        if any(f in str(e) for f in forms):               # a message not built from args
            return LLMCallError(f"{type(e).__name__} (message withheld: it quoted the API key)")
    return e


def describe_error(cfg: LLMConfig, e: Exception) -> str:
    """One line for findings["feedback"]["rejected"] when a call fails.

    For a hosted provider only the exception type and HTTP status are kept, plus the message of a reply that could
    not be read (ValueError, KeyError and the like, which come from parsing the answer, not from the request):
    a transport error can quote the request's headers, and they carry the key."""
    name = type(e).__name__
    if not cfg.hosted:
        return f"{name}: {_scrub(cfg, e)}"[:200]
    status = getattr(getattr(e, "response", None), "status_code", None)
    if isinstance(status, int):
        return f"{name}: HTTP {status}"
    if isinstance(e, (ValueError, KeyError, IndexError, TypeError)):
        return f"{name}: {_scrub(cfg, e)}"[:200]
    return name


def chat(cfg: LLMConfig, messages: list[dict], timeout: float = 120.0) -> str:
    """Send a conversation and return the reply's text. Raises on network, HTTP or format problems."""
    import httpx

    if cfg.provider == "ollama":
        url, headers = f"{cfg.base_url}/api/chat", {}
        body = {"model": cfg.model, "messages": messages, "stream": False, "format": "json",
                "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS}}
    elif cfg.provider == "openai":
        url, headers = f"{cfg.base_url}/chat/completions", {"Authorization": f"Bearer {cfg.api_key}"}
        body = {"model": cfg.model, "messages": messages, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
                "response_format": {"type": "json_object"}}
    elif cfg.provider == "anthropic":
        url = f"{cfg.base_url}/v1/messages"
        headers = {"x-api-key": cfg.api_key or "", "anthropic-version": ANTHROPIC_VERSION}
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {"model": cfg.model, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                "messages": [m for m in messages if m["role"] != "system"]}
        if system:
            body["system"] = system
    else:
        raise LLMConfigError(f"unknown language-model provider {cfg.provider!r}")
    try:
        r = httpx.post(url, json=body, headers=headers, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        if cfg.provider == "ollama":
            return data["message"]["content"]
        if cfg.provider == "openai":
            return data["choices"][0]["message"]["content"]
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
    except Exception as e:
        raise _scrub(cfg, e) from None


def reply_json(text: str) -> dict:
    """The JSON object in a reply, allowing for code fences or a sentence around it."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        obj = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("reply holds no JSON object") from None
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj
