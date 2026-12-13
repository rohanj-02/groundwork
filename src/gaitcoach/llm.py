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
    key = env.get(ENV_KEY) or None
    if PROVIDERS[name]["needs_key"] and not key:
        raise LLMConfigError(f"{name} needs an API key: set {ENV_KEY} in the environment")
    base = (env.get(ENV_BASE) or PROVIDERS[name]["base_url"]).rstrip("/")
    return LLMConfig(name, model, base, key if PROVIDERS[name]["needs_key"] else None)


def _scrub(cfg: LLMConfig, e: Exception) -> Exception:
    """The same exception with the key cut out of its message, whatever the server echoed back."""
    if cfg.api_key and cfg.api_key in str(e):
        e.args = tuple(str(a).replace(cfg.api_key, "[key]") for a in e.args) or ("[key]",)
    return e


def chat(cfg: LLMConfig, messages: list[dict], timeout: float = 120.0) -> str:
    """Send a conversation and return the reply's text. Raises on network, HTTP or format problems."""
    import httpx

    if cfg.provider == "ollama":
        url, headers = f"{cfg.base_url}/api/chat", {}
        body = {"model": cfg.model, "messages": messages, "stream": False, "format": "json",
                "options": {"temperature": TEMPERATURE}}
    elif cfg.provider == "openai":
        url, headers = f"{cfg.base_url}/chat/completions", {"Authorization": f"Bearer {cfg.api_key}"}
        body = {"model": cfg.model, "messages": messages, "temperature": TEMPERATURE,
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
