"""Thin HTTP clients for the three providers. No SDKs: one small, testable request each.

API keys travel in headers only (never in a URL, where proxies and logs would keep them).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import httpx

from proofcell.core.exceptions import ProofCellError


class LLMError(ProofCellError):
    """A provider call failed; the router moves on to the next candidate."""


class BadReplyError(LLMError):
    """The provider works, but the model wrote nothing usable. Waiting does not help, asking differently may."""


@dataclass
class Reply:
    text: str
    model: str
    provider: str
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0


def family(model: str) -> str:
    """Model lineage. The critic must come from another family than the generator."""
    name = model.lower().split(":", 1)[-1] if model.lower().startswith(("gemini:", "groq:", "ollama:")) else model.lower()
    if "deepseek" in name:
        return "deepseek"
    for key, fam in (("gemini", "gemini"), ("gemma", "gemini"), ("llama", "llama"), ("qwen", "qwen"), ("mistral", "mistral"),
                     ("mixtral", "mistral"), ("gpt", "gpt")):
        if key in name:
            return fam
    return name.split("-")[0]


class _Client:
    provider = ""
    external = True

    def __init__(self, timeout: float = 60, transport: httpx.BaseTransport | None = None):
        self.http = httpx.Client(timeout=timeout, transport=transport)

    def _post(self, url: str, body: dict, headers: dict | None = None) -> tuple[dict, float]:
        start = time.perf_counter()
        try:
            r = self.http.post(url, json=body, headers=headers or {})
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.provider}: {type(exc).__name__}") from exc
        if r.status_code != 200:
            if "token repeat limit" in r.text:  # how Ollama ends a model that writes the same token forever
                raise BadReplyError(f"{self.provider}: endless repetition")
            raise LLMError(f"{self.provider}: HTTP {r.status_code}")  # body not echoed: it can repeat the prompt
        return r.json(), time.perf_counter() - start


class GeminiClient(_Client):
    provider = "gemini"

    def __init__(self, api_key: str, **kw):
        super().__init__(**kw)
        self._key = api_key

    def complete(self, model: str, system: str, user: str, schema: dict | None = None, max_tokens: int = 1024,
                 images: list[str] | None = None, temperature: float = 0, seed: int = 42) -> Reply:
        """`images` are base64 PNG crops (visual verification)."""
        parts = [{"text": user}] + [{"inline_data": {"mime_type": "image/png", "data": i}} for i in images or []]
        config: dict = {"temperature": temperature, "maxOutputTokens": max_tokens} | ({"seed": seed} if temperature else {})
        if schema:
            config |= {"responseMimeType": "application/json", "responseJsonSchema": schema}
        data, sec = self._post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                               {"systemInstruction": {"parts": [{"text": system}]}, "generationConfig": config,
                                "contents": [{"role": "user", "parts": parts}]}, {"x-goog-api-key": self._key})
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as exc:
            raise LLMError("gemini: empty or blocked response") from exc
        use = data.get("usageMetadata", {})
        return Reply(text, model, self.provider, use.get("promptTokenCount", 0), use.get("candidatesTokenCount", 0), sec)


class GroqClient(_Client):
    provider = "groq"

    def __init__(self, api_key: str, base_url: str = "https://api.groq.com/openai/v1", **kw):
        super().__init__(**kw)
        self._key, self.base_url = api_key, base_url

    def complete(self, model: str, system: str, user: str, schema: dict | None = None, max_tokens: int = 1024,
                 images: list[str] | None = None, temperature: float = 0, seed: int = 42) -> Reply:
        if images:
            raise LLMError("groq: images are not routed here")
        body: dict = {"model": model, "temperature": temperature, "max_tokens": max_tokens, **({"seed": seed} if temperature else {}),
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in model:  # a reasoning model: its hidden reasoning is paid from the same output limit
            body |= {"reasoning_effort": "low", "max_tokens": max_tokens + 1000}
        if schema:
            body["response_format"] = {"type": "json_object"}
        data, sec = self._post(f"{self.base_url}/chat/completions", body, {"Authorization": f"Bearer {self._key}"})
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError("groq: empty response") from exc
        use = data.get("usage", {})
        return Reply(text, model, self.provider, use.get("prompt_tokens", 0), use.get("completion_tokens", 0), sec)


class OllamaClient(_Client):
    provider = "ollama"
    external = False  # nothing leaves the machine

    def __init__(self, base_url: str = "http://localhost:11434", num_ctx: int = 4096, keep_alive: str = "5m", **kw):
        super().__init__(**kw)
        self.base_url, self.num_ctx, self.keep_alive = base_url.rstrip("/"), num_ctx, keep_alive

    def models(self) -> list[str]:
        try:
            return [m["name"] for m in self.http.get(f"{self.base_url}/api/tags", timeout=3).json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return []

    def yes_probability(self, model: str, messages: list[dict]) -> float | None:
        """P(yes) against P(no) as the next word of a chat. None if the server returns no log probabilities."""
        data, _ = self._post(f"{self.base_url}/api/chat", {
            "model": model, "stream": False, "keep_alive": self.keep_alive, "logprobs": True, "top_logprobs": 20, "messages": messages,
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.num_ctx, "num_predict": 1}})
        first = (data.get("logprobs") or [{}])[0].get("top_logprobs") or []
        p = {w: sum(math.exp(t["logprob"]) for t in first if t["token"].strip().lower() == w) for w in ("yes", "no")}
        return p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] > 0 else None

    def complete(self, model: str, system: str, user: str, schema: dict | None = None, max_tokens: int = 1024,
                 images: list[str] | None = None, temperature: float = 0, seed: int = 42) -> Reply:
        if images:
            raise LLMError("ollama: no vision model is configured")
        body: dict = {"model": model, "stream": False, "keep_alive": self.keep_alive,
                      "options": {"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx, "num_predict": max_tokens},
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema  # grammar-constrained decoding
        data, sec = self._post(f"{self.base_url}/api/chat", body)
        return Reply(data.get("message", {}).get("content", ""), model, self.provider, data.get("prompt_eval_count", 0),
                     data.get("eval_count", 0), sec)
