"""Role-based multi-LLM router: fallback order, JSON schema enforcement, cache, daily token budget.

Roles and their candidate models are configured in configs/base.yaml (`llm.roles`). A candidate is
skipped when its key is missing, its budget is spent, or it belongs to an excluded model family.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from proofcell.core.config import Settings, get_settings
from proofcell.core.logger import get_logger
from proofcell.llm.clients import BadReplyError, GeminiClient, GroqClient, LLMError, OllamaClient, family
from proofcell.security.pii import mask

log = get_logger("llm")


class LLMUnavailableError(LLMError):
    """No configured model could answer. Callers fall back to deterministic behaviour or abstain."""

    def __init__(self, message: str, bad_reply: bool = False):
        super().__init__(message)
        self.bad_reply = bad_reply  # every model was reachable and failed at this question, so a retry gives the same


@dataclass
class Routed:
    text: str
    model: str
    parsed: BaseModel | None = None
    cached: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    attempts: list[str] = field(default_factory=list)
    masked: dict[str, int] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return family(self.model)

    def meta(self) -> dict:
        return {"model": self.model, "cached": self.cached, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "seconds": round(self.seconds, 2), "attempts": self.attempts, "masked": self.masked}


class CallStore:
    """SQLite: response cache plus a usage ledger for budgets and monitoring."""

    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, text TEXT, tokens_in INT, tokens_out INT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS usage (at TEXT, day TEXT, role TEXT, provider TEXT, model TEXT, "
                            "prompt_version TEXT, tokens_in INT, tokens_out INT, seconds REAL, ok INT)")

    def get(self, key: str):
        with self.lock:
            return self.db.execute("SELECT text, tokens_in, tokens_out FROM cache WHERE key=?", (key,)).fetchone()

    def put(self, key: str, text: str, tin: int, tout: int) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)", (key, text, tin, tout))

    def log(self, role, provider, model, version, tin, tout, seconds, ok) -> None:
        now = datetime.now(UTC)
        with self.lock, self.db:
            self.db.execute("INSERT INTO usage VALUES (?,?,?,?,?,?,?,?,?,?)", (
                now.isoformat(timespec="seconds"), now.date().isoformat(), role, provider, model, version, tin, tout, seconds,
                int(ok)))

    def spent_today(self, provider: str) -> int:
        day = datetime.now(UTC).date().isoformat()
        with self.lock:
            return self.db.execute("SELECT COALESCE(SUM(tokens_in + tokens_out), 0) FROM usage WHERE provider=? AND day=?",
                                   (provider, day)).fetchone()[0]


@lru_cache(maxsize=1)
def prompts() -> dict:
    return yaml.safe_load((get_settings().root / "configs" / "prompts.yaml").read_text(encoding="utf-8"))


def render(name: str, **values: str) -> tuple[str, str]:
    """(prompt text, version). `{{name}}` placeholders, so JSON braces in a template need no escaping."""
    p = prompts()[name]
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(values[m.group(1)]), p["template"])
    return text, f"{name}@{p['version']}"


def extract_json(text: str) -> dict:
    """First JSON object in a reply. Tolerates code fences and prose around it, nothing more."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("reply is not a JSON object")
    return value


class Router:
    def __init__(self, settings: Settings | None = None, clients: dict | None = None, store: CallStore | None = None):
        self.s = settings or get_settings()
        self.cfg = self.s.llm
        self.store = store or CallStore(self.s.paths.data_dir / "llm_calls.db")
        self.clients = clients if clients is not None else self._default_clients()
        self._cooldown: dict[str, float] = {}

    def _default_clients(self) -> dict:
        out: dict = {}
        if key := self.s.gemini_api_key.get_secret_value():
            out["gemini"] = GeminiClient(key, timeout=self.cfg.timeout_s)
        if key := self.s.groq_api_key.get_secret_value():
            out["groq"] = GroqClient(key, timeout=self.cfg.timeout_s)
        if self.cfg.ollama_enabled:
            local = OllamaClient(self.cfg.ollama_url, self.cfg.ollama_num_ctx, timeout=self.cfg.local_timeout_s)
            if local.models():
                out["ollama"] = local
        return out

    def candidates(self, role: str, exclude_family: str | None = None, allow_external: bool = True) -> list[tuple[str, str]]:
        out = []
        for spec in self.cfg.roles.get(role, []):
            provider, model = spec.split(":", 1)
            client = self.clients.get(provider)
            if client is None or (exclude_family and family(model) == exclude_family):
                continue
            if client.external and (not allow_external or self.store.spent_today(provider) >= self.cfg.daily_token_budget):
                continue
            if self._cooldown.get(spec, 0) > time.monotonic():
                continue
            out.append((provider, model))
        return out

    def available(self, role: str, exclude_family: str | None = None) -> bool:
        return bool(self.candidates(role, exclude_family))

    def ask(self, role: str, system: str, user: str, schema: type[BaseModel] | None = None, version: str = "",
            exclude_family: str | None = None, max_tokens: int | None = None, images: list[str] | None = None,
            use_cache: bool = True, temperature: float = 0.0, seed: int = 42) -> Routed:
        attempts: list[str] = []
        bad = 0
        spec = schema.model_json_schema() if schema else None
        limit = max_tokens or self.cfg.max_output_tokens
        for provider, model in self.candidates(role, exclude_family):
            client = self.clients[provider]
            masked: dict[str, int] = {}
            text_user, text_system = user, system
            if client.external:  # masking is applied here, once, so no caller can forget it
                text_user, masked = mask(user)
                text_system, _ = mask(system)
            if spec and provider == "groq":
                text_system += "\nReply with one JSON object that follows this JSON schema:\n" + json.dumps(spec)
            sampling = [temperature, seed] if temperature else []  # greedy calls keep their earlier cache keys
            key = hashlib.sha256(json.dumps([provider, model, version, text_system, text_user, spec, limit, images or [], *sampling],
                                            sort_keys=True).encode()).hexdigest()
            hit = self.store.get(key) if use_cache else None
            if hit:
                try:
                    parsed = schema.model_validate(extract_json(hit[0])) if schema else None
                    return Routed(hit[0], f"{provider}:{model}", parsed, True, hit[1], hit[2], 0.0, attempts, masked)
                except (ValueError, ValidationError):
                    pass
            prompt = text_user
            for repair in (False, True):
                try:
                    r = client.complete(model, text_system, prompt, spec, limit, images, **({"temperature": temperature, "seed": seed} if temperature else {}))
                except BadReplyError as exc:
                    self.store.log(role, provider, model, version, 0, 0, 0.0, False)
                    attempts.append(str(exc))
                    bad += 1
                    prompt = f"{text_user}\n\nYour previous reply was not usable. Reply briefly."
                    continue
                except LLMError as exc:
                    self.store.log(role, provider, model, version, 0, 0, 0.0, False)
                    attempts.append(str(exc))
                    self._cooldown[f"{provider}:{model}"] = time.monotonic() + self.cfg.cooldown_s
                    log.warning(f"{role}: {exc}; trying the next model")
                    break
                self.store.log(role, provider, model, version, r.tokens_in, r.tokens_out, r.seconds, True)
                try:
                    parsed = schema.model_validate(extract_json(r.text)) if schema else None
                except (ValueError, ValidationError) as exc:
                    attempts.append(f"{provider}:{model}: invalid JSON ({type(exc).__name__})")
                    bad += 1
                    prompt = f"{text_user}\n\nYour previous reply did not follow the JSON schema. Reply with valid JSON only."
                    if repair:
                        log.warning(f"{role}: {provider}:{model} broke the JSON schema twice")
                    continue
                self.store.put(key, r.text, r.tokens_in, r.tokens_out)
                return Routed(r.text, f"{provider}:{model}", parsed, False, r.tokens_in, r.tokens_out, r.seconds, attempts, masked)
        raise LLMUnavailableError(f"No model available for role {role!r}" + (f": {'; '.join(attempts)}" if attempts else ""),
                                  bad_reply=0 < bad == len(attempts))
