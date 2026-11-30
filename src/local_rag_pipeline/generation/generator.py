"""Generate an answer with a local Ollama model, on the CPU only, and time it.

Talks to Ollama's /api/chat with the Python standard library, like the embedder and the
proof of concept, and always sends num_gpu from the config (0 = CPU only, D2). The answer is
streamed, so time to first token (TTFT) can be measured and the command line can show the
answer as it is written.

Timings, and why each is measured the way it is:
- ttft_s       request sent -> first piece of visible answer text. Thinking text (qwen3.5 with
               thinking on) does not count, because the user sees nothing until the answer starts.
- load_s       time Ollama spent loading the model into RAM (0 when it was already loaded).
- prefill_tps  prompt tokens / prompt processing time, from Ollama's own counters, so it is
               not affected by connection or Python overhead.
- gen_tps      answer tokens / generation time, also from Ollama's counters.
- words_per_s  answer words / the same generation time. Each model has its own tokenizer, so
               the same answer can be a different number of tokens; words are a fairer unit for
               comparing models. With thinking on, generation time also covers the thinking
               tokens, so words_per_s drops; benchmarks run with thinking off (D1).
- total_s      request sent -> stream finished, measured here (wall clock).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

NS = 1e9  # Ollama reports durations in nanoseconds


class GenerationError(RuntimeError):
    """Raised when Ollama can't produce an answer (not running, model missing, other errors)."""


@dataclass
class Generation:
    model: str
    answer: str
    ttft_s: float | None          # None if the model produced no visible answer text
    load_s: float
    prefill_tps: float | None     # None when Ollama reports no prompt processing time
    gen_tps: float | None
    words_per_s: float | None
    prompt_tokens: int
    answer_tokens: int
    total_s: float
    thinking_chars: int = 0       # length of any reasoning text the model produced
    hit_max_tokens: bool = False  # True if the answer was cut off at max_tokens

    @property
    def answer_words(self) -> int:
        return len(self.answer.split())


class OllamaGenerator:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", num_gpu: int = 0,
                 num_ctx: int = 4096, temperature: float = 0.0, seed: int = 42, max_tokens: int = 512,
                 keep_alive: str = "10m", think: bool | None = None, timeout: float = 900):
        self.model = model
        self.host = host.rstrip("/")
        self.num_gpu = num_gpu
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.keep_alive = keep_alive
        self.think = think
        self.timeout = timeout

    @classmethod
    def from_config(cls, cfg, **overrides) -> OllamaGenerator:
        """Build from a loaded Config; `overrides` (e.g. model=..., think=...) replace config values."""
        gen = cfg.generation
        settings = {
            "model": gen.model, "host": cfg.ollama.host, "num_gpu": cfg.ollama.num_gpu,
            "num_ctx": gen.num_ctx, "temperature": gen.temperature, "seed": gen.seed,
            "max_tokens": gen.max_tokens, "keep_alive": gen.keep_alive, "think": gen.think,
        }
        settings.update(overrides)
        return cls(**settings)

    # ------------------------------------------------------------------ public API

    def payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """The exact request body sent to /api/chat (kept separate so it can be saved with results)."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_gpu": self.num_gpu,        # CPU-only when 0 (D2)
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
                "temperature": self.temperature,
                "seed": self.seed,
            },
        }
        if self.think is not None:  # only sent when set, so models without a thinking mode aren't affected
            body["think"] = self.think
        return body

    def generate(self, messages: list[dict[str, str]],
                 on_token: Callable[[str], None] | None = None) -> Generation:
        """Stream an answer to `messages`, calling `on_token(text)` for each piece of answer text."""
        request = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(self.payload(messages)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        parts: list[str] = []
        thinking_chars = 0
        ttft = None
        final = None

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                for line in resp:  # Ollama streams one JSON object per line
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise GenerationError(self._explain(chunk["error"]))

                    message = chunk.get("message") or {}
                    thinking_chars += len(message.get("thinking") or "")
                    text = message.get("content") or ""
                    if text:
                        if ttft is None:
                            ttft = time.perf_counter() - start
                        parts.append(text)
                        if on_token:
                            on_token(text)
                    if chunk.get("done"):
                        final = chunk
        except urllib.error.HTTPError as exc:
            message = _error_message(exc)
            if exc.code == 404:
                raise GenerationError(f"Model '{self.model}' not found. Run: ollama pull {self.model}") from exc
            raise GenerationError(self._explain(f"Ollama returned HTTP {exc.code}: {message}")) from exc
        except urllib.error.URLError as exc:
            raise GenerationError(f"Could not reach Ollama at {self.host}. Is it running?") from exc
        except TimeoutError as exc:
            raise GenerationError(f"Ollama did not answer within {self.timeout:.0f} s.") from exc
        total = time.perf_counter() - start

        if final is None:
            raise GenerationError("The answer stream ended without a final 'done' message from Ollama.")
        return self._result("".join(parts), final, ttft, total, thinking_chars)

    # ------------------------------------------------------------------ internals

    def _result(self, answer: str, final: dict, ttft: float | None, total: float,
                thinking_chars: int) -> Generation:
        answer_tokens = int(final.get("eval_count") or 0)
        prompt_tokens = int(final.get("prompt_eval_count") or 0)
        eval_s = (final.get("eval_duration") or 0) / NS
        prompt_s = (final.get("prompt_eval_duration") or 0) / NS
        words = len(answer.split())
        return Generation(
            model=self.model,
            answer=answer,
            ttft_s=ttft,
            load_s=(final.get("load_duration") or 0) / NS,
            prefill_tps=prompt_tokens / prompt_s if prompt_s else None,
            gen_tps=answer_tokens / eval_s if eval_s else None,
            words_per_s=words / eval_s if eval_s else None,
            prompt_tokens=prompt_tokens,
            answer_tokens=answer_tokens,
            total_s=total,
            thinking_chars=thinking_chars,
            hit_max_tokens=final.get("done_reason") == "length",
        )

    def _explain(self, message: str) -> str:
        """Add a hint to Ollama errors with a known fix."""
        if "not found" in message and self.model in message:
            return f"Model '{self.model}' not found. Run: ollama pull {self.model}"
        if "does not support thinking" in message:
            return f"{message}. Leave 'think' unset (or use --think off) for {self.model}."
        return message


def _error_message(exc: urllib.error.HTTPError) -> str:
    raw = exc.read().decode("utf-8", errors="replace")
    try:
        return json.loads(raw).get("error", raw)
    except ValueError:
        return raw
