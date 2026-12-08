"""Calling a model: a local one through Ollama, or Claude through the Anthropic API, behind
one signature (system, user, schema) -> JSON text. ask() validates the answer against the
schema and retries; Usage counts calls, tokens, time and cost."""

import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError


OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "gemma4:12b"
MAX_ATTEMPTS = 3
CONTEXT_TOKENS = 16384
LOOP_THRESHOLD = 20  # the same thinking line this many times = stuck in a loop
T = TypeVar("T", bound=BaseModel)


LLMCall = Callable[[str, str, type[BaseModel]], str]  # (system, user, schema) -> JSON text


class EmptyAnswer(Exception):
    """The model returned nothing; the message carries the server's diagnostics."""


def find_loop(thinking: str) -> tuple[str, int] | None:
    """The most repeated line in the thinking, if it repeats often enough to be a loop."""
    lines = [l.strip() for l in thinking.splitlines() if len(l.strip()) > 15]
    if not lines:
        return None
    line, count = Counter(lines).most_common(1)[0]
    return (line, count) if count >= LOOP_THRESHOLD else None


def ollama_call(model: str, think: bool = False, thinking_log: Path | None = None,
                num_predict: int | None = None, usage: "Usage | None" = None) -> LLMCall:
    """A function that sends one request to Ollama and returns the answer text.

    Without thinking: temperature 0, short output cap - extraction should be repeatable.
    With thinking: temperature 0.6, the setting thinking models are usually run with,
    because always picking the single most likely word (temperature 0) can trap a
    long chain of reasoning in a loop. The output cap makes a stuck model fail fast.
    """
    def call(system: str, user: str, schema: type[BaseModel]) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "format": schema.model_json_schema(),  # Ollama constrains output to this schema
            "stream": False,
            "think": think,
            "options": {
                "temperature": 0.6 if think else 0,
                "num_ctx": CONTEXT_TOKENS,
                # With thinking: room for ~10k tokens of thinking AND the answer after it,
                # inside the 16k context (the Hartmann prompt is ~2.4k tokens).
                "num_predict": num_predict or (12000 if think else 2048),
            },
        }
        request = urllib.request.Request(
            OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=600) as response:
            body = json.loads(response.read())
        if usage is not None:
            usage.add(body.get("prompt_eval_count") or 0, body.get("eval_count") or 0,
                      time.perf_counter() - started)
        content = body.get("message", {}).get("content", "")
        thinking = body.get("message", {}).get("thinking") or ""
        if thinking_log is not None and thinking:
            with thinking_log.open("a", encoding="utf-8") as f:
                f.write(f"--- {schema.__name__} thinking ({body.get('eval_count')} output tokens, "
                        f"done_reason={body.get('done_reason')!r}) ---\n{thinking}\n")
        if not content.strip():
            loop = find_loop(thinking)
            raise EmptyAnswer(
                f"Ollama returned an empty answer: done_reason={body.get('done_reason')!r}, "
                f"output tokens={body.get('eval_count')}, prompt tokens={body.get('prompt_eval_count')}, "
                f"thinking text={len(thinking)} chars"
                + (f"; thinking got stuck repeating {loop[0][:80]!r} {loop[1]} times" if loop else ""))
        return content
    return call


# USD per million tokens (input, output), from platform.claude.com/docs/en/about-claude/pricing
# on 2026-12-03. Prices change: check the page before trusting a cost figure.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),   # prompts up to 100k tokens; ours are ~3k
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


CLAUDE_MAX_TOKENS = 8000


class Usage:
    """Tokens and time across all calls of one step (attempts and retries included)."""

    def __init__(self, model: str):
        self.model, self.calls, self.input_tokens, self.output_tokens, self.seconds = model, 0, 0, 0, 0.0

    def add(self, input_tokens: int, output_tokens: int, seconds: float) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.seconds += seconds

    @property
    def cost_usd(self) -> float | None:
        if not self.model.startswith("claude-"):
            return 0.0  # local: no per-token cost (electricity and the GPU aside)
        price = PRICES.get(self.model)
        if price is None:
            return None  # unknown model: add it to PRICES
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 2),
                "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 6)}

    def __str__(self) -> str:
        cost = "cost unknown" if self.cost_usd is None else f"${self.cost_usd:.4f}"
        return (f"{self.calls} call(s), {self.input_tokens} in + {self.output_tokens} out tokens, "
                f"{self.seconds:.1f} s, {cost}")


def claude_call(model: str, usage: Usage | None = None) -> LLMCall:
    """A function that sends one request to Claude and returns the answer text.

    Structured outputs constrain the answer to our schema, like Ollama's "format".
    transform_schema moves constraints the API does not support (such as "at most 10
    problems") into the field description; Pydantic still enforces them when we
    validate, so a violation becomes a retry. Recent Claude models take no temperature
    setting, so unlike the local run we cannot force the most likely answer.
    Needs the ANTHROPIC_API_KEY environment variable.
    """
    import anthropic  # imported here so the tests and local runs do not need the package
    from anthropic import transform_schema

    client = anthropic.Anthropic(max_retries=3)  # SDK retries rate limits and overload itself

    def call(system: str, user: str, schema: type[BaseModel]) -> str:
        started = time.perf_counter()
        response = client.messages.create(
            model=model, max_tokens=CLAUDE_MAX_TOKENS, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": transform_schema(schema)}},
        )
        if usage is not None:
            usage.add(response.usage.input_tokens, response.usage.output_tokens,
                      time.perf_counter() - started)
        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason != "end_turn" or not text.strip():
            raise EmptyAnswer(f"Claude stopped with stop_reason={response.stop_reason!r}, "
                              f"output tokens={response.usage.output_tokens}, text={len(text)} chars")
        return text
    return call


def make_call(model: str, usage: Usage | None = None, think: bool = False,
              thinking_log: Path | None = None, num_predict: int | None = None) -> LLMCall:
    """Pick the provider from the model name."""
    if model.startswith("claude-"):
        return claude_call(model, usage)  # think/num_predict are Ollama settings
    return ollama_call(model, think, thinking_log, num_predict, usage)


def run_tag(model: str) -> str:
    """File name part per model, so runs do not overwrite each other.
    The default local model keeps the old names (the fixtures tool reads those)."""
    return "" if model == DEFAULT_MODEL else "." + re.sub(r"[^\w.-]+", "-", model)


def ask(call: LLMCall, schema: type[T], system: str, user: str,
        raw_log: Path | None = None) -> tuple[T, int, float]:
    """Ask the model; retry if the answer is empty or invalid. Returns answer, attempts, seconds."""
    started = time.perf_counter()
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = ""
        try:
            raw = call(system, user, schema)
        except EmptyAnswer as e:
            last_error = e
            print(f"  {schema.__name__} attempt {attempt}: {e}")
        if raw_log is not None:
            with raw_log.open("a", encoding="utf-8") as f:
                f.write(f"--- {schema.__name__} attempt {attempt} ---\n{raw or last_error}\n")
        if not raw:
            continue
        try:
            return schema.model_validate_json(raw), attempt, time.perf_counter() - started
        except ValidationError as e:
            last_error = e
            print(f"  {schema.__name__} attempt {attempt}: answer did not match the schema")
    raise RuntimeError(f"{schema.__name__}: no valid answer after {MAX_ATTEMPTS} attempts: {last_error}")
