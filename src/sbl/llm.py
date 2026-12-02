"""Client for OpenAI-compatible endpoints (llama-server locally, free API tiers remotely)."""

import os
import time
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
import openai
import yaml
from pydantic import BaseModel

MAX_ATTEMPTS = 5
BACKOFF_START_S = 2.0

_sleep = time.sleep  # replaced in tests
_last_call: dict[str, float] = {}


class Price(BaseModel):
    in_per_mtok: float
    out_per_mtok: float
    currency: Literal["USD", "EUR"]
    source_url: str
    read_on: date


class Endpoint(BaseModel):
    name: str
    base_url: str
    model: str
    api_key_env: str | None
    supports_json_schema: bool
    local: bool
    price: Price | None = None
    min_interval_s: float = 0.0


class CallResult(BaseModel):
    text: str
    latency_s: float
    ttft_s: float | None
    tokens_in: int | None
    tokens_out: int | None
    error: str | None = None


class QuotaExhausted(Exception):
    """The endpoint kept answering 429: stop the run and resume later."""


def load_endpoints(path: Path) -> dict[str, Endpoint]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {e["name"]: Endpoint(**e) for e in data["endpoints"]}


def _client(ep: Endpoint) -> openai.OpenAI:
    key = "not-needed"
    if ep.api_key_env:
        key = os.environ.get(ep.api_key_env) or ""
        if not key:
            raise RuntimeError(f"environment variable {ep.api_key_env} is not set")
    return openai.OpenAI(base_url=ep.base_url, api_key=key, max_retries=0, timeout=300.0)


def _respect_interval(ep: Endpoint) -> None:
    if ep.min_interval_s <= 0:
        return
    wait = _last_call.get(ep.name, 0.0) + ep.min_interval_s - time.monotonic()
    if wait > 0:
        _sleep(wait)
    _last_call[ep.name] = time.monotonic()


def _retry_after(err: openai.APIStatusError, attempt: int) -> float:
    header = err.response.headers.get("retry-after")
    try:
        return float(header) if header is not None else BACKOFF_START_S * 2**attempt
    except ValueError:
        return BACKOFF_START_S * 2**attempt


def call(
    ep: Endpoint,
    messages: list[dict],
    *,
    json_schema: dict | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> CallResult:
    """One chat completion, streamed so time-to-first-token can be measured.

    Retries 429/5xx/connection errors with exponential backoff. Persistent 429 raises
    QuotaExhausted; other persistent failures return a CallResult with `error` set.
    """
    client = _client(ep)
    kwargs: dict = {
        "model": ep.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if json_schema is not None and ep.supports_json_schema:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": json_schema, "strict": True},
        }
    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        _respect_interval(ep)
        start = time.perf_counter()
        try:
            parts: list[str] = []
            ttft = None
            tokens_in = tokens_out = None
            for chunk in client.chat.completions.create(**kwargs):
                if chunk.usage is not None:
                    tokens_in = chunk.usage.prompt_tokens
                    tokens_out = chunk.usage.completion_tokens
                for choice in chunk.choices:
                    content = choice.delta.content if choice.delta else None
                    if content:
                        if ttft is None:
                            ttft = time.perf_counter() - start
                        parts.append(content)
            return CallResult(
                text="".join(parts),
                latency_s=time.perf_counter() - start,
                ttft_s=ttft,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
        except openai.RateLimitError as err:
            last_error = f"429: {err}"
            if attempt == MAX_ATTEMPTS - 1:
                raise QuotaExhausted(f"{ep.name}: {last_error}") from err
            _sleep(_retry_after(err, attempt))
        except openai.APIStatusError as err:
            last_error = f"{err.status_code}: {err}"
            if err.status_code < 500:
                break
            _sleep(BACKOFF_START_S * 2**attempt)
        except (openai.APIConnectionError, openai.APITimeoutError) as err:
            last_error = f"connection: {err}"
            _sleep(BACKOFF_START_S * 2**attempt)
    return CallResult(
        text="", latency_s=0.0, ttft_s=None, tokens_in=None, tokens_out=None, error=last_error
    )


def embed(ep: Endpoint, texts: list[str]) -> list[list[float]]:
    _respect_interval(ep)
    result = _client(ep).embeddings.create(model=ep.model, input=texts)
    return [d.embedding for d in sorted(result.data, key=lambda d: d.index)]


def served_model(ep: Endpoint) -> dict:
    """For a local llama-server, the model file and server build it is actually serving.

    The endpoint's `model` is only an alias; manifests record this so a run names its model.
    Returns {} for remote endpoints or servers without `/props`.
    """
    if not ep.local:
        return {}
    root = ep.base_url.rstrip("/").removesuffix("/v1")
    try:
        r = httpx.get(f"{root}/props", timeout=10)
        r.raise_for_status()
        props = r.json()
    except (httpx.HTTPError, ValueError):
        return {}
    path = props.get("model_path")
    if not path:
        return {}
    return {"model_file": Path(path).name, "server_build": props.get("build_info")}
