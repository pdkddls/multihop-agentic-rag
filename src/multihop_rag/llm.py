from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .config import AppConfig

T = TypeVar("T", bound=BaseModel)

# DeepSeek official RMB pricing per 1M tokens (2026-12 published idle / peak rates)
PRICING_VERSION = "deepseek-2026-12-cn"
DEEPSEEK_PRICING_RMB_PER_1M: dict[str, dict[str, dict[str, float]]] = {
    "deepseek-flash": {
        "idle": {"input_hit": 0.02, "input_miss": 1.00, "output": 4.00},
        "peak": {"input_hit": 0.04, "input_miss": 2.00, "output": 8.00},
    },
    "deepseek-v4-pro": {
        "idle": {"input_hit": 0.15, "input_miss": 4.50, "output": 13.50},
        "peak": {"input_hit": 0.30, "input_miss": 9.00, "output": 27.00},
    },
}


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    logical_calls: int = 0
    raw_attempts: int = 0
    retries: int = 0
    latency_ms: float = 0.0
    model_seen: str = ""

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        latency_ms: float,
        model_seen: str = "",
        is_retry: bool = False,
    ) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cached_tokens += cached_tokens
        self.raw_attempts += 1
        if is_retry:
            self.retries += 1
        else:
            self.logical_calls += 1
        self.latency_ms += latency_ms
        if model_seen:
            self.model_seen = model_seen

    def merge(self, other: "UsageStats") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens
        self.logical_calls += other.logical_calls
        self.raw_attempts += other.raw_attempts
        self.retries += other.retries
        self.latency_ms += other.latency_ms
        if other.model_seen:
            self.model_seen = other.model_seen

    def estimated_cost_rmb(self, model: str, peak: bool = False) -> float:
        table = DEEPSEEK_PRICING_RMB_PER_1M.get(
            model, DEEPSEEK_PRICING_RMB_PER_1M["deepseek-flash"]
        )
        prices = table["peak" if peak else "idle"]
        miss = max(0, self.prompt_tokens - self.cached_tokens)
        cost = (
            (self.cached_tokens / 1_000_000) * prices["input_hit"]
            + (miss / 1_000_000) * prices["input_miss"]
            + (self.completion_tokens / 1_000_000) * prices["output"]
        )
        return round(cost, 6)

    def to_dict(self, model: str) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "logical_calls": self.logical_calls,
            "raw_attempts": self.raw_attempts,
            "retries": self.retries,
            "latency_ms": round(self.latency_ms, 1),
            "model_seen": self.model_seen,
            "pricing_version": PRICING_VERSION,
            "cost_rmb_idle": self.estimated_cost_rmb(model, peak=False),
            "cost_rmb_peak": self.estimated_cost_rmb(model, peak=True),
        }


class LLMCallError(RuntimeError):
    def __init__(self, code: str, message: str, usage: UsageStats | None = None):
        super().__init__(message)
        self.code = code  # timeout | api_error | invalid_output
        self.usage = usage or UsageStats()


@dataclass
class LLMResult:
    parsed: Any
    raw_text: str
    usage: UsageStats = field(default_factory=UsageStats)


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class DeepSeekJSONClient:
    """Thin async DeepSeek Chat Completions JSON-mode client with hard deadlines and usage accounting."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.disable_thinking = cfg.llm.disable_thinking
        self.client = AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.llm.timeout_seconds,
            max_retries=0,
        )
        self._sem = asyncio.Semaphore(cfg.llm.max_concurrency)

    def _remaining_timeout(self, deadline: float | None) -> float:
        per_call = self.cfg.llm.timeout_seconds
        if deadline is None:
            return per_call
        rem = deadline - time.perf_counter()
        if rem <= 0.05:
            raise LLMCallError("timeout", "Question wall-time deadline exceeded before LLM call")
        return min(per_call, rem)

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: str | dict[str, Any],
        schema_cls: type[T],
        model: str | None = None,
        max_tokens: int | None = None,
        deadline: float | None = None,
    ) -> LLMResult:
        model_name = model or self.cfg.llm.model
        max_out = max_tokens or self.cfg.llm.max_output_tokens
        user_text = (
            user_payload
            if isinstance(user_payload, str)
            else json.dumps(user_payload, ensure_ascii=False)
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

        total_usage = UsageStats()
        last_err: Exception | None = None

        for attempt in range(self.cfg.llm.max_retries + 1):
            try:
                rem_for_wait = self._remaining_timeout(deadline)
            except LLMCallError as e:
                e.usage = total_usage
                raise

            t0 = time.perf_counter()
            acquired = False
            sleep_for: float | None = None
            resp: Any = None
            try:
                await asyncio.wait_for(self._sem.acquire(), timeout=rem_for_wait)
                acquired = True
                call_timeout = self._remaining_timeout(deadline)
                # Count every actual provider attempt (including timeouts/transport errors)
                total_usage.raw_attempts += 1
                if total_usage.logical_calls == 0:
                    total_usage.logical_calls = 1
                else:
                    total_usage.retries += 1

                kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": self.cfg.llm.temperature,
                    "max_tokens": max_out,
                    "response_format": {"type": "json_object"},
                }
                if self.disable_thinking:
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                resp = await asyncio.wait_for(
                    self.client.chat.completions.create(**kwargs),
                    timeout=call_timeout,
                )
            except asyncio.TimeoutError as e:
                last_err = e
                total_usage.latency_ms += (time.perf_counter() - t0) * 1000.0
                if attempt < self.cfg.llm.max_retries:
                    backoff = 1.0 * (attempt + 1)
                    if deadline is None or (deadline - time.perf_counter()) > (backoff + 1.0):
                        sleep_for = backoff
                    else:
                        raise LLMCallError(
                            "timeout", f"LLM call timed out after {attempt + 1} attempts", usage=total_usage
                        ) from e
                else:
                    raise LLMCallError(
                        "timeout", f"LLM call timed out after {attempt + 1} attempts", usage=total_usage
                    ) from e
            except LLMCallError as e:
                e.usage = total_usage
                raise
            except Exception as e:
                last_err = e
                total_usage.latency_ms += (time.perf_counter() - t0) * 1000.0
                status_code = getattr(e, "status_code", None)
                err_str = str(e).lower()
                # Fail fast on permanent auth/client errors using HTTP status_code first
                if status_code in (400, 401, 403, 404, 422) or any(
                    k in err_str for k in ("authentication", "invalid_api_key", "unauthorized")
                ):
                    raise LLMCallError("api_error", f"Non-retryable API error: {e}", usage=total_usage) from e
                if attempt < self.cfg.llm.max_retries:
                    backoff = 1.5 * (attempt + 1)
                    if deadline is None or (deadline - time.perf_counter()) > (backoff + 1.0):
                        sleep_for = backoff
                    else:
                        raise LLMCallError("api_error", f"LLM API error: {e}", usage=total_usage) from e
                else:
                    raise LLMCallError("api_error", f"LLM API error: {e}", usage=total_usage) from e
            finally:
                if acquired:
                    self._sem.release()

            # Sleep outside the semaphore so other concurrent requests are not blocked
            if sleep_for is not None:
                await asyncio.sleep(sleep_for)
                continue

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_usage.latency_ms += elapsed_ms
            if not getattr(resp, "choices", None):
                last_err = ValueError("Empty choices in LLM response")
                if attempt < self.cfg.llm.max_retries and (deadline is None or (deadline - time.perf_counter()) > 2.0):
                    continue
                raise LLMCallError("invalid_output", "Empty choices in LLM response", usage=total_usage)

            choice = resp.choices[0]
            raw_text = (choice.message.content or "") if choice.message else ""
            finish_reason = choice.finish_reason

            u = resp.usage
            prompt_tok = int(getattr(u, "prompt_tokens", 0) or 0)
            comp_tok = int(getattr(u, "completion_tokens", 0) or 0)
            cached_tok = 0
            if u is not None:
                cached_tok = int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
                if not cached_tok and getattr(u, "prompt_tokens_details", None) is not None:
                    cached_tok = int(getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0)

            total_usage.prompt_tokens += prompt_tok
            total_usage.completion_tokens += comp_tok
            total_usage.cached_tokens += cached_tok
            seen_m = getattr(resp, "model", model_name) or model_name
            if seen_m:
                total_usage.model_seen = seen_m

            if finish_reason == "length" or not raw_text.strip():
                last_err = ValueError(f"Empty or truncated response (finish_reason={finish_reason})")
                if attempt < self.cfg.llm.max_retries and (deadline is None or (deadline - time.perf_counter()) > 2.0):
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your previous JSON was empty or truncated. Return a shorter, strictly valid JSON object matching the schema.",
                        }
                    )
                    continue
                raise LLMCallError(
                    "invalid_output",
                    f"Response empty/truncated (finish_reason={finish_reason})",
                    usage=total_usage,
                )

            try:
                json_str = _extract_json_text(raw_text)
                data = json.loads(json_str)
                parsed = schema_cls.model_validate(data)
                return LLMResult(parsed=parsed, raw_text=raw_text, usage=total_usage)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                if attempt < self.cfg.llm.max_retries and (deadline is None or (deadline - time.perf_counter()) > 2.0):
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"JSON validation failed: {str(e)[:600]}. Fix ONLY the JSON so it strictly matches the schema.",
                        }
                    )
                    continue
                raise LLMCallError("invalid_output", f"Schema validation failed: {e}", usage=total_usage) from e

        raise LLMCallError("api_error", f"Unexpected failure: {last_err}", usage=total_usage)

    async def close(self) -> None:
        await self.client.close()
