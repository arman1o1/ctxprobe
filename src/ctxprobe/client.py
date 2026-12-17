"""Zero-dependency OpenAI-compatible streaming client, VCR cassette store, and sweep runner."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ctxprobe.models import (
    CtxProbeError,
    PricingConfig,
    ProbeCase,
    ProbeMetrics,
    ProbeResult,
    SweepReport,
    ValidationError,
    reject_nonfinite_json_constant,
    validate_finite_float,
    validate_int,
)
from ctxprobe.scoring import score_probe, summarize_results

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"
DEFAULT_MAX_TOKENS = 4096
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504, 529}


@dataclass(frozen=True)
class RawCompletion:
    """Raw completion payload + observed streaming timing from a provider or cassette."""

    content: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    ttft_s: float
    total_latency_s: float
    finish_reason: str | None = None


def prompt_fingerprint(system_prompt: str, user_prompt: str, model: str, effort: str | None) -> str:
    """Stable SHA-256 fingerprint for cassette matching without storing huge haystacks."""
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    h.update((effort or "").encode("utf-8"))
    h.update(b"\x00")
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(user_prompt.encode("utf-8"))
    return h.hexdigest()[:24]


class CassetteStore:
    """Sanitized JSONL VCR cassette reader/writer (never stores secrets or raw megabyte prompts)."""

    def __init__(self, path: Path, *, must_exist: bool = False) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        try:
            exists = path.exists()
            is_file = path.is_file() if exists else False
        except OSError as exc:
            raise ValidationError(f"Invalid cassette path {path!s}: {exc}") from exc

        if must_exist and not is_file:
            raise ValidationError(f"Replay cassette not found: {path}")

        if exists:
            if not is_file:
                raise ValidationError(f"Cassette path is not a file: {path}")
            try:
                with path.open("r", encoding="utf-8-sig") as fh:
                    for line_no, line in enumerate(fh, start=1):
                        stripped = line.strip()
                        if not stripped:
                            continue
                        record = json.loads(stripped, parse_constant=reject_nonfinite_json_constant)
                        if not isinstance(record, dict):
                            raise ValidationError(
                                f"Cassette line {line_no} in {path} must be a JSON object."
                            )
                        self._validate_record(record, line_no)
                        fp = record.get("fingerprint")
                        if isinstance(fp, str) and fp:
                            self._entries[fp] = record
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValidationError(f"Failed to read cassette {path}: {exc}") from exc

    def _validate_record(self, rec: dict[str, Any], line_no: int) -> None:
        for field_name in (
            "prompt_tokens",
            "cached_tokens",
            "completion_tokens",
            "reasoning_tokens",
        ):
            if field_name in rec:
                validate_int(rec[field_name], f"cassette[{line_no}].{field_name}", min_value=0)
        for float_field in ("ttft_s", "total_latency_s"):
            if float_field in rec:
                validate_finite_float(
                    rec[float_field], f"cassette[{line_no}].{float_field}", min_value=0.0
                )
        finish_reason = rec.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise ValidationError(f"cassette[{line_no}].finish_reason must be a string or null.")

    def get(self, fingerprint: str) -> RawCompletion | None:
        with self._lock:
            rec = self._entries.get(fingerprint)
        if not rec:
            return None
        return RawCompletion(
            content=str(rec.get("content", "")),
            prompt_tokens=validate_int(rec.get("prompt_tokens", 0), "prompt_tokens", min_value=0),
            cached_tokens=validate_int(rec.get("cached_tokens", 0), "cached_tokens", min_value=0),
            completion_tokens=validate_int(
                rec.get("completion_tokens", 0), "completion_tokens", min_value=0
            ),
            reasoning_tokens=validate_int(
                rec.get("reasoning_tokens", 0), "reasoning_tokens", min_value=0
            ),
            ttft_s=validate_finite_float(rec.get("ttft_s", 0.0), "ttft_s", min_value=0.0),
            total_latency_s=validate_finite_float(
                rec.get("total_latency_s", 0.0), "total_latency_s", min_value=0.0
            ),
            finish_reason=rec.get("finish_reason"),
        )

    def record(self, fingerprint: str, case_id: str, completion: RawCompletion) -> None:
        ttft_s = validate_finite_float(completion.ttft_s, "completion.ttft_s", min_value=0.0)
        total_latency_s = validate_finite_float(
            completion.total_latency_s, "completion.total_latency_s", min_value=0.0
        )
        entry = {
            "fingerprint": fingerprint,
            "case_id": case_id,
            "content": completion.content,
            "prompt_tokens": completion.prompt_tokens,
            "cached_tokens": completion.cached_tokens,
            "completion_tokens": completion.completion_tokens,
            "reasoning_tokens": completion.reasoning_tokens,
            "ttft_s": round(ttft_s, 4),
            "total_latency_s": round(total_latency_s, 4),
            "finish_reason": completion.finish_reason,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._entries[fingerprint] = entry
            needs_leading_newline = False
            if self.path.exists() and self.path.stat().st_size > 0:
                with self.path.open("rb") as rb:
                    rb.seek(-1, os.SEEK_END)
                    needs_leading_newline = rb.read(1) != b"\n"
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                if needs_leading_newline:
                    fh.write("\n")
                fh.write(json.dumps(entry, allow_nan=False) + "\n")


class OpenAICompatClient:
    """Zero-dependency OpenAI-compatible Chat Completions client with SSE streaming TTFT."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "",
        timeout_s: float = 300.0,
        max_retries: int = 3,
        stream: bool = True,
        user_agent: str | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValidationError(
                f"base_url must be a valid http:// or https:// URL, got {base_url!r}"
            )
        self.base_url = cleaned_url
        self.api_key = api_key
        self.timeout_s = validate_finite_float(timeout_s, "timeout_s", min_value=0.1)
        self.max_retries = validate_int(max_retries, "max_retries", min_value=0)
        self.stream = stream
        self.user_agent = user_agent or os.environ.get("CTXPROBE_USER_AGENT", "ctxprobe/0.1.0")

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: str | None = "low",
        temperature: float | None = None,
    ) -> RawCompletion:
        """Send a chat completion request with retries and return content + exact usage/TTFT."""
        validated_max_tokens = validate_int(max_tokens, "max_tokens", min_value=1)
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": validated_max_tokens,
        }
        if temperature is not None:
            body["temperature"] = validate_finite_float(temperature, "temperature", min_value=0.0)
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if self.stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    if self.stream:
                        return self._parse_stream(resp, t0)
                    raw_text = resp.read().decode("utf-8", errors="replace")
                    total_dt = time.perf_counter() - t0
                    return self._parse_non_stream(raw_text, total_dt)
            except urllib.error.HTTPError as exc:
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500] if exc.fp else ""
                finally:
                    exc.close()
                last_err = CtxProbeError(f"HTTP {exc.code} from {url}: {err_body}")
                if exc.code in RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                    delay = (1.5 * (2**attempt)) + random.uniform(0.1, 0.6)
                    time.sleep(delay)
                    continue
                raise last_err from exc
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                last_err = CtxProbeError(f"Network error calling {url}: {exc}")
                if attempt < self.max_retries:
                    delay = (1.5 * (2**attempt)) + random.uniform(0.1, 0.6)
                    time.sleep(delay)
                    continue
                raise last_err from exc

        raise last_err or CtxProbeError("Request failed after retries.")

    @staticmethod
    def _extract_usage(usage: dict[str, Any] | None) -> tuple[int, int, int, int]:
        if not isinstance(usage, dict):
            return 0, 0, 0, 0
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        p_details = usage.get("prompt_tokens_details") or {}
        c_details = usage.get("completion_tokens_details") or {}
        cached_tokens = int(
            p_details.get("cached_tokens")
            if isinstance(p_details, dict) and p_details.get("cached_tokens") is not None
            else usage.get("cached_tokens") or 0
        )
        reasoning_tokens = int(
            c_details.get("reasoning_tokens")
            if isinstance(c_details, dict) and c_details.get("reasoning_tokens") is not None
            else usage.get("reasoning_tokens") or 0
        )
        return prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens

    def _parse_non_stream(self, raw_text: str, total_dt: float) -> RawCompletion:
        try:
            payload = json.loads(raw_text, parse_constant=reject_nonfinite_json_constant)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise CtxProbeError(f"Invalid JSON response from completion endpoint: {exc}") from exc
        if not isinstance(payload, dict):
            raise CtxProbeError(
                f"Completion response must be a JSON object, got {type(payload).__name__}"
            )
        if payload.get("error"):
            raise CtxProbeError(f"API error in completion payload: {payload['error']}")
        choices = payload.get("choices") or []
        content = ""
        finish_reason = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict):
                content = str(msg.get("content") or "")
            raw_fr = choices[0].get("finish_reason")
            finish_reason = str(raw_fr) if raw_fr is not None else None
        p_tok, c_tok, out_tok, r_tok = self._extract_usage(payload.get("usage"))
        return RawCompletion(
            content=content,
            prompt_tokens=p_tok,
            cached_tokens=c_tok,
            completion_tokens=out_tok,
            reasoning_tokens=r_tok,
            ttft_s=round(total_dt, 4),
            total_latency_s=round(total_dt, 4),
            finish_reason=finish_reason,
        )

    def _parse_stream(self, resp: Iterable[bytes], t0: float) -> RawCompletion:
        parts: list[str] = []
        ttft: float | None = None
        finish_reason: str | None = None
        usage_obj: dict[str, Any] | None = None

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == "[DONE]":
                continue
            try:
                chunk = json.loads(chunk_str, parse_constant=reject_nonfinite_json_constant)
            except (json.JSONDecodeError, ValidationError):
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise CtxProbeError(f"API error in SSE stream: {chunk['error']}")
            if isinstance(chunk.get("usage"), dict):
                usage_obj = chunk["usage"]
            choices = chunk.get("choices") or []
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                if choices[0].get("finish_reason"):
                    finish_reason = str(choices[0]["finish_reason"])
                if isinstance(delta, dict):
                    piece = delta.get("content")
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(str(piece))
                    elif ttft is None and delta.get("role"):
                        # Record first-byte/role arrival as fallback if content arrives later.
                        ttft = time.perf_counter() - t0

        total_dt = time.perf_counter() - t0
        if ttft is None:
            ttft = total_dt
        p_tok, c_tok, out_tok, r_tok = self._extract_usage(usage_obj)
        return RawCompletion(
            content="".join(parts),
            prompt_tokens=p_tok,
            cached_tokens=c_tok,
            completion_tokens=out_tok,
            reasoning_tokens=r_tok,
            ttft_s=round(ttft, 4),
            total_latency_s=round(total_dt, 4),
            finish_reason=finish_reason,
        )


def build_metrics(raw: RawCompletion, pricing: PricingConfig) -> ProbeMetrics:
    """Convert RawCompletion + PricingConfig into a fully computed ProbeMetrics record."""
    ttft_s = validate_finite_float(raw.ttft_s, "raw.ttft_s", min_value=0.0)
    total_latency_s = validate_finite_float(
        raw.total_latency_s, "raw.total_latency_s", min_value=0.0
    )
    gen_time = (
        max(0.001, total_latency_s - ttft_s)
        if total_latency_s > ttft_s
        else max(0.001, total_latency_s)
    )
    tok_per_s = round(raw.completion_tokens / gen_time, 1) if raw.completion_tokens > 0 else 0.0
    cache_ratio = round(raw.cached_tokens / raw.prompt_tokens, 4) if raw.prompt_tokens > 0 else 0.0
    reasoning_ratio = (
        round(raw.reasoning_tokens / raw.completion_tokens, 4) if raw.completion_tokens > 0 else 0.0
    )
    reasoning_truncated = (
        raw.completion_tokens > 0 and raw.completion_tokens == raw.reasoning_tokens
    )
    cost = pricing.estimate_cost(raw.prompt_tokens, raw.cached_tokens, raw.completion_tokens)
    return ProbeMetrics(
        prompt_tokens=raw.prompt_tokens,
        cached_tokens=raw.cached_tokens,
        completion_tokens=raw.completion_tokens,
        reasoning_tokens=raw.reasoning_tokens,
        ttft_s=round(ttft_s, 4),
        total_latency_s=round(total_latency_s, 4),
        output_tok_per_s=tok_per_s,
        cache_hit_ratio=min(1.0, max(0.0, cache_ratio)),
        reasoning_ratio=min(1.0, max(0.0, reasoning_ratio)),
        estimated_cost_usd=cost,
        reasoning_truncated=reasoning_truncated,
    )


def _execute_single_case(
    case: ProbeCase,
    *,
    model: str,
    client: OpenAICompatClient | None,
    pricing_cfg: PricingConfig,
    reasoning_effort: str | None,
    max_tokens: int,
    recorder: CassetteStore | None,
    replayer: CassetteStore | None,
) -> ProbeResult:
    fp = prompt_fingerprint(case.system_prompt, case.user_prompt, model, reasoning_effort)
    raw: RawCompletion | None = None
    err_msg: str | None = None

    try:
        if replayer is not None:
            raw = replayer.get(fp)
            if raw is None:
                raise CtxProbeError(f"Cassette miss for {case.case_id} (fp={fp}).")
        else:
            if client is None:
                raise CtxProbeError("Live client is required when replay_cassette is not set.")
            raw = client.complete(
                model=model,
                system_prompt=case.system_prompt,
                user_prompt=case.user_prompt,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            if recorder is not None:
                recorder.record(fp, case.case_id, raw)
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc) or type(exc).__name__

    if raw is not None and err_msg is None:
        passed, score, explanation = score_probe(case, raw.content)
        metrics = build_metrics(raw, pricing_cfg)
        if metrics.reasoning_truncated:
            warn = (
                f"WARNING [reasoning_truncated]: all {metrics.completion_tokens} completion "
                "tokens spent on reasoning; increase --max-tokens."
            )
            explanation = f"{warn} {explanation}" if explanation else warn
        return ProbeResult(
            case_id=case.case_id,
            task=case.task,
            target_tokens=case.target_tokens,
            depth_pct=case.depth_pct,
            cache_pass=case.cache_pass,
            pair_id=case.pair_id,
            passed=passed,
            score=score,
            prediction=raw.content.strip(),
            expected=case.expected,
            explanation=explanation,
            metrics=metrics,
            error=None,
            metadata=case.metadata,
        )

    empty_metrics = ProbeMetrics(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return ProbeResult(
        case_id=case.case_id,
        task=case.task,
        target_tokens=case.target_tokens,
        depth_pct=case.depth_pct,
        cache_pass=case.cache_pass,
        pair_id=case.pair_id,
        passed=False,
        score=0.0,
        prediction="",
        expected=case.expected,
        explanation="Request failed.",
        metrics=empty_metrics,
        error=err_msg,
        metadata=case.metadata,
    )


def run_sweep(
    cases: Sequence[ProbeCase],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    client: OpenAICompatClient | None = None,
    pricing: PricingConfig | None = None,
    reasoning_effort: str | None = "low",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = 1,
    record_cassette: Path | None = None,
    replay_cassette: Path | None = None,
    on_result: Callable[[int, int, ProbeResult], None] | None = None,
) -> SweepReport:
    """Execute a sweep of ProbeCases against a live client or offline VCR cassette."""
    validate_int(concurrency, "concurrency", min_value=1)
    pricing_cfg = pricing or PricingConfig()
    recorder = CassetteStore(record_cassette) if record_cassette else None
    replayer = CassetteStore(replay_cassette, must_exist=True) if replay_cassette else None

    total = len(cases)
    if concurrency == 1:
        results: list[ProbeResult] = []
        for idx, case in enumerate(cases, start=1):
            result = _execute_single_case(
                case,
                model=model,
                client=client,
                pricing_cfg=pricing_cfg,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                recorder=recorder,
                replayer=replayer,
            )
            results.append(result)
            if on_result is not None:
                on_result(idx, total, result)
    else:
        non_cache = [(i, c) for i, c in enumerate(cases) if c.task != "cache_probe"]
        cache_cases = [(i, c) for i, c in enumerate(cases) if c.task == "cache_probe"]
        results_by_idx: dict[int, ProbeResult] = {}
        completed = 0

        if non_cache:
            with ThreadPoolExecutor(max_workers=min(concurrency, len(non_cache))) as pool:
                future_to_idx = {
                    pool.submit(
                        _execute_single_case,
                        case,
                        model=model,
                        client=client,
                        pricing_cfg=pricing_cfg,
                        reasoning_effort=reasoning_effort,
                        max_tokens=max_tokens,
                        recorder=recorder,
                        replayer=replayer,
                    ): i
                    for i, case in non_cache
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    res = fut.result()
                    results_by_idx[idx] = res
                    completed += 1
                    if on_result is not None:
                        on_result(completed, total, res)

        # Run cache_probe pairs strictly sequentially so cold precedes warm without contention.
        for idx, case in cache_cases:
            res = _execute_single_case(
                case,
                model=model,
                client=client,
                pricing_cfg=pricing_cfg,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                recorder=recorder,
                replayer=replayer,
            )
            results_by_idx[idx] = res
            completed += 1
            if on_result is not None:
                on_result(completed, total, res)

        results = [results_by_idx[i] for i in range(total)]

    summary = summarize_results(results)
    return SweepReport(
        schema_version="1.0",
        model=model,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        pricing=pricing_cfg,
        results=results,
        summary=summary,
    )
