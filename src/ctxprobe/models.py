"""Core data models, validation helpers, and pricing configuration for ctxprobe."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

VALID_TASKS = ("multihop", "contradiction", "code_trace", "cache_probe")
VALID_EFFORTS = ("low", "medium", "high", "max")
VALID_CACHE_PASSES = ("single", "cold", "warm")


class CtxProbeError(Exception):
    """Base exception for ctxprobe."""


class ValidationError(CtxProbeError, ValueError):
    """Raised when user inputs, parsed numbers, or report payloads are invalid."""


def validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate and return a finite float within optional inclusive bounds."""
    if isinstance(value, bool):
        raise ValidationError(f"{name} must be a finite number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    if min_value is not None and parsed < min_value:
        raise ValidationError(f"{name} must be >= {min_value}, got {parsed}")
    if max_value is not None and parsed > max_value:
        raise ValidationError(f"{name} must be <= {max_value}, got {parsed}")
    return parsed


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate and return an integer (rejecting booleans, floats, and None)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValidationError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValidationError(f"{name} must be <= {max_value}, got {value}")
    return value


def validate_json_numbers(value: Any, path: str = "root") -> None:
    """Recursively verify that any nested floats inside a JSON payload are finite."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{path} contains non-finite float {value!r}")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            validate_json_numbers(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            validate_json_numbers(item, f"{path}[{idx}]")


def reject_nonfinite_json_constant(token: str) -> Any:
    """Reject NaN/Infinity constants passed to json.loads(..., parse_constant=...)."""
    raise ValidationError(f"Non-finite JSON constant is not allowed: {token!r}")


def _validate_optional_str(value: Any, name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValidationError(f"{name} must be a string or null, got {type(value).__name__}")
    return value


def _validate_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be a string, got {type(value).__name__}")
    return value


def parse_token_length(spec: str) -> int:
    """Parse human-friendly token length strings like '64k', '512K', '1m', '3.5M', '131072'."""
    cleaned = spec.strip().lower().replace("_", "").replace(",", "")
    if not cleaned:
        raise ValidationError("Token length cannot be empty.")
    multiplier = 1
    if cleaned.endswith("k"):
        multiplier = 1_000
        cleaned = cleaned[:-1]
    elif cleaned.endswith("m"):
        multiplier = 1_000_000
        cleaned = cleaned[:-1]
    num = validate_finite_float(cleaned, f"token length {spec!r}", min_value=0.001)
    tokens = int(round(num * multiplier))
    if tokens < 1_000:
        raise ValidationError(f"Token length must be >= 1000 tokens, got {tokens} ({spec!r}).")
    if tokens > 8_000_000:
        raise ValidationError(f"Token length exceeds 8M safety cap: {tokens} ({spec!r}).")
    return tokens


def format_token_count(tokens: int) -> str:
    """Format an integer token count concisely (e.g. 64000 -> '64K', 1500000 -> '1.5M')."""
    if tokens >= 1_000_000:
        val = tokens / 1_000_000
        return f"{val:.2f}".rstrip("0").rstrip(".") + "M"
    if tokens >= 1_000:
        val = tokens / 1_000
        return f"{val:.1f}".rstrip("0").rstrip(".") + "K"
    return str(tokens)


@dataclass(frozen=True)
class PricingConfig:
    """Per-1M-token USD pricing configuration."""

    input_per_1m: float = 0.10
    cached_input_per_1m: float = 0.01
    output_per_1m: float = 0.50

    def __post_init__(self) -> None:
        validate_finite_float(self.input_per_1m, "input_per_1m", min_value=0.0)
        validate_finite_float(self.cached_input_per_1m, "cached_input_per_1m", min_value=0.0)
        validate_finite_float(self.output_per_1m, "output_per_1m", min_value=0.0)

    def estimate_cost(
        self,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Compute estimated USD cost, billing uncached input and cached input separately."""
        uncached_input = max(0, prompt_tokens - max(0, cached_tokens))
        billed_cached = min(max(0, prompt_tokens), max(0, cached_tokens))
        cost = (
            (uncached_input / 1_000_000.0) * self.input_per_1m
            + (billed_cached / 1_000_000.0) * self.cached_input_per_1m
            + (max(0, completion_tokens) / 1_000_000.0) * self.output_per_1m
        )
        return round(cost, 6)


@dataclass(frozen=True)
class ProbeCase:
    """A single generated long-context evaluation probe."""

    case_id: str
    task: str
    target_tokens: int
    depth_pct: float
    system_prompt: str
    user_prompt: str
    expected: dict[str, Any]
    cache_pass: str = "single"
    pair_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in VALID_TASKS:
            raise ValidationError(f"Unknown task {self.task!r}; expected one of {VALID_TASKS}")
        if self.cache_pass not in VALID_CACHE_PASSES:
            raise ValidationError(f"Invalid cache_pass {self.cache_pass!r}")
        validate_finite_float(self.depth_pct, "depth_pct", min_value=0.0, max_value=1.0)


def _validate_dict(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValidationError(f"{name} must be an object, got {type(value).__name__}")
    return dict(value)


@dataclass(frozen=True)
class ProbeMetrics:
    """Observed token usage, latency, cache, and cost metrics for a single probe call."""

    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    ttft_s: float
    total_latency_s: float
    output_tok_per_s: float
    cache_hit_ratio: float
    reasoning_ratio: float
    estimated_cost_usd: float
    reasoning_truncated: bool = False

    def __post_init__(self) -> None:
        validate_int(self.prompt_tokens, "metrics.prompt_tokens", min_value=0)
        validate_int(self.cached_tokens, "metrics.cached_tokens", min_value=0)
        validate_int(self.completion_tokens, "metrics.completion_tokens", min_value=0)
        validate_int(self.reasoning_tokens, "metrics.reasoning_tokens", min_value=0)
        validate_finite_float(self.ttft_s, "metrics.ttft_s", min_value=0.0)
        validate_finite_float(self.total_latency_s, "metrics.total_latency_s", min_value=0.0)
        validate_finite_float(self.output_tok_per_s, "metrics.output_tok_per_s", min_value=0.0)
        validate_finite_float(
            self.cache_hit_ratio, "metrics.cache_hit_ratio", min_value=0.0, max_value=1.0
        )
        validate_finite_float(
            self.reasoning_ratio, "metrics.reasoning_ratio", min_value=0.0, max_value=1.0
        )
        validate_finite_float(self.estimated_cost_usd, "metrics.estimated_cost_usd", min_value=0.0)
        if not isinstance(self.reasoning_truncated, bool):
            raise ValidationError(
                f"metrics.reasoning_truncated must be a boolean, got {self.reasoning_truncated!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeResult:
    """Scored result for a single probe execution."""

    case_id: str
    task: str
    target_tokens: int
    depth_pct: float
    cache_pass: str
    pair_id: str | None
    passed: bool
    score: float
    prediction: str
    expected: dict[str, Any]
    explanation: str
    metrics: ProbeMetrics
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in VALID_TASKS:
            raise ValidationError(f"Unknown task {self.task!r}; expected one of {VALID_TASKS}")
        if self.cache_pass not in VALID_CACHE_PASSES:
            raise ValidationError(f"Invalid cache_pass {self.cache_pass!r}")
        validate_int(self.target_tokens, "target_tokens", min_value=0)
        validate_finite_float(self.depth_pct, "depth_pct", min_value=0.0, max_value=1.0)
        validate_finite_float(self.score, "score", min_value=0.0, max_value=1.0)
        _validate_optional_str(self.pair_id, "pair_id")
        _validate_optional_str(self.error, "error")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["metrics"] = self.metrics.to_dict()
        return data


@dataclass(frozen=True)
class SweepReport:
    """Complete benchmark sweep report across tasks, context lengths, and depths."""

    schema_version: str
    model: str
    base_url: str
    reasoning_effort: str | None
    created_at: str
    pricing: PricingConfig
    results: list[ProbeResult]
    summary: dict[str, Any]

    def __post_init__(self) -> None:
        _validate_str(self.schema_version, "schema_version")
        _validate_str(self.model, "model")
        _validate_str(self.base_url, "base_url")
        _validate_optional_str(self.reasoning_effort, "reasoning_effort")
        _validate_str(self.created_at, "created_at")
        validate_json_numbers(self.summary, "summary")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model": self.model,
            "base_url": self.base_url,
            "reasoning_effort": self.reasoning_effort,
            "created_at": self.created_at,
            "pricing": asdict(self.pricing),
            "summary": self.summary,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SweepReport:
        """Reconstruct a validated SweepReport from parsed JSON."""
        if not isinstance(raw, dict):
            raise ValidationError("Report JSON root must be an object.")
        validate_json_numbers(raw, "report")
        pricing_raw = _validate_dict(raw.get("pricing"), "pricing")
        pricing = PricingConfig(
            input_per_1m=validate_finite_float(
                pricing_raw.get("input_per_1m", 0.10), "pricing.input_per_1m", min_value=0.0
            ),
            cached_input_per_1m=validate_finite_float(
                pricing_raw.get("cached_input_per_1m", 0.01),
                "pricing.cached_input_per_1m",
                min_value=0.0,
            ),
            output_per_1m=validate_finite_float(
                pricing_raw.get("output_per_1m", 0.50), "pricing.output_per_1m", min_value=0.0
            ),
        )
        results_raw = raw.get("results")
        if not isinstance(results_raw, list):
            raise ValidationError("Report JSON 'results' must be a list.")
        results: list[ProbeResult] = []
        for idx, item in enumerate(results_raw):
            if not isinstance(item, dict):
                raise ValidationError(f"results[{idx}] must be an object.")
            m = _validate_dict(item.get("metrics"), f"results[{idx}].metrics")
            comp_tokens = validate_int(
                m.get("completion_tokens", 0),
                f"results[{idx}].metrics.completion_tokens",
                min_value=0,
            )
            reas_tokens = validate_int(
                m.get("reasoning_tokens", 0),
                f"results[{idx}].metrics.reasoning_tokens",
                min_value=0,
            )
            if "reasoning_truncated" in m and m["reasoning_truncated"] is not None:
                if not isinstance(m["reasoning_truncated"], bool):
                    raise ValidationError(
                        f"results[{idx}].metrics.reasoning_truncated must be a boolean."
                    )
                reas_truncated = m["reasoning_truncated"]
            else:
                reas_truncated = comp_tokens > 0 and comp_tokens == reas_tokens

            metrics = ProbeMetrics(
                prompt_tokens=validate_int(
                    m.get("prompt_tokens", 0), f"results[{idx}].metrics.prompt_tokens", min_value=0
                ),
                cached_tokens=validate_int(
                    m.get("cached_tokens", 0), f"results[{idx}].metrics.cached_tokens", min_value=0
                ),
                completion_tokens=comp_tokens,
                reasoning_tokens=reas_tokens,
                ttft_s=validate_finite_float(m.get("ttft_s", 0.0), "metrics.ttft_s", min_value=0.0),
                total_latency_s=validate_finite_float(
                    m.get("total_latency_s", 0.0), "metrics.total_latency_s", min_value=0.0
                ),
                output_tok_per_s=validate_finite_float(
                    m.get("output_tok_per_s", 0.0), "metrics.output_tok_per_s", min_value=0.0
                ),
                cache_hit_ratio=validate_finite_float(
                    m.get("cache_hit_ratio", 0.0),
                    "metrics.cache_hit_ratio",
                    min_value=0.0,
                    max_value=1.0,
                ),
                reasoning_ratio=validate_finite_float(
                    m.get("reasoning_ratio", 0.0),
                    "metrics.reasoning_ratio",
                    min_value=0.0,
                    max_value=1.0,
                ),
                estimated_cost_usd=validate_finite_float(
                    m.get("estimated_cost_usd", 0.0), "metrics.estimated_cost_usd", min_value=0.0
                ),
                reasoning_truncated=reas_truncated,
            )
            passed_raw = item.get("passed", False)
            if not isinstance(passed_raw, bool):
                raise ValidationError(f"results[{idx}].passed must be a boolean.")
            results.append(
                ProbeResult(
                    case_id=_validate_str(
                        item.get("case_id", f"case-{idx}"), f"results[{idx}].case_id"
                    ),
                    task=_validate_str(item.get("task", "multihop"), f"results[{idx}].task"),
                    target_tokens=validate_int(
                        item.get("target_tokens", 0), f"results[{idx}].target_tokens", min_value=0
                    ),
                    depth_pct=validate_finite_float(
                        item.get("depth_pct", 0.5), "depth_pct", min_value=0.0, max_value=1.0
                    ),
                    cache_pass=_validate_str(
                        item.get("cache_pass", "single"), f"results[{idx}].cache_pass"
                    ),
                    pair_id=_validate_optional_str(item.get("pair_id"), f"results[{idx}].pair_id"),
                    passed=passed_raw,
                    score=validate_finite_float(
                        item.get("score", 0.0), "score", min_value=0.0, max_value=1.0
                    ),
                    prediction=_validate_str(
                        item.get("prediction", ""), f"results[{idx}].prediction"
                    ),
                    expected=_validate_dict(item.get("expected"), f"results[{idx}].expected"),
                    explanation=_validate_str(
                        item.get("explanation", ""), f"results[{idx}].explanation"
                    ),
                    metrics=metrics,
                    error=_validate_optional_str(item.get("error"), f"results[{idx}].error"),
                    metadata=_validate_dict(item.get("metadata"), f"results[{idx}].metadata"),
                )
            )
        return cls(
            schema_version=_validate_str(raw.get("schema_version", "1.0"), "schema_version"),
            model=_validate_str(raw.get("model", "unknown"), "model"),
            base_url=_validate_str(raw.get("base_url", ""), "base_url"),
            reasoning_effort=_validate_optional_str(
                raw.get("reasoning_effort"), "reasoning_effort"
            ),
            created_at=_validate_str(raw.get("created_at", ""), "created_at"),
            pricing=pricing,
            results=results,
            summary=_validate_dict(raw.get("summary"), "summary"),
        )
