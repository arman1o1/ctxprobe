"""Tests for models, numeric validators, pricing, and deterministic haystack generation."""

from __future__ import annotations

import pytest

from ctxprobe.haystack import (
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_CODE_CHARS_PER_TOKEN,
    build_code_blocks,
    build_prose_blocks,
    estimate_tokens,
    insert_at_depths,
)
from ctxprobe.models import (
    PricingConfig,
    ProbeMetrics,
    ProbeResult,
    SweepReport,
    ValidationError,
    format_token_count,
    parse_token_length,
    validate_finite_float,
)


def test_parse_token_length_valid() -> None:
    assert parse_token_length("64k") == 64_000
    assert parse_token_length("256K") == 256_000
    assert parse_token_length("1m") == 1_000_000
    assert parse_token_length("3.5M") == 3_500_000
    assert parse_token_length("131,072") == 131_072


@pytest.mark.parametrize("bad", ["", "abc", "nan", "inf", "-5k", "500", "20m"])
def test_parse_token_length_invalid(bad: str) -> None:
    with pytest.raises(ValidationError):
        parse_token_length(bad)


def test_validate_finite_float_rejects_nan_inf_and_bounds() -> None:
    assert validate_finite_float("0.5", "depth", min_value=0.0, max_value=1.0) == 0.5
    with pytest.raises(ValidationError):
        validate_finite_float(float("nan"), "x")
    with pytest.raises(ValidationError):
        validate_finite_float(float("inf"), "x")
    with pytest.raises(ValidationError):
        validate_finite_float(1.5, "depth", min_value=0.0, max_value=1.0)
    with pytest.raises(ValidationError):
        validate_finite_float(True, "flag")


def test_haystack_validation_guards() -> None:
    with pytest.raises(ValidationError):
        estimate_tokens("hello", chars_per_token=0.0)
    with pytest.raises(ValidationError):
        build_prose_blocks(2_000, chars_per_token=float("nan"))
    with pytest.raises(ValidationError):
        insert_at_depths(["A\n"], [(float("nan"), "X")])


def test_sweep_report_from_dict_validates_nested_types_and_finite_floats() -> None:
    valid_metrics = ProbeMetrics(100, 0, 10, 0, 0.5, 0.6, 50.0, 0.0, 0.0, 0.001)
    valid_result = ProbeResult(
        case_id="c1",
        task="multihop",
        target_tokens=4000,
        depth_pct=0.5,
        cache_pass="single",
        pair_id=None,
        passed=True,
        score=1.0,
        prediction="{}",
        expected={"final_code": "VAULT-1"},
        explanation="ok",
        metrics=valid_metrics,
    )
    payload = SweepReport(
        schema_version="1.0",
        model="m1",
        base_url="https://api.subq.ai/v1",
        reasoning_effort="low",
        created_at="2026-12-14T00:00:00Z",
        pricing=PricingConfig(),
        results=[valid_result],
        summary={"overall_accuracy": 1.0},
    ).to_dict()

    bad_summary = {**payload, "summary": {"overall_accuracy": float("nan")}}
    with pytest.raises(ValidationError):
        SweepReport.from_dict(bad_summary)

    bad_pricing = {**payload, "pricing": ["bad"]}
    with pytest.raises(ValidationError):
        SweepReport.from_dict(bad_pricing)

    bad_tokens = {
        **payload,
        "results": [{**payload["results"][0], "target_tokens": True}],
    }
    with pytest.raises(ValidationError):
        SweepReport.from_dict(bad_tokens)


def test_format_token_count() -> None:
    assert format_token_count(500) == "500"
    assert format_token_count(64_000) == "64K"
    assert format_token_count(1_500_000) == "1.5M"
    assert format_token_count(4_000_000) == "4M"


def test_pricing_estimate_cost() -> None:
    cfg = PricingConfig(input_per_1m=0.10, cached_input_per_1m=0.01, output_per_1m=0.50)
    # 1M prompt with 900K cached -> 100K uncached ($0.01) + 900K cached ($0.009) + 10K out ($0.005)
    assert cfg.estimate_cost(1_000_000, 900_000, 10_000) == pytest.approx(0.024, abs=1e-6)
    # Cached > prompt is safely clamped.
    assert cfg.estimate_cost(100_000, 200_000, 0) == pytest.approx(0.001, abs=1e-6)


def test_haystack_determinism_and_depth_insertion() -> None:
    b1 = build_prose_blocks(2_000, seed=99)
    b2 = build_prose_blocks(2_000, seed=99)
    assert b1 == b2
    assert estimate_tokens("".join(b1)) >= 1_900

    c1 = build_code_blocks(2_000, seed=99)
    assert any("def compute_budget_" in blk for blk in c1)
    # Code calibration (~2.85 chars/tok) allocates fewer chars than prose (~3.85 chars/tok).
    assert DEFAULT_CODE_CHARS_PER_TOKEN < DEFAULT_CHARS_PER_TOKEN
    assert len("".join(c1)) < len("".join(b1))

    text = insert_at_depths(["A\n", "B\n", "C\n", "D\n"], [(0.0, "START\n"), (1.0, "END\n")])
    assert text.startswith("START\nA\n")
    assert text.endswith("D\nEND\n")


def test_reasoning_truncated_validation_and_from_dict_inference() -> None:
    with pytest.raises(ValidationError):
        ProbeMetrics(100, 0, 10, 10, 0.5, 0.6, 50.0, 0.0, 1.0, 0.001, "yes")  # type: ignore[arg-type]

    # Legacy payloads omitting reasoning_truncated infer it from completion == reasoning > 0.
    legacy_payload = SweepReport(
        schema_version="1.0",
        model="m1",
        base_url="https://api.subq.ai/v1",
        reasoning_effort="low",
        created_at="2026-12-14T00:00:00Z",
        pricing=PricingConfig(),
        results=[
            ProbeResult(
                case_id="mh-1m-d50",
                task="multihop",
                target_tokens=1_000_000,
                depth_pct=0.5,
                cache_pass="single",
                pair_id=None,
                passed=False,
                score=0.0,
                prediction="",
                expected={"final_code": "VAULT-1"},
                explanation="empty",
                metrics=ProbeMetrics(948_153, 0, 1024, 1024, 19.0, 22.0, 40.0, 0.0, 1.0, 0.095),
            )
        ],
        summary={"overall_accuracy": 0.0},
    ).to_dict()
    del legacy_payload["results"][0]["metrics"]["reasoning_truncated"]

    loaded = SweepReport.from_dict(legacy_payload)
    assert loaded.results[0].metrics.reasoning_truncated is True
