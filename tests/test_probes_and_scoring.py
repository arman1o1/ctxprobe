"""Tests for probe generation, scoring, summary aggregation, and report comparison."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ctxprobe.models import PricingConfig, ProbeMetrics, ProbeResult, SweepReport, ValidationError
from ctxprobe.probes import (
    build_cache_probe_pair,
    build_code_trace_case,
    build_contradiction_case,
    build_multihop_case,
    build_sweep_cases,
)
from ctxprobe.scoring import compare_reports, extract_json_object, score_probe, summarize_results


def test_multihop_case_and_scoring() -> None:
    case = build_multihop_case(4_000, 0.50, seed=7)
    exp = case.expected
    assert exp["final_code"] in case.user_prompt
    for key in exp["hop_keys"]:
        assert key in case.user_prompt

    passed, score, _ = score_probe(case, json.dumps(exp))
    assert passed and score == 1.0

    fenced = f"```json\n{json.dumps(exp)}\n```"
    passed_f, score_f, _ = score_probe(case, fenced)
    assert passed_f and score_f == 1.0

    passed_bad, score_bad, _ = score_probe(case, '{"final_code": "VAULT-WRONG"}')
    assert not passed_bad and score_bad == 0.0


def test_contradiction_case_and_scoring() -> None:
    case = build_contradiction_case(4_000, 0.85, seed=11)
    exp = case.expected
    assert exp["early_doc"] in case.user_prompt
    assert exp["late_doc"] in case.user_prompt

    passed, score, _ = score_probe(case, json.dumps(exp))
    assert passed and score == 1.0

    # Partial match (docs right, days wrong)
    partial = {**exp, "late_days": 9999}
    passed_p, score_p, _ = score_probe(case, json.dumps(partial))
    assert not passed_p and score_p == 0.5

    # Swapped early/late docs and days must not pass
    swapped = {
        "early_doc": exp["late_doc"],
        "late_doc": exp["early_doc"],
        "early_days": exp["late_days"],
        "late_days": exp["early_days"],
    }
    passed_s, score_s, _ = score_probe(case, json.dumps(swapped))
    assert not passed_s and score_s == 0.0

    # Day digits appearing inside an RFC number must not satisfy raw fallback
    raw_rfc_trap = f"Found {exp['early_doc']} and {exp['late_doc']} RFC-{exp['early_days']}00"
    passed_trap, score_trap, _ = score_probe(case, raw_rfc_trap)
    assert not passed_trap and score_trap == 0.0


def test_code_trace_case_and_scoring() -> None:
    case = build_code_trace_case(4_000, 0.50, seed=13)
    exp = case.expected
    assert exp["override_file"] in case.user_prompt

    passed, score, _ = score_probe(case, json.dumps(exp))
    assert passed and score == 1.0

    partial = {"effective_quota": exp["effective_quota"], "override_file": "wrong.py"}
    passed_p, score_p, _ = score_probe(case, json.dumps(partial))
    assert not passed_p and score_p == 0.5

    # Windows backslash path and prefixed relative path pass; arbitrary prefix fails
    win_path = exp["override_file"].replace("/", "\\")
    passed_w, score_w, _ = score_probe(
        case, json.dumps({"effective_quota": exp["effective_quota"], "override_file": win_path})
    )
    assert passed_w and score_w == 1.0

    bad_prefix = {
        "effective_quota": exp["effective_quota"],
        "override_file": f"evil_{exp['override_file']}",
    }
    passed_bp, score_bp, _ = score_probe(case, json.dumps(bad_prefix))
    assert not passed_bp and score_bp == 0.5


def test_cache_probe_pair_shares_exact_byte0_prefix() -> None:
    cold, warm = build_cache_probe_pair(4_000, seed=21)
    assert cold.cache_pass == "cold"
    assert warm.cache_pass == "warm"
    assert cold.pair_id == warm.pair_id
    assert cold.system_prompt == warm.system_prompt
    assert cold.user_prompt != warm.user_prompt
    assert cold.expected["passphrase"] != warm.expected["passphrase"]

    passed, score, _ = score_probe(cold, json.dumps(cold.expected))
    assert passed and score == 1.0


def test_cache_probe_warm_repeats_and_variance_summary() -> None:
    cases = build_cache_probe_pair(4_000, seed=21, warm_repeats=3)
    assert len(cases) == 4
    cold, w1, w2, w3 = cases
    assert cold.cache_pass == "cold"
    assert [w.cache_pass for w in (w1, w2, w3)] == ["warm", "warm", "warm"]
    assert len({c.case_id for c in cases}) == 4
    assert len({c.user_prompt for c in cases}) == 4
    assert len({c.expected["passphrase"] for c in cases}) == 4
    # All warm repeats share an exact byte-0 identical system_prompt prefix with cold.
    assert w1.system_prompt == cold.system_prompt
    assert w2.system_prompt == cold.system_prompt
    assert w3.system_prompt == cold.system_prompt

    for c in cases:
        ok, sc, _ = score_probe(c, json.dumps(c.expected))
        assert ok and sc == 1.0

    r_cold = ProbeResult(
        case_id=cold.case_id,
        task="cache_probe",
        target_tokens=4_000,
        depth_pct=cold.depth_pct,
        cache_pass="cold",
        pair_id=cold.pair_id,
        passed=True,
        score=1.0,
        prediction="{}",
        expected=cold.expected,
        explanation="ok",
        metrics=ProbeMetrics(4000, 0, 40, 10, 6.0, 6.5, 80.0, 0.0, 0.25, 0.00042),
    )
    # Two warm replica hits (1.0s, 1.4s) + one replica miss (5.6s).
    warm_metrics = [
        ProbeMetrics(4000, 3950, 40, 10, 1.0, 1.3, 100.0, 0.9875, 0.25, 0.00006),
        ProbeMetrics(4000, 0, 40, 10, 5.6, 6.0, 80.0, 0.0, 0.25, 0.00042),
        ProbeMetrics(4000, 3950, 40, 10, 1.4, 1.7, 90.0, 0.9875, 0.25, 0.00006),
    ]
    warm_results = [
        ProbeResult(
            case_id=w.case_id,
            task="cache_probe",
            target_tokens=4_000,
            depth_pct=w.depth_pct,
            cache_pass="warm",
            pair_id=w.pair_id,
            passed=True,
            score=1.0,
            prediction="{}",
            expected=w.expected,
            explanation="ok",
            metrics=m,
        )
        for w, m in zip((w1, w2, w3), warm_metrics, strict=True)
    ]

    summary = summarize_results([r_cold, *warm_results])
    pair = summary["cache_pairs"][0]
    assert pair["warm_repeats"] == 3
    assert pair["warm_replica_hits"] == 2
    assert pair["warm_best_ttft_s"] == 1.0
    assert pair["warm_worst_ttft_s"] == 5.6
    assert pair["warm_ttft_s"] == pytest.approx(2.6667, abs=1e-4)
    assert pair["warm_ttft_stdev_s"] > 2.0
    assert pair["warm_best_speedup_x"] == 6.0
    assert pair["both_passed"] is True


def test_build_sweep_cases_uses_separate_code_calibration() -> None:
    default_cases = build_sweep_cases(
        tasks=["multihop", "code_trace"], lengths=[16_000], depths=[0.5], seed=7
    )
    legacy_cases = build_sweep_cases(
        tasks=["multihop", "code_trace"],
        lengths=[16_000],
        depths=[0.5],
        seed=7,
        code_chars_per_token=3.85,
    )
    # Prose multihop is unaffected by code_chars_per_token, while code_trace shrinks cleanly.
    assert default_cases[0].user_prompt == legacy_cases[0].user_prompt
    assert len(default_cases[1].user_prompt) < len(legacy_cases[1].user_prompt)


def test_extract_json_object_fallback() -> None:
    assert extract_json_object('Here is the answer: {"a": 1}') == {"a": 1}
    assert extract_json_object("no json here") is None
    multi_fence = '```\n{not json}\n```\nThen:\n```json\n{"ok": true}\n```'
    assert extract_json_object(multi_fence) == {"ok": True}
    assert extract_json_object('Prefix {broken} then {"ok": 2} suffix') == {"ok": 2}


def test_probe_builders_reject_unknown_task_and_nonfinite_depth() -> None:
    with pytest.raises(ValidationError):
        build_sweep_cases(tasks=["unknown_task"], lengths=[4_000], depths=[0.5])
    with pytest.raises(ValidationError):
        build_multihop_case(4_000, float("nan"))


def test_summarize_and_compare_reports() -> None:
    cases = build_sweep_cases(
        tasks=["multihop", "cache_probe"],
        lengths=[4_000],
        depths=[0.5],
        seed=1,
    )
    assert len(cases) == 3  # 1 multihop + 2 cache_probe

    r_mh = ProbeResult(
        case_id="mh-4k-d50",
        task="multihop",
        target_tokens=4_000,
        depth_pct=0.5,
        cache_pass="single",
        pair_id=None,
        passed=True,
        score=1.0,
        prediction="{}",
        expected={},
        explanation="ok",
        metrics=ProbeMetrics(4000, 0, 50, 20, 1.0, 1.5, 100.0, 0.0, 0.4, 0.0004),
    )
    r_cold = ProbeResult(
        case_id="cache-4k-cold",
        task="cache_probe",
        target_tokens=4_000,
        depth_pct=0.25,
        cache_pass="cold",
        pair_id="cache-4k",
        passed=True,
        score=1.0,
        prediction="{}",
        expected={},
        explanation="ok",
        metrics=ProbeMetrics(4000, 0, 40, 10, 4.0, 4.5, 80.0, 0.0, 0.25, 0.00042),
    )
    r_warm = ProbeResult(
        case_id="cache-4k-warm",
        task="cache_probe",
        target_tokens=4_000,
        depth_pct=0.75,
        cache_pass="warm",
        pair_id="cache-4k",
        passed=True,
        score=1.0,
        prediction="{}",
        expected={},
        explanation="ok",
        metrics=ProbeMetrics(4000, 3900, 40, 10, 1.0, 1.4, 100.0, 0.975, 0.25, 0.00007),
    )
    summary = summarize_results([r_mh, r_cold, r_warm])
    assert summary["overall_accuracy"] == 1.0
    assert len(summary["cache_pairs"]) == 1
    assert summary["cache_pairs"][0]["ttft_speedup_x"] == 4.0

    base = SweepReport(
        "1.0",
        "m1",
        "https://api.subq.ai/v1",
        "low",
        "2026-12-14T00:00:00Z",
        PricingConfig(),
        [r_mh],
        summarize_results([r_mh]),
    )
    r_mh_fail = replace(r_mh, passed=False, score=0.0)
    cand = SweepReport(
        "1.0",
        "m2",
        "https://api.subq.ai/v1",
        "low",
        "2026-12-14T00:00:00Z",
        PricingConfig(),
        [r_mh_fail],
        summarize_results([r_mh_fail]),
    )
    diff = compare_reports(base, cand)
    assert diff["accuracy_delta"] == -1.0
    assert diff["regressions"] == ["mh-4k-d50"]

    bad_cand = replace(cand, summary={**cand.summary, "overall_accuracy": None})
    with pytest.raises(ValidationError):
        compare_reports(base, bad_cand)
