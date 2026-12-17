"""Deterministic scorers, sweep summary aggregation, and report comparison."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Sequence
from typing import Any

from ctxprobe.models import (
    ProbeCase,
    ProbeResult,
    SweepReport,
    format_token_count,
    validate_finite_float,
)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from model output (tolerating code fences)."""
    cleaned = text.strip()
    if not cleaned:
        return None
    # Try fenced markdown JSON blocks in order first.
    for fence_match in re.finditer(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    ):
        try:
            parsed = json.loads(fence_match.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: scan for embedded JSON objects using raw_decode.
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _norm_str(value: Any) -> str:
    return str(value).strip().upper()


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def score_probe(case: ProbeCase, prediction: str) -> tuple[bool, float, str]:
    """Deterministically score a model prediction against a ProbeCase."""
    parsed = extract_json_object(prediction)
    exp = case.expected

    if case.task == "multihop":
        target_code = _norm_str(exp["final_code"])
        if parsed and _norm_str(parsed.get("final_code", "")) == target_code:
            return True, 1.0, f"Exact JSON match for final_code {target_code}."
        # Partial credit if code appears verbatim in raw text even without clean JSON.
        if target_code in prediction.upper():
            return True, 0.9, f"Found final_code {target_code} in raw response (non-JSON wrapper)."
        return False, 0.0, f"Expected final_code {target_code}, got {prediction[:120]!r}."

    if case.task == "contradiction":
        e_doc = _norm_str(exp["early_doc"])
        l_doc = _norm_str(exp["late_doc"])
        e_days = int(exp["early_days"])
        l_days = int(exp["late_days"])
        if parsed:
            docs_ok = (
                _norm_str(parsed.get("early_doc", "")) == e_doc
                and _norm_str(parsed.get("late_doc", "")) == l_doc
            )
            got_early_days = _coerce_int(parsed.get("early_days"))
            got_late_days = _coerce_int(parsed.get("late_days"))
            days_ok = got_early_days == e_days and got_late_days == l_days
            if docs_ok and days_ok:
                return True, 1.0, f"Exact match for {e_doc}/{l_doc} ({e_days} vs {l_days} days)."
            if docs_ok or days_ok:
                return False, 0.5, f"Partial match (docs_ok={docs_ok}, days_ok={days_ok})."
            return (
                False,
                0.0,
                f"Incorrect JSON fields for contradiction pair {e_doc}/{l_doc} ({e_days}/{l_days}d).",
            )
        raw_u = prediction.upper()
        # Strip RFC-<num> identifiers before checking day counts to prevent false substring hits.
        raw_no_rfc = re.sub(r"\bRFC-\d+\b", " ", raw_u)
        if (
            e_doc in raw_u
            and l_doc in raw_u
            and re.search(rf"\b{e_days}\b", raw_no_rfc)
            and re.search(rf"\b{l_days}\b", raw_no_rfc)
        ):
            return True, 0.85, f"All contradiction facts present in raw text ({e_doc}, {l_doc})."
        return False, 0.0, f"Missed contradiction pair {e_doc}/{l_doc} ({e_days}/{l_days}d)."

    if case.task == "code_trace":
        target_quota = int(exp["effective_quota"])
        target_file = str(exp["override_file"]).strip().replace("\\", "/")
        if parsed:
            got_quota = _coerce_int(parsed.get("effective_quota"))
            got_file = str(parsed.get("override_file", "")).strip().replace("\\", "/")
            quota_ok = got_quota == target_quota
            file_ok = got_file == target_file or got_file.endswith(f"/{target_file}")
            if quota_ok and file_ok:
                return True, 1.0, f"Exact trace: quota={target_quota}, file={target_file}."
            if quota_ok:
                return False, 0.5, f"Quota matched ({target_quota}) but override_file={got_file!r}."
        return False, 0.0, f"Expected quota={target_quota} and file={target_file}."

    if case.task == "cache_probe":
        target_pass = _norm_str(exp["passphrase"])
        if parsed and _norm_str(parsed.get("passphrase", "")) == target_pass:
            return True, 1.0, f"Exact JSON match for passphrase {target_pass}."
        if target_pass in prediction.upper():
            return True, 0.9, f"Found passphrase {target_pass} in raw response."
        return False, 0.0, f"Expected passphrase {target_pass}, got {prediction[:120]!r}."

    return False, 0.0, f"Unsupported task {case.task!r}."


def _safe_mean(values: Sequence[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return round(statistics.fmean(finite), 4) if finite else 0.0


def summarize_results(results: Sequence[ProbeResult]) -> dict[str, Any]:
    """Compute aggregated accuracy, latency, reasoning-inflation, and cache speedup stats."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    errors = sum(1 for r in results if r.error is not None)
    valid = [r for r in results if r.error is None]

    by_task: dict[str, dict[str, Any]] = {}
    by_length: dict[str, dict[str, Any]] = {}

    for r in results:
        t_bucket = by_task.setdefault(
            r.task, {"total": 0, "passed": 0, "scores": [], "ttft": [], "reasoning": []}
        )
        t_bucket["total"] += 1
        if r.passed:
            t_bucket["passed"] += 1
        t_bucket["scores"].append(r.score)
        if r.error is None:
            t_bucket["ttft"].append(r.metrics.ttft_s)
            t_bucket["reasoning"].append(float(r.metrics.reasoning_tokens))

        l_key = format_token_count(r.target_tokens)
        l_bucket = by_length.setdefault(
            l_key,
            {
                "target_tokens": r.target_tokens,
                "total": 0,
                "passed": 0,
                "scores": [],
                "ttft": [],
                "prompt_tokens": [],
                "reasoning": [],
                "cache_hit": [],
            },
        )
        l_bucket["total"] += 1
        if r.passed:
            l_bucket["passed"] += 1
        l_bucket["scores"].append(r.score)
        if r.error is None:
            l_bucket["ttft"].append(r.metrics.ttft_s)
            l_bucket["prompt_tokens"].append(float(r.metrics.prompt_tokens))
            l_bucket["reasoning"].append(float(r.metrics.reasoning_tokens))
            l_bucket["cache_hit"].append(r.metrics.cache_hit_ratio)

    task_summary = {
        task: {
            "total": b["total"],
            "passed": b["passed"],
            "accuracy": round(b["passed"] / b["total"], 4) if b["total"] else 0.0,
            "mean_score": _safe_mean(b["scores"]),
            "mean_ttft_s": _safe_mean(b["ttft"]),
            "mean_reasoning_tokens": round(_safe_mean(b["reasoning"]), 1),
        }
        for task, b in by_task.items()
    }

    length_summary = {
        k: {
            "target_tokens": b["target_tokens"],
            "total": b["total"],
            "passed": b["passed"],
            "accuracy": round(b["passed"] / b["total"], 4) if b["total"] else 0.0,
            "mean_score": _safe_mean(b["scores"]),
            "mean_prompt_tokens": int(round(_safe_mean(b["prompt_tokens"]))),
            "mean_ttft_s": _safe_mean(b["ttft"]),
            "mean_reasoning_tokens": round(_safe_mean(b["reasoning"]), 1),
            "mean_cache_hit_ratio": _safe_mean(b["cache_hit"]),
        }
        for k, b in sorted(by_length.items(), key=lambda kv: kv[1]["target_tokens"])
    }

    # Pair up cold & warm cache_probe results (supporting multiple warm repeats).
    pairs: dict[str, dict[str, Any]] = {}
    for r in results:
        if r.task == "cache_probe" and r.pair_id and r.error is None:
            bucket = pairs.setdefault(r.pair_id, {"cold": None, "warm": []})
            if r.cache_pass == "cold":
                bucket["cold"] = r
            elif r.cache_pass == "warm":
                bucket["warm"].append(r)

    cache_pairs_summary: list[dict[str, Any]] = []
    for pair_id, members in sorted(
        pairs.items(),
        key=lambda kv: (
            (kv[1]["cold"] or kv[1]["warm"][0]).target_tokens
            if (kv[1]["cold"] or kv[1]["warm"])
            else 0
        ),
    ):
        cold: ProbeResult | None = members["cold"]
        warm_runs: list[ProbeResult] = members["warm"]
        if not cold or not warm_runs:
            continue
        warm_ttfts = [w.metrics.ttft_s for w in warm_runs]
        warm_ttft_mean = _safe_mean(warm_ttfts)
        warm_ttft_best = round(min(warm_ttfts), 4)
        warm_ttft_worst = round(max(warm_ttfts), 4)
        warm_ttft_stdev = round(statistics.stdev(warm_ttfts), 4) if len(warm_ttfts) >= 2 else 0.0
        warm_hit_ratios = [w.metrics.cache_hit_ratio for w in warm_runs]
        warm_hit_mean = _safe_mean(warm_hit_ratios)
        warm_hit_best = round(max(warm_hit_ratios), 4)
        warm_cached_mean = int(
            round(_safe_mean([float(w.metrics.cached_tokens) for w in warm_runs]))
        )
        warm_cost_mean = round(
            statistics.fmean([w.metrics.estimated_cost_usd for w in warm_runs]), 6
        )
        speedup = round(cold.metrics.ttft_s / warm_ttft_mean, 2) if warm_ttft_mean > 0 else 0.0
        best_speedup = round(cold.metrics.ttft_s / warm_ttft_best, 2) if warm_ttft_best > 0 else 0.0
        cost_saved_pct = (
            round((1.0 - warm_cost_mean / cold.metrics.estimated_cost_usd) * 100.0, 1)
            if cold.metrics.estimated_cost_usd > 0
            else 0.0
        )
        replica_hits = sum(1 for w in warm_runs if w.metrics.cache_hit_ratio >= 0.5)
        cache_pairs_summary.append(
            {
                "pair_id": pair_id,
                "target_tokens": cold.target_tokens,
                "actual_prompt_tokens": warm_runs[0].metrics.prompt_tokens,
                "warm_repeats": len(warm_runs),
                "warm_replica_hits": replica_hits,
                "warm_cached_tokens": warm_cached_mean,
                "warm_cache_hit_ratio": warm_hit_mean,
                "warm_best_cache_hit_ratio": warm_hit_best,
                "cold_ttft_s": cold.metrics.ttft_s,
                "warm_ttft_s": warm_ttft_mean,
                "warm_best_ttft_s": warm_ttft_best,
                "warm_worst_ttft_s": warm_ttft_worst,
                "warm_ttft_stdev_s": warm_ttft_stdev,
                "ttft_speedup_x": speedup,
                "warm_best_speedup_x": best_speedup,
                "cold_cost_usd": cold.metrics.estimated_cost_usd,
                "warm_cost_usd": warm_cost_mean,
                "cost_saved_pct": cost_saved_pct,
                "both_passed": cold.passed and all(w.passed for w in warm_runs),
            }
        )

    return {
        "total_cases": total,
        "passed_cases": passed,
        "error_cases": errors,
        "reasoning_truncated_cases": sum(1 for r in valid if r.metrics.reasoning_truncated),
        "overall_accuracy": round(passed / total, 4) if total else 0.0,
        "mean_score": _safe_mean([r.score for r in results]),
        "mean_ttft_s": _safe_mean([r.metrics.ttft_s for r in valid]),
        "mean_output_tok_per_s": round(_safe_mean([r.metrics.output_tok_per_s for r in valid]), 1),
        "mean_reasoning_tokens": round(
            _safe_mean([float(r.metrics.reasoning_tokens) for r in valid]), 1
        ),
        "total_prompt_tokens": sum(r.metrics.prompt_tokens for r in valid),
        "total_cached_tokens": sum(r.metrics.cached_tokens for r in valid),
        "total_completion_tokens": sum(r.metrics.completion_tokens for r in valid),
        "total_estimated_cost_usd": round(sum(r.metrics.estimated_cost_usd for r in valid), 4),
        "by_task": task_summary,
        "by_length": length_summary,
        "cache_pairs": cache_pairs_summary,
    }


def compare_reports(baseline: SweepReport, candidate: SweepReport) -> dict[str, Any]:
    """Compare two SweepReports and compute deltas across accuracy, TTFT, and cost."""
    b_sum = baseline.summary
    c_sum = candidate.summary
    b_acc = validate_finite_float(
        b_sum.get("overall_accuracy", 0.0), "baseline.summary.overall_accuracy", min_value=0.0
    )
    c_acc = validate_finite_float(
        c_sum.get("overall_accuracy", 0.0), "candidate.summary.overall_accuracy", min_value=0.0
    )
    b_ttft = validate_finite_float(
        b_sum.get("mean_ttft_s", 0.0), "baseline.summary.mean_ttft_s", min_value=0.0
    )
    c_ttft = validate_finite_float(
        c_sum.get("mean_ttft_s", 0.0), "candidate.summary.mean_ttft_s", min_value=0.0
    )
    b_cost = validate_finite_float(
        b_sum.get("total_estimated_cost_usd", 0.0),
        "baseline.summary.total_estimated_cost_usd",
        min_value=0.0,
    )
    c_cost = validate_finite_float(
        c_sum.get("total_estimated_cost_usd", 0.0),
        "candidate.summary.total_estimated_cost_usd",
        min_value=0.0,
    )

    b_by_id = {r.case_id: r for r in baseline.results}
    c_by_id = {r.case_id: r for r in candidate.results}
    regressions: list[str] = []
    improvements: list[str] = []
    for cid, b_res in b_by_id.items():
        c_res = c_by_id.get(cid)
        if not c_res:
            continue
        if b_res.passed and not c_res.passed:
            regressions.append(cid)
        elif not b_res.passed and c_res.passed:
            improvements.append(cid)

    return {
        "baseline_model": baseline.model,
        "candidate_model": candidate.model,
        "baseline_accuracy": b_acc,
        "candidate_accuracy": c_acc,
        "accuracy_delta": round(c_acc - b_acc, 4),
        "baseline_mean_ttft_s": b_ttft,
        "candidate_mean_ttft_s": c_ttft,
        "ttft_delta_s": round(c_ttft - b_ttft, 4),
        "baseline_cost_usd": b_cost,
        "candidate_cost_usd": c_cost,
        "cost_delta_usd": round(c_cost - b_cost, 4),
        "regressions": sorted(regressions),
        "improvements": sorted(improvements),
    }
