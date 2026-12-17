"""Command-line interface for ctxprobe."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from ctxprobe.client import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    OpenAICompatClient,
    run_sweep,
)
from ctxprobe.haystack import DEFAULT_CHARS_PER_TOKEN, DEFAULT_CODE_CHARS_PER_TOKEN, estimate_tokens
from ctxprobe.models import (
    VALID_EFFORTS,
    VALID_TASKS,
    CtxProbeError,
    PricingConfig,
    ProbeResult,
    ValidationError,
    format_token_count,
    parse_token_length,
    validate_finite_float,
    validate_int,
)
from ctxprobe.probes import build_sweep_cases
from ctxprobe.report import (
    load_json_report,
    render_html_report,
    render_markdown_report,
    save_json_report,
)
from ctxprobe.scoring import compare_reports


def _parse_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctxprobe",
        description="Ultra-long-context (64K-4M) LLM degradation & implicit prefix-cache profiler.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a long-context evaluation sweep.")
    run_p.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Model ID (default: {DEFAULT_MODEL})"
    )
    run_p.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})",
    )
    run_p.add_argument(
        "--api-key-env",
        default="SUBQ_API_KEY",
        help="Env var holding the API key (default: SUBQ_API_KEY)",
    )
    run_p.add_argument(
        "--tasks",
        default="multihop,contradiction,code_trace,cache_probe",
        help=f"Comma-separated probe tasks from {','.join(VALID_TASKS)}",
    )
    run_p.add_argument(
        "--lengths",
        default="64k,256k,1m",
        help="Comma-separated target token lengths (e.g. 64k,256k,1m,2m,3.5m)",
    )
    run_p.add_argument(
        "--depths",
        default="0.15,0.50,0.85",
        help="Comma-separated fractional depths in [0, 1] for depth-grid tasks",
    )
    run_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    run_p.add_argument(
        "--reasoning-effort",
        default="low",
        choices=[*VALID_EFFORTS, "none"],
        help="Reasoning effort parameter (use 'none' to omit; default: low)",
    )
    run_p.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max completion tokens (default: {DEFAULT_MAX_TOKENS})",
    )
    run_p.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="HTTP timeout per request in seconds (default: 300)",
    )
    run_p.add_argument(
        "--no-stream", action="store_true", help="Disable SSE streaming (disables granular TTFT)"
    )
    run_p.add_argument(
        "--chars-per-token",
        type=float,
        default=DEFAULT_CHARS_PER_TOKEN,
        help=f"Calibration ratio for prose haystack sizing (default: {DEFAULT_CHARS_PER_TOKEN})",
    )
    run_p.add_argument(
        "--code-chars-per-token",
        type=float,
        default=DEFAULT_CODE_CHARS_PER_TOKEN,
        help=f"Calibration ratio for code_trace haystack sizing (default: {DEFAULT_CODE_CHARS_PER_TOKEN})",
    )
    run_p.add_argument(
        "--warm-repeats",
        type=int,
        default=1,
        help="Number of warm follow-up calls per cache_probe tier (default: 1)",
    )
    run_p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Concurrent workers for non-cache tasks (default: 1)",
    )
    run_p.add_argument(
        "--input-price", type=float, default=0.10, help="Input price per 1M tokens in USD"
    )
    run_p.add_argument(
        "--cached-price", type=float, default=0.01, help="Cached input price per 1M tokens in USD"
    )
    run_p.add_argument(
        "--output-price", type=float, default=0.50, help="Output price per 1M tokens in USD"
    )
    run_p.add_argument(
        "--record-cassette", type=Path, help="Path to record sanitized JSONL replay cassette"
    )
    run_p.add_argument(
        "--replay-cassette",
        type=Path,
        help="Path to replay offline JSONL cassette without API calls",
    )
    run_p.add_argument("--out-json", type=Path, help="Output path for JSON report")
    run_p.add_argument("--out-md", type=Path, help="Output path for Markdown report")
    run_p.add_argument("--out-html", type=Path, help="Output path for self-contained HTML report")
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate probes and print budget plan without calling API",
    )

    rep_p = sub.add_parser(
        "report", help="Render Markdown or HTML from an existing JSON sweep report."
    )
    rep_p.add_argument("input_json", type=Path, help="Path to ctxprobe JSON report")
    rep_p.add_argument("--out-md", type=Path, help="Write Markdown report to file")
    rep_p.add_argument("--out-html", type=Path, help="Write HTML report to file")

    cmp_p = sub.add_parser(
        "compare", help="Compare two ctxprobe JSON reports and optionally enforce a CI gate."
    )
    cmp_p.add_argument("baseline_json", type=Path, help="Baseline JSON report")
    cmp_p.add_argument("candidate_json", type=Path, help="Candidate JSON report")
    cmp_p.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Fail with exit code 2 if candidate accuracy < threshold (0..1)",
    )
    cmp_p.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit machine-readable JSON diff"
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    tasks = _parse_csv(args.tasks)
    if not tasks:
        raise ValidationError("--tasks must specify at least one task.")
    for t in tasks:
        if t not in VALID_TASKS:
            raise ValidationError(f"Unknown task {t!r}; choose from {', '.join(VALID_TASKS)}.")

    lengths = [parse_token_length(x) for x in _parse_csv(args.lengths)]
    if not lengths:
        raise ValidationError("--lengths must specify at least one length.")

    depths = [
        validate_finite_float(x, f"depth {x!r}", min_value=0.0, max_value=1.0)
        for x in _parse_csv(args.depths)
    ]
    if not depths:
        raise ValidationError("--depths must specify at least one depth.")

    cpt = validate_finite_float(
        args.chars_per_token, "--chars-per-token", min_value=1.0, max_value=12.0
    )
    code_cpt = validate_finite_float(
        args.code_chars_per_token, "--code-chars-per-token", min_value=1.0, max_value=12.0
    )
    warm_repeats = validate_int(args.warm_repeats, "--warm-repeats", min_value=1, max_value=20)
    concurrency = validate_int(args.concurrency, "--concurrency", min_value=1, max_value=64)
    timeout = validate_finite_float(args.timeout, "--timeout", min_value=1.0, max_value=3600.0)
    if args.max_tokens < 16:
        raise ValidationError("--max-tokens must be >= 16.")

    pricing = PricingConfig(
        input_per_1m=validate_finite_float(args.input_price, "--input-price", min_value=0.0),
        cached_input_per_1m=validate_finite_float(
            args.cached_price, "--cached-price", min_value=0.0
        ),
        output_per_1m=validate_finite_float(args.output_price, "--output-price", min_value=0.0),
    )

    if args.replay_cassette is not None and not args.dry_run:
        try:
            is_file = args.replay_cassette.is_file()
        except OSError as exc:
            raise ValidationError(
                f"Invalid --replay-cassette path {args.replay_cassette!s}: {exc}"
            ) from exc
        if not is_file:
            raise ValidationError(f"Replay cassette not found: {args.replay_cassette}")

    cases = build_sweep_cases(
        tasks=tasks,
        lengths=lengths,
        depths=depths,
        seed=args.seed,
        chars_per_token=cpt,
        code_chars_per_token=code_cpt,
        warm_repeats=warm_repeats,
    )

    if args.dry_run:
        total_est = sum(
            estimate_tokens(c.system_prompt, code_cpt if c.task == "code_trace" else cpt)
            + estimate_tokens(c.user_prompt, code_cpt if c.task == "code_trace" else cpt)
            for c in cases
        )
        print(
            f"Dry run: {len(cases)} probe cases generated (est. {total_est:,} total input tokens)."
        )
        for c in cases:
            case_cpt = code_cpt if c.task == "code_trace" else cpt
            est = estimate_tokens(c.system_prompt, case_cpt) + estimate_tokens(
                c.user_prompt, case_cpt
            )
            print(
                f"  - {c.case_id:<22} task={c.task:<13} target={format_token_count(c.target_tokens):<6} "
                f"depth={int(round(c.depth_pct * 100)):>2}% pass={c.cache_pass:<6} est_tok={est:,}"
            )
        return 0

    effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    client: OpenAICompatClient | None = None
    if not args.replay_cassette:
        if args.api_key_env:
            api_key = os.environ.get(args.api_key_env, "").strip()
            if not api_key:
                raise ValidationError(
                    f"Environment variable {args.api_key_env!r} is not set. "
                    "Export your API key or pass --replay-cassette / --dry-run."
                )
        else:
            api_key = ""
        client = OpenAICompatClient(
            base_url=args.base_url,
            api_key=api_key,
            timeout_s=timeout,
            stream=not args.no_stream,
        )

    def _log_progress(idx: int, total: int, res: ProbeResult) -> None:
        tag = "PASS" if res.passed else ("ERR " if res.error is not None else "FAIL")
        if res.error:
            suffix = f" err={res.error[:120]}"
        elif res.metrics.reasoning_truncated:
            suffix = " WARN=reasoning_truncated"
        else:
            suffix = ""
        print(
            f"[{idx:>2}/{total}] {tag} {res.case_id:<22} "
            f"tok={res.metrics.prompt_tokens:>9,} cached={res.metrics.cached_tokens:>9,} "
            f"ttft={res.metrics.ttft_s:>6.2f}s reason={res.metrics.reasoning_tokens:>4}{suffix}",
            file=sys.stderr,
            flush=True,
        )

    report = run_sweep(
        cases,
        model=args.model,
        base_url=args.base_url,
        client=client,
        pricing=pricing,
        reasoning_effort=effort,
        max_tokens=args.max_tokens,
        concurrency=concurrency,
        record_cassette=args.record_cassette,
        replay_cassette=args.replay_cassette,
        on_result=_log_progress,
    )

    if args.out_json:
        save_json_report(report, args.out_json)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_report(report), encoding="utf-8", newline="\n")
    if args.out_html:
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(render_html_report(report), encoding="utf-8", newline="\n")

    print(render_markdown_report(report))
    if report.summary.get("total_cases", 0) > 0 and (
        report.summary.get("error_cases", 0) == report.summary.get("total_cases", 0)
    ):
        return 1
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    report = load_json_report(args.input_json)
    md = render_markdown_report(report)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8", newline="\n")
    if args.out_html:
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(render_html_report(report), encoding="utf-8", newline="\n")
    if not args.out_md and not args.out_html:
        print(md)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if args.min_accuracy is not None:
        validate_finite_float(args.min_accuracy, "--min-accuracy", min_value=0.0, max_value=1.0)

    baseline = load_json_report(args.baseline_json)
    candidate = load_json_report(args.candidate_json)
    diff = compare_reports(baseline, candidate)

    if args.as_json:
        print(json.dumps(diff, indent=2, allow_nan=False))
    else:
        print(
            f"Comparison: {diff['baseline_model']} -> {diff['candidate_model']}\n"
            f"  Accuracy:  {diff['baseline_accuracy'] * 100:.1f}% -> {diff['candidate_accuracy'] * 100:.1f}% "
            f"(delta {diff['accuracy_delta'] * 100:+.1f} pp)\n"
            f"  Mean TTFT: {diff['baseline_mean_ttft_s']:.2f}s -> {diff['candidate_mean_ttft_s']:.2f}s "
            f"(delta {diff['ttft_delta_s']:+.2f}s)\n"
            f"  Est. Cost: ${diff['baseline_cost_usd']:.4f} -> ${diff['candidate_cost_usd']:.4f} "
            f"(delta ${diff['cost_delta_usd']:+.4f})\n"
            f"  Regressions: {len(diff['regressions'])} {diff['regressions']}\n"
            f"  Improvements: {len(diff['improvements'])} {diff['improvements']}"
        )

    if args.min_accuracy is not None and diff["candidate_accuracy"] < args.min_accuracy:
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "compare":
            return _cmd_compare(args)
        raise ValidationError(f"Unknown command: {args.command}")
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except (OSError, ValueError, io.UnsupportedOperation):
            pass
        return 0
    except ValidationError as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 1
    except (CtxProbeError, OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
