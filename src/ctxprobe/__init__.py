"""ctxprobe: Ultra-long-context (64K-4M) LLM evaluation and prefix-cache profiler."""

from ctxprobe.client import DEFAULT_MAX_TOKENS, CassetteStore, OpenAICompatClient, run_sweep
from ctxprobe.haystack import DEFAULT_CHARS_PER_TOKEN, DEFAULT_CODE_CHARS_PER_TOKEN
from ctxprobe.models import (
    CtxProbeError,
    PricingConfig,
    ProbeCase,
    ProbeMetrics,
    ProbeResult,
    SweepReport,
    ValidationError,
    format_token_count,
    parse_token_length,
)
from ctxprobe.probes import (
    build_cache_probe_pair,
    build_code_trace_case,
    build_contradiction_case,
    build_multihop_case,
    build_sweep_cases,
)
from ctxprobe.report import (
    load_json_report,
    render_html_report,
    render_markdown_report,
    save_json_report,
)
from ctxprobe.scoring import compare_reports, score_probe, summarize_results

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_CHARS_PER_TOKEN",
    "DEFAULT_CODE_CHARS_PER_TOKEN",
    "DEFAULT_MAX_TOKENS",
    "CassetteStore",
    "CtxProbeError",
    "OpenAICompatClient",
    "PricingConfig",
    "ProbeCase",
    "ProbeMetrics",
    "ProbeResult",
    "SweepReport",
    "ValidationError",
    "build_cache_probe_pair",
    "build_code_trace_case",
    "build_contradiction_case",
    "build_multihop_case",
    "build_sweep_cases",
    "compare_reports",
    "format_token_count",
    "load_json_report",
    "parse_token_length",
    "render_html_report",
    "render_markdown_report",
    "run_sweep",
    "save_json_report",
    "score_probe",
    "summarize_results",
]
