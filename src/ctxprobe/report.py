"""JSON, Markdown, and self-contained HTML/SVG report renderers for ctxprobe."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from ctxprobe.models import (
    SweepReport,
    ValidationError,
    format_token_count,
    reject_nonfinite_json_constant,
)


def save_json_report(report: SweepReport, path: Path) -> None:
    """Serialize a SweepReport to strict finite-float JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n")


def load_json_report(path: Path) -> SweepReport:
    """Load and validate a SweepReport from JSON (BOM-safe)."""
    try:
        text = path.read_text(encoding="utf-8-sig")
        raw = json.loads(text, parse_constant=reject_nonfinite_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Failed to read report {path}: {exc}") from exc
    return SweepReport.from_dict(raw)


def _summary_float(summary: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = summary.get(key)
    return float(val) if val is not None else default


def _summary_int(summary: dict[str, Any], key: str, default: int = 0) -> int:
    val = summary.get(key)
    return int(val) if val is not None else default


def render_markdown_report(report: SweepReport) -> str:
    """Render a concise, GitHub-ready Markdown benchmark report."""
    s = report.summary
    trunc_cases = sum(1 for r in report.results if r.metrics.reasoning_truncated)
    lines: list[str] = [
        f"# ctxprobe Report: `{report.model}`",
        "",
        f"- **Endpoint:** `{report.base_url}`",
        f"- **Reasoning Effort:** `{report.reasoning_effort or 'default'}`",
        f"- **Generated:** `{report.created_at}`",
        f"- **Overall Accuracy:** **{_summary_float(s, 'overall_accuracy') * 100:.1f}%** "
        f"({_summary_int(s, 'passed_cases')}/{_summary_int(s, 'total_cases')} passed, {_summary_int(s, 'error_cases')} errors)",
        f"- **Mean TTFT:** {_summary_float(s, 'mean_ttft_s'):.2f}s | "
        f"**Mean Reasoning Tokens:** {_summary_float(s, 'mean_reasoning_tokens'):.1f} | "
        f"**Total Prompt Tokens:** {_summary_int(s, 'total_prompt_tokens'):,} | "
        f"**Est. Cost:** ${_summary_float(s, 'total_estimated_cost_usd'):.4f}",
        "",
    ]
    if trunc_cases > 0:
        lines.extend(
            [
                f"> **Warning:** {trunc_cases} case(s) hit `reasoning_truncated` "
                "(`completion_tokens == reasoning_tokens > 0`); increase `--max-tokens`.",
                "",
            ]
        )
    lines.extend(
        [
            "## Accuracy & Latency by Context Length",
            "",
            "| Target Tier | Mean Prompt Tokens | Accuracy | Mean TTFT (s) | Mean Reasoning Tok | Mean Cache Hit |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tier, stats in (s.get("by_length") or {}).items():
        lines.append(
            f"| {tier} | {stats['mean_prompt_tokens']:,} | "
            f"{stats['accuracy'] * 100:.1f}% ({stats['passed']}/{stats['total']}) | "
            f"{stats['mean_ttft_s']:.2f} | {stats['mean_reasoning_tokens']:.1f} | "
            f"{stats['mean_cache_hit_ratio'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Accuracy by Task",
            "",
            "| Task | Accuracy | Mean Score | Mean TTFT (s) | Mean Reasoning Tok |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, stats in (s.get("by_task") or {}).items():
        lines.append(
            f"| `{task}` | {stats['accuracy'] * 100:.1f}% ({stats['passed']}/{stats['total']}) | "
            f"{stats['mean_score']:.2f} | {stats['mean_ttft_s']:.2f} | {stats['mean_reasoning_tokens']:.1f} |"
        )

    cache_pairs = s.get("cache_pairs") or []
    if cache_pairs:
        has_multi_warm = any(p.get("warm_repeats", 1) > 1 for p in cache_pairs)
        if has_multi_warm:
            lines.extend(
                [
                    "",
                    "## Implicit Prefix-Cache Benchmark (Cold vs. Warm)",
                    "",
                    "| Tier | Prompt Tokens | Warm Cached Tokens | Cache Hit % | Replica Hits | Cold TTFT (s) | Warm TTFT (mean / best / stdev) | Speedup | Cost Saved |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for p in cache_pairs:
                repeats = p.get("warm_repeats", 1)
                hits = p.get("warm_replica_hits", 1 if p["warm_cache_hit_ratio"] >= 0.5 else 0)
                best_t = p.get("warm_best_ttft_s", p["warm_ttft_s"])
                stdev_t = p.get("warm_ttft_stdev_s", 0.0)
                lines.append(
                    f"| {format_token_count(p['target_tokens'])} | {p['actual_prompt_tokens']:,} | "
                    f"{p['warm_cached_tokens']:,} | {p['warm_cache_hit_ratio'] * 100:.1f}% | "
                    f"{hits}/{repeats} | {p['cold_ttft_s']:.2f} | "
                    f"{p['warm_ttft_s']:.2f}s / {best_t:.2f}s / {stdev_t:.2f}s | "
                    f"{p['ttft_speedup_x']:.2f}x | {p['cost_saved_pct']:.1f}% |"
                )
        else:
            lines.extend(
                [
                    "",
                    "## Implicit Prefix-Cache Benchmark (Cold vs. Warm)",
                    "",
                    "| Tier | Prompt Tokens | Warm Cached Tokens | Cache Hit % | Cold TTFT (s) | Warm TTFT (s) | Speedup | Cost Saved |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for p in cache_pairs:
                lines.append(
                    f"| {format_token_count(p['target_tokens'])} | {p['actual_prompt_tokens']:,} | "
                    f"{p['warm_cached_tokens']:,} | {p['warm_cache_hit_ratio'] * 100:.1f}% | "
                    f"{p['cold_ttft_s']:.2f} | {p['warm_ttft_s']:.2f} | "
                    f"{p['ttft_speedup_x']:.2f}x | {p['cost_saved_pct']:.1f}% |"
                )

    lines.extend(
        [
            "",
            "## Per-Case Results",
            "",
            "| Case ID | Task | Prompt Tok | Cached Tok | Depth | Pass | TTFT (s) | Reasoning Tok | Cost ($) |",
            "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
        ]
    )
    for r in report.results:
        status = "PASS" if r.passed else ("ERR" if r.error is not None else "FAIL")
        reason_cell = (
            f"{r.metrics.reasoning_tokens} (trunc)"
            if r.metrics.reasoning_truncated
            else f"{r.metrics.reasoning_tokens}"
        )
        lines.append(
            f"| `{r.case_id}` | `{r.task}` | {r.metrics.prompt_tokens:,} | "
            f"{r.metrics.cached_tokens:,} | {int(round(r.depth_pct * 100))}% | {status} | "
            f"{r.metrics.ttft_s:.2f} | {reason_cell} | {r.metrics.estimated_cost_usd:.5f} |"
        )
    return "\n".join(lines) + "\n"


def _score_color(score: float, has_error: bool = False) -> str:
    if has_error:
        return "#6b7280"
    if score >= 0.9:
        return "#10b981"
    if score >= 0.5:
        return "#f59e0b"
    return "#ef4444"


def _build_heatmap_svg(report: SweepReport) -> str:
    """Build a self-contained SVG heatmap of Score by Context Length x Depth."""
    non_cache = [r for r in report.results if r.task != "cache_probe"]
    if not non_cache:
        return "<p class='muted'>No depth-grid probes in this sweep.</p>"

    lengths = sorted({r.target_tokens for r in non_cache})
    depths = sorted({round(r.depth_pct, 2) for r in non_cache})

    cell_w, cell_h = 84, 42
    left_pad, top_pad = 78, 36
    width = left_pad + len(lengths) * cell_w + 24
    height = top_pad + len(depths) * cell_h + 24

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;font-family:ui-monospace,monospace;">'
    ]
    for ci, length in enumerate(lengths):
        x = left_pad + ci * cell_w + cell_w / 2
        parts.append(
            f'<text x="{x:.1f}" y="22" text-anchor="middle" fill="#cbd5e1" font-size="12">'
            f"{html.escape(format_token_count(length))}</text>"
        )

    for ri, depth in enumerate(depths):
        y = top_pad + ri * cell_h
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="end" '
            f'fill="#cbd5e1" font-size="12">{int(round(depth * 100))}%</text>'
        )
        for ci, length in enumerate(lengths):
            cell_results = [
                r for r in non_cache if r.target_tokens == length and round(r.depth_pct, 2) == depth
            ]
            x = left_pad + ci * cell_w
            if not cell_results:
                parts.append(
                    f'<rect x="{x + 3}" y="{y + 3}" width="{cell_w - 6}" height="{cell_h - 6}" '
                    f'rx="6" fill="#1e293b" stroke="#334155"/>'
                )
                continue
            avg_score = sum(r.score for r in cell_results) / len(cell_results)
            all_err = all(r.error is not None for r in cell_results)
            color = _score_color(avg_score, all_err)
            label = "ERR" if all_err else f"{avg_score * 100:.0f}%"
            parts.append(
                f'<rect x="{x + 3}" y="{y + 3}" width="{cell_w - 6}" height="{cell_h - 6}" '
                f'rx="6" fill="{color}" fill-opacity="0.85"/>'
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="middle" '
                f'fill="#0f172a" font-weight="700" font-size="12">{label}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _build_cache_svg(cache_pairs: list[dict[str, Any]]) -> str:
    """Build a compact horizontal bar SVG comparing Cold vs Warm TTFT across tiers."""
    if not cache_pairs:
        return "<p class='muted'>No cache_probe pairs recorded in this sweep.</p>"

    max_ttft = max(max(p["cold_ttft_s"], p["warm_ttft_s"], 0.1) for p in cache_pairs)
    has_multi_warm = any(p.get("warm_repeats", 1) > 1 for p in cache_pairs)
    row_h = 54
    left_pad = 72
    bar_max = 340 if has_multi_warm else 360
    width = left_pad + bar_max + (250 if has_multi_warm else 150)
    height = 28 + len(cache_pairs) * row_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;font-family:ui-monospace,monospace;">'
    ]
    for idx, p in enumerate(cache_pairs):
        y = 14 + idx * row_h
        tier = format_token_count(p["target_tokens"])
        cold_w = max(4.0, (p["cold_ttft_s"] / max_ttft) * bar_max)
        warm_w = max(4.0, (p["warm_ttft_s"] / max_ttft) * bar_max)
        repeats = p.get("warm_repeats", 1)
        if repeats > 1:
            hits = p.get("warm_replica_hits", 0)
            best_t = p.get("warm_best_ttft_s", p["warm_ttft_s"])
            warm_lbl = (
                f"Warm {p['warm_ttft_s']:.2f}s (best {best_t:.2f}s, "
                f"{hits}/{repeats} hits, {p['ttft_speedup_x']:.2f}x)"
            )
        else:
            warm_lbl = (
                f"Warm {p['warm_ttft_s']:.2f}s "
                f"({p['ttft_speedup_x']:.2f}x, {p['warm_cache_hit_ratio'] * 100:.0f}% hit)"
            )
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 22}" text-anchor="end" fill="#e2e8f0" font-size="12" font-weight="700">{html.escape(tier)}</text>'
            f'<rect x="{left_pad}" y="{y + 4}" width="{cold_w:.1f}" height="14" rx="4" fill="#38bdf8"/>'
            f'<text x="{left_pad + cold_w + 8:.1f}" y="{y + 15}" fill="#bae6fd" font-size="11">Cold {p["cold_ttft_s"]:.2f}s</text>'
            f'<rect x="{left_pad}" y="{y + 23}" width="{warm_w:.1f}" height="14" rx="4" fill="#10b981"/>'
            f'<text x="{left_pad + warm_w + 8:.1f}" y="{y + 34}" fill="#a7f3d0" font-size="11">{html.escape(warm_lbl)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_html_report(report: SweepReport) -> str:
    """Render a zero-dependency, self-contained HTML benchmark dashboard."""
    s = report.summary
    heatmap_svg = _build_heatmap_svg(report)
    cache_svg = _build_cache_svg(s.get("cache_pairs") or [])
    trunc_cases = sum(1 for r in report.results if r.metrics.reasoning_truncated)
    trunc_banner = (
        f"<div class='alert'><strong>Warning:</strong> {trunc_cases} case(s) exhausted "
        "completion tokens on reasoning (<code>completion_tokens == reasoning_tokens &gt; 0</code>). "
        "Increase <code>--max-tokens</code>.</div>"
        if trunc_cases > 0
        else ""
    )

    rows_html = []
    for r in report.results:
        badge_cls = "pass" if r.passed else ("err" if r.error is not None else "fail")
        badge_txt = "PASS" if r.passed else ("ERR" if r.error is not None else "FAIL")
        trunc_badge = (
            " <span class='badge warn'>trunc</span>" if r.metrics.reasoning_truncated else ""
        )
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(r.case_id)}</code></td>"
            f"<td><code>{html.escape(r.task)}</code></td>"
            f"<td class='num'>{r.metrics.prompt_tokens:,}</td>"
            f"<td class='num'>{r.metrics.cached_tokens:,}</td>"
            f"<td class='num'>{int(round(r.depth_pct * 100))}%</td>"
            f"<td><span class='badge {badge_cls}'>{badge_txt}</span></td>"
            f"<td class='num'>{r.metrics.ttft_s:.2f}s</td>"
            f"<td class='num'>{r.metrics.reasoning_tokens}{trunc_badge}</td>"
            f"<td class='num'>${r.metrics.estimated_cost_usd:.5f}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ctxprobe Report – {html.escape(report.model)}</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#f8fafc; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:1.65rem; }}
  .sub {{ color:var(--muted); margin:0 0 22px; font-size:0.92rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:22px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:0.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:1.4rem; font-weight:700; margin-top:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; margin-bottom:22px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; overflow-x:auto; }}
  .card h2 {{ margin:0 0 14px; font-size:1.05rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.86rem; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700; }}
  .badge.pass {{ background:#064e3b; color:#6ee7b7; }}
  .badge.fail {{ background:#7f1d1d; color:#fca5a5; }}
  .badge.err {{ background:#374151; color:#d1d5db; }}
  .badge.warn {{ background:#78350f; color:#fcd34d; }}
  .alert {{ background:#451a03; border:1px solid #92400e; color:#fde68a; border-radius:10px; padding:12px 16px; margin-bottom:20px; font-size:0.9rem; }}
  .muted {{ color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>ctxprobe – {html.escape(report.model)}</h1>
  <p class="sub">Endpoint: <code>{html.escape(report.base_url)}</code> &middot; Effort: <code>{html.escape(report.reasoning_effort or "default")}</code> &middot; Generated: {html.escape(report.created_at)}</p>
  {trunc_banner}
  <div class="kpis">
    <div class="kpi"><div class="lbl">Overall Accuracy</div><div class="val">{_summary_float(s, "overall_accuracy") * 100:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Mean TTFT</div><div class="val">{_summary_float(s, "mean_ttft_s"):.2f}s</div></div>
    <div class="kpi"><div class="lbl">Mean Reasoning Tok</div><div class="val">{_summary_float(s, "mean_reasoning_tokens"):.1f}</div></div>
    <div class="kpi"><div class="lbl">Total Prompt Tok</div><div class="val">{_summary_int(s, "total_prompt_tokens"):,}</div></div>
    <div class="kpi"><div class="lbl">Estimated Cost</div><div class="val">${_summary_float(s, "total_estimated_cost_usd"):.4f}</div></div>
  </div>
  <div class="grid">
    <div class="card"><h2>Accuracy Heatmap (Length &times; Depth)</h2>{heatmap_svg}</div>
    <div class="card"><h2>Implicit Prefix-Cache TTFT (Cold vs. Warm)</h2>{cache_svg}</div>
  </div>
  <div class="card">
    <h2>Per-Case Telemetry</h2>
    <table>
      <thead><tr><th>Case ID</th><th>Task</th><th class="num">Prompt Tok</th><th class="num">Cached Tok</th><th class="num">Depth</th><th>Status</th><th class="num">TTFT</th><th class="num">Reasoning</th><th class="num">Cost</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
