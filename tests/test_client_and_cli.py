"""Tests for streaming parser, VCR cassette replay, report renderers, and CLI."""

from __future__ import annotations

import http.client
import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from ctxprobe.cli import main
from ctxprobe.client import (
    CassetteStore,
    OpenAICompatClient,
    RawCompletion,
    prompt_fingerprint,
    run_sweep,
)
from ctxprobe.models import CtxProbeError, PricingConfig, SweepReport, ValidationError
from ctxprobe.probes import build_sweep_cases
from ctxprobe.report import (
    load_json_report,
    render_html_report,
    render_markdown_report,
    save_json_report,
)


def test_stream_parser_extracts_content_and_usage() -> None:
    sse_lines = [
        b'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n',
        b'data: {"choices":[{"index":0,"delta":{"content":"{\\"ok\\": "},"finish_reason":null}]}\n',
        b'data: {"choices":[{"index":0,"delta":{"content":"true}"},"finish_reason":"stop"}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":10000,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":9500},"completion_tokens_details":{"reasoning_tokens":18}}}\n',
        b"data: [DONE]\n",
    ]
    client = OpenAICompatClient()
    raw = client._parse_stream(sse_lines, t0=0.0)
    assert raw.content == '{"ok": true}'
    assert raw.prompt_tokens == 10_000
    assert raw.cached_tokens == 9_500
    assert raw.completion_tokens == 30
    assert raw.reasoning_tokens == 18
    assert raw.finish_reason == "stop"


def test_cassette_record_replay_and_reports(tmp_path: Path) -> None:
    cases = build_sweep_cases(
        tasks=["multihop", "cache_probe"],
        lengths=[4_000],
        depths=[0.5],
        seed=42,
    )
    cassette = tmp_path / "run.jsonl"
    store = CassetteStore(cassette)
    for c in cases:
        fp = prompt_fingerprint(c.system_prompt, c.user_prompt, "subq-savant-1.4", "low")
        cached = 3900 if c.cache_pass == "warm" else 0
        ttft = 0.8 if c.cache_pass == "warm" else 3.2
        store.record(
            fp,
            c.case_id,
            RawCompletion(
                content=json.dumps(c.expected),
                prompt_tokens=4050,
                cached_tokens=cached,
                completion_tokens=45,
                reasoning_tokens=15,
                ttft_s=ttft,
                total_latency_s=ttft + 0.4,
                finish_reason="stop",
            ),
        )

    report = run_sweep(
        cases,
        model="subq-savant-1.4",
        replay_cassette=cassette,
        reasoning_effort="low",
    )
    assert report.summary["overall_accuracy"] == 1.0
    assert report.summary["cache_pairs"][0]["ttft_speedup_x"] == 4.0

    json_path = tmp_path / "report.json"
    save_json_report(report, json_path)
    loaded = load_json_report(json_path)
    assert loaded.model == "subq-savant-1.4"
    assert len(loaded.results) == 3

    md = render_markdown_report(loaded)
    assert "Implicit Prefix-Cache Benchmark" in md
    assert "subq-savant-1.4" in md

    html_doc = render_html_report(loaded)
    assert "<!DOCTYPE html>" in html_doc
    assert "<svg" in html_doc


def test_cli_dry_run_replay_report_and_compare(tmp_path: Path) -> None:
    # 1. Dry run succeeds without API key
    rc = main(["run", "--tasks", "multihop", "--lengths", "4k", "--depths", "0.5", "--dry-run"])
    assert rc == 0

    # 2. Replay via CLI -> JSON, MD, HTML
    cases = build_sweep_cases(tasks=["multihop"], lengths=[4_000], depths=[0.5], seed=42)
    cassette = tmp_path / "c.jsonl"
    store = CassetteStore(cassette)
    fp = prompt_fingerprint(cases[0].system_prompt, cases[0].user_prompt, "subq-savant-1.4", "low")
    store.record(
        fp,
        cases[0].case_id,
        RawCompletion(json.dumps(cases[0].expected), 4000, 0, 20, 5, 1.0, 1.2, "stop"),
    )

    out_json = tmp_path / "r.json"
    out_md = tmp_path / "r.md"
    out_html = tmp_path / "r.html"
    rc_run = main(
        [
            "run",
            "--tasks",
            "multihop",
            "--lengths",
            "4k",
            "--depths",
            "0.5",
            "--replay-cassette",
            str(cassette),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--out-html",
            str(out_html),
        ]
    )
    assert rc_run == 0
    assert out_json.exists() and out_md.exists() and out_html.exists()

    # 3. Re-render via `report` subcommand
    out_html2 = tmp_path / "r2.html"
    assert main(["report", str(out_json), "--out-html", str(out_html2)]) == 0
    assert out_html2.exists()

    # 4. Compare subcommand with passing and failing CI threshold
    assert main(["compare", str(out_json), str(out_json), "--min-accuracy", "0.9"]) == 0
    fail_json = tmp_path / "fail.json"
    fail_data = json.loads(out_json.read_text(encoding="utf-8"))
    fail_data["summary"]["overall_accuracy"] = 0.5
    fail_json.write_text(json.dumps(fail_data), encoding="utf-8")
    assert main(["compare", str(out_json), str(fail_json), "--min-accuracy", "0.9"]) == 2
    assert main(["compare", str(out_json), str(out_json), "--json"]) == 0

    # 5. Invalid CLI numeric flag or missing replay cassette returns exit code 1 cleanly
    assert main(["run", "--lengths", "nan", "--dry-run"]) == 1
    assert main(["run", "--replay-cassette", str(tmp_path / "missing.jsonl")]) == 1
    assert main(["run", "--replay-cassette", "bad<path>|?.jsonl"]) == 1


def test_bundled_savant_cassette_replays_64k_offline() -> None:
    cassette = (
        Path(__file__).resolve().parent.parent / "benchmarks" / "subq-savant-1.4" / "cassette.jsonl"
    )
    assert cassette.exists()
    cases = build_sweep_cases(
        tasks=["multihop", "contradiction", "code_trace", "cache_probe"],
        lengths=[64_000],
        depths=[0.50],
        seed=42,
    )
    report = run_sweep(
        cases,
        model="subq-savant-1.4",
        replay_cassette=cassette,
        reasoning_effort="low",
    )
    assert report.summary["total_cases"] == 5
    assert report.summary["passed_cases"] == 5
    assert report.summary["error_cases"] == 0


def test_bom_and_strict_json_rejection(tmp_path: Path) -> None:
    report_path = tmp_path / "bom_report.json"
    sample = SweepReport(
        schema_version="1.0",
        model="subq-savant-1.4",
        base_url="https://api.subq.ai/v1",
        reasoning_effort="low",
        created_at="2026-12-14T00:00:00Z",
        pricing=PricingConfig(),
        results=[],
        summary={"overall_accuracy": 1.0},
    )
    report_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(sample.to_dict()).encode("utf-8"))
    loaded = load_json_report(report_path)
    assert loaded.model == "subq-savant-1.4"

    nan_report = tmp_path / "nan.json"
    nan_report.write_text('{"results": [], "summary": {"overall_accuracy": NaN}}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_json_report(nan_report)

    cassette_path = tmp_path / "bom_cassette.jsonl"
    entry = {
        "fingerprint": "abc123",
        "case_id": "c1",
        "content": "{}",
        "prompt_tokens": 10,
        "cached_tokens": 0,
        "completion_tokens": 5,
        "reasoning_tokens": 0,
        "ttft_s": 0.1,
        "total_latency_s": 0.2,
    }
    cassette_path.write_bytes(b"\xef\xbb\xbf" + (json.dumps(entry) + "\n").encode("utf-8"))
    store = CassetteStore(cassette_path, must_exist=True)
    assert store.get("abc123") is not None

    nan_cassette = tmp_path / "nan_cassette.jsonl"
    nan_cassette.write_text('{"fingerprint": "x", "ttft_s": NaN}\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        CassetteStore(nan_cassette, must_exist=True)


def test_client_validation_retries_and_error_payloads() -> None:
    with pytest.raises(ValidationError):
        OpenAICompatClient(base_url="file:///etc/passwd")
    with pytest.raises(ValidationError):
        OpenAICompatClient(timeout_s=float("nan"))

    client = OpenAICompatClient(max_retries=1, stream=False)
    with pytest.raises(ValidationError):
        client.complete(
            model="m",
            system_prompt="s",
            user_prompt="u",
            temperature=float("inf"),
        )

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    good_body = json.dumps(
        {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
    ).encode("utf-8")

    with (
        patch("time.sleep"),
        patch(
            "urllib.request.urlopen",
            side_effect=[http.client.IncompleteRead(b"partial"), _FakeResp(good_body)],
        ),
    ):
        raw = client.complete(model="m", system_prompt="s", user_prompt="u")
        assert raw.content == '{"ok": true}'

    err_http = urllib.error.HTTPError(
        "https://api.subq.ai/v1/chat/completions",
        401,
        "Unauthorized",
        {},  # type: ignore[arg-type]
        io.BytesIO(b"bad key"),
    )
    with patch("urllib.request.urlopen", side_effect=err_http), pytest.raises(CtxProbeError):
        client.complete(model="m", system_prompt="s", user_prompt="u")

    stream_client = OpenAICompatClient(stream=True)
    with pytest.raises(CtxProbeError):
        stream_client._parse_stream([b'data: {"error": {"message": "overloaded"}}\n'], t0=0.0)


def test_html_xss_escape_and_broken_pipe_and_empty_error(tmp_path: Path) -> None:
    xss_report = SweepReport(
        schema_version="1.0",
        model="<script>alert(1)</script>",
        base_url="https://api.subq.ai/v1",
        reasoning_effort="low",
        created_at="2026-12-14T00:00:00Z",
        pricing=PricingConfig(),
        results=[],
        summary={"overall_accuracy": 0.0},
    )
    html_out = render_html_report(xss_report)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    cases = build_sweep_cases(tasks=["multihop"], lengths=[4_000], depths=[0.5], seed=42)

    class _EmptyErrClient(OpenAICompatClient):
        def complete(self, **kwargs: object) -> RawCompletion:  # type: ignore[override]
            raise TimeoutError()

    err_report = run_sweep(cases, client=_EmptyErrClient())
    assert err_report.results[0].error == "TimeoutError"
    assert "| ERR |" in render_markdown_report(err_report)

    with patch("ctxprobe.cli._cmd_run", side_effect=BrokenPipeError()):
        assert main(["run", "--lengths", "4k", "--depths", "0.5", "--dry-run"]) == 0
