# ctxprobe

[![CI](https://github.com/arman1o1/ctxprobe/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/ctxprobe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Live Report](https://img.shields.io/badge/Live_Report-SubQ_Savant_1.4-10b981.svg)](https://arman1o1.github.io/ctxprobe/)

**Zero-dependency ultra-long-context (64K → 4M tokens) LLM evaluation, degradation profiler, and implicit prefix-cache benchmark CLI.**

Modern mega-context reasoning models (such as **SubQ Savant 1.4** with a 4,194,304-token window) promise whole-repository and multi-million-token reasoning, yet most long-context benchmarks either stop at 32K–128K or require heavy GPU stacks (Ray, vLLM, embedding servers). `ctxprobe` is a pure-Python stdlib CLI and library that stress-tests any OpenAI-compatible endpoint from **64K to 4M tokens** on CPU, measuring:

- **Programmatically verifiable recall & reasoning** (zero LLM-as-a-judge bias) across 4 tasks:
  - `multihop`: 3-hop key-value pointer chains distributed across distant depths (with distractors)
  - `contradiction`: cross-corpus canonical RFC rule vs. deep contradicting amendment
  - `code_trace`: multi-module synthetic Python codebase tracing with distant constant overrides
  - `cache_probe`: cold vs. warm pairs pinning an identical byte-0 mega-context prefix in `system` to measure real implicit prefix-cache hit rates and TTFT speedups
- **Reasoning-token inflation & truncation detection** (`completion_tokens_details.reasoning_tokens`)
- **Streaming TTFT, throughput, and exact cached/uncached cost accounting**
- **Sanitized VCR cassette record & offline replay** (reproducible CI without API keys or megabyte fixtures)
- **Self-contained JSON, Markdown, and interactive HTML/SVG reports** + `compare` CI regression gates

## Empirical Baseline: SubQ Savant 1.4 (Live 17.1M-Token Sweep)

Recorded live against `https://api.subq.ai/v1` (`subq-savant-1.4`, `reasoning_effort=low`, `max_tokens=1024`) on December 14, 2026. View the [live interactive HTML dashboard](https://arman1o1.github.io/ctxprobe/) or inspect the sanitized replay cassette and reports in [`benchmarks/subq-savant-1.4/`](benchmarks/subq-savant-1.4/).

| Target Tier | Mean Prompt Tokens | Accuracy | Mean TTFT (s) | Mean Reasoning Tok | Best Cache Hit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 64K | 66,408 | 100.0% (5/5) | 2.32 | 155.8 | 99.9% (`61,056 / 61,103`) |
| 256K | 264,692 | 100.0% (5/5) | 6.36 | 85.4 | 0.0% |
| 1M | 1,032,790 | 80.0% (4/5) | 23.28 | 255.4 | **100.0%** (`947,968 / 948,013`) |
| 2M | 2,063,700 | 80.0% (4/5) | 47.70 | 263.6 | 0.0% |

**Key empirical findings from the sweep:**
1. **Cross-file code tracing & contradiction detection hit 100% up to 2.74M real tokens** (`code-2m-d50` resolved a 3-file override chain across 2,742,255 tokens with 69 reasoning tokens; a standalone `multihop` probe at **3,312,923 tokens** also passed).
2. **Reasoning-token budget exhaustion causes silent empty responses:** Both 1M and 2M `multihop` failures (`mh-1m-d50`, `mh-2m-d50`) spent all `1024` tokens on encrypted reasoning (`reasoning_tokens=1024`) and emitted empty content. `ctxprobe` defaults to `--max-tokens 4096` and flags `completion_tokens == reasoning_tokens > 0` with a `reasoning_truncated` warning across stderr, Markdown, and HTML reports.
3. **Implicit prefix caching delivers a 4.71x TTFT speedup & 90% cost drop when warm requests hit the same cache replica:** At 1M tokens (`cache-1m-warm`), `947,968 / 948,013` tokens hit cache, cutting TTFT from **27.72s → 5.88s** and cost from **\$0.0948 → \$0.0095**. Cold misses on other warm pairs indicate replica routing sensitivity at ultra-long lengths.

## Quickstart

Requires Python 3.11+. Zero third-party runtime dependencies.

```bash
uv venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

uv pip install -e ".[dev]"
```

### 1. Reproduce the Bundled SubQ Savant 1.4 Report Offline (No API Key)

The December 14, 2026 baseline cassette was recorded with unified `3.85` chars/token sizing (`code_trace` now defaults to `--code-chars-per-token 2.85` so 3.5M+ code sweeps stay inside a 4M window), so pass `--code-chars-per-token 3.85` when replaying the historical cassette:

```bash
ctxprobe run \
  --model subq-savant-1.4 \
  --tasks multihop,contradiction,code_trace,cache_probe \
  --lengths 64k,256k,1m,2m \
  --depths 0.50 \
  --reasoning-effort low \
  --max-tokens 1024 \
  --code-chars-per-token 3.85 \
  --replay-cassette benchmarks/subq-savant-1.4/cassette.jsonl \
  --out-html out/savant-report.html
```

### 2. Run a Live Sweep Against Any OpenAI-Compatible Endpoint

```bash
export SUBQ_API_KEY="your-key-here"

ctxprobe run \
  --model subq-savant-1.4 \
  --base-url https://api.subq.ai/v1 \
  --tasks multihop,contradiction,code_trace,cache_probe \
  --lengths 64k,256k,1m,2m \
  --depths 0.15,0.50,0.85 \
  --reasoning-effort low \
  --max-tokens 4096 \
  --warm-repeats 3 \
  --concurrency 4 \
  --record-cassette runs/savant.jsonl \
  --out-json runs/report.json \
  --out-md runs/report.md \
  --out-html runs/report.html
```

- `--warm-repeats 3` runs multiple warm calls per `cache_probe` tier sequentially to separate load-balancer replica misses from genuine KV-cache eviction.
- `--concurrency 4` parallelizes non-cache probes (`multihop`, `contradiction`, `code_trace`) while keeping `cache_probe` pairs sequential so cold/warm TTFT measurements remain uncontended.

Preview token budgets without making API calls:

```bash
ctxprobe run --lengths 64k,512k,2m --depths 0.15,0.50,0.85 --dry-run
```

### 3. Re-render Reports & Compare Models in CI

```bash
ctxprobe report benchmarks/subq-savant-1.4/report.json --out-html report.html

# Compare baseline vs. candidate and fail CI (exit code 2) if accuracy drops below 85%
ctxprobe compare baseline.json candidate.json --min-accuracy 0.85
```

## Python Library API

```python
from pathlib import Path
from ctxprobe import build_sweep_cases, run_sweep, render_markdown_report

cases = build_sweep_cases(
    tasks=["multihop", "code_trace", "cache_probe"],
    lengths=[64_000, 256_000],
    depths=[0.50],
    seed=42,
)
report = run_sweep(
    cases,
    model="subq-savant-1.4",
    replay_cassette=Path("benchmarks/subq-savant-1.4/cassette.jsonl"),
)
print(render_markdown_report(report))
```

## Architecture

- `src/ctxprobe/models.py` – Typed dataclasses, finite-float validators, token-length parser, and cached/uncached cost estimator.
- `src/ctxprobe/haystack.py` – Sub-second deterministic corpus generator (structured RFC/service logs and synthetic Python modules) up to 4M+ tokens.
- `src/ctxprobe/probes.py` – Generators for `multihop`, `contradiction`, `code_trace`, and byte-0-pinned `cache_probe` pairs.
- `src/ctxprobe/client.py` – Zero-dependency SSE streaming OpenAI-compatible client (omits `temperature` by default for reasoning-model compatibility) and sanitized SHA-256 VCR cassette store.
- `src/ctxprobe/scoring.py` – Deterministic JSON/text scorers, tier/task aggregators, and report diff engine.
- `src/ctxprobe/report.py` – Strict JSON (`allow_nan=False`), GitHub Markdown, and zero-CDN HTML/SVG heatmap & cache-TTFT dashboard renderers.
- `src/ctxprobe/cli.py` – `run`, `report`, and `compare` CLI entrypoints.

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE).
