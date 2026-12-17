# ctxprobe Report: `subq-savant-1.4`

- **Endpoint:** `https://api.subq.ai/v1`
- **Reasoning Effort:** `low`
- **Generated:** `2026-12-14T03:48:29+00:00`
- **Overall Accuracy:** **90.0%** (18/20 passed, 0 errors)
- **Mean TTFT:** 19.92s | **Mean Reasoning Tokens:** 190.1 | **Total Prompt Tokens:** 17,137,950 | **Est. Cost:** $1.6251

> **Warning:** 2 case(s) hit `reasoning_truncated` (`completion_tokens == reasoning_tokens > 0`); increase `--max-tokens`.

## Accuracy & Latency by Context Length

| Target Tier | Mean Prompt Tokens | Accuracy | Mean TTFT (s) | Mean Reasoning Tok | Mean Cache Hit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 64K | 66,408 | 100.0% (5/5) | 2.32 | 155.8 | 20.0% |
| 256K | 264,692 | 100.0% (5/5) | 6.36 | 85.4 | 0.0% |
| 1M | 1,032,790 | 80.0% (4/5) | 23.28 | 255.4 | 20.0% |
| 2M | 2,063,700 | 80.0% (4/5) | 47.70 | 263.6 | 0.0% |

## Accuracy by Task

| Task | Accuracy | Mean Score | Mean TTFT (s) | Mean Reasoning Tok |
| :--- | ---: | ---: | ---: | ---: |
| `multihop` | 50.0% (2/4) | 0.50 | 14.99 | 733.5 |
| `contradiction` | 100.0% (4/4) | 1.00 | 21.90 | 78.2 |
| `code_trace` | 100.0% (4/4) | 1.00 | 30.63 | 59.2 |
| `cache_probe` | 100.0% (8/8) | 1.00 | 16.02 | 39.6 |

## Implicit Prefix-Cache Benchmark (Cold vs. Warm)

| Tier | Prompt Tokens | Warm Cached Tokens | Cache Hit % | Cold TTFT (s) | Warm TTFT (s) | Speedup | Cost Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 60,963 | 0 | 0.0% | 1.30 | 5.46 | 0.24x | -0.2% |
| 256K | 243,077 | 0 | 0.0% | 6.72 | 5.72 | 1.18x | 0.0% |
| 1M | 948,013 | 947,968 | 100.0% | 27.72 | 5.88 | 4.71x | 90.0% |
| 2M | 1,893,711 | 0 | 0.0% | 38.85 | 36.55 | 1.06x | 0.0% |

## Per-Case Results

| Case ID | Task | Prompt Tok | Cached Tok | Depth | Pass | TTFT (s) | Reasoning Tok | Cost ($) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `mh-64k-d50` | `multihop` | 61,103 | 61,056 | 50% | PASS | 1.61 | 598 | 0.00094 |
| `ct-64k-d50` | `contradiction` | 60,958 | 0 | 50% | PASS | 1.42 | 67 | 0.00615 |
| `code-64k-d50` | `code_trace` | 88,054 | 0 | 50% | PASS | 1.82 | 29 | 0.00883 |
| `cache-64k-cold` | `cache_probe` | 60,964 | 0 | 25% | PASS | 1.30 | 29 | 0.00612 |
| `cache-64k-warm` | `cache_probe` | 60,963 | 0 | 75% | PASS | 5.46 | 56 | 0.00613 |
| `mh-256k-d50` | `multihop` | 243,093 | 0 | 50% | PASS | 7.25 | 288 | 0.02448 |
| `ct-256k-d50` | `contradiction` | 242,921 | 0 | 50% | PASS | 5.60 | 25 | 0.02432 |
| `code-256k-d50` | `code_trace` | 351,289 | 0 | 50% | PASS | 6.49 | 60 | 0.03517 |
| `cache-256k-cold` | `cache_probe` | 243,078 | 0 | 25% | PASS | 6.72 | 28 | 0.02433 |
| `cache-256k-warm` | `cache_probe` | 243,077 | 0 | 75% | PASS | 5.72 | 26 | 0.02433 |
| `mh-1m-d50` | `multihop` | 948,153 | 0 | 50% | FAIL | 19.05 | 1024 (trunc) | 0.09533 |
| `ct-1m-d50` | `contradiction` | 948,432 | 0 | 50% | PASS | 34.40 | 100 | 0.09491 |
| `code-1m-d50` | `code_trace` | 1,371,339 | 0 | 50% | PASS | 29.37 | 79 | 0.13719 |
| `cache-1m-cold` | `cache_probe` | 948,014 | 0 | 25% | PASS | 27.72 | 29 | 0.09482 |
| `cache-1m-warm` | `cache_probe` | 948,013 | 947,968 | 75% | PASS | 5.88 | 45 | 0.00951 |
| `mh-2m-d50` | `multihop` | 1,894,673 | 0 | 50% | FAIL | 32.07 | 1024 (trunc) | 0.18998 |
| `ct-2m-d50` | `contradiction` | 1,894,148 | 0 | 50% | PASS | 46.19 | 121 | 0.18949 |
| `code-2m-d50` | `code_trace` | 2,742,255 | 0 | 50% | PASS | 84.83 | 69 | 0.27427 |
| `cache-2m-cold` | `cache_probe` | 1,893,712 | 0 | 25% | PASS | 38.85 | 63 | 0.18941 |
| `cache-2m-warm` | `cache_probe` | 1,893,711 | 0 | 75% | PASS | 36.55 | 41 | 0.18940 |
