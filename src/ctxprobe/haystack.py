"""Fast, deterministic mega-context haystack generator supporting up to 4M+ tokens.

Generates realistic, non-repetitive technical corpus blocks (architecture logs, RFC specs,
and synthetic Python modules) in pure Python stdlib so multi-million-token prompts build
in sub-second time and preserve exact byte-0 prefix stability for implicit prompt caching.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from ctxprobe.models import validate_finite_float, validate_int

# Empirical calibration for BPE tokenizers on structured English + technical identifiers.
# Synthetic Python code tokenizes denser (~2.8 chars/token), so code_trace uses its own default.
# Users can override either ratio if targeting a different tokenizer family.
DEFAULT_CHARS_PER_TOKEN = 3.85
DEFAULT_CODE_CHARS_PER_TOKEN = 2.85

_REGIONS = ("us-east-1", "us-west-2", "eu-central-1", "ap-south-1", "ap-northeast-1")
_SERVICES = (
    "ingress-router",
    "token-ledger",
    "kv-block-manager",
    "shard-coordinator",
    "checkpoint-writer",
    "telemetry-sink",
    "policy-evaluator",
    "batch-scheduler",
    "artifact-indexer",
    "snapshot-reconciler",
)
_STATUSES = ("NOMINAL", "DEGRADED_MINOR", "REBALANCING", "DRAINING", "VERIFIED")
_TOPICS = (
    "prefix cache block alignment and page eviction thresholds",
    "cross-rack NVLink collective ring health and tail latency",
    "checkpoint compaction cadence and manifest CRC validation",
    "tenant fairness quotas under bursty multi-turn workloads",
    "streaming SSE backpressure handling and retry jitter bounds",
    "schema migration safety gates and read-replica lag budgets",
    "deterministic seed replay across distributed eval workers",
    "zero-copy ring buffer allocation for telemetry ingestion",
)


def estimate_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Fast heuristic token count estimate for budget planning."""
    cpt = validate_finite_float(chars_per_token, "chars_per_token", min_value=1e-6)
    if not text:
        return 0
    return max(1, int(round(len(text) / cpt)))


def build_prose_blocks(
    target_tokens: int,
    *,
    seed: int = 42,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    block_prefix: str = "DOC",
) -> list[str]:
    """Generate deterministic structured RFC/log blocks summing to ~target_tokens."""
    validate_int(target_tokens, "target_tokens", min_value=1)
    cpt = validate_finite_float(chars_per_token, "chars_per_token", min_value=1e-6)
    rng = random.Random(seed)
    target_chars = max(512, int(target_tokens * cpt))

    # Build a diverse pool of unique paragraph templates, then stamp with monotonic IDs
    # so every block is distinct (preventing trivial gzip/attention collapse) yet fast to build.
    blocks: list[str] = []
    total_chars = 0
    idx = 0
    while total_chars < target_chars:
        svc = _SERVICES[idx % len(_SERVICES)]
        reg = _REGIONS[(idx * 3 + rng.randint(0, 4)) % len(_REGIONS)]
        status = _STATUSES[(idx + rng.randint(0, 4)) % len(_STATUSES)]
        topic = _TOPICS[(idx * 5 + rng.randint(0, 7)) % len(_TOPICS)]
        p99 = 12 + (idx * 17 + rng.randint(0, 80)) % 240
        qps = 180 + (idx * 31 + rng.randint(0, 500)) % 4200
        epoch = 1000 + idx
        checksum = f"{(idx * 2654435761) & 0xFFFFFFFF:08x}"

        block = (
            f"[{block_prefix}-{idx:06d}] service={svc} region={reg} status={status} "
            f"epoch={epoch} crc={checksum}\n"
            f"Engineering note: Observed {topic} during window W-{epoch:06d}. "
            f"Steady-state throughput held at {qps} req/s with p99 latency {p99} ms across "
            f"active replicas. Routine audit confirmed configuration parity and no policy "
            f"exceptions were recorded for {svc} in {reg}.\n"
        )
        blocks.append(block)
        total_chars += len(block)
        idx += 1
    return blocks


def build_code_blocks(
    target_tokens: int,
    *,
    seed: int = 42,
    chars_per_token: float = DEFAULT_CODE_CHARS_PER_TOKEN,
) -> list[str]:
    """Generate deterministic synthetic Python module blocks summing to ~target_tokens."""
    validate_int(target_tokens, "target_tokens", min_value=1)
    cpt = validate_finite_float(chars_per_token, "chars_per_token", min_value=1e-6)
    rng = random.Random(seed)
    target_chars = max(512, int(target_tokens * cpt))

    blocks: list[str] = []
    total_chars = 0
    idx = 0
    while total_chars < target_chars:
        mod_name = f"svc_mod_{idx:05d}"
        base_timeout = 15 + (idx * 7 + rng.randint(0, 20)) % 90
        retries = 1 + (idx % 5)
        jitter = round(0.05 + ((idx * 13) % 40) / 100.0, 2)
        block = (
            f"# --- FILE: pkg/services/{mod_name}.py ---\n"
            f"DEFAULT_TIMEOUT_{idx:05d} = {base_timeout}\n"
            f"DEFAULT_RETRIES_{idx:05d} = {retries}\n"
            f"def compute_budget_{idx:05d}(scale: int = 1) -> dict[str, float]:\n"
            f'    """Return nominal retry budget for {mod_name}."""\n'
            f"    return {{'timeout': DEFAULT_TIMEOUT_{idx:05d} * scale, "
            f"'retries': DEFAULT_RETRIES_{idx:05d}, 'jitter': {jitter}}}\n\n"
        )
        blocks.append(block)
        total_chars += len(block)
        idx += 1
    return blocks


def insert_at_depths(
    blocks: Sequence[str],
    insertions: Sequence[tuple[float, str]],
) -> str:
    """Insert needle strings into block list at fractional depths in [0.0, 1.0].

    Insertions are sorted by depth and placed cleanly between blocks without mutating
    the input list.
    """
    validated = [(validate_finite_float(depth, "depth"), needle) for depth, needle in insertions]
    if not blocks:
        return "\n".join(text for _, text in sorted(validated, key=lambda x: x[0]))

    n = len(blocks)
    # Group insertions by target index so multiple items preserve relative order.
    by_index: dict[int, list[str]] = {}
    for depth, needle in sorted(validated, key=lambda item: item[0]):
        clamped = max(0.0, min(1.0, depth))
        pos = int(round(clamped * n))
        by_index.setdefault(pos, []).append(needle)

    out: list[str] = []
    for i in range(n + 1):
        if i in by_index:
            out.extend(by_index[i])
        if i < n:
            out.append(blocks[i])
    return "".join(out)
