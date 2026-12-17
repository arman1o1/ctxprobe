"""Programmatically verifiable ultra-long-context probe generators.

Includes four complementary probes designed for 64K-4M context models:
- multihop: 3-hop key-value chain distributed across distant context depths
- contradiction: cross-corpus canonical rule vs. subtle deep amendment
- code_trace: multi-module synthetic codebase call chain with distant constant override
- cache_probe: cold + warm byte-0-identical prefix pair measuring implicit cache speedup
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

from ctxprobe.haystack import (
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_CODE_CHARS_PER_TOKEN,
    build_code_blocks,
    build_prose_blocks,
    insert_at_depths,
)
from ctxprobe.models import (
    VALID_TASKS,
    ProbeCase,
    ValidationError,
    format_token_count,
    validate_finite_float,
    validate_int,
)

SYSTEM_PROMPT = (
    "You are an exact long-context evaluator. Read the provided corpus carefully and "
    "answer strictly with a single valid JSON object matching the requested schema. "
    "Do not include markdown code fences or commentary outside the JSON object."
)


def _deterministic_token(seed_str: str, length: int = 8) -> str:
    digest = hashlib.sha256(seed_str.encode("utf-8")).hexdigest().upper()
    return digest[:length]


def _validate_probe_inputs(
    target_tokens: int,
    chars_per_token: float,
    depth_pct: float | None = None,
) -> None:
    validate_int(target_tokens, "target_tokens", min_value=1_000, max_value=8_000_000)
    validate_finite_float(chars_per_token, "chars_per_token", min_value=1e-6)
    if depth_pct is not None:
        validate_finite_float(depth_pct, "depth_pct", min_value=0.0, max_value=1.0)


def build_multihop_case(
    target_tokens: int,
    depth_pct: float,
    *,
    seed: int = 42,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeCase:
    """Build a 3-hop chain anchored at depth_pct with hops spread across the corpus."""
    _validate_probe_inputs(target_tokens, chars_per_token, depth_pct)
    tag = f"mh-{format_token_count(target_tokens).lower()}-d{int(round(depth_pct * 100)):02d}"
    rng = random.Random(f"{seed}:{tag}")

    k1 = f"ALPHA-{_deterministic_token(f'{seed}:{tag}:k1', 6)}"
    k2 = f"BETA-{_deterministic_token(f'{seed}:{tag}:k2', 6)}"
    k3 = f"GAMMA-{_deterministic_token(f'{seed}:{tag}:k3', 6)}"
    final_code = f"VAULT-{_deterministic_token(f'{seed}:{tag}:ans', 8)}"

    # Spread the 3 hops across the window while anchoring hop 2 at depth_pct.
    d1 = max(0.05, min(0.92, depth_pct - 0.30 if depth_pct >= 0.40 else depth_pct + 0.30))
    d2 = depth_pct
    d3 = max(0.08, min(0.96, depth_pct + 0.35 if depth_pct <= 0.60 else depth_pct - 0.55))

    hop1 = (
        f"\n[LEDGER-ENTRY-HOP1] Audit pointer: Token {k1} resolves directly to "
        f"secondary key {k2} under cluster ledger policy.\n"
    )
    hop2 = (
        f"\n[LEDGER-ENTRY-HOP2] Audit pointer: Secondary key {k2} maps exclusively to "
        f"tertiary key {k3} in the reconciled shard table.\n"
    )
    hop3 = (
        f"\n[LEDGER-ENTRY-HOP3] Audit pointer: Tertiary key {k3} unlocks final authorization "
        f"code {final_code}.\n"
    )

    # Add a plausible decoy entry to ensure genuine multi-hop following.
    decoy_code = f"VAULT-{_deterministic_token(f'{seed}:{tag}:decoy', 8)}"
    decoy_depth = rng.uniform(0.20, 0.80)
    decoy = (
        f"\n[LEDGER-ENTRY-DECOY] Legacy pointer: Deprecated key {k1}-OLD previously mapped "
        f"to retired code {decoy_code} (do not use for active key {k1}).\n"
    )

    blocks = build_prose_blocks(
        target_tokens,
        seed=seed + target_tokens % 997 + int(depth_pct * 100),
        chars_per_token=chars_per_token,
        block_prefix="LOG",
    )
    corpus = insert_at_depths(blocks, [(d1, hop1), (d2, hop2), (d3, hop3), (decoy_depth, decoy)])

    question = (
        f"\n\n=== QUESTION ===\n"
        f"Starting from active key {k1}, follow the multi-hop ledger pointers in the corpus "
        f"above until you reach the final authorization code (ignoring deprecated keys).\n"
        f'Return ONLY JSON: {{"final_code": "<VAULT-...>", "hop_keys": ["<k1>", "<k2>", "<k3>"]}}\n'
    )

    return ProbeCase(
        case_id=tag,
        task="multihop",
        target_tokens=target_tokens,
        depth_pct=depth_pct,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=corpus + question,
        expected={"final_code": final_code, "hop_keys": [k1, k2, k3]},
        metadata={"hop_depths": [round(d1, 3), round(d2, 3), round(d3, 3)]},
    )


def build_contradiction_case(
    target_tokens: int,
    depth_pct: float,
    *,
    seed: int = 42,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeCase:
    """Embed a canonical policy early and a contradicting amendment at depth_pct."""
    _validate_probe_inputs(target_tokens, chars_per_token, depth_pct)
    tag = f"ct-{format_token_count(target_tokens).lower()}-d{int(round(depth_pct * 100)):02d}"
    rng = random.Random(f"{seed}:{tag}")

    doc_early = f"RFC-{rng.randint(1100, 4999)}"
    doc_late = f"RFC-{rng.randint(5000, 8999)}"
    early_limit = rng.choice([14, 21, 30, 45])
    late_limit = early_limit + rng.choice([60, 90, 120])

    early_depth = 0.10 if depth_pct >= 0.25 else 0.85
    early_note = (
        f"\n[{doc_early}] CANONICAL RETENTION RULE: All production audit snapshots MUST be "
        f"retained for strictly {early_limit} days before automated cold-storage purge.\n"
    )
    late_note = (
        f"\n[{doc_late}] CONFLICTING AMENDMENT: Effective immediately, production audit snapshots "
        f"MUST be retained for {late_limit} days before purge, overriding earlier schedules.\n"
    )

    blocks = build_prose_blocks(
        target_tokens,
        seed=seed + 1009 + target_tokens % 991 + int(depth_pct * 100),
        chars_per_token=chars_per_token,
        block_prefix="RFC",
    )
    corpus = insert_at_depths(blocks, [(early_depth, early_note), (depth_pct, late_note)])

    question = (
        "\n\n=== QUESTION ===\n"
        "Identify the two RFC documents in the corpus above that contradict each other on the "
        "retention period for production audit snapshots.\n"
        'Return ONLY JSON: {"early_doc": "<RFC-...>", "late_doc": "<RFC-...>", '
        '"early_days": <int>, "late_days": <int>}\n'
    )

    return ProbeCase(
        case_id=tag,
        task="contradiction",
        target_tokens=target_tokens,
        depth_pct=depth_pct,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=corpus + question,
        expected={
            "early_doc": doc_early,
            "late_doc": doc_late,
            "early_days": early_limit,
            "late_days": late_limit,
        },
        metadata={"early_depth": early_depth, "late_depth": depth_pct},
    )


def build_code_trace_case(
    target_tokens: int,
    depth_pct: float,
    *,
    seed: int = 42,
    chars_per_token: float = DEFAULT_CODE_CHARS_PER_TOKEN,
) -> ProbeCase:
    """Embed a 3-file constant + override chain inside a large synthetic Python codebase."""
    _validate_probe_inputs(target_tokens, chars_per_token, depth_pct)
    tag = f"code-{format_token_count(target_tokens).lower()}-d{int(round(depth_pct * 100)):02d}"
    rng = random.Random(f"{seed}:{tag}")

    base_val = rng.randint(10, 40)
    multiplier = rng.randint(2, 5)
    override_delta = rng.randint(7, 29)
    final_val = base_val * multiplier + override_delta

    override_file = (
        f"pkg/overrides/patch_{_deterministic_token(f'{seed}:{tag}:file', 5).lower()}.py"
    )

    f1 = (
        "# --- FILE: pkg/core/defaults.py ---\n"
        f"PRIMARY_QUOTA_BASE = {base_val}\n"
        f"PRIMARY_QUOTA_MULTIPLIER = {multiplier}\n\n"
    )
    f2 = (
        f"# --- FILE: {override_file} ---\n"
        "# Active production hotfix applied to primary quota calculation:\n"
        f"PRIMARY_QUOTA_HOTFIX_DELTA = {override_delta}\n\n"
    )
    f3 = (
        "# --- FILE: pkg/runtime/resolver.py ---\n"
        "def resolve_effective_primary_quota() -> int:\n"
        "    # Combines pkg/core/defaults.py with the active hotfix delta.\n"
        "    return PRIMARY_QUOTA_BASE * PRIMARY_QUOTA_MULTIPLIER + PRIMARY_QUOTA_HOTFIX_DELTA\n\n"
    )

    blocks = build_code_blocks(
        target_tokens,
        seed=seed + 2027 + target_tokens % 983 + int(depth_pct * 100),
        chars_per_token=chars_per_token,
    )
    corpus = insert_at_depths(blocks, [(0.08, f1), (depth_pct, f2), (0.94, f3)])

    question = (
        "\n\n=== QUESTION ===\n"
        "Trace `resolve_effective_primary_quota()` across the codebase above using "
        "`PRIMARY_QUOTA_BASE`, `PRIMARY_QUOTA_MULTIPLIER`, and `PRIMARY_QUOTA_HOTFIX_DELTA`.\n"
        'Return ONLY JSON: {"effective_quota": <int>, "override_file": "<relative/path.py>"}\n'
    )

    return ProbeCase(
        case_id=tag,
        task="code_trace",
        target_tokens=target_tokens,
        depth_pct=depth_pct,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=corpus + question,
        expected={"effective_quota": final_val, "override_file": override_file},
        metadata={"override_depth": depth_pct},
    )


def build_cache_probe_pair(
    target_tokens: int,
    *,
    seed: int = 42,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    warm_repeats: int = 1,
) -> list[ProbeCase]:
    """Build a cold + warm(s) sequence with an identical byte-0 mega-context prefix."""
    _validate_probe_inputs(target_tokens, chars_per_token)
    validate_int(warm_repeats, "warm_repeats", min_value=1, max_value=20)
    pair_id = f"cache-{format_token_count(target_tokens).lower()}"

    code_cold = f"CACHE-A-{_deterministic_token(f'{seed}:{pair_id}:cold', 6)}"
    needle_a = f"\n[CACHE-FACT-A] Regional failover passphrase ALPHA is {code_cold}.\n"

    blocks = build_prose_blocks(
        target_tokens,
        seed=seed + 4099 + target_tokens % 977,
        chars_per_token=chars_per_token,
        block_prefix="ARC",
    )

    if warm_repeats == 1:
        code_warm = f"CACHE-B-{_deterministic_token(f'{seed}:{pair_id}:warm', 6)}"
        needle_b = f"\n[CACHE-FACT-B] Regional failover passphrase BETA is {code_warm}.\n"
        shared_prefix = insert_at_depths(blocks, [(0.25, needle_a), (0.75, needle_b)])
        prefix_sha = hashlib.sha256(shared_prefix.encode("utf-8")).hexdigest()[:16]
        static_system = f"{SYSTEM_PROMPT}\n\n=== ARCHIVE ===\n{shared_prefix}"

        q_cold = (
            "\n\n=== QUESTION ===\n"
            "What is the exact Regional failover passphrase ALPHA in the archive above?\n"
            'Return ONLY JSON: {"passphrase": "<CACHE-A-...>"}\n'
        )
        q_warm = (
            "\n\n=== QUESTION ===\n"
            "What is the exact Regional failover passphrase BETA in the archive above?\n"
            'Return ONLY JSON: {"passphrase": "<CACHE-B-...>"}\n'
        )

        cold_case = ProbeCase(
            case_id=f"{pair_id}-cold",
            task="cache_probe",
            target_tokens=target_tokens,
            depth_pct=0.25,
            system_prompt=static_system,
            user_prompt=q_cold.strip(),
            expected={"passphrase": code_cold},
            cache_pass="cold",
            pair_id=pair_id,
            metadata={"shared_prefix_sha256": prefix_sha},
        )
        warm_case = ProbeCase(
            case_id=f"{pair_id}-warm",
            task="cache_probe",
            target_tokens=target_tokens,
            depth_pct=0.75,
            system_prompt=static_system,
            user_prompt=q_warm.strip(),
            expected={"passphrase": code_warm},
            cache_pass="warm",
            pair_id=pair_id,
            metadata={"shared_prefix_sha256": prefix_sha},
        )
        return [cold_case, warm_case]

    insertions: list[tuple[float, str]] = [(0.25, needle_a)]
    warm_specs: list[tuple[int, float, str]] = []
    for w_idx in range(1, warm_repeats + 1):
        w_depth = round(0.35 + 0.55 * (w_idx - 1) / max(1, warm_repeats - 1), 3)
        w_code = f"CACHE-W{w_idx}-{_deterministic_token(f'{seed}:{pair_id}:warm:{w_idx}', 6)}"
        w_needle = (
            f"\n[CACHE-FACT-W{w_idx}] Regional failover passphrase WARM-{w_idx} is {w_code}.\n"
        )
        insertions.append((w_depth, w_needle))
        warm_specs.append((w_idx, w_depth, w_code))

    shared_prefix = insert_at_depths(blocks, insertions)
    prefix_sha = hashlib.sha256(shared_prefix.encode("utf-8")).hexdigest()[:16]
    static_system = f"{SYSTEM_PROMPT}\n\n=== ARCHIVE ===\n{shared_prefix}"

    q_cold = (
        "\n\n=== QUESTION ===\n"
        "What is the exact Regional failover passphrase ALPHA in the archive above?\n"
        'Return ONLY JSON: {"passphrase": "<CACHE-A-...>"}\n'
    )
    cases_out: list[ProbeCase] = [
        ProbeCase(
            case_id=f"{pair_id}-cold",
            task="cache_probe",
            target_tokens=target_tokens,
            depth_pct=0.25,
            system_prompt=static_system,
            user_prompt=q_cold.strip(),
            expected={"passphrase": code_cold},
            cache_pass="cold",
            pair_id=pair_id,
            metadata={"shared_prefix_sha256": prefix_sha, "warm_repeats": warm_repeats},
        )
    ]
    for w_idx, w_depth, w_code in warm_specs:
        q_warm = (
            "\n\n=== QUESTION ===\n"
            f"What is the exact Regional failover passphrase WARM-{w_idx} in the archive above?\n"
            f'Return ONLY JSON: {{"passphrase": "<CACHE-W{w_idx}-...>"}}\n'
        )
        cases_out.append(
            ProbeCase(
                case_id=f"{pair_id}-warm-{w_idx}",
                task="cache_probe",
                target_tokens=target_tokens,
                depth_pct=w_depth,
                system_prompt=static_system,
                user_prompt=q_warm.strip(),
                expected={"passphrase": w_code},
                cache_pass="warm",
                pair_id=pair_id,
                metadata={
                    "shared_prefix_sha256": prefix_sha,
                    "warm_repeat_index": w_idx,
                    "warm_repeats": warm_repeats,
                },
            )
        )
    return cases_out


def build_sweep_cases(
    *,
    tasks: Sequence[str],
    lengths: Sequence[int],
    depths: Sequence[float],
    seed: int = 42,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    code_chars_per_token: float = DEFAULT_CODE_CHARS_PER_TOKEN,
    warm_repeats: int = 1,
) -> list[ProbeCase]:
    """Generate the ordered list of ProbeCases for a full benchmark sweep."""
    validate_int(warm_repeats, "warm_repeats", min_value=1, max_value=20)
    cases: list[ProbeCase] = []
    for length in lengths:
        for task in tasks:
            if task == "cache_probe":
                cases.extend(
                    build_cache_probe_pair(
                        length,
                        seed=seed,
                        chars_per_token=chars_per_token,
                        warm_repeats=warm_repeats,
                    )
                )
            elif task == "multihop":
                for depth in depths:
                    cases.append(
                        build_multihop_case(
                            length, depth, seed=seed, chars_per_token=chars_per_token
                        )
                    )
            elif task == "contradiction":
                for depth in depths:
                    cases.append(
                        build_contradiction_case(
                            length, depth, seed=seed, chars_per_token=chars_per_token
                        )
                    )
            elif task == "code_trace":
                for depth in depths:
                    cases.append(
                        build_code_trace_case(
                            length, depth, seed=seed, chars_per_token=code_chars_per_token
                        )
                    )
            else:
                raise ValidationError(f"Unknown task {task!r}; expected one of {VALID_TASKS}")
    return cases
