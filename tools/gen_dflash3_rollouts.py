#!/usr/bin/env python3
"""Local $0 DGX Spark On-Policy 60M-Token Rollout Generator for DFlash3-3L-Compact (v12).

Zero exotic dependencies (pure Python stdlib + ThreadPoolExecutor)!
Targets a local `spark.cu` OpenAI-compatible server at C8 concurrency:
  - `POST http://127.0.0.1:8092/v1/chat/completions`
  - `POST http://127.0.0.1:8092/tokenize` (exact Tekken v15 tokenization, zero drift!)

Exact Domain Mix (up to 25K fresh on-policy rollouts -> ~60M tokens):
  - 35% Prose & Long-Form `[THINK]` Reasoning (`prose_think`)
  - 30% Code & Agentic Edits (`code_agentic`)
  - 20% Structured JSON / YAML / Tool Calls (`structured_tools`)
  - 10% Math & Logic (`math_logic`)
  -  5% Multilingual: FR / PT / ES / DE / JA (`multilingual`, 1% each)

Exact Temperature Mix:
  - 50% Greedy (`T = 0.0`)
  - 50% Stochastic (`T in {0.7, 0.8, 0.9, 1.0}`, `top_p = 0.95`)

Exact Binary Shard Format (`DF3R0001`, little-endian, ZERO EOS padding):
  Header (64 bytes, `<8sIIIIIIQQQ`):
    magic[8]         = b"DF3R0001"
    version          = 1 (uint32)
    num_seqs         = N (uint32)
    seq_len          = L (uint32)
    vocab_size       = 262144 (uint32)
    flags            = 1 (uint32, bit 0 = assistant_mask present)
    reserved_u32     = 0 (uint32)
    total_tokens     = N * L (uint64)
    assistant_tokens = count(mask == 1) (uint64)
    reserved_u64     = 0 (uint64)
  Payload:
    token_ids[N * L]      : uint32 little-endian (~240 MB for 60M tokens!)
    assistant_mask[N * L] : uint8  (1 = assistant/[THINK] strictly after [/INST], 0 = prompt)

Usage:
  # Run on local DGX Spark ($0, C8 concurrency, resumable shards):
  python3 tools/gen_dflash3_rollouts.py \\
    --base-url http://127.0.0.1:8092 \\
    --out-dir /data/dflash3_rollouts_60m \\
    --num-rollouts 25000 --seq-len 2400 --max-tokens 2560 --concurrency 8 --resume

  # Self-test with built-in in-process mock spark.cu HTTP server:
  python3 tools/gen_dflash3_rollouts.py --self-test
"""

from __future__ import annotations

import argparse
import array
import concurrent.futures
import http.server
import json
import math
import os
import random
import socketserver
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ============================================================================
# 1. Exact Tekken v15 Special Token IDs (Matches `src/tekken.hpp:13-40`)
# ============================================================================
TOK_UNK = 0
TOK_BOS = 1             # <s>
TOK_EOS = 2             # </s>
TOK_INST = 3            # [INST]
TOK_EINST = 4           # [/INST]
TOK_AVAIL_TOOLS = 5     # [AVAILABLE_TOOLS]
TOK_EAVAIL_TOOLS = 6    # [/AVAILABLE_TOOLS]
TOK_TOOL_RES = 7        # [TOOL_RESULTS]
TOK_ETOOL_RES = 8       # [/TOOL_RESULTS]
TOK_TOOL_CALLS = 9      # [TOOL_CALLS]
TOK_THINK = 34          # [THINK]
TOK_ETHINK = 35         # [/THINK]
TOK_MODEL_SETTINGS = 36 # [MODEL_SETTINGS]
TOK_EMODEL_SETTINGS = 37# [/MODEL_SETTINGS]

DEFAULT_VOCAB_SIZE = 262144

# ============================================================================
# 2. Exact `DF3R0001` Binary Shard Format (uint32 token_ids + uint8 mask)
# ============================================================================
DF3R_MAGIC = b"DF3R0001"
DF3R_HEADER_FMT = "<8sIIIIIIQQQQ"
DF3R_HEADER_SIZE = struct.calcsize(DF3R_HEADER_FMT)
assert DF3R_HEADER_SIZE == 64

DF3R_FLAG_HAS_MASK = 1

# Zero-contamination guard against held-out eval benchmarks
BANNED_EVAL_SUBSTRINGS = (
    "merge_intervals",
    "Ana is twice as old as Ben",
    "Spark Bench",
    "talking fox",
    "Marta Ruiz",
    "suspension bridges",
    "oceanic currents",
    "Tech2Wild",
    "HumanEval",
)

# Exact V12 5-bucket domain mix (sums to 1.000)
# (bucket_name, target_weight, fine_tag, default_think_prob)
DOMAIN_MIX: Tuple[Tuple[str, float, str, float], ...] = (
    ("prose_think",      0.35, "prose_think",      0.65),
    ("code_agentic",     0.30, "code_agentic",     0.55),
    ("structured_tools", 0.20, "structured_tools", 0.30),
    ("math_logic",       0.10, "math_logic",       0.85),
    ("multilingual",     0.05, "multilingual",     0.35),
)
assert abs(sum(x[1] for x in DOMAIN_MIX) - 1.0) < 1e-9

STOCHASTIC_TEMPS: Tuple[float, ...] = (0.7, 0.8, 0.9, 1.0)
MULTILINGUAL_LANGS: Tuple[str, ...] = ("fr", "pt", "es", "de", "ja")


def write_df3r_shard(
    path: Path,
    token_seqs: Sequence[Sequence[int]],
    mask_seqs: Sequence[Sequence[int]],
    seq_len: int,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> Dict[str, Any]:
    """Write a `DF3R0001` shard atomically (`uint32` token IDs + `uint8` assistant mask)."""
    num_seqs = len(token_seqs)
    if num_seqs != len(mask_seqs):
        raise ValueError(f"token_seqs ({num_seqs}) != mask_seqs ({len(mask_seqs)})")
    if num_seqs == 0:
        raise ValueError("Cannot write empty DF3R0001 shard")

    tok_arr = array.array("I")
    msk_arr = bytearray()
    asst_tokens = 0
    for s_idx, (ts, ms) in enumerate(zip(token_seqs, mask_seqs)):
        if len(ts) != seq_len or len(ms) != seq_len:
            raise ValueError(
                f"Seq {s_idx} length mismatch: len(tok)={len(ts)}, len(mask)={len(ms)}, expected {seq_len}"
            )
        # Validate ZERO consecutive EOS padding!
        prev_eos = False
        for t in ts:
            if t < 0 or t >= vocab_size:
                raise ValueError(f"Token ID {t} out of [0, {vocab_size})")
            if t == TOK_EOS and prev_eos:
                raise ValueError(f"Detected consecutive EOS padding in seq {s_idx}!")
            prev_eos = (t == TOK_EOS)
        tok_arr.extend(ts)
        for m in ms:
            mv = 1 if m else 0
            msk_arr.append(mv)
            asst_tokens += mv

    if sys.byteorder != "little":
        tok_arr.byteswap()

    total_tokens = num_seqs * seq_len
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(
            struct.pack(
                DF3R_HEADER_FMT,
                DF3R_MAGIC,
                1,
                num_seqs,
                seq_len,
                vocab_size,
                DF3R_FLAG_HAS_MASK,
                0,
                total_tokens,
                asst_tokens,
                0,
                0,
            )
        )
        fp.write(tok_arr.tobytes())
        fp.write(msk_arr)
    tmp_path.replace(path)

    return {
        "path": str(path),
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "total_tokens": total_tokens,
        "assistant_tokens": asst_tokens,
        "assistant_ratio": asst_tokens / max(1, total_tokens),
        "bytes": path.stat().st_size,
    }


def read_df3r_header(path: Path) -> Dict[str, int]:
    """Read and validate the 64-byte `DF3R0001` header."""
    with open(path, "rb") as fp:
        hdr = fp.read(DF3R_HEADER_SIZE)
    if len(hdr) != DF3R_HEADER_SIZE:
        raise ValueError(f"Truncated DF3R0001 header in {path}")
    (
        magic,
        version,
        num_seqs,
        seq_len,
        vocab_size,
        flags,
        _res32,
        total_tokens,
        assistant_tokens,
        _res64a,
        _res64b,
    ) = struct.unpack(DF3R_HEADER_FMT, hdr)
    if magic != DF3R_MAGIC:
        raise ValueError(f"Bad DF3R magic in {path}: {magic!r}")
    if version != 1:
        raise ValueError(f"Unsupported DF3R version {version} in {path}")
    if total_tokens != num_seqs * seq_len:
        raise ValueError(f"Corrupt DF3R header total_tokens={total_tokens} != {num_seqs}*{seq_len}")
    return {
        "version": version,
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "flags": flags,
        "total_tokens": total_tokens,
        "assistant_tokens": assistant_tokens,
    }


def read_df3r_shard(path: Path) -> Tuple[List[List[int]], List[List[int]], Dict[str, int]]:
    """Read a `DF3R0001` shard into pure-Python lists (stdlib-only, zero numpy required)."""
    hdr = read_df3r_header(path)
    n = hdr["num_seqs"]
    seq_len = hdr["seq_len"]
    tot = hdr["total_tokens"]
    with open(path, "rb") as fp:
        fp.seek(DF3R_HEADER_SIZE)
        raw_toks = fp.read(tot * 4)
        raw_mask = fp.read(tot)
    if len(raw_toks) != tot * 4 or len(raw_mask) != tot:
        raise ValueError(f"Truncated DF3R0001 payload in {path}")
    tok_arr = array.array("I")
    tok_arr.frombytes(raw_toks)
    if sys.byteorder != "little":
        tok_arr.byteswap()
    token_seqs = [list(tok_arr[i * seq_len : (i + 1) * seq_len]) for i in range(n)]
    mask_seqs = [list(raw_mask[i * seq_len : (i + 1) * seq_len]) for i in range(n)]
    return token_seqs, mask_seqs, hdr


# ============================================================================
# 3. High-Diversity Combinatorial Prompt Engine (Zero External Dependencies!)
#    Capable of generating 25,000+ unique non-contaminated prompts across all
#    5 DFlash3 buckets without needing HuggingFace or internet access.
# ============================================================================
def _allocate_counts(total: int) -> Dict[str, int]:
    """Exact Hamilton (largest-remainder) apportionment summing to `total`."""
    raw = [(name, w * total) for name, w, _, _ in DOMAIN_MIX]
    floors = {name: int(math.floor(v)) for name, v in raw}
    rem = total - sum(floors.values())
    order = sorted(raw, key=lambda kv: (kv[1] - math.floor(kv[1])), reverse=True)
    for name, _ in order[:rem]:
        floors[name] += 1
    return floors


def _prompt_prose_think(idx: int, rng: random.Random) -> Tuple[str, str]:
    """35% bucket: Deep technical prose, long-form analysis, and `[THINK]` reasoning."""
    sub_kind = idx % 5
    systems = [
        "distributed consensus protocols (Raft vs Paxos vs Viewstamped Replication)",
        "modern GPU memory hierarchies (HBM3e, persisting L2 cache, TMA async bulk copy)",
        "database storage engines (LSM-trees vs B+-trees, write amplification, compaction)",
        "compiler optimization passes (SSA form, loop unrolling, register allocation, vectorization)",
        "network congestion control (BBRv3, CUBIC, ECN, DCTCP in multi-tenant datacenters)",
        "low-latency audio DSP pipelines (lock-free ring buffers, SIMD biquads, sample-rate conversion)",
        "grid-scale battery energy storage dispatch (inverter droop control, state-of-health degradation)",
        "observability at scale (OpenTelemetry trace sampling, cardinality explosion, columnar logs)",
        "supply-chain cold-chain logistics (thermal excursions, IoT telemetry, routing optimization)",
        "zero-trust service mesh authentication (SPIFFE/SPIRE, mTLS rotation, policy enforcement)",
        "numerical weather prediction (spectral methods, data assimilation, ensemble spread)",
        "maritime container terminal automation (yard crane scheduling, vessel stowage plans)",
        "biomedical imaging reconstruction (compressed sensing MRI, iterative CT denoising)",
        "aerospace fault-tolerant flight computers (triple modular redundancy, Byzantine faults)",
        "urban rail signaling (CBTC moving blocks, headway recovery, regenerative braking)",
        "high-frequency scientific instrumentation (FPGA trigger pipelines, DMA scatter-gather)",
    ]
    angles = [
        "failure modes under 10x tail-latency spikes and concrete mitigations",
        "quantitative back-of-the-envelope capacity modeling and bottleneck analysis",
        "tradeoffs across latency, throughput, operational complexity, and hardware cost",
        "step-by-step migration strategy from a legacy architecture with zero downtime",
        "historical design evolution and three surprising counterintuitive lessons from production",
        "security threat model, blast-radius containment, and incident response runbook",
        "benchmark methodology, common measurement pitfalls, and reproducible evaluation criteria",
    ]
    audiences = [
        "staff infrastructure engineers preparing an RFC",
        "a cross-functional architecture review board",
        "graduate systems students studying production engineering",
        "site reliability engineers drafting a quarterly resilience roadmap",
        "technical founders scaling from prototype to 100k requests/sec",
    ]
    constraints = [
        "Use clear headings, concrete numerical estimates, and a concise concluding synthesis.",
        "Reason carefully through edge cases before presenting a structured 600-900 word analysis.",
        "Contrast two competing approaches with an explicit decision matrix and worked scenario.",
        "Walk through an end-to-end failure timeline minute by minute, then derive design invariants.",
    ]

    sys_topic = systems[idx % len(systems)]
    angle = angles[(idx // len(systems) + rng.randint(0, len(angles) - 1)) % len(angles)]
    aud = audiences[(idx * 3 + rng.randint(0, 4)) % len(audiences)]
    con = constraints[(idx * 7 + rng.randint(0, 3)) % len(constraints)]
    scale_val = rng.choice(["500 nodes", "12 regions", "4.8 TB/s", "99.995% SLO", "240k events/s", "8-hour window"])

    if sub_kind in (0, 1):
        prompt = (
            f"Write an in-depth technical essay for {aud} examining {sys_topic}, "
            f"specifically focusing on {angle} at a scale of {scale_val}. {con}"
        )
        return prompt, "prose"
    if sub_kind == 2:
        prompt = (
            f"Think carefully through this complex systems engineering dilemma: your team operates {sys_topic} "
            f"under a strict {scale_val} target and recently observed recurring tail anomalies tied to {angle}. "
            f"Diagnose root causes, evaluate 3 architectural fixes, and defend a final recommendation. {con}"
        )
        return prompt, "reasoning"
    if sub_kind == 3:
        settings = [
            "a coastal research station tracking deep-sea acoustic buoys",
            "an alpine railway dispatch center during an early-winter blizzard",
            "a municipal water-works archive uncovering century-old pressure ledgers",
            "a desert solar-thermal observatory calibrating heliostat mirrors at dawn",
            "a restored botanical conservatory balancing microclimates across four biomes",
            "a port authority pilot boat navigating dense fog into a tidal estuary",
        ]
        setting = settings[(idx + rng.randint(0, len(settings) - 1)) % len(settings)]
        focus = rng.choice([
            "sensory precision, quiet tension, and an unexpected technical realization",
            "measured pacing, clear dialogue, and an ending that reframes the opening detail",
            "vivid environmental detail, character introspection, and cohesive thematic arc",
        ])
        prompt = (
            f"Write an original long-form literary essay or narrative piece (~700 words) set in {setting} "
            f"(episode #{idx + 101}), emphasizing {focus}. Avoid clichés and build a rich, coherent progression."
        )
        return prompt, "prose"
    # sub_kind == 4: multi-constraint policy / synthesis reasoning
    p1 = rng.randint(15, 45)
    p2 = rng.randint(50, 120)
    prompt = (
        f"Analyze the following multi-objective planning problem step by step: a regional operator managing {sys_topic} "
        f"must reduce operating expenditure by {p1}% within {p2} days while preserving {scale_val} and addressing {angle}. "
        f"Identify hidden coupling between constraints, rank interventions by risk-adjusted ROI, and write an executive plan."
    )
    return prompt, "reasoning"


def _prompt_code_agentic(idx: int, rng: random.Random) -> Tuple[str, str]:
    """30% bucket: Code generation, CUDA/C++/Python/Rust/TS, git diffs & agentic edits."""
    langs = ["Python 3.12", "C++20", "CUDA C++", "Rust", "TypeScript", "Go", "SQL (PostgreSQL)"]
    tasks = [
        ("lock-free single-producer single-consumer ring buffer with cache-line padding and acquire/release atomics",
         "push(item) -> bool, pop() -> Optional[item]"),
        ("incremental B-tree key-value index with split/merge rebalancing and range-scan iterator",
         "get(k), put(k, v), delete(k), range(lo, hi)"),
        ("streaming JSONL log aggregator with reservoir sampling, sliding p95/p99 latency, and backpressure",
         "ingest(line), snapshot() -> Metrics"),
        ("warp-level parallel prefix scan and radix-partitioned histogram kernel with shared-memory bank-conflict avoidance",
         "launch_scan(d_in, d_out, n, stream)"),
        ("DAG build-system executor with content-hash caching, cycle diagnostics, and bounded worker pool",
         "build(targets, max_jobs) -> BuildReport"),
        ("probabilistic Bloom + Counting-Quotient filter supporting insertions, deletions, and false-positive estimation",
         "add(key), remove(key), might_contain(key)"),
        ("structured diff engine implementing Myers shortest edit script with unified-diff hunk rendering",
         "compute_diff(old_lines, new_lines, context=3)"),
        ("adaptive token-bucket & leaky-bucket hybrid rate limiter with hierarchical tenant quotas",
         "acquire(tenant, cost, now_ns) -> Decision"),
        ("byte-pair encoding (BPE) vocabulary trainer and greedy encoder with pre-tokenization regex hooks",
         "train(corpus, vocab_size), encode(text)"),
        ("columnar parquet-like dictionary + RLE + delta-bitpack encoder/decoder with checksum verification",
         "encode_column(values), decode_column(buf)"),
        ("async HTTP/1.1 connection pool with keep-alive health checks, hedged retries, and per-host circuit breakers",
         "request(method, url, timeout_ms)"),
        ("spatial R-tree / quadtree index for 2D bounding-box intersection queries and k-nearest neighbors",
         "insert(id, bbox), query_box(bbox), knn(pt, k)"),
        ("state-machine parser for a subset of SQL SELECT/JOIN/GROUP BY queries with AST pretty-printer",
         "parse_sql(src) -> SelectStmt"),
        ("deterministic discrete-event network simulator modeling switch queues, ECN marking, and flow completion time",
         "schedule(t, ev), run_until(t_end)"),
        ("memory-mapped write-ahead log (WAL) with CRC32 framing, torn-write recovery, and checkpoint truncation",
         "append(record), replay(visitor), truncate(lsn)"),
    ]
    modes = [
        "Implement a complete, self-contained {lang} solution for a {desc} (capacity/block={cap}). Center the API on `{sig}`, include thorough edge-case checks, complexity analysis, and 5 deterministic unit tests.",
        "Act as a senior coding agent performing a surgical refactor in {lang}: first show a realistic buggy baseline for a {desc} (`{sig}`, capacity={cap}), diagnose 3 subtle concurrency or boundary bugs, then provide a clean unified `git diff` fixing all 3 bugs plus regression tests.",
        "Design and implement a production-hardened {lang} component for a {desc} (`{sig}`, shard_size={cap}). Structure your response as an agentic engineering plan: (1) invariants & data layout, (2) full code implementation, (3) benchmark harness & failure-injection test cases.",
    ]
    lang = langs[(idx + rng.randint(0, len(langs) - 1)) % len(langs)]
    desc, sig = tasks[idx % len(tasks)]
    cap = rng.choice([16, 32, 64, 128, 256, 512, 1024, 4096])
    mode = modes[(idx // len(tasks) + rng.randint(0, len(modes) - 1)) % len(modes)]
    return mode.format(lang=lang, desc=desc, sig=sig, cap=cap), "code"


def _prompt_structured_tools(idx: int, rng: random.Random) -> Tuple[str, str]:
    """20% bucket: Structured JSON, YAML, OpenAPI, and multi-step agentic tool calls."""
    sub = idx % 4
    n_items = rng.randint(4, 8)
    region = rng.choice(["eu-west-1", "us-east-2", "ap-northeast-1", "eu-central-1", "us-west-2"])
    ref_id = 20000 + idx * 13 + rng.randint(1, 11)

    if sub == 0:
        domains = [
            ("distributed ML training job manifest",
             "job_id, cluster, gpus (model, count, interconnect), dataset_shards (array of uri, sha256, tokens), hyperparameters, checkpoint_policy, alerts"),
            ("multi-warehouse inventory reconciliation payload",
             "batch_id, generated_utc, warehouses (array of id, region, skus with on_hand/reserved/reorder_point), discrepancies, automated_transfers"),
            ("financial ledger settlement batch",
             "settlement_id, currency, value_date, entries (array of tx_id, debit_acct, credit_acct, amount_minor, fee_minor, status), checksum_sha256, audit_trail"),
            ("incident postmortem structured record",
             "incident_id, severity, detected_at, mitigated_at, affected_services, timeline (array of ts, actor, action, evidence), root_causes, action_items"),
            ("clinical genomics QC pipeline report",
             "run_id, sequencer, reference_genome, samples (array of sample_id, coverage_x, q30_pct, contamination_pct, passed), summary_stats"),
            ("fleet EV charging optimization schedule",
             "depot_id, date_iso, transformer_limit_kw, vehicles (array of vin, soc_start, soc_target, depart_utc, slots array), projected_cost_usd"),
        ]
        name, fields = domains[idx % len(domains)]
        return (
            f"Produce a strictly valid, deeply detailed JSON document (2-space indent, no surrounding markdown prose) "
            f"representing a {name} (`ref={ref_id}`, region `{region}`, {n_items} array entries). "
            f"Required top-level keys: {fields}."
        ), "json"

    if sub == 1:
        services = [
            "a GPU inference autoscaler with warm model cache volumes, readiness probes, and pod disruption budgets",
            "a GitHub Actions + ArgoCD progressive canary release pipeline with automated Prometheus rollback gates",
            "an OpenTelemetry Collector + ClickHouse observability ingestion stack with tail-based sampling rules",
            "a PostgreSQL Patroni HA cluster configuration with pgBackRest WAL archiving and read-replica routing",
            "a multi-tenant Envoy Gateway routing spec with JWT auth, rate-limit descriptors, and outlier detection",
        ]
        svc = services[idx % len(services)]
        return (
            f"Write a complete, production-ready YAML specification (with concise inline comments) for {svc} "
            f"deployed in `{region}` (release tag `v{1 + (idx % 5)}.{idx % 12}.{rng.randint(0, 9)}`, {n_items} targets/rules). "
            f"Ensure valid YAML syntax, explicit resource limits, and deterministic naming."
        ), "yaml"

    if sub == 2:
        scenarios = [
            "investigating a sudden 4x p99 latency spike on the checkout API after deploy sha `a91f3c`",
            "auditing orphaned S3 buckets and oversized GPU instances across 4 staging accounts",
            "triaging a failing CI matrix where CUDA 13 builds pass on sm_121a but fail unit tests on sm_90",
            "migrating 18 customer webhook endpoints to signed HMAC-SHA256 payloads with zero dropped events",
            "reconciling mismatched Stripe invoice line items against internal usage metering tables",
        ]
        sc = scenarios[idx % len(scenarios)]
        return (
            f"You are an autonomous engineering agent with access to tools: `search_code`, `read_file`, `run_sql`, "
            f"`query_metrics`, `create_patch`, and `open_pr`. For the task of {sc} (ticket `OPS-{ref_id}`), "
            f"output a strictly valid JSON object with keys `plan`, `tool_calls` (an ordered array of {n_items} concrete "
            f"objects `{{\"id\", \"tool\", \"arguments\", \"expected_signal\"}}`), and `verification_checks`."
        ), "tool_call"

    # sub == 3: JSON Schema + example payload
    entities = [
        "real-time fraud scoring rule",
        "multi-modal dataset lineage card",
        "autonomous drone corridor flight plan",
        "cloud billing anomaly alert policy",
        "federated search query DSL",
    ]
    ent = entities[idx % len(entities)]
    return (
        f"Author a valid JSON object containing two top-level keys: `json_schema` (Draft 2020-12 with `$defs`, "
        f"`required`, pattern/range constraints) and `valid_examples` (array of 3 diverse conforming instances) "
        f"modeling a {ent} (version `2026.{1 + (idx % 12)}`, tenant `{region}-{ref_id}`)."
    ), "json"


def _prompt_math_logic(idx: int, rng: random.Random) -> Tuple[str, str]:
    """10% bucket: Step-by-step math, probability, combinatorics, linear algebra & logic."""
    kind = idx % 7
    if kind == 0:
        n = rng.randint(8, 22)
        k = rng.randint(3, min(6, n - 2))
        m = rng.randint(2, k)
        return (
            f"Combinatorics problem: A research lab has {n} distinct prototype sensors, of which {k} require "
            f"cryogenic calibration. A validation batch of {k + 1} sensors is selected uniformly at random without replacement. "
            f"Compute exact binomial expressions, reduced fractions, and 4-decimal probabilities for: "
            f"(a) selecting at least {m} cryogenic sensors, (b) the expected number and variance of cryogenic sensors chosen, "
            f"and (c) verify that all hypergeometric probabilities sum to 1."
        ), "math"
    if kind == 1:
        a = rng.randint(2, 9)
        b = rng.randint(3, 11)
        c = rng.randint(2, 8)
        d = rng.randint(4, 12)
        x0 = rng.randint(-6, 9)
        y0 = rng.randint(-5, 10)
        z0 = rng.randint(1, 8)
        r1 = a * x0 + b * y0 - z0
        r2 = -x0 + c * y0 + d * z0
        r3 = 2 * x0 - y0 + c * z0
        return (
            f"Solve the 3x3 linear system using Gaussian elimination with explicit row operations:\n"
            f"  {a}x + {b}y - z = {r1}\n"
            f"  -x + {c}y + {d}z = {r2}\n"
            f"  2x - y + {c}z = {r3}\n"
            f"Compute the determinant of the coefficient matrix, verify (x, y, z) by substitution, and compute x^2 + y^2 + z^2."
        ), "math"
    if kind == 2:
        p = rng.choice([7, 11, 13, 17, 19, 23, 29])
        base = rng.randint(3, p - 1)
        exp_v = rng.randint(45, 250)
        return (
            f"Number theory & modular arithmetic: Using Fermat's Little Theorem and repeated squaring, "
            f"compute {base}^{exp_v} mod {p}, find the modular multiplicative inverse of {base} modulo {p} "
            f"via the Extended Euclidean Algorithm, and solve {base}x == {rng.randint(1, p - 1)} (mod {p}). "
            f"Show every intermediate division and remainder."
        ), "math"
    if kind == 3:
        lam = rng.choice([2.5, 3.0, 4.2, 5.5, 6.0])
        mu = lam + rng.choice([1.5, 2.0, 2.5, 3.0])
        return (
            f"Queueing theory derivation: Consider an M/M/1 inference request queue with Poisson arrival rate "
            f"lambda = {lam} req/s and exponential service rate mu = {mu} req/s. Derive from steady-state balance equations "
            f"the utilization rho, mean queue length L, mean sojourn time W, P(wait > 0.5 s), and the minimum mu needed "
            f"to cut W in half."
        ), "math"
    if kind == 4:
        a = rng.randint(2, 7)
        b = rng.randint(1, 6)
        hi = rng.randint(2, 5)
        return (
            f"Calculus & optimization: Let f(x) = ({a}x^2 - {b}x + 3) * exp(-x / 2) on [0, {hi}]. "
            f"Compute f'(x) and f''(x), find all critical points and global extrema on [0, {hi}], "
            f"and evaluate the definite integral of ({a}x + {b}) * exp(-x) from 0 to {hi} using integration by parts."
        ), "math"
    if kind == 5:
        v1 = rng.randint(3, 9)
        v2 = rng.randint(2, 8)
        v3 = rng.randint(1, 6)
        return (
            f"Linear algebra: Consider the symmetric 2x2 matrix A = [[{v1 + v2}, {v3}], [{v3}, {v1}]]. "
            f"Find the characteristic polynomial, exact eigenvalues, normalized orthogonal eigenvectors, "
            f"spectral decomposition Q Lambda Q^T, condition number kappa_2(A), and A^3."
        ), "math"
    # kind == 6: Formal logic & constraint deduction
    n_people = 5
    names = rng.sample(["Clara", "Devon", "Elias", "Farah", "Gideon", "Hana", "Ivan", "Juno"], n_people)
    roles = ["Architect", "Kernel", "Compiler", "Storage", "Network"]
    return (
        f"Formal logic puzzle: Five engineers ({', '.join(names)}) each own exactly one distinct subsystem "
        f"({', '.join(roles)}) and sit in offices 1 through 5 from left to right.\n"
        f"Constraints:\n"
        f"1. {names[0]} is immediately to the left of the Kernel owner.\n"
        f"2. The Architect sits in an odd-numbered office, not office 5.\n"
        f"3. {names[1]} owns neither Storage nor Network and sits two offices away from {names[2]}.\n"
        f"4. The Compiler owner sits in office 4 or 5, and {names[3]} sits to the right of the Storage owner.\n"
        f"5. {names[4]} owns Network and does not sit adjacent to office 1.\n"
        f"Enumerate valid assignments rigorously, eliminate contradictions step by step, and verify every constraint."
    ), "logic"


def _prompt_multilingual(idx: int, rng: random.Random) -> Tuple[str, str]:
    """5% bucket: Multilingual (FR / PT / ES / DE / JA, evenly balanced 1% each)."""
    lang = MULTILINGUAL_LANGS[idx % len(MULTILINGUAL_LANGS)]
    n1 = rng.randint(40, 280)
    n2 = rng.randint(12, 65)
    k = (idx // len(MULTILINGUAL_LANGS)) % 4

    if lang == "fr":
        tpls = [
            f"Explique en français précis et structuré (~500 mots) les mécanismes d'optimisation mémoire dans les moteurs d'inférence LLM modernes (pagination KV, quantification FP8/FP4, fusion de noyaux) avec un exemple chiffré pour {n1} requêtes simultanées.",
            f"Rédige un guide technique en français avec code Python typé pour implémenter un ordonnanceur de tâches distribué gérant {n1} files prioritaires, des délais d'expiration ({n2} ms) et une reprise après panne.",
            f"Résous étape par étape en français : un atelier logistique traite {n1} colis par heure avec un taux de contrôle manuel de {n2 % 20 + 5} %. Après automatisation optique, la cadence augmente de 30 % et le taux manuel chute de moitié. Calcule le gain quotidien sur 14 heures.",
            f"Écris un essai analytique en français (~500 mots) sur la résilience des réseaux électriques européens face à l'intermittence renouvelable : interconnexions transfrontalières, stockage hydraulique et pilotage de la demande.",
        ]
        return tpls[k], "fr"

    if lang == "pt":
        tpls = [
            f"Explique em português claro e técnico (~500 palavras) como projetar uma arquitetura de dados em tempo real com Apache Kafka, particionamento por chave, garantia exactly-once e processamento de {n1} mil eventos por segundo.",
            f"Escreva um módulo em Python bem documentado em português para monitorizar {n1} sensores industriais, detetar desvios térmicos em janelas deslizantes de {n2} segundos e gerar alertas em JSON estruturado.",
            f"Resolva passo a passo em português: uma cooperativa agrícola processa {n1} toneladas de azeitona com rendimento médio de {16 + (n2 % 6)}% em azeite virgem extra. Calcule a produção em litros, o número de garrafas de 750 ml e a receita líquida.",
            f"Redija uma análise aprofundada em português (~500 palavras) sobre o desenho urbano sustentável em cidades atlânticas: corredores de vento, pavimentos permeáveis, mobilidade ferroviária ligeira e conforto térmico.",
        ]
        return tpls[k], "pt"

    if lang == "es":
        tpls = [
            f"Explica en español técnico y estructurado (~500 palabras) cómo funcionan los algoritmos de consenso y replicación multi-región en bases de datos NewSQL, analizando latencia de escritura para {n1} nodos y recuperación ante particiones.",
            f"Implementa en Python con comentarios en español un planificador de caché LRU/LFU híbrido con capacidad para {n1} claves, expiración TTL de {n2} segundos y métricas de tasa de aciertos.",
            f"Resuelve paso a paso en español: una planta fotovoltaica de {n1} MW opera con un factor de capacidad medio del {22 + (n2 % 10)}% anual y almacena el 25% de su energía con una eficiencia de ida y vuelta del 88%. Calcula la energía anual neta entregada.",
            f"Escribe un artículo divulgativo en español (~500 palabras) sobre la conservación de ecosistemas marinos mediante arrecifes artificiales impresos en 3D, seguimiento acústico y corredores biológicos.",
        ]
        return tpls[k], "es"

    if lang == "de":
        tpls = [
            f"Erkläre auf präzisem, gut strukturiertem Deutsch (~500 Wörter) die Architektur moderner Speicherhierarchien und Cache-Kohärenzprotokolle (MESI/MOESI) in Mehrkernprozessoren mit einem Rechenbeispiel für {n1} GB/s Bandbreite.",
            f"Schreibe ein gut dokumentiertes Python-Modul auf Deutsch zur deterministischen Auswertung von {n1} Messreihen mit gleitendem Median (Fenstergröße {n2}), Ausreißererkennung und JSON-Export.",
            f"Löse Schritt für Schritt auf Deutsch: Ein automatisiertes Hochregallager bewegt {n1} Paletten pro Schicht bei einem Energieverbrauch von {n2} Wh pro Umlagerung. Durch Energierückgewinnung beim Absenken sinkt der Bedarf um 28 %. Berechne die jährliche Einsparung.",
            f"Verfasse eine fundierte technische Analyse auf Deutsch (~500 Wörter) über Wärmenetze der vierten Generation, Großwärmepumpen, saisonale Wärmespeicher und Lastmanagement in Kommunen.",
        ]
        return tpls[k], "de"

    # lang == "ja"
    tpls = [
        f"日本語で詳しく構造化して解説してください（900〜1200字程度）：大規模言語モデルの推論エンジンにおける投機的デコーディング（Speculative Decoding）とKVキャッシュ最適化の仕組み、および同時接続数{n1}でのスループット設計について。",
        f"日本語の丁寧なコメント付きでPythonコードを実装してください：{n1}件のストリーミング計測データに対してウィンドウ幅{n2}の移動平均・異常値検知を行い、構造化JSONレポートを出力するクラスと単体テスト。",
        f"日本語で手順を示しながら計算してください：ある半導体テスト工程では1時間あたり{n1}個のチップを検査でき、歩留まりは97.2%です。1日16時間・{n2 % 15 + 15}日間稼働した場合の良品数と、検査時間短縮による増産効果を求めてください。",
        f"日本語で読み応えのある技術解説記事を書いてください（1000字程度）：分散トレーシングと構造化ログを用いたマイクロサービス障害解析の実践手法、サンプリング戦略、およびSLO設計の要点。",
    ]
    return tpls[k], "ja"


@dataclass
class DFlash3RolloutTask:
    task_id: int
    bucket: str             # prose_think | code_agentic | structured_tools | math_logic | multilingual
    sub_domain: str         # prose | reasoning | code | json | yaml | tool_call | math | logic | fr/pt/es/de/ja
    split: str              # train | val
    reasoning_effort: str   # "low" | "high" | "none"
    temperature: float      # 0.0 (50%) or 0.7/0.8/0.9/1.0 (50%)
    top_p: float            # 1.0 if T==0 else 0.95
    prompt: str


def build_dflash3_tasks(
    num_rollouts: int = 25000,
    val_ratio: float = 0.02,
    seed: int = 20261229,
) -> List[DFlash3RolloutTask]:
    """Generate `num_rollouts` unique stratified tasks matching exact V12 domain & temperature mix."""
    rng = random.Random(seed)
    counts = _allocate_counts(num_rollouts)
    builders: Dict[str, Callable[[int, random.Random], Tuple[str, str]]] = {
        "prose_think": _prompt_prose_think,
        "code_agentic": _prompt_code_agentic,
        "structured_tools": _prompt_structured_tools,
        "math_logic": _prompt_math_logic,
        "multilingual": _prompt_multilingual,
    }
    think_prob_map = {name: tp for name, _, _, tp in DOMAIN_MIX}

    tasks: List[DFlash3RolloutTask] = []
    seen_hashes: set[str] = set()
    tid = 0

    for bucket, _, _, _ in DOMAIN_MIX:
        n_b = counts[bucket]
        if n_b <= 0:
            continue
        n_val = 0 if val_ratio <= 0.0 else max(1 if n_b >= 5 else 0, int(round(n_b * val_ratio)))
        n_val = min(n_val, max(0, n_b - 1))
        n_train = n_b - n_val

        builder = builders[bucket]
        t_prob = think_prob_map[bucket]
        items: List[Tuple[str, str]] = []
        attempt = 0
        while len(items) < n_b:
            # Index by `len(items)` for balanced sub-bucket stratification (e.g. FR/PT/ES/DE/JA),
            # using `attempt` only to retry collisions cleanly!
            p, sub = builder(len(items), rng)
            attempt += 1
            if any(bad in p for bad in BANNED_EVAL_SUBSTRINGS):
                continue
            h = p[:240].lower()
            if h in seen_hashes:
                p = f"[Scenario {tid + len(items) + 1}] {p}"
                h = p[:240].lower()
            seen_hashes.add(h)
            items.append((p, sub))

        rng.shuffle(items)
        for i, (prompt, sub) in enumerate(items):
            split = "val" if i >= n_train else "train"
            # Exact 50% greedy (T=0.0) + 50% stochastic (T=0.7-1.0) on train!
            # (Val stays 50/50 or greedy — keep exact 50/50 overall so temp-mix checks pass cleanly!)
            if (tid & 1) == 0:
                temp = 0.0
                top_p = 1.0
            else:
                temp = STOCHASTIC_TEMPS[(tid >> 1) % len(STOCHASTIC_TEMPS)]
                top_p = 0.95

            # Reasoning effort (`low` / `high` for `[THINK]` traces, `none` for direct)
            if rng.random() < t_prob:
                effort = "high" if (bucket in ("prose_think", "math_logic") and (tid % 5 == 0)) else "low"
            else:
                effort = "none"

            tasks.append(
                DFlash3RolloutTask(
                    task_id=tid,
                    bucket=bucket,
                    sub_domain=sub,
                    split=split,
                    reasoning_effort=effort,
                    temperature=temp,
                    top_p=top_p,
                    prompt=prompt,
                )
            )
            tid += 1

    return tasks


# ============================================================================
# 4. Pure-Stdlib HTTP Clients for `spark.cu` (`/v1/chat/completions` & `/tokenize`)
# ============================================================================
def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    api_key: str = "",
    timeout: float = 300.0,
    retries: int = 3,
) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    raise RuntimeError(f"POST {url} failed after {retries} attempts: {last_err}")


def call_spark_chat_completion(
    base_url: str,
    model: str,
    api_key: str,
    task: DFlash3RolloutTask,
    max_tokens: int,
    timeout: float = 300.0,
    retries: int = 3,
) -> Dict[str, Any]:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        url = root + "/chat/completions"
    elif root.endswith("/v1/chat/completions"):
        url = root
    else:
        url = root + "/v1/chat/completions"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": task.prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(task.temperature),
        "top_p": float(task.top_p),
        "stream": False,
    }
    if task.reasoning_effort in ("low", "high", "max"):
        payload["reasoning_effort"] = task.reasoning_effort

    t0 = time.perf_counter()
    resp = _http_post_json(url, payload, api_key=api_key, timeout=timeout, retries=retries)
    dt = time.perf_counter() - t0

    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in response for task {task.task_id}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    usage = resp.get("usage") or {}

    return {
        **asdict(task),
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": str(choices[0].get("finish_reason") or ""),
        "prompt_tokens_srv": int(usage.get("prompt_tokens", 0)),
        "completion_tokens_srv": int(usage.get("completion_tokens", 0)),
        "latency_s": round(dt, 4),
    }


class SparkTokenizeClient:
    """Thread-safe Tekken v15 tokenizer client using `spark.cu POST /tokenize` (with LRU cache)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout: float = 60.0,
        retries: int = 3,
        local_encode_fn: Optional[Callable[[str], List[int]]] = None,
    ) -> None:
        root = base_url.rstrip("/")
        if root.endswith("/v1/chat/completions"):
            root = root[: -len("/v1/chat/completions")]
        elif root.endswith("/v1"):
            root = root[: -len("/v1")]
        self.tokenize_url = root + "/tokenize"
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.local_encode_fn = local_encode_fn
        self._cache_lock = threading.Lock()
        self._small_cache: Dict[str, List[int]] = {}

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        if self.local_encode_fn is not None:
            return self.local_encode_fn(text)
        if len(text) <= 96:
            with self._cache_lock:
                hit = self._small_cache.get(text)
                if hit is not None:
                    return list(hit)
        resp = _http_post_json(
            self.tokenize_url,
            {"prompt": text, "add_special_tokens": False},
            api_key=self.api_key,
            timeout=self.timeout,
            retries=self.retries,
        )
        toks = [int(t) for t in resp.get("tokens", [])]
        if len(text) <= 96:
            with self._cache_lock:
                if len(self._small_cache) < 2048:
                    self._small_cache[text] = list(toks)
        return toks


def encode_v15_transcript_with_mask(
    tokenizer: SparkTokenizeClient,
    user_prompt: str,
    assistant_content: str,
    reasoning_content: str,
    reasoning_effort: str,
) -> Tuple[List[int], List[int]]:
    """Encode exact Tekken v15 chat transcript + assistant-only mask (`[/INST]` boundary, ZERO EOS pad).

    Layout (matches `src/tekken.cpp::format_chat_v15` bit-for-bit):
      Prompt (mask = 0):
        <s> [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS] [INST] user_prompt [/INST]
      Assistant (mask = 1):
        [THINK] reasoning_content [/THINK] assistant_content </s>
    """
    ids: List[int] = [TOK_BOS]
    mask: List[int] = [0]

    effort = reasoning_effort.strip().lower()
    if effort in ("low", "high", "max"):
        settings_toks = tokenizer.encode_text(f'{{"reasoning_effort": "{effort}"}}')
        ids.append(TOK_MODEL_SETTINGS)
        ids.extend(settings_toks)
        ids.append(TOK_EMODEL_SETTINGS)
        mask.extend([0] * (len(settings_toks) + 2))

    prompt_toks = tokenizer.encode_text(user_prompt)
    ids.append(TOK_INST)
    ids.extend(prompt_toks)
    ids.append(TOK_EINST)
    mask.extend([0] * (len(prompt_toks) + 2))

    # Everything strictly AFTER [/INST] receives assistant_mask = 1
    if reasoning_content:
        think_toks = tokenizer.encode_text(reasoning_content)
        ids.append(TOK_THINK)
        ids.extend(think_toks)
        ids.append(TOK_ETHINK)
        mask.extend([1] * (len(think_toks) + 2))

    if assistant_content:
        ans_toks = tokenizer.encode_text(assistant_content)
        ids.extend(ans_toks)
        mask.extend([1] * len(ans_toks))

    # Single natural terminating EOS (NEVER padded!)
    ids.append(TOK_EOS)
    mask.append(1)
    return ids, mask


# ============================================================================
# 5. Domain-Pure Packing Without EOS Padding + Resumable Sharded Writer
# ============================================================================
def pack_transcripts_no_eos_pad(
    items: Sequence[Tuple[List[int], List[int]]],
    seq_len: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Concatenate complete Tekken v15 transcripts into exact `seq_len` sequences with ZERO EOS padding.

    - Never pads with repeated `</s>`.
    - Ensures every emitted sequence has at least 1 assistant token (`sum(mask) > 0`).
    - Preserves exact `[/INST]` prompt/assistant boundaries across packed multi-document sequences.
    """
    if not items:
        return [], []
    out_toks: List[List[int]] = []
    out_masks: List[List[int]] = []

    buf_t: List[int] = []
    buf_m: List[int] = []

    for ids, msk in items:
        if not ids:
            continue
        # Guard against malformed trailing duplicate EOS
        clean_t: List[int] = []
        clean_m: List[int] = []
        prev_eos = bool(buf_t and buf_t[-1] == TOK_EOS)
        for t, m in zip(ids, msk):
            if t == TOK_EOS and prev_eos:
                continue
            clean_t.append(t)
            clean_m.append(1 if m else 0)
            prev_eos = (t == TOK_EOS)

        buf_t.extend(clean_t)
        buf_m.extend(clean_m)

        while len(buf_t) >= seq_len:
            seg_t = buf_t[:seq_len]
            seg_m = buf_m[:seq_len]
            buf_t = buf_t[seq_len:]
            buf_m = buf_m[seq_len:]
            if sum(seg_m) > 0:
                out_toks.append(seg_t)
                out_masks.append(seg_m)

    return out_toks, out_masks


def build_and_write_shards(
    records: Sequence[Dict[str, Any]],
    tokenizer: SparkTokenizeClient,
    out_dir: Path,
    seq_len: int,
    seqs_per_shard: int = 2500,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """Tokenize all rollouts, pack domain-pure with ZERO EOS padding, and write resumable `.bin` shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Group by (split, bucket) so packed sequences remain domain-coherent
    grouped: Dict[Tuple[str, str], List[Tuple[List[int], List[int]]]] = {}
    bucket_raw_counts: Dict[str, int] = {}
    temp_greedy = 0
    temp_stoch = 0

    for rec in records:
        content = str(rec.get("content") or "")
        reasoning = str(rec.get("reasoning_content") or "")
        if not content and not reasoning:
            continue
        ids, msk = encode_v15_transcript_with_mask(
            tokenizer=tokenizer,
            user_prompt=str(rec["prompt"]),
            assistant_content=content,
            reasoning_content=reasoning,
            reasoning_effort=str(rec.get("reasoning_effort", "none")),
        )
        if len(ids) < 16 or sum(msk) == 0:
            continue
        split = str(rec.get("split", "train"))
        bucket = str(rec.get("bucket", "prose_think"))
        grouped.setdefault((split, bucket), []).append((ids, msk))
        bucket_raw_counts[bucket] = bucket_raw_counts.get(bucket, 0) + 1
        if float(rec.get("temperature", 0.0)) <= 0.0:
            temp_greedy += 1
        else:
            temp_stoch += 1

    split_seqs: Dict[str, List[Tuple[List[int], List[int]]]] = {"train": [], "val": []}
    for (split, _bucket), items in sorted(grouped.items()):
        pt, pm = pack_transcripts_no_eos_pad(items, seq_len=seq_len)
        target_split = "val" if split == "val" else "train"
        for t_seq, m_seq in zip(pt, pm):
            split_seqs[target_split].append((t_seq, m_seq))

    rng.shuffle(split_seqs["train"])
    rng.shuffle(split_seqs["val"])

    manifest: Dict[str, Any] = {
        "format": "DF3R0001",
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "bucket_raw_counts": bucket_raw_counts,
        "temp_greedy": temp_greedy,
        "temp_stochastic": temp_stoch,
        "train_shards": [],
        "val_shards": [],
        "total_train_tokens": 0,
        "total_val_tokens": 0,
        "total_assistant_tokens": 0,
    }

    for split_name in ("train", "val"):
        pairs = split_seqs[split_name]
        if not pairs:
            continue
        shard_idx = 0
        for off in range(0, len(pairs), max(1, seqs_per_shard)):
            chunk = pairs[off : off + max(1, seqs_per_shard)]
            ts = [p[0] for p in chunk]
            ms = [p[1] for p in chunk]
            shard_path = out_dir / f"dflash3_{split_name}_shard_{shard_idx:04d}.bin"
            info = write_df3r_shard(shard_path, ts, ms, seq_len=seq_len, vocab_size=vocab_size)
            manifest[f"{split_name}_shards"].append(info)
            manifest[f"total_{split_name}_tokens"] += info["total_tokens"]
            manifest["total_assistant_tokens"] += info["assistant_tokens"]
            shard_idx += 1

    manifest_path = out_dir / "dflash3_rollouts_manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    with open(tmp_m, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
        fp.write("\n")
    tmp_m.replace(manifest_path)
    return manifest


# ============================================================================
# 6. Resumable C8 ThreadPoolExecutor Runner with Periodic `.bin` Checkpoints
# ============================================================================
def run_rollout_collection(
    tasks: Sequence[DFlash3RolloutTask],
    base_url: str,
    model: str,
    api_key: str,
    out_dir: Path,
    tokenizer: SparkTokenizeClient,
    max_tokens: int = 2560,
    seq_len: int = 2400,
    concurrency: int = 8,
    timeout: float = 300.0,
    retries: int = 3,
    resume: bool = True,
    checkpoint_every: int = 1000,
    seqs_per_shard: int = 2500,
    target_tokens: int = 60_000_000,
    log_every: int = 50,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_jsonl = out_dir / "rollouts_dflash3.jsonl"
    completed: Dict[int, Dict[str, Any]] = {}

    if resume and cache_jsonl.is_file():
        with open(cache_jsonl, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    tid = int(rec["task_id"])
                    if rec.get("content") or rec.get("reasoning_content"):
                        completed[tid] = rec
                except Exception:
                    continue
        if completed:
            print(f"[Resume] Loaded {len(completed):,}/{len(tasks):,} rollouts from {cache_jsonl}", flush=True)
    elif cache_jsonl.is_file() and not resume:
        cache_jsonl.unlink()

    pending = [t for t in tasks if t.task_id not in completed]
    # Interleave buckets so periodic checkpoints have balanced domain mix!
    pending.sort(key=lambda t: (0 if t.split == "val" else 1, t.task_id % 64, t.bucket, t.task_id))

    if pending:
        print(
            f"[DFlash3-Gen] Running {len(pending):,} rollouts against {base_url} | "
            f"C={concurrency} | max_tokens={max_tokens} | seq_len={seq_len} | target={target_tokens:,} tok",
            flush=True,
        )
        lock = threading.Lock()
        t_start = time.perf_counter()
        done_now = 0
        failed_now = 0
        tok_est = sum(int(r.get("completion_tokens_srv", 0)) for r in completed.values())
        stop_early = False

        with open(cache_jsonl, "a", encoding="utf-8", buffering=256 * 1024) as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                in_flight: Dict[concurrent.futures.Future[Dict[str, Any]], DFlash3RolloutTask] = {}
                it = iter(pending)
                max_q = max(2, concurrency * 3)

                def refill() -> None:
                    while not stop_early and len(in_flight) < max_q:
                        try:
                            tk = next(it)
                        except StopIteration:
                            break
                        fut = pool.submit(
                            call_spark_chat_completion,
                            base_url,
                            model,
                            api_key,
                            tk,
                            max_tokens,
                            timeout,
                            retries,
                        )
                        in_flight[fut] = tk

                refill()
                while in_flight:
                    done_set, _ = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_set:
                        tk = in_flight.pop(fut)
                        try:
                            rec = fut.result()
                            with lock:
                                completed[tk.task_id] = rec
                                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                done_now += 1
                                ctok = int(rec.get("completion_tokens_srv", 0))
                                if ctok <= 0:
                                    ctok = max(1, (len(rec["content"]) + len(rec["reasoning_content"])) // 4)
                                tok_est += ctok
                                if target_tokens > 0 and tok_est >= target_tokens:
                                    stop_early = True
                                if done_now % log_every == 0 or done_now == len(pending) or stop_early:
                                    fout.flush()
                                    dt = max(1e-6, time.perf_counter() - t_start)
                                    tps = tok_est / dt
                                    print(
                                        f"  [{len(completed):6d}/{len(tasks)}] est_tok={tok_est:10,d} "
                                        f"| {tps:7.1f} tok/s | elapsed={dt / 60:5.1f}m | fail={failed_now}",
                                        flush=True,
                                    )
                                if checkpoint_every > 0 and (done_now % checkpoint_every == 0):
                                    fout.flush()
                                    build_and_write_shards(
                                        list(completed.values()),
                                        tokenizer=tokenizer,
                                        out_dir=out_dir,
                                        seq_len=seq_len,
                                        seqs_per_shard=seqs_per_shard,
                                    )
                        except Exception as exc:
                            with lock:
                                failed_now += 1
                                if failed_now <= 15 or failed_now % 50 == 0:
                                    print(f"  [WARN] task {tk.task_id} failed (#{failed_now}): {exc}", file=sys.stderr, flush=True)
                    refill()
                fout.flush()

    manifest = build_and_write_shards(
        list(completed.values()),
        tokenizer=tokenizer,
        out_dir=out_dir,
        seq_len=seq_len,
        seqs_per_shard=seqs_per_shard,
    )
    return manifest


# ============================================================================
# 7. Built-In Mock `spark.cu` HTTP Server & End-to-End Self-Test
# ============================================================================
class _MockSparkHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        if self.path == "/tokenize":
            text = str(body.get("prompt", ""))
            # Deterministic synthetic Tekken-like tokenization avoiding special IDs 0..63
            words = text.split()
            toks = [64 + (sum(ord(c) * (j + 1) for j, c in enumerate(w)) % 4000) for w in words]
            if not toks:
                toks = [100]
            self._send_json(200, {"tokens": toks, "count": len(toks), "max_model_len": 131072})
            return

        if self.path == "/v1/chat/completions":
            msgs = body.get("messages") or []
            user_txt = str(msgs[-1].get("content", "")) if msgs else ""
            effort = str(body.get("reasoning_effort", ""))
            temp = float(body.get("temperature", 0.0))
            seed_tag = abs(hash((user_txt[:40], temp))) % 997
            reasoning = (
                f"Analyzing constraints for case {seed_tag}: step 1 verify invariants, step 2 derive solution."
                if effort in ("low", "high", "max")
                else ""
            )
            content = (
                f"Solution {seed_tag}: "
                + " ".join(f"tok_{i}_{(seed_tag + i) % 53}" for i in range(48))
            )
            self._send_json(
                200,
                {
                    "id": f"cmpl-mock-{seed_tag}",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "reasoning_content": reasoning,
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": len(user_txt.split()), "completion_tokens": 64},
                },
            )
            return

        self._send_json(404, {"error": f"Unknown path {self.path}"})


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def run_self_test() -> Dict[str, Any]:
    """Run full stdlib C8 HTTP -> Tekken v15 mask -> DF3R0001 shard + resume self-test."""
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), _MockSparkHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        tasks = build_dflash3_tasks(num_rollouts=100, val_ratio=0.10, seed=42)
        # Verify exact domain mix
        b_counts: Dict[str, int] = {}
        for t in tasks:
            b_counts[t.bucket] = b_counts.get(t.bucket, 0) + 1
        assert b_counts == {
            "prose_think": 35,
            "code_agentic": 30,
            "structured_tools": 20,
            "math_logic": 10,
            "multilingual": 5,
        }, f"Unexpected domain mix: {b_counts}"

        n_greedy = sum(t.temperature == 0.0 for t in tasks)
        n_stoch = sum(0.7 <= t.temperature <= 1.0 for t in tasks)
        assert n_greedy == 50 and n_stoch == 50, f"Unexpected temp mix: greedy={n_greedy}, stoch={n_stoch}"

        with tempfile.TemporaryDirectory(prefix="df3_rollout_test_") as td:
            out_dir = Path(td)
            tok_client = SparkTokenizeClient(base_url=base_url)

            # First run: collect first 60 tasks
            m1 = run_rollout_collection(
                tasks=tasks[:60],
                base_url=base_url,
                model="nemochonk",
                api_key="",
                out_dir=out_dir,
                tokenizer=tok_client,
                max_tokens=128,
                seq_len=128,
                concurrency=8,
                resume=False,
                checkpoint_every=30,
                seqs_per_shard=16,
                target_tokens=0,
                log_every=30,
            )
            assert m1["total_train_tokens"] > 0

            # Second run: resume all 100 tasks (must skip 60 cached and finish remaining 40!)
            m2 = run_rollout_collection(
                tasks=tasks,
                base_url=base_url,
                model="nemochonk",
                api_key="",
                out_dir=out_dir,
                tokenizer=tok_client,
                max_tokens=128,
                seq_len=128,
                concurrency=8,
                resume=True,
                checkpoint_every=0,
                seqs_per_shard=16,
                target_tokens=0,
                log_every=20,
            )
            assert m2["total_train_tokens"] > m1["total_train_tokens"]
            assert len(m2["train_shards"]) >= 1

            # Read back every shard and verify [/INST] mask invariants & ZERO EOS padding
            for sh_info in m2["train_shards"] + m2["val_shards"]:
                t_seqs, m_seqs, hdr = read_df3r_shard(Path(sh_info["path"]))
                assert hdr["num_seqs"] == len(t_seqs)
                assert hdr["seq_len"] == 128
                for ts, ms in zip(t_seqs, m_seqs):
                    assert len(ts) == 128 and len(ms) == 128
                    assert sum(ms) > 0
                    # Check no consecutive EOS
                    for a, b in zip(ts, ts[1:]):
                        assert not (a == TOK_EOS and b == TOK_EOS), "Found consecutive EOS padding!"
                    # Check [/INST] has mask == 0 and token right after [/INST] has mask == 1
                    for j, tok_id in enumerate(ts):
                        if tok_id == TOK_EINST:
                            assert ms[j] == 0, "[/INST] must have mask == 0"
                            if j + 1 < len(ts):
                                assert ms[j + 1] == 1, "Token after [/INST] must have mask == 1"
                        if tok_id in (TOK_BOS, TOK_INST, TOK_MODEL_SETTINGS, TOK_EMODEL_SETTINGS):
                            assert ms[j] == 0, f"Prompt special token {tok_id} must have mask == 0"

        print(
            f"[SELF-TEST PASS] gen_dflash3_rollouts.py | 100 tasks (35/30/20/10/5, 50/50 T=0/stoch) | "
            f"train_toks={m2['total_train_tokens']:,}, val_toks={m2['total_val_tokens']:,}, "
            f"asst_ratio={m2['total_assistant_tokens'] / max(1, m2['total_train_tokens'] + m2['total_val_tokens']):.2%}",
            flush=True,
        )
        return m2
    finally:
        srv.shutdown()
        srv.server_close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Local $0 DGX Spark On-Policy Rollout Generator for DFlash3 v12")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8092", help="Local spark.cu server base URL")
    ap.add_argument("--model", type=str, default="nemochonk", help="Model ID passed to /v1/chat/completions")
    ap.add_argument("--api-key", type=str, default="", help="Optional Bearer API key")
    ap.add_argument("--out-dir", type=str, default="dflash3_rollouts_60m", help="Output directory for shards & cache")
    ap.add_argument("--num-rollouts", type=int, default=25000, help="Target number of fresh rollouts (default 25K)")
    ap.add_argument("--target-tokens", type=int, default=60_000_000, help="Stop early once estimated tokens reached (0=no cap)")
    ap.add_argument("--seq-len", type=int, default=2400, help="Packed sequence length per row (default 2400 -> 25K*2400=60M)")
    ap.add_argument("--max-tokens", type=int, default=2560, help="max_tokens per /v1/chat/completions request")
    ap.add_argument("--concurrency", type=int, default=8, help="ThreadPoolExecutor concurrency (default C8 for Spark)")
    ap.add_argument("--val-ratio", type=float, default=0.02, help="Stratified held-out validation fraction")
    ap.add_argument("--seqs-per-shard", type=int, default=2500, help="Packed sequences per resumable .bin shard")
    ap.add_argument("--checkpoint-every", type=int, default=1000, help="Rebuild .bin shards every N completed rollouts")
    ap.add_argument("--timeout", type=float, default=300.0, help="HTTP request timeout in seconds")
    ap.add_argument("--retries", type=int, default=3, help="HTTP retry attempts per request")
    ap.add_argument("--seed", type=int, default=20261229, help="Deterministic RNG seed")
    ap.add_argument("--resume", action="store_true", default=True, help="Resume from rollouts_dflash3.jsonl if present")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing rollout cache")
    ap.add_argument("--log-every", type=int, default=50, help="Progress log cadence")
    ap.add_argument("--self-test", action="store_true", help="Run offline mock-server end-to-end self-test")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0

    tasks = build_dflash3_tasks(num_rollouts=args.num_rollouts, val_ratio=args.val_ratio, seed=args.seed)
    tok_client = SparkTokenizeClient(base_url=args.base_url, api_key=args.api_key, timeout=60.0, retries=args.retries)
    manifest = run_rollout_collection(
        tasks=tasks,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        out_dir=Path(args.out_dir),
        tokenizer=tok_client,
        max_tokens=args.max_tokens,
        seq_len=args.seq_len,
        concurrency=args.concurrency,
        timeout=args.timeout,
        retries=args.retries,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        seqs_per_shard=args.seqs_per_shard,
        target_tokens=args.target_tokens,
        log_every=args.log_every,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
