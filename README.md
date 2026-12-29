# spark.cu

![spark.cu v11.0 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Standalone Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) written from scratch (`base_engine: null`) to saturate GB10's `273 GB/s` unified LPDDR5X bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

> **🏆 `spark.cu v11.0.3` (`v11-crown`) is `#1` Overall on SparkModelBench Ranked Protocol 5 (`SparkIndex 98.7` strict `--no-global-sam` · `144.0 tok/s` everyday C1)** for `NemoChonk-Nano-95B-A7B-Preview` on 1× DGX Spark — beating **both** `SparkChonk 0.8.0` (`98.6` Legacy / `97.0` Protocol 5) and setting **new 1× Spark board records** in **Staggered C4 (`14.46s`, `0.04s` gap)** and **Concurrency (`244.3` C4 / `362.5` C8 strict; `394.0` C8 default)**, with **`12/12` Quality**, **`24/24` Needles (`59.4s`)**, **`20/20` Fidelity (`lossy: null`)**, and **`6/6` Capabilities** — with **zero extra weight files and zero custom env vars**.

---

## Official SparkModelBench Ranked Protocol 5 Scoreboard (1× DGX Spark, TP=1)

Verified uninterrupted single-session 7-lane + 6-capability run on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (strict `--no-global-sam`, [v11.0 release](https://github.com/andginja/spark.cu/releases/tag/v11.0), exact binary commit `b0a7b3c4ab8e62fc216ce97196ca6ce688417eed`):

| Engine (1× DGX Spark, TP=1) | Protocol | SparkIndex | Quality | Fidelity (Short / 32K NLL · Needles) | Staggered C4 (Wall / Gap) | Concurrency (C1 / C4 / C8) | Cold Prefill (8K / 32K / 128K) | Decode (Code / Prose / Struct) |
|---|---|---:|---:|---|---|---|---|---|
| **`spark.cu v11.0` (`v11-crown`)** | **P5 (`--no-global-sam`)** | **`98.7`** (`98.73`) | **`12/12`** (`25.0`) | **`1.4596 / 0.6567` (`lossy: null`) · `24/24` (`59.4s`)** | **`14.46s` / `0.04s`** (`20.0`) | **`106.7 / 244.3 / 362.5`** (`8.0`) | **`10,146 / 11,171 / 10,397`** (`14.7`) | **`117.5`** / `91.4` / `232.9` (`11.1`) |
| `SparkChonk 0.8.0` (Spark) | Legacy | `98.6` (`98.57`) | `12/12` (`25.0`) | `lossy: null` · `24/24` | `15.2s` (`19.3`) | `— / — / 330.9` (`7.3`) | `— / 11,646 / —` (`15.0`) | `110.3` / **`114.4`** / **`252.7`** (`12.0`) |
| `SparkChonk 0.8.0` (P5) | P5 | `97.0` (`97.00`) | `12/12` (`25.0`) | `1.4609 / 0.6568` · `24/24` (`90.5s`) | `15.23s` / `0.51s` (`19.3`) | `86.8 / 217.8 / 324.2` (`7.1`) | `— / 11,620 / 10,527` (`15.0`) | `105.1` / `89.1` / `237.0` (`10.6`) |
| `SparkChonk 0.7.0` (Spark) | Legacy | `96.6` (`96.59`) | `12/12` | `lossy: null` · `24/24` | — (`18.6`) | `— / — / 330.4` (`7.3`) | `— / 9,839 / —` (`13.7`) | `112.4` / `113.1` / `252.5` (`12.0`) |
| `Sparkles v3.23.0` | P5 | `93.3` (`93.25`) | `12/12` | `lossy: null` · `24/24` | — (`18.3`) | `— / — / 318.5` (`7.0`) | `— / 8,866 / —` (`13.0`) | `101.8` / `113.5` / `157.9` (`10.0`) |

- **Capabilities (`6/6` PASS):** `text`, `chat`, `tools`, `reasoning`, `context` (`1,048,576` tokens), `vision` (native FP8 Pixtral).
- **Warm Prefix-Cache Replay:** `0.006s` @ 8K · `0.008s` @ 32K (`367×`) · `0.012s` @ 64K · `0.015s` @ 131K · **`0.027s` @ 262K** (`9.6M tok/s`).
- **Exact `v11.0` Certified Provenance:** Commit `b0a7b3c4ab8e62fc216ce97196ca6ce688417eed` · CUDA 13.0 ARM64 binary SHA-256 `803523dfbac88e74094e3aa9935118ac5a5e07443d86d11458ee6c5b9f39ddba` (`0` compiler warnings, `0` Blackwell odd-UR descriptors).

### Everyday Serving Speed & 3-Tier `v11.0` Matrix (Default Production Mode, Global SAM Enabled)

With default cross-request Suffix Automaton (`SAM`) enabled (what real single-user & coding-agent workloads run):

| `v11.0` Preset (`b0a7b3c`) | Extra Files | Tech2Wild C1 Median | T2W Coding / HTML / Math / Format | Tech2Wild C4 Agg | P5 Decode (Code / Prose / Struct) | P5 C8 Agg | Cold Prefill (32K / 128K) | Quality / Fidelity (`lossy`) | GSM8K-50 |
|---|---:|---:|---|---:|---|---:|---|---|---:|
| **`v11-crown`** *(Recommended Default)* | **`0 B`** | **`144.0 tok/s`** | `139.0 / 166.1 / 159.9 / 161.0` | **`280.3 tok/s`** | **`121.6 / 98.7 / 285.5`** (`302.2` peak) | **`394.0 tok/s`** | `11,151 / 10,390` | **`12/12` · `null`** | **`49/50 (98%)`** |
| **`v11-turbo`** *(NonMoE FITQ)* | `1.15 GiB` | `135.5 tok/s` | **`147.9`** / `144.7` / **`172.8 / 170.3`** | `268.2 tok/s` | `118.1 / 98.5 / 279.5` (`298.2` peak) | `391.3 tok/s` | **`11,153 / 10,460`** | **`12/12` · `null`** | `48/50 (96%)` |
| **`v11-lossless`** *(Exact `k=10`, 0-ULP LM)* | **`0 B`** | `128.5 tok/s` | `130.5 / 138.0 / 133.9 / 167.8` | `253.7 tok/s` | `108.3 / 82.5 / 242.5` (`296.2` peak) | `352.4 tok/s` | `10,968 / 10,271` | **`12/12` · `null`** | **`49/50 (98%)`** |

*(For reference, on the exact same Tech2Wild 10-category mix: Stock vLLM runs `29.0 tok/s`, Mia vLLM WIP `56.0 tok/s`, TensorFold `61.2 tok/s`, Tech2Wild E32 `71.9 tok/s` C1 / `126.0 tok/s` C4.)*

---

## Quickstart (3 Commands to Run the `#1` Protocol 5 Setup on 1× DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Arch target:** Defaults to `ARCH=sm_121a` (NVIDIA DGX Spark GB10, native Blackwell `W4A4` Tensor Cores). For RTX 50 / RTX PRO 6000 Blackwell (`sm_120a`), pass `make -j ARCH=sm_120a`.

### 2. Download Model + Drafters (Recommended `v11-crown` Setup · `0 B` Extra Quant Files)

`spark.cu` is a single standalone engine that natively runs both **DFlash2** (`1.1 GB` parallel block-diffusion drafter) and **3-Tap EAGLE-3** (`209 MB` sequential drafter) inside our own CUDA 13 kernels, dynamically morphing between them token-by-token with exact target verification:

```bash
# Official Mistral 5 Nano 95B-A7B checkpoint
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview

# Public DFlash2 block drafter (recommended for Stock NemoChonk-Nano)
hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 \
  --local-dir ./models/NemoChonk-Nano-95B-A7B-DFlash2

# Public 100K-trace 3-Tap EAGLE-3 drafter
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v10_crown.safetensors --local-dir ./models
```

### 3. Launch

```bash
./scripts/launch.sh
```

Out of the box (`.env.example`), `./scripts/launch.sh` launches **`v11-crown`** with **DFlash2 (`B=16`) + 3-Tap EAGLE-3**, **1M context (`--max-seq 1048576`)**, **2M paged FP8 KV pool (`11.6 GiB`)**, **`--max-batch 8 --batch-mtp 8`**, and **FP8 Pixtral Vision** on port `8080`.

> **Long Context (`>64K` up to `1M`) — Runtime Flags, No Rebuild Required:**
> Context length and KV pool capacity are **pure runtime flags** — you never need to recompile `spark-cu` for `>64K` jobs. Either set `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` in `.env` (used by `./scripts/launch.sh`, which defaults to `1048576` / `2097152`) or pass `--max-seq 1048576 --kv-tokens 2097152` directly to `./build/spark-cu --serve` (direct `--serve` defaults to `--max-seq 131072` when omitted).

> **Important — Fine-tunes & Uncensored Checkpoints (e.g., `Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`):**
> `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` was distilled on the **Stock** checkpoint's hidden states. When serving a fine-tune like `Blackfrost-Derisked`, leave `DFLASH_DIR=` empty in `.env` so `spark.cu` uses **3-Tap EAGLE-3 + SAM** (`~100–115 tok/s` thinking / `130+ tok/s` direct `:fast`, plus full `11.2K tok/s` prefill and `360+ tok/s` concurrency).

---

## Presets & Configuration (`.env`)

Copy `.env.example` to `.env` (gitignored) to customize paths or flags. Precedence: exported shell env > `SPARK_ENV_FILE` > `.env.local` > `.env` > `.env.example` > built-in defaults.

| Preset | What It Runs | Extra Files | Best For |
|---|---|---:|---|
| **`v11-crown`** *(Default)* | Native MXFP4 + Bit-Plane W1 (`c=0.45`) + Adaptive Routing (`k_min=6`) + `relu2_tau=0.05` + Hybrid DFlash2 (`B=16`, JSON hint) / EAGLE-3 | **`0 B`** | **Recommended daily driver & `#1` Protocol 5 (`98.7` strict / `144.0 tok/s` C1, `12/12` Quality, `20/20` `lossy: null`)** |
| **`v11-lossless`** | Strict exact `k=10` Native MXFP4 + 0-ULP `AffQ4Cert` LM Head + `relu2_tau=0.0` + Hybrid DFlash2/EAGLE-3 | **`0 B`** | Strict exact `k=10` routing (`12/12` Quality, `49/50` GSM8K, `352 tok/s` C8) |
| **`v11-turbo`** | Non-MoE Hessian-FITQ (`1.15 GiB`) + **100% Native MXFP4 MoE** + Adaptive Routing (`k_min=6`) + `relu2_tau=0.0` | `1.15 GiB` | Peak Math (`172.8`), Coding (`147.9`), & 128K/256K Prefill (`FITQ_EORA_FILE=...`) — keeps **`12/12` Quality & `20/20` `lossy: null`** (unlike legacy `v10-turbo`, MoE weights stay 100% native MXFP4) |
| `v10-crown` / `v10-lossless` / `v10-exact` | Legacy `v10.7` presets preserved for A/B comparison & exact-math reference | `0 B` | Reference debugging / exact-math verification |

> **`v11-crown` vs `v11-turbo`:** Both pass **`12/12` Quality** and **`20/20` Fidelity (`lossy: null`)** on SparkModelBench Protocol 5. Unlike legacy `v10-turbo` (which quantized MoE W1 with a 10.31 GiB QTIP file), **`v11-turbo`** applies only a `1.15 GiB` Non-MoE Hessian-FITQ patch while leaving all 512-expert MoE layers in 100% native MXFP4 — trading ~8 tok/s on mixed prose for higher peak Math/Coding/long-prefill speeds.

| Key `.env` Variable | Default | Meaning |
|---|---|---|
| `SPARK_PROFILE` / `SPARK_PORT` / `SPARK_HOST` | `v11-crown` / `8080` / `0.0.0.0` | Preset, bind port, bind host |
| `MODEL_DIR` / `DFLASH_DIR` / `EAGLE3_FILE` | `./models/...` | Base model, DFlash2 dir (clear for fine-tunes), EAGLE-3 file |
| `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `8` / `8` | Tuned CUDA graph batch size & batched MTP |
| `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` | `1048576` / `2097152` | Runtime 1M max sequence length & 2M FP8 KV pool (`11.6 GiB`) — no rebuild required |
| `SPARK_NO_THINK_GUARD` | `0` | Set `1` (`--no-think-guard`) to disable Think-Guard globally (see [Think-Guard & Idle-GPU Reliability](#think-guard--idle-gpu-reliability-v1103)) |
| `SPARK_NO_GLOBAL_SAM` | `0` | Set `1` (`--no-global-sam`) for strict isolated benchmarks |
| `SPARK_BITPLANE_INPLACE` | `0` | Set `1` for lower VRAM (`~55 GiB` instead of `~77 GiB`) |
| `SPARK_NO_VISION` / `SPARK_EXTRA_FLAGS` | `0` / *(empty)* | Disable Pixtral Vision / pass extra CLI flags verbatim |
| `SPARK_METRICS_NAMESPACE` | `spark_cu` | Prometheus prefix for spark-specific metrics (matches the direct binary default) — see [Observability — `/metrics`](#observability--metrics) |
| `SPARK_SAM_MIN_MATCH` / `SPARK_SAM_MIN_DRAFT` | `8` / `6` | Minimum SAM match/draft lengths during EAGLE/MTP decode |
| `SPARK_SAM_GLOBAL_MIN_MATCH` | `8` | Separate minimum match length for the global SAM |
| `SPARK_HYBRID_START_DFLASH` | `0` | Set `1` to start hybrid DFlash2/EAGLE decode in DFlash mode instead of EAGLE-first |
| `SPARK_HYBRID_PROMOTE_MIN_ACC` / `SPARK_HYBRID_PROMOTE_STREAK` | `8` / `2` | Promote DFlash after consecutive rounds accepting at least this many tokens |
| `SPARK_HYBRID_PROBE_SUM` | `2` | 3-round DFlash probe: demote when cumulative accepted tokens are at or below this |
| `SPARK_MX_CHUNK_M` | `0` | Opt-in: chunk wide MXFP8 prefill GEMMs to this many rows (rounded down to a multiple of 16; `<16` disables); off by default |
| `SPARK_V11_TREE_DFLASH` | `0` | Legacy 3-branch Tree-DFlash2 off by default (`1` enables); `SPARK_V11_TREE_STRUCT_BYPASS_EMA` default `6.0` |
| `SPARK_V11_DFLASH_ROUTER` / `SPARK_V11_DFLASH_FAST` | `1` / `1` | Unified `{8,12,16}` dual-drafter router / FastNV4 DFlash decode path |
| `SPARK_V11_DFLASH_FUSED_NV4` / `SPARK_V11_DFLASH_GRAPH_INGEST` | `1` / `1` | Fused NV4 DFlash / graphed tap ingest (empty env values keep defaults) |
| `SPARK_V11_DOSA_DPOS` / `SPARK_V11_DOSA_SUPERBOX` / `SPARK_V11_DOSA_MIN_SEQ` | `1` / `1` / `8192` | DoSA++ runtime gates (long-context threshold in tokens) |
| `SPARK_PREFILL_PREALLOC_CAP` / `SPARK_SKIP_PREFILL_WARMUP` | *(auto)* / `0` | Prefill scratch preallocation cap / skip load-time prefill warmup |
| `SPARK_V11_PF_*` | *(preset)* | v11 prefill A/B toggles (Split-2 GDP, DSA MQA MXFP8, W2 T128 TMA, exact tap skip, dual-stream, `WHT16_SHW2/GDPWO` ...; empty string means default) |

### Recommended `.env` Configurations (KV Headroom)

The FP8 KV pool uses `~5.8 KiB/token` (`~11.6 GiB` per 2M tokens) and also holds prefix snapshots. Keep `SPARK_KV_TOKENS` above `SPARK_MAX_BATCH * SPARK_MAX_SEQ` for your expected full-length workload; otherwise startup logs warn that few full-length chats fit, and long bursts can evict snapshots or exhaust the pool.

| Workload | `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `SPARK_MAX_SEQ` | `SPARK_KV_TOKENS` | Full-length slots | KV VRAM |
|---|---:|---:|---:|---:|---:|
| Single user / manual long-context | 2 / 2 | 1,048,576 | 3,145,728 | 3 | ~17.4 GiB |
| Balanced 4-way | 4 / 4 | 1,048,576 | 6,291,456 | 6 | ~34.8 GiB |
| 8-way 512K | 8 / 8 | 524,288 | 5,242,880 | 10 | ~29.0 GiB |
| 8-way 256K | 8 / 8 | 262,144 | 3,145,728 | 12 | ~17.4 GiB |

Start with the row matching your expected concurrent long-context workload; lower `SPARK_MAX_BATCH` or `SPARK_MAX_SEQ` if unified memory is tight, or set `SPARK_BITPLANE_INPLACE=1` to free VRAM.

---

## Think-Guard & Idle-GPU Reliability (`v11.0.3`)

### Think-Guard Effort Budgets (Long-Horizon Reasoning Ready)

Think-Guard applies a soft-landing `[/THINK]` logit-bias schedule (`50% -> +2.0`, `75% -> +6.0`, `92% -> +14.0`, hard close at `100%`) plus repetition-loop protection (automatically disabled inside `[TOOL_CALLS]` JSON arguments):

| `reasoning_effort` | Default Thinking Budget | Notes |
|---|---:|---|
| `none` / `off` / `disabled` | `0` | Immediate `[THINK]` close (direct answer) |
| `minimal` | `768` | Fast lightweight reasoning |
| `low` | `1,536` | Short reasoning |
| `medium` | `3,072` | Balanced reasoning |
| `high` *(default when unspecified)* | `8,192` | Standard deep reasoning |
| `xhigh` | `16,384` | Long multi-step coding & analysis |
| `max` | `32,768` | Extended 20K–60K+ reasoning jobs |

- **Automatic Answer Headroom:** Budgets are capped at `floor(0.75 * max_tokens)` so small `max_tokens` requests always retain at least `25%` room for the final visible answer.
- **Per-Request Override:** Pass Anthropic `thinking: {"type": "enabled", "budget_tokens": N}` or OpenAI `thinking_budget: N` (top-level, `sampling_params`, or `extra_body`) to override the budget per request.
- **Global Disable:** Pass `--no-think-guard` (or `SPARK_NO_THINK_GUARD=1` in `.env`) to disable Think-Guard completely.

### Idle-GPU Client Disconnect Cancellation

All generation endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/completions` — both `stream: true` and `stream: false`, as well as `/v1/completions` prompt logprobs) continuously monitor client TCP socket liveness (`POLLRDHUP` / `POLLHUP` / `POLLERR` + non-blocking `MSG_PEEK` EOF detection) while queued, during chunked prefill, while buffering tool calls/UTF-8, and during decode:

- If a client cancels, times out, or drops its TCP connection, `RequestHandle::cancel()` triggers within `<= 100 ms`, immediately aborting remaining prefill chunks or decode steps, freeing the GPU slot (`free_slot`), and returning `ContinuousBatchScheduler` directly to idle `condition_variable::wait()` with **0% GPU utilization** and idle power draw.

---

## Observability — `/metrics`

The server exposes Prometheus metrics at `GET /metrics` (default, `text/plain; version=0.0.4`) and the same counters/gauges as JSON at `GET /metrics?format=json` (or with `Accept: application/json`):

```bash
curl http://127.0.0.1:8080/metrics
curl 'http://127.0.0.1:8080/metrics?format=json'
```

`vllm:*` histograms (`time_to_first_token_seconds`, `e2e_request_latency_seconds`, `request_queue_time_seconds`, `request_decode_time_seconds`, `request_prompt_tokens`, `request_generation_tokens`), `request_success`, and `kv_cache_usage_perc` use the served `model_name` label, as does the per-request prefill histogram under `<ns>_request_prefill_time_seconds`. The unlabelled SparkDash metrics `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:prompt_tokens_total`, `vllm:prompt_tokens_cached_total`, `vllm:request_prefill_kv_computed_tokens_sum`, `vllm:generation_tokens_total`, and `vllm:spec_decode_draft_acceptance_rate` are emitted bare only (single form, so `sum()` queries don't double-count). The upstream unlabelled `vllm:request_prefill_time_seconds` `summary` (`_count`/`_sum` from live timed prefills) is kept under its own name; the completed-request prefill histogram lives under `<ns>_request_prefill_time_seconds`, so each family has a single `# TYPE`. TTFT and e2e histograms only count successful requests, so their `_count` values stay paired on errors. Spark-specific gauges/counters (requests, scheduler slots, MTP, KV pool, throughput) use the configurable namespace prefix below.

The namespace is set with `--metrics-namespace <name>` (or `SPARK_METRICS_NAMESPACE` in `.env` / `launch.sh`, default `spark_cu`); it prefixes only spark-specific metrics (`<name>_requests_total`, `<name>_scheduler_active_slots`, …), never `vllm:*`. Names are sanitized: characters other than `[A-Za-z0-9_:]` become `_`, trailing `_` are stripped, and an empty or leading-digit name falls back to `spark_cu` (the default). When the namespace is `vllm`, the five `vllm:*` aliases that report the same values as `vllm_*` spark metrics (`num_requests_running`, `num_requests_waiting`, `prompt_tokens_total`, `generation_tokens_total`, `spec_decode_draft_acceptance_rate`) and the legacy bare `kv_pool_used_tokens` / `chonk_uptime_seconds` aliases are hidden, so each value has one name; `vllm:*` histograms, `request_success`, and `kv_cache_usage_perc` are always emitted.

### Metric mapping

The values below come from the `MetricsSnapshot` returned by `metrics_snapshot()` in `src/http_server.cpp`. `<ns>` is the configured metrics namespace (`spark_cu` by default). Names in the same row report the same value, subject to the namespace rules above. Histograms are listed by their base name; each exports `_bucket`, `_sum`, and `_count` series.

| Metric | Source |
|---|---|
| `<ns>_active_requests` | `m.active_requests` |
| `<ns>_waiting_requests`, `vllm:num_requests_waiting` | `m.waiting_requests` |
| `<ns>_requests_total` | `m.total_requests` |
| `<ns>_prompt_tokens_total`, `vllm:prompt_tokens_total` | `m.total_prompt_tokens` |
| `vllm:prompt_tokens_cached_total`, `<ns>_cached_prefix_tokens_total` | `m.total_cached_prefix_tokens` |
| `vllm:request_prefill_time_seconds_count` | `m.timed_prefills` |
| `vllm:request_prefill_time_seconds_sum` | `m.total_prefill_ms / 1000.0` |
| `vllm:request_prefill_kv_computed_tokens_sum` | `m.computed_prefill_tokens` |
| `<ns>_completion_tokens_total`, `vllm:generation_tokens_total` | `m.total_completion_tokens` |
| `<ns>_decode_tokens_per_second` | `m.last_decode_tok_s` |
| `<ns>_avg_decode_tokens_per_second` | `m.avg_decode_tok_s` |
| `<ns>_prefill_tokens_per_second` | `m.last_prefill_tok_s` |
| `<ns>_avg_prefill_tokens_per_second` | `m.avg_prefill_tok_s` |
| `<ns>_mtp_acceptance_rate`, `vllm:spec_decode_draft_acceptance_rate` | `m.mtp_acceptance_rate` |
| `<ns>_mtp_accepted_total` | `m.total_mtp_accepted` |
| `<ns>_mtp_proposed_total` | `m.total_mtp_proposed` |
| `<ns>_kv_pool_used_tokens`, `kv_pool_used_tokens` | `m.kv_pool_used_tokens` |
| `<ns>_kv_pool_total_tokens` | `m.kv_pool_total_tokens` |
| `<ns>_prefix_cache_entries` | `m.prefix_cache_entries` |
| `<ns>_uptime_seconds`, `chonk_uptime_seconds` | `m.uptime_seconds` |
| `<ns>_prompt_seconds_total` | `m.total_prefill_seconds` |
| `<ns>_generation_seconds_total` | `m.total_decode_seconds` |
| `<ns>_request_success_total`, `vllm:request_success` | `m.request_success_total` |
| `<ns>_scheduler_active_slots` | `m.scheduler.active_slots` |
| `<ns>_scheduler_prefilling_slots` | `m.scheduler.prefilling_slots` |
| `vllm:num_requests_running` | `m.scheduler.active_slots + m.scheduler.prefilling_slots` with a scheduler, otherwise `m.active_requests` |
| `<ns>_scheduler_total_completed` | `m.scheduler.total_completed` |
| `<ns>_scheduler_total_failed` | `m.scheduler.total_failed` |
| `<ns>_scheduler_total_cancelled` | `m.scheduler.total_cancelled` |
| `<ns>_scheduler_total_admitted` | `m.scheduler.total_admitted` |
| `<ns>_scheduler_total_batch_steps` | `m.scheduler.total_batch_steps` |
| `<ns>_scheduler_max_concurrent_batch` | `m.scheduler.max_concurrent_batch_observed` |
| `vllm:kv_cache_usage_perc` | `m.kv_pool_used_tokens / m.kv_pool_total_tokens`; 0 if the denominator is 0 |
| `<ns>_prefix_cache_hit_rate` | `m.total_cached_prefix_tokens / m.total_prompt_tokens`; 0 if the denominator is 0 |
| `<ns>_requests_by_finish_reason` | `m.finish_reason_counts` |
| `vllm:time_to_first_token_seconds` | `m.ttft_seconds` |
| `vllm:e2e_request_latency_seconds` | `m.e2e_seconds` |
| `vllm:request_queue_time_seconds` | `m.queue_seconds` |
| `<ns>_request_prefill_time_seconds` | `m.prefill_seconds` |
| `vllm:request_decode_time_seconds` | `m.decode_seconds` |
| `vllm:request_prompt_tokens` | `m.request_prompt_tokens` |
| `vllm:request_generation_tokens` | `m.request_generation_tokens` |


Per-request stderr logging is opt-in only (off by default, to keep the request hot path clean): set `SPARK_REQUEST_LOG=1` to print one `[spark.cu] req …` line per request.

## Core Engineering Breakthroughs (`v10.0` -> `v11.0`)

1. **Zero-Cold-Start UMA-Safe Prefill Runtime (`v11.0`, `src/model.cu`, `src/kernels_pdl_gdp_v8.cuh`, `src/prefill_mxfp8.cuh`, `src/prefill_nvfp4.cuh`)**
   - Reserves the growable prefill virtual pool at load (`prefill_reallocs=0`, without blindly touching unused buffers so `1M`-context probes retain `24–28 GiB` UMA headroom), prewarms the GDP WY ring + `T=2304` prefill cubins/56 MoE TMA descriptors, batches VMM KV commits, pre-allocates 4 prefix slots, and adds multi-bucket cuBLASLt adoption — jumping cold 32K prefill from `10,474 -> 11,171 tok/s` (`+697 tok/s`) and 8K Run 1 to `10,146 tok/s` at **`0.0000` NLL cost**.
2. **Adaptive Hybrid DFlash2 (`B=16`) + 3-Tap EAGLE-3 + Split-Threshold SAM (`v11.0`, `src/main.cpp`, `src/mtp_adaptive.hpp`, `src/suffix_automaton.hpp`)**
   - Content-aware JSON sniffing after `[/THINK]` immediately promotes to linear `DFlash2 B=16` with a 3-round lenient probe and JSON-burst `B=16` pinning while preserving adaptive `{8,12,16}` on Code/Prose, paired with split-threshold SAM (`min_match=8 / min_draft=6`), zero-overhead tap staging (`0.004 ms`), and 100% preserved NoPE KV — pushing `v11-crown` to `144.0 tok/s` C1, `285.5 tok/s` Structured (`302.2` peak), and `362.5–394.0 tok/s` C8.
3. **Production CUDA Correctness & Hardening (`v11.0`, PRs #25, #26, #28, Issue #21)**
   - CTA-scope `__threadfence_block(); __syncwarp();` across all 3 MoE Split-K router kernels (`GATE_SK >= 2`), chunked Think-Guard `row_off` logit-bias alignment, safe chunked `ensure_scratch()` in `dflash_ingest_taps_on_stream`, and value-based env parsing across all runtime flags.
4. **L2-Resident `u8`-Rank DSA Indexer, 3-Stage FP8 Sparse-MQA & 0-ULP `AffQ4Cert` LM Head (`src/kernels_sm121_prefill.cuh`, `src/kernels_misc.cuh`)**
   - 4× L2-compacted DSA indexer + 16-copy SMEM histogram Top-2048 (`59.4s` for 24/24 needles up to 131K), 3-stage `cp.async.ca` 48×3-swizzled FP8 Sparse-MQA, and 0-ULP certified LM head for `v11-lossless`.
5. **Bijective MXFP4 Bit-Plane `W1` & Full Production Serving Stack (`src/kernels_bitplane_w1_v10.cuh`, `src/http_server.cpp`, `src/vision.cu`)**
   - Exploits ReLU²'s ~85% MoE sparsity (`-41.7%` W1 DRAM, `0 B` spills, `0` odd UR descriptors), paired with native CUDA 13 FP8 Pixtral Vision (`1.67 GiB`), OpenAI + Anthropic `/v1/messages`, `[TOOL_CALLS]`, Think-Guard, and `0.00 ms` in-flight prefix-cache snapshots (`6–27 ms` warm replay up to 262K).

---

## SparkDash metrics

With the continuous batching scheduler, `GET /metrics` exposes live token counters.
`vllm:generation_tokens_total` advances as the scheduler emits tokens, including
accepted speculative tokens. Divide its change by elapsed wall time for aggregate
decode tokens per second. The native `spark_cu_decode_tokens_per_second` gauge
still describes the last completed request.

When a prefill finishes, `vllm:prompt_tokens_total` includes the entire prompt and
`vllm:prompt_tokens_cached_total` counts its reused prefix. For prefill throughput,
divide the change in `vllm:request_prefill_kv_computed_tokens_sum` by the change in
`vllm:request_prefill_time_seconds_sum` when `vllm:request_prefill_time_seconds_count`
advances. These sums exclude untimed prefills. The native prefill gauges also
exclude cached tokens. Request usage in API responses is unchanged.

Run the CPU regression test with the model's tokenizer. It scrapes the HTTP
server between decode steps and checks the counters after the stream closes.

```bash
make test_scheduler
./build/test_scheduler /path/to/tekken.json --metrics-only
```

## Reproducing Benchmarks & Unit Tests

```bash
# 1. Host & CUDA unit tests (all pass with 0 warnings on GB10)
#    Non-tokenizer host tests: `make test_host` (skips tokenizer tests unless TEKKEN_JSON is set)
TEKKEN_JSON=/path/to/tekken.json make test_host
make test_scratch_policy && ./build/test_scratch_policy
make test_mtp_adaptive && ./build/test_mtp_adaptive
make test_v11_env_chunk && ./build/test_v11_env_chunk
make test_suffix_automaton && ./build/test_suffix_automaton
make test_prefix_plan && ./build/test_prefix_plan
make test_kv_headroom && ./build/test_kv_headroom
make test_router_bias_fix && ./build/test_router_bias_fix

# 2. Tech2Wild 10-Category & SparkDash C1..C32
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1,2,3,4
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1,4,8,16,32 --prefill-tokens 8192

# 3. 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080 --needle-tokens 35000
```

---

## Commercial Support, Sponsorships & Custom Model Bring-Up

Using `spark.cu` in production on DGX Spark or Blackwell clusters, or looking for Day-1 native SM121a/SM120a bring-up for new open-weight architectures, multi-Spark TP2/TP4 deployments, or hardware/lab sponsorships? Reach out via **[@andginja on X](https://x.com/andginja)** or open a GitHub issue.

---

## Credits & Acknowledgments

- **Community Contributors:** **[@WIVEB](https://github.com/WIVEB)** (PRs #25 & #26: DFlash scratch capacity/chunking, MoE Split-K router RAW fence, chunked Think-Guard `row_off`), **[@malvavisc0](https://github.com/malvavisc0)** (PR #28: adaptive DFlash2 JSON content hint, 3-round lenient probe, SAM split-threshold tuning, KV headroom docs & PR reviews), **[@zolotas4](https://github.com/zolotas4)** (Issue #21 deep 1M-context diagnostics), and **[@davidkinnes](https://github.com/davidkinnes)** (SparkDash live metrics).
- **Mistral AI** for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **`tlwu`** for training and releasing the public `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` block-diffusion drafter.
- **Enntity (`SparkModelBench` / `sparkgov`)** & **Alex Ellis (`RigMark` / `RigMark Quality`)** for the open Ranked Protocol 5 benchmark suite.
- **[@Tech2Wild](https://x.com/Tech2Wild)** and **[@MiaAI_lab](https://x.com/MiaAI_lab)** for pioneering DGX Spark benchmarks.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **EAGLE-3 / DFlash / HASS / QuIP# / QTIP / EoRA / FR-Spec / LExI** authors for foundational speculative decoding, quantization, and adaptive routing research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model and drafter weights remain subject to their respective upstream licenses.
