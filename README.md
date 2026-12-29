# spark.cu

## Guarded tool calls on v11.0.2

This branch builds on upstream tag `v11.0.2` at `9db54c0`.
Use `--preset v11-lossless` for the exact routing profile. The guarded
path uses the batched target candidates even at concurrency one.
It bypasses the solo DFlash2 path. The upstream performance figures
and precision claims for the unguarded path do not qualify this fork.
Omit all guard fields and restart with the previous binary to roll back.

## Optional unique keys for function arguments

This fork adds four request fields to the scheduled OpenAI
`POST /v1/chat/completions` endpoint. The feature defaults to off.
This example requires a single named function in `tool_choice` with an object parameter schema.

```json
{
  "unique_tool_keys": true,
  "tool_key_schema": true,
  "single_tool_call": true,
  "tool_key_vocabulary": ["items", "name", "count"],
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

The filter tracks decoded member names separately for each JSON object
and each tool call. Names can recur in sibling objects. Text, reasoning
and quoted values do not supply keys. A nonempty vocabulary lets the
filter reject a prefix as soon as no unused name can complete it.
Supply the union of **all** possible property names across the tools.
Omit the vocabulary for open maps. Without either name constraint a duplicate
becomes unambiguous only at its closing quote.

Set `tool_key_schema` for one function with an object-valued
`parameters` schema. The filter looks up the current object in this
schema and checks incremental JSON syntax, including matching
delimiters, literals, escapes and numbers. It recognizes explicit
closed objects, homogeneous arrays,
direct local references into `$defs` and nullable `anyOf` pairs.
An open or unsupported node uses the optional vocabulary or accepts
arbitrary unique names. Omit the vocabulary if any path needs open keys.

Set `single_tool_call` only with an explicitly named function and
`tool_key_schema`. An initial reasoning block can still run. The server
then constrains the response to the selected tool's token sequence
and ends it after one complete argument object. This option requires
EOS handling. The usage field `tool_envelope_changes` counts changes to
the call prefix and end marker separately from argument replacements.
If the model emits EOS while reasoning, the server ends that block
and starts the requested call. If generation runs out of tokens,
both streaming and buffered responses retain `finish_reason=length`.
A bare function name supplies no arguments. Discard partial calls.

The scheduler counts actual image tokens after vision encoding and
limits each request to its remaining context. A prompt that fills the
context fails before the first output token. Other slots can continue.

The scheduler checks the proposed tokens before emitting them. On a
veto the sampler masks invalid continuations in the same 512 target
candidates, then draws a replacement. Each candidate reads the current
key sets. Only the chosen token commits changes to the parser and key
sets. Greedy mode takes the best allowed
candidate. Later speculative tokens depend on the vetoed token and are
discarded. If the shortlist is exhausted, the filter can supply a
required colon or the next ASCII byte shared by every matching name
after a nonempty prefix. This includes the closing quote when the
name has no other completion. It never supplies a value. Otherwise
the engine recomputes the target output layer from the verified hidden
row and filters the full vocabulary before sampling. The image and
prompt stay in place. If no continuation is available, only that
request fails. The response or final usage chunk counts replacements
in `usage.tool_key_resamples` and full scans in `usage.tool_full_scans`.

The filter supports native Mistral tool calls. It excludes continuation
of partial assistant messages and the buffered legacy array format.
A token or time limit can still truncate a valid prefix. The filter
does not enforce types, required properties or the meaning of a field. An open map permits novel names.
Validate arguments and values in the client. A guarded request
uses the common batch path even when alone. This can affect speed and
sampling, including greedy candidate selection for a mixed batch.
To disable filtering, omit all four fields on subsequent requests.
Upstream benchmarks below describe the upstream version.

Build and run the checks with the model's tokenizer file.

```sh
make spark-cu
make build/unique_keys build/test_tool_key_schema build/test_tool_key_filter build/test_http_server build/test_scheduler
make build/test_json_prefix build/test_image_embed_cache
./build/test_json_prefix
./build/test_image_embed_cache
./build/unique_keys
./build/test_tool_key_schema
./build/test_tool_key_filter
./build/test_http_server "$MODEL_DIR/tekken.json"
./build/test_scheduler "$MODEL_DIR/tekken.json"
```

## Image reuse

Set `SPARK_IMAGE_CACHE_MIB` to a positive integer before starting the
server to cache image embeddings within a single vision backend. The
default is zero. Set a limit that leaves room for active prompts and KV
storage. Only identical data URIs match. Crops, rotations and changes
in encoding create separate entries. The cache holds the input and
embedding in memory until eviction or server exit. Use an isolated
backend when users must not share a cache. Restart with the setting
unset to clear it and disable reuse.

The server logs cumulative hits, misses and accounted bytes for eligible
lookups. Prompts served entirely from restored KV state skip the lookup.
A single contiguous image range can use the original embedding buffer
directly, even with the cache disabled.

This branch also sizes the image position buffer to the configured
sequence length. Image positions must fit in the current prefill.

![spark.cu v11.0 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Standalone Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) written from scratch (`base_engine: null`) to saturate GB10's `273 GB/s` unified LPDDR5X bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

> **🏆 `spark.cu v11.0` (`v11-crown`) is `#1` Overall on SparkModelBench Ranked Protocol 5 (`SparkIndex 98.7` strict `--no-global-sam` · `144.0 tok/s` everyday C1)** for `NemoChonk-Nano-95B-A7B-Preview` on 1× DGX Spark — beating **both** `SparkChonk 0.8.0` (`98.6` Legacy / `97.0` Protocol 5) and setting **new 1× Spark board records** in **Staggered C4 (`14.46s`, `0.04s` gap)** and **Concurrency (`244.3` C4 / `362.5` C8 strict; `394.0` C8 default)**, with **`12/12` Quality**, **`24/24` Needles (`59.4s`)**, **`20/20` Fidelity (`lossy: null`)**, and **`6/6` Capabilities** — with **zero extra weight files and zero custom env vars**.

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

> **Important — Fine-tunes & Uncensored Checkpoints (e.g., `Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`):**
> `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` was distilled on the **Stock** checkpoint's hidden states. When serving a fine-tune like `Blackfrost-Derisked`, leave `DFLASH_DIR=` empty in `.env` so `spark.cu` uses **3-Tap EAGLE-3 + SAM** (`~100–115 tok/s` thinking / `130+ tok/s` direct `:fast`, plus full `11.2K tok/s` prefill and `360+ tok/s` concurrency).

---

## Presets & Configuration (`.env`)

Copy `.env.example` to `.env` (gitignored) to customize paths or flags. Precedence: exported shell env > `SPARK_ENV_FILE` > `.env.local` > `.env` > `.env.example` > built-in defaults.

| Preset | What It Runs | Extra Files | Best For |
|---|---|---:|---|
| **`v11-crown`** *(Default)* | Native MXFP4 + Bit-Plane W1 (`c=0.45`) + Adaptive Routing (`k_min=6`) + `relu2_tau=0.05` + Hybrid DFlash2 (`B=16`, JSON hint) / EAGLE-3 | **`0 B`** | **Recommended daily driver & `#1` Protocol 5 (`98.7` strict / `144.0 tok/s` C1)** |
| **`v11-lossless`** | Strict exact `k=10` Native MXFP4 + 0-ULP `AffQ4Cert` LM Head + `relu2_tau=0.0` + Hybrid DFlash2/EAGLE-3 | **`0 B`** | Strict exact `k=10` routing (`12/12` Quality, `49/50` GSM8K, `352 tok/s` C8) |
| **`v11-turbo`** | NonMoE Hessian-FITQ (`1.15 GiB`) + Native MXFP4 MoE + Adaptive Routing (`k_min=6`) + `relu2_tau=0.0` | `1.15 GiB` | Peak Math (`172.8`), Coding (`147.9`), & 128K/256K Prefill (`FITQ_EORA_FILE=...`) |
| `v10-crown` / `v10-lossless` / `v10-exact` | Legacy `v10.7` presets preserved for A/B comparison & exact-math reference | `0 B` | Reference debugging / exact-math verification |

| Key `.env` Variable | Default | Meaning |
|---|---|---|
| `SPARK_PROFILE` / `SPARK_PORT` / `SPARK_HOST` | `v11-crown` / `8080` / `0.0.0.0` | Preset, bind port, bind host |
| `MODEL_DIR` / `DFLASH_DIR` / `EAGLE3_FILE` | `./models/...` | Base model, DFlash2 dir (clear for fine-tunes), EAGLE-3 file |
| `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `8` / `8` | Tuned CUDA graph batch size & batched MTP |
| `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` | `1048576` / `2097152` | 1M max sequence length, 2M FP8 KV pool (`11.6 GiB`) |
| `SPARK_NO_GLOBAL_SAM` | `0` | Set `1` (`--no-global-sam`) for strict isolated benchmarks |
| `SPARK_BITPLANE_INPLACE` | `0` | Set `1` for lower VRAM (`~55 GiB` instead of `~77 GiB`) |
| `SPARK_NO_VISION` / `SPARK_EXTRA_FLAGS` | `0` / *(empty)* | Disable Pixtral Vision / pass extra CLI flags verbatim |
| `SPARK_SAM_MIN_MATCH` / `SPARK_SAM_MIN_DRAFT` | `8` / `6` | Minimum SAM match/draft lengths during EAGLE/MTP decode |
| `SPARK_SAM_GLOBAL_MIN_MATCH` | `8` | Separate minimum match length for the global SAM |
| `SPARK_HYBRID_START_DFLASH` | `0` | Set `1` to start hybrid DFlash2/EAGLE decode in DFlash mode instead of EAGLE-first |
| `SPARK_HYBRID_PROMOTE_MIN_ACC` / `SPARK_HYBRID_PROMOTE_STREAK` | `8` / `2` | Promote DFlash after consecutive rounds accepting at least this many tokens |
| `SPARK_HYBRID_PROBE_SUM` | `2` | 3-round DFlash probe: demote when cumulative accepted tokens are at or below this |
| `SPARK_MX_CHUNK_M` | `0` | Opt-in: chunk wide MXFP8 prefill GEMMs to this many rows (default `0` = off) |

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
make test_scratch_policy && ./build/test_scratch_policy
make test_mtp_adaptive && ./build/test_mtp_adaptive
make test_suffix_automaton && ./build/test_suffix_automaton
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
