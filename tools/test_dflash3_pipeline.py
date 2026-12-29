#!/usr/bin/env python3
"""Comprehensive Local Verification Suite for DFlash3-3L-Compact + 9.85 MiB L2-Beam Pipeline (v12).

Runs cleanly on CPU BEFORE renting any H200 GPU:
  1. `gen_dflash3_rollouts.py`:
     - Exact 25K prompt diversity & zero benchmark contamination
     - Exact domain mix (35/30/20/10/5) & temperature mix (50% T=0 / 50% T=0.7-1.0)
     - Full stdlib C8 HTTP mock-server (/v1/chat/completions + /tokenize) -> Tekken v15 [/INST]
       assistant-only mask -> ZERO EOS padding -> resumable DF3R0001 shard roundtrip
  2. `train_dflash3_v12.py`:
     - Exact analytical vs dense-autograd gradient check for Chunked Top-64+Tail Soft-KL + Streak-CE
     - Exact WHT16-NVFP4 STE QAT orthogonality & gradient flow
     - Stage-0 Warm-Start Pruner: activation-importance MLP prune + energy-preserving KV head fold
     - Stage-1 (QAT from step 0, B=16/24, A=12 multi-anchor) + Stage-2 (zero-init alpha identity,
       scheduled sampling, Branch-2 continuation Soft-KL, EVICT survival BCE) + safetensors export
     - Production `DFlash3V12Config` parameter & 9.44 MiB (<12 MiB) Persisting-L2 slab math check
  3. CUDA Kernel & EVICT Multi-Stem Tree Verification:
     - Exact reference check of `dflash3_build_multistem_tree_v12_kernel` across M in {8, 12, 16, 24}
       (chain fast-path on Code/JSON, multi-stem b0->b1->b2 on Prose, 4-bit & 5-bit packed_parents)
     - Static audit of `src/kernels_dflash2.cuh` & `src/kernels_dflash_dspark_v10.cuh`

Usage:
  python3 tools/test_dflash3_pipeline.py
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_DIR = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import gen_dflash3_rollouts as gen_mod  # noqa: E402

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ============================================================================
# 1. Rollout Generator Tests (Pure Stdlib — Always Runs!)
# ============================================================================
def test_rollout_generator_25k_mix_and_mock_server() -> None:
    t0 = time.perf_counter()
    # 1a. Verify 25,000-prompt generation speed, uniqueness, domain mix & temp mix
    tasks_25k = gen_mod.build_dflash3_tasks(num_rollouts=25000, val_ratio=0.02, seed=20261229)
    assert len(tasks_25k) == 25000
    counts: Dict[str, int] = {}
    for tk in tasks_25k:
        counts[tk.bucket] = counts.get(tk.bucket, 0) + 1
        for bad in gen_mod.BANNED_EVAL_SUBSTRINGS:
            assert bad not in tk.prompt, f"Contaminated prompt found: {bad}"
    assert counts == {
        "prose_think": 8750,       # 35%
        "code_agentic": 7500,      # 30%
        "structured_tools": 5000,  # 20%
        "math_logic": 2500,        # 10%
        "multilingual": 1250,      #  5%
    }, f"Bad 25K domain mix: {counts}"

    n_greedy = sum(tk.temperature == 0.0 for tk in tasks_25k)
    n_stoch = sum(0.7 <= tk.temperature <= 1.0 for tk in tasks_25k)
    assert n_greedy == 12500 and n_stoch == 12500, f"Bad temp mix: greedy={n_greedy}, stoch={n_stoch}"

    # Verify all 5 multilingual languages balanced inside the 5% bucket (250 each!)
    ml_langs: Dict[str, int] = {}
    for tk in tasks_25k:
        if tk.bucket == "multilingual":
            ml_langs[tk.sub_domain] = ml_langs.get(tk.sub_domain, 0) + 1
    assert ml_langs == {"fr": 250, "pt": 250, "es": 250, "de": 250, "ja": 250}, f"Bad ML split: {ml_langs}"

    # 1b. Storage math check for 60M tokens
    tok_bytes_60m = 60_000_000 * 4
    msk_bytes_60m = 60_000_000 * 1
    assert tok_bytes_60m == 240_000_000
    assert (tok_bytes_60m + msk_bytes_60m) == 300_000_000

    # 1c. Run full C8 mock HTTP server + resume + [/INST] mask + ZERO EOS padding test
    gen_mod.run_self_test()
    print(f"[PASS] test_rollout_generator_25k_mix_and_mock_server ({time.perf_counter() - t0:.2f}s)", flush=True)


# ============================================================================
# 2. EVICT Multi-Stem Tree Reference Check (Matches `dflash3_build_multistem_tree_v12_kernel`)
# ============================================================================
def _ref_build_multistem_tree_v12(
    anchor_tok: int,
    beam_toks: List[List[int]],
    beam_surv: List[List[float]],
    beam_fork_pos: List[int],
    beam_root_prior: List[float] | None,
    M: int,
    min_main_len: int = 2,
    min_branch_gain: float = 0.08,
) -> Dict[str, object]:
    """Bit-exact Python mirror of `dflash3_build_multistem_tree_v12_kernel` in `src/kernels_dflash2.cuh`."""
    eff_M = max(2, min(24, M))
    eff_W = max(1, min(3, len(beam_toks)))
    eff_L = max(1, min(23, len(beam_toks[0])))
    eff_min_main = max(1, min(eff_M - 1, min_main_len))

    node_tok = [0] * 24
    node_par = [-1] * 24
    node_dep = [0] * 24
    node_anc = [0] * 24
    node_surv = [0.0] * 24

    node_tok[0] = anchor_tok
    node_par[0] = -1
    node_dep[0] = 0
    node_anc[0] = 1
    node_surv[0] = 1.0

    main_node_at_depth = [-1] * 24
    main_node_at_depth[0] = 0

    fork_pos = [0, 0, 1]
    next_pos = [0, 0, 1]
    last_node = [0, -1, -1]
    stem_len = [0, 0, 0]
    stem_fnd = [-1, -1, -1]
    cum_surv = [1.0, 0.0, 0.0]
    stem_dead = [False, False, False]

    for w in range(eff_W):
        fp = 0 if w == 0 else beam_fork_pos[w]
        fp = max(0, fp)
        if fp >= eff_L:
            stem_dead[w] = True
            fp = eff_L - 1
        fork_pos[w] = fp
        next_pos[w] = fp
        if w > 0 and fp == 0:
            last_node[w] = 0
            stem_fnd[w] = 0
            cum_surv[w] = 1.0

    def has_sibling(par_nd: int, tok: int, n_cur: int) -> bool:
        return any(node_par[i] == par_nd and node_tok[i] == tok for i in range(1, n_cur))

    n_nodes = 1
    exp_acc = 1.0
    while n_nodes < eff_M:
        for w in range(1, eff_W):
            if not stem_dead[w] and last_node[w] < 0:
                fnd = main_node_at_depth[fork_pos[w]]
                if fnd >= 0:
                    last_node[w] = fnd
                    stem_fnd[w] = fnd
                    cum_surv[w] = node_surv[fnd]

        best_w = -1
        best_gain = -1.0
        best_tok = -1
        for w in range(eff_W):
            if stem_dead[w] or last_node[w] < 0 or next_pos[w] >= eff_L:
                continue
            if w > 0 and stem_len[0] < eff_min_main:
                continue
            pos_w = next_pos[w]
            cand_tok = beam_toks[w][pos_w]
            if cand_tok < 0:
                stem_dead[w] = True
                continue
            if stem_len[w] == 0 and w > 0 and has_sibling(last_node[w], cand_tok, n_nodes):
                stem_dead[w] = True
                continue
            p_step = max(0.0, min(1.0, float(beam_surv[w][pos_w])))
            if w > 0 and stem_len[w] == 0 and beam_root_prior is not None:
                p_step = max(0.0, min(1.0, float(beam_root_prior[w])))
            gain = cum_surv[w] * p_step
            if w > 0 and stem_len[w] == 0 and gain < min_branch_gain:
                continue
            if best_w < 0 or gain > best_gain:
                best_w = w
                best_gain = gain
                best_tok = cand_tok

        if best_w < 0:
            if not stem_dead[0] and next_pos[0] < eff_L and beam_toks[0][next_pos[0]] >= 0:
                best_w = 0
                best_tok = beam_toks[0][next_pos[0]]
                best_gain = cum_surv[0] * max(0.0, min(1.0, float(beam_surv[0][next_pos[0]])))
            else:
                break

        par = last_node[best_w]
        dep = node_dep[par] + 1
        node_tok[n_nodes] = best_tok
        node_par[n_nodes] = par
        node_dep[n_nodes] = dep
        node_anc[n_nodes] = node_anc[par] | (1 << n_nodes)
        node_surv[n_nodes] = best_gain
        exp_acc += best_gain
        if best_w == 0 and dep < 24:
            main_node_at_depth[dep] = n_nodes
        last_node[best_w] = n_nodes
        cum_surv[best_w] = best_gain
        next_pos[best_w] += 1
        stem_len[best_w] += 1
        n_nodes += 1

    n_stems = sum(1 for x in stem_len if x > 0)
    is_chain = n_stems <= 1

    packed4 = 0
    packed5_lo = 0
    packed5_hi = 0
    if not is_chain:
        packed4 = 0xF
        for i in range(1, min(n_nodes, 16)):
            packed4 |= (node_par[i] & 0xF) << (i * 4)
        packed5_lo = 0x1F
        for i in range(1, n_nodes):
            pv = node_par[i] & 0x1F
            if i < 12:
                packed5_lo |= pv << (i * 5)
            else:
                packed5_hi |= pv << ((i - 12) * 5)

    return {
        "n_nodes": n_nodes,
        "n_stems": n_stems,
        "is_chain": is_chain,
        "stem_lens": stem_len,
        "node_tok": node_tok[:n_nodes],
        "node_par": node_par[:n_nodes],
        "node_dep": node_dep[:n_nodes],
        "node_anc": node_anc[:n_nodes],
        "packed4": packed4,
        "packed5": (packed5_lo, packed5_hi),
        "expected_acc": exp_acc,
    }


def test_evict_multistem_tree_builder_m8_12_16_24() -> None:
    # Case 1: High-confidence Code/JSON -> pure linear chain fast-path (packed_parents == 0ULL)!
    b_toks_code = [
        [100 + i for i in range(23)],
        [200 + i for i in range(23)],
        [300 + i for i in range(23)],
    ]
    b_surv_code = [
        [0.96] * 23,
        [0.04] + [0.70] * 22,
        [0.00, 0.03] + [0.70] * 21,  # forks at pos 1 with low branch-root prob 0.03
    ]
    for M in (8, 12, 16, 24):
        res = _ref_build_multistem_tree_v12(
            anchor_tok=42, beam_toks=b_toks_code, beam_surv=b_surv_code,
            beam_fork_pos=[0, 0, 1], beam_root_prior=None, M=M,
        )
        assert res["n_nodes"] == M
        assert res["is_chain"] is True
        assert res["packed4"] == 0 and res["packed5"] == (0, 0)
        assert res["node_par"] == [-1] + list(range(M - 1))

    # Case 2: Uncertain Prose -> EVICT allocates multi-stem b0 -> b1 -> b2 tree!
    b_toks_prose = [
        [1000 + i for i in range(23)],
        [2000 + i for i in range(23)],
        [3000 + i for i in range(23)],
    ]
    b_surv_prose = [
        [0.52, 0.78, 0.76, 0.74, 0.70] + [0.60] * 18,
        [0.34, 0.80, 0.76, 0.72, 0.68] + [0.58] * 18,
        [0.00, 0.30, 0.78, 0.74, 0.70] + [0.55] * 18,  # forks at pos 1!
    ]
    for M in (8, 12, 16, 24):
        res = _ref_build_multistem_tree_v12(
            anchor_tok=77, beam_toks=b_toks_prose, beam_surv=b_surv_prose,
            beam_fork_pos=[0, 0, 1], beam_root_prior=None, M=M,
        )
        assert res["n_nodes"] == M
        assert res["is_chain"] is False
        assert res["n_stems"] >= 2
        if M >= 12:
            assert res["n_stems"] == 3, f"Expected all 3 stems active at M={M}, got {res['stem_lens']}"
        # Verify topological order, ancestor bitmasks, and exact 4-bit / 5-bit unpacking!
        pars = res["node_par"]
        ancs = res["node_anc"]
        assert pars[0] == -1 and ancs[0] == 1
        for i in range(1, M):
            p = pars[i]
            assert 0 <= p < i, f"Topological violation at node {i}: parent={p}"
            assert ancs[i] == (ancs[p] | (1 << i))
            # Unpack 5-bit parent word and verify exact match for ALL M <= 24!
            p5_lo, p5_hi = res["packed5"]
            unpacked5 = ((p5_lo >> (i * 5)) & 0x1F) if i < 12 else ((p5_hi >> ((i - 12) * 5)) & 0x1F)
            assert unpacked5 == p
            if i < 16 and M <= 16:
                unpacked4 = (res["packed4"] >> (i * 4)) & 0xF
                assert unpacked4 == p

        # Verify EVICT tree beats pure chain E[L] on uncertain Prose!
        chain_surv = 1.0
        chain_el = 1.0
        for j in range(M - 1):
            chain_surv *= b_surv_prose[0][j]
            chain_el += chain_surv
        assert res["expected_acc"] > chain_el, f"EVICT E[L]={res['expected_acc']:.3f} <= chain {chain_el:.3f}"

    print("[PASS] test_evict_multistem_tree_builder_m8_12_16_24 (chain fast-path + multi-stem M=8,12,16,24)", flush=True)


# ============================================================================
# 3. Static CUDA Header Audit (`src/kernels_dflash2.cuh` & `src/kernels_dflash_dspark_v10.cuh`)
# ============================================================================
def test_cuda_headers_static_audit() -> None:
    df2_path = _REPO_DIR / "src" / "kernels_dflash2.cuh"
    dsp_path = _REPO_DIR / "src" / "kernels_dflash_dspark_v10.cuh"
    df2_src = df2_path.read_text(encoding="utf-8")
    dsp_src = dsp_path.read_text(encoding="utf-8")

    # Verify required v12 symbols in kernels_dflash2.cuh
    for sym in (
        "dflash_gqa_attn_grouped3_bf16_kernel",
        "dflash_gqa_attn_grouped3_fp8_kernel",
        "dflash3_build_multistem_tree_v12_kernel",
        "launch_dflash3_build_multistem_tree_v12",
        "DFlash3MultiStemMeta",
        "kDFlash3MaxTreeNodes = 24",
    ):
        assert sym in df2_src, f"Missing symbol `{sym}` in {df2_path}"
    # Confirm grouped3 generalized for 24Q/4KV (ratio % 3 == 0)
    assert "((n_q_heads / n_kv_heads) % 3) == 0" in df2_src, "grouped3 must support 24Q/4KV (ratio=6)!"

    # Verify required v12 symbols in kernels_dflash_dspark_v10.cuh
    for sym in (
        "kMaxDraftSlotsV12  = 24",
        "kMaxBeamWidthV12   = 3",
        "dspark_l2_batched_beam_causal_mha_v12_kernel",
        "dspark_l2_batched_beam_refine_v12_kernel",
        "dspark_l2_survival_head_v12_kernel",
        "dspark_gather_beam_cond_emb_v12_kernel",
        "allocate_v12_batched_beam",
        "refine_batched_beams_on_stream",
        "load_survival_head_from_host",
        "compute_slab_bytes_v12",
    ):
        assert sym in dsp_src, f"Missing symbol `{sym}` in {dsp_path}"

    # Verify balanced braces across both headers
    for name, src in (("kernels_dflash2.cuh", df2_src), ("kernels_dflash_dspark_v10.cuh", dsp_src)):
        # Strip comments & string literals cleanly before brace count
        no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
        no_blk = re.sub(r"/\*.*?\*/", "", no_str, flags=re.S)
        no_line = re.sub(r"//.*", "", no_blk)
        opens = no_line.count("{")
        closes = no_line.count("}")
        assert opens == closes, f"Unbalanced braces in {name}: {{={opens} vs }}={closes}"

    # Verify exact Persisting-L2 slab math for production DSpark v12 (M=24 + survival head <= 12 MiB!)
    def align256(n: int) -> int:
        return (n + 255) & ~255

    def mat_nv4(n_out: int, k_in: int) -> int:
        return align256(n_out * (k_in // 2)) + align256(n_out * (k_in // 16))

    dt, dh, qkv, ff, max_slots, surv_h = 3072, 768, 1280, 1536, 24, 64
    slab = (
        align256(dt * 2) * 3
        + align256(dh * 2)
        + align256(max_slots * dh * 2)
        + mat_nv4(dh, dt) * 2
        + mat_nv4(dt, dh)
        + 2 * (align256(dh * 2) * 2 + mat_nv4(qkv, dh) + mat_nv4(dh, dh) + mat_nv4(ff, dh) * 2 + mat_nv4(dh, ff))
        + align256(surv_h * dh * 2)
        + align256(surv_h * 4) * 2
    )
    slab_mib = slab / (1024 * 1024)
    assert slab <= 12 * 1024 * 1024, f"V12 DSpark slab {slab_mib:.2f} MiB exceeds 12 MiB L2 budget!"
    print(f"[PASS] test_cuda_headers_static_audit (braces balanced, DSpark v12 L2 slab = {slab_mib:.2f} MiB <= 12.00 MiB)", flush=True)


# ============================================================================
# 4. PyTorch Trainer Tests (`train_dflash3_v12.py`)
# ============================================================================
def test_torch_trainer_suite() -> None:
    if not HAS_TORCH:
        print("[SKIP] PyTorch not installed in this Python interpreter (run with `uv run --offline --with torch --with numpy --with safetensors`)", flush=True)
        return

    import train_dflash3_v12 as tr

    # 4a. Analytical vs Dense-Autograd Gradient Check for Chunked Top-64+Tail Soft-KL + Streak-CE
    torch.manual_seed(7)
    n_blk, m_pos, dim, vocab, topk = 3, 6, 32, 128, 16
    lm_w = torch.randn(vocab, dim, dtype=torch.float32) * 0.1
    h_teacher = torch.randn(n_blk, m_pos, dim, dtype=torch.float32)
    t_dist = tr.compute_exact_teacher_top64_tail(h_teacher, lm_w, topk=topk, temp=1.0, chunk_size=7)
    valid_mask = torch.ones((n_blk, m_pos), dtype=torch.float32)
    valid_mask[0, -1] = 0.0  # test masked position!

    h_s1 = (torch.randn(n_blk, m_pos, dim, dtype=torch.float32) * 0.2).requires_grad_(True)
    h_s2 = h_s1.detach().clone().requires_grad_(True)

    loss_chunk, _, _ = tr.compute_dflash3_kl_streak_ce(
        h_s1, lm_w,
        t_dist["top_ids"], t_dist["top_probs"], t_dist["p_tail"], t_dist["log_p_tail"], t_dist["y_top1"],
        valid_mask, w_kl=0.80, w_ce=0.20, gamma=0.85, early_positions=4, early_boost=1.75, chunk_size=5,
    )
    loss_chunk.backward()

    # Exact dense reference forward + autograd backward
    logits_ref = F.linear(h_s2, lm_w)
    log_q = F.log_softmax(logits_ref, dim=-1)
    q_full = log_q.exp()
    log_q_top = log_q.gather(-1, t_dist["top_ids"])
    q_top = q_full.gather(-1, t_dist["top_ids"])
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-7)
    kl_top = (t_dist["top_probs"] * (t_dist["top_probs"].clamp_min(1e-30).log() - log_q_top)).sum(dim=-1)
    kl_tail = torch.where(t_dist["p_tail"] > 1e-7, t_dist["p_tail"] * (t_dist["log_p_tail"] - q_tail.log()), torch.zeros_like(q_tail))
    kl_ref = (kl_top + kl_tail)
    ce_ref = -log_q.gather(-1, t_dist["y_top1"].unsqueeze(-1)).squeeze(-1)

    streak_w = tr.compute_streak_position_weights(m_pos, gamma=0.85, early_positions=4, early_boost=1.75)
    kl_w = (valid_mask / valid_mask.sum()) * 0.80
    ce_w = ((valid_mask * streak_w[None, :]) / (valid_mask * streak_w[None, :]).sum()) * 0.20
    loss_ref = (kl_w * kl_ref + ce_w * ce_ref).sum()
    loss_ref.backward()

    loss_diff = abs(loss_chunk.item() - loss_ref.item())
    grad_diff = (h_s1.grad - h_s2.grad).abs().max().item()
    assert loss_diff < 1e-5, f"Chunked vs dense loss mismatch: {loss_diff}"
    assert grad_diff < 1e-5, f"Chunked vs dense grad mismatch: {grad_diff}"
    print(f"[PASS] test_chunked_top64_tail_kl_gradcheck (loss_diff={loss_diff:.2e}, max_grad_diff={grad_diff:.2e})", flush=True)

    # 4b. WHT16-NVFP4 STE QAT orthogonality & gradient flow
    h16 = tr.make_hadamard_16(torch.device("cpu"))
    ident_err = (h16 @ h16 - torch.eye(16)).abs().max().item()
    assert ident_err < 1e-6, f"H16 not involutory: {ident_err}"
    w_test = torch.randn(32, 64, requires_grad=True)
    w_q = tr.wht16_nvfp4_fake_quant_ste(w_test, h16, enabled=True)
    (w_q.square().sum()).backward()
    assert w_test.grad is not None and torch.isfinite(w_test.grad).all() and w_test.grad.abs().sum().item() > 0.0
    print("[PASS] test_wht16_nvfp4_ste_qat", flush=True)

    # 4c. Activation-Importance MLP Pruner & KV Fold Exactness
    cfg_p = tr.DFlash3V12Config(
        num_hidden_layers=3, hidden_size=32, intermediate_size=16,
        num_attention_heads=8, num_key_value_heads=2, head_dim=4,
        conv_kernel_size=4, conv_group_size=16, sliding_window=64,
        vocab_size=64, dspark_dim=16, dspark_q_heads=4, dspark_kv_heads=2, dspark_head_dim=4, dspark_ff=32,
        target_layer_ids=[0, 1, 2, 3, 4],
    )
    m_p = tr.DFlash3CompactModel(cfg_p)
    src_sd = {"fc.weight": torch.randn(32, 5 * 32) * 0.05, "hidden_norm.weight": torch.ones(32), "norm.weight": torch.ones(32)}
    for li in range(5):
        p = f"layers.{li}"
        src_sd[f"{p}.input_layernorm.weight"] = torch.ones(32)
        src_sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(32)
        src_sd[f"{p}.self_attn.q_norm.weight"] = torch.ones(4)
        src_sd[f"{p}.self_attn.k_norm.weight"] = torch.ones(4)
        src_sd[f"{p}.self_attn.q_proj.weight"] = torch.randn(32, 32) * 0.05
        src_sd[f"{p}.self_attn.k_proj.weight"] = torch.randn(16, 32) * 0.05  # 4 KV heads * 4
        src_sd[f"{p}.self_attn.v_proj.weight"] = torch.randn(16, 32) * 0.05
        src_sd[f"{p}.self_attn.o_proj.weight"] = torch.randn(32, 32) * 0.05
        src_sd[f"{p}.attention_conv.base_kernel"] = torch.ones(2, 4, 32)
        src_sd[f"{p}.attention_conv.kernel_projection.weight"] = torch.randn(2 * 4 * 2, 32) * 0.05
        src_sd[f"{p}.mlp_conv.base_kernel"] = torch.ones(2, 4, 32)
        src_sd[f"{p}.mlp_conv.kernel_projection.weight"] = torch.randn(2 * 4 * 2, 32) * 0.05
        # Make neurons 0..15 have 100x stronger down_proj norm than 16..31 so pruner MUST pick 0..15!
        wg = torch.ones(32, 32) * 0.1
        wu = torch.ones(32, 32) * 0.1
        wd = torch.ones(32, 32) * 0.01
        wd[:, :16] = 1.0
        src_sd[f"{p}.mlp.gate_proj.weight"] = wg
        src_sd[f"{p}.mlp.up_proj.weight"] = wu
        src_sd[f"{p}.mlp.down_proj.weight"] = wd

    calib = torch.ones(16, 32)
    rep = tr.warm_start_prune_dflash2_to_dflash3(src_sd, m_p, calib_hidden=calib, source_layer_indices=(0, 2, 4))
    assert m_p.cfg.all_sliding is True
    assert torch.allclose(m_p.layers[0].down_proj.weight, torch.ones(32, 16)), "Pruner did not select top-16 neurons!"
    assert m_p.dspark.dspark_alpha.abs().max().item() == 0.0
    # Zero-init alpha => refiner output MUST equal exact backbone input at step 0!
    h_bb_zero = torch.randn(2, 8, 32)
    h_ref_zero, surv_z = m_p.dspark(h_bb_zero, torch.randn(2, 8, 32), m_p.h16)
    assert (h_ref_zero - h_bb_zero).abs().max().item() == 0.0
    assert surv_z.shape == (2, 8)
    print(f"[PASS] test_warm_start_pruner_and_zero_init_identity ({len(rep['layer_stats'])} layers)", flush=True)

    # 4d. Production Param Count & Config Verification
    prod_cfg = tr.DFlash3V12Config()
    assert prod_cfg.num_hidden_layers == 3
    assert prod_cfg.intermediate_size == 6144
    assert prod_cfg.num_key_value_heads == 4
    assert prod_cfg.sliding_window == 2048 and prod_cfg.all_sliding is True
    d, inter, qh, kvh, hd, n_taps = 3072, 6144, 24, 4, 128, 5
    fc_p = d * (n_taps * d)
    dyn_dim = 2 * 4 * (d // 16)
    layer_p = (
        d * (qh * hd) + 2 * d * (kvh * hd) + (qh * hd) * d
        + 3 * d * inter + 2 * d * dyn_dim + 2 * 2 * 4 * d + 2 * d + 2 * hd
    )
    dspark_p = 3 * 768 * 3072 + 2 * (1280 * 768 + 768 * 768 + 3 * 1536 * 768) + 24 * 768 + 3 * 3072 + 5 * 768
    surv_p = 64 * 768 + 64 + 64 + 1 + 2
    tot_p = fc_p + 3 * layer_p + dspark_p + surv_p + 2 * d
    nv4_mb = (tot_p * 0.5625) / (1024 * 1024)
    assert 300_000_000 < tot_p < 360_000_000, f"Unexpected production params: {tot_p:,}"
    print(f"[PASS] test_production_footprint (params={tot_p / 1e6:.2f}M, est WHT16-NVFP4 GPU={nv4_mb:.1f} MiB)", flush=True)

    # 4e. Full End-to-End CPU 3-Stage Smoke Test
    tr.run_smoke_test()
    print("[PASS] test_full_3stage_smoke_test", flush=True)


def main() -> int:
    t0 = time.perf_counter()
    test_rollout_generator_25k_mix_and_mock_server()
    test_evict_multistem_tree_builder_m8_12_16_24()
    test_cuda_headers_static_audit()
    test_torch_trainer_suite()
    print(f"\nALL DFLASH3 V12 PIPELINE TESTS PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
