#!/usr/bin/env python3
"""DFlash3-3L-Compact + 9.85 MiB Persisting-L2 Batched-Beam Refiner Trainer (v12, 1x H200 141 GB, ~$58 / 15.5h).

Complete 3-stage pipeline:
  Stage 0 — Warm-Start Pruner:
    - Loads `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` (5L, inter=12288, 24Q/8KV).
    - Selects layers `{0, 2, 4}` -> 3 compact layers.
    - Structured activation-importance MLP prune `12288 -> 6144`.
    - Structured pairwise KV head fold `8 -> 4` (24Q/4KV, ratio=6).
    - Enforces `all_sliding = True` (`sliding_window = 2048` -> 1M-context safe!).
    - Initializes the 9.85 MiB 2-layer Persisting-L2 Causal Refiner (`d=768`, 6Q/2KV, SwiGLU 1536,
      zero-init residual gate `dspark.alpha = 0.0`) + calibrated EVICT Survival Head (`768 -> 64 -> 1`).

  Stage 1 — `DFlash3-3L` Backbone Distillation (On-The-Fly Teacher on 1x H200 141 GB, ZERO 1.85 TB dumps!):
    - Streams compact `240 MB` `DF3R0001` `.bin` token-ID + assistant-mask shards directly through
      the frozen NemoChonk-Nano teacher (`~56 GiB` in HBM), extracting 5 hidden taps + exact
      Top-64+Tail Soft-KL probabilities in-memory with `A = 12` multi-anchor reuse per sequence!
    - Loss: `0.80 * Exact Top-64+Tail Soft-KL (T=1.0) + 0.20 * Streak-CE (gamma=0.85, early_boost=1.75 on pos 0..3)`.
    - Differentiable `WHT16-NVFP4` STE QAT on `fc` + ALL 3 layers from step 0!
    - Mixed block-size schedule: `B = 16` (80% of steps) / `B = 24` (20% of steps).

  Stage 2 — Joint 9.85 MiB L2-Beam Refiner + Branch-2 Continuation Soft-KL + EVICT Survival BCE:
    - Trains the 2L Persisting-L2 Causal Refiner on teacher-forced + 35% scheduled-sampling prefixes.
    - Explicit Branch-2 (`top-2@pos0`) continuation Soft-KL so multi-stem `b0 -> b1 -> b2` trees
      are sharp on Prose in ONE backbone pass!
    - Calibrated BCE survival head training (`EVICTSurvivalHead`) for EVICT tree budget allocation!

  Exporter:
    - Saves clean `model.safetensors` + `config.json` matching `spark.cu`'s `load_dflash2` AND
      `DSparkL2RefinerV10` (`src/kernels_dflash_dspark_v10.cuh`) tensor naming bit-for-bit!

Usage:
  # Local CPU smoke test (verifies warm-start pruner, on-the-fly 5-tap + Top-64+Tail KL,
  # Stage 1 QAT + B=16/24, Stage 2 Refiner + Branch-2 Soft-KL + EVICT BCE, and safetensors export!):
  python3 tools/train_dflash3_v12.py --smoke-test

  # Production 1x H200 (141 GB) ~$58 / 15.5h run:
  python3 tools/train_dflash3_v12.py \\
    --teacher-dir /workspace/models/NemoChonk-Nano-95B-A7B-Preview \\
    --init-dflash2-dir /workspace/models/NemoChonk-Nano-95B-A7B-DFlash2 \\
    --data-dir /workspace/dflash3_rollouts_60m \\
    --out-dir /workspace/runs/dflash3_3l_compact_v12 \\
    --anchors-per-seq 12 --batch-size 4 --stage1-steps 18000 --stage2-steps 6000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from gen_dflash3_rollouts import (  # noqa: E402
    DF3R_HEADER_SIZE,
    DF3R_MAGIC,
    TOK_BOS,
    TOK_EINST,
    TOK_EOS,
    TOK_INST,
    read_df3r_header,
)


# ============================================================================
# 1. DFlash3-3L-Compact + 9.85 MiB Persisting-L2 Refiner Config
# ============================================================================
@dataclass
class DFlash3V12Config:
    # Compact 3-layer DFlash3 backbone (pruned from 5L DFlash2 layers {0, 2, 4})
    num_hidden_layers: int = 3
    source_layer_indices: List[int] = field(default_factory=lambda: [0, 2, 4])
    hidden_size: int = 3072
    intermediate_size: int = 6144       # Activation-importance pruned 12288 -> 6144
    num_attention_heads: int = 24
    num_key_value_heads: int = 4        # Pairwise KV-folded 8 -> 4 (ratio = 6)
    head_dim: int = 128
    conv_kernel_size: int = 4
    conv_group_size: int = 16
    block_size: int = 16                # Primary block size B=16 (80% of steps)
    max_block_size: int = 24            # Extended block size B=24 (20% of steps, TreeWY-GDP!)
    mask_token_id: int = 999
    vocab_size: int = 262144
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    sliding_window: int = 2048          # 1M-context safe ring buffer (pow2 bitmask & 2047!)
    all_sliding: bool = True
    is_causal: bool = False
    num_target_layers: int = 72
    tap_mode: str = "readout"
    target_layer_ids: List[int] = field(default_factory=lambda: [0, 10, 19, 29, 39])
    no_rope_layers: List[int] = field(default_factory=list)
    layer_types: List[str] = field(
        default_factory=lambda: ["sliding_attention", "sliding_attention", "sliding_attention"]
    )
    # 9.85 MiB Persisting-L2 Batched-Beam Causal Refiner (exact match to DSparkL2RefinerV10)
    dspark_dim: int = 768
    dspark_layers: int = 2
    dspark_q_heads: int = 6
    dspark_kv_heads: int = 2
    dspark_head_dim: int = 128
    dspark_ff: int = 1536
    dspark_max_slots: int = 24
    dspark_rms_eps: float = 1e-5
    dspark_init_alpha: float = 0.0
    # Calibrated EVICT Survival Head
    survival_hidden: int = 64
    # QAT flags
    qat_wht16_nvfp4: bool = True

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    def ensure_all_sliding(self) -> None:
        self.all_sliding = True
        self.layer_types = ["sliding_attention"] * self.num_hidden_layers

    def to_config_dict(self) -> Dict[str, Any]:
        return {
            "architectures": ["DFlash3CompactDraftModel", "DFlash2DraftModel"],
            "model_type": "dflash3",
            "num_hidden_layers": int(self.num_hidden_layers),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads),
            "head_dim": int(self.head_dim),
            "conv_kernel_size": int(self.conv_kernel_size),
            "conv_group_size": int(self.conv_group_size),
            "block_size": int(self.max_block_size),
            "default_block_size": int(self.block_size),
            "max_block_size": int(self.max_block_size),
            "mask_token_id": int(self.mask_token_id),
            "vocab_size": int(self.vocab_size),
            "rope_theta": float(self.rope_theta),
            "rms_norm_eps": float(self.rms_norm_eps),
            "sliding_window": int(self.sliding_window),
            "use_sliding_window": True,
            "max_window_layers": int(self.num_hidden_layers),
            "is_causal": bool(self.is_causal),
            "all_sliding": bool(self.all_sliding),
            "num_target_layers": int(self.num_target_layers),
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "no_rope_layers": [int(x) for x in self.no_rope_layers],
            "layer_types": list(self.layer_types[: self.num_hidden_layers]),
            "dflash_config": {
                "block_size": int(self.max_block_size),
                "mask_token_id": int(self.mask_token_id),
                "target_layer_ids": [int(x) for x in self.target_layer_ids],
                "tap_mode": str(self.tap_mode),
                "conv_kernel_size": int(self.conv_kernel_size),
                "conv_group_size": int(self.conv_group_size),
                "arch": "DFlash3-3L-Compact-v12",
            },
            "dflash3_v12": {
                "source_layer_indices": [int(x) for x in self.source_layer_indices],
                "qat_wht16_nvfp4": bool(self.qat_wht16_nvfp4),
                "dspark_dim": int(self.dspark_dim),
                "dspark_layers": int(self.dspark_layers),
                "dspark_q_heads": int(self.dspark_q_heads),
                "dspark_kv_heads": int(self.dspark_kv_heads),
                "dspark_head_dim": int(self.dspark_head_dim),
                "dspark_ff": int(self.dspark_ff),
                "dspark_max_slots": int(self.dspark_max_slots),
                "survival_hidden": int(self.survival_hidden),
            },
        }


# ============================================================================
# 2. Exact WHT16-NVFP4 STE QAT (Matches `kernels_nvfp4_wht16.cuh` & `kernels_dflash_dspark_v10.cuh`)
# ============================================================================
def make_hadamard_16(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * 0.25).to(device=device, dtype=dtype).contiguous()


def _quantize_e2m1_signed(x_norm: torch.Tensor) -> torch.Tensor:
    ax = x_norm.abs()
    q = torch.zeros_like(ax)
    q = torch.where(ax >= 0.25, torch.full_like(ax, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), q)
    q = torch.where(ax >= 1.25, torch.full_like(ax, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), q)
    q = torch.where(ax >= 2.50, torch.full_like(ax, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), q)
    q = torch.where(ax >= 5.00, torch.full_like(ax, 6.0), q)
    return torch.copysign(q, x_norm)


def wht16_nvfp4_fake_quant_ste(
    w: torch.Tensor,
    h16: torch.Tensor,
    enabled: bool = True,
) -> torch.Tensor:
    """Exact differentiable Straight-Through WHT16-NVFP4 fake quantization."""
    if not enabled:
        return w
    n_out, k_in = w.shape
    if (k_in % 16) != 0:
        return w
    wf = w.float()
    h16_f = h16.to(device=w.device, dtype=torch.float32)
    with torch.no_grad():
        w_blk = wf.view(n_out, k_in // 16, 16)
        w_rot = torch.matmul(w_blk, h16_f)
        amax = w_rot.abs().amax(dim=-1, keepdim=True)
        tensor_scale = amax.amax().clamp_min(1e-8) / 2688.0

        s0 = (amax / 6.0).clamp_min(1e-8)
        q1 = _quantize_e2m1_signed(w_rot / s0)
        s1 = (
            (w_rot * q1).sum(dim=-1, keepdim=True)
            / (q1 * q1).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ).clamp_min(1e-8)
        s1_u = (s1 / tensor_scale).clamp(0.0, 448.0)
        if hasattr(torch, "float8_e4m3fn"):
            s1_q = s1_u.to(torch.float8_e4m3fn).to(torch.float32) * tensor_scale
        else:
            s1_q = s1
        s1_q = s1_q.clamp_min(1e-8)
        q2 = _quantize_e2m1_signed(w_rot / s1_q)
        w_q = torch.matmul(q2 * s1_q, h16_f).view(n_out, k_in)
    return (wf + (w_q - wf).detach()).to(w.dtype)


# ============================================================================
# 3. Core Math Primitives & DFlash3-3L-Compact Architecture
# ============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def apply_qwen3_half_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float = 10000.0,
) -> torch.Tensor:
    dh = x.shape[-1]
    half = dh // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * (2.0 / float(dh)))
    )
    pos = positions.to(device=x.device, dtype=torch.float32)
    if pos.ndim == 1:
        freqs = (pos[:, None] * inv_freq[None, :])[None, :, None, :]
    else:
        freqs = pos[:, :, None, None] * inv_freq[None, None, None, :]
    cos_v = torch.cos(freqs)
    sin_v = torch.sin(freqs)
    xf = x.float()
    out = torch.cat([xf[..., :half] * cos_v - xf[..., half:] * sin_v, xf[..., half:] * cos_v + xf[..., :half] * sin_v], dim=-1)
    return out.to(x.dtype)


def grouped_dynamic_causal_conv(
    hidden: torch.Tensor,
    dyn: torch.Tensor,
    base_kernel: torch.Tensor,
    group_size: int,
    side: int,
) -> torch.Tensor:
    bsz, seq_len, dim = hidden.shape
    k_sz = base_kernel.shape[1]
    n_groups = dim // group_size
    hf = hidden.float()
    base_s = base_kernel[side].float()
    dyn_s = dyn[:, :, side, :, :].float()
    dyn_exp = dyn_s.unsqueeze(-1).expand(bsz, seq_len, k_sz, n_groups, group_size).reshape(bsz, seq_len, k_sz, dim)
    out = torch.zeros_like(hf)
    for off in range(k_sz):
        if off >= seq_len:
            break
        w_off = base_s[off].view(1, 1, dim) + dyn_exp[:, off:, off, :]
        out[:, off:, :] = out[:, off:, :] + w_off * hf[:, : seq_len - off, :]
    return out.to(hidden.dtype)


class DFlash3Layer(nn.Module):
    """Compact DFlash3 layer (`inter=6144`, `24Q/4KV`, `sliding_window=2048`, WHT16-NVFP4 STE QAT)."""

    def __init__(self, cfg: DFlash3V12Config, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.qat_enabled = bool(cfg.qat_wht16_nvfp4)
        d = cfg.hidden_size
        i_dim = cfg.intermediate_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        n_groups = d // cfg.conv_group_size
        dyn_dim = 2 * cfg.conv_kernel_size * n_groups

        self.input_layernorm = nn.Parameter(torch.ones(d))
        self.post_attention_layernorm = nn.Parameter(torch.ones(d))
        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim))
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim))

        self.q_proj = nn.Linear(d, q_dim, bias=False)
        self.k_proj = nn.Linear(d, kv_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, d, bias=False)

        self.attn_conv_base = nn.Parameter(torch.zeros(2, cfg.conv_kernel_size, d))
        self.attn_conv_base.data[:, 0, :] = 1.0
        self.attn_conv_proj = nn.Linear(d, dyn_dim, bias=False)

        self.mlp_conv_base = nn.Parameter(torch.zeros(2, cfg.conv_kernel_size, d))
        self.mlp_conv_base.data[:, 0, :] = 1.0
        self.mlp_conv_proj = nn.Linear(d, dyn_dim, bias=False)

        self.gate_proj = nn.Linear(d, i_dim, bias=False)
        self.up_proj = nn.Linear(d, i_dim, bias=False)
        self.down_proj = nn.Linear(i_dim, d, bias=False)

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(mod.weight, h16, enabled=self.qat_enabled)
        return F.linear(x, w.to(x.dtype))

    @property
    def is_sliding(self) -> bool:
        return self.cfg.all_sliding or self.cfg.layer_types[self.layer_idx] == "sliding_attention"

    @property
    def use_rope(self) -> bool:
        return self.layer_idx not in self.cfg.no_rope_layers

    def project_ctx_kv(
        self,
        c_ctx: torch.Tensor,
        ctx_pos: torch.Tensor,
        h16: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, l_ctx, _ = c_ctx.shape
        k_c = self._lin(c_ctx, self.k_proj, h16).view(bsz, l_ctx, self.cfg.num_key_value_heads, self.cfg.head_dim)
        v_c = self._lin(c_ctx, self.v_proj, h16).view(bsz, l_ctx, self.cfg.num_key_value_heads, self.cfg.head_dim)
        k_c = rms_norm(k_c, self.k_norm, self.cfg.rms_norm_eps)
        if self.use_rope:
            k_c = apply_qwen3_half_rope(k_c.float(), ctx_pos, self.cfg.rope_theta)
        return k_c, v_c

    def forward(
        self,
        h: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        ctx_pos: torch.Tensor,
        blk_pos: torch.Tensor,
        h16: torch.Tensor,
    ) -> torch.Tensor:
        bsz, blk_len, dim = h.shape
        k_sz = self.cfg.conv_kernel_size
        n_groups = dim // self.cfg.conv_group_size
        n_qh = self.cfg.num_attention_heads
        n_kvh = self.cfg.num_key_value_heads
        dh = self.cfg.head_dim

        xn = rms_norm(h, self.input_layernorm, self.cfg.rms_norm_eps)
        dyn_a = self._lin(xn, self.attn_conv_proj, h16).view(bsz, blk_len, 2, k_sz, n_groups)
        xc = grouped_dynamic_causal_conv(xn, dyn_a, self.attn_conv_base, self.cfg.conv_group_size, side=0)

        q = self._lin(xc, self.q_proj, h16).view(bsz, blk_len, n_qh, dh)
        kn = self._lin(xc, self.k_proj, h16).view(bsz, blk_len, n_kvh, dh)
        vn = self._lin(xc, self.v_proj, h16).view(bsz, blk_len, n_kvh, dh)
        q = rms_norm(q, self.q_norm, self.cfg.rms_norm_eps)
        kn = rms_norm(kn, self.k_norm, self.cfg.rms_norm_eps)
        if self.use_rope:
            q = apply_qwen3_half_rope(q.float(), blk_pos, self.cfg.rope_theta)
            kn = apply_qwen3_half_rope(kn.float(), blk_pos, self.cfg.rope_theta)

        k_all = torch.cat([k_ctx.float(), kn.float()], dim=1)
        v_all = torch.cat([v_ctx, vn], dim=1)
        l_ctx = k_ctx.shape[1]

        rep = n_qh // n_kvh
        k_rep = k_all.unsqueeze(3).expand(bsz, l_ctx + blk_len, n_kvh, rep, dh).reshape(bsz, l_ctx + blk_len, n_qh, dh)
        v_rep = v_all.unsqueeze(3).expand(bsz, l_ctx + blk_len, n_kvh, rep, dh).reshape(bsz, l_ctx + blk_len, n_qh, dh)

        cp = ctx_pos if ctx_pos.ndim == 2 else ctx_pos.unsqueeze(0).expand(bsz, -1)
        bp = blk_pos if blk_pos.ndim == 2 else blk_pos.unsqueeze(0).expand(bsz, -1)
        q_p = bp[:, :, None]
        k_ctx_p = cp[:, None, :]
        if self.is_sliding and self.cfg.sliding_window > 0:
            ctx_allow = (k_ctx_p <= q_p) & ((q_p - k_ctx_p) < int(self.cfg.sliding_window))
        else:
            ctx_allow = k_ctx_p <= q_p
        if self.cfg.is_causal:
            blk_allow = bp[:, None, :] <= q_p
        else:
            blk_allow = torch.ones((bsz, blk_len, blk_len), dtype=torch.bool, device=h.device)
        allow_mask = torch.cat([ctx_allow, blk_allow], dim=-1)
        attn_bias = torch.where(
            allow_mask,
            torch.zeros((bsz, blk_len, l_ctx + blk_len), dtype=torch.float32, device=h.device),
            torch.full((bsz, blk_len, l_ctx + blk_len), -1e9, dtype=torch.float32, device=h.device),
        ).unsqueeze(1)

        qt = q.transpose(1, 2).float()
        kt = k_rep.transpose(1, 2).float()
        vt = v_rep.transpose(1, 2).float()
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * (1.0 / math.sqrt(float(dh))) + attn_bias
        probs = torch.softmax(scores, dim=-1)
        ao_h = torch.matmul(probs, vt).transpose(1, 2).reshape(bsz, blk_len, n_qh * dh).to(h.dtype)

        ao = self._lin(ao_h, self.o_proj, h16)
        h = h + grouped_dynamic_causal_conv(ao, dyn_a, self.attn_conv_base, self.cfg.conv_group_size, side=1)

        xn = rms_norm(h, self.post_attention_layernorm, self.cfg.rms_norm_eps)
        dyn_m = self._lin(xn, self.mlp_conv_proj, h16).view(bsz, blk_len, 2, k_sz, n_groups)
        xc_m = grouped_dynamic_causal_conv(xn, dyn_m, self.mlp_conv_base, self.cfg.conv_group_size, side=0)
        mid = F.silu(self._lin(xc_m, self.gate_proj, h16)) * self._lin(xc_m, self.up_proj, h16)
        mo = self._lin(mid, self.down_proj, h16)
        h = h + grouped_dynamic_causal_conv(mo, dyn_m, self.mlp_conv_base, self.cfg.conv_group_size, side=1)
        return h


class DSparkL2RefinerLayer(nn.Module):
    """Single causal 6Q/2KV (hd=128) + SwiGLU 1536 layer inside the 9.85 MiB Persisting-L2 Refiner."""

    def __init__(self, cfg: DFlash3V12Config) -> None:
        super().__init__()
        self.cfg = cfg
        dh = cfg.dspark_dim
        q_dim = cfg.dspark_q_heads * cfg.dspark_head_dim
        kv_dim = cfg.dspark_kv_heads * cfg.dspark_head_dim
        ff = cfg.dspark_ff

        self.attn_norm = nn.Parameter(torch.ones(dh, dtype=torch.float32))
        self.wqkv = nn.Linear(dh, q_dim + 2 * kv_dim, bias=False)
        self.wo = nn.Linear(q_dim, dh, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(dh, dtype=torch.float32))
        self.w_gate = nn.Linear(dh, ff, bias=False)
        self.w_up = nn.Linear(dh, ff, bias=False)
        self.w_down = nn.Linear(ff, dh, bias=False)

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(mod.weight, h16, enabled=self.cfg.qat_wht16_nvfp4)
        return F.linear(x, w.to(x.dtype))

    def forward(self, x: torch.Tensor, h16: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        n, m, _ = x.shape
        q_dim = cfg.dspark_q_heads * cfg.dspark_head_dim
        kv_dim = cfg.dspark_kv_heads * cfg.dspark_head_dim

        h_n = rms_norm(x, self.attn_norm, cfg.dspark_rms_eps)
        qkv = self._lin(h_n, self.wqkv, h16)
        q = qkv[..., :q_dim].view(n, m, cfg.dspark_q_heads, cfg.dspark_head_dim).transpose(1, 2)
        k = qkv[..., q_dim : q_dim + kv_dim].view(n, m, cfg.dspark_kv_heads, cfg.dspark_head_dim).transpose(1, 2)
        v = qkv[..., q_dim + kv_dim :].view(n, m, cfg.dspark_kv_heads, cfg.dspark_head_dim).transpose(1, 2)

        rep = cfg.dspark_q_heads // cfg.dspark_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q.float(), k_exp.float(), v_exp.float(), is_causal=True)
        attn_flat = attn.transpose(1, 2).contiguous().view(n, m, q_dim).to(x.dtype)
        x = (x.float() + self._lin(attn_flat, self.wo, h16).float()).to(x.dtype)

        f_n = rms_norm(x, self.ffn_norm, cfg.dspark_rms_eps)
        g = F.silu(self._lin(f_n, self.w_gate, h16).float())
        u = self._lin(f_n, self.w_up, h16).float()
        mid = (g * u).to(x.dtype)
        x = (x.float() + self._lin(mid, self.w_down, h16).float()).to(x.dtype)
        return x


class EVICTSurvivalHead(nn.Module):
    """Calibrated per-position survival head (`d_head -> 64 -> 1` + temperature/bias calibration).

    Matches `dspark_l2_survival_head_v12_kernel` in `src/kernels_dflash_dspark_v10.cuh` bit-for-bit!
    """

    def __init__(self, d_head: int, hidden: int = 64) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_head, hidden, bias=True)
        self.w2 = nn.Linear(hidden, 1, bias=True)
        self.logit_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.zeros_(self.w1.bias)
        nn.init.normal_(self.w2.weight, std=0.02)
        nn.init.zeros_(self.w2.bias)

    def forward(self, s_norm: torch.Tensor) -> torch.Tensor:
        """Returns calibrated survival logits `[...,]` (apply sigmoid for `P(accept)`)."""
        h = F.silu(self.w1(s_norm.float()))
        z = self.w2(h).squeeze(-1)
        return self.logit_scale * z + self.logit_bias


class DFlash3L2BeamRefiner(nn.Module):
    """9.85 MiB Persisting-L2 2-Layer Causal Refiner + Calibrated EVICT Survival Head."""

    def __init__(self, cfg: DFlash3V12Config) -> None:
        super().__init__()
        self.cfg = cfg
        dt = cfg.hidden_size
        dh = cfg.dspark_dim

        self.in_norm = nn.Parameter(torch.ones(dt, dtype=torch.float32))
        self.proj_in = nn.Linear(dt, dh, bias=False)
        self.emb_norm = nn.Parameter(torch.ones(dt, dtype=torch.float32))
        self.emb_proj = nn.Linear(dt, dh, bias=False)
        self.slot_pos = nn.Parameter(torch.zeros(cfg.dspark_max_slots, dh, dtype=torch.float32))
        self.layers = nn.ModuleList([DSparkL2RefinerLayer(cfg) for _ in range(cfg.dspark_layers)])
        self.out_norm = nn.Parameter(torch.ones(dh, dtype=torch.float32))
        self.proj_out = nn.Linear(dh, dt, bias=False)
        # Zero-init residual gate `dspark.alpha = 0.0`!
        self.dspark_alpha = nn.Parameter(torch.full((dt,), float(cfg.dspark_init_alpha), dtype=torch.float32))
        self.survival = EVICTSurvivalHead(dh, hidden=cfg.survival_hidden)

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.dspark_layers))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith("survival."):
                std = resid_std if (name.endswith(".wo") or name.endswith(".w_down") or name == "proj_out") else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(mod.weight, h16, enabled=self.cfg.qat_wht16_nvfp4)
        return F.linear(x, w.to(x.dtype))

    def forward(
        self,
        h_bb: torch.Tensor,                        # [N, M, D]
        cond_tok_emb: Optional[torch.Tensor],      # [N, M, D] (or None)
        h16: torch.Tensor,
        detach_survival_in: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(h_refined [N, M, D], surv_logits [N, M])`."""
        cfg = self.cfg
        _, m_len, dt_dim = h_bb.shape
        dtype = h_bb.dtype

        s = self._lin(rms_norm(h_bb, self.in_norm, cfg.dspark_rms_eps), self.proj_in, h16).float()
        if cond_tok_emb is not None:
            e = self._lin(rms_norm(cond_tok_emb.to(dtype), self.emb_norm, cfg.dspark_rms_eps), self.emb_proj, h16).float()
            s = s + e
        s = (s + self.slot_pos[:m_len].float().unsqueeze(0)).to(dtype)

        for ly in self.layers:
            s = ly(s, h16)

        s_norm = rms_norm(s, self.out_norm, cfg.dspark_rms_eps)
        surv_in = s_norm.detach() if detach_survival_in else s_norm
        surv_logits = self.survival(surv_in)

        delta = self._lin(s_norm, self.proj_out, h16).float()
        h_out = h_bb.float() + self.dspark_alpha.float().view(1, 1, dt_dim) * delta
        return h_out.to(dtype), surv_logits


class DFlash3CompactModel(nn.Module):
    """Full DFlash3-3L-Compact Backbone + 9.85 MiB Persisting-L2 Batched-Beam Refiner."""

    def __init__(self, cfg: DFlash3V12Config, use_grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        d = cfg.hidden_size
        self.register_buffer("h16", make_hadamard_16(torch.device("cpu"), torch.float32))

        self.fc = nn.Linear(cfg.num_taps * d, d, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(d))
        self.layers = nn.ModuleList([DFlash3Layer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(d))
        self.dspark = DFlash3L2BeamRefiner(cfg)

        # Frozen teacher embeddings & LM head (not exported in drafter safetensors!)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        self.embed_tokens.weight.requires_grad_(False)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def bind_teacher_io(self, embed_weight: torch.Tensor, lm_head_weight: torch.Tensor) -> None:
        with torch.no_grad():
            self.embed_tokens.weight.copy_(embed_weight.to(device=self.embed_tokens.weight.device, dtype=self.embed_tokens.weight.dtype))
            self.lm_head.weight.copy_(lm_head_weight.to(device=self.lm_head.weight.device, dtype=self.lm_head.weight.dtype))
        self.embed_tokens.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)

    def project_taps(self, taps: torch.Tensor) -> torch.Tensor:
        w_fc = wht16_nvfp4_fake_quant_ste(self.fc.weight, self.h16, enabled=self.cfg.qat_wht16_nvfp4)
        c = F.linear(taps, w_fc.to(taps.dtype))
        return rms_norm(c, self.hidden_norm, self.cfg.rms_norm_eps)

    def forward_backbone_multi_anchor(
        self,
        seq_taps: torch.Tensor,          # [B, L_full, 5 * D]
        anchor_positions: torch.Tensor,  # [B, A] int64
        anchor_ids: torch.Tensor,        # [B, A] int64
        ctx_len: int,
        block_size: int,
    ) -> torch.Tensor:
        """Multi-anchor reuse: projects `fc` & KV ONCE per sequence, drafts `[B*A, block_size-1, D]`."""
        bsz, l_full = seq_taps.shape[:2]
        if seq_taps.ndim == 4:
            seq_taps = seq_taps.reshape(bsz, l_full, -1)
        n_anc = int(anchor_positions.shape[1])
        l_ctx = min(int(ctx_len), int(self.cfg.sliding_window))
        blk_len = int(block_size)
        device = seq_taps.device

        c_all = self.project_taps(seq_taps)
        full_pos = torch.arange(0, l_full, dtype=torch.int64, device=device)

        anc_pos = anchor_positions.to(device=device, dtype=torch.int64)
        ctx_offsets = torch.arange(-l_ctx, 0, dtype=torch.int64, device=device)
        gather_idx = (anc_pos.unsqueeze(-1) + ctx_offsets[None, None, :]).clamp(0, l_full - 1)
        b_idx = torch.arange(bsz, dtype=torch.int64, device=device)[:, None, None]
        ctx_pos_2d = (anc_pos.unsqueeze(-1) + ctx_offsets[None, None, :]).reshape(bsz * n_anc, l_ctx)
        blk_pos_2d = anc_pos.reshape(bsz * n_anc, 1) + torch.arange(0, blk_len, dtype=torch.int64, device=device)[None, :]

        block_ids = torch.full((bsz * n_anc, blk_len), int(self.cfg.mask_token_id), dtype=torch.int64, device=device)
        block_ids[:, 0] = anchor_ids.reshape(bsz * n_anc).to(device=device, dtype=torch.int64)
        h = self.embed_tokens(block_ids).to(c_all.dtype)

        n_kvh = self.cfg.num_key_value_heads
        dh = self.cfg.head_dim
        for layer in self.layers:
            k_all, v_all = layer.project_ctx_kv(c_all, full_pos, self.h16)
            k_ctx = k_all[b_idx, gather_idx].reshape(bsz * n_anc, l_ctx, n_kvh, dh)
            v_ctx = v_all[b_idx, gather_idx].reshape(bsz * n_anc, l_ctx, n_kvh, dh)
            if self.use_grad_checkpoint and self.training:
                h = grad_checkpoint(
                    lambda h_in, kc, vc, _l=layer: _l(h_in, kc, vc, ctx_pos_2d, blk_pos_2d, self.h16),
                    h, k_ctx, v_ctx, use_reentrant=False,
                )
            else:
                h = layer(h, k_ctx, v_ctx, ctx_pos_2d, blk_pos_2d, self.h16)

        return rms_norm(h[:, 1:, :], self.norm, self.cfg.rms_norm_eps)

    def refine_beam(
        self,
        h_bb: torch.Tensor,               # [N, M, D]
        cond_token_ids: torch.Tensor,     # [N, M] int64 (-1 => zeros)
        detach_survival_in: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = cond_token_ids < 0
        c_emb = self.embed_tokens(cond_token_ids.clamp_min(0)).to(h_bb.dtype)
        c_emb = torch.where(mask.unsqueeze(-1), torch.zeros_like(c_emb), c_emb)
        return self.dspark(h_bb, c_emb, self.h16, detach_survival_in=detach_survival_in)

    def export_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
        """Exact `spark.cu` DFlash2 + `DSparkL2RefinerV10` + `EVICTSurvivalHead` tensor naming!"""
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": self.fc.weight.detach().to(dtype).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm.detach().to(dtype).cpu().contiguous(),
            "norm.weight": self.norm.detach().to(dtype).cpu().contiguous(),
        }
        for l_idx, ly in enumerate(self.layers):
            p = f"layers.{l_idx}"
            sd[f"{p}.input_layernorm.weight"] = ly.input_layernorm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = ly.post_attention_layernorm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = ly.q_norm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = ly.k_norm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = ly.q_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = ly.k_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = ly.v_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = ly.o_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.attention_conv.base_kernel"] = ly.attn_conv_base.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.attention_conv.kernel_projection.weight"] = ly.attn_conv_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp_conv.base_kernel"] = ly.mlp_conv_base.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp_conv.kernel_projection.weight"] = ly.mlp_conv_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = ly.gate_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = ly.up_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = ly.down_proj.weight.detach().to(dtype).cpu().contiguous()

        # Exact `DSparkL2RefinerV10` keys (verified in `src/model.cu:18829-18848`!)
        ds = self.dspark
        sd["dspark.in_norm.weight"] = ds.in_norm.detach().to(dtype).cpu().contiguous()
        sd["dspark.emb_norm.weight"] = ds.emb_norm.detach().to(dtype).cpu().contiguous()
        sd["dspark.out_norm.weight"] = ds.out_norm.detach().to(dtype).cpu().contiguous()
        sd["dspark.alpha"] = ds.dspark_alpha.detach().to(dtype).cpu().contiguous()
        sd["dspark.slot_pos"] = ds.slot_pos.detach().to(dtype).cpu().contiguous()
        sd["dspark.proj_in.weight"] = ds.proj_in.weight.detach().to(dtype).cpu().contiguous()
        sd["dspark.emb_proj.weight"] = ds.emb_proj.weight.detach().to(dtype).cpu().contiguous()
        sd["dspark.proj_out.weight"] = ds.proj_out.weight.detach().to(dtype).cpu().contiguous()
        for li, dl in enumerate(ds.layers):
            dp = f"dspark.layers.{li}"
            sd[f"{dp}.attn_norm.weight"] = dl.attn_norm.detach().to(dtype).cpu().contiguous()
            sd[f"{dp}.ffn_norm.weight"] = dl.ffn_norm.detach().to(dtype).cpu().contiguous()
            sd[f"{dp}.wqkv.weight"] = dl.wqkv.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{dp}.wo.weight"] = dl.wo.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{dp}.w_gate.weight"] = dl.w_gate.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{dp}.w_up.weight"] = dl.w_up.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{dp}.w_down.weight"] = dl.w_down.weight.detach().to(dtype).cpu().contiguous()

        # Calibrated EVICT Survival Head (`dspark_l2_survival_head_v12_kernel`)
        sv = ds.survival
        sd["survival.w1.weight"] = sv.w1.weight.detach().to(dtype).cpu().contiguous()
        sd["survival.w1.bias"] = sv.w1.bias.detach().to(torch.float32).cpu().contiguous()
        sd["survival.w2.weight"] = sv.w2.weight.detach().to(torch.float32).cpu().contiguous()
        sd["survival.w2.bias"] = sv.w2.bias.detach().to(torch.float32).cpu().contiguous()
        sd["survival.logit_scale"] = sv.logit_scale.detach().to(torch.float32).cpu().contiguous()
        sd["survival.logit_bias"] = sv.logit_bias.detach().to(torch.float32).cpu().contiguous()
        return sd

    def load_exported_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            def cp(dst: torch.Tensor, key: str) -> None:
                if key in sd:
                    dst.copy_(sd[key].to(device=dst.device, dtype=dst.dtype))

            cp(self.fc.weight, "fc.weight")
            cp(self.hidden_norm, "hidden_norm.weight")
            cp(self.norm, "norm.weight")
            for l_idx, ly in enumerate(self.layers):
                p = f"layers.{l_idx}"
                cp(ly.input_layernorm, f"{p}.input_layernorm.weight")
                cp(ly.post_attention_layernorm, f"{p}.post_attention_layernorm.weight")
                cp(ly.q_norm, f"{p}.self_attn.q_norm.weight")
                cp(ly.k_norm, f"{p}.self_attn.k_norm.weight")
                cp(ly.q_proj.weight, f"{p}.self_attn.q_proj.weight")
                cp(ly.k_proj.weight, f"{p}.self_attn.k_proj.weight")
                cp(ly.v_proj.weight, f"{p}.self_attn.v_proj.weight")
                cp(ly.o_proj.weight, f"{p}.self_attn.o_proj.weight")
                cp(ly.attn_conv_base, f"{p}.attention_conv.base_kernel")
                cp(ly.attn_conv_proj.weight, f"{p}.attention_conv.kernel_projection.weight")
                cp(ly.mlp_conv_base, f"{p}.mlp_conv.base_kernel")
                cp(ly.mlp_conv_proj.weight, f"{p}.mlp_conv.kernel_projection.weight")
                cp(ly.gate_proj.weight, f"{p}.mlp.gate_proj.weight")
                cp(ly.up_proj.weight, f"{p}.mlp.up_proj.weight")
                cp(ly.down_proj.weight, f"{p}.mlp.down_proj.weight")

            ds = self.dspark
            cp(ds.in_norm, "dspark.in_norm.weight")
            cp(ds.emb_norm, "dspark.emb_norm.weight")
            cp(ds.out_norm, "dspark.out_norm.weight")
            cp(ds.dspark_alpha, "dspark.alpha")
            cp(ds.slot_pos, "dspark.slot_pos")
            cp(ds.proj_in.weight, "dspark.proj_in.weight")
            cp(ds.emb_proj.weight, "dspark.emb_proj.weight")
            cp(ds.proj_out.weight, "dspark.proj_out.weight")
            for li, dl in enumerate(ds.layers):
                dp = f"dspark.layers.{li}"
                cp(dl.attn_norm, f"{dp}.attn_norm.weight")
                cp(dl.ffn_norm, f"{dp}.ffn_norm.weight")
                cp(dl.wqkv.weight, f"{dp}.wqkv.weight")
                cp(dl.wo.weight, f"{dp}.wo.weight")
                cp(dl.w_gate.weight, f"{dp}.w_gate.weight")
                cp(dl.w_up.weight, f"{dp}.w_up.weight")
                cp(dl.w_down.weight, f"{dp}.w_down.weight")

            sv = ds.survival
            cp(sv.w1.weight, "survival.w1.weight")
            cp(sv.w1.bias, "survival.w1.bias")
            cp(sv.w2.weight, "survival.w2.weight")
            cp(sv.w2.bias, "survival.w2.bias")
            cp(sv.logit_scale, "survival.logit_scale")
            cp(sv.logit_bias, "survival.logit_bias")

    def save_pretrained(
        self,
        out_dir: str | Path,
        extra_meta: Optional[Dict[str, str]] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        with open(out_p / "config.json", "w", encoding="utf-8") as fp:
            json.dump(self.cfg.to_config_dict(), fp, indent=2)
            fp.write("\n")

        sd = self.export_state_dict(dtype=dtype)
        total_params = sum(t.numel() for t in sd.values())
        est_nvfp4_mb = (total_params * 0.5625) / (1024 * 1024)
        meta = {
            "format": "pt",
            "trainer": "train_dflash3_v12",
            "arch": "DFlash3-3L-Compact",
            "all_sliding": str(self.cfg.all_sliding).lower(),
            "sliding_window": str(self.cfg.sliding_window),
            "qat_wht16_nvfp4": str(self.cfg.qat_wht16_nvfp4).lower(),
            "total_params": str(total_params),
            "est_nvfp4_mb": f"{est_nvfp4_mb:.2f}",
        }
        if extra_meta:
            meta.update({k: str(v) for k, v in extra_meta.items()})

        st_path = out_p / "model.safetensors"
        if HAS_SAFETENSORS:
            st_save_file(sd, str(st_path), metadata=meta)
        else:
            torch.save({"state_dict": sd, "metadata": meta}, st_path)
        size_mb = st_path.stat().st_size / (1024 * 1024)
        return {
            "dir": str(out_p),
            "safetensors_path": str(st_path),
            "num_tensors": len(sd),
            "total_params": total_params,
            "disk_mb": round(size_mb, 2),
            "est_nvfp4_gpu_mb": round(est_nvfp4_mb, 2),
        }


# ============================================================================
# 4. Stage 0: Structured Warm-Start Pruner (5L DFlash2 -> 3L DFlash3-Compact)
#    - Layers {0, 2, 4}
#    - Activation-Importance MLP Prune 12288 -> 6144
#    - Pairwise KV Head Fold 8 -> 4
#    - all_sliding = True, sliding_window = 2048
# ============================================================================
def _fold_kv_weight(
    w_src: torch.Tensor,      # [src_kv * hd, D]
    src_kv: int,
    dst_kv: int,
    head_dim: int,
    head_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fold `src_kv` KV heads into `dst_kv` KV heads via norm-preserving group fusion."""
    if src_kv == dst_kv:
        return w_src.clone()
    if src_kv % dst_kv != 0:
        raise ValueError(f"src_kv ({src_kv}) must be a multiple of dst_kv ({dst_kv})")
    group = src_kv // dst_kv
    wf = w_src.float().view(dst_kv, group, head_dim, -1)
    if head_weights is not None:
        hw = head_weights.float().view(dst_kv, group, 1, 1)
        hw = hw / hw.sum(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        # Weight each head in pair by its Frobenius energy so stronger head dominates cleanly
        e = wf.square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
        hw = e / e.sum(dim=1, keepdim=True)
    fused = (wf * hw).sum(dim=1)  # [dst_kv, hd, D]
    # Preserve per-head RMS energy after convex combination
    src_rms = wf.square().mean(dim=(1, 2, 3), keepdim=True).squeeze(1).sqrt().clamp_min(1e-8)
    dst_rms = fused.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    fused = fused * (src_rms / dst_rms)
    return fused.reshape(dst_kv * head_dim, -1).to(w_src.dtype)


@torch.no_grad()
def warm_start_prune_dflash2_to_dflash3(
    src_sd: Dict[str, torch.Tensor],
    dst_model: DFlash3CompactModel,
    calib_hidden: Optional[torch.Tensor] = None,  # optional [N_cal, D] activation samples for MLP importance!
    source_layer_indices: Sequence[int] = (0, 2, 4),
) -> Dict[str, Any]:
    """Structured warm-start pruner from 5L DFlash2 -> 3L DFlash3-Compact."""
    cfg = dst_model.cfg
    cfg.ensure_all_sliding()
    cfg.source_layer_indices = [int(i) for i in source_layer_indices]
    if len(source_layer_indices) != cfg.num_hidden_layers:
        raise ValueError(
            f"source_layer_indices ({source_layer_indices}) != num_hidden_layers ({cfg.num_hidden_layers})"
        )

    def copy_if(dst: torch.Tensor, key: str) -> bool:
        if key in src_sd and tuple(src_sd[key].shape) == tuple(dst.shape):
            dst.copy_(src_sd[key].to(device=dst.device, dtype=dst.dtype))
            return True
        return False

    copy_if(dst_model.fc.weight, "fc.weight")
    copy_if(dst_model.hidden_norm, "hidden_norm.weight")
    copy_if(dst_model.norm, "norm.weight")

    report: Dict[str, Any] = {"source_layers": list(source_layer_indices), "layer_stats": []}

    for new_l, old_l in enumerate(source_layer_indices):
        ly = dst_model.layers[new_l]
        sp = f"layers.{old_l}"

        copy_if(ly.input_layernorm, f"{sp}.input_layernorm.weight")
        copy_if(ly.post_attention_layernorm, f"{sp}.post_attention_layernorm.weight")
        copy_if(ly.q_norm, f"{sp}.self_attn.q_norm.weight")
        copy_if(ly.k_norm, f"{sp}.self_attn.k_norm.weight")
        copy_if(ly.q_proj.weight, f"{sp}.self_attn.q_proj.weight")
        copy_if(ly.o_proj.weight, f"{sp}.self_attn.o_proj.weight")
        copy_if(ly.attn_conv_base, f"{sp}.attention_conv.base_kernel")
        copy_if(ly.attn_conv_proj.weight, f"{sp}.attention_conv.kernel_projection.weight")
        copy_if(ly.mlp_conv_base, f"{sp}.mlp_conv.base_kernel")
        copy_if(ly.mlp_conv_proj.weight, f"{sp}.mlp_conv.kernel_projection.weight")

        # 1. Structured KV head fold (8 -> 4)
        k_key = f"{sp}.self_attn.k_proj.weight"
        v_key = f"{sp}.self_attn.v_proj.weight"
        src_kv_heads = cfg.num_key_value_heads
        if k_key in src_sd and v_key in src_sd:
            wk_src = src_sd[k_key].to(device=ly.k_proj.weight.device)
            wv_src = src_sd[v_key].to(device=ly.v_proj.weight.device)
            src_kv_heads = wk_src.shape[0] // cfg.head_dim
            head_imp = None
            if calib_hidden is not None and src_kv_heads != cfg.num_key_value_heads:
                x_cal = rms_norm(calib_hidden.to(wk_src.device), ly.input_layernorm, cfg.rms_norm_eps).float()
                k_act = F.linear(x_cal, wk_src.float()).view(-1, src_kv_heads, cfg.head_dim)
                v_act = F.linear(x_cal, wv_src.float()).view(-1, src_kv_heads, cfg.head_dim)
                head_imp = (k_act.abs().mean(dim=(0, 2)) * v_act.abs().mean(dim=(0, 2))).clamp_min(1e-6)
            ly.k_proj.weight.copy_(
                _fold_kv_weight(wk_src, src_kv_heads, cfg.num_key_value_heads, cfg.head_dim, head_imp).to(ly.k_proj.weight.dtype)
            )
            ly.v_proj.weight.copy_(
                _fold_kv_weight(wv_src, src_kv_heads, cfg.num_key_value_heads, cfg.head_dim, head_imp).to(ly.v_proj.weight.dtype)
            )

        # 2. Structured activation-importance MLP prune (12288 -> 6144)
        g_key = f"{sp}.mlp.gate_proj.weight"
        u_key = f"{sp}.mlp.up_proj.weight"
        d_key = f"{sp}.mlp.down_proj.weight"
        src_inter = cfg.intermediate_size
        if g_key in src_sd and u_key in src_sd and d_key in src_sd:
            wg = src_sd[g_key].to(device=ly.gate_proj.weight.device).float()
            wu = src_sd[u_key].to(device=ly.up_proj.weight.device).float()
            wd = src_sd[d_key].to(device=ly.down_proj.weight.device).float()
            src_inter = wg.shape[0]
            dst_inter = cfg.intermediate_size
            if src_inter > dst_inter:
                down_col_norm = wd.norm(dim=0).clamp_min(1e-8)
                if calib_hidden is not None:
                    x_cal = rms_norm(calib_hidden.to(wg.device), ly.post_attention_layernorm, cfg.rms_norm_eps).float()
                    mid_act = F.silu(F.linear(x_cal, wg)) * F.linear(x_cal, wu)
                    imp = mid_act.abs().mean(dim=0) * down_col_norm
                    imp_mode = "activation_importance"
                else:
                    imp = wg.norm(dim=1) * wu.norm(dim=1) * down_col_norm
                    imp_mode = "weight_norm_fallback"
                keep_idx = torch.topk(imp, k=dst_inter, largest=True, sorted=False).indices
                keep_idx = torch.sort(keep_idx).values  # ascending order preserves locality
                ly.gate_proj.weight.copy_(wg[keep_idx].to(ly.gate_proj.weight.dtype))
                ly.up_proj.weight.copy_(wu[keep_idx].to(ly.up_proj.weight.dtype))
                ly.down_proj.weight.copy_(wd[:, keep_idx].to(ly.down_proj.weight.dtype))
            else:
                imp_mode = "identity"
                ly.gate_proj.weight.copy_(wg[:dst_inter].to(ly.gate_proj.weight.dtype))
                ly.up_proj.weight.copy_(wu[:dst_inter].to(ly.up_proj.weight.dtype))
                ly.down_proj.weight.copy_(wd[:, :dst_inter].to(ly.down_proj.weight.dtype))
        else:
            imp_mode = "uninitialized"

        report["layer_stats"].append(
            {
                "new_layer": new_l,
                "src_layer": old_l,
                "kv_fold": f"{src_kv_heads}->{cfg.num_key_value_heads}",
                "mlp_prune": f"{src_inter}->{cfg.intermediate_size}",
                "mlp_mode": imp_mode,
                "sliding_window": cfg.sliding_window,
            }
        )

    # Guarantee zero-init residual alpha on 9.85 MiB L2 refiner
    dst_model.dspark.dspark_alpha.zero_()
    return report


# ============================================================================
# 5. Exact Top-64+Tail Teacher Extraction & Chunked Soft-KL + Streak-CE Loss
# ============================================================================
@torch.no_grad()
def compute_exact_teacher_top64_tail(
    h_final: torch.Tensor,    # [B, L, D]
    lm_head_w: torch.Tensor,  # [V, D]
    topk: int = 64,
    temp: float = 1.0,
    chunk_size: int = 512,
) -> Dict[str, torch.Tensor]:
    """Compute EXACT Top-K teacher probabilities + EXACT full-vocab residual tail bucket ONCE."""
    bsz, seq_len, dim = h_final.shape
    n_tok = bsz * seq_len
    device = h_final.device
    flat_h = h_final.reshape(n_tok, dim)
    inv_t = 1.0 / float(temp)
    k_eff = min(int(topk), int(lm_head_w.shape[0] - 1))

    top_ids = torch.empty((n_tok, k_eff), dtype=torch.int64, device=device)
    top_probs = torch.empty((n_tok, k_eff), dtype=torch.float32, device=device)
    p_tail = torch.empty(n_tok, dtype=torch.float32, device=device)
    log_p_tail = torch.empty(n_tok, dtype=torch.float32, device=device)
    y_top1 = torch.empty(n_tok, dtype=torch.int64, device=device)

    for off in range(0, n_tok, chunk_size):
        end = min(n_tok, off + chunk_size)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits = F.linear(flat_h[off:end].float(), lm_head_w.float())
        if abs(inv_t - 1.0) > 1e-7:
            logits.mul_(inv_t)
        lse = torch.logsumexp(logits, dim=-1)
        tv, ti = torch.topk(logits, k=k_eff, dim=-1, largest=True, sorted=True)
        pk = torch.exp((tv - lse.unsqueeze(-1)).clamp_max(0.0))
        sum_k = pk.sum(dim=-1)
        pt = (1.0 - sum_k).clamp_min(0.0)
        tot = (sum_k + pt).clamp_min(1e-12)
        pk = pk / tot.unsqueeze(-1)
        pt = pt / tot

        top_ids[off:end] = ti
        top_probs[off:end] = pk
        p_tail[off:end] = pt
        log_p_tail[off:end] = pt.clamp_min(1e-12).log()
        y_top1[off:end] = ti[:, 0]

    return {
        "top_ids": top_ids.view(bsz, seq_len, k_eff),
        "top_probs": top_probs.view(bsz, seq_len, k_eff),
        "p_tail": p_tail.view(bsz, seq_len),
        "log_p_tail": log_p_tail.view(bsz, seq_len),
        "y_top1": y_top1.view(bsz, seq_len),
    }


def compute_streak_position_weights(
    num_positions: int,
    gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Normalized per-position streak weights: `gamma^pos` with `1.75x` early boost on `pos 0..3`."""
    pos = torch.arange(num_positions, dtype=torch.float32, device=device)
    w = torch.pow(torch.full_like(pos, float(gamma)), pos)
    if early_positions > 0 and early_boost > 1.0:
        w = torch.where(pos < int(early_positions), w * float(early_boost), w)
    return w / w.mean().clamp_min(1e-8)


class _ChunkedDFlash3Top64TailKLStreakCE(torch.autograd.Function):
    """Exact Chunked `w_kl * Top-64+Tail Soft-KL (T=1.0) + w_ce * Streak-CE` over full V=262,144.

    Never materializes `[N, 262144]` logits! Peak VRAM = `chunk_size * V * 4B` (~256 MB at C=256).
    Supports per-token `kl_weights` and `ce_weights` (incorporating assistant mask & streak weights!).
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D]
        lm_head_w: torch.Tensor,    # [V, D] frozen
        top_ids: torch.Tensor,      # [N, K] int64
        top_probs: torch.Tensor,    # [N, K] float32
        p_tail: torch.Tensor,       # [N] float32
        log_p_tail: torch.Tensor,   # [N] float32
        y_top1: torch.Tensor,       # [N] int64
        kl_weights: torch.Tensor,   # [N] float32 (already normalized, 0 for masked positions)
        ce_weights: torch.Tensor,   # [N] float32 (already normalized, 0 for masked positions)
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        need_grad = h.requires_grad

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        argmax_ids = torch.empty(n_tok, dtype=torch.int64, device=device)
        grad_h = torch.zeros((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            c_len = end - off
            hc = h[off:end]
            ids_c = top_ids[off:end]
            probs_c = top_probs[off:end]
            pt_c = p_tail[off:end]
            lpt_c = log_p_tail[off:end]
            y1_c = y_top1[off:end]
            wk_c = kl_weights[off:end]
            wc_c = ce_weights[off:end]

            with torch.amp.autocast(device_type=device.type, enabled=False):
                logits = F.linear(hc.float(), lm_head_w.float())
                argmax_ids[off:end] = logits.argmax(dim=-1)

                lse_s = torch.logsumexp(logits, dim=-1)
                z_top = logits.gather(-1, ids_c)
                log_q_top = z_top - lse_s.unsqueeze(-1)
                q_top = torch.exp(log_q_top.clamp_max(0.0))
                z_y1 = logits.gather(-1, y1_c.unsqueeze(-1)).squeeze(-1)
                ce_c = lse_s - z_y1

                q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-7)
                log_q_tail = q_tail.log()

                kl_top = (probs_c * (probs_c.clamp_min(1e-30).log() - log_q_top)).sum(dim=-1)
                kl_tail = torch.where(pt_c > 1e-7, pt_c * (lpt_c - log_q_tail), torch.zeros_like(pt_c))
                kl_c = (kl_top + kl_tail).clamp_min(0.0)

                total_kl = total_kl + (wk_c * kl_c).sum()
                total_ce = total_ce + (wc_c * ce_c).sum()
                total_loss = total_loss + (wk_c * kl_c + wc_c * ce_c).sum()

                if need_grad and grad_h is not None:
                    logits.sub_(lse_s.unsqueeze(-1))
                    dq = torch.exp_(logits)
                    tail_ratio = torch.where(
                        pt_c > 1e-7,
                        (pt_c / q_tail).clamp_max(1e4),
                        torch.zeros_like(pt_c),
                    )
                    scale_all = wc_c + wk_c * (1.0 - tail_ratio)
                    dq.mul_(scale_all.unsqueeze(-1))
                    delta_top = wk_c.unsqueeze(-1) * (q_top * tail_ratio.unsqueeze(-1) - probs_c)
                    dq.scatter_add_(-1, ids_c, delta_top)
                    dq.scatter_add_(-1, y1_c.unsqueeze(-1), (-wc_c).unsqueeze(-1))
                    gh_c = torch.mm(dq, lm_head_w.float())
                    grad_h[off:end] = gh_c.to(h.dtype)

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        else:
            ctx.save_for_backward()
        ctx.mark_non_differentiable(total_kl, total_ce, argmax_ids)
        return total_loss, total_kl.detach(), total_ce.detach(), argmax_ids

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, *_unused: Any):
        saved = ctx.saved_tensors
        if not saved:
            return (None,) * 10
        (grad_h,) = saved
        return (grad_h * grad_loss.to(grad_h.dtype),) + (None,) * 9


def compute_dflash3_kl_streak_ce(
    h_draft: torch.Tensor,           # [N_blk, M, D]
    lm_head_w: torch.Tensor,         # [V, D]
    top_ids: torch.Tensor,           # [N_blk, M, K]
    top_probs: torch.Tensor,         # [N_blk, M, K]
    p_tail: torch.Tensor,            # [N_blk, M]
    log_p_tail: torch.Tensor,        # [N_blk, M]
    y_top1: torch.Tensor,            # [N_blk, M]
    valid_mask: torch.Tensor,        # [N_blk, M] float32 in {0, 1}
    w_kl: float = 0.80,
    w_ce: float = 0.20,
    gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    """Exact Stage-1/2 objective: `0.80 * Top-64+Tail Soft-KL + 0.20 * Streak-CE`."""
    n_blk, m_pos, dim = h_draft.shape
    streak_w = compute_streak_position_weights(
        m_pos, gamma=gamma, early_positions=early_positions, early_boost=early_boost, device=h_draft.device
    )
    vm = valid_mask.float()
    # Apply streak weights to BOTH CE (exact Streak-CE) and softly to KL (or uniform KL):
    # Keeping KL weighted by valid mask (mean=1) and CE weighted by streak_w * valid_mask (mean=1)!
    kl_raw = vm
    ce_raw = vm * streak_w[None, :]
    kl_norm = (kl_raw / kl_raw.sum().clamp_min(1.0)) * float(w_kl)
    ce_norm = (ce_raw / ce_raw.sum().clamp_min(1.0)) * float(w_ce)

    loss, kl_weighted, ce_weighted, argmax_flat = _ChunkedDFlash3Top64TailKLStreakCE.apply(
        h_draft.reshape(n_blk * m_pos, dim),
        lm_head_w,
        top_ids.reshape(n_blk * m_pos, -1),
        top_probs.reshape(n_blk * m_pos, -1),
        p_tail.reshape(n_blk * m_pos),
        log_p_tail.reshape(n_blk * m_pos),
        y_top1.reshape(n_blk * m_pos),
        kl_norm.reshape(n_blk * m_pos),
        ce_norm.reshape(n_blk * m_pos),
        int(chunk_size),
    )
    preds = argmax_flat.view(n_blk, m_pos)
    with torch.no_grad():
        corr = ((preds == y_top1) & (vm > 0.5)).float()
        e_n = min(early_positions, m_pos)
        acc_all = (corr.sum() / vm.sum().clamp_min(1.0)).item()
        acc_early = (corr[:, :e_n].sum() / vm[:, :e_n].sum().clamp_min(1.0)).item()
        kl_raw_val = (kl_weighted.item() / max(1e-8, float(w_kl))) if w_kl > 0 else 0.0
        ce_raw_val = (ce_weighted.item() / max(1e-8, float(w_ce))) if w_ce > 0 else 0.0
    return loss, {"loss": loss.item(), "kl": kl_raw_val, "ce": ce_raw_val, "acc_early": acc_early, "acc_all": acc_all}, preds


# ============================================================================
# 6. Zero-Disk-Dump Dataset Loader (`DF3R0001` & Legacy `CHTK0001` Memmap)
# ============================================================================
def _derive_v15_assistant_mask(tokens_2d: np.ndarray) -> np.ndarray:
    """Derive exact Tekken v15 assistant mask from `[/INST]=4` .. `</s>=2` boundaries for legacy CHTK0001."""
    n, seq_len = tokens_2d.shape
    mask = np.zeros((n, seq_len), dtype=np.uint8)
    for i in range(n):
        in_asst = False
        row = tokens_2d[i]
        for j in range(seq_len):
            t = int(row[j])
            if t == TOK_EINST:
                mask[i, j] = 0
                in_asst = True
            elif t in (TOK_BOS, TOK_INST):
                mask[i, j] = 0
                in_asst = False
            elif t == TOK_EOS:
                mask[i, j] = 1 if in_asst else 0
                in_asst = False
            else:
                mask[i, j] = 1 if in_asst else 0
    return mask


class DF3TokenShardDataset:
    """Zero-copy memmap reader for compact `DF3R0001` (~240 MB for 60M tokens!) or `CHTK0001` shards."""

    def __init__(self, shard_paths: Sequence[Path]) -> None:
        self.shards: List[Tuple[np.ndarray, np.ndarray]] = []
        self.offsets: List[int] = [0]
        self.seq_len: int = 0
        for sp in shard_paths:
            with open(sp, "rb") as fp:
                magic = fp.read(8)
            if magic == DF3R_MAGIC:
                hdr = read_df3r_header(sp)
                n, l = hdr["num_seqs"], hdr["seq_len"]
                tok_mm = np.memmap(sp, dtype="<u4", mode="r", offset=DF3R_HEADER_SIZE, shape=(n, l))
                msk_mm = np.memmap(sp, dtype=np.uint8, mode="r", offset=DF3R_HEADER_SIZE + n * l * 4, shape=(n, l))
                self.shards.append((tok_mm, msk_mm))
                self.seq_len = l
                self.offsets.append(self.offsets[-1] + n)
            elif magic == b"CHTK0001":
                with open(sp, "rb") as fp:
                    _, n, l, _v, _f, _r = struct.unpack("<8sIIIIQ", fp.read(32))
                tok_mm = np.memmap(sp, dtype="<i4", mode="r", offset=32, shape=(n, l))
                msk_arr = _derive_v15_assistant_mask(np.asarray(tok_mm))
                self.shards.append((tok_mm, msk_arr))
                self.seq_len = l
                self.offsets.append(self.offsets[-1] + n)
            else:
                raise ValueError(f"Unsupported shard magic {magic!r} in {sp}")
        self.total_seqs = self.offsets[-1]

    def __len__(self) -> int:
        return self.total_seqs

    def sample_batch(self, batch_size: int, rng: random.Random, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        idxs = [rng.randrange(self.total_seqs) for _ in range(batch_size)]
        tok_list = []
        msk_list = []
        for idx in idxs:
            # Find shard
            for s_i in range(len(self.shards)):
                if idx < self.offsets[s_i + 1]:
                    loc = idx - self.offsets[s_i]
                    tok_list.append(np.asarray(self.shards[s_i][0][loc], dtype=np.int64))
                    msk_list.append(np.asarray(self.shards[s_i][1][loc], dtype=np.uint8))
                    break
        toks = torch.from_numpy(np.stack(tok_list, axis=0)).to(device=device, dtype=torch.int64)
        msks = torch.from_numpy(np.stack(msk_list, axis=0)).to(device=device, dtype=torch.float32)
        return toks, msks


# ============================================================================
# 7. On-The-Fly Teacher 5-Tap + Exact Top-64+Tail Extractor (1x H200 141 GB!)
# ============================================================================
class OnTheFlyTeacherBase(nn.Module):
    """Abstract frozen teacher emitting 5 hidden taps + exact Top-64+Tail in-memory (0 disk dumps!)."""

    def get_embed_and_lm_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def extract_sequence(
        self,
        input_ids: torch.Tensor,  # [B, L]
        topk: int = 64,
        chunk_size: int = 512,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def extract_branch2_continuations(
        self,
        prefix_ids: torch.Tensor,   # [N_b2, L_pre]
        branch2_ids: torch.Tensor,  # [N_b2, K_b2] (starts with top-2@pos0!)
        topk: int = 64,
        chunk_size: int = 256,
    ) -> Dict[str, torch.Tensor]:
        """Run frozen teacher on `[prefix_ids, branch2_ids]` -> exact Top-K+Tail targets for Branch-2!"""
        full_ids = torch.cat([prefix_ids, branch2_ids], dim=1)
        out = self.extract_sequence(full_ids, topk=topk, chunk_size=chunk_size)
        l_pre = prefix_ids.shape[1]
        k_b2 = branch2_ids.shape[1]
        # Teacher at position `l_pre + j` predicts token `j + 1` of Branch-2!
        sl = slice(l_pre, l_pre + k_b2)
        return {
            "top_ids": out["top_ids"][:, sl, :],
            "top_probs": out["top_probs"][:, sl, :],
            "p_tail": out["p_tail"][:, sl],
            "log_p_tail": out["log_p_tail"][:, sl],
            "y_top1": out["y_top1"][:, sl],
        }


class SyntheticSmokeTeacher(OnTheFlyTeacherBase):
    """Tiny 6-layer causal transformer teacher for `--smoke-test` (CPU, exact 5-tap + Top-K+Tail!)."""

    def __init__(self, vocab_size: int = 512, hidden_size: int = 64, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.tap_layers = [0, 1, 2, 3, 5]
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=n_heads,
                    dim_feedforward=hidden_size * 2,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def get_embed_and_lm_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.embed.weight.detach(), self.lm_head.weight.detach()

    @torch.no_grad()
    def extract_sequence(
        self,
        input_ids: torch.Tensor,
        topk: int = 64,
        chunk_size: int = 512,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)
        h = self.embed(input_ids)
        taps: List[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            h = blk(h, src_mask=causal)
            if idx in self.tap_layers:
                taps.append(h)
        h_final = self.final_norm(h)
        taps_cat = torch.cat(taps, dim=-1)  # [B, L, 5 * D]
        dist_dict = compute_exact_teacher_top64_tail(h_final, self.lm_head.weight, topk=topk, chunk_size=chunk_size)
        dist_dict["taps"] = taps_cat
        dist_dict["h_final"] = h_final
        return dist_dict


class NemoChonkH200Teacher(OnTheFlyTeacherBase):
    """Frozen NemoChonk-Nano teacher (`~56 GiB` on 1x H200 141 GB) emitting 5 taps + Top-64+Tail in-memory."""

    def __init__(
        self,
        teacher_dir: str | Path,
        target_layer_ids: Sequence[int],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "Production H200 teacher extraction requires `transformers` installed on the H200 node. "
                "Use `--smoke-test` locally on CPU!"
            ) from exc

        self.target_layer_ids = [int(x) for x in target_layer_ids]
        self.model = AutoModelForCausalLM.from_pretrained(
            str(teacher_dir),
            torch_dtype=dtype,
            device_map={"": device},
            trust_remote_code=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def get_embed_and_lm_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.model.get_input_embeddings().weight.detach()
        lm = self.model.get_output_embeddings().weight.detach()
        return emb, lm

    @torch.no_grad()
    def extract_sequence(
        self,
        input_ids: torch.Tensor,
        topk: int = 64,
        chunk_size: int = 512,
    ) -> Dict[str, torch.Tensor]:
        out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # tuple of [B, L, D]
        taps = []
        for lid in self.target_layer_ids:
            idx = min(max(0, lid), len(hs) - 1)
            taps.append(hs[idx])
        taps_cat = torch.cat(taps, dim=-1)
        h_final = hs[-1]
        _, lm_w = self.get_embed_and_lm_head()
        dist_dict = compute_exact_teacher_top64_tail(h_final, lm_w, topk=topk, chunk_size=chunk_size)
        dist_dict["taps"] = taps_cat
        dist_dict["h_final"] = h_final
        return dist_dict


# ============================================================================
# 8. Multi-Anchor Sampling & Stage 1 / Stage 2 Training Steps
# ============================================================================
def sample_assistant_anchors(
    assistant_mask: torch.Tensor,  # [B, L] float32 in {0, 1}
    n_anchors: int,
    ctx_len: int,
    block_size: int,
    rng: random.Random,
) -> torch.Tensor:
    """Sample `A` anchor positions per sequence strictly inside valid assistant spans (`mask == 1`)."""
    bsz, seq_len = assistant_mask.shape
    lo = max(1, min(ctx_len, seq_len - block_size - 1))
    hi = max(lo + 1, seq_len - block_size)
    mask_cpu = assistant_mask.detach().cpu().numpy()
    out = torch.empty((bsz, n_anchors), dtype=torch.int64)
    for b in range(bsz):
        valid = [pos for pos in range(lo, hi) if mask_cpu[b, pos] > 0.5]
        if not valid:
            valid = list(range(lo, hi))
        if len(valid) >= n_anchors:
            chosen = rng.sample(valid, n_anchors)
        else:
            chosen = [rng.choice(valid) for _ in range(n_anchors)]
        chosen.sort()
        out[b] = torch.tensor(chosen, dtype=torch.int64)
    return out.to(assistant_mask.device)


def gather_anchor_targets(
    tokens: torch.Tensor,          # [B, L]
    assistant_mask: torch.Tensor,  # [B, L]
    teacher_out: Dict[str, torch.Tensor],
    anchor_pos: torch.Tensor,      # [B, A]
    block_size: int,
) -> Dict[str, torch.Tensor]:
    """Gather exact aligned targets for `M = block_size - 1` draft slots at each anchor `a`:
    - Anchor token fed at block pos 0: `x0 = tokens[b, a]` (or next verified token `tokens[b, a]`)
    - Draft slot `m` (`0..M-1`) predicts token `a + 1 + m`, whose teacher distribution is at `a + m`!
    """
    bsz, n_anc = anchor_pos.shape
    m_pos = block_size - 1
    device = tokens.device
    n_blk = bsz * n_anc
    b_rep = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n_anc).reshape(n_blk)
    a_flat = anchor_pos.reshape(n_blk)
    m_offs = torch.arange(m_pos, device=device).view(1, m_pos)

    # Teacher logits at position `a + m` predict token `a + 1 + m`
    t_pos = (a_flat.unsqueeze(1) + m_offs).clamp(0, tokens.shape[1] - 1)
    tgt_tok_pos = (a_flat.unsqueeze(1) + 1 + m_offs).clamp(0, tokens.shape[1] - 1)
    b_slot = b_rep.unsqueeze(1).expand(n_blk, m_pos)

    anchor_ids = tokens[b_rep, a_flat].view(bsz, n_anc)
    return {
        "anchor_ids": anchor_ids,
        "anchor_ids_flat": anchor_ids.reshape(n_blk),
        "top_ids": teacher_out["top_ids"][b_slot, t_pos],         # [N_blk, M, K]
        "top_probs": teacher_out["top_probs"][b_slot, t_pos],     # [N_blk, M, K]
        "p_tail": teacher_out["p_tail"][b_slot, t_pos],           # [N_blk, M]
        "log_p_tail": teacher_out["log_p_tail"][b_slot, t_pos],   # [N_blk, M]
        "y_top1": teacher_out["y_top1"][b_slot, t_pos],           # [N_blk, M]
        "gt_tokens": tokens[b_slot, tgt_tok_pos],                 # [N_blk, M]
        "valid_mask": assistant_mask[b_slot, tgt_tok_pos].float(),# [N_blk, M]
    }


def run_stage1_step(
    model: DFlash3CompactModel,
    teacher: OnTheFlyTeacherBase,
    tokens: torch.Tensor,
    assistant_mask: torch.Tensor,
    anchors_per_seq: int,
    ctx_len: int,
    block_size: int,
    topk: int,
    lm_chunk_size: int,
    rng: random.Random,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage 1: On-the-fly 5-tap + Top-64+Tail extraction -> `DFlash3-3L` QAT backbone loss."""
    teacher_out = teacher.extract_sequence(tokens, topk=topk, chunk_size=lm_chunk_size)
    anc_pos = sample_assistant_anchors(assistant_mask, anchors_per_seq, ctx_len, block_size, rng)
    tgts = gather_anchor_targets(tokens, assistant_mask, teacher_out, anc_pos, block_size)

    h_draft = model.forward_backbone_multi_anchor(
        teacher_out["taps"], anc_pos, tgts["anchor_ids"], ctx_len=ctx_len, block_size=block_size
    )
    loss, stats, _ = compute_dflash3_kl_streak_ce(
        h_draft=h_draft,
        lm_head_w=model.lm_head.weight,
        top_ids=tgts["top_ids"],
        top_probs=tgts["top_probs"],
        p_tail=tgts["p_tail"],
        log_p_tail=tgts["log_p_tail"],
        y_top1=tgts["y_top1"],
        valid_mask=tgts["valid_mask"],
        w_kl=0.80,
        w_ce=0.20,
        gamma=0.85,
        early_positions=4,
        early_boost=1.75,
        chunk_size=lm_chunk_size,
    )
    stats["block_size"] = float(block_size)
    return loss, stats


def run_stage2_step(
    model: DFlash3CompactModel,
    teacher: OnTheFlyTeacherBase,
    tokens: torch.Tensor,
    assistant_mask: torch.Tensor,
    anchors_per_seq: int,
    ctx_len: int,
    block_size: int,
    topk: int,
    lm_chunk_size: int,
    rng: random.Random,
    ss_prob: float = 0.35,
    branch2_weight: float = 0.35,
    survival_weight: float = 0.15,
    branch2_len: int = 4,
    branch2_max_samples: int = 8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage 2: Joint 9.85 MiB L2-Beam Refiner + Explicit Branch-2 Soft-KL + EVICT Survival BCE."""
    device = tokens.device
    teacher_out = teacher.extract_sequence(tokens, topk=topk, chunk_size=lm_chunk_size)
    anc_pos = sample_assistant_anchors(assistant_mask, anchors_per_seq, ctx_len, block_size, rng)
    tgts = gather_anchor_targets(tokens, assistant_mask, teacher_out, anc_pos, block_size)

    # 1. Single backbone pass -> shared h_bb [N_blk, M, D]
    h_bb = model.forward_backbone_multi_anchor(
        teacher_out["taps"], anc_pos, tgts["anchor_ids"], ctx_len=ctx_len, block_size=block_size
    )
    n_blk, m_pos, _ = h_bb.shape

    # Backbone argmax predictions for scheduled-sampling prefix construction (no extra graph)
    with torch.no_grad():
        bb_preds = torch.empty((n_blk, m_pos), dtype=torch.int64, device=device)
        flat_bb = h_bb.reshape(n_blk * m_pos, -1)
        for off in range(0, n_blk * m_pos, lm_chunk_size):
            end = min(n_blk * m_pos, off + lm_chunk_size)
            bb_preds.view(-1)[off:end] = F.linear(flat_bb[off:end].float(), model.lm_head.weight.float()).argmax(dim=-1)

    # 2. Primary beam conditioning prefix: 65% teacher-forced + 35% scheduled-sampling!
    tf_cond = torch.empty((n_blk, m_pos), dtype=torch.int64, device=device)
    tf_cond[:, 0] = tgts["anchor_ids_flat"]
    if m_pos > 1:
        tf_cond[:, 1:] = tgts["y_top1"][:, :-1]

    ss_mask = (torch.rand((n_blk, m_pos), device=device) < float(ss_prob))
    ss_mask[:, 0] = False  # anchor x_0 is always exact verified token!
    ss_shifted = torch.empty_like(tf_cond)
    ss_shifted[:, 0] = tgts["anchor_ids_flat"]
    if m_pos > 1:
        ss_shifted[:, 1:] = bb_preds[:, :-1]
    prim_cond = torch.where(ss_mask, ss_shifted, tf_cond)

    h_ref_prim, surv_logits_prim = model.refine_beam(h_bb, prim_cond, detach_survival_in=False)
    loss_prim, st_prim, preds_prim = compute_dflash3_kl_streak_ce(
        h_draft=h_ref_prim,
        lm_head_w=model.lm_head.weight,
        top_ids=tgts["top_ids"],
        top_probs=tgts["top_probs"],
        p_tail=tgts["p_tail"],
        log_p_tail=tgts["log_p_tail"],
        y_top1=tgts["y_top1"],
        valid_mask=tgts["valid_mask"],
        w_kl=0.80,
        w_ce=0.20,
        gamma=0.85,
        early_positions=4,
        early_boost=1.75,
        chunk_size=lm_chunk_size,
    )

    # 3. Explicit Branch-2 (`top-2@pos0`) Continuation Soft-KL!
    #    Takes teacher's 2nd-best token at slot 0 (`top_ids[:, 0, 1]`), runs frozen teacher
    #    on `[prefix, top2@pos0, b2_draft_1..K-1]` to get TRUE on-policy Branch-2 continuation
    #    distributions, and trains the L2 Causal Refiner to sharpen Branch-2 stems on Prose!
    k_b2 = min(int(branch2_len), m_pos - 1)
    loss_b2 = torch.zeros((), dtype=torch.float32, device=device)
    b2_acc = 0.0
    if k_b2 >= 1 and branch2_weight > 0.0 and tgts["top_ids"].shape[-1] >= 2:
        n_b2 = min(n_blk, int(branch2_max_samples))
        sel_idx = torch.randperm(n_blk, device=device)[:n_b2]
        bsz, n_anc = anc_pos.shape
        b_idx_sel = sel_idx // n_anc
        a_idx_sel = anc_pos.reshape(n_blk)[sel_idx]

        # Build aligned prefixes [n_b2, pre_len] ending at anchor `a` (inclusive!)
        pre_len = min(ctx_len, int(a_idx_sel.min().item()) + 1)
        pre_offs = torch.arange(-pre_len + 1, 1, dtype=torch.int64, device=device)
        pre_pos = (a_idx_sel.unsqueeze(1) + pre_offs.unsqueeze(0)).clamp(0, tokens.shape[1] - 1)
        prefix_ids = tokens[b_idx_sel.unsqueeze(1), pre_pos]  # [n_b2, pre_len]

        # Branch-2 continuation tokens: slot 0 = top-2@pos0, subsequent slots from bb_preds
        b2_root = tgts["top_ids"][sel_idx, 0, 1]  # [n_b2]
        b2_seq = torch.empty((n_b2, k_b2), dtype=torch.int64, device=device)
        b2_seq[:, 0] = b2_root
        if k_b2 > 1:
            b2_seq[:, 1:] = bb_preds[sel_idx, 1:k_b2]

        b2_teacher = teacher.extract_branch2_continuations(prefix_ids, b2_seq, topk=topk, chunk_size=lm_chunk_size)

        # Feed Branch-2 conditioning `[anchor, top2@pos0, b2_y1, ...]` into 2L Causal Refiner
        b2_cond = torch.empty((n_b2, k_b2 + 1), dtype=torch.int64, device=device)
        b2_cond[:, 0] = tgts["anchor_ids_flat"][sel_idx]
        b2_cond[:, 1] = b2_root
        if k_b2 > 1:
            b2_cond[:, 2:] = b2_teacher["y_top1"][:, : k_b2 - 1]

        h_ref_b2, _ = model.refine_beam(h_bb[sel_idx, : k_b2 + 1, :], b2_cond, detach_survival_in=True)
        # Supervise slots 1..k_b2 (continuations conditioned on top-2@pos0!) with Soft-KL!
        loss_b2, st_b2, _ = compute_dflash3_kl_streak_ce(
            h_draft=h_ref_b2[:, 1:, :],
            lm_head_w=model.lm_head.weight,
            top_ids=b2_teacher["top_ids"],
            top_probs=b2_teacher["top_probs"],
            p_tail=b2_teacher["p_tail"],
            log_p_tail=b2_teacher["log_p_tail"],
            y_top1=b2_teacher["y_top1"],
            valid_mask=torch.ones((n_b2, k_b2), dtype=torch.float32, device=device),
            w_kl=0.85,
            w_ce=0.15,
            gamma=0.85,
            early_positions=min(4, k_b2),
            early_boost=1.50,
            chunk_size=lm_chunk_size,
        )
        b2_acc = st_b2["acc_all"]

    # 4. Calibrated BCE Survival Loss for EVICT Tree Allocation
    with torch.no_grad():
        y_surv = (preds_prim == tgts["y_top1"]).float()  # exact empirical acceptance target in {0, 1}
    vm = tgts["valid_mask"].float()
    bce_per_tok = F.binary_cross_entropy_with_logits(surv_logits_prim.float(), y_surv, reduction="none")
    loss_surv = (bce_per_tok * vm).sum() / vm.sum().clamp_min(1.0)
    with torch.no_grad():
        p_surv = torch.sigmoid(surv_logits_prim.float())
        surv_brier = (((p_surv - y_surv) ** 2) * vm).sum() / vm.sum().clamp_min(1.0)

    total_loss = loss_prim + float(branch2_weight) * loss_b2 + float(survival_weight) * loss_surv
    stats = {
        "loss": total_loss.item(),
        "prim_loss": loss_prim.item(),
        "prim_kl": st_prim["kl"],
        "prim_ce": st_prim["ce"],
        "acc_early": st_prim["acc_early"],
        "acc_all": st_prim["acc_all"],
        "b2_loss": loss_b2.item(),
        "b2_acc": b2_acc,
        "surv_bce": loss_surv.item(),
        "surv_brier": surv_brier.item(),
        "alpha_abs_mean": model.dspark.dspark_alpha.detach().abs().mean().item(),
    }
    return total_loss, stats


# ============================================================================
# 9. Full 3-Stage Training Orchestrator & `--smoke-test`
# ============================================================================
def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def run_training_pipeline(
    cfg: DFlash3V12Config,
    teacher: OnTheFlyTeacherBase,
    train_ds: DF3TokenShardDataset,
    out_dir: Path,
    device: torch.device,
    src_dflash2_sd: Optional[Dict[str, torch.Tensor]] = None,
    anchors_per_seq: int = 12,
    ctx_len: int = 2048,
    batch_size: int = 2,
    stage1_steps: int = 18000,
    stage2_steps: int = 6000,
    lr_stage1: float = 2e-4,
    lr_stage2_refiner: float = 3e-4,
    lr_stage2_backbone: float = 3e-5,
    topk: int = 64,
    lm_chunk_size: int = 256,
    p_b24: float = 0.20,
    ss_prob: float = 0.35,
    branch2_weight: float = 0.35,
    survival_weight: float = 0.15,
    use_grad_checkpoint: bool = True,
    log_every: int = 25,
    seed: int = 20261229,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)

    model = DFlash3CompactModel(cfg, use_grad_checkpoint=use_grad_checkpoint).to(device)
    emb_w, lm_w = teacher.get_embed_and_lm_head()
    model.bind_teacher_io(emb_w, lm_w)

    # --- Stage 0: Warm-Start Pruner ---
    prune_report: Dict[str, Any] = {}
    if src_dflash2_sd is not None:
        cal_toks, _ = train_ds.sample_batch(min(2, len(train_ds)), rng, device)
        cal_out = teacher.extract_sequence(cal_toks, topk=min(topk, cfg.vocab_size - 1), chunk_size=lm_chunk_size)
        with torch.no_grad():
            # Project taps through source fc to build realistic activation calibration vectors!
            w_fc_src = src_dflash2_sd.get("fc.weight")
            if w_fc_src is not None and tuple(w_fc_src.shape) == tuple(model.fc.weight.shape):
                calib_h = F.linear(cal_out["taps"].reshape(-1, w_fc_src.shape[1]).float(), w_fc_src.to(device).float())
            else:
                calib_h = cal_out["h_final"].reshape(-1, cfg.hidden_size).float()
        prune_report = warm_start_prune_dflash2_to_dflash3(
            src_dflash2_sd, model, calib_hidden=calib_h[:256], source_layer_indices=cfg.source_layer_indices
        )
        print(f"[Stage 0] Warm-Start Pruner complete: {json.dumps(prune_report)}", flush=True)

    # --- Stage 1: DFlash3-3L Backbone Training (QAT from step 0, B=16 80% / B=24 20%) ---
    backbone_params = [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("dspark.")
    ]
    refiner_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n.startswith("dspark.")
    ]
    for p in refiner_params:
        p.requires_grad_(False)

    opt1 = torch.optim.AdamW(backbone_params, lr=lr_stage1, betas=(0.9, 0.95), weight_decay=0.01)
    s1_history: List[Dict[str, float]] = []
    b16_cnt = 0
    b24_cnt = 0

    model.train()
    for step in range(stage1_steps):
        lr_cur = _cosine_lr(step, stage1_steps, lr_stage1, warmup_steps=max(1, stage1_steps // 20))
        for pg in opt1.param_groups:
            pg["lr"] = lr_cur

        # Exact 80% B=16 / 20% B=24 mixed block-size schedule
        use_b24 = (rng.random() < p_b24) and (train_ds.seq_len > cfg.max_block_size + 4)
        blk_sz = cfg.max_block_size if use_b24 else cfg.block_size
        if use_b24:
            b24_cnt += 1
        else:
            b16_cnt += 1

        toks, msks = train_ds.sample_batch(batch_size, rng, device)
        opt1.zero_grad(set_to_none=True)
        loss, stats = run_stage1_step(
            model=model,
            teacher=teacher,
            tokens=toks,
            assistant_mask=msks,
            anchors_per_seq=anchors_per_seq,
            ctx_len=min(ctx_len, cfg.sliding_window, max(4, train_ds.seq_len - blk_sz - 2)),
            block_size=blk_sz,
            topk=min(topk, cfg.vocab_size - 1),
            lm_chunk_size=lm_chunk_size,
            rng=rng,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone_params, 1.0)
        opt1.step()
        s1_history.append(stats)

        if (step + 1) % log_every == 0 or (step + 1) == stage1_steps:
            print(
                f"  [Stage 1 {step + 1:5d}/{stage1_steps}] B={blk_sz:2d} lr={lr_cur:.2e} "
                f"loss={stats['loss']:.4f} kl={stats['kl']:.4f} ce={stats['ce']:.4f} "
                f"acc_early={stats['acc_early']:.3f} acc_all={stats['acc_all']:.3f}",
                flush=True,
            )

    # --- Stage 2: Joint 9.85 MiB L2-Beam Refiner + Branch-2 Calibration + EVICT Survival BCE ---
    for p in refiner_params:
        p.requires_grad_(True)
    # Give dspark_alpha a tiny non-zero nudge only if strictly zero after init?
    # Note: dspark_alpha starts at 0.0 and receives exact non-zero gradient via `dL/d_alpha = dL/dh * delta`
    # on step 1 -> naturally opens without any step-0 disruption!
    opt2 = torch.optim.AdamW(
        [
            {"params": refiner_params, "lr": lr_stage2_refiner, "weight_decay": 0.01},
            {"params": backbone_params, "lr": lr_stage2_backbone, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )
    s2_history: List[Dict[str, float]] = []

    for step in range(stage2_steps):
        scale = _cosine_lr(step, stage2_steps, 1.0, warmup_steps=max(1, stage2_steps // 15))
        opt2.param_groups[0]["lr"] = lr_stage2_refiner * scale
        opt2.param_groups[1]["lr"] = lr_stage2_backbone * scale

        use_b24 = (rng.random() < p_b24) and (train_ds.seq_len > cfg.max_block_size + 4)
        blk_sz = cfg.max_block_size if use_b24 else cfg.block_size

        toks, msks = train_ds.sample_batch(batch_size, rng, device)
        opt2.zero_grad(set_to_none=True)
        loss, stats = run_stage2_step(
            model=model,
            teacher=teacher,
            tokens=toks,
            assistant_mask=msks,
            anchors_per_seq=anchors_per_seq,
            ctx_len=min(ctx_len, cfg.sliding_window, max(4, train_ds.seq_len - blk_sz - 2)),
            block_size=blk_sz,
            topk=min(topk, cfg.vocab_size - 1),
            lm_chunk_size=lm_chunk_size,
            rng=rng,
            ss_prob=ss_prob,
            branch2_weight=branch2_weight,
            survival_weight=survival_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone_params + refiner_params, 1.0)
        opt2.step()
        s2_history.append(stats)

        if (step + 1) % log_every == 0 or (step + 1) == stage2_steps:
            print(
                f"  [Stage 2 {step + 1:5d}/{stage2_steps}] B={blk_sz:2d} "
                f"loss={stats['loss']:.4f} prim_kl={stats['prim_kl']:.4f} b2_loss={stats['b2_loss']:.4f} "
                f"surv_bce={stats['surv_bce']:.4f} brier={stats['surv_brier']:.4f} "
                f"alpha={stats['alpha_abs_mean']:.4f}",
                flush=True,
            )

    # --- Export final model.safetensors + config.json ---
    export_info = model.save_pretrained(out_dir, extra_meta={"stage1_steps": str(stage1_steps), "stage2_steps": str(stage2_steps)})
    summary = {
        "prune_report": prune_report,
        "stage1_b16_steps": b16_cnt,
        "stage1_b24_steps": b24_cnt,
        "stage1_first": s1_history[0] if s1_history else {},
        "stage1_last": s1_history[-1] if s1_history else {},
        "stage2_first": s2_history[0] if s2_history else {},
        "stage2_last": s2_history[-1] if s2_history else {},
        "export": export_info,
    }
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
        fp.write("\n")
    return summary


def run_smoke_test() -> Dict[str, Any]:
    """Complete CPU smoke test exercising ALL 3 stages + warm-start pruner + safetensors export/reload!"""
    from gen_dflash3_rollouts import write_df3r_shard

    device = torch.device("cpu")
    torch.manual_seed(1234)
    rng = random.Random(1234)

    # Tiny synthetic dimensions preserving exact ratios (24Q->8Q / 4KV->2KV, inter 128->64, d=64, dspark=32!)
    cfg = DFlash3V12Config(
        num_hidden_layers=3,
        source_layer_indices=[0, 2, 4],
        hidden_size=64,
        intermediate_size=64,      # Pruned from 128 -> 64!
        num_attention_heads=8,
        num_key_value_heads=2,     # Folded from 4 -> 2!
        head_dim=8,
        conv_kernel_size=4,
        conv_group_size=16,
        block_size=16,
        max_block_size=24,
        mask_token_id=15,
        vocab_size=256,
        sliding_window=32,
        all_sliding=True,
        target_layer_ids=[0, 1, 2, 3, 5],
        dspark_dim=32,
        dspark_layers=2,
        dspark_q_heads=4,
        dspark_kv_heads=2,
        dspark_head_dim=8,
        dspark_ff=64,
        dspark_max_slots=24,
        dspark_init_alpha=0.0,
        survival_hidden=16,
        qat_wht16_nvfp4=True,
    )

    # Synthetic 5-layer DFlash2 checkpoint to exercise Stage-0 warm-start pruner (`{0, 2, 4}`, inter 128->64, KV 4->2)!
    src_sd: Dict[str, torch.Tensor] = {
        "fc.weight": torch.randn(64, 5 * 64) * 0.02,
        "hidden_norm.weight": torch.ones(64),
        "norm.weight": torch.ones(64),
    }
    for l_idx in range(5):
        p = f"layers.{l_idx}"
        src_sd[f"{p}.input_layernorm.weight"] = torch.ones(64)
        src_sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(64)
        src_sd[f"{p}.self_attn.q_norm.weight"] = torch.ones(8)
        src_sd[f"{p}.self_attn.k_norm.weight"] = torch.ones(8)
        src_sd[f"{p}.self_attn.q_proj.weight"] = torch.randn(64, 64) * 0.02
        src_sd[f"{p}.self_attn.k_proj.weight"] = torch.randn(32, 64) * 0.02  # 4 KV heads * hd=8
        src_sd[f"{p}.self_attn.v_proj.weight"] = torch.randn(32, 64) * 0.02
        src_sd[f"{p}.self_attn.o_proj.weight"] = torch.randn(64, 64) * 0.02
        src_sd[f"{p}.attention_conv.base_kernel"] = torch.zeros(2, 4, 64)
        src_sd[f"{p}.attention_conv.base_kernel"][:, 0, :] = 1.0
        src_sd[f"{p}.attention_conv.kernel_projection.weight"] = torch.randn(2 * 4 * 4, 64) * 0.02
        src_sd[f"{p}.mlp_conv.base_kernel"] = torch.zeros(2, 4, 64)
        src_sd[f"{p}.mlp_conv.base_kernel"][:, 0, :] = 1.0
        src_sd[f"{p}.mlp_conv.kernel_projection.weight"] = torch.randn(2 * 4 * 4, 64) * 0.02
        src_sd[f"{p}.mlp.gate_proj.weight"] = torch.randn(128, 64) * 0.02   # 128 -> pruned to 64!
        src_sd[f"{p}.mlp.up_proj.weight"] = torch.randn(128, 64) * 0.02
        src_sd[f"{p}.mlp.down_proj.weight"] = torch.randn(64, 128) * 0.02

    teacher = SyntheticSmokeTeacher(vocab_size=256, hidden_size=64, n_layers=6, n_heads=4).to(device)

    with tempfile.TemporaryDirectory(prefix="df3_v12_smoke_") as td:
        td_p = Path(td)
        # Build synthetic DF3R0001 shard with exact Tekken v15 [/INST] boundary & ZERO EOS padding
        seqs, masks = [], []
        for _ in range(8):
            seq = [TOK_BOS, TOK_INST] + [rng.randint(40, 250) for _ in range(12)] + [TOK_EINST]
            msk = [0] * len(seq)
            rem = 64 - len(seq)
            seq.extend([rng.randint(40, 250) for _ in range(rem - 1)] + [TOK_EOS])
            msk.extend([1] * rem)
            seqs.append(seq)
            masks.append(msk)
        shard_path = td_p / "smoke_train_0000.bin"
        write_df3r_shard(shard_path, seqs, masks, seq_len=64, vocab_size=256)
        ds = DF3TokenShardDataset([shard_path])

        out_dir = td_p / "exported_dflash3"
        summary = run_training_pipeline(
            cfg=cfg,
            teacher=teacher,
            train_ds=ds,
            out_dir=out_dir,
            device=device,
            src_dflash2_sd=src_sd,
            anchors_per_seq=4,
            ctx_len=24,
            batch_size=2,
            stage1_steps=6,
            stage2_steps=4,
            lr_stage1=1e-3,
            lr_stage2_refiner=2e-3,
            lr_stage2_backbone=2e-4,
            topk=32,
            lm_chunk_size=32,
            p_b24=0.35,
            use_grad_checkpoint=False,
            log_every=2,
            seed=20261229,
        )

        # Verify exported safetensors reloads cleanly with exact keys & finite weights!
        assert (out_dir / "config.json").is_file()
        assert (out_dir / "model.safetensors").is_file()
        reloaded_sd = (
            st_load_file(str(out_dir / "model.safetensors"))
            if HAS_SAFETENSORS
            else torch.load(out_dir / "model.safetensors", map_location="cpu", weights_only=False)["state_dict"]
        )
        m_reload = DFlash3CompactModel(cfg)
        m_reload.load_exported_state_dict(reloaded_sd)
        for k, v in reloaded_sd.items():
            assert torch.isfinite(v).all(), f"Non-finite weight in exported tensor {k}"
        # Verify required spark.cu DFlash2 + DSparkL2RefinerV10 + Survival keys exist!
        required_keys = [
            "fc.weight", "hidden_norm.weight", "norm.weight",
            "layers.0.self_attn.k_proj.weight", "layers.2.mlp.gate_proj.weight",
            "dspark.in_norm.weight", "dspark.proj_in.weight", "dspark.emb_proj.weight",
            "dspark.proj_out.weight", "dspark.alpha", "dspark.slot_pos",
            "dspark.layers.0.wqkv.weight", "dspark.layers.1.w_down.weight",
            "survival.w1.weight", "survival.w2.weight", "survival.logit_scale", "survival.logit_bias",
        ]
        for rk in required_keys:
            assert rk in reloaded_sd, f"Missing required exported key: {rk}"
        assert tuple(reloaded_sd["layers.0.self_attn.k_proj.weight"].shape) == (16, 64)
        assert tuple(reloaded_sd["layers.0.mlp.gate_proj.weight"].shape) == (64, 64)

        print(
            f"[SMOKE-TEST PASS] train_dflash3_v12.py | tensors={summary['export']['num_tensors']} | "
            f"stage1_loss={summary['stage1_last']['loss']:.4f} | "
            f"stage2_loss={summary['stage2_last']['loss']:.4f} | "
            f"surv_bce={summary['stage2_last']['surv_bce']:.4f}",
            flush=True,
        )
        return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DFlash3-3L-Compact + 9.85 MiB L2-Beam Refiner Trainer (v12)")
    ap.add_argument("--smoke-test", action="store_true", help="Run tiny synthetic CPU 3-stage smoke test")
    ap.add_argument("--teacher-dir", type=str, default="", help="Path to frozen NemoChonk-Nano teacher weights")
    ap.add_argument("--init-dflash2-dir", type=str, default="", help="Path to 5L NemoChonk-Nano-DFlash2 warm-start dir")
    ap.add_argument("--data-dir", type=str, default="", help="Directory containing DF3R0001/CHTK0001 .bin train shards")
    ap.add_argument("--out-dir", type=str, default="runs/dflash3_3l_compact_v12", help="Output directory")
    ap.add_argument("--anchors-per-seq", type=int, default=12, help="Multi-anchor reuse A per sequence (default 12)")
    ap.add_argument("--ctx-len", type=int, default=2048, help="Sliding context window length (default 2048)")
    ap.add_argument("--batch-size", type=int, default=4, help="Sequences per step on 1x H200 141 GB")
    ap.add_argument("--stage1-steps", type=int, default=18000, help="Stage 1 backbone training steps")
    ap.add_argument("--stage2-steps", type=int, default=6000, help="Stage 2 joint L2-beam refiner + survival steps")
    ap.add_argument("--lr-stage1", type=float, default=2e-4)
    ap.add_argument("--lr-stage2-refiner", type=float, default=3e-4)
    ap.add_argument("--lr-stage2-backbone", type=float, default=3e-5)
    ap.add_argument("--topk", type=int, default=64, help="Exact Top-K+Tail support size (default 64)")
    ap.add_argument("--lm-chunk-size", type=int, default=256, help="LM head chunk size for low-VRAM Soft-KL")
    ap.add_argument("--p-b24", type=float, default=0.20, help="Fraction of steps using B=24 vs B=16 (default 0.20)")
    ap.add_argument("--ss-prob", type=float, default=0.35, help="Stage-2 scheduled sampling prefix prob (default 0.35)")
    ap.add_argument("--branch2-weight", type=float, default=0.35, help="Branch-2 continuation Soft-KL weight")
    ap.add_argument("--survival-weight", type=float, default=0.15, help="EVICT survival BCE calibration weight")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261229)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return 0

    if not args.teacher_dir or not args.data_dir:
        raise SystemExit("ERROR: --teacher-dir and --data-dir are required (or pass --smoke-test).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DFlash3V12Config()
    cfg.ensure_all_sliding()

    src_sd: Optional[Dict[str, torch.Tensor]] = None
    if args.init_dflash2_dir:
        init_p = Path(args.init_dflash2_dir)
        st_files = sorted(init_p.glob("*.safetensors"))
        if st_files and HAS_SAFETENSORS:
            src_sd = {}
            for sf in st_files:
                src_sd.update(st_load_file(str(sf)))
        cfg_p = init_p / "config.json"
        if cfg_p.is_file():
            d2 = json.loads(cfg_p.read_text(encoding="utf-8"))
            sub = d2.get("dflash_config", {}) if isinstance(d2.get("dflash_config"), dict) else {}
            merged = {**d2, **sub}
            if "target_layer_ids" in merged:
                cfg.target_layer_ids = [int(x) for x in merged["target_layer_ids"]]
            if "mask_token_id" in merged:
                cfg.mask_token_id = int(merged["mask_token_id"])
            if "rope_theta" in merged:
                cfg.rope_theta = float(merged["rope_theta"])
            if "tap_mode" in merged:
                cfg.tap_mode = str(merged["tap_mode"])

    data_p = Path(args.data_dir)
    shard_paths = sorted(data_p.glob("*train*.bin"))
    if not shard_paths:
        shard_paths = sorted(data_p.glob("*.bin"))
    if not shard_paths:
        raise SystemExit(f"ERROR: No .bin shards found in {data_p}")
    train_ds = DF3TokenShardDataset(shard_paths)

    teacher = NemoChonkH200Teacher(args.teacher_dir, cfg.target_layer_ids, device=device)
    summary = run_training_pipeline(
        cfg=cfg,
        teacher=teacher,
        train_ds=train_ds,
        out_dir=Path(args.out_dir),
        device=device,
        src_dflash2_sd=src_sd,
        anchors_per_seq=args.anchors_per_seq,
        ctx_len=args.ctx_len,
        batch_size=args.batch_size,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        lr_stage1=args.lr_stage1,
        lr_stage2_refiner=args.lr_stage2_refiner,
        lr_stage2_backbone=args.lr_stage2_backbone,
        topk=args.topk,
        lm_chunk_size=args.lm_chunk_size,
        p_b24=args.p_b24,
        ss_prob=args.ss_prob,
        branch2_weight=args.branch2_weight,
        survival_weight=args.survival_weight,
        log_every=args.log_every,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
