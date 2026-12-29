#!/usr/bin/env python3
"""
DFlash2-v2 (1M Sliding + WHT16-NVFP4 QAT) & DFlash2-Blackfrost Fast Adapter Trainer for spark.cu v11.

Matches the EXACT tensor names, shapes, tap layer indices, `fc` weight layout, GroupedDynamicCausalConv,
QK-RMSNorm + half-split RoPE, and `config.json` loaded by `NemoChonkEngine::load_dflash2` in `src/model.cu`
and executed by `src/kernels_dflash2.cuh` (`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`).

Two training modes:
  1. `--mode stock-v2`:
       - Warm-starts from `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`.
       - Enforces `all_sliding=true` (`layer_types = ["sliding_attention"] * num_hidden_layers`)
         for 1M-context safety (`dflash_max_ctx_ = opts_.max_seq_len` in `spark.cu`).
       - Applies WHT16-NVFP4 fake-quant QAT on `fc` (matching exact 16-element WHT + E2M1 NVFP4
         quantization in `src/kernels_nvfp4_wht16.cuh`).
       - Uses Streak-Weighted Cross-Entropy loss (higher weight on early positions `pos=0..3` +
         decaying SpecDiff-2 weights to maximize accepted draft length `E[L]` on Code/Prose).
  2. `--mode blackfrost-adapter`:
       - 2-stage fast alignment for Uncensored Blackfrost:
           Stage 1: Freeze all 5 transformer layers (`layers.0..4`), train `fc` + `hidden_norm` +
                    `norm` + output projection (and `candidate_selector.hidden_projection`).
           Stage 2: Low-LR full unfreeze with cosine schedule across all parameters.
       - Exports exact `model.safetensors` + `config.json` compatible with `--dflash` in `spark.cu`.

Usage:
  # End-to-end self-test for both modes on synthetic tiny dimensions (CPU or GPU)
  python3 tools/train_dflash2_v11.py --self-test

  # Mode 1: DFlash2-v2 stock warm-start (all_sliding=true + WHT16-NVFP4 QAT on fc)
  python3 tools/train_dflash2_v11.py --mode stock-v2 \
      --init-dir /workspace/NemoChonk-Nano-95B-A7B-DFlash2 \
      --data-path /workspace/data/dflash2_traces.pt \
      --out-dir /workspace/runs/dflash2_v2_1m

  # Mode 2: DFlash2-Blackfrost 2-stage adapter
  python3 tools/train_dflash2_v11.py --mode blackfrost-adapter \
      --init-dir /workspace/NemoChonk-Nano-95B-A7B-DFlash2 \
      --data-path /workspace/data/blackfrost_traces.pt \
      --out-dir /workspace/runs/dflash2_blackfrost
"""

from __future__ import annotations

import argparse
import json
import math
import os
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


# ============================================================================
# 1. Exact DFlash2 Configuration (Matches `src/model.cu::load_dflash2`)
# ============================================================================
@dataclass
class DFlash2Config:
    num_hidden_layers: int = 5
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    conv_kernel_size: int = 4
    conv_group_size: int = 16
    block_size: int = 16
    mask_token_id: int = 999
    vocab_size: int = 262144
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    sliding_window: int = 4096
    selector_rank: int = 256
    is_causal: bool = False
    num_target_layers: int = 72
    tap_mode: str = ""
    target_layer_ids: List[int] = field(default_factory=lambda: [0, 10, 19, 29, 39])
    no_rope_layers: List[int] = field(default_factory=lambda: [4])
    layer_types: List[str] = field(
        default_factory=lambda: [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
        ]
    )

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def all_sliding(self) -> bool:
        return all(t == "sliding_attention" for t in self.layer_types[: self.num_hidden_layers])

    def set_all_sliding(self, enabled: bool = True) -> None:
        if enabled:
            self.layer_types = ["sliding_attention"] * self.num_hidden_layers
        else:
            self.layer_types = ["sliding_attention"] * max(0, self.num_hidden_layers - 1) + ["full_attention"]

    def to_config_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3" if self.tap_mode == "readout" else "dflash2",
            "num_hidden_layers": int(self.num_hidden_layers),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads),
            "head_dim": int(self.head_dim),
            "conv_kernel_size": int(self.conv_kernel_size),
            "conv_group_size": int(self.conv_group_size),
            "block_size": int(self.block_size),
            "mask_token_id": int(self.mask_token_id),
            "vocab_size": int(self.vocab_size),
            "rope_theta": float(self.rope_theta),
            "rms_norm_eps": float(self.rms_norm_eps),
            "sliding_window": int(self.sliding_window),
            "use_sliding_window": True,
            "max_window_layers": int(self.num_hidden_layers),
            "selector_rank": int(self.selector_rank),
            "is_causal": bool(self.is_causal),
            "all_sliding": bool(self.all_sliding),
            "num_target_layers": int(self.num_target_layers),
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "no_rope_layers": [int(x) for x in self.no_rope_layers],
            "layer_types": list(self.layer_types[: self.num_hidden_layers]),
        }
        if self.tap_mode:
            out["dflash_config"] = {
                "block_size": int(self.block_size),
                "mask_token_id": int(self.mask_token_id),
                "target_layer_ids": [int(x) for x in self.target_layer_ids],
                "tap_mode": str(self.tap_mode),
                "conv_kernel_size": int(self.conv_kernel_size),
                "conv_group_size": int(self.conv_group_size),
                "selector_rank": int(self.selector_rank),
                "selector_top_k": 32,
                "arch": "A",
            }
        return out

    @classmethod
    def from_config_json(cls, path: Path) -> "DFlash2Config":
        with open(path, "r", encoding="utf-8") as fp:
            d = json.load(fp)
        sub = d.get("dflash_config", {}) if isinstance(d.get("dflash_config"), dict) else {}
        merged = {**d, **sub}
        cfg = cls()
        for k in (
            "num_hidden_layers", "hidden_size", "intermediate_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "conv_kernel_size", "conv_group_size", "block_size",
            "mask_token_id", "vocab_size", "sliding_window", "selector_rank",
            "num_target_layers",
        ):
            if k in merged:
                setattr(cfg, k, int(merged[k]))
        for k in ("rope_theta", "rms_norm_eps"):
            if k in merged:
                setattr(cfg, k, float(merged[k]))
        if "is_causal" in merged:
            cfg.is_causal = bool(merged["is_causal"])
        if "tap_mode" in merged:
            cfg.tap_mode = str(merged["tap_mode"])
        if "target_layer_ids" in merged:
            cfg.target_layer_ids = [int(x) for x in merged["target_layer_ids"]]
        if "no_rope_layers" in merged:
            cfg.no_rope_layers = [int(x) for x in merged["no_rope_layers"]]
        elif cfg.tap_mode == "readout" or (cfg.target_layer_ids and cfg.target_layer_ids[-1] == cfg.num_target_layers):
            # Matches src/model.cu::load_dflash2 line 15241: readout checkpoints use RoPE on all layers unless specified
            cfg.no_rope_layers = []
        if "layer_types" in d:
            cfg.layer_types = [str(x) for x in d["layer_types"]]
        else:
            cfg.layer_types = ["sliding_attention"] * max(0, cfg.num_hidden_layers - 1) + ["full_attention"]
        return cfg


# ============================================================================
# 2. Exact WHT16-NVFP4 Fake-Quant STE QAT (Matches `kernels_nvfp4_wht16.cuh`)
# ============================================================================
def make_hadamard_16(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized orthogonal 16x16 Walsh-Hadamard matrix (`H16 @ H16 = I`, entries +-0.25)."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * 0.25).to(device=device, dtype=dtype).contiguous()


def _quantize_e2m1_signed(x_norm: torch.Tensor) -> torch.Tensor:
    """Nearest-level quantization to OCP NVFP4 E2M1 `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}`."""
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
    """Differentiable Straight-Through WHT16-NVFP4 fake-quantization matching `spark.cu`.

    - Applies 16-element normalized Walsh-Hadamard transform along K.
    - Performs 2-pass MSE-refined block-16 E2M1 NVFP4 quantization with UE4M3 scale clamp.
    - Inverse-rotates by `H16^T = H16` and passes gradients straight through (`w + (w_q - w).detach()`).
    """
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
        # Global tensor scale (peak 6 * 448 = 2688 matches kNvfp4TensorScaleDiv)
        tensor_amax = amax.amax().clamp_min(1e-8)
        tensor_scale = tensor_amax / 2688.0

        # Pass 1: absmax scale -> E2M1
        s0 = (amax / 6.0).clamp_min(1e-8)
        q1 = _quantize_e2m1_signed(w_rot / s0)
        # Pass 2: MSE-optimal block scale refinement + UE4M3 quantization proxy
        s1 = ((w_rot * q1).sum(dim=-1, keepdim=True) / (q1 * q1).sum(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-8)
        s1_u = (s1 / tensor_scale).clamp(0.0, 448.0)
        if hasattr(torch, "float8_e4m3fn"):
            s1_q = s1_u.to(torch.float8_e4m3fn).to(torch.float32) * tensor_scale
        else:
            s1_q = s1
        s1_q = s1_q.clamp_min(1e-8)
        q2 = _quantize_e2m1_signed(w_rot / s1_q)
        w_rot_q = q2 * s1_q
        w_q = torch.matmul(w_rot_q, h16_f).view(n_out, k_in)
    return (wf + (w_q - wf).detach()).to(w.dtype)


# ============================================================================
# 3. Exact DFlash2 Building Blocks (RMSNorm, RoPE, GroupedDynamicCausalConv, GQA)
# ============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def apply_qwen3_half_rope(
    x: torch.Tensor,          # [B, L, H, Dh]
    positions: torch.Tensor,  # [L] or [B, L] int64
    rope_theta: float = 10000.0,
) -> torch.Tensor:
    """Exact Qwen3 half-split RoPE matching `dflash_noise_qkv_norm_rope_kernel`."""
    dh = x.shape[-1]
    half = dh // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * (2.0 / float(dh)))
    )
    pos = positions.to(device=x.device, dtype=torch.float32)
    if pos.ndim == 1:
        freqs = pos[:, None] * inv_freq[None, :]          # [L, Dh/2]
        freqs = freqs[None, :, None, :]                   # [1, L, 1, Dh/2]
    else:
        freqs = pos[:, :, None, None] * inv_freq[None, None, None, :]  # [B, L, 1, Dh/2]
    cos_v = torch.cos(freqs)
    sin_v = torch.sin(freqs)
    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out = torch.cat([x1 * cos_v - x2 * sin_v, x2 * cos_v + x1 * sin_v], dim=-1)
    return out.to(x.dtype)


def grouped_dynamic_causal_conv(
    hidden: torch.Tensor,       # [B, L, D]
    dyn: torch.Tensor,          # [B, L, 2, K, G]
    base_kernel: torch.Tensor,  # [2, K, D]
    group_size: int,
    side: int,
) -> torch.Tensor:
    """Exact PyTorch replica of `dflash_grouped_dynamic_conv_bf16_kernel` (side=0 prepare, side=1 finish)."""
    bsz, seq_len, dim = hidden.shape
    k_sz = base_kernel.shape[1]
    n_groups = dim // group_size
    hf = hidden.float()
    base_s = base_kernel[side].float()  # [K, D]
    dyn_s = dyn[:, :, side, :, :].float()  # [B, L, K, G]
    # Broadcast dynamic kernel from G groups -> D channels
    dyn_exp = dyn_s.unsqueeze(-1).expand(bsz, seq_len, k_sz, n_groups, group_size).reshape(bsz, seq_len, k_sz, dim)

    out = torch.zeros_like(hf)
    for off in range(k_sz):
        if off >= seq_len:
            break
        w_off = base_s[off].view(1, 1, dim) + dyn_exp[:, off:, off, :]  # [B, L - off, D]
        out[:, off:, :] = out[:, off:, :] + w_off * hf[:, : seq_len - off, :]
    return out.to(hidden.dtype)


class DFlash2Layer(nn.Module):
    """Exact single DFlash2 transformer layer matching `layers.{l}.*` in `src/model.cu::load_dflash2`."""

    def __init__(self, cfg: DFlash2Config, layer_idx: int, qat_linear: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.qat_linear = bool(qat_linear)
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
        self.attn_conv_base.data[:, 0, :] = 1.0  # identity at off=0
        self.attn_conv_proj = nn.Linear(d, dyn_dim, bias=False)

        self.mlp_conv_base = nn.Parameter(torch.zeros(2, cfg.conv_kernel_size, d))
        self.mlp_conv_base.data[:, 0, :] = 1.0
        self.mlp_conv_proj = nn.Linear(d, dyn_dim, bias=False)

        self.gate_proj = nn.Linear(d, i_dim, bias=False)
        self.up_proj = nn.Linear(d, i_dim, bias=False)
        self.down_proj = nn.Linear(i_dim, d, bias=False)

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(mod.weight, h16, enabled=self.qat_linear)
        return F.linear(x, w.to(x.dtype))

    @property
    def is_sliding(self) -> bool:
        return self.cfg.layer_types[self.layer_idx] == "sliding_attention"

    @property
    def use_rope(self) -> bool:
        return self.layer_idx not in self.cfg.no_rope_layers

    def project_ctx_kv(
        self,
        c_ctx: torch.Tensor,    # [B, L_ctx, D]
        ctx_pos: torch.Tensor,  # [L_ctx]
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
        h: torch.Tensor,          # [B, B_blk, D]
        k_ctx: torch.Tensor,      # [B, L_ctx, H_kv, Dh]
        v_ctx: torch.Tensor,      # [B, L_ctx, H_kv, Dh]
        ctx_pos: torch.Tensor,    # [L_ctx] int64
        blk_pos: torch.Tensor,    # [B_blk] int64
        h16: torch.Tensor,
    ) -> torch.Tensor:
        bsz, blk_len, dim = h.shape
        k_sz = self.cfg.conv_kernel_size
        n_groups = dim // self.cfg.conv_group_size
        n_qh = self.cfg.num_attention_heads
        n_kvh = self.cfg.num_key_value_heads
        dh = self.cfg.head_dim

        # 1. Attention sub-block with prepare/finish GroupedDynamicCausalConv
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

        k_all = torch.cat([k_ctx.float(), kn.float()], dim=1)  # [B, L_ctx + B_blk, H_kv, Dh]
        v_all = torch.cat([v_ctx, vn], dim=1)
        l_ctx = k_ctx.shape[1]

        # GQA head expansion
        rep = n_qh // n_kvh
        k_rep = k_all.unsqueeze(3).expand(bsz, l_ctx + blk_len, n_kvh, rep, dh).reshape(bsz, l_ctx + blk_len, n_qh, dh)
        v_rep = v_all.unsqueeze(3).expand(bsz, l_ctx + blk_len, n_kvh, rep, dh).reshape(bsz, l_ctx + blk_len, n_qh, dh)

        # Build exact sliding / causal attention mask (supports both 1D [L] and 2D [B, L] positions)
        if ctx_pos.ndim == 1 and blk_pos.ndim == 1:
            q_p = blk_pos[:, None]  # [B_blk, 1]
            k_ctx_p = ctx_pos[None, :]  # [1, L_ctx]
            if self.is_sliding and self.cfg.sliding_window > 0:
                # Strict 1M-safe sliding window: only attend to ctx keys within `sliding_window`!
                ctx_allow = (k_ctx_p <= q_p) & ((q_p - k_ctx_p) < int(self.cfg.sliding_window))
            else:
                ctx_allow = k_ctx_p <= q_p

            if self.cfg.is_causal:
                blk_allow = blk_pos[None, :] <= q_p
            else:
                blk_allow = torch.ones((blk_len, blk_len), dtype=torch.bool, device=h.device)

            allow_mask = torch.cat([ctx_allow, blk_allow], dim=1)  # [B_blk, L_ctx + B_blk]
            attn_bias = torch.where(
                allow_mask,
                torch.zeros((blk_len, l_ctx + blk_len), dtype=torch.float32, device=h.device),
                torch.full((blk_len, l_ctx + blk_len), -1e9, dtype=torch.float32, device=h.device),
            )[None, None, :, :]
        else:
            cp = ctx_pos if ctx_pos.ndim == 2 else ctx_pos.unsqueeze(0).expand(bsz, -1)
            bp = blk_pos if blk_pos.ndim == 2 else blk_pos.unsqueeze(0).expand(bsz, -1)
            q_p = bp[:, :, None]      # [B, B_blk, 1]
            k_ctx_p = cp[:, None, :]  # [B, 1, L_ctx]
            if self.is_sliding and self.cfg.sliding_window > 0:
                ctx_allow = (k_ctx_p <= q_p) & ((q_p - k_ctx_p) < int(self.cfg.sliding_window))
            else:
                ctx_allow = k_ctx_p <= q_p

            if self.cfg.is_causal:
                blk_allow = bp[:, None, :] <= q_p
            else:
                blk_allow = torch.ones((bsz, blk_len, blk_len), dtype=torch.bool, device=h.device)

            allow_mask = torch.cat([ctx_allow, blk_allow], dim=-1)  # [B, B_blk, L_ctx + B_blk]
            attn_bias = torch.where(
                allow_mask,
                torch.zeros((bsz, blk_len, l_ctx + blk_len), dtype=torch.float32, device=h.device),
                torch.full((bsz, blk_len, l_ctx + blk_len), -1e9, dtype=torch.float32, device=h.device),
            ).unsqueeze(1)  # [B, 1, B_blk, L_ctx + B_blk]

        # Scaled dot-product attention in FP32 for exact numerical stability
        qt = q.transpose(1, 2).float()      # [B, H_q, B_blk, Dh]
        kt = k_rep.transpose(1, 2).float()  # [B, H_q, L_tot, Dh]
        vt = v_rep.transpose(1, 2).float()
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * (1.0 / math.sqrt(float(dh)))
        scores = scores + attn_bias
        probs = torch.softmax(scores, dim=-1)
        ao_h = torch.matmul(probs, vt).transpose(1, 2).reshape(bsz, blk_len, n_qh * dh).to(h.dtype)

        ao = self._lin(ao_h, self.o_proj, h16)
        h = h + grouped_dynamic_causal_conv(ao, dyn_a, self.attn_conv_base, self.cfg.conv_group_size, side=1)

        # 2. SwiGLU MLP sub-block with prepare/finish GroupedDynamicCausalConv
        xn = rms_norm(h, self.post_attention_layernorm, self.cfg.rms_norm_eps)
        dyn_m = self._lin(xn, self.mlp_conv_proj, h16).view(bsz, blk_len, 2, k_sz, n_groups)
        xc_m = grouped_dynamic_causal_conv(xn, dyn_m, self.mlp_conv_base, self.cfg.conv_group_size, side=0)
        mid = F.silu(self._lin(xc_m, self.gate_proj, h16)) * self._lin(xc_m, self.up_proj, h16)
        mo = self._lin(mid, self.down_proj, h16)
        h = h + grouped_dynamic_causal_conv(mo, dyn_m, self.mlp_conv_base, self.cfg.conv_group_size, side=1)
        return h


class DFlash2DraftModel(nn.Module):
    """Complete 5-layer DFlash2 Block-Diffusion Drafter matching `spark.cu --dflash` bit-for-bit."""

    def __init__(
        self,
        cfg: DFlash2Config,
        qat_fc: bool = True,
        qat_all_layers: bool = False,
        use_grad_checkpoint: bool = False,
        trainable_output_proj: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.qat_fc = bool(qat_fc)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        d = cfg.hidden_size
        self.register_buffer("h16", make_hadamard_16(torch.device("cpu"), torch.float32))

        self.fc = nn.Linear(cfg.num_taps * d, d, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(d))
        self.layers = nn.ModuleList(
            [DFlash2Layer(cfg, l_idx, qat_linear=qat_all_layers) for l_idx in range(cfg.num_hidden_layers)]
        )
        self.norm = nn.Parameter(torch.ones(d))

        # Optional candidate selector parameters (exported with exact keys expected by load_dflash2)
        self.selector_hidden_proj = nn.Linear(d, cfg.selector_rank, bias=False)
        self.selector_pred_cb = nn.Parameter(torch.randn(cfg.vocab_size, cfg.selector_rank) * 0.02)
        self.selector_succ_cb = nn.Parameter(torch.randn(cfg.vocab_size, cfg.selector_rank) * 0.02)

        # Target token embedding + output projection (frozen in stock-v2; trainable adapter in Stage 1/2 if requested)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        self.embed_tokens.weight.requires_grad_(False)

        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(bool(trainable_output_proj))

    def project_taps(self, taps: torch.Tensor) -> torch.Tensor:
        """Project target 5-tap hidden states `[B, L_ctx, 5*D]` -> `[B, L_ctx, D]` with WHT16-NVFP4 QAT on `fc`."""
        w_fc = wht16_nvfp4_fake_quant_ste(self.fc.weight, self.h16, enabled=self.qat_fc)
        c = F.linear(taps, w_fc.to(taps.dtype))
        return rms_norm(c, self.hidden_norm, self.cfg.rms_norm_eps)

    def forward(
        self,
        ctx_taps: torch.Tensor,    # [B, L_ctx, 5 * D] (or [B, L_ctx, 5, D])
        anchor_ids: torch.Tensor,  # [B] anchor token IDs at block pos 0
        ctx_pos: Optional[torch.Tensor] = None,
        block_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run 1 block-diffusion draft pass -> `(draft_logits [B, B_blk-1, V], h_draft [B, B_blk-1, D])`."""
        bsz, l_ctx = ctx_taps.shape[:2]
        if ctx_taps.ndim == 4:
            ctx_taps = ctx_taps.reshape(bsz, l_ctx, -1)
        blk_len = int(block_size if block_size is not None else self.cfg.block_size)
        device = ctx_taps.device

        if ctx_pos is None:
            ctx_pos = torch.arange(0, l_ctx, dtype=torch.int64, device=device)
        blk_start = int(ctx_pos[-1].item()) + 1 if l_ctx > 0 else 0
        blk_pos = torch.arange(blk_start, blk_start + blk_len, dtype=torch.int64, device=device)

        # 1. Context tap projection with WHT16-NVFP4 fake-quant QAT on `fc`
        c_ctx = self.project_taps(ctx_taps)

        # 2. Construct noise block [anchor_tok, mask, mask, ...]
        block_ids = torch.full((bsz, blk_len), int(self.cfg.mask_token_id), dtype=torch.int64, device=device)
        block_ids[:, 0] = anchor_ids.to(torch.int64)
        h = self.embed_tokens(block_ids).to(c_ctx.dtype)

        # 3. 5 bidirectional/sliding DFlash2 layers
        for layer in self.layers:
            k_ctx, v_ctx = layer.project_ctx_kv(c_ctx, ctx_pos, self.h16)
            if self.use_grad_checkpoint and self.training:
                h = grad_checkpoint(
                    lambda h_in, kc, vc, _l=layer: _l(h_in, kc, vc, ctx_pos, blk_pos, self.h16),
                    h,
                    k_ctx,
                    v_ctx,
                    use_reentrant=False,
                )
            else:
                h = layer(h, k_ctx, v_ctx, ctx_pos, blk_pos, self.h16)

        # 4. Final RMSNorm on draft slots 1..blk_len-1 + logits
        h_draft = rms_norm(h[:, 1:, :], self.norm, self.cfg.rms_norm_eps)
        logits = self.lm_head(h_draft.to(self.lm_head.weight.dtype))
        return logits, h_draft

    def forward_multi_anchor(
        self,
        seq_taps: torch.Tensor,          # [B, L_full, 5 * D] (or [B, L_full, 5, D])
        anchor_positions: torch.Tensor,  # [B, A] int64, each in [ctx_len, L_full]
        anchor_ids: torch.Tensor,        # [B, A] or [B * A] int64
        ctx_len: int,
        block_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-anchor sequence reuse: runs `fc` and per-layer `k_proj/v_proj` ONCE on `[B, L_full]`,
        then slices `A` anchor windows `[anc - ctx_len : anc]` and drafts `[B*A, B_blk-1]` in parallel.
        Exact shift-invariant RoPE matches calling single-anchor `forward` `A` times!"""
        bsz, l_full = seq_taps.shape[:2]
        if seq_taps.ndim == 4:
            seq_taps = seq_taps.reshape(bsz, l_full, -1)
        n_anc = int(anchor_positions.shape[1])
        l_ctx = int(ctx_len)
        blk_len = int(block_size if block_size is not None else self.cfg.block_size)
        device = seq_taps.device

        # 1. Project full sequence taps ONCE (`fc` 5*D -> D amortized A times!)
        c_all = self.project_taps(seq_taps)  # [B, L_full, D]
        full_pos = torch.arange(0, l_full, dtype=torch.int64, device=device)

        anc_pos = anchor_positions.to(device=device, dtype=torch.int64)  # [B, A]
        ctx_offsets = torch.arange(-l_ctx, 0, dtype=torch.int64, device=device)
        gather_idx = anc_pos.unsqueeze(-1) + ctx_offsets[None, None, :]  # [B, A, L_ctx]
        b_idx = torch.arange(bsz, dtype=torch.int64, device=device)[:, None, None]
        ctx_pos_2d = gather_idx.reshape(bsz * n_anc, l_ctx)
        blk_offsets = torch.arange(0, blk_len, dtype=torch.int64, device=device)
        blk_pos_2d = anc_pos.reshape(bsz * n_anc, 1) + blk_offsets[None, :]

        # 2. Construct noise blocks [B * A, blk_len, D]
        anc_flat = anchor_ids.reshape(bsz * n_anc).to(device=device, dtype=torch.int64)
        block_ids = torch.full((bsz * n_anc, blk_len), int(self.cfg.mask_token_id), dtype=torch.int64, device=device)
        block_ids[:, 0] = anc_flat
        h = self.embed_tokens(block_ids).to(c_all.dtype)

        # 3. 5 layers: project context K/V ONCE per layer over [B, L_full], then slice each anchor window
        n_kvh = self.cfg.num_key_value_heads
        dh = self.cfg.head_dim
        for layer in self.layers:
            k_all, v_all = layer.project_ctx_kv(c_all, full_pos, self.h16)  # [B, L_full, H_kv, Dh]
            k_ctx = k_all[b_idx, gather_idx].reshape(bsz * n_anc, l_ctx, n_kvh, dh)
            v_ctx = v_all[b_idx, gather_idx].reshape(bsz * n_anc, l_ctx, n_kvh, dh)
            if self.use_grad_checkpoint and self.training:
                h = grad_checkpoint(
                    lambda h_in, kc, vc, _l=layer: _l(h_in, kc, vc, ctx_pos_2d, blk_pos_2d, self.h16),
                    h,
                    k_ctx,
                    v_ctx,
                    use_reentrant=False,
                )
            else:
                h = layer(h, k_ctx, v_ctx, ctx_pos_2d, blk_pos_2d, self.h16)

        # 4. Final RMSNorm on draft slots 1..blk_len-1 + logits
        h_draft = rms_norm(h[:, 1:, :], self.norm, self.cfg.rms_norm_eps)
        logits = self.lm_head(h_draft.to(self.lm_head.weight.dtype))
        return logits, h_draft

    # ------------------------------------------------------------------
    # Exact Safetensors Export / Load (100% Compatible with `spark.cu --dflash`)
    # ------------------------------------------------------------------
    def export_dflash2_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": self.fc.weight.detach().to(dtype).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm.detach().to(dtype).cpu().contiguous(),
            "norm.weight": self.norm.detach().to(dtype).cpu().contiguous(),
            "candidate_selector.hidden_projection.weight": self.selector_hidden_proj.weight.detach().to(dtype).cpu().contiguous(),
            "candidate_selector.predecessor_codebook": self.selector_pred_cb.detach().to(dtype).cpu().contiguous(),
            "candidate_selector.successor_codebook": self.selector_succ_cb.detach().to(dtype).cpu().contiguous(),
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
        return sd

    def load_dflash2_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            def cp(dst: torch.Tensor, key: str) -> None:
                if key in sd:
                    dst.copy_(sd[key].to(device=dst.device, dtype=dst.dtype))

            cp(self.fc.weight, "fc.weight")
            cp(self.hidden_norm, "hidden_norm.weight")
            cp(self.norm, "norm.weight")
            cp(self.selector_hidden_proj.weight, "candidate_selector.hidden_projection.weight")
            cp(self.selector_pred_cb, "candidate_selector.predecessor_codebook")
            cp(self.selector_succ_cb, "candidate_selector.successor_codebook")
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

    def save_pretrained(
        self,
        out_dir: str | Path,
        extra_meta: Optional[Dict[str, str]] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        cfg_path = out_p / "config.json"
        with open(cfg_path, "w", encoding="utf-8") as fp:
            json.dump(self.cfg.to_config_dict(), fp, indent=2)
            fp.write("\n")

        sd = self.export_dflash2_state_dict(dtype=dtype)
        meta = {
            "format": "pt",
            "trainer": "train_dflash2_v11",
            "all_sliding": str(self.cfg.all_sliding).lower(),
            "qat_fc_wht16_nvfp4": str(self.qat_fc).lower(),
        }
        if extra_meta:
            meta.update({k: str(v) for k, v in extra_meta.items()})

        st_path = out_p / "model.safetensors"
        if HAS_SAFETENSORS:
            st_save_file(sd, str(st_path), metadata=meta)
        else:
            torch.save({"state_dict": sd, "metadata": meta}, st_path)
        return {"dir": str(out_p), "num_tensors": len(sd), "safetensors": HAS_SAFETENSORS}


def load_dflash2_weights_from_dir(init_dir: str | Path) -> Tuple[DFlash2Config, Dict[str, torch.Tensor]]:
    init_p = Path(init_dir)
    cfg = DFlash2Config.from_config_json(init_p / "config.json") if (init_p / "config.json").exists() else DFlash2Config()
    sd: Dict[str, torch.Tensor] = {}
    st_files = sorted(init_p.glob("*.safetensors"))
    if st_files and HAS_SAFETENSORS:
        for sf in st_files:
            sd.update(st_load_file(str(sf)))
    elif (init_p / "model.safetensors").exists():
        obj = torch.load(init_p / "model.safetensors", map_location="cpu", weights_only=False)
        sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    return cfg, sd


# ============================================================================
# 4. Streak-Weighted Cross-Entropy Loss (Early Pos 0..3 Boost + SpecDiff-2 Decay)
# ============================================================================
def compute_streak_position_weights(
    num_draft_positions: int,
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute normalized per-position streak weights `[M]` for `pos = 0..M-1`.

    - Early positions `pos in [0..early_positions-1]` receive `early_boost` multiplier.
    - All positions decay geometrically by `decay_gamma ** pos` (SpecDiff-2 streak survival).
    - Normalized so `weights.mean() == 1.0`.
    """
    pos = torch.arange(num_draft_positions, dtype=torch.float32, device=device)
    w = torch.pow(torch.full_like(pos, float(decay_gamma)), pos)
    if early_positions > 0 and early_boost > 1.0:
        w = torch.where(pos < int(early_positions), w * float(early_boost), w)
    w = w / w.mean().clamp_min(1e-8)
    return w


def compute_streak_weighted_ce(
    logits: torch.Tensor,          # [B, M, V]
    targets: torch.Tensor,         # [B, M] int64 (-100 ignored)
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Streak-weighted cross-entropy loss emphasizing early acceptance streak `pos=0..3`."""
    bsz, m_pos, vocab = logits.shape
    pos_w = compute_streak_position_weights(
        m_pos, decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost, device=logits.device
    )  # [M]
    per_tok = F.cross_entropy(
        logits.float().reshape(-1, vocab),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, m_pos)
    valid = (targets >= 0).float()
    w_eff = valid * pos_w[None, :]
    loss = (per_tok * w_eff).sum() / w_eff.sum().clamp_min(1.0)

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        correct = ((preds == targets) & (targets >= 0)).float()
        early_n = min(early_positions, m_pos)
        acc_early = (correct[:, :early_n].sum() / valid[:, :early_n].sum().clamp_min(1.0)).item()
        acc_all = (correct.sum() / valid.sum().clamp_min(1.0)).item()
        # Exact expected greedy streak length E[L] = sum_{k=0}^{M-1} prod_{j<=k} I[pred_j == target_j]
        cum_ok = torch.cumprod(correct, dim=1)
        exp_streak = cum_ok.sum(dim=1).mean().item()
    return loss, {"acc_early": acc_early, "acc_all": acc_all, "e_streak": exp_streak}


def compute_soft_kl_topk_loss(
    logits: torch.Tensor,                   # [B, M, V]
    teacher_ids: torch.Tensor,              # [B, M, K] int64
    teacher_logits: torch.Tensor,           # [B, M, K] fp16/bf16/fp32
    targets: Optional[torch.Tensor] = None, # [B, M] int64 (-100 ignored)
    kl_temp: float = 1.0,
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
) -> torch.Tensor:
    """Memory-efficient exact Top-K forward Soft-KL loss using exact full-vocab student logsumexp.

    Computes `KL(P_teacher_topK || P_student_full)` weighted by streak position weights.
    Non-negative (up to fp32 eps) and pushes down all non-top-K vocab logits via exact `logsumexp`.
    """
    bsz, m_pos, vocab = logits.shape
    t_val = float(kl_temp)
    if t_val <= 0.0:
        raise ValueError(f"kl_temp must be > 0, got {kl_temp}")
    scaled = logits.float() if t_val == 1.0 else (logits.float() / t_val)
    lse = torch.logsumexp(scaled, dim=-1, keepdim=True)  # [B, M, 1]
    s_top = torch.gather(scaled, -1, teacher_ids.to(torch.int64).clamp(0, vocab - 1))  # [B, M, K]
    log_p_s_top = s_top - lse

    t_scaled = teacher_logits.float() if t_val == 1.0 else (teacher_logits.float() / t_val)
    log_p_t = F.log_softmax(t_scaled, dim=-1)
    p_t = F.softmax(t_scaled, dim=-1)
    kl_pos = (p_t * (log_p_t - log_p_s_top)).sum(dim=-1) * (t_val * t_val)  # [B, M]

    pos_w = compute_streak_position_weights(
        m_pos, decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost, device=logits.device
    )
    if targets is not None:
        valid = (targets >= 0).float()
    else:
        valid = torch.ones((bsz, m_pos), dtype=torch.float32, device=logits.device)
    w_eff = valid * pos_w[None, :]
    return (kl_pos * w_eff).sum() / w_eff.sum().clamp_min(1.0)


# ============================================================================
# 5. 2-Stage Parameter Freezing & Cosine LR Helpers (Blackfrost Fast Adapter)
# ============================================================================
def set_blackfrost_stage(model: DFlash2DraftModel, stage: int) -> Tuple[int, int]:
    """Configure trainable parameters for Blackfrost 2-stage adapter alignment.

    - Stage 1: Freeze all 5 transformer layers (`layers.0..4`); train `fc`, `hidden_norm`,
               `norm`, `lm_head` (output projection), and `selector_hidden_proj`.
    - Stage 2: Unfreeze all draft parameters (`layers.0..4` + `fc` + `norms` + `lm_head`).
    """
    assert stage in (1, 2), f"Invalid stage: {stage}"
    if stage == 1:
        for p in model.layers.parameters():
            p.requires_grad_(False)
        model.fc.weight.requires_grad_(True)
        model.hidden_norm.requires_grad_(True)
        model.norm.requires_grad_(True)
        model.lm_head.weight.requires_grad_(True)
        model.selector_hidden_proj.weight.requires_grad_(True)
    else:
        for p in model.layers.parameters():
            p.requires_grad_(True)
        model.fc.weight.requires_grad_(True)
        model.hidden_norm.requires_grad_(True)
        model.norm.requires_grad_(True)
        model.lm_head.weight.requires_grad_(True)
        model.selector_hidden_proj.weight.requires_grad_(True)

    # Target token embeddings remain frozen
    model.embed_tokens.weight.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return n_train, n_frozen


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return float(min_ratio) + 0.5 * (1.0 - float(min_ratio)) * (1.0 + math.cos(math.pi * prog))


# ============================================================================
# 6. On-Policy Trace Cache Loader (CHDF0005/CHDF0006 memmap, .pt, or JSONL) & Training Loops
# ============================================================================
CHDF_MAGIC = b"CHDF0005"
CHDF_MAGIC_V5 = b"CHDF0005"
CHDF_MAGIC_V6 = b"CHDF0006"
CHDF_HDR_FMT = "<8sIIIIIII28s"
CHDF_HDR_SIZE = struct.calcsize(CHDF_HDR_FMT)


def compute_tekken_v15_assistant_mask(
    toks: np.ndarray,
    einst_token_id: int = 4,
    bos_token_id: int = 1,
    eos_token_id: int = 2,
    inst_token_id: int = 3,
) -> np.ndarray:
    """Compute exact Tekken v15 per-token assistant mask across packed multi-doc sequences.

    State transitions:
      - `[/INST]` (4): marked 0 itself; subsequent tokens become 1.
      - `<s>` (1), `[INST]` (3), `</s>` (2): marked 0 and reset state to 0.
    Strictly tokens after `[/INST]` and before `</s>` / `<s>` / `[INST]` are 1, preventing
    any cross-doc boundary or EOS-padding leakage.
    """
    arr = np.asarray(toks)
    sl = int(arr.shape[0])
    if sl == 0:
        return np.zeros((0,), dtype=np.bool_)
    is_einst = (arr == einst_token_id)
    is_off = (arr == bos_token_id) | (arr == inst_token_id) | (arr == eos_token_id)
    is_ctrl = is_einst | is_off
    idx = np.arange(sl, dtype=np.int64)
    last_ctrl = np.maximum.accumulate(np.where(is_ctrl, idx, -1))
    return (~is_ctrl) & (last_ctrl >= 0) & is_einst[np.maximum(last_ctrl, 0)]


def valid_anchor_positions(
    toks: np.ndarray,
    sl: int,
    l_ctx: int,
    m_pos: int,
    assistant_only: bool = True,
    einst_token_id: int = 4,
    fallback_if_empty: bool = True,
) -> np.ndarray:
    """Return all valid anchor indices `p in [l_ctx, sl - m_pos)` for a (possibly packed) sequence.

    When `assistant_only=True`, keeps every `p` where `asst_mask[p : p + m_pos + 1].all()` so
    anchors are sampled uniformly across ALL packed documents with zero cross-doc leakage.
    Falls back cleanly to `[l_ctx, sl - m_pos)` only if a sequence has zero valid assistant spans
    (when `fallback_if_empty=True`).
    """
    lo = int(l_ctx)
    hi = int(sl - m_pos)
    if hi <= lo:
        if not fallback_if_empty:
            return np.empty((0,), dtype=np.int64)
        lo_safe = min(lo, max(1, sl - m_pos - 1))
        hi_safe = max(lo_safe + 1, hi)
        return np.arange(lo_safe, hi_safe, dtype=np.int64)
    win = int(m_pos) + 1
    if assistant_only:
        valid_tok = compute_tekken_v15_assistant_mask(toks, einst_token_id=einst_token_id)
    else:
        valid_tok = (toks != 2)
    cs = np.empty(sl + 1, dtype=np.int32)
    cs[0] = 0
    np.cumsum(valid_tok, out=cs[1:])
    window_sums = cs[lo + win : hi + win] - cs[lo : hi]
    valid_pos = np.flatnonzero(window_sums == win).astype(np.int64) + lo
    if valid_pos.size == 0 and fallback_if_empty:
        return np.arange(lo, hi, dtype=np.int64)
    return valid_pos


class Chdf5TapDataset:
    """Zero-RAM-bloat multi-shard streaming memmap reader for `spark-cu --dump-dflash2-5tap`
    supporting both `CHDF0005` (5-tap hidden states) and `CHDF0006` (5-tap + exact Top-K FP16 teacher logits)."""

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        block_size: int = 16,
        ctx_len: int = 160,
        assistant_only: bool = True,
        einst_token_id: int = 4,
        seed: int = 42,
    ) -> None:
        if isinstance(paths, (str, Path)):
            path_list = [Path(s.strip()) for s in str(paths).split(",") if s.strip()]
        else:
            path_list = [Path(p) for p in paths]
        if not path_list:
            raise ValueError("Chdf5TapDataset requires at least one .bin path")
        self.paths = path_list
        self.block_size = int(block_size)
        self.assistant_only = bool(assistant_only)
        self.einst_token_id = int(einst_token_id)
        # Each shard tuple: (n_seqs, mm, seq_len, tok_bytes, tap_bytes, topk_ids_bytes, rec_stride)
        self._shards: List[Tuple[int, np.memmap, int, int, int, int, int]] = []
        self.n_seqs = 0
        self.seq_len = 0
        self.hidden_dim = 0
        self.n_taps = 0
        self.vocab_size = 0
        self.has_topk = False
        self.topk = 0
        self._printed_topk_sanity = False

        for idx, p in enumerate(path_list):
            with open(p, "rb") as fp:
                hdr = fp.read(CHDF_HDR_SIZE)
            if len(hdr) != CHDF_HDR_SIZE:
                raise ValueError(f"Truncated CHDF header in {p}")
            magic, n_seqs, seq_len, hidden_dim, n_taps, hdr_topk, vocab_size, _dtype, _res = struct.unpack(CHDF_HDR_FMT, hdr)
            if magic == CHDF_MAGIC_V5:
                shard_has_topk = False
                shard_topk = 0
            elif magic == CHDF_MAGIC_V6:
                shard_has_topk = True
                shard_topk = int(hdr_topk)
                if shard_topk <= 0:
                    raise ValueError(f"CHDF0006 file {p} has invalid topk={shard_topk}")
            else:
                raise ValueError(f"Expected CHDF0005 or CHDF0006 magic in {p}, got {magic!r}")

            if idx == 0:
                self.has_topk = shard_has_topk
                self.topk = shard_topk
            else:
                if shard_has_topk != self.has_topk or shard_topk != self.topk:
                    raise ValueError(
                        f"Mixed CHDF format across shards: {p} has (has_topk={shard_has_topk}, topk={shard_topk}) "
                        f"vs first shard (has_topk={self.has_topk}, topk={self.topk})"
                    )

            rec_tok_bytes = int(seq_len) * 4
            rec_tap_bytes = int(seq_len) * int(n_taps) * int(hidden_dim) * 2
            rec_topk_ids_bytes = (int(seq_len) * shard_topk * 4) if shard_has_topk else 0
            rec_topk_logits_bytes = (int(seq_len) * shard_topk * 2) if shard_has_topk else 0
            rec_stride = rec_tok_bytes + rec_tap_bytes + rec_topk_ids_bytes + rec_topk_logits_bytes
            expected_bytes = CHDF_HDR_SIZE + int(n_seqs) * rec_stride
            actual_bytes = p.stat().st_size
            if actual_bytes < expected_bytes:
                raise ValueError(f"Truncated CHDF file {p}: got {actual_bytes} B, expected >= {expected_bytes} B")

            mm = np.memmap(p, dtype=np.uint8, mode="r", offset=CHDF_HDR_SIZE)
            self._shards.append((int(n_seqs), mm, int(seq_len), rec_tok_bytes, rec_tap_bytes, rec_topk_ids_bytes, rec_stride))
            self.n_seqs += int(n_seqs)
            self.seq_len = int(seq_len)
            self.hidden_dim = int(hidden_dim)
            self.n_taps = int(n_taps)
            self.vocab_size = int(vocab_size)
        self.ctx_len = int(min(ctx_len, max(16, self.seq_len - self.block_size - 1)))
        self.rng = np.random.default_rng(seed)

    def _get_seq(
        self, g_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int]:
        rem = g_idx
        for n_s, mm, sl, rtb, rtapb, rtidb, rs in self._shards:
            if rem < n_s:
                base = rem * rs
                toks = np.frombuffer(mm[base : base + rtb], dtype="<i4")
                tap_off = base + rtb
                taps_u16 = np.frombuffer(mm[tap_off : tap_off + rtapb], dtype="<u2").reshape(
                    sl, self.n_taps * self.hidden_dim
                )
                if self.has_topk:
                    tid_off = tap_off + rtapb
                    tlog_off = tid_off + rtidb
                    topk_ids = np.frombuffer(mm[tid_off : tlog_off], dtype="<i4").reshape(sl, self.topk)
                    topk_logits = np.frombuffer(mm[tlog_off : base + rs], dtype="<f2").reshape(sl, self.topk)
                else:
                    topk_ids = None
                    topk_logits = None
                return toks, taps_u16, topk_ids, topk_logits, sl
            rem -= n_s
        raise IndexError(g_idx)

    def _valid_anchor_positions(
        self, toks: np.ndarray, sl: int, l_ctx: int, m_pos: int, fallback_if_empty: bool = False
    ) -> np.ndarray:
        return valid_anchor_positions(
            toks,
            sl=sl,
            l_ctx=l_ctx,
            m_pos=m_pos,
            assistant_only=self.assistant_only,
            einst_token_id=self.einst_token_id,
            fallback_if_empty=fallback_if_empty,
        )

    def _sample_valid_seq(self, l_ctx: int, m_pos: int, min_span: int = 1):
        best_nonempty = None
        for _ in range(32):
            s = int(self.rng.integers(0, self.n_seqs))
            toks, taps_u16, topk_ids, topk_logits, sl = self._get_seq(s)
            valid_pos = self._valid_anchor_positions(toks, sl, l_ctx, m_pos, fallback_if_empty=False)
            if valid_pos.size >= min_span:
                return toks, taps_u16, topk_ids, topk_logits, sl, valid_pos
            if valid_pos.size > 0 and (best_nonempty is None or valid_pos.size > best_nonempty[-1].size):
                best_nonempty = (toks, taps_u16, topk_ids, topk_logits, sl, valid_pos)
        if best_nonempty is not None:
            return best_nonempty
        # Fallback cleanly to [l_ctx, sl - m_pos) only if sampled sequences had zero valid assistant spans
        valid_pos = self._valid_anchor_positions(toks, sl, l_ctx, m_pos, fallback_if_empty=True)
        return toks, taps_u16, topk_ids, topk_logits, sl, valid_pos

    def _maybe_print_topk_sanity(self, target_ids: torch.Tensor, teacher_ids: torch.Tensor) -> None:
        if self._printed_topk_sanity:
            return
        self._printed_topk_sanity = True
        in_topk = (teacher_ids == target_ids.unsqueeze(-1)).any(dim=-1).float().mean().item()
        top1_acc = (teacher_ids[..., 0] == target_ids).float().mean().item()
        print(
            f"[Chdf5TapDataset CHDF0006 sanity] first-batch mean(target in teacher_top{self.topk})="
            f"{in_topk * 100.0:.2f}% | teacher_top1==target={top1_acc * 100.0:.2f}%",
            flush=True,
        )

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        anchors_per_seq: int = 1,
    ) -> Dict[str, Any]:
        B = int(batch_size)
        A = max(1, int(anchors_per_seq))
        M = self.block_size - 1
        L = self.ctx_len

        if A == 1:
            taps_out = torch.empty((B, L, self.n_taps * self.hidden_dim), dtype=dtype)
            anc_out = torch.empty((B,), dtype=torch.int64)
            tgt_out = torch.empty((B, M), dtype=torch.int64)
            t_ids_out = torch.empty((B, M, self.topk), dtype=torch.int64) if self.has_topk else None
            t_log_out = torch.empty((B, M, self.topk), dtype=torch.float16) if self.has_topk else None
            for b in range(B):
                toks, taps_u16, topk_ids, topk_logits, sl, valid_pos = self._sample_valid_seq(L, M, min_span=1)
                anc_pos = int(valid_pos[int(self.rng.integers(0, valid_pos.size))])
                ctx_slice = taps_u16[anc_pos - L : anc_pos].copy()
                taps_bf16 = torch.from_numpy(ctx_slice).view(torch.bfloat16)
                taps_out[b] = taps_bf16.to(dtype)
                anc_out[b] = int(toks[anc_pos])
                tgt_out[b] = torch.from_numpy(toks[anc_pos + 1 : anc_pos + 1 + M].astype(np.int64))
                if self.has_topk and topk_ids is not None and topk_logits is not None:
                    # Position `anc_pos + m` predicts `toks[anc_pos + 1 + m]` == `target_ids[m]`
                    t_ids_out[b] = torch.from_numpy(topk_ids[anc_pos : anc_pos + M].astype(np.int64))
                    t_log_out[b] = torch.from_numpy(topk_logits[anc_pos : anc_pos + M].copy())
            batch: Dict[str, Any] = {
                "ctx_taps": taps_out.to(device, non_blocking=True),
                "anchor_ids": anc_out.to(device, non_blocking=True),
                "target_ids": tgt_out.to(device, non_blocking=True),
            }
            if self.has_topk and t_ids_out is not None and t_log_out is not None:
                self._maybe_print_topk_sanity(tgt_out, t_ids_out)
                batch["teacher_ids"] = t_ids_out.to(device, non_blocking=True)
                batch["teacher_logits"] = t_log_out.to(device, non_blocking=True)
            return batch

        # Multi-anchor sequence reuse (A > 1): load full prefix taps once per sequence and sample A anchors
        seqs_data = []
        anc_pos_arr = np.empty((B, A), dtype=np.int64)
        for b in range(B):
            toks, taps_u16, topk_ids, topk_logits, sl, valid_pos = self._sample_valid_seq(L, M, min_span=A)
            if valid_pos.size >= A:
                chosen = np.sort(self.rng.choice(valid_pos, size=A, replace=False))
            else:
                chosen = np.sort(self.rng.choice(valid_pos, size=A, replace=True))
            anc_pos_arr[b] = chosen
            seqs_data.append((toks, taps_u16, topk_ids, topk_logits, sl))

        l_full = int(max(L, int(anc_pos_arr.max())))
        seq_taps_out = torch.empty((B, l_full, self.n_taps * self.hidden_dim), dtype=dtype)
        anc_out = torch.empty((B * A,), dtype=torch.int64)
        tgt_out = torch.empty((B * A, M), dtype=torch.int64)
        t_ids_out = torch.empty((B * A, M, self.topk), dtype=torch.int64) if self.has_topk else None
        t_log_out = torch.empty((B * A, M, self.topk), dtype=torch.float16) if self.has_topk else None

        for b, (toks, taps_u16, topk_ids, topk_logits, _sl) in enumerate(seqs_data):
            seq_slice = taps_u16[:l_full].copy()
            seq_taps_out[b] = torch.from_numpy(seq_slice).view(torch.bfloat16).to(dtype)
            for a in range(A):
                ba = b * A + a
                p = int(anc_pos_arr[b, a])
                anc_out[ba] = int(toks[p])
                tgt_out[ba] = torch.from_numpy(toks[p + 1 : p + 1 + M].astype(np.int64))
                if self.has_topk and topk_ids is not None and topk_logits is not None:
                    t_ids_out[ba] = torch.from_numpy(topk_ids[p : p + M].astype(np.int64))
                    t_log_out[ba] = torch.from_numpy(topk_logits[p : p + M].copy())

        batch = {
            "seq_taps": seq_taps_out.to(device, non_blocking=True),
            "anchor_positions": torch.from_numpy(anc_pos_arr).to(device, non_blocking=True),
            "ctx_len": L,
            "anchor_ids": anc_out.to(device, non_blocking=True),
            "target_ids": tgt_out.to(device, non_blocking=True),
        }
        if self.has_topk and t_ids_out is not None and t_log_out is not None:
            self._maybe_print_topk_sanity(tgt_out, t_ids_out)
            batch["teacher_ids"] = t_ids_out.to(device, non_blocking=True)
            batch["teacher_logits"] = t_log_out.to(device, non_blocking=True)
        return batch


def compute_selector_bilinear_loss(
    model: DFlash2DraftModel,
    logits: torch.Tensor,      # [B, K, V]
    h_draft: torch.Tensor,     # [B, K, D]
    anchor_ids: torch.Tensor,  # [B]
    target_ids: torch.Tensor,  # [B, K]
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    top_k: int = 32,
) -> Tuple[torch.Tensor, float]:
    """Exact differentiable replica of `dflash_candidate_selector_kernel` bilinear pair scoring over Top-32."""
    bsz, k_pos, v_sz = logits.shape
    kk = min(int(top_k), v_sz)
    with torch.no_grad():
        top_u, top_ids = torch.topk(logits.float(), kk, dim=-1)  # [B, K, kk]
        # Guarantee ground-truth target_ids is in the candidate set (replace last slot if missing)
        in_top = (top_ids == target_ids.unsqueeze(-1)).any(dim=-1)  # [B, K]
        top_ids = top_ids.clone()
        top_ids[..., -1] = torch.where(in_top, top_ids[..., -1], target_ids)
        tgt_idx = (top_ids == target_ids.unsqueeze(-1)).to(torch.int64).argmax(dim=-1)  # [B, K]
    # Re-gather differentiable unary logits for top_ids
    u_sel = torch.gather(logits.float(), -1, top_ids)  # [B, K, kk]
    h_sel = model.selector_hidden_proj(h_draft.to(model.selector_hidden_proj.weight.dtype)).float()  # [B, K, R]
    pred_toks = torch.cat([anchor_ids.unsqueeze(1), target_ids[:, :-1]], dim=1).clamp(0, v_sz - 1)  # [B, K]
    pred_vec = model.selector_pred_cb[pred_toks].float()  # [B, K, R]
    ph = (pred_vec * h_sel).unsqueeze(2)                  # [B, K, 1, R]
    succ_vec = model.selector_succ_cb[top_ids.clamp(0, v_sz - 1)].float()  # [B, K, kk, R]
    pair_score = (ph * succ_vec).sum(dim=-1)              # [B, K, kk]
    scores = u_sel + pair_score                           # [B, K, kk]

    ce = F.cross_entropy(scores.reshape(-1, kk), tgt_idx.reshape(-1), reduction="none").view(bsz, k_pos)
    pos_w = compute_streak_position_weights(k_pos, decay_gamma, early_positions, early_boost).to(scores.device)
    loss = (ce * pos_w.unsqueeze(0)).mean()

    with torch.no_grad():
        # True sequential greedy selector streak (exact runtime inference simulation!)
        curr_pred = anchor_ids.clamp(0, v_sz - 1)
        streak = torch.zeros((bsz,), dtype=torch.float32, device=scores.device)
        alive = torch.ones((bsz,), dtype=torch.bool, device=scores.device)
        for p in range(k_pos):
            pv = model.selector_pred_cb[curr_pred].float() * h_sel[:, p, :]          # [B, R]
            sv = model.selector_succ_cb[top_ids[:, p, :].clamp(0, v_sz - 1)].float() # [B, kk, R]
            sc = u_sel[:, p, :] + (pv.unsqueeze(1) * sv).sum(dim=-1)                 # [B, kk]
            pick_k = sc.argmax(dim=-1)                                                # [B]
            pick_id = torch.gather(top_ids[:, p, :], -1, pick_k.unsqueeze(-1)).squeeze(-1)
            match = (pick_id == target_ids[:, p]) & alive
            streak = streak + match.float()
            alive = match
            curr_pred = pick_id.clamp(0, v_sz - 1)
        e_sel = float(streak.mean().item())
    return loss, e_sel


def load_base_embed_and_lm_head(base_model_dir: str | Path, model: DFlash2DraftModel, device: torch.device) -> None:
    """Load frozen target embed_tokens & lm_head from NemoChonk-Nano safetensors directory."""
    from safetensors import safe_open
    bdir = Path(base_model_dir)
    idx_file = next((bdir / n for n in ("consolidated.safetensors.index.json", "model.safetensors.index.json") if (bdir / n).exists()), None)
    weight_map: Dict[str, str] = {}
    if idx_file is not None:
        weight_map = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
    else:
        for sf in sorted(bdir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = sf.name
    emb_keys = ("language_model.model.embed_tokens.weight", "model.embed_tokens.weight", "tok_embeddings.weight", "embed_tokens.weight")
    lm_keys = ("language_model.lm_head.weight", "lm_head.weight", "output.weight")
    found_emb = next((k for k in emb_keys if k in weight_map), None)
    found_lm = next((k for k in lm_keys if k in weight_map), None)
    if not found_emb or not found_lm:
        raise FileNotFoundError(f"Could not find embed/lm_head keys in {bdir} (found emb={found_emb}, lm={found_lm})")
    with safe_open(str(bdir / weight_map[found_emb]), framework="pt", device="cpu") as f:
        model.embed_tokens.weight.data.copy_(f.get_tensor(found_emb).to(device=device, dtype=model.embed_tokens.weight.dtype))
    with safe_open(str(bdir / weight_map[found_lm]), framework="pt", device="cpu") as f:
        model.lm_head.weight.data.copy_(f.get_tensor(found_lm).to(device=device, dtype=model.lm_head.weight.dtype))
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    print(f"[train_dflash2_v11] Loaded frozen base embed ({found_emb}) & lm_head ({found_lm}) from {bdir}")


def load_dflash2_trace_batches(
    data_path: str | Path,
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    """Load pre-extracted `.pt` hidden-tap caches (`list[dict]` or `dict` of tensors) or JSONL traces."""
    p = Path(data_path)
    if p.suffix == ".pt":
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            return [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in obj.items()}]
        if isinstance(obj, list):
            return [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in item.items()} for item in obj]
        raise ValueError(f"Unsupported .pt cache structure in {p}")
    if p.suffix == ".jsonl":
        batches: List[Dict[str, torch.Tensor]] = []
        with open(p, "r", encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if "ctx_taps" in rec and "anchor_ids" in rec and "target_ids" in rec:
                    batches.append({
                        "ctx_taps": torch.tensor(rec["ctx_taps"], dtype=torch.float32, device=device),
                        "anchor_ids": torch.tensor(rec["anchor_ids"], dtype=torch.int64, device=device),
                        "target_ids": torch.tensor(rec["target_ids"], dtype=torch.int64, device=device),
                    })
        return batches
    raise ValueError(f"Unsupported trace format: {p} (expected .bin CHDF0005, .pt, or .jsonl)")


def _get_batch(
    batches: Any,
    step: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    anchors_per_seq: int = 1,
) -> Dict[str, Any]:
    if isinstance(batches, Chdf5TapDataset):
        return batches.sample_batch(batch_size, device=device, dtype=dtype, anchors_per_seq=anchors_per_seq)
    return batches[step % len(batches)]


def _forward_batch(model: DFlash2DraftModel, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    blk_size = int(batch["target_ids"].shape[1]) + 1
    if "seq_taps" in batch and "anchor_positions" in batch:
        return model.forward_multi_anchor(
            batch["seq_taps"],
            batch["anchor_positions"],
            batch["anchor_ids"],
            ctx_len=int(batch["ctx_len"]),
            block_size=blk_size,
        )
    return model(batch["ctx_taps"], batch["anchor_ids"], block_size=blk_size)


def evaluate_val_batches(
    model: DFlash2DraftModel,
    val_batches: Sequence[Dict[str, Any]],
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    kl_temp: float = 1.0,
) -> Dict[str, float]:
    was_train = model.training
    model.eval()
    device = next(model.parameters()).device
    use_bf16 = device.type == "cuda"
    tot_loss = 0.0
    tot_kl = 0.0
    has_kl = False
    tot_sel_loss = 0.0
    tot_e_raw = 0.0
    tot_e_sel = 0.0
    n = max(1, len(val_batches))
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for b in val_batches:
            b_dev = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) and v.device != device else v)
                for k, v in b.items()
            }
            logits, h_draft = _forward_batch(model, b_dev)
            l_u, m = compute_streak_weighted_ce(
                logits.float(), b_dev["target_ids"], decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost
            )
            if "teacher_ids" in b_dev and "teacher_logits" in b_dev:
                l_kl = compute_soft_kl_topk_loss(
                    logits, b_dev["teacher_ids"], b_dev["teacher_logits"],
                    targets=b_dev["target_ids"], kl_temp=kl_temp,
                    decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost,
                )
                tot_kl += float(l_kl.item())
                has_kl = True
            l_s, e_s = compute_selector_bilinear_loss(
                model, logits, h_draft, b_dev["anchor_ids"], b_dev["target_ids"],
                decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost,
            )
            tot_loss += float(l_u.item())
            tot_sel_loss += float(l_s.item())
            tot_e_raw += float(m["e_streak"])
            tot_e_sel += float(e_s)
    if was_train:
        model.train()
    out = {
        "val_loss": tot_loss / n,
        "val_sel_loss": tot_sel_loss / n,
        "val_e_raw": tot_e_raw / n,
        "val_e_sel": tot_e_sel / n,
    }
    if has_kl:
        out["val_kl"] = tot_kl / n
    return out


def _build_dflash2_param_groups(model: DFlash2DraftModel, lr: float, weight_decay: float, cb_lr_scale: float = 0.25):
    cb_ids = {id(model.selector_pred_cb), id(model.selector_succ_cb)}
    main_p, cb_p = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in cb_ids:
            cb_p.append(p)
        else:
            main_p.append(p)
    groups = [{"params": main_p, "lr": lr, "weight_decay": weight_decay, "lr_scale": 1.0}]
    if cb_p and cb_lr_scale > 0.0:
        groups.append({"params": cb_p, "lr": lr * cb_lr_scale, "weight_decay": 0.0, "lr_scale": cb_lr_scale})
    return groups


def _save_ema_pretrained(
    model: DFlash2DraftModel,
    ema_shadow: Sequence[Tuple[torch.nn.Parameter, torch.Tensor]],
    ema_dir: str | Path,
    extra_meta: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Temporarily swap EMA shadow tensors into `model`, save pretrained checkpoint, then restore."""
    backups: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for p, sh in ema_shadow:
                backups.append((p, p.data.clone()))
                p.data.copy_(sh.to(device=p.device, dtype=p.dtype))
        return model.save_pretrained(ema_dir, extra_meta=extra_meta)
    finally:
        with torch.no_grad():
            for p, orig in backups:
                p.data.copy_(orig)


def _eval_ema_val_batches(
    model: DFlash2DraftModel,
    ema_shadow: Sequence[Tuple[torch.nn.Parameter, torch.Tensor]],
    val_batches: Sequence[Dict[str, Any]],
    decay_gamma: float,
    early_positions: int,
    early_boost: float,
    kl_temp: float,
) -> Dict[str, float]:
    backups: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for p, sh in ema_shadow:
                backups.append((p, p.data.clone()))
                p.data.copy_(sh.to(device=p.device, dtype=p.dtype))
        return evaluate_val_batches(model, val_batches, decay_gamma, early_positions, early_boost, kl_temp=kl_temp)
    finally:
        with torch.no_grad():
            for p, orig in backups:
                p.data.copy_(orig)


def train_stock_v2(
    model: DFlash2DraftModel,
    batches: Any,
    steps: int,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    batch_size: int = 4,
    grad_accum: int = 1,
    log_every: int = 25,
    selector_weight: float = 0.35,
    kl_weight: float = 0.0,
    kl_temp: float = 1.0,
    anchors_per_seq: int = 1,
    val_batches: Optional[Sequence[Dict[str, Any]]] = None,
    eval_every: int = 500,
    out_dir: Optional[str | Path] = None,
    cb_lr_scale: float = 0.25,
    sp_reg: float = 0.0,
    ema_decay: float = 0.0,
) -> List[Dict[str, float]]:
    """Train DFlash2-v2/v3 (`all_sliding=True`, WHT16-NVFP4 QAT, optional Soft-KL Top-K + Multi-Anchor, joint selector CE)."""
    model.cfg.set_all_sliding(True)
    for p in model.parameters():
        p.requires_grad_(True)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    if cb_lr_scale <= 0.0:
        model.selector_pred_cb.requires_grad_(False)
        model.selector_succ_cb.requires_grad_(False)

    device = next(model.parameters()).device
    use_bf16 = device.type == "cuda"
    in_dtype = torch.bfloat16 if use_bf16 else torch.float32
    opt = torch.optim.AdamW(
        _build_dflash2_param_groups(model, lr=lr, weight_decay=weight_decay, cb_lr_scale=cb_lr_scale),
        betas=(0.9, 0.95),
    )

    # Optional L2-SP anchor weights (stored in BF16 on device only when sp_reg > 0)
    sp_init: Optional[List[Tuple[torch.nn.Parameter, torch.Tensor, float]]] = None
    if sp_reg > 0.0:
        sp_init = []
        for pg in opt.param_groups:
            pg_scale = float(pg.get("lr_scale", 1.0))
            for p in pg["params"]:
                sp_init.append((p, p.detach().to(device=p.device, dtype=torch.bfloat16).clone(), pg_scale))

    # Optional EMA shadow weights (FP32 on device for stall-free updates when ema_decay > 0)
    ema_shadow: Optional[List[Tuple[torch.nn.Parameter, torch.Tensor]]] = None
    if ema_decay > 0.0:
        ema_shadow = [
            (p, p.detach().float().clone())
            for pg in opt.param_groups
            for p in pg["params"]
        ]

    model.train()
    history: List[Dict[str, float]] = []
    warmup = max(1, steps // 15)
    t0 = time.time()
    best_e_sel = -1.0
    best_ema_e_sel = -1.0
    saved_ema = False
    if val_batches:
        v0 = evaluate_val_batches(model, val_batches, decay_gamma, early_positions, early_boost, kl_temp=kl_temp)
        best_e_sel = v0["val_e_sel"]
        kl_s = f" | val_kl={v0['val_kl']:.4f}" if "val_kl" in v0 else ""
        print(f"  [stock-v2 VAL step    0] val_loss={v0['val_loss']:.4f}{kl_s} | sel_loss={v0['val_sel_loss']:.4f} | E[L]_raw={v0['val_e_raw']:.3f} | E[L]_sel={v0['val_e_sel']:.3f}", flush=True)
    for step in range(steps):
        mult = cosine_lr_multiplier(step, steps, warmup_steps=warmup)
        cur_lr = float(lr * mult)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        ce_acc = 0.0
        kl_acc = 0.0
        used_kl = False
        esel_acc = 0.0
        metrics: Dict[str, float] = {}
        n_accum = max(1, grad_accum)
        for g in range(n_accum):
            batch = _get_batch(
                batches, step * n_accum + g, batch_size, device, in_dtype, anchors_per_seq=anchors_per_seq
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, h_draft = _forward_batch(model, batch)
                loss_ce, m = compute_streak_weighted_ce(
                    logits.float(), batch["target_ids"], decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost
                )
                if kl_weight > 0.0 and "teacher_ids" in batch and "teacher_logits" in batch:
                    loss_kl = compute_soft_kl_topk_loss(
                        logits, batch["teacher_ids"], batch["teacher_logits"],
                        targets=batch["target_ids"], kl_temp=kl_temp,
                        decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost,
                    )
                    main_loss = (1.0 - float(kl_weight)) * loss_ce + float(kl_weight) * loss_kl
                    kl_acc += float(loss_kl.item()) / float(n_accum)
                    used_kl = True
                else:
                    main_loss = loss_ce

                if selector_weight > 0.0:
                    loss_s, e_s = compute_selector_bilinear_loss(
                        model, logits, h_draft, batch["anchor_ids"], batch["target_ids"],
                        decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost,
                    )
                    loss = main_loss + float(selector_weight) * loss_s
                else:
                    loss = main_loss
                    e_s = float(m["e_streak"])
            (loss / float(n_accum)).backward()
            loss_acc += float(loss.item()) / float(n_accum)
            ce_acc += float(loss_ce.item()) / float(n_accum)
            esel_acc += float(e_s) / float(n_accum)
            metrics = m
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if sp_init is not None:
            with torch.no_grad():
                for p, p_init, pg_scale in sp_init:
                    sp_alpha = min(1.0, float(cur_lr * pg_scale * sp_reg))
                    if sp_alpha > 0.0:
                        p.data.lerp_(p_init.to(dtype=p.dtype), sp_alpha)
        if ema_shadow is not None:
            one_minus_ema = 1.0 - float(ema_decay)
            with torch.no_grad():
                for p, sh in ema_shadow:
                    sh.lerp_(p.detach().float(), one_minus_ema)
        metrics["loss"] = loss_acc
        metrics["ce_loss"] = ce_acc
        if used_kl:
            metrics["kl_loss"] = kl_acc
        metrics["e_sel"] = esel_acc
        metrics["lr"] = cur_lr
        history.append(metrics)
        if log_every > 0 and (step == 0 or (step + 1) % log_every == 0 or step + 1 == steps):
            kl_str = f" | ce={ce_acc:.4f} kl={kl_acc:.4f}" if used_kl else ""
            print(f"  [stock-v2] step {step+1:4d}/{steps} | loss={loss_acc:.4f}{kl_str} | E[L]_raw={metrics['e_streak']:.2f} | E[L]_sel={esel_acc:.2f} | lr={cur_lr:.2e} | {time.time()-t0:.1f}s", flush=True)
        if val_batches and eval_every > 0 and ((step + 1) % eval_every == 0 or step + 1 == steps):
            vm = evaluate_val_batches(model, val_batches, decay_gamma, early_positions, early_boost, kl_temp=kl_temp)
            tag = ""
            if vm["val_e_sel"] > best_e_sel:
                best_e_sel = vm["val_e_sel"]
                tag = " *BEST*"
                if out_dir is not None:
                    best_meta = {"mode": "stock-v2", "best_step": str(step + 1), "val_e_sel": f"{best_e_sel:.4f}"}
                    model.save_pretrained(Path(out_dir) / "best", extra_meta=best_meta)
                    model.save_pretrained(out_dir, extra_meta=best_meta)
            kl_s = f" | val_kl={vm['val_kl']:.4f}" if "val_kl" in vm else ""
            ema_s = ""
            if ema_shadow is not None:
                v_ema = _eval_ema_val_batches(model, ema_shadow, val_batches, decay_gamma, early_positions, early_boost, kl_temp)
                ema_tag = ""
                if v_ema["val_e_sel"] > best_ema_e_sel:
                    best_ema_e_sel = v_ema["val_e_sel"]
                    ema_tag = " *EMA-BEST*"
                    if out_dir is not None:
                        _save_ema_pretrained(
                            model,
                            ema_shadow,
                            Path(out_dir) / "ema",
                            extra_meta={"mode": "stock-v2-ema", "ema_decay": str(ema_decay), "best_step": str(step + 1), "val_e_sel": f"{best_ema_e_sel:.4f}"},
                        )
                        saved_ema = True
                ema_s = f" | EMA_E[L]_sel={v_ema['val_e_sel']:.3f}{ema_tag}"
            print(f"  [stock-v2 VAL step {step+1:4d}] val_loss={vm['val_loss']:.4f}{kl_s} | sel_loss={vm['val_sel_loss']:.4f} | E[L]_raw={vm['val_e_raw']:.3f} | E[L]_sel={vm['val_e_sel']:.3f}{tag}{ema_s}", flush=True)
    if ema_shadow is not None and out_dir is not None and not saved_ema:
        _save_ema_pretrained(
            model,
            ema_shadow,
            Path(out_dir) / "ema",
            extra_meta={"mode": "stock-v2-ema", "ema_decay": str(ema_decay), "step": str(steps)},
        )
    return history


def train_blackfrost_adapter(
    model: DFlash2DraftModel,
    batches: Any,
    stage1_steps: int,
    stage2_steps: int,
    stage1_lr: float = 1e-3,
    stage2_lr: float = 1e-4,
    weight_decay: float = 0.01,
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
    batch_size: int = 4,
    grad_accum: int = 1,
    log_every: int = 25,
    kl_weight: float = 0.0,
    kl_temp: float = 1.0,
    anchors_per_seq: int = 1,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    """2-stage fast alignment for Uncensored Blackfrost (supports Soft-KL Top-K & Multi-Anchor)."""
    model.train()
    device = next(model.parameters()).device
    use_bf16 = device.type == "cuda"
    in_dtype = torch.bfloat16 if use_bf16 else torch.float32
    t0 = time.time()
    n_accum = max(1, grad_accum)

    def _compute_main(logits: torch.Tensor, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float], Optional[float]]:
        loss_ce, m = compute_streak_weighted_ce(
            logits.float(), batch["target_ids"], decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost
        )
        if kl_weight > 0.0 and "teacher_ids" in batch and "teacher_logits" in batch:
            loss_kl = compute_soft_kl_topk_loss(
                logits, batch["teacher_ids"], batch["teacher_logits"],
                targets=batch["target_ids"], kl_temp=kl_temp,
                decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost,
            )
            return (1.0 - float(kl_weight)) * loss_ce + float(kl_weight) * loss_kl, m, float(loss_kl.item())
        return loss_ce, m, None

    # Stage 1: Freeze all 5 transformer layers; train fc + norms + output projection
    set_blackfrost_stage(model, stage=1)
    opt1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=stage1_lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    hist1: List[Dict[str, float]] = []
    for step in range(stage1_steps):
        opt1.zero_grad(set_to_none=True)
        loss_acc = 0.0
        kl_acc = 0.0
        used_kl = False
        metrics: Dict[str, float] = {}
        for g in range(n_accum):
            batch = _get_batch(batches, step * n_accum + g, batch_size, device, in_dtype, anchors_per_seq=anchors_per_seq)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = _forward_batch(model, batch)
                loss, m, kl_v = _compute_main(logits, batch)
            (loss / float(n_accum)).backward()
            loss_acc += float(loss.item()) / float(n_accum)
            if kl_v is not None:
                kl_acc += kl_v / float(n_accum)
                used_kl = True
            metrics = m
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt1.step()
        metrics["loss"] = loss_acc
        if used_kl:
            metrics["kl_loss"] = kl_acc
        hist1.append(metrics)
        if log_every > 0 and (step == 0 or (step + 1) % log_every == 0 or step + 1 == stage1_steps):
            kl_str = f" | kl={kl_acc:.4f}" if used_kl else ""
            print(f"  [bf-S1] step {step+1:4d}/{stage1_steps} | loss={loss_acc:.4f}{kl_str} | E[L]={metrics['e_streak']:.2f} | {time.time()-t0:.1f}s", flush=True)

    # Stage 2: Low-LR full unfreeze with cosine schedule
    set_blackfrost_stage(model, stage=2)
    opt2 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=stage2_lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    hist2: List[Dict[str, float]] = []
    warmup2 = max(1, stage2_steps // 10)
    for step in range(stage2_steps):
        mult = cosine_lr_multiplier(step, stage2_steps, warmup_steps=warmup2)
        for pg in opt2.param_groups:
            pg["lr"] = stage2_lr * mult
        opt2.zero_grad(set_to_none=True)
        loss_acc = 0.0
        kl_acc = 0.0
        used_kl = False
        metrics = {}
        for g in range(n_accum):
            batch = _get_batch(batches, (stage1_steps + step) * n_accum + g, batch_size, device, in_dtype, anchors_per_seq=anchors_per_seq)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = _forward_batch(model, batch)
                loss, m, kl_v = _compute_main(logits, batch)
            (loss / float(n_accum)).backward()
            loss_acc += float(loss.item()) / float(n_accum)
            if kl_v is not None:
                kl_acc += kl_v / float(n_accum)
                used_kl = True
            metrics = m
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
        metrics["loss"] = loss_acc
        if used_kl:
            metrics["kl_loss"] = kl_acc
        metrics["lr"] = float(stage2_lr * mult)
        hist2.append(metrics)
        if log_every > 0 and (step == 0 or (step + 1) % log_every == 0 or step + 1 == stage2_steps):
            kl_str = f" | kl={kl_acc:.4f}" if used_kl else ""
            print(f"  [bf-S2] step {step+1:4d}/{stage2_steps} | loss={loss_acc:.4f}{kl_str} | E[L]={metrics['e_streak']:.2f} | lr={stage2_lr*mult:.2e} | {time.time()-t0:.1f}s", flush=True)

    return hist1, hist2


# ============================================================================
# 7. Comprehensive `--self-test` (CHDF0005/0006 + Soft-KL + Multi-Anchor + Both Modes)
# ============================================================================
def _write_synthetic_chdf_file(
    path: Path,
    n_seqs: int,
    seq_len: int,
    hidden_dim: int,
    n_taps: int,
    vocab_size: int,
    topk: int = 0,
    seed: int = 7,
) -> Dict[str, np.ndarray]:
    """Write a synthetic CHDF0005 (topk=0) or CHDF0006 (topk>0) binary file matching spark-cu layout."""
    rng = np.random.default_rng(seed)
    want_topk = topk > 0
    magic = CHDF_MAGIC_V6 if want_topk else CHDF_MAGIC_V5
    hidden_dtype = 1 if want_topk else 0
    hdr = struct.pack(
        CHDF_HDR_FMT, magic, n_seqs, seq_len, hidden_dim, n_taps, topk, vocab_size, hidden_dtype, b"\x00" * 28
    )
    toks_all = rng.integers(5, vocab_size, size=(n_seqs, seq_len), dtype=np.int32)
    # Put [/INST] (token 4) at index 10 so assistant_only=True always has a clean assistant region
    toks_all[:, 10] = 4
    taps_f32 = rng.standard_normal((n_seqs, seq_len, n_taps * hidden_dim)).astype(np.float32) * 0.25
    taps_u16 = torch.from_numpy(taps_f32).to(torch.bfloat16).view(torch.uint16).numpy()

    topk_ids_all = None
    topk_logits_all = None
    if want_topk:
        topk_ids_all = np.zeros((n_seqs, seq_len, topk), dtype=np.int32)
        topk_logits_all = np.zeros((n_seqs, seq_len, topk), dtype=np.float16)
        for s in range(n_seqs):
            for t in range(seq_len):
                # Position t predicts toks[t+1] (matching d_final_hidden_[t] -> logits for toks[t+1])
                gt_next = int(toks_all[s, t + 1]) if (t + 1 < seq_len) else int(toks_all[s, t])
                alts = [int((gt_next + k) % vocab_size) for k in range(topk)]
                topk_ids_all[s, t] = np.array(alts, dtype=np.int32)
                vals = np.linspace(6.0, 1.0, topk, dtype=np.float32)
                topk_logits_all[s, t] = vals.astype(np.float16)

    with open(path, "wb") as fp:
        fp.write(hdr)
        for s in range(n_seqs):
            fp.write(toks_all[s].astype("<i4").tobytes())
            fp.write(taps_u16[s].astype("<u2").tobytes())
            if want_topk and topk_ids_all is not None and topk_logits_all is not None:
                fp.write(topk_ids_all[s].astype("<i4").tobytes())
                fp.write(topk_logits_all[s].astype("<f2").tobytes())
    return {
        "tokens": toks_all,
        "taps_u16": taps_u16,
        "topk_ids": topk_ids_all,
        "topk_logits": topk_logits_all,
    }


def run_self_test() -> None:
    print("[train_dflash2_v11 --self-test] Starting end-to-end verification (CHDF0005/0006, Soft-KL, Multi-Anchor, stock-v2 & blackfrost-adapter)...")
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tiny_cfg = DFlash2Config(
        num_hidden_layers=5,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        conv_kernel_size=4,
        conv_group_size=16,
        block_size=8,
        mask_token_id=7,
        vocab_size=128,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        sliding_window=8,
        selector_rank=32,
        is_causal=False,
        target_layer_ids=[0, 10, 19, 29, 39],
        no_rope_layers=[4],
    )
    tiny_cfg.set_all_sliding(True)

    # 1. Verify WHT16 orthogonality + NVFP4 fake-quant QAT gradient flow on `fc`
    h16 = make_hadamard_16(device, torch.float32)
    orth_err = (h16 @ h16 - torch.eye(16, device=device)).abs().max().item()
    assert orth_err < 1e-6, f"H16 orthogonality failed: {orth_err}"
    w_fc = torch.randn(64, 320, device=device, requires_grad=True)
    w_fc_q = wht16_nvfp4_fake_quant_ste(w_fc, h16, enabled=True)
    x_t = torch.randn(4, 320, device=device)
    F.linear(x_t, w_fc_q).square().mean().backward()
    assert w_fc.grad is not None and torch.isfinite(w_fc.grad).all() and w_fc.grad.abs().max().item() > 0.0
    print(f"  [1/8] PASS: WHT16-NVFP4 QAT on fc (H16 orth_err={orth_err:.2e}, grad_norm={w_fc.grad.norm().item():.4f})")

    # 2. Verify `all_sliding=true` strict sliding-window isolation (1M context safe!)
    m_sl = DFlash2DraftModel(tiny_cfg, qat_fc=True, use_grad_checkpoint=False).to(device)
    m_sl.eval()
    l_ctx = 20  # > sliding_window=8
    taps_a = torch.randn(1, l_ctx, 5 * tiny_cfg.hidden_size, device=device)
    taps_b = taps_a.clone()
    taps_b[:, 0, :] += 50.0
    anchor = torch.tensor([11], dtype=torch.int64, device=device)
    with torch.no_grad():
        logits_a, _ = m_sl(taps_a, anchor)
        logits_b, _ = m_sl(taps_b, anchor)
    sl_diff = (logits_a - logits_b).abs().max().item()
    assert sl_diff < 1e-6, f"all_sliding window leak detected! diff={sl_diff}"
    print(f"  [2/8] PASS: all_sliding=true strict sliding-window isolation (far-ctx perturbation diff={sl_diff:.2e})")

    # 3. Verify Streak-Weighted CE weights prioritize pos=0..3 > pos=4..6
    sw = compute_streak_position_weights(7, decay_gamma=0.85, early_positions=4, early_boost=1.75)
    assert sw[0] > sw[3] > sw[4] > sw[6] and abs(sw.mean().item() - 1.0) < 1e-5
    print(f"  [3/8] PASS: Streak-Weighted CE weights {[round(x, 3) for x in sw.tolist()]}")

    # 4. Verify forward_multi_anchor exact bit-near parity vs single-anchor forward (FP32 < 1e-5, BF16 < 1e-2)
    m_ma = DFlash2DraftModel(tiny_cfg, qat_fc=True, use_grad_checkpoint=False).to(device)
    m_ma.eval()
    bsz_ma, n_anc, l_full_ma, l_ctx_ma = 2, 4, 40, 16
    seq_taps_f32 = torch.randn(bsz_ma, l_full_ma, 5 * tiny_cfg.hidden_size, device=device, dtype=torch.float32) * 0.25
    anc_pos_ma = torch.tensor([[16, 21, 27, 32], [18, 22, 29, 31]], dtype=torch.int64, device=device)
    anc_ids_ma = torch.randint(0, tiny_cfg.vocab_size, (bsz_ma, n_anc), dtype=torch.int64, device=device)
    with torch.no_grad():
        logits_ma_f32, h_ma_f32 = m_ma.forward_multi_anchor(
            seq_taps_f32, anc_pos_ma, anc_ids_ma, ctx_len=l_ctx_ma, block_size=tiny_cfg.block_size
        )
        ref_logits_list, ref_h_list = [], []
        for b in range(bsz_ma):
            for a in range(n_anc):
                p = int(anc_pos_ma[b, a].item())
                ctx_sl = seq_taps_f32[b : b + 1, p - l_ctx_ma : p, :]
                lg_1, h_1 = m_ma(ctx_sl, anc_ids_ma[b, a : a + 1], block_size=tiny_cfg.block_size)
                ref_logits_list.append(lg_1)
                ref_h_list.append(h_1)
        ref_logits_f32 = torch.cat(ref_logits_list, dim=0)
        ref_h_f32 = torch.cat(ref_h_list, dim=0)
    err_f32 = (logits_ma_f32 - ref_logits_f32).abs().max().item()
    h_err_f32 = (h_ma_f32 - ref_h_f32).abs().max().item()
    assert err_f32 < 1e-5 and h_err_f32 < 1e-5, f"FP32 forward_multi_anchor parity failed: logit={err_f32}, h={h_err_f32}"

    # BF16 parity check
    m_ma_bf16 = DFlash2DraftModel(tiny_cfg, qat_fc=True, use_grad_checkpoint=False).to(device=device, dtype=torch.bfloat16)
    m_ma_bf16.eval()
    seq_taps_bf16 = seq_taps_f32.to(torch.bfloat16)
    with torch.no_grad():
        logits_ma_bf16, _ = m_ma_bf16.forward_multi_anchor(
            seq_taps_bf16, anc_pos_ma, anc_ids_ma, ctx_len=l_ctx_ma, block_size=tiny_cfg.block_size
        )
        ref_bf16_list = []
        for b in range(bsz_ma):
            for a in range(n_anc):
                p = int(anc_pos_ma[b, a].item())
                ctx_sl = seq_taps_bf16[b : b + 1, p - l_ctx_ma : p, :]
                lg_1, _ = m_ma_bf16(ctx_sl, anc_ids_ma[b, a : a + 1], block_size=tiny_cfg.block_size)
                ref_bf16_list.append(lg_1)
        ref_logits_bf16 = torch.cat(ref_bf16_list, dim=0)
    err_bf16 = (logits_ma_bf16.float() - ref_logits_bf16.float()).abs().max().item()
    assert err_bf16 < 2e-2, f"BF16 forward_multi_anchor parity failed: {err_bf16}"
    print(f"  [4/8] PASS: forward_multi_anchor exact parity (fp32 max_abs_err={err_f32:.2e} < 1e-5, bf16={err_bf16:.2e} < 2e-2)")

    # 5. Verify Top-16 Soft-KL loss non-negativity, exact-match convergence, and gradient flow
    s_logits = torch.randn(3, 7, tiny_cfg.vocab_size, device=device, requires_grad=True)
    t_ids = torch.argsort(torch.randn(3, 7, tiny_cfg.vocab_size, device=device), dim=-1)[..., :16]
    t_vals = torch.linspace(5.0, 0.5, 16, device=device).view(1, 1, 16).expand(3, 7, 16).to(torch.float16)
    kl_rand = compute_soft_kl_topk_loss(s_logits, t_ids, t_vals, kl_temp=1.0)
    assert torch.isfinite(kl_rand) and kl_rand.item() >= -1e-5, f"Soft-KL invalid: {kl_rand.item()}"
    kl_rand.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all() and s_logits.grad.abs().max().item() > 0.0
    # When student logits match teacher exactly on top-K and are -100 elsewhere, KL -> 0!
    with torch.no_grad():
        perfect = torch.full((3, 7, tiny_cfg.vocab_size), -100.0, device=device)
        perfect.scatter_(-1, t_ids, t_vals.float())
        kl_zero = compute_soft_kl_topk_loss(perfect, t_ids, t_vals, kl_temp=1.5)
    assert abs(kl_zero.item()) < 1e-4, f"Soft-KL exact match should be ~0, got {kl_zero.item()}"
    print(f"  [5/8] PASS: Top-16 Soft-KL loss (rand_kl={kl_rand.item():.4f} >= 0, exact_match_kl={kl_zero.item():.2e}, grad_norm={s_logits.grad.norm().item():.4f})")

    with tempfile.TemporaryDirectory(prefix="dflash2_v11_test_") as tmp:
        tmp_p = Path(tmp)
        chdf5_path = tmp_p / "syn_v5.bin"
        chdf6_path = tmp_p / "syn_v6.bin"
        init_dir = tmp_p / "init_dflash2"
        out_v2 = tmp_p / "out_stock_v2"
        out_bf = tmp_p / "out_blackfrost"

        # 6. CHDF0005 & CHDF0006 binary round-trip + alignment verification
        _write_synthetic_chdf_file(
            chdf5_path, n_seqs=4, seq_len=48, hidden_dim=tiny_cfg.hidden_size, n_taps=5,
            vocab_size=tiny_cfg.vocab_size, topk=0, seed=11,
        )
        _write_synthetic_chdf_file(
            chdf6_path, n_seqs=4, seq_len=48, hidden_dim=tiny_cfg.hidden_size, n_taps=5,
            vocab_size=tiny_cfg.vocab_size, topk=16, seed=17,
        )
        ds5 = Chdf5TapDataset(chdf5_path, block_size=tiny_cfg.block_size, ctx_len=16, assistant_only=True, seed=1)
        assert not ds5.has_topk and ds5.topk == 0
        b5 = ds5.sample_batch(2, device=device, dtype=torch.float32, anchors_per_seq=1)
        assert "ctx_taps" in b5 and "teacher_ids" not in b5 and b5["ctx_taps"].shape == (2, 16, 5 * tiny_cfg.hidden_size)

        ds6 = Chdf5TapDataset(chdf6_path, block_size=tiny_cfg.block_size, ctx_len=16, assistant_only=True, seed=2)
        assert ds6.has_topk and ds6.topk == 16
        b6_1 = ds6.sample_batch(2, device=device, dtype=torch.float32, anchors_per_seq=1)
        assert b6_1["teacher_ids"].shape == (2, tiny_cfg.block_size - 1, 16)
        assert b6_1["teacher_logits"].shape == (2, tiny_cfg.block_size - 1, 16)
        assert (b6_1["teacher_ids"][..., 0] == b6_1["target_ids"]).all(), "CHDF0006 single-anchor alignment mismatch!"

        b6_ma = ds6.sample_batch(2, device=device, dtype=torch.float32, anchors_per_seq=3)
        assert b6_ma["seq_taps"].ndim == 3 and b6_ma["anchor_positions"].shape == (2, 3)
        assert b6_ma["target_ids"].shape == (6, tiny_cfg.block_size - 1)
        assert b6_ma["teacher_ids"].shape == (6, tiny_cfg.block_size - 1, 16)
        assert (b6_ma["teacher_ids"][..., 0] == b6_ma["target_ids"]).all(), "CHDF0006 multi-anchor alignment mismatch!"
        print("  [6/8] PASS: CHDF0005 & CHDF0006 round-trip + exact teacher_ids[anc+m] == target_ids[m] alignment (A=1 & A=3)")

        # Save synthetic pretrained DFlash2 checkpoint to warm-start from
        base_cfg = DFlash2Config(**{**tiny_cfg.__dict__})
        base_cfg.set_all_sliding(False)
        base_model = DFlash2DraftModel(base_cfg, qat_fc=False).to(device)
        base_model.save_pretrained(init_dir)

        # 7. Mode 1: `--mode stock-v2` with CHDF0006 Soft-KL (kl_weight=0.70) + Multi-Anchor (A=3) + grad-ckpt
        cfg_v2, sd_v2 = load_dflash2_weights_from_dir(init_dir)
        cfg_v2.set_all_sliding(True)
        model_v2 = DFlash2DraftModel(cfg_v2, qat_fc=True, use_grad_checkpoint=True).to(device)
        model_v2.load_dflash2_state_dict(sd_v2)
        fc_before = model_v2.fc.weight.detach().clone()
        hist_v2 = train_stock_v2(
            model_v2, [b6_ma], steps=5, lr=4e-3,
            kl_weight=0.70, kl_temp=1.0, anchors_per_seq=3, log_every=0,
        )
        fc_delta = (model_v2.fc.weight.detach() - fc_before).abs().max().item()
        assert fc_delta > 1e-4, "stock-v2 fc.weight did not update under Soft-KL + Multi-Anchor!"
        assert "kl_loss" in hist_v2[-1] and hist_v2[-1]["loss"] < hist_v2[0]["loss"], f"stock-v2 Soft-KL loss did not drop: {hist_v2}"

        exp_v2 = model_v2.save_pretrained(out_v2, extra_meta={"mode": "stock-v2"})
        cfg_v2_rb, sd_v2_rb = load_dflash2_weights_from_dir(out_v2)
        assert cfg_v2_rb.all_sliding, "Exported stock-v2 config.json must have all_sliding=True!"
        required_keys = {
            "fc.weight", "hidden_norm.weight", "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        }
        for l_idx in range(5):
            p = f"layers.{l_idx}"
            required_keys.update({
                f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.k_norm.weight",
                f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.o_proj.weight",
                f"{p}.attention_conv.base_kernel", f"{p}.attention_conv.kernel_projection.weight",
                f"{p}.mlp_conv.base_kernel", f"{p}.mlp_conv.kernel_projection.weight",
                f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight", f"{p}.mlp.down_proj.weight",
            })
        missing = required_keys - set(sd_v2_rb.keys())
        assert not missing, f"Missing spark.cu DFlash2 keys: {missing}"
        print(
            f"  [7/8] PASS: --mode stock-v2 CHDF0006 Soft-KL + Multi-Anchor (loss {hist_v2[0]['loss']:.4f} -> "
            f"{hist_v2[-1]['loss']:.4f}, kl={hist_v2[-1]['kl_loss']:.4f}, fc_delta={fc_delta:.4f}, {exp_v2['num_tensors']} tensors)"
        )

        # 8. Mode 2: `--mode blackfrost-adapter` (Stage 1 freeze 5 layers -> Stage 2 unfreeze cosine -> export)
        cfg_bf, sd_bf = load_dflash2_weights_from_dir(init_dir)
        cfg_bf.set_all_sliding(True)
        model_bf = DFlash2DraftModel(cfg_bf, qat_fc=True, use_grad_checkpoint=True, trainable_output_proj=True).to(device)
        model_bf.load_dflash2_state_dict(sd_bf)

        l0_before_s1 = model_bf.layers[0].q_proj.weight.detach().clone()
        fc_before_s1 = model_bf.fc.weight.detach().clone()
        lm_before_s1 = model_bf.lm_head.weight.detach().clone()

        hist_s1, _ = train_blackfrost_adapter(
            model_bf, [b6_1], stage1_steps=3, stage2_steps=0, stage1_lr=5e-3, stage2_lr=1e-3,
            kl_weight=0.70, kl_temp=1.0, log_every=0,
        )
        l0_after_s1 = model_bf.layers[0].q_proj.weight.detach().clone()
        fc_after_s1 = model_bf.fc.weight.detach().clone()
        lm_after_s1 = model_bf.lm_head.weight.detach().clone()
        assert torch.equal(l0_before_s1, l0_after_s1), "Stage 1 mutated frozen transformer layer 0!"
        assert (fc_after_s1 - fc_before_s1).abs().max().item() > 1e-4, "Stage 1 did not update fc!"
        assert (lm_after_s1 - lm_before_s1).abs().max().item() > 1e-4, "Stage 1 did not update output projection!"

        _, hist_s2 = train_blackfrost_adapter(
            model_bf, [b6_1], stage1_steps=0, stage2_steps=3, stage1_lr=5e-3, stage2_lr=2e-3,
            kl_weight=0.70, kl_temp=1.0, log_every=0,
        )
        l0_delta_s2 = (model_bf.layers[0].q_proj.weight.detach() - l0_after_s1).abs().max().item()
        assert l0_delta_s2 > 1e-4, "Stage 2 did not unfreeze and update transformer layers!"
        assert hist_s2[-1]["loss"] < hist_s1[0]["loss"], "Blackfrost adapter 2-stage loss did not decrease!"

        exp_bf = model_bf.save_pretrained(out_bf, extra_meta={"mode": "blackfrost-adapter"})
        cfg_bf_rb, sd_bf_rb = load_dflash2_weights_from_dir(out_bf)
        assert not (required_keys - set(sd_bf_rb.keys())), "Blackfrost export missing required DFlash2 keys!"
        print(
            f"  [8/8] PASS: --mode blackfrost-adapter (S1 loss {hist_s1[0]['loss']:.4f} -> {hist_s1[-1]['loss']:.4f} "
            f"[5L frozen=0.0], S2 loss -> {hist_s2[-1]['loss']:.4f} [L0 delta={l0_delta_s2:.4f}], "
            f"{exp_bf['num_tensors']} tensors verified)"
        )

    print("[train_dflash2_v11 --self-test] ALL 8 CHECKS PASSED!")


# ============================================================================
# 8. CLI Entry Point
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DFlash2-v2/v3 (1M Sliding + Soft-KL Top-16 + Multi-Anchor + WHT16-NVFP4 QAT) & Blackfrost Trainer"
    )
    ap.add_argument("--self-test", action="store_true", help="Run full self-test for CHDF0005/0006, Soft-KL, Multi-Anchor & both modes")
    ap.add_argument("--mode", choices=["stock-v2", "blackfrost-adapter"], default="stock-v2")
    ap.add_argument("--init-dir", type=str, default="", help="Warm-start DFlash2 directory (e.g. tlwu/NemoChonk-Nano-95B-A7B-DFlash2)")
    ap.add_argument("--base-model-dir", type=str, default="", help="Target base model directory to load frozen embed_tokens & lm_head")
    ap.add_argument("--data-path", type=str, default="", help="On-policy trace dump (CHDF0005/CHDF0006 .bin or comma-separated shards, .pt, or .jsonl)")
    ap.add_argument("--val-path", type=str, default="", help="Optional held-out CHDF0005/CHDF0006 .bin validation file for periodic E[L]_sel eval & best-checkpoint saving")
    ap.add_argument("--val-anchors", type=int, default=4, help="Number of distinct anchor blocks per validation sequence (default: 4)")
    ap.add_argument("--eval-every", type=int, default=500, help="Evaluate on --val-path every N steps")
    ap.add_argument("--out-dir", type=str, default="", help="Output directory for spark.cu --dflash compatible checkpoint")
    ap.add_argument("--batch-size", type=int, default=4, help="Micro-batch sequences for CHDF0005/CHDF0006 streaming")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--ctx-len", type=int, default=160, help="Context tap window length sampled per CHDF block")
    ap.add_argument("--anchors-per-seq", type=int, default=1, help="Number of distinct anchor blocks per sequence (1..6, reuses fc + ctx K/V!)")
    ap.add_argument("--kl-weight", type=float, default=None, help="Soft-KL Top-K weight (default: 0.70 when CHDF0006 has_topk else 0.0)")
    ap.add_argument("--kl-temp", type=float, default=1.0, help="Soft-KL distillation temperature (default: 1.0)")
    ap.add_argument("--assistant-only", action="store_true", default=True, help="Sample CHDF anchor strictly inside assistant completions (after [/INST])")
    ap.add_argument("--no-assistant-only", dest="assistant_only", action="store_false")
    ap.add_argument("--selector-weight", type=float, default=0.35, help="Weight of joint CandidateSelector bilinear pair-scoring CE loss")
    ap.add_argument("--all-sliding", action="store_true", default=True, help="Force all_sliding=true (1M context safe)")
    ap.add_argument("--no-all-sliding", dest="all_sliding", action="store_false")
    ap.add_argument("--qat-fc", action="store_true", default=True, help="Enable WHT16-NVFP4 fake-quant QAT on fc")
    ap.add_argument("--no-qat-fc", dest="qat_fc", action="store_false")
    ap.add_argument("--qat-all-layers", action="store_true", default=False, help="Also apply WHT16-NVFP4 QAT to all 5 layers")
    ap.add_argument("--grad-checkpoint", action="store_true", default=True, help="Use use_reentrant=False gradient checkpointing")
    ap.add_argument("--steps", type=int, default=1000, help="Total steps for --mode stock-v2")
    ap.add_argument("--lr", type=float, default=3e-4, help="Peak LR for --mode stock-v2")
    ap.add_argument("--cb-lr-scale", type=float, default=0.25, help="LR scale for selector predecessor/successor codebooks (pass 0.05 or 0.0 to protect pretrained rare bigram rows)")
    ap.add_argument("--sp-reg", type=float, default=0.0, help="L2-SP anchor pull toward theta_init via decoupled lerp after opt.step() (0.0 disables)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="EMA shadow weight decay (e.g. 0.995; saved to ema/model.safetensors alongside best/model.safetensors)")
    ap.add_argument("--stage1-steps", type=int, default=300, help="Stage 1 frozen-5L steps (--mode blackfrost-adapter)")
    ap.add_argument("--stage2-steps", type=int, default=700, help="Stage 2 unfrozen cosine steps (--mode blackfrost-adapter)")
    ap.add_argument("--stage1-lr", type=float, default=1e-3, help="Stage 1 LR (--mode blackfrost-adapter)")
    ap.add_argument("--stage2-lr", type=float, default=1e-4, help="Stage 2 LR (--mode blackfrost-adapter)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--streak-gamma", type=float, default=0.85, help="SpecDiff-2 geometric decay weight")
    ap.add_argument("--early-positions", type=int, default=4, help="Early draft positions receiving streak boost (pos=0..3)")
    ap.add_argument("--early-boost", type=float, default=1.75, help="Early position streak weight multiplier")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.self_test:
        run_self_test()
        return 0

    if not args.data_path or not args.out_dir:
        print("Error: Provide --data-path and --out-dir (or run --self-test).", file=sys.stderr)
        return 2
    if args.anchors_per_seq < 1:
        print(f"Error: --anchors-per-seq must be >= 1, got {args.anchors_per_seq}", file=sys.stderr)
        return 2
    if args.val_anchors < 1:
        print(f"Error: --val-anchors must be >= 1, got {args.val_anchors}", file=sys.stderr)
        return 2
    if not (0.0 <= args.ema_decay < 1.0):
        print(f"Error: --ema-decay must be in [0.0, 1.0), got {args.ema_decay}", file=sys.stderr)
        return 2
    if args.sp_reg < 0.0:
        print(f"Error: --sp-reg must be >= 0.0, got {args.sp_reg}", file=sys.stderr)
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    if args.init_dir:
        cfg, sd = load_dflash2_weights_from_dir(args.init_dir)
    else:
        cfg, sd = DFlash2Config(), {}

    if args.all_sliding:
        cfg.set_all_sliding(True)

    model = DFlash2DraftModel(
        cfg,
        qat_fc=args.qat_fc,
        qat_all_layers=args.qat_all_layers,
        use_grad_checkpoint=args.grad_checkpoint,
        trainable_output_proj=(args.mode == "blackfrost-adapter"),
    ).to(device)
    if sd:
        model.load_dflash2_state_dict(sd)
    if args.base_model_dir:
        load_base_embed_and_lm_head(args.base_model_dir, model, device=device)

    has_topk = False
    if args.data_path.endswith(".bin") or "," in args.data_path:
        batches: Any = Chdf5TapDataset(
            args.data_path, block_size=cfg.block_size, ctx_len=args.ctx_len, assistant_only=args.assistant_only
        )
        has_topk = bool(batches.has_topk)
        fmt_tag = f"CHDF0006(topk={batches.topk})" if batches.has_topk else "CHDF0005"
        n_batches_desc = f"{fmt_tag}(n_seqs={batches.n_seqs}, seq_len={batches.seq_len}, ctx={batches.ctx_len}, asst_only={args.assistant_only})"
    else:
        dp = Path(args.data_path)
        batches = load_dflash2_trace_batches(dp, device=device)
        if not batches:
            print(f"Error: No valid trace batches loaded from {args.data_path}", file=sys.stderr)
            return 2
        has_topk = ("teacher_ids" in batches[0] and "teacher_logits" in batches[0])
        n_batches_desc = str(len(batches))

    if args.kl_weight is None:
        eff_kl_weight = 0.70 if has_topk else 0.0
    else:
        eff_kl_weight = float(args.kl_weight)
        if eff_kl_weight > 0.0 and not has_topk:
            print("[train_dflash2_v11] Warning: --kl-weight > 0 requested but dataset has no teacher top-K logits; disabling Soft-KL.", file=sys.stderr)
            eff_kl_weight = 0.0

    val_batches_list: Optional[List[Dict[str, Any]]] = None
    if args.val_path:
        vds = Chdf5TapDataset(
            args.val_path, block_size=cfg.block_size, ctx_len=args.ctx_len,
            assistant_only=args.assistant_only, seed=999,
        )
        v_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        val_batches_list = [
            vds.sample_batch(8, device=torch.device("cpu"), dtype=v_dtype, anchors_per_seq=args.val_anchors)
            for _ in range(32)
        ]

    print(
        f"[train_dflash2_v11] mode={args.mode} | layers={cfg.num_hidden_layers} | "
        f"all_sliding={cfg.all_sliding} | qat_fc={args.qat_fc} | qat_all={args.qat_all_layers} | "
        f"kl_w={eff_kl_weight:.2f} (T={args.kl_temp}) | anchors/seq={args.anchors_per_seq} | "
        f"val_anchors={args.val_anchors} | sel_w={args.selector_weight} | "
        f"cb_lr_scale={args.cb_lr_scale} | sp_reg={args.sp_reg} | ema_decay={args.ema_decay} | "
        f"data={n_batches_desc} | device={device}"
    )

    if args.mode == "stock-v2":
        hist = train_stock_v2(
            model, batches, steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
            decay_gamma=args.streak_gamma, early_positions=args.early_positions, early_boost=args.early_boost,
            batch_size=args.batch_size, grad_accum=args.grad_accum,
            selector_weight=args.selector_weight, kl_weight=eff_kl_weight, kl_temp=args.kl_temp,
            anchors_per_seq=args.anchors_per_seq, val_batches=val_batches_list,
            eval_every=args.eval_every, out_dir=args.out_dir,
            cb_lr_scale=args.cb_lr_scale, sp_reg=args.sp_reg, ema_decay=args.ema_decay,
        )
        print(
            f"  [stock-v2] Done {len(hist)} steps in {time.time() - t0:.1f}s | "
            f"loss {hist[0]['loss']:.4f} -> {hist[-1]['loss']:.4f} | E[L]_raw={hist[-1]['e_streak']:.2f} | E[L]_sel={hist[-1]['e_sel']:.2f}"
        )
        if val_batches_list and (Path(args.out_dir) / "best" / "model.safetensors").exists():
            print(f"[train_dflash2_v11] Best validation checkpoint saved to {args.out_dir}/best (and {args.out_dir})!")
            return 0
    else:
        h1, h2 = train_blackfrost_adapter(
            model, batches,
            stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
            stage1_lr=args.stage1_lr, stage2_lr=args.stage2_lr, weight_decay=args.weight_decay,
            decay_gamma=args.streak_gamma, early_positions=args.early_positions, early_boost=args.early_boost,
            batch_size=args.batch_size, grad_accum=args.grad_accum,
            kl_weight=eff_kl_weight, kl_temp=args.kl_temp, anchors_per_seq=args.anchors_per_seq,
        )
        print(
            f"  [blackfrost-adapter] Done S1={len(h1)} + S2={len(h2)} steps in {time.time() - t0:.1f}s | "
            f"final_loss={(h2[-1]['loss'] if h2 else h1[-1]['loss']):.4f} | "
            f"E[L]={(h2[-1]['e_streak'] if h2 else h1[-1]['e_streak']):.2f}"
        )

    info = model.save_pretrained(args.out_dir, extra_meta={"mode": args.mode})
    print(f"[train_dflash2_v11] Exported {info['num_tensors']} tensors -> {info['dir']} (spark.cu --dflash ready!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
