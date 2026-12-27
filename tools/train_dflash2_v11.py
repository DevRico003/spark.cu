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
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        return {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "dflash2",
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
            "selector_rank": int(self.selector_rank),
            "is_causal": bool(self.is_causal),
            "all_sliding": bool(self.all_sliding),
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "no_rope_layers": [int(x) for x in self.no_rope_layers],
            "layer_types": list(self.layer_types[: self.num_hidden_layers]),
        }

    @classmethod
    def from_config_json(cls, path: Path) -> "DFlash2Config":
        with open(path, "r", encoding="utf-8") as fp:
            d = json.load(fp)
        cfg = cls()
        for k in (
            "num_hidden_layers", "hidden_size", "intermediate_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "conv_kernel_size", "conv_group_size", "block_size",
            "mask_token_id", "vocab_size", "sliding_window", "selector_rank",
        ):
            if k in d:
                setattr(cfg, k, int(d[k]))
        for k in ("rope_theta", "rms_norm_eps"):
            if k in d:
                setattr(cfg, k, float(d[k]))
        if "is_causal" in d:
            cfg.is_causal = bool(d["is_causal"])
        if "target_layer_ids" in d:
            cfg.target_layer_ids = [int(x) for x in d["target_layer_ids"]]
        if "no_rope_layers" in d:
            cfg.no_rope_layers = [int(x) for x in d["no_rope_layers"]]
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
            k_c = apply_qwen3_half_rope(k_c, ctx_pos, self.cfg.rope_theta)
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
            q = apply_qwen3_half_rope(q, blk_pos, self.cfg.rope_theta)
            kn = apply_qwen3_half_rope(kn, blk_pos, self.cfg.rope_theta)

        k_all = torch.cat([k_ctx, kn], dim=1)  # [B, L_ctx + B_blk, H_kv, Dh]
        v_all = torch.cat([v_ctx, vn], dim=1)
        l_ctx = k_ctx.shape[1]

        # GQA head expansion
        rep = n_qh // n_kvh
        k_rep = k_all.unsqueeze(3).expand(bsz, l_ctx + blk_len, n_kvh, rep, dh).reshape(bsz, l_ctx + blk_len, n_qh, dh)
        v_rep = v_all.unsqueeze(3).expand(bsz, l_ctx + blk_len, n_kvh, rep, dh).reshape(bsz, l_ctx + blk_len, n_qh, dh)

        # Build exact sliding / causal attention mask [B_blk, L_ctx + B_blk]
        # Context keys have positions `ctx_pos`; block keys have positions `blk_pos`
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
        )

        # Scaled dot-product attention in FP32 for exact numerical stability
        qt = q.transpose(1, 2).float()      # [B, H_q, B_blk, Dh]
        kt = k_rep.transpose(1, 2).float()  # [B, H_q, L_tot, Dh]
        vt = v_rep.transpose(1, 2).float()
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * (1.0 / math.sqrt(float(dh)))
        scores = scores + attn_bias[None, None, :, :]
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
# 6. On-Policy Trace Cache Loader (.pt or JSONL) & Training Loops
# ============================================================================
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
    raise ValueError(f"Unsupported trace format: {p} (expected .pt or .jsonl)")


def train_stock_v2(
    model: DFlash2DraftModel,
    batches: Sequence[Dict[str, torch.Tensor]],
    steps: int,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
) -> List[Dict[str, float]]:
    """Train DFlash2-v2 (`all_sliding=True`, WHT16-NVFP4 QAT on `fc`, streak-weighted CE)."""
    model.cfg.set_all_sliding(True)
    model.qat_fc = True
    for p in model.parameters():
        p.requires_grad_(True)
    model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    model.train()
    history: List[Dict[str, float]] = []
    warmup = max(1, steps // 10)
    for step in range(steps):
        mult = cosine_lr_multiplier(step, steps, warmup_steps=warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        batch = batches[step % len(batches)]
        opt.zero_grad(set_to_none=True)
        logits, _ = model(batch["ctx_taps"], batch["anchor_ids"], block_size=batch["target_ids"].shape[1] + 1)
        loss, metrics = compute_streak_weighted_ce(
            logits, batch["target_ids"], decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        metrics["loss"] = float(loss.item())
        metrics["lr"] = float(lr * mult)
        history.append(metrics)
    return history


def train_blackfrost_adapter(
    model: DFlash2DraftModel,
    batches: Sequence[Dict[str, torch.Tensor]],
    stage1_steps: int,
    stage2_steps: int,
    stage1_lr: float = 1e-3,
    stage2_lr: float = 1e-4,
    weight_decay: float = 0.01,
    decay_gamma: float = 0.85,
    early_positions: int = 4,
    early_boost: float = 1.75,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    """2-stage fast alignment for Uncensored Blackfrost."""
    model.train()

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
        batch = batches[step % len(batches)]
        opt1.zero_grad(set_to_none=True)
        logits, _ = model(batch["ctx_taps"], batch["anchor_ids"], block_size=batch["target_ids"].shape[1] + 1)
        loss, metrics = compute_streak_weighted_ce(
            logits, batch["target_ids"], decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt1.step()
        metrics["loss"] = float(loss.item())
        hist1.append(metrics)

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
        batch = batches[step % len(batches)]
        opt2.zero_grad(set_to_none=True)
        logits, _ = model(batch["ctx_taps"], batch["anchor_ids"], block_size=batch["target_ids"].shape[1] + 1)
        loss, metrics = compute_streak_weighted_ce(
            logits, batch["target_ids"], decay_gamma=decay_gamma, early_positions=early_positions, early_boost=early_boost
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
        metrics["loss"] = float(loss.item())
        metrics["lr"] = float(stage2_lr * mult)
        hist2.append(metrics)

    return hist1, hist2


# ============================================================================
# 7. Comprehensive `--self-test` (Both Modes + WHT16-NVFP4 QAT + Sliding + Export)
# ============================================================================
def run_self_test() -> None:
    print("[train_dflash2_v11 --self-test] Starting end-to-end verification of stock-v2 & blackfrost-adapter...")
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
    print(f"  [1/5] PASS: WHT16-NVFP4 QAT on fc (H16 orth_err={orth_err:.2e}, grad_norm={w_fc.grad.norm().item():.4f})")

    # 2. Verify `all_sliding=true` strict sliding-window isolation (1M context safe!)
    m_sl = DFlash2DraftModel(tiny_cfg, qat_fc=True, use_grad_checkpoint=False).to(device)
    m_sl.eval()
    l_ctx = 20  # > sliding_window=8
    taps_a = torch.randn(1, l_ctx, 5 * tiny_cfg.hidden_size, device=device)
    taps_b = taps_a.clone()
    # Perturb context token 0 (distance = 20 - 0 >= 8 for ALL block queries at pos 20..27!)
    taps_b[:, 0, :] += 50.0
    anchor = torch.tensor([11], dtype=torch.int64, device=device)
    with torch.no_grad():
        logits_a, _ = m_sl(taps_a, anchor)
        logits_b, _ = m_sl(taps_b, anchor)
    sl_diff = (logits_a - logits_b).abs().max().item()
    assert sl_diff < 1e-6, f"all_sliding window leak detected! diff={sl_diff}"
    print(f"  [2/5] PASS: all_sliding=true strict sliding-window isolation (far-ctx perturbation diff={sl_diff:.2e})")

    # 3. Verify Streak-Weighted CE weights prioritize pos=0..3 > pos=4..6
    sw = compute_streak_position_weights(7, decay_gamma=0.85, early_positions=4, early_boost=1.75)
    assert sw[0] > sw[3] > sw[4] > sw[6] and abs(sw.mean().item() - 1.0) < 1e-5
    print(f"  [3/5] PASS: Streak-Weighted CE weights {[round(x, 3) for x in sw.tolist()]}")

    # Build synthetic on-policy trace batch
    syn_batch = {
        "ctx_taps": torch.randn(2, 16, 5 * tiny_cfg.hidden_size, device=device) * 0.25,
        "anchor_ids": torch.randint(0, tiny_cfg.vocab_size, (2,), device=device),
        "target_ids": torch.randint(0, tiny_cfg.vocab_size, (2, tiny_cfg.block_size - 1), device=device),
    }

    with tempfile.TemporaryDirectory(prefix="dflash2_v11_test_") as tmp:
        init_dir = Path(tmp) / "init_dflash2"
        out_v2 = Path(tmp) / "out_stock_v2"
        out_bf = Path(tmp) / "out_blackfrost"

        # Save synthetic pretrained DFlash2 checkpoint to warm-start from (simulating tlwu/NemoChonk-DFlash2)
        base_cfg = DFlash2Config(**{**tiny_cfg.__dict__})
        base_cfg.set_all_sliding(False)  # original stock has full_attention on layer 4!
        base_model = DFlash2DraftModel(base_cfg, qat_fc=False).to(device)
        base_model.save_pretrained(init_dir)

        # 4. Mode 1: `--mode stock-v2` (warm-start -> all_sliding=true + WHT16-NVFP4 QAT on fc + grad-ckpt + export)
        cfg_v2, sd_v2 = load_dflash2_weights_from_dir(init_dir)
        cfg_v2.set_all_sliding(True)
        model_v2 = DFlash2DraftModel(cfg_v2, qat_fc=True, use_grad_checkpoint=True).to(device)
        model_v2.load_dflash2_state_dict(sd_v2)
        fc_before = model_v2.fc.weight.detach().clone()
        hist_v2 = train_stock_v2(model_v2, [syn_batch], steps=4, lr=3e-3)
        fc_delta = (model_v2.fc.weight.detach() - fc_before).abs().max().item()
        assert fc_delta > 1e-4, "stock-v2 fc.weight did not update under WHT16-NVFP4 QAT!"
        assert hist_v2[-1]["loss"] < hist_v2[0]["loss"], f"stock-v2 loss did not drop: {hist_v2}"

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
            f"  [4/5] PASS: --mode stock-v2 (loss {hist_v2[0]['loss']:.4f} -> {hist_v2[-1]['loss']:.4f}, "
            f"fc_delta={fc_delta:.4f}, all_sliding=True, {exp_v2['num_tensors']} tensors verified)"
        )

        # 5. Mode 2: `--mode blackfrost-adapter` (Stage 1 freeze 5 layers -> Stage 2 unfreeze cosine -> export)
        cfg_bf, sd_bf = load_dflash2_weights_from_dir(init_dir)
        cfg_bf.set_all_sliding(True)
        model_bf = DFlash2DraftModel(cfg_bf, qat_fc=True, use_grad_checkpoint=True, trainable_output_proj=True).to(device)
        model_bf.load_dflash2_state_dict(sd_bf)

        l0_before_s1 = model_bf.layers[0].q_proj.weight.detach().clone()
        fc_before_s1 = model_bf.fc.weight.detach().clone()
        lm_before_s1 = model_bf.lm_head.weight.detach().clone()

        # Run Stage 1 explicitly to assert 0.0 drift on frozen 5 layers!
        hist_s1, _ = train_blackfrost_adapter(
            model_bf, [syn_batch], stage1_steps=3, stage2_steps=0, stage1_lr=5e-3, stage2_lr=1e-3
        )
        # Note: train_blackfrost_adapter unfreezes for stage2 after stage1, so check weights before stage2!
        l0_after_s1 = model_bf.layers[0].q_proj.weight.detach().clone()
        fc_after_s1 = model_bf.fc.weight.detach().clone()
        lm_after_s1 = model_bf.lm_head.weight.detach().clone()
        assert torch.equal(l0_before_s1, l0_after_s1), "Stage 1 mutated frozen transformer layer 0!"
        assert (fc_after_s1 - fc_before_s1).abs().max().item() > 1e-4, "Stage 1 did not update fc!"
        assert (lm_after_s1 - lm_before_s1).abs().max().item() > 1e-4, "Stage 1 did not update output projection!"

        # Now run Stage 2 (unfrozen low-LR cosine)
        _, hist_s2 = train_blackfrost_adapter(
            model_bf, [syn_batch], stage1_steps=0, stage2_steps=3, stage1_lr=5e-3, stage2_lr=2e-3
        )
        l0_delta_s2 = (model_bf.layers[0].q_proj.weight.detach() - l0_after_s1).abs().max().item()
        assert l0_delta_s2 > 1e-4, "Stage 2 did not unfreeze and update transformer layers!"
        assert hist_s2[-1]["loss"] < hist_s1[0]["loss"], "Blackfrost adapter 2-stage loss did not decrease!"

        exp_bf = model_bf.save_pretrained(out_bf, extra_meta={"mode": "blackfrost-adapter"})
        cfg_bf_rb, sd_bf_rb = load_dflash2_weights_from_dir(out_bf)
        assert not (required_keys - set(sd_bf_rb.keys())), "Blackfrost export missing required DFlash2 keys!"
        print(
            f"  [5/5] PASS: --mode blackfrost-adapter (S1 loss {hist_s1[0]['loss']:.4f} -> {hist_s1[-1]['loss']:.4f} "
            f"[5L frozen=0.0], S2 loss -> {hist_s2[-1]['loss']:.4f} [L0 delta={l0_delta_s2:.4f}], "
            f"{exp_bf['num_tensors']} tensors verified)"
        )

    print("[train_dflash2_v11 --self-test] ALL 5 CHECKS PASSED!")


# ============================================================================
# 8. CLI Entry Point
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DFlash2-v2 (1M Sliding + WHT16-NVFP4 QAT) & DFlash2-Blackfrost 2-Stage Trainer"
    )
    ap.add_argument("--self-test", action="store_true", help="Run full self-test for both modes and exit 0")
    ap.add_argument("--mode", choices=["stock-v2", "blackfrost-adapter"], default="stock-v2")
    ap.add_argument("--init-dir", type=str, default="", help="Warm-start DFlash2 directory (e.g. tlwu/NemoChonk-Nano-95B-A7B-DFlash2)")
    ap.add_argument("--data-path", type=str, default="", help="On-policy trace dump (.pt hidden-tap cache or .jsonl)")
    ap.add_argument("--out-dir", type=str, default="", help="Output directory for spark.cu --dflash compatible checkpoint")
    ap.add_argument("--all-sliding", action="store_true", default=True, help="Force all_sliding=true (1M context safe)")
    ap.add_argument("--no-all-sliding", dest="all_sliding", action="store_false")
    ap.add_argument("--qat-fc", action="store_true", default=True, help="Enable WHT16-NVFP4 fake-quant QAT on fc")
    ap.add_argument("--no-qat-fc", dest="qat_fc", action="store_false")
    ap.add_argument("--qat-all-layers", action="store_true", default=False, help="Also apply WHT16-NVFP4 QAT to all 5 layers")
    ap.add_argument("--grad-checkpoint", action="store_true", default=True, help="Use use_reentrant=False gradient checkpointing")
    ap.add_argument("--steps", type=int, default=1000, help="Total steps for --mode stock-v2")
    ap.add_argument("--lr", type=float, default=3e-4, help="Peak LR for --mode stock-v2")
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

    batches = load_dflash2_trace_batches(args.data_path, device=device)
    if not batches:
        print(f"Error: No valid trace batches loaded from {args.data_path}", file=sys.stderr)
        return 2

    print(
        f"[train_dflash2_v11] mode={args.mode} | layers={cfg.num_hidden_layers} | "
        f"all_sliding={cfg.all_sliding} | qat_fc={args.qat_fc} | batches={len(batches)} | device={device}"
    )

    if args.mode == "stock-v2":
        hist = train_stock_v2(
            model, batches, steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
            decay_gamma=args.streak_gamma, early_positions=args.early_positions, early_boost=args.early_boost,
        )
        print(
            f"  [stock-v2] Done {len(hist)} steps in {time.time() - t0:.1f}s | "
            f"loss {hist[0]['loss']:.4f} -> {hist[-1]['loss']:.4f} | E[L]={hist[-1]['e_streak']:.2f}"
        )
    else:
        h1, h2 = train_blackfrost_adapter(
            model, batches,
            stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
            stage1_lr=args.stage1_lr, stage2_lr=args.stage2_lr, weight_decay=args.weight_decay,
            decay_gamma=args.streak_gamma, early_positions=args.early_positions, early_boost=args.early_boost,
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
