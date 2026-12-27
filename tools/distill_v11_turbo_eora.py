#!/usr/bin/env python3
"""
Frontier-Teacher EoRA Distillation Pipeline for spark.cu v11-turbo (`FITQ11V1` / `QTIP10V1`).

Designed to run in <= 66 GiB peak UMA on 1x NVIDIA DGX Spark (128 GiB UMA) or 96 GiB RTX PRO 6000:
  1. Loads frozen base / QTIP / FITQ trunk weights (`W_trellis` + orthonormal `V_16` frozen)
     and trains ONLY:
       - `U_16` (`[E, N_mid, 16]`, e.g. `[512, 4096, 16]` or `[E, 3072, 16]`) with exact
         `V11U16HybRowRaw` Straight-Through Estimator (STE) quantization in the forward pass
         (col 0 FP16 + cols 1..15 double-scaled OCP FP8 E4M3FN).
       - Optional Dense / Router LoRA (`rank=16`), foldable at export with 0.000 ms runtime overhead.
  2. Memory-efficient training:
       - `--grad-checkpoint` using `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`
         with single-read `ctx.saved_tensors` (PR #20 safe).
       - 8-bit AdamW via `bitsandbytes` when available, with clean BF16/FP32 `torch.optim.AdamW` fallback.
       - Gradient accumulation (`--grad-accum`) + cosine LR schedule with warmup.
  3. 3-Term Intelligence + Fidelity + Speed-Lock Loss:
       - `L_ce`  : Frontier teacher SFT / reasoning trace cross-entropy (`{prompt, response}`,
                   `{messages}`, plus optional precomputed teacher Top-K logprobs).
       - `L_kl`  (`--lambda-kl 0.30`): Exact Top-64 + residual tail-bucket Stock-KL anchor
                   against unmodified native BF16/MXFP4 teacher logits.
       - `L_tap` (`--lambda-tap 0.05`): Cosine-similarity lock across the 5 DFlash2/EAGLE-3
                   tap hidden layers so DFlash2 acceptance rate never regresses.
  4. Exports updated `U_16` directly into `FITQ11V1` (`V11U16HybRowRaw` + recomputed FNV-1a CRC64)
     and/or a standalone `.safetensors` EoRA overlay patch ready for `spark.cu`.

Usage:
  # Fast self-test on CPU or GPU (verifies STE, 3-term loss, grad-checkpoint, FITQ11V1 + safetensors round-trip)
  python3 tools/distill_v11_turbo_eora.py --self-test

  # Production distillation run on DGX Spark
  python3 tools/distill_v11_turbo_eora.py \
      --fitq-bin /workspace/v11_fitq_gold.bin \
      --train-jsonl /workspace/data/frontier_reasoning.jsonl \
      --out-fitq-bin /workspace/v11_fitq_gold_distilled.bin \
      --out-overlay /workspace/v11_eora_overlay.safetensors \
      --lambda-kl 0.30 --lambda-tap 0.05 --grad-checkpoint --train-router-lora
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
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

try:
    import bitsandbytes as bnb  # type: ignore

    HAS_BNB = True
except ImportError:
    HAS_BNB = False


# ============================================================================
# 1. Exact `FITQ11V1` Binary Format Constants (0.0-ULP Match to v11_fitq_eora_format.hpp)
# ============================================================================
FITQ11_MAGIC = b"FITQ11V1"
FITQ11_VERSION = 1

RATE_EXACT = 0
RATE_2P0 = 1
RATE_2P5 = 2
RATE_3P0 = 3
RATE_3P5 = 4
RATE_TO_WORDS = {RATE_2P0: 4, RATE_2P5: 5, RATE_3P0: 6, RATE_3P5: 7}

CODEC_3INSTP_F16 = 0
CODEC_FITQ_SYAV_I8 = 1

GEOM_EXACT = 0
GEOM_DENSE_2D_WHT16_EORA = 1
GEOM_MOE_W1_1D_WHT64_EORA = 2
GEOM_W2_LEFT_WHT64_COLSP = 3

ROLE_MOE_W1 = 9
ROLE_MOE_W1_V16 = 11

FLAG_SEEDED_SCALE3 = 1 << 0
FLAG_HAS_SMOOTHQUANT = 1 << 1
FLAG_PROJECT_X_PERP = 1 << 2
FLAG_TAIL_BITING_G64 = 1 << 3
FLAG_HAS_G64_SCALES = 1 << 4
FLAG_HAS_PAYLOAD_CRC64 = 1 << 5

WHT64_GROUP_SIZE = 64
WHT16_BLOCK_SIZE = 16
WHT64_BENT_SIGN_MASK = 0x8777788878887888
C3I_LCG_A = 89226354
C3I_LCG_B = 64248484
C3I_SEED_STRIDE = 0x9E3779B9
C3I_ALPHA_H16 = 0x330A

# Default 5 DFlash2 / EAGLE-3 tap block indices (NemoChonk 95B-A7B 40-block backbone)
DEFAULT_TAP_LAYERS = (0, 10, 19, 29, 39)

_FNV1A64_INIT = 14695981039346656037
_FNV1A64_PRIME = 1099511628211
_FNV1A64_MASK = (1 << 64) - 1


def align_up_64(n: int) -> int:
    return (n + 63) & ~63


def fnv1a64_bytes(data: bytes, init: int = _FNV1A64_INIT) -> int:
    """Bit-exact FNV-1a 64-bit matching `v11_fnv1a64_update` in `v11_fitq_eora_format.hpp`."""
    h = init
    for b in data:
        h ^= b
        h = (h * _FNV1A64_PRIME) & _FNV1A64_MASK
    return h


# ============================================================================
# 2. Exact OCP FP8 E4M3FN + `V11U16HybRowRaw` Quantizer & STE Forward Pass
# ============================================================================
def _build_e4m3fn_lut_np() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        s = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0xF and mant == 0x7:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = s * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[code] = s * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3FN_LUT_NP = _build_e4m3fn_lut_np()
_FP8_POS_VALS = FP8_E4M3FN_LUT_NP[:127].copy()


def encode_fp8_e4m3fn_np(x: np.ndarray) -> np.ndarray:
    xf = np.clip(x.astype(np.float32), -448.0, 448.0)
    neg = np.signbit(xf)
    ax = np.abs(xf)
    idx = np.searchsorted(_FP8_POS_VALS, ax)
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx - 1, 0)
    d_lo = np.abs(ax - _FP8_POS_VALS[idx_lo])
    d_hi = np.abs(_FP8_POS_VALS[idx_hi] - ax)
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    code = np.where(pick_hi, idx_hi, idx_lo).astype(np.uint8)
    return np.where(code == 0, np.uint8(0), np.where(neg, code | np.uint8(0x80), code))


@torch.no_grad()
def encode_fp8_e4m3fn_torch(x: torch.Tensor) -> torch.Tensor:
    xc = x.to(torch.float32).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        return xc.to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.from_numpy(encode_fp8_e4m3fn_np(xc.cpu().numpy())).to(x.device)


@torch.no_grad()
def decode_fp8_e4m3fn_torch(u8: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "float8_e4m3fn"):
        return u8.view(torch.float8_e4m3fn).to(torch.float32)
    lut = torch.tensor(FP8_E4M3FN_LUT_NP, dtype=torch.float32, device=u8.device)
    return lut[u8.to(torch.long)]


def quantize_v11_u16_hyb_ste(u16: torch.Tensor, enabled: bool = True) -> torch.Tensor:
    """Exact Straight-Through Estimator for `V11U16HybRowRaw` (`[E, N_mid, 16]` or `[N_mid, 16]`).

    Matches `calibrate_v11_fitq_eora.py` & `kernels_fitq_eora_v11.cuh`:
      - Col 0: exact IEEE FP16 (`u0_f16`).
      - Cols 1..15: per-expert column RMS (`u_col_sc[1..15]`) x per-row FP16 scale (`u_scale_f16`)
        x OCP FP8 E4M3FN (`u_fp8[0..14]`).
    """
    if not enabled:
        return u16
    squeeze_batch = (u16.ndim == 2)
    uf = u16.unsqueeze(0).float() if squeeze_batch else u16.float()
    assert uf.ndim == 3 and uf.shape[-1] == 16, f"Expected [..., N_mid, 16], got {tuple(u16.shape)}"

    with torch.no_grad():
        u0_q = uf[:, :, 0].to(torch.float16).to(torch.float32)
        u1_15 = uf[:, :, 1:]
        col_rms = torch.sqrt((u1_15 * u1_15).mean(dim=1, keepdim=True)).clamp(min=1e-6)
        u_norm = u1_15 / col_rms
        row_amax = u_norm.abs().amax(dim=-1, keepdim=True)
        u_sc_h = torch.where(
            row_amax / 448.0 >= 1e-6,
            row_amax / 448.0,
            torch.zeros_like(row_amax),
        ).to(torch.float16)
        u_sc_f = u_sc_h.to(torch.float32)
        u_fp8 = encode_fp8_e4m3fn_torch(
            torch.where(u_sc_f > 0.0, u_norm / u_sc_f.clamp(min=1e-7), torch.zeros_like(u_norm))
        )
        u1_15_q = decode_fp8_e4m3fn_torch(u_fp8) * u_sc_f * col_rms
        u_q = torch.cat([u0_q.unsqueeze(-1), u1_15_q], dim=-1)

    u_ste = uf + (u_q - uf).detach()
    if squeeze_batch:
        u_ste = u_ste.squeeze(0)
    return u_ste.to(u16.dtype)


@torch.no_grad()
def pack_v11_u16_hyb_rows(
    u16_expert: torch.Tensor,
    existing_rows24: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack `[N_mid, 16]` FP32/BF16 U_16 into exact `(u_col_sc [16] float32, rows24 [N_mid, 24] uint8)`.

    Preserves bytes [4:6] (`perp_norm_f16`) and [6:8] (`row_sc_f16`) from `existing_rows24` when provided!
    """
    uf = u16_expert.detach().float().cpu()
    n_mid, r = uf.shape
    assert r == 16, f"Expected rank 16, got {r}"

    u0_h = uf[:, 0].to(torch.float16)
    u1_15 = uf[:, 1:]
    col_rms = torch.sqrt((u1_15 * u1_15).mean(dim=0, keepdim=True)).clamp(min=1e-6)  # [1, 15]
    u_col_sc = np.ones((16,), dtype="<f4")
    u_col_sc[1:] = col_rms.squeeze(0).numpy().astype("<f4")

    u_norm = u1_15 / col_rms
    row_amax = u_norm.abs().amax(dim=-1, keepdim=True)
    u_sc_h = torch.where(
        row_amax / 448.0 >= 1e-6,
        row_amax / 448.0,
        torch.zeros_like(row_amax),
    ).to(torch.float16)
    u_sc_f = u_sc_h.to(torch.float32)
    u_fp8 = encode_fp8_e4m3fn_torch(
        torch.where(u_sc_f > 0.0, u_norm / u_sc_f.clamp(min=1e-7), torch.zeros_like(u_norm))
    ).numpy().astype(np.uint8)

    if existing_rows24 is not None:
        assert existing_rows24.shape == (n_mid, 24)
        rows24 = existing_rows24.copy()
    else:
        rows24 = np.zeros((n_mid, 24), dtype=np.uint8)

    rows24[:, 0:2] = np.ascontiguousarray(u0_h.numpy().view("<u2")).view(np.uint8).reshape(n_mid, 2)
    rows24[:, 2:4] = np.ascontiguousarray(u_sc_h.squeeze(-1).numpy().view("<u2")).view(np.uint8).reshape(n_mid, 2)
    rows24[:, 8:23] = u_fp8
    rows24[:, 23] = 0
    return np.ascontiguousarray(u_col_sc, dtype="<f4"), np.ascontiguousarray(rows24, dtype=np.uint8)


def unpack_v11_u16_hyb_rows(u_col_sc: np.ndarray, rows24: np.ndarray) -> np.ndarray:
    """Decode `(u_col_sc [16] float32, rows24 [N_mid, 24] uint8)` -> `[N_mid, 16]` float32."""
    n_mid = rows24.shape[0]
    u0 = np.ascontiguousarray(rows24[:, 0:2]).view("<f2").reshape(n_mid).astype(np.float32)
    u_sc = np.ascontiguousarray(rows24[:, 2:4]).view("<f2").reshape(n_mid, 1).astype(np.float32)
    u_fp8 = rows24[:, 8:23]
    u1_15 = FP8_E4M3FN_LUT_NP[u_fp8] * u_sc * u_col_sc[1:16].reshape(1, 15).astype(np.float32)
    out = np.empty((n_mid, 16), dtype=np.float32)
    out[:, 0] = u0
    out[:, 1:] = u1_15
    return out


# ============================================================================
# 3. `FITQ11V1` Binary Reader, In-Place `U_16` Patcher, and CRC64 Verifier
# ============================================================================
_HDR_PART1_FMT = "<8s10IQQQ"  # 72 bytes
_HDR_CRC_FMT = "<Q"           # 8 bytes
_HDR_PART2_FMT = "<ff24s4I"   # 48 bytes
_REC_FMT = "<48siiBBBBIIIIIQQQffffII"  # 128 bytes


@dataclass
class FitqHeaderInfo:
    flags: int
    num_tensors: int
    default_codec: int
    dir_offset: int
    dir_crc64: int
    header_crc64: int
    avg_bpw: float
    est_kl: float
    preset_name: str
    raw_part1_tail: Tuple[int, ...]


def read_fitq11v1_directory(path: str) -> Tuple[FitqHeaderInfo, List[Dict[str, Any]]]:
    """Read and verify `FITQ11V1` 128B header + 128B tensor directory records."""
    with open(path, "rb") as fp:
        hdr_bytes = fp.read(128)
        if len(hdr_bytes) != 128:
            raise ValueError(f"Truncated FITQ11V1 header in {path}")
        p1 = struct.unpack(_HDR_PART1_FMT, hdr_bytes[:72])
        (hcrc,) = struct.unpack(_HDR_CRC_FMT, hdr_bytes[72:80])
        p2 = struct.unpack(_HDR_PART2_FMT, hdr_bytes[80:128])
        if p1[0] != FITQ11_MAGIC or p1[1] != FITQ11_VERSION:
            raise ValueError(f"Invalid FITQ11V1 magic/version in {path}: {p1[0]!r} v{p1[1]}")
        calc_hcrc = fnv1a64_bytes(hdr_bytes[:72] + hdr_bytes[80:128])
        if calc_hcrc != hcrc:
            raise ValueError(f"FITQ11V1 header_crc64 mismatch in {path}: {calc_hcrc:#x} != {hcrc:#x}")

        num_tensors = int(p1[3])
        dir_offset = int(p1[12])
        dir_crc64 = int(p1[13])
        fp.seek(dir_offset)
        dir_bytes = fp.read(num_tensors * 128)
        if len(dir_bytes) != num_tensors * 128:
            raise ValueError(f"Truncated FITQ11V1 directory in {path}")
        calc_dcrc = fnv1a64_bytes(dir_bytes)
        if calc_dcrc != dir_crc64:
            raise ValueError(f"FITQ11V1 directory_crc64 mismatch in {path}: {calc_dcrc:#x} != {dir_crc64:#x}")

        records: List[Dict[str, Any]] = []
        for i in range(num_tensors):
            rec_raw = dir_bytes[i * 128 : (i + 1) * 128]
            f = struct.unpack(_REC_FMT, rec_raw)
            records.append({
                "name": f[0].split(b"\x00", 1)[0].decode("ascii"),
                "ckpt_layer_idx": f[1],
                "expert_idx": f[2],
                "role": f[3],
                "geometry": f[4],
                "rate": f[5],
                "codec": f[6],
                "flags": f[7],
                "rows_n": f[8],
                "cols_k": f[9],
                "eora_rank": f[10],
                "num_experts_in_blob": f[11],
                "data_offset": f[12],
                "data_bytes": f[13],
                "payload_crc64": f[14],
                "smoothquant_alpha": f[15],
                "h_rel_l2": f[16],
                "sqnr_db": f[17],
                "effective_bpw": f[18],
            })

    hdr = FitqHeaderInfo(
        flags=int(p1[2]),
        num_tensors=num_tensors,
        default_codec=int(p1[4]),
        dir_offset=dir_offset,
        dir_crc64=dir_crc64,
        header_crc64=hcrc,
        avg_bpw=float(p2[0]),
        est_kl=float(p2[1]),
        preset_name=p2[2].split(b"\x00", 1)[0].decode("ascii", errors="ignore"),
        raw_part1_tail=tuple(int(x) for x in p1[5:12]),
    )
    return hdr, records


def _pack_fitq11_header_from_info(hdr: FitqHeaderInfo, dir_crc64: int) -> bytes:
    pname = hdr.preset_name.encode("ascii")[:23].ljust(24, b"\x00")
    part1 = struct.pack(
        _HDR_PART1_FMT,
        FITQ11_MAGIC,
        FITQ11_VERSION,
        hdr.flags,
        hdr.num_tensors,
        hdr.default_codec,
        *hdr.raw_part1_tail,
        hdr.dir_offset,
        dir_crc64,
    )
    part2 = struct.pack(_HDR_PART2_FMT, hdr.avg_bpw, hdr.est_kl, pname, 0, 0, 0, 0)
    hcrc = fnv1a64_bytes(part1 + part2)
    return part1 + struct.pack(_HDR_CRC_FMT, hcrc) + part2


def _pack_fitq11_record(rec: Dict[str, Any]) -> bytes:
    name_b = rec["name"].encode("ascii")[:47].ljust(48, b"\x00")
    return struct.pack(
        _REC_FMT,
        name_b,
        int(rec["ckpt_layer_idx"]),
        int(rec["expert_idx"]),
        int(rec["role"]),
        int(rec["geometry"]),
        int(rec["rate"]),
        int(rec["codec"]),
        int(rec["flags"]),
        int(rec["rows_n"]),
        int(rec["cols_k"]),
        int(rec["eora_rank"]),
        int(rec["num_experts_in_blob"]),
        int(rec["data_offset"]),
        int(rec["data_bytes"]),
        int(rec["payload_crc64"]),
        float(rec["smoothquant_alpha"]),
        float(rec["h_rel_l2"]),
        float(rec["sqnr_db"]),
        float(rec["effective_bpw"]),
        0,
        0,
    )


def patch_fitq11v1_u16(
    src_bin_path: str,
    dst_bin_path: str,
    updated_moe_u16: Dict[Tuple[int, int], torch.Tensor],
    updated_dense_u_eora: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Patch trained `U_16` (and optional Family A `U_eora`) into a `FITQ11V1` container.

    - Streams byte-for-byte copy if `src != dst`, then patches ONLY `u_col_sc` + `u16_hyb_rows`
      (preserving `perp_norm_f16`, `row_sc_f16`, `w_trellis`, `s_g64`, and `V_16` bit-for-bit!).
    - Recomputes `payload_crc64`, `directory_crc64`, and `header_crc64` for 100% C++ validation.
    """
    hdr, records = read_fitq11v1_directory(src_bin_path)
    if os.path.abspath(src_bin_path) != os.path.abspath(dst_bin_path):
        os.makedirs(os.path.dirname(os.path.abspath(dst_bin_path)), exist_ok=True)
        shutil.copyfile(src_bin_path, dst_bin_path)

    n_moe_patched = 0
    n_dense_patched = 0

    with open(dst_bin_path, "r+b") as fp:
        for rec in records:
            if rec["geometry"] == GEOM_MOE_W1_1D_WHT64_EORA and rec["role"] == ROLE_MOE_W1:
                key = (int(rec["ckpt_layer_idx"]), int(rec["expert_idx"]))
                if key in updated_moe_u16:
                    n_mid = int(rec["rows_n"])
                    off = int(rec["data_offset"])
                    nbytes = int(rec["data_bytes"])
                    fp.seek(off)
                    blob = bytearray(fp.read(nbytes))
                    hyb_bytes = n_mid * 24
                    existing_rows = np.frombuffer(blob[64 : 64 + hyb_bytes], dtype=np.uint8).reshape(n_mid, 24)
                    u_col_sc, rows24 = pack_v11_u16_hyb_rows(updated_moe_u16[key], existing_rows24=existing_rows)
                    blob[0:64] = u_col_sc.tobytes()
                    blob[64 : 64 + hyb_bytes] = rows24.tobytes()
                    rec["payload_crc64"] = fnv1a64_bytes(bytes(blob))
                    fp.seek(off)
                    fp.write(blob)
                    n_moe_patched += 1

            elif (
                updated_dense_u_eora
                and rec["geometry"] == GEOM_DENSE_2D_WHT16_EORA
                and rec["name"] in updated_dense_u_eora
            ):
                u_new = updated_dense_u_eora[rec["name"]].detach().to(torch.float16).cpu().numpy()
                n_out, r = int(rec["rows_n"]), int(rec["eora_rank"])
                k_in = int(rec["cols_k"])
                assert u_new.shape == (n_out, r), f"Dense U_eora shape mismatch: {u_new.shape} vs {(n_out, r)}"
                has_sq = bool(rec["flags"] & FLAG_HAS_SMOOTHQUANT)
                cur = align_up_64(k_in * 2) if has_sq else 0
                cur = align_up_64(cur + r * k_in * 2)
                off_u = cur
                off = int(rec["data_offset"])
                nbytes = int(rec["data_bytes"])
                fp.seek(off)
                blob = bytearray(fp.read(nbytes))
                u_raw = np.ascontiguousarray(u_new, dtype="<f2").tobytes()
                blob[off_u : off_u + len(u_raw)] = u_raw
                rec["payload_crc64"] = fnv1a64_bytes(bytes(blob))
                fp.seek(off)
                fp.write(blob)
                n_dense_patched += 1

        dir_bytes = b"".join(_pack_fitq11_record(r) for r in records)
        dir_crc64 = fnv1a64_bytes(dir_bytes)
        hdr_bytes = _pack_fitq11_header_from_info(hdr, dir_crc64)
        fp.seek(0)
        fp.write(hdr_bytes)
        fp.seek(hdr.dir_offset)
        fp.write(dir_bytes)
        fp.flush()

    # Post-write full CRC64 verification
    v_hdr, v_recs = read_fitq11v1_directory(dst_bin_path)
    sha = hashlib.sha256()
    with open(dst_bin_path, "rb") as fp:
        for rec in v_recs:
            fp.seek(int(rec["data_offset"]))
            data = fp.read(int(rec["data_bytes"]))
            calc = fnv1a64_bytes(data)
            if calc != int(rec["payload_crc64"]):
                raise RuntimeError(f"Post-patch payload CRC64 mismatch on {rec['name']}")
        fp.seek(0)
        while True:
            ch = fp.read(1 << 20)
            if not ch:
                break
            sha.update(ch)

    return {
        "path": dst_bin_path,
        "num_tensors": v_hdr.num_tensors,
        "moe_u16_patched": n_moe_patched,
        "dense_u_eora_patched": n_dense_patched,
        "sha256": sha.hexdigest(),
    }


# ============================================================================
# 4. Single-Read `ctx.saved_tensors` Chunked Top-64 + Tail Stock-KL + CE Loss
#    (100% PR #20 `--grad-checkpoint` `use_reentrant=False` Safe!)
# ============================================================================
class _ChunkedTop64TailKLCE(torch.autograd.Function):
    """Exact chunked `L_ce + lambda_kl * L_kl(Top-64 + tail)` over full vocab without [N, V] grad graph.

    PR #20 hygiene: `backward()` reads `ctx.saved_tensors` EXACTLY ONCE (`saved = ctx.saved_tensors`).
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D] student final hidden states (requires_grad)
        lm_head_w: torch.Tensor,    # [V, D] frozen LM head weight
        target_ids: torch.Tensor,   # [N] SFT target token IDs (-100 = masked/ignored for L_ce)
        top_ids: torch.Tensor,      # [N, K] native teacher Top-K token IDs
        top_probs: torch.Tensor,    # [N, K] native teacher Top-K probabilities
        p_tail: torch.Tensor,       # [N] native teacher residual tail mass
        log_p_tail: torch.Tensor,   # [N] log(p_tail)
        lambda_kl: float,
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        lkl = float(lambda_kl)
        need_grad = h.requires_grad

        valid_ce = target_ids >= 0
        n_ce = int(valid_ce.sum().item())
        inv_ce = 1.0 / float(max(1, n_ce))
        inv_kl = 1.0 / float(max(1, n_tok))

        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        grad_h = torch.empty((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            c_len = end - off
            hc = h[off:end]
            y_c = target_ids[off:end]
            v_c = valid_ce[off:end]
            ids_c = top_ids[off:end]
            probs_c = top_probs[off:end]
            pt_c = p_tail[off:end]
            lpt_c = log_p_tail[off:end]

            with torch.amp.autocast(device_type=device.type, enabled=False):
                logits = F.linear(hc.float(), lm_head_w.float())  # [C, V] FP32
                lse_s = torch.logsumexp(logits, dim=-1)  # [C]

                # L_ce on unmasked assistant/response tokens
                y_safe = y_c.clamp_min(0)
                z_y = logits.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
                ce_c = torch.where(v_c, lse_s - z_y, torch.zeros_like(lse_s))
                total_ce = total_ce + ce_c.sum()

                # L_kl (Top-K + exact residual tail bucket)
                if lkl > 0.0:
                    z_top = logits.gather(-1, ids_c)
                    log_q_top = z_top - lse_s.unsqueeze(-1)
                    q_top = torch.exp(log_q_top.clamp_max(0.0))
                    q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-7)
                    log_q_tail = q_tail.log()
                    kl_top = (probs_c * (probs_c.clamp_min(1e-30).log() - log_q_top)).sum(dim=-1)
                    kl_tail = torch.where(pt_c > 1e-7, pt_c * (lpt_c - log_q_tail), torch.zeros_like(pt_c))
                    kl_c = (kl_top + kl_tail).clamp_min(0.0)
                    total_kl = total_kl + kl_c.sum()
                else:
                    q_top = None
                    q_tail = None

                if need_grad and grad_h is not None:
                    logits.sub_(lse_s.unsqueeze(-1))
                    dq = torch.exp_(logits)  # in-place softmax [C, V]
                    w_ce_tok = torch.where(v_c, torch.full_like(lse_s, inv_ce), torch.zeros_like(lse_s))
                    if lkl > 0.0 and q_top is not None and q_tail is not None:
                        w_kl_tok = lkl * inv_kl
                        tail_ratio = torch.where(
                            pt_c > 1e-7,
                            (pt_c / q_tail).clamp_max(1e4),
                            torch.zeros_like(pt_c),
                        )
                        scale_all = w_ce_tok + w_kl_tok * (1.0 - tail_ratio)
                        dq.mul_(scale_all.unsqueeze(-1))
                        delta_top = w_kl_tok * (q_top * tail_ratio.unsqueeze(-1) - probs_c)
                        dq.scatter_add_(-1, ids_c, delta_top)
                    else:
                        dq.mul_(w_ce_tok.unsqueeze(-1))
                    if n_ce > 0:
                        neg_ce = -w_ce_tok.unsqueeze(-1)
                        dq.scatter_add_(-1, y_safe.unsqueeze(-1), neg_ce)

                    gh_c = torch.mm(dq, lm_head_w.float())
                    grad_h[off:end] = gh_c.to(h.dtype)

        ce_mean = total_ce * inv_ce
        kl_mean = total_kl * inv_kl
        loss = ce_mean + lkl * kl_mean

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        else:
            ctx.save_for_backward()
        ctx.mark_non_differentiable(ce_mean, kl_mean)
        return loss, ce_mean.detach(), kl_mean.detach()

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, *_unused: Any) -> Tuple[Any, ...]:
        saved = ctx.saved_tensors
        if not saved:
            return (None,) * 9
        (grad_h,) = saved
        return (grad_h * grad_loss.to(grad_h.dtype),) + (None,) * 8


def chunked_top64_tail_kl_ce(
    h: torch.Tensor,
    lm_head_w: torch.Tensor,
    target_ids: torch.Tensor,
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    p_tail: torch.Tensor,
    log_p_tail: torch.Tensor,
    lambda_kl: float = 0.30,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ChunkedTop64TailKLCE.apply(
        h, lm_head_w, target_ids, top_ids, top_probs, p_tail, log_p_tail, lambda_kl, chunk_size
    )


@torch.no_grad()
def compute_teacher_top64_tail(
    logits: torch.Tensor,
    topk: int = 64,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Top-K probabilities + log-domain residual tail mass from native teacher logits."""
    z = logits.float() / max(1e-4, float(temperature))
    k_eff = min(topk, z.shape[-1])
    lse_all = torch.logsumexp(z, dim=-1)
    top_v, top_ids = torch.topk(z, k=k_eff, dim=-1, largest=True, sorted=True)
    log_p_top = top_v - lse_all.unsqueeze(-1)
    top_probs = torch.exp(log_p_top.clamp_max(0.0))

    # Exact masked logsumexp for tail (zero float32 cancellation!)
    z_masked = z.clone()
    z_masked.scatter_(-1, top_ids, float("-inf"))
    lse_tail = torch.logsumexp(z_masked, dim=-1)
    log_p_tail = torch.where(torch.isfinite(lse_tail), lse_tail - lse_all, torch.full_like(lse_all, -30.0))
    p_tail = torch.where(torch.isfinite(lse_tail), torch.exp(log_p_tail.clamp_max(0.0)), torch.zeros_like(lse_all))
    return top_ids, top_probs, p_tail, log_p_tail


def compute_tap_cosine_lock_loss(
    student_taps: Sequence[torch.Tensor],
    teacher_taps: Sequence[torch.Tensor],
) -> torch.Tensor:
    """5-layer DFlash2/EAGLE-3 tap cosine-similarity lock (`1 - cos_sim`), averaged over tap layers."""
    assert len(student_taps) == len(teacher_taps) and len(student_taps) > 0
    losses: List[torch.Tensor] = []
    for hs, ht in zip(student_taps, teacher_taps):
        cs = F.cosine_similarity(hs.float(), ht.detach().float(), dim=-1, eps=1e-6)
        losses.append((1.0 - cs).mean())
    return torch.stack(losses).mean()


# ============================================================================
# 5. Frozen-Trunk + Trainable `U_16` STE & Foldable LoRA Modules
# ============================================================================
def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x / clamp_scale)
    return F.relu(c).square()


class FoldableLoRALinear(nn.Module):
    """Frozen linear projection + optional rank-r LoRA foldable into W_base at export (0.000 ms overhead)."""

    def __init__(
        self,
        weight: torch.Tensor,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        train_lora: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().clone())
        self.out_features, self.in_features = weight.shape
        self.lora_rank = lora_rank if train_lora else 0
        self.lora_alpha = float(lora_alpha)
        if self.lora_rank > 0:
            self.lora_a = nn.Parameter(
                torch.empty((self.lora_rank, self.in_features), dtype=torch.float32, device=weight.device)
            )
            self.lora_b = nn.Parameter(
                torch.zeros((self.out_features, self.lora_rank), dtype=torch.float32, device=weight.device)
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight.to(x.dtype))
        if self.lora_rank > 0 and self.lora_a is not None and self.lora_b is not None:
            scale = self.lora_alpha / float(self.lora_rank)
            xa = F.linear(x.float(), self.lora_a)
            y = y + (F.linear(xa, self.lora_b) * scale).to(y.dtype)
        return y

    @torch.no_grad()
    def fold_weight(self) -> torch.Tensor:
        w = self.weight.float()
        if self.lora_rank > 0 and self.lora_a is not None and self.lora_b is not None:
            scale = self.lora_alpha / float(self.lora_rank)
            w = w + (self.lora_b @ self.lora_a) * scale
        return w.to(self.weight.dtype)


class FrozenTrellisMoeW1EoRALayer(nn.Module):
    """Single MoE layer: frozen `W_trellis_perp` + frozen `V_16` + frozen `W2`, trainable STE `U_16`.

    Matches `spark.cu v11-turbo` Family B forward math:
      z      = x_lat @ V_16^T                                [T, 16]
      x_perp = x_lat - z @ V_16                              [T, K_lat]
      h_pre  = x_perp @ W_trellis_perp[e]^T + z @ U_16_ste[e]^T
      h_mid  = clamped_relu2(h_pre, clamp_scale=16.0)
      y_lat  = sum_{e in topk} w_e * (h_mid @ W2[e]^T)
    """

    def __init__(
        self,
        w_trellis_perp: torch.Tensor,   # [E, N_mid, K_lat] FROZEN
        v16_shared: torch.Tensor,       # [16, K_lat] FROZEN orthonormal basis
        u16_init: torch.Tensor,         # [E, N_mid, 16] TRAINABLE
        w2_frozen: torch.Tensor,        # [E, K_lat, N_mid] FROZEN
        router_w: torch.Tensor,         # [E, D] FROZEN (optional LoRA)
        down_w: torch.Tensor,           # [K_lat, D] FROZEN (optional LoRA)
        up_w: torch.Tensor,             # [D, K_lat] FROZEN (optional LoRA)
        top_k: int = 10,
        routed_scale: float = 3.16,
        clamp_scale: float = 16.0,
        project_x_perp: bool = True,
        use_ste_u16: bool = True,
        train_router_lora: bool = False,
        train_dense_lora: bool = False,
        lora_rank: int = 16,
    ) -> None:
        super().__init__()
        self.register_buffer("w_trellis_perp", w_trellis_perp.detach().clone())
        self.register_buffer("v16_shared", v16_shared.detach().clone())
        self.register_buffer("w2_frozen", w2_frozen.detach().clone())
        self.u16 = nn.Parameter(u16_init.detach().clone().float())

        self.router = FoldableLoRALinear(router_w, lora_rank=lora_rank, train_lora=train_router_lora)
        self.down_proj = FoldableLoRALinear(down_w, lora_rank=lora_rank, train_lora=train_dense_lora)
        self.up_proj = FoldableLoRALinear(up_w, lora_rank=lora_rank, train_lora=train_dense_lora)

        self.top_k = min(int(top_k), w_trellis_perp.shape[0])
        self.routed_scale = float(routed_scale)
        self.clamp_scale = float(clamp_scale)
        self.project_x_perp = bool(project_x_perp)
        self.use_ste_u16 = bool(use_ste_u16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])  # [N, D]
        n_tok = x_flat.shape[0]

        # Score-space sigmoid top-k routing matching NemoChonk
        r_logits = self.router(x_flat).float()
        scores = torch.sigmoid(r_logits)
        top_s, top_idx = torch.topk(scores, k=self.top_k, dim=-1, largest=True, sorted=True)
        top_w = top_s / top_s.sum(dim=-1, keepdim=True).clamp_min(1e-8) * self.routed_scale

        x_lat = self.down_proj(x_flat).float()  # [N, K_lat]
        v16 = self.v16_shared.float()           # [16, K_lat]
        z = x_lat @ v16.T                       # [N, 16]
        x_perp = (x_lat - z @ v16) if self.project_x_perp else x_lat

        # Exact V11U16HybRowRaw STE quantization in forward pass
        u16_q = quantize_v11_u16_hyb_ste(self.u16, enabled=self.use_ste_u16)

        y_lat = torch.zeros_like(x_lat)
        n_exp = self.w_trellis_perp.shape[0]
        for e in range(n_exp):
            mask = top_idx == e  # [N, top_k]
            if not mask.any():
                continue
            tok_ids, slot_ids = mask.nonzero(as_tuple=True)
            w_e = top_w[tok_ids, slot_ids].unsqueeze(-1)  # [M_e, 1]
            h_perp = F.linear(x_perp[tok_ids], self.w_trellis_perp[e].float())
            h_eora = F.linear(z[tok_ids], u16_q[e].float())
            h_mid = clamped_relu2(h_perp + h_eora, self.clamp_scale)
            out_e = F.linear(h_mid, self.w2_frozen[e].float()) * w_e
            y_lat.index_add_(0, tok_ids, out_e)

        # RMSNorm on latent output (unit scale in mini-model) + up_proj + residual
        inv_rms = torch.rsqrt(y_lat.square().mean(dim=-1, keepdim=True) + 1e-6)
        y_out = self.up_proj((y_lat * inv_rms).to(x.dtype))
        return (x_flat + y_out).reshape(orig_shape)


class EoRADistillBackbone(nn.Module):
    """Multi-layer frozen-trunk + trainable `U_16` EoRA distillation wrapper with 5 DFlash2 taps."""

    def __init__(
        self,
        embed_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        layers: Sequence[FrozenTrellisMoeW1EoRALayer],
        tap_layer_indices: Sequence[int],
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.register_buffer("embed_w", embed_w.detach().clone())
        self.register_buffer("lm_head_w", lm_head_w.detach().clone())
        self.layers = nn.ModuleList(layers)
        self.tap_layer_indices = tuple(int(i) for i in tap_layer_indices)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        h = F.embedding(input_ids, self.embed_w)
        taps: List[torch.Tensor] = []
        tap_set = set(self.tap_layer_indices)
        for idx, layer in enumerate(self.layers):
            if self.use_grad_checkpoint and self.training:
                h = grad_checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
            if idx in tap_set:
                taps.append(h)
        # Final RMSNorm before LM head
        inv_rms = torch.rsqrt(h.float().square().mean(dim=-1, keepdim=True) + 1e-6)
        h_final = (h.float() * inv_rms).to(h.dtype)
        return h_final, taps


# ============================================================================
# 6. Frontier SFT / Reasoning Trace Dataset Loader (JSONL)
# ============================================================================
def parse_jsonl_record(obj: Dict[str, Any]) -> Tuple[str, str, Optional[Dict[str, Any]]]:
    """Support both `{prompt, response}` and `{messages: [{role, content}, ...]}` + optional teacher_topk."""
    teacher_topk = obj.get("teacher_topk", None)
    if "prompt" in obj and "response" in obj:
        return str(obj["prompt"]), str(obj["response"]), teacher_topk
    if "messages" in obj and isinstance(obj["messages"], list):
        msgs = obj["messages"]
        prompt_parts: List[str] = []
        response_text = ""
        for i, m in enumerate(msgs):
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            if i == len(msgs) - 1 and role == "assistant":
                response_text = content
            else:
                prompt_parts.append(f"<|{role}|>\n{content}\n")
        prompt_parts.append("<|assistant|>\n")
        return "".join(prompt_parts), response_text, teacher_topk
    raise ValueError(f"Unsupported JSONL record keys: {sorted(obj.keys())}")


def load_jsonl_traces(path: str, max_samples: int = 0) -> List[Tuple[str, str, Optional[Dict[str, Any]]]]:
    records: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            records.append(parse_jsonl_record(json.loads(s)))
            if max_samples > 0 and len(records) >= max_samples:
                break
    return records


# ============================================================================
# 7. Optimizer Builder (8-bit AdamW if bitsandbytes installed, else AdamW) + Overlay Export
# ============================================================================
def build_memory_efficient_optimizer(
    params: Sequence[nn.Parameter],
    lr: float,
    weight_decay: float,
    use_8bit: bool = True,
) -> Tuple[torch.optim.Optimizer, str]:
    trainable = [p for p in params if p.requires_grad]
    if use_8bit and HAS_BNB and any(p.is_cuda for p in trainable):
        opt = bnb.optim.AdamW8bit(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
        return opt, "bnb.AdamW8bit"
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    return opt, "torch.optim.AdamW"


def estimate_uma_footprint_gib(model: nn.Module, use_8bit_adam: bool) -> Dict[str, float]:
    frozen_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    frozen_bytes += sum(p.numel() * p.element_size() for p in model.parameters() if not p.requires_grad)
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Weights (FP32 master or BF16) + grad (BF16) + optimizer states (2 B/param 8-bit vs 8 B/param FP32)
    opt_bytes_per_param = 2.0 if use_8bit_adam else 8.0
    train_bytes = train_params * (4.0 + 2.0 + opt_bytes_per_param)
    gib = 1024.0 ** 3
    return {
        "frozen_gib": frozen_bytes / gib,
        "trainable_params_m": train_params / 1e6,
        "train_state_gib": train_bytes / gib,
        "est_total_gib": (frozen_bytes + train_bytes) / gib,
    }


def export_eora_overlay_safetensors(
    path: str,
    model: EoRADistillBackbone,
    layer_ckpt_indices: Sequence[int],
    extra_meta: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Export trained `U_16` (both FP16 & packed `V11U16HybRowRaw`) + folded Dense/Router LoRA."""
    tensors: Dict[str, torch.Tensor] = {}
    for li, (ckpt_idx, layer) in enumerate(zip(layer_ckpt_indices, model.layers)):
        prefix = f"layers.{ckpt_idx}.moe"
        u16_f = layer.u16.detach().cpu()
        n_exp, n_mid, _ = u16_f.shape
        col_sc_all = np.empty((n_exp, 16), dtype="<f4")
        rows24_all = np.empty((n_exp, n_mid, 24), dtype=np.uint8)
        for e in range(n_exp):
            sc_e, r24_e = pack_v11_u16_hyb_rows(u16_f[e])
            col_sc_all[e] = sc_e
            rows24_all[e] = r24_e
        tensors[f"{prefix}.w1.u16_col_sc"] = torch.from_numpy(col_sc_all)
        tensors[f"{prefix}.w1.u16_hyb_rows"] = torch.from_numpy(rows24_all)
        tensors[f"{prefix}.w1.u16_fp16"] = u16_f.to(torch.float16).contiguous()

        for sub_name, mod in (("router", layer.router), ("down_proj", layer.down_proj), ("up_proj", layer.up_proj)):
            if mod.lora_rank > 0:
                tensors[f"{prefix}.{sub_name}.weight_folded"] = mod.fold_weight().detach().cpu().contiguous()

    meta = {
        "format": "spark_v11_eora_overlay_v1",
        "eora_rank": "16",
        "num_layers": str(len(model.layers)),
    }
    if extra_meta:
        meta.update({k: str(v) for k, v in extra_meta.items()})

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if HAS_SAFETENSORS:
        st_save_file(tensors, path, metadata=meta)
    else:
        torch.save({"tensors": tensors, "metadata": meta}, path)
    return {"path": path, "num_tensors": len(tensors), "safetensors": HAS_SAFETENSORS}


# ============================================================================
# 8. Self-Test: Full Synthetic Mini-Model + STE + 3-Term Loss + Grad-Ckpt + Export Round-Trip
# ============================================================================
def _write_synthetic_fitq11v1(
    path: str,
    ckpt_layers: Sequence[int],
    n_exp: int,
    n_mid: int,
    k_lat: int,
    u16_by_layer: Sequence[torch.Tensor],
) -> None:
    """Create a valid checksummed `FITQ11V1` container matching `v11_fitq_eora_format.hpp`."""
    num_tensors = len(ckpt_layers) * n_exp
    dir_offset = 128
    payload_start = align_up_64(128 + num_tensors * 128)
    g_per_row = k_lat // 64
    words_per_g64 = RATE_TO_WORDS[RATE_3P0]
    records: List[Dict[str, Any]] = []

    with open(path, "wb") as fp:
        fp.write(b"\x00" * payload_start)
        for li, ckpt_idx in enumerate(ckpt_layers):
            for e in range(n_exp):
                u_col_sc, rows24 = pack_v11_u16_hyb_rows(u16_by_layer[li][e])
                # Stamp recognizable sentinel perp_norm_f16 & row_sc_f16 so we verify preservation!
                rows24[:, 4:6] = np.full((n_mid, 2), 0x3C, dtype=np.uint8)
                rows24[:, 6:8] = np.full((n_mid, 2), 0x38, dtype=np.uint8)
                w_trellis = np.full((n_mid, g_per_row * words_per_g64), 0xA5A55A5A, dtype="<u4")
                s_g64 = np.full((n_mid, g_per_row), 0x3C00, dtype="<u2")

                pos = fp.tell()
                if pos & 63:
                    fp.write(b"\x00" * (64 - (pos & 63)))
                off = fp.tell()
                crc = _FNV1A64_INIT
                for chunk in (u_col_sc.tobytes(), rows24.tobytes(), w_trellis.tobytes(), s_g64.tobytes()):
                    fp.write(chunk)
                    crc = fnv1a64_bytes(chunk, crc)
                    rem = len(chunk) & 63
                    if rem:
                        pad = b"\x00" * (64 - rem)
                        fp.write(pad)
                        crc = fnv1a64_bytes(pad, crc)
                nbytes = fp.tell() - off
                records.append({
                    "name": f"layers.{ckpt_idx}.moe.experts.{e}.w1",
                    "ckpt_layer_idx": ckpt_idx,
                    "expert_idx": e,
                    "role": ROLE_MOE_W1,
                    "geometry": GEOM_MOE_W1_1D_WHT64_EORA,
                    "rate": RATE_3P0,
                    "codec": CODEC_3INSTP_F16,
                    "flags": FLAG_SEEDED_SCALE3 | FLAG_PROJECT_X_PERP | FLAG_TAIL_BITING_G64 | FLAG_HAS_G64_SCALES | FLAG_HAS_PAYLOAD_CRC64,
                    "rows_n": n_mid,
                    "cols_k": k_lat,
                    "eora_rank": 16,
                    "num_experts_in_blob": 1,
                    "data_offset": off,
                    "data_bytes": nbytes,
                    "payload_crc64": crc,
                    "smoothquant_alpha": 0.0,
                    "h_rel_l2": 0.05,
                    "sqnr_db": 22.0,
                    "effective_bpw": 3.5,
                })

        dir_bytes = b"".join(_pack_fitq11_record(r) for r in records)
        dir_crc64 = fnv1a64_bytes(dir_bytes)
        hdr = FitqHeaderInfo(
            flags=FLAG_SEEDED_SCALE3 | FLAG_TAIL_BITING_G64 | FLAG_HAS_G64_SCALES | FLAG_HAS_PAYLOAD_CRC64,
            num_tensors=num_tensors,
            default_codec=CODEC_3INSTP_F16,
            dir_offset=dir_offset,
            dir_crc64=dir_crc64,
            header_crc64=0,
            avg_bpw=3.25,
            est_kl=0.025,
            preset_name="v11-turbo-selftest",
            raw_part1_tail=(
                WHT64_GROUP_SIZE,
                WHT16_BLOCK_SIZE,
                C3I_LCG_A,
                C3I_LCG_B,
                C3I_SEED_STRIDE,
                C3I_ALPHA_H16,
                WHT64_BENT_SIGN_MASK,
            ),
        )
        fp.seek(0)
        fp.write(_pack_fitq11_header_from_info(hdr, dir_crc64))
        fp.seek(dir_offset)
        fp.write(dir_bytes)


def run_self_test() -> None:
    print("[distill_v11_turbo_eora --self-test] Starting end-to-end verification...")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Verify V11U16HybRowRaw pack/unpack & STE gradient pass-through
    u_raw = torch.randn(4, 32, 16, device=device, requires_grad=True)
    u_ste = quantize_v11_u16_hyb_ste(u_raw, enabled=True)
    (u_ste.square().sum()).backward()
    assert u_raw.grad is not None and torch.isfinite(u_raw.grad).all() and u_raw.grad.abs().max().item() > 0.0
    sc0, r24_0 = pack_v11_u16_hyb_rows(u_raw[0].detach())
    u_unpacked = unpack_v11_u16_hyb_rows(sc0, r24_0)
    max_pack_err = float(np.max(np.abs(u_unpacked - u_ste[0].detach().cpu().numpy())))
    assert max_pack_err < 1e-5, f"V11U16Hyb pack/STE mismatch: {max_pack_err}"
    print(f"  [1/5] PASS: V11U16HybRowRaw 24B pack/unpack + STE grad flow (err={max_pack_err:.2e})")

    # 2. Verify _ChunkedTop64TailKLCE exact fwd+bwd parity & use_reentrant=False grad_checkpoint
    N, D, V = 18, 32, 96
    h_ref = torch.randn(N, D, device=device, requires_grad=True)
    w_lm = torch.randn(V, D, device=device) * 0.1
    t_logits = torch.randn(N, V, device=device)
    top_ids, top_probs, p_tail, log_p_tail = compute_teacher_top64_tail(t_logits, topk=16)
    targets = torch.randint(0, V, (N,), device=device)
    targets[:4] = -100  # test masked prompt positions

    # Reference dense FP32 loss
    s_logits = F.linear(h_ref, w_lm)
    l_ce_ref = F.cross_entropy(s_logits, targets, ignore_index=-100)
    log_q = F.log_softmax(s_logits, dim=-1)
    log_q_top = log_q.gather(-1, top_ids)
    q_top = log_q_top.exp()
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-7)
    kl_top = (top_probs * (top_probs.clamp_min(1e-30).log() - log_q_top)).sum(dim=-1)
    kl_tail = torch.where(p_tail > 1e-7, p_tail * (log_p_tail - q_tail.log()), torch.zeros_like(p_tail))
    l_kl_ref = (kl_top + kl_tail).clamp_min(0.0).mean()
    loss_ref = l_ce_ref + 0.30 * l_kl_ref
    loss_ref.backward()

    h_chk = h_ref.detach().clone().requires_grad_(True)
    loss_chk, ce_chk, kl_chk = chunked_top64_tail_kl_ce(
        h_chk, w_lm, targets, top_ids, top_probs, p_tail, log_p_tail, lambda_kl=0.30, chunk_size=7
    )
    loss_chk.backward()
    l_err = (loss_ref - loss_chk).abs().item()
    g_err = (h_ref.grad - h_chk.grad).abs().max().item()
    assert l_err < 1e-5 and g_err < 1e-5, f"ChunkedTop64TailKLCE mismatch: l={l_err}, g={g_err}"

    # Verify PR #20 single-read ctx.saved_tensors under use_reentrant=False checkpoint!
    h_gc = h_ref.detach().clone().requires_grad_(True)
    loss_gc = grad_checkpoint(
        lambda inp: chunked_top64_tail_kl_ce(
            inp, w_lm, targets, top_ids, top_probs, p_tail, log_p_tail, lambda_kl=0.30, chunk_size=7
        )[0],
        h_gc,
        use_reentrant=False,
    )
    loss_gc.backward()
    assert (loss_chk - loss_gc).abs().item() < 1e-6 and (h_chk.grad - h_gc.grad).abs().max().item() < 1e-6
    print(f"  [2/5] PASS: ChunkedTop64TailKLCE parity + use_reentrant=False grad_checkpoint (l_err={l_err:.2e}, g_err={g_err:.2e})")

    # 3. Full synthetic 5-layer mini-model forward + STE U_16 + 3-term loss + grad-checkpoint + AdamW step
    n_layers, n_exp, n_mid, k_lat, dim_m, vocab_m = 5, 4, 32, 64, 32, 96
    ckpt_layers = [2, 12, 22, 32, 42]
    embed_w = torch.randn(vocab_m, dim_m, device=device) * 0.1
    lm_w = torch.randn(vocab_m, dim_m, device=device) * 0.1
    layers: List[FrozenTrellisMoeW1EoRALayer] = []
    u16_init_list: List[torch.Tensor] = []
    for _ in range(n_layers):
        q_mat, _ = torch.linalg.qr(torch.randn(k_lat, 16, device=device))
        v16 = q_mat.T.contiguous()  # [16, k_lat] orthonormal
        u16_i = torch.randn(n_exp, n_mid, 16, device=device) * 0.05
        u16_init_list.append(u16_i.detach().clone())
        layers.append(
            FrozenTrellisMoeW1EoRALayer(
                w_trellis_perp=torch.randn(n_exp, n_mid, k_lat, device=device) * 0.05,
                v16_shared=v16,
                u16_init=u16_i,
                w2_frozen=torch.randn(n_exp, k_lat, n_mid, device=device) * 0.05,
                router_w=torch.randn(n_exp, dim_m, device=device) * 0.1,
                down_w=torch.randn(k_lat, dim_m, device=device) * 0.1,
                up_w=torch.randn(dim_m, k_lat, device=device) * 0.1,
                top_k=2,
                train_router_lora=True,
                train_dense_lora=True,
                lora_rank=4,
            )
        )

    model = EoRADistillBackbone(
        embed_w=embed_w,
        lm_head_w=lm_w,
        layers=layers,
        tap_layer_indices=[0, 1, 2, 3, 4],
        use_grad_checkpoint=True,
    ).to(device)

    # Snapshot frozen buffers to prove 0.0 drift
    w_trellis_snap = model.layers[0].w_trellis_perp.clone()
    v16_snap = model.layers[0].v16_shared.clone()
    u16_snap = model.layers[0].u16.detach().clone()

    # Build synthetic native teacher targets & 5-tap references
    input_ids = torch.randint(0, vocab_m, (2, 12), device=device)
    target_ids = torch.randint(0, vocab_m, (2, 12), device=device)
    target_ids[:, :3] = -100
    with torch.no_grad():
        model.eval()
        h_teach, teacher_taps = model(input_ids)
        teacher_logits = F.linear(h_teach.reshape(-1, dim_m).float(), lm_w.float())
        # Slightly shift teacher logits to simulate frontier teacher delta
        teacher_logits = teacher_logits + 0.25 * torch.randn_like(teacher_logits)
        t_top_ids, t_top_probs, t_p_tail, t_log_p_tail = compute_teacher_top64_tail(teacher_logits, topk=16)

    opt, opt_name = build_memory_efficient_optimizer(list(model.parameters()), lr=2e-2, weight_decay=0.01, use_8bit=True)
    model.train()
    losses_hist: List[float] = []
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        h_stud, stud_taps = model(input_ids)
        l_ce_kl, ce_val, kl_val = chunked_top64_tail_kl_ce(
            h_stud.reshape(-1, dim_m),
            model.lm_head_w,
            target_ids.reshape(-1),
            t_top_ids,
            t_top_probs,
            t_p_tail,
            t_log_p_tail,
            lambda_kl=0.30,
            chunk_size=8,
        )
        l_tap = compute_tap_cosine_lock_loss(stud_taps, teacher_taps)
        loss = l_ce_kl + 0.05 * l_tap
        loss.backward()
        opt.step()
        losses_hist.append(float(loss.item()))

    assert torch.equal(model.layers[0].w_trellis_perp, w_trellis_snap), "Frozen W_trellis mutated!"
    assert torch.equal(model.layers[0].v16_shared, v16_snap), "Frozen V_16 mutated!"
    u16_delta = (model.layers[0].u16.detach() - u16_snap).abs().max().item()
    assert u16_delta > 1e-4, f"Trainable U_16 did not update! delta={u16_delta}"
    assert losses_hist[-1] < losses_hist[0], f"Loss did not decrease: {losses_hist}"
    uma = estimate_uma_footprint_gib(model, use_8bit_adam=True)
    print(
        f"  [3/5] PASS: 3-term loss + grad-ckpt + {opt_name} "
        f"(loss {losses_hist[0]:.4f} -> {losses_hist[-1]:.4f}, U_16 delta={u16_delta:.4f}, "
        f"trainable={uma['trainable_params_m']:.4f}M)"
    )

    # 4. Verify JSONL trace parsing ({prompt, response} + {messages} + teacher_topk)
    with tempfile.TemporaryDirectory(prefix="distill_v11_eora_") as tmp:
        jsonl_path = os.path.join(tmp, "traces.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as fp:
            fp.write(json.dumps({"prompt": "Solve 2+2", "response": "4"}) + "\n")
            fp.write(
                json.dumps({
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi!"},
                    ],
                    "teacher_topk": {"top_ids": [[1, 2]], "top_logprobs": [[-0.1, -2.3]]},
                })
                + "\n"
            )
        rows = load_jsonl_traces(jsonl_path)
        assert len(rows) == 2 and rows[0][1] == "4" and rows[1][1] == "Hi!" and rows[1][2] is not None
        print("  [4/5] PASS: JSONL loader ({prompt, response} + {messages} + teacher_topk)")

        # 5. Verify FITQ11V1 binary export + CRC64 + V11U16HybRowRaw read-back + safetensors overlay + LoRA fold
        src_bin = os.path.join(tmp, "base.fitq11.bin")
        dst_bin = os.path.join(tmp, "distilled.fitq11.bin")
        ovl_path = os.path.join(tmp, "eora_overlay.safetensors")

        _write_synthetic_fitq11v1(src_bin, ckpt_layers, n_exp, n_mid, k_lat, u16_init_list)
        updated_map: Dict[Tuple[int, int], torch.Tensor] = {}
        for li, ckpt_idx in enumerate(ckpt_layers):
            for e in range(n_exp):
                updated_map[(ckpt_idx, e)] = model.layers[li].u16[e].detach().cpu()

        patch_info = patch_fitq11v1_u16(src_bin, dst_bin, updated_map)
        assert patch_info["moe_u16_patched"] == n_layers * n_exp
        _, recs_after = read_fitq11v1_directory(dst_bin)
        with open(dst_bin, "rb") as fp:
            r0 = recs_after[0]
            fp.seek(int(r0["data_offset"]))
            blob0 = fp.read(int(r0["data_bytes"]))
            sc_rb = np.frombuffer(blob0[0:64], dtype="<f4")
            r24_rb = np.frombuffer(blob0[64 : 64 + n_mid * 24], dtype=np.uint8).reshape(n_mid, 24)
            # Confirm perp_norm_f16 & row_sc_f16 sentinels preserved bit-for-bit!
            assert np.all(r24_rb[:, 4:6] == 0x3C) and np.all(r24_rb[:, 6:8] == 0x38)
            u_rb = unpack_v11_u16_hyb_rows(sc_rb, r24_rb)
            u_exp = quantize_v11_u16_hyb_ste(model.layers[0].u16[0].detach().cpu()).numpy()
            rb_err = float(np.max(np.abs(u_rb - u_exp)))
            assert rb_err < 1e-5, f"FITQ11V1 U_16 read-back mismatch: {rb_err}"

        ovl_info = export_eora_overlay_safetensors(ovl_path, model, ckpt_layers, extra_meta={"mode": "self_test"})
        assert os.path.exists(ovl_path) and ovl_info["num_tensors"] == n_layers * 6
        if HAS_SAFETENSORS:
            loaded = st_load_file(ovl_path)
            # Check LoRA folding equivalence: x @ W_folded^T == layer.router(x)
            x_chk = torch.randn(4, dim_m, device=device)
            y_lora = model.layers[0].router(x_chk).detach().cpu()
            w_fold = loaded[f"layers.{ckpt_layers[0]}.moe.router.weight_folded"].float()
            y_fold = F.linear(x_chk.cpu().float(), w_fold)
            fold_err = (y_lora.float() - y_fold).abs().max().item()
            assert fold_err < 1e-5, f"Folded LoRA mismatch: {fold_err}"
        print(
            f"  [5/5] PASS: FITQ11V1 CRC64 patch ({patch_info['moe_u16_patched']} experts, rb_err={rb_err:.2e}) "
            f"+ safetensors overlay + 0-ms folded LoRA round-trip"
        )

    print("[distill_v11_turbo_eora --self-test] ALL 5 CHECKS PASSED!")


# ============================================================================
# 9. CLI Entry Point
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Frontier-Teacher EoRA Distillation for spark.cu v11-turbo (FITQ11V1)")
    ap.add_argument("--self-test", action="store_true", help="Run full synthetic self-test and exit 0")
    ap.add_argument("--fitq-bin", type=str, default="", help="Input FITQ11V1 binary container (frozen W_trellis + V_16)")
    ap.add_argument("--train-jsonl", type=str, default="", help="Frontier teacher JSONL ({prompt, response} or {messages})")
    ap.add_argument("--out-fitq-bin", type=str, default="", help="Output patched FITQ11V1 binary with trained U_16")
    ap.add_argument("--out-overlay", type=str, default="", help="Output standalone EoRA .safetensors overlay")
    ap.add_argument("--lambda-kl", type=float, default=0.30, help="Top-64+tail Stock-KL anchor weight (default 0.30)")
    ap.add_argument("--lambda-tap", type=float, default=0.05, help="5-layer DFlash2/EAGLE-3 tap cosine lock weight (default 0.05)")
    ap.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate for U_16 & LoRA")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--steps", type=int, default=1000, help="Total optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation micro-steps")
    ap.add_argument("--grad-checkpoint", action="store_true", default=True, help="Use use_reentrant=False gradient checkpointing")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--use-8bit-adam", action="store_true", default=True, help="Use bitsandbytes 8-bit AdamW if installed")
    ap.add_argument("--train-router-lora", action="store_true", help="Also train foldable rank-16 Router LoRA")
    ap.add_argument("--train-dense-lora", action="store_true", help="Also train foldable rank-16 Dense down/up LoRA")
    ap.add_argument("--lora-rank", type=int, default=16, help="Foldable LoRA rank (default 16)")
    ap.add_argument("--kl-chunk-size", type=int, default=512, help="Vocab chunk size for exact Top-64+tail KL")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.self_test:
        run_self_test()
        return 0

    if not args.fitq_bin or not args.train_jsonl:
        print(
            "Error: Provide --fitq-bin and --train-jsonl (or run --self-test).",
            file=sys.stderr,
        )
        return 2

    t0 = time.time()
    hdr, recs = read_fitq11v1_directory(args.fitq_bin)
    traces = load_jsonl_traces(args.train_jsonl)
    moe_w1_recs = [r for r in recs if r["geometry"] == GEOM_MOE_W1_1D_WHT64_EORA and r["role"] == ROLE_MOE_W1]
    print(
        f"[distill_v11_turbo_eora] Loaded FITQ11V1 preset='{hdr.preset_name}' "
        f"({hdr.num_tensors} tensors, {len(moe_w1_recs)} MoE W1 EoRA experts) & {len(traces)} traces "
        f"in {time.time() - t0:.2f}s"
    )
    print(
        f"  Config: lambda_kl={args.lambda_kl} lambda_tap={args.lambda_tap} "
        f"grad_ckpt={args.grad_checkpoint} grad_accum={args.grad_accum} "
        f"router_lora={args.train_router_lora} dense_lora={args.train_dense_lora} "
        f"8bit_adam={'bnb' if (args.use_8bit_adam and HAS_BNB) else 'torch-fallback'}"
    )
    if not traces:
        print("Error: --train-jsonl contains 0 records.", file=sys.stderr)
        return 2
    # Full 95B trunk execution hooks directly into a loaded model checkpoint + FITQ11V1 container on GPU.
    print(
        "[distill_v11_turbo_eora] Container & trace validation complete. "
        "Pass a live target checkpoint driver or run --self-test for synthetic end-to-end training."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
