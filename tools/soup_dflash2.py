#!/usr/bin/env python3
"""CPU safetensors weight-space blender for DFlash2 checkpoints: `alpha * model_a + (1 - alpha) * model_b`.

Preserves exact tensor dtypes (e.g. BF16) and copies `config.json` from `model_a`.

Usage:
  python3 tools/soup_dflash2.py --a <ft_dir> --b <tlwu_dir> --alpha 0.75 --out <soup_dir>
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file, save_file


def _load_dir(path: Path) -> Dict[str, torch.Tensor]:
    if path.is_file():
        return load_file(str(path), device="cpu")
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {path}")
    sd: Dict[str, torch.Tensor] = {}
    for f in files:
        sd.update(load_file(str(f), device="cpu"))
    return sd


def main() -> int:
    ap = argparse.ArgumentParser(description="Blend two DFlash2 safetensors checkpoints on CPU.")
    ap.add_argument("--a", required=True, help="Model A directory (or .safetensors file); config.json copied from here")
    ap.add_argument("--b", required=True, help="Model B directory (or .safetensors file)")
    ap.add_argument("--alpha", type=float, required=True, help="Blend weight for Model A: out = alpha*A + (1-alpha)*B")
    ap.add_argument("--out", required=True, help="Output directory for souped model.safetensors + config.json")
    args = ap.parse_args()

    a_path, b_path, out_dir = Path(args.a), Path(args.b), Path(args.out)
    alpha = float(args.alpha)
    beta = 1.0 - alpha

    sd_a = _load_dir(a_path)
    sd_b = _load_dir(b_path)
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise ValueError(f"Key mismatch: only_a={set(sd_a)-set(sd_b)}, only_b={set(sd_b)-set(sd_a)}")

    out_sd: Dict[str, torch.Tensor] = {}
    for k, ta in sd_a.items():
        tb = sd_b[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch for {k}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if ta.is_floating_point():
            out_sd[k] = (alpha * ta.float() + beta * tb.float()).to(ta.dtype).contiguous()
        else:
            out_sd[k] = ta.clone().contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        out_sd,
        str(out_dir / "model.safetensors"),
        metadata={"format": "pt", "soup_alpha": str(alpha), "soup_a": str(a_path), "soup_b": str(b_path)},
    )
    cfg_a = (a_path.parent if a_path.is_file() else a_path) / "config.json"
    if cfg_a.exists():
        shutil.copy2(cfg_a, out_dir / "config.json")
    print(f"[soup_dflash2] Blended {len(out_sd)} tensors (alpha={alpha:.3f}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
