#!/usr/bin/env python3
"""Convert one or more `DF3R0001` rollout shards into a single `CHTK0001` token file
readable by `spark-cu --dump-dflash2-5tap`.

Formats:
  - Input  (`DF3R0001`): 64-byte header `<8sIIIIIIQQQQ` + `uint32[N*L]` tokens + `uint8[N*L]` mask
  - Output (`CHTK0001`): 32-byte header `<8sIIIIQ` (`magic=b"CHTK0001", num_seqs, seq_len, vocab_size, flags=0, reserved=0`)
                         + `int32[N*L]` little-endian tokens

Usage:
  python3 tools/df3r_to_chtk.py --inputs "/data/rollouts/shard_*.bin" --out /data/tokens.bin
  python3 tools/df3r_to_chtk.py --inputs shard_000.bin shard_001.bin --out /data/tokens.bin
  python3 tools/df3r_to_chtk.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

DF3R_MAGIC = b"DF3R0001"
DF3R_HDR_FMT = "<8sIIIIIIQQQQ"
DF3R_HDR_SIZE = struct.calcsize(DF3R_HDR_FMT)
assert DF3R_HDR_SIZE == 64

CHTK_MAGIC = b"CHTK0001"
CHTK_HDR_FMT = "<8sIIIIQ"
CHTK_HDR_SIZE = struct.calcsize(CHTK_HDR_FMT)
assert CHTK_HDR_SIZE == 32

DF3R_FLAG_HAS_MASK = 1
INT32_MAX = (1 << 31) - 1


def resolve_input_paths(inputs: Sequence[str]) -> List[Path]:
    """Expand glob patterns and explicit paths into a sorted, deduplicated list of files."""
    resolved: List[Path] = []
    seen: set[Path] = set()
    for item in inputs:
        matches = sorted(glob.glob(item, recursive=True))
        candidates = [Path(m) for m in matches] if matches else [Path(item)]
        for p in candidates:
            rp = p.resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Input shard not found: {p}")
            if rp not in seen:
                seen.add(rp)
                resolved.append(p)
    if not resolved:
        raise ValueError("No input DF3R0001 shards matched.")
    return resolved


def read_df3r_header(path: Path) -> Dict[str, int]:
    """Read and validate a 64-byte `DF3R0001` header and file byte length."""
    with open(path, "rb") as fp:
        hdr = fp.read(DF3R_HDR_SIZE)
    if len(hdr) != DF3R_HDR_SIZE:
        raise ValueError(f"Truncated DF3R0001 header in {path} ({len(hdr)} B < {DF3R_HDR_SIZE} B)")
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
    ) = struct.unpack(DF3R_HDR_FMT, hdr)
    if magic != DF3R_MAGIC:
        raise ValueError(f"Invalid DF3R0001 magic in {path}: {magic!r} (expected {DF3R_MAGIC!r})")
    if version != 1:
        raise ValueError(f"Unsupported DF3R0001 version {version} in {path} (expected 1)")
    if num_seqs == 0 or seq_len == 0 or vocab_size == 0:
        raise ValueError(
            f"Invalid dimensions in {path}: num_seqs={num_seqs}, seq_len={seq_len}, vocab_size={vocab_size}"
        )
    if total_tokens != num_seqs * seq_len:
        raise ValueError(
            f"Header mismatch in {path}: total_tokens={total_tokens} != num_seqs*seq_len ({num_seqs * seq_len})"
        )
    if vocab_size > INT32_MAX:
        raise ValueError(f"vocab_size={vocab_size} in {path} exceeds int32 range for CHTK0001")
    tok_bytes = total_tokens * 4
    mask_bytes = total_tokens if (flags & DF3R_FLAG_HAS_MASK) else 0
    min_size = DF3R_HDR_SIZE + tok_bytes + mask_bytes
    actual_size = path.stat().st_size
    if actual_size < min_size:
        raise ValueError(f"Truncated DF3R0001 payload in {path}: {actual_size} B < expected {min_size} B")
    return {
        "version": version,
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "flags": flags,
        "total_tokens": total_tokens,
        "assistant_tokens": assistant_tokens,
    }


def convert_df3r_to_chtk(
    inputs: Sequence[str | Path],
    out_path: str | Path,
    max_seqs: int = 0,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Validate and merge one or more `DF3R0001` shards into a single `CHTK0001` file."""
    paths = resolve_input_paths([str(p) for p in inputs])
    shard_meta: List[tuple[Path, Dict[str, int]]] = []
    seq_len: int | None = None
    vocab_size: int | None = None
    total_seqs = 0
    total_asst = 0

    for p in paths:
        hdr = read_df3r_header(p)
        if seq_len is None:
            seq_len = hdr["seq_len"]
            vocab_size = hdr["vocab_size"]
        else:
            if hdr["seq_len"] != seq_len:
                raise ValueError(f"seq_len mismatch in {p}: {hdr['seq_len']} vs expected {seq_len}")
            if hdr["vocab_size"] != vocab_size:
                raise ValueError(f"vocab_size mismatch in {p}: {hdr['vocab_size']} vs expected {vocab_size}")
        shard_meta.append((p, hdr))
        total_seqs += hdr["num_seqs"]
        total_asst += hdr["assistant_tokens"]

    assert seq_len is not None and vocab_size is not None
    target_seqs = min(total_seqs, max_seqs) if max_seqs > 0 else total_seqs
    if target_seqs == 0:
        raise ValueError("Total output sequence count is 0")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

    written_seqs = 0
    written_tokens = 0
    with open(tmp_p, "wb") as out_fp:
        out_fp.write(struct.pack(CHTK_HDR_FMT, CHTK_MAGIC, target_seqs, seq_len, vocab_size, 0, 0))
        for p, hdr in shard_meta:
            rem = target_seqs - written_seqs
            if rem <= 0:
                break
            take_seqs = min(hdr["num_seqs"], rem)
            take_toks = take_seqs * seq_len
            with open(p, "rb") as in_fp:
                in_fp.seek(DF3R_HDR_SIZE)
                toks_u32 = np.fromfile(in_fp, dtype="<u4", count=take_toks)
            if toks_u32.size != take_toks:
                raise ValueError(f"Short read on token payload in {p}: got {toks_u32.size}, expected {take_toks}")
            max_tok = int(toks_u32.max()) if toks_u32.size > 0 else 0
            if max_tok >= vocab_size:
                raise ValueError(f"Token ID {max_tok} >= vocab_size ({vocab_size}) in {p}")
            out_fp.write(np.ascontiguousarray(toks_u32, dtype="<i4").tobytes())
            written_seqs += take_seqs
            written_tokens += take_toks
            if not quiet:
                print(
                    f"  [shard] {p.name}: +{take_seqs:,} seqs ({take_toks:,} tok, "
                    f"asst={hdr['assistant_tokens']:,}/{hdr['total_tokens']:,})"
                )

    tmp_p.replace(out_p)
    expected_bytes = CHTK_HDR_SIZE + written_tokens * 4
    actual_bytes = out_p.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Output size mismatch: {actual_bytes} B != expected {expected_bytes} B")

    summary = {
        "out_path": str(out_p),
        "num_shards": len(shard_meta),
        "num_seqs": written_seqs,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "total_tokens": written_tokens,
        "assistant_tokens": total_asst,
        "bytes": actual_bytes,
    }
    if not quiet:
        print(
            f"[df3r_to_chtk] Wrote {out_p} | shards={len(shard_meta)} | "
            f"num_seqs={written_seqs:,} | seq_len={seq_len} | vocab_size={vocab_size} | "
            f"total_tokens={written_tokens:,} | size={actual_bytes:,} B"
        )
    return summary


def read_chtk_file(path: Path) -> tuple[np.ndarray, Dict[str, int]]:
    """Read and validate a `CHTK0001` file -> `(tokens [N, L] int32, header_dict)`."""
    with open(path, "rb") as fp:
        hdr = fp.read(CHTK_HDR_SIZE)
        if len(hdr) != CHTK_HDR_SIZE:
            raise ValueError(f"Truncated CHTK0001 header in {path}")
        magic, num_seqs, seq_len, vocab_size, flags, reserved = struct.unpack(CHTK_HDR_FMT, hdr)
        if magic != CHTK_MAGIC:
            raise ValueError(f"Bad CHTK0001 magic in {path}: {magic!r}")
        arr = np.fromfile(fp, dtype="<i4", count=num_seqs * seq_len)
        if arr.size != num_seqs * seq_len:
            raise ValueError(f"Truncated CHTK0001 payload in {path}")
    return arr.reshape(num_seqs, seq_len), {
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "flags": flags,
        "reserved": reserved,
    }


def _write_synthetic_df3r(path: Path, toks_u32: np.ndarray, mask_u8: np.ndarray, vocab_size: int) -> None:
    n, l = toks_u32.shape
    tot = n * l
    asst = int(mask_u8.sum())
    hdr = struct.pack(
        DF3R_HDR_FMT, DF3R_MAGIC, 1, n, l, vocab_size, DF3R_FLAG_HAS_MASK, 0, tot, asst, 0, 0
    )
    with open(path, "wb") as fp:
        fp.write(hdr)
        fp.write(np.ascontiguousarray(toks_u32, dtype="<u4").tobytes())
        fp.write(np.ascontiguousarray(mask_u8, dtype=np.uint8).tobytes())


def run_self_test() -> None:
    print("[df3r_to_chtk --self-test] Verifying DF3R0001 -> CHTK0001 bit-exact roundtrip...")
    rng = np.random.default_rng(2026)
    seq_len = 64
    vocab_size = 262144
    with tempfile.TemporaryDirectory(prefix="df3r_to_chtk_test_") as tmp:
        td = Path(tmp)
        s0_toks = rng.integers(0, vocab_size, size=(3, seq_len), dtype=np.uint32)
        s1_toks = rng.integers(0, vocab_size, size=(5, seq_len), dtype=np.uint32)
        s0_mask = (rng.random((3, seq_len)) > 0.3).astype(np.uint8)
        s1_mask = (rng.random((5, seq_len)) > 0.4).astype(np.uint8)

        p0 = td / "rollout_shard_000.bin"
        p1 = td / "rollout_shard_001.bin"
        _write_synthetic_df3r(p0, s0_toks, s0_mask, vocab_size)
        _write_synthetic_df3r(p1, s1_toks, s1_mask, vocab_size)

        # 1. Glob pattern conversion
        out_glob = td / "merged_glob.bin"
        info_glob = convert_df3r_to_chtk([str(td / "rollout_shard_*.bin")], out_glob)
        rb_toks, rb_hdr = read_chtk_file(out_glob)
        expected = np.concatenate([s0_toks, s1_toks], axis=0).astype(np.int32)
        assert rb_hdr == {
            "num_seqs": 8,
            "seq_len": seq_len,
            "vocab_size": vocab_size,
            "flags": 0,
            "reserved": 0,
        }, f"Header mismatch: {rb_hdr}"
        assert rb_toks.dtype == np.int32 and np.array_equal(rb_toks, expected), "Bit-exact token mismatch!"
        assert info_glob["total_tokens"] == 8 * seq_len

        # 2. Explicit list conversion + --max-seqs
        out_cap = td / "merged_cap.bin"
        convert_df3r_to_chtk([p0, p1], out_cap, max_seqs=4, quiet=True)
        rb_cap, cap_hdr = read_chtk_file(out_cap)
        assert cap_hdr["num_seqs"] == 4 and np.array_equal(rb_cap, expected[:4])

        # 3. Validation checks: bad seq_len mismatch & bad magic
        p_bad_len = td / "bad_len.bin"
        _write_synthetic_df3r(p_bad_len, s0_toks[:, :32], s0_mask[:, :32], vocab_size)
        try:
            convert_df3r_to_chtk([p0, p_bad_len], td / "should_fail.bin", quiet=True)
            raise AssertionError("Expected seq_len mismatch error")
        except ValueError as e:
            assert "seq_len mismatch" in str(e)

        p_bad_magic = td / "bad_magic.bin"
        p_bad_magic.write_bytes(b"NOPE0001" + b"\x00" * 128)
        try:
            convert_df3r_to_chtk([p_bad_magic], td / "should_fail2.bin", quiet=True)
            raise AssertionError("Expected bad magic error")
        except ValueError as e:
            assert "Invalid DF3R0001 magic" in str(e)

    print("[df3r_to_chtk --self-test] ALL CHECKS PASSED (bit-exact CHTK0001 roundtrip + validations)!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert DF3R0001 rollout shards to a single CHTK0001 token file.")
    ap.add_argument("--self-test", action="store_true", help="Run roundtrip bit-exactness self-test")
    ap.add_argument("--inputs", nargs="+", default=[], help="DF3R0001 shard path(s) or glob pattern(s)")
    ap.add_argument("--out", "-o", type=str, default="", help="Output CHTK0001 .bin path")
    ap.add_argument("--max-seqs", type=int, default=0, help="Optional cap on total exported sequences (0 = all)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if not args.inputs or not args.out:
        ap.error("Provide --inputs and --out (or run --self-test).")
    convert_df3r_to_chtk(args.inputs, args.out, max_seqs=args.max_seqs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
