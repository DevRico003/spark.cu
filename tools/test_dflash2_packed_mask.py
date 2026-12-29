#!/usr/bin/env python3
"""Self-contained local CPU/NumPy test for packed-doc Tekken v15 assistant masking in `tools/train_dflash2_v11.py`.

Loads `compute_tekken_v15_assistant_mask` and `valid_anchor_positions` directly from
`tools/train_dflash2_v11.py` via AST (no PyTorch dependency required on Mac) and verifies:
  1. Exact Tekken v15 state transitions (`[/INST]=4 -> 1` strictly after; `<s>=1/[INST]=3/</s>=2 -> 0`).
  2. Valid anchors span ALL packed documents (recovering the 70-95% previously discarded by `hits[-1]`).
  3. ZERO cross-doc leakage: every anchor + M target window stays strictly inside one doc's assistant span.
  4. Uniform sampling across all packed docs matches exact theoretical valid-anchor counts.
  5. Clean fallback to `[l_ctx, sl - m_pos)` only when a sequence has zero valid assistant spans.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

TOK_BOS = 1
TOK_EOS = 2
TOK_INST = 3
TOK_EINST = 4


def _load_mask_helpers_from_trainer() -> Dict[str, object]:
    trainer_path = Path(__file__).resolve().parent / "train_dflash2_v11.py"
    src = trainer_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(trainer_path))
    wanted = {"compute_tekken_v15_assistant_mask", "valid_anchor_positions"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted, f"Missing expected functions in {trainer_path}"
    mod = ast.Module(body=nodes, type_ignores=[])
    ns: Dict[str, object] = {"np": np}
    exec(compile(mod, str(trainer_path), "exec"), ns)
    return ns


def _build_packed_sequence(
    doc_specs: List[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build packed Tekken v15 sequence of `(user_len, asst_len)` docs.

    Returns `(toks, doc_ids, expected_asst_mask)` where user tokens are in `[1000, 1999]`
    and assistant tokens for doc `d` are `10000 + d * 1000 + offset`.
    """
    toks: List[int] = []
    doc_ids: List[int] = []
    exp_mask: List[bool] = []
    for d, (u_len, a_len) in enumerate(doc_specs):
        # <s> [INST] <user...> [/INST] <asst...> </s>
        toks.extend([TOK_BOS, TOK_INST])
        doc_ids.extend([d, d])
        exp_mask.extend([False, False])

        for i in range(u_len):
            toks.append(1000 + (i % 500))
            doc_ids.append(d)
            exp_mask.append(False)

        toks.append(TOK_EINST)
        doc_ids.append(d)
        exp_mask.append(False)

        for i in range(a_len):
            toks.append(10000 + d * 1000 + i)
            doc_ids.append(d)
            exp_mask.append(True)

        toks.append(TOK_EOS)
        doc_ids.append(d)
        exp_mask.append(False)

    return (
        np.array(toks, dtype=np.int32),
        np.array(doc_ids, dtype=np.int32),
        np.array(exp_mask, dtype=np.bool_),
    )


def main() -> None:
    ns = _load_mask_helpers_from_trainer()
    compute_mask = ns["compute_tekken_v15_assistant_mask"]
    valid_anchors = ns["valid_anchor_positions"]

    # 1. Packed 4-document sequence (2400 tokens total)
    # Doc 0: 40 user + 556 asst + 4 special = 600
    # Doc 1: 60 user + 536 asst + 4 special = 600
    # Doc 2: 50 user + 546 asst + 4 special = 600
    # Doc 3: 80 user + 516 asst + 4 special = 600
    doc_specs = [(40, 556), (60, 536), (50, 546), (80, 516)]
    toks, doc_ids, exp_mask = _build_packed_sequence(doc_specs)
    sl = len(toks)
    assert sl == 2400

    got_mask = compute_mask(toks)
    assert np.array_equal(got_mask, exp_mask), "Per-token Tekken v15 assistant mask mismatch!"

    # Verify boundary tokens are all 0
    for special in (TOK_BOS, TOK_EOS, TOK_INST, TOK_EINST):
        assert not got_mask[toks == special].any(), f"Special token {special} leaked into assistant mask!"

    # 2. Valid anchors across ALL 4 packed docs with l_ctx=160, m_pos=15 (block_size=16)
    l_ctx = 160
    m_pos = 15
    vpos = valid_anchors(toks, sl=sl, l_ctx=l_ctx, m_pos=m_pos, assistant_only=True, fallback_if_empty=False)

    # Check ZERO cross-doc leakage and ZERO prompt/special leakage for EVERY single valid anchor
    per_doc_counts = [0, 0, 0, 0]
    for p in vpos:
        pi = int(p)
        assert l_ctx <= pi < sl - m_pos, f"Anchor {pi} out of [{l_ctx}, {sl - m_pos})"
        win_toks = toks[pi : pi + m_pos + 1]
        win_docs = doc_ids[pi : pi + m_pos + 1]
        win_mask = exp_mask[pi : pi + m_pos + 1]
        assert win_mask.all(), f"Non-assistant token inside anchor window at p={pi}"
        assert np.all(win_docs == win_docs[0]), f"Cross-doc leakage at p={pi}: docs={win_docs}"
        assert np.all(win_toks >= 10000), f"Special/user token inside window at p={pi}: {win_toks}"
        per_doc_counts[int(win_docs[0])] += 1

    # Compare against legacy `hits[-1]` coverage (which only ever saw doc 3!)
    assert all(c > 400 for c in per_doc_counts), f"Expected >400 anchors per doc across all 4 docs, got {per_doc_counts}"
    legacy_doc3_only = per_doc_counts[3]
    total_recovered = sum(per_doc_counts)
    assert total_recovered > 3.5 * legacy_doc3_only, (
        f"Expected >3.5x more valid anchors than legacy last-doc-only ({total_recovered} vs {legacy_doc3_only})"
    )

    # 3. Verify uniform sampling hits ALL 4 packed docs proportional to their exact valid-anchor counts
    rng = np.random.default_rng(42)
    n_draws = 20000
    sampled = vpos[rng.integers(0, vpos.size, size=n_draws)]
    sampled_docs = doc_ids[sampled]
    for d in range(4):
        obs_frac = float((sampled_docs == d).mean())
        exp_frac = per_doc_counts[d] / total_recovered
        assert abs(obs_frac - exp_frac) < 0.015, f"Doc {d} sampling skew: obs={obs_frac:.4f} vs exp={exp_frac:.4f}"

    # 4. Multi-turn conversation within a single doc (2 assistant turns + trailing short turn < m_pos+1)
    mt_toks = np.array(
        [TOK_BOS, TOK_INST] + [50] * 10 + [TOK_EINST] + [200] * 25 + [TOK_EOS]
        + [TOK_INST] + [60] * 10 + [TOK_EINST] + [300] * 30 + [TOK_EOS]
        + [TOK_INST] + [70] * 10 + [TOK_EINST] + [400] * 5 + [TOK_EOS],
        dtype=np.int32,
    )
    mt_vpos = valid_anchors(mt_toks, sl=len(mt_toks), l_ctx=16, m_pos=7, assistant_only=True, fallback_if_empty=False)
    # Turn 1 (200s) and Turn 2 (300s) must both have anchors; Turn 3 (len 5 < 8) must have ZERO anchors
    assert (mt_toks[mt_vpos] == 200).any() and (mt_toks[mt_vpos] == 300).any()
    assert not (mt_toks[mt_vpos] == 400).any(), "Short assistant span (< m_pos+1) leaked into valid anchors!"

    # 5. Zero-assistant-span fallback: falls back cleanly to [l_ctx, sl - m_pos)
    raw_toks = np.arange(100, 100 + 256, dtype=np.int32)  # No [/INST] anywhere
    empty_no_fb = valid_anchors(raw_toks, sl=256, l_ctx=64, m_pos=15, assistant_only=True, fallback_if_empty=False)
    assert empty_no_fb.size == 0
    fb_pos = valid_anchors(raw_toks, sl=256, l_ctx=64, m_pos=15, assistant_only=True, fallback_if_empty=True)
    assert np.array_equal(fb_pos, np.arange(64, 256 - 15, dtype=np.int64)), "Fallback range mismatch!"

    print(
        f"[test_dflash2_packed_mask] ALL CHECKS PASSED! "
        f"per_doc_valid_anchors={per_doc_counts} (total={total_recovered} vs legacy last-doc-only={legacy_doc3_only}, "
        f"{total_recovered / legacy_doc3_only:.2f}x recovery, 0 cross-doc leaks)"
    )


if __name__ == "__main__":
    main()
