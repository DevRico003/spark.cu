// Host-only constants and exact sizing math for safe scratch VRAM trimming.
//
// Shared between NemoChonkEngine (src/model.cu) and host unit tests
// (tests/test_scratch_vram_budget.cpp) so tile caps, indexer score slab bounds,
// and VRAM budget formulas stay in lockstep with zero CUDA dependencies.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace chonk {

// Maximum rows processed per chunk in forward_mtp_slot() and allocated for
// growable MTP body scratch buffers (d_mtp_emb_, d_mtp_fused_, d_mtp_res_,
// d_mtp_3tap_cat_, d_mtp_3tap_out_). Matches a prewarmed CublasLtMxfp8Context
// kMBuckets entry (2048) while keeping decode_cap=64 unchanged.
static constexpr int kMtpPrefillChunk = 2048;

// Maximum rows per tile written into d_router_logits_ ([row_cap, num_experts] FP32).
// Matches the V11 default L2-resident router+latent tiling width (v11_pf_router_tile = 4096).
static constexpr int kRouterTile = 4096;

// Per-row byte stride for v11 WideResid -> WHT16-NVFP4 emission slab (d_x_wht_bf16_),
// sized to hold nvfp4_data_bytes(T, D) + nvfp4_scale_bytes(T, D) with 256 B alignment
// (1,792 B/row at D=3072 -> 56.0 MiB at 32K vs legacy 24,576 B/row = 768.0 MiB).
inline size_t wr_nv4_row_bytes(int dim) {
    if (dim <= 0) return 0;
    const size_t data_per_row = static_cast<size_t>(dim) >> 1;
    const size_t scale_per_row = ((static_cast<size_t>(dim) >> 4) + 3ULL) & ~3ULL;
    return (data_per_row + scale_per_row + 255ULL) & ~255ULL;
}

// Aligns max_seq_len up to 32 tokens so 256 u8-rank indexer rows (1 B/key,
// 32-aligned stride) fit byte-for-byte inside 64 FP32 decode rows (4 B/key).
inline size_t align32_seq_len(int max_seq_len) {
    if (max_seq_len <= 0) return 0;
    return (static_cast<size_t>(max_seq_len) + 31ULL) & ~31ULL;
}

// Single fixed allocation for d_idx_scores_ shared by decode/CUDA-Graph paths
// (<= max_batch_slots FP32 rows) and prefill u8/FP32 tiled paths.
inline size_t idx_scores_fixed_bytes(int max_seq_len, int max_batch_slots) {
    if (max_seq_len <= 0 || max_batch_slots <= 0) return 0;
    return static_cast<size_t>(max_batch_slots) * align32_seq_len(max_seq_len) * sizeof(float);
}

// Maximum FP32 indexer score rows (aligned down to 16 when >= 16) that fit in
// cap_bytes for a given score_stride, clamped to [1, max_tile]. Guarantees
// >= max_batch_slots (64) for any score_stride <= align32_seq_len(max_seq_len),
// and full max_tile (256) whenever score_stride <= align32_seq_len(max_seq_len) / 4.
inline int fp32_idx_score_rows_for_cap(size_t cap_bytes, int score_stride, int max_tile) {
    if (max_tile <= 0) return 0;
    if (score_stride <= 0 || cap_bytes == 0) return 1;
    const size_t row_bytes = static_cast<size_t>(score_stride) * sizeof(float);
    const size_t raw_rows = cap_bytes / row_bytes;
    size_t rows = std::min<size_t>(static_cast<size_t>(max_tile), raw_rows);
    if (rows >= 16ULL) {
        rows &= ~15ULL;
    }
    return static_cast<int>(std::max<size_t>(1ULL, rows));
}

struct ScratchTrimSavings {
    size_t wht_bf16_shrink_bytes = 0;
    size_t mtp_h_in_bytes = 0;
    size_t mtp_body_bytes = 0;
    size_t mtp_3tap_bytes = 0;
    size_t router_logits_bytes = 0;
    size_t idx_scores_bytes = 0;
    size_t idx_stream_bytes = 0;
    size_t idx_blockmax_bytes = 0;

    size_t total_bytes() const {
        return wht_bf16_shrink_bytes + mtp_h_in_bytes + mtp_body_bytes + mtp_3tap_bytes +
               router_logits_bytes + idx_scores_bytes + idx_stream_bytes + idx_blockmax_bytes;
    }
};

// Exact byte savings of the scratch VRAM trim vs pre-trim dual-pool allocations
// (default v11 u8 indexer active, shortlist disabled, uncapped d_fp8_x_h_ /
// d_int4_gsum_ intentionally preserved, d_x_wht_bf16_ shrunk to exact wr_nv4_row_bytes(D)).
inline ScratchTrimSavings compute_scratch_trim_savings(
    int decode_cap,
    int prefill_cap,
    int max_seq_len,
    int dim,
    int hidden_dim,
    int num_experts,
    bool has_3tap,
    int max_batch_slots = 64,
    int idx_score_tile = 256,
    int idx_stream_tile = 2048,
    int idx_pilot_stride = 3328,
    int idx_cand_cap = 8192) {

    ScratchTrimSavings s;
    const size_t B_dec = (decode_cap > 0) ? static_cast<size_t>(decode_cap) : 0ULL;
    const size_t B_pf = (prefill_cap > 0) ? static_cast<size_t>(prefill_cap) : 0ULL;
    const size_t D = (dim > 0) ? static_cast<size_t>(dim) : 0ULL;
    const size_t H = (hidden_dim > 0) ? static_cast<size_t>(hidden_dim) : 0ULL;
    const size_t E = (num_experts > 0) ? static_cast<size_t>(num_experts) : 0ULL;
    const size_t E_alloc = std::max<size_t>(512ULL, E);

    auto capped = [](size_t b, int cap) -> size_t {
        return (cap > 0) ? std::min<size_t>(b, static_cast<size_t>(cap)) : b;
    };

    // 1. d_x_wht_bf16_: shrunk from [B, H] BF16 (24,576 B/row) to [B, wr_nv4_row_bytes(D)] (1,792 B/row)
    //    preserving v11 WideResid -> WHT16-NVFP4 emission with zero aliasing.
    const size_t wht_before = (B_dec + B_pf) * H * 2ULL;
    const size_t wht_after = (B_dec + B_pf) * wr_nv4_row_bytes(dim);
    s.wht_bf16_shrink_bytes = (wht_before > wht_after) ? (wht_before - wht_after) : 0ULL;

    // 2a. d_mtp_h_in_: moved from dual growable pool to fixed [max_batch_slots, D] BF16.
    const size_t mtp_h_before = (B_dec + B_pf) * D * 2ULL;
    const size_t mtp_h_after = static_cast<size_t>(max_batch_slots) * D * 2ULL;
    s.mtp_h_in_bytes = (mtp_h_before > mtp_h_after) ? (mtp_h_before - mtp_h_after) : 0ULL;

    // 2b. d_mtp_emb_ + d_mtp_fused_ + d_mtp_res_ (4 * D BF16/row): capped at kMtpPrefillChunk.
    const size_t mtp_body_before = (B_dec + B_pf) * (4ULL * D * 2ULL);
    const size_t mtp_body_after =
        (capped(B_dec, kMtpPrefillChunk) + capped(B_pf, kMtpPrefillChunk)) * (4ULL * D * 2ULL);
    s.mtp_body_bytes = (mtp_body_before > mtp_body_after) ? (mtp_body_before - mtp_body_after) : 0ULL;

    // 2c. d_mtp_3tap_cat_ + d_mtp_3tap_out_ (4 * D BF16/row when has_3tap): capped at kMtpPrefillChunk.
    if (has_3tap) {
        const size_t t3_before = (B_dec + B_pf) * (4ULL * D * 2ULL);
        const size_t t3_after =
            (capped(B_dec, kMtpPrefillChunk) + capped(B_pf, kMtpPrefillChunk)) * (4ULL * D * 2ULL);
        s.mtp_3tap_bytes = (t3_before > t3_after) ? (t3_before - t3_after) : 0ULL;
    }

    // 3. d_router_logits_: 512*3*4 B/row uncapped -> max(512, E)*4 B/row capped at kRouterTile.
    const size_t rl_before = (B_dec + B_pf) * (512ULL * 3ULL * sizeof(float));
    const size_t rl_after =
        (capped(B_dec, kRouterTile) + capped(B_pf, kRouterTile)) * (E_alloc * sizeof(float));
    s.router_logits_bytes = (rl_before > rl_after) ? (rl_before - rl_after) : 0ULL;

    // 4a. d_idx_scores_: dual-pool (min(B_dec, 256) + min(B_pf, 256)) * max_seq * 4
    //     -> single fixed max_batch_slots * align32(max_seq) * 4.
    const size_t sc_before = (capped(B_dec, idx_score_tile) + capped(B_pf, idx_score_tile)) *
                             static_cast<size_t>(std::max(0, max_seq_len)) * sizeof(float);
    const size_t sc_after = idx_scores_fixed_bytes(max_seq_len, max_batch_slots);
    s.idx_scores_bytes = (sc_before > sc_after) ? (sc_before - sc_after) : 0ULL;

    // 4b. d_idx_pilot_ / tau_ord / repair / cand / cand_cnt: lazy on demand (0 B in default v10.7 u8 mode).
    const size_t stream_row_bytes =
        static_cast<size_t>(idx_pilot_stride) * sizeof(float) +
        sizeof(uint32_t) +
        sizeof(unsigned char) +
        static_cast<size_t>(idx_cand_cap) * sizeof(uint64_t) +
        sizeof(unsigned int);
    s.idx_stream_bytes = (capped(B_dec, idx_stream_tile) + capped(B_pf, idx_stream_tile)) * stream_row_bytes;

    // 4c. d_idx_blockmax_: lazy on demand when SPARK_SHORTLIST=1 (0 B in default mode).
    const size_t bm_row_bytes =
        (max_seq_len > 0) ? static_cast<size_t>((max_seq_len + 4095) >> 12) * sizeof(float) : 0ULL;
    s.idx_blockmax_bytes = (capped(B_dec, idx_score_tile) + capped(B_pf, idx_score_tile)) * bm_row_bytes;

    return s;
}

} // namespace chonk
