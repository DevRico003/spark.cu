#include "../src/scratch_vram_budget.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

void test_align32_and_idx_scores_fixed_bytes() {
    CHECK(chonk::align32_seq_len(0) == 0ULL);
    CHECK(chonk::align32_seq_len(-5) == 0ULL);
    CHECK(chonk::align32_seq_len(1) == 32ULL);
    CHECK(chonk::align32_seq_len(31) == 32ULL);
    CHECK(chonk::align32_seq_len(32) == 32ULL);
    CHECK(chonk::align32_seq_len(33) == 64ULL);
    CHECK(chonk::align32_seq_len(1000000) == 1000000ULL);
    CHECK(chonk::align32_seq_len(1000001) == 1000032ULL);

    CHECK(chonk::idx_scores_fixed_bytes(0, 64) == 0ULL);
    CHECK(chonk::idx_scores_fixed_bytes(1000000, 0) == 0ULL);
    CHECK(chonk::idx_scores_fixed_bytes(1000000, 64) == 256000000ULL); // 244.140625 MiB

    // Both decode FP32 (64 rows * max_seq * 4B) and prefill u8 (256 rows * align32(cur_end) * 1B)
    // must ALWAYS fit inside idx_scores_fixed_bytes(max_seq, 64) for any max_seq > 0.
    const int seq_lens[] = {1, 31, 32, 33, 2048, 8192, 32768, 131072, 262144, 1000000, 1000001};
    for (int max_seq : seq_lens) {
        const size_t cap = chonk::idx_scores_fixed_bytes(max_seq, 64);
        const size_t decode_fp32 = 64ULL * static_cast<size_t>(max_seq) * sizeof(float);
        const size_t prefill_u8_256 = 256ULL * chonk::align32_seq_len(max_seq) * sizeof(uint8_t);
        CHECK(decode_fp32 <= cap);
        CHECK(prefill_u8_256 == cap);
    }
    std::printf("[PASS] Test 1: align32_seq_len and decode FP32 / prefill u8 byte-for-byte aliasing\n");
}

void test_fp32_idx_score_rows_bounds() {
    CHECK(chonk::fp32_idx_score_rows_for_cap(0, 1024, 256) == 1);
    CHECK(chonk::fp32_idx_score_rows_for_cap(1024, 0, 256) == 1);
    CHECK(chonk::fp32_idx_score_rows_for_cap(1024, 1024, 0) == 0);

    // At max_seq=1,000,000 (256 MB fixed buffer):
    // - Up to 250,000 context, full 256 FP32 rows fit (0% regression on legacy/FP32 paths!)
    // - Above 250,000 up to 1,000,000, scales smoothly down to 64 rows, always a multiple of 16.
    const size_t cap_1m = chonk::idx_scores_fixed_bytes(1000000, 64);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 4096, 256) == 256);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 32768, 256) == 256);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 131072, 256) == 256);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 250000, 256) == 256);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 500000, 256) == 128);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 500256, 256) == 112);
    CHECK(chonk::fp32_idx_score_rows_for_cap(cap_1m, 1000000, 256) == 64);

    // Universal in-bounds guarantee across small and large max_seq_len values.
    const int seq_lens[] = {4096, 8192, 32768, 131072, 1000000, 1000001};
    for (int max_seq : seq_lens) {
        const size_t cap = chonk::idx_scores_fixed_bytes(max_seq, 64);
        const int strides[] = {16, 2048, 4096, 8192, 16384, 32768, max_seq / 4, max_seq / 2, max_seq};
        for (int stride : strides) {
            if (stride <= 0 || stride > max_seq) continue;
            const int rows = chonk::fp32_idx_score_rows_for_cap(cap, stride, 256);
            CHECK(rows >= 64);
            CHECK(rows <= 256);
            CHECK((rows & 15) == 0);
            CHECK(static_cast<size_t>(rows) * static_cast<size_t>(stride) * sizeof(float) <= cap);
            if (static_cast<size_t>(stride) <= chonk::align32_seq_len(max_seq) / 4ULL) {
                CHECK(rows == 256);
            }
        }
    }
    std::printf("[PASS] Test 2: fp32_idx_score_rows_for_cap bounds and 16-row alignment\n");
}

void test_exact_vram_savings_prod_config() {
    // Verify wr_nv4_row_bytes covers v11 WideResid -> WHT16-NVFP4 emission for all 128-aligned T >= 256.
    CHECK(chonk::wr_nv4_row_bytes(0) == 0ULL);
    CHECK(chonk::wr_nv4_row_bytes(3072) == 1792ULL);
    for (int T : {256, 512, 1024, 4096, 8192, 32768}) {
        const size_t data_b = ((static_cast<size_t>(T) * 1536ULL) + 255ULL) & ~255ULL;
        const size_t scale_b = ((static_cast<size_t>(T) * 192ULL) + 255ULL) & ~255ULL;
        CHECK(data_b + scale_b <= static_cast<size_t>(T) * chonk::wr_nv4_row_bytes(3072));
    }

    // Canonical GB10 production config: decode_cap=64, prefill_cap=32768, max_seq=1,000,000,
    // NemoChonk-Nano D=3072, H=12288, E=512.
    const auto s3 = chonk::compute_scratch_trim_savings(
        /*decode_cap=*/64, /*prefill_cap=*/32768, /*max_seq_len=*/1000000,
        /*dim=*/3072, /*hidden_dim=*/12288, /*num_experts=*/512, /*has_3tap=*/true);

    // 1. d_x_wht_bf16_: (64 + 32768) * (24576 - 1792) = 748,044,288 B (713.391 MiB)
    CHECK(s3.wht_bf16_shrink_bytes == 748044288ULL);
    // 2a. d_mtp_h_in_: fixed 64 rows instead of 64 + 32768 -> saves 32768 * 6144 = 201,326,592 B (192.000 MiB)
    CHECK(s3.mtp_h_in_bytes == 201326592ULL);
    // 2b. d_mtp_emb_ + d_mtp_fused_ + d_mtp_res_: 32768 -> 2048 saves 30720 * 24576 = 754,974,720 B (720.000 MiB)
    CHECK(s3.mtp_body_bytes == 754974720ULL);
    // 2c. d_mtp_3tap_cat_ + d_mtp_3tap_out_: 32768 -> 2048 saves 30720 * 24576 = 754,974,720 B (720.000 MiB)
    CHECK(s3.mtp_3tap_bytes == 754974720ULL);
    // 3. d_router_logits_: (64+32768)*6144 - (64+4096)*2048 = 193,200,128 B (184.250 MiB)
    CHECK(s3.router_logits_bytes == 193200128ULL);
    // 4a. d_idx_scores_: (64+256)*1M*4 - 64*1M*4 = 1,024,000,000 B (976.5625 MiB)
    CHECK(s3.idx_scores_bytes == 1024000000ULL);
    // 4b. d_idx_pilot_..d_idx_cand_cnt_: (64+2048) * 78857 = 166,545,984 B (158.8306 MiB)
    CHECK(s3.idx_stream_bytes == 166545984ULL);
    // 4c. d_idx_blockmax_: (64+256) * 245 * 4 = 313,600 B (0.2991 MiB)
    CHECK(s3.idx_blockmax_bytes == 313600ULL);

    // Total with 3-tap: 3,843,380,032 B = 3,665.333 MiB = 3.5794 GiB
    CHECK(s3.total_bytes() == 3843380032ULL);

    // Without 3-tap: 3,088,405,312 B = 2,945.333 MiB = 2.8763 GiB
    const auto s0 = chonk::compute_scratch_trim_savings(
        /*decode_cap=*/64, /*prefill_cap=*/32768, /*max_seq_len=*/1000000,
        /*dim=*/3072, /*hidden_dim=*/12288, /*num_experts=*/512, /*has_3tap=*/false);
    CHECK(s0.mtp_3tap_bytes == 0ULL);
    CHECK(s0.total_bytes() == 3088405312ULL);
    CHECK(s3.total_bytes() - s0.total_bytes() == 754974720ULL);

    // Decode-only startup savings (prefill_cap = 0):
    // wht_shrink (1.39 MiB) + router_logits (0.25 MiB) + idx_stream (4.81 MiB) + idx_blockmax (0.06 MiB)
    const auto s_boot = chonk::compute_scratch_trim_savings(
        /*decode_cap=*/64, /*prefill_cap=*/0, /*max_seq_len=*/1000000,
        /*dim=*/3072, /*hidden_dim=*/12288, /*num_experts=*/512, /*has_3tap=*/true);
    CHECK(s_boot.wht_bf16_shrink_bytes == 64ULL * (12288ULL * 2ULL - 1792ULL));
    CHECK(s_boot.mtp_h_in_bytes == 0ULL);
    CHECK(s_boot.mtp_body_bytes == 0ULL);
    CHECK(s_boot.mtp_3tap_bytes == 0ULL);
    CHECK(s_boot.router_logits_bytes == 64ULL * 512ULL * 2ULL * sizeof(float));
    CHECK(s_boot.idx_scores_bytes == 0ULL);
    CHECK(s_boot.idx_stream_bytes == 64ULL * 78857ULL);
    CHECK(s_boot.idx_blockmax_bytes == 64ULL * 245ULL * sizeof(float));
    CHECK(s_boot.total_bytes() == 6829888ULL); // 6.513 MiB saved even at cold startup before any prefill

    std::printf("[PASS] Test 3: Exact VRAM savings (3.579 GiB with 3-tap, 2.876 GiB without, 6.51 MiB boot)\n");
}

void test_chunked_mtp_and_router_tile_coverage() {
    // Simulate forward_mtp_slot chunking invariant for both eff_chunk=4096 and eff_chunk=32768.
    const int eff_chunks[] = {4096, 32768};
    const int test_Ts[] = {1, 2, 64, 2047, 2048, 2049, 4096, 4097, 32768, 65537};
    for (int eff_chunk : eff_chunks) {
        const int mtp_chunk = std::min(eff_chunk, chonk::kMtpPrefillChunk);
        CHECK(mtp_chunk == chonk::kMtpPrefillChunk);
        for (int T : test_Ts) {
            int covered = 0;
            bool final_row_ready = false;
            for (int off = 0; off < T; off += mtp_chunk) {
                const int chunk = std::min(mtp_chunk, T - off);
                CHECK(chunk >= 1 && chunk <= chonk::kMtpPrefillChunk);
                CHECK(off == covered);
                const bool is_last_chunk = (off + chunk >= T);
                const bool kv_only = (chunk > 1 && !is_last_chunk);
                const bool mtp_out_is_null = (chunk > 1);
                if (is_last_chunk) {
                    CHECK(!kv_only);
                    if (mtp_out_is_null && off > 0) {
                        // Last row written to chunk-1 then copied to T-1; verify non-overlapping distinct rows.
                        CHECK(T - 1 > chunk - 1);
                        final_row_ready = true;
                    } else if (mtp_out_is_null && off == 0) {
                        CHECK(chunk - 1 == T - 1);
                        final_row_ready = true;
                    } else {
                        // chunk == 1 -> written directly to d_mtp_h_out_ + off * D == T - 1.
                        CHECK(off == T - 1);
                        final_row_ready = true;
                    }
                }
                covered += chunk;
            }
            CHECK(covered == T);
            CHECK(final_row_ready);
        }
    }

    // Verify router tiling covers [0, T) with every tile <= kRouterTile.
    for (int T : {1, 64, 2047, 2048, 2049, 8192, 32768}) {
        int covered = 0;
        for (int off = 0; off < T; off += chonk::kRouterTile) {
            const int sub_T = std::min(chonk::kRouterTile, T - off);
            CHECK(sub_T >= 1 && sub_T <= chonk::kRouterTile);
            CHECK(off == covered);
            covered += sub_T;
        }
        CHECK(covered == T);
    }
    std::printf("[PASS] Test 4: Chunked MTP and router tile coverage & last-row invariants\n");
}

} // namespace

int main() {
    test_align32_and_idx_scores_fixed_bytes();
    test_fp32_idx_score_rows_bounds();
    test_exact_vram_savings_prod_config();
    test_chunked_mtp_and_router_tile_coverage();
    std::printf("ALL SCRATCH VRAM BUDGET TESTS PASSED!\n");
    return 0;
}
