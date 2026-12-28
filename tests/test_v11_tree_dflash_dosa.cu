// ============================================================================
// spark.cu v11 — Wave 2B Unit Test Suite (`tests/test_v11_tree_dflash_dosa.cu`)
//   1. 16-Node Tree-DFlash2 (`uint16_t` ancestor masks, CandidateSelector Top-1/2
//      export, GPU Tree Builder with EAGLE-3 d0 alt-arm, 16-node DSA tree indexer
//      exactness, and race-free winning-path KV compaction for slots 0, 1, 2).
//   2. Device-side `d_kv_pos_ptr` DoSA++ (1-level) + 2-Level DoSA++ Super-Box
//      (16 pages = 1024 tokens) + DC-Box Midpoint Seeding vs exact brute-force
//      Top-2048 on S=32768 and S=131072 (plus S=1024, S=3072, shuffled pages,
//      speculative rollback, and 16-node tree-masked DoSA++), asserting 100.0%
//      exact Top-2048 recall and printing page-skip ratios!
//
// Compile on sm_121a / sm_120a:
//   nvcc -O3 -std=c++17 -arch=sm_121a -Isrc -Xcompiler -Wall,-Wextra tests/test_v11_tree_dflash_dosa.cu -o build/test_v11_tree_dflash_dosa
// ============================================================================

#include "kernels_dflash2.cuh"
#include "kernels_dsa.cuh"
#include "kernels_silicon_v10.cuh"
#include "kernels_tree_dosa_v10.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace chonk;
using namespace chonk::kernels;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                           \
                         cudaGetErrorString(_e), __FILE__, __LINE__);                  \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// ============================================================================
// TEST 1A: CandidateSelector Top-1/Top-2 Export + 16-Node Tree-DFlash2 Builder
// ============================================================================
static bool run_test_tree_dflash_builder() {
    std::printf("========================================================================\n");
    std::printf("[TEST 1A] 16-Node Tree-DFlash2 Selector Meta + GPU Tree Builder\n");
    std::printf("========================================================================\n");

    constexpr int B = 16;
    constexpr int M = B - 1;
    constexpr int RANK = 256;
    constexpr int V_SMALL = 64;

    std::vector<float> h_unary(M * 32, -20.0f);
    std::vector<int32_t> h_cands(M * 32, -1);
    std::vector<__nv_bfloat16> h_hsel(M * RANK, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_pred_cb(V_SMALL * RANK, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_succ_cb(V_SMALL * RANK, __float2bfloat16(0.0f));

    // Populate deterministic candidates per slot p = 0..14:
    //   - Slots 0, 1, 2: tight logit margin (0.40, 0.80, 1.10 < 1.50 -> trigger alt forks!)
    //   - Slots 3..14: wide margin (5.0 -> confident!)
    for (int p = 0; p < M; ++p) {
        h_cands[p * 32 + 0] = 10 + p;      // top-1 primary
        h_cands[p * 32 + 1] = 40 + p;      // top-2 runner-up
        h_cands[p * 32 + 2] = 55;          // top-3
        h_unary[p * 32 + 0] = 6.0f;
        h_unary[p * 32 + 1] = (p == 0) ? 5.6f : (p == 1) ? 5.2f : (p == 2) ? 4.9f : 1.0f;
        h_unary[p * 32 + 2] = -2.0f;
    }

    float *d_unary = nullptr, *d_probs = nullptr;
    int32_t *d_cands = nullptr, *d_out_toks = nullptr, *d_anchor = nullptr, *d_eagle_d0 = nullptr, *d_verify = nullptr;
    __nv_bfloat16 *d_hsel = nullptr, *d_pred_cb = nullptr, *d_succ_cb = nullptr;
    DFlashTreeSlotMeta* d_slot_meta = nullptr;
    DFlashTreeBuildMeta* d_build_meta = nullptr;
    uint64_t* d_packed_parents = nullptr;
    uint16_t* d_anc_masks_16 = nullptr;
    int8_t* d_node_parents = nullptr;

    CUDA_CHECK(cudaMalloc(&d_unary, M * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_probs, M * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cands, M * 32 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_toks, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_eagle_d0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_verify, B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hsel, M * RANK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred_cb, V_SMALL * RANK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ_cb, V_SMALL * RANK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slot_meta, 4 * sizeof(DFlashTreeSlotMeta)));
    CUDA_CHECK(cudaMalloc(&d_build_meta, sizeof(DFlashTreeBuildMeta)));
    CUDA_CHECK(cudaMalloc(&d_packed_parents, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_anc_masks_16, 16 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_node_parents, 16 * sizeof(int8_t)));

    int32_t h_anchor = 3;
    int32_t h_eagle  = 60; // distinct from top1(0)=10 and top2(0)=40!
    CUDA_CHECK(cudaMemcpy(d_unary, h_unary.data(), M * 32 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cands, h_cands.data(), M * 32 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hsel, h_hsel.data(), M * RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred_cb, h_pred_cb.data(), V_SMALL * RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ_cb, h_succ_cb.data(), V_SMALL * RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_anchor, &h_anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eagle_d0, &h_eagle, sizeof(int32_t), cudaMemcpyHostToDevice));

    launch_dflash_candidate_selector(
        d_unary, d_cands, d_hsel, d_pred_cb, d_succ_cb,
        0, d_anchor, d_out_toks, d_probs,
        M, RANK, 0.0f, 0ULL, nullptr, nullptr, nullptr, nullptr, nullptr, d_slot_meta);

    // Case 1: Uncertain slots 0, 1, 2 + EAGLE-3 d0 alt-arm (max_forks = 4 -> B_main=12, 4 alt leaves!)
    launch_dflash_build_tree_v11(
        d_anchor, d_out_toks, d_slot_meta, d_eagle_d0,
        d_verify, d_packed_parents, d_anc_masks_16, d_node_parents, d_build_meta,
        B, 1.5f, 0.55f, 4, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    DFlashTreeSlotMeta h_smeta[4] = {};
    DFlashTreeBuildMeta h_bmeta{};
    int32_t h_verify[B] = {};
    uint64_t h_pp = 0ULL;
    uint16_t h_anc[16] = {};
    int8_t h_par[16] = {};

    CUDA_CHECK(cudaMemcpy(h_smeta, d_slot_meta, 4 * sizeof(DFlashTreeSlotMeta), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_bmeta, d_build_meta, sizeof(DFlashTreeBuildMeta), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_verify, d_verify, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_pp, d_packed_parents, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_anc, d_anc_masks_16, 16 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_par, d_node_parents, 16 * sizeof(int8_t), cudaMemcpyDeviceToHost));

    bool ok = true;
    if (h_smeta[0].top1_id != 10 || h_smeta[0].top2_id != 40 || std::fabs(h_smeta[0].margin - 0.4f) > 1e-4f) {
        std::printf("  [FAIL] slot 0 meta mismatch: top1=%d top2=%d margin=%.4f\n",
                    h_smeta[0].top1_id, h_smeta[0].top2_id, h_smeta[0].margin);
        ok = false;
    }
    if (h_bmeta.B_main != 12 || h_bmeta.n_forks != 4 || h_bmeta.has_eagle_alt != 1 || h_bmeta.total_nodes != 16) {
        std::printf("  [FAIL] build meta mismatch: B_main=%d n_forks=%d eagle=%d total=%d\n",
                    h_bmeta.B_main, h_bmeta.n_forks, h_bmeta.has_eagle_alt, h_bmeta.total_nodes);
        ok = false;
    }
    // Expected leaves: [12]=40 (par 0), [13]=60 (par 0, eagle), [14]=41 (par 1), [15]=42 (par 2)
    if (h_verify[0] != 3 || h_verify[1] != 10 || h_verify[11] != 20 ||
        h_verify[12] != 40 || h_verify[13] != 60 || h_verify[14] != 41 || h_verify[15] != 42) {
        std::printf("  [FAIL] verify_toks mismatch: [0]=%d [1]=%d [12]=%d [13]=%d [14]=%d [15]=%d\n",
                    h_verify[0], h_verify[1], h_verify[12], h_verify[13], h_verify[14], h_verify[15]);
        ok = false;
    }
    // Check ancestor masks for all 16 nodes
    const uint16_t exp_anc_12 = static_cast<uint16_t>((1u << 0) | (1u << 12));
    const uint16_t exp_anc_13 = static_cast<uint16_t>((1u << 0) | (1u << 13));
    const uint16_t exp_anc_14 = static_cast<uint16_t>((1u << 0) | (1u << 1) | (1u << 14));
    const uint16_t exp_anc_15 = static_cast<uint16_t>((1u << 0) | (1u << 1) | (1u << 2) | (1u << 15));
    if (h_anc[12] != exp_anc_12 || h_anc[13] != exp_anc_13 || h_anc[14] != exp_anc_14 || h_anc[15] != exp_anc_15) {
        std::printf("  [FAIL] anc_masks_16 mismatch: [12]=0x%04x [13]=0x%04x [14]=0x%04x [15]=0x%04x\n",
                    h_anc[12], h_anc[13], h_anc[14], h_anc[15]);
        ok = false;
    }
    // Verify 64-bit GDP branch-slot LUT handles T=16 (including node 15!) with <= 3 branch points ({0,1,2})
    uint64_t lut64 = 0ULL;
    const int n_br = detail_v10::build_tree_branch_lut64(16, h_pp, lut64);
    if (n_br != 3) {
        std::printf("  [FAIL] build_tree_branch_lut64(16, 0x%016llx) returned %d (expected 3)\n",
                    static_cast<unsigned long long>(h_pp), n_br);
        ok = false;
    }
    // Verify nibble 15 of packed_parents is parent(15) == 2
    if (((h_pp >> 60) & 0xFULL) != 2ULL || h_par[15] != 2) {
        std::printf("  [FAIL] node 15 parent mismatch: nibble15=%llu par[15]=%d\n",
                    static_cast<unsigned long long>((h_pp >> 60) & 0xFULL), static_cast<int>(h_par[15]));
        ok = false;
    }

    // Case 2: High-confidence threshold (margin_thresh=0.1, prob_thresh=0.1, no eagle) -> pure linear chain!
    launch_dflash_build_tree_v11(
        d_anchor, d_out_toks, d_slot_meta, nullptr,
        d_verify, d_packed_parents, d_anc_masks_16, d_node_parents, d_build_meta,
        B, 0.1f, 0.1f, 3, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_bmeta, d_build_meta, sizeof(DFlashTreeBuildMeta), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_pp, d_packed_parents, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (h_bmeta.B_main != 16 || h_bmeta.n_forks != 0 || h_pp != 0ULL) {
        std::printf("  [FAIL] high-confidence chain fallback failed: B_main=%d n_forks=%d pp=0x%llx\n",
                    h_bmeta.B_main, h_bmeta.n_forks, static_cast<unsigned long long>(h_pp));
        ok = false;
    }

    std::printf("  16-node tree builder + EAGLE-3 d0 alt-arm + lut64(n_br=%d) + chain fallback: %s\n",
                n_br, ok ? "[PASS]" : "[FAIL]");

    cudaFree(d_unary); cudaFree(d_probs); cudaFree(d_cands); cudaFree(d_out_toks);
    cudaFree(d_anchor); cudaFree(d_eagle_d0); cudaFree(d_verify);
    cudaFree(d_hsel); cudaFree(d_pred_cb); cudaFree(d_succ_cb);
    cudaFree(d_slot_meta); cudaFree(d_build_meta);
    cudaFree(d_packed_parents); cudaFree(d_anc_masks_16); cudaFree(d_node_parents);
    return ok;
}

// ============================================================================
// TEST 1B: 16-Node `uint16_t` DSA Ancestor Masks & Winning-Path KV Compaction
// ============================================================================
static bool run_test_tree16_dsa_and_compaction() {
    std::printf("\n========================================================================\n");
    std::printf("[TEST 1B] 16-Node DSA `uint16_t` Ancestor Masks & Winning-Path Compaction\n");
    std::printf("========================================================================\n");

    constexpr int T = 16;
    constexpr int TOPK = 2048;
    constexpr int D = 128;

    // 16-node tree: 0->1->...->11, 0->12, 0->13, 1->14, 2->15
    uint16_t h_anc[16] = {};
    for (int i = 0; i < 12; ++i) h_anc[i] = static_cast<uint16_t>((1u << (i + 1)) - 1u);
    h_anc[12] = static_cast<uint16_t>(h_anc[0] | (1u << 12));
    h_anc[13] = static_cast<uint16_t>(h_anc[0] | (1u << 13));
    h_anc[14] = static_cast<uint16_t>(h_anc[1] | (1u << 14));
    h_anc[15] = static_cast<uint16_t>(h_anc[2] | (1u << 15));

    bool ok = true;
    const int test_pos_starts[2] = {100, 4096};
    for (int tc = 0; tc < 2; ++tc) {
        const int pos_start = test_pos_starts[tc];
        const int total_tok = pos_start + T;
        const int stride = (total_tok + 15) & ~15;

        std::mt19937 rng(202611u + static_cast<uint32_t>(tc));
        std::normal_distribution<float> n01(0.0f, 1.0f);

        std::vector<uint8_t> h_q(T * 4 * D);
        std::vector<float>   h_w(T * 4);
        std::vector<uint8_t> h_k(static_cast<size_t>(total_tok) * D);
        std::vector<float>   h_ks(total_tok);

        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 4; ++h) {
                h_w[t * 4 + h] = (h == 2) ? -0.35f : (0.7f + 0.15f * h);
                for (int d = 0; d < D; ++d) {
                    __nv_fp8_e4m3 qv(fminf(fmaxf(n01(rng), -16.0f), 16.0f));
                    h_q[(t * 4 + h) * D + d] = qv.__x;
                }
            }
        }
        for (int s = 0; s < total_tok; ++s) {
            h_ks[s] = (s >= pos_start) ? 10.0f : 0.25f; // make tree nodes high-scoring so masking errors stand out!
            for (int d = 0; d < D; ++d) {
                __nv_fp8_e4m3 kv(fminf(fmaxf(n01(rng), -16.0f), 16.0f));
                h_k[static_cast<size_t>(s) * D + d] = kv.__x;
            }
        }

        uint8_t *d_q = nullptr, *d_k = nullptr;
        float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr;
        int32_t *d_pos = nullptr, *d_topk = nullptr, *d_tlen = nullptr;
        uint16_t* d_anc = nullptr;

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size()));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size()));
        CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(T) * stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk, static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tlen, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_anc, 16 * sizeof(uint16_t)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, &pos_start, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_anc, h_anc, 16 * sizeof(uint16_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(launch_dsa_tree16_mqa_devmask<true>(
            d_q, d_w, d_k, d_ks, d_scores, d_topk, d_tlen,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            d_pos, d_anc, stride, TOPK, T, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_topk(static_cast<size_t>(T) * TOPK);
        std::vector<int32_t> h_tlen(T);
        CUDA_CHECK(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tlen.data(), d_tlen, h_tlen.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Verify exact mask invariants, uniqueness, and exact match vs CPU brute-force Top-K on every node t=0..15!
        // Note: `dsa_select_topk_impl` emits `> tau` ascending followed by `== tau` at the tail (permutation-invariant
        // for Sparse-MQA), so we sort each row before comparing against the exact CPU reference.
        for (int t = 0; t < T; ++t) {
            const int pop = __builtin_popcount(h_anc[t]);
            const int exp_len = std::min(TOPK, pos_start + pop);
            if (h_tlen[t] != exp_len) {
                std::printf("  [FAIL] pos_start=%d node %d len=%d expected=%d\n", pos_start, t, h_tlen[t], exp_len);
                ok = false;
            }
            std::vector<int32_t> gpu_row(h_topk.begin() + static_cast<size_t>(t) * TOPK,
                                         h_topk.begin() + static_cast<size_t>(t) * TOPK + h_tlen[t]);
            std::sort(gpu_row.begin(), gpu_row.end());
            for (int i = 0; i < h_tlen[t]; ++i) {
                const int32_t idx = gpu_row[i];
                if (i > 0 && idx <= gpu_row[i - 1]) {
                    std::printf("  [FAIL] pos_start=%d node %d duplicate index %d at %d\n", pos_start, t, idx, i);
                    ok = false;
                    break;
                }
                if (idx < 0 || idx >= total_tok) {
                    std::printf("  [FAIL] pos_start=%d node %d out-of-range idx=%d\n", pos_start, t, idx);
                    ok = false;
                    break;
                }
                if (idx >= pos_start) {
                    const int bit = idx - pos_start;
                    if (bit < 0 || bit >= 16 || (((h_anc[t] >> bit) & 1u) == 0u)) {
                        std::printf("  [FAIL] pos_start=%d node %d leaked forbidden sibling idx=%d (anc=0x%04x)\n",
                                    pos_start, t, idx, h_anc[t]);
                        ok = false;
                        break;
                    }
                }
            }
            if (pos_start + pop <= TOPK) {
                // Every ancestor bit MUST appear!
                int seen = 0;
                for (int i = pos_start; i < h_tlen[t]; ++i) {
                    const int bit = gpu_row[i] - pos_start;
                    seen |= (1 << bit);
                }
                if (seen != static_cast<int>(h_anc[t])) {
                    std::printf("  [FAIL] pos_start=%d node %d dense mask mismatch seen=0x%04x exp=0x%04x\n",
                                pos_start, t, seen, h_anc[t]);
                    ok = false;
                }
            } else {
                // Sparse regime: verify GPU Top-2048 matches exact CPU brute-force scoring (using GPU's score row)!
                std::vector<float> h_srow(stride);
                CUDA_CHECK(cudaMemcpy(h_srow.data(), d_scores + static_cast<size_t>(t) * stride,
                                      static_cast<size_t>(stride) * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<std::pair<uint32_t, int32_t>> cpu_cands;
                cpu_cands.reserve(static_cast<size_t>(pos_start + pop));
                auto f_to_ord = [](float f) -> uint32_t {
                    uint32_t u = 0u;
                    std::memcpy(&u, &f, sizeof(u));
                    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                };
                for (int s = 0; s <= pos_start + t; ++s) {
                    if (s >= pos_start && (((h_anc[t] >> (s - pos_start)) & 1u) == 0u)) continue;
                    cpu_cands.push_back({f_to_ord(h_srow[s]), s});
                }
                std::nth_element(cpu_cands.begin(), cpu_cands.begin() + TOPK, cpu_cands.end(),
                                 [](const auto& a, const auto& b) {
                                     return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                 });
                std::vector<int32_t> cpu_row(TOPK);
                for (int i = 0; i < TOPK; ++i) cpu_row[i] = cpu_cands[i].second;
                std::sort(cpu_row.begin(), cpu_row.end());
                if (cpu_row != gpu_row) {
                    std::printf("  [FAIL] pos_start=%d node %d sparse Top-2048 mismatch vs CPU ref\n", pos_start, t);
                    ok = false;
                }
            }
        }

        cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks);
        cudaFree(d_scores); cudaFree(d_pos); cudaFree(d_topk); cudaFree(d_tlen); cudaFree(d_anc);
    }

    // Test race-free winning-path KV compaction on shuffled paged KV across multiple alt-fork paths!
    {
        constexpr int NUM_PAGES = 4;
        constexpr int POOL_TOKS = NUM_PAGES * 64;
        const int pos_start = 60; // intentionally straddles page boundary 63 -> 64!
        const int32_t h_pt[NUM_PAGES] = {2, 0, 3, 1}; // shuffled physical pages!

        struct PathCase {
            const char* name;
            int n_emit;
            uint64_t packed_path;
            int exp_src[4];
        };
        const PathCase cases[] = {
            {"alt@0 ([0,12])",       2, 0xC0ULL,   {0, 12, -1, -1}},
            {"alt@1 ([0,1,14])",     3, 0xE10ULL,  {0, 1, 14, -1}},
            {"alt@2 ([0,1,2,15])",   4, 0xF210ULL, {0, 1, 2, 15}},
            {"2-hop ([0,12,13])",    3, 0xDC0ULL,  {0, 12, 13, -1}},
        };

        Fp8KvRow528* d_kv = nullptr;
        uint8_t* d_ik = nullptr;
        float* d_is = nullptr;
        int32_t* d_pt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kv, POOL_TOKS * sizeof(Fp8KvRow528)));
        CUDA_CHECK(cudaMalloc(&d_ik, POOL_TOKS * D));
        CUDA_CHECK(cudaMalloc(&d_is, POOL_TOKS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pt, NUM_PAGES * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt, NUM_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (const auto& pc : cases) {
            std::vector<Fp8KvRow528> h_kv(POOL_TOKS);
            std::vector<uint8_t> h_ik(POOL_TOKS * D);
            std::vector<float> h_is(POOL_TOKS);
            for (int log_s = 0; log_s < POOL_TOKS; ++log_s) {
                const int phys = (h_pt[log_s >> 6] << 6) | (log_s & 63);
                std::memset(&h_kv[phys], static_cast<int>((log_s * 17 + 5) & 0xFF), sizeof(Fp8KvRow528));
                std::memset(&h_ik[phys * D], static_cast<int>((log_s * 31 + 3) & 0xFF), D);
                h_is[phys] = static_cast<float>(log_s) + 0.25f;
            }
            CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), POOL_TOKS * sizeof(Fp8KvRow528), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), POOL_TOKS * D, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_is, h_is.data(), POOL_TOKS * sizeof(float), cudaMemcpyHostToDevice));

            launch_dsa_kv_compact_path(true, d_kv, nullptr, nullptr, d_ik, d_is, pos_start, pc.n_emit, pc.packed_path, d_pt, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<Fp8KvRow528> h_kv_out(POOL_TOKS);
            std::vector<uint8_t> h_ik_out(POOL_TOKS * D);
            std::vector<float> h_is_out(POOL_TOKS);
            CUDA_CHECK(cudaMemcpy(h_kv_out.data(), d_kv, POOL_TOKS * sizeof(Fp8KvRow528), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ik_out.data(), d_ik, POOL_TOKS * D, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_is_out.data(), d_is, POOL_TOKS * sizeof(float), cudaMemcpyDeviceToHost));

            for (int i = 0; i < pc.n_emit; ++i) {
                const int dst_log = pos_start + i;
                const int src_log = pos_start + pc.exp_src[i];
                const int dst_phys = (h_pt[dst_log >> 6] << 6) | (dst_log & 63);
                const int src_phys = (h_pt[src_log >> 6] << 6) | (src_log & 63);
                if (std::memcmp(&h_kv_out[dst_phys], &h_kv[src_phys], sizeof(Fp8KvRow528)) != 0 ||
                    std::memcmp(&h_ik_out[dst_phys * D], &h_ik[src_phys * D], D) != 0 ||
                    h_is_out[dst_phys] != h_is[src_phys]) {
                    std::printf("  [FAIL] compact_path %s mismatch at step %d (dst=%d exp_src=%d)\n",
                                pc.name, i, dst_log, src_log);
                    ok = false;
                }
            }
        }
        cudaFree(d_kv); cudaFree(d_ik); cudaFree(d_is); cudaFree(d_pt);
    }

    std::printf("  16-node DSA ancestor masks + page-straddling shuffled-KV path compaction: %s\n",
                ok ? "[PASS]" : "[FAIL]");
    return ok;
}

// ============================================================================
// TEST 2: `d_kv_pos_ptr` DoSA++ (1-Level) + 2-Level Super-Box + DC-Box Midpoint
//         Exact Top-2048 Recall & Skip-Ratio Benchmark (`S=32768`, `S=131072`)
// ============================================================================
static bool run_test_dosa_v11(int seq_len, bool shuffled_pages, bool test_tree16, bool inject_noisy_distractors) {
    std::printf("\n========================================================================\n");
    std::printf("[TEST 2] DoSA++ V11 dpos + 2-Level Super-Box + DC-Box (S=%d, paged=%d, tree16=%d, distract=%d)\n",
                seq_len, int(shuffled_pages), int(test_tree16), int(inject_noisy_distractors));
    std::printf("========================================================================\n");

    constexpr int TOPK = 2048;
    constexpr int D    = 128;
    const int T = test_tree16 ? 16 : 4;
    const int pos_start = seq_len - T;
    const int num_pages = (seq_len + kDosaPageSize - 1) / kDosaPageSize;
    const int num_sb    = (num_pages + kDosaSuperBoxPages - 1) / kDosaSuperBoxPages;
    const int max_cands_stride = std::min(std::max(seq_len, 4096), 131072);

    std::mt19937 rng(42069u + static_cast<uint32_t>(seq_len) + (shuffled_pages ? 7u : 0u));
    std::normal_distribution<float> n01(0.0f, 1.0f);

    std::vector<uint8_t> h_q_fp8(static_cast<size_t>(T) * 4 * D);
    std::vector<float>   h_q_f32(static_cast<size_t>(T) * 4 * D);
    std::vector<float>   h_w_tilde(static_cast<size_t>(T) * 4);
    const float w_base[4] = {1.20f, 0.85f, -0.40f, 0.75f};

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 4; ++h) {
            h_w_tilde[t * 4 + h] = w_base[h];
            float n2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = (t == 0) ? n01(rng) : (h_q_f32[h * D + d] + 0.08f * n01(rng));
                h_q_f32[(t * 4 + h) * D + d] = v;
                n2 += v * v;
            }
            const float inv = 8.0f / std::sqrt(n2);
            for (int d = 0; d < D; ++d) {
                __nv_fp8_e4m3 qv(fminf(fmaxf(h_q_f32[(t * 4 + h) * D + d] * inv, -448.0f), 448.0f));
                h_q_fp8[(t * 4 + h) * D + d] = qv.__x;
                h_q_f32[(t * 4 + h) * D + d] = static_cast<float>(qv);
            }
        }
    }

    // Build topic-clustered super-boxes (1024-token chunks):
    //   - 3 hot super-boxes (48 pages = 3072 hot tokens > 2048!)
    //   - 2 noisy high-variance distractor super-boxes (huge UB, low midpoint -> proves DC-Box midpoint advantage!)
    //   - remaining background super-boxes
    std::vector<int32_t> h_pt(num_pages);
    for (int p = 0; p < num_pages; ++p) h_pt[p] = p;
    if (shuffled_pages) std::shuffle(h_pt.begin(), h_pt.end(), rng);

    std::vector<uint8_t> h_k_fp8(static_cast<size_t>(num_pages) * kDosaPageSize * D, 0u);
    std::vector<float>   h_k_scale(static_cast<size_t>(num_pages) * kDosaPageSize, 1.0f);
    std::vector<float>   sb_center(D);

    for (int sb = 0; sb < num_sb; ++sb) {
        const bool is_hot = (sb == 3 || sb == (num_sb / 2) || sb == num_sb - 1);
        const bool is_noisy_distractor = inject_noisy_distractors && (!is_hot) && (sb == 5 || sb == 11);
        for (int d = 0; d < D; ++d) {
            if (is_hot) {
                sb_center[d] = 0.85f * (h_q_f32[0 * D + d] + 0.70f * h_q_f32[1 * D + d] + 0.60f * h_q_f32[3 * D + d]) * 0.14f
                               + 0.05f * n01(rng);
            } else {
                sb_center[d] = -0.10f * (h_q_f32[0 * D + d] + h_q_f32[1 * D + d]) * 0.05f + 0.12f * n01(rng);
            }
        }
        const int p_lo = sb * kDosaSuperBoxPages;
        const int p_hi = std::min(num_pages, p_lo + kDosaSuperBoxPages);
        for (int p = p_lo; p < p_hi; ++p) {
            const int phys_p = h_pt[p];
            const int s_lo = p * kDosaPageSize;
            const int s_hi = std::min(seq_len, s_lo + kDosaPageSize);
            for (int s = s_lo; s < s_hi; ++s) {
                const int phys_s = phys_p * kDosaPageSize + (s - s_lo);
                float row[D];
                float amax = 0.0f;
                const float jitter = is_noisy_distractor ? 0.45f : 0.04f;
                for (int d = 0; d < D; ++d) {
                    row[d] = sb_center[d] + jitter * n01(rng);
                    amax = std::max(amax, std::fabs(row[d]));
                }
                const float sc = (amax > 1e-6f) ? (amax / 448.0f) : 1.0f;
                h_k_scale[phys_s] = sc;
                const float inv_sc = 1.0f / sc;
                for (int d = 0; d < D; ++d) {
                    __nv_fp8_e4m3 kv(fminf(fmaxf(row[d] * inv_sc, -448.0f), 448.0f));
                    h_k_fp8[static_cast<size_t>(phys_s) * D + d] = kv.__x;
                }
            }
        }
    }

    // Optional 16-node tree mask
    uint16_t h_anc[16] = {};
    for (int i = 0; i < 12; ++i) h_anc[i] = static_cast<uint16_t>((1u << (i + 1)) - 1u);
    h_anc[12] = static_cast<uint16_t>(h_anc[0] | (1u << 12));
    h_anc[13] = static_cast<uint16_t>(h_anc[0] | (1u << 13));
    h_anc[14] = static_cast<uint16_t>(h_anc[1] | (1u << 14));
    h_anc[15] = static_cast<uint16_t>(h_anc[2] | (1u << 15));

    // Device allocations
    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr, *d_ub = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr, *d_ord = nullptr, *d_surv = nullptr;
    uint32_t *d_ck = nullptr;
    int32_t *d_ci = nullptr, *d_ref_topk = nullptr, *d_ref_len = nullptr;
    int32_t *d_dpos_topk = nullptr, *d_dpos_len = nullptr, *d_sb_topk = nullptr, *d_sb_len = nullptr;
    __half2 *d_page_mm = nullptr, *d_sb_mm = nullptr;
    DosaMultiCtaStateV10 *d_state = nullptr;
    DosaStatsV10 *d_stats_1l = nullptr, *d_stats_2l = nullptr;
    uint16_t *d_anc = nullptr;

    const int score_stride = (seq_len + 15) & ~15;
    CUDA_CHECK(cudaMalloc(&d_q, h_q_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_w, h_w_tilde.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_ks, h_k_scale.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(T) * score_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_page_mm, static_cast<size_t>(num_pages) * D * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_sb_mm, static_cast<size_t>(num_sb) * D * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_ub, static_cast<size_t>(T) * num_pages * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ord, static_cast<size_t>(T) * num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_surv, static_cast<size_t>(T) * num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ck, static_cast<size_t>(T) * max_cands_stride * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ci, static_cast<size_t>(T) * max_cands_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_state, T * sizeof(DosaMultiCtaStateV10)));
    CUDA_CHECK(cudaMalloc(&d_stats_1l, T * sizeof(DosaStatsV10)));
    CUDA_CHECK(cudaMalloc(&d_stats_2l, T * sizeof(DosaStatsV10)));
    CUDA_CHECK(cudaMalloc(&d_ref_topk, static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_len, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dpos_topk, static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dpos_len, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sb_topk, static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sb_len, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anc, 16 * sizeof(uint16_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q_fp8.data(), h_q_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w_tilde.data(), h_w_tilde.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks, h_k_scale.data(), h_k_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &pos_start, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_anc, h_anc, 16 * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // Build L1 page bounds + L2 super-box bounds (simulate prefill up to pos_start, then dpos append T!)
    launch_dosa_update_page_bounds_v10(d_k, d_ks, d_page_mm, 0, pos_start, true, d_pt, nullptr);
    launch_dosa_update_superbox_bounds_v11(d_page_mm, d_sb_mm, 0, pos_start, pos_start, d_pt, nullptr);
    launch_dosa_update_page_bounds_v10(d_k, d_ks, d_page_mm, pos_start, T, false, d_pt, nullptr);
    launch_dosa_update_superbox_bounds_dpos_v11(d_page_mm, d_sb_mm, d_pos, T, d_pt, nullptr);

    // 1. Exact Brute-Force Reference (chain or tree16!)
    if (test_tree16) {
        CUDA_CHECK(launch_dsa_tree16_mqa_devmask<true>(
            d_q, d_w, d_k, d_ks, d_scores, d_ref_topk, d_ref_len,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            d_pos, d_anc, score_stride, TOPK, T, d_pt, nullptr));
    } else {
        dsa_indexer_score_dpos_kernel<<<dim3(128, T), 128>>>(
            d_q, d_w, d_k, d_ks, d_scores, d_pos, score_stride, TOPK, T, d_pt);
        dsa_indexer_select_topk_dpos_kernel<<<T, 256>>>(
            d_scores, d_ref_topk, d_ref_len, d_pos, score_stride, TOPK, T);
    }

    // 2. V11 1-Level `d_kv_pos_ptr` DoSA++
    launch_dosa_exact_topk2048_48sm_dpos_v11(
        d_q, d_w, d_k, d_ks, d_page_mm,
        d_ub, d_ord, d_surv, d_ck, d_ci, d_state,
        d_dpos_topk, d_dpos_len,
        0, d_pos, num_pages, max_cands_stride, TOPK, 4096, T,
        d_pt, d_stats_1l, nullptr, test_tree16 ? d_anc : nullptr, nullptr);

    // 3. V11 2-Level Super-Box + DC-Box Midpoint Seeding DoSA++
    launch_dosa_superbox_topk2048_48sm_v11(
        d_q, d_w, d_k, d_ks, d_page_mm, d_sb_mm,
        d_ub, d_ord, d_surv, d_ck, d_ci, d_state,
        d_sb_topk, d_sb_len,
        0, d_pos, num_pages, max_cands_stride, TOPK, 4096, T,
        d_pt, d_stats_2l, nullptr, test_tree16 ? d_anc : nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_ref(static_cast<size_t>(T) * TOPK), h_1l(static_cast<size_t>(T) * TOPK), h_2l(static_cast<size_t>(T) * TOPK);
    std::vector<int32_t> h_rlen(T), h_1len(T), h_2len(T);
    std::vector<DosaStatsV10> h_st1(T), h_st2(T);

    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_topk, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_1l.data(),  d_dpos_topk, h_1l.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_2l.data(),  d_sb_topk,   h_2l.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rlen.data(), d_ref_len, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_1len.data(), d_dpos_len, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_2len.data(), d_sb_len, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st1.data(), d_stats_1l, T * sizeof(DosaStatsV10), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st2.data(), d_stats_2l, T * sizeof(DosaStatsV10), cudaMemcpyDeviceToHost));

    bool ok = true;
    int mis_1l = 0, mis_2l = 0;
    double skip_1l_sum = 0.0, skip_2l_sum = 0.0;
    for (int t = 0; t < T; ++t) {
        if (h_1len[t] != h_rlen[t] || h_2len[t] != h_rlen[t]) {
            std::printf("  [FAIL] t=%d len mismatch: ref=%d 1L=%d 2L=%d\n", t, h_rlen[t], h_1len[t], h_2len[t]);
            ok = false;
        }
        const int n = h_rlen[t];
        // Note: `dsa_indexer_select_topk_*` emits `> tau` ascending then `== tau` at tail, while
        // DoSA++ emits all `n` indices strictly ascending -> sort `h_ref` row & assert strict sorting of DoSA++!
        std::sort(h_ref.begin() + static_cast<size_t>(t) * TOPK,
                  h_ref.begin() + static_cast<size_t>(t) * TOPK + n);
        for (int i = 0; i < n; ++i) {
            const int32_t r  = h_ref[static_cast<size_t>(t) * TOPK + i];
            const int32_t v1 = h_1l[static_cast<size_t>(t) * TOPK + i];
            const int32_t v2 = h_2l[static_cast<size_t>(t) * TOPK + i];
            if (i > 0 && (v1 <= h_1l[static_cast<size_t>(t) * TOPK + i - 1] ||
                          v2 <= h_2l[static_cast<size_t>(t) * TOPK + i - 1])) {
                std::printf("  [FAIL] t=%d DoSA++ output not strictly ascending at %d\n", t, i);
                ok = false;
            }
            if (v1 != r) ++mis_1l;
            if (v2 != r) ++mis_2l;
        }
        skip_1l_sum += 100.0 * static_cast<double>(h_st1[t].pruned_pages) / std::max(1, h_st1[t].total_pages);
        skip_2l_sum += 100.0 * static_cast<double>(h_st2[t].pruned_pages) / std::max(1, h_st2[t].total_pages);
    }
    if (mis_1l != 0 || mis_2l != 0) ok = false;

    std::printf("  1-Level dpos DoSA++ : recall=%.4f%% (mismatches=%d) | avg page-skip=%.1f%% (%d/%d pruned @ t=0) %s\n",
                100.0 * (1.0 - static_cast<double>(mis_1l) / std::max(1, T * TOPK)),
                mis_1l, skip_1l_sum / T, h_st1[0].pruned_pages, h_st1[0].total_pages,
                (mis_1l == 0) ? "[PASS]" : "[FAIL]");
    std::printf("  2-Level Super-Box   : recall=%.4f%% (mismatches=%d) | avg page-skip=%.1f%% (%d/%d pruned @ t=0) %s\n",
                100.0 * (1.0 - static_cast<double>(mis_2l) / std::max(1, T * TOPK)),
                mis_2l, skip_2l_sum / T, h_st2[0].pruned_pages, h_st2[0].total_pages,
                (mis_2l == 0) ? "[PASS]" : "[FAIL]");

    // Also verify small-regime bypasses (S=1024 <= topk, S=3072 < dosa_min_seq=4096) inside the SAME kernels!
    if (!test_tree16 && !inject_noisy_distractors && seq_len == 32768) {
        const int small_lens[2] = {1024, 3072};
        for (int si = 0; si < 2; ++si) {
            const int sm_pos = small_lens[si] - T;
            CUDA_CHECK(cudaMemcpy(d_pos, &sm_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            dsa_indexer_score_dpos_kernel<<<dim3(128, T), 128>>>(
                d_q, d_w, d_k, d_ks, d_scores, d_pos, score_stride, TOPK, T, d_pt);
            dsa_indexer_select_topk_dpos_kernel<<<T, 256>>>(
                d_scores, d_ref_topk, d_ref_len, d_pos, score_stride, TOPK, T);
            launch_dosa_superbox_topk2048_48sm_v11(
                d_q, d_w, d_k, d_ks, d_page_mm, d_sb_mm,
                d_ub, d_ord, d_surv, d_ck, d_ci, d_state,
                d_sb_topk, d_sb_len,
                0, d_pos, num_pages, max_cands_stride, TOPK, 4096, T,
                d_pt, nullptr, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_topk, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_2l.data(),  d_sb_topk,  h_2l.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rlen.data(), d_ref_len, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_2len.data(), d_sb_len,  T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            int sm_mis = 0;
            for (int t = 0; t < T; ++t) {
                if (h_2len[t] != h_rlen[t]) ++sm_mis;
                const int n = h_rlen[t];
                std::sort(h_ref.begin() + static_cast<size_t>(t) * TOPK,
                          h_ref.begin() + static_cast<size_t>(t) * TOPK + n);
                for (int i = 0; i < n; ++i) {
                    if (h_2l[static_cast<size_t>(t) * TOPK + i] != h_ref[static_cast<size_t>(t) * TOPK + i]) ++sm_mis;
                }
            }
            if (sm_mis != 0) ok = false;
            std::printf("  Small-regime dpos bypass (S=%d < 4096): mismatches=%d %s\n",
                        small_lens[si], sm_mis, (sm_mis == 0) ? "[PASS]" : "[FAIL]");
        }
    }

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks); cudaFree(d_pt); cudaFree(d_pos);
    cudaFree(d_scores); cudaFree(d_page_mm); cudaFree(d_sb_mm);
    cudaFree(d_ub); cudaFree(d_ord); cudaFree(d_surv);
    cudaFree(d_ck); cudaFree(d_ci); cudaFree(d_state);
    cudaFree(d_stats_1l); cudaFree(d_stats_2l);
    cudaFree(d_ref_topk); cudaFree(d_ref_len);
    cudaFree(d_dpos_topk); cudaFree(d_dpos_len);
    cudaFree(d_sb_topk); cudaFree(d_sb_len);
    cudaFree(d_anc);
    return ok;
}

// ============================================================================
// TEST 3: CUDA 13 Conditional Graph (`step_mtp_dyn_morph_c1` Parity) + Poisoned
//         Scratch + Dynamic `d_packed_anc_masks_8` Flip + Regime Transitions +
//         `launch_dosa_update_page_and_superbox_batch_v11`
// ============================================================================
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
__global__ static void test3_morph_gate_kernel(
    const int32_t* d_mode_in,
    uint64_t*      d_packed_anc_masks,
    cudaGraphConditionalHandle h_m5,
    cudaGraphConditionalHandle h_m7,
    cudaGraphConditionalHandle h_m12) {
    if (threadIdx.x != 0) return;
    const int32_t mode = chonk::kernels::detail_dosa_v11::ld_coh_i32(d_mode_in);
    // mode 0 = Chain-4 (M=5), mode 1 = Tree-5 (M=5), mode 2 = Chain-6 (M=7), mode 3 = Chain-11 (M=12)
    *d_packed_anc_masks = (mode == 1) ? 0x000000110F070301ULL : 0x0000001F0F070301ULL;
    cudaGraphSetConditional(h_m5,  (mode == 0 || mode == 1) ? 1u : 0u);
    cudaGraphSetConditional(h_m7,  (mode == 2) ? 1u : 0u);
    cudaGraphSetConditional(h_m12, (mode == 3) ? 1u : 0u);
}
#endif

static bool run_test_dosa_cond_graph_and_batch_regression() {
    std::printf("\n[TEST 3] CUDA 13 Conditional Graph (`dyn_morph` M=5/7/12) + Poisoned Scratch + Batch Update\n");
    constexpr int D = 128;
    constexpr int TOPK = 2048;
    constexpr int MAX_T = 12;
    constexpr int MAX_SEQ = 8192;
    constexpr int MAX_PAGES = MAX_SEQ / kDosaPageSize; // 128
    constexpr int MAX_SB = (MAX_PAGES + kDosaSuperBoxPages - 1) / kDosaSuperBoxPages; // 8
    constexpr int MAX_CANDS = 16384;

    std::mt19937 rng(0x5A11D05Au);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    std::vector<uint8_t> h_q(static_cast<size_t>(MAX_T) * 4 * D);
    std::vector<float>   h_w(static_cast<size_t>(MAX_T) * 4);
    const float wb[4] = {1.1f, 0.7f, -0.35f, 0.9f};
    for (int t = 0; t < MAX_T; ++t) {
        for (int h = 0; h < 4; ++h) {
            h_w[t * 4 + h] = wb[h];
            for (int d = 0; d < D; ++d) {
                __nv_fp8_e4m3 qv(fminf(fmaxf(n01(rng) * 0.8f, -448.0f), 448.0f));
                h_q[(t * 4 + h) * D + d] = qv.__x;
            }
        }
    }

    // Two slots sharing a physical page pool (2 * MAX_PAGES) with shuffled pages
    std::vector<int32_t> h_pt0(MAX_PAGES);
    std::vector<int32_t> h_pt1(MAX_PAGES);
    for (int p = 0; p < MAX_PAGES; ++p) {
        h_pt0[p] = p;
        h_pt1[p] = MAX_PAGES + p;
    }
    std::shuffle(h_pt0.begin(), h_pt0.end(), rng);
    std::shuffle(h_pt1.begin(), h_pt1.end(), rng);

    const int pool_pages = 2 * MAX_PAGES;
    std::vector<uint8_t> h_k(static_cast<size_t>(pool_pages) * kDosaPageSize * D, 0u);
    std::vector<float>   h_ks(static_cast<size_t>(pool_pages) * kDosaPageSize, 1.0f);
    for (int s = 0; s < pool_pages * kDosaPageSize; ++s) {
        const float sc = 0.05f + 0.01f * static_cast<float>(s % 13);
        h_ks[s] = sc;
        for (int d = 0; d < D; ++d) {
            __nv_fp8_e4m3 kv(fminf(fmaxf(n01(rng) * 1.2f, -448.0f), 448.0f));
            h_k[static_cast<size_t>(s) * D + d] = kv.__x;
        }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr, *d_ub = nullptr;
    int32_t *d_pts = nullptr, *d_pos = nullptr, *d_mode = nullptr;
    int32_t *d_ord = nullptr, *d_surv = nullptr, *d_ci = nullptr;
    uint32_t *d_ck = nullptr;
    uint64_t *d_anc8 = nullptr;
    int32_t *d_ref_topk = nullptr, *d_ref_len = nullptr, *d_out_topk = nullptr, *d_out_len = nullptr;
    __half2 *d_page_mm = nullptr, *d_sb_mm = nullptr, *d_page_mm_ref = nullptr, *d_sb_mm_ref = nullptr;
    DosaMultiCtaStateV10 *d_state = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size()));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size()));
    CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pts, static_cast<size_t>(2) * MAX_PAGES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mode, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anc8, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(MAX_T) * MAX_SEQ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_page_mm, static_cast<size_t>(pool_pages) * D * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_sb_mm, static_cast<size_t>(2) * MAX_SB * D * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_page_mm_ref, static_cast<size_t>(pool_pages) * D * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_sb_mm_ref, static_cast<size_t>(2) * MAX_SB * D * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_ub, static_cast<size_t>(MAX_T) * MAX_PAGES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ord, static_cast<size_t>(MAX_T) * MAX_PAGES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_surv, static_cast<size_t>(MAX_T) * MAX_PAGES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ck, static_cast<size_t>(MAX_T) * MAX_CANDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ci, static_cast<size_t>(MAX_T) * MAX_CANDS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_state, MAX_T * sizeof(DosaMultiCtaStateV10)));
    CUDA_CHECK(cudaMalloc(&d_ref_topk, static_cast<size_t>(MAX_T) * TOPK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_len, MAX_T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_topk, static_cast<size_t>(MAX_T) * TOPK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_len, MAX_T * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pt0.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts + MAX_PAGES, h_pt1.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_page_mm, 0, static_cast<size_t>(pool_pages) * D * sizeof(__half2)));
    CUDA_CHECK(cudaMemset(d_sb_mm, 0, static_cast<size_t>(2) * MAX_SB * D * sizeof(__half2)));
    CUDA_CHECK(cudaMemset(d_page_mm_ref, 0, static_cast<size_t>(pool_pages) * D * sizeof(__half2)));
    CUDA_CHECK(cudaMemset(d_sb_mm_ref, 0, static_cast<size_t>(2) * MAX_SB * D * sizeof(__half2)));

    // 3A. Verify `launch_dosa_update_page_and_superbox_batch_v11` across B=2 slots (with page-boundary straddle!)
    bool ok = true;
    {
        const int32_t h_slots[2] = {0, 1};
        const int32_t h_pos0[2]  = {62, 1022}; // straddles L1 page boundary (slot 0) and L2 super-box boundary (slot 1)!
        const int32_t h_vlen[2]  = {3, 4};
        // Prefill up to h_pos0[b] first on both test & reference
        for (int b = 0; b < 2; ++b) {
            const int32_t* pt_b = d_pts + static_cast<size_t>(b) * MAX_PAGES;
            __half2* sb_b = d_sb_mm + static_cast<size_t>(b) * MAX_SB * D;
            __half2* sb_ref_b = d_sb_mm_ref + static_cast<size_t>(b) * MAX_SB * D;
            launch_dosa_update_page_bounds_v10(d_k, d_ks, d_page_mm, 0, h_pos0[b], true, pt_b, nullptr);
            launch_dosa_update_superbox_bounds_v11(d_page_mm, sb_b, 0, h_pos0[b], h_pos0[b], pt_b, nullptr, MAX_PAGES, MAX_SB);
            launch_dosa_update_page_bounds_v10(d_k, d_ks, d_page_mm_ref, 0, h_pos0[b] + h_vlen[b], true, pt_b, nullptr);
            launch_dosa_update_superbox_bounds_v11(
                d_page_mm_ref, sb_ref_b, 0, h_pos0[b] + h_vlen[b], h_pos0[b] + h_vlen[b], pt_b, nullptr, MAX_PAGES, MAX_SB);
        }
        int32_t *d_bslots = nullptr, *d_bpos = nullptr, *d_bvlen = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bslots, 2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bpos, 2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bvlen, 2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_bslots, h_slots, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bpos, h_pos0, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bvlen, h_vlen, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_dosa_update_page_and_superbox_batch_v11(
            d_k, d_ks, d_page_mm, d_sb_mm, MAX_SB,
            d_bpos, d_bslots, d_pts, MAX_PAGES, 2, 4, d_bvlen, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint32_t> h_sb_got(static_cast<size_t>(2) * MAX_SB * D);
        std::vector<uint32_t> h_sb_ref(static_cast<size_t>(2) * MAX_SB * D);
        CUDA_CHECK(cudaMemcpy(h_sb_got.data(), d_sb_mm, h_sb_got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sb_ref.data(), d_sb_mm_ref, h_sb_ref.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int batch_mis = 0;
        for (size_t i = 0; i < h_sb_got.size(); ++i) {
            if (h_sb_got[i] != h_sb_ref[i]) ++batch_mis;
        }
        if (batch_mis != 0) ok = false;
        std::printf("  Batched L1+L2 bounds update (page & super-box straddle): mismatches=%d %s\n",
                    batch_mis, (batch_mis == 0) ? "[PASS]" : "[FAIL]");
        cudaFree(d_bslots); cudaFree(d_bpos); cudaFree(d_bvlen);
    }

    // 3B. Build full bounds for slot 0 up to MAX_SEQ, then test CUDA 13 Conditional Graph with poisoned scratch!
    launch_dosa_update_page_bounds_v10(d_k, d_ks, d_page_mm, 0, MAX_SEQ, true, d_pts, nullptr);
    launch_dosa_update_superbox_bounds_v11(d_page_mm, d_sb_mm, 0, MAX_SEQ, MAX_SEQ, d_pts, nullptr, MAX_PAGES, MAX_SB);
    CUDA_CHECK(cudaDeviceSynchronize());

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    cudaGraph_t main_g = nullptr;
    CUDA_CHECK(cudaGraphCreate(&main_g, 0));
    cudaGraphConditionalHandle h_m5{}, h_m7{}, h_m12{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_m5,  main_g, 0u, cudaGraphCondAssignDefault));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_m7,  main_g, 0u, cudaGraphCondAssignDefault));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_m12, main_g, 0u, cudaGraphCondAssignDefault));

    cudaGraph_t gate_g = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    test3_morph_gate_kernel<<<1, 1, 0, st>>>(d_mode, d_anc8, h_m5, h_m7, h_m12);
    CUDA_CHECK(cudaStreamEndCapture(st, &gate_g));
    cudaGraphNode_t n_gate = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&n_gate, main_g, nullptr, 0, gate_g));

    auto add_branch = [&](cudaGraphConditionalHandle h_cond, int T_br, bool use_anc8) {
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h_cond;
        p.conditional.type   = cudaGraphCondTypeIf;
        p.conditional.size   = 1;
        cudaGraphNode_t n_br = nullptr;
        CUDA_CHECK(cudaGraphAddNode(&n_br, main_g, &n_gate, nullptr, 1, &p));
        cudaGraph_t g_br = p.conditional.phGraph_out[0];
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g_br, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        launch_dosa_update_superbox_bounds_dpos_v11(
            d_page_mm, d_sb_mm, d_pos, T_br, d_pts, st, MAX_PAGES, MAX_SB);
        launch_dosa_superbox_topk2048_48sm_v11(
            d_q, d_w, d_k, d_ks, d_page_mm, d_sb_mm,
            d_ub, d_ord, d_surv, d_ck, d_ci, d_state,
            d_out_topk, d_out_len,
            0, d_pos, MAX_PAGES, MAX_CANDS, TOPK, 4096, T_br,
            d_pts, nullptr, st, nullptr, use_anc8 ? d_anc8 : nullptr);
        CUDA_CHECK(cudaStreamEndCapture(st, &g_br));
    };
    add_branch(h_m5,  5,  true);
    add_branch(h_m7,  7,  false);
    add_branch(h_m12, 12, false);

    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&gexec, main_g, nullptr, nullptr, 0));
    cudaGraphDestroy(gate_g);
    cudaGraphDestroy(main_g);

    struct StepCase { int pos_start; int mode; int T; };
    const StepCase cases[] = {
        {1,    1, 5},  // Regime A (prewarm_batch_graphs, Tree-5)
        {50,   1, 5},  // Regime A (decode, Tree-5)
        {50,   0, 5},  // Regime A (dynamic flip to Chain-4 in SAME graph!)
        {50,   2, 7},  // Regime A (Chain-6 M=7)
        {50,   3, 12}, // Regime A (Chain-11 M=12)
        {3060, 1, 5},  // Regime B (2048 < valid_cnt < 4096, Tree-5)
        {8180, 1, 5},  // Regime C (valid_cnt >= 4096, Super-Box Tree-5)
        {8180, 3, 12}, // Regime C (valid_cnt >= 4096, Super-Box Chain-11)
        {50,   1, 5},  // Regime C -> Regime A transition!
    };

    int total_mis = 0;
    std::vector<int32_t> h_ref(static_cast<size_t>(MAX_T) * TOPK), h_got(static_cast<size_t>(MAX_T) * TOPK);
    std::vector<int32_t> h_rlen(MAX_T), h_glen(MAX_T);

    for (const auto& tc : cases) {
        // Poison ALL scratch + state with 0xCD before launching conditional graph!
        CUDA_CHECK(cudaMemsetAsync(d_state, 0xCD, MAX_T * sizeof(DosaMultiCtaStateV10), st));
        CUDA_CHECK(cudaMemsetAsync(d_ub,    0xCD, static_cast<size_t>(MAX_T) * MAX_PAGES * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_ord,   0xCD, static_cast<size_t>(MAX_T) * MAX_PAGES * sizeof(int32_t), st));
        CUDA_CHECK(cudaMemsetAsync(d_surv,  0xCD, static_cast<size_t>(MAX_T) * MAX_PAGES * sizeof(int32_t), st));
        CUDA_CHECK(cudaMemsetAsync(d_ck,    0xCD, static_cast<size_t>(MAX_T) * MAX_CANDS * sizeof(uint32_t), st));
        CUDA_CHECK(cudaMemsetAsync(d_ci,    0xCD, static_cast<size_t>(MAX_T) * MAX_CANDS * sizeof(int32_t), st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos,  &tc.pos_start, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_mode, &tc.mode,      sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaGraphLaunch(gexec, st));

        // Exact reference on same stream
        if (tc.mode == 0 || tc.mode == 1) {
            CUDA_CHECK(launch_dsa_tree_mqa_devmask<true>(
                d_q, d_w, d_k, d_ks, d_scores, d_ref_topk, d_ref_len,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                d_pos, d_anc8, MAX_SEQ, TOPK, tc.T, d_pts, st));
        } else {
            dsa_indexer_score_dpos_kernel<<<dim3(128, tc.T), 128, 0, st>>>(
                d_q, d_w, d_k, d_ks, d_scores, d_pos, MAX_SEQ, TOPK, tc.T, d_pts);
            dsa_indexer_select_topk_dpos_kernel<<<tc.T, 256, 0, st>>>(
                d_scores, d_ref_topk, d_ref_len, d_pos, MAX_SEQ, TOPK, tc.T);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_topk, static_cast<size_t>(tc.T) * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_topk, static_cast<size_t>(tc.T) * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rlen.data(), d_ref_len, tc.T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_glen.data(), d_out_len, tc.T * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (int t = 0; t < tc.T; ++t) {
            if (h_glen[t] != h_rlen[t]) {
                ++total_mis;
                continue;
            }
            const int n = h_rlen[t];
            std::sort(h_ref.begin() + static_cast<size_t>(t) * TOPK,
                      h_ref.begin() + static_cast<size_t>(t) * TOPK + n);
            for (int i = 0; i < n; ++i) {
                if (h_got[static_cast<size_t>(t) * TOPK + i] != h_ref[static_cast<size_t>(t) * TOPK + i]) ++total_mis;
            }
        }
    }
    if (total_mis != 0) ok = false;
    std::printf("  CUDA 13 Conditional Graph (9 regime/mode transitions, poisoned scratch): mismatches=%d %s\n",
                total_mis, (total_mis == 0) ? "[PASS]" : "[FAIL]");

    cudaGraphExecDestroy(gexec);
    cudaStreamDestroy(st);
#endif

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks);
    cudaFree(d_pts); cudaFree(d_pos); cudaFree(d_mode); cudaFree(d_anc8);
    cudaFree(d_scores); cudaFree(d_page_mm); cudaFree(d_sb_mm);
    cudaFree(d_page_mm_ref); cudaFree(d_sb_mm_ref);
    cudaFree(d_ub); cudaFree(d_ord); cudaFree(d_surv);
    cudaFree(d_ck); cudaFree(d_ci); cudaFree(d_state);
    cudaFree(d_ref_topk); cudaFree(d_ref_len);
    cudaFree(d_out_topk); cudaFree(d_out_len);
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= run_test_tree_dflash_builder();
    all_ok &= run_test_tree16_dsa_and_compaction();
    all_ok &= run_test_dosa_v11(32768,  /*shuffled_pages=*/true,  /*test_tree16=*/false, /*inject_noisy_distractors=*/false);
    all_ok &= run_test_dosa_v11(32768,  /*shuffled_pages=*/true,  /*test_tree16=*/false, /*inject_noisy_distractors=*/true);
    all_ok &= run_test_dosa_v11(32768,  /*shuffled_pages=*/true,  /*test_tree16=*/true,  /*inject_noisy_distractors=*/false);
    all_ok &= run_test_dosa_v11(131072, /*shuffled_pages=*/false, /*test_tree16=*/false, /*inject_noisy_distractors=*/false);
    all_ok &= run_test_dosa_v11(131072, /*shuffled_pages=*/true,  /*test_tree16=*/false, /*inject_noisy_distractors=*/true);
    all_ok &= run_test_dosa_cond_graph_and_batch_regression();

    std::printf("\n========================================================================\n");
    std::printf("OVERALL V11 TREE-DFLASH2 + DoSA++ SUPER-BOX SUITE: %s\n",
                all_ok ? "ALL TESTS PASSED" : "FAILED");
    std::printf("========================================================================\n");
    return all_ok ? 0 : 1;
}
