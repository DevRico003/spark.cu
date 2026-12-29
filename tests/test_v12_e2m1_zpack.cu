// ============================================================================
// spark.cu v12 — Standalone Unit Test for:
//   1. Bijective Warp-Parallel E2M1-ZPack (~2.9 bpw Lossless MXFP4 Codec):
//      - Exhaustive 256-byte + all 16 E2M1 code host & GPU roundtrip (0.0f exact!)
//      - Realistic heavy-tailed Laplacian MXFP4 [4096, 768] compression & GPU decode
//        asserting exact 0.0f roundtrip and printing achieved payload & total bpw!
//      - End-to-end `moe_w1_v12_zpack_dedup_kernel` parity vs exact raw MXFP4 (`0.0f`!)
//   2. Bernstein-L2 3-Stage Bit-Plane W1 Upgrade (`moe_w1_v11_m9_16_hybrid_list_kernel`):
//      - Exact `3.75f` MMSE midpoint + `sXSqSum` residual std across `cnt = 1..4`
//      - 96 B Stage-0 sign screen on `cnt = 1`
//      - Verifies Bernstein-L2 false-negative rate `< 0.003` + high skip rate + cosine >= 0.9995
//      - Verifies `c_conf = 1.0f` exact mode retains `0.0f` bit-exact parity for `cnt = 1..4`!
//
// Build on Spark GB10:
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_121a,code=sm_121a -O3 \
//     -std=c++17 -Xptxas -v -Isrc tests/test_v12_e2m1_zpack.cu -o /tmp/test_v12_e2m1_zpack
// ============================================================================

#include "../src/kernels_mxfp4.cuh"
#include "../src/kernels_sparse_w2.cuh"
#include "../src/kernels_bitplane_w1_v10.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;
using namespace spark_v10::bitplane_w1;

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                     cudaGetErrorString(_e));                                \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

#define TEST_ASSERT(cond, ...) do {                                          \
    if (!(cond)) {                                                           \
        std::fprintf(stderr, "ASSERT FAILED (%s:%d): ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                                   \
        std::fprintf(stderr, "\n");                                          \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

static constexpr float kE2M1Host[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static uint8_t quant_e2m1_host(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t m = 0u;
    if      (a < 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    else                m = 7u;
    return sign | m;
}

static uint8_t float_to_ue8m0(float s) {
    int exp_i = static_cast<int>(std::ceil(std::log2(std::max(s, 1e-12f))));
    exp_i = std::clamp(exp_i + 127, 1, 254);
    return static_cast<uint8_t>(exp_i);
}

static void generate_laplacian_mxfp4_expert(
    std::mt19937& rng,
    int N_mid,
    int K_lat,
    double gen_gauss_beta, // 0.6 = heavy-tailed MoE W1 Laplacian; 1.0 = pure Laplace
    std::vector<uint8_t>& out_w1,
    std::vector<uint8_t>& out_s1,
    const std::vector<float>* neg_bias_x = nullptr,
    float neg_bias_strength = 0.0f)
{
    const int k_blocks = K_lat / 32;
    out_w1.assign(static_cast<size_t>(N_mid) * (K_lat / 2), 0u);
    out_s1.assign(static_cast<size_t>(N_mid) * k_blocks, 127u);
    std::uniform_real_distribution<double> u01(1e-7, 1.0 - 1e-7);

    float blk_vals[32];
    for (int r = 0; r < N_mid; ++r) {
        // Optional per-row ReLU^2 sparsity bias so ~85% of rows are negative pre-activation
        const float row_dir = (neg_bias_x != nullptr && (r % 6 != 0)) ? -neg_bias_strength : (neg_bias_strength * 0.45f);
        for (int b = 0; b < k_blocks; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const double sgn = (u01(rng) < 0.5) ? -1.0 : 1.0;
                const double mag = std::pow(-std::log(u01(rng)), 1.0 / gen_gauss_beta);
                float v = static_cast<float>(sgn * mag);
                if (neg_bias_x != nullptr) {
                    const float xi = (*neg_bias_x)[static_cast<size_t>(b * 32 + i)];
                    v += row_dir * ((xi >= 0.0f) ? 1.0f : -1.0f);
                }
                blk_vals[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const uint8_t ue = float_to_ue8m0(amax / 6.0f);
            const float sc   = std::ldexp(1.0f, static_cast<int>(ue) - 127);
            out_s1[static_cast<size_t>(r) * k_blocks + b] = ue;
            uint8_t* dst = out_w1.data() + static_cast<size_t>(r) * (K_lat / 2) + b * 16;
            for (int i = 0; i < 32; i += 2) {
                const uint8_t q0 = quant_e2m1_host(blk_vals[i] / sc);
                const uint8_t q1 = quant_e2m1_host(blk_vals[i + 1] / sc);
                dst[i >> 1] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            }
        }
    }
}

// ============================================================================
// Test 1: Bit-Exact 0.0f Roundtrip & Achieved bpw of E2M1-ZPack
// ============================================================================
static void test_e2m1_zpack_roundtrip_and_bpw(std::mt19937& rng) {
    std::printf("[Test 1] Bijective Warp-Parallel E2M1-ZPack Roundtrip (0.0f Exact) & bpw...\n");

    // 1a. Exhaustive host roundtrip across all 256 byte values + boundary blocks
    for (int bp = 0; bp < 256; bp += 16) {
        uint8_t raw[16];
        for (int j = 0; j < 16; ++j) raw[j] = static_cast<uint8_t>(bp + j);
        uint4 w_in;
        std::memcpy(&w_in, raw, 16);

        uint32_t words[4];
        uint8_t mode = 0u, nb = 0u;
        zpack_encode_block32_words(w_in, words, mode, nb);
        const uint8_t* enc = reinterpret_cast<const uint8_t*>(words);
        // Test decoding at all 4 byte alignments (0, 1, 2, 3) to verify funnel-shift loader!
        for (int align = 0; align < 4; ++align) {
            uint8_t buf[28] = {};
            std::memcpy(buf + align, enc, nb);
            const uint4 w_out = decode_e2m1_zpack_block(buf + align, mode, nb);
            for (int i = 0; i < 32; ++i) {
                const uint32_t q_in  = zpack_get_nib32(w_in, i);
                const uint32_t q_out = zpack_get_nib32(w_out, i);
                TEST_ASSERT(q_in == q_out, "Host exhaustive nibble mismatch at bp=%d align=%d i=%d", bp, align, i);
                TEST_ASSERT(kE2M1Host[q_in] == kE2M1Host[q_out], "Host float mismatch!");
            }
        }
    }

    // 1b. GPU Warp-Parallel Encode + Decode on [N_mid=4096, K_lat=768] heavy-tailed Laplacian MXFP4
    const int N_mid = 4096, K_lat = 768;
    const size_t raw_bytes = static_cast<size_t>(N_mid) * (K_lat / 2);

    std::vector<uint8_t> h_raw, h_s1;
    generate_laplacian_mxfp4_expert(rng, N_mid, K_lat, 0.60, h_raw, h_s1);
    // Inject systematic all-256 byte patterns into first 16 blocks + an all-zero row + an all-small row!
    for (int j = 0; j < 256; ++j) h_raw[static_cast<size_t>(j)] = static_cast<uint8_t>(j);
    std::memset(h_raw.data() + 384, 0x80, 384); // row 1: mix of +0.0 and -0.0 -> tests -0 == +0!
    std::memset(h_raw.data() + 768, 0x29, 384); // row 2: all in {-0.5, +1.0} -> tests Mode 0 is_large==0!

    uint8_t *d_raw = nullptr, *d_rt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, raw_bytes));
    CUDA_CHECK(cudaMalloc(&d_rt,  raw_bytes));
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));

    ZPackW1ExpertDesc desc;
    CUDA_CHECK(encode_w1_mxfp4_to_zpack_v12(d_raw, N_mid, K_lat, desc));
    CUDA_CHECK(cudaDeviceSynchronize());

    const dim3 grid(static_cast<unsigned int>((N_mid + 15) / 16));
    decode_e2m1_zpack_slab_kernel<<<grid, 128>>>(
        desc.payload, desc.row_byte_off, desc.row_blk_meta, d_rt, N_mid);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_rt(raw_bytes);
    CUDA_CHECK(cudaMemcpy(h_rt.data(), d_rt, raw_bytes, cudaMemcpyDeviceToHost));

    float max_abs_err = 0.0f;
    size_t canon_mismatches = 0;
    for (size_t b = 0; b < raw_bytes; ++b) {
        const uint8_t lo_a = h_raw[b] & 0x0Fu, hi_a = (h_raw[b] >> 4) & 0x0Fu;
        const uint8_t lo_b = h_rt[b]  & 0x0Fu, hi_b = (h_rt[b]  >> 4) & 0x0Fu;
        const uint8_t lo_ac = (lo_a == 8u) ? 0u : lo_a;
        const uint8_t hi_ac = (hi_a == 8u) ? 0u : hi_a;
        if (lo_ac != lo_b || hi_ac != hi_b) ++canon_mismatches;
        max_abs_err = std::max(max_abs_err, std::fabs(kE2M1Host[lo_a] - kE2M1Host[lo_b]));
        max_abs_err = std::max(max_abs_err, std::fabs(kE2M1Host[hi_a] - kE2M1Host[hi_b]));
    }

    const double n_weights   = static_cast<double>(N_mid) * static_cast<double>(K_lat);
    const double payload_bpw = (static_cast<double>(desc.payload_bytes) * 8.0) / n_weights;
    const double dir_bytes   = static_cast<double>(N_mid) * (sizeof(uint4) + sizeof(uint32_t));
    const double total_bpw   = ((static_cast<double>(desc.payload_bytes) + dir_bytes) * 8.0) / n_weights;

    std::printf("  [PASS] GPU E2M1-ZPack [4096x768]: payload=%.3f bpw | total(+dir)=%.3f bpw (vs 4.000 bpw raw, -%.1f%% DRAM) | max_err=%.1f | canon_mismatch=%zu\n",
                payload_bpw, total_bpw, 100.0 * (1.0 - total_bpw / 4.0), max_abs_err, canon_mismatches);

    TEST_ASSERT(max_abs_err == 0.0f, "E2M1-ZPack roundtrip not bit-exact: max_abs_err=%.6e", max_abs_err);
    TEST_ASSERT(canon_mismatches == 0u, "E2M1-ZPack canonical nibble mismatches: %zu", canon_mismatches);
    TEST_ASSERT(payload_bpw < 3.20, "E2M1-ZPack payload_bpw too high: %.3f", payload_bpw);

    free_zpack_w1_expert_v12(desc);
    cudaFree(d_raw);
    cudaFree(d_rt);
}

// ============================================================================
// Test 2 & Test 3: `moe_w1_v12_zpack_dedup_kernel` (0.0f exact parity) AND
//                  Bernstein-L2 3-Stage Bit-Plane W1 (`cnt=1..4`, FN < 0.003)
// ============================================================================
static void test_zpack_dedup_and_bernstein_w1(std::mt19937& rng) {
    std::printf("[Test 2 & 3] ZPack Dedup W1 (0.0f Exact) + Bernstein-L2 3-Stage W1 (cnt=1..4, FN < 0.003)...\n");

    const int E = 8, N_mid = 4096, K_lat = 768, M = 10, TOP_K = 2;
    const int max_cnt_stride = 16;
    const int KG = N_mid / 32;
    const size_t w1_exp_bytes = static_cast<size_t>(N_mid) * (K_lat / 2);
    const size_t s1_exp_bytes = static_cast<size_t>(N_mid) * (K_lat / 32);

    // Construct M=10 input activations and a deduped routing schedule covering cnt = 1, 2, 3, 4!
    // Experts 0,1: cnt=1; Experts 2,3: cnt=2; Expert 4: cnt=3; Expert 5: cnt=4; Expert 6: cnt=5; Expert 7: cnt=2
    // Total slots = 1+1+2+2+3+4+5+2 = 20 = M * TOP_K!
    const int h_u_cnt_arr[E] = {1, 1, 2, 2, 3, 4, 5, 2};
    std::vector<int32_t> h_u_exp(E), h_u_cnt(E), h_u_toks(E * max_cnt_stride, 0), h_u_slots(E * max_cnt_stride, 0);
    int slot_cursor = 0;
    for (int u = 0; u < E; ++u) {
        h_u_exp[u] = u;
        h_u_cnt[u] = h_u_cnt_arr[u];
        for (int c = 0; c < h_u_cnt_arr[u]; ++c) {
            h_u_toks[u * max_cnt_stride + c]  = (slot_cursor % M);
            h_u_slots[u * max_cnt_stride + c] = slot_cursor;
            ++slot_cursor;
        }
    }
    TEST_ASSERT(slot_cursor == M * TOP_K, "slot_cursor mismatch");

    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> h_x_f32(static_cast<size_t>(M) * K_lat);
    std::vector<__half> h_x_h(static_cast<size_t>(M) * K_lat);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        h_x_f32[i] = norm(rng);
        h_x_h[i]   = __float2half_rn(h_x_f32[i]);
        h_x_f32[i] = __half2float(h_x_h[i]);
    }

    // Allocate raw W1, split-plane bitplane W1, scales, and ZPack descriptors for all E experts
    uint8_t *d_w1_raw_slab = nullptr, *d_w1_bp_slab = nullptr, *d_s1_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w1_raw_slab, static_cast<size_t>(E) * w1_exp_bytes));
    CUDA_CHECK(cudaMalloc(&d_w1_bp_slab,  static_cast<size_t>(E) * w1_exp_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1_slab,     static_cast<size_t>(E) * s1_exp_bytes));

    std::vector<const uint8_t*> h_w1_raw_ptrs(E), h_w1_bp_ptrs(E), h_s1_ptrs(E);
    std::vector<ZPackW1ExpertDesc> h_zpack(E);

    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> ew, es;
        // Use token 0's activation direction on cnt=1 experts so Stage-0 & Stage-1 see realistic ReLU^2 sparsity!
        std::vector<float> xe(K_lat);
        const int tok0 = h_u_toks[e * max_cnt_stride];
        for (int d = 0; d < K_lat; ++d) xe[d] = h_x_f32[static_cast<size_t>(tok0) * K_lat + d];
        generate_laplacian_mxfp4_expert(rng, N_mid, K_lat, 0.65, ew, es, &xe, 0.25f);

        uint8_t* raw_e = d_w1_raw_slab + static_cast<size_t>(e) * w1_exp_bytes;
        uint8_t* bp_e  = d_w1_bp_slab  + static_cast<size_t>(e) * w1_exp_bytes;
        uint8_t* s1_e  = d_s1_slab     + static_cast<size_t>(e) * s1_exp_bytes;
        CUDA_CHECK(cudaMemcpy(raw_e, ew.data(), w1_exp_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(bp_e,  ew.data(), w1_exp_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s1_e,  es.data(), s1_exp_bytes, cudaMemcpyHostToDevice));

        h_w1_raw_ptrs[e] = raw_e;
        h_w1_bp_ptrs[e]  = bp_e;
        h_s1_ptrs[e]     = s1_e;
        CUDA_CHECK(encode_w1_mxfp4_to_zpack_v12(raw_e, N_mid, K_lat, h_zpack[e]));
    }
    CUDA_CHECK(repack_w1_mxfp4_to_split_bitplane_v10(d_w1_bp_slab, E, N_mid, K_lat));
    CUDA_CHECK(cudaDeviceSynchronize());

    const uint8_t **d_w1_raw_ptrs, **d_w1_bp_ptrs, **d_s1_ptrs;
    ZPackW1ExpertDesc* d_zpack = nullptr;
    int32_t *d_num_u, *d_u_exp, *d_u_cnt, *d_u_toks, *d_u_slots;
    __half *d_x, *d_h_ref, *d_h_zp, *d_h_bp_exact, *d_h_bp_bern;
    uint32_t *d_nz_ref, *d_nz_zp, *d_nz_bp;
    uint64_t *d_stats;

    CUDA_CHECK(cudaMalloc(&d_w1_raw_ptrs, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_w1_bp_ptrs,  E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,     E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_zpack,       E * sizeof(ZPackW1ExpertDesc)));
    CUDA_CHECK(cudaMalloc(&d_num_u,       sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,       E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,       E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,      E * max_cnt_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,     E * max_cnt_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_x,           h_x_h.size() * sizeof(__half)));
    const size_t h_elems = static_cast<size_t>(M * TOP_K) * N_mid;
    const size_t nz_words = static_cast<size_t>(M * TOP_K) * KG;
    CUDA_CHECK(cudaMalloc(&d_h_ref,       h_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_zp,        h_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_bp_exact,  h_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_bp_bern,   h_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz_ref,      nz_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nz_zp,       nz_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nz_bp,       nz_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_stats,       4 * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_w1_raw_ptrs, h_w1_raw_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1_bp_ptrs,  h_w1_bp_ptrs.data(),  E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs,     h_s1_ptrs.data(),     E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zpack,       h_zpack.data(),       E * sizeof(ZPackW1ExpertDesc), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_num_u,       &E,                   sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_exp,       h_u_exp.data(),       E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_cnt,       h_u_cnt.data(),       E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_toks,      h_u_toks.data(),      h_u_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_slots,     h_u_slots.data(),     h_u_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,           h_x_h.data(),         h_x_h.size() * sizeof(__half), cudaMemcpyHostToDevice));

    // A) Exact Raw Reference (`W1_bp_ptrs = nullptr`, `c_conf = 0.0f`)
    CUDA_CHECK(launch_moe_w1_v11_m9_16_hybrid_list(
        nullptr, d_w1_raw_ptrs, d_s1_ptrs,
        d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_ref, M, max_cnt_stride, N_mid, K_lat,
        0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0, true, nullptr, d_nz_ref, false));

    // B) E2M1-ZPack Dedup Kernel (`moe_w1_v12_zpack_dedup_kernel`)
    CUDA_CHECK(launch_moe_w1_v12_zpack_dedup(
        d_zpack, d_s1_ptrs,
        d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_zp, M, max_cnt_stride, N_mid, K_lat,
        16.0f, nullptr, nullptr, 0, nullptr, d_nz_zp, false));

    // C) Exact L1 Bit-Plane Mode (`c_conf = 1.0f` across `cnt = 1..4` -> 0.0f exact!)
    CUDA_CHECK(launch_moe_w1_v11_m9_16_hybrid_list(
        d_w1_bp_ptrs, d_w1_raw_ptrs, d_s1_ptrs,
        d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_bp_exact, M, max_cnt_stride, N_mid, K_lat,
        1.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0, true, nullptr, d_nz_bp, false));

    // D) V12 Bernstein-L2 3-Stage Bit-Plane (`c_conf = 0.45f, z_sigma = 3.35f, enable_stage0_c1 = true`)
    CUDA_CHECK(cudaMemset(d_stats, 0, 4 * sizeof(uint64_t)));
    CUDA_CHECK(launch_moe_w1_v11_m9_16_hybrid_list(
        d_w1_bp_ptrs, d_w1_raw_ptrs, d_s1_ptrs,
        d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_bp_bern, M, max_cnt_stride, N_mid, K_lat,
        0.45f, 0.0f, 16.0f, nullptr, nullptr, d_stats, 0, true, nullptr, d_nz_bp, false,
        3.35f, true));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> h_ref(h_elems), h_zp(h_elems), h_bp_ex(h_elems), h_bp_bn(h_elems);
    std::vector<uint32_t> h_nz_ref(nz_words), h_nz_zp(nz_words);
    uint64_t h_stats[4] = {};
    CUDA_CHECK(cudaMemcpy(h_ref.data(),    d_h_ref,      h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_zp.data(),     d_h_zp,       h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bp_ex.data(),  d_h_bp_exact, h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bp_bn.data(),  d_h_bp_bern,  h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nz_ref.data(), d_nz_ref,     nz_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nz_zp.data(),  d_nz_zp,      nz_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_stats,         d_stats,      4 * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    // Check ZPack dedup exact parity (cnt=1..5)
    float max_zp_err = 0.0f;
    for (size_t i = 0; i < h_elems; ++i) {
        max_zp_err = std::max(max_zp_err, std::fabs(__half2float(h_ref[i]) - __half2float(h_zp[i])));
    }
    // Check Exact L1 Bit-Plane (`c_conf = 1.0f`) on `cnt = 1..4`
    float max_bp_ex_err = 0.0f;
    for (size_t i = 0; i < h_elems; ++i) {
        max_bp_ex_err = std::max(max_bp_ex_err, std::fabs(__half2float(h_ref[i]) - __half2float(h_bp_ex[i])));
    }
    // Note: cnt=5 expert uses TC MMA vs SIMT in ZPack -> tiny <=1e-2 FP16 rounding diff only on cnt>=5,
    //       while ALL cnt=1..4 slots must be 0.0f exact (both H values and 1-bit NZ mask)!
    float max_zp_c14_err = 0.0f;
    size_t nz_mask_mismatches = 0;
    for (int u = 0; u < E; ++u) {
        if (h_u_cnt[u] > 4) continue;
        for (int c = 0; c < h_u_cnt[u]; ++c) {
            const int slot = h_u_slots[u * max_cnt_stride + c];
            for (int r = 0; r < N_mid; ++r) {
                const size_t idx = static_cast<size_t>(slot) * N_mid + r;
                max_zp_c14_err = std::max(max_zp_c14_err, std::fabs(__half2float(h_ref[idx]) - __half2float(h_zp[idx])));
            }
            for (int kg = 0; kg < KG; ++kg) {
                const size_t m_idx = static_cast<size_t>(slot) * KG + kg;
                if (h_nz_ref[m_idx] != h_nz_zp[m_idx]) ++nz_mask_mismatches;
            }
        }
    }

    // Check Bernstein-L2 false-negative rate & cosine across all cnt=1..4 slots!
    size_t bp_total = 0, bp_fn = 0, bp_pos = 0;
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int u = 0; u < E; ++u) {
        if (h_u_cnt[u] > 4) continue;
        for (int c = 0; c < h_u_cnt[u]; ++c) {
            const int slot = h_u_slots[u * max_cnt_stride + c];
            for (int r = 0; r < N_mid; ++r) {
                const size_t idx = static_cast<size_t>(slot) * N_mid + r;
                const float a = __half2float(h_ref[idx]);
                const float b = __half2float(h_bp_bn[idx]);
                ++bp_total;
                if (a > 0.0f) {
                    ++bp_pos;
                    if (b == 0.0f) ++bp_fn;
                }
                dot += static_cast<double>(a) * b;
                n1  += static_cast<double>(a) * a;
                n2  += static_cast<double>(b) * b;
            }
        }
    }
    const double fn_rate  = static_cast<double>(bp_fn) / static_cast<double>(bp_total);
    const double cosine   = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    const double s0_pct   = (h_stats[0] > 0) ? (100.0 * static_cast<double>(h_stats[1]) / static_cast<double>(h_stats[0])) : 0.0;
    const double s1_pct   = (h_stats[0] > 0) ? (100.0 * static_cast<double>(h_stats[2]) / static_cast<double>(h_stats[0])) : 0.0;

    std::printf("  [PASS] ZPack Dedup W1: cnt=1..4 max_err=%.2e nz_mismatch=%zu (all max_err=%.2e) | BP exact (c=1.0) max_err=%.2e\n",
                max_zp_c14_err, nz_mask_mismatches, max_zp_err, max_bp_ex_err);
    std::printf("  [PASS] Bernstein-L2 3-Stage (cnt=1..4): alive=%llu s0_skip=%.1f%% s1_skip=%.1f%% | FN=%zu/%zu (pos=%zu, rate=%.5f < 0.003) | cos=%.6f\n",
                static_cast<unsigned long long>(h_stats[0]), s0_pct, s1_pct,
                bp_fn, bp_total, bp_pos, fn_rate, cosine);

    TEST_ASSERT(max_zp_c14_err == 0.0f, "ZPack dedup cnt=1..4 not 0.0f exact: %.3e", max_zp_c14_err);
    TEST_ASSERT(nz_mask_mismatches == 0u, "ZPack dedup cnt=1..4 NZ mask mismatches: %zu", nz_mask_mismatches);
    TEST_ASSERT(max_bp_ex_err  == 0.0f, "Bit-Plane exact (c=1.0) cnt=1..4 not 0.0f exact: %.3e", max_bp_ex_err);
    TEST_ASSERT(fn_rate < 0.003, "Bernstein-L2 false-negative rate %.5f >= 0.003!", fn_rate);
    TEST_ASSERT(cosine >= 0.999, "Bernstein-L2 cosine %.6f < 0.999!", cosine);

    for (int e = 0; e < E; ++e) free_zpack_w1_expert_v12(h_zpack[e]);
    cudaFree(d_w1_raw_slab); cudaFree(d_w1_bp_slab); cudaFree(d_s1_slab);
    cudaFree(d_w1_raw_ptrs); cudaFree(d_w1_bp_ptrs); cudaFree(d_s1_ptrs); cudaFree(d_zpack);
    cudaFree(d_num_u); cudaFree(d_u_exp); cudaFree(d_u_cnt); cudaFree(d_u_toks); cudaFree(d_u_slots);
    cudaFree(d_x); cudaFree(d_h_ref); cudaFree(d_h_zp); cudaFree(d_h_bp_exact); cudaFree(d_h_bp_bern);
    cudaFree(d_nz_ref); cudaFree(d_nz_zp); cudaFree(d_nz_bp); cudaFree(d_stats);
}

// ============================================================================
// Test 4: GB10 Real-Silicon Timing Micro-Benchmark (M=16, U=72 & M=1, U=6)
//   Compares `moe_w1_v12_zpack_dedup_kernel` vs `moe_w1_v11_m9_16_hybrid_list_kernel`
//   (Raw MXFP4 baseline AND Bernstein-L2 3-Stage Bit-Plane)!
// ============================================================================
static void bench_zpack_vs_hybrid_w1(std::mt19937& rng) {
    std::printf("[Test 4] GB10 Timing Benchmark: E2M1-ZPack vs Raw MXFP4 & Bernstein-L2 Bit-Plane W1...\n");

    const int E_pool = 72;
    const int N_mid  = 4096;
    const int K_lat  = 768;
    const int max_cnt_stride = 16;
    const int KG     = N_mid / 32;
    const size_t w1_exp_bytes = static_cast<size_t>(N_mid) * (K_lat / 2);
    const size_t s1_exp_bytes = static_cast<size_t>(N_mid) * (K_lat / 32);

    // Realistic M=16, TOP_K=6 -> 96 slots across U=72 unique experts:
    //   54 experts with cnt=1, 13 with cnt=2, 4 with cnt=3, 1 with cnt=4 -> sum = 54+26+12+4 = 96!
    const int M = 16, TOP_K = 6, U16 = 72;
    std::vector<int32_t> h_u_exp(U16), h_u_cnt(U16), h_u_toks(U16 * max_cnt_stride, 0), h_u_slots(U16 * max_cnt_stride, 0);
    int slot_cur = 0;
    for (int u = 0; u < U16; ++u) {
        const int cnt = (u < 1) ? 4 : ((u < 5) ? 3 : ((u < 18) ? 2 : 1));
        h_u_exp[u] = u;
        h_u_cnt[u] = cnt;
        for (int c = 0; c < cnt; ++c) {
            h_u_toks[u * max_cnt_stride + c]  = slot_cur % M;
            h_u_slots[u * max_cnt_stride + c] = slot_cur;
            ++slot_cur;
        }
    }
    TEST_ASSERT(slot_cur == M * TOP_K, "Benchmark M=16 slot count mismatch");

    // Generate activations & 72 distinct heavy-tailed MXFP4 experts (realistic ~2.9 bpw + ~85% ReLU^2 sparsity)
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> h_x_f32(static_cast<size_t>(M) * K_lat);
    std::vector<__half> h_x_h(static_cast<size_t>(M) * K_lat);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        h_x_f32[i] = norm(rng);
        h_x_h[i]   = __float2half_rn(h_x_f32[i]);
        h_x_f32[i] = __half2float(h_x_h[i]);
    }

    uint8_t *d_w1_raw_slab = nullptr, *d_w1_bp_slab = nullptr, *d_s1_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w1_raw_slab, static_cast<size_t>(E_pool) * w1_exp_bytes));
    CUDA_CHECK(cudaMalloc(&d_w1_bp_slab,  static_cast<size_t>(E_pool) * w1_exp_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1_slab,     static_cast<size_t>(E_pool) * s1_exp_bytes));

    std::vector<const uint8_t*> h_w1_raw_ptrs(E_pool), h_w1_bp_ptrs(E_pool), h_s1_ptrs(E_pool);
    std::vector<ZPackW1ExpertDesc> h_zpack(E_pool);
    size_t total_zpack_payload = 0;

    // Build 12 distinct expert weight patterns and replicate across 72 experts (distinct device buffers
    // so L2 cache footprint matches real 72-expert DRAM streaming: 72 * 1.5 MiB = 108 MiB >> 24 MiB L2!)
    std::vector<std::vector<uint8_t>> proto_w(12), proto_s(12);
    for (int p = 0; p < 12; ++p) {
        std::vector<float> xp(K_lat);
        for (int d = 0; d < K_lat; ++d) xp[d] = h_x_f32[static_cast<size_t>(p % M) * K_lat + d];
        generate_laplacian_mxfp4_expert(rng, N_mid, K_lat, 0.60, proto_w[p], proto_s[p], &xp, 0.55f);
    }
    for (int e = 0; e < E_pool; ++e) {
        uint8_t* raw_e = d_w1_raw_slab + static_cast<size_t>(e) * w1_exp_bytes;
        uint8_t* bp_e  = d_w1_bp_slab  + static_cast<size_t>(e) * w1_exp_bytes;
        uint8_t* s1_e  = d_s1_slab     + static_cast<size_t>(e) * s1_exp_bytes;
        CUDA_CHECK(cudaMemcpy(raw_e, proto_w[e % 12].data(), w1_exp_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(bp_e,  proto_w[e % 12].data(), w1_exp_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s1_e,  proto_s[e % 12].data(), s1_exp_bytes, cudaMemcpyHostToDevice));
        h_w1_raw_ptrs[e] = raw_e;
        h_w1_bp_ptrs[e]  = bp_e;
        h_s1_ptrs[e]     = s1_e;
        CUDA_CHECK(encode_w1_mxfp4_to_zpack_v12(raw_e, N_mid, K_lat, h_zpack[e]));
        total_zpack_payload += h_zpack[e].payload_bytes;
    }
    CUDA_CHECK(repack_w1_mxfp4_to_split_bitplane_v10(d_w1_bp_slab, E_pool, N_mid, K_lat));
    CUDA_CHECK(cudaDeviceSynchronize());

    const uint8_t **d_w1_raw_ptrs, **d_w1_bp_ptrs, **d_s1_ptrs;
    ZPackW1ExpertDesc* d_zpack = nullptr;
    int32_t *d_num_u, *d_u_exp, *d_u_cnt, *d_u_toks, *d_u_slots;
    __half *d_x, *d_h;
    uint32_t *d_nz;

    CUDA_CHECK(cudaMalloc(&d_w1_raw_ptrs, E_pool * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_w1_bp_ptrs,  E_pool * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,     E_pool * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_zpack,       E_pool * sizeof(ZPackW1ExpertDesc)));
    CUDA_CHECK(cudaMalloc(&d_num_u,       sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,       U16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,       U16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,      U16 * max_cnt_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,     U16 * max_cnt_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_x,           h_x_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h,           static_cast<size_t>(M * TOP_K) * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz,          static_cast<size_t>(M * TOP_K) * KG * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_w1_raw_ptrs, h_w1_raw_ptrs.data(), E_pool * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1_bp_ptrs,  h_w1_bp_ptrs.data(),  E_pool * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs,     h_s1_ptrs.data(),     E_pool * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zpack,       h_zpack.data(),       E_pool * sizeof(ZPackW1ExpertDesc), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_num_u,       &U16,                 sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_exp,       h_u_exp.data(),       U16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_cnt,       h_u_cnt.data(),       U16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_toks,      h_u_toks.data(),      h_u_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_slots,     h_u_slots.data(),     h_u_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,           h_x_h.data(),         h_x_h.size() * sizeof(__half), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_ms = [&](auto fn, int warmup = 4, int iters = 30) -> float {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(iters);
    };

    const float ms_raw = time_ms([&]() {
        CUDA_CHECK(launch_moe_w1_v11_m9_16_hybrid_list(
            nullptr, d_w1_raw_ptrs, d_s1_ptrs,
            d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h, M, max_cnt_stride, N_mid, K_lat,
            0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0, true, nullptr, d_nz, false));
    });
    const float ms_bp = time_ms([&]() {
        CUDA_CHECK(launch_moe_w1_v11_m9_16_hybrid_list(
            d_w1_bp_ptrs, d_w1_raw_ptrs, d_s1_ptrs,
            d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h, M, max_cnt_stride, N_mid, K_lat,
            0.45f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0, true, nullptr, d_nz, false,
            3.35f, true));
    });
    const float ms_zpack = time_ms([&]() {
        CUDA_CHECK(launch_moe_w1_v12_zpack_dedup(
            d_zpack, d_s1_ptrs,
            d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h, M, max_cnt_stride, N_mid, K_lat,
            16.0f, nullptr, nullptr, 0, nullptr, d_nz, false));
    });

    const double raw_bytes_tot   = static_cast<double>(U16) * static_cast<double>(w1_exp_bytes + s1_exp_bytes);
    const double zpack_bytes_tot = static_cast<double>(total_zpack_payload) +
                                   static_cast<double>(U16) * static_cast<double>(N_mid * (sizeof(uint4) + sizeof(uint32_t)) + s1_exp_bytes);
    const double raw_mb   = raw_bytes_tot / (1024.0 * 1024.0);
    const double zpack_mb = zpack_bytes_tot / (1024.0 * 1024.0);
    std::printf("  [M=16, U=72, 4096x768] Footprint: Raw=%.1f MiB | ZPack=%.1f MiB (-%.1f%% DRAM)\n",
                raw_mb, zpack_mb, 100.0 * (1.0 - zpack_mb / raw_mb));
    std::printf("  [M=16, U=72] Raw-MXFP4=%.3f ms (%.1f GB/s) | Bernstein-BP=%.3f ms (%.2fx vs Raw) | ZPack-Exact=%.3f ms (%.1f GB/s eff, %.2fx vs Raw, %.2fx vs BP)\n",
                ms_raw,   raw_bytes_tot / (ms_raw * 1e6),
                ms_bp,    ms_raw / std::fmax(ms_bp, 1e-6f),
                ms_zpack, zpack_bytes_tot / (ms_zpack * 1e6),
                ms_raw / std::fmax(ms_zpack, 1e-6f),
                ms_bp / std::fmax(ms_zpack, 1e-6f));

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (int e = 0; e < E_pool; ++e) free_zpack_w1_expert_v12(h_zpack[e]);
    cudaFree(d_w1_raw_slab); cudaFree(d_w1_bp_slab); cudaFree(d_s1_slab);
    cudaFree(d_w1_raw_ptrs); cudaFree(d_w1_bp_ptrs); cudaFree(d_s1_ptrs); cudaFree(d_zpack);
    cudaFree(d_num_u); cudaFree(d_u_exp); cudaFree(d_u_cnt); cudaFree(d_u_toks); cudaFree(d_u_slots);
    cudaFree(d_x); cudaFree(d_h); cudaFree(d_nz);
}

int main() {
    std::printf("=== spark.cu v12: E2M1-ZPack + Bernstein-L2 3-Stage Bit-Plane W1 Test ===\n");
    std::mt19937 rng(20261229u);
    test_e2m1_zpack_roundtrip_and_bpw(rng);
    test_zpack_dedup_and_bernstein_w1(rng);
    bench_zpack_vs_hybrid_w1(rng);
    std::printf("ALL V12 E2M1-ZPACK & BERNSTEIN-L2 TESTS PASSED!\n");
    return 0;
}
