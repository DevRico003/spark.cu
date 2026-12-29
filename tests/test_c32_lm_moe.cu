// ============================================================================
// Standalone Verification & Cold-DRAM Microbenchmark for C=32 (M = 17..32):
//   1. Single-read N_TILE=32 W2-g64 LM head (`gemm_w2_g64_lm_head_hmma_mod256_n32_kernel`)
//   2. Think-Guard V_per-aligned chunking (`V_per = 1, 2, 3`) for M > 16 & M > 32
//   3. Single-launch PDL v10 MoE W1 (`launch_moe_w1_mxfp4_v10_m9_16_list`) at T = 17..32
//      with U > 256 unique experts (`uint16_t s_ch_u`, `kMaxW1Unique=512`, `kMaxW1Chunks=544`)
//   4. 1-bit `d_h_nz_mask` W1->W2 handoff into `launch_moe_w2_mlp768_det_v10` at T = 24..32
//
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Build & verify on GB10:
//   make test_c32_lm_moe
//   ./build/test_c32_lm_moe
//   ./build/test_c32_lm_moe --bench
//   compute-sanitizer --tool racecheck ./build/test_c32_lm_moe
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc
//        --ptxas-options=-v tests/test_c32_lm_moe.cu -o build/test_c32_lm_moe
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_misc.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_pdl_gdp_v8.cuh"
#include "kernels_silicon_v10.cuh"
#include "kernels_moe_v10_fast.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(...)                                                       \
    do {                                                                      \
        cudaError_t err__ = (__VA_ARGS__);                                    \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

__global__ void c32_l2_flush_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= (v.x + v.y + v.z + v.w);
    }
    if (acc == 0xDEADBEEFu && idx == 0) *sink = acc;
}

static uint16_t fp16_to_u16(__half x) {
    uint16_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static int fp16_ulp_diff(__half a, __half b) {
    auto to_ordered = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
    };
    return std::abs(to_ordered(fp16_to_u16(a)) - to_ordered(fp16_to_u16(b)));
}

// ============================================================================
// SUITE 1: W2-g64 LM Head N_TILE=32 vs Reference (2x N_TILE=16)
// ============================================================================
static bool verify_w2_n32_case(int M, int V, int K, int num_buckets, bool write_logits, uint32_t seed) {
    constexpr size_t kCanary = 64;
    const int k_groups = K >> 6;
    const size_t row_stride = static_cast<size_t>(num_buckets) * 256u;
    const size_t tmp_elems  = static_cast<size_t>(M) * row_stride;

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_w_bf16(static_cast<size_t>(V) * K);
    std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(M) * K);
    for (auto& v : h_w_bf16) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : h_x_bf16) v = __float2bfloat16_rn(dist(rng));

    __nv_bfloat16 *d_w_bf16 = nullptr, *d_x_bf16 = nullptr;
    uint8_t* d_w_w2 = nullptr;
    __half2* d_sm_g64 = nullptr;
    __half*  d_x_h = nullptr;
    float*   d_x_gsum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_w2,   static_cast<size_t>(V) * (K >> 2)));
    CUDA_CHECK(cudaMalloc(&d_sm_g64, static_cast<size_t>(V) * k_groups * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_x_h,    static_cast<size_t>(M) * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gsum, static_cast<size_t>(M) * k_groups * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Quantize BF16 weights -> W2-g64 and prescale X -> X_h + X_gsum
    const size_t total_groups = static_cast<size_t>(V) * k_groups;
    const unsigned int q_grid = static_cast<unsigned int>((total_groups * 32u + 255u) / 256u);
    quantize_bf16_to_w2_g64_kernel<<<q_grid, 256u>>>(d_w_bf16, d_w_w2, d_sm_g64, V, K);
    bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(static_cast<unsigned int>(k_groups), static_cast<unsigned int>(M)), 32u>>>(
        d_x_bf16, d_x_h, d_x_gsum, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    float   *d_ref_v1 = nullptr, *d_ref_v2 = nullptr, *d_got_v1 = nullptr, *d_got_v2 = nullptr;
    int32_t *d_ref_i1 = nullptr, *d_ref_i2 = nullptr, *d_got_i1 = nullptr, *d_got_i2 = nullptr;
    float   *d_ref_log = nullptr, *d_got_log = nullptr;
    int32_t *d_ref_c64 = nullptr, *d_got_c64 = nullptr;
    int32_t *d_ref_c512 = nullptr, *d_got_c512 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ref_v1, tmp_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_v2, tmp_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_i1, tmp_elems * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_i2, tmp_elems * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_got_v1, (tmp_elems + kCanary) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got_v2, (tmp_elems + kCanary) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got_i1, (tmp_elems + kCanary) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_got_i2, (tmp_elems + kCanary) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_c64,  static_cast<size_t>(M) * 64u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_got_c64,  static_cast<size_t>(M) * 64u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_c512, static_cast<size_t>(M) * 512u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_got_c512, static_cast<size_t>(M) * 512u * sizeof(int32_t)));

    const size_t log_elems = static_cast<size_t>(M) * V;
    if (write_logits) {
        CUDA_CHECK(cudaMalloc(&d_ref_log, log_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_got_log, (log_elems + kCanary) * sizeof(float)));
    }

    // Fill sentinel canaries
    const float   kCanF = -12345.5f;
    const int32_t kCanI = 0x5A5A5A5A;
    std::vector<float>   h_can_f(kCanary, kCanF);
    std::vector<int32_t> h_can_i(kCanary, kCanI);
    CUDA_CHECK(cudaMemcpy(d_got_v1 + tmp_elems, h_can_f.data(), kCanary * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_got_v2 + tmp_elems, h_can_f.data(), kCanary * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_got_i1 + tmp_elems, h_can_i.data(), kCanary * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_got_i2 + tmp_elems, h_can_i.data(), kCanary * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (write_logits) {
        CUDA_CHECK(cudaMemcpy(d_got_log + log_elems, h_can_f.data(), kCanary * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Reference: 2 chunks of <= 16 rows using existing N_TILE=8/16 path
    for (int off = 0; off < M; off += 16) {
        const int chunk = std::min(16, M - off);
        CUDA_CHECK(launch_gemm_w2_g64_lm_head_hmma_mod256_v10(
            d_w_w2, d_sm_g64,
            d_x_h    + static_cast<size_t>(off) * K,
            d_x_gsum + static_cast<size_t>(off) * k_groups,
            d_ref_v1 + static_cast<size_t>(off) * row_stride,
            d_ref_i1 + static_cast<size_t>(off) * row_stride,
            d_ref_v2 + static_cast<size_t>(off) * row_stride,
            d_ref_i2 + static_cast<size_t>(off) * row_stride,
            chunk, V, K,
            write_logits ? (d_ref_log + static_cast<size_t>(off) * V) : nullptr,
            V, nullptr, num_buckets));
    }

    // Candidate: 1 single pass using N_TILE=32
    CUDA_CHECK(launch_gemm_w2_g64_lm_head_hmma_mod256_v10(
        d_w_w2, d_sm_g64, d_x_h, d_x_gsum,
        d_got_v1, d_got_i1, d_got_v2, d_got_i2,
        M, V, K,
        write_logits ? d_got_log : nullptr,
        V, nullptr, num_buckets));

    // Run Pass-2 Top-64 (greedy) and Top-512 (stochastic) extraction on both
    if (num_buckets == 48) {
        draft_extract_mod256_batch_pass2_nb_kernel<64, 48><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_ref_v1, d_ref_i1, d_ref_v2, d_ref_i2, d_ref_c64, nullptr);
        draft_extract_mod256_batch_pass2_nb_kernel<64, 48><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_got_v1, d_got_i1, d_got_v2, d_got_i2, d_got_c64, nullptr);
        draft_extract_mod256_batch_pass2_nb_kernel<512, 48><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_ref_v1, d_ref_i1, d_ref_v2, d_ref_i2, d_ref_c512, nullptr);
        draft_extract_mod256_batch_pass2_nb_kernel<512, 48><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_got_v1, d_got_i1, d_got_v2, d_got_i2, d_got_c512, nullptr);
    } else {
        draft_extract_mod256_batch_pass2_nb_kernel<64, 32><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_ref_v1, d_ref_i1, d_ref_v2, d_ref_i2, d_ref_c64, nullptr);
        draft_extract_mod256_batch_pass2_nb_kernel<64, 32><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_got_v1, d_got_i1, d_got_v2, d_got_i2, d_got_c64, nullptr);
        draft_extract_mod256_batch_pass2_nb_kernel<512, 32><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_ref_v1, d_ref_i1, d_ref_v2, d_ref_i2, d_ref_c512, nullptr);
        draft_extract_mod256_batch_pass2_nb_kernel<512, 32><<<dim3(1, static_cast<unsigned int>(M)), 256u>>>(
            d_got_v1, d_got_i1, d_got_v2, d_got_i2, d_got_c512, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float>   h_ref_v1(tmp_elems), h_ref_v2(tmp_elems);
    std::vector<float>   h_got_v1(tmp_elems + kCanary), h_got_v2(tmp_elems + kCanary);
    std::vector<int32_t> h_ref_i1(tmp_elems), h_ref_i2(tmp_elems);
    std::vector<int32_t> h_got_i1(tmp_elems + kCanary), h_got_i2(tmp_elems + kCanary);
    std::vector<int32_t> h_ref_c64(static_cast<size_t>(M) * 64u), h_got_c64(static_cast<size_t>(M) * 64u);
    std::vector<int32_t> h_ref_c512(static_cast<size_t>(M) * 512u), h_got_c512(static_cast<size_t>(M) * 512u);

    CUDA_CHECK(cudaMemcpy(h_ref_v1.data(), d_ref_v1, tmp_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_v2.data(), d_ref_v2, tmp_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_i1.data(), d_ref_i1, tmp_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_i2.data(), d_ref_i2, tmp_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_v1.data(), d_got_v1, (tmp_elems + kCanary) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_v2.data(), d_got_v2, (tmp_elems + kCanary) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_i1.data(), d_got_i1, (tmp_elems + kCanary) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_i2.data(), d_got_i2, (tmp_elems + kCanary) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_c64.data(),  d_ref_c64,  h_ref_c64.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_c64.data(),  d_got_c64,  h_got_c64.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_c512.data(), d_ref_c512, h_ref_c512.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_c512.data(), d_got_c512, h_got_c512.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int v_mismatch = 0, i_mismatch = 0, c64_mismatch = 0, c512_mismatch = 0, log_mismatch = 0;
    bool canary_ok = true;
    for (size_t idx = 0; idx < tmp_elems; ++idx) {
        if (std::memcmp(&h_ref_v1[idx], &h_got_v1[idx], sizeof(float)) != 0 ||
            std::memcmp(&h_ref_v2[idx], &h_got_v2[idx], sizeof(float)) != 0) {
            ++v_mismatch;
        }
        if (h_ref_i1[idx] != h_got_i1[idx] || h_ref_i2[idx] != h_got_i2[idx]) {
            ++i_mismatch;
        }
    }
    for (size_t idx = 0; idx < h_ref_c64.size(); ++idx) {
        if (h_ref_c64[idx] != h_got_c64[idx]) ++c64_mismatch;
    }
    for (size_t idx = 0; idx < h_ref_c512.size(); ++idx) {
        if (h_ref_c512[idx] != h_got_c512[idx]) ++c512_mismatch;
    }
    for (size_t c = 0; c < kCanary; ++c) {
        if (h_got_v1[tmp_elems + c] != kCanF || h_got_v2[tmp_elems + c] != kCanF ||
            h_got_i1[tmp_elems + c] != kCanI || h_got_i2[tmp_elems + c] != kCanI) {
            canary_ok = false;
        }
    }

    if (write_logits) {
        std::vector<float> h_ref_log(log_elems), h_got_log(log_elems + kCanary);
        CUDA_CHECK(cudaMemcpy(h_ref_log.data(), d_ref_log, log_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_log.data(), d_got_log, (log_elems + kCanary) * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t idx = 0; idx < log_elems; ++idx) {
            if (std::memcmp(&h_ref_log[idx], &h_got_log[idx], sizeof(float)) != 0) ++log_mismatch;
        }
        for (size_t c = 0; c < kCanary; ++c) {
            if (h_got_log[log_elems + c] != kCanF) canary_ok = false;
        }
    }

    const bool ok = (v_mismatch == 0 && i_mismatch == 0 && c64_mismatch == 0 &&
                     c512_mismatch == 0 && log_mismatch == 0 && canary_ok);
    std::printf("  [W2-N32] M=%2d V=%5d K=%4d NB=%2d wlog=%d : v_err=%d i_err=%d c64=%d c512=%d log=%d canary=%s -> %s\n",
                M, V, K, num_buckets, write_logits ? 1 : 0,
                v_mismatch, i_mismatch, c64_mismatch, c512_mismatch, log_mismatch,
                canary_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_w_bf16));
    CUDA_CHECK(cudaFree(d_x_bf16));
    CUDA_CHECK(cudaFree(d_w_w2));
    CUDA_CHECK(cudaFree(d_sm_g64));
    CUDA_CHECK(cudaFree(d_x_h));
    CUDA_CHECK(cudaFree(d_x_gsum));
    CUDA_CHECK(cudaFree(d_ref_v1));
    CUDA_CHECK(cudaFree(d_ref_v2));
    CUDA_CHECK(cudaFree(d_ref_i1));
    CUDA_CHECK(cudaFree(d_ref_i2));
    CUDA_CHECK(cudaFree(d_got_v1));
    CUDA_CHECK(cudaFree(d_got_v2));
    CUDA_CHECK(cudaFree(d_got_i1));
    CUDA_CHECK(cudaFree(d_got_i2));
    CUDA_CHECK(cudaFree(d_ref_c64));
    CUDA_CHECK(cudaFree(d_got_c64));
    CUDA_CHECK(cudaFree(d_ref_c512));
    CUDA_CHECK(cudaFree(d_got_c512));
    if (write_logits) {
        CUDA_CHECK(cudaFree(d_ref_log));
        CUDA_CHECK(cudaFree(d_got_log));
    }
    return ok;
}

static bool run_suite1_w2_n32() {
    std::printf("\n=== SUITE 1: W2-g64 LM Head N_TILE=32 Bit-Exact Parity ===\n");
    bool ok = true;
    // Production K=3072 across all requested M values + multi-iter V=25000 + NB=48
    ok &= verify_w2_n32_case(17, 25000, 3072, 48, false, 101u);
    ok &= verify_w2_n32_case(21, 25000, 3072, 48, false, 102u);
    ok &= verify_w2_n32_case(24, 25000, 3072, 48, false, 103u);
    ok &= verify_w2_n32_case(31, 25000, 3072, 48, false, 104u);
    ok &= verify_w2_n32_case(32, 25000, 3072, 48, false, 105u);
    // WRITE_LOGITS=true + NB=32 + all k_groups%4 remainders (1, 2, 3, 4) + odd V=513
    ok &= verify_w2_n32_case(17,   513,   64, 48, true,  201u);
    ok &= verify_w2_n32_case(21,  9000,  128, 32, true,  202u);
    ok &= verify_w2_n32_case(24, 13000,  192, 48, true,  203u);
    ok &= verify_w2_n32_case(31, 17000,  256, 32, true,  204u);
    ok &= verify_w2_n32_case(32,  1025, 3072, 48, true,  205u);
    return ok;
}

// ============================================================================
// SUITE 2: Think-Guard Bias Chunking Alignment (V_per = 1, 2, 3)
// ============================================================================
static bool run_suite2_think_guard_bias() {
    std::printf("\n=== SUITE 2: Think-Guard Bias Chunking Alignment (V_per = 1, 2, 3) ===\n");
    constexpr int V = 262144;
    constexpr int K_RESCORE = 64;

    struct Case { int B; int V_per; };
    const Case cases[] = {
        {17, 1}, {21, 1}, {24, 1}, {31, 1}, {32, 1}, {36, 1},
        {9,  2}, {12, 2}, {16, 2}, {18, 2},
        {7,  3}, {8,  3}, {10, 3}, {12, 3},
    };

    bool ok = true;
    std::mt19937 rng(20261228u);
    for (const auto& tc : cases) {
        const int B = tc.B;
        const int vper = tc.V_per;
        const int M = B * vper;

        std::vector<int32_t> h_cands(static_cast<size_t>(M) * K_RESCORE);
        std::vector<int32_t> h_bias_tok(B);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K_RESCORE; ++k) {
                h_cands[static_cast<size_t>(m) * K_RESCORE + k] = (m * 73 + k * 19) % 10000;
            }
        }
        for (int b = 0; b < B; ++b) {
            // Mix of active distinct bias tokens (>10000 so guaranteed inserted into slot 63) and -1 skips
            h_bias_tok[b] = (b % 5 == 0) ? -1 : (50000 + b * 137 + static_cast<int>(rng() % 100u));
        }

        int32_t *d_ref = nullptr, *d_got = nullptr, *d_bt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref, h_cands.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_got, h_cands.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bt,  static_cast<size_t>(B) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_ref, h_cands.data(), h_cands.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_got, h_cands.data(), h_cands.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt,  h_bias_tok.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Reference: single-pass full-M call
        launch_ensure_bias_tok_in_cands_k64(d_ref, d_bt, M, V, K_RESCORE, vper, nullptr);

        // Candidate: exact emit_fast_trunk_lm_head_on_stream chunking rule (v11 row_off convention)
        const int max_chunk = (vper > 1 && vper <= 32 && (32 % vper) != 0) ? ((32 / vper) * vper) : 32;
        for (int off = 0; off < M; off += max_chunk) {
            const int chunk = std::min(max_chunk, M - off);
            launch_ensure_bias_tok_in_cands_k64(
                d_got + static_cast<size_t>(off) * K_RESCORE,
                d_bt,
                chunk, V, K_RESCORE, vper, nullptr, off);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_ref(h_cands.size()), h_got(h_cands.size());
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        const bool eq = (h_ref == h_got);
        std::printf("  [BIAS] B=%2d V_per=%d M=%2d max_chunk=%2d -> %s\n",
                    B, vper, M, max_chunk, eq ? "PASS" : "FAIL");
        ok &= eq;

        CUDA_CHECK(cudaFree(d_ref));
        CUDA_CHECK(cudaFree(d_got));
        CUDA_CHECK(cudaFree(d_bt));
    }
    return ok;
}

// ============================================================================
// SUITE 3: v10 MoE W1 (`launch_moe_w1_mxfp4_v10_m9_16_list`) at T = 17..32
//          with U > 256 (tests uint16_t s_ch_u & kMaxW1Unique=512 / kMaxW1Chunks=544!)
// ============================================================================
static bool verify_moe_w1_t32_case(int T, bool adversarial_high_u, bool use_alive_mask, uint32_t seed, int top_k = 10) {
    constexpr int E_LOGICAL = 512;
    constexpr int E_PHYS    = 8;     // 8 distinct physical experts -> 12 MiB VRAM total!
    constexpr int N_MID     = 4096;
    constexpr int K_LAT     = 768;
    constexpr int KG        = N_MID / 32; // 128
    constexpr int K_BLOCKS  = K_LAT / 32; // 24
    const int TOP_K         = top_k;
    constexpr int MAX_CNT_STRIDE = 64;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> x_dist(0.0f, 0.35f);

    std::vector<uint8_t> h_w1(static_cast<size_t>(E_PHYS) * N_MID * (K_LAT / 2));
    std::vector<uint8_t> h_s1(static_cast<size_t>(E_PHYS) * N_MID * K_BLOCKS);
    for (auto& b : h_w1) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s1) s = static_cast<uint8_t>(118 + (rng() % 5u)); // realistic UE8M0 scales 2^-9..2^-5

    std::vector<__half> h_x(static_cast<size_t>(T) * K_LAT);
    for (auto& x : h_x) x = __float2half_rn(x_dist(rng));

    // Build topk_ids [T, 10] and topk_w [T, 10]
    std::vector<int32_t> h_topk_ids(static_cast<size_t>(T) * TOP_K);
    std::vector<float>   h_topk_w(static_cast<size_t>(T) * TOP_K, 0.1f);
    if (adversarial_high_u) {
        // Assign nearly-unique experts across all T*10 slots so U approaches min(512, T*10)
        // (at T=31/32, U >= 285 > 255 -> strictly exercises uint16_t s_ch_u and kMaxW1Unique=512!),
        // while keeping 2 hot experts with cnt=6 and cnt=11 to ALSO test TC + cnt>8 splitting!
        int next_e = 2;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < TOP_K; ++r) {
                int e;
                if (r == 0 && t < 11) {
                    e = 0; // cnt = 11 -> splits into 8 + 3!
                } else if (r == 1 && t < 6) {
                    e = 1; // cnt = 6 -> TC path!
                } else {
                    e = next_e++;
                    if (e >= E_LOGICAL) e = 2 + (e % (E_LOGICAL - 2));
                }
                h_topk_ids[static_cast<size_t>(t) * TOP_K + r] = e;
            }
        }
    } else {
        // Realistic mixed distribution: mix of cnt=1..4 (SIMT), cnt=5..8 (TC), cnt=9..12 (split TC)
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < TOP_K; ++r) {
                const int e = (r < 2) ? (r * 3 + (t % 3)) : ((t * 17 + r * 31) % 240);
                h_topk_ids[static_cast<size_t>(t) * TOP_K + r] = e;
            }
        }
    }

    // Optional alive mask (some completely dead 32-row groups + some partially alive)
    std::vector<uint32_t> h_alive(static_cast<size_t>(E_LOGICAL) * KG, 0xFFFFFFFFu);
    if (use_alive_mask) {
        for (int e = 0; e < E_LOGICAL; ++e) {
            for (int kg = 0; kg < KG; ++kg) {
                if ((e + kg) % 11 == 0)      h_alive[static_cast<size_t>(e) * KG + kg] = 0u;
                else if ((e + kg) % 7 == 0)  h_alive[static_cast<size_t>(e) * KG + kg] = 0xA55A0FF0u;
            }
        }
    }

    uint8_t *d_w1_slab = nullptr, *d_s1_slab = nullptr;
    const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
    uint32_t *d_alive = nullptr, *d_nz_mask = nullptr;
    __half *d_x = nullptr, *d_h_ref = nullptr, *d_h_got = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr;
    int32_t *d_u_toks = nullptr, *d_u_slots = nullptr;
    float *d_topk_w = nullptr, *d_u_rws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1_slab, h_w1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1_slab, h_s1.size()));
    CUDA_CHECK(cudaMalloc(&d_w1_ptrs, E_LOGICAL * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs, E_LOGICAL * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_x,       h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_ref,   static_cast<size_t>(T * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_got,   static_cast<size_t>(T * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz_mask, static_cast<size_t>(T * TOP_K) * KG * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, h_topk_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   h_topk_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    E_LOGICAL * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    E_LOGICAL * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   static_cast<size_t>(E_LOGICAL) * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  static_cast<size_t>(E_LOGICAL) * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    static_cast<size_t>(E_LOGICAL) * MAX_CNT_STRIDE * sizeof(float)));
    if (use_alive_mask) {
        CUDA_CHECK(cudaMalloc(&d_alive, h_alive.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_alive, h_alive.data(), h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_w1_slab, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_slab, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,       h_x.data(),  h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_w,   h_topk_w.data(),   h_topk_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w1_ptrs(E_LOGICAL), h_s1_ptrs(E_LOGICAL);
    for (int e = 0; e < E_LOGICAL; ++e) {
        const int pe = e % E_PHYS;
        h_w1_ptrs[e] = d_w1_slab + static_cast<size_t>(pe) * N_MID * (K_LAT / 2);
        h_s1_ptrs[e] = d_s1_slab + static_cast<size_t>(pe) * N_MID * K_BLOCKS;
    }
    CUDA_CHECK(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E_LOGICAL * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E_LOGICAL * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    // Build exact dedup list on GPU
    build_moe_dedup_m16_kernel<<<1, 32>>>(
        d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        T, MAX_CNT_STRIDE, TOP_K);

    // Pre-fill outputs with sentinel pattern to catch any dropped expert/slot!
    CUDA_CHECK(cudaMemset(d_h_ref,   0x55, static_cast<size_t>(T * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_h_got,   0xAA, static_cast<size_t>(T * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_nz_mask, 0xFF, static_cast<size_t>(T * TOP_K) * KG * sizeof(uint32_t)));

    // Reference: legacy 2-launch path (m16_light + m16_tc<false>)
    moe_mxfp4_w1_dedup_m16_light_kernel<8, 2, 128><<<384, 128>>>(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_ref, N_MID, K_LAT, nullptr, MAX_CNT_STRIDE, d_alive);
    moe_mxfp4_w1_dedup_m16_tc_kernel<false, 128><<<192, 128>>>(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_ref, N_MID, K_LAT, nullptr, MAX_CNT_STRIDE, d_alive);

    // Candidate: single-launch PDL v10 MoE W1 with d_h_nz_mask emission
    CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_got, N_MID, K_LAT, nullptr, MAX_CNT_STRIDE, d_alive,
        d_nz_mask, 16.0f, /*enable_pdl=*/true, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t h_num_u = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_u, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));

    const size_t total_h = static_cast<size_t>(T * TOP_K) * N_MID;
    std::vector<__half>   h_ref(total_h), h_got(total_h);
    std::vector<uint32_t> h_nz(static_cast<size_t>(T * TOP_K) * KG);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_h_ref,   total_h * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got,   total_h * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nz.data(),  d_nz_mask, h_nz.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    double dot = 0.0, nr = 0.0, ng = 0.0;
    float max_abs = 0.0f;
    int max_ulp_big = 0;
    int nz_err = 0;

    for (int s = 0; s < T * TOP_K; ++s) {
        for (int kg = 0; kg < KG; ++kg) {
            uint32_t expected_mask = 0u;
            for (int b = 0; b < 32; ++b) {
                const size_t idx = static_cast<size_t>(s) * N_MID + (kg << 5) + b;
                const float r = __half2float(h_ref[idx]);
                const float g = __half2float(h_got[idx]);
                dot += static_cast<double>(r) * static_cast<double>(g);
                nr  += static_cast<double>(r) * static_cast<double>(r);
                ng  += static_cast<double>(g) * static_cast<double>(g);
                max_abs = std::max(max_abs, std::fabs(r - g));
                if (std::fabs(r) >= 1e-2f || std::fabs(g) >= 1e-2f) {
                    max_ulp_big = std::max(max_ulp_big, fp16_ulp_diff(h_ref[idx], h_got[idx]));
                }
                if ((fp16_to_u16(h_got[idx]) & 0x7FFFu) != 0u) {
                    expected_mask |= (1u << b);
                }
            }
            if (h_nz[static_cast<size_t>(s) * KG + kg] != expected_mask) {
                ++nz_err;
            }
        }
    }

    const double cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    // Reference runs SIMT FP32 dot while cnt >= 5 uses FP16 Tensor Core MMA (mma.sync.aligned.m16n8k16),
    // which matches test_spec_tree.cu (~5e-4..1e-3 abs after ReLU^2, cos >= 0.999999, exact nz_mask).
    const bool ok = (cos_sim >= 0.999999 && max_abs <= 2e-3f && nz_err == 0);
    std::printf("  [MOE-W1] T=%2d k=%2d U=%3d adv=%d alive=%d : cos=%.8f max_abs=%.6f max_ulp(|v|>=1e-2)=%d nz_err=%d -> %s\n",
                T, TOP_K, h_num_u, adversarial_high_u ? 1 : 0, use_alive_mask ? 1 : 0,
                cos_sim, max_abs, max_ulp_big, nz_err, ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_w1_slab));
    CUDA_CHECK(cudaFree(d_s1_slab));
    CUDA_CHECK(cudaFree(d_w1_ptrs));
    CUDA_CHECK(cudaFree(d_s1_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_h_ref));
    CUDA_CHECK(cudaFree(d_h_got));
    CUDA_CHECK(cudaFree(d_nz_mask));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u));
    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks));
    CUDA_CHECK(cudaFree(d_u_slots));
    CUDA_CHECK(cudaFree(d_u_rws));
    if (d_alive) CUDA_CHECK(cudaFree(d_alive));
    return ok;
}

static bool run_suite3_moe_w1() {
    std::printf("\n=== SUITE 3: v10 MoE W1 T=17..32 Parity & U>256 / k=16 (uint16_t s_ch_u) ===\n");
    bool ok = true;
    ok &= verify_moe_w1_t32_case(17, false, false, 301u, 10);
    ok &= verify_moe_w1_t32_case(21, true,  true,  302u, 10);
    ok &= verify_moe_w1_t32_case(24, true,  false, 303u, 10);
    ok &= verify_moe_w1_t32_case(31, true,  true,  304u, 10); // U > 255!
    ok &= verify_moe_w1_t32_case(32, true,  true,  305u, 10); // U > 255 + cnt=11 split!
    ok &= verify_moe_w1_t32_case(32, false, false, 306u, 10);
    ok &= verify_moe_w1_t32_case(16, true,  true,  307u, 16); // v11 k=16 entropy routing!
    ok &= verify_moe_w1_t32_case(32, true,  true,  308u, 16); // U ~ 497 + 498 chunks <= 544!
    return ok;
}

// ============================================================================
// SUITE 4: v10 MoE W2 Det (`launch_moe_w2_mlp768_det_v10`) with d_h_nz_mask
// ============================================================================
static bool verify_moe_w2_det_nz_mask_case(int T, int E, int N_MID, float relu2_tau, uint32_t seed) {
    constexpr int D_LAT = 768;
    constexpr int TOP_K = 10;
    constexpr int MAX_CNT_STRIDE = 64;
    constexpr float ACT_SCALE = 4.0f;
    const int KG = N_MID / 32;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> act_dist(0.05f, 1.5f);
    std::uniform_real_distribution<float> rw_dist(0.05f, 0.25f);

    std::vector<uint8_t> h_w2_row(static_cast<size_t>(E) * D_LAT * (N_MID / 2));
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E) * D_LAT * KG);
    for (auto& b : h_w2_row) b = static_cast<uint8_t>(byte_dist(rng));
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < D_LAT; ++d) {
            uint8_t* row = &h_s2_row[(static_cast<size_t>(e) * D_LAT + d) * KG];
            const bool make_outlier = ((e * D_LAT + d) % 53 == 0);
            const uint8_t base_e = static_cast<uint8_t>(116 + ((e + d) % 4));
            for (int kg = 0; kg < KG; ++kg) {
                row[kg] = static_cast<uint8_t>(base_e + (make_outlier ? (kg % 7) : (kg % 4)));
            }
        }
    }

    std::vector<int32_t> h_topk_ids(static_cast<size_t>(T) * TOP_K);
    std::vector<float>   h_topk_w(static_cast<size_t>(T) * TOP_K);
    int next_e = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < TOP_K; ++r) {
            int e = (E >= 280) ? (next_e++ % E) : ((t * 3 + r) % E);
            h_topk_ids[static_cast<size_t>(t) * TOP_K + r] = e;
            h_topk_w[static_cast<size_t>(t) * TOP_K + r]   = rw_dist(rng);
        }
    }

    // Build sparse non-negative FP16 h_mid (~82% zeros) + exact 1-bit d_h_nz_mask
    std::vector<__half>   h_mid_h(static_cast<size_t>(T * TOP_K) * N_MID);
    std::vector<uint32_t> h_nz_mask(static_cast<size_t>(T * TOP_K) * KG, 0u);
    for (int s = 0; s < T * TOP_K; ++s) {
        for (int kg = 0; kg < KG; ++kg) {
            uint32_t m = 0u;
            for (int b = 0; b < 32; ++b) {
                const float v = (u01(rng) > 0.82f) ? act_dist(rng) : 0.0f;
                const __half hh = __float2half_rn(v);
                h_mid_h[static_cast<size_t>(s) * N_MID + (kg << 5) + b] = hh;
                if ((fp16_to_u16(hh) & 0x7FFFu) != 0u) m |= (1u << b);
            }
            h_nz_mask[static_cast<size_t>(s) * KG + kg] = m;
        }
    }

    uint8_t *d_w2_slab = nullptr, *d_s2_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w2_slab, h_w2_row.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_raw,  h_s2_row.size()));
    CUDA_CHECK(cudaMemcpy(d_w2_slab, h_w2_row.data(), h_w2_row.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_raw,  h_s2_row.data(), h_s2_row.size(), cudaMemcpyHostToDevice));

    S2ColS2Table s2_tbl{};
    CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
        d_w2_slab, d_s2_raw, E, D_LAT, N_MID, s2_tbl, 4, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_s2_raw));

    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr;
    int32_t *d_u_toks = nullptr, *d_u_slots = nullptr;
    float *d_topk_w = nullptr, *d_u_rws = nullptr, *d_partials = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;
    __half *d_h_mid = nullptr;
    uint32_t *d_nz_mask = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk_ids, h_topk_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   h_topk_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   512 * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  512 * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    512 * MAX_CNT_STRIDE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h_mid,    h_mid_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz_mask,  h_nz_mask.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_partials, moe_w2_mlp768_det_v10_workspace_bytes(T, TOP_K, D_LAT)));
    CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(T) * D_LAT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_got,  static_cast<size_t>(T) * D_LAT * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_w,   h_topk_w.data(),   h_topk_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h_mid,    h_mid_h.data(),    h_mid_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nz_mask,  h_nz_mask.data(),  h_nz_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    build_moe_dedup_m16_kernel<<<1, 32>>>(
        d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        T, MAX_CNT_STRIDE);

    // Reference: d_h_nz_mask = nullptr (Phase 1 __ballot_sync scan)
    CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
        d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
        d_h_mid, d_partials, d_out_ref, T, MAX_CNT_STRIDE, D_LAT, N_MID,
        TOP_K, relu2_tau, ACT_SCALE, true, d_topk_ids, true, nullptr, nullptr));

    // Candidate: d_h_nz_mask passed (1-bit handoff when relu2_tau <= 0, fallback when relu2_tau > 0)
    CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
        d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
        d_h_mid, d_partials, d_out_got, T, MAX_CNT_STRIDE, D_LAT, N_MID,
        TOP_K, relu2_tau, ACT_SCALE, true, d_topk_ids, true, nullptr, d_nz_mask));
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t h_num_u = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_u, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<float> h_ref(static_cast<size_t>(T) * D_LAT), h_got(static_cast<size_t>(T) * D_LAT);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const bool bit_exact = (std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * sizeof(float)) == 0);
    std::printf("  [MOE-W2-DET] T=%2d E=%3d U=%3d N_mid=%4d tau=%.2f : bit_exact=%s -> %s\n",
                T, E, h_num_u, N_MID, relu2_tau, bit_exact ? "YES" : "NO", bit_exact ? "PASS" : "FAIL");

    free_s2_col_s2_table(s2_tbl);
    CUDA_CHECK(cudaFree(d_w2_slab));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u));
    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks));
    CUDA_CHECK(cudaFree(d_u_slots));
    CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_h_mid));
    CUDA_CHECK(cudaFree(d_nz_mask));
    CUDA_CHECK(cudaFree(d_partials));
    CUDA_CHECK(cudaFree(d_out_ref));
    CUDA_CHECK(cudaFree(d_out_got));
    return bit_exact;
}

static bool run_suite4_moe_w2_det() {
    std::printf("\n=== SUITE 4: v10 MoE W2 Det 1-Bit d_h_nz_mask Handoff (Bit-Exact) ===\n");
    bool ok = true;
    ok &= verify_moe_w2_det_nz_mask_case(24,  16, 4096, 0.0f,  401u);
    ok &= verify_moe_w2_det_nz_mask_case(31,  16, 4096, 0.0f,  402u);
    ok &= verify_moe_w2_det_nz_mask_case(32,  16, 4096, 0.0f,  403u);
    ok &= verify_moe_w2_det_nz_mask_case(32,  16, 4096, 0.25f, 404u); // tau > 0 fallback!
    ok &= verify_moe_w2_det_nz_mask_case(32, 320,  512, 0.0f,  405u); // U = 320 > 256!
    return ok;
}

// ============================================================================
// Optional Cold-DRAM A/B Microbenchmark (`--bench`)
// ============================================================================
static void run_cold_dram_bench() {
    std::printf("\n=== COLD-DRAM MICROBENCHMARK (M = 32, GB10 sm_121a) ===\n");

    // 64 MiB L2 flush buffer
    constexpr size_t kFlushBytes = 64ULL * 1024ULL * 1024ULL;
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMemset(d_flush, 0x3C, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    auto flush_l2 = [&]() {
        c32_l2_flush_kernel<<<192, 256>>>(d_flush, kFlushBytes / sizeof(uint4), d_sink);
    };

    // Bench 1: W2-g64 LM Head (V=262144, K=3072, M=32, 252 MB weights!)
    {
        constexpr int V = 262144, K = 3072, M = 32, NB = 48;
        constexpr int k_groups = K >> 6;
        constexpr size_t row_stride = static_cast<size_t>(NB) * 256u;
        uint8_t* d_w = nullptr;
        __half2* d_sm = nullptr;
        __half*  d_x = nullptr;
        float*   d_gs = nullptr;
        float   *d_v1 = nullptr, *d_v2 = nullptr;
        int32_t *d_i1 = nullptr, *d_i2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w,  static_cast<size_t>(V) * (K >> 2)));
        CUDA_CHECK(cudaMalloc(&d_sm, static_cast<size_t>(V) * k_groups * sizeof(__half2)));
        CUDA_CHECK(cudaMalloc(&d_x,  static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_gs, static_cast<size_t>(M) * k_groups * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v1, static_cast<size_t>(M) * row_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v2, static_cast<size_t>(M) * row_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_i1, static_cast<size_t>(M) * row_stride * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_i2, static_cast<size_t>(M) * row_stride * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_w,  0x55, static_cast<size_t>(V) * (K >> 2)));
        CUDA_CHECK(cudaMemset(d_sm, 0x3C, static_cast<size_t>(V) * k_groups * sizeof(__half2)));
        CUDA_CHECK(cudaMemset(d_x,  0x3C, static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_gs, 0x00, static_cast<size_t>(M) * k_groups * sizeof(float)));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));

        auto time_fn = [&](auto fn) -> float {
            for (int w = 0; w < 3; ++w) { flush_l2(); fn(); }
            CUDA_CHECK(cudaDeviceSynchronize());
            float total_ms = 0.0f;
            constexpr int ITERS = 10;
            for (int it = 0; it < ITERS; ++it) {
                flush_l2();
                CUDA_CHECK(cudaEventRecord(e0));
                fn();
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float dt = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
                total_ms += dt;
            }
            return total_ms / ITERS;
        };

        const float ms_old = time_fn([&]() {
            for (int off = 0; off < M; off += 16) {
                CUDA_CHECK(launch_gemm_w2_g64_lm_head_hmma_mod256_v10(
                    d_w, d_sm, d_x + static_cast<size_t>(off) * K, d_gs + static_cast<size_t>(off) * k_groups,
                    d_v1 + static_cast<size_t>(off) * row_stride, d_i1 + static_cast<size_t>(off) * row_stride,
                    d_v2 + static_cast<size_t>(off) * row_stride, d_i2 + static_cast<size_t>(off) * row_stride,
                    16, V, K, nullptr, V, nullptr, NB));
            }
        });
        const float ms_new = time_fn([&]() {
            CUDA_CHECK(launch_gemm_w2_g64_lm_head_hmma_mod256_v10(
                d_w, d_sm, d_x, d_gs, d_v1, d_i1, d_v2, d_i2,
                M, V, K, nullptr, V, nullptr, NB));
        });
        std::printf("  [W2-LM 262K M=32] 2x N_TILE=16: %.3f ms | 1x N_TILE=32: %.3f ms (%.2fx, %+.3f ms)\n",
                    ms_old, ms_new, ms_old / ms_new, ms_new - ms_old);

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_sm));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_gs));
        CUDA_CHECK(cudaFree(d_v1));
        CUDA_CHECK(cudaFree(d_v2));
        CUDA_CHECK(cudaFree(d_i1));
        CUDA_CHECK(cudaFree(d_i2));
    }

    // Bench 2: MoE W1 Cold-DRAM (T=32, E=512, N_mid=4096, K_lat=768, ~240 active experts)
    {
        constexpr int E = 512, N_MID = 4096, K_LAT = 768, KG = N_MID / 32, K_BLK = K_LAT / 32;
        constexpr int T = 32, TOP_K = 10, MAX_CNT_STRIDE = 64;
        uint8_t *d_w1_slab = nullptr, *d_s1_slab = nullptr;
        const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
        __half *d_x = nullptr, *d_h = nullptr;
        uint32_t *d_nz = nullptr;
        int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr;
        int32_t *d_u_toks = nullptr, *d_u_slots = nullptr;
        float *d_topk_w = nullptr, *d_u_rws = nullptr;

        const size_t w1_bytes = static_cast<size_t>(E) * N_MID * (K_LAT / 2);
        const size_t s1_bytes = static_cast<size_t>(E) * N_MID * K_BLK;
        CUDA_CHECK(cudaMalloc(&d_w1_slab, w1_bytes));
        CUDA_CHECK(cudaMalloc(&d_s1_slab, s1_bytes));
        CUDA_CHECK(cudaMemset(d_w1_slab, 0x33, w1_bytes));
        CUDA_CHECK(cudaMemset(d_s1_slab, 120,  s1_bytes));
        CUDA_CHECK(cudaMalloc(&d_w1_ptrs, E * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_ptrs, E * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_x,  static_cast<size_t>(T) * K_LAT * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_h,  static_cast<size_t>(T * TOP_K) * N_MID * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_nz, static_cast<size_t>(T * TOP_K) * KG * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(T) * K_LAT * sizeof(__half)));

        std::vector<const uint8_t*> h_w1_ptrs(E), h_s1_ptrs(E);
        for (int e = 0; e < E; ++e) {
            h_w1_ptrs[e] = d_w1_slab + static_cast<size_t>(e) * N_MID * (K_LAT / 2);
            h_s1_ptrs[e] = d_s1_slab + static_cast<size_t>(e) * N_MID * K_BLK;
        }
        CUDA_CHECK(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

        std::mt19937 rng(777u);
        std::vector<int32_t> h_ids(T * TOP_K);
        std::vector<float>   h_w(T * TOP_K, 0.1f);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < TOP_K; ++r) {
                // Realistic Zipf-like routing: ~20% hit top-24 hot experts, ~80% spread across E=512
                h_ids[t * TOP_K + r] = (r < 2) ? static_cast<int32_t>(rng() % 24u) : static_cast<int32_t>(rng() % static_cast<uint32_t>(E));
            }
        }
        CUDA_CHECK(cudaMalloc(&d_topk_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,   h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_exp,    E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_cnt,    E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_toks,   static_cast<size_t>(E) * MAX_CNT_STRIDE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_slots,  static_cast<size_t>(E) * MAX_CNT_STRIDE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_rws,    static_cast<size_t>(E) * MAX_CNT_STRIDE * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w,   h_w.data(),   h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            T, MAX_CNT_STRIDE);
        int32_t h_u = 0;
        CUDA_CHECK(cudaMemcpy(&h_u, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        auto time_fn = [&](auto fn) -> float {
            for (int w = 0; w < 3; ++w) { flush_l2(); fn(); }
            CUDA_CHECK(cudaDeviceSynchronize());
            float total_ms = 0.0f;
            constexpr int ITERS = 10;
            for (int it = 0; it < ITERS; ++it) {
                flush_l2();
                CUDA_CHECK(cudaEventRecord(e0));
                fn();
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float dt = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
                total_ms += dt;
            }
            return total_ms / ITERS;
        };

        const float ms_old = time_fn([&]() {
            moe_mxfp4_w1_dedup_m16_light_kernel<8, 2, 128><<<384, 128>>>(
                d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_x, d_h, N_MID, K_LAT, nullptr, MAX_CNT_STRIDE, nullptr);
            moe_mxfp4_w1_dedup_m16_tc_kernel<false, 128><<<192, 128>>>(
                d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_x, d_h, N_MID, K_LAT, nullptr, MAX_CNT_STRIDE, nullptr);
        });
        const float ms_new = time_fn([&]() {
            CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
                d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_x, d_h, N_MID, K_LAT, nullptr, MAX_CNT_STRIDE, nullptr,
                d_nz, 16.0f, /*enable_pdl=*/true, nullptr));
        });
        std::printf("  [MOE-W1 T=32 U=%d] legacy light+tc: %.3f ms | v10 single-launch: %.3f ms (%.2fx, %+.3f ms/layer)\n",
                    h_u, ms_old, ms_new, ms_old / ms_new, ms_new - ms_old);

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaFree(d_w1_slab));
        CUDA_CHECK(cudaFree(d_s1_slab));
        CUDA_CHECK(cudaFree(d_w1_ptrs));
        CUDA_CHECK(cudaFree(d_s1_ptrs));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_h));
        CUDA_CHECK(cudaFree(d_nz));
        CUDA_CHECK(cudaFree(d_topk_ids));
        CUDA_CHECK(cudaFree(d_topk_w));
        CUDA_CHECK(cudaFree(d_num_u));
        CUDA_CHECK(cudaFree(d_u_exp));
        CUDA_CHECK(cudaFree(d_u_cnt));
        CUDA_CHECK(cudaFree(d_u_toks));
        CUDA_CHECK(cudaFree(d_u_slots));
        CUDA_CHECK(cudaFree(d_u_rws));
    }

    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_sink));
}

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    const bool s1 = run_suite1_w2_n32();
    const bool s2 = run_suite2_think_guard_bias();
    const bool s3 = run_suite3_moe_w1();
    const bool s4 = run_suite4_moe_w2_det();

    if (do_bench) {
        run_cold_dram_bench();
    }

    const bool all_ok = s1 && s2 && s3 && s4;
    std::printf("\n========================================\n");
    std::printf("SUMMARY: S1(W2-N32)=%s  S2(Bias)=%s  S3(MoE-W1)=%s  S4(MoE-W2-Det)=%s  ALL=%s\n",
                s1 ? "PASS" : "FAIL", s2 ? "PASS" : "FAIL",
                s3 ? "PASS" : "FAIL", s4 ? "PASS" : "FAIL",
                all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
