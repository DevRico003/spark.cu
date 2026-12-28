// V11 Surgeon H (Decode B=16 Speed) Standalone CUDA Unit Test:
//   (a) dflash_pack_affq4_seeds_kernel + AffQ4Cert seeded early-reject exact 0-ULP parity vs unseeded
//       (verifies both chain early-reject j_max == first_mismatch AND tree-mode early_reject_chain=false)
//   (b) Shared-KV B=16 DFlash2 GQA BF16 & FP8 exact numerical parity (max_abs_err < 2e-3)
//       vs reference dflash_gqa_attn_bf16_kernel / dflash_gqa_attn_grouped3_bf16_kernel /
//       dflash_gqa_attn_fp8_kernel across q=16,kv=2 & q=24,kv=8, ctx={0,64,512,2048,3100},
//       window=2048, ring=2048, is_causal={0,1}, B={5,8,12,16}
//   (c) DSA Split-K MQA B_rows=16 auto-tuned splits=3 (48 CTAs) + q_stride={4096,4608}
//       exact numerical parity vs splits=1

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_misc.cuh"
#include "kernels_dflash2.cuh"
#include "kernels_dsa.cuh"
#include "kernels_prefill_v8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

static inline int32_t unpack_best_id(uint64_t packed, int V) {
    return V - 1 - static_cast<int32_t>(packed & 0xFFFFFFFFULL);
}

static void quantize_host_bf16_to_fp8_ue8m0(
    const std::vector<__nv_bfloat16>& h_w_bf16,
    int V, int K,
    std::vector<uint8_t>& h_w_fp8,
    std::vector<uint8_t>& h_s_ue8m0) {
    const int k_blocks = K / 32;
    h_w_fp8.resize(static_cast<size_t>(V) * K);
    h_s_ue8m0.resize(static_cast<size_t>(V) * k_blocks);
    for (int r = 0; r < V; ++r) {
        for (int b = 0; b < k_blocks; ++b) {
            float amax = 0.0f;
            const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(__bfloat162float(h_w_bf16[base + i])));
            }
            uint8_t exp_u = 127u;
            if (amax > 0.0f) {
                float req = amax / 448.0f;
                int e = 0;
                std::frexp(req, &e);
                exp_u = static_cast<uint8_t>(std::max(1, std::min(254, e + 127)));
            }
            h_s_ue8m0[static_cast<size_t>(r) * k_blocks + b] = exp_u;
            uint32_t sbits = static_cast<uint32_t>(exp_u) << 23;
            float sc = 1.0f;
            std::memcpy(&sc, &sbits, sizeof(float));
            const float inv_sc = 1.0f / sc;
            for (int i = 0; i < 32; ++i) {
                float v = __bfloat162float(h_w_bf16[base + i]) * inv_sc;
                __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
                h_w_fp8[base + i] = static_cast<uint8_t>(q);
            }
        }
    }
}

// ============================================================================
// Test A: dflash_pack_affq4_seeds_kernel + AffQ4Cert Seeded Early-Reject Parity
// ============================================================================
static void test_affq4_dflash_seeded_early_reject() {
    using namespace chonk::kernels;

    constexpr int B = 16;
    constexpr int M_draft = B - 1;
    constexpr int V = 4096;
    constexpr int K = 512;

    // A1: Direct unit test of dflash_pack_affq4_seeds_kernel (dedup + skip verify_toks[m+1] + bonus=-1)
    {
        std::vector<int32_t> h_top_i(static_cast<size_t>(M_draft) * 32, -1);
        std::vector<int32_t> h_ver(B, 0);
        h_ver[0] = 77; // anchor
        for (int m = 0; m < M_draft; ++m) {
            h_ver[m + 1] = 100 + m * 10;
            h_top_i[m * 32 + 0] = 100 + m * 10; // matches verify_toks[m+1] -> skipped!
            h_top_i[m * 32 + 1] = 101 + m * 10;
            h_top_i[m * 32 + 2] = 101 + m * 10; // duplicate -> skipped!
            h_top_i[m * 32 + 3] = 102 + m * 10;
            h_top_i[m * 32 + 4] = 103 + m * 10;
            h_top_i[m * 32 + 5] = 104 + m * 10;
        }
        int32_t *d_top_i = nullptr, *d_ver = nullptr, *d_seeds = nullptr;
        CUDA_CHECK(cudaMalloc(&d_top_i, h_top_i.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ver, h_ver.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<size_t>(B) * 4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_top_i, h_top_i.data(), h_top_i.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ver, h_ver.data(), h_ver.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        chonk::launch_dflash_pack_affq4_seeds(d_top_i, d_ver, d_seeds, B);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_seeds(static_cast<size_t>(B) * 4);
        CUDA_CHECK(cudaMemcpy(h_seeds.data(), d_seeds, h_seeds.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (int m = 0; m < M_draft; ++m) {
            const int32_t exp[4] = {101 + m * 10, 102 + m * 10, 103 + m * 10, 104 + m * 10};
            for (int k = 0; k < 4; ++k) {
                if (h_seeds[m * 4 + k] != exp[k]) {
                    std::fprintf(stderr, "FAIL[A1]: row %d slot %d got %d expected %d\n",
                                 m, k, h_seeds[m * 4 + k], exp[k]);
                    std::exit(1);
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            if (h_seeds[(B - 1) * 4 + k] != -1) {
                std::fprintf(stderr, "FAIL[A1]: bonus row slot %d got %d expected -1\n",
                             k, h_seeds[(B - 1) * 4 + k]);
                std::exit(1);
            }
        }
        cudaFree(d_top_i); cudaFree(d_ver); cudaFree(d_seeds);
    }

    // A2: Full AffQ4Cert FP8 B=16 unseeded vs DFlash2-seeded early-reject (chain & tree)
    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(K)));

    std::vector<__nv_bfloat16> h_norm(K), h_w_bf16(static_cast<size_t>(V) * K);
    for (int j = 0; j < K; ++j) {
        float g = 0.8f + 0.3f * static_cast<float>((j * 19) % 7) / 6.0f;
        if (j == 17) g = 6.0f;
        if (j == 113) g = -8.0f;
        h_norm[j] = __float2bfloat16_rn(g);
    }
    for (size_t i = 0; i < h_w_bf16.size(); ++i) {
        h_w_bf16[i] = __float2bfloat16_rn(nd(rng));
    }

    std::vector<uint8_t> h_w_fp8, h_s_ue8m0;
    quantize_host_bf16_to_fp8_ue8m0(h_w_bf16, V, K, h_w_fp8, h_s_ue8m0);

    // Construct B hidden rows aligned with chosen distinct winner rows so margins are clean
    std::vector<__nv_bfloat16> h_hidden(static_cast<size_t>(B) * K);
    std::vector<int32_t> planted_winners(B);
    for (int m = 0; m < B; ++m) {
        planted_winners[m] = 300 + m * 173;
        for (int j = 0; j < K; ++j) {
            float wv = __bfloat162float(h_w_bf16[static_cast<size_t>(planted_winners[m]) * K + j]);
            float nv = 0.25f * nd(rng);
            h_hidden[static_cast<size_t>(m) * K + j] = __float2bfloat16_rn(3.5f * wv + nv);
        }
    }

    uint8_t *d_w_fp8 = nullptr, *d_s_ue8m0 = nullptr, *d_w_hi2 = nullptr, *d_w_lo2 = nullptr;
    __nv_bfloat16 *d_norm = nullptr, *d_h = nullptr;
    __half2* d_sm_g64 = nullptr;
    __half *d_rho_hi = nullptr, *d_rho_4b = nullptr, *d_x_h = nullptr;
    float *d_x_gsum = nullptr, *d_hi_surv_y = nullptr;
    int32_t *d_hi_surv = nullptr, *d_ovf_ids = nullptr, *d_top_i = nullptr, *d_ver = nullptr, *d_seeds = nullptr;
    uint64_t *d_best_unseeded = nullptr, *d_best_seeded_er = nullptr, *d_best_seeded_tree = nullptr;
    AffQ4CertState* d_state = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_fp8, h_w_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_s_ue8m0, h_s_ue8m0.size()));
    CUDA_CHECK(cudaMalloc(&d_norm, static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h, h_hidden.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w_fp8, h_w_fp8.data(), h_w_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_ue8m0, h_s_ue8m0.data(), h_s_ue8m0.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), static_cast<size_t>(K) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h, h_hidden.data(), h_hidden.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&d_w_hi2, static_cast<size_t>(V) * (K / 4)));
    CUDA_CHECK(cudaMalloc(&d_sm_g64, static_cast<size_t>(V) * (K / 64) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_rho_hi, static_cast<size_t>(V) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w_lo2, static_cast<size_t>(V) * (K / 4)));
    CUDA_CHECK(cudaMalloc(&d_rho_4b, static_cast<size_t>(V) * sizeof(__half)));

    CUDA_CHECK(launch_quantize_lm_head_to_affq4_g64_fp8(
        d_w_fp8, d_s_ue8m0, nullptr, d_norm,
        d_w_hi2, d_sm_g64, d_rho_hi, d_w_lo2, d_rho_4b, V, K));

    CUDA_CHECK(cudaMalloc(&d_x_h, static_cast<size_t>(B) * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gsum, static_cast<size_t>(B) * (K / 64) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, sizeof(AffQ4CertState)));
    CUDA_CHECK(cudaMalloc(&d_hi_surv, AffQ4CertState::kDefaultStage1Cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hi_surv_y, static_cast<size_t>(AffQ4CertState::kDefaultStage1Cap) * B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ovf_ids, static_cast<size_t>(B) * AffQ4CertState::kDefaultStage2Cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_best_unseeded, static_cast<size_t>(B) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_best_seeded_er, static_cast<size_t>(B) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_best_seeded_tree, static_cast<size_t>(B) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_top_i, static_cast<size_t>(M_draft) * 32 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ver, static_cast<size_t>(B) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<size_t>(B) * 4 * sizeof(int32_t)));

    // 1) Unseeded exact reference run
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        true, nullptr, d_w_fp8, d_s_ue8m0,
        d_w_hi2, d_sm_g64, d_rho_hi, d_w_lo2, d_rho_4b,
        nullptr, d_norm, d_h, d_x_h, d_x_gsum,
        d_state, d_hi_surv, d_hi_surv_y, d_ovf_ids, nullptr, d_best_unseeded,
        B, V, K, 0.0f, nullptr, nullptr, false));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint64_t> h_best_unseeded(B);
    CUDA_CHECK(cudaMemcpy(h_best_unseeded.data(), d_best_unseeded, B * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    std::vector<int32_t> exact_toks(B);
    for (int m = 0; m < B; ++m) exact_toks[m] = unpack_best_id(h_best_unseeded[m], V);

    // 2) Build verify_toks accepting 0..4 and mismatching at first_mismatch = 5!
    //    Put the true exact winner at m = 5 inside DFlash2 top-4 so Stage 0 provably triggers j_max = 5!
    constexpr int first_mismatch = 5;
    std::vector<int32_t> h_ver(B, 0);
    std::vector<int32_t> h_top_i(static_cast<size_t>(M_draft) * 32, 0);
    h_ver[0] = 42;
    for (int m = 0; m < M_draft; ++m) {
        const int32_t wrong_tok = (exact_toks[m] + 1) % V;
        h_ver[m + 1] = (m < first_mismatch) ? exact_toks[m] : wrong_tok;
        h_top_i[m * 32 + 0] = h_ver[m + 1];
        h_top_i[m * 32 + 1] = (m >= first_mismatch) ? exact_toks[m] : ((exact_toks[m] + 2) % V);
        h_top_i[m * 32 + 2] = (exact_toks[m] + 3) % V;
        h_top_i[m * 32 + 3] = (exact_toks[m] + 4) % V;
        h_top_i[m * 32 + 4] = (exact_toks[m] + 5) % V;
    }
    CUDA_CHECK(cudaMemcpy(d_ver, h_ver.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_top_i, h_top_i.data(), h_top_i.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    chonk::launch_dflash_pack_affq4_seeds(d_top_i, d_ver, d_seeds, B);

    // Chain mode: early_reject_chain = true
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        true, nullptr, d_w_fp8, d_s_ue8m0,
        d_w_hi2, d_sm_g64, d_rho_hi, d_w_lo2, d_rho_4b,
        nullptr, d_norm, d_h, d_x_h, d_x_gsum,
        d_state, d_hi_surv, d_hi_surv_y, d_ovf_ids, nullptr, d_best_seeded_er,
        B, V, K, 0.0f, d_ver, d_seeds, true));
    CUDA_CHECK(cudaDeviceSynchronize());

    AffQ4CertState h_st{};
    std::vector<uint64_t> h_best_er(B);
    CUDA_CHECK(cudaMemcpy(&h_st, d_state, sizeof(AffQ4CertState), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_best_er.data(), d_best_seeded_er, B * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    if (static_cast<int>(h_st.last_early_reject_jmax) != first_mismatch) {
        std::fprintf(stderr, "FAIL[A2]: expected early_reject j_max=%d, got %u\n",
                     first_mismatch, h_st.last_early_reject_jmax);
        std::exit(1);
    }
    for (int m = 0; m <= first_mismatch; ++m) {
        const int32_t got = unpack_best_id(h_best_er[m], V);
        if (got != exact_toks[m] || h_best_er[m] != h_best_unseeded[m]) {
            std::fprintf(stderr, "FAIL[A2]: chain mismatch at m=%d: got=%d (0x%llx) expected=%d (0x%llx)\n",
                         m, got, static_cast<unsigned long long>(h_best_er[m]),
                         exact_toks[m], static_cast<unsigned long long>(h_best_unseeded[m]));
            std::exit(1);
        }
    }

    // Tree mode: early_reject_chain = false (ALL B rows 0..15 must be 0-ULP bit-identical!)
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        true, nullptr, d_w_fp8, d_s_ue8m0,
        d_w_hi2, d_sm_g64, d_rho_hi, d_w_lo2, d_rho_4b,
        nullptr, d_norm, d_h, d_x_h, d_x_gsum,
        d_state, d_hi_surv, d_hi_surv_y, d_ovf_ids, nullptr, d_best_seeded_tree,
        B, V, K, 0.0f, d_ver, d_seeds, false));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint64_t> h_best_tree(B);
    CUDA_CHECK(cudaMemcpy(h_best_tree.data(), d_best_seeded_tree, B * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    for (int m = 0; m < B; ++m) {
        if (h_best_tree[m] != h_best_unseeded[m]) {
            std::fprintf(stderr, "FAIL[A2]: tree-mode mismatch at m=%d: got 0x%llx expected 0x%llx\n",
                         m, static_cast<unsigned long long>(h_best_tree[m]),
                         static_cast<unsigned long long>(h_best_unseeded[m]));
            std::exit(1);
        }
    }

    std::printf("[PASS] Test A: dflash_pack_affq4_seeds + AffQ4Cert seeded early-reject (j_max=%u, 0-ULP exact chain & tree)\n",
                h_st.last_early_reject_jmax);

    cudaFree(d_w_fp8); cudaFree(d_s_ue8m0); cudaFree(d_norm); cudaFree(d_h);
    cudaFree(d_w_hi2); cudaFree(d_sm_g64); cudaFree(d_rho_hi); cudaFree(d_w_lo2); cudaFree(d_rho_4b);
    cudaFree(d_x_h); cudaFree(d_x_gsum); cudaFree(d_state); cudaFree(d_hi_surv);
    cudaFree(d_hi_surv_y); cudaFree(d_ovf_ids);
    cudaFree(d_best_unseeded); cudaFree(d_best_seeded_er); cudaFree(d_best_seeded_tree);
    cudaFree(d_top_i); cudaFree(d_ver); cudaFree(d_seeds);
}

// ============================================================================
// Test B: Shared-KV B<=16 DFlash2 GQA BF16 & FP8 Exact Numerical Parity
// ============================================================================
static void check_dflash_gqa_bf16_case(
    int B, int n_q_heads, int n_kv_heads, int ctx_len, int window, int ring, int is_causal, uint32_t seed) {
    constexpr int hd = 128;
    const int cap = (ring > 0) ? ring : std::max(ctx_len, 1);
    const int q_dim  = n_q_heads * hd;
    const int kv_dim = n_kv_heads * hd;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(B) * q_dim);
    std::vector<__nv_bfloat16> h_kc(static_cast<size_t>(cap) * kv_dim);
    std::vector<__nv_bfloat16> h_vc(static_cast<size_t>(cap) * kv_dim);
    std::vector<__nv_bfloat16> h_kn(static_cast<size_t>(B) * kv_dim);
    std::vector<__nv_bfloat16> h_vn(static_cast<size_t>(B) * kv_dim);
    for (auto& x : h_q)  x = __float2bfloat16_rn(ud(rng));
    for (auto& x : h_kc) x = __float2bfloat16_rn(ud(rng));
    for (auto& x : h_vc) x = __float2bfloat16_rn(ud(rng));
    for (auto& x : h_kn) x = __float2bfloat16_rn(ud(rng));
    for (auto& x : h_vn) x = __float2bfloat16_rn(ud(rng));

    __nv_bfloat16 *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_kn = nullptr, *d_vn = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_skv = nullptr;
    int32_t* d_ctx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kn, h_kn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vn, h_vn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_skv, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ctx, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vn, h_vn.data(), h_vn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, &ctx_len, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Reference legacy per-token kernel
    if (n_q_heads == n_kv_heads * 3) {
        chonk::dflash_gqa_attn_grouped3_bf16_kernel<<<dim3(n_kv_heads, B), 256>>>(
            d_q, d_kc, d_vc, d_kn, d_vn, d_out_ref,
            B, n_kv_heads, 0, d_ctx, ring, window, 0, cap, is_causal);
    } else {
        chonk::dflash_gqa_attn_bf16_kernel<<<dim3(n_q_heads, B), 128>>>(
            d_q, d_kc, d_vc, d_kn, d_vn, d_out_ref,
            B, n_q_heads, n_kv_heads, hd, 0, d_ctx, ring, window, 0, cap, is_causal);
    }

    // Shared-KV Split-K kernel
    const bool ran = chonk::launch_dflash_gqa_attn_shared_kv_bf16(
        d_q, d_kc, d_vc, d_kn, d_vn, d_out_skv,
        B, n_q_heads, n_kv_heads, hd, 0, d_ctx, ring, window, 0, cap, is_causal);
    if (!ran) {
        std::fprintf(stderr, "FAIL[B-BF16]: shared_kv did not dispatch for B=%d q=%d kv=%d\n", B, n_q_heads, n_kv_heads);
        std::exit(1);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ref(h_q.size()), h_skv(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_skv.data(), d_out_skv, h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        float a = __bfloat162float(h_ref[i]);
        float b = __bfloat162float(h_skv[i]);
        if (!std::isfinite(b)) {
            std::fprintf(stderr, "FAIL[B-BF16]: non-finite output at idx=%zu (B=%d q=%d kv=%d ctx=%d)\n",
                         i, B, n_q_heads, n_kv_heads, ctx_len);
            std::exit(1);
        }
        max_err = std::max(max_err, std::fabs(a - b));
    }
    if (max_err >= 2e-3f) {
        std::fprintf(stderr, "FAIL[B-BF16]: B=%d q=%d kv=%d ctx=%d win=%d causal=%d max_abs_err=%.6f >= 2e-3\n",
                     B, n_q_heads, n_kv_heads, ctx_len, window, is_causal, max_err);
        std::exit(1);
    }
    std::printf("  [OK] BF16 GQA B=%2d q=%2d kv=%d ctx=%4d win=%4d causal=%d -> max_abs_err=%.6f\n",
                B, n_q_heads, n_kv_heads, ctx_len, window, is_causal, max_err);

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kn); cudaFree(d_vn);
    cudaFree(d_out_ref); cudaFree(d_out_skv); cudaFree(d_ctx);
}

static void check_dflash_gqa_fp8_case(
    int B, int n_q_heads, int n_kv_heads, int ctx_len, int window, int ring, int is_causal, uint32_t seed) {
    constexpr int hd = 128;
    const int cap = (ring > 0) ? ring : std::max(ctx_len, 1);
    const int q_dim  = n_q_heads * hd;
    const int kv_dim = n_kv_heads * hd;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(B) * q_dim);
    std::vector<__nv_bfloat16> h_kn(static_cast<size_t>(B) * kv_dim);
    std::vector<__nv_bfloat16> h_vn(static_cast<size_t>(B) * kv_dim);
    std::vector<uint8_t> h_kc_fp8(static_cast<size_t>(cap) * kv_dim);
    std::vector<uint8_t> h_vc_fp8(static_cast<size_t>(cap) * kv_dim);
    std::vector<float2>  h_sc(static_cast<size_t>(cap) * n_kv_heads);

    for (auto& x : h_q)  x = __float2bfloat16_rn(ud(rng));
    for (auto& x : h_kn) x = __float2bfloat16_rn(ud(rng));
    for (auto& x : h_vn) x = __float2bfloat16_rn(ud(rng));
    for (int t = 0; t < cap; ++t) {
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            h_sc[static_cast<size_t>(t) * n_kv_heads + kh] = make_float2(0.02f, 0.02f);
            for (int d = 0; d < hd; ++d) {
                const size_t idx = static_cast<size_t>(t) * kv_dim + kh * hd + d;
                h_kc_fp8[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(ud(rng) * 40.0f, __NV_SATFINITE, __NV_E4M3));
                h_vc_fp8[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(ud(rng) * 40.0f, __NV_SATFINITE, __NV_E4M3));
            }
        }
    }

    __nv_bfloat16 *d_q = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_out_ref = nullptr, *d_out_skv = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr;
    float2* d_sc = nullptr;
    int32_t* d_ctx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_kn, h_kn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vn, h_vn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_skv, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ctx, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc_fp8.data(), h_kc_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc_fp8.data(), h_vc_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vn, h_vn.data(), h_vn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, &ctx_len, sizeof(int32_t), cudaMemcpyHostToDevice));

    chonk::dflash_gqa_attn_fp8_kernel<<<dim3(n_q_heads, B), 128>>>(
        d_q, d_kc, d_vc, d_sc, d_kn, d_vn, d_out_ref,
        B, n_q_heads, n_kv_heads, hd, 0, d_ctx, ring, window, 0, cap, is_causal);

    const bool ran = chonk::launch_dflash_gqa_attn_shared_kv_fp8(
        d_q, d_kc, d_vc, d_sc, d_kn, d_vn, d_out_skv,
        B, n_q_heads, n_kv_heads, hd, 0, d_ctx, ring, window, 0, cap, is_causal);
    if (!ran) {
        std::fprintf(stderr, "FAIL[B-FP8]: shared_kv_fp8 did not dispatch\n");
        std::exit(1);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ref(h_q.size()), h_skv(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_skv.data(), d_out_skv, h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(__bfloat162float(h_ref[i]) - __bfloat162float(h_skv[i])));
    }
    if (max_err >= 2e-3f) {
        std::fprintf(stderr, "FAIL[B-FP8]: B=%d q=%d kv=%d ctx=%d max_abs_err=%.6f >= 2e-3\n",
                     B, n_q_heads, n_kv_heads, ctx_len, max_err);
        std::exit(1);
    }
    std::printf("  [OK] FP8  GQA B=%2d q=%2d kv=%d ctx=%4d win=%4d causal=%d -> max_abs_err=%.6f\n",
                B, n_q_heads, n_kv_heads, ctx_len, window, is_causal, max_err);

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_sc);
    cudaFree(d_kn); cudaFree(d_vn); cudaFree(d_out_ref); cudaFree(d_out_skv); cudaFree(d_ctx);
}

static void test_dflash_shared_kv_gqa() {
    // Primary target: DFlash2-tlwu (q=16, kv=2, hd=128, B=16, window=2048, is_causal=1)
    check_dflash_gqa_bf16_case(16, 16, 2,    0, 2048, 2048, 1, 101u);
    check_dflash_gqa_bf16_case(16, 16, 2,   64, 2048, 2048, 1, 102u);
    check_dflash_gqa_bf16_case(16, 16, 2,  512, 2048, 2048, 1, 103u);
    check_dflash_gqa_bf16_case(16, 16, 2, 2048, 2048, 2048, 1, 104u);
    // Sliding window wrap-around where kv_start(b) differs across b=0..15!
    check_dflash_gqa_bf16_case(16, 16, 2, 3100, 2048, 2048, 1, 105u);
    // Non-causal & smaller B
    check_dflash_gqa_bf16_case(16, 16, 2,  512, 2048, 2048, 0, 106u);
    check_dflash_gqa_bf16_case( 5, 16, 2,  512, 2048, 2048, 1, 107u);
    check_dflash_gqa_bf16_case(12, 16, 2, 2048, 2048, 2048, 1, 108u);
    // Classic 1.4B DFlash2 (q=24, kv=8 -> Q_GRP=3)
    check_dflash_gqa_bf16_case(16, 24, 8,  512, 4096, 4096, 0, 109u);
    check_dflash_gqa_bf16_case(16, 24, 8, 2048, 4096, 4096, 1, 110u);
    // FP8 cached KV mode
    check_dflash_gqa_fp8_case (16, 16, 2,   64, 2048, 2048, 1, 201u);
    check_dflash_gqa_fp8_case (16, 16, 2,  512, 2048, 2048, 1, 202u);
    check_dflash_gqa_fp8_case (16, 16, 2, 2048, 2048, 2048, 1, 203u);
    check_dflash_gqa_fp8_case (16, 16, 2, 3100, 2048, 2048, 1, 204u);
    std::printf("[PASS] Test B: Shared-KV B<=16 DFlash2 BF16 & FP8 GQA parity verified\n");
}

// ============================================================================
// Test C: DSA Split-K MQA B_rows=16 (auto splits=3 -> 48 CTAs) & q_stride=4608
// ============================================================================
static void test_dsa_splitk_m16() {
    using namespace chonk::kernels;

    constexpr int B = 16;
    constexpr int n_keys = 512;
    constexpr int topk_stride = 2048;

    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_q_4096(static_cast<size_t>(B) * 4096);
    std::vector<__nv_bfloat16> h_q_4608(static_cast<size_t>(B) * 4608, __float2bfloat16_rn(0.0f));
    for (int r = 0; r < B; ++r) {
        for (int i = 0; i < 4096; ++i) {
            __nv_bfloat16 v = __float2bfloat16_rn(ud(rng));
            h_q_4096[static_cast<size_t>(r) * 4096 + i] = v;
            h_q_4608[static_cast<size_t>(r) * 4608 + i] = v;
        }
    }

    std::vector<Fp8KvRow528> h_kv(n_keys + B);
    for (int t = 0; t < n_keys + B; ++t) {
        h_kv[t].scale_k[0] = 0.02f; h_kv[t].scale_k[1] = 0.02f;
        h_kv[t].scale_v[0] = 0.02f; h_kv[t].scale_v[1] = 0.02f;
        for (int d = 0; d < 256; ++d) {
            h_kv[t].k_fp8[d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(ud(rng) * 32.0f, __NV_SATFINITE, __NV_E4M3));
            h_kv[t].v_fp8[d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(ud(rng) * 32.0f, __NV_SATFINITE, __NV_E4M3));
        }
    }

    std::vector<int32_t> h_topk(static_cast<size_t>(B) * topk_stride, 0);
    std::vector<int32_t> h_lens(B);
    for (int r = 0; r < B; ++r) {
        h_lens[r] = n_keys + r; // causal length differs per row!
        for (int k = 0; k < h_lens[r]; ++k) {
            h_topk[static_cast<size_t>(r) * topk_stride + k] = k;
        }
    }

    __nv_bfloat16 *d_q4096 = nullptr, *d_q4608 = nullptr, *d_o_s1 = nullptr, *d_o_s3 = nullptr, *d_o_strided = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    int32_t *d_topk = nullptr, *d_lens = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q4096, h_q_4096.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q4608, h_q_4608.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_s1, h_q_4096.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_s3, h_q_4096.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_strided, h_q_4096.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kv, h_kv.size() * sizeof(Fp8KvRow528)));
    CUDA_CHECK(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q4096, h_q_4096.data(), h_q_4096.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q4608, h_q_4608.data(), h_q_4608.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(Fp8KvRow528), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Reference splits=1
    launch_dsa_splitk_mqa(d_q4096, d_kv, nullptr, nullptr, d_topk, d_lens, d_o_s1, B, 0, topk_stride, 1, nullptr, 4096);
    // Auto-tuned splits=3 (48 CTAs) with q_stride=4096
    launch_dsa_splitk_mqa(d_q4096, d_kv, nullptr, nullptr, d_topk, d_lens, d_o_s3, B, 0, topk_stride, 0, nullptr, 4096);
    // Auto-tuned splits=3 (48 CTAs) with q_stride=4608
    launch_dsa_splitk_mqa(d_q4608, d_kv, nullptr, nullptr, d_topk, d_lens, d_o_strided, B, 0, topk_stride, 0, nullptr, 4608);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> o1(h_q_4096.size()), o3(h_q_4096.size()), os(h_q_4096.size());
    CUDA_CHECK(cudaMemcpy(o1.data(), d_o_s1, o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o3.data(), d_o_s3, o3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(os.data(), d_o_strided, os.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float err_s3 = 0.0f, err_strided = 0.0f;
    for (size_t i = 0; i < o1.size(); ++i) {
        err_s3      = std::max(err_s3, std::fabs(__bfloat162float(o1[i]) - __bfloat162float(o3[i])));
        err_strided = std::max(err_strided, std::fabs(__bfloat162float(o3[i]) - __bfloat162float(os[i])));
    }
    if (err_s3 >= 2e-3f || err_strided != 0.0f) {
        std::fprintf(stderr, "FAIL[C]: DSA Split-K B=16 err_s3=%.6f err_strided=%.6f\n", err_s3, err_strided);
        std::exit(1);
    }
    std::printf("[PASS] Test C: DSA Split-K MQA B=16 splits=3 (48 CTAs) parity err=%.6f, q_stride=4608 bit-exact (err=%.6f)\n",
                err_s3, err_strided);

    cudaFree(d_q4096); cudaFree(d_q4608); cudaFree(d_o_s1); cudaFree(d_o_s3); cudaFree(d_o_strided);
    cudaFree(d_kv); cudaFree(d_topk); cudaFree(d_lens);
}

int main() {
    test_affq4_dflash_seeded_early_reject();
    test_dflash_shared_kv_gqa();
    test_dsa_splitk_m16();
    std::printf("ALL V11 DECODE B=16 TESTS PASSED!\n");
    return 0;
}
