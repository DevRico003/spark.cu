// Wave 2A (v11) Standalone Unit Test: Bijective Dual-Plane 0-ULP Certified AffQ4 LM Head
//   + Channel-Preconditioned Cauchy-Schwarz Bounds + Speculative Prefix Early-Rejection
//   + Certified T>0 Top-K + Deterministic Overflow Fallback + CUDA Graph Capture/Replay!
//
// Verifies 0-ULP bit-identical argmax & exact logits against full reference GEMM (BF16 & FP8)
// across M = 1, 4, 8, 16 with synthetic Gaussian, extreme channel-outlier, tied, biased,
// permuted shortlist, early-reject chain, and forced-overflow inputs.

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_misc.cuh"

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
#include <numeric>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

// Exact full-vocab reference kernel using the exact same warp FP32 dot product as w_lm_head_!
template <bool IS_FP8>
__global__ void ref_exact_lm_head_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const uint8_t*       __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ h_rows,     // [M, K]
    const int32_t*       __restrict__ d_bias_tok, // optional [M]
    const float*         __restrict__ d_bias_val, // optional [M]
    float*               __restrict__ logits_out, // [M, V]
    uint64_t*            __restrict__ best_out,   // [M] pre-zeroed
    int                               M,
    int                               V,
    int                               K)
{
    const int m = blockIdx.y;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (m >= M || row >= V) return;

    const __nv_bfloat16* h_m = h_rows + static_cast<size_t>(m) * K;
    float acc = affq4_exact_dot_warp<IS_FP8>(W_bf16, W_fp8, S_ue8m0, h_m, row, K, lane);
    if (lane == 0) {
        if (d_bias_tok != nullptr && d_bias_val != nullptr) {
            const int32_t bt = d_bias_tok[m];
            if (bt >= 0 && row == bt) acc += d_bias_val[m];
        }
        logits_out[static_cast<size_t>(m) * V + row] = acc;
        atomic_max_logit_row(best_out + m, acc, row, V);
    }
}

static inline int32_t unpack_best_id(uint64_t packed, int V) {
    return V - 1 - static_cast<int32_t>(packed & 0xFFFFFFFFULL);
}

static void quantize_host_bf16_to_fp8_ue8m0(
    const std::vector<__nv_bfloat16>& h_w_bf16,
    int V, int K,
    std::vector<uint8_t>& h_w_fp8,
    std::vector<uint8_t>& h_s_ue8m0)
{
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
            // Choose power-of-2 UE8M0 scale so max |w / sc| <= 448
            uint8_t exp_u = 127u;
            if (amax > 0.0f) {
                float req = amax / 448.0f;
                int e = 0;
                std::frexp(req, &e); // req = mant * 2^e, mant in [0.5, 1) -> 2^e >= req
                int biased = std::max(1, std::min(254, e + 127));
                exp_u = static_cast<uint8_t>(biased);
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

struct AffQ4TestFixture {
    int V = 0;
    int K = 0;
    bool is_fp8 = false;
    bool use_perm = false;

    __nv_bfloat16* d_w_bf16 = nullptr;
    uint8_t*       d_w_fp8 = nullptr;
    uint8_t*       d_s_ue8m0 = nullptr;
    __nv_bfloat16* d_final_norm = nullptr;
    int32_t*       d_row_to_vocab = nullptr;

    uint8_t* d_w_hi2 = nullptr;
    __half2* d_sm_g64 = nullptr;
    __half*  d_rho_hi = nullptr;
    uint8_t* d_w_lo2 = nullptr;
    __half*  d_rho_4b = nullptr;

    __nv_bfloat16*  d_h = nullptr;
    __half*         d_x_h = nullptr;
    float*          d_x_gsum = nullptr;
    AffQ4CertState* d_state = nullptr;
    int32_t*        d_hi_surv = nullptr;
    float*          d_hi_surv_y = nullptr;
    int32_t*        d_ovf_ids = nullptr;
    float*          d_ovf_scores = nullptr;
    uint64_t*       d_best_affq4 = nullptr;
    uint64_t*       d_best_ref = nullptr;
    float*          d_logits_ref = nullptr;
    float*          d_logits_fb = nullptr;
    int32_t*        d_cand_ids = nullptr;
    float*          d_cand_vals = nullptr;
    float*          d_tmp_v1 = nullptr;
    int32_t*        d_tmp_i1 = nullptr;
    float*          d_tmp_v2 = nullptr;
    int32_t*        d_tmp_i2 = nullptr;
    int32_t*        d_verify_toks = nullptr;
    int32_t*        d_seed_cands = nullptr;
    int32_t*        d_bias_tok = nullptr;
    float*          d_bias_val = nullptr;
    uint32_t*       d_chain_mode_flag = nullptr;

    std::vector<float> h_alpha;
    std::vector<float> h_w_ref_f32; // Host copy of exact reference weights for LLM-spectrum hidden synthesis & CS checks

    void init(int vocab_size, int dim, bool fp8_mode, bool perm_mode, uint32_t seed, bool llm_scale = false) {
        V = vocab_size;
        K = dim;
        is_fp8 = fp8_mode;
        use_perm = perm_mode;

        std::mt19937 rng(seed);
        const float w_std = llm_scale ? (1.0f / std::sqrt(static_cast<float>(K))) : 0.04f;
        std::normal_distribution<float> nd(0.0f, w_std);

        // Realistic RMSNorm weights with strong channel outliers
        h_alpha.resize(K);
        std::vector<__nv_bfloat16> h_norm(K);
        for (int j = 0; j < K; ++j) {
            float g = 0.8f + 0.4f * static_cast<float>((j * 37) % 11) / 10.0f;
            if (j % 384 == 17) g = llm_scale ? 6.0f : 18.0f;
            if (j % 384 == 113) g = llm_scale ? -8.0f : -24.0f;
            if (j % 384 == 211) g = 0.02f;
            h_norm[j] = __float2bfloat16_rn(g);
            h_alpha[j] = std::max(std::fabs(__bfloat162float(h_norm[j])), 1e-3f);
        }

        // Generate LM head weights [V, K] including some outlier rows and exact-tied rows
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(V) * K);
        for (int r = 0; r < V; ++r) {
            const float row_scale = (!llm_scale && (r % 512 == 7)) ? 2.5f : 1.0f;
            for (int j = 0; j < K; ++j) {
                h_w[static_cast<size_t>(r) * K + j] = __float2bfloat16_rn(nd(rng) * row_scale);
            }
        }
        // Make row 100 and row 200 bit-identical to stress exact tie-breaking (row 100 must win!)
        if (V > 200) {
            std::memcpy(h_w.data() + static_cast<size_t>(200) * K,
                        h_w.data() + static_cast<size_t>(100) * K,
                        static_cast<size_t>(K) * sizeof(__nv_bfloat16));
        }

        h_w_ref_f32.resize(static_cast<size_t>(V) * K);
        for (size_t i = 0; i < h_w.size(); ++i) h_w_ref_f32[i] = __bfloat162float(h_w[i]);

        CUDA_CHECK(cudaMalloc(&d_final_norm, static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_final_norm, h_norm.data(), static_cast<size_t>(K) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        if (is_fp8) {
            std::vector<uint8_t> h_fp8, h_s;
            quantize_host_bf16_to_fp8_ue8m0(h_w, V, K, h_fp8, h_s);
            CUDA_CHECK(cudaMalloc(&d_w_fp8, h_fp8.size()));
            CUDA_CHECK(cudaMalloc(&d_s_ue8m0, h_s.size()));
            CUDA_CHECK(cudaMemcpy(d_w_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s_ue8m0, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMalloc(&d_w_bf16, h_w.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }

        if (use_perm) {
            std::vector<int32_t> perm(V);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            CUDA_CHECK(cudaMalloc(&d_row_to_vocab, static_cast<size_t>(V) * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_row_to_vocab, perm.data(), static_cast<size_t>(V) * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        const size_t plane_bytes = static_cast<size_t>(V) * static_cast<size_t>(K / 4);
        const size_t sm_bytes    = static_cast<size_t>(V) * static_cast<size_t>(K / 64) * sizeof(__half2);
        const size_t rho_bytes   = static_cast<size_t>(V) * sizeof(__half);
        CUDA_CHECK(cudaMalloc(&d_w_hi2, plane_bytes));
        CUDA_CHECK(cudaMalloc(&d_sm_g64, sm_bytes));
        CUDA_CHECK(cudaMalloc(&d_rho_hi, rho_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_lo2, plane_bytes));
        CUDA_CHECK(cudaMalloc(&d_rho_4b, rho_bytes));

        if (is_fp8) {
            CUDA_CHECK(launch_quantize_lm_head_to_affq4_g64_fp8(
                d_w_fp8, d_s_ue8m0, d_row_to_vocab, d_final_norm,
                d_w_hi2, d_sm_g64, d_rho_hi, d_w_lo2, d_rho_4b, V, K));
        } else {
            CUDA_CHECK(launch_quantize_lm_head_to_affq4_g64_bf16(
                d_w_bf16, d_row_to_vocab, d_final_norm,
                d_w_hi2, d_sm_g64, d_rho_hi, d_w_lo2, d_rho_4b, V, K));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int kMaxM = AffQ4CertState::kMaxM;
        CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(kMaxM) * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x_h, static_cast<size_t>(kMaxM) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_x_gsum, static_cast<size_t>(kMaxM) * (K / 64) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_state, sizeof(AffQ4CertState)));
        CUDA_CHECK(cudaMalloc(&d_hi_surv, AffQ4CertState::kDefaultStage1Cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hi_surv_y, static_cast<size_t>(AffQ4CertState::kDefaultStage1Cap) * kMaxM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ovf_ids, static_cast<size_t>(kMaxM) * AffQ4CertState::kDefaultStage2Cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ovf_scores, static_cast<size_t>(kMaxM) * AffQ4CertState::kDefaultStage2Cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_best_affq4, kMaxM * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_best_ref, kMaxM * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_logits_ref, static_cast<size_t>(kMaxM) * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits_fb, static_cast<size_t>(kMaxM) * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cand_ids, static_cast<size_t>(kMaxM) * 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_vals, static_cast<size_t>(kMaxM) * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp_v1, static_cast<size_t>(kMaxM) * 32 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp_i1, static_cast<size_t>(kMaxM) * 32 * 256 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tmp_v2, static_cast<size_t>(kMaxM) * 32 * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp_i2, static_cast<size_t>(kMaxM) * 32 * 256 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_verify_toks, kMaxM * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seed_cands, kMaxM * 4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bias_tok, kMaxM * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bias_val, kMaxM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_chain_mode_flag, sizeof(uint32_t)));
    }

    void destroy() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(d_w_bf16); f(d_w_fp8); f(d_s_ue8m0); f(d_final_norm); f(d_row_to_vocab);
        f(d_w_hi2); f(d_sm_g64); f(d_rho_hi); f(d_w_lo2); f(d_rho_4b);
        f(d_h); f(d_x_h); f(d_x_gsum); f(d_state);
        f(d_hi_surv); f(d_hi_surv_y); f(d_ovf_ids); f(d_ovf_scores);
        f(d_best_affq4); f(d_best_ref); f(d_logits_ref); f(d_logits_fb);
        f(d_cand_ids); f(d_cand_vals); f(d_tmp_v1); f(d_tmp_i1); f(d_tmp_v2); f(d_tmp_i2);
        f(d_verify_toks); f(d_seed_cands); f(d_bias_tok); f(d_bias_val); f(d_chain_mode_flag);
    }

    void make_hidden(int M, bool outlier_heavy, uint32_t seed, std::vector<__nv_bfloat16>& h_out,
                     float llm_align_cos = 0.0f) const {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        h_out.resize(static_cast<size_t>(M) * K);
        const float sqrt_k = std::sqrt(static_cast<float>(K));
        for (int m = 0; m < M; ++m) {
            // Optional realistic LLM alignment with a target vocab row (+ close runner-up!) so winner margin ~18-22 logits
            const int v_win = (m * 4099 + 137) % V;
            const int v_alt = (v_win + 733) % V;
            std::vector<float> u(K, 0.0f);
            if (llm_align_cos > 0.0f) {
                double n2 = 0.0;
                for (int j = 0; j < K; ++j) {
                    const float wv = h_w_ref_f32[static_cast<size_t>(v_win) * K + j] +
                                     0.75f * h_w_ref_f32[static_cast<size_t>(v_alt) * K + j];
                    const float uw = h_alpha[j] * wv;
                    u[j] = uw;
                    n2 += static_cast<double>(uw) * static_cast<double>(uw);
                }
                const float inv_n = (n2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
                for (int j = 0; j < K; ++j) u[j] *= inv_n;
            }
            const float c_noise = (llm_align_cos > 0.0f) ? std::sqrt(std::max(0.0f, 1.0f - llm_align_cos * llm_align_cos)) : 1.0f;
            for (int j = 0; j < K; ++j) {
                float z = c_noise * nd(rng) + llm_align_cos * sqrt_k * u[j];
                float v = h_alpha[j] * z;
                if (outlier_heavy && (j == (m * 97 + 13) % K || j == (m * 193 + 500) % K)) {
                    v *= 40.0f; // Adversarial unaligned hidden-state spike!
                }
                h_out[static_cast<size_t>(m) * K + j] = __float2bfloat16_rn(v);
            }
        }
    }

    void run_ref(int M, bool use_bias, std::vector<int32_t>& ref_ids, std::vector<float>& ref_logits) {
        CUDA_CHECK(cudaMemset(d_best_ref, 0, static_cast<size_t>(M) * sizeof(uint64_t)));
        dim3 grid((V + 3) / 4, M);
        if (is_fp8) {
            ref_exact_lm_head_kernel<true><<<grid, 128>>>(
                nullptr, d_w_fp8, d_s_ue8m0, d_h,
                use_bias ? d_bias_tok : nullptr, use_bias ? d_bias_val : nullptr,
                d_logits_ref, d_best_ref, M, V, K);
        } else {
            ref_exact_lm_head_kernel<false><<<grid, 128>>>(
                d_w_bf16, nullptr, nullptr, d_h,
                use_bias ? d_bias_tok : nullptr, use_bias ? d_bias_val : nullptr,
                d_logits_ref, d_best_ref, M, V, K);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint64_t> h_best(M);
        CUDA_CHECK(cudaMemcpy(h_best.data(), d_best_ref, static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        ref_ids.resize(M);
        for (int m = 0; m < M; ++m) ref_ids[m] = unpack_best_id(h_best[m], V);
        ref_logits.resize(static_cast<size_t>(M) * V);
        CUDA_CHECK(cudaMemcpy(ref_logits.data(), d_logits_ref, ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
};

static void test_greedy_parity(AffQ4TestFixture& fx, const char* tag, bool outlier_heavy, bool with_bias,
                               float llm_align_cos = 0.0f, bool assert_fast_prune = false) {
    const int Ms[4] = {1, 4, 8, 16};
    for (int mi = 0; mi < 4; ++mi) {
        const int M = Ms[mi];
        std::vector<__nv_bfloat16> h_vec;
        fx.make_hidden(M, outlier_heavy, 1000u + static_cast<uint32_t>(M * 17 + (outlier_heavy ? 500 : 0)),
                       h_vec, llm_align_cos);
        CUDA_CHECK(cudaMemcpy(fx.d_h, h_vec.data(), h_vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<int32_t> ref_ids_unbiased;
        std::vector<float> ref_logits_unbiased;
        fx.run_ref(M, false, ref_ids_unbiased, ref_logits_unbiased);

        if (with_bias) {
            std::vector<int32_t> h_bt(M);
            std::vector<float>   h_bv(M);
            for (int m = 0; m < M; ++m) {
                if (m % 2 == 0) {
                    // Negative demotion of the true top-1 token!
                    h_bt[m] = ref_ids_unbiased[m];
                    h_bv[m] = -25.0f;
                } else {
                    // Positive promotion of an arbitrary non-top token!
                    h_bt[m] = (ref_ids_unbiased[m] + 137) % fx.V;
                    h_bv[m] = +25.0f;
                }
            }
            CUDA_CHECK(cudaMemcpy(fx.d_bias_tok, h_bt.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(fx.d_bias_val, h_bv.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        }

        std::vector<int32_t> ref_ids;
        std::vector<float> ref_logits;
        fx.run_ref(M, with_bias, ref_ids, ref_logits);

        CUDA_CHECK(launch_affq4_cert_lm_head_v11(
            fx.is_fp8, fx.d_w_bf16, fx.d_w_fp8, fx.d_s_ue8m0,
            fx.d_w_hi2, fx.d_sm_g64, fx.d_rho_hi, fx.d_w_lo2, fx.d_rho_4b,
            fx.d_row_to_vocab, fx.d_final_norm, fx.d_h, fx.d_x_h, fx.d_x_gsum,
            fx.d_state, fx.d_hi_surv, fx.d_hi_surv_y, fx.d_ovf_ids, nullptr, fx.d_best_affq4,
            M, fx.V, fx.K, 0.0f,
            nullptr, nullptr, false, nullptr,
            with_bias ? fx.d_bias_tok : nullptr, with_bias ? fx.d_bias_val : nullptr,
            with_bias ? M : 0, 1, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint64_t> h_best(M);
        AffQ4CertState st{};
        CUDA_CHECK(cudaMemcpy(h_best.data(), fx.d_best_affq4, M * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&st, fx.d_state, sizeof(st), cudaMemcpyDeviceToHost));

        for (int m = 0; m < M; ++m) {
            const int32_t got = unpack_best_id(h_best[m], fx.V);
            if (got != ref_ids[m]) {
                std::fprintf(stderr,
                    "FAIL [%s M=%d m=%d]: got=%d (ref_logit=%.6f) != ref=%d (ref_logit=%.6f) s1=%u s2=%u fb=%u\n",
                    tag, M, m, got, ref_logits[static_cast<size_t>(m) * fx.V + got],
                    ref_ids[m], ref_logits[static_cast<size_t>(m) * fx.V + ref_ids[m]],
                    st.last_stage1_surv, st.last_stage2_ovf_total, st.last_fallback_triggered);
                std::exit(1);
            }
        }
        const double s1_pct = 100.0 * static_cast<double>(st.last_stage1_surv) / static_cast<double>(fx.V);
        const double s2_pct = 100.0 * static_cast<double>(st.last_stage2_ovf_total) / (static_cast<double>(fx.V) * M);
        if (assert_fast_prune) {
            if (st.last_fallback_triggered != 0u || s2_pct >= 1.0) {
                std::fprintf(stderr,
                    "FAIL [%s M=%d]: fast-prune assertion failed! fb=%u (expected 0), s1_surv=%.2f%%, s2_ovf/tok=%.3f%% (expected <1.0%%)\n",
                    tag, M, st.last_fallback_triggered, s1_pct, s2_pct);
                std::exit(1);
            }
        }
        std::printf("  PASS [%s M=%2d]: 0-ULP EXACT (s1_surv=%.2f%%, s2_ovf/tok=%.3f%%, fb=%u)\n",
                    tag, M, s1_pct, s2_pct, st.last_fallback_triggered);
    }
}

static void test_early_rejection(AffQ4TestFixture& fx) {
    constexpr int M = 8;
    std::vector<__nv_bfloat16> h_vec;
    fx.make_hidden(M, false, 7777u, h_vec);
    CUDA_CHECK(cudaMemcpy(fx.d_h, h_vec.data(), h_vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<int32_t> ref_ids;
    std::vector<float> ref_logits;
    fx.run_ref(M, false, ref_ids, ref_logits);

    // Construct a speculative chain where m=0 and m=1 match verify_toks[1], verify_toks[2],
    // while m=2 is REJECTED because runner-up ref_ids[2] is in seed_cands[2, 1] and strictly beats verify_toks[3]!
    std::vector<int32_t> h_ver(M, 0);
    std::vector<int32_t> h_seeds(M * 4, -1);
    h_ver[0] = 42;
    h_ver[1] = ref_ids[0];
    h_ver[2] = ref_ids[1];
    h_ver[3] = (ref_ids[2] + 17) % fx.V; // Wrong draft at position m=2!
    for (int m = 3; m + 1 < M; ++m) h_ver[m + 1] = (ref_ids[m] + 31) % fx.V;
    // Put true winner ref_ids[2] as draft runner-up for m=2!
    h_seeds[2 * 4 + 0] = h_ver[3];
    h_seeds[2 * 4 + 1] = ref_ids[2];

    CUDA_CHECK(cudaMemcpy(fx.d_verify_toks, h_ver.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(fx.d_seed_cands, h_seeds.data(), h_seeds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // 1. Chain mode (d_chain_mode_flag == 0): MUST early-reject at j_max == 2!
    uint32_t mode_chain = 0u;
    CUDA_CHECK(cudaMemcpy(fx.d_chain_mode_flag, &mode_chain, sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        fx.is_fp8, fx.d_w_bf16, fx.d_w_fp8, fx.d_s_ue8m0,
        fx.d_w_hi2, fx.d_sm_g64, fx.d_rho_hi, fx.d_w_lo2, fx.d_rho_4b,
        fx.d_row_to_vocab, fx.d_final_norm, fx.d_h, fx.d_x_h, fx.d_x_gsum,
        fx.d_state, fx.d_hi_surv, fx.d_hi_surv_y, fx.d_ovf_ids, nullptr, fx.d_best_affq4,
        M, fx.V, fx.K, 0.0f,
        fx.d_verify_toks, fx.d_seed_cands, true, fx.d_chain_mode_flag));
    CUDA_CHECK(cudaDeviceSynchronize());

    AffQ4CertState st{};
    std::vector<uint64_t> h_best(M);
    CUDA_CHECK(cudaMemcpy(&st, fx.d_state, sizeof(st), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_best.data(), fx.d_best_affq4, M * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (st.j_max != 2) {
        std::fprintf(stderr, "FAIL [EarlyReject Chain]: expected j_max=2, got %d\n", st.j_max);
        std::exit(1);
    }
    for (int m = 0; m <= 2; ++m) {
        const int32_t got = unpack_best_id(h_best[m], fx.V);
        if (got != ref_ids[m]) {
            std::fprintf(stderr, "FAIL [EarlyReject Chain m=%d]: got=%d != ref=%d\n", m, got, ref_ids[m]);
            std::exit(1);
        }
    }
    std::printf("  PASS [EarlyReject Chain M=%d]: j_max=%d (skipped %d/%d tokens!), prefix [0..2] 0-ULP EXACT\n",
                M, st.j_max, M - 1 - st.j_max, M);

    // 2. Tree mode (d_chain_mode_flag == 1): MUST disable early-reject (j_max == M - 1) & match ALL M tokens!
    uint32_t mode_tree = 1u;
    CUDA_CHECK(cudaMemcpy(fx.d_chain_mode_flag, &mode_tree, sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        fx.is_fp8, fx.d_w_bf16, fx.d_w_fp8, fx.d_s_ue8m0,
        fx.d_w_hi2, fx.d_sm_g64, fx.d_rho_hi, fx.d_w_lo2, fx.d_rho_4b,
        fx.d_row_to_vocab, fx.d_final_norm, fx.d_h, fx.d_x_h, fx.d_x_gsum,
        fx.d_state, fx.d_hi_surv, fx.d_hi_surv_y, fx.d_ovf_ids, nullptr, fx.d_best_affq4,
        M, fx.V, fx.K, 0.0f,
        fx.d_verify_toks, fx.d_seed_cands, true, fx.d_chain_mode_flag));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&st, fx.d_state, sizeof(st), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_best.data(), fx.d_best_affq4, M * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (st.j_max != M - 1) {
        std::fprintf(stderr, "FAIL [EarlyReject TreeGuard]: expected j_max=%d, got %d\n", M - 1, st.j_max);
        std::exit(1);
    }
    for (int m = 0; m < M; ++m) {
        if (unpack_best_id(h_best[m], fx.V) != ref_ids[m]) {
            std::fprintf(stderr, "FAIL [EarlyReject TreeGuard m=%d]: mismatch!\n", m);
            std::exit(1);
        }
    }
    std::printf("  PASS [EarlyReject TreeGuard M=%d]: j_max=%d, all %d tokens 0-ULP EXACT\n", M, st.j_max, M);
}

static void test_certified_topk(AffQ4TestFixture& fx, float llm_align_cos = 0.0f, bool assert_no_fb = false) {
    constexpr int M = 4;
    constexpr int K_OUT = 128;
    constexpr float GAMMA = 2.0f;

    std::vector<__nv_bfloat16> h_vec;
    fx.make_hidden(M, false, 9001u, h_vec, llm_align_cos);
    CUDA_CHECK(cudaMemcpy(fx.d_h, h_vec.data(), h_vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<int32_t> ref_ids;
    std::vector<float> ref_logits;
    fx.run_ref(M, false, ref_ids, ref_logits);

    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        fx.is_fp8, fx.d_w_bf16, fx.d_w_fp8, fx.d_s_ue8m0,
        fx.d_w_hi2, fx.d_sm_g64, fx.d_rho_hi, fx.d_w_lo2, fx.d_rho_4b,
        fx.d_row_to_vocab, fx.d_final_norm, fx.d_h, fx.d_x_h, fx.d_x_gsum,
        fx.d_state, fx.d_hi_surv, fx.d_hi_surv_y, fx.d_ovf_ids, fx.d_ovf_scores, fx.d_best_affq4,
        M, fx.V, fx.K, GAMMA,
        nullptr, nullptr, false, nullptr,
        nullptr, nullptr, 0, 1, 0,
        AffQ4CertState::kDefaultStage1Cap, AffQ4CertState::kDefaultStage2Cap,
        fx.d_cand_ids, fx.d_cand_vals, K_OUT,
        fx.d_logits_fb, fx.d_tmp_v1, fx.d_tmp_i1, fx.d_tmp_v2, fx.d_tmp_i2));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_cids(M * K_OUT);
    std::vector<float>   h_cvals(M * K_OUT);
    CUDA_CHECK(cudaMemcpy(h_cids.data(), fx.d_cand_ids, h_cids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cvals.data(), fx.d_cand_vals, h_cvals.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int checked_within_gamma = 0;
    for (int m = 0; m < M; ++m) {
        const float y_max = ref_logits[static_cast<size_t>(m) * fx.V + ref_ids[m]];
        if (h_cids[m * K_OUT + 0] != ref_ids[m] || h_cvals[m * K_OUT + 0] != y_max) {
            std::fprintf(stderr, "FAIL [CertTopK m=%d]: top1 id=%d val=%.6f != ref id=%d val=%.6f\n",
                         m, h_cids[m * K_OUT + 0], h_cvals[m * K_OUT + 0], ref_ids[m], y_max);
            std::exit(1);
        }
        // Count how many vocab rows are within GAMMA of y_max
        std::vector<std::pair<float, int32_t>> within;
        for (int v = 0; v < fx.V; ++v) {
            const float lv = ref_logits[static_cast<size_t>(m) * fx.V + v];
            if (lv >= y_max - GAMMA) within.push_back({lv, v});
        }
        std::sort(within.begin(), within.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        const int must_match = std::min<int>(static_cast<int>(within.size()), K_OUT);
        for (int k = 0; k < must_match; ++k) {
            if (h_cids[m * K_OUT + k] != within[k].second || h_cvals[m * K_OUT + k] != within[k].first) {
                std::fprintf(stderr,
                    "FAIL [CertTopK m=%d k=%d]: got (id=%d, val=%.6f) != ref (id=%d, val=%.6f)\n",
                    m, k, h_cids[m * K_OUT + k], h_cvals[m * K_OUT + k], within[k].second, within[k].first);
                std::exit(1);
            }
            ++checked_within_gamma;
        }
    }
    AffQ4CertState st{};
    CUDA_CHECK(cudaMemcpy(&st, fx.d_state, sizeof(st), cudaMemcpyDeviceToHost));
    if (assert_no_fb && st.last_fallback_triggered != 0u) {
        std::fprintf(stderr, "FAIL [CertTopK]: expected fb=0 on LLM-spectrum input, got fb=%u\n", st.last_fallback_triggered);
        std::exit(1);
    }
    std::printf("  PASS [CertTopK M=%d gamma=%.1f]: 100%% recall + 0-ULP exact logits across %d certified tokens (fb=%u)\n",
                M, GAMMA, checked_within_gamma, st.last_fallback_triggered);
}

static void test_forced_overflow_fallback(AffQ4TestFixture& fx) {
    constexpr int M = 4;
    std::vector<__nv_bfloat16> h_vec;
    fx.make_hidden(M, true, 12345u, h_vec);
    CUDA_CHECK(cudaMemcpy(fx.d_h, h_vec.data(), h_vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<int32_t> ref_ids;
    std::vector<float> ref_logits;
    fx.run_ref(M, false, ref_ids, ref_logits);

    // Force Stage-1 overflow with tiny stage1_cap = 8!
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        fx.is_fp8, fx.d_w_bf16, fx.d_w_fp8, fx.d_s_ue8m0,
        fx.d_w_hi2, fx.d_sm_g64, fx.d_rho_hi, fx.d_w_lo2, fx.d_rho_4b,
        fx.d_row_to_vocab, fx.d_final_norm, fx.d_h, fx.d_x_h, fx.d_x_gsum,
        fx.d_state, fx.d_hi_surv, fx.d_hi_surv_y, fx.d_ovf_ids, nullptr, fx.d_best_affq4,
        M, fx.V, fx.K, 0.0f,
        nullptr, nullptr, false, nullptr,
        nullptr, nullptr, 0, 1, 0,
        /*stage1_cap=*/8u, /*stage2_cap=*/4u));
    CUDA_CHECK(cudaDeviceSynchronize());

    AffQ4CertState st{};
    std::vector<uint64_t> h_best(M);
    CUDA_CHECK(cudaMemcpy(&st, fx.d_state, sizeof(st), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_best.data(), fx.d_best_affq4, M * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (st.last_fallback_triggered == 0u) {
        std::fprintf(stderr, "FAIL [OverflowFallback]: expected fallback_triggered == 1\n");
        std::exit(1);
    }
    for (int m = 0; m < M; ++m) {
        if (unpack_best_id(h_best[m], fx.V) != ref_ids[m]) {
            std::fprintf(stderr, "FAIL [OverflowFallback m=%d]: got=%d != ref=%d\n",
                         m, unpack_best_id(h_best[m], fx.V), ref_ids[m]);
            std::exit(1);
        }
    }
    std::printf("  PASS [OverflowFallback M=%d]: fallback_triggered=%u, 0-ULP EXACT argmax\n",
                M, st.last_fallback_triggered);
}

static void test_cuda_graph_replay(AffQ4TestFixture& fx) {
    constexpr int M = 8;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK(launch_affq4_cert_lm_head_v11(
        fx.is_fp8, fx.d_w_bf16, fx.d_w_fp8, fx.d_s_ue8m0,
        fx.d_w_hi2, fx.d_sm_g64, fx.d_rho_hi, fx.d_w_lo2, fx.d_rho_4b,
        fx.d_row_to_vocab, fx.d_final_norm, fx.d_h, fx.d_x_h, fx.d_x_gsum,
        fx.d_state, fx.d_hi_surv, fx.d_hi_surv_y, fx.d_ovf_ids, nullptr, fx.d_best_affq4,
        M, fx.V, fx.K, 0.0f,
        nullptr, nullptr, false, nullptr,
        nullptr, nullptr, 0, 1, 0,
        AffQ4CertState::kDefaultStage1Cap, AffQ4CertState::kDefaultStage2Cap,
        nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    cudaGraphDestroy(graph);

    for (int rep = 0; rep < 2; ++rep) {
        std::vector<__nv_bfloat16> h_vec;
        fx.make_hidden(M, rep == 1, 55500u + static_cast<uint32_t>(rep * 73), h_vec);
        CUDA_CHECK(cudaMemcpyAsync(fx.d_h, h_vec.data(), h_vec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> ref_ids;
        std::vector<float> ref_logits;
        fx.run_ref(M, false, ref_ids, ref_logits);

        std::vector<uint64_t> h_best(M);
        CUDA_CHECK(cudaMemcpy(h_best.data(), fx.d_best_affq4, M * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            if (unpack_best_id(h_best[m], fx.V) != ref_ids[m]) {
                std::fprintf(stderr, "FAIL [CudaGraph rep=%d m=%d]: got=%d != ref=%d\n",
                             rep, m, unpack_best_id(h_best[m], fx.V), ref_ids[m]);
                std::exit(1);
            }
        }
    }
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
    std::printf("  PASS [CudaGraph Capture & Replay M=%d]: 2/2 replays 0-ULP EXACT\n", M);
}

int main() {
    std::printf("=== Wave 2A (v11): Bijective Dual-Plane 0-ULP Certified AffQ4 LM Head Unit Test ===\n");
    constexpr int V = 32768; // 32K vocab x 3072 dim (~180 MB peak VRAM for fast thorough CI!)
    constexpr int K = 3072;

    // 1. BF16 Reference (identity row order)
    {
        std::printf("\n[Suite 1] BF16 Reference (V=%d, K=%d, identity order)\n", V, K);
        AffQ4TestFixture fx;
        fx.init(V, K, /*fp8=*/false, /*perm=*/false, 42u);
        test_greedy_parity(fx, "BF16-Gauss", false, false);
        test_greedy_parity(fx, "BF16-Outlier", true, false);
        test_greedy_parity(fx, "BF16-Bias", true, true);
        test_early_rejection(fx);
        test_certified_topk(fx);
        test_forced_overflow_fallback(fx);
        fx.destroy();
    }

    // 2. FP8 Reference (v10-crown native dtype + FR-Spec shortlist permutation!)
    {
        std::printf("\n[Suite 2] FP8 E4M3+UE8M0 Reference (V=%d, K=%d, permuted shortlist order)\n", V, K);
        AffQ4TestFixture fx;
        fx.init(V, K, /*fp8=*/true, /*perm=*/true, 1337u);
        test_greedy_parity(fx, "FP8-Perm-Gauss", false, false);
        test_greedy_parity(fx, "FP8-Perm-Outlier", true, false);
        test_greedy_parity(fx, "FP8-Perm-Bias", true, true);
        test_early_rejection(fx);
        test_certified_topk(fx);
        test_forced_overflow_fallback(fx);
        test_cuda_graph_replay(fx);
        fx.destroy();
    }

    // 3. Realistic LLM-Spectrum Suite (winner margin ~18-24 logits -> MUST prune >99% with fb == 0!)
    {
        std::printf("\n[Suite 3] Realistic LLM-Spectrum FP8+Perm (V=%d, K=%d, margin ~20 logits -> assert fb==0 & s2_ovf<1%%)\n", V, K);
        AffQ4TestFixture fx;
        fx.init(V, K, /*fp8=*/true, /*perm=*/true, 2026u, /*llm_scale=*/true);

        // Print empirical rho_hi / rho_4b tightness diagnostic
        std::vector<__half> h_rho_hi(V), h_rho_4b(V);
        CUDA_CHECK(cudaMemcpy(h_rho_hi.data(), fx.d_rho_hi, V * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rho_4b.data(), fx.d_rho_4b, V * sizeof(__half), cudaMemcpyDeviceToHost));
        double avg_rhi = 0.0, avg_r4b = 0.0;
        for (int r = 0; r < V; ++r) {
            avg_rhi += static_cast<double>(__half2float(h_rho_hi[r]));
            avg_r4b += static_cast<double>(__half2float(h_rho_4b[r]));
        }
        avg_rhi /= V; avg_r4b /= V;
        const double eta_est = std::sqrt(static_cast<double>(K));
        std::printf("  [Diag] avg rho_hi=%.4f (rho_hi*eta~%.2f), avg rho_4b=%.4f (rho_4b*eta~%.2f)\n",
                    avg_rhi, avg_rhi * eta_est, avg_r4b, avg_r4b * eta_est);

        // llm_align_cos = 0.48 produces realistic NemoChonk-Nano-95B winner margin ~18-24 logits (even after bias demotion!)
        test_greedy_parity(fx, "LLM-FP8-Clean", false, false, /*llm_align_cos=*/0.48f, /*assert_fast_prune=*/true);
        test_greedy_parity(fx, "LLM-FP8-Bias",  false, true,  /*llm_align_cos=*/0.48f, /*assert_fast_prune=*/true);
        test_certified_topk(fx, /*llm_align_cos=*/0.48f, /*assert_no_fb=*/true);
        fx.destroy();
    }

    std::printf("\nALL WAVE 2A AFFQ4 LM HEAD 0-ULP CERTIFICATION TESTS PASSED!\n");
    return 0;
}
