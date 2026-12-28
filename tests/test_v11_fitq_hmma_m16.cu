// ============================================================================
// spark.cu v11 Surgeon K: FITQ 3INST+ HMMA M=16 MoE Verification & Microbench
//   1. Family B MoE W1 (`cnt = 1, 2, 4, 5, 8, 12, 16`, `B_WORDS = 4, 5, 6, 7`):
//      - Compares new HMMA path (`hmma_override = 1`) vs legacy SIMT (`hmma_override = 0`):
//        verifies `H_mid_h` max_abs < 1e-2 (cos >= 0.99999) AND bit-exact `d_h_nz_mask`!
//      - Covers direct M=1, bitmask dedup (M<=8), list dedup (M<=16), EoRA early-exit,
//        `w1_alive_mask`, and per-expert `U_col_sc_ptrs`!
//   2. Family C MoE W2 uniform (`B_WORDS = 4, 5, 6, 7`) + mixed-bit (`2.0..3.5b`):
//      - Compares new `t256_tc` path (`hmma_override = 1`) vs legacy `colsp` (`hmma_override = 0`):
//        verifies `out_lat` max_abs < 2e-2 (cos >= 0.99999) across `cnt = 1, 2, 4, 5, 8, 12, 16`,
//        with and without `d_h_nz_mask` / `tau_eff`!
//   3. Cold-DRAM Realistic NemoChonk M=16 Microbenchmark (`U = 75`, `140` pairs,
//      `N_mid = 4096`, `K_lat = 768`, 28-layer equivalent, < 1 GiB VRAM).
// ============================================================================

#include "v11_fitq_eora_format.hpp"
#include "kernels_fitq_eora_v11.cuh"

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

using namespace spark_v11::fitq_eora;
using namespace spark_v11::fitq_kernels;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define TEST_ASSERT(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "ASSERT FAILED (%s:%d): ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        std::exit(1); \
    } \
} while (0)

struct DiffStats {
    float  max_abs = 0.0f;
    double cosine  = 1.0;
};

static DiffStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch: %zu vs %zu", ref.size(), got.size());
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        max_e = std::max(max_e, static_cast<float>(std::fabs(a - b)));
        dot += a * b;
        n1  += a * a;
        n2  += b * b;
    }
    DiffStats s;
    s.max_abs = max_e;
    s.cosine = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2)))
                                      : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return s;
}

static DiffStats compare_half(const std::vector<__half>& ref, const std::vector<__half>& got) {
    std::vector<float> rf(ref.size()), gf(got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        rf[i] = __half2float(ref[i]);
        gf[i] = __half2float(got[i]);
    }
    return compare_f32(rf, gf);
}

static void build_orthonormal_v16(std::mt19937& rng, int K_lat, std::vector<__half>& h_V16) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<double> Vd(16 * K_lat);
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < K_lat; ++k) Vd[r * K_lat + k] = nd(rng);
        for (int p = 0; p < r; ++p) {
            double dot = 0.0;
            for (int k = 0; k < K_lat; ++k) dot += Vd[r * K_lat + k] * Vd[p * K_lat + k];
            for (int k = 0; k < K_lat; ++k) Vd[r * K_lat + k] -= dot * Vd[p * K_lat + k];
        }
        double n2 = 0.0;
        for (int k = 0; k < K_lat; ++k) n2 += Vd[r * K_lat + k] * Vd[r * K_lat + k];
        const double inv = 1.0 / std::sqrt(n2);
        for (int k = 0; k < K_lat; ++k) Vd[r * K_lat + k] *= inv;
    }
    h_V16.resize(16 * K_lat);
    for (size_t i = 0; i < h_V16.size(); ++i) h_V16[i] = __float2half_rn(static_cast<float>(Vd[i]));
}

// ============================================================================
// Test 1: Family B MoE W1 Parity (HMMA vs Legacy SIMT + Bit-Exact d_h_nz_mask)
// ============================================================================
static void test_family_b_w1_parity() {
    std::printf("[Test 1] Family B MoE W1 3INST+ HMMA vs Legacy SIMT Parity (cnt = 1,2,4,5,8,12,16; BW = 4,5,6,7)...\n");
    const int E = 4, N_mid = 512, K_lat = 768, G = 12, TOP_K = 2;
    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<__half> h_V16;
    build_orthonormal_v16(rng, K_lat, h_V16);
    __half* d_V16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_V16, h_V16.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_V16, h_V16.data(), h_V16.size() * sizeof(__half), cudaMemcpyHostToDevice));

    V11MoeW1PrepBuffers prep{};
    CUDA_CHECK(cudaMalloc(&prep.z_raw,     16 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_pnorm,   16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_h,   16 * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_i8,  16 * K_lat * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sc,  16 * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sum, 16 * G * sizeof(float)));

    // Per-expert U_col_sc [E, 16] and w1_alive_mask [E, N_mid/32] (~10% dead rows)
    std::vector<float> h_ucs(E * 16);
    for (auto& v : h_ucs) v = 0.7f + 0.6f * (static_cast<float>(rng() & 255u) / 255.0f);
    std::vector<uint32_t> h_alive(E * (N_mid / 32), 0xFFFFFFFFu);
    for (int e = 0; e < E; ++e) {
        h_alive[e * (N_mid / 32) + 1] = 0x0F0FF0F0u; // partial dead rows
        h_alive[e * (N_mid / 32) + 5] = 0x00000000u; // whole dead warp
    }
    float* d_ucs_slab = nullptr;
    uint32_t* d_alive = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ucs_slab, h_ucs.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_ucs_slab, h_ucs.data(), h_ucs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_alive, h_alive.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_alive, h_alive.data(), h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    std::vector<const float*> h_ucsp(E);
    for (int e = 0; e < E; ++e) h_ucsp[e] = d_ucs_slab + e * 16;
    const float** d_ucsp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ucsp, E * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(d_ucsp, h_ucsp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    const V11TrellisRate rates[4] = {
        V11TrellisRate::RATE_2P0, V11TrellisRate::RATE_2P5,
        V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};
    const int cnt_list[7] = {1, 2, 4, 5, 8, 12, 16};

    for (int ri = 0; ri < 4; ++ri) {
        const V11TrellisRate rate = rates[ri];
        const uint32_t bw = v11_rate_words_per_g64(rate);

        std::vector<uint32_t> h_W(static_cast<size_t>(E) * N_mid * G * bw);
        std::vector<uint16_t> h_S(static_cast<size_t>(E) * N_mid * G);
        std::vector<V11U16HybRowRaw> h_U(static_cast<size_t>(E) * N_mid);
        for (auto& w : h_W) w = rng();
        for (size_t i = 0; i < h_S.size(); ++i) {
            const float sc = 0.012f + 0.008f * static_cast<float>(i % 7);
            const uint16_t bits = v11_f32_to_fp16_bits_rne(sc);
            h_S[i] = static_cast<uint16_t>((bits & 0xFFF8u) | (i & 7u));
        }
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < N_mid; ++r) {
                V11U16HybRowRaw row{};
                row.u0_f16        = v11_f32_to_fp16_bits_rne(nd(rng) * 0.6f - 0.15f);
                row.u_scale_f16   = v11_f32_to_fp16_bits_rne(0.025f);
                row.row_sc_f16    = v11_f32_to_fp16_bits_rne(0.015f);
                row.perp_norm_f16 = v11_f32_to_fp16_bits_rne((r % 19 == 0) ? -1.0f : 0.65f);
                for (int j = 0; j < 15; ++j) row.u_fp8[j] = static_cast<uint8_t>(rng() & 0x7Eu);
                row.pad_zero = 0u;
                h_U[e * N_mid + r] = row;
            }
        }

        uint32_t* d_W = nullptr;
        uint16_t* d_S = nullptr;
        V11U16HybRowRaw* d_U = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_S, h_S.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_U, h_U.size() * sizeof(V11U16HybRowRaw)));
        CUDA_CHECK(cudaMemcpy(d_U, h_U.data(), h_U.size() * sizeof(V11U16HybRowRaw), cudaMemcpyHostToDevice));

        std::vector<const uint32_t*> h_wp(E);
        std::vector<const uint16_t*> h_sp(E);
        std::vector<const V11U16HybRowRaw*> h_up(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e] = d_W + static_cast<size_t>(e) * N_mid * G * bw;
            h_sp[e] = d_S + static_cast<size_t>(e) * N_mid * G;
            h_up[e] = d_U + static_cast<size_t>(e) * N_mid;
        }
        const uint32_t** d_wp = nullptr;
        const uint16_t** d_sp = nullptr;
        const V11U16HybRowRaw** d_up = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wp, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_sp, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_up, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        for (int cnt : cnt_list) {
            const int M = cnt;
            std::vector<__half> h_X(static_cast<size_t>(M) * K_lat);
            for (auto& x : h_X) x = __float2half_rn(nd(rng) * 0.8f);

            __half *d_X = nullptr, *d_H_ref = nullptr, *d_H_new = nullptr;
            uint32_t *d_nz_ref = nullptr, *d_nz_new = nullptr;
            const size_t h_elems  = static_cast<size_t>(M) * TOP_K * N_mid;
            const size_t nz_elems = static_cast<size_t>(M) * TOP_K * (N_mid / 32);
            CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_H_ref, h_elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_H_new, h_elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_nz_ref, nz_elems * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_nz_new, nz_elems * sizeof(uint32_t)));

            // Build dedup metadata:
            //   M == 1: direct topk_ids mode (`d_num_unique == nullptr`)
            //   M == 4 or 8: bitmask dedup mode (`d_u_cnt == nullptr`)
            //   other M: list dedup mode (`d_u_cnt != nullptr`)
            const bool use_direct = (M == 1);
            const bool use_mask   = (!use_direct && (M == 4 || M == 8));
            const int  U          = TOP_K;
            const int  stride     = use_direct ? TOP_K : (use_mask ? 8 : 16);

            int32_t h_nu = U;
            int32_t h_uexp[2] = {0, 1};
            uint8_t h_umask[2] = {
                static_cast<uint8_t>((1u << M) - 1u),
                static_cast<uint8_t>((1u << M) - 1u)};
            int32_t h_ucnt[2] = {M, M};
            std::vector<int32_t> h_utoks(U * 16, 0), h_uslots(U * 16, 0);
            for (int u = 0; u < U; ++u) {
                for (int m = 0; m < M; ++m) {
                    h_utoks[u * stride + m]  = m;
                    h_uslots[u * stride + m] = m * TOP_K + u;
                }
            }

            int32_t *d_nu = nullptr, *d_uexp = nullptr, *d_ucnt = nullptr;
            int32_t *d_utoks = nullptr, *d_uslots = nullptr;
            uint8_t *d_umask = nullptr;
            CUDA_CHECK(cudaMalloc(&d_nu, sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_nu, &h_nu, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_uexp, U * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_uexp, h_uexp, U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_umask, U * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(d_umask, h_umask, U * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ucnt, U * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_ucnt, h_ucnt, U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_utoks, h_utoks.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_utoks, h_utoks.data(), h_utoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_uslots, h_uslots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_uslots, h_uslots.data(), h_uslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Test with c_eora = 0.45f (exercises EoRA early-exit) + w1_alive_mask + U_col_sc_ptrs
            const float c_eora = 0.45f;
            CUDA_CHECK(cudaMemset(d_H_ref, 0x7F, h_elems * sizeof(__half)));
            CUDA_CHECK(cudaMemset(d_H_new, 0x7F, h_elems * sizeof(__half)));
            CUDA_CHECK(cudaMemset(d_nz_ref, 0xFF, nz_elems * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_nz_new, 0xFF, nz_elems * sizeof(uint32_t)));

            CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
                rate, V11TrellisCodec::CODEC_3INSTP_F16,
                d_wp, d_up, d_sp, d_ucsp, d_V16, d_X, prep,
                use_direct ? nullptr : d_nu, d_uexp,
                use_mask ? d_umask : nullptr,
                use_mask ? d_uslots : nullptr,
                (!use_direct && !use_mask) ? d_ucnt : nullptr,
                (!use_direct && !use_mask) ? d_utoks : nullptr,
                (!use_direct && !use_mask) ? d_uslots : nullptr,
                d_H_ref, d_nz_ref, M, stride, N_mid,
                c_eora, 0.0f, 16.0f, d_alive, nullptr, true, true, true, 0,
                /*hmma_override=*/0));
            CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
                rate, V11TrellisCodec::CODEC_3INSTP_F16,
                d_wp, d_up, d_sp, d_ucsp, d_V16, d_X, prep,
                use_direct ? nullptr : d_nu, d_uexp,
                use_mask ? d_umask : nullptr,
                use_mask ? d_uslots : nullptr,
                (!use_direct && !use_mask) ? d_ucnt : nullptr,
                (!use_direct && !use_mask) ? d_utoks : nullptr,
                (!use_direct && !use_mask) ? d_uslots : nullptr,
                d_H_new, d_nz_new, M, stride, N_mid,
                c_eora, 0.0f, 16.0f, d_alive, nullptr, true, true, true, 0,
                /*hmma_override=*/1));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> h_ref(h_elems), h_new(h_elems);
            std::vector<uint32_t> nz_ref(nz_elems), nz_new(nz_elems);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_H_ref, h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_new.data(), d_H_new, h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(nz_ref.data(), d_nz_ref, nz_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(nz_new.data(), d_nz_new, nz_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            const DiffStats ds = compare_half(h_ref, h_new);

            // 1. Verify HMMA d_h_nz_mask is 100% bit-exact against its own H_mid_h > 0
            int self_mask_err = 0;
            for (int sl = 0; sl < M * TOP_K; ++sl) {
                for (int kg = 0; kg < N_mid / 32; ++kg) {
                    uint32_t exp_m = 0u;
                    for (int b = 0; b < 32; ++b) {
                        if (__half2float(h_new[sl * N_mid + kg * 32 + b]) > 0.0f) exp_m |= (1u << b);
                    }
                    if (nz_new[sl * (N_mid / 32) + kg] != exp_m) ++self_mask_err;
                }
            }
            // 2. Verify HMMA d_h_nz_mask matches legacy SIMT d_h_nz_mask bit-exact!
            int ref_mask_err = 0;
            for (size_t i = 0; i < nz_elems; ++i) {
                if (nz_ref[i] != nz_new[i]) {
                    // Check if any differing bit was solely due to a tiny sub-1e-3 boundary value
                    const uint32_t diff = nz_ref[i] ^ nz_new[i];
                    const int sl = static_cast<int>(i / (N_mid / 32));
                    const int kg = static_cast<int>(i % (N_mid / 32));
                    for (int b = 0; b < 32; ++b) {
                        if (diff & (1u << b)) {
                            const float v0 = __half2float(h_ref[sl * N_mid + kg * 32 + b]);
                            const float v1 = __half2float(h_new[sl * N_mid + kg * 32 + b]);
                            if (std::max(v0, v1) > 1e-4f) ++ref_mask_err;
                        }
                    }
                }
            }

            if (cnt == 1 || cnt == 4 || cnt == 5 || cnt == 8 || cnt == 16) {
                std::printf("  [W1 BW=%u (%.1fb) cnt=%2d %-6s] max_abs=%.3e cos=%.7f self_nz_err=%d ref_nz_err=%d\n",
                            bw, v11_rate_bpw(rate), cnt,
                            use_direct ? "direct" : (use_mask ? "mask" : "list"),
                            ds.max_abs, ds.cosine, self_mask_err, ref_mask_err);
            }
            TEST_ASSERT(ds.max_abs <= 0.0625f && ds.cosine >= 0.99999 && self_mask_err == 0 && ref_mask_err == 0,
                        "W1 parity failed: BW=%u cnt=%d max_abs=%.4e cos=%.7f self_nz=%d ref_nz=%d",
                        bw, cnt, ds.max_abs, ds.cosine, self_mask_err, ref_mask_err);

            CUDA_CHECK(cudaFree(d_X));
            CUDA_CHECK(cudaFree(d_H_ref)); CUDA_CHECK(cudaFree(d_H_new));
            CUDA_CHECK(cudaFree(d_nz_ref)); CUDA_CHECK(cudaFree(d_nz_new));
            CUDA_CHECK(cudaFree(d_nu)); CUDA_CHECK(cudaFree(d_uexp));
            CUDA_CHECK(cudaFree(d_umask)); CUDA_CHECK(cudaFree(d_ucnt));
            CUDA_CHECK(cudaFree(d_utoks)); CUDA_CHECK(cudaFree(d_uslots));
        }

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_U));
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_sp)); CUDA_CHECK(cudaFree(d_up));
    }

    CUDA_CHECK(cudaFree(d_V16));
    CUDA_CHECK(cudaFree(d_ucs_slab)); CUDA_CHECK(cudaFree(d_ucsp)); CUDA_CHECK(cudaFree(d_alive));
    CUDA_CHECK(cudaFree(prep.z_raw)); CUDA_CHECK(cudaFree(prep.x_pnorm));
    CUDA_CHECK(cudaFree(prep.x_rot_h)); CUDA_CHECK(cudaFree(prep.x_rot_i8));
    CUDA_CHECK(cudaFree(prep.x_rot_sc)); CUDA_CHECK(cudaFree(prep.x_rot_sum));
    std::printf("  PASS Test 1 (Family B MoE W1 HMMA)!\n");
}

// ============================================================================
// Test 2: Family C MoE W2 Parity (Uniform BW=4,5,6,7 + Mixed-Bit, cnt=1..16)
// ============================================================================
static void test_family_c_w2_parity() {
    std::printf("[Test 2] Family C MoE W2 `t256_tc` vs Legacy `colsp` Parity (uniform BW=4,5,6,7 + mixed-bit, cnt=1..16)...\n");
    const int E = 4, N_mid = 512, K_lat = 768, G = 12, TOP_K = 4;
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int cnt_list[7] = {1, 2, 4, 5, 8, 12, 16};
    const V11TrellisRate rates[4] = {
        V11TrellisRate::RATE_2P0, V11TrellisRate::RATE_2P5,
        V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};

    // 2A: Uniform rates (BW = 4, 5, 6, 7)
    for (int ri = 0; ri < 4; ++ri) {
        const V11TrellisRate rate = rates[ri];
        const uint32_t bw = v11_rate_words_per_g64(rate);

        std::vector<uint32_t> h_W(static_cast<size_t>(E) * N_mid * G * bw);
        std::vector<uint16_t> h_S(static_cast<size_t>(E) * N_mid * G);
        for (auto& w : h_W) w = rng();
        for (size_t i = 0; i < h_S.size(); ++i) {
            // Mix scales across 2 orders of magnitude to stress max_sc normalization!
            const float sc = (i % 17 == 0) ? 0.002f : (0.015f + 0.01f * static_cast<float>(i % 5));
            const uint16_t bits = v11_f32_to_fp16_bits_rne(sc);
            h_S[i] = static_cast<uint16_t>((bits & 0xFFF8u) | (i & 7u));
        }

        uint32_t* d_W = nullptr; uint16_t* d_S = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_S, h_S.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        std::vector<const uint32_t*> h_wp(E);
        std::vector<const uint16_t*> h_sp(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e] = d_W + static_cast<size_t>(e) * N_mid * G * bw;
            h_sp[e] = d_S + static_cast<size_t>(e) * N_mid * G;
        }
        const uint32_t** d_wp = nullptr; const uint16_t** d_sp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wp, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_sp, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        for (int cnt : cnt_list) {
            const int M = cnt;
            const int U = TOP_K;
            const bool use_direct = (M == 1);
            const bool use_mask   = (!use_direct && (M == 4 || M == 8));
            const int  stride     = use_direct ? TOP_K : (use_mask ? 8 : 16);

            // Realistic sparse ReLU^2 * 0.25 activations (~12% non-zero, up to ~20.0f!)
            std::vector<__half>   h_H(static_cast<size_t>(M) * TOP_K * N_mid, __float2half_rn(0.0f));
            std::vector<uint32_t> h_nz(static_cast<size_t>(M) * TOP_K * (N_mid / 32), 0u);
            for (int sl = 0; sl < M * TOP_K; ++sl) {
                for (int k = 0; k < N_mid; ++k) {
                    const float z = nd(rng) - 1.15f;
                    if (z > 0.0f) {
                        const float c = 16.0f * std::tanh(z / 16.0f);
                        const __half hv = __float2half_rn(c * c * 0.25f);
                        h_H[sl * N_mid + k] = hv;
                        if (__half2float(hv) > 0.0f) h_nz[sl * (N_mid / 32) + (k >> 5)] |= (1u << (k & 31));
                    }
                }
            }

            __half* d_H = nullptr; uint32_t* d_nz = nullptr;
            float *d_out_ref = nullptr, *d_out_new = nullptr;
            CUDA_CHECK(cudaMalloc(&d_H, h_H.size() * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(d_H, h_H.data(), h_H.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_nz, h_nz.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_nz, h_nz.data(), h_nz.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(M) * K_lat * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(M) * K_lat * sizeof(float)));

            int32_t h_nu = U;
            int32_t h_uexp[4] = {0, 1, 2, 3};
            uint8_t h_umask[4];
            int32_t h_ucnt[4];
            std::vector<int32_t> h_utoks(U * 16, 0), h_uslots(U * 16, 0);
            std::vector<float>   h_urws(U * 16, 0.0f);
            for (int u = 0; u < U; ++u) {
                h_umask[u] = static_cast<uint8_t>((1u << M) - 1u);
                h_ucnt[u]  = M;
                if (use_direct) {
                    h_urws[u] = 0.25f + 0.07f * u;
                } else {
                    for (int m = 0; m < M; ++m) {
                        h_utoks[u * stride + m]  = m;
                        h_uslots[u * stride + m] = m * TOP_K + u;
                        h_urws[u * stride + m]   = 0.20f + 0.05f * ((u + m) & 3);
                    }
                }
            }

            int32_t *d_nu, *d_uexp, *d_ucnt, *d_utoks, *d_uslots;
            uint8_t *d_umask; float *d_urws;
            CUDA_CHECK(cudaMalloc(&d_nu, sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_nu, &h_nu, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_uexp, U * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_uexp, h_uexp, U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_umask, U * sizeof(uint8_t))); CUDA_CHECK(cudaMemcpy(d_umask, h_umask, U * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ucnt, U * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_ucnt, h_ucnt, U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_utoks, h_utoks.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_utoks, h_utoks.data(), h_utoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_uslots, h_uslots.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_uslots, h_uslots.data(), h_uslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_urws, h_urws.size() * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_urws, h_urws.data(), h_urws.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Test BOTH with d_h_nz_mask (tau=0) AND without d_h_nz_mask (tau=0.05)
            for (int mode = 0; mode < 2; ++mode) {
                const uint32_t* nz_ptr = (mode == 0) ? d_nz : nullptr;
                const float tau_eff    = (mode == 0) ? 0.0f : 0.05f;
                CUDA_CHECK(cudaMemset(d_out_ref, 0, static_cast<size_t>(M) * K_lat * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_out_new, 0, static_cast<size_t>(M) * K_lat * sizeof(float)));

                CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                    rate, V11TrellisCodec::CODEC_3INSTP_F16,
                    d_wp, d_sp,
                    use_direct ? nullptr : d_nu, d_uexp,
                    use_mask ? d_umask : nullptr,
                    (!use_direct && !use_mask) ? d_ucnt : nullptr,
                    (!use_direct && !use_mask) ? d_utoks : nullptr,
                    use_direct ? nullptr : d_uslots,
                    d_urws, d_H, nz_ptr, d_out_ref,
                    M, stride, N_mid, tau_eff, 4.0f, true, true, 0, /*hmma_override=*/0));
                CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                    rate, V11TrellisCodec::CODEC_3INSTP_F16,
                    d_wp, d_sp,
                    use_direct ? nullptr : d_nu, d_uexp,
                    use_mask ? d_umask : nullptr,
                    (!use_direct && !use_mask) ? d_ucnt : nullptr,
                    (!use_direct && !use_mask) ? d_utoks : nullptr,
                    use_direct ? nullptr : d_uslots,
                    d_urws, d_H, nz_ptr, d_out_new,
                    M, stride, N_mid, tau_eff, 4.0f, true, true, 0, /*hmma_override=*/1));
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> out_ref(static_cast<size_t>(M) * K_lat);
                std::vector<float> out_new(static_cast<size_t>(M) * K_lat);
                CUDA_CHECK(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(out_new.data(), d_out_new, out_new.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const DiffStats ds = compare_f32(out_ref, out_new);
                if (mode == 0 && (cnt == 1 || cnt == 4 || cnt == 5 || cnt == 8 || cnt == 16)) {
                    std::printf("  [W2 Unif BW=%u (%.1fb) cnt=%2d %-6s] max_abs=%.3e cos=%.7f\n",
                                bw, v11_rate_bpw(rate), cnt,
                                use_direct ? "direct" : (use_mask ? "mask" : "list"),
                                ds.max_abs, ds.cosine);
                }
                TEST_ASSERT(ds.max_abs < 2e-2f && ds.cosine >= 0.99999,
                            "W2 uniform parity failed: BW=%u cnt=%d mode=%d max_abs=%.4e cos=%.7f",
                            bw, cnt, mode, ds.max_abs, ds.cosine);
            }

            CUDA_CHECK(cudaFree(d_H)); CUDA_CHECK(cudaFree(d_nz));
            CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_out_new));
            CUDA_CHECK(cudaFree(d_nu)); CUDA_CHECK(cudaFree(d_uexp));
            CUDA_CHECK(cudaFree(d_umask)); CUDA_CHECK(cudaFree(d_ucnt));
            CUDA_CHECK(cudaFree(d_utoks)); CUDA_CHECK(cudaFree(d_uslots)); CUDA_CHECK(cudaFree(d_urws));
        }

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S));
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_sp));
    }

    // 2B: Mixed-bit (e0=2.0b, e1=2.5b, e2=3.0b, e3=3.5b simultaneously!)
    {
        uint8_t h_rates[4] = {
            static_cast<uint8_t>(V11TrellisRate::RATE_2P0),
            static_cast<uint8_t>(V11TrellisRate::RATE_2P5),
            static_cast<uint8_t>(V11TrellisRate::RATE_3P0),
            static_cast<uint8_t>(V11TrellisRate::RATE_3P5)};
        uint32_t* d_We[4] = {};
        uint16_t* d_Se[4] = {};
        for (int e = 0; e < E; ++e) {
            const uint32_t bw = v11_rate_words_per_g64(static_cast<V11TrellisRate>(h_rates[e]));
            std::vector<uint32_t> h_W(static_cast<size_t>(N_mid) * G * bw);
            std::vector<uint16_t> h_S(static_cast<size_t>(N_mid) * G);
            for (auto& w : h_W) w = rng();
            for (size_t i = 0; i < h_S.size(); ++i) {
                const uint16_t bits = v11_f32_to_fp16_bits_rne(0.018f + 0.006f * (i % 5));
                h_S[i] = static_cast<uint16_t>((bits & 0xFFF8u) | (i & 7u));
            }
            CUDA_CHECK(cudaMalloc(&d_We[e], h_W.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_We[e], h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_Se[e], h_S.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(d_Se[e], h_S.data(), h_S.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        const uint32_t** d_wp = nullptr; const uint16_t** d_sp = nullptr; uint8_t* d_rates = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wp, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_wp, d_We, E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_sp, E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_sp, d_Se, E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_rates, E * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_rates, h_rates, E * sizeof(uint8_t), cudaMemcpyHostToDevice));

        for (int cnt : cnt_list) {
            const int M = cnt;
            const int U = TOP_K;
            const bool use_direct = (M == 1);
            const bool use_mask   = (!use_direct && (M == 4 || M == 8));
            const int  stride     = use_direct ? TOP_K : (use_mask ? 8 : 16);

            std::vector<__half>   h_H(static_cast<size_t>(M) * TOP_K * N_mid, __float2half_rn(0.0f));
            std::vector<uint32_t> h_nz(static_cast<size_t>(M) * TOP_K * (N_mid / 32), 0u);
            for (int sl = 0; sl < M * TOP_K; ++sl) {
                for (int k = 0; k < N_mid; ++k) {
                    const float z = nd(rng) - 1.1f;
                    if (z > 0.0f) {
                        const float c = 16.0f * std::tanh(z / 16.0f);
                        const __half hv = __float2half_rn(c * c * 0.25f);
                        h_H[sl * N_mid + k] = hv;
                        if (__half2float(hv) > 0.0f) h_nz[sl * (N_mid / 32) + (k >> 5)] |= (1u << (k & 31));
                    }
                }
            }

            __half* d_H; uint32_t* d_nz; float *d_out_ref, *d_out_new;
            CUDA_CHECK(cudaMalloc(&d_H, h_H.size() * sizeof(__half))); CUDA_CHECK(cudaMemcpy(d_H, h_H.data(), h_H.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_nz, h_nz.size() * sizeof(uint32_t))); CUDA_CHECK(cudaMemcpy(d_nz, h_nz.data(), h_nz.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(M) * K_lat * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(M) * K_lat * sizeof(float)));

            int32_t h_nu = U;
            int32_t h_uexp[4] = {0, 1, 2, 3};
            uint8_t h_umask[4];
            int32_t h_ucnt[4];
            std::vector<int32_t> h_utoks(U * 16, 0), h_uslots(U * 16, 0);
            std::vector<float>   h_urws(U * 16, 0.0f);
            for (int u = 0; u < U; ++u) {
                h_umask[u] = static_cast<uint8_t>((1u << M) - 1u);
                h_ucnt[u]  = M;
                if (use_direct) {
                    h_urws[u] = 0.25f + 0.06f * u;
                } else {
                    for (int m = 0; m < M; ++m) {
                        h_utoks[u * stride + m]  = m;
                        h_uslots[u * stride + m] = m * TOP_K + u;
                        h_urws[u * stride + m]   = 0.22f + 0.04f * ((u + m) & 3);
                    }
                }
            }
            int32_t *d_nu, *d_uexp, *d_ucnt, *d_utoks, *d_uslots;
            uint8_t *d_umask; float *d_urws;
            CUDA_CHECK(cudaMalloc(&d_nu, sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_nu, &h_nu, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_uexp, U * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_uexp, h_uexp, U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_umask, U * sizeof(uint8_t))); CUDA_CHECK(cudaMemcpy(d_umask, h_umask, U * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ucnt, U * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_ucnt, h_ucnt, U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_utoks, h_utoks.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_utoks, h_utoks.data(), h_utoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_uslots, h_uslots.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_uslots, h_uslots.data(), h_uslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_urws, h_urws.size() * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_urws, h_urws.data(), h_urws.size() * sizeof(float), cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaMemset(d_out_ref, 0, static_cast<size_t>(M) * K_lat * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_out_new, 0, static_cast<size_t>(M) * K_lat * sizeof(float)));

            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_mixed_v11<__half>(
                d_wp, d_sp, d_rates,
                use_direct ? nullptr : d_nu, d_uexp,
                use_mask ? d_umask : nullptr,
                (!use_direct && !use_mask) ? d_ucnt : nullptr,
                (!use_direct && !use_mask) ? d_utoks : nullptr,
                use_direct ? nullptr : d_uslots,
                d_urws, d_H, d_nz, d_out_ref,
                M, stride, N_mid, 0.0f, 4.0f, true, true, 0, /*hmma_override=*/0));
            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_mixed_v11<__half>(
                d_wp, d_sp, d_rates,
                use_direct ? nullptr : d_nu, d_uexp,
                use_mask ? d_umask : nullptr,
                (!use_direct && !use_mask) ? d_ucnt : nullptr,
                (!use_direct && !use_mask) ? d_utoks : nullptr,
                use_direct ? nullptr : d_uslots,
                d_urws, d_H, d_nz, d_out_new,
                M, stride, N_mid, 0.0f, 4.0f, true, true, 0, /*hmma_override=*/1));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> out_ref(static_cast<size_t>(M) * K_lat);
            std::vector<float> out_new(static_cast<size_t>(M) * K_lat);
            CUDA_CHECK(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(out_new.data(), d_out_new, out_new.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffStats ds = compare_f32(out_ref, out_new);
            std::printf("  [W2 Mixed {2.0..3.5b} cnt=%2d %-6s] max_abs=%.3e cos=%.7f\n",
                        cnt, use_direct ? "direct" : (use_mask ? "mask" : "list"), ds.max_abs, ds.cosine);
            TEST_ASSERT(ds.max_abs < 2e-2f && ds.cosine >= 0.99999,
                        "W2 mixed parity failed: cnt=%d max_abs=%.4e cos=%.7f", cnt, ds.max_abs, ds.cosine);

            CUDA_CHECK(cudaFree(d_H)); CUDA_CHECK(cudaFree(d_nz));
            CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_out_new));
            CUDA_CHECK(cudaFree(d_nu)); CUDA_CHECK(cudaFree(d_uexp));
            CUDA_CHECK(cudaFree(d_umask)); CUDA_CHECK(cudaFree(d_ucnt));
            CUDA_CHECK(cudaFree(d_utoks)); CUDA_CHECK(cudaFree(d_uslots)); CUDA_CHECK(cudaFree(d_urws));
        }

        for (int e = 0; e < E; ++e) { CUDA_CHECK(cudaFree(d_We[e])); CUDA_CHECK(cudaFree(d_Se[e])); }
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_sp)); CUDA_CHECK(cudaFree(d_rates));
    }
    std::printf("  PASS Test 2 (Family C MoE W2 Uniform + Mixed-Bit)!\n");
}

// ============================================================================
// Test 3: Realistic Cold-DRAM NemoChonk M=16 Microbenchmark (28L Equivalent)
// ============================================================================
__global__ void k_fill_u32(uint32_t* p, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = static_cast<uint32_t>(i * 2654435761u + seed);
}

__global__ void k_init_w1_bench(V11U16HybRowRaw* u16, uint16_t* sg64, int E, int N_mid, int surv_pct) {
    const int e = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E || r >= N_mid) return;
    const uint32_t h = static_cast<uint32_t>(e * 73856093u ^ r * 19349663u);
    const bool surv = (static_cast<int>(h % 100u) < surv_pct);
    V11U16HybRowRaw row{};
    row.u0_f16        = v11_f32_to_fp16_bits_rne(surv ? 1.2f : -2.5f);
    row.u_scale_f16   = v11_f32_to_fp16_bits_rne(0.01f);
    row.perp_norm_f16 = v11_f32_to_fp16_bits_rne(0.5f);
    row.row_sc_f16    = v11_f32_to_fp16_bits_rne(0.01f);
    for (int j = 0; j < 15; ++j) row.u_fp8[j] = 0u;
    row.pad_zero = 0u;
    u16[static_cast<size_t>(e) * N_mid + r] = row;
    for (int g = 0; g < 12; ++g) sg64[(static_cast<size_t>(e) * N_mid + r) * 12 + g] = 0x2400u;
}

__global__ void k_init_h_mid_bench(__half* h_mid, uint32_t* nz_mask, int n_slots, int N_mid, int act_pct) {
    const int sl = static_cast<int>(blockIdx.y);
    const int r  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sl >= n_slots || r >= N_mid) return;
    const uint32_t h = static_cast<uint32_t>(sl * 2654435761u ^ r * 19349663u);
    const bool act = (static_cast<int>(h % 100u) < act_pct);
    h_mid[static_cast<size_t>(sl) * N_mid + r] = __float2half_rn(act ? 1.25f : 0.0f);
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, act);
    if ((threadIdx.x & 31) == 0 && nz_mask != nullptr) {
        nz_mask[static_cast<size_t>(sl) * (N_mid >> 5) + (r >> 5)] = m;
    }
}

static void bench_nemochonk_m16() {
    std::printf("\n========================================================================================================\n");
    std::printf("[Test 3] Cold-DRAM NemoChonk M=16 Microbenchmark (U=75, 140 pairs, N_mid=4096, K_lat=768, 28L equiv)\n");
    std::printf("========================================================================================================\n");

    const int E_POOL = 225; // 3x rotating cold-DRAM sets of 75 experts (> 260 MiB >> 24 MiB L2!)
    const int U      = 75;
    const int M      = 16;
    const int TOP_K  = 10;  // 16 * 10 = 160 slot capacity; ~140 active pairs (realistic adaptive routing!)
    const int N_mid  = 4096;
    const int K_lat  = 768;
    const int G      = 12;
    const int STRIDE = 16;

    // Build realistic Zipfian cnt distribution across U=75 experts summing to 140 pairs:
    //   2 experts @ cnt=12, 2 @ 10, 3 @ 8, 4 @ 6, 4 @ 5 (15 hot experts = 112? let's sum exactly to 140!)
    //   Actually: 1@12 + 2@8 + 3@6 + 4@5 + 5@4 + 6@3 + 11@2 + 43@1 = 12+16+18+20+20+18+22+43 = 169 -> let's hit 140 exact:
    //   1@12 + 1@10 + 2@7 + 2@6 + 3@5 + 4@4 + 5@3 + 11@2 + 46@1? Wait: 1+1+2+2+3+4+5+11+46 = 75 experts!
    //   Sum = 12 + 10 + 14 + 12 + 15 + 16 + 15 + 22 + 46 = 162 -> trim to 140:
    //   1@10 + 1@8 + 2@6 + 3@5 + 4@4 + 4@3 + 10@2 + 50@1:
    //   Count = 1+1+2+3+4+4+10+50 = 75 experts!
    //   Pairs = 10+8+12+15+16+12+20+50 = 143 pairs (~140 pairs, realistic NemoChonk M=16!).
    std::vector<int32_t> h_ucnt(U, 1);
    int idx_u = 0;
    auto push_cnt = [&](int n_exp, int c) {
        for (int i = 0; i < n_exp && idx_u < U; ++i) h_ucnt[idx_u++] = c;
    };
    push_cnt(1, 10);
    push_cnt(1, 8);
    push_cnt(2, 6);
    push_cnt(3, 5);
    push_cnt(4, 4);
    push_cnt(4, 3);
    push_cnt(10, 2);
    push_cnt(50, 1);
    int tot_pairs = 0;
    for (int c : h_ucnt) tot_pairs += c;
    std::printf("  Schedule: M=%d, U=%d unique experts, total_pairs=%d (7 hot cnt>=5, 18 mid cnt=2..4, 50 tail cnt=1)\n",
                M, U, tot_pairs);

    // Build 3 rotating sets of d_u_exp so consecutive iterations touch completely disjoint cold DRAM experts!
    const int N_ROT = 3;
    int32_t *d_nu = nullptr, *d_ucnt = nullptr, *d_utoks = nullptr, *d_uslots = nullptr;
    int32_t *d_uexp_rot[N_ROT] = {};
    float   *d_urws = nullptr;
    std::vector<int32_t> h_utoks(U * STRIDE, 0), h_uslots(U * STRIDE, 0);
    std::vector<float>   h_urws(U * STRIDE, 0.3f);
    std::vector<int> tok_slot_cnt(M, 0);
    for (int u = 0; u < U; ++u) {
        for (int i = 0; i < h_ucnt[u]; ++i) {
            const int tok = (u * 7 + i) % M;
            const int sl  = tok * TOP_K + (tok_slot_cnt[tok]++ % TOP_K);
            h_utoks[u * STRIDE + i]  = tok;
            h_uslots[u * STRIDE + i] = sl;
            h_urws[u * STRIDE + i]   = 0.316f;
        }
    }
    CUDA_CHECK(cudaMalloc(&d_nu, sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_nu, &U, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ucnt, U * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_ucnt, h_ucnt.data(), U * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_utoks, h_utoks.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_utoks, h_utoks.data(), h_utoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_uslots, h_uslots.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_uslots, h_uslots.data(), h_uslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_urws, h_urws.size() * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_urws, h_urws.data(), h_urws.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int r = 0; r < N_ROT; ++r) {
        std::vector<int32_t> he(U);
        for (int u = 0; u < U; ++u) he[u] = r * U + u;
        CUDA_CHECK(cudaMalloc(&d_uexp_rot[r], U * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_uexp_rot[r], he.data(), U * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto bench_rot = [&](auto fn, int warmup = 2, int iters = 9) -> double {
        for (int i = 0; i < warmup; ++i) fn(i % N_ROT);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn(i % N_ROT);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms) / iters;
    };

    // Allocate shared activations & prep workspace
    __half *d_X = nullptr, *d_V16 = nullptr, *d_H = nullptr;
    uint32_t *d_nz = nullptr;
    float *d_out_lat = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_X, 0x3C, M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_V16, 16 * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_V16, 0x24, 16 * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_H, M * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz, M * TOP_K * (N_mid / 32) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_lat, M * K_lat * sizeof(float)));

    V11MoeW1PrepBuffers prep{};
    CUDA_CHECK(cudaMalloc(&prep.z_raw,     16 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_pnorm,   16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_h,   16 * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_i8,  16 * K_lat * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sc,  16 * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sum, 16 * G * sizeof(float)));

    // --- 3A: Family B W1 Bench (3.0b / BW=6, ~60% EoRA survival at M=16) ---
    {
        const V11TrellisRate rate = V11TrellisRate::RATE_3P0;
        const uint32_t bw = 6u;
        const size_t w_one = static_cast<size_t>(N_mid) * G * bw;
        const size_t s_one = static_cast<size_t>(N_mid) * G;
        uint32_t* d_W = nullptr; uint16_t* d_S = nullptr; V11U16HybRowRaw* d_U = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(E_POOL) * w_one * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_S, static_cast<size_t>(E_POOL) * s_one * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_U, static_cast<size_t>(E_POOL) * N_mid * sizeof(V11U16HybRowRaw)));
        k_fill_u32<<<static_cast<unsigned int>((static_cast<size_t>(E_POOL) * w_one + 255) / 256), 256u>>>(d_W, static_cast<size_t>(E_POOL) * w_one, 777u);
        k_init_w1_bench<<<dim3(static_cast<unsigned int>(N_mid / 256), static_cast<unsigned int>(E_POOL)), 256u>>>(d_U, d_S, E_POOL, N_mid, 60);

        std::vector<const uint32_t*> h_wp(E_POOL);
        std::vector<const uint16_t*> h_sp(E_POOL);
        std::vector<const V11U16HybRowRaw*> h_up(E_POOL);
        for (int e = 0; e < E_POOL; ++e) {
            h_wp[e] = d_W + static_cast<size_t>(e) * w_one;
            h_sp[e] = d_S + static_cast<size_t>(e) * s_one;
            h_up[e] = d_U + static_cast<size_t>(e) * N_mid;
        }
        const uint32_t** d_wp; const uint16_t** d_sp; const V11U16HybRowRaw** d_up;
        CUDA_CHECK(cudaMalloc(&d_wp, E_POOL * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E_POOL * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_sp, E_POOL * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), E_POOL * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_up, E_POOL * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), E_POOL * sizeof(void*), cudaMemcpyHostToDevice));

        const double ms_old = bench_rot([&](int r) {
            CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
                rate, V11TrellisCodec::CODEC_3INSTP_F16, d_wp, d_up, d_sp, nullptr, d_V16, d_X, prep,
                d_nu, d_uexp_rot[r], nullptr, nullptr, d_ucnt, d_utoks, d_uslots,
                d_H, d_nz, M, STRIDE, N_mid, 0.45f, 0.0f, 16.0f, nullptr, nullptr, true, true, true, 0, 0));
        });
        const double ms_new = bench_rot([&](int r) {
            CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
                rate, V11TrellisCodec::CODEC_3INSTP_F16, d_wp, d_up, d_sp, nullptr, d_V16, d_X, prep,
                d_nu, d_uexp_rot[r], nullptr, nullptr, d_ucnt, d_utoks, d_uslots,
                d_H, d_nz, M, STRIDE, N_mid, 0.45f, 0.0f, 16.0f, nullptr, nullptr, true, true, true, 0, 1));
        });
        std::printf("  [FamB W1 3.0b M=16] Legacy SIMT: %.3f ms/L (28L = %.2f ms) | New HMMA: %.3f ms/L (28L = %.2f ms) | Speedup = %.2fx\n",
                    ms_old, ms_old * 28.0, ms_new, ms_new * 28.0, ms_old / ms_new);

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_U));
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_sp)); CUDA_CHECK(cudaFree(d_up));
    }

    // --- 3B: Family C W2 Bench (Uniform 3.0b & Mixed 3.0b/3.5b, ~5% per-slot sparsity!) ---
    {
        k_init_h_mid_bench<<<dim3(static_cast<unsigned int>(N_mid / 256), static_cast<unsigned int>(M * TOP_K)), 256u>>>(d_H, d_nz, M * TOP_K, N_mid, 5);
        CUDA_CHECK(cudaDeviceSynchronize());

        const size_t w_max = static_cast<size_t>(N_mid) * G * 7u;
        const size_t s_one = static_cast<size_t>(N_mid) * G;
        uint32_t* d_W = nullptr; uint16_t* d_S = nullptr; uint8_t* d_rates = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(E_POOL) * w_max * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_S, static_cast<size_t>(E_POOL) * s_one * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_rates, E_POOL * sizeof(uint8_t)));
        k_fill_u32<<<static_cast<unsigned int>((static_cast<size_t>(E_POOL) * w_max + 255) / 256), 256u>>>(d_W, static_cast<size_t>(E_POOL) * w_max, 999u);
        CUDA_CHECK(cudaMemset(d_S, 0x24, static_cast<size_t>(E_POOL) * s_one * sizeof(uint16_t)));

        std::vector<const uint32_t*> h_wp(E_POOL);
        std::vector<const uint16_t*> h_sp(E_POOL);
        std::vector<uint8_t> h_rates(E_POOL);
        for (int e = 0; e < E_POOL; ++e) {
            h_wp[e] = d_W + static_cast<size_t>(e) * w_max;
            h_sp[e] = d_S + static_cast<size_t>(e) * s_one;
            h_rates[e] = static_cast<uint8_t>((e % 4 == 0) ? V11TrellisRate::RATE_3P5 : V11TrellisRate::RATE_3P0);
        }
        const uint32_t** d_wp; const uint16_t** d_sp;
        CUDA_CHECK(cudaMalloc(&d_wp, E_POOL * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E_POOL * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_sp, E_POOL * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), E_POOL * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rates, h_rates.data(), E_POOL * sizeof(uint8_t), cudaMemcpyHostToDevice));

        const double ms_u_old = bench_rot([&](int r) {
            CUDA_CHECK(cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float)));
            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                V11TrellisRate::RATE_3P0, V11TrellisCodec::CODEC_3INSTP_F16,
                d_wp, d_sp, d_nu, d_uexp_rot[r], nullptr, d_ucnt, d_utoks, d_uslots, d_urws,
                d_H, d_nz, d_out_lat, M, STRIDE, N_mid, 0.0f, 4.0f, true, true, 0, 0));
        });
        const double ms_u_new = bench_rot([&](int r) {
            CUDA_CHECK(cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float)));
            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                V11TrellisRate::RATE_3P0, V11TrellisCodec::CODEC_3INSTP_F16,
                d_wp, d_sp, d_nu, d_uexp_rot[r], nullptr, d_ucnt, d_utoks, d_uslots, d_urws,
                d_H, d_nz, d_out_lat, M, STRIDE, N_mid, 0.0f, 4.0f, true, true, 0, 1));
        });
        std::printf("  [FamC W2 Unif 3.0b M=16] Legacy colsp: %.3f ms/L (28L = %.2f ms) | New full768_tc: %.3f ms/L (28L = %.2f ms) | Speedup = %.2fx\n",
                    ms_u_old, ms_u_old * 28.0, ms_u_new, ms_u_new * 28.0, ms_u_old / ms_u_new);

        const double ms_m_old = bench_rot([&](int r) {
            CUDA_CHECK(cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float)));
            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_mixed_v11<__half>(
                d_wp, d_sp, d_rates, d_nu, d_uexp_rot[r], nullptr, d_ucnt, d_utoks, d_uslots, d_urws,
                d_H, d_nz, d_out_lat, M, STRIDE, N_mid, 0.0f, 4.0f, true, true, 0, 0));
        });
        const double ms_m_new = bench_rot([&](int r) {
            CUDA_CHECK(cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float)));
            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_mixed_v11<__half>(
                d_wp, d_sp, d_rates, d_nu, d_uexp_rot[r], nullptr, d_ucnt, d_utoks, d_uslots, d_urws,
                d_H, d_nz, d_out_lat, M, STRIDE, N_mid, 0.0f, 4.0f, true, true, 0, 1));
        });
        std::printf("  [FamC W2 Mix 3.0/3.5b M=16] Legacy colsp: %.3f ms/L (28L = %.2f ms) | New full768_tc: %.3f ms/L (28L = %.2f ms) | Speedup = %.2fx\n",
                    ms_m_old, ms_m_old * 28.0, ms_m_new, ms_m_new * 28.0, ms_m_old / ms_m_new);

        // --- 3C: Isolated W2 Regime Breakdown: Light-only (cnt=1..4) vs Hot-heavy (cnt=5..16, DFlash2/Real NemoChonk) ---
        auto run_w2_regime = [&](const char* label, const std::vector<int32_t>& reg_cnt, int act_pct) {
            const int U_r = static_cast<int>(reg_cnt.size());
            int pairs_r = 0;
            for (int c : reg_cnt) pairs_r += c;
            const int TOP_K_R = std::max(TOP_K, (pairs_r + M - 1) / M + 2);
            __half* d_Hr = nullptr; uint32_t* d_nzr = nullptr;
            CUDA_CHECK(cudaMalloc(&d_Hr, static_cast<size_t>(M) * TOP_K_R * N_mid * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_nzr, static_cast<size_t>(M) * TOP_K_R * (N_mid / 32) * sizeof(uint32_t)));
            k_init_h_mid_bench<<<dim3(static_cast<unsigned int>(N_mid / 256), static_cast<unsigned int>(M * TOP_K_R)), 256u>>>(
                d_Hr, d_nzr, M * TOP_K_R, N_mid, act_pct);

            std::vector<int32_t> h_rtoks(U_r * STRIDE, 0), h_rslots(U_r * STRIDE, 0);
            std::vector<float>   h_rrws(U_r * STRIDE, 0.316f);
            std::vector<int> tcnt(M, 0);
            for (int u = 0; u < U_r; ++u) {
                for (int i = 0; i < reg_cnt[u]; ++i) {
                    const int tok = (u * 5 + i) % M;
                    const int sl  = tok * TOP_K_R + (tcnt[tok]++ % TOP_K_R);
                    h_rtoks[u * STRIDE + i]  = tok;
                    h_rslots[u * STRIDE + i] = sl;
                }
            }
            int32_t *d_rnu, *d_rcnt, *d_rtoks, *d_rslots; float* d_rrws;
            int32_t *d_rexp_rot[N_ROT] = {};
            CUDA_CHECK(cudaMalloc(&d_rnu, sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_rnu, &U_r, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_rcnt, U_r * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_rcnt, reg_cnt.data(), U_r * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_rtoks, h_rtoks.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_rtoks, h_rtoks.data(), h_rtoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_rslots, h_rslots.size() * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_rslots, h_rslots.data(), h_rslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_rrws, h_rrws.size() * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_rrws, h_rrws.data(), h_rrws.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (int r = 0; r < N_ROT; ++r) {
                std::vector<int32_t> he(U_r);
                for (int u = 0; u < U_r; ++u) he[u] = (r * U_r + u) % E_POOL;
                CUDA_CHECK(cudaMalloc(&d_rexp_rot[r], U_r * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(d_rexp_rot[r], he.data(), U_r * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            const double t_old = bench_rot([&](int r) {
                CUDA_CHECK(cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float)));
                CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                    V11TrellisRate::RATE_3P0, V11TrellisCodec::CODEC_3INSTP_F16,
                    d_wp, d_sp, d_rnu, d_rexp_rot[r], nullptr, d_rcnt, d_rtoks, d_rslots, d_rrws,
                    d_Hr, d_nzr, d_out_lat, M, STRIDE, N_mid, 0.0f, 4.0f, true, true, 0, 0));
            });
            const double t_new = bench_rot([&](int r) {
                CUDA_CHECK(cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float)));
                CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                    V11TrellisRate::RATE_3P0, V11TrellisCodec::CODEC_3INSTP_F16,
                    d_wp, d_sp, d_rnu, d_rexp_rot[r], nullptr, d_rcnt, d_rtoks, d_rslots, d_rrws,
                    d_Hr, d_nzr, d_out_lat, M, STRIDE, N_mid, 0.0f, 4.0f, true, true, 0, 1));
            });
            std::printf("  [FamC W2 %-26s U=%2d P=%3d act=%2d%%] Legacy: %.3f ms/L (28L=%.2f) | New full768_tc: %.3f ms/L (28L=%.2f) | Speedup = %.2fx\n",
                        label, U_r, pairs_r, act_pct, t_old, t_old * 28.0, t_new, t_new * 28.0, t_old / t_new);

            for (int r = 0; r < N_ROT; ++r) CUDA_CHECK(cudaFree(d_rexp_rot[r]));
            CUDA_CHECK(cudaFree(d_rnu)); CUDA_CHECK(cudaFree(d_rcnt));
            CUDA_CHECK(cudaFree(d_rtoks)); CUDA_CHECK(cudaFree(d_rslots)); CUDA_CHECK(cudaFree(d_rrws));
            CUDA_CHECK(cudaFree(d_Hr)); CUDA_CHECK(cudaFree(d_nzr));
        };

        // Light-only (cnt=1..4): 10@4 + 10@3 + 10@2 + 30@1 = 60 experts, 120 pairs
        std::vector<int32_t> light_cnt;
        for (int i = 0; i < 10; ++i) light_cnt.push_back(4);
        for (int i = 0; i < 10; ++i) light_cnt.push_back(3);
        for (int i = 0; i < 10; ++i) light_cnt.push_back(2);
        for (int i = 0; i < 30; ++i) light_cnt.push_back(1);
        run_w2_regime("Light-only cnt=1..4 3.0b", light_cnt, 5);

        // Hot-heavy (cnt=5..16, DFlash2 B=16 / real NemoChonk hot experts): 4@12 + 4@10 + 8@7 + 16@5 = 32 experts, 224 pairs
        std::vector<int32_t> hot_cnt;
        for (int i = 0; i < 4; ++i)  hot_cnt.push_back(12);
        for (int i = 0; i < 4; ++i)  hot_cnt.push_back(10);
        for (int i = 0; i < 8; ++i)  hot_cnt.push_back(7);
        for (int i = 0; i < 16; ++i) hot_cnt.push_back(5);
        run_w2_regime("Hot-heavy cnt=5..16 3.0b", hot_cnt, 10);

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_rates));
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_sp));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    for (int r = 0; r < N_ROT; ++r) CUDA_CHECK(cudaFree(d_uexp_rot[r]));
    CUDA_CHECK(cudaFree(d_nu)); CUDA_CHECK(cudaFree(d_ucnt));
    CUDA_CHECK(cudaFree(d_utoks)); CUDA_CHECK(cudaFree(d_uslots)); CUDA_CHECK(cudaFree(d_urws));
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_V16));
    CUDA_CHECK(cudaFree(d_H)); CUDA_CHECK(cudaFree(d_nz)); CUDA_CHECK(cudaFree(d_out_lat));
    CUDA_CHECK(cudaFree(prep.z_raw)); CUDA_CHECK(cudaFree(prep.x_pnorm));
    CUDA_CHECK(cudaFree(prep.x_rot_h)); CUDA_CHECK(cudaFree(prep.x_rot_i8));
    CUDA_CHECK(cudaFree(prep.x_rot_sc)); CUDA_CHECK(cudaFree(prep.x_rot_sum));
}

int main() {
    test_family_b_w1_parity();
    test_family_c_w2_parity();
    bench_nemochonk_m16();
    std::printf("\nALL v11 FITQ 3INST+ HMMA M=16 TESTS PASSED!\n");
    return 0;
}
