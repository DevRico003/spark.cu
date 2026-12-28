// ============================================================================
// Standalone CUDA Unit Test for spark.cu v11 12K+ Prefill Core Breakthroughs:
//   Test 1: Direct WideResid -> WHT16-NVFP4 Emission (SPARK_V11_PF_WR_WHT16_NV4)
//           Compares `launch_wide_residual_write_and_read_i8` (T=512 generic &
//           T=1024 v107 fast path) + `launch_wide_residual_write_and_dual_read_i8`
//           (T=1024 v107 dual-read Path A MXFP8 + Path B WHT16-NVFP4) +
//           `launch_wide_residual_read_rmsnorm_i8` (T=512) against reference
//           WideResid -> BF16 -> `launch_fused_wht16_to_nvfp4(fixed_amax=256.0f)`.
//           Verifies BIT-FOR-BIT match (0 differing bytes in E2M1 & 128x4 swizzled
//           UE4M3 scales + exact global scale + max dequant err < 1e-4!).
//   Test 2: Split-2 `qkvz_hi` (ldc=9216) `launch_gdp_prefill_96cta_wy` vs
//           contiguous `ldc=18432` for T=512 (both `allow_ring=true` and
//           `allow_ring=false`, non-zero initial S/conv state).
//           Verifies BIT-FOR-BIT `0.000e+00` match on y_out, S_state, conv_q/k/v!
//   Test 3: Native `w2_col_t128` 2D TMA MoE Prefill W2 (`w2_is_t128=true`) vs
//           unpacked `col_out` W2 (`w2_is_t128=false`) across ALL 4 W2 launchers:
//             - launch_moe_prefill_w2_col_omma_bn256_v107 (with & without Dual-TMA H)
//             - launch_moe_prefill_w2_col_omma_v106 (BM=256)
//             - launch_moe_prefill_w2_col_omma_ws_v10_bm256
//             - launch_moe_prefill_w2_col_omma_v9_s2
//           Verifies `max_abs_err == 0.0` (`0.000e+00`)!
//
// Build on Spark GB10 (CUDA 13.0, sm_121a):
//   make test_v11_prefill_12k
// ============================================================================

#include "kernels_misc.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_pdl_gdp_v8.cuh"
#include "kernels_prefill_v8.cuh"
#include "prefill_nvfp4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk;
using namespace chonk::kernels;

#define CHECK_CUDA(expr)                                                                        \
    do {                                                                                        \
        cudaError_t _e = (expr);                                                                \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",                           \
                         static_cast<int>(_e), cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return INFINITY;
        mx = std::fmax(mx, std::fabs(fa - fb));
    }
    return mx;
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        mx = std::fmax(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// Dequantize one NVFP4 tensor (E2M1 [rows, K/2] + 128x4 swizzled UE4M3 scales + global_scale)
// and compute max abs diff vs another NVFP4 tensor.
float max_dequant_diff_nvfp4(
    const std::vector<uint8_t>& e_got, const std::vector<uint8_t>& s_got, float gs_got,
    const std::vector<uint8_t>& e_ref, const std::vector<uint8_t>& s_ref, float gs_ref,
    int rows, int K) {
    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(nvfp4_pad4(k_blocks));
    float mx = 0.0f;
    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const size_t soff = nvfp4_scale_offset(r, kb, k_blocks_padded);
            __nv_fp8_e4m3 fg, fr;
            fg.__x = s_got[soff];
            fr.__x = s_ref[soff];
            const float sc_g = gs_got * static_cast<float>(fg);
            const float sc_r = gs_ref * static_cast<float>(fr);
            const size_t base = (static_cast<size_t>(r) * static_cast<size_t>(K) >> 1) +
                                static_cast<size_t>(kb) * 8u;
            for (int b = 0; b < 8; ++b) {
                const uint8_t bg = e_got[base + b];
                const uint8_t br = e_ref[base + b];
                const float g0 = sc_g * kE2M1Lut[bg & 0xFu];
                const float g1 = sc_g * kE2M1Lut[bg >> 4];
                const float r0 = sc_r * kE2M1Lut[br & 0xFu];
                const float r1 = sc_r * kE2M1Lut[br >> 4];
                mx = std::fmax(mx, std::fabs(g0 - r0));
                mx = std::fmax(mx, std::fabs(g1 - r1));
            }
        }
    }
    return mx;
}

// ============================================================================
// TEST 1: Direct WideResid -> WHT16-NVFP4 Emission
// ============================================================================
bool run_test1_wr_wht16_nv4() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 1] Direct WideResid -> WHT16-NVFP4 Emission\n");
    std::printf("====================================================================\n");

    constexpr int D = 3072;
    constexpr int n_g = D / 32;
    constexpr float eps = 1e-5f;
    constexpr float max_forget = 0.1f;
    constexpr float fixed_amax = 256.0f;

    bool all_ok = true;
    const int test_Ts[] = {512, 1024};

    for (int T : test_Ts) {
        std::mt19937 rng(0x11C0DE00u + static_cast<uint32_t>(T));
        const size_t td = static_cast<size_t>(T) * D;
        const size_t streams_i8_bytes = td * 3u;
        const size_t streams_sc_elems = static_cast<size_t>(T) * 3u * n_g;
        const size_t nv4_data_sz  = nvfp4_data_bytes(T, D);
        const size_t nv4_scale_sz = nvfp4_scale_bytes(T, D);

        std::vector<__nv_bfloat16> h_x0(td), h_upd(td), h_ext(td);
        std::vector<__nv_bfloat16> h_norm_a(D), h_norm_b(D);
        std::vector<__nv_bfloat16> h_wl(3), h_rl(3), h_rd_a(3), h_rd_b(3);
        fill_rand_bf16(h_x0,     rng, -1.5f, 1.5f);
        fill_rand_bf16(h_upd,    rng, -0.8f, 0.8f);
        fill_rand_bf16(h_ext,    rng, -0.5f, 0.5f);
        fill_rand_bf16(h_norm_a, rng,  0.4f, 1.8f);
        fill_rand_bf16(h_norm_b, rng,  0.4f, 1.8f);
        fill_rand_bf16(h_wl,     rng, -0.5f, 0.5f);
        fill_rand_bf16(h_rl,     rng, -0.5f, 0.5f);
        fill_rand_bf16(h_rd_a,   rng, -0.5f, 0.5f);
        fill_rand_bf16(h_rd_b,   rng, -0.5f, 0.5f);

        __nv_bfloat16 *d_x0 = nullptr, *d_upd = nullptr, *d_ext = nullptr;
        __nv_bfloat16 *d_na = nullptr, *d_nb = nullptr;
        __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_rda = nullptr, *d_rdb = nullptr;
        __nv_bfloat16 *d_y_ref = nullptr, *d_ya_ref = nullptr;
        int8_t *d_si8_init = nullptr, *d_si8_ref = nullptr, *d_si8_got = nullptr;
        __half *d_ssc_init = nullptr, *d_ssc_ref = nullptr, *d_ssc_got = nullptr;
        uint8_t *d_e_ref = nullptr, *d_s_ref = nullptr;
        uint8_t *d_e_got = nullptr, *d_s_got = nullptr;
        float *d_gs_ref = nullptr, *d_gs_got = nullptr;
        uint8_t *d_sc_e4m3_a = nullptr, *d_sc_sf_a = nullptr;

        CHECK_CUDA(cudaMalloc(&d_x0, td * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_upd, td * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ext, td * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_na, D * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_nb, D * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_wl, 3 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rl, 3 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rda, 3 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rdb, 3 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref, td * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ya_ref, td * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_si8_init, streams_i8_bytes));
        CHECK_CUDA(cudaMalloc(&d_si8_ref, streams_i8_bytes));
        CHECK_CUDA(cudaMalloc(&d_si8_got, streams_i8_bytes));
        CHECK_CUDA(cudaMalloc(&d_ssc_init, streams_sc_elems * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_ssc_ref, streams_sc_elems * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_ssc_got, streams_sc_elems * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_e_ref, nv4_data_sz));
        CHECK_CUDA(cudaMalloc(&d_s_ref, nv4_scale_sz));
        CHECK_CUDA(cudaMalloc(&d_e_got, nv4_data_sz));
        CHECK_CUDA(cudaMalloc(&d_s_got, nv4_scale_sz));
        CHECK_CUDA(cudaMalloc(&d_gs_ref, sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gs_got, sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc_e4m3_a, td));
        CHECK_CUDA(cudaMalloc(&d_sc_sf_a, static_cast<size_t>((T + 127) & ~127) * ((D / 32 + 3) & ~3)));

        CHECK_CUDA(cudaMemcpy(d_x0, h_x0.data(), td * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_upd, h_upd.data(), td * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ext, h_ext.data(), td * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_na, h_norm_a.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nb, h_norm_b.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wl, h_wl.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rl, h_rl.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rda, h_rd_a.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rdb, h_rd_b.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        launch_wide_residual_init_i8_from_bf16(d_x0, d_si8_init, d_ssc_init, D, T, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        auto check_nv4 = [&](const char* tag) -> bool {
            std::vector<uint8_t> he_ref(nv4_data_sz), hs_ref(nv4_scale_sz);
            std::vector<uint8_t> he_got(nv4_data_sz), hs_got(nv4_scale_sz);
            float gs_ref = 0.0f, gs_got = 0.0f;
            CHECK_CUDA(cudaMemcpy(he_ref.data(), d_e_ref, nv4_data_sz, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs_ref.data(), d_s_ref, nv4_scale_sz, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(he_got.data(), d_e_got, nv4_data_sz, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs_got.data(), d_s_got, nv4_scale_sz, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&gs_ref, d_gs_ref, sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&gs_got, d_gs_got, sizeof(float), cudaMemcpyDeviceToHost));
            size_t e_diffs = 0, s_diffs = 0;
            for (size_t i = 0; i < nv4_data_sz; ++i)  if (he_ref[i] != he_got[i]) ++e_diffs;
            for (size_t i = 0; i < nv4_scale_sz; ++i) if (hs_ref[i] != hs_got[i]) ++s_diffs;
            const float gs_err = std::fabs(gs_ref - gs_got);
            const float dq_err = max_dequant_diff_nvfp4(he_got, hs_got, gs_got, he_ref, hs_ref, gs_ref, T, D);
            const bool ok = (e_diffs == 0 && s_diffs == 0 && gs_err == 0.0f && dq_err < 1e-4f);
            std::printf("  %-34s T=%4d: e2m1_diffs=%zu sf_diffs=%zu gs_err=%.3e max_dq_err=%.3e -> %s\n",
                        tag, T, e_diffs, s_diffs, gs_err, dq_err, ok ? "PASS" : "FAIL");
            return ok;
        };

        // 1a. Read-only WideResid -> WHT16-NVFP4
        launch_wide_residual_read_rmsnorm_i8(
            d_si8_init, d_ssc_init, d_rdb, d_nb, d_y_ref, D, eps, T, nullptr);
        launch_fused_wht16_to_nvfp4(
            d_y_ref, d_e_ref, reinterpret_cast<__nv_fp8_e4m3*>(d_s_ref), d_gs_ref,
            T, D, nullptr, fixed_amax, T, nullptr, nullptr, 1.0f);
        CHECK_CUDA(cudaMemset(d_e_got, 0xAA, nv4_data_sz));
        CHECK_CUDA(cudaMemset(d_s_got, 0xAA, nv4_scale_sz));
        launch_wide_residual_read_rmsnorm_i8(
            d_si8_init, d_ssc_init, d_rdb, d_nb, nullptr, D, eps, T, nullptr,
            nullptr, nullptr, T, nullptr, nullptr, d_e_got, d_s_got, d_gs_got, fixed_amax);
        CHECK_CUDA(cudaDeviceSynchronize());
        all_ok &= check_nv4("read_rmsnorm_i8 -> WHT16-NV4");

        // 1b. Fused write_and_read WideResid -> WHT16-NVFP4 (Y_out=nullptr)
        CHECK_CUDA(cudaMemcpy(d_si8_ref, d_si8_init, streams_i8_bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_ssc_ref, d_ssc_init, streams_sc_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_si8_got, d_si8_init, streams_i8_bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_ssc_got, d_ssc_init, streams_sc_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
        launch_wide_residual_write_and_read_i8(
            d_si8_ref, d_ssc_ref, d_upd, d_ext, d_wl, d_rl, max_forget,
            d_rdb, d_nb, d_y_ref, D, eps, T, nullptr, false);
        launch_fused_wht16_to_nvfp4(
            d_y_ref, d_e_ref, reinterpret_cast<__nv_fp8_e4m3*>(d_s_ref), d_gs_ref,
            T, D, nullptr, fixed_amax, T, nullptr, nullptr, 1.0f);
        CHECK_CUDA(cudaMemset(d_e_got, 0xAA, nv4_data_sz));
        CHECK_CUDA(cudaMemset(d_s_got, 0xAA, nv4_scale_sz));
        launch_wide_residual_write_and_read_i8(
            d_si8_got, d_ssc_got, d_upd, d_ext, d_wl, d_rl, max_forget,
            d_rdb, d_nb, nullptr, D, eps, T, nullptr, false,
            nullptr, nullptr, T, nullptr, nullptr, d_e_got, d_s_got, d_gs_got, fixed_amax);
        CHECK_CUDA(cudaDeviceSynchronize());
        all_ok &= check_nv4("write_and_read_i8 -> WHT16-NV4");

        // 1c. Fused write_and_dual_read WideResid: Path A = Shortcut MXFP8, Path B = WHT16-NVFP4!
        CHECK_CUDA(cudaMemcpy(d_si8_ref, d_si8_init, streams_i8_bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_ssc_ref, d_ssc_init, streams_sc_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_si8_got, d_si8_init, streams_i8_bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_ssc_got, d_ssc_init, streams_sc_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
        launch_wide_residual_write_and_dual_read_i8(
            d_si8_ref, d_ssc_ref, d_upd, d_ext, d_wl, d_rl, max_forget,
            d_rda, d_na, d_ya_ref, d_rdb, d_nb, d_y_ref, D, eps, T, nullptr, false);
        launch_fused_wht16_to_nvfp4(
            d_y_ref, d_e_ref, reinterpret_cast<__nv_fp8_e4m3*>(d_s_ref), d_gs_ref,
            T, D, nullptr, fixed_amax, T, nullptr, nullptr, 1.0f);
        CHECK_CUDA(cudaMemset(d_e_got, 0xAA, nv4_data_sz));
        CHECK_CUDA(cudaMemset(d_s_got, 0xAA, nv4_scale_sz));
        launch_wide_residual_write_and_dual_read_i8(
            d_si8_got, d_ssc_got, d_upd, d_ext, d_wl, d_rl, max_forget,
            d_rda, d_na, nullptr, d_rdb, d_nb, nullptr, D, eps, T, nullptr, false,
            nullptr, nullptr, T, nullptr, nullptr, nullptr,
            d_sc_e4m3_a, d_sc_sf_a, d_e_got, d_s_got, d_gs_got, fixed_amax);
        CHECK_CUDA(cudaDeviceSynchronize());
        all_ok &= check_nv4("dual_read_i8(scMXFP8+B_NV4)");

        cudaFree(d_x0); cudaFree(d_upd); cudaFree(d_ext);
        cudaFree(d_na); cudaFree(d_nb);
        cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_rda); cudaFree(d_rdb);
        cudaFree(d_y_ref); cudaFree(d_ya_ref);
        cudaFree(d_si8_init); cudaFree(d_si8_ref); cudaFree(d_si8_got);
        cudaFree(d_ssc_init); cudaFree(d_ssc_ref); cudaFree(d_ssc_got);
        cudaFree(d_e_ref); cudaFree(d_s_ref);
        cudaFree(d_e_got); cudaFree(d_s_got);
        cudaFree(d_gs_ref); cudaFree(d_gs_got);
        cudaFree(d_sc_e4m3_a); cudaFree(d_sc_sf_a);
    }
    return all_ok;
}

// ============================================================================
// TEST 2: Split-2 `qkvz_hi` (ldc=9216) `launch_gdp_prefill_96cta_wy` vs ldc=18432
// ============================================================================
bool run_test2_gdp_split2_wy() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 2] Split-2 qkvz_hi launch_gdp_prefill_96cta_wy (T=512)\n");
    std::printf("====================================================================\n");

    constexpr int T = 512;
    constexpr int H = 24;
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int PHH = 3;
    constexpr int QKVZ_FULL = 18432;
    constexpr int QKVZ_HALF = 9216;
    constexpr int AB_DIM    = 96;

    constexpr size_t S_ELEMS  = H * DV * DK;
    constexpr size_t CQ_ELEMS = H * 3 * DK;
    constexpr size_t CK_ELEMS = H * 3 * PHH * DK;
    constexpr size_t CV_ELEMS = H * 3 * PHH * DV;
    constexpr size_t Y_ELEMS  = static_cast<size_t>(T) * H * DV;

    std::mt19937 rng(0x22CAFE00u);

    std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(T) * QKVZ_FULL);
    std::vector<__nv_bfloat16> h_qkvz_lo(static_cast<size_t>(T) * QKVZ_HALF);
    std::vector<__nv_bfloat16> h_qkvz_hi(static_cast<size_t>(T) * QKVZ_HALF);
    std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(T) * AB_DIM);
    std::vector<__nv_bfloat16> h_qcw(H * DK * 4), h_kcw(H * PHH * DK * 4), h_vcw(H * PHH * DV * 4);
    std::vector<__nv_bfloat16> h_A(H), h_dt(H), h_on(H * DV);
    std::vector<float> h_S0(S_ELEMS);
    std::vector<__nv_bfloat16> h_cq0(CQ_ELEMS), h_ck0(CK_ELEMS), h_cv0(CV_ELEMS);

    fill_rand_bf16(h_qkvz, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_ab,   rng, -1.0f, 1.0f);
    fill_rand_bf16(h_qcw,  rng, -0.35f, 0.35f);
    fill_rand_bf16(h_kcw,  rng, -0.35f, 0.35f);
    fill_rand_bf16(h_vcw,  rng, -0.35f, 0.35f);
    fill_rand_bf16(h_A,    rng, -2.5f, -0.5f);
    fill_rand_bf16(h_dt,   rng, -1.5f,  0.5f);
    fill_rand_bf16(h_on,   rng,  0.5f,  1.5f);
    fill_rand_f32(h_S0,    rng, -0.3f,  0.3f);
    fill_rand_bf16(h_cq0,  rng, -0.5f,  0.5f);
    fill_rand_bf16(h_ck0,  rng, -0.5f,  0.5f);
    fill_rand_bf16(h_cv0,  rng, -0.5f,  0.5f);

    // Split [T, 18432] -> lo [T, 9216] + hi [T, 9216]
    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* src = h_qkvz.data() + static_cast<size_t>(t) * QKVZ_FULL;
        std::memcpy(h_qkvz_lo.data() + static_cast<size_t>(t) * QKVZ_HALF, src,             QKVZ_HALF * sizeof(__nv_bfloat16));
        std::memcpy(h_qkvz_hi.data() + static_cast<size_t>(t) * QKVZ_HALF, src + QKVZ_HALF, QKVZ_HALF * sizeof(__nv_bfloat16));
    }

    __nv_bfloat16 *d_qkvz = nullptr, *d_qkvz_lo = nullptr, *d_qkvz_hi = nullptr, *d_ab = nullptr;
    __nv_bfloat16 *d_qcw = nullptr, *d_kcw = nullptr, *d_vcw = nullptr;
    __nv_bfloat16 *d_A = nullptr, *d_dt = nullptr, *d_on = nullptr;
    float *d_S_ref = nullptr, *d_S_got = nullptr;
    __nv_bfloat16 *d_cq_ref = nullptr, *d_ck_ref = nullptr, *d_cv_ref = nullptr, *d_y_ref = nullptr;
    __nv_bfloat16 *d_cq_got = nullptr, *d_ck_got = nullptr, *d_cv_got = nullptr, *d_y_got = nullptr;

    CHECK_CUDA(cudaMalloc(&d_qkvz,    h_qkvz.size()    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qkvz_lo, h_qkvz_lo.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qkvz_hi, h_qkvz_hi.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ab,      h_ab.size()      * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qcw,     h_qcw.size()     * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kcw,     h_kcw.size()     * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vcw,     h_vcw.size()     * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_A,       h_A.size()       * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dt,      h_dt.size()      * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_on,      h_on.size()      * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_S_ref,   S_ELEMS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S_got,   S_ELEMS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cq_ref,  CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_ref,  CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_ref,  CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_ref,   Y_ELEMS  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cq_got,  CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_got,  CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_got,  CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_got,   Y_ELEMS  * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_qkvz,    h_qkvz.data(),    h_qkvz.size()    * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qkvz_lo, h_qkvz_lo.data(), h_qkvz_lo.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qkvz_hi, h_qkvz_hi.data(), h_qkvz_hi.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ab,      h_ab.data(),      h_ab.size()      * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qcw,     h_qcw.data(),     h_qcw.size()     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kcw,     h_kcw.data(),     h_kcw.size()     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vcw,     h_vcw.data(),     h_vcw.size()     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A,       h_A.data(),       h_A.size()       * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt,      h_dt.data(),      h_dt.size()      * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_on,      h_on.data(),      h_on.size()      * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const bool ring_modes[] = {true, false};
    for (bool allow_ring : ring_modes) {
        CHECK_CUDA(cudaMemcpy(d_S_ref,  h_S0.data(),  S_ELEMS  * sizeof(float),         cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cq_ref, h_cq0.data(), CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ck_ref, h_ck0.data(), CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv_ref, h_cv0.data(), CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_y_ref,  0, Y_ELEMS * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaMemcpy(d_S_got,  h_S0.data(),  S_ELEMS  * sizeof(float),         cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cq_got, h_cq0.data(), CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ck_got, h_ck0.data(), CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv_got, h_cv0.data(), CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_y_got,  0, Y_ELEMS * sizeof(__nv_bfloat16)));

        // Reference: contiguous ldc=18432, qkvz_hi=nullptr
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_A, d_dt, d_on,
            d_S_ref, d_cq_ref, d_ck_ref, d_cv_ref, d_y_ref,
            T, false, nullptr, QKVZ_FULL, AB_DIM,
            -1, nullptr, nullptr, nullptr, nullptr, allow_ring));

        // Split-2: lo [T, 9216] + hi [T, 9216], qkvz_stride=9216
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz_lo, d_ab, d_qcw, d_kcw, d_vcw, d_A, d_dt, d_on,
            d_S_got, d_cq_got, d_ck_got, d_cv_got, d_y_got,
            T, false, nullptr, QKVZ_HALF, AB_DIM,
            -1, nullptr, nullptr, nullptr, nullptr, allow_ring,
            nullptr, nullptr, nullptr, 0, false, d_qkvz_hi));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(Y_ELEMS), hy_got(Y_ELEMS);
        std::vector<__nv_bfloat16> hcq_ref(CQ_ELEMS), hcq_got(CQ_ELEMS);
        std::vector<__nv_bfloat16> hck_ref(CK_ELEMS), hck_got(CK_ELEMS);
        std::vector<__nv_bfloat16> hcv_ref(CV_ELEMS), hcv_got(CV_ELEMS);
        std::vector<float> hS_ref(S_ELEMS), hS_got(S_ELEMS);

        CHECK_CUDA(cudaMemcpy(hy_ref.data(),  d_y_ref,  Y_ELEMS  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_got.data(),  d_y_got,  Y_ELEMS  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq_ref.data(), d_cq_ref, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq_got.data(), d_cq_got, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck_ref.data(), d_ck_ref, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck_got.data(), d_ck_got, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv_ref.data(), d_cv_ref, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv_got.data(), d_cv_got, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hS_ref.data(),  d_S_ref,  S_ELEMS  * sizeof(float),         cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hS_got.data(),  d_S_got,  S_ELEMS  * sizeof(float),         cudaMemcpyDeviceToHost));

        const float ey  = max_abs_diff_bf16(hy_ref,  hy_got);
        const float eS  = max_abs_diff_f32(hS_ref,   hS_got);
        const float ecq = max_abs_diff_bf16(hcq_ref, hcq_got);
        const float eck = max_abs_diff_bf16(hck_ref, hck_got);
        const float ecv = max_abs_diff_bf16(hcv_ref, hcv_got);
        const bool ok = (ey == 0.0f && eS == 0.0f && ecq == 0.0f && eck == 0.0f && ecv == 0.0f);
        std::printf("  96cta_wy allow_ring=%d: y=%.3e S=%.3e cq=%.3e ck=%.3e cv=%.3e -> %s\n",
                    allow_ring ? 1 : 0, ey, eS, ecq, eck, ecv, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    cudaFree(d_qkvz); cudaFree(d_qkvz_lo); cudaFree(d_qkvz_hi); cudaFree(d_ab);
    cudaFree(d_qcw); cudaFree(d_kcw); cudaFree(d_vcw);
    cudaFree(d_A); cudaFree(d_dt); cudaFree(d_on);
    cudaFree(d_S_ref); cudaFree(d_S_got);
    cudaFree(d_cq_ref); cudaFree(d_ck_ref); cudaFree(d_cv_ref); cudaFree(d_y_ref);
    cudaFree(d_cq_got); cudaFree(d_ck_got); cudaFree(d_cv_got); cudaFree(d_y_got);
    return all_ok;
}

// ============================================================================
// TEST 3: Native `w2_col_t128` 2D TMA MoE Prefill W2 vs Unpacked `col_out` W2
// ============================================================================
bool run_test3_w2_t128_tma() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 3] Native w2_col_t128 2D TMA MoE Prefill W2 vs col_out W2\n");
    std::printf("====================================================================\n");

    constexpr int E     = 16;
    constexpr int T     = 512;
    constexpr int TOP_K = 1; // 1 expert/token -> zero atomic-order nondeterminism -> exact 0.000e+00!
    constexpr int N_lat = 768;
    constexpr int K_mid = 4096;
    constexpr int P     = T * TOP_K;
    constexpr int KG    = K_mid / 32;   // 128
    constexpr int KG4   = K_mid / 128;  // 32

    std::mt19937 rng(0x33BEEF00u);
    const size_t w2_bytes  = static_cast<size_t>(E) * K_mid * (N_lat / 2);
    const size_t s2b_bytes = static_cast<size_t>(E) * N_lat;
    const size_t s2d_bytes = static_cast<size_t>(E) * KG4 * N_lat;
    const size_t h_bytes   = static_cast<size_t>(P) * (K_mid / 2);
    const size_t sh_bytes  = static_cast<size_t>(P) * KG;
    const size_t y_elems   = static_cast<size_t>(T) * N_lat;

    std::vector<uint8_t> h_w2_col(w2_bytes);
    std::vector<uint8_t> h_s2_base(s2b_bytes);
    std::vector<uint8_t> h_s2_del(s2d_bytes);
    std::vector<uint8_t> h_H_fp4(h_bytes);
    std::vector<uint8_t> h_SH(sh_bytes);
    std::vector<int32_t> h_topk_ids(P);
    std::vector<float>   h_topk_w(P);

    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_base(122, 129);
    std::uniform_int_distribution<int> dist_sh(122, 130);
    std::uniform_real_distribution<float> dist_rw(0.2f, 1.0f);

    for (auto& b : h_w2_col)  b = static_cast<uint8_t>(dist_u8(rng));
    for (auto& b : h_s2_base) b = static_cast<uint8_t>(dist_base(rng));
    for (auto& b : h_s2_del)  b = static_cast<uint8_t>(dist_u8(rng));
    for (auto& b : h_H_fp4)   b = static_cast<uint8_t>(dist_u8(rng));
    for (auto& b : h_SH)      b = static_cast<uint8_t>(dist_sh(rng));
    for (int t = 0; t < T; ++t) {
        h_topk_ids[t] = (t * 7 + (t >> 3)) % E;
        h_topk_w[t]   = dist_rw(rng);
    }

    uint8_t *d_w2_col = nullptr, *d_w2_t128 = nullptr;
    uint8_t *d_s2_base = nullptr, *d_s2_del = nullptr;
    uint8_t *d_H = nullptr, *d_SH = nullptr;
    int32_t *d_topk_ids = nullptr, *d_exp_off = nullptr, *d_sorted_tok = nullptr;
    uint32_t *d_tile_off = nullptr, *d_num_tiles = nullptr;
    float *d_topk_w = nullptr, *d_sorted_w = nullptr;
    MoeWsTileMetaV10 *d_tiles = nullptr;
    float *d_Y_ref = nullptr, *d_Y_got = nullptr;

    const int max_tiles = E + (P + 127) / 128;
    CHECK_CUDA(cudaMalloc(&d_w2_col,     w2_bytes));
    CHECK_CUDA(cudaMalloc(&d_w2_t128,    w2_bytes));
    CHECK_CUDA(cudaMalloc(&d_s2_base,    s2b_bytes));
    CHECK_CUDA(cudaMalloc(&d_s2_del,     s2d_bytes));
    CHECK_CUDA(cudaMalloc(&d_H,          h_bytes));
    CHECK_CUDA(cudaMalloc(&d_SH,         sh_bytes));
    CHECK_CUDA(cudaMalloc(&d_topk_ids,   P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_w,     P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_exp_off,    (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_off,   (E + 1) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_w,   P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tiles,      max_tiles * sizeof(MoeWsTileMetaV10)));
    CHECK_CUDA(cudaMalloc(&d_num_tiles,  sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref,      y_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_got,      y_elems * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_w2_col,   h_w2_col.data(),   w2_bytes,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_t128,  h_w2_col.data(),   w2_bytes,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_base,  h_s2_base.data(),  s2b_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_del,   h_s2_del.data(),   s2d_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_H,        h_H_fp4.data(),    h_bytes,   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_SH,       h_SH.data(),       sh_bytes,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_w,   h_topk_w.data(),   P * sizeof(float),   cudaMemcpyHostToDevice));

    // Repack d_w2_t128 in-place to native [E, 3, K_mid, 128B] w2_col_t128 layout
    CHECK_CUDA(repack_moe_w2_col_to_t128_inplace(d_w2_t128, E, N_lat, K_mid, E, nullptr, nullptr));

    S2ColS2View s2_view{};
    s2_view.base        = d_s2_base;
    s2_view.deltas      = d_s2_del;
    s2_view.outliers    = nullptr;
    s2_view.outlier_idx = nullptr;
    s2_view.D_lat       = N_lat;
    s2_view.KG          = KG;
    s2_view.kg4_stride  = KG4;

    bool all_ok = true;
    auto check_y = [&](const char* tag) -> bool {
        std::vector<float> hy_ref(y_elems), hy_got(y_elems);
        CHECK_CUDA(cudaMemcpy(hy_ref.data(), d_Y_ref, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_got.data(), d_Y_got, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
        float nz_max = 0.0f;
        for (float v : hy_ref) nz_max = std::fmax(nz_max, std::fabs(v));
        const float err = max_abs_diff_f32(hy_ref, hy_got);
        const bool ok = (nz_max > 0.0f && err == 0.0f);
        std::printf("  %-34s: max_abs_err=%.3e (ref_peak=%.3f) -> %s\n",
                    tag, err, nz_max, ok ? "PASS" : "FAIL");
        return ok;
    };

    // Build BM=256 WS tiles
    launch_moe_build_ws_tiles_v106(
        d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
        d_tiles, d_num_tiles, T, TOP_K, E, 256, nullptr, d_tile_off);

    // 3a. launch_moe_prefill_w2_col_omma_bn256_v107 (Dual-TMA H_rows=P)
    CHECK_CUDA(cudaMemset(d_Y_ref, 0, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Y_got, 0, y_elems * sizeof(float)));
    launch_moe_prefill_w2_col_omma_bn256_v107(
        d_w2_col, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_ref, E, N_lat, K_mid, max_tiles, nullptr,
        0, E, false, 0, d_exp_off, d_tile_off, nullptr, P, false);
    launch_moe_prefill_w2_col_omma_bn256_v107(
        d_w2_t128, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_got, E, N_lat, K_mid, max_tiles, nullptr,
        0, E, false, 0, d_exp_off, d_tile_off, nullptr, P, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    all_ok &= check_y("bn256_v107 (Dual-TMA H)");

    // 3b. launch_moe_prefill_w2_col_omma_bn256_v107 (cp.async H, H_rows=0)
    CHECK_CUDA(cudaMemset(d_Y_ref, 0, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Y_got, 0, y_elems * sizeof(float)));
    launch_moe_prefill_w2_col_omma_bn256_v107(
        d_w2_col, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_ref, E, N_lat, K_mid, max_tiles, nullptr,
        0, E, false, 0, d_exp_off, d_tile_off, nullptr, 0, false);
    launch_moe_prefill_w2_col_omma_bn256_v107(
        d_w2_t128, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_got, E, N_lat, K_mid, max_tiles, nullptr,
        0, E, false, 0, d_exp_off, d_tile_off, nullptr, 0, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    all_ok &= check_y("bn256_v107 (cp.async H)");

    // 3c. launch_moe_prefill_w2_col_omma_v106 (BM=256)
    CHECK_CUDA(cudaMemset(d_Y_ref, 0, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Y_got, 0, y_elems * sizeof(float)));
    launch_moe_prefill_w2_col_omma_v106(
        d_w2_col, s2_view, nullptr, d_exp_off, d_tile_off, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_ref, E, N_lat, K_mid, nullptr,
        0, E, false, 0, nullptr, 256, false);
    launch_moe_prefill_w2_col_omma_v106(
        d_w2_t128, s2_view, nullptr, d_exp_off, d_tile_off, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_got, E, N_lat, K_mid, nullptr,
        0, E, false, 0, nullptr, 256, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    all_ok &= check_y("v106 (BM=256)");

    // 3d. launch_moe_prefill_w2_col_omma_ws_v10_bm256
    CHECK_CUDA(cudaMemset(d_Y_ref, 0, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Y_got, 0, y_elems * sizeof(float)));
    launch_moe_prefill_w2_col_omma_ws_v10_bm256(
        d_w2_col, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_ref, E, N_lat, K_mid, max_tiles, nullptr,
        0, E, false, 0, d_exp_off, d_tile_off, nullptr, false);
    launch_moe_prefill_w2_col_omma_ws_v10_bm256(
        d_w2_t128, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_got, E, N_lat, K_mid, max_tiles, nullptr,
        0, E, false, 0, d_exp_off, d_tile_off, nullptr, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    all_ok &= check_y("ws_v10_bm256");

    // 3e. launch_moe_prefill_w2_col_omma_v9_s2 (BM=128)
    launch_moe_build_tiles_v8(
        d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
        d_tiles, d_num_tiles, T, TOP_K, E, 128, nullptr);
    CHECK_CUDA(cudaMemset(d_Y_ref, 0, y_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Y_got, 0, y_elems * sizeof(float)));
    launch_moe_prefill_w2_col_omma_v9_s2(
        d_w2_col, s2_view, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_ref, E, N_lat, K_mid, max_tiles, nullptr, false);
    launch_moe_prefill_w2_col_omma_v9_s2(
        d_w2_t128, s2_view, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H, d_SH, nullptr, d_Y_got, E, N_lat, K_mid, max_tiles, nullptr, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    all_ok &= check_y("v9_s2 (BM=128)");

    cudaFree(d_w2_col); cudaFree(d_w2_t128);
    cudaFree(d_s2_base); cudaFree(d_s2_del);
    cudaFree(d_H); cudaFree(d_SH);
    cudaFree(d_topk_ids); cudaFree(d_topk_w);
    cudaFree(d_exp_off); cudaFree(d_tile_off);
    cudaFree(d_sorted_tok); cudaFree(d_sorted_w);
    cudaFree(d_tiles); cudaFree(d_num_tiles);
    cudaFree(d_Y_ref); cudaFree(d_Y_got);
    return all_ok;
}

} // namespace

int main() {
    bool ok = true;
    ok &= run_test1_wr_wht16_nv4();
    ok &= run_test2_gdp_split2_wy();
    ok &= run_test3_w2_t128_tma();
    std::printf("\n====================================================================\n");
    std::printf("test_v11_prefill_12k OVERALL: %s\n", ok ? "PASS" : "FAIL");
    std::printf("====================================================================\n");
    return ok ? 0 : 1;
}
