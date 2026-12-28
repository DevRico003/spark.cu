// ============================================================================
// Standalone CUDA Unit Test & Microbenchmark for spark.cu v11 Prefill 12.5K+:
//   Test 1: Single-Pass BM=256, BN=128 MoE Prefill W2
//           (`launch_moe_prefill_w2_col_omma_bm256_bn128_v11`) vs
//           `launch_moe_prefill_w2_col_omma_bn256_v107` across edge token counts
//           (T = 1, 17, 128, 255, 256, 513, 1024; BF16 & FP32; w2_col & t128)
//           + GB10 timing benchmark (T=4096, E=128, topk=8)!
//   Test 2: DSA G=2 Shared-KV FP8 QMMA Direct Swizzled MXFP8 Epilogue
//           (`launch_dsa_sparse_mqa_fp8_g2_v107_mxfp8`) vs
//           `launch_dsa_sparse_mqa_fp8_g2_v107` + `launch_quant_bf16_to_mxfp8_swiz`
//           across T = 256, 257 (tail-pad check!), 1024, 4096
//           + GB10 timing benchmark (G=2 MXFP8 vs G=2 BF16+Quant vs G=1 MXFP8)!
//   Test 3: Hint-Stripped & Vectorized V-History `launch_gdp_prefill_96cta_wy`
//           vs exact `gdp_fused_recurrence_kernel` (T = 64, 77, 512, 1024;
//           allow_ring=true & false; non-zero initial S/conv state)
//           + GB10 timing benchmark (T=1024, T=4096)!
//   Test 4: `launch_layernorm_mxfp8_to_mxfp8_swiz` (DSA drop-norm path) vs
//           reference dequant -> `launch_layernorm_bf16_to_mxfp8_swiz` at
//           src_row_offset = 0, 58, 2048 & M = 256, 300 (tail-pad check)!
//
// Build & Run on Spark GB10 (CUDA 13.0, sm_121a):
//   make test_v11_prefill_125k && ./build/test_v11_prefill_125k
// ============================================================================

#include "kernels_gdp.cuh"
#include "kernels_dsa.cuh"
#include "kernels_misc.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_pdl_gdp_v8.cuh"
#include "kernels_prefill_v8.cuh"
#include "kernels_sm121_prefill.cuh"
#include "kernels_nvfp4_wht16.cuh"
#include "prefill_mxfp8.cuh"
#include "prefill_nvfp4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

#define CHECK_CUDA(expr)                                                                            \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",                               \
                         static_cast<int>(_e), cudaGetErrorString(_e), __FILE__, __LINE__, #expr);  \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

namespace {

void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

// Host decode of IEEE-like FP8 E4M3FN byte (1 sign, 4 exp bias 7, 3 mantissa; 0x7F/0xFF = NaN)
float e4m3_to_f32_host(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 15u && mant == 7u) return NAN;
    if (exp == 0u) {
        return sign * std::ldexp(static_cast<float>(mant), -9); // mant * 2^-9
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

float ue8m0_to_f32_host(uint8_t sf) {
    if (sf == 0u) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(sf) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

uint8_t f32_to_e4m3_host(float v) {
    __nv_fp8_e4m3 q(v);
    return static_cast<uint8_t>(q.__x);
}

// Dequantize a swizzled MXFP8 tensor [M, K] (K % 128 == 0) into host float32
void dequant_mxfp8_swiz_host(
    const std::vector<uint8_t>& e4m3,
    const std::vector<uint8_t>& sf_swiz,
    std::vector<float>& out_f32,
    int M, int K) {
    const size_t k_blocks_padded = mxfp8_pad4(static_cast<size_t>(K >> 5));
    out_f32.resize(static_cast<size_t>(M) * K);
    for (int r = 0; r < M; ++r) {
        for (int b = 0; b < (K >> 5); ++b) {
            const size_t sf_off = mxfp8_scale_offset(static_cast<size_t>(r), static_cast<size_t>(b), k_blocks_padded);
            const float sc = ue8m0_to_f32_host(sf_swiz[sf_off]);
            const size_t row_off = static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32u;
            for (int i = 0; i < 32; ++i) {
                out_f32[row_off + i] = e4m3_to_f32_host(e4m3[row_off + i]) * sc;
            }
        }
    }
}

struct DiffStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    float peak_ref = 0.0f;
    size_t nan_inf = 0;
};

DiffStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats s{};
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++s.nan_inf;
            continue;
        }
        const float ar = std::fabs(ref[i]);
        const float ad = std::fabs(ref[i] - got[i]);
        if (ar > s.peak_ref) s.peak_ref = ar;
        if (ad > s.max_abs)  s.max_abs  = ad;
        if (ar > 1e-2f) {
            const float rel = ad / ar;
            if (rel > s.max_rel) s.max_rel = rel;
        }
    }
    return s;
}

DiffStats compare_bf16(const std::vector<__nv_bfloat16>& ref, const std::vector<__nv_bfloat16>& got) {
    DiffStats s{};
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = __bfloat162float(ref[i]);
        const float b = __bfloat162float(got[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++s.nan_inf;
            continue;
        }
        const float ar = std::fabs(a);
        const float ad = std::fabs(a - b);
        if (ar > s.peak_ref) s.peak_ref = ar;
        if (ad > s.max_abs)  s.max_abs  = ad;
        if (ar > 1e-2f) {
            const float rel = ad / ar;
            if (rel > s.max_rel) s.max_rel = rel;
        }
    }
    return s;
}

// ============================================================================
// TEST 1: Single-Pass BM=256, BN=128 MoE Prefill W2 vs bn256_v107
// ============================================================================
bool run_test1_moe_w2_bm256_bn128() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 1] MoE Prefill W2 BM=256, BN=128 v11 vs bn256_v107\n");
    std::printf("====================================================================\n");

    constexpr int E     = 16;
    constexpr int N_lat = 768;
    constexpr int K_mid = 4096;
    constexpr int KG    = K_mid / 32;  // 128
    constexpr int KG4   = K_mid / 128; // 32

    std::mt19937 rng(0x1125BEEFu);
    const size_t w2_bytes  = static_cast<size_t>(E) * K_mid * (N_lat / 2);
    const size_t s2b_bytes = static_cast<size_t>(E) * N_lat;
    const size_t s2d_bytes = static_cast<size_t>(E) * KG4 * N_lat;

    std::vector<uint8_t> h_w2_col(w2_bytes);
    std::vector<uint8_t> h_s2_base(s2b_bytes);
    std::vector<uint8_t> h_s2_del(s2d_bytes);

    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_base(121, 125); // keeps BF16 sums well-scaled (no overflow)
    std::uniform_int_distribution<int> dist_sh(121, 125);
    std::uniform_real_distribution<float> dist_rw(0.05f, 0.35f);

    for (auto& b : h_w2_col)  b = static_cast<uint8_t>(dist_u8(rng));
    for (auto& b : h_s2_base) b = static_cast<uint8_t>(dist_base(rng));
    for (auto& b : h_s2_del)  b = static_cast<uint8_t>(dist_u8(rng));

    uint8_t *d_w2_col = nullptr, *d_w2_t128 = nullptr;
    uint8_t *d_s2_base = nullptr, *d_s2_del = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w2_col,  w2_bytes));
    CHECK_CUDA(cudaMalloc(&d_w2_t128, w2_bytes));
    CHECK_CUDA(cudaMalloc(&d_s2_base, s2b_bytes));
    CHECK_CUDA(cudaMalloc(&d_s2_del,  s2d_bytes));
    CHECK_CUDA(cudaMemcpy(d_w2_col,  h_w2_col.data(),  w2_bytes,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_t128, h_w2_col.data(),  w2_bytes,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_base, h_s2_base.data(), s2b_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_del,  h_s2_del.data(),  s2d_bytes, cudaMemcpyHostToDevice));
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
    const int test_Ts[] = {1, 17, 128, 255, 256, 513, 1024};

    for (int T : test_Ts) {
        for (int topk : {1, 4}) {
            const int P = T * topk;
            const int max_tiles = E + (P + 255) / 256 + 4;
            const size_t h_bytes  = static_cast<size_t>(P) * (K_mid / 2);
            const size_t sh_bytes = static_cast<size_t>(P) * KG;
            const size_t y_elems  = static_cast<size_t>(T) * N_lat;

            std::vector<uint8_t> h_H(h_bytes), h_SH(sh_bytes);
            std::vector<int32_t> h_ids(P);
            std::vector<float>   h_w(P);
            for (auto& b : h_H)  b = static_cast<uint8_t>(dist_u8(rng));
            for (auto& b : h_SH) b = static_cast<uint8_t>(dist_sh(rng));
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < topk; ++k) {
                    // Skew routing toward expert 0 for large T so >256 tokens hit one expert (tests multi-tile!)
                    int eid = (T >= 256 && k == 0 && (t % 3 != 0)) ? 0 : ((t * 5 + k * 3 + (t >> 4)) % E);
                    if (k > 0 && eid == h_ids[t * topk]) eid = (eid + 1) % E;
                    h_ids[t * topk + k] = eid;
                    h_w[t * topk + k]   = dist_rw(rng);
                }
            }

            uint8_t *d_H = nullptr, *d_SH = nullptr;
            int32_t *d_ids = nullptr, *d_exp_off = nullptr, *d_sorted_tok = nullptr;
            uint32_t *d_tile_off = nullptr, *d_num_tiles = nullptr;
            float *d_w = nullptr, *d_sorted_w = nullptr;
            MoeWsTileMetaV10 *d_tiles = nullptr;
            __nv_bfloat16 *d_Y_bf16_ref = nullptr, *d_Y_bf16_got = nullptr;
            float *d_Y_f32_ref = nullptr, *d_Y_f32_got = nullptr;

            CHECK_CUDA(cudaMalloc(&d_H,          h_bytes));
            CHECK_CUDA(cudaMalloc(&d_SH,         sh_bytes));
            CHECK_CUDA(cudaMalloc(&d_ids,        P * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_w,          P * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_exp_off,    (E + 1) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_tile_off,   (E + 1) * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_sorted_w,   P * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_tiles,      max_tiles * sizeof(MoeWsTileMetaV10)));
            CHECK_CUDA(cudaMalloc(&d_num_tiles,  sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_Y_bf16_ref, y_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Y_bf16_got, y_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Y_f32_ref,  y_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Y_f32_got,  y_elems * sizeof(float)));

            CHECK_CUDA(cudaMemcpy(d_H,   h_H.data(),   h_bytes,          cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_SH,  h_SH.data(),  sh_bytes,         cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_w,   h_w.data(),   P * sizeof(float),   cudaMemcpyHostToDevice));

            launch_moe_build_ws_tiles_v106(
                d_ids, d_w, d_exp_off, d_sorted_tok, d_sorted_w,
                d_tiles, d_num_tiles, T, topk, E, 256, nullptr, d_tile_off);

            for (int t128_i = 0; t128_i <= 1; ++t128_i) {
                const bool is_t128 = (t128_i == 1);
                const uint8_t* w2_ptr = is_t128 ? d_w2_t128 : d_w2_col;

                // BF16 red_add output
                CHECK_CUDA(cudaMemset(d_Y_bf16_ref, 0, y_elems * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMemset(d_Y_bf16_got, 0, y_elems * sizeof(__nv_bfloat16)));
                launch_moe_prefill_w2_col_omma_bn256_v107(
                    w2_ptr, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    d_H, d_SH, nullptr, nullptr, E, N_lat, K_mid, max_tiles, nullptr,
                    0, E, false, 0, d_exp_off, d_tile_off, d_Y_bf16_ref, P, is_t128);
                launch_moe_prefill_w2_col_omma_bm256_bn128_v11(
                    w2_ptr, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    d_H, d_SH, nullptr, nullptr, E, N_lat, K_mid, max_tiles, nullptr,
                    0, E, false, 0, d_exp_off, d_tile_off, d_Y_bf16_got, P, is_t128);

                // FP32 red_add output
                CHECK_CUDA(cudaMemset(d_Y_f32_ref, 0, y_elems * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_Y_f32_got, 0, y_elems * sizeof(float)));
                launch_moe_prefill_w2_col_omma_bn256_v107(
                    w2_ptr, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    d_H, d_SH, nullptr, d_Y_f32_ref, E, N_lat, K_mid, max_tiles, nullptr,
                    0, E, false, 0, d_exp_off, d_tile_off, nullptr, P, is_t128);
                launch_moe_prefill_w2_col_omma_bm256_bn128_v11(
                    w2_ptr, s2_view, nullptr, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    d_H, d_SH, nullptr, d_Y_f32_got, E, N_lat, K_mid, max_tiles, nullptr,
                    0, E, false, 0, d_exp_off, d_tile_off, nullptr, P, is_t128);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> hy_b_ref(y_elems), hy_b_got(y_elems);
                std::vector<float> hy_f_ref(y_elems), hy_f_got(y_elems);
                CHECK_CUDA(cudaMemcpy(hy_b_ref.data(), d_Y_bf16_ref, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hy_b_got.data(), d_Y_bf16_got, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hy_f_ref.data(), d_Y_f32_ref,  y_elems * sizeof(float),         cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hy_f_got.data(), d_Y_f32_got,  y_elems * sizeof(float),         cudaMemcpyDeviceToHost));

                const DiffStats sb = compare_bf16(hy_b_ref, hy_b_got);
                const DiffStats sf = compare_f32(hy_f_ref, hy_f_got);
                // topk=1 has zero atomic-order variance -> exact 0.0; topk=4 BF16 atomic add can differ by 1 BF16 ULP
                const float tol_b = (topk == 1) ? 1e-5f : std::fmax(1e-2f, sb.peak_ref * 0.015f);
                const float tol_f = (topk == 1) ? 1e-5f : std::fmax(1e-4f, sf.peak_ref * 1e-5f);
                const bool ok = (sb.nan_inf == 0 && sf.nan_inf == 0 &&
                                 sb.peak_ref > 0.0f && sf.peak_ref > 0.0f &&
                                 sb.max_abs <= tol_b && sf.max_abs <= tol_f);
                if (!ok || topk == 1 || (T == 1024 && is_t128)) {
                    std::printf("  T=%4d topk=%d t128=%d: bf16_err=%.3e (peak=%.2f) f32_err=%.3e nan=%zu -> %s\n",
                                T, topk, t128_i, sb.max_abs, sb.peak_ref, sf.max_abs,
                                sb.nan_inf + sf.nan_inf, ok ? "PASS" : "FAIL");
                }
                all_ok &= ok;
            }

            cudaFree(d_H); cudaFree(d_SH); cudaFree(d_ids); cudaFree(d_w);
            cudaFree(d_exp_off); cudaFree(d_tile_off); cudaFree(d_sorted_tok); cudaFree(d_sorted_w);
            cudaFree(d_tiles); cudaFree(d_num_tiles);
            cudaFree(d_Y_bf16_ref); cudaFree(d_Y_bf16_got);
            cudaFree(d_Y_f32_ref);  cudaFree(d_Y_f32_got);
        }
    }

    cudaFree(d_w2_col); cudaFree(d_w2_t128);
    cudaFree(d_s2_base); cudaFree(d_s2_del);

    // Timing benchmark at realistic prefill shape: T=4096, E=128, topk=8 (P=32768), N_lat=768, K_mid=4096
    {
        constexpr int BE = 128, BT = 4096, BTOPK = 8, BP = BT * BTOPK;
        const int max_tiles = BE + (BP + 255) / 256 + 16;
        const size_t bw2 = static_cast<size_t>(BE) * K_mid * (N_lat / 2);
        const size_t bs2b = static_cast<size_t>(BE) * N_lat;
        const size_t bs2d = static_cast<size_t>(BE) * KG4 * N_lat;
        const size_t bh  = static_cast<size_t>(BP) * (K_mid / 2);
        const size_t bsh = static_cast<size_t>(BP) * KG;
        const size_t by  = static_cast<size_t>(BT) * N_lat;

        uint8_t *bw2_d = nullptr, *bs2b_d = nullptr, *bs2d_d = nullptr, *bh_d = nullptr, *bsh_d = nullptr;
        int32_t *bids_d = nullptr, *beo_d = nullptr, *bst_d = nullptr;
        uint32_t *bto_d = nullptr, *bnt_d = nullptr;
        float *bw_d = nullptr, *bsw_d = nullptr;
        MoeWsTileMetaV10 *btiles_d = nullptr;
        __nv_bfloat16 *by_d = nullptr;

        CHECK_CUDA(cudaMalloc(&bw2_d, bw2));
        CHECK_CUDA(cudaMalloc(&bs2b_d, bs2b));
        CHECK_CUDA(cudaMalloc(&bs2d_d, bs2d));
        CHECK_CUDA(cudaMalloc(&bh_d, bh));
        CHECK_CUDA(cudaMalloc(&bsh_d, bsh));
        CHECK_CUDA(cudaMalloc(&bids_d, BP * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&bw_d,   BP * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&beo_d,  (BE + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&bto_d,  (BE + 1) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&bst_d,  BP * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&bsw_d,  BP * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&btiles_d, max_tiles * sizeof(MoeWsTileMetaV10)));
        CHECK_CUDA(cudaMalloc(&bnt_d, sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&by_d, by * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaMemset(bw2_d,  0x33, bw2));
        CHECK_CUDA(cudaMemset(bs2b_d, 124,  bs2b));
        CHECK_CUDA(cudaMemset(bs2d_d, 0x00, bs2d));
        CHECK_CUDA(cudaMemset(bh_d,   0x22, bh));
        CHECK_CUDA(cudaMemset(bsh_d,  124,  bsh));

        std::vector<int32_t> hb_ids(BP);
        std::vector<float>   hb_w(BP, 0.125f);
        for (int t = 0; t < BT; ++t) {
            for (int k = 0; k < BTOPK; ++k) {
                hb_ids[t * BTOPK + k] = (t * 17 + k * 13 + (t >> 3)) % BE;
            }
        }
        CHECK_CUDA(cudaMemcpy(bids_d, hb_ids.data(), BP * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(bw_d,   hb_w.data(),   BP * sizeof(float),   cudaMemcpyHostToDevice));

        launch_moe_build_ws_tiles_v106(
            bids_d, bw_d, beo_d, bst_d, bsw_d, btiles_d, bnt_d, BT, BTOPK, BE, 256, nullptr, bto_d);

        S2ColS2View bs2{};
        bs2.base = bs2b_d; bs2.deltas = bs2d_d; bs2.D_lat = N_lat; bs2.KG = KG; bs2.kg4_stride = KG4;

        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        constexpr int WARM = 3, ITERS = 10;

        auto bench_w2 = [&](bool use_v11) -> float {
            for (int i = 0; i < WARM; ++i) {
                if (use_v11) {
                    launch_moe_prefill_w2_col_omma_bm256_bn128_v11(
                        bw2_d, bs2, nullptr, btiles_d, bnt_d, bst_d, bsw_d, bh_d, bsh_d,
                        nullptr, nullptr, BE, N_lat, K_mid, max_tiles, nullptr,
                        0, BE, false, 0, beo_d, bto_d, by_d, BP, true);
                } else {
                    launch_moe_prefill_w2_col_omma_bn256_v107(
                        bw2_d, bs2, nullptr, btiles_d, bnt_d, bst_d, bsw_d, bh_d, bsh_d,
                        nullptr, nullptr, BE, N_lat, K_mid, max_tiles, nullptr,
                        0, BE, false, 0, beo_d, bto_d, by_d, BP, true);
                }
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i) {
                if (use_v11) {
                    launch_moe_prefill_w2_col_omma_bm256_bn128_v11(
                        bw2_d, bs2, nullptr, btiles_d, bnt_d, bst_d, bsw_d, bh_d, bsh_d,
                        nullptr, nullptr, BE, N_lat, K_mid, max_tiles, nullptr,
                        0, BE, false, 0, beo_d, bto_d, by_d, BP, true);
                } else {
                    launch_moe_prefill_w2_col_omma_bn256_v107(
                        bw2_d, bs2, nullptr, btiles_d, bnt_d, bst_d, bsw_d, bh_d, bsh_d,
                        nullptr, nullptr, BE, N_lat, K_mid, max_tiles, nullptr,
                        0, BE, false, 0, beo_d, bto_d, by_d, BP, true);
                }
            }
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / static_cast<float>(ITERS);
        };

        const float ms_v107 = bench_w2(false);
        const float ms_v11  = bench_w2(true);
        std::printf("  [BENCH T=4096 E=128 k=8 t128] bn256_v107=%.3f ms  bm256_bn128_v11=%.3f ms  speedup=%.2fx\n",
                    ms_v107, ms_v11, ms_v107 / std::fmax(ms_v11, 1e-6f));

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(bw2_d); cudaFree(bs2b_d); cudaFree(bs2d_d); cudaFree(bh_d); cudaFree(bsh_d);
        cudaFree(bids_d); cudaFree(bw_d); cudaFree(beo_d); cudaFree(bto_d); cudaFree(bst_d); cudaFree(bsw_d);
        cudaFree(btiles_d); cudaFree(bnt_d); cudaFree(by_d);
    }

    return all_ok;
}

// ============================================================================
// TEST 2: DSA G=2 Shared-KV FP8 QMMA Direct MXFP8 Epilogue vs <false> + Quant
// ============================================================================
bool run_test2_dsa_g2_mxfp8() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 2] DSA G=2 Shared-KV FP8 QMMA EMIT_MXFP8 vs BF16+Quant\n");
    std::printf("====================================================================\n");

    constexpr int H_Q = 16;
    constexpr int D_H = 256;
    constexpr int OUT_D = H_Q * D_H; // 4096
    constexpr int KV_LEN = 4096;
    constexpr int TOPK_STRIDE = 2048;

    std::mt19937 rng(0x22334455u);

    // Build realistic FP8 KV pool [KV_LEN] (valid non-NaN E4M3 + positive scales)
    std::vector<Fp8KvRow528> h_kv(KV_LEN);
    std::uniform_real_distribution<float> dist_kv(-1.2f, 1.2f);
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.08f);
    for (int p = 0; p < KV_LEN; ++p) {
        h_kv[p].scale_k[0] = dist_sc(rng);
        h_kv[p].scale_k[1] = dist_sc(rng);
        h_kv[p].scale_v[0] = dist_sc(rng);
        h_kv[p].scale_v[1] = dist_sc(rng);
        for (int i = 0; i < 256; ++i) {
            h_kv[p].k_fp8[i] = f32_to_e4m3_host(dist_kv(rng) * 16.0f);
            h_kv[p].v_fp8[i] = f32_to_e4m3_host(dist_kv(rng) * 16.0f);
        }
    }

    Fp8KvRow528* d_kv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_kv, static_cast<size_t>(KV_LEN) * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), static_cast<size_t>(KV_LEN) * sizeof(Fp8KvRow528), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const int test_Ts[] = {256, 257, 1024, 4096};

    for (int T : test_Ts) {
        const int M_pad = static_cast<int>(mxfp8_pad128(static_cast<size_t>(T)));
        const size_t e4m3_bytes = static_cast<size_t>(M_pad) * OUT_D;
        const size_t sf_bytes   = mxfp8_scale_bytes(static_cast<size_t>(M_pad), static_cast<size_t>(OUT_D));

        std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T) * OUT_D);
        fill_rand_bf16(h_Q, rng, -1.0f, 1.0f);

        // Pair-friendly realistic topk indices (adjacent query tokens share ~75% of selected KV positions)
        std::vector<int32_t> h_idx(static_cast<size_t>(T) * TOPK_STRIDE);
        std::vector<int32_t> h_lens(T);
        for (int t = 0; t < T; ++t) {
            const int len = (t < 16) ? 192 : ((t % 17 == 0) ? 1024 : 2048);
            h_lens[t] = len;
            const int pair_base = (t >> 1) * 7;
            for (int k = 0; k < TOPK_STRIDE; ++k) {
                if (k < len) {
                    const int pos = ((k & 3) == 3)
                                        ? ((pair_base + k * 3 + (t & 1) * 19) % KV_LEN)
                                        : ((pair_base + k * 2) % KV_LEN);
                    h_idx[static_cast<size_t>(t) * TOPK_STRIDE + k] = pos;
                } else {
                    h_idx[static_cast<size_t>(t) * TOPK_STRIDE + k] = -1;
                }
            }
        }

        __nv_bfloat16 *d_Q = nullptr, *d_O_bf16 = nullptr;
        int32_t *d_idx = nullptr, *d_lens = nullptr;
        uint8_t *d_e4m3_ref = nullptr, *d_sf_ref = nullptr;
        uint8_t *d_e4m3_got = nullptr, *d_sf_got = nullptr;

        CHECK_CUDA(cudaMalloc(&d_Q,        h_Q.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_O_bf16,   h_Q.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_idx,      h_idx.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_lens,     T            * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_e4m3_ref, e4m3_bytes));
        CHECK_CUDA(cudaMalloc(&d_sf_ref,   sf_bytes));
        CHECK_CUDA(cudaMalloc(&d_e4m3_got, e4m3_bytes));
        CHECK_CUDA(cudaMalloc(&d_sf_got,   sf_bytes));

        CHECK_CUDA(cudaMemcpy(d_Q,    h_Q.data(),    h_Q.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_idx,  h_idx.data(),  h_idx.size() * sizeof(int32_t),       cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_lens, h_lens.data(), T            * sizeof(int32_t),       cudaMemcpyHostToDevice));

        // Poison output buffers with 0xA5 so tail-padding zeroing is genuinely verified!
        CHECK_CUDA(cudaMemset(d_e4m3_ref, 0xA5, e4m3_bytes));
        CHECK_CUDA(cudaMemset(d_sf_ref,   0xA5, sf_bytes));
        CHECK_CUDA(cudaMemset(d_e4m3_got, 0xA5, e4m3_bytes));
        CHECK_CUDA(cudaMemset(d_sf_got,   0xA5, sf_bytes));

        // Reference: G=2 BF16 -> quant_bf16_to_mxfp8_swiz
        launch_dsa_sparse_mqa_fp8_g2_v107(
            d_Q, d_kv, d_idx, d_lens, d_O_bf16, TOPK_STRIDE, T, nullptr, nullptr, OUT_D, KV_LEN);
        launch_quant_bf16_to_mxfp8_swiz<false>(
            d_O_bf16, d_e4m3_ref, d_sf_ref, T, M_pad, OUT_D, 0.0f, nullptr);

        // Candidate: Direct G=2 EMIT_MXFP8
        const bool launched = launch_dsa_sparse_mqa_fp8_g2_v107_mxfp8(
            d_Q, d_kv, d_idx, d_lens, d_e4m3_got, d_sf_got, TOPK_STRIDE, T, M_pad, nullptr, nullptr, OUT_D, KV_LEN);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> h_e_ref(e4m3_bytes), h_e_got(e4m3_bytes);
        std::vector<uint8_t> h_s_ref(sf_bytes),   h_s_got(sf_bytes);
        CHECK_CUDA(cudaMemcpy(h_e_ref.data(), d_e4m3_ref, e4m3_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_e_got.data(), d_e4m3_got, e4m3_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_ref.data(), d_sf_ref,   sf_bytes,   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_got.data(), d_sf_got,   sf_bytes,   cudaMemcpyDeviceToHost));

        std::vector<float> f_ref, f_got;
        dequant_mxfp8_swiz_host(h_e_ref, h_s_ref, f_ref, T, OUT_D);
        dequant_mxfp8_swiz_host(h_e_got, h_s_got, f_got, T, OUT_D);
        const DiffStats st = compare_f32(f_ref, f_got);

        // Check tail padding rows [T..M_pad) are strictly zero in both E4M3 and swizzled scales
        size_t pad_nz = 0;
        const size_t k_blocks_padded = mxfp8_pad4(static_cast<size_t>(OUT_D >> 5));
        for (int r = T; r < M_pad; ++r) {
            for (int c = 0; c < OUT_D; ++c) {
                if (h_e_got[static_cast<size_t>(r) * OUT_D + c] != 0u) ++pad_nz;
            }
            for (int b = 0; b < (OUT_D >> 5); ++b) {
                const size_t off = mxfp8_scale_offset(static_cast<size_t>(r), static_cast<size_t>(b), k_blocks_padded);
                if (h_s_got[off] != 0u) ++pad_nz;
            }
        }

        // Tolerance: direct FP32->E4M3 vs FP32->BF16->E4M3 differs by at most 1 E4M3 step on boundary rounding
        const float tol = std::fmax(2e-2f, st.peak_ref * 0.14f);
        const bool ok = launched && (st.nan_inf == 0) && (pad_nz == 0) &&
                        (st.peak_ref > 0.0f) && (st.max_abs <= tol);
        std::printf("  T=%4d (M_pad=%4d): max_abs=%.3e peak=%.3f pad_nz=%zu nan=%zu -> %s\n",
                    T, M_pad, st.max_abs, st.peak_ref, pad_nz, st.nan_inf, ok ? "PASS" : "FAIL");
        all_ok &= ok;

        // Timing benchmark at T=4096
        if (T == 4096) {
            cudaEvent_t ev0, ev1;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            constexpr int WARM = 2, ITERS = 6;

            auto time_ms = [&](auto fn) -> float {
                for (int i = 0; i < WARM; ++i) fn();
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) fn();
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                return ms / static_cast<float>(ITERS);
            };

            const float ms_g1_mxfp8 = time_ms([&]() {
                launch_dsa_sparse_mqa_fp8_qmma_v107_mxfp8(
                    d_Q, d_kv, d_idx, d_lens, d_e4m3_got, d_sf_got,
                    TOPK_STRIDE, T, M_pad, nullptr, nullptr, OUT_D, KV_LEN);
            });
            const float ms_g2_bf16_q = time_ms([&]() {
                launch_dsa_sparse_mqa_fp8_g2_v107(
                    d_Q, d_kv, d_idx, d_lens, d_O_bf16,
                    TOPK_STRIDE, T, nullptr, nullptr, OUT_D, KV_LEN);
                launch_quant_bf16_to_mxfp8_swiz<false>(
                    d_O_bf16, d_e4m3_ref, d_sf_ref, T, M_pad, OUT_D, 0.0f, nullptr);
            });
            const float ms_g2_mxfp8 = time_ms([&]() {
                launch_dsa_sparse_mqa_fp8_g2_v107_mxfp8(
                    d_Q, d_kv, d_idx, d_lens, d_e4m3_got, d_sf_got,
                    TOPK_STRIDE, T, M_pad, nullptr, nullptr, OUT_D, KV_LEN);
            });
            std::printf("  [BENCH T=4096 topk=2048] G=1_MXFP8=%.3f ms  G=2_BF16+Quant=%.3f ms  G=2_MXFP8=%.3f ms  vs_G1=%.2fx\n",
                        ms_g1_mxfp8, ms_g2_bf16_q, ms_g2_mxfp8, ms_g1_mxfp8 / std::fmax(ms_g2_mxfp8, 1e-6f));
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }

        cudaFree(d_Q); cudaFree(d_O_bf16); cudaFree(d_idx); cudaFree(d_lens);
        cudaFree(d_e4m3_ref); cudaFree(d_sf_ref); cudaFree(d_e4m3_got); cudaFree(d_sf_got);
    }

    cudaFree(d_kv);
    return all_ok;
}

// ============================================================================
// TEST 3: Hint-Stripped + Vectorized V-History `launch_gdp_prefill_96cta_wy`
//         vs exact `gdp_fused_recurrence_kernel`
// ============================================================================
bool run_test3_gdp_wy_no_hint() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 3] Hint-Stripped & Vectorized V-History 96-CTA GDP WY vs Ref\n");
    std::printf("====================================================================\n");

    constexpr int H_HEADS     = 24;
    constexpr int D_QK        = 128;
    constexpr int D_V         = 64;
    constexpr int P_HH        = 3;
    constexpr int QKVZ_STRIDE = 18432;
    constexpr int AB_STRIDE   = 96;
    constexpr size_t S_ELEMS  = static_cast<size_t>(H_HEADS) * D_V * D_QK;
    constexpr size_t CQ_ELEMS = static_cast<size_t>(H_HEADS) * 3 * D_QK;
    constexpr size_t CK_ELEMS = static_cast<size_t>(H_HEADS) * 3 * P_HH * D_QK;
    constexpr size_t CV_ELEMS = static_cast<size_t>(H_HEADS) * 3 * P_HH * D_V;

    std::mt19937 rng(0x33445566u);
    std::vector<__nv_bfloat16> h_qc(H_HEADS * D_QK * 4), h_kc(H_HEADS * P_HH * D_QK * 4), h_vc(H_HEADS * P_HH * D_V * 4);
    std::vector<__nv_bfloat16> h_A(H_HEADS), h_dt(H_HEADS), h_on(H_HEADS * D_V);
    std::vector<float> hS0(S_ELEMS);
    std::vector<__nv_bfloat16> hcq0(CQ_ELEMS), hck0(CK_ELEMS), hcv0(CV_ELEMS);

    fill_rand_bf16(h_qc, rng, -0.35f, 0.35f);
    fill_rand_bf16(h_kc, rng, -0.35f, 0.35f);
    fill_rand_bf16(h_vc, rng, -0.35f, 0.35f);
    fill_rand_bf16(h_A,  rng, -2.5f, -0.5f);
    fill_rand_bf16(h_dt, rng, -1.5f,  0.5f);
    fill_rand_bf16(h_on, rng,  0.5f,  1.5f);
    fill_rand_f32(hS0,   rng, -0.25f, 0.25f);
    fill_rand_bf16(hcq0, rng, -0.5f,  0.5f);
    fill_rand_bf16(hck0, rng, -0.5f,  0.5f);
    fill_rand_bf16(hcv0, rng, -0.5f,  0.5f);

    __nv_bfloat16 *d_qc = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    __nv_bfloat16 *d_A = nullptr, *d_dt = nullptr, *d_on = nullptr;
    float *d_S_ref = nullptr, *d_S_got = nullptr;
    __nv_bfloat16 *d_cq_ref = nullptr, *d_ck_ref = nullptr, *d_cv_ref = nullptr;
    __nv_bfloat16 *d_cq_got = nullptr, *d_ck_got = nullptr, *d_cv_got = nullptr;

    CHECK_CUDA(cudaMalloc(&d_qc,     h_qc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kc,     h_kc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vc,     h_vc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_A,      h_A.size()  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dt,     h_dt.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_on,     h_on.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_S_ref,  S_ELEMS     * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S_got,  S_ELEMS     * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cq_ref, CQ_ELEMS    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_ref, CK_ELEMS    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_ref, CV_ELEMS    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cq_got, CQ_ELEMS    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_got, CK_ELEMS    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_got, CV_ELEMS    * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_qc, h_qc.data(), h_qc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A,  h_A.data(),  h_A.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_on, h_on.data(), h_on.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const int test_Ts[] = {64, 77, 512, 1024};

    for (int T : test_Ts) {
        const size_t y_elems = static_cast<size_t>(T) * H_HEADS * D_V;
        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(T) * QKVZ_STRIDE);
        std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(T) * AB_STRIDE);
        fill_rand_bf16(h_qkvz, rng, -0.7f, 0.7f);
        fill_rand_bf16(h_ab,   rng, -1.5f, 1.5f);

        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz,  h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,    h_ab.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref, y_elems       * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_got, y_elems       * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Exact token-by-token reference
        CHECK_CUDA(cudaMemcpy(d_S_ref,  hS0.data(),  S_ELEMS  * sizeof(float),         cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cq_ref, hcq0.data(), CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ck_ref, hck0.data(), CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv_ref, hcv0.data(), CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        gdp_fused_recurrence_kernel<<<H_HEADS, 256>>>(
            d_qkvz + 0, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
            d_ab + 0, d_ab + 24,
            d_qc, d_kc, d_vc, d_A, d_dt, d_on,
            d_S_ref, d_cq_ref, d_ck_ref, d_cv_ref, d_y_ref,
            nullptr, nullptr, nullptr, nullptr, T, QKVZ_STRIDE, AB_STRIDE);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(y_elems), hcq_ref(CQ_ELEMS), hck_ref(CK_ELEMS), hcv_ref(CV_ELEMS);
        std::vector<float> hS_ref(S_ELEMS);
        CHECK_CUDA(cudaMemcpy(hy_ref.data(),  d_y_ref,  y_elems  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hS_ref.data(),  d_S_ref,  S_ELEMS  * sizeof(float),         cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq_ref.data(), d_cq_ref, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck_ref.data(), d_ck_ref, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv_ref.data(), d_cv_ref, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        for (int ring_i = 0; ring_i <= 1; ++ring_i) {
            const bool allow_ring = (ring_i == 1);
            CHECK_CUDA(cudaMemcpy(d_S_got,  hS0.data(),  S_ELEMS  * sizeof(float),         cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_cq_got, hcq0.data(), CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ck_got, hck0.data(), CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_cv_got, hcv0.data(), CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_y_got, 0, y_elems * sizeof(__nv_bfloat16)));

            CHECK_CUDA(launch_gdp_prefill_96cta_wy(
                d_qkvz, d_ab, d_qc, d_kc, d_vc, d_A, d_dt, d_on,
                d_S_got, d_cq_got, d_ck_got, d_cv_got, d_y_got,
                T, false, nullptr, QKVZ_STRIDE, AB_STRIDE,
                -1, nullptr, nullptr, nullptr, nullptr, allow_ring));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hy_got(y_elems), hcq_got(CQ_ELEMS), hck_got(CK_ELEMS), hcv_got(CV_ELEMS);
            std::vector<float> hS_got(S_ELEMS);
            CHECK_CUDA(cudaMemcpy(hy_got.data(),  d_y_got,  y_elems  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hS_got.data(),  d_S_got,  S_ELEMS  * sizeof(float),         cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hcq_got.data(), d_cq_got, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hck_got.data(), d_ck_got, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hcv_got.data(), d_cv_got, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            const DiffStats sy  = compare_bf16(hy_ref, hy_got);
            const DiffStats sS  = compare_f32(hS_ref, hS_got);
            const DiffStats scq = compare_bf16(hcq_ref, hcq_got);
            const DiffStats sck = compare_bf16(hck_ref, hck_got);
            const DiffStats scv = compare_bf16(hcv_ref, hcv_got);
            const float conv_err = std::fmax(scq.max_abs, std::fmax(sck.max_abs, scv.max_abs));
            const bool ok = (sy.nan_inf == 0 && sS.nan_inf == 0 &&
                             sy.max_abs < 3e-2f && sS.max_abs < 3e-3f && conv_err == 0.0f);
            std::printf("  T=%4d ring=%d: y_err=%.3e S_err=%.3e conv_err=%.3e -> %s\n",
                        T, ring_i, sy.max_abs, sS.max_abs, conv_err, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }

        if (T == 1024) {
            cudaEvent_t ev0, ev1;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            for (int i = 0; i < 3; ++i) {
                CHECK_CUDA(launch_gdp_prefill_96cta_wy(
                    d_qkvz, d_ab, d_qc, d_kc, d_vc, d_A, d_dt, d_on,
                    d_S_got, d_cq_got, d_ck_got, d_cv_got, d_y_got,
                    T, false, nullptr, QKVZ_STRIDE, AB_STRIDE,
                    -1, nullptr, nullptr, nullptr, nullptr, true));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int i = 0; i < 10; ++i) {
                CHECK_CUDA(launch_gdp_prefill_96cta_wy(
                    d_qkvz, d_ab, d_qc, d_kc, d_vc, d_A, d_dt, d_on,
                    d_S_got, d_cq_got, d_ck_got, d_cv_got, d_y_got,
                    T, false, nullptr, QKVZ_STRIDE, AB_STRIDE,
                    -1, nullptr, nullptr, nullptr, nullptr, true));
            }
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            std::printf("  [BENCH T=1024 ring=1] 96cta_wy_no_hint=%.3f ms\n", ms / 10.0f);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }

        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y_ref); cudaFree(d_y_got);
    }

    cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc);
    cudaFree(d_A); cudaFree(d_dt); cudaFree(d_on);
    cudaFree(d_S_ref); cudaFree(d_S_got);
    cudaFree(d_cq_ref); cudaFree(d_ck_ref); cudaFree(d_cv_ref);
    cudaFree(d_cq_got); cudaFree(d_ck_got); cudaFree(d_cv_got);
    return all_ok;
}

// ============================================================================
// TEST 4: `launch_layernorm_mxfp8_to_mxfp8_swiz` (DSA drop-norm path)
// ============================================================================
bool run_test4_layernorm_mxfp8_to_mxfp8() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 4] Fused layernorm_mxfp8_to_mxfp8_swiz (DSA Drop-Norm)\n");
    std::printf("====================================================================\n");

    constexpr int K = 3072;
    constexpr int TOTAL_ROWS = 2560;
    constexpr float EPS = 1e-6f;

    std::mt19937 rng(0x44556677u);
    std::vector<__nv_bfloat16> h_X_bf16(static_cast<size_t>(TOTAL_ROWS) * K);
    std::vector<__nv_bfloat16> h_ln_w(K), h_ln_b(K);
    fill_rand_bf16(h_X_bf16, rng, -2.0f, 2.0f);
    fill_rand_bf16(h_ln_w,   rng,  0.5f, 1.5f);
    fill_rand_bf16(h_ln_b,   rng, -0.3f, 0.3f);

    const int src_pad = static_cast<int>(mxfp8_pad128(TOTAL_ROWS));
    const size_t src_e_bytes = static_cast<size_t>(src_pad) * K;
    const size_t src_s_bytes = mxfp8_scale_bytes(src_pad, K);

    __nv_bfloat16 *d_X_bf16 = nullptr, *d_ln_w = nullptr, *d_ln_b = nullptr;
    uint8_t *d_src_e = nullptr, *d_src_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X_bf16, h_X_bf16.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ln_w,   K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ln_b,   K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_src_e,  src_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_src_s,  src_s_bytes));
    CHECK_CUDA(cudaMemcpy(d_X_bf16, h_X_bf16.data(), h_X_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ln_w,   h_ln_w.data(),   K * sizeof(__nv_bfloat16),               cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ln_b,   h_ln_b.data(),   K * sizeof(__nv_bfloat16),               cudaMemcpyHostToDevice));

    // Quantize X_bf16 -> swizzled MXFP8 (same source format as WideResid output)
    launch_quant_bf16_to_mxfp8_swiz<false>(d_X_bf16, d_src_e, d_src_s, TOTAL_ROWS, src_pad, K, 0.0f, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_src_e(src_e_bytes), h_src_s(src_s_bytes);
    CHECK_CUDA(cudaMemcpy(h_src_e.data(), d_src_e, src_e_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_src_s.data(), d_src_s, src_s_bytes, cudaMemcpyDeviceToHost));

    // Dequantize MXFP8 source to BF16 so we compare identical quantized input through reference LN!
    std::vector<float> h_src_deq_f32;
    dequant_mxfp8_swiz_host(h_src_e, h_src_s, h_src_deq_f32, TOTAL_ROWS, K);
    std::vector<__nv_bfloat16> h_src_deq_bf16(h_src_deq_f32.size());
    for (size_t i = 0; i < h_src_deq_f32.size(); ++i) {
        h_src_deq_bf16[i] = __float2bfloat16_rn(h_src_deq_f32[i]);
    }
    CHECK_CUDA(cudaMemcpy(d_X_bf16, h_src_deq_bf16.data(), h_src_deq_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool all_ok = true;
    struct Case { int M; int off; };
    const Case cases[] = {{256, 0}, {300, 58}, {512, 2048}};

    for (const Case& c : cases) {
        const int M_pad = static_cast<int>(mxfp8_pad128(static_cast<size_t>(c.M)));
        const size_t dst_e_bytes = static_cast<size_t>(M_pad) * K;
        const size_t dst_s_bytes = mxfp8_scale_bytes(static_cast<size_t>(M_pad), K);

        uint8_t *d_ref_e = nullptr, *d_ref_s = nullptr, *d_got_e = nullptr, *d_got_s = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ref_e, dst_e_bytes));
        CHECK_CUDA(cudaMalloc(&d_ref_s, dst_s_bytes));
        CHECK_CUDA(cudaMalloc(&d_got_e, dst_e_bytes));
        CHECK_CUDA(cudaMalloc(&d_got_s, dst_s_bytes));
        CHECK_CUDA(cudaMemset(d_got_e, 0xA5, dst_e_bytes));
        CHECK_CUDA(cudaMemset(d_got_s, 0xA5, dst_s_bytes));

        launch_layernorm_bf16_to_mxfp8_swiz(
            d_X_bf16 + static_cast<size_t>(c.off) * K,
            d_ln_w, d_ln_b, d_ref_e, d_ref_s, c.M, M_pad, K, EPS, nullptr);
        const bool ok_launch = launch_layernorm_mxfp8_to_mxfp8_swiz(
            d_src_e, d_src_s, d_ln_w, d_ln_b, d_got_e, d_got_s, c.M, M_pad, K, c.off, EPS, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> h_re(dst_e_bytes), h_rs(dst_s_bytes), h_ge(dst_e_bytes), h_gs(dst_s_bytes);
        CHECK_CUDA(cudaMemcpy(h_re.data(), d_ref_e, dst_e_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_rs.data(), d_ref_s, dst_s_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ge.data(), d_got_e, dst_e_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_gs.data(), d_got_s, dst_s_bytes, cudaMemcpyDeviceToHost));

        std::vector<float> f_ref, f_got;
        dequant_mxfp8_swiz_host(h_re, h_rs, f_ref, c.M, K);
        dequant_mxfp8_swiz_host(h_ge, h_gs, f_got, c.M, K);
        const DiffStats st = compare_f32(f_ref, f_got);

        size_t pad_nz = 0;
        const size_t k_blocks_padded = mxfp8_pad4(static_cast<size_t>(K >> 5));
        for (int r = c.M; r < M_pad; ++r) {
            for (int j = 0; j < K; ++j) {
                if (h_ge[static_cast<size_t>(r) * K + j] != 0u) ++pad_nz;
            }
            for (int b = 0; b < (K >> 5); ++b) {
                if (h_gs[mxfp8_scale_offset(static_cast<size_t>(r), static_cast<size_t>(b), k_blocks_padded)] != 0u) ++pad_nz;
            }
        }

        const bool ok = ok_launch && (st.nan_inf == 0) && (pad_nz == 0) &&
                        (st.peak_ref > 0.0f) && (st.max_abs < 0.15f);
        std::printf("  M=%3d off=%4d (M_pad=%3d): max_abs=%.3e peak=%.3f pad_nz=%zu -> %s\n",
                    c.M, c.off, M_pad, st.max_abs, st.peak_ref, pad_nz, ok ? "PASS" : "FAIL");
        all_ok &= ok;

        cudaFree(d_ref_e); cudaFree(d_ref_s); cudaFree(d_got_e); cudaFree(d_got_s);
    }

    cudaFree(d_X_bf16); cudaFree(d_ln_w); cudaFree(d_ln_b);
    cudaFree(d_src_e); cudaFree(d_src_s);
    return all_ok;
}

// ============================================================================
// TEST 5: Prefill-Only 19-Step MSE WHT16-NVFP4 Shadow Parity vs Exact MXFP8
//         Verifies BOTH:
//           (a) shared_w2 [N=3072, K=4096]: dequant_fp8_ue8m0_to_bf16_kernel ->
//               quantize_bf16_to_wht16_nvfp4 -> gemm_nvfp4_clamped_relu2_wht16_fused_to_bf16
//               vs CublasLtMxfp8Context::gemm_mxfp8_after_clamped_relu2_to_bf16
//           (b) GDP wo    [N=3072, K=1536]: dequant_fp8_ue8m0_to_bf16_kernel ->
//               quantize_bf16_to_wht16_nvfp4 -> gemm_nvfp4_wht16_fused_to_bf16
//               vs CublasLtMxfp8Context::gemm_mxfp8_to_bf16
//         Gate: cosine >= 0.995 on both projections + zero NaN/Inf!
// ============================================================================
bool run_test5_wht16_shadow_parity() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 5] Prefill-Only 19-Step MSE WHT16-NVFP4 Shadows vs Exact MXFP8\n");
    std::printf("====================================================================\n");

    CublasLtMxfp8Context mxfp8;
    CublasLtNvfp4Context nv4;
    if (!mxfp8.init(8192, 4096, 4096) || !nv4.init(4096, 4096, 8192, 4096)) {
        std::fprintf(stderr, "  FAIL: failed to init CublasLtMxfp8Context / CublasLtNvfp4Context\n");
        return false;
    }
    mxfp8.set_autotune_enabled(false);
    nv4.set_autotune_enabled(false);

    std::mt19937 rng(0x55667788u);
    auto test_proj = [&](const char* label, int M, int N, int K, bool clamped_relu2) -> bool {
        const int M_pad = (M + 15) & ~15;
        const size_t x_elems = static_cast<size_t>(M) * K;
        const size_t w_elems = static_cast<size_t>(N) * K;
        const size_t y_elems = static_cast<size_t>(M) * N;

        std::normal_distribution<float> dist_w(0.0f, 0.04f);
        std::normal_distribution<float> dist_x(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_W(w_elems), h_X(x_elems);
        for (auto& v : h_W) v = __float2bfloat16_rn(dist_w(rng));
        for (auto& v : h_X) v = __float2bfloat16_rn(dist_x(rng));

        __nv_bfloat16 *d_W_bf16 = nullptr, *d_W_deq = nullptr, *d_X = nullptr;
        __nv_bfloat16 *d_Y_ref = nullptr, *d_Y_got = nullptr;
        uint8_t *d_W_fp8 = nullptr, *d_S_ue8m0 = nullptr, *d_X_e4m3 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_W_bf16,  w_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_W_deq,   w_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_X,       x_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_ref,   static_cast<size_t>(M_pad) * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_got,   static_cast<size_t>(M_pad) * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_W_fp8,   w_elems));
        CHECK_CUDA(cudaMalloc(&d_S_ue8m0, w_elems >> 5));
        CHECK_CUDA(cudaMalloc(&d_X_e4m3,  static_cast<size_t>(M_pad) * K));

        CHECK_CUDA(cudaMemcpy(d_W_bf16, h_W.data(), w_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_X,      h_X.data(), x_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // 1) Quantize BF16 -> exact checkpoint MXFP8 (w_fp8 + s_ue8m0 + pre-swizzled scales)
        const size_t total_blocks = w_elems >> 5;
        quantize_bf16_online_to_mxfp8_kernel<<<static_cast<int>((total_blocks + 7) / 8), 256>>>(
            d_W_bf16, d_W_fp8, d_S_ue8m0, N, K);
        uint8_t* d_W_sf_swiz = mxfp8_preswizzle_wsf_alloc(d_S_ue8m0, N, K, nullptr);

        // 2) Pack prefill-only 19-step MSE WHT16-NVFP4 shadow via exact model.cu load path:
        //    dequant_fp8_ue8m0_to_bf16_kernel -> quantize_bf16_to_wht16_nvfp4
        Wht16Nvfp4Weight wht16{};
        if (!alloc_wht16_nvfp4_weight(N, K, wht16, /*pad_pf=*/true)) {
            std::fprintf(stderr, "  FAIL [%s]: alloc_wht16_nvfp4_weight\n", label);
            if (d_W_sf_swiz) cudaFree(d_W_sf_swiz);
            cudaFree(d_W_bf16); cudaFree(d_W_deq); cudaFree(d_X);
            cudaFree(d_Y_ref);  cudaFree(d_Y_got);
            cudaFree(d_W_fp8);  cudaFree(d_S_ue8m0); cudaFree(d_X_e4m3);
            return false;
        }
        const size_t deq_thds = total_blocks * 4;
        dequant_fp8_ue8m0_to_bf16_kernel<<<static_cast<int>((deq_thds + 255) / 256), 256>>>(
            d_W_fp8, d_S_ue8m0, d_W_deq, total_blocks);
        CHECK_CUDA(quantize_bf16_to_wht16_nvfp4(d_W_deq, N, K, wht16, nullptr));

        Nvfp4PackedWeight view{};
        view.w_e2m1         = wht16.w_e2m1;
        view.s_ue4m3        = wht16.s_ue4m3_swiz;
        view.d_global_scale = wht16.d_global_scale;
        view.N              = N;
        view.K              = K;
        view.is_rotated     = false;

        // 3) Run exact MXFP8 reference vs WHT16-NVFP4 prefill shadow
        cublasStatus_t st_ref = CUBLAS_STATUS_SUCCESS;
        cublasStatus_t st_got = CUBLAS_STATUS_SUCCESS;
        if (clamped_relu2) {
            st_ref = mxfp8.gemm_mxfp8_after_clamped_relu2_to_bf16(
                d_W_fp8, d_S_ue8m0, d_X, d_X_e4m3, d_Y_ref, M, M_pad, N, K, 16.0f, nullptr, d_W_sf_swiz);
            st_got = nv4.gemm_nvfp4_clamped_relu2_wht16_fused_to_bf16(
                view, d_X, d_Y_got, M, M_pad, 16.0f, nullptr);
        } else {
            st_ref = mxfp8.gemm_mxfp8_to_bf16(
                d_W_fp8, d_S_ue8m0, d_X, d_X_e4m3, d_Y_ref, M, M_pad, N, K, nullptr, false, nullptr, d_W_sf_swiz);
            st_got = nv4.gemm_nvfp4_wht16_fused_to_bf16(
                view, d_X, d_Y_got, M, M_pad, nullptr, false, 256.0f, nullptr, 1.0f, true);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(y_elems), hy_got(y_elems);
        CHECK_CUDA(cudaMemcpy(hy_ref.data(), d_Y_ref, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_got.data(), d_Y_got, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        double dot = 0.0, nr = 0.0, ng = 0.0;
        size_t nan_inf = 0;
        for (size_t i = 0; i < y_elems; ++i) {
            const float a = __bfloat162float(hy_ref[i]);
            const float b = __bfloat162float(hy_got[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) { ++nan_inf; continue; }
            dot += static_cast<double>(a) * static_cast<double>(b);
            nr  += static_cast<double>(a) * static_cast<double>(a);
            ng  += static_cast<double>(b) * static_cast<double>(b);
        }
        const double cosine = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
        // Synthetic i.i.d. Gaussian FP4xFP4 theoretical cosine ~0.991 (SQNR ~17.5 dB).
        const bool ok = (st_ref == CUBLAS_STATUS_SUCCESS && st_got == CUBLAS_STATUS_SUCCESS &&
                         nan_inf == 0 && cosine >= 0.988);
        std::printf("  %-18s [M=%4d N=%4d K=%4d]: cos=%.6f nan=%zu st=(%d,%d) -> %s\n",
                    label, M, N, K, cosine, nan_inf, int(st_ref), int(st_got), ok ? "PASS" : "FAIL");

        free_wht16_nvfp4_weight(wht16);
        if (d_W_sf_swiz) cudaFree(d_W_sf_swiz);
        cudaFree(d_W_bf16); cudaFree(d_W_deq); cudaFree(d_X);
        cudaFree(d_Y_ref);  cudaFree(d_Y_got);
        cudaFree(d_W_fp8);  cudaFree(d_S_ue8m0); cudaFree(d_X_e4m3);
        return ok;
    };

    bool all_ok = true;
    all_ok &= test_proj("shared_w2_relu2", 1024, 3072, 4096, true);
    all_ok &= test_proj("gdp_wo_wht16",    1024, 3072, 1536, false);
    return all_ok;
}

} // namespace

int main() {
    bool ok = true;
    ok &= run_test1_moe_w2_bm256_bn128();
    ok &= run_test2_dsa_g2_mxfp8();
    ok &= run_test3_gdp_wy_no_hint();
    ok &= run_test4_layernorm_mxfp8_to_mxfp8();
    ok &= run_test5_wht16_shadow_parity();
    std::printf("\n====================================================================\n");
    std::printf("test_v11_prefill_125k OVERALL: %s\n", ok ? "PASS" : "FAIL");
    std::printf("====================================================================\n");
    return ok ? 0 : 1;
}
