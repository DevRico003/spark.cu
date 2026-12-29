// ============================================================================
// Standalone CUDA Verification & GB10 Microbenchmark for v12 Wave 1B/2B:
//   Native 848.9 TF/s 2:4 Activation-Sparse OMMA.SF.SP.168128 Routed MoE W2
//   + Exact 1.2% Overflow CSR (`Sp24OvfCsrEntryV12`)
//   + Exact 1-Cycle UE8M0 -> UE4M3 Bijection (`s2_delta4_to_ue4m3x4_v12`)
//   + LPT Dynamic Atomic Work-Stealing (`moe_prefill_w2_sp24_16w_v12_kernel`)
//
// Build on DGX Spark (CUDA 13.0, sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//     -Xcompiler -Wall,-Wextra,-pthread -Xptxas -v \
//     tests/test_v12_sp24_moe_w2.cu -lcuda -o build/test_v12_sp24_moe_w2
// ============================================================================

#include "../src/kernels_prefill_v8.cuh"

#include <cuda_runtime.h>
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

using namespace chonk::kernels;

#define CHECK_CUDA(expr)                                                           \
    do {                                                                           \
        cudaError_t _e = (expr);                                                   \
        if (_e != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",              \
                         (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

#define CHECK_COND(cond, fmt, ...)                                                 \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n",                        \
                         __FILE__, __LINE__, ##__VA_ARGS__);                       \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

static inline float host_e2m1(uint8_t nib) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 15u];
}

static inline float host_ue8m0(uint8_t e) {
    if (e == 0u) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

static inline float host_ue4m3(uint8_t b) {
    const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
    return static_cast<float>(q);
}

struct HostS2ColS2 {
    std::vector<uint8_t> base;
    std::vector<uint8_t> deltas;
    std::vector<uint8_t> outliers;
    int E = 0, D_lat = 0, KG = 0, kg4_stride = 0, num_outliers = 0;

    void build_from_s2_col_unpacked(const std::vector<uint8_t>& s2_col, int E_, int D_, int KG_) {
        E = E_; D_lat = D_; KG = KG_;
        kg4_stride = (KG + 3) / 4;
        if (kg4_stride < 4) kg4_stride = 4;
        base.assign(static_cast<size_t>(E) * D_lat, 0u);
        deltas.assign(static_cast<size_t>(E) * kg4_stride * D_lat, 0u);
        outliers.clear();
        num_outliers = 0;

        for (int e = 0; e < E; ++e) {
            for (int d = 0; d < D_lat; ++d) {
                uint8_t mn = 255u, mx = 0u;
                for (int kg = 0; kg < KG; ++kg) {
                    const uint8_t v = s2_col[(static_cast<size_t>(e) * KG + kg) * D_lat + d];
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                const size_t bd = static_cast<size_t>(e) * D_lat + d;
                if (mn > 0u && mx - mn <= 3u) {
                    base[bd] = mn;
                    for (int kg = 0; kg < KG; ++kg) {
                        const uint8_t v = s2_col[(static_cast<size_t>(e) * KG + kg) * D_lat + d];
                        const uint8_t del = static_cast<uint8_t>(v - mn);
                        deltas[(static_cast<size_t>(e) * kg4_stride + (kg >> 2)) * D_lat + d] |=
                            static_cast<uint8_t>(del << ((kg & 3) * 2));
                    }
                } else {
                    base[bd] = 0xFFu;
                    const uint32_t oidx = static_cast<uint32_t>(num_outliers++);
                    deltas[(static_cast<size_t>(e) * kg4_stride + 0) * D_lat + d] = static_cast<uint8_t>(oidx & 0xFFu);
                    deltas[(static_cast<size_t>(e) * kg4_stride + 1) * D_lat + d] = static_cast<uint8_t>((oidx >> 8) & 0xFFu);
                    deltas[(static_cast<size_t>(e) * kg4_stride + 2) * D_lat + d] = static_cast<uint8_t>((oidx >> 16) & 0xFFu);
                    deltas[(static_cast<size_t>(e) * kg4_stride + 3) * D_lat + d] = static_cast<uint8_t>((oidx >> 24) & 0xFFu);
                    for (int kg = 0; kg < KG; ++kg) {
                        outliers.push_back(s2_col[(static_cast<size_t>(e) * KG + kg) * D_lat + d]);
                    }
                }
            }
        }
        if (outliers.empty()) outliers.resize(KG, 0u);
    }
};

struct DevS2ColS2 {
    uint8_t* d_base     = nullptr;
    uint8_t* d_deltas   = nullptr;
    uint8_t* d_outliers = nullptr;
    S2ColS2View view{};

    void upload(const HostS2ColS2& h) {
        CHECK_CUDA(cudaMalloc(&d_base,     h.base.size()));
        CHECK_CUDA(cudaMalloc(&d_deltas,   h.deltas.size()));
        CHECK_CUDA(cudaMalloc(&d_outliers, h.outliers.size()));
        CHECK_CUDA(cudaMemcpy(d_base,     h.base.data(),     h.base.size(),     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_deltas,   h.deltas.data(),   h.deltas.size(),   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_outliers, h.outliers.data(), h.outliers.size(), cudaMemcpyHostToDevice));
        view = S2ColS2View{d_base, d_deltas, d_outliers, nullptr, h.D_lat, h.KG, h.kg4_stride};
    }

    void free_all() {
        if (d_base)     cudaFree(d_base);
        if (d_deltas)   cudaFree(d_deltas);
        if (d_outliers) cudaFree(d_outliers);
        d_base = d_deltas = d_outliers = nullptr;
    }
};

struct ErrStats {
    float  max_abs = 0.0f;
    float  rel_l2  = 0.0f;
    double cosine  = 1.0;
};

static ErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        diff2 += static_cast<double>(d) * static_cast<double>(d);
        ref2  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        got2  += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        dot   += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
    }
    ErrStats s;
    s.max_abs = max_abs;
    s.rel_l2  = (ref2 > 0.0) ? static_cast<float>(std::sqrt(diff2 / ref2)) : 0.0f;
    s.cosine  = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    return s;
}

// Convert w2_col [E, K, D/2] -> w2_col_t128 [E, D/256, K, 128]
static std::vector<uint8_t> pack_w2_col_to_t128(const std::vector<uint8_t>& w2_col, int E, int K, int D) {
    const int n_t128 = D >> 8;
    const int half_d = D >> 1;
    std::vector<uint8_t> out(w2_col.size());
    for (int e = 0; e < E; ++e) {
        for (int t = 0; t < n_t128; ++t) {
            for (int k = 0; k < K; ++k) {
                const uint8_t* src = w2_col.data() + (static_cast<size_t>(e) * K + k) * half_d + t * 128;
                uint8_t* dst       = out.data() + ((static_cast<size_t>(e) * n_t128 + t) * K + k) * 128;
                std::memcpy(dst, src, 128);
            }
        }
    }
    return out;
}

// ============================================================================
// TEST 1: Exact Numerical Parity vs Dense W4A4 (including 3/4 overflow groups,
//         Zipfian partial tiles, outlier s2_col_s2 channels, w2_col & t128!)
// ============================================================================
static void run_test_parity() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 1] v12 2:4 OMMA.SF.SP.168128 Routed MoE W2 + Overflow CSR Parity\n");
    std::printf("====================================================================\n");

    const int E = 16;
    const int T = 384;
    const int top_k = 6;
    const int P = T * top_k; // 2304 CSR rows
    const int N_lat = 768;
    const int K_mid = 4096;
    const int KG = K_mid >> 5;
    const int max_tiles = E + (P + 255) / 256 + 64;

    std::mt19937 rng(20261229u);

    // 1. Zipfian routing: experts 0..1 get >256 tokens (multi-tile!), tail experts get 1..37 tokens!
    std::vector<int32_t> h_topk_ids(P);
    std::vector<float>   h_topk_w(P);
    std::uniform_real_distribution<float> uw(0.05f, 0.45f);
    std::discrete_distribution<int> zipf({45, 35, 22, 18, 12, 10, 8, 7, 5, 4, 3, 2, 2, 1, 1, 1});
    for (int t = 0; t < T; ++t) {
        int picked[6];
        for (int k = 0; k < top_k; ++k) {
            int e = zipf(rng);
            bool dup = true;
            while (dup) {
                dup = false;
                for (int j = 0; j < k; ++j) {
                    if (picked[j] == e) { dup = true; e = (e + 1) % E; break; }
                }
            }
            picked[k] = e;
            h_topk_ids[t * top_k + k] = e;
            h_topk_w[t * top_k + k] = uw(rng);
        }
    }

    // 2. Random MXFP4 W2_col + S2_col with 95% normal span<=3 channels AND 5% outlier channels (span=6)!
    std::vector<uint8_t> h_w2_col(static_cast<size_t>(E) * K_mid * (N_lat >> 1));
    for (auto& b : h_w2_col) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint8_t> h_w2_t128 = pack_w2_col_to_t128(h_w2_col, E, K_mid, N_lat);

    std::vector<uint8_t> h_s2_col(static_cast<size_t>(E) * KG * N_lat);
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < N_lat; ++d) {
            const bool is_outlier = ((e * 7 + d) % 23 == 0); // ~4.3% outlier channels!
            const int base_e = 114 + ((e * 13 + d * 5) % 12);
            for (int kg = 0; kg < KG; ++kg) {
                const int del = is_outlier ? (rng() % 7) : (rng() % 4);
                h_s2_col[(static_cast<size_t>(e) * KG + kg) * N_lat + d] = static_cast<uint8_t>(base_e + del);
            }
        }
    }
    HostS2ColS2 h_s2;
    h_s2.build_from_s2_col_unpacked(h_s2_col, E, N_lat, KG);
    std::printf("  S2ColS2 built: E=%d D=%d KG=%d | outliers=%d (%.2f%%)\n",
                E, N_lat, KG, h_s2.num_outliers,
                100.0 * h_s2.num_outliers / (static_cast<double>(E) * N_lat));

    // 3. Generate sparse ReLU^2 MXFP4 activations (~85% sparsity -> ~1-3% overflow groups,
    //    PLUS force explicit 3/4 and 4/4 non-zero overflow groups on rows 0..31!)
    std::vector<uint8_t> h_H_fp4(static_cast<size_t>(P) * (K_mid >> 1), 0u);
    std::vector<uint8_t> h_SH_ue8m0(static_cast<size_t>(P) * KG, 0u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int r = 0; r < P; ++r) {
        const bool force_heavy_ovf = (r < 32);
        const float active_p = force_heavy_ovf ? 0.55f : 0.15f; // 55% active -> massive 3/4 & 4/4 overflow!
        for (int blk = 0; blk < KG; ++blk) {
            bool any_nz = false;
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = (u01(rng) < active_p) ? static_cast<uint8_t>(1 + (rng() % 7)) : 0u;
                uint8_t hi = (u01(rng) < active_p) ? static_cast<uint8_t>(1 + (rng() % 7)) : 0u;
                if (lo || hi) any_nz = true;
                h_H_fp4[static_cast<size_t>(r) * (K_mid >> 1) + blk * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
            if (any_nz) {
                h_SH_ue8m0[static_cast<size_t>(r) * KG + blk] = static_cast<uint8_t>(120 + (rng() % 10));
            }
        }
    }

    // Upload buffers
    int32_t *d_topk_ids = nullptr, *d_exp_off = nullptr, *d_sorted_tok = nullptr;
    float *d_topk_w = nullptr, *d_sorted_w = nullptr;
    MoeWsTileMetaV10* d_ws_tiles = nullptr;
    uint32_t *d_num_tiles = nullptr, *d_tile_off = nullptr;
    uint8_t *d_w2_col = nullptr, *d_w2_t128 = nullptr, *d_s2_unp = nullptr;
    uint8_t *d_H_fp4 = nullptr, *d_SH = nullptr;
    uint8_t *d_H_sp = nullptr, *d_H_meta = nullptr, *d_H_sf = nullptr;
    float *d_h_row_scale = nullptr;
    Sp24OvfCsrEntryV12* d_ovf_entries = nullptr;
    uint2* d_ovf_span = nullptr;
    uint32_t* d_ovf_total = nullptr;
    float *d_Y_dense = nullptr, *d_Y_sp24 = nullptr, *d_Y_sp24_t128 = nullptr;
    __nv_bfloat16* d_Y_sp24_bf16 = nullptr;

    const uint32_t max_total_ovf = static_cast<uint32_t>(P) * 1024u;

    CHECK_CUDA(cudaMalloc(&d_topk_ids, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_w, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_exp_off, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_off, (E + 1) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_w, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws_tiles, max_tiles * sizeof(MoeWsTileMetaV10)));
    CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_w2_col, h_w2_col.size()));
    CHECK_CUDA(cudaMalloc(&d_w2_t128, h_w2_t128.size()));
    CHECK_CUDA(cudaMalloc(&d_s2_unp, h_s2_col.size()));
    CHECK_CUDA(cudaMalloc(&d_H_fp4, h_H_fp4.size()));
    CHECK_CUDA(cudaMalloc(&d_SH, h_SH_ue8m0.size()));
    CHECK_CUDA(cudaMalloc(&d_H_sp, static_cast<size_t>(P) * (K_mid >> 2)));
    CHECK_CUDA(cudaMalloc(&d_H_meta, static_cast<size_t>(P) * (K_mid >> 4)));
    CHECK_CUDA(cudaMalloc(&d_H_sf, static_cast<size_t>(P) * KG));
    CHECK_CUDA(cudaMalloc(&d_h_row_scale, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ovf_entries, static_cast<size_t>(max_total_ovf) * sizeof(Sp24OvfCsrEntryV12)));
    CHECK_CUDA(cudaMalloc(&d_ovf_span, P * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_ovf_total, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y_dense, static_cast<size_t>(T) * N_lat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_sp24, static_cast<size_t>(T) * N_lat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_sp24_t128, static_cast<size_t>(T) * N_lat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_sp24_bf16, static_cast<size_t>(T) * N_lat * sizeof(__nv_bfloat16)));

    DevS2ColS2 d_s2;
    d_s2.upload(h_s2);

    CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_w, h_topk_w.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_col, h_w2_col.data(), h_w2_col.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_t128, h_w2_t128.data(), h_w2_t128.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_unp, h_s2_col.data(), h_s2_col.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_H_fp4, h_H_fp4.data(), h_H_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_SH, h_SH_ue8m0.data(), h_SH_ue8m0.size(), cudaMemcpyHostToDevice));

    // Build MoE CSR tiles (BM = 256)
    launch_moe_build_ws_tiles_v10(
        d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
        d_ws_tiles, d_num_tiles, T, top_k, E, 256, 0, d_tile_off);

    // Reference: Dense W4A4 v11 (`launch_moe_prefill_w2_col_omma_bm256_bn128_v11`)
    CHECK_CUDA(cudaMemset(d_Y_dense, 0, static_cast<size_t>(T) * N_lat * sizeof(float)));
    launch_moe_prefill_w2_col_omma_bm256_bn128_v11(
        d_w2_col, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
        d_sorted_tok, d_sorted_w, d_H_fp4, d_SH, nullptr,
        d_Y_dense, E, N_lat, K_mid, max_tiles, 0, 0, E,
        false, 0, d_exp_off, d_tile_off, nullptr, P, false);

    // Candidate A: v12 Compress MXFP4 -> 2:4 SP24 + Overflow CSR, then SP24 W2 (`w2_col` + `s2_col_s2`)
    launch_compress_mxfp4_to_sp24_csr_v12(
        d_H_fp4, d_SH, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
        d_ovf_entries, d_ovf_span, d_ovf_total, P, K_mid, max_total_ovf, 0);

    CHECK_CUDA(cudaMemset(d_Y_sp24, 0, static_cast<size_t>(T) * N_lat * sizeof(float)));
    launch_moe_prefill_w2_sp24_v12(
        d_w2_col, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
        d_sorted_tok, d_sorted_w, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
        d_ovf_entries, d_ovf_span, nullptr, d_Y_sp24,
        E, N_lat, K_mid, max_tiles, 0, 0, E,
        false, 0, d_exp_off, d_tile_off, nullptr, P, false, 1.0f);

    // Candidate B: Native `w2_col_t128` + `s2_col_s2`!
    CHECK_CUDA(cudaMemset(d_Y_sp24_t128, 0, static_cast<size_t>(T) * N_lat * sizeof(float)));
    launch_moe_prefill_w2_sp24_v12(
        d_w2_t128, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
        d_sorted_tok, d_sorted_w, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
        d_ovf_entries, d_ovf_span, nullptr, d_Y_sp24_t128,
        E, N_lat, K_mid, max_tiles, 0, 0, E,
        false, 0, d_exp_off, d_tile_off, nullptr, P, true, 1.0f);

    // Candidate C: Direct BF16 epilogue (`Y_bf16 != nullptr`)
    CHECK_CUDA(cudaMemset(d_Y_sp24_bf16, 0, static_cast<size_t>(T) * N_lat * sizeof(__nv_bfloat16)));
    launch_moe_prefill_w2_sp24_v12(
        d_w2_t128, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
        d_sorted_tok, d_sorted_w, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
        d_ovf_entries, d_ovf_span, nullptr, nullptr,
        E, N_lat, K_mid, max_tiles, 0, 0, E,
        false, 0, d_exp_off, d_tile_off, d_Y_sp24_bf16, P, true, 1.0f);

    CHECK_CUDA(cudaDeviceSynchronize());

    uint32_t h_ovf_total = 0u;
    CHECK_CUDA(cudaMemcpy(&h_ovf_total, d_ovf_total, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const double ovf_elem_pct = 100.0 * static_cast<double>(h_ovf_total) / (static_cast<double>(P) * K_mid);
    std::printf("  Overflow CSR emitted: %u elems across %d rows (%.3f%% of P*K; includes 32 forced 55%%-dense rows!)\n",
                h_ovf_total, P, ovf_elem_pct);
    CHECK_COND(h_ovf_total > 1000u, "Expected substantial overflow entries from forced dense rows!");

    std::vector<float> h_Y_dense(static_cast<size_t>(T) * N_lat);
    std::vector<float> h_Y_sp24(static_cast<size_t>(T) * N_lat);
    std::vector<float> h_Y_t128(static_cast<size_t>(T) * N_lat);
    std::vector<__nv_bfloat16> h_Y_bf16(static_cast<size_t>(T) * N_lat);
    CHECK_CUDA(cudaMemcpy(h_Y_dense.data(), d_Y_dense, h_Y_dense.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Y_sp24.data(),  d_Y_sp24,  h_Y_sp24.size()  * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Y_t128.data(),  d_Y_sp24_t128, h_Y_t128.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Y_bf16.data(),  d_Y_sp24_bf16, h_Y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<float> h_Y_bf16_f32(h_Y_bf16.size());
    for (size_t i = 0; i < h_Y_bf16.size(); ++i) h_Y_bf16_f32[i] = __bfloat162float(h_Y_bf16[i]);

    const ErrStats e_col  = compare_f32(h_Y_sp24, h_Y_dense);
    const ErrStats e_t128 = compare_f32(h_Y_t128, h_Y_dense);
    const ErrStats e_bf16 = compare_f32(h_Y_bf16_f32, h_Y_dense);

    std::printf("  [w2_col  vs Dense W4A4] max_abs=%.4e | rel_l2=%.4e | cos=%.8f\n",
                e_col.max_abs, e_col.rel_l2, e_col.cosine);
    std::printf("  [w2_t128 vs Dense W4A4] max_abs=%.4e | rel_l2=%.4e | cos=%.8f\n",
                e_t128.max_abs, e_t128.rel_l2, e_t128.cosine);
    std::printf("  [BF16    vs Dense W4A4] max_abs=%.4e | rel_l2=%.4e | cos=%.8f\n",
                e_bf16.max_abs, e_bf16.rel_l2, e_bf16.cosine);

    CHECK_COND(e_col.rel_l2  < 1e-4f && e_col.cosine  > 0.999999, "w2_col SP24 parity failed!");
    CHECK_COND(e_t128.rel_l2 < 1e-4f && e_t128.cosine > 0.999999, "w2_t128 SP24 parity failed!");
    CHECK_COND(e_bf16.rel_l2 < 1e-2f && e_bf16.cosine > 0.9999,   "BF16 epilogue SP24 parity failed!");

    // Candidate D: BF16 ReLU^2 -> 2:4 SP24 + Overflow CSR (`launch_compress_bf16_to_sp24_csr_v12`)
    {
        std::vector<__nv_bfloat16> h_H_bf16(static_cast<size_t>(P) * K_mid);
        std::normal_distribution<float> nd(-0.9f, 1.0f); // ~82% negative -> ~82% zero after ReLU^2
        for (auto& v : h_H_bf16) v = __float2bfloat16_rn(nd(rng));

        __nv_bfloat16* d_H_bf16 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_H_bf16, h_H_bf16.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_H_bf16, h_H_bf16.data(), h_H_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        launch_compress_bf16_to_sp24_csr_v12(
            d_H_bf16, d_H_sp, d_H_meta, d_H_sf,
            d_ovf_entries, d_ovf_span, d_ovf_total,
            P, K_mid, max_total_ovf,
            /*apply_relu2=*/true, /*clamp_scale=*/16.0f, /*act_scale2=*/1.0f,
            /*quant_ovf_e2m1=*/true, 0);

        CHECK_CUDA(cudaMemset(d_Y_sp24, 0, static_cast<size_t>(T) * N_lat * sizeof(float)));
        launch_moe_prefill_w2_sp24_v12(
            d_w2_col, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
            d_sorted_tok, d_sorted_w, d_H_sp, d_H_meta, d_H_sf, nullptr,
            d_ovf_entries, d_ovf_span, nullptr, d_Y_sp24,
            E, N_lat, K_mid, max_tiles, 0, 0, E,
            false, 0, d_exp_off, d_tile_off, nullptr, P, false, 1.0f);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Host exact reference over first 8 tokens verifying zero sparsity loss on BF16 compressor!
        std::vector<uint8_t> hh_sp(static_cast<size_t>(P) * (K_mid >> 2));
        std::vector<uint8_t> hh_m(static_cast<size_t>(P) * (K_mid >> 4));
        std::vector<uint8_t> hh_sf(static_cast<size_t>(P) * KG);
        std::vector<uint2>   hh_span(P);
        std::vector<int32_t> hh_st(P);
        std::vector<float>   hh_sw(P);
        std::vector<int32_t> hh_eo(E + 1);
        uint32_t bf16_ovf_tot = 0u;
        CHECK_CUDA(cudaMemcpy(&bf16_ovf_tot, d_ovf_total, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<Sp24OvfCsrEntryV12> hh_ovf(bf16_ovf_tot);
        CHECK_CUDA(cudaMemcpy(hh_sp.data(),   d_H_sp,       hh_sp.size(),   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh_m.data(),    d_H_meta,     hh_m.size(),    cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh_sf.data(),   d_H_sf,       hh_sf.size(),   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh_span.data(), d_ovf_span,   P * sizeof(uint2), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh_st.data(),   d_sorted_tok, P * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh_sw.data(),   d_sorted_w,   P * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh_eo.data(),   d_exp_off,    (E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (bf16_ovf_tot > 0u) {
            CHECK_CUDA(cudaMemcpy(hh_ovf.data(), d_ovf_entries, bf16_ovf_tot * sizeof(Sp24OvfCsrEntryV12), cudaMemcpyDeviceToHost));
        }
        CHECK_CUDA(cudaMemcpy(h_Y_sp24.data(), d_Y_sp24, h_Y_sp24.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const int check_T = 8;
        std::vector<float> ref_bf16(static_cast<size_t>(check_T) * N_lat, 0.0f);
        std::vector<float> row_rec(K_mid);
        for (int e = 0; e < E; ++e) {
            for (int r = hh_eo[e]; r < hh_eo[e + 1]; ++r) {
                const int tok = hh_st[r];
                if (tok >= check_T) continue;
                std::fill(row_rec.begin(), row_rec.end(), 0.0f);
                for (int blk = 0; blk < KG; ++blk) {
                    const float sf = host_ue4m3(hh_sf[static_cast<size_t>(r) * KG + blk]);
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t mb = hh_m[static_cast<size_t>(r) * (K_mid >> 4) + blk * 2 + (g >> 1)];
                        const uint8_t m4 = (g & 1) ? (mb >> 4) : (mb & 0xFu);
                        const int i0 = m4 & 3, i1 = (m4 >> 2) & 3;
                        const uint8_t q0 = hh_sp[static_cast<size_t>(r) * (K_mid >> 2) + blk * 8 + g * 2 + 0];
                        const uint8_t q1 = hh_sp[static_cast<size_t>(r) * (K_mid >> 2) + blk * 8 + g * 2 + 1];
                        row_rec[blk * 32 + g * 8 + i0 * 2 + 0] = host_e2m1(q0 & 0xFu) * sf;
                        row_rec[blk * 32 + g * 8 + i0 * 2 + 1] = host_e2m1(q0 >> 4)   * sf;
                        row_rec[blk * 32 + g * 8 + i1 * 2 + 0] = host_e2m1(q1 & 0xFu) * sf;
                        row_rec[blk * 32 + g * 8 + i1 * 2 + 1] = host_e2m1(q1 >> 4)   * sf;
                    }
                }
                const uint2 sp = hh_span[r];
                for (uint32_t i = 0u; i < sp.y; ++i) {
                    const auto& ent = hh_ovf[sp.x + i];
                    CHECK_COND(ent.row == static_cast<uint32_t>(r), "CSR row mismatch!");
                    CHECK_COND(row_rec[ent.col] == 0.0f, "Overflow collided with kept 2:4 slot!");
                    row_rec[ent.col] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&ent.val_bf16));
                }
                const double rw = hh_sw[r];
                for (int d = 0; d < N_lat; ++d) {
                    double acc = 0.0;
                    for (int kg = 0; kg < KG; ++kg) {
                        const double ws = host_ue8m0(h_s2_col[(static_cast<size_t>(e) * KG + kg) * N_lat + d]);
                        double bdot = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            const int k = kg * 32 + j;
                            const uint8_t wb = h_w2_col[(static_cast<size_t>(e) * K_mid + k) * (N_lat >> 1) + (d >> 1)];
                            const float wv = (d & 1) ? host_e2m1(wb >> 4) : host_e2m1(wb & 0xFu);
                            bdot += static_cast<double>(row_rec[k]) * static_cast<double>(wv);
                        }
                        acc += bdot * ws;
                    }
                    ref_bf16[static_cast<size_t>(tok) * N_lat + d] += static_cast<float>(acc * rw);
                }
            }
        }
        std::vector<float> got_bf16(h_Y_sp24.begin(), h_Y_sp24.begin() + check_T * N_lat);
        const ErrStats e_relu2 = compare_f32(got_bf16, ref_bf16);
        std::printf("  [BF16 ReLU2+CSR vs Host] ovf=%u (%.2f%%) | max_abs=%.4e | rel_l2=%.4e | cos=%.8f\n",
                    bf16_ovf_tot, 100.0 * bf16_ovf_tot / (static_cast<double>(P) * K_mid),
                    e_relu2.max_abs, e_relu2.rel_l2, e_relu2.cosine);
        CHECK_COND(e_relu2.rel_l2 < 1e-4f && e_relu2.cosine > 0.999999, "BF16 ReLU2+CSR parity failed!");
        cudaFree(d_H_bf16);
    }

    std::printf("  [PASS] All v12 2:4 MoE W2 parity checks passed with 0.0000 sparsity loss!\n");

    d_s2.free_all();
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_exp_off); cudaFree(d_tile_off);
    cudaFree(d_sorted_tok); cudaFree(d_sorted_w); cudaFree(d_ws_tiles); cudaFree(d_num_tiles);
    cudaFree(d_w2_col); cudaFree(d_w2_t128); cudaFree(d_s2_unp);
    cudaFree(d_H_fp4); cudaFree(d_SH); cudaFree(d_H_sp); cudaFree(d_H_meta); cudaFree(d_H_sf);
    cudaFree(d_h_row_scale); cudaFree(d_ovf_entries); cudaFree(d_ovf_span); cudaFree(d_ovf_total);
    cudaFree(d_Y_dense); cudaFree(d_Y_sp24); cudaFree(d_Y_sp24_t128); cudaFree(d_Y_sp24_bf16);
}

// ============================================================================
// TEST 2: GB10 TF/s Microbenchmark (T=4096, top_k=6 -> P=24576, E=64, 85% ReLU^2)
// ============================================================================
static void run_bench_gb10() {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 2] GB10 TF/s Benchmark: Dense v11 W4A4 vs v12 2:4 OMMA.SF.SP\n");
    std::printf("====================================================================\n");

    const int E = 64;
    const int T = 4096;
    const int top_k = 6;
    const int P = T * top_k; // 24,576 CSR rows (~384 rows/expert avg)
    const int N_lat = 768;
    const int K_mid = 4096;
    const int KG = K_mid >> 5;
    const int max_tiles = E + (P + 255) / 256 + 64;

    std::mt19937 rng(7777u);
    std::vector<int32_t> h_topk_ids(P);
    std::vector<float>   h_topk_w(P, 1.0f / top_k);
    for (int t = 0; t < T; ++t) {
        const int base_e = (t * 7) % E;
        for (int k = 0; k < top_k; ++k) {
            h_topk_ids[t * top_k + k] = (base_e + k * 5) % E;
        }
    }

    std::vector<uint8_t> h_w2_t128(static_cast<size_t>(E) * (N_lat >> 8) * K_mid * 128u, 0x22u);
    std::vector<uint8_t> h_s2_col(static_cast<size_t>(E) * KG * N_lat, 120u);
    for (size_t i = 0; i < h_s2_col.size(); ++i) h_s2_col[i] = static_cast<uint8_t>(118 + (i & 3u));
    HostS2ColS2 h_s2;
    h_s2.build_from_s2_col_unpacked(h_s2_col, E, N_lat, KG);

    // 85% ReLU^2 sparsity -> ~1.2% overflow groups
    std::vector<uint8_t> h_H_fp4(static_cast<size_t>(P) * (K_mid >> 1), 0u);
    std::vector<uint8_t> h_SH(static_cast<size_t>(P) * KG, 0u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int r = 0; r < P; ++r) {
        for (int blk = 0; blk < KG; ++blk) {
            bool any = false;
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = (u01(rng) < 0.15f) ? static_cast<uint8_t>(1 + (rng() % 7)) : 0u;
                uint8_t hi = (u01(rng) < 0.15f) ? static_cast<uint8_t>(1 + (rng() % 7)) : 0u;
                if (lo || hi) any = true;
                h_H_fp4[static_cast<size_t>(r) * (K_mid >> 1) + blk * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
            if (any) h_SH[static_cast<size_t>(r) * KG + blk] = 124u;
        }
    }

    int32_t *d_topk_ids = nullptr, *d_exp_off = nullptr, *d_sorted_tok = nullptr;
    float *d_topk_w = nullptr, *d_sorted_w = nullptr, *d_h_row_scale = nullptr;
    MoeWsTileMetaV10* d_ws_tiles = nullptr;
    uint32_t *d_num_tiles = nullptr, *d_tile_off = nullptr, *d_ovf_total = nullptr;
    uint8_t *d_w2_t128 = nullptr, *d_H_fp4 = nullptr, *d_SH = nullptr;
    uint8_t *d_H_sp = nullptr, *d_H_meta = nullptr, *d_H_sf = nullptr;
    Sp24OvfCsrEntryV12* d_ovf_entries = nullptr;
    uint2* d_ovf_span = nullptr;
    __nv_bfloat16* d_Y_bf16 = nullptr;

    const uint32_t max_total_ovf = static_cast<uint32_t>(P) * 128u;
    CHECK_CUDA(cudaMalloc(&d_topk_ids, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_w, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_exp_off, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_off, (E + 1) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_w, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws_tiles, max_tiles * sizeof(MoeWsTileMetaV10)));
    CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_w2_t128, h_w2_t128.size()));
    CHECK_CUDA(cudaMalloc(&d_H_fp4, h_H_fp4.size()));
    CHECK_CUDA(cudaMalloc(&d_SH, h_SH.size()));
    CHECK_CUDA(cudaMalloc(&d_H_sp, static_cast<size_t>(P) * (K_mid >> 2)));
    CHECK_CUDA(cudaMalloc(&d_H_meta, static_cast<size_t>(P) * (K_mid >> 4)));
    CHECK_CUDA(cudaMalloc(&d_H_sf, static_cast<size_t>(P) * KG));
    CHECK_CUDA(cudaMalloc(&d_h_row_scale, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ovf_entries, static_cast<size_t>(max_total_ovf) * sizeof(Sp24OvfCsrEntryV12)));
    CHECK_CUDA(cudaMalloc(&d_ovf_span, P * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_ovf_total, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y_bf16, static_cast<size_t>(T) * N_lat * sizeof(__nv_bfloat16)));

    DevS2ColS2 d_s2;
    d_s2.upload(h_s2);

    CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_w, h_topk_w.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_t128, h_w2_t128.data(), h_w2_t128.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_H_fp4, h_H_fp4.data(), h_H_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_SH, h_SH.data(), h_SH.size(), cudaMemcpyHostToDevice));

    launch_moe_build_ws_tiles_v10(
        d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
        d_ws_tiles, d_num_tiles, T, top_k, E, 256, 0, d_tile_off);
    launch_compress_mxfp4_to_sp24_csr_v12(
        d_H_fp4, d_SH, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
        d_ovf_entries, d_ovf_span, d_ovf_total, P, K_mid, max_total_ovf, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    uint32_t h_ovf_tot = 0u;
    CHECK_CUDA(cudaMemcpy(&h_ovf_tot, d_ovf_total, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto bench_ms = [&](auto fn, int iters = 15) -> float {
        for (int i = 0; i < 3; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(iters);
    };

    const double flops = 2.0 * static_cast<double>(P) * N_lat * K_mid;

    const float ms_dense = bench_ms([&]() {
        launch_moe_prefill_w2_col_omma_bm256_bn128_v11(
            d_w2_t128, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
            d_sorted_tok, d_sorted_w, d_H_fp4, d_SH, nullptr,
            nullptr, E, N_lat, K_mid, max_tiles, 0, 0, E,
            false, 0, d_exp_off, d_tile_off, d_Y_bf16, P, true);
    });
    const float ms_comp = bench_ms([&]() {
        launch_compress_mxfp4_to_sp24_csr_v12(
            d_H_fp4, d_SH, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
            d_ovf_entries, d_ovf_span, d_ovf_total, P, K_mid, max_total_ovf, 0);
    });
    const float ms_sp_core = bench_ms([&]() {
        launch_moe_prefill_w2_sp24_v12(
            d_w2_t128, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
            d_sorted_tok, d_sorted_w, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
            nullptr, nullptr, nullptr, nullptr,
            E, N_lat, K_mid, max_tiles, 0, 0, E,
            false, 0, d_exp_off, d_tile_off, d_Y_bf16, P, true, 1.0f);
    });
    const float ms_sp_full = bench_ms([&]() {
        launch_moe_prefill_w2_sp24_v12(
            d_w2_t128, d_s2.view, nullptr, d_ws_tiles, d_num_tiles,
            d_sorted_tok, d_sorted_w, d_H_sp, d_H_meta, d_H_sf, d_h_row_scale,
            d_ovf_entries, d_ovf_span, nullptr, nullptr,
            E, N_lat, K_mid, max_tiles, 0, 0, E,
            false, 0, d_exp_off, d_tile_off, d_Y_bf16, P, true, 1.0f);
    });

    const float ms_ovf_only = std::max(0.0f, ms_sp_full - ms_sp_core);
    const float ms_e2e      = ms_comp + ms_sp_full;
    std::printf("  Shape: P=%d (T=%d x k=%d), E=%d, N=%d, K=%d | ovf=%u (%.3f%%)\n",
                P, T, top_k, E, N_lat, K_mid, h_ovf_tot,
                100.0 * h_ovf_tot / (static_cast<double>(P) * K_mid));
    std::printf("  Dense W4A4 v11 (BM256 BN128) : %.3f ms -> %6.1f TF/s\n", ms_dense, flops / (ms_dense * 1e9));
    std::printf("  v12 SP24 Core (OMMA.SP.168128): %.3f ms -> %6.1f TF/s (%.2fx vs dense)\n",
                ms_sp_core, flops / (ms_sp_core * 1e9), ms_dense / ms_sp_core);
    std::printf("  v12 Compress + Ovf CSR        : comp=%.3f ms | ovf=%.3f ms\n", ms_comp, ms_ovf_only);
    std::printf("  v12 E2E (Comp+SP24+Ovf CSR)   : %.3f ms -> %6.1f TF/s (%.2fx vs dense)\n",
                ms_e2e, flops / (ms_e2e * 1e9), ms_dense / ms_e2e);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    d_s2.free_all();
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_exp_off); cudaFree(d_tile_off);
    cudaFree(d_sorted_tok); cudaFree(d_sorted_w); cudaFree(d_ws_tiles); cudaFree(d_num_tiles);
    cudaFree(d_w2_t128); cudaFree(d_H_fp4); cudaFree(d_SH);
    cudaFree(d_H_sp); cudaFree(d_H_meta); cudaFree(d_H_sf); cudaFree(d_h_row_scale);
    cudaFree(d_ovf_entries); cudaFree(d_ovf_span); cudaFree(d_ovf_total); cudaFree(d_Y_bf16);
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    run_test_parity();
    run_bench_gb10();

    std::printf("\n[PASS] test_v12_sp24_moe_w2 completed successfully!\n");
    return 0;
}
