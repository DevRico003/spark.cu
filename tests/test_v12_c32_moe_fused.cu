// ============================================================================
// Standalone GPU Parity & GB10 Timing Test for V12 Wave 4 Front 1 (C4/C8):
//   (a) `fused_moe_router_and_latent_down_v10_tc` (M = 16, 24, 32, BF16 & FP8 gate)
//   (b) `moe_router_topk10_and_adaptive_dedup_v10_list` (M = 16, 24, 32, U > 256,
//       including `-1` pruned slot marking & zero-memset W2 det compatibility)
//   (c) `fused_lat_rmsnorm_up_fp8_v10_tc` (M = 16, 24, 32, <6,3> & <4,4>)
//   (d) `tau_eff`-filtered `d_h_nz_mask` (relu2_tau = 0.05f & tau_eff = 0.05f)
//       end-to-end W1 -> `moe_w2_sparse_v10_m4_12_list` / `moe_w2_mlp768_det_v10`
//       with zero-memset NaN-poisoned `slot_partials` verification
//   (d2) Widened M = 17, 24, 31, 32 fast sparse-list W2 (`m4_12_list` + `t128_list`)
//       exact parity (`max_abs < 1e-4`, `cos >= 0.999999`) including cnt > 16
//       (`cnt = 17, 18, 19, 24, 31, 32`) & U > 256 (`U = 280, 289`) + NaN zero_out check
//   (e) GB10 ms/layer timing benchmark for M = 16, 24, 32 (`W2_det(old)` vs `W2_fast_list_m32(new)`)
//
// Build & run on DGX Spark (GB10 sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc
//        -Xcompiler -Wall,-Wextra,-pthread --ptxas-options=-v
//        tests/test_v12_c32_moe_fused.cu -o build/test_v12_c32_moe_fused
//   ./build/test_v12_c32_moe_fused
//   ./build/test_v12_c32_moe_fused --bench
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_misc.cuh"
#include "kernels_moe_adaptive.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_pdl_gdp_v8.cuh"
#include "kernels_silicon_v10.cuh"
#include "kernels_moe_v10_fast.cuh"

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
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t err__ = (expr);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                       \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(err__));        \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct ErrStats {
    float  max_abs;
    float  max_rel;
    double cosine;
};

static ErrStats compare_f32(const float* got, const float* ref, size_t n) {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            return ErrStats{INFINITY, INFINITY, -1.0};
        }
        const float d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        const float denom = std::max(std::fabs(r), 1e-3f);
        if (d / denom > max_rel) max_rel = d / denom;
        dot += static_cast<double>(g) * static_cast<double>(r);
        na  += static_cast<double>(g) * static_cast<double>(g);
        nb  += static_cast<double>(r) * static_cast<double>(r);
    }
    const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return ErrStats{max_abs, max_rel, cos_v};
}

static ErrStats compare_gpu_f32(const float* d_got, const float* d_ref, size_t n) {
    std::vector<float> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    return compare_f32(h_got.data(), h_ref.data(), n);
}

static ErrStats compare_gpu_bf16_vs_f32_ref(const __nv_bfloat16* d_got, const float* d_ref_f32, size_t n) {
    std::vector<__nv_bfloat16> h_got(n);
    std::vector<float> h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_f32, n * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __bfloat162float(h_got[i]);
        fr[i] = __bfloat162float(__float2bfloat16_rn(h_ref[i]));
    }
    return compare_f32(fg.data(), fr.data(), n);
}

static ErrStats compare_gpu_bf16(const __nv_bfloat16* d_got, const __nv_bfloat16* d_ref, size_t n) {
    std::vector<__nv_bfloat16> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __bfloat162float(h_got[i]);
        fr[i] = __bfloat162float(h_ref[i]);
    }
    return compare_f32(fg.data(), fr.data(), n);
}

static ErrStats compare_gpu_h16(const __half* d_got, const __half* d_ref, size_t n) {
    std::vector<__half> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __half2float(h_got[i]);
        fr[i] = __half2float(h_ref[i]);
    }
    return compare_f32(fg.data(), fr.data(), n);
}

static uint16_t fp16_to_u16(__half x) {
    uint16_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// Exact FP64 reference kernels for BF16 GEMM, FP8 GEMM, and MoE W2
__global__ void ref_bf16_gemm_f64_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int n = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (n >= N || m >= M) return;
    double acc = 0.0;
    const __nv_bfloat16* w_row = W + static_cast<size_t>(n) * K;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(__bfloat162float(w_row[k])) *
               static_cast<double>(__bfloat162float(x_row[k]));
    }
    Y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
}

__global__ void ref_fp8_gemm_f64_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_u8,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int n = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (n >= N || m >= M) return;
    const int k_blocks = K >> 5;
    const uint8_t* w_row = W_fp8 + static_cast<size_t>(n) * K;
    const uint8_t* s_row = S_u8  + static_cast<size_t>(n) * k_blocks;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    double acc = 0.0;
    for (int blk = 0; blk < k_blocks; ++blk) {
        const double sc = static_cast<double>(ue8m0_to_f32(s_row[blk]));
        double bsum = 0.0;
        const int base = blk << 5;
        for (int j = 0; j < 32; ++j) {
            __nv_fp8_e4m3 f8;
            f8.__x = w_row[base + j];
            bsum += static_cast<double>(static_cast<float>(f8)) *
                    static_cast<double>(__bfloat162float(x_row[base + j]));
        }
        acc += bsum * sc;
    }
    Y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
}

__global__ void test_bf16_to_half_v12_kernel(
    const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__bfloat162float(in[i]));
}

__global__ void fill_f32_pattern_kernel(float* dst, size_t n, uint32_t bits) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float(bits);
}

__global__ void l2_flush_v12_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= (v.x + v.y + v.z + v.w);
    }
    if (acc == 0xDEADBEEFu && idx == 0) *sink = acc;
}

// Exact FP64 reference for Routed MoE W2 directly on w2_col + s2_col_s2
__global__ void ref_moe_w2_col_f64_v12_kernel(
    const uint8_t* __restrict__ w2_col,
    S2ColS2View s2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const __half*  __restrict__ h_mid,
    float*         __restrict__ out_lat,
    int M, int max_cnt_stride, int D_lat, int N_mid,
    float relu2_tau, float act_scale) {
    const int d   = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int tok = static_cast<int>(blockIdx.y);
    if (d >= D_lat || tok >= M) return;

    const int U = *d_num_unique;
    const int half_d = D_lat >> 1;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    double total = 0.0;
    for (int u = 0; u < U; ++u) {
        const int e = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        if (e < 0 || cnt <= 0) continue;
        for (int c = 0; c < cnt; ++c) {
            const int idx_u = u * max_cnt_stride + c;
            if (d_u_toks[idx_u] != tok) continue;
            const int slot = d_u_slots[idx_u];
            const double rw = static_cast<double>(d_u_rws[idx_u]) * static_cast<double>(act_scale);

            const uint8_t* w_e       = w2_col + static_cast<size_t>(e) * N_mid * half_d;
            const uint8_t* s2_base_e = s2.base + static_cast<size_t>(e) * D_lat;
            const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(e) * s2.kg4_stride * D_lat;
            const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(e) * D_lat) : nullptr;
            const uint8_t  base_v    = s2_base_e[d];
            const __half*  h_ptr     = h_mid + static_cast<size_t>(slot) * N_mid;

            double exp_sum = 0.0;
            for (int kg = 0; kg < s2.KG; ++kg) {
                const uint8_t del_b = s2_del_e[static_cast<size_t>(kg >> 2) * D_lat + d];
                const uint8_t sc_b  = decode_s2_col_s2_byte(
                    base_v, del_b, kg & 3, s2_del_e, s2.outliers, s2_oidx_e, d, D_lat, kg, s2.KG);
                const double sc = static_cast<double>(ue8m0_to_f32(sc_b));
                double blk_sum = 0.0;
                for (int j = 0; j < 32; ++j) {
                    const int k = (kg << 5) + j;
                    const float hv = __half2float(h_ptr[k]);
                    if (hv <= tau_eff) continue;
                    const uint8_t wb = w_e[static_cast<size_t>(k) * half_d + (d >> 1)];
                    const float2 wf = unpack_e2m1x2(wb);
                    const float wv = (d & 1) ? wf.y : wf.x;
                    blk_sum += static_cast<double>(hv) * static_cast<double>(wv);
                }
                exp_sum += blk_sum * sc;
            }
            total += exp_sum * rw;
        }
    }
    out_lat[static_cast<size_t>(tok) * D_lat + d] = static_cast<float>(total);
}

// ============================================================================
// SUITE (a)+(b)+(c): Fused Router+Down, Adaptive Dedup (-1 marking & U>256),
//                    and Fused Latent RMSNorm+Up for M = 16, 17, 24, 31, 32
// ============================================================================
static bool run_suite_router_dedup_up() {
    std::printf("\n=== SUITE (a)/(b)/(c): M=16..32 Fused Router+Down, Adaptive Dedup (-1), LatNorm+Up ===\n");
    constexpr int D = 3072, N_gate = 512, K_lat = 768, TOP_K = 10, MAX_M = 32;
    constexpr float ROUTED_SCALE = 3.16f, NORM_EPS = 1e-5f;

    std::mt19937 rng(20261229u);
    std::normal_distribution<float> gaus(0.0f, 0.35f);

    std::vector<__nv_bfloat16> h_w_gate_bf16(static_cast<size_t>(N_gate) * D);
    for (auto& v : h_w_gate_bf16) v = __float2bfloat16_rn(gaus(rng) * 0.12f);

    std::vector<uint8_t> h_w_gate_fp8(static_cast<size_t>(N_gate) * D);
    std::vector<uint8_t> h_s_gate(static_cast<size_t>(N_gate) * (D / 32));
    for (auto& b : h_w_gate_fp8) b = static_cast<uint8_t>(__nv_fp8_e4m3(gaus(rng) * 4.0f).__x);
    for (auto& s : h_s_gate)     s = static_cast<uint8_t>(118 + (rng() % 5u));

    std::vector<uint8_t> h_w_down(static_cast<size_t>(K_lat) * D);
    std::vector<uint8_t> h_s_down(static_cast<size_t>(K_lat) * (D / 32));
    for (auto& b : h_w_down) b = static_cast<uint8_t>(__nv_fp8_e4m3(gaus(rng) * 4.0f).__x);
    for (auto& s : h_s_down) s = static_cast<uint8_t>(118 + (rng() % 5u));

    std::vector<uint8_t> h_w_up(static_cast<size_t>(D) * K_lat);
    std::vector<uint8_t> h_s_up(static_cast<size_t>(D) * (K_lat / 32));
    for (auto& b : h_w_up) b = static_cast<uint8_t>(__nv_fp8_e4m3(gaus(rng) * 4.0f).__x);
    for (auto& s : h_s_up) s = static_cast<uint8_t>(118 + (rng() % 5u));

    std::vector<float> h_biases(N_gate);
    for (auto& b : h_biases) b = gaus(rng) * 0.08f;

    std::vector<__nv_bfloat16> h_norm_w(K_lat);
    for (auto& w : h_norm_w) w = __float2bfloat16_rn(0.8f + std::fabs(gaus(rng)) * 0.4f);

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(MAX_M) * D);
    for (auto& x : h_x) x = __float2bfloat16_rn(gaus(rng));

    std::vector<float> h_lat_f32(static_cast<size_t>(MAX_M) * K_lat);
    for (auto& x : h_lat_f32) x = gaus(rng) * 2.0f;

    __nv_bfloat16 *d_w_gate_bf16 = nullptr, *d_x = nullptr, *d_norm_w = nullptr;
    __nv_bfloat16 *d_down_got = nullptr;
    __nv_bfloat16 *d_lat_normed = nullptr, *d_up_got63 = nullptr, *d_up_got44 = nullptr;
    uint8_t *d_w_gate_fp8 = nullptr, *d_s_gate = nullptr;
    uint8_t *d_w_down = nullptr, *d_s_down = nullptr, *d_w_up = nullptr, *d_s_up = nullptr;
    float *d_biases = nullptr, *d_gate_ref = nullptr, *d_gate_got = nullptr;
    float *d_topk_w_ref = nullptr, *d_topk_w_got = nullptr, *d_lat_f32 = nullptr;
    float *d_down_f64 = nullptr, *d_up_f64 = nullptr;
    int32_t *d_topk_id_ref = nullptr, *d_topk_id_got = nullptr, *d_done_cnt = nullptr;
    __half *d_down_h_ref = nullptr, *d_down_h_got = nullptr;

    int32_t *d_num_u_ref = nullptr, *d_u_exp_ref = nullptr, *d_u_cnt_ref = nullptr;
    int32_t *d_u_toks_ref = nullptr, *d_u_slots_ref = nullptr;
    float   *d_u_rws_ref = nullptr;
    int32_t *d_num_u_got = nullptr, *d_u_exp_got = nullptr, *d_u_cnt_got = nullptr;
    int32_t *d_u_toks_got = nullptr, *d_u_slots_got = nullptr;
    float   *d_u_rws_got = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_gate_bf16, h_w_gate_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_gate_fp8,  h_w_gate_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_s_gate,      h_s_gate.size()));
    CUDA_CHECK(cudaMalloc(&d_w_down,      h_w_down.size()));
    CUDA_CHECK(cudaMalloc(&d_s_down,      h_s_down.size()));
    CUDA_CHECK(cudaMalloc(&d_w_up,        h_w_up.size()));
    CUDA_CHECK(cudaMalloc(&d_s_up,        h_s_up.size()));
    CUDA_CHECK(cudaMalloc(&d_biases,      h_biases.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm_w,      h_norm_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x,           h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_lat_f32,     h_lat_f32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_ref,    MAX_M * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_got,    MAX_M * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_id_ref, MAX_M * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_id_got, MAX_M * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w_ref,  MAX_M * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_w_got,  MAX_M * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_done_cnt,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_down_got,    MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_h_ref,  MAX_M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_down_h_got,  MAX_M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_lat_normed,  MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up_got63,    MAX_M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up_got44,    MAX_M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_f64,    MAX_M * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_f64,      MAX_M * D * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_num_u_ref,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp_ref,   512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt_ref,   512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks_ref,  512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots_ref, 512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws_ref,   512 * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u_got,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp_got,   512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt_got,   512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks_got,  512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots_got, 512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws_got,   512 * 64 * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w_gate_bf16, h_w_gate_bf16.data(), h_w_gate_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_gate_fp8,  h_w_gate_fp8.data(),  h_w_gate_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_gate,      h_s_gate.data(),      h_s_gate.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_down,      h_w_down.data(),      h_w_down.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_down,      h_s_down.data(),      h_s_down.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_up,        h_w_up.data(),        h_w_up.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_up,        h_s_up.data(),        h_s_up.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_biases,      h_biases.data(),      h_biases.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_w,      h_norm_w.data(),      h_norm_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,           h_x.data(),           h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lat_f32,     h_lat_f32.data(),     h_lat_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_done_cnt,    0, sizeof(int32_t)));

    bool all_ok = true;
    const int Ms[] = {16, 17, 24, 31, 32};
    for (int M : Ms) {
        const int max_cnt_stride = (M <= 16) ? 16 : 64;

        // ---- (a) Fused Router+Down (BF16 gate SK=3 + FP8 down) ----
        ref_bf16_gemm_f64_kernel<<<dim3((N_gate + 255) / 256, M), 256>>>(d_w_gate_bf16, d_x, d_gate_ref, M, N_gate, D);
        moe_router_topk10_score_space_kernel<<<M, 256>>>(d_gate_ref, d_biases, d_topk_id_ref, d_topk_w_ref, ROUTED_SCALE, N_gate, TOP_K, M);
        ref_fp8_gemm_f64_kernel<<<dim3((K_lat + 255) / 256, M), 256>>>(d_w_down, d_s_down, d_x, d_down_f64, M, K_lat, D);

        const bool ok_a1 = launch_fused_moe_router_and_latent_down_v10<false, 4>(
            d_w_gate_bf16, nullptr, d_w_down, d_s_down, d_x, d_biases,
            d_gate_got, d_down_got, d_down_h_got, d_topk_id_got, d_topk_w_got, d_done_cnt,
            M, N_gate, K_lat, D, ROUTED_SCALE, true, false, /*enable_pdl=*/true, 0);
        test_bf16_to_half_v12_kernel<<<(M * K_lat + 255) / 256, 256>>>(d_down_got, d_down_h_ref, static_cast<size_t>(M) * K_lat);
        CUDA_CHECK(cudaDeviceSynchronize());

        const ErrStats e_gate = compare_gpu_f32(d_gate_got, d_gate_ref, static_cast<size_t>(M) * N_gate);
        const ErrStats e_down = compare_gpu_bf16_vs_f32_ref(d_down_got, d_down_f64, static_cast<size_t>(M) * K_lat);
        const ErrStats e_dh   = compare_gpu_h16(d_down_h_got, d_down_h_ref, static_cast<size_t>(M) * K_lat);
        const ErrStats e_tw   = compare_gpu_f32(d_topk_w_got, d_topk_w_ref, static_cast<size_t>(M) * TOP_K);

        std::vector<int32_t> id_ref(M * TOP_K), id_got(M * TOP_K);
        CUDA_CHECK(cudaMemcpy(id_ref.data(), d_topk_id_ref, id_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(id_got.data(), d_topk_id_got, id_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int id_mm = 0;
        for (size_t i = 0; i < id_ref.size(); ++i) if (id_ref[i] != id_got[i]) ++id_mm;

        // Also FP8 Gate + FP8 Down
        ref_fp8_gemm_f64_kernel<<<dim3((N_gate + 255) / 256, M), 256>>>(d_w_gate_fp8, d_s_gate, d_x, d_gate_ref, M, N_gate, D);
        const bool ok_a2 = launch_fused_moe_router_and_latent_down_v10<true, 4>(
            d_w_gate_fp8, d_s_gate, d_w_down, d_s_down, d_x, d_biases,
            d_gate_got, d_down_got, d_down_h_got, d_topk_id_got, d_topk_w_got, d_done_cnt,
            M, N_gate, K_lat, D, ROUTED_SCALE, true, true, /*enable_pdl=*/true, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const ErrStats e_gfp8 = compare_gpu_f32(d_gate_got, d_gate_ref, static_cast<size_t>(M) * N_gate);

        // ---- (b) Fused Router+Down+Adaptive-Dedup (List) vs Reference + `-1` pruned slot marking ----
        // Use k_min=6, tail_thresh=0.12f so plenty of tail slots get pruned!
        constexpr int K_MIN = 6;
        constexpr float TAIL_TH = 0.12f;
        constexpr float MASS_TH = 0.0f;
        constexpr float RATIO_TH = 0.0f;

        CUDA_CHECK(cudaMemset(d_u_cnt_ref, 0xCC, 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_u_cnt_got, 0xDD, 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_topk_id_ref, 0x77, M * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_topk_id_got, 0x66, M * TOP_K * sizeof(int32_t)));

        // Run fused adaptive dedup (writes Y_gate_f32 as well; we feed that exact Y_gate_f32 to ref!)
        const bool ok_b = launch_fused_moe_router_latent_down_and_adaptive_dedup_v10_list<false, 4>(
            d_w_gate_bf16, nullptr, d_w_down, d_s_down, d_x, d_biases,
            d_gate_got, d_down_got, d_down_h_got, d_topk_id_got, d_topk_w_got,
            d_num_u_got, d_u_exp_got, d_u_cnt_got, d_u_toks_got, d_u_slots_got, d_u_rws_got,
            M, max_cnt_stride, N_gate, K_lat, D, ROUTED_SCALE,
            K_MIN, TAIL_TH, MASS_TH, RATIO_TH, /*enable_pdl=*/true, 0);

        // Exact reference on identical reduced logits d_gate_got:
        moe_router_topk10_sorted_kernel<<<M, 256>>>(d_gate_got, d_biases, d_topk_id_ref, d_topk_w_ref, ROUTED_SCALE, N_gate, TOP_K, M);
        build_moe_dedup_union_m16_kernel<<<1, 32>>>(
            d_topk_id_ref, d_topk_w_ref,
            d_num_u_ref, d_u_exp_ref, d_u_cnt_ref, d_u_toks_ref, d_u_slots_ref, d_u_rws_ref,
            M, K_MIN, TAIL_TH, MASS_TH, max_cnt_stride, RATIO_TH, /*renorm=*/true, /*mark_pruned_ids=*/true);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t U_ref = 0, U_got = 0;
        CUDA_CHECK(cudaMemcpy(&U_ref, d_num_u_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_got, d_num_u_got, sizeof(int32_t), cudaMemcpyDeviceToHost));

        std::vector<int32_t> h_exp_r(512), h_exp_g(512), h_cnt_r(512), h_cnt_g(512);
        std::vector<int32_t> h_tok_r(512 * max_cnt_stride), h_tok_g(512 * max_cnt_stride);
        std::vector<int32_t> h_sl_r(512 * max_cnt_stride),  h_sl_g(512 * max_cnt_stride);
        std::vector<float>   h_rw_r(512 * max_cnt_stride),  h_rw_g(512 * max_cnt_stride);
        CUDA_CHECK(cudaMemcpy(h_exp_r.data(), d_u_exp_ref, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_exp_g.data(), d_u_exp_got, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_r.data(), d_u_cnt_ref, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_g.data(), d_u_cnt_got, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tok_r.data(), d_u_toks_ref, 512 * max_cnt_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tok_g.data(), d_u_toks_got, 512 * max_cnt_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sl_r.data(),  d_u_slots_ref, 512 * max_cnt_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sl_g.data(),  d_u_slots_got, 512 * max_cnt_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rw_r.data(),  d_u_rws_ref, 512 * max_cnt_stride * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rw_g.data(),  d_u_rws_got, 512 * max_cnt_stride * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(id_ref.data(),  d_topk_id_ref, id_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(id_got.data(),  d_topk_id_got, id_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        int dedup_err = (U_ref != U_got) ? 1 : 0;
        int pruned_cnt = 0;
        int pruned_id_err = 0;
        std::vector<uint8_t> slot_seen(M * TOP_K, 0u);
        for (int u = 0; u < std::min(U_ref, U_got); ++u) {
            if (h_exp_r[u] != h_exp_g[u] || h_cnt_r[u] != h_cnt_g[u]) ++dedup_err;
            const int cnt = std::min(h_cnt_r[u], h_cnt_g[u]);
            for (int c = 0; c < cnt; ++c) {
                const int idx = u * max_cnt_stride + c;
                if (h_tok_r[idx] != h_tok_g[idx] || h_sl_r[idx] != h_sl_g[idx]) ++dedup_err;
                if (std::fabs(h_rw_r[idx] - h_rw_g[idx]) > 1e-6f) ++dedup_err;
                if (h_sl_g[idx] >= 0 && h_sl_g[idx] < M * TOP_K) slot_seen[h_sl_g[idx]] = 1u;
            }
        }
        for (int s = 0; s < M * TOP_K; ++s) {
            if (id_ref[s] != id_got[s]) ++pruned_id_err;
            if (!slot_seen[s]) {
                ++pruned_cnt;
                if (id_got[s] != -1 || id_ref[s] != -1) ++pruned_id_err;
            } else {
                if (id_got[s] < 0) ++pruned_id_err;
            }
        }

        // Also test non-adaptive list dedup + high-U (k_min=10, U>256 at M=32) adaptive list dedup!
        const bool ok_b_nonadapt = launch_fused_moe_router_latent_down_and_dedup_v10_list<false, 4>(
            d_w_gate_bf16, nullptr, d_w_down, d_s_down, d_x, d_biases,
            d_gate_got, d_down_got, d_down_h_got, d_topk_id_got, d_topk_w_got,
            d_num_u_got, d_u_exp_got, d_u_cnt_got, d_u_toks_got, d_u_slots_got, d_u_rws_got,
            M, max_cnt_stride, N_gate, K_lat, D, ROUTED_SCALE,
            false, /*enable_pdl=*/true, 0);
        CUDA_CHECK(cudaMemset(d_u_cnt_got, 0xEE, 512 * sizeof(int32_t)));
        const bool ok_b_highu = launch_fused_moe_router_latent_down_and_adaptive_dedup_v10_list<false, 4>(
            d_w_gate_bf16, nullptr, d_w_down, d_s_down, d_x, d_biases,
            d_gate_got, d_down_got, d_down_h_got, d_topk_id_got, d_topk_w_got,
            d_num_u_got, d_u_exp_got, d_u_cnt_got, d_u_toks_got, d_u_slots_got, d_u_rws_got,
            M, max_cnt_stride, N_gate, K_lat, D, ROUTED_SCALE,
            10, 0.0f, 0.0f, 0.0f, /*enable_pdl=*/true, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t U_hi = 0;
        CUDA_CHECK(cudaMemcpy(&U_hi, d_num_u_got, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_g.data(), d_u_cnt_got, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int hi_cnt_sum = 0;
        for (int u = 0; u < U_hi; ++u) hi_cnt_sum += h_cnt_g[u];
        const bool ok_hi_sum = (hi_cnt_sum == M * TOP_K);

        // ---- (c) Fused Latent RMSNorm + FP8 Up-Proj (<6,3> and <4,4>) ----
        f32_to_rmsnorm_bf16_kernel<<<M, 192>>>(d_lat_f32, d_norm_w, d_lat_normed, K_lat, NORM_EPS, M);
        ref_fp8_gemm_f64_kernel<<<dim3((D + 255) / 256, M), 256>>>(d_w_up, d_s_up, d_lat_normed, d_up_f64, M, D, K_lat);

        const bool ok_c63 = launch_fused_lat_rmsnorm_up_fp8_v10<6, 3>(
            d_w_up, d_s_up, d_lat_f32, d_norm_w, d_up_got63, M, D, K_lat, NORM_EPS, /*enable_pdl=*/true, 0);
        const bool ok_c44 = launch_fused_lat_rmsnorm_up_fp8_v10<4, 4>(
            d_w_up, d_s_up, d_lat_f32, d_norm_w, d_up_got44, M, D, K_lat, NORM_EPS, /*enable_pdl=*/true, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        const ErrStats e_up63 = compare_gpu_bf16_vs_f32_ref(d_up_got63, d_up_f64, static_cast<size_t>(M) * D);
        const ErrStats e_up44 = compare_gpu_bf16_vs_f32_ref(d_up_got44, d_up_f64, static_cast<size_t>(M) * D);
        const ErrStats e_up_eq = compare_gpu_bf16(d_up_got63, d_up_got44, static_cast<size_t>(M) * D);

        const bool pass_m = ok_a1 && ok_a2 && ok_b && ok_b_nonadapt && ok_b_highu && ok_hi_sum && ok_c63 && ok_c44 &&
                            (e_gate.max_abs < 1e-3f) && (e_gate.cosine > 0.99999) &&
                            (e_down.cosine > 0.99999) && (e_dh.max_abs == 0.0f) &&
                            (id_mm == 0) && (e_tw.max_abs < 1e-4f) &&
                            (e_gfp8.cosine > 0.99999) &&
                            (dedup_err == 0) && (pruned_id_err == 0) &&
                            (e_up63.cosine > 0.99999) && (e_up44.cosine > 0.99999) && (e_up_eq.max_abs < 2e-2f);
        if (!pass_m) all_ok = false;

        std::printf("  [M=%2d] gate(BF16): max=%.2e cos=%.7f id_mm=%d | down: cos=%.7f | gate(FP8): cos=%.7f | "
                    "adapt_dedup: U=%3d(hi=%3d) pruned=%2d err=%d/%d | up<6,3>: cos=%.7f up<4,4>: cos=%.7f -> %s\n",
                    M, e_gate.max_abs, e_gate.cosine, id_mm, e_down.cosine, e_gfp8.cosine,
                    U_got, U_hi, pruned_cnt, dedup_err, pruned_id_err, e_up63.cosine, e_up44.cosine,
                    pass_m ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(d_w_gate_bf16)); CUDA_CHECK(cudaFree(d_w_gate_fp8)); CUDA_CHECK(cudaFree(d_s_gate));
    CUDA_CHECK(cudaFree(d_w_down)); CUDA_CHECK(cudaFree(d_s_down));
    CUDA_CHECK(cudaFree(d_w_up));   CUDA_CHECK(cudaFree(d_s_up));
    CUDA_CHECK(cudaFree(d_biases)); CUDA_CHECK(cudaFree(d_norm_w));
    CUDA_CHECK(cudaFree(d_x));      CUDA_CHECK(cudaFree(d_lat_f32));
    CUDA_CHECK(cudaFree(d_gate_ref));    CUDA_CHECK(cudaFree(d_gate_got));
    CUDA_CHECK(cudaFree(d_topk_id_ref)); CUDA_CHECK(cudaFree(d_topk_id_got));
    CUDA_CHECK(cudaFree(d_topk_w_ref));  CUDA_CHECK(cudaFree(d_topk_w_got));
    CUDA_CHECK(cudaFree(d_done_cnt));
    CUDA_CHECK(cudaFree(d_down_got));
    CUDA_CHECK(cudaFree(d_down_h_ref)); CUDA_CHECK(cudaFree(d_down_h_got));
    CUDA_CHECK(cudaFree(d_lat_normed)); CUDA_CHECK(cudaFree(d_up_got63)); CUDA_CHECK(cudaFree(d_up_got44));
    CUDA_CHECK(cudaFree(d_down_f64));   CUDA_CHECK(cudaFree(d_up_f64));
    CUDA_CHECK(cudaFree(d_num_u_ref));  CUDA_CHECK(cudaFree(d_u_exp_ref)); CUDA_CHECK(cudaFree(d_u_cnt_ref));
    CUDA_CHECK(cudaFree(d_u_toks_ref)); CUDA_CHECK(cudaFree(d_u_slots_ref)); CUDA_CHECK(cudaFree(d_u_rws_ref));
    CUDA_CHECK(cudaFree(d_num_u_got));  CUDA_CHECK(cudaFree(d_u_exp_got)); CUDA_CHECK(cudaFree(d_u_cnt_got));
    CUDA_CHECK(cudaFree(d_u_toks_got)); CUDA_CHECK(cudaFree(d_u_slots_got)); CUDA_CHECK(cudaFree(d_u_rws_got));
    return all_ok;
}

// ============================================================================
// SUITE (d): Exact tau_eff-Filtered d_h_nz_mask (relu2_tau=0.05f & tau_eff=0.05f)
//            + W2 fast_flat / W2 mlp768_det Zero-Memset Adaptive Parity!
// ============================================================================
static bool verify_tau_nz_mask_e2e_case(int M, float relu2_tau, bool test_adaptive_pruned, uint32_t seed) {
    constexpr int E_LOGICAL = 64;
    constexpr int E_PHYS    = 16;
    constexpr int N_MID     = 4096;
    constexpr int K_lat     = 768;
    constexpr int TOP_K     = 10;
    constexpr int KG        = N_MID / 32;
    constexpr int K_BLOCKS  = K_lat / 32;
    constexpr float ACT_SCALE = 4.0f;
    const int MAX_CNT_STRIDE  = (M <= 16) ? 16 : 64;
    const float tau_eff       = relu2_tau / ACT_SCALE;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> x_dist(0.0f, 0.35f);
    std::uniform_real_distribution<float> rw_dist(0.05f, 0.25f);

    std::vector<uint8_t> h_w1(static_cast<size_t>(E_PHYS) * N_MID * (K_lat / 2));
    std::vector<uint8_t> h_s1(static_cast<size_t>(E_PHYS) * N_MID * K_BLOCKS);
    for (auto& b : h_w1) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s1) s = static_cast<uint8_t>(118 + (rng() % 5u));

    std::vector<uint8_t> h_w2_row(static_cast<size_t>(E_LOGICAL) * K_lat * (N_MID / 2));
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E_LOGICAL) * K_lat * KG);
    for (auto& b : h_w2_row) b = static_cast<uint8_t>(byte_dist(rng));
    for (int e = 0; e < E_LOGICAL; ++e) {
        for (int d = 0; d < K_lat; ++d) {
            uint8_t* row = &h_s2_row[(static_cast<size_t>(e) * K_lat + d) * KG];
            const bool make_outlier = ((e * K_lat + d) % 47 == 0);
            const uint8_t base_e = static_cast<uint8_t>(116 + ((e + d) % 4));
            for (int kg = 0; kg < KG; ++kg) {
                row[kg] = static_cast<uint8_t>(base_e + (make_outlier ? (kg % 7) : (kg % 4)));
            }
        }
    }

    std::vector<__half> h_x(static_cast<size_t>(M) * K_lat);
    for (auto& x : h_x) x = __float2half_rn(x_dist(rng));

    // Build descending-sorted routing weights per token (with mix of cnt=1..4 & cnt=5..12 experts!)
    std::vector<int32_t> h_topk_ids(static_cast<size_t>(M) * TOP_K);
    std::vector<float>   h_topk_w(static_cast<size_t>(M) * TOP_K);
    for (int t = 0; t < M; ++t) {
        std::vector<std::pair<float, int>> pairs;
        std::vector<uint8_t> used(E_LOGICAL, 0u);
        for (int r = 0; r < TOP_K; ++r) {
            int e = (r == 0 && t < 11) ? 0 : ((r == 1 && t < 6) ? 1 : static_cast<int>((t * 13 + r * 7 + rng()) % E_LOGICAL));
            while (used[e]) e = (e + 1) % E_LOGICAL;
            used[e] = 1u;
            const float w = (r < 6) ? (0.20f + 0.10f * rw_dist(rng)) : (0.01f + 0.04f * rw_dist(rng));
            pairs.push_back({w, e});
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int r = 0; r < TOP_K; ++r) {
            h_topk_ids[static_cast<size_t>(t) * TOP_K + r] = pairs[r].second;
            h_topk_w[static_cast<size_t>(t) * TOP_K + r]   = pairs[r].first;
        }
    }

    uint8_t *d_w1_slab = nullptr, *d_s1_slab = nullptr, *d_w2_slab = nullptr, *d_s2_raw = nullptr;
    const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
    __half *d_x = nullptr, *d_h_unfilt = nullptr, *d_h_filt = nullptr;
    uint32_t *d_nz_filt = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr;
    int32_t *d_u_toks = nullptr, *d_u_slots = nullptr;
    float *d_topk_w = nullptr, *d_u_rws = nullptr, *d_partials = nullptr;
    float *d_out_ref = nullptr, *d_out_det = nullptr, *d_out_m412 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1_slab, h_w1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1_slab, h_s1.size()));
    CUDA_CHECK(cudaMalloc(&d_w2_slab, h_w2_row.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_raw,  h_s2_row.size()));
    CUDA_CHECK(cudaMalloc(&d_w1_ptrs, E_LOGICAL * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs, E_LOGICAL * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_x,        h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_unfilt, static_cast<size_t>(M * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_filt,   static_cast<size_t>(M * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz_filt,  static_cast<size_t>(M * TOP_K) * KG * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, h_topk_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   h_topk_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   512 * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  512 * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    512 * MAX_CNT_STRIDE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partials, moe_w2_mlp768_det_v10_workspace_bytes(M, TOP_K, K_lat)));
    CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(M) * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_det,  static_cast<size_t>(M) * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_m412, static_cast<size_t>(M) * K_lat * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w1_slab, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_slab, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_slab, h_w2_row.data(), h_w2_row.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_raw,  h_s2_row.data(), h_s2_row.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,       h_x.data(),  h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_w,   h_topk_w.data(),   h_topk_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w1_ptrs(E_LOGICAL), h_s1_ptrs(E_LOGICAL);
    for (int e = 0; e < E_LOGICAL; ++e) {
        const int pe = e % E_PHYS;
        h_w1_ptrs[e] = d_w1_slab + static_cast<size_t>(pe) * N_MID * (K_lat / 2);
        h_s1_ptrs[e] = d_s1_slab + static_cast<size_t>(pe) * N_MID * K_BLOCKS;
    }
    CUDA_CHECK(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E_LOGICAL * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E_LOGICAL * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    S2ColS2Table s2_tbl{};
    CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
        d_w2_slab, d_s2_raw, E_LOGICAL, K_lat, N_MID, s2_tbl, 4, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_s2_raw));

    if (test_adaptive_pruned) {
        build_moe_dedup_union_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, /*k_min=*/6, /*tail_thresh=*/0.12f, 0.0f, MAX_CNT_STRIDE, 0.0f,
            /*renorm=*/true, /*mark_pruned_ids=*/true);
    } else {
        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, MAX_CNT_STRIDE, TOP_K);
    }

    // W1 unfiltered (tau_eff = 0.0f) vs W1 tau_eff-filtered
    CUDA_CHECK(cudaMemset(d_h_unfilt, 0, static_cast<size_t>(M * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_h_filt,   0, static_cast<size_t>(M * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_nz_filt,  0, static_cast<size_t>(M * TOP_K) * KG * sizeof(uint32_t)));

    CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_unfilt, N_MID, K_lat, nullptr, MAX_CNT_STRIDE, nullptr,
        nullptr, 16.0f, /*enable_pdl=*/true, 0, /*tau_eff=*/0.0f));
    CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
        d_x, d_h_filt, N_MID, K_lat, nullptr, MAX_CNT_STRIDE, nullptr,
        d_nz_filt, 16.0f, /*enable_pdl=*/true, 0, tau_eff));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify 0-ULP bit-exact tau_eff filtering of H_mid_h AND 1-bit d_h_nz_mask!
    const size_t total_h = static_cast<size_t>(M * TOP_K) * N_MID;
    std::vector<__half> h_unfilt(total_h), h_filt(total_h);
    std::vector<uint32_t> h_nz(static_cast<size_t>(M * TOP_K) * KG);
    std::vector<int32_t> h_ids_after(M * TOP_K);
    CUDA_CHECK(cudaMemcpy(h_unfilt.data(), d_h_unfilt, total_h * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_filt.data(),   d_h_filt,   total_h * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nz.data(),     d_nz_filt,  h_nz.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ids_after.data(), d_topk_ids, h_ids_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int h_tau_err = 0;
    int nz_tau_err = 0;
    size_t zeroed_by_tau = 0;
    for (int s = 0; s < M * TOP_K; ++s) {
        if (h_ids_after[s] < 0) continue; // pruned slot not written by W1
        for (int kg = 0; kg < KG; ++kg) {
            uint32_t exp_m = 0u;
            for (int b = 0; b < 32; ++b) {
                const size_t idx = static_cast<size_t>(s) * N_MID + (kg << 5) + b;
                const float hu = __half2float(h_unfilt[idx]);
                const uint16_t exp_u16 = (hu > tau_eff) ? fp16_to_u16(h_unfilt[idx]) : 0u;
                if (hu > 0.0f && hu <= tau_eff) ++zeroed_by_tau;
                if (fp16_to_u16(h_filt[idx]) != exp_u16) ++h_tau_err;
                if (hu > tau_eff) exp_m |= (1u << b);
            }
            if (h_nz[static_cast<size_t>(s) * KG + kg] != exp_m) ++nz_tau_err;
        }
    }

    // Exact FP64 W2 reference on UNFILTERED H_mid with relu2_tau!
    ref_moe_w2_col_f64_v12_kernel<<<dim3((K_lat + 255) / 256, M), 256>>>(
        d_w2_slab, make_s2_col_s2_view(s2_tbl),
        d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        d_h_unfilt, d_out_ref, M, MAX_CNT_STRIDE, K_lat, N_MID, relu2_tau, ACT_SCALE);

    // Poison slot_partials with NaN (0x7FC00000) to PROVE zero-memset adaptive W2 det never touches pruned slots!
    const size_t part_elems = static_cast<size_t>(M) * TOP_K * K_lat;
    fill_f32_pattern_kernel<<<(part_elems + 255) / 256, 256>>>(d_partials, part_elems, 0x7FC00000u);

    // Candidate 1: W2 mlp768_det_v10 with tau_eff-filtered d_h_nz_mask AND d_topk_ids (0 memset!)
    CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
        d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
        d_h_filt, d_partials, d_out_det, M, MAX_CNT_STRIDE, K_lat, N_MID,
        TOP_K, relu2_tau, ACT_SCALE, /*zero_out=*/true, d_topk_ids, /*enable_pdl=*/true, 0,
        d_nz_filt, /*nz_mask_tau_filtered=*/true));

    // Candidate 2 (ALL M <= 32): W2 sparse_v10_m4_12_list with FAST_FLAT_MASK (`nz_mask_tau_filtered=true`)!
    // Poison d_out_m412 with NaN first to prove `zero_out=true` cleanly zeroes all M * 768 floats.
    const size_t out_elems = static_cast<size_t>(M) * K_lat;
    fill_f32_pattern_kernel<<<(out_elems + 255) / 256, 256>>>(d_out_m412, out_elems, 0x7FC00000u);
    CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
        d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        d_h_filt, d_out_m412, M, MAX_CNT_STRIDE, K_lat, N_MID,
        relu2_tau, ACT_SCALE, /*zero_out=*/true, 0, /*force_sk=*/0,
        d_nz_filt, /*enable_pdl=*/true, /*use_hfma2=*/false, /*nz_mask_tau_filtered=*/true));
    CUDA_CHECK(cudaDeviceSynchronize());

    const ErrStats e_det  = compare_gpu_f32(d_out_det,  d_out_ref, out_elems);
    const ErrStats e_m412 = compare_gpu_f32(d_out_m412, d_out_ref, out_elems);

    const bool ok = (h_tau_err == 0) && (nz_tau_err == 0) &&
                    (e_det.max_abs < 1e-4f) && (e_det.cosine >= 0.999999) &&
                    (e_m412.max_abs < 1e-4f) && (e_m412.cosine >= 0.999999);

    std::printf("  [TAU-E2E] M=%2d relu2_tau=%.2f (tau_eff=%.4f) adapt=%d zeroed=%zu | "
                "h_err=%d nz_err=%d | w2_det: max=%.2e cos=%.7f | w2_m412: max=%.2e cos=%.7f -> %s\n",
                M, relu2_tau, tau_eff, test_adaptive_pruned ? 1 : 0, zeroed_by_tau,
                h_tau_err, nz_tau_err, e_det.max_abs, e_det.cosine, e_m412.max_abs, e_m412.cosine,
                ok ? "PASS" : "FAIL");

    free_s2_col_s2_table(s2_tbl);
    CUDA_CHECK(cudaFree(d_w1_slab)); CUDA_CHECK(cudaFree(d_s1_slab)); CUDA_CHECK(cudaFree(d_w2_slab));
    CUDA_CHECK(cudaFree(d_w1_ptrs)); CUDA_CHECK(cudaFree(d_s1_ptrs));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_h_unfilt)); CUDA_CHECK(cudaFree(d_h_filt));
    CUDA_CHECK(cudaFree(d_nz_filt));
    CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_partials)); CUDA_CHECK(cudaFree(d_out_ref));
    CUDA_CHECK(cudaFree(d_out_det)); CUDA_CHECK(cudaFree(d_out_m412));
    return ok;
}

static bool run_suite_tau_nz_mask() {
    std::printf("\n=== SUITE (d): Exact tau_eff-Filtered d_h_nz_mask + Zero-Memset Adaptive W2 ===\n");
    bool ok = true;
    ok &= verify_tau_nz_mask_e2e_case(16, 0.05f, false, 501u); // v11-crown C4/C8 (tau_eff=0.0125f)
    ok &= verify_tau_nz_mask_e2e_case(16, 0.05f, true,  502u); // v11-crown + adaptive pruning
    ok &= verify_tau_nz_mask_e2e_case(16, 0.20f, true,  503u); // tau_eff = 0.05f
    ok &= verify_tau_nz_mask_e2e_case(24, 0.05f, true,  504u); // C8 k=2 + zero-memset NaN-poisoned W2 det!
    ok &= verify_tau_nz_mask_e2e_case(32, 0.05f, true,  505u); // C8 k=3 + zero-memset NaN-poisoned W2 det!
    ok &= verify_tau_nz_mask_e2e_case(32, 0.20f, false, 506u); // tau_eff = 0.05f at M=32
    return ok;
}

// ============================================================================
// SUITE (d2): Widened M = 17, 24, 31, 32 Fast Sparse-List W2 Parity Stress
//   Tests BOTH `launch_moe_w2_sparse_v10_m4_12_list` AND `launch_moe_w2_sparse_v11_t128_list`
//   with:
//     - cnt > 16 per expert (cnt = 17, 18, 24, 31, 32 -> remainder 1..4 & 16+16 chunks!)
//     - U > 256 unique experts (U = 280 @ M=31, U = 289 @ M=32 -> uint16_t s_ch_u & 512 chunks!)
//     - FAST_FLAT_MASK (`tau_eff`-filtered `d_h_nz_mask`) AND non-flat (`d_h_nz_mask=nullptr`)
//     - NaN-poisoned `out_lat` before every launch to verify `zero_out=true` clears all M*768 floats
// ============================================================================
static bool run_suite_w2_fast_list_m32() {
    std::printf("\n=== SUITE (d2): Widened M=17,24,31,32 Fast Sparse-List W2 (cnt>16 & U>256) ===\n");
    constexpr int E_LOGICAL = 300; // Allows U > 256 (up to 289 unique experts @ M=32!)
    constexpr int E_PHYS    = 16;
    constexpr int N_MID     = 4096;
    constexpr int K_lat     = 768;
    constexpr int TOP_K     = 10;
    constexpr int MAX_M     = 32;
    constexpr int KG        = N_MID / 32;
    constexpr int K_BLOCKS  = K_lat / 32;
    constexpr float RELU2_TAU = 0.05f;
    constexpr float ACT_SCALE = 4.0f;
    constexpr float TAU_EFF   = RELU2_TAU / ACT_SCALE;

    std::mt19937 rng(20261230u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> x_dist(0.0f, 0.35f);
    std::uniform_real_distribution<float> rw_dist(0.06f, 0.22f);

    std::vector<uint8_t> h_w1(static_cast<size_t>(E_PHYS) * N_MID * (K_lat / 2));
    std::vector<uint8_t> h_s1(static_cast<size_t>(E_PHYS) * N_MID * K_BLOCKS);
    for (auto& b : h_w1) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s1) s = static_cast<uint8_t>(118 + (rng() % 5u));

    std::vector<uint8_t> h_w2_row(static_cast<size_t>(E_LOGICAL) * K_lat * (N_MID / 2));
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E_LOGICAL) * K_lat * KG);
    for (auto& b : h_w2_row) b = static_cast<uint8_t>(byte_dist(rng));
    for (int e = 0; e < E_LOGICAL; ++e) {
        for (int d = 0; d < K_lat; ++d) {
            uint8_t* row = &h_s2_row[(static_cast<size_t>(e) * K_lat + d) * KG];
            const bool make_outlier = ((e * K_lat + d) % 53 == 0);
            const uint8_t base_e = static_cast<uint8_t>(116 + ((e + d) % 4));
            for (int kg = 0; kg < KG; ++kg) {
                row[kg] = static_cast<uint8_t>(base_e + (make_outlier ? (kg % 7) : (kg % 4)));
            }
        }
    }

    std::vector<__half> h_x(static_cast<size_t>(MAX_M) * K_lat);
    for (auto& x : h_x) x = __float2half_rn(x_dist(rng));

    uint8_t *d_w1_slab = nullptr, *d_s1_slab = nullptr, *d_w2_slab = nullptr, *d_s2_raw = nullptr;
    const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
    __half *d_x = nullptr, *d_h_unfilt = nullptr, *d_h_filt = nullptr;
    uint32_t *d_nz_filt = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr;
    int32_t *d_u_toks = nullptr, *d_u_slots = nullptr;
    float *d_topk_w = nullptr, *d_u_rws = nullptr;
    float *d_out_ref = nullptr, *d_out_flat = nullptr, *d_out_scan = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1_slab,  h_w1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1_slab,  h_s1.size()));
    CUDA_CHECK(cudaMalloc(&d_w2_slab,  h_w2_row.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_raw,   h_s2_row.size()));
    CUDA_CHECK(cudaMalloc(&d_w1_ptrs,  E_LOGICAL * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,  E_LOGICAL * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_x,        h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_unfilt, static_cast<size_t>(MAX_M * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_filt,   static_cast<size_t>(MAX_M * TOP_K) * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz_filt,  static_cast<size_t>(MAX_M * TOP_K) * KG * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(MAX_M * TOP_K) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   static_cast<size_t>(MAX_M * TOP_K) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    512 * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(MAX_M) * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_flat, static_cast<size_t>(MAX_M) * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_scan, static_cast<size_t>(MAX_M) * K_lat * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w1_slab, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_slab, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_slab, h_w2_row.data(), h_w2_row.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_raw,  h_s2_row.data(), h_s2_row.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,       h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w1_ptrs(E_LOGICAL), h_s1_ptrs(E_LOGICAL);
    for (int e = 0; e < E_LOGICAL; ++e) {
        const int pe = e % E_PHYS;
        h_w1_ptrs[e] = d_w1_slab + static_cast<size_t>(pe) * N_MID * (K_lat / 2);
        h_s1_ptrs[e] = d_s1_slab + static_cast<size_t>(pe) * N_MID * K_BLOCKS;
    }
    CUDA_CHECK(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E_LOGICAL * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E_LOGICAL * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    S2ColS2Table s2_tbl{};
    CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
        d_w2_slab, d_s2_raw, E_LOGICAL, K_lat, N_MID, s2_tbl, 16, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_s2_raw));

    struct CaseSpec {
        const char* name;
        int M;
        int heavy0; // expert 0 count (e.g. 17, 24, 31, 32)
        int heavy1; // expert 1 count (e.g. 12, 18, 24, or 0)
        int heavy2; // expert 2 count (e.g. 17, or 0)
    };
    const CaseSpec cases[] = {
        {"M17_cnt17",     17, 17, 12,  0},
        {"M24_cnt24_18",  24, 24, 18,  0},
        {"M31_cnt31_hiU", 31, 31,  0,  0}, // U = 280 > 256, max_cnt = 31!
        {"M32_cnt32_24",  32, 32, 24, 17}, // cnt = 32, 24, 17 simultaneously!
        {"M32_cnt32_hiU", 32, 32,  0,  0}, // U = 289 > 256, max_cnt = 32!
    };
    constexpr int kNumCases = static_cast<int>(sizeof(cases) / sizeof(cases[0]));

    // Pre-build deterministic routing tables + exact FP64 references per case (before in-place t128 repack!)
    std::vector<std::vector<int32_t>> case_ids(kNumCases);
    std::vector<std::vector<float>>   case_ws(kNumCases);
    std::vector<std::vector<float>>   case_ref(kNumCases);
    std::vector<int32_t>              case_U(kNumCases, 0);
    std::vector<int32_t>              case_max_cnt(kNumCases, 0);

    bool all_ok = true;

    for (int ci = 0; ci < kNumCases; ++ci) {
        const auto& cs = cases[ci];
        const int M = cs.M;
        const int stride = 64;
        case_ids[ci].resize(static_cast<size_t>(M) * TOP_K);
        case_ws[ci].resize(static_cast<size_t>(M) * TOP_K);

        int next_e = (cs.heavy2 > 0) ? 3 : ((cs.heavy1 > 0) ? 2 : 1);
        for (int t = 0; t < M; ++t) {
            int r = 0;
            if (t < cs.heavy0) case_ids[ci][static_cast<size_t>(t) * TOP_K + r++] = 0;
            if (t < cs.heavy1) case_ids[ci][static_cast<size_t>(t) * TOP_K + r++] = 1;
            if (t < cs.heavy2) case_ids[ci][static_cast<size_t>(t) * TOP_K + r++] = 2;
            while (r < TOP_K) {
                int e = next_e++;
                if (e >= E_LOGICAL) {
                    e = 3 + ((t * 11 + r * 7) % (E_LOGICAL - 3));
                }
                // Guarantee distinct experts within token t
                bool dup = true;
                while (dup) {
                    dup = false;
                    for (int j = 0; j < r; ++j) {
                        if (case_ids[ci][static_cast<size_t>(t) * TOP_K + j] == e) {
                            e = (e + 1 >= E_LOGICAL) ? 3 : (e + 1);
                            dup = true;
                            break;
                        }
                    }
                }
                case_ids[ci][static_cast<size_t>(t) * TOP_K + r++] = e;
            }
            for (int j = 0; j < TOP_K; ++j) {
                case_ws[ci][static_cast<size_t>(t) * TOP_K + j] = rw_dist(rng);
            }
        }

        CUDA_CHECK(cudaMemcpy(d_topk_ids, case_ids[ci].data(), case_ids[ci].size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w,   case_ws[ci].data(),  case_ws[ci].size()  * sizeof(float),   cudaMemcpyHostToDevice));
        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, stride, TOP_K);

        CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h_unfilt, N_MID, K_lat, nullptr, stride, nullptr,
            nullptr, 16.0f, /*enable_pdl=*/true, 0, /*tau_eff=*/0.0f));
        CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h_filt, N_MID, K_lat, nullptr, stride, nullptr,
            d_nz_filt, 16.0f, /*enable_pdl=*/true, 0, TAU_EFF));

        ref_moe_w2_col_f64_v12_kernel<<<dim3((K_lat + 255) / 256, M), 256>>>(
            d_w2_slab, make_s2_col_s2_view(s2_tbl),
            d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_h_unfilt, d_out_ref, M, stride, K_lat, N_MID, RELU2_TAU, ACT_SCALE);

        const size_t out_elems = static_cast<size_t>(M) * K_lat;
        fill_f32_pattern_kernel<<<(out_elems + 255) / 256, 256>>>(d_out_flat, out_elems, 0x7FC00000u);
        fill_f32_pattern_kernel<<<(out_elems + 255) / 256, 256>>>(d_out_scan, out_elems, 0x7FC00000u);

        CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
            d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_h_filt, d_out_flat, M, stride, K_lat, N_MID,
            RELU2_TAU, ACT_SCALE, /*zero_out=*/true, 0, /*force_sk=*/0,
            d_nz_filt, /*enable_pdl=*/true, /*use_hfma2=*/false, /*nz_mask_tau_filtered=*/true));
        CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
            d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_h_unfilt, d_out_scan, M, stride, K_lat, N_MID,
            RELU2_TAU, ACT_SCALE, /*zero_out=*/true, 0, /*force_sk=*/0,
            nullptr, /*enable_pdl=*/true, /*use_hfma2=*/false, /*nz_mask_tau_filtered=*/false));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(&case_U[ci], d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<int32_t> h_cnt(case_U[ci]);
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_u_cnt, h_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int max_c = 0;
        for (int c : h_cnt) if (c > max_c) max_c = c;
        case_max_cnt[ci] = max_c;

        case_ref[ci].resize(out_elems);
        CUDA_CHECK(cudaMemcpy(case_ref[ci].data(), d_out_ref, out_elems * sizeof(float), cudaMemcpyDeviceToHost));

        const ErrStats e_flat = compare_gpu_f32(d_out_flat, d_out_ref, out_elems);
        const ErrStats e_scan = compare_gpu_f32(d_out_scan, d_out_ref, out_elems);
        const bool ok_m412 = (max_c == cs.heavy0) &&
                             (e_flat.max_abs < 1e-4f) && (e_flat.cosine >= 0.999999) &&
                             (e_scan.max_abs < 1e-4f) && (e_scan.cosine >= 0.999999);
        if (!ok_m412) all_ok = false;

        std::printf("  [m4_12_list] %-14s M=%2d U=%3d max_cnt=%2d | flat: max=%.2e cos=%.7f | scan: max=%.2e cos=%.7f -> %s\n",
                    cs.name, M, case_U[ci], max_c,
                    e_flat.max_abs, e_flat.cosine, e_scan.max_abs, e_scan.cosine,
                    ok_m412 ? "PASS" : "FAIL");
    }

    // Repack w2_col -> w2_col_t128 in-place and verify widened `launch_moe_w2_sparse_v11_t128_list`!
    CUDA_CHECK(repack_moe_w2_col_to_t128_inplace(d_w2_slab, E_LOGICAL, K_lat, N_MID, 16, nullptr, 0));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int ci = 0; ci < kNumCases; ++ci) {
        const auto& cs = cases[ci];
        const int M = cs.M;
        const int stride = 64;
        const size_t out_elems = static_cast<size_t>(M) * K_lat;

        CUDA_CHECK(cudaMemcpy(d_topk_ids, case_ids[ci].data(), case_ids[ci].size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w,   case_ws[ci].data(),  case_ws[ci].size()  * sizeof(float),   cudaMemcpyHostToDevice));
        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, stride, TOP_K);

        CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h_unfilt, N_MID, K_lat, nullptr, stride, nullptr,
            nullptr, 16.0f, /*enable_pdl=*/true, 0, /*tau_eff=*/0.0f));
        CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h_filt, N_MID, K_lat, nullptr, stride, nullptr,
            d_nz_filt, 16.0f, /*enable_pdl=*/true, 0, TAU_EFF));

        fill_f32_pattern_kernel<<<(out_elems + 255) / 256, 256>>>(d_out_flat, out_elems, 0x7FC00000u);
        fill_f32_pattern_kernel<<<(out_elems + 255) / 256, 256>>>(d_out_scan, out_elems, 0x7FC00000u);

        CUDA_CHECK(launch_moe_w2_sparse_v11_t128_list<__half>(
            d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_h_filt, d_out_flat, M, stride, K_lat, N_MID,
            RELU2_TAU, ACT_SCALE, /*zero_out=*/true, 0,
            d_nz_filt, /*enable_pdl=*/true, /*nz_mask_tau_filtered=*/true));
        CUDA_CHECK(launch_moe_w2_sparse_v11_t128_list<__half>(
            d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_h_unfilt, d_out_scan, M, stride, K_lat, N_MID,
            RELU2_TAU, ACT_SCALE, /*zero_out=*/true, 0,
            nullptr, /*enable_pdl=*/true, /*nz_mask_tau_filtered=*/false));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(d_out_ref, case_ref[ci].data(), out_elems * sizeof(float), cudaMemcpyHostToDevice));
        const ErrStats e_flat = compare_gpu_f32(d_out_flat, d_out_ref, out_elems);
        const ErrStats e_scan = compare_gpu_f32(d_out_scan, d_out_ref, out_elems);
        // t128 uses __hfma2 inner for cnt<=4 and FP32 HMMA for cnt=5..16
        const bool ok_t128 = (e_flat.max_abs < 5e-4f) && (e_flat.cosine >= 0.999999) &&
                             (e_scan.max_abs < 5e-4f) && (e_scan.cosine >= 0.999999);
        if (!ok_t128) all_ok = false;

        std::printf("  [t128_list ] %-14s M=%2d U=%3d max_cnt=%2d | flat: max=%.2e cos=%.7f | scan: max=%.2e cos=%.7f -> %s\n",
                    cs.name, M, case_U[ci], case_max_cnt[ci],
                    e_flat.max_abs, e_flat.cosine, e_scan.max_abs, e_scan.cosine,
                    ok_t128 ? "PASS" : "FAIL");
    }

    free_s2_col_s2_table(s2_tbl);
    CUDA_CHECK(cudaFree(d_w1_slab)); CUDA_CHECK(cudaFree(d_s1_slab)); CUDA_CHECK(cudaFree(d_w2_slab));
    CUDA_CHECK(cudaFree(d_w1_ptrs)); CUDA_CHECK(cudaFree(d_s1_ptrs));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_h_unfilt)); CUDA_CHECK(cudaFree(d_h_filt));
    CUDA_CHECK(cudaFree(d_nz_filt));
    CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_out_flat)); CUDA_CHECK(cudaFree(d_out_scan));
    return all_ok;
}

// ============================================================================
// SUITE (e): GB10 Cold-DRAM ms/layer Timing Benchmark for M = 16, 24, 32
// ============================================================================
static void run_gb10_timing_bench() {
    std::printf("\n=== GB10 COLD-DRAM TIMING BENCHMARK (ms / MoE layer, M = 16, 24, 32) ===\n");
    constexpr int D = 3072, N_gate = 512, K_lat = 768, N_MID = 4096, TOP_K = 10;
    constexpr int E_POOL = 64; // 96 MiB W1 + 96 MiB W2 >> 24 MiB L2!
    constexpr int KG = N_MID / 32;
    constexpr int K_BLOCKS = K_lat / 32;
    constexpr float ROUTED_SCALE = 3.16f, NORM_EPS = 1e-5f, RELU2_TAU = 0.05f, ACT_SCALE = 4.0f;

    std::mt19937 rng(9999u);
    std::normal_distribution<float> gaus(0.0f, 0.35f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    constexpr size_t kFlushBytes = 48ULL * 1024ULL * 1024ULL;
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0x3C, kFlushBytes));

    __nv_bfloat16 *d_w_gate = nullptr, *d_x = nullptr, *d_norm_w = nullptr;
    __nv_bfloat16 *d_down_bf16 = nullptr, *d_up_out = nullptr;
    uint8_t *d_w_down = nullptr, *d_s_down = nullptr, *d_w_up = nullptr, *d_s_up = nullptr;
    uint8_t *d_w1_slab = nullptr, *d_s1_slab = nullptr, *d_w2_slab = nullptr, *d_s2_raw = nullptr;
    const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
    float *d_biases = nullptr, *d_gate_f32 = nullptr, *d_topk_w = nullptr;
    float *d_u_rws = nullptr, *d_partials = nullptr, *d_lat_out = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr;
    int32_t *d_u_toks = nullptr, *d_u_slots = nullptr;
    __half *d_down_h = nullptr, *d_h_mid = nullptr;
    uint32_t *d_nz_mask = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_gate,   static_cast<size_t>(N_gate) * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_down,   static_cast<size_t>(K_lat) * D));
    CUDA_CHECK(cudaMalloc(&d_s_down,   static_cast<size_t>(K_lat) * (D / 32)));
    CUDA_CHECK(cudaMalloc(&d_w_up,     static_cast<size_t>(D) * K_lat));
    CUDA_CHECK(cudaMalloc(&d_s_up,     static_cast<size_t>(D) * (K_lat / 32)));
    CUDA_CHECK(cudaMalloc(&d_biases,   N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm_w,   K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x,        32ULL * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_gate_f32, 32ULL * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_down_bf16, 32ULL * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_h,   32ULL * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, 32ULL * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   32ULL * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  512 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    512 * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w1_slab,  static_cast<size_t>(E_POOL) * N_MID * (K_lat / 2)));
    CUDA_CHECK(cudaMalloc(&d_s1_slab,  static_cast<size_t>(E_POOL) * N_MID * K_BLOCKS));
    CUDA_CHECK(cudaMalloc(&d_w1_ptrs,  512 * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,  512 * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_w2_slab,  static_cast<size_t>(E_POOL) * K_lat * (N_MID / 2)));
    CUDA_CHECK(cudaMalloc(&d_s2_raw,   static_cast<size_t>(E_POOL) * K_lat * KG));
    CUDA_CHECK(cudaMalloc(&d_h_mid,    32ULL * TOP_K * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz_mask,  32ULL * TOP_K * KG * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_partials, moe_w2_mlp768_det_v10_workspace_bytes(32, TOP_K, K_lat)));
    CUDA_CHECK(cudaMalloc(&d_lat_out,  32ULL * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_out,   32ULL * D * sizeof(__nv_bfloat16)));

    // Populate weights
    {
        std::vector<__nv_bfloat16> hw(static_cast<size_t>(N_gate) * D);
        for (auto& v : hw) v = __float2bfloat16_rn(gaus(rng) * 0.12f);
        CUDA_CHECK(cudaMemcpy(d_w_gate, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        std::vector<float> hb(N_gate);
        for (auto& v : hb) v = gaus(rng) * 0.05f;
        CUDA_CHECK(cudaMemcpy(d_biases, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> hx(32ULL * D);
        for (auto& v : hx) v = __float2bfloat16_rn(gaus(rng));
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> hnw(K_lat, __float2bfloat16_rn(1.0f));
        CUDA_CHECK(cudaMemcpy(d_norm_w, hnw.data(), hnw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_w_down, 0x38, static_cast<size_t>(K_lat) * D));
        CUDA_CHECK(cudaMemset(d_s_down, 120,  static_cast<size_t>(K_lat) * (D / 32)));
        CUDA_CHECK(cudaMemset(d_w_up,   0x38, static_cast<size_t>(D) * K_lat));
        CUDA_CHECK(cudaMemset(d_s_up,   120,  static_cast<size_t>(D) * (K_lat / 32)));
        std::vector<uint8_t> h1(static_cast<size_t>(E_POOL) * N_MID * (K_lat / 2));
        for (auto& b : h1) b = static_cast<uint8_t>(byte_dist(rng));
        CUDA_CHECK(cudaMemcpy(d_w1_slab, h1.data(), h1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_s1_slab, 120, static_cast<size_t>(E_POOL) * N_MID * K_BLOCKS));
        CUDA_CHECK(cudaMemset(d_w2_slab, 0x22, static_cast<size_t>(E_POOL) * K_lat * (N_MID / 2)));
        CUDA_CHECK(cudaMemset(d_s2_raw,  120,  static_cast<size_t>(E_POOL) * K_lat * KG));
        std::vector<const uint8_t*> wp1(512), sp1(512);
        for (int e = 0; e < 512; ++e) {
            const int pe = e % E_POOL;
            wp1[e] = d_w1_slab + static_cast<size_t>(pe) * N_MID * (K_lat / 2);
            sp1[e] = d_s1_slab + static_cast<size_t>(pe) * N_MID * K_BLOCKS;
        }
        CUDA_CHECK(cudaMemcpy(d_w1_ptrs, wp1.data(), 512 * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_ptrs, sp1.data(), 512 * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    }

    S2ColS2Table s2_tbl{};
    CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
        d_w2_slab, d_s2_raw, E_POOL, K_lat, N_MID, s2_tbl, 4, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_s2_raw));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto bench_fn = [&](auto fn) -> float {
        constexpr int WARM = 3, ITERS = 10;
        for (int i = 0; i < WARM; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        float tot_ms = 0.0f;
        for (int i = 0; i < ITERS; ++i) {
            l2_flush_v12_kernel<<<192, 256>>>(d_flush, kFlushBytes / sizeof(uint4), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0, 0));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1, 0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            tot_ms += ms;
        }
        return tot_ms / static_cast<float>(ITERS);
    };

    for (int M : {16, 24, 32}) {
        const int stride = (M <= 16) ? 16 : 64;
        const float ms_rdown = bench_fn([&]() {
            launch_fused_moe_router_latent_down_and_adaptive_dedup_v10_list<false, 4>(
                d_w_gate, nullptr, d_w_down, d_s_down, d_x, d_biases,
                d_gate_f32, d_down_bf16, d_down_h, d_topk_ids, d_topk_w,
                d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                M, stride, E_POOL, K_lat, D, ROUTED_SCALE,
                6, 0.075f, 0.0f, 0.0f, /*enable_pdl=*/true, 0);
        });
        const float ms_w1 = bench_fn([&]() {
            launch_moe_w1_mxfp4_v10_m9_16_list(
                d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_down_h, d_h_mid, N_MID, K_lat, nullptr, stride, nullptr,
                d_nz_mask, 16.0f, /*enable_pdl=*/true, 0, RELU2_TAU / ACT_SCALE);
        });
        const float ms_w2_det = bench_fn([&]() {
            launch_moe_w2_mlp768_det_v10<__half>(
                d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
                d_h_mid, d_partials, d_lat_out, M, stride, K_lat, N_MID,
                TOP_K, RELU2_TAU, ACT_SCALE, true, d_topk_ids, true, 0, d_nz_mask, true);
        });
        const float ms_w2_fast_m32 = bench_fn([&]() {
            launch_moe_w2_sparse_v10_m4_12_list<__half>(
                d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_lat_out, M, stride, K_lat, N_MID,
                RELU2_TAU, ACT_SCALE, true, 0, 0, d_nz_mask, true, false, /*nz_mask_tau_filtered=*/true);
        });
        const float ms_up = bench_fn([&]() {
            launch_fused_lat_rmsnorm_up_fp8_v10<6, 3>(
                d_w_up, d_s_up, d_lat_out, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, /*enable_pdl=*/true, 0);
        });
        std::printf("  [M=%2d] router+down+dedup=%.3f ms | W1(tau_nz)=%.3f ms | W2_det(old)=%.3f ms vs W2_fast_list_m32(new)=%.3f ms (%.2fx) | norm+up=%.3f ms | total=%.3f ms/layer\n",
                    M, ms_rdown, ms_w1, ms_w2_det, ms_w2_fast_m32,
                    (ms_w2_fast_m32 > 0.0f) ? (ms_w2_det / ms_w2_fast_m32) : 0.0f,
                    ms_up, ms_rdown + ms_w1 + ms_w2_fast_m32 + ms_up);
    }

    // Also benchmark widened `t128_list` (in-place zero-VRAM repack of d_w2_slab)
    CUDA_CHECK(repack_moe_w2_col_to_t128_inplace(d_w2_slab, E_POOL, K_lat, N_MID, 16, nullptr, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int M : {16, 24, 32}) {
        const int stride = (M <= 16) ? 16 : 64;
        launch_fused_moe_router_latent_down_and_adaptive_dedup_v10_list<false, 4>(
            d_w_gate, nullptr, d_w_down, d_s_down, d_x, d_biases,
            d_gate_f32, d_down_bf16, d_down_h, d_topk_ids, d_topk_w,
            d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, stride, E_POOL, K_lat, D, ROUTED_SCALE,
            6, 0.075f, 0.0f, 0.0f, /*enable_pdl=*/true, 0);
        launch_moe_w1_mxfp4_v10_m9_16_list(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_down_h, d_h_mid, N_MID, K_lat, nullptr, stride, nullptr,
            d_nz_mask, 16.0f, /*enable_pdl=*/true, 0, RELU2_TAU / ACT_SCALE);
        CUDA_CHECK(cudaDeviceSynchronize());
        const float ms_w2_t128 = bench_fn([&]() {
            launch_moe_w2_sparse_v11_t128_list<__half>(
                d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_lat_out, M, stride, K_lat, N_MID,
                RELU2_TAU, ACT_SCALE, true, 0, d_nz_mask, true, /*nz_mask_tau_filtered=*/true);
        });
        std::printf("  [M=%2d] W2_t128_list_m32=%.3f ms/layer\n", M, ms_w2_t128);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    free_s2_col_s2_table(s2_tbl);
    CUDA_CHECK(cudaFree(d_flush)); CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_w_gate)); CUDA_CHECK(cudaFree(d_w_down)); CUDA_CHECK(cudaFree(d_s_down));
    CUDA_CHECK(cudaFree(d_w_up)); CUDA_CHECK(cudaFree(d_s_up)); CUDA_CHECK(cudaFree(d_biases));
    CUDA_CHECK(cudaFree(d_norm_w)); CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_gate_f32));
    CUDA_CHECK(cudaFree(d_down_bf16)); CUDA_CHECK(cudaFree(d_down_h)); CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w)); CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_cnt)); CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_slots));
    CUDA_CHECK(cudaFree(d_u_rws)); CUDA_CHECK(cudaFree(d_w1_slab)); CUDA_CHECK(cudaFree(d_s1_slab));
    CUDA_CHECK(cudaFree(d_w1_ptrs)); CUDA_CHECK(cudaFree(d_s1_ptrs)); CUDA_CHECK(cudaFree(d_w2_slab));
    CUDA_CHECK(cudaFree(d_h_mid)); CUDA_CHECK(cudaFree(d_nz_mask)); CUDA_CHECK(cudaFree(d_partials));
    CUDA_CHECK(cudaFree(d_lat_out)); CUDA_CHECK(cudaFree(d_up_out));
}

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    bool ok = true;
    ok &= run_suite_router_dedup_up();
    ok &= run_suite_tau_nz_mask();
    ok &= run_suite_w2_fast_list_m32();

    if (do_bench) {
        run_gb10_timing_bench();
    }

    std::printf("\n%s\n", ok ? "ALL V12 C32 MOE FUSED TESTS PASSED!" : "FAILURE IN V12 C32 MOE FUSED TESTS!");
    return ok ? 0 : 1;
}
