// ============================================================================
// Standalone GPU Correctness + Microbenchmark Test for spark.cu v11 Wave 2C:
//   1. Asymmetric Cluster-2 (2,1,1) 16-Warp FIR-Split WY GDP Prefill
//      (`launch_gdp_prefill_cluster2_v11` / SPARK_V11_PF_GDP_CLUSTER2=1)
//      vs baseline v8 96-CTA L2-Ring WY (`launch_gdp_prefill_96cta_wy`)
//      on T = 10, 64, 512, 1000 (non-multiple of 64), 4096, 16384 with
//      non-zero initial state S_init & conv_q/k/v (+ FP16 state check!).
//   2. QTILE=128 K-Striped u8-Rank DSA Indexer + Active Lossless DoSA++
//      Prefill Page Skip (`launch_dsa_indexer_u8_slab_v11_qt128`,
//      SPARK_V11_PF_IDX_QT128=1 + SPARK_V11_PF_IDX_DOSA_SKIP=1)
//      vs baseline v107 QTILE=64 u8-rank (`launch_dsa_indexer_u8_slab_v107`)
//      and exact FP32 reference on T = 4096, S = 32768 and T = 4096, S = 131072!
//
// Build on Spark GB10 (CUDA 13.0, sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc
//     -Xcompiler -Wall,-Wextra,-pthread -Xptxas -v
//     tests/test_v11_prefill_wave2c.cu -o build/test_v11_prefill_wave2c
// ============================================================================

#include "../src/kernels_pdl_gdp_v8.cuh"
#include "../src/kernels_sm121_prefill.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(expr) do {                                              \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",               \
                (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
        std::exit(1);                                                      \
    }                                                                      \
} while (0)

namespace {

// ============================================================================
// Part 1: Asymmetric Cluster-2 16-Warp GDP WY Prefill Test + Benchmark
// ============================================================================
static constexpr int kHHeads     = 24;
static constexpr int kDQK        = 128;
static constexpr int kDV         = 64;
static constexpr int kPHH        = 3;
static constexpr int kQkvzStride = 18432;
static constexpr int kAbStride   = 96;

static constexpr size_t kSElems  = kHHeads * kDV * kDQK;       // 196,608
static constexpr size_t kCqElems = kHHeads * 3 * kDQK;         //   9,216
static constexpr size_t kCkElems = kHHeads * 3 * kPHH * kDQK;  //  27,648
static constexpr size_t kCvElems = kHHeads * 3 * kPHH * kDV;   //  13,824

void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

struct ErrMetrics {
    float max_abs = 0.0f;
    float rel_l2  = 0.0f;
};

ErrMetrics compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    double sum_diff2 = 0.0;
    double sum_ref2  = 0.0;
    float  max_abs   = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float va = __bfloat162float(a[i]);
        const float vb = __bfloat162float(b[i]);
        const float d  = fabsf(va - vb);
        if (d > max_abs) max_abs = d;
        sum_diff2 += static_cast<double>(d) * static_cast<double>(d);
        sum_ref2  += static_cast<double>(va) * static_cast<double>(va);
    }
    ErrMetrics m{};
    m.max_abs = max_abs;
    m.rel_l2  = (sum_ref2 > 0.0) ? static_cast<float>(std::sqrt(sum_diff2 / sum_ref2)) : 0.0f;
    return m;
}

ErrMetrics compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double sum_diff2 = 0.0;
    double sum_ref2  = 0.0;
    float  max_abs   = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = fabsf(a[i] - b[i]);
        if (d > max_abs) max_abs = d;
        sum_diff2 += static_cast<double>(d) * static_cast<double>(d);
        sum_ref2  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    ErrMetrics m{};
    m.max_abs = max_abs;
    m.rel_l2  = (sum_ref2 > 0.0) ? static_cast<float>(std::sqrt(sum_diff2 / sum_ref2)) : 0.0f;
    return m;
}

struct GdpWeightsDev {
    __nv_bfloat16 *q_conv_w = nullptr, *k_conv_w = nullptr, *v_conv_w = nullptr;
    __nv_bfloat16 *A_log = nullptr, *dt_bias = nullptr, *o_norm_w = nullptr;

    void alloc_init(std::mt19937& rng) {
        std::vector<__nv_bfloat16> h_qc(kHHeads * kDQK * 4);
        std::vector<__nv_bfloat16> h_kc(kHHeads * kPHH * kDQK * 4);
        std::vector<__nv_bfloat16> h_vc(kHHeads * kPHH * kDV * 4);
        std::vector<__nv_bfloat16> h_A(kHHeads), h_dt(kHHeads), h_on(kHHeads * kDV);
        fill_rand_bf16(h_qc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_kc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_vc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_A,  rng, -2.5f, -0.5f);
        fill_rand_bf16(h_dt, rng, -1.5f,  0.5f);
        fill_rand_bf16(h_on, rng,  0.5f,  1.5f);

        CHECK_CUDA(cudaMalloc(&q_conv_w, h_qc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&k_conv_w, h_kc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&v_conv_w, h_vc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&A_log,    h_A.size()  * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dt_bias,  h_dt.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&o_norm_w, h_on.size() * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaMemcpy(q_conv_w, h_qc.data(), h_qc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(k_conv_w, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(v_conv_w, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(A_log,    h_A.data(),  h_A.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dt_bias,  h_dt.data(), h_dt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(o_norm_w, h_on.data(), h_on.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    void free_all() {
        cudaFree(q_conv_w); cudaFree(k_conv_w); cudaFree(v_conv_w);
        cudaFree(A_log); cudaFree(dt_bias); cudaFree(o_norm_w);
    }
};

struct GdpStateDev {
    float*         S  = nullptr;
    __nv_bfloat16* cq = nullptr;
    __nv_bfloat16* ck = nullptr;
    __nv_bfloat16* cv = nullptr;

    void alloc() {
        CHECK_CUDA(cudaMalloc(&S,  kSElems  * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&cq, kCqElems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ck, kCkElems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&cv, kCvElems * sizeof(__nv_bfloat16)));
    }
    void upload(const std::vector<float>& hS,
                const std::vector<__nv_bfloat16>& hcq,
                const std::vector<__nv_bfloat16>& hck,
                const std::vector<__nv_bfloat16>& hcv) {
        CHECK_CUDA(cudaMemcpy(S,  hS.data(),  kSElems  * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cq, hcq.data(), kCqElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ck, hck.data(), kCkElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cv, hcv.data(), kCvElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& hS,
                  std::vector<__nv_bfloat16>& hcq,
                  std::vector<__nv_bfloat16>& hck,
                  std::vector<__nv_bfloat16>& hcv) const {
        hS.resize(kSElems); hcq.resize(kCqElems); hck.resize(kCkElems); hcv.resize(kCvElems);
        CHECK_CUDA(cudaMemcpy(hS.data(),  S,  kSElems  * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq.data(), cq, kCqElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck.data(), ck, kCkElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv.data(), cv, kCvElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }
    void free_all() {
        cudaFree(S); cudaFree(cq); cudaFree(ck); cudaFree(cv);
    }
};

bool run_gdp_cluster2_suite(std::mt19937& rng) {
    printf("\n=== Suite 1: Asymmetric Cluster-2 16-Warp FIR-Split GDP WY vs Baseline v8 ===\n");
    if (std::getenv("SPARK_V11_PF_GDP_CLUSTER2") != nullptr &&
        std::atoi(std::getenv("SPARK_V11_PF_GDP_CLUSTER2")) != 0) {
        printf("  [WARN] SPARK_V11_PF_GDP_CLUSTER2 is set in env; baseline comparison should be run with env unset!\n");
    }

    GdpWeightsDev w;
    w.alloc_init(rng);

    // Non-zero initial state (simulating chunked prefill continuation!)
    std::vector<float> hS0(kSElems);
    std::vector<__nv_bfloat16> hcq0(kCqElems), hck0(kCkElems), hcv0(kCvElems);
    fill_rand_f32(hS0, rng, -0.30f, 0.30f);
    fill_rand_bf16(hcq0, rng, -0.50f, 0.50f);
    fill_rand_bf16(hck0, rng, -0.50f, 0.50f);
    fill_rand_bf16(hcv0, rng, -0.50f, 0.50f);

    GdpStateDev st_v8, st_c2;
    st_v8.alloc();
    st_c2.alloc();

    const int max_T = 16384;
    std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(max_T) * kQkvzStride);
    std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(max_T) * kAbStride);
    fill_rand_bf16(h_qkvz, rng, -0.75f, 0.75f);
    fill_rand_bf16(h_ab,   rng, -1.50f, 1.50f);

    __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y_v8 = nullptr, *d_y_c2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qkvz, h_qkvz.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ab,   h_ab.size()   * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_v8, static_cast<size_t>(max_T) * kHHeads * kDV * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_c2, static_cast<size_t>(max_T) * kHHeads * kDV * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    bool all_ok = true;
    const int test_Ts[] = {10, 25, 64, 512, 1000, 4096, 16384};
    for (int T : test_Ts) {
        const size_t y_elems = static_cast<size_t>(T) * kHHeads * kDV;
        CHECK_CUDA(cudaMemset(d_y_v8, 0, y_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_y_c2, 0, y_elems * sizeof(__nv_bfloat16)));

        // 1. Correctness run: baseline v8 vs Cluster-2 v11 (with non-zero S_init!)
        st_v8.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_v8.S, st_v8.cq, st_v8.ck, st_v8.cv, d_y_v8,
            T, /*enable_pdl=*/true, nullptr, kQkvzStride, kAbStride));

        st_c2.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_prefill_cluster2_v11(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_c2.S, st_c2.cq, st_c2.ck, st_c2.cv, d_y_c2,
            T, /*enable_pdl=*/true, nullptr, kQkvzStride, kAbStride));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_v8(y_elems), hy_c2(y_elems);
        CHECK_CUDA(cudaMemcpy(hy_v8.data(), d_y_v8, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_c2.data(), d_y_c2, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<float> hS_v8, hS_c2;
        std::vector<__nv_bfloat16> hcq_v8, hck_v8, hcv_v8, hcq_c2, hck_c2, hcv_c2;
        st_v8.download(hS_v8, hcq_v8, hck_v8, hcv_v8);
        st_c2.download(hS_c2, hcq_c2, hck_c2, hcv_c2);

        const ErrMetrics ey  = compare_bf16(hy_v8, hy_c2);
        const ErrMetrics eS  = compare_f32(hS_v8, hS_c2);
        const ErrMetrics ecq = compare_bf16(hcq_v8, hcq_c2);
        const ErrMetrics eck = compare_bf16(hck_v8, hck_c2);
        const ErrMetrics ecv = compare_bf16(hcv_v8, hcv_c2);
        const float econv = fmaxf(ecq.max_abs, fmaxf(eck.max_abs, ecv.max_abs));

        // 2. Microbenchmark timing (warmup + timed runs)
        const int iters = (T >= 4096) ? 10 : 30;
        for (int i = 0; i < 3; ++i) {
            CHECK_CUDA(launch_gdp_prefill_96cta_wy(
                d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                st_v8.S, st_v8.cq, st_v8.ck, st_v8.cv, d_y_v8,
                T, true, nullptr, kQkvzStride, kAbStride));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            CHECK_CUDA(launch_gdp_prefill_96cta_wy(
                d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                st_v8.S, st_v8.cq, st_v8.ck, st_v8.cv, d_y_v8,
                T, true, nullptr, kQkvzStride, kAbStride));
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_v8 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_v8, ev0, ev1));
        ms_v8 /= static_cast<float>(iters);

        for (int i = 0; i < 3; ++i) {
            CHECK_CUDA(launch_gdp_prefill_cluster2_v11(
                d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                st_c2.S, st_c2.cq, st_c2.ck, st_c2.cv, d_y_c2,
                T, true, nullptr, kQkvzStride, kAbStride));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            CHECK_CUDA(launch_gdp_prefill_cluster2_v11(
                d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                st_c2.S, st_c2.cq, st_c2.ck, st_c2.cv, d_y_c2,
                T, true, nullptr, kQkvzStride, kAbStride));
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_c2 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_c2, ev0, ev1));
        ms_c2 /= static_cast<float>(iters);

        // 1 BF16 ULP around y ~ 1.0 is 1/128 = 7.8125e-3, so y_max <= 1e-2 while keeping rel_l2 tight!
        const bool ok = (ey.max_abs <= 1e-2f) && (ey.rel_l2 < 5e-4f) &&
                        (eS.max_abs < 2e-3f)  && (eS.rel_l2 < 5e-4f) &&
                        (econv == 0.0f);
        printf("  [T=%5d] y_max=%.2e y_rl2=%.2e | S_max=%.2e S_rl2=%.2e | conv=%.1e | v8=%.3fms c2=%.3fms (%.2fx, 32L: %.1f->%.1fms) %s\n",
               T, ey.max_abs, ey.rel_l2, eS.max_abs, eS.rel_l2, econv,
               ms_v8, ms_c2, (ms_c2 > 0.0f ? ms_v8 / ms_c2 : 0.0f),
               ms_v8 * 32.0f, ms_c2 * 32.0f, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    // Extra check: Direct FP16 RNE state path on non-multiple-of-64 T=1000
    {
        const int T = 1000;
        const size_t y_elems = static_cast<size_t>(T) * kHHeads * kDV;
        std::vector<__half> hS16_0(kSElems);
        for (size_t i = 0; i < kSElems; ++i) hS16_0[i] = __float2half_rn(hS0[i]);
        __half *d_S16_v8 = nullptr, *d_S16_c2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_S16_v8, kSElems * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_S16_c2, kSElems * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_S16_v8, hS16_0.data(), kSElems * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_S16_c2, hS16_0.data(), kSElems * sizeof(__half), cudaMemcpyHostToDevice));
        st_v8.upload(hS0, hcq0, hck0, hcv0);
        st_c2.upload(hS0, hcq0, hck0, hcv0);

        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            nullptr, st_v8.cq, st_v8.ck, st_v8.cv, d_y_v8,
            T, true, nullptr, kQkvzStride, kAbStride,
            -1, nullptr, nullptr, nullptr, nullptr, true, d_S16_v8));
        CHECK_CUDA(launch_gdp_prefill_cluster2_v11(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            nullptr, st_c2.cq, st_c2.ck, st_c2.cv, d_y_c2,
            T, true, nullptr, kQkvzStride, kAbStride,
            -1, nullptr, nullptr, nullptr, nullptr, d_S16_c2));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_v8(y_elems), hy_c2(y_elems);
        std::vector<__half> hS16_v8(kSElems), hS16_c2(kSElems);
        CHECK_CUDA(cudaMemcpy(hy_v8.data(), d_y_v8, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_c2.data(), d_y_c2, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hS16_v8.data(), d_S16_v8, kSElems * sizeof(__half), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hS16_c2.data(), d_S16_c2, kSElems * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> fS_v8(kSElems), fS_c2(kSElems);
        for (size_t i = 0; i < kSElems; ++i) {
            fS_v8[i] = __half2float(hS16_v8[i]);
            fS_c2[i] = __half2float(hS16_c2[i]);
        }
        const ErrMetrics ey = compare_bf16(hy_v8, hy_c2);
        const ErrMetrics eS = compare_f32(fS_v8, fS_c2);
        const bool ok = (ey.max_abs <= 1e-2f) && (ey.rel_l2 < 5e-4f) &&
                        (eS.max_abs < 2e-3f)  && (eS.rel_l2 < 5e-4f);
        printf("  [T=%5d FP16-State] y_max=%.2e y_rl2=%.2e | S16_max=%.2e S16_rl2=%.2e %s\n",
               T, ey.max_abs, ey.rel_l2, eS.max_abs, eS.rel_l2, ok ? "PASS" : "FAIL");
        all_ok &= ok;
        cudaFree(d_S16_v8);
        cudaFree(d_S16_c2);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y_v8); cudaFree(d_y_c2);
    st_v8.free_all(); st_c2.free_all();
    w.free_all();
    return all_ok;
}

// ============================================================================
// Part 2: QTILE=128 K-Striped u8-Rank Indexer + Active DoSA++ Page Skip
// ============================================================================

// Builds exact directed-rounding DoSA++ page bounds [n_pages, 128] matching production kernel
__global__ void build_dosa_page_minmax_test_kernel(
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    __half2*       __restrict__ page_minmax,
    int total_tokens) {
    const int d     = threadIdx.x;
    const int log_p = blockIdx.x;
    if (d >= 128) return;
    const int base = log_p << 6;
    const int hi   = min(base + 64, total_tokens);
    if (base >= hi) return;
    float cur_min =  3.402823466e+38f;
    float cur_max = -3.402823466e+38f;
    for (int s = base; s < hi; ++s) {
        const __half2 h2 = unpack_fp8x2_h2(static_cast<uint16_t>(k_cache_fp8[static_cast<size_t>(s) * 128 + d]));
        const float kv = __low2float(h2) * k_cache_scale[s];
        cur_min = fminf(cur_min, kv);
        cur_max = fmaxf(cur_max, kv);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    page_minmax[static_cast<size_t>(log_p) * 128 + d] =
        __halves2half2(__float2half_rd(cur_min), __float2half_ru(cur_max));
#else
    page_minmax[static_cast<size_t>(log_p) * 128 + d] =
        __halves2half2(__float2half(cur_min), __float2half(cur_max));
#endif
}

// Quantize float to E4M3 storage byte on host (for realistic Q/K generation)
uint8_t host_f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

// Compute exact Top-2048 set overlap recall between candidate and baseline index rows
double compute_exact_topk_recall(
    const std::vector<int32_t>& ref_topk,
    const std::vector<int32_t>& ref_len,
    const std::vector<int32_t>& got_topk,
    const std::vector<int32_t>& got_len,
    int T, int topk,
    int& out_exact_rows,
    int& out_sorted_errs) {
    out_exact_rows  = 0;
    out_sorted_errs = 0;
    size_t total_hits = 0;
    size_t total_cnt  = 0;
    for (int t = 0; t < T; ++t) {
        const int lr = ref_len[t];
        const int lg = got_len[t];
        if (lr != lg) return 0.0;
        const int32_t* pr = ref_topk.data() + static_cast<size_t>(t) * topk;
        const int32_t* pg = got_topk.data() + static_cast<size_t>(t) * topk;

        bool sorted = true;
        for (int i = 1; i < lg; ++i) {
            if (pg[i] <= pg[i - 1]) { sorted = false; break; }
        }
        if (!sorted) ++out_sorted_errs;

        if (std::memcmp(pr, pg, static_cast<size_t>(lr) * sizeof(int32_t)) == 0) {
            ++out_exact_rows;
            total_hits += static_cast<size_t>(lr);
            total_cnt  += static_cast<size_t>(lr);
            continue;
        }
        std::unordered_set<int32_t> s(pr, pr + lr);
        for (int i = 0; i < lg; ++i) {
            if (s.count(pg[i]) != 0u) ++total_hits;
        }
        total_cnt += static_cast<size_t>(lr);
    }
    return (total_cnt > 0u) ? (100.0 * static_cast<double>(total_hits) / static_cast<double>(total_cnt)) : 100.0;
}

// Tie-adjusted Top-2048 recall against exact FP32 GPU scores on a sample of rows
double compute_fp32_tie_adjusted_recall(
    const uint8_t* d_q_fp8, const float* d_w_tilde,
    const uint8_t* d_k_fp8, const float* d_k_scale,
    const std::vector<int32_t>& got_topk,
    const std::vector<int32_t>& got_len,
    int pos_start, int T, int topk,
    int sample_rows) {
    const int n_samp = std::min(T, sample_rows);
    const int cur_end = pos_start + n_samp;
    const int stride = (cur_end + 15) & ~15;

    float* d_f32_scores = nullptr;
    CHECK_CUDA(cudaMalloc(&d_f32_scores, static_cast<size_t>(n_samp) * stride * sizeof(float)));
    launch_dsa_indexer_score_tc_prefill_v107(
        d_q_fp8, d_w_tilde, d_k_fp8, d_k_scale,
        d_f32_scores, pos_start, stride, n_samp, nullptr, nullptr, 0, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_scores(static_cast<size_t>(n_samp) * stride);
    CHECK_CUDA(cudaMemcpy(h_scores.data(), d_f32_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_f32_scores);

    size_t total_ok = 0;
    size_t total_n  = 0;
    std::vector<float> row_vals;
    for (int t = 0; t < n_samp; ++t) {
        const int seq_len = pos_start + t + 1;
        const int k_use   = std::min(topk, seq_len);
        const float* srow = h_scores.data() + static_cast<size_t>(t) * stride;
        row_vals.assign(srow, srow + seq_len);
        std::nth_element(row_vals.begin(), row_vals.begin() + (k_use - 1), row_vals.end(), std::greater<float>());
        const float thr = row_vals[k_use - 1];
        const int lg = got_len[t];
        const int32_t* pg = got_topk.data() + static_cast<size_t>(t) * topk;
        // Allow 1 u8-bin quantization width (~7.4% octave bin) tie slack vs exact FP32 threshold
        const float tol = fabsf(thr) * 0.08f + 1e-4f;
        for (int i = 0; i < lg; ++i) {
            const int32_t idx = pg[i];
            if (idx >= 0 && idx < seq_len && srow[idx] + tol >= thr) {
                ++total_ok;
            }
        }
        total_n += static_cast<size_t>(k_use);
    }
    return (total_n > 0u) ? (100.0 * static_cast<double>(total_ok) / static_cast<double>(total_n)) : 100.0;
}

bool run_indexer_case(int T, int S, std::mt19937& rng) {
    const int topk      = 2048;
    const int pos_start = S - T;
    const int cur_end   = S;
    const int stride    = (cur_end + 31) & ~31;
    const int n_pages   = (cur_end + 63) >> 6;

    // Realistic Transformer key/query distribution:
    //   - Sink pages [0..8) and recent window have strong coherent directional alignment
    //   - ~15% of interior pages are salient (matched cluster directions)
    //   - ~85% of interior pages are low-norm / orthogonal background pages (prunable by DoSA++!)
    std::vector<uint8_t> h_q(static_cast<size_t>(T) * 512);
    std::vector<float>   h_w(static_cast<size_t>(T) * 4);
    std::vector<uint8_t> h_k(static_cast<size_t>(cur_end) * 128);
    std::vector<float>   h_ks(cur_end);

    std::uniform_real_distribution<float> u_small(-0.4f, 0.4f);
    std::uniform_real_distribution<float> u_pos(0.2f, 1.5f);
    std::uniform_real_distribution<float> u_w(0.1f, 2.0f);

    // Queries: predominantly positive in dims 0..31, mixed in 32..127
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 4; ++h) {
            h_w[static_cast<size_t>(t) * 4 + h] = u_w(rng);
            uint8_t* qp = h_q.data() + (static_cast<size_t>(t) * 4 + h) * 128;
            for (int d = 0; d < 128; ++d) {
                const float val = (d < 32) ? u_pos(rng) : u_small(rng);
                qp[d] = host_f32_to_e4m3(val);
            }
        }
    }

    // Keys: sink pages + recent pages + 15% salient interior pages have positive dims 0..31;
    //       remaining 85% interior pages have negative/small dims 0..31 so ReLU(q.k) is low!
    const int recent_lo_page = (pos_start > 4096) ? ((pos_start - 3584) >> 6) : 0;
    for (int p = 0; p < n_pages; ++p) {
        const bool is_salient = (p < 8) || (p >= recent_lo_page) || ((p % 7) == 0);
        const int s_lo = p * 64;
        const int s_hi = std::min(cur_end, s_lo + 64);
        for (int s = s_lo; s < s_hi; ++s) {
            h_ks[s] = is_salient ? (0.04f + 0.02f * fabsf(u_small(rng))) : (0.008f + 0.004f * fabsf(u_small(rng)));
            uint8_t* kp = h_k.data() + static_cast<size_t>(s) * 128;
            for (int d = 0; d < 128; ++d) {
                float val;
                if (is_salient) {
                    val = (d < 32) ? u_pos(rng) : u_small(rng);
                } else {
                    val = (d < 32) ? -u_pos(rng) * 0.5f : u_small(rng) * 0.5f;
                }
                kp[d] = host_f32_to_e4m3(val);
            }
        }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float   *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr;
    __half2 *d_dosa_mm = nullptr;
    int32_t *d_topk_v107 = nullptr, *d_len_v107 = nullptr;
    int32_t *d_topk_qt128 = nullptr, *d_len_qt128 = nullptr;
    int32_t *d_topk_dosa = nullptr, *d_len_dosa = nullptr;
    unsigned long long* d_pruned_cnt = nullptr;

    // Production d_idx_scores_ allocation: 256 float rows x stride (= 1024 uint8 rows!)
    const int max_score_rows = 256;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size()));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(max_score_rows) * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dosa_mm, static_cast<size_t>(n_pages) * 128 * sizeof(__half2)));
    CHECK_CUDA(cudaMalloc(&d_topk_v107,  static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_v107,   static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_qt128, static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_qt128,  static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_dosa,  static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_dosa,   static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pruned_cnt, sizeof(unsigned long long)));

    CHECK_CUDA(cudaMemcpy(d_q,  h_q.data(),  h_q.size(),                cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k,  h_k.data(),  h_k.size(),                cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,  h_w.data(),  h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Build exact directed-rounding DoSA++ page bounds
    build_dosa_page_minmax_test_kernel<<<n_pages, 128>>>(d_k, d_ks, d_dosa_mm, cur_end);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Correctness runs
    launch_dsa_indexer_u8_slab_v107(
        d_q, d_w, d_k, d_ks, d_scores, max_score_rows,
        pos_start, T, topk, nullptr, d_topk_v107, d_len_v107, nullptr);

    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_topk_qt128, d_len_qt128, nullptr,
        nullptr, /*enable_dosa_skip=*/false);

    CHECK_CUDA(cudaMemset(d_pruned_cnt, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_topk_dosa, d_len_dosa, nullptr,
        d_dosa_mm, /*enable_dosa_skip=*/true, nullptr, d_pruned_cnt);
    CHECK_CUDA(cudaDeviceSynchronize());

    unsigned long long h_pruned = 0ull;
    CHECK_CUDA(cudaMemcpy(&h_pruned, d_pruned_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    std::vector<int32_t> topk_v107(static_cast<size_t>(T) * topk),  len_v107(T);
    std::vector<int32_t> topk_qt128(static_cast<size_t>(T) * topk), len_qt128(T);
    std::vector<int32_t> topk_dosa(static_cast<size_t>(T) * topk),  len_dosa(T);
    CHECK_CUDA(cudaMemcpy(topk_v107.data(),  d_topk_v107,  topk_v107.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_v107.data(),   d_len_v107,   len_v107.size() * sizeof(int32_t),   cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(topk_qt128.data(), d_topk_qt128, topk_qt128.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_qt128.data(),  d_len_qt128,  len_qt128.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(topk_dosa.data(),  d_topk_dosa,  topk_dosa.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_dosa.data(),   d_len_dosa,   len_dosa.size() * sizeof(int32_t),   cudaMemcpyDeviceToHost));

    int exact_qt128 = 0, sort_err_qt128 = 0;
    int exact_dosa  = 0, sort_err_dosa  = 0;
    const double rec_qt128 = compute_exact_topk_recall(
        topk_v107, len_v107, topk_qt128, len_qt128, T, topk, exact_qt128, sort_err_qt128);
    const double rec_dosa = compute_exact_topk_recall(
        topk_v107, len_v107, topk_dosa, len_dosa, T, topk, exact_dosa, sort_err_dosa);
    const double rec_fp32 = compute_fp32_tie_adjusted_recall(
        d_q, d_w, d_k, d_ks, topk_dosa, len_dosa, pos_start, T, topk, 32);

    // Compute percentage of interior (tile, page) pairs pruned by DoSA++
    const int q_tiles_total = (T + 127) >> 7;
    const double approx_int_pairs = static_cast<double>(q_tiles_total) * std::max(1, recent_lo_page - 8);
    const double pruned_pct = 100.0 * static_cast<double>(h_pruned) / approx_int_pairs;

    // Microbenchmark timing
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    const int iters = (S >= 131072) ? 5 : 10;

    auto time_fn = [&](auto fn) -> float {
        for (int i = 0; i < 2; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(iters);
    };

    const float ms_v107 = time_fn([&]() {
        launch_dsa_indexer_u8_slab_v107(
            d_q, d_w, d_k, d_ks, d_scores, max_score_rows,
            pos_start, T, topk, nullptr, d_topk_v107, d_len_v107, nullptr);
    });
    const float ms_qt128 = time_fn([&]() {
        launch_dsa_indexer_u8_slab_v11_qt128(
            d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
            pos_start, T, topk, nullptr, d_topk_qt128, d_len_qt128, nullptr,
            nullptr, false);
    });
    const float ms_dosa = time_fn([&]() {
        launch_dsa_indexer_u8_slab_v11_qt128(
            d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
            pos_start, T, topk, nullptr, d_topk_dosa, d_len_dosa, nullptr,
            d_dosa_mm, true);
    });

    const bool ok = (rec_qt128 >= 99.999) && (rec_dosa >= 99.9) && (rec_fp32 >= 99.9) &&
                    (sort_err_qt128 == 0) && (sort_err_dosa == 0);
    printf("  [T=%4d S=%6d] QT128 recall=%.4f%% (exact %d/%d) | QT128+DoSA recall=%.4f%% (exact %d/%d, fp32_tie=%.3f%%, pruned=%.1f%%)\n",
           T, S, rec_qt128, exact_qt128, T, rec_dosa, exact_dosa, T, rec_fp32, pruned_pct);
    printf("                  Timing: v107_QT64=%.3fms | v11_QT128=%.3fms (%.2fx) | v11_QT128+DoSA=%.3fms (%.2fx) %s\n",
           ms_v107, ms_qt128, (ms_qt128 > 0.0f ? ms_v107 / ms_qt128 : 0.0f),
           ms_dosa, (ms_dosa > 0.0f ? ms_v107 / ms_dosa : 0.0f),
           ok ? "PASS" : "FAIL");

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_ks);
    cudaFree(d_scores); cudaFree(d_dosa_mm);
    cudaFree(d_topk_v107);  cudaFree(d_len_v107);
    cudaFree(d_topk_qt128); cudaFree(d_len_qt128);
    cudaFree(d_topk_dosa);  cudaFree(d_len_dosa);
    cudaFree(d_pruned_cnt);
    return ok;
}

bool run_indexer_suite(std::mt19937& rng) {
    printf("\n=== Suite 2: QTILE=128 K-Striped u8-Rank Indexer + Active DoSA++ Page Skip ===\n");
    bool all_ok = true;
    all_ok &= run_indexer_case(4096,  32768, rng);
    all_ok &= run_indexer_case(4096, 131072, rng);
    return all_ok;
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    printf("Device %d: %s (sm_%d%d, %d SMs, maxSmem/blockOptin=%zu B)\n",
           dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.sharedMemPerBlockOptin);

    std::mt19937 rng(20261227u);
    const bool ok1 = run_gdp_cluster2_suite(rng);
    const bool ok2 = run_indexer_suite(rng);

    printf("\n=== Wave 2C Summary: GDP_Cluster2=%s | Idx_QT128_DoSA=%s ===\n",
           ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL");
    return (ok1 && ok2) ? 0 : 1;
}
