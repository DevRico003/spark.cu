// Standalone CUDA + Host Verification Suite for V11 Entropy-Routed Dynamic MoE Compute
// (`k in [4..16]`, `SPARK_V11_MOE_ENTROPY_K16=1`).
//
// Full GPU Build & Run on DGX Spark (GB10 sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//        -Xcompiler -Wall,-Wextra,-pthread \
//        tests/test_v11_entropy_k16.cu -o build/test_v11_entropy_k16 && ./build/test_v11_entropy_k16
//
// Host-Only Logic & Reference Verification (macOS / Linux without nvcc):
//   c++ -std=c++17 -O2 -Wall -Wextra -DCHONK_HOST_TEST_ONLY -x c++ \
//       tests/test_v11_entropy_k16.cu -o /tmp/test_v11_entropy_k16 && /tmp/test_v11_entropy_k16

#ifndef CHONK_HOST_TEST_ONLY
#include "kernels_moe_adaptive.cuh"
#include "kernels_misc.cuh"
#include "kernels_mxfp4.cuh"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef CHONK_HOST_TEST_ONLY
using namespace chonk::kernels;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err));                             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)
#else
// Host-only mirror of `compute_entropy_k` & `compute_entropy_layer_k_min` for macOS CI
inline int compute_entropy_k(float H_norm, int k_min, int k_max, float h_lo, float h_hi) {
    const int km = (k_min < 1) ? 1 : ((k_min > 16) ? 16 : k_min);
    const int kx = (k_max < km) ? km : ((k_max > 16) ? 16 : k_max);
    if (km >= kx) return km;
    if (h_hi <= h_lo) return (H_norm >= h_hi) ? kx : km;
    if (H_norm <= h_lo) return km;
    if (H_norm >= h_hi) return kx;
    const float frac = (H_norm - h_lo) / (h_hi - h_lo);
    const int delta = static_cast<int>(std::floor(frac * static_cast<float>(kx - km) + 0.5f));
    int kt = km + delta;
    if (kt < km) kt = km;
    if (kt > kx) kt = kx;
    return kt;
}

inline int compute_entropy_layer_k_min(
    int moe_slot, int base_k_min, int k_max, int edge_k_min = 6, int num_moe_layers = 28) {
    const int km = (base_k_min < 1) ? 1 : ((base_k_min > 16) ? 16 : base_k_min);
    const int kx = (k_max < km) ? km : ((k_max > 16) ? 16 : k_max);
    if (edge_k_min <= 0 || moe_slot < 0 || num_moe_layers < 8) return km;
    const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
    if (!is_edge) return km;
    int eff = (edge_k_min > km) ? edge_k_min : km;
    if (eff > kx) eff = kx;
    return eff;
}
#endif

namespace {

struct Rng {
    uint32_t s = 0x11C0FFEEu;
    uint32_t next_u32() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float uniform01() { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f; }
    float normal(float sd = 1.0f) {
        float acc = 0.0f;
        for (int i = 0; i < 6; ++i) acc += (uniform01() * 2.0f - 1.0f);
        return acc * (sd * 0.70710678f);
    }
};

uint32_t f32_to_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

void ref_entropy_k16(
    const std::vector<float>& logits,
    const std::vector<float>& biases,
    int T,
    int E,
    int k_stride,
    float routed_scale,
    int k_min,
    int k_max,
    float h_lo,
    float h_hi,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_w,
    std::vector<int32_t>& out_k_active,
    std::vector<float>& out_entropy) {

    out_ids.assign(static_cast<size_t>(T) * k_stride, -1);
    out_w.assign(static_cast<size_t>(T) * k_stride, 0.0f);
    out_k_active.assign(static_cast<size_t>(T), 0);
    out_entropy.assign(static_cast<size_t>(T), 0.0f);

    const int km = std::max(1, std::min(std::min(k_stride, E), k_min));
    const int kx = std::max(km, std::min(std::min(k_stride, E), k_max));

    for (int t = 0; t < T; ++t) {
        const float* row = logits.data() + static_cast<size_t>(t) * E;
        float rmax = -3.402823466e+38f;
        for (int e = 0; e < E; ++e) rmax = std::max(rmax, row[e]);

        double z = 0.0;
        double s = 0.0;
        for (int e = 0; e < E; ++e) {
            const double u = static_cast<double>(row[e]) - static_cast<double>(rmax);
            const double ev = std::exp(u);
            z += ev;
            s += u * ev;
        }
        float H_norm = 0.0f;
        if (E > 1 && z > 0.0) {
            double H_raw = std::log(z) - (s / z);
            if (H_raw < 0.0) H_raw = 0.0;
            H_norm = static_cast<float>(H_raw / std::log(static_cast<double>(E)));
            H_norm = std::max(0.0f, std::min(1.0f, H_norm));
        }

        const int k_t = compute_entropy_k(H_norm, km, kx, h_lo, h_hi);
        out_k_active[t] = k_t;
        out_entropy[t] = H_norm;

        std::vector<float> scores(static_cast<size_t>(E));
        std::vector<uint64_t> packed(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            const float sig = 1.0f / (1.0f + std::exp(-row[e]));
            const float bias = biases.empty() ? 0.0f : biases[static_cast<size_t>(e)];
            float key = sig + bias;
            if (std::isnan(key)) key = INFINITY;
            const uint32_t bits = f32_to_bits(key);
            const uint32_t ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            scores[static_cast<size_t>(e)] = sig;
            packed[static_cast<size_t>(e)] =
                (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(511 - e);
        }

        std::vector<int32_t> chosen_ids(static_cast<size_t>(k_t), -1);
        std::vector<float> chosen_s(static_cast<size_t>(k_t), 0.0f);
        for (int k = 0; k < k_t; ++k) {
            uint64_t best = 0ULL;
            for (int e = 0; e < E; ++e) {
                if (packed[static_cast<size_t>(e)] > best) best = packed[static_cast<size_t>(e)];
            }
            const int eid = 511 - static_cast<int>(best & 0xFFFFFFFFULL);
            chosen_ids[static_cast<size_t>(k)] = eid;
            chosen_s[static_cast<size_t>(k)] = scores[static_cast<size_t>(eid)];
            packed[static_cast<size_t>(eid)] = 0ULL;
        }

        float denom = 0.0f;
        for (int k = 0; k < k_t; ++k) denom += chosen_s[static_cast<size_t>(k)];
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (int k = 0; k < k_t; ++k) {
            out_ids[static_cast<size_t>(t) * k_stride + k] = chosen_ids[static_cast<size_t>(k)];
            out_w[static_cast<size_t>(t) * k_stride + k] = chosen_s[static_cast<size_t>(k)] * scale;
        }
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void run_host_logic_checks() {
    std::printf("[Host] Checking entropy -> k mapping and layer floor schedule...\n");
    require(compute_entropy_k(0.0f, 4, 16, 0.28f, 0.62f) == 4, "H=0 -> k_min=4");
    require(compute_entropy_k(0.28f, 4, 16, 0.28f, 0.62f) == 4, "H=h_lo -> k_min=4");
    require(compute_entropy_k(0.45f, 4, 16, 0.28f, 0.62f) == 10, "H=mid -> k=10");
    require(compute_entropy_k(0.62f, 4, 16, 0.28f, 0.62f) == 16, "H=h_hi -> k_max=16");
    require(compute_entropy_k(1.0f, 4, 16, 0.28f, 0.62f) == 16, "H=1 -> k_max=16");
    require(compute_entropy_k(0.10f, 10, 10, 0.28f, 0.62f) == 10, "k_min==k_max==10 -> 10");
    require(compute_entropy_k(0.95f, 10, 10, 0.28f, 0.62f) == 10, "k_min==k_max==10 -> 10");

    // Layer schedule: early 0..3 & late 24..27 keep k >= 6; interior 4..23 keep k >= 4
    for (int l = 0; l < 28; ++l) {
        const int eff = compute_entropy_layer_k_min(l, 4, 16, 6, 28);
        const bool is_edge = (l < 4 || l >= 24);
        require(eff == (is_edge ? 6 : 4), "layer edge floor mismatch");
        require(compute_entropy_layer_k_min(l, 10, 10, 6, 28) == 10, "k_min==k_max==10 unaffected by edge floor");
    }

    // Host reference sweep across all k in [4..16] and E in {128, 512}
    const float routed_scale = 3.16f;
    for (int E : {128, 512}) {
        std::vector<float> biases(static_cast<size_t>(E), 0.0f);
        Rng rng;
        for (int e = 0; e < E; ++e) biases[static_cast<size_t>(e)] = rng.normal(0.05f);

        // Construct temperatures spanning peaked (H~0) to flat (H~1)
        const int T = 16;
        std::vector<float> logits(static_cast<size_t>(T) * E, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float temp = (t == 0) ? 40.0f : (t == T - 1 ? 0.0f : 12.0f * std::pow(0.72f, static_cast<float>(t)));
            for (int e = 0; e < E; ++e) {
                logits[static_cast<size_t>(t) * E + e] = temp * ((e < 4) ? (2.0f - 0.1f * e) : -1.0f + 0.02f * (e % 7));
            }
        }
        std::vector<int32_t> ids, k_act;
        std::vector<float> w, ent;
        ref_entropy_k16(logits, biases, T, E, 16, routed_scale, 4, 16, 0.28f, 0.62f, ids, w, k_act, ent);

        require(k_act[0] == 4, "Host peaked logits must select k_min=4");
        require(k_act[T - 1] == 16, "Host flat logits must select k_max=16");
        for (int t = 0; t < T; ++t) {
            float sum_w = 0.0f;
            for (int k = 0; k < k_act[t]; ++k) {
                require(ids[static_cast<size_t>(t) * 16 + k] >= 0 && ids[static_cast<size_t>(t) * 16 + k] < E, "active expert in bounds");
                sum_w += w[static_cast<size_t>(t) * 16 + k];
            }
            for (int k = k_act[t]; k < 16; ++k) {
                require(ids[static_cast<size_t>(t) * 16 + k] == -1, "inactive slot must be -1");
                require(w[static_cast<size_t>(t) * 16 + k] == 0.0f, "inactive weight must be 0.0f");
            }
            require(std::fabs(sum_w - routed_scale) < 1e-5f, "sum of active weights must equal 3.16f");
        }
    }
    std::printf("[Host] PASS: All host reference & layer-schedule checks passed.\n");
}

#ifndef CHONK_HOST_TEST_ONLY
void run_gpu_tests() {
    constexpr float kRoutedScale = 3.16f;
    constexpr uint32_t kCanary = 0xDEADBEEFu;
    constexpr int kCanaryElems = 64;

    // -------------------------------------------------------------------------
    // Test 1: Exact parity when k_min == k_max == 10 vs moe_router_topk10_score_space_kernel
    // -------------------------------------------------------------------------
    {
        std::printf("[GPU Test 1] Exact parity (k_min == k_max == 10) vs standard top-10 router...\n");
        for (int E : {128, 512}) {
            const int T = 16;
            Rng rng;
            std::vector<float> h_logits(static_cast<size_t>(T) * E);
            std::vector<float> h_biases(static_cast<size_t>(E));
            for (float& v : h_logits) v = rng.normal(2.2f);
            for (float& b : h_biases) b = rng.normal(0.12f);

            float *d_logits = nullptr, *d_biases = nullptr;
            int32_t *d_ids_std = nullptr, *d_ids_ent = nullptr;
            float *d_w_std = nullptr, *d_w_ent = nullptr;
            CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_biases, h_biases.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ids_std, static_cast<size_t>(T) * 10 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_w_std,   static_cast<size_t>(T) * 10 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ids_ent, static_cast<size_t>(T) * 16 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_w_ent,   static_cast<size_t>(T) * 16 * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_biases, h_biases.data(), h_biases.size() * sizeof(float), cudaMemcpyHostToDevice));

            moe_router_topk10_score_space_kernel<<<T, 256>>>(
                d_logits, d_biases, d_ids_std, d_w_std, kRoutedScale, E, 10, T);
            CUDA_CHECK(launch_moe_route_entropy_k16(
                d_logits, d_biases, d_ids_ent, d_w_ent, kRoutedScale, E, 16, T,
                10, 10, 0.28f, 0.62f));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> h_ids_std(static_cast<size_t>(T) * 10);
            std::vector<float>   h_w_std(static_cast<size_t>(T) * 10);
            std::vector<int32_t> h_ids_ent(static_cast<size_t>(T) * 16);
            std::vector<float>   h_w_ent(static_cast<size_t>(T) * 16);
            CUDA_CHECK(cudaMemcpy(h_ids_std.data(), d_ids_std, h_ids_std.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_w_std.data(),   d_w_std,   h_w_std.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ids_ent.data(), d_ids_ent, h_ids_ent.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_w_ent.data(),   d_w_ent,   h_w_ent.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float max_diff = 0.0f;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < 10; ++k) {
                    const int32_t id_s = h_ids_std[static_cast<size_t>(t) * 10 + k];
                    const int32_t id_e = h_ids_ent[static_cast<size_t>(t) * 16 + k];
                    require(id_s == id_e, "k=10 parity expert ID mismatch");
                    const float diff = std::fabs(h_w_std[static_cast<size_t>(t) * 10 + k] -
                                                 h_w_ent[static_cast<size_t>(t) * 16 + k]);
                    if (diff > max_diff) max_diff = diff;
                }
                for (int k = 10; k < 16; ++k) {
                    require(h_ids_ent[static_cast<size_t>(t) * 16 + k] == -1, "tail slot id != -1");
                    require(h_w_ent[static_cast<size_t>(t) * 16 + k] == 0.0f, "tail slot w != 0");
                }
            }
            std::printf("  E=%d: max_diff=%.3e (threshold < 1e-5) -> PASS\n", E, max_diff);
            require(max_diff < 1e-5f, "k=10 parity max_diff >= 1e-5");

            cudaFree(d_logits); cudaFree(d_biases);
            cudaFree(d_ids_std); cudaFree(d_w_std);
            cudaFree(d_ids_ent); cudaFree(d_w_ent);
        }
    }

    // -------------------------------------------------------------------------
    // Test 2 & 3: Low-entropy peaked -> k_min=4, High-entropy flat -> k_max=16,
    //             and exact weight sum == 3.16f across ALL k in [4..16]!
    // -------------------------------------------------------------------------
    {
        std::printf("[GPU Test 2 & 3] Peaked (k=4), Flat (k=16), and exact 3.16f sum across all k in [4..16]...\n");
        const int E = 512;
        const int T = 13; // sweep fixed k = 4..16 plus peaked/flat check
        Rng rng;
        std::vector<float> h_biases(E);
        for (float& b : h_biases) b = rng.normal(0.05f);

        float *d_logits = nullptr, *d_biases = nullptr, *d_w = nullptr, *d_ent = nullptr;
        int32_t *d_ids = nullptr, *d_kact = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(T) * E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_biases, E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(T) * 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(T) * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kact, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ent, T * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_biases, h_biases.data(), E * sizeof(float), cudaMemcpyHostToDevice));

        // 2a: Peaked vs Flat logits with k_min=4, k_max=16
        std::vector<float> h_logits(static_cast<size_t>(T) * E, 0.0f);
        // Token 0: sharply peaked -> H ~ 0 -> k_t = 4
        for (int e = 0; e < E; ++e) h_logits[e] = (e == 7) ? 35.0f : -10.0f;
        // Token 1: completely flat -> H = 1.0 -> k_t = 16
        for (int e = 0; e < E; ++e) h_logits[E + e] = 0.5f;
        // Tokens 2..12: graded temperature sweep
        for (int t = 2; t < T; ++t) {
            const float scale = 14.0f * std::pow(0.70f, static_cast<float>(t - 2));
            for (int e = 0; e < E; ++e) {
                h_logits[static_cast<size_t>(t) * E + e] = scale * rng.normal(1.0f);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(launch_moe_route_entropy_k16(
            d_logits, d_biases, d_ids, d_w, kRoutedScale, E, 16, T,
            4, 16, 0.28f, 0.62f, d_kact, d_ent));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_ids(static_cast<size_t>(T) * 16), h_kact(T);
        std::vector<float>   h_w(static_cast<size_t>(T) * 16), h_ent(T);
        CUDA_CHECK(cudaMemcpy(h_ids.data(),  d_ids,  h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_w.data(),    d_w,    h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_kact.data(), d_kact, h_kact.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ent.data(),  d_ent,  h_ent.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::printf("  Peaked tok0: H=%.4f k=%d | Flat tok1: H=%.4f k=%d\n",
                    h_ent[0], h_kact[0], h_ent[1], h_kact[1]);
        require(h_kact[0] == 4, "Peaked logits must select k_min=4");
        require(h_kact[1] == 16, "Flat logits must select k_max=16");
        require(h_ent[0] < 0.05f, "Peaked entropy must be near 0");
        require(h_ent[1] > 0.99f, "Flat entropy must be near 1");

        // Compare GPU output against exact CPU reference
        std::vector<int32_t> ref_ids, ref_kact;
        std::vector<float>   ref_w, ref_ent;
        ref_entropy_k16(h_logits, h_biases, T, E, 16, kRoutedScale, 4, 16, 0.28f, 0.62f,
                        ref_ids, ref_w, ref_kact, ref_ent);
        for (int t = 0; t < T; ++t) {
            require(h_kact[t] == ref_kact[t], "GPU vs CPU k_active mismatch");
            require(std::fabs(h_ent[t] - ref_ent[t]) < 1e-4f, "GPU vs CPU entropy mismatch");
            float sum_w = 0.0f;
            for (int k = 0; k < h_kact[t]; ++k) {
                require(h_ids[static_cast<size_t>(t) * 16 + k] == ref_ids[static_cast<size_t>(t) * 16 + k], "GPU vs CPU expert id mismatch");
                sum_w += h_w[static_cast<size_t>(t) * 16 + k];
            }
            for (int k = h_kact[t]; k < 16; ++k) {
                require(h_ids[static_cast<size_t>(t) * 16 + k] == -1, "inactive slot must be -1");
                require(h_w[static_cast<size_t>(t) * 16 + k] == 0.0f, "inactive weight must be 0.0f");
            }
            require(std::fabs(sum_w - kRoutedScale) < 1e-5f, "sum(w) != 3.16f");
        }

        // 2b: Explicit sweep of EVERY exact k in [4..16] verifying sum(w) == 3.16f within 1e-5
        for (int k_fix = 4; k_fix <= 16; ++k_fix) {
            CUDA_CHECK(launch_moe_route_entropy_k16(
                d_logits, d_biases, d_ids, d_w, kRoutedScale, E, 16, 4,
                k_fix, k_fix, 0.28f, 0.62f, d_kact, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_ids.data(),  d_ids,  4 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_w.data(),    d_w,    4 * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_kact.data(), d_kact, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < 4; ++t) {
                require(h_kact[t] == k_fix, "fixed k_fix mismatch");
                float sum_w = 0.0f;
                for (int k = 0; k < k_fix; ++k) {
                    require(h_ids[t * 16 + k] >= 0 && h_ids[t * 16 + k] < E, "expert out of range");
                    sum_w += h_w[t * 16 + k];
                }
                for (int k = k_fix; k < 16; ++k) {
                    require(h_ids[t * 16 + k] == -1 && h_w[t * 16 + k] == 0.0f, "sentinel mismatch");
                }
                require(std::fabs(sum_w - kRoutedScale) < 1e-5f, "fixed k sum(w) != 3.16f");
            }
        }
        std::printf("  All k in [4..16] weight sum == 3.16f (err < 1e-5) -> PASS\n");

        cudaFree(d_logits); cudaFree(d_biases);
        cudaFree(d_ids); cudaFree(d_w); cudaFree(d_kact); cudaFree(d_ent);
    }

    // -------------------------------------------------------------------------
    // Test 4: Zero out-of-bounds accesses across M = 1, 4, 8, 16 (router + dedup builders!)
    //         Uses guard canaries before & after every device output buffer!
    // -------------------------------------------------------------------------
    {
        std::printf("[GPU Test 4] Canary OOB & dedup builder stress test across M = 1, 4, 8, 16...\n");
        const int E = 512;
        std::vector<float> h_biases(E, 0.0f);
        float* d_biases = nullptr;
        CUDA_CHECK(cudaMalloc(&d_biases, E * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_biases, h_biases.data(), E * sizeof(float), cudaMemcpyHostToDevice));

        for (int M : {1, 4, 5, 7, 8, 12, 16}) {
            const int k_stride_test = (M == 5 || M == 7 || M == 12) ? 14 : 16;
            const int k_min_test    = (M == 5 || M == 7 || M == 12) ? 5 : 4;
            // Craft worst-case disjoint flat logits per token so U reaches M * k_stride_test (up to 256)!
            std::vector<float> h_logits(static_cast<size_t>(M) * E, -2.0f);
            for (int t = 0; t < M; ++t) {
                for (int e = 0; e < E; ++e) {
                    h_logits[static_cast<size_t>(t) * E + e] =
                        0.001f * ((e >= t * k_stride_test && e < t * k_stride_test + k_stride_test) ? 1.0f : 0.0f);
                }
            }

            float* d_logits = nullptr;
            CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

            const size_t ids_len = static_cast<size_t>(M) * k_stride_test;
            std::vector<uint32_t> h_ids_buf(ids_len + 2 * kCanaryElems, kCanary);
            std::vector<uint32_t> h_w_buf(ids_len + 2 * kCanaryElems, kCanary);
            uint32_t *d_ids_raw = nullptr, *d_w_raw = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids_raw, h_ids_buf.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_w_raw,   h_w_buf.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_ids_raw, h_ids_buf.data(), h_ids_buf.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_w_raw,   h_w_buf.data(),   h_w_buf.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            int32_t* d_ids = reinterpret_cast<int32_t*>(d_ids_raw + kCanaryElems);
            float*   d_w   = reinterpret_cast<float*>(d_w_raw + kCanaryElems);

            CUDA_CHECK(launch_moe_route_entropy_k16(
                d_logits, d_biases, d_ids, d_w, kRoutedScale, E, k_stride_test, M,
                k_min_test, k_stride_test, 0.28f, 0.62f));
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(h_ids_buf.data(), d_ids_raw, h_ids_buf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_w_buf.data(),   d_w_raw,   h_w_buf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int c = 0; c < kCanaryElems; ++c) {
                require(h_ids_buf[c] == kCanary && h_ids_buf[kCanaryElems + ids_len + c] == kCanary, "d_ids canary clobbered!");
                require(h_w_buf[c]   == kCanary && h_w_buf[kCanaryElems + ids_len + c]   == kCanary, "d_w canary clobbered!");
            }

            // Also test build_moe_dedup_kernel<MAX_M> (for M<=8) and build_moe_dedup_m16_kernel (for all M) with k_stride!
            int32_t *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
            uint8_t *d_u_mask = nullptr;
            float   *d_u_rws = nullptr;
            CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_exp, 512 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_mask, 256 * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_u_cnt, 512 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_toks, 512 * 16 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_slots, 512 * 16 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_rws, 512 * 16 * sizeof(float)));

            int32_t h_U = 0;
            if (M == 4) {
                build_moe_dedup_kernel<4><<<1, 32>>>(
                    d_ids, d_w, d_num_u, d_u_exp, d_u_mask, d_u_slots, d_u_rws, M, k_stride_test);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&h_U, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(h_U == M * k_stride_test, "M=4 disjoint mask dedup U mismatch");
            } else if (M == 5) {
                build_moe_dedup_kernel<5><<<1, 32>>>(
                    d_ids, d_w, d_num_u, d_u_exp, d_u_mask, d_u_slots, d_u_rws, M, k_stride_test);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&h_U, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(h_U == M * k_stride_test, "M=5 disjoint k=14 mask dedup U != 70");
            } else if (M == 7 || M == 8) {
                build_moe_dedup_kernel<8><<<1, 32>>>(
                    d_ids, d_w, d_num_u, d_u_exp, d_u_mask, d_u_slots, d_u_rws, M, k_stride_test);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&h_U, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));
                require(h_U == M * k_stride_test, "M=7/8 disjoint mask dedup U mismatch");
            }

            build_moe_dedup_m16_kernel<<<1, 32>>>(
                d_ids, d_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, M, 16, k_stride_test);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&h_U, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));
            require(h_U == M * k_stride_test, "list dedup U != M * k_stride_test");

            // Verify every emitted slot is in [0, M*k_stride) and weight sum per token == 3.16f
            std::vector<int32_t> h_cnt(static_cast<size_t>(h_U));
            std::vector<int32_t> h_toks(static_cast<size_t>(h_U) * 16);
            std::vector<int32_t> h_slots(static_cast<size_t>(h_U) * 16);
            std::vector<float>   h_rws(static_cast<size_t>(h_U) * 16);
            CUDA_CHECK(cudaMemcpy(h_cnt.data(),   d_u_cnt,   h_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_toks.data(),  d_u_toks,  h_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_slots.data(), d_u_slots, h_slots.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rws.data(),   d_u_rws,   h_rws.size() * sizeof(float), cudaMemcpyDeviceToHost));

            std::vector<float> tok_w_sum(static_cast<size_t>(M), 0.0f);
            for (int u = 0; u < h_U; ++u) {
                require(h_cnt[static_cast<size_t>(u)] >= 1 && h_cnt[static_cast<size_t>(u)] <= M, "dedup cnt out of range");
                for (int c = 0; c < h_cnt[static_cast<size_t>(u)]; ++c) {
                    const int tok = h_toks[static_cast<size_t>(u) * 16 + c];
                    const int sl  = h_slots[static_cast<size_t>(u) * 16 + c];
                    require(tok >= 0 && tok < M, "dedup tok OOB");
                    require(sl >= tok * k_stride_test && sl < (tok + 1) * k_stride_test, "dedup slot OOB");
                    tok_w_sum[static_cast<size_t>(tok)] += h_rws[static_cast<size_t>(u) * 16 + c];
                }
            }
            for (int t = 0; t < M; ++t) {
                require(std::fabs(tok_w_sum[static_cast<size_t>(t)] - kRoutedScale) < 1e-5f, "dedup token weight sum != 3.16f");
            }
            std::printf("  M=%2d (k_stride=%2d): U=%3d (0 canary clobbers, all slots in bounds, sum(w)==3.16f) -> PASS\n",
                        M, k_stride_test, h_U);

            cudaFree(d_num_u); cudaFree(d_u_exp); cudaFree(d_u_mask);
            cudaFree(d_u_cnt); cudaFree(d_u_toks); cudaFree(d_u_slots); cudaFree(d_u_rws);
            cudaFree(d_ids_raw); cudaFree(d_w_raw); cudaFree(d_logits);
        }
        cudaFree(d_biases);
    }
}
#endif

} // namespace

int main() {
    run_host_logic_checks();
#ifndef CHONK_HOST_TEST_ONLY
    run_gpu_tests();
#endif
    std::printf("ALL V11 ENTROPY-K16 TESTS PASSED!\n");
    return 0;
}
