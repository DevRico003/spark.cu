// Standalone CUDA Unit Test for V12 PA-MoE-Spec:
// Survival-Weighted Prefix-Anchored Expert Budgeting + Zero-Drift Acceptance Guard
//
// Full GPU Build & Run on DGX Spark (GB10 sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//        -Xcompiler -Wall,-Wextra,-pthread \
//        tests/test_v12_pa_moe_spec.cu -o build/test_v12_pa_moe_spec && ./build/test_v12_pa_moe_spec
//
// Host-Only Reference Verification (macOS / Linux without nvcc):
//   clang++ -std=c++17 -O2 -Wall -Wextra -DCHONK_HOST_TEST_ONLY -x c++ \
//           tests/test_v12_pa_moe_spec.cu -o /tmp/test_v12_pa_moe_spec && /tmp/test_v12_pa_moe_spec

#ifndef CHONK_HOST_TEST_ONLY
#include "kernels_moe_adaptive.cuh"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cassert>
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
inline int compute_pa_spec_e_budget(
    int moe_slot, int edge_budget = 64, int interior_budget = 44, int num_moe_layers = 28) {
    if (moe_slot < 0 || num_moe_layers < 8) return 0;
    const bool is_edge = (moe_slot <= 4) || (moe_slot >= num_moe_layers - 4);
    return is_edge ? edge_budget : interior_budget;
}
#endif

namespace {

struct Rng {
    uint32_t s = 0xDEADBEEFu;
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float u01() { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f; }
};

static uint32_t f32_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

struct DedupTable {
    int32_t U = 0;
    std::vector<int32_t> u_exp;
    std::vector<int32_t> u_cnt;
    std::vector<int32_t> u_toks;
    std::vector<int32_t> u_slots;
    std::vector<float>   u_rws;
};

// Generate synthetic sorted top-10 routing tables [M, 10] with Zipfian expert overlap
static void make_synthetic_routing(
    Rng& rng, int M, int E, float routed_scale,
    std::vector<int32_t>& topk_ids, std::vector<float>& topk_w) {

    topk_ids.assign(static_cast<size_t>(M) * 10, -1);
    topk_w.assign(static_cast<size_t>(M) * 10, 0.0f);

    for (int t = 0; t < M; ++t) {
        std::vector<uint8_t> used(static_cast<size_t>(E), 0);
        int ids[10];
        float vals[10];
        float sum = 0.0f;
        for (int r = 0; r < 10; ++r) {
            int e = 0;
            for (int tries = 0; tries < 64; ++tries) {
                // Mix hot shared experts [0..39] with diverse tail experts [0..E-1]
                e = (rng.u01() < 0.30f)
                        ? static_cast<int>(rng.next_u32() % static_cast<uint32_t>(std::min(40, E)))
                        : static_cast<int>(rng.next_u32() % static_cast<uint32_t>(E));
                if (!used[static_cast<size_t>(e)]) break;
            }
            while (used[static_cast<size_t>(e)]) e = (e + 1) % E;
            used[static_cast<size_t>(e)] = 1;
            ids[r] = e;
            vals[r] = std::exp(-0.22f * static_cast<float>(r)) * (0.7f + 0.6f * rng.u01());
            sum += vals[r];
        }
        // Sort descending by weight
        for (int i = 1; i < 10; ++i) {
            int kid = ids[i];
            float kv = vals[i];
            int j = i - 1;
            while (j >= 0 && vals[j] < kv) {
                ids[j + 1] = ids[j];
                vals[j + 1] = vals[j];
                --j;
            }
            ids[j + 1] = kid;
            vals[j + 1] = kv;
        }
        for (int r = 0; r < 10; ++r) {
            topk_ids[static_cast<size_t>(t) * 10 + r] = ids[r];
            topk_w[static_cast<size_t>(t) * 10 + r] = vals[r] * (routed_scale / sum);
        }
    }
}

// Exact host reference for `compute_dflash_survival_kernel`
static void ref_compute_dflash_survival(
    const std::vector<float>& probs_top32, int M, std::vector<float>& surv_out) {
    surv_out.assign(static_cast<size_t>(M), 0.0f);
    if (M <= 0) return;
    surv_out[0] = 1.0f;
    float surv = 1.0f;
    for (int t = 1; t < M; ++t) {
        float mx = 0.0f;
        for (int k = 0; k < 32; ++k) {
            float p = probs_top32[static_cast<size_t>(t - 1) * 32 + k];
            if (!std::isfinite(p) || p < 0.0f) p = 0.0f;
            if (p > 1.0f) p = 1.0f;
            if (p > mx) mx = p;
        }
        surv *= mx;
        surv_out[static_cast<size_t>(t)] = surv;
    }
}

// Exact host reference for `build_moe_dedup_union_m16_pa_spec_kernel` (PA-Spec path)
static DedupTable ref_pa_spec_dedup(
    const std::vector<int32_t>& topk_ids,
    const std::vector<float>& topk_w,
    int M, int E, int k_min, int max_cnt_stride, bool renorm,
    const std::vector<float>& survival,
    int e_budget, float surv_gamma,
    std::vector<float>* drift_accum, int num_moe_layers = 28) {

    DedupTable out;
    out.u_exp.assign(512, 0);
    out.u_cnt.assign(512, 0);
    out.u_toks.assign(static_cast<size_t>(512) * max_cnt_stride, 0);
    out.u_slots.assign(static_cast<size_t>(512) * max_cnt_stride, 0);
    out.u_rws.assign(static_cast<size_t>(512) * max_cnt_stride, 0.0f);

    const int km = std::max(1, std::min(10, k_min));
    std::vector<uint8_t> kept(static_cast<size_t>(E), 0);
    std::vector<uint8_t> cand(static_cast<size_t>(E), 0);
    std::vector<float> phi(static_cast<size_t>(E), 0.0f);
    std::vector<float> sum_orig(static_cast<size_t>(M), 0.0f);
    std::vector<float> surv_pow(static_cast<size_t>(M), 1.0f);

    for (int t = 0; t < M; ++t) {
        float s = 0.0f;
        for (int r = 0; r < 10; ++r) {
            int e = topk_ids[static_cast<size_t>(t) * 10 + r];
            if (e >= 0 && e < E) {
                s += topk_w[static_cast<size_t>(t) * 10 + r];
                cand[static_cast<size_t>(e)] = 1;
            }
        }
        sum_orig[static_cast<size_t>(t)] = s;
        float sw = 1.0f;
        if (t > 0) {
            float sr = survival[static_cast<size_t>(t)];
            if (!std::isfinite(sr) || sr < 0.0f) sr = 0.0f;
            if (sr > 1.0f) sr = 1.0f;
            if (sr <= 0.0f) sw = 0.0f;
            else if (surv_gamma == 1.0f) sw = sr;
            else if (surv_gamma == 0.0f) sw = 1.0f;
            else sw = std::pow(sr, surv_gamma);
        }
        surv_pow[static_cast<size_t>(t)] = sw;
    }

    for (int t = 0; t < M; ++t) {
        if (surv_pow[static_cast<size_t>(t)] > 0.0f && sum_orig[static_cast<size_t>(t)] > 0.0f) {
            for (int r = 0; r < 10; ++r) {
                int e = topk_ids[static_cast<size_t>(t) * 10 + r];
                if (e >= 0 && e < E) {
                    float tw = topk_w[static_cast<size_t>(t) * 10 + r] / sum_orig[static_cast<size_t>(t)];
                    phi[static_cast<size_t>(e)] += surv_pow[static_cast<size_t>(t)] * tw;
                }
            }
        }
    }

    // Pass 1: Protected prefix anchor
    int core_cnt = 0;
    for (int r = 0; r < 10; ++r) {
        int e = topk_ids[static_cast<size_t>(r)];
        if (e >= 0 && e < E && !kept[static_cast<size_t>(e)]) {
            kept[static_cast<size_t>(e)] = 1;
            ++core_cnt;
        }
    }
    const bool cap_enabled = (e_budget > 0);
    const int eff_budget = cap_enabled ? std::max(e_budget, core_cnt) : E;

    const int prefix_end = std::min(M, 3);
    for (int t = 1; t < prefix_end; ++t) {
        for (int r = 0; r < km; ++r) {
            int e = topk_ids[static_cast<size_t>(t) * 10 + r];
            if (e >= 0 && e < E && !kept[static_cast<size_t>(e)]) {
                if (!cap_enabled || core_cnt < eff_budget) {
                    kept[static_cast<size_t>(e)] = 1;
                    ++core_cnt;
                }
            }
        }
    }

    // Pass 2: Survival-weighted submodular budget
    std::vector<int> cands;
    for (int e = 0; e < E; ++e) {
        if (cand[static_cast<size_t>(e)] && !kept[static_cast<size_t>(e)]) {
            cands.push_back(e);
        }
    }
    const int slots_left = eff_budget - core_cnt;
    if (!cap_enabled || static_cast<int>(cands.size()) <= slots_left) {
        for (int e : cands) kept[static_cast<size_t>(e)] = 1;
    } else if (slots_left > 0) {
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            if (phi[static_cast<size_t>(a)] != phi[static_cast<size_t>(b)]) {
                return phi[static_cast<size_t>(a)] > phi[static_cast<size_t>(b)];
            }
            return a < b;
        });
        for (int i = 0; i < slots_left; ++i) {
            kept[static_cast<size_t>(cands[static_cast<size_t>(i)])] = 1;
        }
    }

    // Pass 3 & 4: Free union reuse + renorm + drift + compact dedup emit
    std::vector<int> exp_to_u(static_cast<size_t>(E), -1);
    int U = 0;
    for (int t = 0; t < M; ++t) {
        uint16_t orig_bits = 0u;
        uint16_t keep_bits = 0u;
        float sum_kept = 0.0f;
        for (int r = 0; r < 10; ++r) {
            int e = topk_ids[static_cast<size_t>(t) * 10 + r];
            if (e >= 0 && e < E) {
                orig_bits |= static_cast<uint16_t>(1u << r);
                if (kept[static_cast<size_t>(e)]) {
                    keep_bits |= static_cast<uint16_t>(1u << r);
                    sum_kept += topk_w[static_cast<size_t>(t) * 10 + r];
                }
            }
        }
        const float renorm_scale = (!renorm || keep_bits == orig_bits)
            ? 1.0f
            : ((sum_kept > 0.0f) ? (sum_orig[static_cast<size_t>(t)] / sum_kept) : 1.0f);

        if (drift_accum != nullptr && t < 16 && num_moe_layers > 0) {
            float drift = 0.0f;
            if (sum_orig[static_cast<size_t>(t)] > 0.0f && keep_bits != orig_bits) {
                drift = 1.0f - (sum_kept / sum_orig[static_cast<size_t>(t)]);
                drift = std::max(0.0f, std::min(1.0f, drift));
            }
            (*drift_accum)[static_cast<size_t>(t)] += drift / static_cast<float>(num_moe_layers);
        }

        for (int r = 0; r < 10; ++r) {
            if (((keep_bits >> r) & 1u) == 0u) continue;
            const int s = t * 10 + r;
            const int e = topk_ids[static_cast<size_t>(s)];
            int u = exp_to_u[static_cast<size_t>(e)];
            if (u < 0) {
                u = U++;
                exp_to_u[static_cast<size_t>(e)] = u;
                out.u_exp[static_cast<size_t>(u)] = e;
                out.u_cnt[static_cast<size_t>(u)] = 0;
            }
            const int c = out.u_cnt[static_cast<size_t>(u)];
            if (c < max_cnt_stride) {
                out.u_toks[static_cast<size_t>(u) * max_cnt_stride + c] = t;
                out.u_slots[static_cast<size_t>(u) * max_cnt_stride + c] = s;
                out.u_rws[static_cast<size_t>(u) * max_cnt_stride + c] =
                    topk_w[static_cast<size_t>(s)] * renorm_scale;
                out.u_cnt[static_cast<size_t>(u)] = c + 1;
            }
        }
    }
    out.U = U;
    return out;
}

static void verify_dedup_invariants(
    const DedupTable& dt,
    const std::vector<int32_t>& topk_ids,
    const std::vector<float>& topk_w,
    int M, int max_cnt_stride, int e_budget, bool renorm) {

    // (c) Unique experts <= e_budget (when e_budget >= 10)
    if (e_budget >= 10) {
        assert(dt.U <= e_budget);
    }

    // Reconstruct per-token kept experts and weight sums from compact dedup table
    std::vector<int> tok_kept_cnt(static_cast<size_t>(M), 0);
    std::vector<float> tok_w_sum(static_cast<size_t>(M), 0.0f);
    std::vector<uint16_t> tok_kept_mask(static_cast<size_t>(M), 0u);

    for (int u = 0; u < dt.U; ++u) {
        const int e = dt.u_exp[static_cast<size_t>(u)];
        const int cnt = dt.u_cnt[static_cast<size_t>(u)];
        assert(cnt >= 1 && cnt <= max_cnt_stride);
        for (int c = 0; c < cnt; ++c) {
            const int t = dt.u_toks[static_cast<size_t>(u) * max_cnt_stride + c];
            const int s = dt.u_slots[static_cast<size_t>(u) * max_cnt_stride + c];
            const float rw = dt.u_rws[static_cast<size_t>(u) * max_cnt_stride + c];
            assert(t >= 0 && t < M);
            assert(s / 10 == t);
            assert(topk_ids[static_cast<size_t>(s)] == e);
            const int r = s % 10;
            tok_kept_cnt[static_cast<size_t>(t)]++;
            tok_w_sum[static_cast<size_t>(t)] += rw;
            tok_kept_mask[static_cast<size_t>(t)] |= static_cast<uint16_t>(1u << r);

            // (b) t=0 MUST have exact 0-ULP unperturbed weights!
            if (t == 0) {
                assert(f32_bits(rw) == f32_bits(topk_w[static_cast<size_t>(s)]));
            }
        }
    }

    // (b) Anchor token t=0 ALWAYS retains exact 10/10 experts!
    assert(tok_kept_cnt[0] == 10);
    assert(tok_kept_mask[0] == 0x3FFu);

    // (d) Exact weight-sum renormalization for every token retaining >= 1 expert
    if (renorm) {
        for (int t = 0; t < M; ++t) {
            if (tok_kept_cnt[static_cast<size_t>(t)] == 0) continue;
            float sum_orig = 0.0f;
            for (int r = 0; r < 10; ++r) {
                sum_orig += topk_w[static_cast<size_t>(t) * 10 + r];
            }
            const float diff = std::fabs(tok_w_sum[static_cast<size_t>(t)] - sum_orig);
            assert(diff < 1e-4f);
        }
    }
}

#ifndef CHONK_HOST_TEST_ONLY
static void compare_dedup_exact(const DedupTable& a, const DedupTable& b, int max_cnt_stride, bool bitwise_w) {
    assert(a.U == b.U);
    for (int u = 0; u < a.U; ++u) {
        assert(a.u_exp[static_cast<size_t>(u)] == b.u_exp[static_cast<size_t>(u)]);
        assert(a.u_cnt[static_cast<size_t>(u)] == b.u_cnt[static_cast<size_t>(u)]);
        const int cnt = a.u_cnt[static_cast<size_t>(u)];
        for (int c = 0; c < cnt; ++c) {
            const size_t idx = static_cast<size_t>(u) * max_cnt_stride + c;
            assert(a.u_toks[idx] == b.u_toks[idx]);
            assert(a.u_slots[idx] == b.u_slots[idx]);
            if (bitwise_w) {
                assert(f32_bits(a.u_rws[idx]) == f32_bits(b.u_rws[idx]));
            } else {
                assert(std::fabs(a.u_rws[idx] - b.u_rws[idx]) < 1e-5f);
            }
        }
    }
}
#endif

} // namespace

int main() {
    Rng rng;
    const int E = 512;
    const float routed_scale = 3.16f;

    // 0. Layer-wise e_budget helper verification
    {
        for (int l = 0; l < 28; ++l) {
            const int b = compute_pa_spec_e_budget(l, 64, 44, 28);
            const bool is_edge = (l <= 4 || l >= 24);
            assert(b == (is_edge ? 64 : 44));
        }
        assert(compute_pa_spec_e_budget(-1, 64, 44, 28) == 0);
    }

#ifndef CHONK_HOST_TEST_ONLY
    // Allocate GPU test buffers
    constexpr int kMaxM = 32;
    constexpr int kMaxStride = 64;
    int32_t* d_topk_ids = nullptr;
    float*   d_topk_w = nullptr;
    int32_t* d_num_u_a = nullptr;
    int32_t* d_u_exp_a = nullptr;
    int32_t* d_u_cnt_a = nullptr;
    int32_t* d_u_toks_a = nullptr;
    int32_t* d_u_slots_a = nullptr;
    float*   d_u_rws_a = nullptr;

    int32_t* d_num_u_b = nullptr;
    int32_t* d_u_exp_b = nullptr;
    int32_t* d_u_cnt_b = nullptr;
    int32_t* d_u_toks_b = nullptr;
    int32_t* d_u_slots_b = nullptr;
    float*   d_u_rws_b = nullptr;

    float*   d_probs_top32 = nullptr;
    float*   d_survival = nullptr;
    float*   d_drift = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk_ids, kMaxM * 10 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w, kMaxM * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u_a, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp_a, 512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt_a, 512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks_a, 512 * kMaxStride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots_a, 512 * kMaxStride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws_a, 512 * kMaxStride * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_num_u_b, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp_b, 512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt_b, 512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks_b, 512 * kMaxStride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots_b, 512 * kMaxStride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws_b, 512 * kMaxStride * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_probs_top32, kMaxM * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_survival, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_drift, 16 * sizeof(float)));

    auto download_table = [](int32_t* d_nu, int32_t* d_exp, int32_t* d_cnt,
                             int32_t* d_toks, int32_t* d_slots, float* d_rws,
                             int stride) -> DedupTable {
        DedupTable dt;
        CUDA_CHECK(cudaMemcpy(&dt.U, d_nu, sizeof(int32_t), cudaMemcpyDeviceToHost));
        dt.u_exp.resize(512);
        dt.u_cnt.resize(512);
        dt.u_toks.resize(static_cast<size_t>(512) * stride);
        dt.u_slots.resize(static_cast<size_t>(512) * stride);
        dt.u_rws.resize(static_cast<size_t>(512) * stride);
        CUDA_CHECK(cudaMemcpy(dt.u_exp.data(), d_exp, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dt.u_cnt.data(), d_cnt, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dt.u_toks.data(), d_toks, static_cast<size_t>(512) * stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dt.u_slots.data(), d_slots, static_cast<size_t>(512) * stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dt.u_rws.data(), d_rws, static_cast<size_t>(512) * stride * sizeof(float), cudaMemcpyDeviceToHost));
        return dt;
    };

    // =========================================================================
    // Test (a): d_token_survival == nullptr matches build_moe_dedup_union_m16_kernel BIT-FOR-BIT!
    // =========================================================================
    {
        struct Cfg { int M; int stride; int k_min; float tail; float mass; float ratio; bool renorm; };
        const Cfg cfgs[] = {
            {16, 16, 6, 0.075f, 0.0f,  0.0f,  true},
            {16, 16, 6, 0.075f, 0.85f, 0.0f,  true},
            {16, 16, 5, 0.050f, 0.90f, 0.20f, true},
            {16, 16, 6, 0.075f, 0.0f,  0.0f,  false},
            {8,  16, 6, 0.075f, 0.0f,  0.15f, true},
            {32, 64, 6, 0.075f, 0.88f, 0.0f,  true},
        };
        for (const auto& c : cfgs) {
            std::vector<int32_t> h_ids;
            std::vector<float> h_w;
            make_synthetic_routing(rng, c.M, E, routed_scale, h_ids, h_w);
            CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_topk_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

            build_moe_dedup_union_m16_kernel<<<1, 32>>>(
                d_topk_ids, d_topk_w,
                d_num_u_a, d_u_exp_a, d_u_cnt_a, d_u_toks_a, d_u_slots_a, d_u_rws_a,
                c.M, c.k_min, c.tail, c.mass, c.stride, c.ratio, c.renorm);
            CUDA_CHECK(launch_moe_dedup_union_m16_pa_spec(
                d_topk_ids, d_topk_w,
                d_num_u_b, d_u_exp_b, d_u_cnt_b, d_u_toks_b, d_u_slots_b, d_u_rws_b,
                c.M, E, c.k_min, c.tail, c.mass, c.stride, c.ratio, c.renorm,
                /*d_token_survival=*/nullptr, /*e_budget=*/44, /*surv_gamma=*/0.75f,
                /*d_token_drift_accum=*/nullptr, 28, 0));
            CUDA_CHECK(cudaDeviceSynchronize());

            DedupTable ref_t = download_table(d_num_u_a, d_u_exp_a, d_u_cnt_a, d_u_toks_a, d_u_slots_a, d_u_rws_a, c.stride);
            DedupTable got_t = download_table(d_num_u_b, d_u_exp_b, d_u_cnt_b, d_u_toks_b, d_u_slots_b, d_u_rws_b, c.stride);
            compare_dedup_exact(ref_t, got_t, c.stride, /*bitwise_w=*/true);
        }
        std::puts("  [PASS] (a) d_token_survival == nullptr matches build_moe_dedup_union_m16_kernel BIT-FOR-BIT");
    }

    // =========================================================================
    // Test (f): compute_dflash_survival_kernel (sorted, unsorted, edge probs)
    // =========================================================================
    {
        const int M = 16;
        std::vector<float> h_probs(static_cast<size_t>(M - 1) * 32, 0.0f);
        for (int p = 0; p < M - 1; ++p) {
            const float top1 = 0.65f + 0.30f * rng.u01();
            const int peak_k = static_cast<int>(rng.next_u32() % 32u); // unsorted peak slot!
            for (int k = 0; k < 32; ++k) {
                h_probs[static_cast<size_t>(p) * 32 + k] = (k == peak_k) ? top1 : ((1.0f - top1) / 31.0f);
            }
        }
        std::vector<float> ref_surv;
        ref_compute_dflash_survival(h_probs, M, ref_surv);

        CUDA_CHECK(cudaMemcpy(d_probs_top32, h_probs.data(), h_probs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(launch_compute_dflash_survival(d_probs_top32, M, d_survival, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_surv(static_cast<size_t>(M), -1.0f);
        CUDA_CHECK(cudaMemcpy(got_surv.data(), d_survival, static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost));
        assert(got_surv[0] == 1.0f);
        for (int t = 0; t < M; ++t) {
            assert(std::fabs(got_surv[static_cast<size_t>(t)] - ref_surv[static_cast<size_t>(t)]) < 1e-6f);
            if (t > 0) assert(got_surv[static_cast<size_t>(t)] <= got_surv[static_cast<size_t>(t - 1)] + 1e-7f);
        }
        std::puts("  [PASS] (f) compute_dflash_survival_kernel exact parity (S_0=1.0, monotone product)");
    }

    // =========================================================================
    // Tests (b), (c), (d), (e): PA-MoE-Spec GPU vs CPU across budgets & 28-layer drift!
    // =========================================================================
    {
        const int M = 16;
        const int stride = 16;
        std::vector<float> h_surv(static_cast<size_t>(M), 1.0f);
        for (int t = 1; t < M; ++t) h_surv[static_cast<size_t>(t)] = h_surv[static_cast<size_t>(t - 1)] * 0.84f;
        CUDA_CHECK(cudaMemcpy(d_survival, h_surv.data(), static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice));

        const int budgets[] = {64, 44, 24, 16, 10, 0};
        for (int budget : budgets) {
            std::vector<int32_t> h_ids;
            std::vector<float> h_w;
            make_synthetic_routing(rng, M, E, routed_scale, h_ids, h_w);
            CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_topk_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_drift, 0, 16 * sizeof(float)));

            CUDA_CHECK(launch_moe_dedup_union_m16_pa_spec(
                d_topk_ids, d_topk_w,
                d_num_u_b, d_u_exp_b, d_u_cnt_b, d_u_toks_b, d_u_slots_b, d_u_rws_b,
                M, E, /*k_min=*/6, 0.075f, 0.0f, stride, 0.0f, /*renorm=*/true,
                d_survival, budget, /*surv_gamma=*/0.75f, d_drift, 28, 0));
            CUDA_CHECK(cudaDeviceSynchronize());

            DedupTable got_t = download_table(d_num_u_b, d_u_exp_b, d_u_cnt_b, d_u_toks_b, d_u_slots_b, d_u_rws_b, stride);
            std::vector<float> ref_drift(16, 0.0f);
            DedupTable ref_t = ref_pa_spec_dedup(
                h_ids, h_w, M, E, 6, stride, true, h_surv, budget, 0.75f, &ref_drift, 28);

            compare_dedup_exact(ref_t, got_t, stride, /*bitwise_w=*/false);
            verify_dedup_invariants(got_t, h_ids, h_w, M, stride, budget, true);

            std::vector<float> got_drift(16, -1.0f);
            CUDA_CHECK(cudaMemcpy(got_drift.data(), d_drift, 16 * sizeof(float), cudaMemcpyDeviceToHost));
            assert(got_drift[0] == 0.0f);
            for (int t = 0; t < M; ++t) {
                assert(got_drift[static_cast<size_t>(t)] >= 0.0f && got_drift[static_cast<size_t>(t)] <= 1.0f);
                assert(std::fabs(got_drift[static_cast<size_t>(t)] - ref_drift[static_cast<size_t>(t)]) < 1e-6f);
            }
        }
        std::puts("  [PASS] (b,c,d) t=0 exact 10/10, U <= e_budget, exact weight-sum renorm across budgets {64,44,24,16,10,0}");

        // Full 28-layer drift certificate accumulation test (edge=64, interior=44)
        CUDA_CHECK(cudaMemset(d_drift, 0, 16 * sizeof(float)));
        std::vector<float> ref_drift28(16, 0.0f);
        for (int layer = 0; layer < 28; ++layer) {
            std::vector<int32_t> h_ids;
            std::vector<float> h_w;
            make_synthetic_routing(rng, M, E, routed_scale, h_ids, h_w);
            const int layer_budget = compute_pa_spec_e_budget(layer, 64, 44, 28);
            CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_topk_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(launch_moe_dedup_union_m16_pa_spec(
                d_topk_ids, d_topk_w,
                d_num_u_b, d_u_exp_b, d_u_cnt_b, d_u_toks_b, d_u_slots_b, d_u_rws_b,
                M, E, 6, 0.075f, 0.0f, stride, 0.0f, true,
                d_survival, layer_budget, 0.75f, d_drift, 28, 0));
            ref_pa_spec_dedup(h_ids, h_w, M, E, 6, stride, true, h_surv, layer_budget, 0.75f, &ref_drift28, 28);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_drift28(16, -1.0f);
        CUDA_CHECK(cudaMemcpy(got_drift28.data(), d_drift, 16 * sizeof(float), cudaMemcpyDeviceToHost));
        assert(got_drift28[0] == 0.0f);
        for (int t = 0; t < M; ++t) {
            assert(got_drift28[static_cast<size_t>(t)] >= 0.0f && got_drift28[static_cast<size_t>(t)] <= 1.0f);
            assert(std::fabs(got_drift28[static_cast<size_t>(t)] - ref_drift28[static_cast<size_t>(t)]) < 1e-5f);
        }
        std::printf("  [PASS] (e) 28-layer drift certificate in [0, 1] (t=0: %.6f, t=1: %.6f, t=8: %.6f, t=15: %.6f)\n",
                    got_drift28[0], got_drift28[1], got_drift28[8], got_drift28[15]);
    }

    cudaFree(d_topk_ids); cudaFree(d_topk_w);
    cudaFree(d_num_u_a); cudaFree(d_u_exp_a); cudaFree(d_u_cnt_a);
    cudaFree(d_u_toks_a); cudaFree(d_u_slots_a); cudaFree(d_u_rws_a);
    cudaFree(d_num_u_b); cudaFree(d_u_exp_b); cudaFree(d_u_cnt_b);
    cudaFree(d_u_toks_b); cudaFree(d_u_slots_b); cudaFree(d_u_rws_b);
    cudaFree(d_probs_top32); cudaFree(d_survival); cudaFree(d_drift);
#else
    // Host-only reference simulation verification (for macOS CI without nvcc)
    const int M = 16;
    const int stride = 16;
    std::vector<float> h_probs(static_cast<size_t>(M - 1) * 32, 0.0f);
    for (int p = 0; p < M - 1; ++p) {
        const float top1 = 0.84f;
        const int peak_k = static_cast<int>(rng.next_u32() % 32u);
        for (int k = 0; k < 32; ++k) {
            h_probs[static_cast<size_t>(p) * 32 + k] = (k == peak_k) ? top1 : ((1.0f - top1) / 31.0f);
        }
    }
    std::vector<float> h_surv;
    ref_compute_dflash_survival(h_probs, M, h_surv);
    assert(h_surv[0] == 1.0f);
    for (int t = 1; t < M; ++t) {
        assert(std::fabs(h_surv[static_cast<size_t>(t)] - std::pow(0.84f, static_cast<float>(t))) < 1e-5f);
    }

    const int budgets[] = {64, 44, 24, 16, 10, 0};
    for (int budget : budgets) {
        std::vector<int32_t> h_ids;
        std::vector<float> h_w;
        make_synthetic_routing(rng, M, E, routed_scale, h_ids, h_w);
        std::vector<float> drift(16, 0.0f);
        DedupTable dt = ref_pa_spec_dedup(
            h_ids, h_w, M, E, 6, stride, true, h_surv, budget, 0.75f, &drift, 28);
        verify_dedup_invariants(dt, h_ids, h_w, M, stride, budget, true);
        assert(drift[0] == 0.0f);
        for (int t = 0; t < M; ++t) {
            assert(drift[static_cast<size_t>(t)] >= 0.0f && drift[static_cast<size_t>(t)] <= 1.0f);
        }
    }

    std::vector<float> drift28(16, 0.0f);
    for (int layer = 0; layer < 28; ++layer) {
        std::vector<int32_t> h_ids;
        std::vector<float> h_w;
        make_synthetic_routing(rng, M, E, routed_scale, h_ids, h_w);
        const int layer_budget = compute_pa_spec_e_budget(layer, 64, 44, 28);
        DedupTable dt = ref_pa_spec_dedup(
            h_ids, h_w, M, E, 6, stride, true, h_surv, layer_budget, 0.75f, &drift28, 28);
        verify_dedup_invariants(dt, h_ids, h_w, M, stride, layer_budget, true);
    }
    assert(drift28[0] == 0.0f);
    for (int t = 0; t < M; ++t) {
        assert(drift28[static_cast<size_t>(t)] >= 0.0f && drift28[static_cast<size_t>(t)] <= 1.0f);
    }
    std::printf("  [HOST-REF PASS] 28-layer drift certificate in [0, 1] (t=0: %.6f, t=1: %.6f, t=8: %.6f, t=15: %.6f)\n",
                drift28[0], drift28[1], drift28[8], drift28[15]);
#endif

    std::puts("test_v12_pa_moe_spec: ALL PASSED");
    return 0;
}
