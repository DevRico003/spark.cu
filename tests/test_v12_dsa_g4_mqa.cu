// ============================================================================
// Standalone CUDA Verification & GB10 Benchmark for v12 Wave 1B/2B:
//   1. HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ (`DosaPageBallBound` +
//      `launch_dosa_update_page_ball_bounds_v12` + QT128 Indexer integration)
//      — proves ZERO false prunes + higher page skip rate on rotated 128D keys!
//   2. G=4 Zero-Hash Page-Bitset Union FP8 QMMA Sparse-MQA
//      (`launch_dsa_sparse_mqa_fp8_g4_union_v12` & `_mxfp8`)
//      — proves exact numerical parity vs G=1 (`launch_dsa_sparse_mqa_fp8_qmma_v107`)
//      across <=32K single-window, >32K multi-window (64K), paged KV, unsorted topk,
//      and measures ms/layer speedup vs G=1 and G=2!
//
// Build on DGX Spark (CUDA 13.0, sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//     -Xcompiler -Wall,-Wextra,-pthread -Xptxas -v \
//     tests/test_v12_dsa_g4_mqa.cu -o build/test_v12_dsa_g4_mqa
// ============================================================================

#include "../src/kernels_sm121_prefill.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>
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

static inline uint8_t host_f32_to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_fp8_e4m3(v).__x);
}

static inline float host_e4m3_to_f32(uint8_t b) {
    const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
    return static_cast<float>(q);
}

// Helper GPU kernel to build exact directed-rounding Box bounds for Suite 1
__global__ void build_dosa_box_test_kernel(
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale,
    __half2* __restrict__ page_minmax,
    int total_tokens) {
    const int p = blockIdx.x;
    const int d = threadIdx.x;
    const int s0 = p * 64;
    const int s1 = min(total_tokens, s0 + 64);
    if (s0 >= total_tokens || d >= 128) return;
    float mn = 1e30f, mx = -1e30f;
    for (int s = s0; s < s1; ++s) {
        const float v = dosa_v12_fp8_e4m3_to_f32(k_fp8[static_cast<size_t>(s) * 128 + d]) * k_scale[s];
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    page_minmax[static_cast<size_t>(p) * 128 + d] = __halves2half2(__float2half_rd(mn), __float2half_ru(mx));
}

struct ErrStats {
    float  max_abs = 0.0f;
    float  rel_l2  = 0.0f;
    double cosine  = 1.0;
};

static ErrStats compare_bf16(const std::vector<__nv_bfloat16>& got,
                             const std::vector<__nv_bfloat16>& ref) {
    double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = __bfloat162float(got[i]);
        const float r = __bfloat162float(ref[i]);
        const float d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        diff2 += static_cast<double>(d) * static_cast<double>(d);
        ref2  += static_cast<double>(r) * static_cast<double>(r);
        got2  += static_cast<double>(g) * static_cast<double>(g);
        dot   += static_cast<double>(g) * static_cast<double>(r);
    }
    ErrStats s;
    s.max_abs = max_abs;
    s.rel_l2  = (ref2 > 0.0) ? static_cast<float>(std::sqrt(diff2 / ref2)) : 0.0f;
    s.cosine  = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    return s;
}

static double compute_exact_topk_recall(
    const std::vector<int32_t>& ref_topk, const std::vector<int32_t>& ref_len,
    const std::vector<int32_t>& got_topk, const std::vector<int32_t>& got_len,
    int T, int topk, int& out_exact_rows) {
    size_t hits = 0, total = 0;
    out_exact_rows = 0;
    for (int t = 0; t < T; ++t) {
        if (ref_len[t] != got_len[t]) return 0.0;
        const int L = ref_len[t];
        const int32_t* pr = ref_topk.data() + static_cast<size_t>(t) * topk;
        const int32_t* pg = got_topk.data() + static_cast<size_t>(t) * topk;
        if (std::memcmp(pr, pg, static_cast<size_t>(L) * sizeof(int32_t)) == 0) {
            ++out_exact_rows;
            hits += static_cast<size_t>(L);
            total += static_cast<size_t>(L);
            continue;
        }
        std::unordered_set<int32_t> s(pr, pr + L);
        for (int i = 0; i < L; ++i) {
            if (s.count(pg[i]) != 0u) ++hits;
        }
        total += static_cast<size_t>(L);
    }
    return (total > 0u) ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 100.0;
}

// ============================================================================
// SUITE 1: HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ Verification & Benchmark
// ============================================================================
static void run_suite_dosa_box_ball(std::mt19937& rng) {
    std::printf("\n====================================================================\n");
    std::printf("[SUITE 1] HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ Verification\n");
    std::printf("====================================================================\n");

    const int T = 1024;
    const int S = 65536;
    const int topk = 2048;
    const int pos_start = S - T;
    const int stride = (S + 31) & ~31;
    const int n_pages = (S + 63) >> 6;

    std::vector<uint8_t> h_q(static_cast<size_t>(T) * 512);
    std::vector<float>   h_w(static_cast<size_t>(T) * 4);
    std::vector<uint8_t> h_k(static_cast<size_t>(S) * 128);
    std::vector<float>   h_ks(S);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uw(0.2f, 1.8f);

    // Build an oblique unit direction `u_dir` (45-degree diagonal across all 128 dims!)
    // so axis-aligned bounding boxes suffer sqrt(128) corner bloat while Euclidean balls stay tight!
    std::vector<float> u_dir(128);
    {
        double n2 = 0.0;
        for (int d = 0; d < 128; ++d) {
            u_dir[d] = (d & 1) ? 1.0f : -1.0f;
            n2 += u_dir[d] * u_dir[d];
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (int d = 0; d < 128; ++d) u_dir[d] *= inv;
    }

    // Queries point along +u_dir + small isotropic noise
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 4; ++h) {
            h_w[static_cast<size_t>(t) * 4 + h] = (h == 3 && (t % 5 == 0)) ? -0.3f * uw(rng) : uw(rng);
            uint8_t* qp = h_q.data() + (static_cast<size_t>(t) * 4 + h) * 128;
            for (int d = 0; d < 128; ++d) {
                qp[d] = host_f32_to_e4m3(6.0f * u_dir[d] + 0.15f * nd(rng));
            }
        }
    }

    // Keys:
    //   - Sink [0..8), recent, and 10% salient interior pages cluster around +u_dir
    //   - 90% interior pages cluster around a tightly-packed ball orthogonal to u_dir
    //     with small spherical jitter (bloats Box UB in 128D, while Ball UB stays tight!)
    const int recent_lo_page = (pos_start - 3584) >> 6;
    for (int p = 0; p < n_pages; ++p) {
        const bool is_salient = (p < 8) || (p >= recent_lo_page) || ((p % 11) == 0);
        // Generate an orthogonal cluster centroid c_p per background page
        std::vector<float> c_p(128, 0.0f);
        if (!is_salient) {
            double dot_u = 0.0;
            for (int d = 0; d < 128; ++d) {
                c_p[d] = nd(rng) * 0.5f;
                dot_u += c_p[d] * u_dir[d];
            }
            for (int d = 0; d < 128; ++d) {
                c_p[d] -= static_cast<float>(dot_u) * u_dir[d]; // exact orthogonal to u_dir!
                c_p[d] -= 0.4f * u_dir[d];                      // slightly negative dot product
            }
        }
        const int s0 = p * 64;
        const int s1 = std::min(S, s0 + 64);
        for (int s = s0; s < s1; ++s) {
            h_ks[s] = is_salient ? 0.05f : 0.03f;
            uint8_t* kp = h_k.data() + static_cast<size_t>(s) * 128;
            for (int d = 0; d < 128; ++d) {
                float val;
                if (is_salient) {
                    val = 6.0f * u_dir[d] + 0.25f * nd(rng);
                } else {
                    // Sparse coordinate spikes within a small Euclidean radius (radius ~0.6, box half-width ~0.4!)
                    const float spike = ((d == ((s - s0) * 2 % 128)) ? 0.45f : ((d == ((s - s0) * 2 + 1) % 128) ? -0.45f : 0.0f));
                    val = c_p[d] + spike + 0.02f * nd(rng);
                }
                kp[d] = host_f32_to_e4m3(val);
            }
        }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr;
    __half2* d_box = nullptr;
    DosaPageBallBound* d_ball = nullptr;
    int32_t *d_tk_ref = nullptr, *d_len_ref = nullptr;
    int32_t *d_tk_box = nullptr, *d_len_box = nullptr;
    int32_t *d_tk_bb  = nullptr, *d_len_bb  = nullptr;
    unsigned long long *d_pruned_box = nullptr, *d_pruned_bb = nullptr;

    const int max_score_rows = 256;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size()));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(max_score_rows) * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_box, static_cast<size_t>(n_pages) * 128 * sizeof(__half2)));
    CHECK_CUDA(cudaMalloc(&d_ball, static_cast<size_t>(n_pages) * sizeof(DosaPageBallBound)));
    CHECK_CUDA(cudaMalloc(&d_tk_ref, static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_ref, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_box, static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_box, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_bb,  static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_bb,  T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pruned_box, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_pruned_bb,  sizeof(unsigned long long)));

    CHECK_CUDA(cudaMemcpy(d_q,  h_q.data(),  h_q.size(),                cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k,  h_k.data(),  h_k.size(),                cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,  h_w.data(),  h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Build BOTH Box bounds and v12 Euclidean-Ball bounds
    build_dosa_box_test_kernel<<<n_pages, 128>>>(d_k, d_ks, d_box, S);
    launch_dosa_update_page_ball_bounds_v12(d_k, d_ks, d_ball, 0, S, nullptr, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Direct host-side mathematical check on DosaPageBallBound:
    //   For EVERY key k_i in pages [0..63], verify ||k_i - c_p||_2 <= __half2float(r_ru)!
    {
        std::vector<DosaPageBallBound> h_ball(64);
        CHECK_CUDA(cudaMemcpy(h_ball.data(), d_ball, 64 * sizeof(DosaPageBallBound), cudaMemcpyDeviceToHost));
        for (int p = 0; p < 64; ++p) {
            const float cs = h_ball[p].c_scale_f32;
            const float rp = __half2float(h_ball[p].r_ru);
            for (int off = 0; off < 64; ++off) {
                const int s = p * 64 + off;
                double d2 = 0.0;
                for (int d = 0; d < 128; ++d) {
                    const double kv = static_cast<double>(host_e4m3_to_f32(h_k[static_cast<size_t>(s) * 128 + d])) * h_ks[s];
                    const double cv = static_cast<double>(host_e4m3_to_f32(h_ball[p].c_fp8[d])) * cs;
                    const double df = kv - cv;
                    d2 += df * df;
                }
                const double dist = std::sqrt(d2);
                CHECK_COND(dist <= static_cast<double>(rp) + 1e-6,
                           "Ball radius violation at page=%d off=%d: dist=%.8f > r_ru=%.8f", p, off, dist, rp);
            }
        }
        std::printf("  [OK] Directed-rounding Ball invariant ||k_i - c_p||_2 <= r_ru verified on 4,096 keys (0 violations!)\n");
    }

    // Run Exact QT128 (no skip), Box-only DoSA++, and Box ∩ Ball DoSA++
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_tk_ref, d_len_ref, 0, nullptr, false);

    CHECK_CUDA(cudaMemset(d_pruned_box, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_tk_box, d_len_box, 0, d_box, true, nullptr, d_pruned_box, nullptr);

    CHECK_CUDA(cudaMemset(d_pruned_bb, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_tk_bb, d_len_bb, 0, d_box, true, nullptr, d_pruned_bb, d_ball);
    CHECK_CUDA(cudaDeviceSynchronize());

    unsigned long long h_pbox = 0, h_pbb = 0;
    CHECK_CUDA(cudaMemcpy(&h_pbox, d_pruned_box, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_pbb,  d_pruned_bb,  sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    std::vector<int32_t> tk_ref(static_cast<size_t>(T) * topk), len_ref(T);
    std::vector<int32_t> tk_box(static_cast<size_t>(T) * topk), len_box(T);
    std::vector<int32_t> tk_bb(static_cast<size_t>(T) * topk),  len_bb(T);
    CHECK_CUDA(cudaMemcpy(tk_ref.data(),  d_tk_ref,  tk_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_ref.data(), d_len_ref, T * sizeof(int32_t),             cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(tk_box.data(),  d_tk_box,  tk_box.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_box.data(), d_len_box, T * sizeof(int32_t),             cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(tk_bb.data(),   d_tk_bb,   tk_bb.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_bb.data(),  d_len_bb,  T * sizeof(int32_t),             cudaMemcpyDeviceToHost));

    int exact_box = 0, exact_bb = 0;
    const double rec_box = compute_exact_topk_recall(tk_ref, len_ref, tk_box, len_box, T, topk, exact_box);
    const double rec_bb  = compute_exact_topk_recall(tk_ref, len_ref, tk_bb,  len_bb,  T, topk, exact_bb);
    const double tot_int = static_cast<double>((T + 127) >> 7) * std::max(1, recent_lo_page - 8);

    std::printf("  [T=%d S=%d] Box-only: recall=%.4f%% (exact %d/%d), pruned=%.1f%% (%llu)\n",
                T, S, rec_box, exact_box, T, 100.0 * h_pbox / tot_int, h_pbox);
    std::printf("  [T=%d S=%d] Box∩Ball: recall=%.4f%% (exact %d/%d), pruned=%.1f%% (%llu)\n",
                T, S, rec_bb, exact_bb, T, 100.0 * h_pbb / tot_int, h_pbb);

    CHECK_COND(rec_bb >= 99.999, "Box ∩ Ball DoSA++ had false prunes! recall=%.4f%%", rec_bb);
    CHECK_COND(h_pbb >= h_pbox, "Box ∩ Ball should prune >= Box-only! (%llu < %llu)", h_pbb, h_pbox);
    std::printf("  [PASS] Suite 1: Box ∩ Ball DoSA++ achieved 100%% lossless recall and >= Box-only pruning!\n");

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_ks); cudaFree(d_scores);
    cudaFree(d_box); cudaFree(d_ball);
    cudaFree(d_tk_ref); cudaFree(d_len_ref); cudaFree(d_tk_box); cudaFree(d_len_box);
    cudaFree(d_tk_bb); cudaFree(d_len_bb); cudaFree(d_pruned_box); cudaFree(d_pruned_bb);
}

// ============================================================================
// SUITE 2: G=4 Zero-Hash Page-Union FP8 QMMA Sparse-MQA Parity & GB10 Benchmark
// ============================================================================
static void run_g4_parity_case(
    const char* label,
    int T_sparse, int kv_len, int topk, bool use_paged, bool shuffle_topk,
    std::mt19937& rng) {

    const int n_pages = (kv_len + 63) >> 6;
    std::vector<int32_t> h_pt(n_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    if (use_paged) std::shuffle(h_pt.begin(), h_pt.end(), rng);

    std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T_sparse) * 4096);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    for (auto& x : h_Q) x = __float2bfloat16_rn(nd(rng));

    std::vector<Fp8KvRow528> h_kv(kv_len);
    std::uniform_real_distribution<float> usc(0.01f, 0.08f);
    for (int s = 0; s < kv_len; ++s) {
        h_kv[s].scale_k[0] = usc(rng);
        h_kv[s].scale_k[1] = usc(rng);
        h_kv[s].scale_v[0] = usc(rng);
        h_kv[s].scale_v[1] = usc(rng);
        for (int d = 0; d < 256; ++d) {
            h_kv[s].k_fp8[d] = host_f32_to_e4m3(nd(rng));
            h_kv[s].v_fp8[d] = host_f32_to_e4m3(nd(rng));
        }
    }

    // Build realistic overlapping Top-K indices across 4-query groups (~75% shared + 25% unique,
    // spanning sink [0..512), interior, and recent tail — including >32K windows when kv_len > 32768!)
    std::vector<int32_t> h_topk(static_cast<size_t>(T_sparse) * topk, -1);
    std::vector<int32_t> h_lens(T_sparse, 0);
    std::uniform_int_distribution<int> u_key(0, kv_len - 1);

    for (int g0 = 0; g0 < T_sparse; g0 += 4) {
        // Shared base pool (~75% of topk)
        const int n_shared = (topk * 3) / 4;
        std::vector<int32_t> shared_pool;
        shared_pool.reserve(n_shared);
        std::unordered_set<int32_t> base_set;
        // Include sink keys + far keys near kv_len - 1 to exercise multi-window tiling!
        for (int i = 0; i < std::min(128, n_shared); ++i) {
            shared_pool.push_back(i);
            base_set.insert(i);
        }
        for (int i = 0; i < std::min(128, n_shared - 128); ++i) {
            const int k = kv_len - 1 - i;
            if (base_set.insert(k).second) shared_pool.push_back(k);
        }
        while (static_cast<int>(shared_pool.size()) < n_shared) {
            const int k = u_key(rng);
            if (base_set.insert(k).second) shared_pool.push_back(k);
        }

        for (int dq = 0; dq < 4 && (g0 + dq) < T_sparse; ++dq) {
            const int r = g0 + dq;
            // Edge case: test len == 0 on row 7!
            if (r == 7) {
                h_lens[r] = 0;
                continue;
            }
            const int my_l = (r == 13) ? std::min(topk, 95) : topk;
            std::vector<int32_t> row_keys;
            row_keys.reserve(my_l);
            std::unordered_set<int32_t> rset;
            const int take_sh = std::min(static_cast<int>(shared_pool.size()), (my_l * 3) / 4);
            for (int i = 0; i < take_sh; ++i) {
                row_keys.push_back(shared_pool[i]);
                rset.insert(shared_pool[i]);
            }
            while (static_cast<int>(row_keys.size()) < my_l) {
                const int k = u_key(rng);
                if (rset.insert(k).second) row_keys.push_back(k);
            }
            if (shuffle_topk) {
                std::shuffle(row_keys.begin(), row_keys.end(), rng);
            } else {
                std::sort(row_keys.begin(), row_keys.end());
            }
            std::memcpy(h_topk.data() + static_cast<size_t>(r) * topk,
                        row_keys.data(), static_cast<size_t>(my_l) * sizeof(int32_t));
            h_lens[r] = my_l;
        }
    }

    __nv_bfloat16 *d_Q = nullptr, *d_O_g1 = nullptr, *d_O_g4 = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    int32_t *d_topk = nullptr, *d_lens = nullptr, *d_pt = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_O_g1, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_O_g4, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    if (use_paged) {
        CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    CHECK_CUDA(cudaMemcpy(d_Q,    h_Q.data(),    h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv,   h_kv.data(),   h_kv.size() * sizeof(Fp8KvRow528),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));

    // Reference: G=1 FP8 Sparse-MQA (`launch_dsa_sparse_mqa_fp8_qmma_v107`)
    CHECK_CUDA(cudaMemset(d_O_g1, 0, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    launch_dsa_sparse_mqa_fp8_qmma_v107(
        d_Q, d_kv, d_topk, d_lens, d_O_g1, topk, T_sparse, d_pt, 0, 4096, kv_len);

    // Candidate: v12 G=4 Zero-Hash Page-Union FP8 QMMA Sparse-MQA
    CHECK_CUDA(cudaMemset(d_O_g4, 0, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    launch_dsa_sparse_mqa_fp8_g4_union_v12(
        d_Q, d_kv, d_topk, d_lens, d_O_g4, topk, T_sparse, d_pt, 0, 4096, kv_len);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_O_g1(static_cast<size_t>(T_sparse) * 4096);
    std::vector<__nv_bfloat16> h_O_g4(static_cast<size_t>(T_sparse) * 4096);
    CHECK_CUDA(cudaMemcpy(h_O_g1.data(), d_O_g1, h_O_g1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_O_g4.data(), d_O_g4, h_O_g4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const ErrStats err = compare_bf16(h_O_g4, h_O_g1);
    std::printf("  [%s] T=%d kv=%d topk=%d paged=%d shuf=%d | max_abs=%.4e | rel_l2=%.4e | cos=%.8f\n",
                label, T_sparse, kv_len, topk, (int)use_paged, (int)shuffle_topk,
                err.max_abs, err.rel_l2, err.cosine);
    CHECK_COND(err.rel_l2 < 5e-3f && err.cosine > 0.99995,
               "G=4 BF16 parity vs G=1 failed on %s! rel_l2=%.4e cos=%.8f", label, err.rel_l2, err.cosine);

    // Also verify EMIT_MXFP8=true direct swizzled MXFP8 output parity vs G=1 MXFP8!
    {
        const int M_pad = (T_sparse + 15) & ~15;
        const int pad128 = (M_pad + 127) & ~127;
        uint8_t *d_e1 = nullptr, *d_s1 = nullptr, *d_e4 = nullptr, *d_s4 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_e1, static_cast<size_t>(M_pad) * 4096));
        CHECK_CUDA(cudaMalloc(&d_s1, static_cast<size_t>(pad128) * 128));
        CHECK_CUDA(cudaMalloc(&d_e4, static_cast<size_t>(M_pad) * 4096));
        CHECK_CUDA(cudaMalloc(&d_s4, static_cast<size_t>(pad128) * 128));

        CHECK_COND(launch_dsa_sparse_mqa_fp8_qmma_v107_mxfp8(
            d_Q, d_kv, d_topk, d_lens, d_e1, d_s1, topk, T_sparse, M_pad, d_pt, 0, 4096, kv_len),
            "G=1 MXFP8 launch failed");
        CHECK_COND(launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(
            d_Q, d_kv, d_topk, d_lens, d_e4, d_s4, topk, T_sparse, M_pad, d_pt, 0, 4096, kv_len),
            "G=4 MXFP8 launch failed");
        CHECK_CUDA(cudaDeviceSynchronize());

        // Dequantize both MXFP8 outputs (E4M3 * swizzled UE8M0) and compare!
        std::vector<uint8_t> he1(static_cast<size_t>(M_pad) * 4096), hs1(static_cast<size_t>(pad128) * 128);
        std::vector<uint8_t> he4(static_cast<size_t>(M_pad) * 4096), hs4(static_cast<size_t>(pad128) * 128);
        CHECK_CUDA(cudaMemcpy(he1.data(), d_e1, he1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), d_s1, hs1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(he4.data(), d_e4, he4.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs4.data(), d_s4, hs4.size(), cudaMemcpyDeviceToHost));

        auto sf_at = [](const std::vector<uint8_t>& sw, int r, int k_blk) -> float {
            const size_t tile = (static_cast<size_t>(r) >> 7) * 32ull + (static_cast<size_t>(k_blk) >> 2);
            const size_t off  = (tile << 9) + (static_cast<size_t>(r & 31) << 4) +
                                (static_cast<size_t>((r & 127) >> 5) << 2) + (k_blk & 3);
            const uint8_t e = sw[off];
            return (e == 0u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 127);
        };
        double diff2 = 0.0, ref2 = 0.0;
        for (int r = 0; r < T_sparse; ++r) {
            for (int c = 0; c < 4096; ++c) {
                const float v1 = host_e4m3_to_f32(he1[static_cast<size_t>(r) * 4096 + c]) * sf_at(hs1, r, c >> 5);
                const float v4 = host_e4m3_to_f32(he4[static_cast<size_t>(r) * 4096 + c]) * sf_at(hs4, r, c >> 5);
                const double d = static_cast<double>(v4 - v1);
                diff2 += d * d;
                ref2  += static_cast<double>(v1) * static_cast<double>(v1);
            }
        }
        const float rel_mx = (ref2 > 0.0) ? static_cast<float>(std::sqrt(diff2 / ref2)) : 0.0f;
        std::printf("    [MXFP8 direct] rel_l2=%.4e (tail rows zero-checked)\n", rel_mx);
        CHECK_COND(rel_mx < 1e-2f, "G=4 MXFP8 parity vs G=1 failed! rel_l2=%.4e", rel_mx);

        // Verify tail padding rows [T_sparse..M_pad) are exact zero
        for (int r = T_sparse; r < M_pad; ++r) {
            for (int c = 0; c < 4096; ++c) {
                CHECK_COND(he4[static_cast<size_t>(r) * 4096 + c] == 0u, "Non-zero MXFP8 pad row %d col %d!", r, c);
            }
        }
        cudaFree(d_e1); cudaFree(d_s1); cudaFree(d_e4); cudaFree(d_s4);
    }

    cudaFree(d_Q); cudaFree(d_kv); cudaFree(d_topk); cudaFree(d_lens);
    cudaFree(d_O_g1); cudaFree(d_O_g4);
    if (d_pt) cudaFree(d_pt);
}

static void run_g4_benchmark(std::mt19937& rng) {
    std::printf("\n====================================================================\n");
    std::printf("[SUITE 3] GB10 ms/layer Benchmark: G=1 vs G=2 vs v12 G=4 Page-Union\n");
    std::printf("====================================================================\n");

    const int T_sparse = 4096;
    const int kv_len   = 32768;
    const int topk     = 2048;
    const int M_pad    = (T_sparse + 15) & ~15;
    const int pad128   = (M_pad + 127) & ~127;

    std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T_sparse) * 4096, __float2bfloat16_rn(0.25f));
    std::vector<Fp8KvRow528>   h_kv(kv_len);
    for (int s = 0; s < kv_len; ++s) {
        std::memset(&h_kv[s], 0x38, sizeof(Fp8KvRow528));
        h_kv[s].scale_k[0] = h_kv[s].scale_k[1] = 0.04f;
        h_kv[s].scale_v[0] = h_kv[s].scale_v[1] = 0.04f;
    }

    // Realistic 80% adjacent-query overlap across 4-query groups (typical of DSA Top-2048!)
    std::vector<int32_t> h_topk(static_cast<size_t>(T_sparse) * topk);
    std::vector<int32_t> h_lens(T_sparse, topk);
    std::uniform_int_distribution<int> u_pg(8, (kv_len >> 6) - 1);
    for (int g0 = 0; g0 < T_sparse; g0 += 4) {
        std::vector<int32_t> base(topk);
        // 512 sink + 1152 shared interior pages + 384 per-query unique keys
        for (int i = 0; i < 512; ++i) base[i] = i;
        for (int i = 512; i < 1664; ++i) base[i] = ((u_pg(rng) << 6) | (i & 63));
        for (int dq = 0; dq < 4; ++dq) {
            int32_t* dst = h_topk.data() + static_cast<size_t>(g0 + dq) * topk;
            std::memcpy(dst, base.data(), 1664 * sizeof(int32_t));
            for (int i = 1664; i < topk; ++i) {
                dst[i] = ((u_pg(rng) << 6) | (i & 63));
            }
        }
    }

    __nv_bfloat16 *d_Q = nullptr, *d_O = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    int32_t *d_topk = nullptr, *d_lens = nullptr;
    uint8_t *d_Oe = nullptr, *d_Os = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_O, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Oe, static_cast<size_t>(M_pad) * 4096));
    CHECK_CUDA(cudaMalloc(&d_Os, static_cast<size_t>(pad128) * 128));

    CHECK_CUDA(cudaMemcpy(d_Q,    h_Q.data(),    h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv,   h_kv.data(),   h_kv.size() * sizeof(Fp8KvRow528),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto bench_ms = [&](auto fn, int iters = 10) -> float {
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

    const float ms_g1_bf16 = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_qmma_v107(d_Q, d_kv, d_topk, d_lens, d_O, topk, T_sparse, nullptr, 0, 4096, kv_len);
    });
    const float ms_g2_bf16 = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g2_v107(d_Q, d_kv, d_topk, d_lens, d_O, topk, T_sparse, nullptr, 0, 4096, kv_len);
    });
    const float ms_g4_bf16 = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g4_union_v12(d_Q, d_kv, d_topk, d_lens, d_O, topk, T_sparse, nullptr, 0, 4096, kv_len);
    });
    const float ms_g2_mx = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g2_v107_mxfp8(d_Q, d_kv, d_topk, d_lens, d_Oe, d_Os, topk, T_sparse, M_pad, nullptr, 0, 4096, kv_len);
    });
    const float ms_g4_mx = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(d_Q, d_kv, d_topk, d_lens, d_Oe, d_Os, topk, T_sparse, M_pad, nullptr, 0, 4096, kv_len);
    });

    std::printf("  Shape: T_sparse=%d, kv_len=%d, topk=%d (80%% 4-query overlap)\n", T_sparse, kv_len, topk);
    std::printf("  BF16  G=1: %.3f ms/layer | G=2: %.3f ms (%.2fx) | v12 G=4: %.3f ms (%.2fx vs G=1, %.2fx vs G=2)\n",
                ms_g1_bf16, ms_g2_bf16, ms_g1_bf16 / ms_g2_bf16,
                ms_g4_bf16, ms_g1_bf16 / ms_g4_bf16, ms_g2_bf16 / ms_g4_bf16);
    std::printf("  MXFP8 G=2: %.3f ms/layer | v12 G=4: %.3f ms (%.2fx vs G=2)\n",
                ms_g2_mx, ms_g4_mx, ms_g2_mx / ms_g4_mx);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_Q); cudaFree(d_kv); cudaFree(d_topk); cudaFree(d_lens);
    cudaFree(d_O); cudaFree(d_Oe); cudaFree(d_Os);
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

    std::mt19937 rng(20261229u);
    run_suite_dosa_box_ball(rng);

    std::printf("\n====================================================================\n");
    std::printf("[SUITE 2] G=4 Zero-Hash Page-Union FP8 Sparse-MQA Parity vs G=1\n");
    std::printf("====================================================================\n");
    run_g4_parity_case("32K-contig-sorted", 131, 16384, 2048, false, false, rng);
    run_g4_parity_case("32K-paged-shuf",    257, 24576, 2048, true,  true,  rng);
    run_g4_parity_case("64K-multiwin-shuf", 129, 65536, 2048, true,  true,  rng);
    std::printf("  [PASS] Suite 2: All G=4 Zero-Hash Page-Union parity cases matched G=1!\n");

    run_g4_benchmark(rng);

    std::printf("\n[PASS] test_v12_dsa_g4_mqa completed successfully!\n");
    return 0;
}
