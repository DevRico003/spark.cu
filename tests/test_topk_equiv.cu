// tests/test_topk_equiv.cu — equivalence of the two-level shortlist, single-read fast and
// certified streaming top-k pipelines plus the widened TC indexer tiles against references.
//
//   1. shortlist / fast selectors vs dsa_indexer_select_topk_kernel:
//      bitwise-identical topk_out / topk_len on every row, including tie-heavy rows,
//      padded score_stride, and the 1M-token shortlist boundary (same tie rule/layout).
//   2. dsa_indexer_score_tc_prefill_kernel<16/32/64>:
//      bitwise-identical scores and block-max side channel (same per-warp math).
//   3. launch_indexer_streaming_select (pilot + compact + repair) with healthy and
//      deliberately-faulted thresholds (underflow/overflow), paged KV, T < 16,
//      2048/4096/8192/16384 candidate-arena strides, large tiles (bt = 2048 / 4096
//      with chunked repair score_rows = 256), and DoSA++ page-bound pruning on
//      32K..262K sequences (bit-exact vs brute-force top-2048!).
//   4. launch_dsa_sparse_mqa_prefill_v106 / dsa_sparse_mqa_splitq_g4_hmma_v106_kernel
//      (G=4 Split-Q + physical-slot sorted s_union) vs dsa_sparse_mqa_splitq_g2_hmma_kernel!
#include "kernels_sm121_prefill.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

namespace {

constexpr int kTopk = 2048;
constexpr int kBlockKeys = 4096;

// Matches dosa_update_page_bounds_v10_kernel exact directed-rounding FP16 layout [phys_page, 128]
__global__ void test_build_dosa_page_minmax_kernel(
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    __half2*       __restrict__ page_minmax,
    int total_tokens,
    const int32_t* __restrict__ page_table) {
    const int d = threadIdx.x;
    const int log_p = blockIdx.x;
    if (d >= 128) return;
    const int page_base = log_p << 6;
    const int tok_hi = min(page_base + 64, total_tokens);
    if (page_base >= tok_hi) return;
    const int phys_p = (page_table == nullptr) ? log_p : page_table[log_p];
    float cur_min =  3.402823466e+38f;
    float cur_max = -3.402823466e+38f;
    const int phys_base = phys_p << 6;
    for (int off = 0; off < tok_hi - page_base; ++off) {
        const int phys_s = phys_base + off;
        const __half2 h2 = unpack_fp8x2_h2(static_cast<uint16_t>(k_cache_fp8[static_cast<size_t>(phys_s) * 128 + d]));
        const float kv = __low2float(h2) * k_cache_scale[phys_s];
        cur_min = fminf(cur_min, kv);
        cur_max = fmaxf(cur_max, kv);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    page_minmax[static_cast<size_t>(phys_p) * 128 + d] =
        __halves2half2(__float2half_rd(cur_min), __float2half_ru(cur_max));
#else
    page_minmax[static_cast<size_t>(phys_p) * 128 + d] =
        __halves2half2(__float2half(cur_min), __float2half(cur_max));
#endif
}

struct Rng {
    std::mt19937 gen;
    explicit Rng(uint32_t seed) : gen(seed) {}
    float uni(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(gen); }
    int uni_int(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(gen); }
};

void fill_row_distribution(std::vector<float>& row, int seq_len, int kind, Rng& rng) {
    for (int s = 0; s < seq_len; ++s) {
        float v;
        switch (kind) {
        case 0: v = rng.uni(-2.0f, 2.0f); break;                    // uniform
        case 1: v = (rng.uni(0.0f, 1.0f) < 0.7f) ? 0.0f : rng.uni(0.0f, 8.0f); break; // relu-like
        case 2: v = 1.0f; break;                                    // all equal
        case 3: v = (s % 3 == 0) ? 0.5f : 0.0f; break;              // heavy ties at threshold
        case 4: v = (rng.uni(0.0f, 1.0f) < 0.5f) ? -rng.uni(0.0f, 1.0f) : rng.uni(0.0f, 1.0f); break;
        default: {
            // Ordered-domain edge cases: signed zeros, negative/positive extremes.
            static const float edge[6] = {
                0.0f, -0.0f, 1.0f, -1.0f, 3.402823466e+38f, -3.402823466e+38f};
            v = edge[s % 6];
            break;
        }
        }
        row[static_cast<size_t>(s)] = v;
    }
}

void run_select_case(int seq_len, int pos_start, int n_rows, int kind, Rng& rng,
                     bool padded_stride = false) {
    const int stride = padded_stride ? (((seq_len + 15) & ~15) + 16) : seq_len;
    const int max_causal = pos_start + n_rows;
    const int n_blocks = (max_causal + kBlockKeys - 1) / kBlockKeys;

    std::vector<float> h_scores(static_cast<size_t>(n_rows) * stride);
    std::vector<float> h_bounds(static_cast<size_t>(n_rows) * n_blocks);
    for (int t = 0; t < n_rows; ++t) {
        std::vector<float> row(stride);
        fill_row_distribution(row, stride, kind, rng);
        // Stale garbage beyond the row's causal length must never be read.
        for (int s = 0; s < stride; ++s) {
            h_scores[static_cast<size_t>(t) * stride + s] = (s < pos_start + t + 1) ? row[s] : 123.456f;
        }
        for (int b = 0; b < n_blocks; ++b) {
            float m = -3.402823466e+38f;
            const int hi = std::min((b + 1) * kBlockKeys, pos_start + t + 1);
            for (int s = b * kBlockKeys; s < hi; ++s) m = std::fmaxf(m, row[s]);
            h_bounds[static_cast<size_t>(t) * n_blocks + b] = m;
        }
    }

    float *d_scores = nullptr, *d_bounds = nullptr;
    int32_t *d_out_old = nullptr, *d_out_new = nullptr, *d_len_old = nullptr, *d_len_new = nullptr;
    int32_t *d_out_fast = nullptr, *d_len_fast = nullptr;
    CHECK(cudaMalloc(&d_scores, h_scores.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_bounds, h_bounds.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_out_old, static_cast<size_t>(n_rows) * kTopk * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(n_rows) * kTopk * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_len_old, n_rows * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_len_new, n_rows * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_out_fast, static_cast<size_t>(n_rows) * kTopk * 4) == cudaSuccess);
    CHECK(cudaMalloc(&d_len_fast, n_rows * 4) == cudaSuccess);
    CHECK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemset(d_out_old, 0xFF, static_cast<size_t>(n_rows) * kTopk * 4) == cudaSuccess);
    CHECK(cudaMemset(d_out_new, 0xFF, static_cast<size_t>(n_rows) * kTopk * 4) == cudaSuccess);
    CHECK(cudaMemset(d_out_fast, 0xFF, static_cast<size_t>(n_rows) * kTopk * 4) == cudaSuccess);

    dsa_indexer_select_topk_kernel<<<n_rows, 256>>>(
        d_scores, d_out_old, d_len_old, pos_start, stride, kTopk, n_rows);
    dsa_indexer_select_topk_shortlist_kernel<<<n_rows, 256>>>(
        d_scores, d_bounds, n_blocks, d_out_new, d_len_new, pos_start, stride, kTopk, n_rows);
    dsa_indexer_select_topk_fast_kernel<<<n_rows, 256>>>(
        d_scores, d_out_fast, d_len_fast, pos_start, stride, kTopk, n_rows);
    { cudaError_t e = cudaDeviceSynchronize();
      if (e != cudaSuccess) std::fprintf(stderr, "SYNC FAIL case seq=%d pos=%d rows=%d: %s\n", seq_len, pos_start, n_rows, cudaGetErrorString(e));
      CHECK(e == cudaSuccess); }

    std::vector<int32_t> out_old(static_cast<size_t>(n_rows) * kTopk), out_new = out_old, out_fast = out_old;
    std::vector<int32_t> len_old(n_rows), len_new(n_rows), len_fast(n_rows);
    CHECK(cudaMemcpy(out_old.data(), d_out_old, out_old.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(out_new.data(), d_out_new, out_new.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_old.data(), d_len_old, n_rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_new.data(), d_len_new, n_rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(out_fast.data(), d_out_fast, out_fast.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_fast.data(), d_len_fast, n_rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    if (std::memcmp(out_old.data(), out_fast.data(), out_old.size() * 4) != 0) {
        for (int t = 0; t < n_rows; ++t) {
            const int32_t* a = &out_old[static_cast<size_t>(t) * kTopk];
            const int32_t* b = &out_fast[static_cast<size_t>(t) * kTopk];
            int set_diff = 0, order_diff = -1;
            for (int i = 0; i < kTopk; ++i) {
                if (a[i] != b[i] && order_diff < 0) order_diff = i;
                bool found = false;
                for (int j = 0; j < kTopk; ++j) if (a[i] == b[j]) { found = true; break; }
                if (!found) ++set_diff;
            }
            std::fprintf(stderr, "FAST row %d: order_diff_at=%d set_only_in_old=%d len_old=%d len_fast=%d\n",
                         t, order_diff, set_diff, len_old[t], len_fast[t]);
            if (order_diff >= 0) {
                int lo = order_diff > 2 ? order_diff - 2 : 0;
                for (int i = lo; i < lo + 10; ++i)
                    std::fprintf(stderr, "  i=%d old=%d fast=%d\n", i, a[i], b[i]);
            }
        }
    }
    CHECK(std::memcmp(out_old.data(), out_fast.data(), out_old.size() * 4) == 0);
    CHECK(std::memcmp(len_old.data(), len_fast.data(), n_rows * 4) == 0);
    CHECK(std::memcmp(len_old.data(), len_new.data(), n_rows * 4) == 0);
    if (std::memcmp(out_old.data(), out_new.data(), out_old.size() * 4) != 0) {
        for (int t = 0; t < n_rows; ++t) {
            const int32_t* a = &out_old[static_cast<size_t>(t) * kTopk];
            const int32_t* b = &out_new[static_cast<size_t>(t) * kTopk];
            int set_diff = 0, order_diff = -1;
            for (int i = 0; i < kTopk; ++i) {
                if (a[i] != b[i] && order_diff < 0) order_diff = i;
                bool found = false;
                for (int j = 0; j < kTopk; ++j) if (a[i] == b[j]) { found = true; break; }
                if (!found) ++set_diff;
            }
            std::fprintf(stderr, "row %d: order_diff_at=%d set_only_in_old=%d\n", t, order_diff, set_diff);
            std::fprintf(stderr, "  old[%d..]: %d %d %d %d %d\n", std::max(0, order_diff),
                         a[std::max(0, order_diff)], a[std::max(0, order_diff) + 1], a[std::max(0, order_diff) + 2],
                         a[std::max(0, order_diff) + 3], a[std::max(0, order_diff) + 4]);
            std::fprintf(stderr, "  new[%d..]: %d %d %d %d %d\n", std::max(0, order_diff),
                         b[std::max(0, order_diff)], b[std::max(0, order_diff) + 1], b[std::max(0, order_diff) + 2],
                         b[std::max(0, order_diff) + 3], b[std::max(0, order_diff) + 4]);
        }
    }
    CHECK(std::memcmp(out_old.data(), out_new.data(), out_old.size() * 4) == 0);

    cudaFree(d_scores); cudaFree(d_bounds);
    cudaFree(d_out_old); cudaFree(d_out_new); cudaFree(d_len_old); cudaFree(d_len_new);
    cudaFree(d_out_fast); cudaFree(d_len_fast);
    std::printf("[PASS] select seq_len=%d pos_start=%d rows=%d kind=%d\n", seq_len, pos_start, n_rows, kind);
    std::fflush(stdout);
}

void run_score_case(int bt, int pos_start, bool paged, Rng& rng) {
    const int cur_end = pos_start + bt;
    const int stride = (cur_end + 15) & ~15;
    const int bm_stride = (cur_end + kBlockKeys - 1) / kBlockKeys;

    std::vector<uint8_t> h_q(static_cast<size_t>(bt) * 512);
    std::vector<float> h_w(static_cast<size_t>(bt) * 4);
    std::vector<uint8_t> h_k(static_cast<size_t>(cur_end) * 128);
    std::vector<float> h_ks(cur_end);
    std::vector<float> h_scores(static_cast<size_t>(bt) * stride, 123.456f);
    std::vector<float> h_bm(static_cast<size_t>(bt) * bm_stride, -8.8e-38f);
    for (auto& b : h_q) b = static_cast<uint8_t>(rng.uni_int(0, 254));
    for (auto& b : h_k) b = static_cast<uint8_t>(rng.uni_int(0, 254));
    for (auto& f : h_w) f = rng.uni(-1.0f, 1.0f);
    for (auto& f : h_ks) f = rng.uni(0.01f, 1.0f);
    std::vector<int32_t> h_pt;
    if (paged) {
        // Distinct physical pages per logical page (non-identity).
        h_pt.assign((cur_end + 63) / 64, 0);
        std::vector<int> phys(h_pt.size());
        for (size_t i = 0; i < phys.size(); ++i) phys[i] = static_cast<int>(i * 2 + 1);
        for (size_t i = 0; i < h_pt.size(); ++i) h_pt[i] = phys[i];
        h_k.resize(static_cast<size_t>(h_pt.back() + 1) * 64 * 128);
        for (auto& b : h_k) b = static_cast<uint8_t>(rng.uni_int(0, 254));
        h_ks.resize(static_cast<size_t>(h_pt.back() + 1) * 64);
        for (auto& f : h_ks) f = rng.uni(0.01f, 1.0f);
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_s16 = nullptr, *d_s32 = nullptr, *d_bm16 = nullptr, *d_bm32 = nullptr;
    int32_t* d_pt = nullptr;
    auto alloc = [](void** p, size_t n) { CHECK(cudaMalloc(p, n) == cudaSuccess); };
    alloc(reinterpret_cast<void**>(&d_q), h_q.size());
    alloc(reinterpret_cast<void**>(&d_w), h_w.size() * 4);
    alloc(reinterpret_cast<void**>(&d_k), h_k.size());
    alloc(reinterpret_cast<void**>(&d_ks), h_ks.size() * 4);
    alloc(reinterpret_cast<void**>(&d_s16), h_scores.size() * 4);
    alloc(reinterpret_cast<void**>(&d_s32), h_scores.size() * 4);
    alloc(reinterpret_cast<void**>(&d_bm16), h_bm.size() * 4);
    alloc(reinterpret_cast<void**>(&d_bm32), h_bm.size() * 4);
    if (paged) alloc(reinterpret_cast<void**>(&d_pt), h_pt.size() * 4);
    CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    if (paged) CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);

    CHECK(cudaMemset(d_s16, 0x7b, h_scores.size() * 4) == cudaSuccess);
    CHECK(cudaMemset(d_s32, 0x7b, h_scores.size() * 4) == cudaSuccess);
    CHECK(cudaMemset(d_bm16, 0x80, h_bm.size() * 4) == cudaSuccess);
    CHECK(cudaMemset(d_bm32, 0x80, h_bm.size() * 4) == cudaSuccess);

    dim3 g16((cur_end + 63) / 64, (bt + 15) / 16);
    dim3 g32((cur_end + 63) / 64, (bt + 31) / 32);
    dim3 g64((cur_end + 63) / 64, (bt + 63) / 64);
    dsa_indexer_score_tc_prefill_kernel<16><<<g16, 128>>>(
        d_q, d_w, d_k, d_ks, d_s16, pos_start, stride, bt, d_pt, d_bm16, bm_stride);
    dsa_indexer_score_tc_prefill_kernel<32><<<g32, 256>>>(
        d_q, d_w, d_k, d_ks, d_s32, pos_start, stride, bt, d_pt, d_bm32, bm_stride);
    float *d_s64 = nullptr, *d_bm64 = nullptr;
    alloc(reinterpret_cast<void**>(&d_s64), h_scores.size() * 4);
    alloc(reinterpret_cast<void**>(&d_bm64), h_bm.size() * 4);
    CHECK(cudaMemset(d_s64, 0x7b, h_scores.size() * 4) == cudaSuccess);
    CHECK(cudaMemset(d_bm64, 0x80, h_bm.size() * 4) == cudaSuccess);
    dsa_indexer_score_tc_prefill_kernel<64><<<g64, 512>>>(
        d_q, d_w, d_k, d_ks, d_s64, pos_start, stride, bt, d_pt, d_bm64, bm_stride);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> s16(h_scores.size()), s32(h_scores.size()), s64(h_scores.size());
    std::vector<float> b16(h_bm.size()), b32(h_bm.size()), b64(h_bm.size());
    CHECK(cudaMemcpy(s16.data(), d_s16, s16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(s32.data(), d_s32, s32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(b16.data(), d_bm16, b16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(b32.data(), d_bm32, b32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(s64.data(), d_s64, s64.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(b64.data(), d_bm64, b64.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(s16.data(), s32.data(), s16.size() * 4) == 0);
    CHECK(std::memcmp(b16.data(), b32.data(), b16.size() * 4) == 0);
    CHECK(std::memcmp(s16.data(), s64.data(), s16.size() * 4) == 0);
    CHECK(std::memcmp(b16.data(), b64.data(), b16.size() * 4) == 0);

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks);
    cudaFree(d_s16); cudaFree(d_s32); cudaFree(d_bm16); cudaFree(d_bm32);
    cudaFree(d_s64); cudaFree(d_bm64);
    if (paged) cudaFree(d_pt);
    std::printf("[PASS] score bt=%d pos_start=%d paged=%d\n", bt, pos_start, (int)paged);
}

// Full certified-streaming pipeline (pilot -> tau -> compact -> repair) vs the
// legacy row path (score kernel + radix selector), bitwise. force_mode drives
// the fault-injection thresholds (1: underflow, 2: overflow) to exercise repair.
void run_pipeline_case(int bt, int pos_start, bool paged, int force_mode, Rng& rng,
                       int cand_cap = 8192) {
    const int cur_end = pos_start + bt;
    const int stride = (cur_end + 15) & ~15;
    constexpr int kPilotStride = 3328;

    std::vector<uint8_t> h_q(static_cast<size_t>(bt) * 512);
    std::vector<float> h_w(static_cast<size_t>(bt) * 4);
    std::vector<uint8_t> h_k(static_cast<size_t>(cur_end) * 128);
    std::vector<float> h_ks(cur_end);
    for (auto& b : h_q) b = static_cast<uint8_t>(rng.uni_int(0, 254));
    for (auto& b : h_k) b = static_cast<uint8_t>(rng.uni_int(0, 254));
    for (auto& f : h_w) f = rng.uni(-1.0f, 1.0f);
    for (auto& f : h_ks) f = rng.uni(0.01f, 1.0f);
    std::vector<int32_t> h_pt;
    if (paged) {
        h_pt.assign((cur_end + 63) / 64, 0);
        for (size_t i = 0; i < h_pt.size(); ++i) h_pt[i] = static_cast<int>(i * 2 + 1);
        h_k.resize(static_cast<size_t>(h_pt.back() + 1) * 64 * 128);
        for (auto& b : h_k) b = static_cast<uint8_t>(rng.uni_int(0, 254));
        h_ks.resize(static_cast<size_t>(h_pt.back() + 1) * 64);
        for (auto& f : h_ks) f = rng.uni(0.01f, 1.0f);
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr;
    int32_t* d_pt = nullptr;
    int32_t *d_out_old = nullptr, *d_out_new = nullptr, *d_len_old = nullptr, *d_len_new = nullptr;
    float *d_pilot = nullptr;
    uint32_t* d_tau = nullptr;
    unsigned char* d_repair = nullptr;
    uint64_t* d_cand = nullptr;
    unsigned int* d_cnt = nullptr;
    auto alloc = [](void** p, size_t n) { CHECK(cudaMalloc(p, n) == cudaSuccess); };
    alloc(reinterpret_cast<void**>(&d_q), h_q.size());
    alloc(reinterpret_cast<void**>(&d_w), h_w.size() * 4);
    alloc(reinterpret_cast<void**>(&d_k), h_k.size());
    alloc(reinterpret_cast<void**>(&d_ks), h_ks.size() * 4);
    alloc(reinterpret_cast<void**>(&d_scores), (size_t)bt * stride * 4);
    alloc(reinterpret_cast<void**>(&d_out_old), (size_t)bt * kTopk * 4);
    alloc(reinterpret_cast<void**>(&d_out_new), (size_t)bt * kTopk * 4);
    alloc(reinterpret_cast<void**>(&d_len_old), (size_t)bt * 4);
    alloc(reinterpret_cast<void**>(&d_len_new), (size_t)bt * 4);
    alloc(reinterpret_cast<void**>(&d_pilot), (size_t)bt * kPilotStride * 4);
    alloc(reinterpret_cast<void**>(&d_tau), (size_t)bt * 4);
    alloc(reinterpret_cast<void**>(&d_repair), (size_t)bt);
    alloc(reinterpret_cast<void**>(&d_cand), (size_t)bt * cand_cap * 8);
    alloc(reinterpret_cast<void**>(&d_cnt), (size_t)bt * 4);
    if (paged) alloc(reinterpret_cast<void**>(&d_pt), h_pt.size() * 4);
    CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    if (paged) CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemset(d_out_old, 0xFF, (size_t)bt * kTopk * 4) == cudaSuccess);
    CHECK(cudaMemset(d_out_new, 0xFF, (size_t)bt * kTopk * 4) == cudaSuccess);

    // Reference: legacy row path (score kernel <64> + radix select).
    dim3 g64((cur_end + 63) / 64, (bt + 63) / 64);
    dsa_indexer_score_tc_prefill_kernel<64><<<g64, 512>>>(
        d_q, d_w, d_k, d_ks, d_scores, pos_start, stride, bt, d_pt, nullptr, 0);
    dsa_indexer_select_topk_kernel<<<bt, 256>>>(
        d_scores, d_out_old, d_len_old, pos_start, stride, kTopk, bt);

    // Candidate: certified streaming pipeline.
    launch_indexer_streaming_select(
        d_q, d_w, d_k, d_ks, d_scores, stride, pos_start, bt, kTopk, d_pt,
        IdxStreamSelBufs{d_pilot, kPilotStride, d_tau, d_repair, d_cand, cand_cap, d_cnt},
        d_out_new, d_len_new, force_mode, nullptr);

    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<int32_t> out_old((size_t)bt * kTopk), out_new = out_old;
    std::vector<int32_t> len_old(bt), len_new(bt);
    CHECK(cudaMemcpy(out_old.data(), d_out_old, out_old.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(out_new.data(), d_out_new, out_new.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_old.data(), d_len_old, (size_t)bt * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_new.data(), d_len_new, (size_t)bt * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(len_old.data(), len_new.data(), (size_t)bt * 4) == 0);
    if (std::memcmp(out_old.data(), out_new.data(), out_old.size() * 4) != 0) {
        std::fprintf(stderr, "PIPE bt=%d pos=%d paged=%d force=%d MISMATCH\n", bt, pos_start, (int)paged, force_mode);
    }
    CHECK(std::memcmp(out_old.data(), out_new.data(), out_old.size() * 4) == 0);

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks); cudaFree(d_scores);
    cudaFree(d_pt); cudaFree(d_out_old); cudaFree(d_out_new); cudaFree(d_len_old); cudaFree(d_len_new);
    cudaFree(d_pilot); cudaFree(d_tau); cudaFree(d_repair); cudaFree(d_cand); cudaFree(d_cnt);
    std::printf("[PASS] pipeline bt=%d pos_start=%d paged=%d force=%d cand_cap=%d\n",
                bt, pos_start, (int)paged, force_mode, cand_cap);
}

// v10.6 DoSA++ page-bound pruned + large-tile (bt up to 4096, chunked score_rows) streaming
// indexer vs brute-force exact top-2048 reference on 32K..262K sequences!
void run_dosa_pipeline_case(int bt, int pos_start, bool paged, int force_mode, Rng& rng,
                            int score_rows = 256, bool clustered_pages = true) {
    const int cur_end = pos_start + bt;
    const int stride = (cur_end + 15) & ~15;
    const int num_log_pages = (cur_end + 63) / 64;
    constexpr int kPilotStride = 3328;
    constexpr int kCandCap = 8192;

    std::vector<uint8_t> h_q(static_cast<size_t>(bt) * 512);
    std::vector<float> h_w(static_cast<size_t>(bt) * 4);
    for (auto& b : h_q) b = static_cast<uint8_t>(rng.uni_int(0, 126)); // positive & small FP8 E4M3 values
    if (!clustered_pages) {
        for (auto& b : h_q) b = static_cast<uint8_t>(rng.uni_int(0, 254)); // full signed range
    }
    for (int t = 0; t < bt; ++t) {
        h_w[static_cast<size_t>(t) * 4 + 0] = rng.uni(0.2f, 1.0f);
        h_w[static_cast<size_t>(t) * 4 + 1] = rng.uni(-0.5f, 1.0f); // exercise negative w_tilde too!
        h_w[static_cast<size_t>(t) * 4 + 2] = rng.uni(0.1f, 1.0f);
        h_w[static_cast<size_t>(t) * 4 + 3] = rng.uni(-0.8f, 0.8f);
    }

    std::vector<int32_t> h_pt;
    int num_phys_pages = num_log_pages;
    if (paged) {
        h_pt.resize(num_log_pages);
        // Non-identity reversed/strided physical page table to stress paging!
        for (int p = 0; p < num_log_pages; ++p) h_pt[p] = (num_log_pages - 1 - p) * 2 + 1;
        num_phys_pages = num_log_pages * 2 + 1;
    }

    std::vector<uint8_t> h_k(static_cast<size_t>(num_phys_pages) * 64 * 128, 0u);
    std::vector<float> h_ks(static_cast<size_t>(num_phys_pages) * 64, 0.01f);
    for (int lp = 0; lp < num_log_pages; ++lp) {
        const int pp = paged ? h_pt[lp] : lp;
        // Make ~10% of pages high-scale "hot" pages so DoSA++ provably prunes >70% of cold pages!
        const bool hot = !clustered_pages || ((lp % 11) == 0) || (lp >= num_log_pages - 40);
        const float sc_lo = hot ? 0.5f : 0.005f;
        const float sc_hi = hot ? 2.0f : 0.02f;
        for (int off = 0; off < 64; ++off) {
            const int ps = pp * 64 + off;
            h_ks[ps] = rng.uni(sc_lo, sc_hi);
            uint8_t* kp = &h_k[static_cast<size_t>(ps) * 128];
            for (int d = 0; d < 128; ++d) {
                kp[d] = static_cast<uint8_t>(rng.uni_int(0, 254));
            }
        }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr, *d_pilot = nullptr;
    __half2* d_mm = nullptr;
    int32_t *d_pt = nullptr, *d_out_old = nullptr, *d_out_new = nullptr;
    int32_t *d_len_old = nullptr, *d_len_new = nullptr;
    uint32_t* d_tau = nullptr;
    unsigned char* d_repair = nullptr;
    uint64_t* d_cand = nullptr;
    unsigned int *d_cnt = nullptr, *d_any_rep = nullptr;
    auto alloc = [](void** p, size_t n) { CHECK(cudaMalloc(p, n) == cudaSuccess); };
    const int eff_score_rows = (score_rows > 0 && score_rows < bt) ? score_rows : bt;
    alloc(reinterpret_cast<void**>(&d_q), h_q.size());
    alloc(reinterpret_cast<void**>(&d_w), h_w.size() * 4);
    alloc(reinterpret_cast<void**>(&d_k), h_k.size());
    alloc(reinterpret_cast<void**>(&d_ks), h_ks.size() * 4);
    alloc(reinterpret_cast<void**>(&d_mm), static_cast<size_t>(num_phys_pages) * 128 * sizeof(__half2));
    alloc(reinterpret_cast<void**>(&d_scores), static_cast<size_t>(eff_score_rows) * stride * 4);
    alloc(reinterpret_cast<void**>(&d_out_old), static_cast<size_t>(bt) * kTopk * 4);
    alloc(reinterpret_cast<void**>(&d_out_new), static_cast<size_t>(bt) * kTopk * 4);
    alloc(reinterpret_cast<void**>(&d_len_old), static_cast<size_t>(bt) * 4);
    alloc(reinterpret_cast<void**>(&d_len_new), static_cast<size_t>(bt) * 4);
    alloc(reinterpret_cast<void**>(&d_pilot), static_cast<size_t>(bt) * kPilotStride * 4);
    alloc(reinterpret_cast<void**>(&d_tau), static_cast<size_t>(bt) * 4);
    alloc(reinterpret_cast<void**>(&d_repair), static_cast<size_t>(bt));
    alloc(reinterpret_cast<void**>(&d_cand), static_cast<size_t>(bt) * kCandCap * 8);
    alloc(reinterpret_cast<void**>(&d_cnt), static_cast<size_t>(bt) * 4);
    alloc(reinterpret_cast<void**>(&d_any_rep), sizeof(unsigned int));
    if (paged) alloc(reinterpret_cast<void**>(&d_pt), h_pt.size() * 4);

    CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    if (paged) CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemset(d_out_old, 0xFF, static_cast<size_t>(bt) * kTopk * 4) == cudaSuccess);
    CHECK(cudaMemset(d_out_new, 0xFF, static_cast<size_t>(bt) * kTopk * 4) == cudaSuccess);

    // Build exact directed-rounding DoSA++ page bounds [num_phys_pages, 128]
    test_build_dosa_page_minmax_kernel<<<num_log_pages, 128>>>(d_k, d_ks, d_mm, cur_end, d_pt);

    // Reference: brute-force exact score + radix select in chunks of eff_score_rows
    for (int r0 = 0; r0 < bt; r0 += eff_score_rows) {
        const int rc = std::min(eff_score_rows, bt - r0);
        const int r_end = pos_start + r0 + rc;
        dim3 g64((r_end + 63) / 64, (rc + 63) / 64);
        dsa_indexer_score_tc_prefill_kernel<64><<<g64, 512>>>(
            d_q + static_cast<size_t>(r0) * 512,
            d_w + static_cast<size_t>(r0) * 4,
            d_k, d_ks, d_scores, pos_start + r0, stride, rc, d_pt, nullptr, 0);
        dsa_indexer_select_topk_kernel<<<rc, 256>>>(
            d_scores,
            d_out_old + static_cast<size_t>(r0) * kTopk,
            d_len_old + r0, pos_start + r0, stride, kTopk, rc);
    }

    // Candidate: DoSA++ pruned streaming select (with chunked repair via score_rows!)
    launch_indexer_streaming_select(
        d_q, d_w, d_k, d_ks, d_scores, stride, pos_start, bt, kTopk, d_pt,
        IdxStreamSelBufs{d_pilot, kPilotStride, d_tau, d_repair, d_cand, kCandCap, d_cnt, d_any_rep, eff_score_rows},
        d_out_new, d_len_new, force_mode, nullptr, d_mm);

    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<int32_t> out_old(static_cast<size_t>(bt) * kTopk), out_new = out_old;
    std::vector<int32_t> len_old(bt), len_new(bt);
    CHECK(cudaMemcpy(out_old.data(), d_out_old, out_old.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(out_new.data(), d_out_new, out_new.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_old.data(), d_len_old, static_cast<size_t>(bt) * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(len_new.data(), d_len_new, static_cast<size_t>(bt) * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(len_old.data(), len_new.data(), static_cast<size_t>(bt) * 4) == 0);
    if (std::memcmp(out_old.data(), out_new.data(), out_old.size() * 4) != 0) {
        for (int t = 0; t < bt; ++t) {
            const int32_t* a = &out_old[static_cast<size_t>(t) * kTopk];
            const int32_t* b = &out_new[static_cast<size_t>(t) * kTopk];
            if (std::memcmp(a, b, kTopk * 4) != 0) {
                std::fprintf(stderr, "DOSA PIPE MISMATCH row=%d bt=%d pos=%d paged=%d force=%d\n",
                             t, bt, pos_start, (int)paged, force_mode);
                break;
            }
        }
    }
    CHECK(std::memcmp(out_old.data(), out_new.data(), out_old.size() * 4) == 0);

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks); cudaFree(d_mm);
    cudaFree(d_scores); cudaFree(d_pt); cudaFree(d_out_old); cudaFree(d_out_new);
    cudaFree(d_len_old); cudaFree(d_len_new); cudaFree(d_pilot); cudaFree(d_tau);
    cudaFree(d_repair); cudaFree(d_cand); cudaFree(d_cnt); cudaFree(d_any_rep);
    std::printf("[PASS] dosa_pipeline bt=%d pos_start=%d paged=%d force=%d score_rows=%d\n",
                bt, pos_start, (int)paged, force_mode, eff_score_rows);
    std::fflush(stdout);
}

// v10.6 G=4 Split-Q Physical-Slot Sorted Sparse-MQA vs G=2 Split-Q reference!
void run_sparse_mqa_v106_case(int T_sparse, int kv_len, bool paged, int q_row_stride,
                              bool disjoint_max_union, Rng& rng) {
    const int num_log_pages = (kv_len + 63) / 64;
    std::vector<int32_t> h_pt;
    int num_phys_pages = num_log_pages;
    if (paged) {
        h_pt.resize(num_log_pages);
        for (int p = 0; p < num_log_pages; ++p) h_pt[p] = (num_log_pages - 1 - p) * 2 + 1;
        num_phys_pages = num_log_pages * 2 + 1;
    }

    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T_sparse) * q_row_stride);
    for (auto& v : h_q) v = __float2bfloat16(rng.uni(-1.5f, 1.5f));

    std::vector<Fp8KvRow528> h_kv(static_cast<size_t>(num_phys_pages) * 64);
    for (auto& row : h_kv) {
        for (int d = 0; d < 256; ++d) {
            row.k_fp8[d] = static_cast<uint8_t>(rng.uni_int(0, 120));
            row.v_fp8[d] = static_cast<uint8_t>(rng.uni_int(0, 120));
        }
        row.scale_k[0] = rng.uni(0.02f, 0.25f);
        row.scale_k[1] = rng.uni(0.02f, 0.25f);
        row.scale_v[0] = rng.uni(0.02f, 0.25f);
        row.scale_v[1] = rng.uni(0.02f, 0.25f);
    }

    std::vector<int32_t> h_topk(static_cast<size_t>(T_sparse) * kTopk, -1);
    std::vector<int32_t> h_lens(T_sparse, 0);
    for (int r = 0; r < T_sparse; ++r) {
        const int len = std::min(kTopk, kv_len);
        h_lens[r] = len;
        if (disjoint_max_union && kv_len >= 4 * kTopk) {
            // Stress 8192-key max disjoint union across every 4-query group (unsorted order!)
            const int base = (r & 3) * kTopk;
            for (int i = 0; i < len; ++i) {
                h_topk[static_cast<size_t>(r) * kTopk + i] = base + ((i * 73) % len);
            }
        } else {
            // Realistic ~65% overlap between adjacent queries + shuffled order
            const int shared_n = len * 2 / 3;
            for (int i = 0; i < shared_n; ++i) {
                h_topk[static_cast<size_t>(r) * kTopk + i] = (i * 13) % kv_len;
            }
            for (int i = shared_n; i < len; ++i) {
                h_topk[static_cast<size_t>(r) * kTopk + i] = ((r * 997 + i * 29) % kv_len);
            }
            std::shuffle(&h_topk[static_cast<size_t>(r) * kTopk],
                         &h_topk[static_cast<size_t>(r) * kTopk + len], rng.gen);
        }
    }

    __nv_bfloat16 *d_q = nullptr, *d_o_ref = nullptr, *d_o_new = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    int32_t *d_topk = nullptr, *d_lens = nullptr, *d_pt = nullptr;
    auto alloc = [](void** p, size_t n) { CHECK(cudaMalloc(p, n) == cudaSuccess); };
    alloc(reinterpret_cast<void**>(&d_q), h_q.size() * sizeof(__nv_bfloat16));
    alloc(reinterpret_cast<void**>(&d_kv), h_kv.size() * sizeof(Fp8KvRow528));
    alloc(reinterpret_cast<void**>(&d_topk), h_topk.size() * 4);
    alloc(reinterpret_cast<void**>(&d_lens), h_lens.size() * 4);
    alloc(reinterpret_cast<void**>(&d_o_ref), static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16));
    alloc(reinterpret_cast<void**>(&d_o_new), static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16));
    if (paged) alloc(reinterpret_cast<void**>(&d_pt), h_pt.size() * 4);

    CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(Fp8KvRow528), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    if (paged) CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);

    // Reference: G=2 Split-Q HMMA
    launch_dsa_sparse_mqa_union_g2_prefill(
        d_q, d_kv, d_topk, d_lens, d_o_ref, kTopk, T_sparse, d_pt, nullptr, q_row_stride, kv_len);

    // Candidate: directly test G=4 Split-Q v10.6 kernel (and launcher when T_sparse >= 64)
    if (T_sparse >= 64) {
        launch_dsa_sparse_mqa_prefill_v106(
            d_q, d_kv, d_topk, d_lens, d_o_new, kTopk, T_sparse, d_pt, nullptr, q_row_stride, kv_len);
    } else {
        dsa_sparse_mqa_splitq_g4_hmma_v106_kernel<<<(T_sparse + 3) / 4, 256>>>(
            d_q, d_kv, d_topk, d_lens, d_o_new, kTopk, T_sparse, kv_len, d_pt, q_row_stride);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<__nv_bfloat16> o_ref(static_cast<size_t>(T_sparse) * 4096), o_new = o_ref;
    CHECK(cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(o_new.data(), d_o_new, o_new.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) == cudaSuccess);

    float max_diff = 0.0f;
    float max_rel  = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        const float a = __bfloat162float(o_ref[i]);
        const float b = __bfloat162float(o_new[i]);
        CHECK(std::isfinite(a) && std::isfinite(b));
        const float d = fabsf(a - b);
        const float denom = fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
        max_diff = fmaxf(max_diff, d);
        max_rel  = fmaxf(max_rel, d / denom);
    }
    if (max_rel > 1.5e-2f) {
        std::fprintf(stderr, "MQA v10.6 FAIL T=%d kv=%d paged=%d stride=%d disj=%d max_diff=%.6f max_rel=%.6f\n",
                     T_sparse, kv_len, (int)paged, q_row_stride, (int)disjoint_max_union, max_diff, max_rel);
    }
    CHECK(max_rel <= 1.5e-2f);

    cudaFree(d_q); cudaFree(d_kv); cudaFree(d_topk); cudaFree(d_lens);
    cudaFree(d_o_ref); cudaFree(d_o_new); cudaFree(d_pt);
    std::printf("[PASS] sparse_mqa_v106 T=%d kv=%d paged=%d q_stride=%d disj=%d max_diff=%.6f max_rel=%.6f\n",
                T_sparse, kv_len, (int)paged, q_row_stride, (int)disjoint_max_union, max_diff, max_rel);
    std::fflush(stdout);
}

} // namespace

int main() {
    Rng rng(20261223u);
    for (int kind = 0; kind < 6; ++kind) {
        run_select_case(100, 0, 2, kind, rng);              // seq_len <= topk short-circuit
        run_select_case(8192, 8188, 4, kind, rng);          // radix SMEM path boundary
        run_select_case(8193, 8190, 3, kind, rng);          // first shortlist-eligible rows
        run_select_case(20000, 19996, 4, kind, rng);
        run_select_case(100000, 99996, 4, kind, rng);
        run_select_case(262144, 262140, 4, kind, rng);
        run_select_case(20000, 7000, 2, kind, rng);         // mid-prompt tile rows
        run_select_case(20000, 7000, 2, kind, rng, true);   // padded score_stride > causal row
        run_select_case(8192, 8188, 4, kind, rng, true);    // padded radix boundary
    }
    run_select_case(1048576, 1048572, 2, 0, rng);           // shortlist kMaxBlocks=256 boundary
    run_select_case(1048576, 1048572, 2, 2, rng);           // 1M all-equal ties
    for (int bt : {16, 25, 256}) {
        run_score_case(bt, 0, false, rng);
        run_score_case(bt, 1000, true, rng);
        run_score_case(bt, 50000, true, rng);
    }
    for (int force : {0, 1, 2}) {
        run_pipeline_case(32, 0, false, force, rng);
        run_pipeline_case(32, 8188, false, force, rng);      // rows over the topk boundary
        run_pipeline_case(48, 20000, true, force, rng);      // mid-prompt, paged
        run_pipeline_case(64, 100000, true, force, rng);     // long rows -> pilot + compact
        run_pipeline_case(256, 30000, false, force, rng);    // full tile
    }
    run_pipeline_case(8, 8200, false, 0, rng);              // T < 16 streaming path
    run_pipeline_case(8, 8200, true, 2, rng);               // T < 16 paged + overflow repair
    run_pipeline_case(64, 100000, true, 0, rng, 4096);      // compact<4096> template path
    run_pipeline_case(32, 30000, false, 0, rng, 2048);      // cand_stride < template cap
    run_pipeline_case(64, 100000, true, 0, rng, 16384);     // cand_stride > 8192 tiled striding

    // v10.6 DoSA++ Page-Bound Pruned Streaming Select + Large-Tile (bt=2048/4096) Equivalence!
    run_dosa_pipeline_case(48, 32768, true, 0, rng, 256, true);     // T < 64 DoSA++ paged 32K
    run_dosa_pipeline_case(256, 32768, false, 0, rng, 256, true);   // 32K contiguous DoSA++
    run_dosa_pipeline_case(256, 32768, true, 0, rng, 256, false);   // 32K paged uniform DoSA++
    run_dosa_pipeline_case(512, 65536, true, 0, rng, 256, true);    // 64K paged kTileGrp=64 DoSA++
    run_dosa_pipeline_case(256, 131072, true, 0, rng, 256, true);   // 131K paged DoSA++
    run_dosa_pipeline_case(128, 262144, true, 0, rng, 256, true);   // 262K paged DoSA++
    run_dosa_pipeline_case(128, 262144, true, 1, rng, 256, true);   // 262K DoSA++ underflow repair
    run_dosa_pipeline_case(128, 262144, true, 2, rng, 256, true);   // 262K DoSA++ overflow repair
    run_dosa_pipeline_case(2048, 32768, true, 0, rng, 256, true);   // bt=2048 large-tile DoSA++
    run_dosa_pipeline_case(2048, 32768, true, 1, rng, 256, true);   // bt=2048 chunked underflow repair
    run_dosa_pipeline_case(4096, 32768, true, 0, rng, 256, true);   // bt=4096 large-tile DoSA++
    run_dosa_pipeline_case(4096, 32768, true, 2, rng, 256, true);   // bt=4096 chunked overflow repair

    // v10.6 G=4 Split-Q Physical-Slot Sorted Sparse-MQA Equivalence!
    for (int t_sp : {1, 2, 3, 4, 5, 7, 64, 67}) {
        run_sparse_mqa_v106_case(t_sp, 16384, (t_sp & 1) != 0, 4096, false, rng);
    }
    run_sparse_mqa_v106_case(68, 32768, true, 4608, false, rng);    // strided Q (4608) + paged
    run_sparse_mqa_v106_case(64, 16384, true, 4096, true, rng);     // 8192-key max disjoint union!
    std::printf("ALL TOPK/SCORE/DOSA/MQA-V106 EQUIVALENCE TESTS PASSED!\n");
    return 0;
}
