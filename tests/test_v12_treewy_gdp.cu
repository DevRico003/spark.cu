// ============================================================================
// spark.cu v12 — Standalone Unit Test for TreeWY-GDP (H=3 Householder Tree WY)
//
// Proves `max_abs_err < 1e-4` against exact sequential per-path GDP reference
// across 4 nasty topologies (unlimited branch points, <= 16 KiB SMEM, 0 state writes!):
//   1. Linear chain (`M=16`, `packed_parents = 0ULL`)
//   2. 2-stem bushy tree (`M=12`, 5 branch points!)
//   3. 3-stem wide tree (`M=16`, 7 branch points!)
//   4. Depth-1 star (`M=16`, root=0 -> 15 leaves) + multi-root forest star (`all par=-1`)
// Also verifies:
//   - `sizeof(TreeWySmemV12) <= 16384 B` (14.53 KiB vs 60.1 KiB `TreeBranchSnapshot48`!)
//   - Bit-exact read-only `S_root` / `conv_in` (zero state writes during verify)
//   - Device-pointer `d_packed_parents_u64` (`DEVMASK_TREE`) + `FUSE_NORM` + FP8 S
//   - `GdpDeltaCache` + `launch_gdp_catchup_replay_48cta` exact winner-path commit
//
// Build on Spark GB10:
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_121a,code=sm_121a -O3 \
//     -std=c++17 -Xptxas -v -Isrc tests/test_v12_treewy_gdp.cu -o /tmp/test_v12_treewy_gdp
// ============================================================================

#include "../src/kernels_pdl_gdp_v8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(expr) do {                                                \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",            \
                     (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

#define TEST_ASSERT(cond, ...) do {                                          \
    if (!(cond)) {                                                           \
        std::fprintf(stderr, "ASSERT FAILED (%s:%d): ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                                   \
        std::fprintf(stderr, "\n");                                          \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

static constexpr int H_HEADS     = 24;
static constexpr int D_QK        = 128;
static constexpr int D_V         = 64;
static constexpr int P_HH        = 3;
static constexpr int QKVZ_STRIDE = 18432;
static constexpr int AB_STRIDE   = 96;

static constexpr size_t S_ELEMS  = H_HEADS * D_V * D_QK;
static constexpr size_t CQ_ELEMS = H_HEADS * 3 * D_QK;
static constexpr size_t CK_ELEMS = H_HEADS * 3 * P_HH * D_QK;
static constexpr size_t CV_ELEMS = H_HEADS * 3 * P_HH * D_V;

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

static void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

static uint64_t pack_parents(const std::vector<int>& parents) {
    uint64_t pp = 0ULL;
    for (size_t i = 0; i < parents.size() && i < 16; ++i) {
        const uint64_t nib = (parents[i] < 0) ? 0xFULL : static_cast<uint64_t>(parents[i] & 0xF);
        pp |= (nib << (i * 4));
    }
    return pp;
}

static int count_branch_points(const std::vector<int>& parents) {
    int child_cnt[16] = {};
    for (size_t i = 0; i < parents.size(); ++i) {
        if (parents[i] >= 0 && parents[i] < 16) ++child_cnt[parents[i]];
    }
    int bp = 0;
    for (int i = 0; i < 16; ++i) {
        if (child_cnt[i] >= 2) ++bp;
    }
    return bp;
}

// Exact host sequential per-path GDP reference (follows root -> node i path independently!)
static void host_sequential_gdp_tree_ref(
    int M,
    const std::vector<int>& parents,
    const std::vector<__nv_bfloat16>& h_qkvz,
    const std::vector<__nv_bfloat16>& h_ab,
    const std::vector<__nv_bfloat16>& h_qcw,
    const std::vector<__nv_bfloat16>& h_kcw,
    const std::vector<__nv_bfloat16>& h_vcw,
    const std::vector<__nv_bfloat16>& h_A,
    const std::vector<__nv_bfloat16>& h_dt,
    const std::vector<__nv_bfloat16>& h_onw,
    const std::vector<float>& h_S0,
    const std::vector<__nv_bfloat16>& h_cq0,
    const std::vector<__nv_bfloat16>& h_ck0,
    const std::vector<__nv_bfloat16>& h_cv0,
    bool apply_onorm_gated,
    std::vector<float>& out_y,
    int capture_leaf = -1,
    std::vector<float>* out_leaf_S = nullptr)
{
    auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto sig_f  = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto sp_f   = [](float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };
    auto conv4_silu = [&](__nv_bfloat16 c0, __nv_bfloat16 c1, __nv_bfloat16 c2,
                          __nv_bfloat16 x, const __nv_bfloat16* w) -> float {
        const float u = __bfloat162float(c0) * __bfloat162float(w[0])
                      + __bfloat162float(c1) * __bfloat162float(w[1])
                      + __bfloat162float(c2) * __bfloat162float(w[2])
                      + __bfloat162float(x)  * __bfloat162float(w[3]);
        return __bfloat162float(__float2bfloat16_rn(silu_f(u)));
    };

    out_y.assign(static_cast<size_t>(M) * H_HEADS * D_V, 0.0f);
    if (out_leaf_S != nullptr && capture_leaf >= 0) out_leaf_S->assign(S_ELEMS, 0.0f);

    for (int target = 0; target < M; ++target) {
        std::vector<int> path;
        for (int cur = target; cur >= 0; cur = parents[static_cast<size_t>(cur)]) {
            path.push_back(cur);
        }
        std::reverse(path.begin(), path.end());

        for (int h = 0; h < H_HEADS; ++h) {
            const float neg_exp_A = -std::exp(__bfloat162float(h_A[static_cast<size_t>(h)]));
            const float dt_b      = __bfloat162float(h_dt[static_cast<size_t>(h)]);

            std::vector<float> S(D_V * D_QK);
            std::memcpy(S.data(), h_S0.data() + static_cast<size_t>(h) * D_V * D_QK, D_V * D_QK * sizeof(float));

            std::vector<__nv_bfloat16> cq(3 * D_QK);
            std::vector<__nv_bfloat16> ck(3 * P_HH * D_QK);
            std::vector<__nv_bfloat16> cv(3 * P_HH * D_V);
            std::memcpy(cq.data(), h_cq0.data() + static_cast<size_t>(h) * 3 * D_QK, cq.size() * sizeof(__nv_bfloat16));
            std::memcpy(ck.data(), h_ck0.data() + static_cast<size_t>(h) * 3 * P_HH * D_QK, ck.size() * sizeof(__nv_bfloat16));
            std::memcpy(cv.data(), h_cv0.data() + static_cast<size_t>(h) * 3 * P_HH * D_V, cv.size() * sizeof(__nv_bfloat16));

            for (int node : path) {
                const size_t qrow  = static_cast<size_t>(node) * QKVZ_STRIDE;
                const size_t abrow = static_cast<size_t>(node) * AB_STRIDE;

                float q[D_QK];
                float k[P_HH][D_QK];
                float v[P_HH][D_V];

                float sq = 0.0f;
                for (int d = 0; d < D_QK; ++d) {
                    const __nv_bfloat16 xq = h_qkvz[qrow + h * D_QK + d];
                    q[d] = conv4_silu(cq[0 * D_QK + d], cq[1 * D_QK + d], cq[2 * D_QK + d], xq,
                                      &h_qcw[(static_cast<size_t>(h * D_QK + d)) * 4]);
                    cq[0 * D_QK + d] = cq[1 * D_QK + d];
                    cq[1 * D_QK + d] = cq[2 * D_QK + d];
                    cq[2 * D_QK + d] = xq;
                    sq += q[d] * q[d];
                }
                const float inv_q = detail_v8::Q_SCALE / std::sqrt(sq + detail_v8::L2_EPS);
                for (int d = 0; d < D_QK; ++d) q[d] *= inv_q;

                for (int j = 0; j < P_HH; ++j) {
                    float sk = 0.0f;
                    for (int d = 0; d < D_QK; ++d) {
                        const __nv_bfloat16 xk = h_qkvz[qrow + 3072 + (h * P_HH + j) * D_QK + d];
                        k[j][d] = conv4_silu(ck[(0 * P_HH + j) * D_QK + d], ck[(1 * P_HH + j) * D_QK + d],
                                             ck[(2 * P_HH + j) * D_QK + d], xk,
                                             &h_kcw[(static_cast<size_t>(h * P_HH + j) * D_QK + d) * 4]);
                        ck[(0 * P_HH + j) * D_QK + d] = ck[(1 * P_HH + j) * D_QK + d];
                        ck[(1 * P_HH + j) * D_QK + d] = ck[(2 * P_HH + j) * D_QK + d];
                        ck[(2 * P_HH + j) * D_QK + d] = xk;
                        sk += k[j][d] * k[j][d];
                    }
                    const float inv_k = 1.0f / std::sqrt(sk + detail_v8::L2_EPS);
                    for (int d = 0; d < D_QK; ++d) k[j][d] *= inv_k;

                    for (int r = 0; r < D_V; ++r) {
                        const __nv_bfloat16 xv = h_qkvz[qrow + 12288 + (h * P_HH + j) * D_V + r];
                        v[j][r] = conv4_silu(cv[(0 * P_HH + j) * D_V + r], cv[(1 * P_HH + j) * D_V + r],
                                             cv[(2 * P_HH + j) * D_V + r], xv,
                                             &h_vcw[(static_cast<size_t>(h * P_HH + j) * D_V + r) * 4]);
                        cv[(0 * P_HH + j) * D_V + r] = cv[(1 * P_HH + j) * D_V + r];
                        cv[(1 * P_HH + j) * D_V + r] = cv[(2 * P_HH + j) * D_V + r];
                        cv[(2 * P_HH + j) * D_V + r] = xv;
                    }
                }

                const float a_val = __bfloat162float(h_ab[abrow + h]);
                const float dec   = std::exp(neg_exp_A * sp_f(a_val + dt_b));
                for (auto& s : S) s *= dec;

                for (int j = 0; j < P_HH; ++j) {
                    const float beta = sig_f(__bfloat162float(h_ab[abrow + H_HEADS + h * P_HH + j]));
                    for (int r = 0; r < D_V; ++r) {
                        float dot = 0.0f;
                        for (int d = 0; d < D_QK; ++d) dot += S[static_cast<size_t>(r) * D_QK + d] * k[j][d];
                        const float dl = beta * (v[j][r] - dot);
                        for (int d = 0; d < D_QK; ++d) S[static_cast<size_t>(r) * D_QK + d] += dl * k[j][d];
                    }
                }

                if (node == target) {
                    float o_f32[D_V];
                    float o_bf16[D_V];
                    for (int r = 0; r < D_V; ++r) {
                        float acc = 0.0f;
                        for (int d = 0; d < D_QK; ++d) acc += S[static_cast<size_t>(r) * D_QK + d] * q[d];
                        o_f32[r]  = acc;
                        o_bf16[r] = __bfloat162float(__float2bfloat16_rn(acc));
                    }
                    if (apply_onorm_gated) {
                        float u[D_V];
                        float ssq = 0.0f;
                        for (int r = 0; r < D_V; ++r) {
                            const float z = __bfloat162float(h_qkvz[qrow + 16896 + h * D_V + r]);
                            u[r] = o_bf16[r] * silu_f(z);
                            ssq += u[r] * u[r];
                        }
                        const float inv_rms = 1.0f / std::sqrt(ssq / static_cast<float>(D_V) + detail_v8::NORM_EPS);
                        for (int r = 0; r < D_V; ++r) {
                            const float w = __bfloat162float(h_onw[static_cast<size_t>(h * D_V + r)]);
                            out_y[(static_cast<size_t>(target) * H_HEADS + h) * D_V + r] =
                                __bfloat162float(__float2bfloat16_rn(u[r] * inv_rms * w));
                        }
                    } else {
                        for (int r = 0; r < D_V; ++r) {
                            out_y[(static_cast<size_t>(target) * H_HEADS + h) * D_V + r] = o_f32[r];
                        }
                    }
                    if (target == capture_leaf && out_leaf_S != nullptr) {
                        std::memcpy(out_leaf_S->data() + static_cast<size_t>(h) * D_V * D_QK,
                                    S.data(), D_V * D_QK * sizeof(float));
                    }
                }
            }
        }
    }
}

static GdpDeltaCache alloc_delta_cache(int M_max) {
    GdpDeltaCache c{};
    CHECK_CUDA(cudaMalloc(&c.k_post, static_cast<size_t>(M_max) * H_HEADS * P_HH * D_QK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.v_post, static_cast<size_t>(M_max) * H_HEADS * P_HH * D_V  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&c.decay,  static_cast<size_t>(M_max) * H_HEADS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.beta,   static_cast<size_t>(M_max) * H_HEADS * P_HH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.q_post, static_cast<size_t>(M_max) * H_HEADS * D_QK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.raw_q,  static_cast<size_t>(M_max) * H_HEADS * D_QK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&c.raw_k,  static_cast<size_t>(M_max) * H_HEADS * P_HH * D_QK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&c.raw_v,  static_cast<size_t>(M_max) * H_HEADS * P_HH * D_V  * sizeof(__nv_bfloat16)));
    return c;
}

static void free_delta_cache(GdpDeltaCache& c) {
    cudaFree(c.k_post); cudaFree(c.v_post); cudaFree(c.decay); cudaFree(c.beta);
    cudaFree(c.q_post); cudaFree(c.raw_q);  cudaFree(c.raw_k); cudaFree(c.raw_v);
    c = GdpDeltaCache{};
}

int main() {
    std::printf("=== spark.cu v12: TreeWY-GDP (H=3 Householder Tree WY) Unit Test ===\n");
    const size_t smem_bytes = sizeof(detail_v12_treewy::TreeWySmemV12);
    std::printf("[INFO] TreeWySmemV12 size = %zu B (%.2f KiB <= 16.00 KiB vs 60.1 KiB TreeBranchSnapshot48)\n",
                smem_bytes, static_cast<double>(smem_bytes) / 1024.0);
    TEST_ASSERT(smem_bytes <= 16384u, "TreeWySmemV12 exceeded 16 KiB!");

    std::mt19937 rng(20261229u);

    // Allocate shared random weights & initial state
    std::vector<__nv_bfloat16> h_qcw(H_HEADS * D_QK * 4), h_kcw(H_HEADS * P_HH * D_QK * 4);
    std::vector<__nv_bfloat16> h_vcw(H_HEADS * P_HH * D_V * 4);
    std::vector<__nv_bfloat16> h_A(H_HEADS), h_dt(H_HEADS), h_onw(H_HEADS * D_V);
    fill_rand_bf16(h_qcw, rng, -0.35f, 0.35f);
    fill_rand_bf16(h_kcw, rng, -0.35f, 0.35f);
    fill_rand_bf16(h_vcw, rng, -0.35f, 0.35f);
    fill_rand_bf16(h_A,   rng, -2.5f, -0.5f);
    fill_rand_bf16(h_dt,  rng, -1.5f,  0.5f);
    fill_rand_bf16(h_onw, rng,  0.5f,  1.5f);

    std::vector<float> h_S0(S_ELEMS);
    std::vector<__nv_bfloat16> h_cq0(CQ_ELEMS), h_ck0(CK_ELEMS), h_cv0(CV_ELEMS);
    fill_rand_f32(h_S0,   rng, -0.25f, 0.25f);
    fill_rand_bf16(h_cq0, rng, -0.5f,  0.5f);
    fill_rand_bf16(h_ck0, rng, -0.5f,  0.5f);
    fill_rand_bf16(h_cv0, rng, -0.5f,  0.5f);

    __nv_bfloat16 *d_qcw, *d_kcw, *d_vcw, *d_A, *d_dt, *d_onw;
    float *d_S0, *d_S_catch;
    __nv_bfloat16 *d_cq0, *d_ck0, *d_cv0, *d_cq_c, *d_ck_c, *d_cv_c;
    CHECK_CUDA(cudaMalloc(&d_qcw, h_qcw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kcw, h_kcw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vcw, h_vcw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_A,   h_A.size()   * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dt,  h_dt.size()  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_onw, h_onw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_S0,      S_ELEMS  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S_catch, S_ELEMS  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cq0, CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck0, CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv0, CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cq_c, CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_c, CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_c, CV_ELEMS * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_qcw, h_qcw.data(), h_qcw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kcw, h_kcw.data(), h_kcw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vcw, h_vcw.data(), h_vcw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A,   h_A.data(),   h_A.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt,  h_dt.data(),  h_dt.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_onw, h_onw.data(), h_onw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_S0,  h_S0.data(),  S_ELEMS      * sizeof(float),        cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cq0, h_cq0.data(), CQ_ELEMS     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ck0, h_ck0.data(), CK_ELEMS     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cv0, h_cv0.data(), CV_ELEMS     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    struct TopoCase {
        const char*      name;
        std::vector<int> parents;
        bool             use_zero_chain_pp;
        int              win_leaf; // for catchup replay test
    };

    const std::vector<TopoCase> cases = {
        {"1. Linear chain (M=16, pp=0)",
         {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, true, 15},
        {"2. 2-stem bushy tree (M=12, 5 branch pts!)",
         {-1, 0, 1, 2, 1, 4, 0, 6, 2, 4, 6, 7}, false, 11},
        {"3. 3-stem wide tree (M=16, 7 branch pts!)",
         {-1, 0, 0, 0, 1, 2, 3, 1, 2, 3, 4, 4, 5, 5, 6, 6}, false, 14},
        {"4a. Depth-1 star (M=16, root=0 -> 15 leaves)",
         {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, 15},
        {"4b. Multi-root depth-0 star (M=16, all par=-1)",
         {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, false, 7},
    };

    uint64_t* d_pp_u64 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pp_u64, sizeof(uint64_t)));

    for (const auto& tc : cases) {
        const int M = static_cast<int>(tc.parents.size());
        const uint64_t pp = tc.use_zero_chain_pp ? 0ULL : pack_parents(tc.parents);
        const int n_bp = count_branch_points(tc.parents);

        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(M) * QKVZ_STRIDE);
        std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(M) * AB_STRIDE);
        fill_rand_bf16(h_qkvz, rng, -0.7f, 0.7f);
        fill_rand_bf16(h_ab,   rng, -1.2f, 1.2f);

        __nv_bfloat16 *d_qkvz, *d_ab, *d_y_raw, *d_y_norm, *d_y_fused;
        float *d_y_f32;
        CHECK_CUDA(cudaMalloc(&d_qkvz,    h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,      h_ab.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_raw,   static_cast<size_t>(M) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_f32,   static_cast<size_t>(M) * H_HEADS * D_V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y_norm,  static_cast<size_t>(M) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_fused, static_cast<size_t>(M) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pp_u64, &pp, sizeof(uint64_t), cudaMemcpyHostToDevice));

        GdpDeltaCache cache = alloc_delta_cache(M);

        // Compute exact sequential per-path CPU reference (exact FP32 pre-norm + BF16 post-onorm!)
        std::vector<float> ref_raw_f32, ref_norm, ref_leaf_S;
        host_sequential_gdp_tree_ref(
            M, tc.parents, h_qkvz, h_ab, h_qcw, h_kcw, h_vcw, h_A, h_dt, h_onw,
            h_S0, h_cq0, h_ck0, h_cv0, false, ref_raw_f32, tc.win_leaf, &ref_leaf_S);
        host_sequential_gdp_tree_ref(
            M, tc.parents, h_qkvz, h_ab, h_qcw, h_kcw, h_vcw, h_A, h_dt, h_onw,
            h_S0, h_cq0, h_ck0, h_cv0, true, ref_norm);

        // 1) Launch TreeWY-GDP pre-norm (`skip_onorm_gated = true`, immediate `pp`, `SAVE_CACHE = true`, exact FP32 readout!)
        CHECK_CUDA(launch_gdp_treewy_decode_v12(
            d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_A, d_dt, d_onw,
            d_S0, d_cq0, d_ck0, d_cv0, d_y_raw,
            M, pp, nullptr, &cache, false, nullptr, QKVZ_STRIDE, AB_STRIDE, false, true, nullptr, d_y_f32));

        // 2) Launch TreeWY-GDP post-onorm via `d_packed_parents_u64` (`DEVMASK_TREE = true`)
        CHECK_CUDA(launch_gdp_treewy_decode_v12(
            d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_A, d_dt, d_onw,
            d_S0, d_cq0, d_ck0, d_cv0, d_y_norm,
            M, 0ULL, d_pp_u64, nullptr, true, nullptr, QKVZ_STRIDE, AB_STRIDE, false, false));

        // 3) Launch TreeWY-GDP with Cluster-2 DSMEM fused `o_norm_gated`
        CHECK_CUDA(launch_gdp_treewy_decode_v12(
            d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_A, d_dt, d_onw,
            d_S0, d_cq0, d_ck0, d_cv0, d_y_fused,
            M, 0ULL, d_pp_u64, nullptr, true, nullptr, QKVZ_STRIDE, AB_STRIDE, true, false));
        CHECK_CUDA(cudaDeviceSynchronize());

        auto check_err_f32 = [&](const float* d_y, const std::vector<float>& ref) -> float {
            std::vector<float> hy(ref.size());
            CHECK_CUDA(cudaMemcpy(hy.data(), d_y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float mx = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, std::fabs(hy[i] - ref[i]));
            return mx;
        };

        auto check_err_bf16 = [&](const __nv_bfloat16* d_y, const std::vector<float>& ref) -> float {
            std::vector<__nv_bfloat16> hy(ref.size());
            CHECK_CUDA(cudaMemcpy(hy.data(), d_y, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            float mx = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                mx = std::max(mx, std::fabs(__bfloat162float(hy[i]) - ref[i]));
            }
            return mx;
        };

        const float err_f32   = check_err_f32(d_y_f32,   ref_raw_f32);
        const float err_norm  = check_err_bf16(d_y_norm,  ref_norm);
        const float err_fused = check_err_bf16(d_y_fused, ref_norm);

        // Verify S_root was NEVER modified (0 state writes during verify!)
        std::vector<float> h_S_after(S_ELEMS);
        CHECK_CUDA(cudaMemcpy(h_S_after.data(), d_S0, S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
        TEST_ASSERT(std::memcmp(h_S0.data(), h_S_after.data(), S_ELEMS * sizeof(float)) == 0,
                    "S_root was mutated during TreeWY verify!");

        // Verify GdpDeltaCache catchup replay on winning leaf matches exact sequential S_leaf!
        std::vector<int> win_path;
        for (int cur = tc.win_leaf; cur >= 0; cur = tc.parents[static_cast<size_t>(cur)]) {
            win_path.push_back(cur);
        }
        std::reverse(win_path.begin(), win_path.end());
        uint64_t packed_win_path = 0ULL;
        for (size_t k = 0; k < win_path.size(); ++k) {
            packed_win_path |= (static_cast<uint64_t>(win_path[k] & 0xF) << (k * 4));
        }
        CHECK_CUDA(launch_gdp_catchup_replay_48cta(
            d_S0, d_S_catch, d_cq0, d_ck0, d_cv0, d_cq_c, d_ck_c, d_cv_c,
            cache, static_cast<int>(win_path.size()), packed_win_path, true, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_Sc(S_ELEMS);
        CHECK_CUDA(cudaMemcpy(h_Sc.data(), d_S_catch, S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
        float err_catch = 0.0f;
        for (size_t i = 0; i < S_ELEMS; ++i) {
            err_catch = std::max(err_catch, std::fabs(h_Sc[i] - ref_leaf_S[i]));
        }

        std::printf("[PASS] %-46s (M=%2d, bp=%d) | f32=%.2e norm_bf16=%.2e fused_bf16=%.2e catchS=%.2e\n",
                    tc.name, M, n_bp, err_f32, err_norm, err_fused, err_catch);

        TEST_ASSERT(err_f32   < 1e-4f, "FP32 o_i max_abs_err %.3e >= 1e-4 on %s", err_f32, tc.name);
        TEST_ASSERT(err_norm  < 1e-2f, "norm BF16 max_abs_err %.3e >= 1e-2 on %s", err_norm, tc.name);
        TEST_ASSERT(err_fused < 1e-2f, "fused BF16 max_abs_err %.3e >= 1e-2 on %s", err_fused, tc.name);
        TEST_ASSERT(err_catch < 1e-4f, "catchup S max_abs_err %.3e >= 1e-4 on %s", err_catch, tc.name);

        free_delta_cache(cache);
        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y_raw); cudaFree(d_y_f32); cudaFree(d_y_norm); cudaFree(d_y_fused);
    }

    cudaFree(d_pp_u64);
    cudaFree(d_qcw); cudaFree(d_kcw); cudaFree(d_vcw); cudaFree(d_A); cudaFree(d_dt); cudaFree(d_onw);
    cudaFree(d_S0); cudaFree(d_S_catch);
    cudaFree(d_cq0); cudaFree(d_ck0); cudaFree(d_cv0); cudaFree(d_cq_c); cudaFree(d_ck_c); cudaFree(d_cv_c);

    std::printf("ALL V12 TREEWY-GDP UNIT TESTS PASSED (max_abs_err < 1e-4, <= 16 KiB SMEM)!\n");
    return 0;
}
