// ============================================================================
// spark.cu v12 — Wave 4B Standalone GPU Unit Test Suite
// (`tests/test_v12_multistem_beam3.cu`)
//
// Verifies end-to-end:
//   1. `dflash_candidate_selector_beam3_v12_kernel` (1-CTA <<<1, 256>>>)
//   2. `dflash3_build_multistem_tree_v12_kernel` (1-warp <<<1, 32>>>)
// across synthetic Prose (p1=0.55, p2=0.22), Code (p1=0.78, dynamic fork_pos=1),
// Struct/JSON (p1=0.95 -> auto-collapses to packed_parents == 0ULL linear chain),
// EAGLE-3 d0/p0 injection & deduplication, pure unary fallback (pred_cb=nullptr),
// stochastic T>0 probability normalization, and combined kernel latency (< 0.08 ms).
//
// Compile on GB10 (sm_121a / sm_120a):
//   nvcc -O3 -std=c++17 -arch=sm_121a -Isrc -Xcompiler -Wall,-Wextra \
//        tests/test_v12_multistem_beam3.cu -o build/test_v12_multistem_beam3
// ============================================================================

#include "kernels_dflash2.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace chonk;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                           \
                         cudaGetErrorString(_e), __FILE__, __LINE__);                  \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define TEST_ASSERT(cond, msg)                                                         \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", __func__, __LINE__, msg);\
            return false;                                                              \
        }                                                                              \
    } while (0)

// Build 32-candidate logit row whose softmax yields target probabilities (p1, p2, p3, uniform tail).
static void make_logit_row(
    float* row_v, int32_t* row_i, int32_t base_id,
    float p1, float p2, float p3) {
    const float tail = std::max(1e-5f, 1.0f - p1 - p2 - p3);
    const float p_rest = tail / 29.0f;
    for (int k = 0; k < 32; ++k) {
        row_i[k] = base_id + k;
        float pk = (k == 0) ? p1 : ((k == 1) ? p2 : ((k == 2) ? p3 : p_rest));
        row_v[k] = std::log(std::max(pk, 1e-7f));
    }
}

static bool check_tree_invariants(
    int B,
    const int32_t* h_verify,
    const int8_t* h_par,
    const uint16_t* h_anc,
    uint64_t h_pp,
    const DFlash3MultiStemMeta& meta) {

    TEST_ASSERT(meta.total_nodes == B, "meta.total_nodes must equal B");
    TEST_ASSERT(h_par[0] == -1, "root par[0] must be -1");
    TEST_ASSERT(h_anc[0] == 0x0001u, "root anc[0] must be 0x0001");

    // 1. Exact topological ordering 0 <= par[i] < i and exact anc_masks_16 bit-completeness
    for (int i = 1; i < B; ++i) {
        const int p = static_cast<int>(h_par[i]);
        TEST_ASSERT(p >= 0 && p < i, "topological order violated: 0 <= par[i] < i");
        const uint16_t expected_anc = static_cast<uint16_t>(h_anc[p] | (1u << i));
        TEST_ASSERT(h_anc[i] == expected_anc, "anc_masks_16 bit-completeness mismatch");
    }

    // 2. Zero duplicate sibling tokens under every parent
    for (int i = 1; i < B; ++i) {
        for (int j = i + 1; j < B; ++j) {
            if (h_par[i] == h_par[j]) {
                TEST_ASSERT(h_verify[i] != h_verify[j], "duplicate sibling token under same parent");
            }
        }
    }

    // 3. Exact packed_parents consistency
    if (meta.is_chain) {
        TEST_ASSERT(h_pp == 0ULL, "pure linear chain must encode packed_parents == 0ULL");
        for (int i = 1; i < B; ++i) {
            TEST_ASSERT(h_par[i] == static_cast<int8_t>(i - 1), "chain par[i] must equal i - 1");
            TEST_ASSERT(h_anc[i] == static_cast<uint16_t>((1u << (i + 1)) - 1u), "chain anc mask mismatch");
        }
    } else {
        TEST_ASSERT((h_pp & 0xFULL) == 0xFULL, "tree packed_parents nibble 0 must be 0xF sentinel");
        for (int i = 1; i < B; ++i) {
            const int nib = static_cast<int>((h_pp >> (i * 4)) & 0xFULL);
            TEST_ASSERT(nib == static_cast<int>(h_par[i]), "packed_parents nibble != par[i]");
        }
    }
    return true;
}

struct TestBuffers {
    static constexpr int MAX_M = 15;
    static constexpr int MAX_B = 16;
    static constexpr int RANK  = 256;
    static constexpr int V     = 1024;

    float*         d_unary     = nullptr;
    int32_t*       d_cands     = nullptr;
    __nv_bfloat16* d_hsel      = nullptr;
    __nv_bfloat16* d_pred_cb   = nullptr;
    __nv_bfloat16* d_succ_cb   = nullptr;
    int32_t*       d_anchor    = nullptr;
    int32_t*       d_eagle_d0  = nullptr;
    float*         d_eagle_p0  = nullptr;
    int32_t*       d_beam_toks = nullptr;
    float*         d_beam_surv = nullptr;
    int32_t*       d_fork_pos  = nullptr;
    int32_t*       d_prim_toks = nullptr;
    float*         d_prim_prob = nullptr;
    DFlashConfOut* d_conf      = nullptr;
    int32_t*       d_verify    = nullptr;
    uint64_t*      d_pp        = nullptr;
    uint16_t*      d_anc16     = nullptr;
    int8_t*        d_par24     = nullptr;
    DFlash3MultiStemMeta* d_meta = nullptr;

    void alloc() {
        CUDA_CHECK(cudaMalloc(&d_unary,     MAX_M * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cands,     MAX_M * 32 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hsel,      MAX_M * RANK * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pred_cb,   V * RANK * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_succ_cb,   V * RANK * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_anchor,    sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_eagle_d0,  sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_eagle_p0,  sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_beam_toks, 3 * MAX_M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_beam_surv, 3 * MAX_M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fork_pos,  3 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_prim_toks, MAX_M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_prim_prob, MAX_M * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conf,      sizeof(DFlashConfOut)));
        CUDA_CHECK(cudaMalloc(&d_verify,    MAX_B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pp,        sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_anc16,     16 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_par24,     24 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_meta,      sizeof(DFlash3MultiStemMeta)));
    }

    ~TestBuffers() { free_all(); }

    void free_all() {
        if (d_unary)     { cudaFree(d_unary);     d_unary = nullptr; }
        if (d_cands)     { cudaFree(d_cands);     d_cands = nullptr; }
        if (d_hsel)      { cudaFree(d_hsel);      d_hsel = nullptr; }
        if (d_pred_cb)   { cudaFree(d_pred_cb);   d_pred_cb = nullptr; }
        if (d_succ_cb)   { cudaFree(d_succ_cb);   d_succ_cb = nullptr; }
        if (d_anchor)    { cudaFree(d_anchor);    d_anchor = nullptr; }
        if (d_eagle_d0)  { cudaFree(d_eagle_d0);  d_eagle_d0 = nullptr; }
        if (d_eagle_p0)  { cudaFree(d_eagle_p0);  d_eagle_p0 = nullptr; }
        if (d_beam_toks) { cudaFree(d_beam_toks); d_beam_toks = nullptr; }
        if (d_beam_surv) { cudaFree(d_beam_surv); d_beam_surv = nullptr; }
        if (d_fork_pos)  { cudaFree(d_fork_pos);  d_fork_pos = nullptr; }
        if (d_prim_toks) { cudaFree(d_prim_toks); d_prim_toks = nullptr; }
        if (d_prim_prob) { cudaFree(d_prim_prob); d_prim_prob = nullptr; }
        if (d_conf)      { cudaFree(d_conf);      d_conf = nullptr; }
        if (d_verify)    { cudaFree(d_verify);    d_verify = nullptr; }
        if (d_pp)        { cudaFree(d_pp);        d_pp = nullptr; }
        if (d_anc16)     { cudaFree(d_anc16);     d_anc16 = nullptr; }
        if (d_par24)     { cudaFree(d_par24);     d_par24 = nullptr; }
        if (d_meta)      { cudaFree(d_meta);      d_meta = nullptr; }
    }
};

static bool run_scenario(
    TestBuffers& tb,
    const char* name,
    int B,
    const std::vector<float>& h_unary,
    const std::vector<int32_t>& h_cands,
    const std::vector<__nv_bfloat16>& h_hsel,
    const std::vector<__nv_bfloat16>& h_pred_cb,
    const std::vector<__nv_bfloat16>& h_succ_cb,
    int32_t anchor,
    bool use_pair,
    bool use_eagle,
    int32_t eagle_d0,
    float eagle_p0,
    float temp,
    uint64_t seed,
    std::vector<int32_t>& out_beam_toks,
    std::vector<float>& out_beam_surv,
    int32_t out_fork_pos[3],
    std::vector<int32_t>& out_verify,
    std::vector<int8_t>& out_par,
    uint16_t out_anc[16],
    uint64_t& out_pp,
    DFlash3MultiStemMeta& out_meta,
    std::vector<float>* out_prim_probs = nullptr) {

    const int M = B - 1;
    CUDA_CHECK(cudaMemcpy(tb.d_unary, h_unary.data(), M * 32 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(tb.d_cands, h_cands.data(), M * 32 * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (use_pair) {
        CUDA_CHECK(cudaMemcpy(tb.d_hsel, h_hsel.data(), M * TestBuffers::RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_pred_cb, h_pred_cb.data(), TestBuffers::V * TestBuffers::RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_succ_cb, h_succ_cb.data(), TestBuffers::V * TestBuffers::RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(tb.d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    if (use_eagle) {
        CUDA_CHECK(cudaMemcpy(tb.d_eagle_d0, &eagle_d0, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_eagle_p0, &eagle_p0, sizeof(float), cudaMemcpyHostToDevice));
    }

    launch_dflash_candidate_selector_beam3_v12(
        tb.d_unary, tb.d_cands,
        use_pair ? tb.d_hsel : nullptr,
        use_pair ? tb.d_pred_cb : nullptr,
        use_pair ? tb.d_succ_cb : nullptr,
        0, tb.d_anchor,
        use_eagle ? tb.d_eagle_d0 : nullptr,
        use_eagle ? tb.d_eagle_p0 : nullptr,
        tb.d_beam_toks, tb.d_beam_surv, tb.d_fork_pos,
        M, TestBuffers::RANK, temp, seed, nullptr, nullptr,
        tb.d_prim_toks, tb.d_prim_prob, tb.d_conf, nullptr);

    launch_dflash3_build_multistem_tree_v12(
        tb.d_anchor, tb.d_beam_toks, tb.d_beam_surv, tb.d_fork_pos, nullptr,
        tb.d_verify, tb.d_pp, nullptr, nullptr, tb.d_anc16, tb.d_par24, nullptr, tb.d_meta,
        /*W=*/3, /*L_beam=*/M, /*M_imm=*/B, nullptr, /*min_main_len=*/2, /*min_branch_gain=*/0.08f, nullptr);

    CUDA_CHECK(cudaDeviceSynchronize());

    out_beam_toks.resize(3 * M);
    out_beam_surv.resize(3 * M);
    out_verify.resize(B);
    out_par.resize(24);
    CUDA_CHECK(cudaMemcpy(out_beam_toks.data(), tb.d_beam_toks, 3 * M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_beam_surv.data(), tb.d_beam_surv, 3 * M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_fork_pos, tb.d_fork_pos, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_verify.data(), tb.d_verify, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_par.data(), tb.d_par24, 24 * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_anc, tb.d_anc16, 16 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out_pp, tb.d_pp, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out_meta, tb.d_meta, sizeof(DFlash3MultiStemMeta), cudaMemcpyDeviceToHost));
    if (out_prim_probs != nullptr) {
        out_prim_probs->resize(M * 32);
        CUDA_CHECK(cudaMemcpy(out_prim_probs->data(), tb.d_prim_prob, M * 32 * sizeof(float), cudaMemcpyDeviceToHost));
    }

    std::printf("  [%-24s] B=%2d stems=%d is_chain=%d lens={%d,%d,%d} fork_pos={%d,%d,%d} E[L]=%.3f pp=0x%016llx\n",
                name, B, out_meta.n_stems, out_meta.is_chain,
                out_meta.stem_lens[0], out_meta.stem_lens[1], out_meta.stem_lens[2],
                out_fork_pos[0], out_fork_pos[1], out_fork_pos[2],
                out_meta.expected_acc, static_cast<unsigned long long>(out_pp));

    return check_tree_invariants(B, out_verify.data(), out_par.data(), out_anc, out_pp, out_meta);
}

static bool run_all_tests() {
    std::printf("========================================================================\n");
    std::printf("[V12 Wave 4B] Unified 3-Stem DFlash2 Beam-3 + MultiStem Tree Unit Test\n");
    std::printf("========================================================================\n");

    TestBuffers tb;
    tb.alloc();

    constexpr int RANK = TestBuffers::RANK;
    constexpr int V    = TestBuffers::V;

    std::vector<int32_t> beam_toks, verify;
    std::vector<float> beam_surv;
    std::vector<int8_t> par;
    int32_t fork_pos[3] = {};
    uint16_t anc[16] = {};
    uint64_t pp = 0ULL;
    DFlash3MultiStemMeta meta{};

    // ------------------------------------------------------------------------
    // TEST 1: Prose (p1=0.55, p2=0.22, p3=0.12) across B in {8, 12, 16} with
    //         active bilinear pred_cb/succ_cb causing Stem 1 (b0->b1) to pick
    //         a DIFFERENT continuation b1 != a1!
    // ------------------------------------------------------------------------
    for (int B : {8, 12, 16}) {
        const int M = B - 1;
        std::vector<float> h_unary(M * 32);
        std::vector<int32_t> h_cands(M * 32);
        std::vector<__nv_bfloat16> h_hsel(M * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_pred_cb(V * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_succ_cb(V * RANK, __float2bfloat16(0.0f));

        for (int p = 0; p < M; ++p) {
            make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.55f, 0.22f, 0.12f);
            h_hsel[p * RANK + 0] = __float2bfloat16(1.0f);
        }
        // Bilinear boost: if pred == b0 (101), strongly favor candidate index 2 at slot p=1 (142) over 140!
        h_pred_cb[101 * RANK + 0] = __float2bfloat16(2.5f);
        h_succ_cb[142 * RANK + 0] = __float2bfloat16(2.0f);

        char label[64];
        std::snprintf(label, sizeof(label), "Prose B=%d (bigram)", B);
        bool ok = run_scenario(
            tb, label, B, h_unary, h_cands, h_hsel, h_pred_cb, h_succ_cb,
            /*anchor=*/7, /*use_pair=*/true, /*use_eagle=*/false, -1, 0.0f, 0.0f, 0ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta);
        if (!ok) return false;

        TEST_ASSERT(meta.is_chain == 0 && meta.n_stems >= 2, "Prose must emit multi-stem tree");
        TEST_ASSERT(pp != 0ULL, "Prose packed_parents must be non-zero");
        TEST_ASSERT(beam_toks[0] == 100 && beam_toks[M + 0] == 101, "Stem 0/1 p=0 tokens mismatch");
        TEST_ASSERT(beam_toks[1] == 140 && beam_toks[M + 1] == 142, "Stem 1 bigram continuation b0->b1 failed");
        TEST_ASSERT(beam_surv[0] > 0.50f && beam_surv[0] < 0.60f, "Stem 0 q_0[0] must be real calibrated softmax (~0.55)");
        TEST_ASSERT(beam_surv[M + 0] > 0.18f && beam_surv[M + 0] < 0.26f, "Stem 1 q_1[0] must be ~0.22");
    }

    // ------------------------------------------------------------------------
    // TEST 2: Code (p1=0.78, p2=0.14 at p=0; p1=0.58, p2=0.32 at p=1) ->
    //         q_0[0] * p_top2_at_1 = 0.78 * 0.32 = 0.2496 > p_cand0_3rd (~0.04)
    //         => Stem 2 MUST dynamically choose fork_pos[2] == 1!
    // ------------------------------------------------------------------------
    {
        constexpr int B = 12;
        constexpr int M = B - 1;
        std::vector<float> h_unary(M * 32);
        std::vector<int32_t> h_cands(M * 32);
        std::vector<__nv_bfloat16> h_hsel(M * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_pred_cb(V * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_succ_cb(V * RANK, __float2bfloat16(0.0f));

        for (int p = 0; p < M; ++p) {
            if (p == 1) {
                make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.58f, 0.32f, 0.04f);
            } else {
                make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.78f, 0.14f, 0.04f);
            }
        }
        bool ok = run_scenario(
            tb, "Code B=12 (fork1)", B, h_unary, h_cands, h_hsel, h_pred_cb, h_succ_cb,
            /*anchor=*/9, /*use_pair=*/true, /*use_eagle=*/false, -1, 0.0f, 0.0f, 0ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta);
        if (!ok) return false;

        TEST_ASSERT(fork_pos[0] == 0 && fork_pos[1] == 0 && fork_pos[2] == 1,
                    "Code must dynamically select fork_pos[2] == 1");
        TEST_ASSERT(meta.is_chain == 0 && meta.n_stems >= 2, "Code must branch on uncertain slot 1");
        TEST_ASSERT(meta.stem_fork_nd[2] == 1, "Stem 2 must fork off node 1 (a0)");
    }

    // ------------------------------------------------------------------------
    // TEST 3: Struct / JSON (p1=0.95, p2=0.03, p3=0.01) ->
    //         Auto-collapses to packed_parents == 0ULL pure linear chain!
    // ------------------------------------------------------------------------
    {
        constexpr int B = 16;
        constexpr int M = B - 1;
        std::vector<float> h_unary(M * 32);
        std::vector<int32_t> h_cands(M * 32);
        std::vector<__nv_bfloat16> h_hsel(M * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_pred_cb(V * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_succ_cb(V * RANK, __float2bfloat16(0.0f));

        for (int p = 0; p < M; ++p) {
            make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.95f, 0.03f, 0.01f);
        }
        bool ok = run_scenario(
            tb, "Struct B=16 (chain)", B, h_unary, h_cands, h_hsel, h_pred_cb, h_succ_cb,
            /*anchor=*/11, /*use_pair=*/true, /*use_eagle=*/false, -1, 0.0f, 0.0f, 0ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta);
        if (!ok) return false;

        TEST_ASSERT(meta.is_chain == 1 && meta.n_stems == 1, "Struct p=0.95 must auto-collapse to 1 stem");
        TEST_ASSERT(pp == 0ULL, "Struct p=0.95 must emit packed_parents == 0ULL");
        TEST_ASSERT(meta.stem_lens[0] == M && meta.stem_lens[1] == 0 && meta.stem_lens[2] == 0,
                    "Struct stem_lens must be {15, 0, 0}");
    }

    // ------------------------------------------------------------------------
    // TEST 4: Exact EAGLE-3 d0 Injection (Stem-1 takeover, Stem-2 takeover, dedup)
    // ------------------------------------------------------------------------
    {
        constexpr int B = 12;
        constexpr int M = B - 1;
        std::vector<float> h_unary(M * 32);
        std::vector<int32_t> h_cands(M * 32);
        std::vector<__nv_bfloat16> h_hsel(M * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_pred_cb(V * RANK, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_succ_cb(V * RANK, __float2bfloat16(0.0f));

        for (int p = 0; p < M; ++p) {
            make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.55f, 0.22f, 0.08f);
        }

        // 4a: eagle_p0=0.36 > q_t2=0.22 -> Stem 1 seeded by eagle_d0=777, Stem 2 gets unused t2=101!
        bool ok = run_scenario(
            tb, "EAGLE Stem-1 inject", B, h_unary, h_cands, h_hsel, h_pred_cb, h_succ_cb,
            /*anchor=*/5, /*use_pair=*/true, /*use_eagle=*/true, /*eagle_d0=*/777, /*eagle_p0=*/0.36f, 0.0f, 0ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta);
        if (!ok) return false;
        TEST_ASSERT(beam_toks[M + 0] == 777 && std::fabs(beam_surv[M + 0] - 0.36f) < 1e-4f,
                    "EAGLE d0 must seed Stem 1 when eagle_p0 > q_t2");
        TEST_ASSERT(fork_pos[2] == 0 && beam_toks[2 * M + 0] == 101,
                    "Unused DFlash top2 must move to Stem 2 when EAGLE seeds Stem 1");
        bool found_777 = false;
        for (int i = 1; i < B; ++i) if (par[i] == 0 && verify[i] == 777) found_777 = true;
        TEST_ASSERT(found_777, "EAGLE d0=777 must appear as child of root 0 in verify_toks");

        // 4b: eagle_p0=0.18 (< q_t2=0.22, > q_t3=0.08 and > 0.55*0.22=0.121) -> Stem 2 gets eagle_d0=778!
        ok = run_scenario(
            tb, "EAGLE Stem-2 inject", B, h_unary, h_cands, h_hsel, h_pred_cb, h_succ_cb,
            /*anchor=*/5, /*use_pair=*/true, /*use_eagle=*/true, /*eagle_d0=*/778, /*eagle_p0=*/0.18f, 0.0f, 0ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta);
        if (!ok) return false;
        TEST_ASSERT(beam_toks[M + 0] == 101, "Stem 1 must stay DFlash top2 when eagle_p0 < q_t2");
        TEST_ASSERT(fork_pos[2] == 0 && beam_toks[2 * M + 0] == 778,
                    "Stem 2 must select unused EAGLE d0=778");

        // 4c: eagle_d0 == a0 (100) -> deduplicated, zero sibling duplicates!
        ok = run_scenario(
            tb, "EAGLE dedup (==a0)", B, h_unary, h_cands, h_hsel, h_pred_cb, h_succ_cb,
            /*anchor=*/5, /*use_pair=*/true, /*use_eagle=*/true, /*eagle_d0=*/100, /*eagle_p0=*/0.90f, 0.0f, 0ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta);
        if (!ok) return false;
        TEST_ASSERT(beam_toks[M + 0] == 101, "EAGLE d0 == a0 must not duplicate a0 in Stem 1");
    }

    // ------------------------------------------------------------------------
    // TEST 5: Pure Unary Fallback (pred_cb == nullptr) + Stochastic T=0.7
    // ------------------------------------------------------------------------
    {
        constexpr int B = 8;
        constexpr int M = B - 1;
        std::vector<float> h_unary(M * 32);
        std::vector<int32_t> h_cands(M * 32);
        std::vector<__nv_bfloat16> empty_bf16;
        std::vector<float> prim_probs;

        for (int p = 0; p < M; ++p) {
            make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.55f, 0.22f, 0.12f);
        }
        bool ok = run_scenario(
            tb, "Unary+Stoch T=0.7", B, h_unary, h_cands, empty_bf16, empty_bf16, empty_bf16,
            /*anchor=*/3, /*use_pair=*/false, /*use_eagle=*/false, -1, 0.0f, /*temp=*/0.7f, /*seed=*/42ULL,
            beam_toks, beam_surv, fork_pos, verify, par, anc, pp, meta, &prim_probs);
        if (!ok) return false;
        for (int p = 0; p < M; ++p) {
            float s = 0.0f;
            for (int k = 0; k < 32; ++k) s += prim_probs[p * 32 + k];
            TEST_ASSERT(std::fabs(s - 1.0f) < 1e-4f, "Stochastic primary probs must sum to 1.0");
        }
    }

    // ------------------------------------------------------------------------
    // TEST 6: Combined Kernel Latency Benchmark (B=16, M=15, rank=256) < 0.08 ms!
    // ------------------------------------------------------------------------
    {
        constexpr int B = 16;
        constexpr int M = B - 1;
        std::vector<float> h_unary(M * 32);
        std::vector<int32_t> h_cands(M * 32);
        std::vector<__nv_bfloat16> h_hsel(M * RANK, __float2bfloat16(0.05f));
        std::vector<__nv_bfloat16> h_pred_cb(V * RANK, __float2bfloat16(0.02f));
        std::vector<__nv_bfloat16> h_succ_cb(V * RANK, __float2bfloat16(0.02f));
        for (int p = 0; p < M; ++p) {
            make_logit_row(h_unary.data() + p * 32, h_cands.data() + p * 32, 100 + p * 40, 0.55f, 0.22f, 0.12f);
        }
        int32_t anchor = 7, eagle_d0 = 777;
        float eagle_p0 = 0.30f;
        CUDA_CHECK(cudaMemcpy(tb.d_unary, h_unary.data(), M * 32 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_cands, h_cands.data(), M * 32 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_hsel, h_hsel.data(), M * RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_pred_cb, h_pred_cb.data(), V * RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_succ_cb, h_succ_cb.data(), V * RANK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_eagle_d0, &eagle_d0, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tb.d_eagle_p0, &eagle_p0, sizeof(float), cudaMemcpyHostToDevice));

        for (int i = 0; i < 20; ++i) {
            launch_dflash_candidate_selector_beam3_v12(
                tb.d_unary, tb.d_cands, tb.d_hsel, tb.d_pred_cb, tb.d_succ_cb,
                0, tb.d_anchor, tb.d_eagle_d0, tb.d_eagle_p0,
                tb.d_beam_toks, tb.d_beam_surv, tb.d_fork_pos,
                M, RANK, 0.0f, 0ULL, nullptr, nullptr,
                tb.d_prim_toks, tb.d_prim_prob, tb.d_conf, nullptr);
            launch_dflash3_build_multistem_tree_v12(
                tb.d_anchor, tb.d_beam_toks, tb.d_beam_surv, tb.d_fork_pos, nullptr,
                tb.d_verify, tb.d_pp, nullptr, nullptr, tb.d_anc16, tb.d_par24, nullptr, tb.d_meta,
                3, M, B, nullptr, 2, 0.08f, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int N_ITERS = 500;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < N_ITERS; ++i) {
            launch_dflash_candidate_selector_beam3_v12(
                tb.d_unary, tb.d_cands, tb.d_hsel, tb.d_pred_cb, tb.d_succ_cb,
                0, tb.d_anchor, tb.d_eagle_d0, tb.d_eagle_p0,
                tb.d_beam_toks, tb.d_beam_surv, tb.d_fork_pos,
                M, RANK, 0.0f, 0ULL, nullptr, nullptr,
                tb.d_prim_toks, tb.d_prim_prob, tb.d_conf, nullptr);
            launch_dflash3_build_multistem_tree_v12(
                tb.d_anchor, tb.d_beam_toks, tb.d_beam_surv, tb.d_fork_pos, nullptr,
                tb.d_verify, tb.d_pp, nullptr, nullptr, tb.d_anc16, tb.d_par24, nullptr, tb.d_meta,
                3, M, B, nullptr, 2, 0.08f, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const float avg_ms = total_ms / static_cast<float>(N_ITERS);
        std::printf("  [Latency B=16, M=15, R=256] Beam3 + BuildTree = %.4f ms (budget < 0.0800 ms)\n", avg_ms);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        TEST_ASSERT(avg_ms < 0.08f, "Combined Beam-3 + BuildTree latency exceeded 0.08 ms");
    }

    std::puts("test_v12_multistem_beam3: ALL PASSED");
    return true;
}

int main() {
    return run_all_tests() ? 0 : 1;
}
