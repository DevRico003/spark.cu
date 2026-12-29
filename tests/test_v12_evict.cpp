// Standalone Host Unit Tests for V12 EVICT Dynamic Block Selector &
// HybridDrafterController (`SPARK_V12_EVICT_DFLASH=1`)
//
// Build & Run (macOS / Linux):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Isrc tests/test_v12_evict.cpp -o /tmp/test_v12_evict && /tmp/test_v12_evict

#include "mtp_adaptive.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using chonk::EvictBlockConfig;
using chonk::HybridDrafterController;
using chonk::evict_dflash_block_to_switch_idx;
using chonk::quantize_dflash_block;
using chonk::select_evict_dflash_block;

static float ref_throughput(const float* top1_probs, int B,
                            float t_draft_ms, float t_base_ms, float t_per_tok_ms) {
    float surv = 1.0f;
    float exp_toks = 1.0f;
    for (int t = 1; t < B; ++t) {
        float p = top1_probs[t - 1];
        if (!(p > 0.0f)) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        surv *= p;
        exp_toks += surv;
    }
    float denom = t_draft_ms + t_base_ms + t_per_tok_ms * static_cast<float>(B);
    if (denom < 1e-6f) denom = 1e-6f;
    return exp_toks / denom;
}

static int ref_select_evict(const float* top1_probs, int max_b,
                            float t_draft_ms, float t_base_ms, float t_per_tok_ms) {
    const int buckets[5] = {4, 6, 8, 12, 16};
    int best_b = 4;
    float best_r = -1.0f;
    for (int B : buckets) {
        if (B > max_b) continue;
        float r = ref_throughput(top1_probs, B, t_draft_ms, t_base_ms, t_per_tok_ms);
        if (best_r < 0.0f || r > best_r) {
            best_r = r;
            best_b = B;
        }
    }
    return best_b;
}

static void fill_const(float* arr, int n, float p) {
    for (int i = 0; i < n; ++i) arr[i] = p;
}

struct XorShift32 {
    uint32_t s = 0x12345678u;
    float u01() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return static_cast<float>(s & 0xFFFFFFu) / 16777216.0f;
    }
};

int main() {
    const EvictBlockConfig cfg{}; // t_draft=1.20, t_base=8.50, t_per_tok=0.95, max_b=16

    // 1. Workload profiles: JSON (-> B=16), Code (-> B=8..12), Prose (-> B=4..6)
    {
        float probs[15];

        // JSON: high structural predictability (p = 0.95) -> B = 16
        fill_const(probs, 15, 0.95f);
        const int b_json = select_evict_dflash_block(probs, cfg);
        std::printf("  [JSON  p=0.95] B* = %d\n", b_json);
        assert(b_json == 16);

        // JSON with slight decay (0.98 down to 0.90) -> B = 16
        for (int i = 0; i < 15; ++i) probs[i] = 0.98f - 0.005f * static_cast<float>(i);
        const int b_json_decay = select_evict_dflash_block(probs, cfg);
        std::printf("  [JSON  decay ] B* = %d\n", b_json_decay);
        assert(b_json_decay == 16);

        // Code (moderate-high): p = 0.80 -> B = 8; p = 0.88 -> B = 12
        fill_const(probs, 15, 0.80f);
        const int b_code_80 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Code  p=0.80] B* = %d\n", b_code_80);
        assert(b_code_80 == 8);

        fill_const(probs, 15, 0.88f);
        const int b_code_88 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Code  p=0.88] B* = %d\n", b_code_88);
        assert(b_code_88 == 12);

        // Prose (low-moderate): p = 0.60 -> B = 4; p = 0.72 -> B = 6
        fill_const(probs, 15, 0.60f);
        const int b_prose_60 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Prose p=0.60] B* = %d\n", b_prose_60);
        assert(b_prose_60 == 4);

        fill_const(probs, 15, 0.72f);
        const int b_prose_72 = select_evict_dflash_block(probs, cfg);
        std::printf("  [Prose p=0.72] B* = %d\n", b_prose_72);
        assert(b_prose_72 == 6);

        // Sharp horizon drop: high confidence on tokens 1..5, then uncertainty cliff -> B = 6
        for (int i = 0; i < 15; ++i) probs[i] = (i < 5) ? 0.95f : 0.10f;
        const int b_cliff = select_evict_dflash_block(probs, cfg);
        std::printf("  [Cliff @5    ] B* = %d\n", b_cliff);
        assert(b_cliff == 6);
    }

    // 2. Edge cases: p=0, p=1, max_b=8, small max_b, nullptr, NaN/out-of-range
    {
        float probs[15];

        // p = 0 everywhere -> smallest bucket B = 4
        fill_const(probs, 15, 0.0f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        assert(select_evict_dflash_block(probs, 8, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);

        // p = 1 everywhere -> largest allowed bucket
        fill_const(probs, 15, 1.0f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 16);
        assert(select_evict_dflash_block(probs, 12, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 12);
        assert(select_evict_dflash_block(probs, 8,  cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 8);
        assert(select_evict_dflash_block(probs, 6,  cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 6);
        assert(select_evict_dflash_block(probs, 4,  cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);

        // max_b = 8 on JSON (p = 0.95) -> capped at 8
        fill_const(probs, 15, 0.95f);
        assert(select_evict_dflash_block(probs, 8, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 8);

        // Non-bucket max_b=10 on p=1 -> largest bucket <= 10 is 8
        fill_const(probs, 15, 1.0f);
        assert(select_evict_dflash_block(probs, 10, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 8);

        // Tiny / invalid max_b & nullptr
        assert(select_evict_dflash_block(nullptr, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        assert(select_evict_dflash_block(probs, 3, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 3);
        assert(select_evict_dflash_block(probs, 2, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 2);
        assert(select_evict_dflash_block(probs, 1, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 0);
        assert(select_evict_dflash_block(probs, 0, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 0);

        // NaN, negative, >1.0 clamping safety
        fill_const(probs, 15, NAN);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        fill_const(probs, 15, -5.0f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 4);
        fill_const(probs, 15, 3.5f);
        assert(select_evict_dflash_block(probs, 16, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms) == 16);
    }

    // 3. Brute-force reference parity across 500 random probability profiles & cost regimes
    {
        XorShift32 rng;
        float probs[15];
        for (int trial = 0; trial < 500; ++trial) {
            const float base_p = 0.25f + 0.74f * rng.u01();
            for (int i = 0; i < 15; ++i) {
                float jitter = (rng.u01() - 0.5f) * 0.25f;
                probs[i] = std::max(0.0f, std::min(1.0f, base_p + jitter));
            }
            const int max_bs[4] = {4, 8, 12, 16};
            const int max_b = max_bs[trial & 3];
            const float td = 0.5f + 2.0f * rng.u01();
            const float tb = 4.0f + 10.0f * rng.u01();
            const float tp = 0.2f + 1.8f * rng.u01();
            const int got = select_evict_dflash_block(probs, max_b, td, tb, tp);
            const int ref = ref_select_evict(probs, max_b, td, tb, tp);
            assert(got == ref);
            assert(got == 4 || got == 6 || got == 8 || got == 12 || got == 16);
            assert(got <= max_b);
        }
    }

    // 4. CUDA 13 Conditional SWITCH bucket index mapping & lean bucket quantization
    {
        assert(evict_dflash_block_to_switch_idx(4)  == 0);
        assert(evict_dflash_block_to_switch_idx(6)  == 1);
        assert(evict_dflash_block_to_switch_idx(8)  == 2);
        assert(evict_dflash_block_to_switch_idx(12) == 3);
        assert(evict_dflash_block_to_switch_idx(16) == 4);

        for (int target : {4, 6, 8, 12, 16}) {
            for (int max_rem = 2; max_rem <= 64; ++max_rem) {
                const int b = quantize_dflash_block(target, 16, max_rem, 4096, false, /*allow_lean_buckets=*/true);
                assert(b == 4 || b == 6 || b == 8 || b == 12 || b == 16);
            }
        }
        assert(quantize_dflash_block(16, 16, 4, 4096, false, true) == 4);
        assert(quantize_dflash_block(16, 16, 6, 4096, false, true) == 6);
        assert(quantize_dflash_block(6,  16, 32, 4096, false, true) == 6);
        assert(quantize_dflash_block(4,  16, 32, 4096, false, true) == 4);
    }

    // 5. HybridDrafterController: default v11 lockout vs SPARK_V12_EVICT_DFLASH=1 Prose unlock
    {
        // Default mode (evict_prose_enabled == false): preserves v11 n_acc >= 8 x 2 lockout
        HybridDrafterController ctrl_v11;
        ctrl_v11.evict_prose_enabled = false;
        ctrl_v11.reset(/*start_dflash=*/false, 16);
        assert(!ctrl_v11.state.prefer_dflash);
        for (int acc : {2, 3, 4, 5, 6, 7}) {
            assert(!ctrl_v11.on_eagle_round(acc, false));
            assert(!ctrl_v11.state.prefer_dflash);
        }
        assert(!ctrl_v11.on_eagle_round(8, false));
        assert(ctrl_v11.on_eagle_round(8, false));
        assert(ctrl_v11.state.prefer_dflash && ctrl_v11.state.dflash_cur_block == 16);

        // Opt-in EVICT mode (evict_prose_enabled == true): unlocks lean B in {4, 6, 8} on Prose immediately!
        HybridDrafterController ctrl_v12;
        ctrl_v12.evict_prose_enabled = true;
        ctrl_v12.reset(/*start_dflash=*/false, 16);
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 6);

        // Prose round: stays in DFlash2 at B=4..6 (does NOT demote on n_acc=2!)
        float prose_p[15];
        fill_const(prose_p, 15, 0.62f);
        assert(!ctrl_v12.on_dflash_round(/*n_acc=*/2, /*df_B=*/6, 2.0f, 0.1f, 2.1f, prose_p));
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 4);
        assert(ctrl_v12.select_block(prose_p, 100, 1024) == 4);

        // Transition to Code -> smoothly scales up to B=8
        float code_p[15];
        fill_const(code_p, 15, 0.82f);
        assert(!ctrl_v12.on_dflash_round(/*n_acc=*/5, /*df_B=*/8, 4.5f, 0.2f, 4.8f, code_p));
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 8);

        // Transition to JSON -> smoothly scales up to B=16
        float json_p[15];
        fill_const(json_p, 15, 0.95f);
        assert(!ctrl_v12.on_dflash_round(/*n_acc=*/12, /*df_B=*/16, 11.2f, 0.45f, 11.2f, json_p));
        assert(ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cur_block == 16);

        // Sustained n_acc == 0 collapse -> demotes cleanly to EAGLE-3 with cooldown=4
        ctrl_v12.state.dflash_ema_acc = 0.8f;
        assert(!ctrl_v12.on_dflash_round(0, 4, 0.2f, 0.0f, 0.2f, prose_p));
        assert(!ctrl_v12.on_dflash_round(0, 4, 0.2f, 0.0f, 0.2f, prose_p));
        assert(ctrl_v12.on_dflash_round(0, 4, 0.2f, 0.0f, 0.2f, prose_p));
        assert(!ctrl_v12.state.prefer_dflash);
        assert(ctrl_v12.state.dflash_cooldown == 4);

        // After cooldown expires, EAGLE-3 round with n_acc=3 re-promotes to lean B=6 without n_acc>=8x2 lockout!
        for (int c = 0; c < 4; ++c) {
            assert(!ctrl_v12.on_eagle_round(3, false));
        }
        assert(ctrl_v12.on_eagle_round(3, false));
        assert(ctrl_v12.state.prefer_dflash && ctrl_v12.state.dflash_cur_block == 6);

        // SAM thresholds track lean buckets cleanly
        int mm = 0, md = 0;
        ctrl_v12.sam_thresholds(true, 0, 0, mm, md);
        assert(mm == 6 && md == 6);
        ctrl_v12.state.dflash_cur_block = 4;
        ctrl_v12.sam_thresholds(true, 0, 0, mm, md);
        assert(mm == 4 && md == 4);

        // Env flag parsing (`SPARK_V12_EVICT_DFLASH=1` vs `0`)
        setenv("SPARK_V12_EVICT_DFLASH", "1", 1);
        HybridDrafterController env_ctrl;
        env_ctrl.configure_from_env(16);
        assert(env_ctrl.evict_prose_enabled);
        setenv("SPARK_V12_EVICT_DFLASH", "0", 1);
        env_ctrl.configure_from_env(16);
        assert(!env_ctrl.evict_prose_enabled);
        unsetenv("SPARK_V12_EVICT_DFLASH");
    }

    // 6. HybridDrafterController: Unified Multi-Stem Beam-3 mode (`SPARK_V12_MULTISTEM_TREE=1`)
    {
        setenv("SPARK_V12_MULTISTEM_TREE", "1", 1);
        HybridDrafterController ms_ctrl;
        ms_ctrl.configure_from_env(16);
        assert(ms_ctrl.multistem_tree_enabled);
        ms_ctrl.reset(/*start_dflash=*/false, 16);
        assert(ms_ctrl.state.prefer_dflash);
        assert(ms_ctrl.state.dflash_cur_block == 8);
        assert(ms_ctrl.select_block(nullptr, 100, 1024) == 8);

        // Prose (ema < 4.5): stays active in Multi-Stem DFlash2 at B=8
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/3, /*df_B=*/8, 3.0f, 0.12f, 3.2f));
        assert(ms_ctrl.state.prefer_dflash);
        assert(ms_ctrl.state.dflash_cur_block == 8);

        // Code (4.5 <= ema < 7.5): scales up to B=12
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/7, /*df_B=*/8, 6.2f, 0.25f, 6.8f));
        assert(ms_ctrl.state.dflash_ema_acc >= 4.5f && ms_ctrl.state.dflash_ema_acc < 7.5f);
        assert(ms_ctrl.state.dflash_cur_block == 12);
        assert(ms_ctrl.select_block(nullptr, 100, 1024) == 12);

        // Struct (ema >= 7.5): scales up to B=16
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/11, /*df_B=*/12, 12.0f, 0.55f, 12.0f));
        assert(ms_ctrl.state.dflash_ema_acc >= 7.5f);
        assert(ms_ctrl.state.dflash_cur_block == 16);
        assert(ms_ctrl.select_block(nullptr, 100, 1024) == 16);

        // json_burst forces B=16 even if ema < 7.5
        ms_ctrl.state.dflash_ema_acc = 3.0f;
        ms_ctrl.state.dflash_json_burst = true;
        assert(!ms_ctrl.on_dflash_round(/*n_acc=*/3, /*df_B=*/16, 3.0f, 0.1f, 3.0f));
        assert(ms_ctrl.state.dflash_cur_block == 16);

        // Sustained n_acc==0 collapse -> demotes with cooldown=4, then quickly re-promotes at B=8
        ms_ctrl.state.dflash_json_burst = false;
        ms_ctrl.state.dflash_ema_acc = 0.8f;
        assert(!ms_ctrl.on_dflash_round(0, 8, 0.1f, 0.0f, 0.1f));
        assert(!ms_ctrl.on_dflash_round(0, 8, 0.1f, 0.0f, 0.1f));
        assert(ms_ctrl.on_dflash_round(0, 8, 0.1f, 0.0f, 0.1f));
        assert(!ms_ctrl.state.prefer_dflash && ms_ctrl.state.dflash_cooldown == 4);
        for (int c = 0; c < 4; ++c) assert(!ms_ctrl.on_eagle_round(2, false));
        assert(ms_ctrl.on_eagle_round(2, false));
        assert(ms_ctrl.state.prefer_dflash && ms_ctrl.state.dflash_cur_block == 8);

        setenv("SPARK_V12_MULTISTEM_TREE", "0", 1);
        ms_ctrl.configure_from_env(16);
        assert(!ms_ctrl.multistem_tree_enabled);
        unsetenv("SPARK_V12_MULTISTEM_TREE");
    }

    std::puts("test_v12_evict: ALL PASSED");
    return 0;
}
