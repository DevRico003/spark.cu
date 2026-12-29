#include "mtp_adaptive.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

using chonk::MtpAcceptanceEma;
using chonk::MtpAdaptiveConfig;
using chonk::choose_batched_mtp_k;
using chonk::mtp_desired_k;

int main() {
    // EMA initialization, smoothing, clamping, reset.
    {
        MtpAcceptanceEma st;
        assert(!st.valid && st.ema == 0.0f);
        st.update(0.5f);
        assert(st.valid && std::fabs(st.ema - 0.5f) < 1e-6f);
        st.update(1.0f, 0.25f);
        assert(std::fabs(st.ema - 0.625f) < 1e-6f);
        st.update(0.0f, 0.25f);
        assert(std::fabs(st.ema - 0.46875f) < 1e-6f);
        st.update(2.0f, 0.5f);
        assert(std::fabs(st.ema - 0.734375f) < 1e-6f);  // clamped observed fraction to 1
        st.update(-1.0f, 0.5f);
        assert(std::fabs(st.ema - 0.3671875f) < 1e-6f); // clamped observed fraction to 0
        st.reset();
        assert(!st.valid && st.ema == 0.0f);
    }

    // Desired depth mapping and caps.
    {
        MtpAdaptiveConfig cfg;
        assert(mtp_desired_k(0.0f, 3, cfg) == 1);
        assert(mtp_desired_k(0.29f, 3, cfg) == 1);
        assert(mtp_desired_k(0.30f, 3, cfg) == 2);
        assert(mtp_desired_k(0.54f, 3, cfg) == 2);
        assert(mtp_desired_k(0.55f, 3, cfg) == 3);
        assert(mtp_desired_k(1.0f, 2, cfg) == 2);
        assert(mtp_desired_k(1.0f, 1, cfg) == 1);
        assert(mtp_desired_k(1.0f, 5, cfg) == 3);
    }

    // Uninitialized slots anchor at tuned base_k; no behavior change before observations.
    {
        MtpAdaptiveConfig cfg;
        const float ema[8] = {};
        const bool valid[8] = {};
        assert(choose_batched_mtp_k(ema, valid, 3, 3, 3, cfg) == 3);
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 2);
        assert(choose_batched_mtp_k(ema, valid, 8, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 1, 3, 3, cfg) == 3);
    }

    // Shortest-slot gating: any low-acceptance slot pulls batch depth down.
    {
        MtpAdaptiveConfig cfg;
        const float ema[4] = {0.9f, 0.9f, 0.1f, 0.9f};
        const bool valid[4] = {true, true, true, true};
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 1);

        const float ema2[4] = {0.9f, 0.9f, 0.4f, 0.9f};
        assert(choose_batched_mtp_k(ema2, valid, 4, 2, 3, cfg) == 2); // min desired(0.4)->2
    }

    // Conservative raising: B<=8 may raise by at most +1 (v12 M<=32 fused MoE); B>=9 stays at
    // tuned base_k=1 unless lowered. Uninitialized slots anchor at base.
    {
        MtpAdaptiveConfig cfg;
        float ema[32];
        bool valid[32];
        for (int i = 0; i < 32; ++i) { ema[i] = 0.95f; valid[i] = true; }
        // B=4 short-ctx base=2 -> max raise +1 => 3
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 3);
        // B=4 long-ctx base=1 -> max raise +1 => 2 (not 3)
        assert(choose_batched_mtp_k(ema, valid, 4, 1, 3, cfg) == 2);
        // B=5..8 base=1 raises by +1 => 2 with high EMA (v12 max_raise_batch=8)
        assert(choose_batched_mtp_k(ema, valid, 5, 1, 3, cfg) == 2);
        assert(choose_batched_mtp_k(ema, valid, 8, 1, 3, cfg) == 2);
        // B>=9 base=1 stays at 1 even with perfect EMA
        assert(choose_batched_mtp_k(ema, valid, 9, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 16, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 17, 1, 2, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 32, 1, 1, cfg) == 1);
        // B=2/3 base=3 already max -> stays 3
        assert(choose_batched_mtp_k(ema, valid, 2, 3, 3, cfg) == 3);
        assert(choose_batched_mtp_k(ema, valid, 3, 3, 3, cfg) == 3);
        // One invalid slot anchors B=4 raise at base=2 (cannot raise to 3)
        bool one_bad[4] = {true, true, true, false};
        assert(choose_batched_mtp_k(ema, one_bad, 4, 2, 3, cfg) == 2);
        // Lowering still works for B>=5 only if base>1 or future base changes; B=4 lowers to 1
        float low[4] = {0.95f, 0.95f, 0.05f, 0.95f};
        bool all4[4] = {true, true, true, true};
        assert(choose_batched_mtp_k(low, all4, 4, 2, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, all4, 4, 3, 3, cfg) == 3); // already max
        assert(choose_batched_mtp_k(ema, valid, 0, 2, 3, cfg) == 2); // B<=1 clamp
    }

    // =========================================================================
    // V11 + PR #28 Unified Dual-Drafter Router & B in {8, 12, 16} Tests
    // =========================================================================

    // 1. df_B quantization: strictly {8, 12, 16} (never arbitrary max_rem like 7, 9, 11, 13, 15!)
    {
        using chonk::quantize_dflash_block;
        // Never produce arbitrary max_rem buckets
        assert(quantize_dflash_block(16, 16, 15, 1024, false) == 16);
        assert(quantize_dflash_block(16, 16, 13, 1024, false) == 16);
        assert(quantize_dflash_block(16, 16, 12, 1024, false) == 12);
        assert(quantize_dflash_block(16, 16, 11, 1024, false) == 12);
        assert(quantize_dflash_block(12, 16, 9,  1024, false) == 12);
        assert(quantize_dflash_block(16, 16, 8,  1024, false) == 8);
        assert(quantize_dflash_block(8,  16, 7,  1024, false) == 8);
        assert(quantize_dflash_block(8,  16, 2,  1024, false) == 8);
        // max_rem == 1 -> skip DFlash2 (fall through to M=1)
        assert(quantize_dflash_block(8,  16, 1,  1024, false) == 0);
        // Fixed block mode still never clamps to arbitrary max_rem=13
        assert(quantize_dflash_block(8,  16, 13, 1024, true) == 16);
        assert(quantize_dflash_block(8,  16, 1,  1024, true) == 0);
        // Only clamps to kv_avail + 1 at the absolute end of max_seq_len
        assert(quantize_dflash_block(16, 16, 100, 5, false) == 6);
        assert(quantize_dflash_block(16, 16, 100, 0, false) == 0);
        // Verify ALL max_rem in [2..64] for target in {8, 12, 16} stay strictly in {8, 12, 16}
        for (int target : {8, 12, 16}) {
            for (int max_rem = 2; max_rem <= 64; ++max_rem) {
                const int b = quantize_dflash_block(target, 16, max_rem, 4096, false);
                assert(b == 8 || b == 12 || b == 16);
            }
        }
    }

    // 2. JSON-promote immediate B=16 + 3-round lenient probe (probe_sum_limit=2)
    {
        using chonk::DualDrafterState;
        using chonk::dual_drafter_on_dflash_round;
        using chonk::dual_drafter_on_eagle_round;

        DualDrafterState st;
        st.reset(/*start_dflash=*/false, /*df_B_cfg=*/16);
        assert(!st.prefer_dflash);
        assert(st.dflash_cur_block == 8);
        assert(st.eagle_high_streak == 0);
        assert(st.dflash_probe_rounds == 0);
        assert(st.dflash_probe_acc == 0);
        assert(!st.dflash_json_burst);

        // Even during an active cooldown, json_promote bypasses cooldown -> immediate B=16 + 3-round probe!
        st.dflash_cooldown = 7;
        assert(dual_drafter_on_eagle_round(st, 1, 16, /*promo_mode=*/0, /*json_promote=*/true));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 16);
        assert(std::fabs(st.dflash_ema_acc - 6.5f) < 1e-6f);
        assert(st.dflash_probe_rounds == 3);
        assert(st.dflash_probe_acc == 0);
        assert(st.dflash_json_burst);
        assert(st.dflash_cooldown == 0);

        // False-positive probe: [0, 1, 1] -> sum=2 <= 2. Must NOT abort on round 1 or step down B during probe!
        assert(!dual_drafter_on_dflash_round(st, 0, 16, 16, 0.8f, 0.01f, 0.8f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_probe_rounds == 2 && st.dflash_probe_acc == 0);
        assert(st.dflash_low_streak == 0 && st.dflash_marginal_streak == 0);
        assert(!dual_drafter_on_dflash_round(st, 1, 16, 16, 1.0f, 0.01f, 1.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_probe_rounds == 1 && st.dflash_probe_acc == 1);
        assert(st.dflash_low_streak == 0 && st.dflash_marginal_streak == 0);
        // Round 3: sum = 2 <= 2 -> demote with cooldown=10 and full reset!
        assert(dual_drafter_on_dflash_round(st, 1, 16, 16, 1.2f, 0.01f, 1.2f, false, true, 2));
        assert(!st.prefer_dflash);
        assert(!st.dflash_json_burst);
        assert(st.dflash_cooldown == 10);
        assert(st.dflash_probe_rounds == 0 && st.dflash_probe_acc == 0);
        assert(st.dflash_low_streak == 0 && st.dflash_marginal_streak == 0 && st.dflash_rounds_in_burst == 0);

        // Successful JSON probe: [0, 1, 11] -> sum=12 > 2 stays in DFlash2 B=16 with dflash_json_burst=true!
        assert(dual_drafter_on_eagle_round(st, 2, 16, /*promo_mode=*/0, /*json_promote=*/true));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_probe_rounds == 3 && st.dflash_json_burst);
        assert(!dual_drafter_on_dflash_round(st, 0, 16, 16, 1.0f, 0.02f, 1.0f, false, true, 2));
        assert(!dual_drafter_on_dflash_round(st, 1, 16, 16, 1.5f, 0.02f, 1.5f, false, true, 2));
        assert(!dual_drafter_on_dflash_round(st, 11, 16, 16, 10.5f, 0.40f, 12.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_probe_rounds == 0 && st.dflash_json_burst);
        assert(st.dflash_probe_acc == 12 && st.dflash_rounds_in_burst == 3);

        // Post-probe JSON burst: stays pinned at B=16 even on short value-field dips (n_acc=7, n_acc=4)
        assert(!dual_drafter_on_dflash_round(st, 12, 16, 16, 12.0f, 0.45f, 12.5f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_json_burst);
        st.dflash_ema_acc = 6.0f;
        assert(!dual_drafter_on_dflash_round(st, 7, 16, 16, 6.0f, 0.10f, 6.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_json_burst);
        st.dflash_ema_acc = 4.2f;
        assert(!dual_drafter_on_dflash_round(st, 4, 16, 16, 4.0f, 0.05f, 4.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_json_burst);
        // Enter prose -> still demotes cleanly with cooldown=8 once ema < 3.0 & low_streak >= 2
        bool demoted = false;
        for (int r = 0; r < 6; ++r) {
            demoted = dual_drafter_on_dflash_round(st, 2, st.dflash_cur_block, 16, 1.8f, 0.02f, 1.8f, false, true, 2);
            if (demoted) break;
        }
        assert(demoted);
        assert(!st.prefer_dflash && !st.dflash_json_burst);
        assert(st.dflash_cooldown == 8);

        // Non-JSON post-probe steady state: full adaptive {16, 12, 8} ladder!
        st.reset(true, 16);
        st.dflash_json_burst = false;
        st.dflash_probe_rounds = 0;
        st.dflash_ema_acc = 6.0f;
        assert(!dual_drafter_on_dflash_round(st, 7, 16, 16, 6.0f, 0.10f, 6.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 12);
        st.dflash_ema_acc = 4.2f;
        assert(!dual_drafter_on_dflash_round(st, 4, 12, 16, 4.0f, 0.05f, 4.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 8);
        assert(!dual_drafter_on_dflash_round(st, 7, 8, 16, 6.8f, 0.42f, 11.0f, false, true, 2));
        assert(st.prefer_dflash && st.dflash_cur_block == 16);
    }

    // 3. Default promo_mode=0: promote_min_acc=8 x 2 consecutive rounds & cooldown gating
    {
        using chonk::DualDrafterState;
        using chonk::dual_drafter_on_dflash_round;
        using chonk::dual_drafter_on_eagle_round;

        DualDrafterState st;
        st.reset(false, 16);

        // n_acc < 8 never promotes in unified default mode (preserves EAGLE-3 on prose/coding/sql!)
        for (int acc : {2, 4, 5, 6, 7, 7, 6}) {
            assert(!dual_drafter_on_eagle_round(st, acc, 16));
            assert(!st.prefer_dflash && st.eagle_high_streak == 0);
        }

        // Single n_acc=8 builds streak=1 without promoting; n_acc=7 resets streak to 0
        assert(!dual_drafter_on_eagle_round(st, 8, 16));
        assert(!st.prefer_dflash && st.eagle_high_streak == 1);
        assert(!dual_drafter_on_eagle_round(st, 7, 16));
        assert(!st.prefer_dflash && st.eagle_high_streak == 0);

        // Two consecutive rounds with n_acc >= 8 -> promotes directly to B=16 + 3-round probe (json_burst=false)
        assert(!dual_drafter_on_eagle_round(st, 8, 16));
        assert(!st.prefer_dflash && st.eagle_high_streak == 1);
        assert(dual_drafter_on_eagle_round(st, 9, 16));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 16);
        assert(std::fabs(st.dflash_ema_acc - 6.5f) < 1e-6f);
        assert(st.dflash_probe_rounds == 3 && st.dflash_probe_acc == 0);
        assert(!st.dflash_json_burst);
        assert(st.eagle_high_streak == 0);

        // During cooldown, high n_acc=10 does NOT break cooldown (only json_promote bypasses cooldown!)
        st.prefer_dflash = false;
        st.dflash_cooldown = 3;
        assert(!dual_drafter_on_eagle_round(st, 10, 16));
        assert(!st.prefer_dflash && st.dflash_cooldown == 2 && st.eagle_high_streak == 0);
        assert(!dual_drafter_on_eagle_round(st, 10, 16));
        assert(!st.prefer_dflash && st.dflash_cooldown == 1 && st.eagle_high_streak == 0);
        assert(!dual_drafter_on_eagle_round(st, 10, 16));
        assert(!st.prefer_dflash && st.dflash_cooldown == 0 && st.eagle_high_streak == 0);
        // After cooldown expires, two consecutive n_acc >= 8 promote cleanly again
        assert(!dual_drafter_on_eagle_round(st, 8, 16));
        assert(dual_drafter_on_eagle_round(st, 8, 16));
        assert(st.prefer_dflash && st.dflash_cur_block == 16 && st.dflash_probe_rounds == 3);

        // Marginal 3-round post-probe demotion: interleaved [2, 3, 3] -> demotes with cooldown=8!
        st.reset(true, 16);
        st.dflash_ema_acc = 2.2f;
        assert(!dual_drafter_on_dflash_round(st, 2, 8, 16, 2.5f, 0.05f, 2.5f, false, true)); // ema=2.12, marg=1, low=1
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true)); // ema=2.47, marg=2, low=0
        assert(dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true));  // ema=2.68, marg=3 -> demote!
        assert(!st.prefer_dflash);
        assert(st.dflash_cooldown == 8);

        // Sustained n_acc=3 where ema rises >= 2.7 stays in DFlash2 B=8 (no premature demotion)
        st.reset(true, 16);
        st.dflash_ema_acc = 2.5f;
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true)); // ema=2.70 -> marg=0
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true));
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true));
        assert(st.prefer_dflash && st.dflash_cur_block == 8);

        // Explicit legacy v11 eager rules remain available via promo_mode=1|2|3 for A/B
        st.reset(false, 16);
        assert(dual_drafter_on_eagle_round(st, 4, 16, /*promo_mode=*/3));
        assert(st.prefer_dflash && st.dflash_cur_block == 8 && st.dflash_probe_rounds == 0);
        st.reset(false, 16);
        assert(dual_drafter_on_eagle_round(st, 5, 16, /*promo_mode=*/2));
        assert(st.prefer_dflash && st.dflash_cur_block == 12 && st.dflash_probe_rounds == 0);
        st.reset(false, 16);
        assert(dual_drafter_on_eagle_round(st, 5, 16, /*promo_mode=*/1));
        assert(st.prefer_dflash && st.dflash_cur_block == 8 && st.dflash_probe_rounds == 0);
    }

    // 4. Post-probe n_acc == 4 NEVER stuck at B=16 (steps down cleanly to B=12 then B=8!)
    {
        using chonk::DualDrafterState;
        using chonk::dual_drafter_on_dflash_round;

        DualDrafterState st;
        st.reset(true, 16);
        st.dflash_cur_block = 16;
        st.dflash_ema_acc = 11.0f;
        for (int r = 0; r < 5; ++r) {
            const int cur_b = st.dflash_cur_block;
            assert(!dual_drafter_on_dflash_round(st, 4, cur_b, 16, 4.0f, 0.05f, 4.0f, false, true));
        }
        assert(st.dflash_cur_block == 8);

        // Also test with fwd_e == 0 (no confidence signal)
        st.dflash_cur_block = 16;
        st.dflash_ema_acc = 11.0f;
        for (int r = 0; r < 5; ++r) {
            const int cur_b = st.dflash_cur_block;
            assert(!dual_drafter_on_dflash_round(st, 4, cur_b, 16, 0.0f, 0.0f, 0.0f, false, true));
        }
        assert(st.dflash_cur_block == 8);
    }

    // 5. Dynamic DFlash2 SAM thresholds: B=16 -> 16/16, B=12 -> 12/12, B=8 -> 8/8, env overrides respected
    {
        using chonk::dflash_sam_thresholds;
        int mm = 0, md = 0;
        dflash_sam_thresholds(8, true, 0, 0, mm, md);
        assert(mm == 8 && md == 8);
        dflash_sam_thresholds(12, true, 0, 0, mm, md);
        assert(mm == 12 && md == 12);
        dflash_sam_thresholds(16, true, 0, 0, mm, md);
        assert(mm == 16 && md == 16);
        // Env override takes precedence
        dflash_sam_thresholds(16, true, 6, 7, mm, md);
        assert(mm == 6 && md == 7);
        // Legacy A/B mode (SPARK_V11_DFLASH_ROUTER=0)
        dflash_sam_thresholds(8, false, 0, 0, mm, md);
        assert(mm == 16 && md == 16);
    }

    std::puts("test_mtp_adaptive: ALL PASSED");
    return 0;
}
