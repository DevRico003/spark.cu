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

    // Conservative raising: B<=4 may raise by at most +1; B>=5 stays at tuned base_k=1
    // unless lowered (not possible below 1). Uninitialized slots anchor at base.
    {
        MtpAdaptiveConfig cfg;
        float ema[32];
        bool valid[32];
        for (int i = 0; i < 32; ++i) { ema[i] = 0.95f; valid[i] = true; }
        // B=4 short-ctx base=2 -> max raise +1 => 3
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 3);
        // B=4 long-ctx base=1 -> max raise +1 => 2 (not 3)
        assert(choose_batched_mtp_k(ema, valid, 4, 1, 3, cfg) == 2);
        // B>=5 base=1 stays at 1 even with perfect EMA
        assert(choose_batched_mtp_k(ema, valid, 5, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 8, 1, 3, cfg) == 1);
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
    // V11 Surgeon L: Renewal-Reward Dual-Drafter Router & B in {8, 12, 16} Tests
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

    // 2. Full lifecycle: Cold start -> Code B=8 -> Struct B=16 -> Prose demote -> Cooldown -> Re-promote
    {
        using chonk::DualDrafterState;
        using chonk::dual_drafter_on_dflash_round;
        using chonk::dual_drafter_on_eagle_round;

        DualDrafterState st;
        st.reset(/*start_dflash=*/false, /*df_B_cfg=*/16);
        assert(!st.prefer_dflash);
        assert(st.dflash_cur_block == 8);
        assert(std::fabs(st.dflash_ema_acc - 4.0f) < 1e-6f);
        assert(std::fabs(st.eagle_ema_acc - 2.5f) < 1e-6f);
        assert(st.dflash_cooldown == 0);
        assert(st.dflash_low_streak == 0);

        // Cold start in EAGLE-3 on prose (n_acc=2) -> stays in EAGLE-3
        assert(!dual_drafter_on_eagle_round(st, 2, 16));
        assert(!st.prefer_dflash);

        // Enters Code (n_acc=4) -> promotes cleanly to DFlash2 B=8
        assert(dual_drafter_on_eagle_round(st, 4, 16));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 8);
        assert(std::fabs(st.dflash_ema_acc - 4.5f) < 1e-6f);

        // Code steady state on B=8 (n_acc=4, fwd_e=4.2, tail_surv=0.10) -> stays at B=8
        assert(!dual_drafter_on_dflash_round(st, 4, 8, 16, 4.2f, 0.10f, 4.2f, false, true));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 8);

        // Transitions to Structured JSON (n_acc=7, tail_surv=0.42, proj15=11.0) -> jumps to B=16!
        assert(!dual_drafter_on_dflash_round(st, 7, 8, 16, 6.8f, 0.42f, 11.0f, false, true));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 16);

        // Steady Struct at B=16 (n_acc=12, tail_surv=0.45, proj15=12.5) -> stays B=16
        assert(!dual_drafter_on_dflash_round(st, 12, 16, 16, 12.0f, 0.45f, 12.5f, false, true));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 16);

        // Enters Prose (n_acc=2, fwd_e=1.8, tail_surv=0.02): first drops immediately to B=8,
        // then demotes cleanly once ema < 3.0 with consecutive low rounds!
        bool demoted = false;
        for (int r = 0; r < 6; ++r) {
            const int cur_b = st.dflash_cur_block;
            demoted = dual_drafter_on_dflash_round(st, 2, cur_b, 16, 1.8f, 0.02f, 1.8f, false, true);
            if (r == 0) assert(st.dflash_cur_block == 8); // never stuck at B=16/12 on prose!
            if (demoted) break;
        }
        assert(demoted);
        assert(!st.prefer_dflash);
        assert(st.dflash_cooldown == 4);

        // Cooldown rounds on prose (n_acc=2): MUST NOT auto-promote when cooldown hits 0!
        for (int r = 0; r < 6; ++r) {
            assert(!dual_drafter_on_eagle_round(st, 2, 16));
            assert(!st.prefer_dflash);
        }
        assert(st.dflash_cooldown == 0);

        // Re-enters Code (n_acc=4) after cooldown -> cleanly re-promotes to B=8!
        assert(dual_drafter_on_eagle_round(st, 4, 16));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 8);
    }

    // 3. Round-1 fast abort (cooldown=5), early cooldown break on n_acc>=5, and direct B=16 jump on n_acc>=6
    {
        using chonk::DualDrafterState;
        using chonk::dual_drafter_on_dflash_round;
        using chonk::dual_drafter_on_eagle_round;

        DualDrafterState st;
        st.reset(true, 16);
        // Round 1 of burst with n_acc=1, fwd_e=1.5 < 2.2 -> immediate abort, cooldown=5
        assert(dual_drafter_on_dflash_round(st, 1, 8, 16, 1.5f, 0.01f, 1.5f, false, true));
        assert(!st.prefer_dflash);
        assert(st.dflash_cooldown == 5);

        // n_acc=4 during cooldown does NOT break cooldown early
        assert(!dual_drafter_on_eagle_round(st, 4, 16));
        assert(!st.prefer_dflash);
        assert(st.dflash_cooldown == 4);

        // n_acc=5 breaks cooldown early and promotes to B=8
        assert(dual_drafter_on_eagle_round(st, 5, 16));
        assert(st.prefer_dflash);
        assert(st.dflash_cooldown == 0);
        assert(st.dflash_cur_block == 8);

        // Marginal 3-round demotion: interleaved [2, 3, 3] where low_streak resets on 3,
        // but n_acc<=3 && ema<2.7 && fwd_e<2.8 holds for 3 consecutive rounds -> demotes (cooldown=4)!
        st.reset(true, 16);
        st.dflash_ema_acc = 2.2f;
        assert(!dual_drafter_on_dflash_round(st, 2, 8, 16, 2.5f, 0.05f, 2.5f, false, true)); // ema=2.12, marg=1, low=1
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true)); // ema=2.47, marg=2, low=0
        assert(dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true));  // ema=2.68, marg=3 -> demote!
        assert(!st.prefer_dflash);
        assert(st.dflash_cooldown == 4);

        // Sustained n_acc=3 where ema rises >= 2.7 stays in DFlash2 B=8 (no premature demotion)
        st.reset(true, 16);
        st.dflash_ema_acc = 2.5f;
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true)); // ema=2.70 -> marg=0
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true));
        assert(!dual_drafter_on_dflash_round(st, 3, 8, 16, 2.5f, 0.05f, 2.5f, false, true));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 8);

        // Direct jump straight to B=16 on n_acc>=6 (also breaks cooldown early)
        st.prefer_dflash = false;
        st.dflash_cooldown = 4;
        assert(dual_drafter_on_eagle_round(st, 6, 16));
        assert(st.prefer_dflash);
        assert(st.dflash_cur_block == 16);
        assert(std::fabs(st.dflash_ema_acc - 6.5f) < 1e-6f);
    }

    // 4. n_acc == 4 NEVER stuck at B=16 (steps down cleanly to B=12 then B=8!)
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

    // 5. Dynamic DFlash2 SAM thresholds: B=8 -> 8/8, B=12/16 -> 10/10, env overrides respected
    {
        using chonk::dflash_sam_thresholds;
        int mm = 0, md = 0;
        dflash_sam_thresholds(8, true, 0, 0, mm, md);
        assert(mm == 8 && md == 8);
        dflash_sam_thresholds(12, true, 0, 0, mm, md);
        assert(mm == 10 && md == 10);
        dflash_sam_thresholds(16, true, 0, 0, mm, md);
        assert(mm == 10 && md == 10);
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
