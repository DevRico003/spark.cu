#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace chonk {

inline int default_mtp_adapt_max_batch() {
    const char* e = std::getenv("SPARK_MTP_ADAPT_MAX_BATCH");
    if (!e || !*e) return 8;
    const int v = std::atoi(e);
    return std::max(1, std::min(32, v));
}

struct MtpAdaptiveConfig {
    float alpha = 0.25f;        // EMA smoothing factor for per-slot draft acceptance
    float k2_threshold = 0.30f; // accepted-fraction EMA to allow depth >= 2
    float k3_threshold = 0.55f; // accepted-fraction EMA to allow depth >= 3
    int max_k = 3;              // engine-supported batched MTP draft depth cap
    int max_raise_batch = default_mtp_adapt_max_batch(); // B<=8 may raise above base_k (SPARK_MTP_ADAPT_MAX_BATCH)
    int max_raise_step = 1;     // raise above base_k by at most +1 (e.g. B=4 base 2 -> max 3, B=8 base 1 -> max 2)
};

struct MtpAcceptanceEma {
    float ema = 0.0f;
    bool valid = false;

    void reset() {
        ema = 0.0f;
        valid = false;
    }

    // observed_fraction = accepted_drafts / proposed_drafts in [0, 1].
    void update(float observed_fraction, float alpha = 0.25f) {
        const float obs = std::clamp(observed_fraction, 0.0f, 1.0f);
        if (!valid) {
            ema = obs;
            valid = true;
        } else {
            ema += alpha * (obs - ema);
        }
    }
};

inline int mtp_desired_k(float ema, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    if (cap <= 1) return 1;
    if (ema >= cfg.k3_threshold) return std::min(3, cap);
    if (ema >= cfg.k2_threshold) return std::min(2, cap);
    return 1;
}

// Uniform batched verify width decision.
// Every active slot proposes a desired depth from its EMA; slots without EMA yet anchor at
// the tuned default base_k so startup behavior matches the fixed-depth path. Shortest-slot
// gating takes the minimum proposed depth across active slots:
//   - lowering below base_k is always allowed (saves wasted verify rows on low-EMA slots);
//   - raising above base_k is allowed only for B <= max_raise_batch (4) and by at most
//     max_raise_step (+1), because B>=5 default k=1 is already bandwidth-tuned and raising
//     there regressed batched throughput.
inline int choose_batched_mtp_k(const float* slot_emas, const bool* slot_valid, int B,
                                int base_k, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    const int anchor = std::max(1, std::min(base_k, cap));
    if (B <= 1) return anchor;
    const int raise_cap = (B <= cfg.max_raise_batch)
                              ? std::min(cap, anchor + std::max(0, cfg.max_raise_step))
                              : anchor;
    int k = raise_cap;
    for (int b = 0; b < B; ++b) {
        int desired = anchor;
        if (slot_valid != nullptr && slot_valid[b] && slot_emas != nullptr) {
            desired = mtp_desired_k(slot_emas[b], raise_cap, cfg);
        }
        desired = std::max(1, std::min(desired, raise_cap));
        k = std::min(k, desired);
    }
    return std::max(1, std::min(k, raise_cap));
}

// ============================================================================
// V11 Unified Renewal-Reward Dual-Drafter (EAGLE-3 DynMorph <-> DFlash2) &
// Zero-Cold-Capture Adaptive Block Size B in {8, 12, 16} Router (0.0000 KL!)
// ============================================================================
struct DualDrafterState {
    bool  prefer_dflash = false;
    int   dflash_cur_block = 8;
    float dflash_ema_acc = 4.0f;
    float eagle_ema_acc = 2.5f;
    int   dflash_cooldown = 0;
    int   dflash_low_streak = 0;
    int   dflash_marginal_streak = 0;
    int   dflash_rounds_in_burst = 0;
    int   dflash_total_rounds = 0;
    int   eagle_high_streak = 0;
    int   dflash_probe_rounds = 0;
    int   dflash_probe_acc = 0;
    bool  dflash_json_burst = false;

    void reset(bool start_dflash = false, int df_B_cfg = 16) {
        prefer_dflash = start_dflash;
        dflash_cur_block = std::min(8, std::max(2, df_B_cfg));
        dflash_ema_acc = 4.0f;
        eagle_ema_acc = 2.5f;
        dflash_cooldown = 0;
        dflash_low_streak = 0;
        dflash_marginal_streak = 0;
        dflash_rounds_in_burst = 0;
        dflash_total_rounds = 0;
        eagle_high_streak = 0;
        dflash_probe_rounds = 0;
        dflash_probe_acc = 0;
        dflash_json_burst = false;
    }
};

// Quantize DFlash2 verify block size to prewarmed buckets {8, 12, 16} (or {4, 6, 8, 12, 16}
// when allow_lean_buckets == true for V12 EVICT; never clamping to arbitrary max_rem like
// 7, 9, 11, 13, 15 which would trigger cold CUDA graph captures; caller's
// n_emit = std::min(n_acc + 1, max_rem) truncates and rolls back GDP cleanly).
// Only clamps to kv_avail + 1 at the absolute end of max_seq_len.
// Returns 0 when max_rem < 2 or kv_avail < 1 or df_B_cfg < 2 (fall back to M=1).
inline int quantize_dflash_block(int target_B, int df_B_cfg, int max_rem, int kv_avail,
                                 bool fixed_block = false, bool allow_lean_buckets = false) {
    if (max_rem < 2 || kv_avail < 1 || df_B_cfg < 2) return 0;
    int b = df_B_cfg;
    if (!fixed_block) {
        if (allow_lean_buckets && df_B_cfg >= 4) {
            if (target_B >= 16 && df_B_cfg >= 16) {
                b = 16;
            } else if (target_B >= 12 && df_B_cfg >= 12) {
                b = 12;
            } else if (target_B >= 8 && df_B_cfg >= 8) {
                b = 8;
            } else if (target_B >= 6 && df_B_cfg >= 6) {
                b = 6;
            } else {
                b = 4;
            }
            if (max_rem <= 4) {
                b = 4;
            } else if (max_rem <= 6 && b > 6) {
                b = 6;
            } else if (max_rem <= 8 && b > 8) {
                b = 8;
            } else if (max_rem <= 12 && b > 12) {
                b = 12;
            }
        } else if (df_B_cfg >= 8) {
            if (target_B >= 16 && df_B_cfg >= 16) {
                b = 16;
            } else if (target_B >= 12 && df_B_cfg >= 12) {
                b = 12;
            } else {
                b = 8;
            }
            // Step down only to smaller prewarmed buckets when max_rem fits cleanly inside them.
            if (max_rem <= 8) {
                b = 8;
            } else if (max_rem <= 12 && b > 12) {
                b = 12;
            }
        }
    }
    b = std::min({b, df_B_cfg, kv_avail + 1});
    return (b >= 2) ? b : 0;
}

// Uncensored confidence-gated EMA + adaptive B in {8, 12, 16} bucket update.
// Returns fwd_e used for blending and demotion checks.
inline float dflash_update_adaptive_block(
    int n_acc, int df_B, int df_B_cfg,
    float e_acc, float tail_surv, float e_acc_proj15,
    float& dflash_ema_acc, int& dflash_cur_block) {
    const float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;
    float obs_eff = static_cast<float>(n_acc);
    if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
        obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
    }
    dflash_ema_acc = 0.60f * dflash_ema_acc + 0.40f * obs_eff;
    const float blend_e = (fwd_e > 0.0f)
                              ? (0.55f * dflash_ema_acc + 0.45f * fwd_e)
                              : dflash_ema_acc;
    if (df_B_cfg >= 16 && (n_acc >= 10 || (n_acc >= 7 && tail_surv >= 0.30f) || blend_e >= 6.8f)) {
        dflash_cur_block = 16;
    } else if (df_B_cfg >= 12 && (n_acc >= 7 || (n_acc >= 5 && tail_surv >= 0.25f) || blend_e >= 5.0f)) {
        dflash_cur_block = 12;
    } else {
        dflash_cur_block = std::min(8, df_B_cfg);
    }
    return fwd_e;
}

// Update dual-drafter state after a DFlash2 verify round.
// Returns true iff DFlash2 should demote cleanly to EAGLE-3 DynMorph.
inline bool dual_drafter_on_dflash_round(
    DualDrafterState& st,
    int n_acc, int df_B, int df_B_cfg,
    float e_acc, float tail_surv, float e_acc_proj15,
    bool fixed_block, bool hybrid_dflash,
    int probe_sum_limit = 2) {
    float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;

    // 3-round opening probe (PR #28 + v11 unified): keep B=df_B_cfg, update uncensored EMA,
    // skip Round-1 abort and low/marginal streaks, demote only if 3-round sum <= probe_sum_limit.
    if (hybrid_dflash && st.dflash_probe_rounds > 0) {
        float obs_eff = static_cast<float>(n_acc);
        if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
            obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
        }
        st.dflash_ema_acc = 0.60f * st.dflash_ema_acc + 0.40f * obs_eff;
        st.dflash_cur_block = df_B_cfg;
        ++st.dflash_rounds_in_burst;
        ++st.dflash_total_rounds;
        --st.dflash_probe_rounds;
        st.dflash_probe_acc += n_acc;
        if (st.dflash_probe_rounds == 0 && st.dflash_probe_acc <= probe_sum_limit) {
            st.dflash_cooldown = 10;
            st.prefer_dflash = false;
            st.dflash_json_burst = false;
            st.eagle_ema_acc = 2.0f;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            return true;
        }
        return false;
    }

    // Steady-state post-probe: pin B=df_B_cfg during confirmed JSON bursts (avoids mid-JSON
    // B=16->B=8/12 dips on short random value fields while preserving adaptive {8,12,16} on Code/Prose).
    const bool lock_full_block = fixed_block || st.dflash_json_burst;
    if (!lock_full_block) {
        fwd_e = dflash_update_adaptive_block(
            n_acc, df_B, df_B_cfg, e_acc, tail_surv, e_acc_proj15,
            st.dflash_ema_acc, st.dflash_cur_block);
    } else {
        float obs_eff = static_cast<float>(n_acc);
        if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
            obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
        }
        st.dflash_ema_acc = 0.60f * st.dflash_ema_acc + 0.40f * obs_eff;
        if (st.dflash_json_burst) {
            st.dflash_cur_block = df_B_cfg;
        }
    }

    if (!hybrid_dflash) return false;

    ++st.dflash_rounds_in_burst;
    ++st.dflash_total_rounds;

    if (n_acc <= 2) {
        ++st.dflash_low_streak;
    } else {
        st.dflash_low_streak = 0;
    }
    if (n_acc <= 3 && st.dflash_ema_acc < 2.7f && fwd_e < 2.8f) {
        ++st.dflash_marginal_streak;
    } else {
        st.dflash_marginal_streak = 0;
    }

    bool demote = false;
    if (st.dflash_rounds_in_burst == 1 && n_acc <= 1 && fwd_e < 2.2f) {
        demote = true;
        st.dflash_cooldown = 5;
    } else if (st.dflash_low_streak >= 2 && st.dflash_ema_acc < 3.0f) {
        demote = true;
        st.dflash_cooldown = 8;
    } else if (st.dflash_marginal_streak >= 3) {
        demote = true;
        st.dflash_cooldown = 8;
    }

    if (demote) {
        st.prefer_dflash = false;
        st.dflash_json_burst = false;
        st.eagle_ema_acc = 2.0f;
        st.eagle_high_streak = 0;
        st.dflash_low_streak = 0;
        st.dflash_marginal_streak = 0;
        st.dflash_rounds_in_burst = 0;
        st.dflash_probe_rounds = 0;
        st.dflash_probe_acc = 0;
    }
    return demote;
}

// Update dual-drafter state after an EAGLE-3 DynMorph verify round.
// promo_mode:
//   0 (default, PR #28 + v11 unified):
//     1) json_promote bypasses cooldown -> direct B=df_B_cfg, 3-round probe, dflash_json_burst=true
//     2) cooldown > 0 -> decrement cooldown, reset eagle_high_streak
//     3) n_acc >= promote_min_acc (8) for promote_streak (2) consecutive rounds -> direct B=df_B_cfg, 3-round probe
//   1 (legacy v11 sat-gated): n_acc >= 5 || (n_acc >= 4 && eagle_ema >= 3.30f)
//   2 (legacy v11 burst-12): n_acc >= 5 -> B=12; n_acc >= 4 && eagle_ema >= 3.50f -> B=8
//   3 (legacy v11 eager): n_acc >= 4 || (n_acc >= 3 && eagle_ema >= 2.75f)
// Returns true iff EAGLE-3 should promote cleanly to DFlash2.
inline bool dual_drafter_on_eagle_round(
    DualDrafterState& st, int n_acc, int df_B_cfg, int promo_mode = 0,
    bool json_promote = false, int promote_min_acc = 8, int promote_streak = 2) {
    st.eagle_ema_acc = 0.65f * st.eagle_ema_acc + 0.35f * static_cast<float>(n_acc);
    if (promo_mode == 0) {
        if (json_promote) {
            st.prefer_dflash = true;
            st.dflash_cur_block = df_B_cfg;
            st.dflash_ema_acc = 6.5f;
            st.dflash_probe_rounds = 3;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = true;
            st.dflash_cooldown = 0;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
        if (st.dflash_cooldown > 0) {
            --st.dflash_cooldown;
            st.eagle_high_streak = 0;
            return false;
        }
        if (n_acc >= promote_min_acc) {
            if (++st.eagle_high_streak >= std::max(1, promote_streak)) {
                st.prefer_dflash = true;
                st.dflash_cur_block = df_B_cfg;
                st.dflash_ema_acc = 6.5f;
                st.dflash_probe_rounds = 3;
                st.dflash_probe_acc = 0;
                st.dflash_json_burst = false;
                st.eagle_high_streak = 0;
                st.dflash_low_streak = 0;
                st.dflash_marginal_streak = 0;
                st.dflash_rounds_in_burst = 0;
                return true;
            }
            return false;
        }
        st.eagle_high_streak = 0;
        return false;
    }

    // Legacy v11 eager rules (opt-in via SPARK_V11_EAGLE_PROMO_MODE=1|2|3 for A/B)
    bool can_promote = false;
    if (st.dflash_cooldown > 0) {
        --st.dflash_cooldown;
        if (n_acc >= 5) {
            st.dflash_cooldown = 0;
            can_promote = true;
        }
    } else {
        can_promote = true;
    }
    if (can_promote) {
        if (n_acc >= 6) {
            st.prefer_dflash = true;
            st.dflash_cur_block = df_B_cfg;
            st.dflash_ema_acc = 6.5f;
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = false;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
        if (promo_mode == 2 && n_acc >= 5) {
            st.prefer_dflash = true;
            st.dflash_cur_block = std::min(12, df_B_cfg);
            st.dflash_ema_acc = 5.5f;
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = false;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
        const bool trig = (promo_mode == 1)
            ? (n_acc >= 5 || (n_acc >= 4 && st.eagle_ema_acc >= 3.30f))
            : (promo_mode == 2)
                ? (n_acc >= 4 && st.eagle_ema_acc >= 3.50f)
                : (n_acc >= 4 || (n_acc >= 3 && st.eagle_ema_acc >= 2.75f));
        if (trig) {
            st.prefer_dflash = true;
            st.dflash_cur_block = std::min(8, df_B_cfg);
            st.dflash_ema_acc = std::max(4.0f, static_cast<float>(n_acc) + 0.5f);
            st.dflash_probe_rounds = 0;
            st.dflash_probe_acc = 0;
            st.dflash_json_burst = false;
            st.eagle_high_streak = 0;
            st.dflash_low_streak = 0;
            st.dflash_marginal_streak = 0;
            st.dflash_rounds_in_burst = 0;
            return true;
        }
    }
    return false;
}

// Dynamic SAM preemption thresholds when DFlash2 is the active drafter:
//   B >= 16 -> 16/16; B >= 12 -> 12/12; B >= 8 -> 8/8; B >= 6 -> 6/6; else 4/4 (overridable via env > 0).
inline void dflash_sam_thresholds(int dflash_cur_block, bool v11_router,
                                  int env_match_override, int env_draft_override,
                                  int& out_min_match, int& out_min_draft) {
    int def_val = 16;
    if (v11_router) {
        if (dflash_cur_block >= 16)      def_val = 16;
        else if (dflash_cur_block >= 12) def_val = 12;
        else if (dflash_cur_block >= 8)  def_val = 8;
        else if (dflash_cur_block >= 6)  def_val = 6;
        else                             def_val = 4;
    }
    out_min_match = (env_match_override > 0) ? env_match_override : def_val;
    out_min_draft = (env_draft_override > 0) ? env_draft_override : def_val;
}

// ============================================================================
// V12 EVICT: MoE-Cost-Aware Dynamic Block Selector (B in {4, 6, 8, 12, 16}) +
//            HybridDrafterController (`SPARK_V12_EVICT_DFLASH=1`)
//
// Maximizes expected renewal-reward token throughput (tokens / ms):
//   B* = argmax_{B in {4, 6, 8, 12, 16}, B <= max_b}
//          (1 + sum_{t=1}^{B-1} S_t) / (t_draft + t_base + t_per_tok * B)
// where S_t = prod_{j=1..t} q_j with q_j = top1_probs[j - 1] in [0, 1].
// ============================================================================

struct EvictBlockConfig {
    float t_draft_ms          = 1.20f; // DFlash2 draft forward latency (ms)
    float t_base_ms           = 8.50f; // Fixed trunk verify overhead (ms)
    float t_per_tok_ms        = 0.95f; // Marginal MoE DRAM latency per verified token (ms/tok)
    int   max_b               = 16;    // Maximum verify block size (<= 16)
    bool  evict_prose_enabled = false; // SPARK_V12_EVICT_DFLASH=1 opt-in lean B in {4, 6, 8} on Prose
};

// Map EVICT block size B in {4, 6, 8, 12, 16} -> CUDA 13 Conditional SWITCH bucket index [0..4]
#ifdef __CUDACC__
__host__ __device__
#endif
inline int evict_dflash_block_to_switch_idx(int B) {
    if (B <= 4)  return 0;
    if (B <= 6)  return 1;
    if (B <= 8)  return 2;
    if (B <= 12) return 3;
    return 4;
}

// Host (and __host__ __device__ under NVCC) EVICT dynamic block selector.
// `top1_probs` contains the per-slot top-1 draft probabilities q_1..q_{max_b-1}
// at indices 0..max_b-2 (length >= max_b - 1).
#ifdef __CUDACC__
__host__ __device__
#endif
inline int select_evict_dflash_block(
    const float* top1_probs,
    int max_b,
    float t_draft_ms,
    float t_base_ms,
    float t_per_tok_ms) {

    if (max_b < 2) return 0;
    if (max_b < 4) return max_b;
    const int eff_max_b = (max_b > 16) ? 16 : max_b;
    if (top1_probs == nullptr) return 4;

    constexpr int kBuckets[5] = {4, 6, 8, 12, 16};

    float surv = 1.0f;
    float exp_toks = 1.0f; // anchor token t=0 always emitted
    int best_b = 4;
    float best_rate = -1.0f;
    int t_computed = 0; // highest draft index t (1-based) already folded into exp_toks

    for (int bi = 0; bi < 5; ++bi) {
        const int B = kBuckets[bi];
        if (B > eff_max_b) break;

        while (t_computed < B - 1) {
            float p = top1_probs[t_computed];
            if (!(p > 0.0f)) {
                p = 0.0f;
            } else if (p > 1.0f) {
                p = 1.0f;
            }
            surv *= p;
            exp_toks += surv;
            ++t_computed;
        }

        float denom = t_draft_ms + t_base_ms + t_per_tok_ms * static_cast<float>(B);
        if (!(denom > 1e-6f)) denom = 1e-6f;
        const float rate = exp_toks / denom;
        if (best_rate < 0.0f || rate > best_rate) {
            best_rate = rate;
            best_b = B;
        }
    }
    return best_b;
}

inline int select_evict_dflash_block(const float* top1_probs, const EvictBlockConfig& cfg) {
    return select_evict_dflash_block(
        top1_probs, cfg.max_b, cfg.t_draft_ms, cfg.t_base_ms, cfg.t_per_tok_ms);
}

#ifdef __CUDACC__
// Companion __device__ inline version callable inside CUDA 13 Conditional SWITCH graphs!
__device__ __forceinline__ int select_evict_dflash_block_device(
    const float* __restrict__ top1_probs,
    int max_b,
    float t_draft_ms,
    float t_base_ms,
    float t_per_tok_ms) {
    return select_evict_dflash_block(top1_probs, max_b, t_draft_ms, t_base_ms, t_per_tok_ms);
}

// Device helper reading directly from DFlash2's [max_b - 1, 32] probability table
// (computes max_{k=0..31} per draft slot on the fly for CUDA 13 Conditional SWITCH selector kernels).
__device__ __forceinline__ int select_evict_dflash_block_from_top32_device(
    const float* __restrict__ d_dflash_probs_top32,
    int max_b,
    float t_draft_ms,
    float t_base_ms,
    float t_per_tok_ms) {
    if (max_b < 2) return 0;
    if (max_b < 4) return max_b;
    const int eff_max_b = (max_b > 16) ? 16 : max_b;
    if (d_dflash_probs_top32 == nullptr) return 4;

    float top1[15];
    for (int j = 0; j < eff_max_b - 1; ++j) {
        const float* row = d_dflash_probs_top32 + static_cast<size_t>(j) * 32;
        float mx = 0.0f;
        for (int k = 0; k < 32; ++k) {
            float v = row[k];
            if (isfinite(v) && v > mx) mx = v;
        }
        top1[j] = (mx > 1.0f) ? 1.0f : mx;
    }
    return select_evict_dflash_block(top1, eff_max_b, t_draft_ms, t_base_ms, t_per_tok_ms);
}
#endif

// V12 HybridDrafterController: wraps DualDrafterState + optional EVICT Prose mode
// (`SPARK_V12_EVICT_DFLASH=1`) + Unified Multi-Stem Beam-3 Tree mode
// (`SPARK_V12_MULTISTEM_TREE=1`) unlocking Prose without requiring the v11
// `n_acc >= 8 x 2` promotion lockout.
struct HybridDrafterController {
    DualDrafterState state{};
    EvictBlockConfig evict_cfg{};
    bool evict_prose_enabled    = false; // SPARK_V12_EVICT_DFLASH=1
    bool multistem_tree_enabled = false; // SPARK_V12_MULTISTEM_TREE=1
    int  df_B_cfg               = 16;
    bool fixed_block            = false;
    bool hybrid_dflash          = true;
    int  promo_mode             = 0;
    int  promote_min_acc        = 8;
    int  promote_streak         = 2;
    int  probe_sum_limit        = 2;
    int  evict_zero_streak      = 0;

    static bool env_evict_prose_enabled() {
        const char* e = std::getenv("SPARK_V12_EVICT_DFLASH");
        return (e != nullptr) && (std::atoi(e) != 0);
    }

    static bool env_multistem_tree_enabled() {
        const char* e = std::getenv("SPARK_V12_MULTISTEM_TREE");
        return (e != nullptr) && (std::atoi(e) != 0);
    }

    void configure_from_env(int cfg_df_B = 16) {
        df_B_cfg = cfg_df_B;
        evict_cfg.max_b = cfg_df_B;
        evict_prose_enabled = env_evict_prose_enabled();
        multistem_tree_enabled = env_multistem_tree_enabled();
        evict_cfg.evict_prose_enabled = evict_prose_enabled;
    }

    void reset(bool start_dflash = false, int cfg_df_B = 16) {
        df_B_cfg = cfg_df_B;
        evict_cfg.max_b = cfg_df_B;
        evict_cfg.evict_prose_enabled = evict_prose_enabled;
        evict_zero_streak = 0;
        if (multistem_tree_enabled) {
            // Unlock Multi-Stem Beam-3 DFlash2 directly on Prose at B=8 without n_acc >= 8 x 2 lockout!
            state.reset(/*start_dflash=*/true, cfg_df_B);
            state.dflash_cur_block = std::min(8, std::max(4, cfg_df_B));
            state.dflash_ema_acc = start_dflash ? 6.5f : 3.5f;
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
        } else if (evict_prose_enabled) {
            // Unlock lean DFlash2 directly on Prose without waiting for n_acc >= 8 x 2 lockout!
            state.reset(/*start_dflash=*/true, cfg_df_B);
            state.dflash_cur_block = start_dflash
                ? std::min(8, std::max(4, cfg_df_B))
                : std::min(6, std::max(4, cfg_df_B));
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
        } else {
            state.reset(start_dflash, cfg_df_B);
        }
    }

    int select_block(const float* top1_probs, int max_rem, int kv_avail) const {
        if (multistem_tree_enabled) {
            return quantize_dflash_block(
                state.dflash_cur_block, df_B_cfg, max_rem, kv_avail, fixed_block, /*allow_lean_buckets=*/false);
        }
        if (evict_prose_enabled && !fixed_block && top1_probs != nullptr) {
            const int b_star = select_evict_dflash_block(
                top1_probs, df_B_cfg,
                evict_cfg.t_draft_ms, evict_cfg.t_base_ms, evict_cfg.t_per_tok_ms);
            return quantize_dflash_block(b_star, df_B_cfg, max_rem, kv_avail, false, /*allow_lean_buckets=*/true);
        }
        return quantize_dflash_block(
            state.dflash_cur_block, df_B_cfg, max_rem, kv_avail, fixed_block, evict_prose_enabled);
    }

    // Update controller after a DFlash2 verify round.
    // Returns true iff DFlash2 should demote to EAGLE-3 DynMorph.
    bool on_dflash_round(
        int n_acc, int df_B,
        float e_acc, float tail_surv, float e_acc_proj15,
        const float* next_top1_probs = nullptr) {
        if (multistem_tree_enabled) {
            const float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;
            float obs_eff = static_cast<float>(n_acc);
            if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
                obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
            }
            state.dflash_ema_acc = 0.60f * state.dflash_ema_acc + 0.40f * obs_eff;
            ++state.dflash_rounds_in_burst;
            ++state.dflash_total_rounds;

            if (!fixed_block) {
                if (state.dflash_json_burst || (df_B_cfg >= 16 && state.dflash_ema_acc >= 7.5f)) {
                    state.dflash_cur_block = std::min(16, df_B_cfg);
                } else if (df_B_cfg >= 12 && state.dflash_ema_acc >= 4.5f) {
                    state.dflash_cur_block = std::min(12, df_B_cfg);
                } else {
                    state.dflash_cur_block = std::min(8, df_B_cfg);
                }
            }

            if (!hybrid_dflash) return false;

            // Stay active in Multi-Stem DFlash2 on Prose; only demote on sustained total collapse.
            if (n_acc == 0) {
                ++evict_zero_streak;
            } else {
                evict_zero_streak = 0;
            }
            if (evict_zero_streak >= 3 && state.dflash_ema_acc < 1.0f) {
                state.prefer_dflash = false;
                state.dflash_json_burst = false;
                state.dflash_cooldown = 4;
                state.eagle_ema_acc = 2.0f;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                evict_zero_streak = 0;
                return true;
            }
            state.prefer_dflash = true;
            return false;
        }

        if (!evict_prose_enabled) {
            return dual_drafter_on_dflash_round(
                state, n_acc, df_B, df_B_cfg,
                e_acc, tail_surv, e_acc_proj15,
                fixed_block, hybrid_dflash, probe_sum_limit);
        }

        const float fwd_e = (e_acc_proj15 > 0.0f) ? e_acc_proj15 : e_acc;
        float obs_eff = static_cast<float>(n_acc);
        if (n_acc >= df_B - 1 && fwd_e > obs_eff) {
            obs_eff = std::min(fwd_e, static_cast<float>(df_B_cfg - 1));
        }
        state.dflash_ema_acc = 0.60f * state.dflash_ema_acc + 0.40f * obs_eff;
        ++state.dflash_rounds_in_burst;
        ++state.dflash_total_rounds;

        if (!fixed_block && !state.dflash_json_burst) {
            if (next_top1_probs != nullptr) {
                state.dflash_cur_block = select_evict_dflash_block(
                    next_top1_probs, df_B_cfg,
                    evict_cfg.t_draft_ms, evict_cfg.t_base_ms, evict_cfg.t_per_tok_ms);
            } else {
                const float blend_e = (fwd_e > 0.0f)
                    ? (0.55f * state.dflash_ema_acc + 0.45f * fwd_e)
                    : state.dflash_ema_acc;
                if (df_B_cfg >= 16 && (n_acc >= 10 || (n_acc >= 7 && tail_surv >= 0.30f) || blend_e >= 6.8f)) {
                    state.dflash_cur_block = 16;
                } else if (df_B_cfg >= 12 && (n_acc >= 7 || (n_acc >= 5 && tail_surv >= 0.25f) || blend_e >= 5.0f)) {
                    state.dflash_cur_block = 12;
                } else if (df_B_cfg >= 8 && (n_acc >= 5 || blend_e >= 3.4f)) {
                    state.dflash_cur_block = 8;
                } else if (df_B_cfg >= 6 && (n_acc >= 3 || blend_e >= 2.0f)) {
                    state.dflash_cur_block = 6;
                } else {
                    state.dflash_cur_block = std::min(4, df_B_cfg);
                }
            }
        } else if (state.dflash_json_burst) {
            state.dflash_cur_block = df_B_cfg;
        }

        if (!hybrid_dflash) return false;

        // In EVICT Prose mode, lean B in {4, 6, 8} stays active on Prose (n_acc = 1..3);
        // only demote to EAGLE-3 on sustained total collapse (n_acc == 0 for 3 rounds).
        if (n_acc == 0) {
            ++evict_zero_streak;
        } else {
            evict_zero_streak = 0;
        }
        if (evict_zero_streak >= 3 && state.dflash_ema_acc < 1.0f) {
            state.prefer_dflash = false;
            state.dflash_json_burst = false;
            state.dflash_cooldown = 4;
            state.eagle_ema_acc = 2.0f;
            state.eagle_high_streak = 0;
            state.dflash_low_streak = 0;
            state.dflash_marginal_streak = 0;
            state.dflash_rounds_in_burst = 0;
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
            evict_zero_streak = 0;
            return true;
        }
        return false;
    }

    // Update controller after an EAGLE-3 DynMorph verify round.
    // Returns true iff EAGLE-3 should promote to DFlash2.
    bool on_eagle_round(int n_acc, bool json_promote = false) {
        if (multistem_tree_enabled) {
            state.eagle_ema_acc = 0.65f * state.eagle_ema_acc + 0.35f * static_cast<float>(n_acc);
            if (json_promote) {
                state.prefer_dflash = true;
                state.dflash_cur_block = std::min(16, df_B_cfg);
                state.dflash_ema_acc = 7.5f;
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                state.dflash_json_burst = true;
                state.dflash_cooldown = 0;
                state.eagle_high_streak = 0;
                evict_zero_streak = 0;
                return true;
            }
            if (state.dflash_cooldown > 0) {
                --state.dflash_cooldown;
                return false;
            }
            // Unlock Multi-Stem Beam-3 DFlash2 at B=8 without n_acc >= 8 x 2 lockout!
            if (n_acc >= 2 || state.eagle_ema_acc >= 1.5f) {
                state.prefer_dflash = true;
                state.dflash_cur_block = (n_acc >= 5 && df_B_cfg >= 12)
                    ? std::min(12, df_B_cfg)
                    : std::min(8, df_B_cfg);
                state.dflash_ema_acc = std::max(3.0f, static_cast<float>(n_acc));
                state.dflash_probe_rounds = 0;
                state.dflash_probe_acc = 0;
                state.dflash_json_burst = false;
                state.eagle_high_streak = 0;
                state.dflash_low_streak = 0;
                state.dflash_marginal_streak = 0;
                state.dflash_rounds_in_burst = 0;
                evict_zero_streak = 0;
                return true;
            }
            return false;
        }

        if (!evict_prose_enabled) {
            return dual_drafter_on_eagle_round(
                state, n_acc, df_B_cfg, promo_mode,
                json_promote, promote_min_acc, promote_streak);
        }

        state.eagle_ema_acc = 0.65f * state.eagle_ema_acc + 0.35f * static_cast<float>(n_acc);
        if (json_promote) {
            state.prefer_dflash = true;
            state.dflash_cur_block = df_B_cfg;
            state.dflash_ema_acc = 6.5f;
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
            state.dflash_json_burst = true;
            state.dflash_cooldown = 0;
            state.eagle_high_streak = 0;
            evict_zero_streak = 0;
            return true;
        }
        if (state.dflash_cooldown > 0) {
            --state.dflash_cooldown;
            return false;
        }
        // Unlock lean B in {4, 6, 8} DFlash2 immediately without n_acc >= 8 x 2 lockout!
        if (n_acc >= 2 || state.eagle_ema_acc >= 1.5f) {
            state.prefer_dflash = true;
            if (n_acc >= 5) {
                state.dflash_cur_block = std::min(8, df_B_cfg);
            } else if (n_acc >= 3) {
                state.dflash_cur_block = std::min(6, df_B_cfg);
            } else {
                state.dflash_cur_block = std::min(4, df_B_cfg);
            }
            state.dflash_ema_acc = std::max(2.0f, static_cast<float>(n_acc));
            state.dflash_probe_rounds = 0;
            state.dflash_probe_acc = 0;
            state.dflash_json_burst = false;
            state.eagle_high_streak = 0;
            state.dflash_low_streak = 0;
            state.dflash_marginal_streak = 0;
            state.dflash_rounds_in_burst = 0;
            evict_zero_streak = 0;
            return true;
        }
        return false;
    }

    void sam_thresholds(bool v11_router, int env_match_override, int env_draft_override,
                        int& out_min_match, int& out_min_draft) const {
        dflash_sam_thresholds(
            state.dflash_cur_block, v11_router,
            env_match_override, env_draft_override,
            out_min_match, out_min_draft);
    }
};

}  // namespace chonk
