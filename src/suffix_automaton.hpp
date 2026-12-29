#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace chonk {

// Output draft proposed by the Online Suffix Automaton (sa_spec / SuffixDecoding).
// V9: Raised to 32 tokens (SAM-32) for long repetitive/code/tool-schema bursts!
struct SamDraft {
    int len = 0;             // number of valid continuation tokens in `tokens[0 .. len-1]`
    int match_len = 0;       // longest suffix match length that produced this draft
    int32_t tokens[32] = {}; // proposed continuation token IDs
    bool from_global = false;
};

// V12 Multi-Branch SAM Tree Proposal (strictly per-request, zero global state, M <= 16).
// Nodes are topologically ordered (`parent[i] < i`); root-attached continuations have `parent[i] == -1`.
struct SamTreeProposal {
    static constexpr int kMaxNodes = 16;

    int      num_nodes = 0;                  // 0..16 proposed continuation nodes
    int      match_len = 0;                  // longest suffix match length at live tip
    int      num_branches = 0;               // number of distinct root branches (1..3)
    int32_t  tokens[kMaxNodes] = {};         // proposed continuation token IDs
    int8_t   parent[kMaxNodes] = {};         // parent index in [0..i-1], or -1 if child of live tip
    uint64_t packed_parents_u64 = 0ULL;      // 4 bits/node (`0xF` for -1), draft-only indexing
    bool     from_counter = false;           // true if produced by per-request counter detector

    // Pack draft-only parent pointers (node i -> parent[i], -1 -> 0xF).
    uint64_t pack_parents_u64() const {
        uint64_t pp = 0ULL;
        const int n = std::min(num_nodes, kMaxNodes);
        for (int i = 0; i < n; ++i) {
            const uint64_t nib = (parent[i] < 0) ? 0xFULL : static_cast<uint64_t>(parent[i] & 0xF);
            pp |= (nib << (i * 4));
        }
        return pp;
    }

    // Pack for TreeWY-GDP verify where node 0 is `last_token` (root, nibble 0xF)
    // and draft node `i` sits at verify node `i + 1` (up to 15 draft nodes -> M <= 16).
    uint64_t pack_for_treewy_with_root() const {
        uint64_t pp = 0xFULL; // node 0 (last_token) -> root (-1)
        const int n = std::min(num_nodes, kMaxNodes - 1);
        for (int i = 0; i < n; ++i) {
            const uint64_t par = (parent[i] < 0) ? 0ULL : static_cast<uint64_t>((parent[i] + 1) & 0xF);
            pp |= (par << ((i + 1) * 4));
        }
        return pp;
    }
};

// Optional lightweight tokenizer bridge for per-request arithmetic/JSON counter detection
// (`n -> n+1`, `n^2`, etc., including multi-digit width carries like 9 -> 10 or 9 -> 16).
struct CounterTokenCodec {
    int32_t digit_tok[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int32_t (*tok_to_int)(int32_t tok, void* ctx) = nullptr; // returns <0 if non-integer token
    int32_t (*int_to_tok)(int64_t val, void* ctx) = nullptr; // returns <0 if not single-token
    void*   ctx = nullptr;

    bool has_digit_map() const {
        for (int d = 0; d < 10; ++d) {
            if (digit_tok[d] < 0) return false;
        }
        return true;
    }

    int digit_of(int32_t tok) const {
        if (!has_digit_map()) return -1;
        for (int d = 0; d < 10; ++d) {
            if (digit_tok[d] == tok) return d;
        }
        return -1;
    }
};

// Online O(1)-amortized Suffix Automaton (SAM) over int32_t Tekken token IDs.
//
// Architecture (zero external deps, C++17, < 4 MB RAM at 65,536 tokens):
//   - Flat contiguous `states_` (20 B/state) and `edges_` pool (12 B/edge) with zero per-state
//     heap allocations (`reset()` reuses capacity in microseconds).
//   - 2-tier O(1) transition lookup:
//       * Root state (0, never cloned): flat open-addressing hash table `root_edges_`.
//       * Non-root states with degree <= 8: inline linked-list scan in `edges_` (~5 ns).
//       * Non-root states with degree > 8: promoted to flat open-addressing hash table `big_edges_`.
//   - Exact `endpos` recency tracking: every state stores the most recent historical occurrence
//     index in `history_` strictly excluding the current sequence tip (`endpos < history_.size() - 1`),
//     eliminating self-matches while preferring fresh multi-turn / code-edit continuations.
class SuffixAutomaton {
public:
    static constexpr int32_t kDefaultMaxTokens = 65536;
    static constexpr int32_t kMaxDraftTokens   = 32;

    struct Cursor {
        int32_t state = 0;
        int32_t match_len = 0;
    };

    explicit SuffixAutomaton(int32_t max_tokens = kDefaultMaxTokens)
        : max_tokens_(std::max<int32_t>(64, max_tokens)) {
        init_root();
    }

    // Reset automaton state while reusing all allocated heap capacity (zero reallocs on reuse).
    void reset() {
        history_.clear();
        states_.clear();
        edges_.clear();
        if (!root_edges_.empty()) {
            std::fill(root_edges_.begin(), root_edges_.end(), RootEdge{kEmptyTok, -1});
        }
        root_count_ = 0;
        if (!big_edges_.empty()) {
            std::fill(big_edges_.begin(), big_edges_.end(), BigEdge{kEmptyKey, -1});
        }
        big_count_ = 0;
        if (!multi_endpos_.empty()) {
            std::fill(multi_endpos_.begin(), multi_endpos_.end(), MultiEndpos{-1, -1, -1});
        }
        multi_count_ = 0;
        last_ = 0;
        cur_state_ = 0;
        cur_match_len_ = 0;
        next_separator_ = -2;
        init_root();
    }

    // Reserve capacity upfront for expected token count `n` to avoid growth reallocations.
    void reserve(int32_t expected_tokens) {
        int32_t n = std::min(expected_tokens, max_tokens_);
        if (n <= 0) return;
        history_.reserve(static_cast<size_t>(n));
        // Typical BPE token stream creates ~1.35*N states and ~1.5*N non-root edges
        states_.reserve(static_cast<size_t>(n) + static_cast<size_t>(n / 2) + 4u);
        edges_.reserve(static_cast<size_t>(n) + static_cast<size_t>(n / 2) + 16u);
    }

    // Incrementally extend the SAM by a single token ID (`tok >= 0`).
    void feed_one(int32_t tok) {
        if (static_cast<int32_t>(history_.size()) >= max_tokens_) {
            compact_window();
        }
        extend_internal(tok);
    }

    // Incrementally extend the SAM over a contiguous buffer of `n` tokens.
    void feed(const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        if (static_cast<int32_t>(history_.size()) + n <= max_tokens_) {
            if (history_.capacity() < history_.size() + static_cast<size_t>(n)) {
                reserve(static_cast<int32_t>(history_.size()) + n);
            }
            for (int i = 0; i < n; ++i) {
                extend_internal(tokens[i]);
            }
            return;
        }
        // If incoming batch alone exceeds max_tokens_, index its trailing window
        int start = 0;
        if (n > max_tokens_) {
            reset();
            start = n - max_tokens_;
        }
        for (int i = start; i < n; ++i) {
            feed_one(tokens[i]);
        }
    }

    void feed(const std::vector<int32_t>& tokens) {
        feed(tokens.data(), static_cast<int>(tokens.size()));
    }

    // Insert a unique negative document separator (used by global cross-request Hot Pattern SAM
    // so unrelated request boundaries never falsely splice together).
    void feed_separator() {
        if (history_.empty() || history_.back() < 0) return;
        if (static_cast<int32_t>(history_.size()) >= max_tokens_) {
            compact_window();
        }
        int32_t sep = next_separator_--;
        if (next_separator_ <= kEmptyTok + 1) next_separator_ = -2;
        extend_internal(sep);
    }

    // V9 Adaptive draft length rule (SAM-32 SuffixDecoding / sa_spec):
    //   match_len == 1..2   -> up to match_len
    //   match_len == 3      -> up to 3 tokens
    //   match_len == 4..5   -> up to 6 tokens
    //   match_len == 6..9   -> up to 10 tokens
    //   match_len == 10..15 -> up to 16 tokens
    //   match_len == 16..23 -> up to 24 tokens
    //   match_len >= 24     -> up to 31 tokens
    static int adaptive_draft_len(int match_len, int max_draft) {
        int clamped_max = std::clamp(max_draft, 0, kMaxDraftTokens);
        if (clamped_max <= 0 || match_len <= 0) return 0;
        if (match_len <= 2)  return std::min(clamped_max, match_len);
        if (match_len == 3)  return std::min(clamped_max, 3);
        if (match_len <= 5)  return std::min(clamped_max, 6);
        if (match_len <= 9)  return std::min(clamped_max, 10);
        if (match_len <= 15) return std::min(clamped_max, 16);
        if (match_len <= 23) return std::min(clamped_max, 24);
        return std::min(clamped_max, 31);
    }

    // Propose up to `min(max_draft, adaptive_draft_len(match_len))` continuation tokens
    // from the longest earlier suffix match of the live sequence tip.
    SamDraft propose(int max_draft = 8, int min_match_len = 3) const {
        SamDraft draft;
        const int32_t n = static_cast<int32_t>(history_.size());
        if (n < 2 || max_draft <= 0 || cur_state_ <= 0) return draft;

        int32_t v = cur_state_;
        while (v > 0) {
            const State& st = states_[static_cast<size_t>(v)];
            const int32_t st_len = st.len();
            if (st_len < min_match_len) break;
            const int32_t prev_end = st.endpos;
            // Strictly exclude current tip (`n - 1`) and verify continuation exists & isn't a separator
            if (prev_end >= 0 && prev_end + 1 < n && history_[static_cast<size_t>(prev_end + 1)] >= 0) {
                const int match_len = st_len;
                const int target = adaptive_draft_len(match_len, max_draft);
                const int avail = n - (prev_end + 1);
                const int take = std::min(target, avail);
                int out_len = 0;
                for (int i = 0; i < take; ++i) {
                    int32_t t = history_[static_cast<size_t>(prev_end + 1 + i)];
                    if (t < 0) break; // stop at document separator
                    draft.tokens[out_len++] = t;
                }
                if (out_len > 0) {
                    draft.len = out_len;
                    draft.match_len = match_len;
                    return draft;
                }
            }
            v = st.link;
        }
        return draft;
    }

    // Advance a read-only external cursor against this SAM (used for querying a shared
    // global Hot Pattern SAM without mutating it). Gracefully backs off along `link` on mismatch!
    void advance_cursor(Cursor& cur, int32_t tok) const {
        if (states_.empty() || tok < 0) {
            cur.state = 0;
            cur.match_len = 0;
            return;
        }
        int32_t v = cur.state;
        int32_t mlen = cur.match_len;
        if (v < 0 || v >= static_cast<int32_t>(states_.size())) {
            v = 0;
            mlen = 0;
        }
        while (v != 0 && find_edge(v, tok) < 0) {
            v = states_[static_cast<size_t>(v)].link;
            mlen = states_[static_cast<size_t>(v)].len();
        }
        int32_t nxt = find_edge(v, tok);
        if (nxt >= 0) {
            cur.state = nxt;
            cur.match_len = mlen + 1;
        } else {
            cur.state = 0;
            cur.match_len = 0;
        }
    }

    // Propose continuation tokens from a read-only external cursor into this SAM.
    SamDraft propose_from_cursor(const Cursor& cur, int max_draft = 8, int min_match_len = 3) const {
        SamDraft draft;
        const int32_t n = static_cast<int32_t>(history_.size());
        if (n < 2 || max_draft <= 0 || cur.state <= 0 || cur.match_len < min_match_len) {
            return draft;
        }
        int32_t v = cur.state;
        int32_t mlen = cur.match_len;
        while (v > 0 && mlen >= min_match_len) {
            const State& st = states_[static_cast<size_t>(v)];
            const int32_t end = st.endpos;
            if (end >= 0 && end + 1 < n && history_[static_cast<size_t>(end + 1)] >= 0) {
                const int target = adaptive_draft_len(mlen, max_draft);
                const int avail = n - (end + 1);
                const int take = std::min(target, avail);
                int out_len = 0;
                for (int i = 0; i < take; ++i) {
                    int32_t t = history_[static_cast<size_t>(end + 1 + i)];
                    if (t < 0) break;
                    draft.tokens[out_len++] = t;
                }
                if (out_len > 0) {
                    draft.len = out_len;
                    draft.match_len = mlen;
                    return draft;
                }
            }
            v = st.link;
            mlen = (v > 0) ? states_[static_cast<size_t>(v)].len() : 0;
        }
        return draft;
    }

    // V12 Multi-Branch Tree Proposal strictly from THIS request's prompt+output
    // (zero global state; `--no-global-sam` compliant).
    // Exploits up to 3 distinct recent continuations (`endpos_hist[3]`) per state
    // plus optional internal-node side branches to fill up to `max_nodes <= 16`.
    // Returns `out.num_nodes`.
    int propose_tree(int max_nodes, int min_match, SamTreeProposal& out) const {
        out = SamTreeProposal{};
        const int cap = std::clamp(max_nodes, 0, SamTreeProposal::kMaxNodes);
        const int32_t n = static_cast<int32_t>(history_.size());
        if (cap <= 0 || n < 2 || cur_state_ <= 0) return 0;

        struct Stem {
            int32_t endpos = -1;
            int32_t first_tok = -1;
            int     match_len = 0;
            int     avail = 0;
        };

        Stem stems[3];
        int n_stems = 0;
        int32_t v = cur_state_;
        int hops = 0;
        while (v > 0 && n_stems < 3 && hops < 8) {
            const State& st = states_[static_cast<size_t>(v)];
            const int mlen = st.len();
            if (mlen < min_match) break;

            int32_t hist[3];
            get_endpos_hist(v, hist);
            for (int k = 0; k < 3 && n_stems < 3; ++k) {
                const int32_t pe = hist[k];
                if (pe < 0 || pe + 1 >= n) continue;
                const int32_t ftok = history_[static_cast<size_t>(pe + 1)];
                if (ftok < 0) continue;
                bool dup = false;
                for (int s = 0; s < n_stems; ++s) {
                    if (stems[s].first_tok == ftok) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const int target = adaptive_draft_len(mlen, cap);
                int avail = 0;
                while (avail < target && (pe + 1 + avail) < n &&
                       history_[static_cast<size_t>(pe + 1 + avail)] >= 0) {
                    ++avail;
                }
                if (avail > 0) {
                    stems[n_stems++] = Stem{pe, ftok, mlen, avail};
                }
            }
            v = st.link;
            ++hops;
        }

        if (n_stems == 0) return 0;

        int take[3] = {0, 0, 0};
        if (n_stems == 1) {
            take[0] = std::min(stems[0].avail, cap);
        } else if (n_stems == 2) {
            if (cap == 1) {
                take[0] = 1;
            } else {
                const int b0 = std::max(1, (cap * 2) / 3);
                const int b1 = std::max(1, cap - b0);
                take[0] = std::min(stems[0].avail, b0);
                take[1] = std::min(stems[1].avail, b1);
                int rem = cap - (take[0] + take[1]);
                if (rem > 0 && take[0] < stems[0].avail) {
                    const int add = std::min(rem, stems[0].avail - take[0]);
                    take[0] += add;
                    rem -= add;
                }
                if (rem > 0 && take[1] < stems[1].avail) {
                    const int add = std::min(rem, stems[1].avail - take[1]);
                    take[1] += add;
                }
            }
        } else {
            if (cap <= 3) {
                for (int s = 0; s < cap; ++s) take[s] = 1;
            } else {
                const int b0 = std::max(1, cap / 2);
                const int b1 = std::max(1, (cap - b0) / 2);
                const int b2 = std::max(1, cap - b0 - b1);
                take[0] = std::min(stems[0].avail, b0);
                take[1] = std::min(stems[1].avail, b1);
                take[2] = std::min(stems[2].avail, b2);
                int rem = cap - (take[0] + take[1] + take[2]);
                for (int s = 0; s < 3 && rem > 0; ++s) {
                    if (take[s] < stems[s].avail) {
                        const int add = std::min(rem, stems[s].avail - take[s]);
                        take[s] += add;
                        rem -= add;
                    }
                }
            }
        }

        int stem0_nodes[SamTreeProposal::kMaxNodes];
        int stem0_len = 0;
        int active_branches = 0;

        for (int s = 0; s < n_stems; ++s) {
            if (take[s] <= 0) continue;
            ++active_branches;
            int8_t par = -1;
            for (int j = 0; j < take[s] && out.num_nodes < cap; ++j) {
                const int idx = out.num_nodes++;
                out.tokens[idx] = history_[static_cast<size_t>(stems[s].endpos + 1 + j)];
                out.parent[idx] = par;
                if (s == 0 && stem0_len < SamTreeProposal::kMaxNodes) {
                    stem0_nodes[stem0_len++] = idx;
                }
                par = static_cast<int8_t>(idx);
            }
        }

        // Optional secondary branching along stem 0 if node budget remains:
        // catches mid-clause forks (e.g., `"status": ` -> `"ok"` vs `"error"`).
        if (out.num_nodes < cap && stem0_len >= 1) {
            Cursor cur{cur_state_, cur_match_len_};
            for (int j = 0; j < stem0_len && out.num_nodes < cap; ++j) {
                const int node_idx = stem0_nodes[j];
                advance_cursor(cur, out.tokens[node_idx]);
                if (cur.state <= 0 || cur.match_len < min_match) break;
                const int32_t main_next = (j + 1 < stem0_len) ? out.tokens[stem0_nodes[j + 1]] : -1;
                int32_t hist[3];
                get_endpos_hist(cur.state, hist);
                for (int k = 0; k < 3 && out.num_nodes < cap; ++k) {
                    const int32_t pe = hist[k];
                    if (pe < 0 || pe + 1 >= n) continue;
                    const int32_t alt = history_[static_cast<size_t>(pe + 1)];
                    if (alt < 0 || alt == main_next) continue;
                    // Ensure no duplicate sibling already attached to `node_idx`
                    bool dup = false;
                    for (int m = 0; m < out.num_nodes; ++m) {
                        if (out.parent[m] == node_idx && out.tokens[m] == alt) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const int side_lim = std::min(3, cap - out.num_nodes);
                    int8_t par = static_cast<int8_t>(node_idx);
                    for (int step = 0; step < side_lim && (pe + 1 + step) < n; ++step) {
                        const int32_t t = history_[static_cast<size_t>(pe + 1 + step)];
                        if (t < 0) break;
                        const int idx = out.num_nodes++;
                        out.tokens[idx] = t;
                        out.parent[idx] = par;
                        par = static_cast<int8_t>(idx);
                    }
                    break; // at most 1 side sprout per internal node
                }
            }
        }

        out.match_len = stems[0].match_len;
        out.num_branches = active_branches;
        out.packed_parents_u64 = out.pack_parents_u64();
        return out.num_nodes;
    }

    // V12 Lightweight Per-Request Arithmetic / JSON Counter Pattern Detector
    // Detects repeating structured records in THIS request's trailing window (<= 256 tokens,
    // zero heap allocs, < 2 us) and predicts linear (`n -> n + d`, e.g. `n+1`) and
    // quadratic (`n^2`, constant 2nd difference) numeric slots alongside static template tokens!
    int propose_counter_continuation(int max_nodes,
                                     SamTreeProposal& out,
                                     const CounterTokenCodec* codec = nullptr) const {
        out = SamTreeProposal{};
        const int cap = std::clamp(max_nodes, 0, SamTreeProposal::kMaxNodes);
        const int32_t n = static_cast<int32_t>(history_.size());
        if (cap <= 0 || n < 6) return 0;

        static constexpr int kWin = 256;
        const int win_start = (n > kWin) ? (n - kWin) : 0;
        const int win_len   = n - win_start;

        struct Item {
            bool    is_num = false;
            int64_t val    = 0;
            int32_t tok    = -1; // original token when !is_num (or raw mode)
            int     tok_len = 1;
        };

        Item items[kWin];
        int n_items = 0;

        const bool use_digits = (codec != nullptr && codec->has_digit_map());
        const bool use_fn     = (codec != nullptr && codec->tok_to_int != nullptr && codec->int_to_tok != nullptr);

        for (int i = 0; i < win_len && n_items < kWin; ) {
            const int32_t tok = history_[static_cast<size_t>(win_start + i)];
            if (tok < 0) {
                items[n_items++] = Item{false, 0, tok, 1};
                ++i;
                continue;
            }
            if (use_fn) {
                const int32_t iv = codec->tok_to_int(tok, codec->ctx);
                if (iv >= 0) {
                    items[n_items++] = Item{true, static_cast<int64_t>(iv), tok, 1};
                    ++i;
                    continue;
                }
            }
            if (use_digits) {
                const int d0 = codec->digit_of(tok);
                if (d0 >= 0) {
                    int64_t val = d0;
                    int len = 1;
                    while (i + len < win_len && len < 12) {
                        const int dk = codec->digit_of(history_[static_cast<size_t>(win_start + i + len)]);
                        if (dk < 0) break;
                        val = val * 10 + dk;
                        ++len;
                    }
                    items[n_items++] = Item{true, val, tok, len};
                    i += len;
                    continue;
                }
            }
            items[n_items++] = Item{false, 0, tok, 1};
            ++i;
        }

        if (n_items < 6) return 0;

        auto item_template_eq = [&](const Item& a, const Item& b) -> bool {
            if (a.is_num && b.is_num) return true;
            if (!a.is_num && !b.is_num) return a.tok == b.tok;
            return false;
        };

        // Search for repeating structured record period L in [2 .. 48] items.
        // We align the current partial suffix (items[n_items - prefix .. n_items - 1])
        // with the previous complete records ending at (n_items - L), (n_items - 2L), ...
        const int max_L = std::min(48, n_items / 2);
        int best_L = -1;
        int best_recs = 0;
        int best_score = 0;

        for (int L = 2; L <= max_L; ++L) {
            // Require at least 2 full periods of aligned structure (2*L items) plus >= 1 anchor item
            // OR at least 2 full records with the last `anchor` items matching `R_{-1}`!
            // Check how many full consecutive records match the template back from the tip.
            int match_items = 0;
            int progressing_slots = 0;
            bool ok = true;

            // Compare the trailing L items against the L items immediately preceding them!
            for (int k = 0; k < L; ++k) {
                const Item& a = items[n_items - 1 - k];
                const Item& b = items[n_items - 1 - k - L];
                if (a.tok < 0 || b.tok < 0) { ok = false; break; }
                if (use_digits || use_fn) {
                    if (!item_template_eq(a, b)) { ok = false; break; }
                    if (a.is_num) {
                        if (a.val != b.val) ++progressing_slots;
                    } else {
                        ++match_items;
                    }
                } else {
                    // Raw token-ID mode: identical literal token OR small numeric progression
                    if (a.tok == b.tok) {
                        ++match_items;
                    } else {
                        const int64_t diff = static_cast<int64_t>(a.tok) - static_cast<int64_t>(b.tok);
                        if (std::abs(diff) <= 64) {
                            ++progressing_slots;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (!ok || progressing_slots == 0 || match_items < 1) continue;
            // In raw mode, require static template to dominate (>= 50% static tokens)
            if (!use_digits && !use_fn && match_items * 2 < L) continue;

            // Count how many consecutive periods (2, 3, 4) match this exact template!
            int recs = 2;
            while ((recs + 1) * L <= n_items && recs < 4) {
                bool rec_ok = true;
                for (int k = 0; k < L; ++k) {
                    const Item& ref = items[n_items - 1 - k];
                    const Item& prv = items[n_items - 1 - k - recs * L];
                    if (prv.tok < 0) { rec_ok = false; break; }
                    if (use_digits || use_fn) {
                        if (!item_template_eq(ref, prv)) { rec_ok = false; break; }
                    } else {
                        const Item& mid = items[n_items - 1 - k - L];
                        if (ref.tok == mid.tok) {
                            if (prv.tok != ref.tok) { rec_ok = false; break; }
                        } else {
                            if (std::abs(static_cast<int64_t>(mid.tok) - static_cast<int64_t>(prv.tok)) > 64) {
                                rec_ok = false;
                                break;
                            }
                        }
                    }
                }
                if (!rec_ok) break;
                ++recs;
            }

            // Verify every progressing slot has a clean constant, linear, or quadratic law!
            bool laws_valid = true;
            for (int k = 0; k < L; ++k) {
                const int idx0 = n_items - 1 - k;
                const Item& it0 = items[idx0];
                const Item& it1 = items[idx0 - L];
                const bool is_var = (use_digits || use_fn) ? it0.is_num : (it0.tok != it1.tok);
                if (!is_var) continue;
                const int64_t v0 = (use_digits || use_fn) ? it0.val : static_cast<int64_t>(it0.tok);
                const int64_t v1 = (use_digits || use_fn) ? it1.val : static_cast<int64_t>(it1.tok);
                const int64_t d1 = v0 - v1;
                if (recs >= 3) {
                    const Item& it2 = items[idx0 - 2 * L];
                    const int64_t v2 = (use_digits || use_fn) ? it2.val : static_cast<int64_t>(it2.tok);
                    const int64_t d2 = v1 - v2;
                    const int64_t dd = d1 - d2;
                    if (recs >= 4) {
                        const Item& it3 = items[idx0 - 3 * L];
                        const int64_t v3 = (use_digits || use_fn) ? it3.val : static_cast<int64_t>(it3.tok);
                        const int64_t dd_prev = d2 - (v2 - v3);
                        if (dd != dd_prev) { laws_valid = false; break; }
                    } else {
                        // With 3 records: accept constant (d1==0&&d2==0), linear (dd==0),
                        // or clean monotonic quadratic (|dd| <= 32, d1*d2 > 0)
                        if (dd != 0) {
                            if (std::abs(dd) > 32 || (d1 * d2 <= 0)) { laws_valid = false; break; }
                        }
                    }
                } else {
                    if (std::abs(d1) > 1000) { laws_valid = false; break; }
                }
            }
            if (!laws_valid) continue;

            const int score = recs * 100 + match_items * 4 + progressing_slots * 8 - L;
            if (score > best_score) {
                best_score = score;
                best_L = L;
                best_recs = recs;
            }
        }

        if (best_L < 0) return 0;

        // Emit next item(s) starting at offset 0 of the NEXT record (which corresponds to
        // `items[n_items - best_L + s]` in the most recent completed period, rolling forward!).
        auto emit_int_tokens = [&](int64_t val, int8_t& par) -> bool {
            if (val < 0) return false;
            if (use_fn) {
                const int32_t tk = codec->int_to_tok(val, codec->ctx);
                if (tk >= 0) {
                    if (out.num_nodes >= cap) return false;
                    const int idx = out.num_nodes++;
                    out.tokens[idx] = tk;
                    out.parent[idx] = par;
                    par = static_cast<int8_t>(idx);
                    return true;
                }
            }
            if (use_digits) {
                int digits[20];
                int nd = 0;
                int64_t tmp = val;
                do {
                    digits[nd++] = static_cast<int>(tmp % 10);
                    tmp /= 10;
                } while (tmp > 0 && nd < 20);
                for (int d = nd - 1; d >= 0 && out.num_nodes < cap; --d) {
                    const int idx = out.num_nodes++;
                    out.tokens[idx] = codec->digit_tok[digits[d]];
                    out.parent[idx] = par;
                    par = static_cast<int8_t>(idx);
                }
                return true;
            }
            // Raw token-ID mode
            if (out.num_nodes >= cap) return false;
            const int idx = out.num_nodes++;
            out.tokens[idx] = static_cast<int32_t>(val);
            out.parent[idx] = par;
            par = static_cast<int8_t>(idx);
            return true;
        };

        // Track per-slot rolling state (v0, d1, dd) so we can even predict across multiple records!
        int64_t slot_v[48]  = {};
        int64_t slot_d[48]  = {};
        int64_t slot_dd[48] = {};
        bool    slot_var[48] = {};
        int32_t slot_lit[48] = {};

        for (int s = 0; s < best_L; ++s) {
            const int idx0 = n_items - best_L + s;
            const Item& it0 = items[idx0];
            const Item& it1 = items[idx0 - best_L];
            const bool is_var = (use_digits || use_fn) ? it0.is_num : (it0.tok != it1.tok);
            slot_var[s] = is_var;
            slot_lit[s] = it0.tok;
            if (is_var) {
                const int64_t v0 = (use_digits || use_fn) ? it0.val : static_cast<int64_t>(it0.tok);
                const int64_t v1 = (use_digits || use_fn) ? it1.val : static_cast<int64_t>(it1.tok);
                const int64_t d1 = v0 - v1;
                int64_t dd = 0;
                if (best_recs >= 3) {
                    const Item& it2 = items[idx0 - 2 * best_L];
                    const int64_t v2 = (use_digits || use_fn) ? it2.val : static_cast<int64_t>(it2.tok);
                    dd = d1 - (v1 - v2);
                }
                slot_v[s]  = v0;
                slot_d[s]  = d1;
                slot_dd[s] = dd;
            }
        }

        int8_t par = -1;
        for (int step = 0; step < cap * 2 && out.num_nodes < cap; ++step) {
            const int s = step % best_L;
            if (slot_var[s]) {
                slot_d[s] += slot_dd[s];
                slot_v[s] += slot_d[s];
                if (!emit_int_tokens(slot_v[s], par)) break;
            } else {
                const int idx = out.num_nodes++;
                out.tokens[idx] = slot_lit[s];
                out.parent[idx] = par;
                par = static_cast<int8_t>(idx);
            }
        }

        if (out.num_nodes > 0) {
            out.match_len = best_L * best_recs;
            out.num_branches = 1;
            out.from_counter = true;
            out.packed_parents_u64 = out.pack_parents_u64();
        }
        return out.num_nodes;
    }

    // Read-only accessor for the up to 3 distinct recent historical end positions of `state`.
    void get_endpos_hist(int32_t state, int32_t out_hist[3]) const {
        out_hist[0] = -1;
        out_hist[1] = -1;
        out_hist[2] = -1;
        if (state <= 0 || state >= static_cast<int32_t>(states_.size())) return;
        const State& st = states_[static_cast<size_t>(state)];
        out_hist[0] = st.endpos;
        if (st.has_multi_endpos()) {
            const MultiEndpos* me = find_multi_endpos(state);
            if (me != nullptr) {
                out_hist[1] = me->pos1;
                out_hist[2] = me->pos2;
            }
        }
    }

    // Inspection & telemetry helpers
    int32_t size() const { return static_cast<int32_t>(history_.size()); }
    int32_t max_tokens() const { return max_tokens_; }
    int32_t num_states() const { return static_cast<int32_t>(states_.size()); }
    int32_t num_edges() const { return static_cast<int32_t>(edges_.size()) + root_count_; }
    int32_t current_state() const { return cur_state_; }
    int32_t current_match_len() const { return cur_match_len_; }
    const std::vector<int32_t>& history() const { return history_; }

    size_t memory_bytes() const {
        return history_.capacity() * sizeof(int32_t) +
               states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               root_edges_.capacity() * sizeof(RootEdge) +
               big_edges_.capacity() * sizeof(BigEdge) +
               multi_endpos_.capacity() * sizeof(MultiEndpos);
    }

private:
    static constexpr int32_t  kEmptyTok = std::numeric_limits<int32_t>::min();
    static constexpr uint64_t kEmptyKey = std::numeric_limits<uint64_t>::max();
    static constexpr uint32_t kSmallDegThreshold = 8u;
    static constexpr uint32_t kLenMask = 0x00FFFFFFu; // supports up to 16.7M tokens
    static constexpr uint32_t kDegShift = 24u;
    static constexpr uint32_t kDegMask = 0x3Fu;       // [24..29]: small degree (up to 63 >> 8)
    static constexpr uint32_t kFlagMultiEndposBit = 0x40000000u; // [30]: has >=2 distinct continuations
    static constexpr uint32_t kFlagIndexedBit = 0x80000000u;     // [31]: indexed in big_edges_
    static constexpr int32_t  kMaxRecencyHops = 16;

    // 16-byte cache-line-aligned state (4 states per 64-byte cache line!)
    struct State {
        int32_t  link = -1;
        uint32_t len_meta = 0;    // [0..23]: len, [24..29]: small degree, [30]: multi-endpos, [31]: big_edges_
        int32_t  endpos = -1;     // endpos_hist[0]: most recent historical occurrence (< tip for link[last_])
        int32_t  head_edge = -1;  // head of linked list in `edges_` (unused for root state 0)

        inline int32_t len() const { return static_cast<int32_t>(len_meta & kLenMask); }
        inline uint32_t degree() const { return (len_meta >> kDegShift) & kDegMask; }
        inline bool is_indexed() const { return (len_meta & kFlagIndexedBit) != 0u; }
        inline void set_indexed() { len_meta |= kFlagIndexedBit; }
        inline bool has_multi_endpos() const { return (len_meta & kFlagMultiEndposBit) != 0u; }
        inline void set_has_multi_endpos() { len_meta |= kFlagMultiEndposBit; }
        inline void inc_degree() {
            uint32_t d = degree();
            if (d < kDegMask) {
                len_meta = (len_meta & ~(kDegMask << kDegShift)) | ((d + 1u) << kDegShift);
            }
        }
    };
    static_assert(sizeof(State) == 16, "State must stay 16 bytes (4 per cache line)");

    struct MultiEndpos {
        int32_t state = -1;
        int32_t pos1  = -1; // endpos_hist[1]: 2nd distinct recent continuation
        int32_t pos2  = -1; // endpos_hist[2]: 3rd distinct recent continuation
    };

    struct Edge {
        int32_t tok = 0;
        int32_t to = -1;
        int32_t next = -1;
    };
    static_assert(sizeof(Edge) == 12, "Edge must stay compact (12 bytes)");

    struct RootEdge {
        int32_t tok = kEmptyTok;
        int32_t to = -1;
    };

    struct BigEdge {
        uint64_t key = kEmptyKey; // (uint64_t(state) << 32) | uint32_t(tok)
        int32_t  edge_idx = -1;
        int32_t  pad = 0;
    };

    static inline uint32_t hash_u32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint64_t make_big_key(int32_t state, int32_t tok) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(tok));
    }

    static inline uint32_t hash_u64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xFF51AFD7ED558CCDULL;
        k ^= k >> 33;
        return static_cast<uint32_t>(k);
    }

    void init_root() {
        states_.push_back(State{-1, 0u, -1, -1});
        if (root_edges_.empty()) {
            root_edges_.assign(256, RootEdge{kEmptyTok, -1});
        }
        last_ = 0;
        cur_state_ = 0;
        cur_match_len_ = 0;
    }

    // --- Root transition hash table (state 0, never cloned) ---

    void grow_root_table() {
        size_t new_cap = root_edges_.empty() ? 256u : (root_edges_.size() * 2u);
        std::vector<RootEdge> next(new_cap, RootEdge{kEmptyTok, -1});
        const size_t mask = new_cap - 1u;
        for (const auto& e : root_edges_) {
            if (e.tok == kEmptyTok) continue;
            size_t idx = hash_u32(static_cast<uint32_t>(e.tok)) & mask;
            while (next[idx].tok != kEmptyTok) idx = (idx + 1u) & mask;
            next[idx] = e;
        }
        root_edges_.swap(next);
    }

    int32_t find_root_edge(int32_t tok) const {
        if (root_edges_.empty()) return -1;
        const size_t mask = root_edges_.size() - 1u;
        size_t idx = hash_u32(static_cast<uint32_t>(tok)) & mask;
        while (true) {
            const RootEdge& e = root_edges_[idx];
            if (e.tok == kEmptyTok) return -1;
            if (e.tok == tok) return e.to;
            idx = (idx + 1u) & mask;
        }
    }

    void set_root_edge(int32_t tok, int32_t to) {
        if (static_cast<size_t>(root_count_ + 1) * 2u >= root_edges_.size()) {
            grow_root_table();
        }
        const size_t mask = root_edges_.size() - 1u;
        size_t idx = hash_u32(static_cast<uint32_t>(tok)) & mask;
        while (true) {
            RootEdge& e = root_edges_[idx];
            if (e.tok == kEmptyTok) {
                e.tok = tok;
                e.to = to;
                ++root_count_;
                return;
            }
            if (e.tok == tok) {
                e.to = to;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    // --- High-degree non-root edge hash table (`degree > kSmallDegThreshold`) ---

    void grow_big_table() {
        size_t new_cap = big_edges_.empty() ? 256u : (big_edges_.size() * 2u);
        std::vector<BigEdge> next(new_cap, BigEdge{kEmptyKey, -1, 0});
        const size_t mask = new_cap - 1u;
        for (const auto& e : big_edges_) {
            if (e.key == kEmptyKey) continue;
            size_t idx = hash_u64(e.key) & mask;
            while (next[idx].key != kEmptyKey) idx = (idx + 1u) & mask;
            next[idx] = e;
        }
        big_edges_.swap(next);
    }

    int32_t find_big_edge_idx(int32_t state, int32_t tok) const {
        if (big_edges_.empty()) return -1;
        const uint64_t key = make_big_key(state, tok);
        const size_t mask = big_edges_.size() - 1u;
        size_t idx = hash_u64(key) & mask;
        while (true) {
            const BigEdge& e = big_edges_[idx];
            if (e.key == kEmptyKey) return -1;
            if (e.key == key) return e.edge_idx;
            idx = (idx + 1u) & mask;
        }
    }

    void insert_big_edge(int32_t state, int32_t tok, int32_t edge_idx) {
        if (static_cast<size_t>(big_count_ + 1) * 2u >= big_edges_.size()) {
            grow_big_table();
        }
        const uint64_t key = make_big_key(state, tok);
        const size_t mask = big_edges_.size() - 1u;
        size_t idx = hash_u64(key) & mask;
        while (true) {
            BigEdge& e = big_edges_[idx];
            if (e.key == kEmptyKey) {
                e.key = key;
                e.edge_idx = edge_idx;
                ++big_count_;
                return;
            }
            if (e.key == key) {
                e.edge_idx = edge_idx;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    void promote_to_big(int32_t state) {
        State& st = states_[static_cast<size_t>(state)];
        if (st.is_indexed()) return;
        st.set_indexed();
        int32_t e = st.head_edge;
        while (e >= 0) {
            insert_big_edge(state, edges_[static_cast<size_t>(e)].tok, e);
            e = edges_[static_cast<size_t>(e)].next;
        }
    }

    // --- Compact sparse side-table for endpos_hist[1..2] (distinct continuations) ---

    void grow_multi_table() {
        size_t new_cap = multi_endpos_.empty() ? 256u : (multi_endpos_.size() * 2u);
        std::vector<MultiEndpos> next(new_cap, MultiEndpos{-1, -1, -1});
        const size_t mask = new_cap - 1u;
        for (const auto& m : multi_endpos_) {
            if (m.state < 0) continue;
            size_t idx = hash_u32(static_cast<uint32_t>(m.state)) & mask;
            while (next[idx].state >= 0) idx = (idx + 1u) & mask;
            next[idx] = m;
        }
        multi_endpos_.swap(next);
    }

    const MultiEndpos* find_multi_endpos(int32_t state) const {
        if (multi_endpos_.empty()) return nullptr;
        const size_t mask = multi_endpos_.size() - 1u;
        size_t idx = hash_u32(static_cast<uint32_t>(state)) & mask;
        while (true) {
            const MultiEndpos& m = multi_endpos_[idx];
            if (m.state < 0) return nullptr;
            if (m.state == state) return &m;
            idx = (idx + 1u) & mask;
        }
    }

    void set_multi_endpos(int32_t state, int32_t p1, int32_t p2) {
        if (static_cast<size_t>(multi_count_ + 1) * 2u >= multi_endpos_.size()) {
            grow_multi_table();
        }
        const size_t mask = multi_endpos_.size() - 1u;
        size_t idx = hash_u32(static_cast<uint32_t>(state)) & mask;
        while (true) {
            MultiEndpos& m = multi_endpos_[idx];
            if (m.state < 0) {
                m.state = state;
                m.pos1  = p1;
                m.pos2  = p2;
                ++multi_count_;
                return;
            }
            if (m.state == state) {
                m.pos1 = p1;
                m.pos2 = p2;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    // Record `prev_pos` (followed by `next_tok = history_[prev_pos + 1]`) on state `u`,
    // maintaining up to 3 most-recent occurrences with pairwise DISTINCT continuation tokens.
    void record_endpos(int32_t u, int32_t prev_pos, int32_t next_tok) {
        State& ust = states_[static_cast<size_t>(u)];
        const int32_t old0 = ust.endpos;
        if (old0 < 0 || next_tok < 0) {
            ust.endpos = prev_pos;
            return;
        }
        const int32_t n = static_cast<int32_t>(history_.size());
        const int32_t old0_next = (old0 + 1 < n) ? history_[static_cast<size_t>(old0 + 1)] : -1;
        if (old0_next < 0 || old0_next == next_tok) {
            ust.endpos = prev_pos;
            return;
        }
        // Distinct continuation token! Shift old0 into endpos_hist[1] and preserve non-duplicate old p1.
        int32_t old1 = -1, old2 = -1;
        if (ust.has_multi_endpos()) {
            const MultiEndpos* me = find_multi_endpos(u);
            if (me != nullptr) {
                old1 = me->pos1;
                old2 = me->pos2;
            }
        }
        int32_t new1 = old0;
        int32_t new2 = old1;
        if (old1 >= 0 && old1 + 1 < n && history_[static_cast<size_t>(old1 + 1)] == next_tok) {
            new2 = old2; // `next_tok` promoted to slot 0, so keep distinct old2 in slot 2!
        }
        set_multi_endpos(u, new1, new2);
        ust.set_has_multi_endpos();
        ust.endpos = prev_pos;
    }

    // --- Unified transition lookup & mutation ---

    int32_t find_edge(int32_t state, int32_t tok) const {
        if (state == 0) return find_root_edge(tok);
        const State& st = states_[static_cast<size_t>(state)];
        if (st.is_indexed()) {
            int32_t eidx = find_big_edge_idx(state, tok);
            return (eidx >= 0) ? edges_[static_cast<size_t>(eidx)].to : -1;
        }
        int32_t e = st.head_edge;
        while (e >= 0) {
            const Edge& ed = edges_[static_cast<size_t>(e)];
            if (ed.tok == tok) return ed.to;
            e = ed.next;
        }
        return -1;
    }

    // Add a BRAND-NEW transition (caller already verified `find_edge(state, tok) < 0`).
    void add_new_edge(int32_t state, int32_t tok, int32_t to) {
        if (state == 0) {
            set_root_edge(tok, to);
            return;
        }
        const int32_t eidx = static_cast<int32_t>(edges_.size());
        State& st = states_[static_cast<size_t>(state)];
        edges_.push_back(Edge{tok, to, st.head_edge});
        st.head_edge = eidx;
        st.inc_degree();
        if (st.is_indexed()) {
            insert_big_edge(state, tok, eidx);
        } else if (st.degree() > kSmallDegThreshold) {
            promote_to_big(state);
        }
    }

    // Update an EXISTING transition in-place (used during SAM clone redirect).
    void replace_edge(int32_t state, int32_t tok, int32_t new_to) {
        if (state == 0) {
            set_root_edge(tok, new_to);
            return;
        }
        const State& st = states_[static_cast<size_t>(state)];
        if (st.is_indexed()) {
            int32_t eidx = find_big_edge_idx(state, tok);
            if (eidx >= 0) edges_[static_cast<size_t>(eidx)].to = new_to;
            return;
        }
        int32_t e = st.head_edge;
        while (e >= 0) {
            Edge& ed = edges_[static_cast<size_t>(e)];
            if (ed.tok == tok) {
                ed.to = new_to;
                return;
            }
            e = ed.next;
        }
    }

    // Copy all outgoing edges of non-root state `src` into fresh `dst`.
    void clone_edges(int32_t src, int32_t dst) {
        int32_t e = states_[static_cast<size_t>(src)].head_edge;
        while (e >= 0) {
            // Note: read by value because add_new_edge may reallocate `edges_`!
            const int32_t tok = edges_[static_cast<size_t>(e)].tok;
            const int32_t to  = edges_[static_cast<size_t>(e)].to;
            const int32_t nxt = edges_[static_cast<size_t>(e)].next;
            add_new_edge(dst, tok, to);
            e = nxt;
        }
    }

    // Sliding-window compaction when `history_.size() >= max_tokens_`:
    // keeps the trailing half of history so RAM stays strictly bounded (< 4 MB).
    void compact_window() {
        const size_t keep = static_cast<size_t>(max_tokens_ / 2);
        if (history_.size() <= keep) return;
        std::vector<int32_t> tail(history_.end() - static_cast<std::ptrdiff_t>(keep), history_.end());
        reset();
        for (int32_t t : tail) {
            extend_internal(t);
        }
    }

    // Core O(1)-amortized online Suffix Automaton extension.
    void extend_internal(int32_t tok) {
        const int32_t pos = static_cast<int32_t>(history_.size());
        history_.push_back(tok);

        // 1. Lazy recency propagation: `prev_pos = pos - 1` is now strictly historical (< pos),
        //    and its continuation token `tok = history_[pos]` is now known!
        //    Update `endpos_hist[0..2]` along suffix links of `last_` so future matches pick up to
        //    3 freshest DISTINCT continuations while guaranteeing `endpos_hist[*] < pos`.
        if (pos > 0 && last_ > 0) {
            const int32_t prev_pos = pos - 1;
            int32_t u = states_[static_cast<size_t>(last_)].link;
            int hops = 0;
            while (u > 0 && hops < kMaxRecencyHops) {
                if (states_[static_cast<size_t>(u)].endpos == prev_pos) break;
                record_endpos(u, prev_pos, tok);
                u = states_[static_cast<size_t>(u)].link;
                ++hops;
            }
        }

        // 2. Standard Blumer / McCreight online SAM extension
        const int32_t cur = static_cast<int32_t>(states_.size());
        const uint32_t cur_len = static_cast<uint32_t>(states_[static_cast<size_t>(last_)].len() + 1) & kLenMask;
        states_.push_back(State{-1, cur_len, pos, -1});

        int32_t p = last_;
        int32_t q = -1;
        while (p != -1 && (q = find_edge(p, tok)) < 0) {
            add_new_edge(p, tok, cur);
            p = states_[static_cast<size_t>(p)].link;
        }
        if (p == -1) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int32_t p_len = states_[static_cast<size_t>(p)].len();
            if (p_len + 1 == states_[static_cast<size_t>(q)].len()) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                const State q_copy = states_[static_cast<size_t>(q)];
                State cl;
                cl.link = q_copy.link;
                cl.len_meta = static_cast<uint32_t>(p_len + 1) & kLenMask;
                // Inherit historical endpos_hist (< pos) so clone never self-matches!
                cl.endpos = q_copy.endpos;
                cl.head_edge = -1;
                if (q_copy.has_multi_endpos()) {
                    const MultiEndpos* me = find_multi_endpos(q);
                    if (me != nullptr) {
                        const int32_t p1 = me->pos1;
                        const int32_t p2 = me->pos2;
                        cl.set_has_multi_endpos();
                        set_multi_endpos(clone, p1, p2);
                    }
                }
                states_.push_back(cl);

                clone_edges(q, clone);

                while (p != -1 && find_edge(p, tok) == q) {
                    replace_edge(p, tok, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }

        last_ = cur;
        // Fundamental SAM invariant: `link[last_]` is the exact longest proper suffix
        // of `history_[0 .. pos]` that also occurred strictly earlier in `history_[0 .. pos - 1]`!
        cur_state_ = states_[static_cast<size_t>(last_)].link;
        cur_match_len_ = (cur_state_ > 0) ? states_[static_cast<size_t>(cur_state_)].len() : 0;
    }

    int32_t max_tokens_ = kDefaultMaxTokens;
    std::vector<int32_t>  history_;
    std::vector<State>    states_;
    std::vector<Edge>     edges_;
    std::vector<RootEdge> root_edges_;
    int32_t               root_count_ = 0;
    std::vector<BigEdge>     big_edges_;
    int32_t                  big_count_ = 0;
    std::vector<MultiEndpos> multi_endpos_;
    int32_t                  multi_count_ = 0;

    int32_t last_ = 0;
    int32_t cur_state_ = 0;
    int32_t cur_match_len_ = 0;
    int32_t next_separator_ = -2;
};

// Hybrid Per-Slot + Optional Global Cross-Request Hot Pattern SAM Drafter.
// Combines per-slot prompt/history matching with a shared ring-bounded global SAM
// (e.g. recent OpenClaw tool schemas, JSON headers, boilerplate) at zero extra overhead.
class HybridSuffixDrafter {
public:
    explicit HybridSuffixDrafter(int32_t slot_max_tokens = SuffixAutomaton::kDefaultMaxTokens,
                                 const SuffixAutomaton* global_sam = nullptr)
        : slot_sam_(slot_max_tokens), global_sam_(global_sam) {}

    void attach_global(const SuffixAutomaton* global_sam) {
        global_sam_ = global_sam;
        mutable_global_sam_ = nullptr;
        global_cursor_ = SuffixAutomaton::Cursor{};
    }

    void attach_global(SuffixAutomaton* global_sam) {
        global_sam_ = global_sam;
        mutable_global_sam_ = global_sam;
        global_cursor_ = SuffixAutomaton::Cursor{};
    }

    // Feed a completed request / hot tool schema into a shared global Hot Pattern SAM.
    static void feed_global(SuffixAutomaton& global_sam, const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        global_sam.feed_separator();
        global_sam.feed(tokens, n);
    }

    static void feed_global(SuffixAutomaton& global_sam, const std::vector<int32_t>& tokens) {
        feed_global(global_sam, tokens.data(), static_cast<int>(tokens.size()));
    }

    // V9 Wave-B convenience API: feed cross-request tokens into attached mutable global SAM
    // (or lazily-created owned global SAM if none is attached).
    void add_global_tokens(const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        if (!mutable_global_sam_) {
            if (!owned_global_sam_) {
                owned_global_sam_ = std::make_unique<SuffixAutomaton>(SuffixAutomaton::kDefaultMaxTokens);
            }
            mutable_global_sam_ = owned_global_sam_.get();
            global_sam_ = mutable_global_sam_;
        }
        feed_global(*mutable_global_sam_, tokens, n);
    }

    void add_global_tokens(const std::vector<int32_t>& tokens) {
        add_global_tokens(tokens.data(), static_cast<int>(tokens.size()));
    }

    static void add_global_tokens(SuffixAutomaton& global_sam, const int32_t* tokens, int n) {
        feed_global(global_sam, tokens, n);
    }

    static void add_global_tokens(SuffixAutomaton& global_sam, const std::vector<int32_t>& tokens) {
        feed_global(global_sam, tokens);
    }

    void reset() {
        slot_sam_.reset();
        global_cursor_ = SuffixAutomaton::Cursor{};
    }

    void feed_one(int32_t tok) {
        slot_sam_.feed_one(tok);
        if (global_sam_) {
            global_sam_->advance_cursor(global_cursor_, tok);
        }
    }

    void feed(const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        slot_sam_.feed(tokens, n);
        if (global_sam_) {
            int start = 0;
            if (n >= 64) {
                global_cursor_ = SuffixAutomaton::Cursor{};
                start = n - 64;
            }
            for (int i = start; i < n; ++i) {
                global_sam_->advance_cursor(global_cursor_, tokens[i]);
            }
        }
    }

    void feed(const std::vector<int32_t>& tokens) {
        feed(tokens.data(), static_cast<int>(tokens.size()));
    }

    // Propose draft from whichever SAM (per-slot or global) yields the longer valid match
    // (per-slot wins on tie for maximum in-context accuracy).
    SamDraft propose(int max_draft = 31, int min_match_len = 3) const {
        return propose_split(max_draft, min_match_len, min_match_len);
    }

    SamDraft propose_split(int max_draft, int slot_min_match, int global_min_match) const {
        SamDraft best = slot_sam_.propose(max_draft, slot_min_match);
        if (global_sam_) {
            SamDraft g = global_sam_->propose_from_cursor(global_cursor_, max_draft, global_min_match);
            if (g.len > 0 && (best.len == 0 || g.match_len > best.match_len)) {
                g.from_global = true;
                return g;
            }
        }
        return best;
    }

    // V9 Wave-B clean query API:
    //   1) query(max_draft, min_match_len): query current tip (alias for propose).
    //   2) query(tail_tokens, tail_len, max_draft, min_match_len): non-mutating cursor query
    //      across both slot_sam_ and global_sam_ (ideal for speculative lookahead / rollback!).
    SamDraft query(int max_draft = 31, int min_match_len = 3) const {
        return propose(max_draft, min_match_len);
    }

    SamDraft query(const int32_t* tail_tokens, int tail_len,
                   int max_draft = 31, int min_match_len = 3) const {
        if (!tail_tokens || tail_len <= 0) return propose(max_draft, min_match_len);
        const int start = (tail_len > 64) ? (tail_len - 64) : 0;
        SuffixAutomaton::Cursor sc{};
        for (int i = start; i < tail_len; ++i) {
            slot_sam_.advance_cursor(sc, tail_tokens[i]);
        }
        SamDraft best = slot_sam_.propose_from_cursor(sc, max_draft, min_match_len);
        if (global_sam_) {
            SuffixAutomaton::Cursor gc{};
            for (int i = start; i < tail_len; ++i) {
                global_sam_->advance_cursor(gc, tail_tokens[i]);
            }
            SamDraft g = global_sam_->propose_from_cursor(gc, max_draft, min_match_len);
            if (g.len > 0 && (best.len == 0 || g.match_len > best.match_len)) {
                return g;
            }
        }
        return best;
    }

    SamDraft query(const std::vector<int32_t>& tail_tokens,
                   int max_draft = 31, int min_match_len = 3) const {
        return query(tail_tokens.data(), static_cast<int>(tail_tokens.size()), max_draft, min_match_len);
    }

    const SuffixAutomaton& slot_sam() const { return slot_sam_; }
    SuffixAutomaton& slot_sam() { return slot_sam_; }
    const SuffixAutomaton* global_sam() const { return global_sam_; }

    // V12 Strict Per-Request Multi-Branch SamTree (NEVER reads `global_sam_` — `--no-global-sam` invariant!).
    int propose_tree(int max_nodes, int min_match, SamTreeProposal& out) const {
        return slot_sam_.propose_tree(max_nodes, min_match, out);
    }

    // V12 Strict Per-Request Arithmetic / JSON Counter Proposal (NEVER reads `global_sam_`!).
    int propose_counter_continuation(int max_nodes,
                                     SamTreeProposal& out,
                                     const CounterTokenCodec* codec = nullptr) const {
        return slot_sam_.propose_counter_continuation(max_nodes, out, codec);
    }

private:
    SuffixAutomaton slot_sam_;
    const SuffixAutomaton* global_sam_ = nullptr;
    SuffixAutomaton* mutable_global_sam_ = nullptr;
    std::unique_ptr<SuffixAutomaton> owned_global_sam_;
    SuffixAutomaton::Cursor global_cursor_;
};

} // namespace chonk
