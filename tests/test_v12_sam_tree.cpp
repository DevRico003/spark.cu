// ============================================================================
// spark.cu v12 — Grace CPU Multi-Branch SamTree + Per-Request Counter Test
// Verifies:
//   1. `endpos_hist[3]` tracking & `propose_tree` multi-branch code/JSON trees
//      (2-way & 3-way root forks + internal mid-clause forks, exact parent pointers,
//       topological order, zero duplicate siblings, exact `pack_for_treewy_with_root`).
//   2. Strict `--no-global-sam` per-request isolation (zero cross-request leakage
//      even when `HybridSuffixDrafter` has an attached `global_sam`).
//   3. Per-request arithmetic / JSON counter detector (`propose_counter_continuation`)
//      for `n -> n+1`, `n^2`, multi-digit carries (`9 -> 10`, `9 -> 16`, `81 -> 100`),
//      and raw-token mode (`codec == nullptr`), with zero false positives on noise.
//   4. Latency benchmark strictly `< 5 us` per decode step on an 8,192-token stream.
//
// Build & run locally:
//   clang++ -O3 -std=c++17 -Isrc tests/test_v12_sam_tree.cpp -o /tmp/test_v12_sam_tree && /tmp/test_v12_sam_tree
// ============================================================================

#include "../src/suffix_automaton.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static bool validate_tree_invariants(const SamTreeProposal& tp, int max_nodes) {
    if (tp.num_nodes < 0 || tp.num_nodes > max_nodes || tp.num_nodes > SamTreeProposal::kMaxNodes) {
        return false;
    }
    int root_children = 0;
    for (int i = 0; i < tp.num_nodes; ++i) {
        if (tp.parent[i] < -1 || tp.parent[i] >= i) return false;
        if (tp.parent[i] == -1) ++root_children;
        // Verify no duplicate sibling tokens under the same parent
        for (int j = 0; j < i; ++j) {
            if (tp.parent[j] == tp.parent[i] && tp.tokens[j] == tp.tokens[i]) return false;
        }
        // Verify packed_parents_u64 matches parent[i]
        const uint32_t nib = static_cast<uint32_t>((tp.packed_parents_u64 >> (i * 4)) & 0xFULL);
        const uint32_t exp_nib = (tp.parent[i] < 0) ? 0xFu : static_cast<uint32_t>(tp.parent[i]);
        if (nib != exp_nib) return false;
    }
    if (tp.num_nodes > 0 && root_children != tp.num_branches) return false;
    return true;
}

int main() {
    // -----------------------------------------------------------------------
    // Test 1: Multi-Branch Code / JSON Proposals (3 distinct continuations)
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton sam;

        // Simulate a request containing 3 JSON/code handlers sharing the exact 5-token prefix
        // `{"type": "event", "name": ` -> [100, 101, 102, 103, 104]
        // followed by 3 distinct continuations:
        //   Branch A (oldest):  [200, 201, 202, 203, 204]
        //   Branch B (middle):  [300, 301, 302, 303, 304]
        //   Branch C (freshest):[400, 401, 402, 403, 404, 405, 406]
        const std::vector<int32_t> prefix = {100, 101, 102, 103, 104};
        auto append = [&](const std::vector<int32_t>& v) { sam.feed(v); };

        append(prefix); append({200, 201, 202, 203, 204, 901, 902});
        append(prefix); append({300, 301, 302, 303, 304, 903, 904});
        append(prefix); append({400, 401, 402, 403, 404, 405, 406, 905, 906});
        // Now the model emits the shared 5-token prefix again!
        append(prefix);

        SamTreeProposal tp;
        const int n = sam.propose_tree(15, 3, tp);
        CHECK(n == 15);
        CHECK(tp.match_len == 5);
        CHECK(tp.num_branches == 3);
        CHECK(!tp.from_counter);
        CHECK(validate_tree_invariants(tp, 15));

        // Collect all root-attached stems (parent == -1) and verify exact tokens & chains!
        std::vector<std::vector<int32_t>> chains;
        for (int i = 0; i < tp.num_nodes; ++i) {
            if (tp.parent[i] == -1) {
                std::vector<int32_t> ch;
                int cur = i;
                while (cur >= 0) {
                    ch.push_back(tp.tokens[cur]);
                    int next = -1;
                    for (int j = cur + 1; j < tp.num_nodes; ++j) {
                        if (tp.parent[j] == cur) { next = j; break; }
                    }
                    cur = next;
                }
                chains.push_back(std::move(ch));
            }
        }
        CHECK(chains.size() == 3);
        // Stem 0 must be freshest (400..), Stem 1 middle (300..), Stem 2 oldest (200..)
        CHECK(chains[0].size() >= 5 && chains[0][0] == 400 && chains[0][1] == 401 && chains[0][4] == 404);
        CHECK(chains[1].size() >= 3 && chains[1][0] == 300 && chains[1][1] == 301 && chains[1][2] == 302);
        CHECK(chains[2].size() >= 3 && chains[2][0] == 200 && chains[2][1] == 201 && chains[2][2] == 202);

        // Verify `pack_for_treewy_with_root()` produces valid M=16 TreeWY parent bitmask!
        const uint64_t twy_pp = tp.pack_for_treewy_with_root();
        CHECK((twy_pp & 0xFULL) == 0xFULL); // node 0 (last_token) -> root
        for (int i = 0; i < tp.num_nodes; ++i) {
            const uint32_t got_par = static_cast<uint32_t>((twy_pp >> ((i + 1) * 4)) & 0xFULL);
            const uint32_t exp_par = (tp.parent[i] < 0) ? 0u : static_cast<uint32_t>(tp.parent[i] + 1);
            CHECK(got_par == exp_par);
        }

        // Verify 4th distinct continuation evicts oldest (200) and keeps {500, 400, 300}
        append({500, 501, 502, 503, 907, 908});
        append(prefix);
        SamTreeProposal tp4;
        CHECK(sam.propose_tree(15, 3, tp4) >= 12);
        CHECK(tp4.num_branches == 3);
        CHECK(validate_tree_invariants(tp4, 15));
        int32_t root_toks[3] = {};
        int rt = 0;
        for (int i = 0; i < tp4.num_nodes; ++i) {
            if (tp4.parent[i] == -1 && rt < 3) root_toks[rt++] = tp4.tokens[i];
        }
        CHECK(rt == 3 && root_toks[0] == 500 && root_toks[1] == 400 && root_toks[2] == 300);

        std::printf("[PASS] Test 1: Multi-branch 3-stem SamTree + LRU eviction + TreeWY parent packing\n");
    }

    // -----------------------------------------------------------------------
    // Test 2: Mid-clause internal branching (fork at depth 2 along stem 0!)
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton sam;
        // Pattern: [10, 11, 12, 13, 14] -> [20, 21] -> either [31, 32, 33] or [41, 42, 43]
        // Note: right after [10..14], only ONE first token (20) exists, and fork happens after [20, 21]!
        sam.feed({10, 11, 12, 13, 14, 20, 21, 31, 32, 33, 991, 992});
        sam.feed({10, 11, 12, 13, 14, 20, 21, 41, 42, 43, 993, 994});
        sam.feed({10, 11, 12, 13, 14});

        SamTreeProposal tp;
        const int n = sam.propose_tree(12, 3, tp);
        CHECK(n >= 7);
        CHECK(validate_tree_invariants(tp, 12));
        // Must contain both 41 (freshest) and 31 (side branch) as children of node holding token 21!
        int node_21 = -1, node_41 = -1, node_31 = -1;
        for (int i = 0; i < tp.num_nodes; ++i) {
            if (tp.tokens[i] == 21) node_21 = i;
            if (tp.tokens[i] == 41) node_41 = i;
            if (tp.tokens[i] == 31) node_31 = i;
        }
        CHECK(node_21 >= 0 && node_41 >= 0 && node_31 >= 0);
        CHECK(tp.parent[node_41] == node_21);
        CHECK(tp.parent[node_31] == node_21);
        std::printf("[PASS] Test 2: Internal mid-clause side branching (node_21 -> {41, 31})\n");
    }

    // -----------------------------------------------------------------------
    // Test 3: Strict `--no-global-sam` Per-Request Isolation!
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton global_sam(8192);
        // Poison global_sam with strong repeated patterns and counters from Request A
        std::vector<int32_t> req_a = {
            701, 702, 703, 704, 705, 706, 707, 708, 709, 710,
            701, 702, 703, 704, 705, 711, 712, 713, 714, 715
        };
        HybridSuffixDrafter::feed_global(global_sam, req_a);

        // Request B uses a HybridSuffixDrafter WITH global_sam attached,
        // yet `propose_tree` and `propose_counter_continuation` MUST NEVER read global_sam!
        HybridSuffixDrafter drafter(4096, &global_sam);
        drafter.feed({701, 702, 703, 704, 705});

        // Legacy `propose()` WOULD hit global_sam, confirming global_sam is populated
        SamDraft legacy = drafter.propose(8, 3);
        CHECK(legacy.len > 0 && legacy.from_global);

        // V12 `propose_tree()` and `propose_counter_continuation()` MUST return 0 (strict isolation!)
        SamTreeProposal tp_iso;
        CHECK(drafter.propose_tree(15, 3, tp_iso) == 0);
        CHECK(tp_iso.num_nodes == 0);
        SamTreeProposal cp_iso;
        CHECK(drafter.propose_counter_continuation(15, cp_iso) == 0);
        CHECK(cp_iso.num_nodes == 0);

        // After reset(), Request C must not see Request B's tokens either!
        drafter.feed({801, 802, 803, 804, 805, 806, 807, 808});
        drafter.reset();
        drafter.feed({801, 802, 803, 804});
        CHECK(drafter.propose_tree(15, 3, tp_iso) == 0);
        std::printf("[PASS] Test 3: Strict `--no-global-sam` per-request isolation verified\n");
    }

    // -----------------------------------------------------------------------
    // Test 4: Per-Request Arithmetic / JSON Counter Pattern Detector
    //         (`n -> n+1`, `n^2`, multi-digit carry `9 -> 10`, `9 -> 16`, `81 -> 100`)
    // -----------------------------------------------------------------------
    {
        // Digit tokens: '0'..'9' mapped to token IDs 50..59
        CounterTokenCodec codec;
        for (int d = 0; d < 10; ++d) codec.digit_tok[d] = 50 + d;

        constexpr int32_t LBRACE = 1000; // `{`
        constexpr int32_t K_ID   = 1001; // `"id": `
        constexpr int32_t K_SQ   = 1002; // `, "sq": `
        constexpr int32_t RBRACE = 1003; // `}, `

        auto push_num = [&](std::vector<int32_t>& dst, int val) {
            int digs[16]; int nd = 0;
            do { digs[nd++] = val % 10; val /= 10; } while (val > 0);
            for (int i = nd - 1; i >= 0; --i) dst.push_back(codec.digit_tok[digs[i]]);
        };

        // 4a. JSON records: n=1,2,3 with sq=1,4,9 -> predict n=4, sq=16 (multi-digit carry!)
        {
            SuffixAutomaton sam;
            std::vector<int32_t> json;
            for (int n = 1; n <= 3; ++n) {
                json.push_back(LBRACE);
                json.push_back(K_ID);
                push_num(json, n);
                json.push_back(K_SQ);
                push_num(json, n * n);
                json.push_back(RBRACE);
            }
            sam.feed(json);

            SamTreeProposal cp;
            const int cnt = sam.propose_counter_continuation(15, cp, &codec);
            CHECK(cnt >= 7);
            CHECK(cp.from_counter);
            CHECK(validate_tree_invariants(cp, 15));
            // Expected next record: `{`, `"id": `, `4`, `, "sq": `, `1`, `6`, `}, `
            CHECK(cp.tokens[0] == LBRACE);
            CHECK(cp.tokens[1] == K_ID);
            CHECK(cp.tokens[2] == codec.digit_tok[4]);
            CHECK(cp.tokens[3] == K_SQ);
            CHECK(cp.tokens[4] == codec.digit_tok[1]);
            CHECK(cp.tokens[5] == codec.digit_tok[6]);
            CHECK(cp.tokens[6] == RBRACE);
            // And rolling into record 5: `{`, `"id": `, `5`, `, "sq": `, `2`, `5`, `}, `
            CHECK(cnt >= 14);
            CHECK(cp.tokens[7]  == LBRACE);
            CHECK(cp.tokens[8]  == K_ID);
            CHECK(cp.tokens[9]  == codec.digit_tok[5]);
            CHECK(cp.tokens[10] == K_SQ);
            CHECK(cp.tokens[11] == codec.digit_tok[2]);
            CHECK(cp.tokens[12] == codec.digit_tok[5]);
            CHECK(cp.tokens[13] == RBRACE);

            // Also test mid-record partial tip: model already emitted `{`, `"id": ` of record 4!
            sam.feed({LBRACE, K_ID});
            SamTreeProposal cp_mid;
            CHECK(sam.propose_counter_continuation(8, cp_mid, &codec) >= 5);
            CHECK(cp_mid.from_counter);
            CHECK(cp_mid.tokens[0] == codec.digit_tok[4]);
            CHECK(cp_mid.tokens[1] == K_SQ);
            CHECK(cp_mid.tokens[2] == codec.digit_tok[1]);
            CHECK(cp_mid.tokens[3] == codec.digit_tok[6]);
            CHECK(cp_mid.tokens[4] == RBRACE);
        }

        // 4b. Multi-digit carry across boundary: n=7,8,9 (sq=49,64,81) -> n=10 (sq=100)!
        {
            SuffixAutomaton sam;
            std::vector<int32_t> json;
            for (int n = 7; n <= 9; ++n) {
                json.push_back(LBRACE);
                json.push_back(K_ID);
                push_num(json, n);
                json.push_back(K_SQ);
                push_num(json, n * n);
                json.push_back(RBRACE);
            }
            sam.feed(json);

            SamTreeProposal cp;
            const int cnt = sam.propose_counter_continuation(12, cp, &codec);
            CHECK(cnt >= 9);
            CHECK(cp.from_counter);
            // Expected: `{`, `"id": `, `1`, `0`, `, "sq": `, `1`, `0`, `0`, `}, `
            CHECK(cp.tokens[0] == LBRACE);
            CHECK(cp.tokens[1] == K_ID);
            CHECK(cp.tokens[2] == codec.digit_tok[1]);
            CHECK(cp.tokens[3] == codec.digit_tok[0]);
            CHECK(cp.tokens[4] == K_SQ);
            CHECK(cp.tokens[5] == codec.digit_tok[1]);
            CHECK(cp.tokens[6] == codec.digit_tok[0]);
            CHECK(cp.tokens[7] == codec.digit_tok[0]);
            CHECK(cp.tokens[8] == RBRACE);
        }

        // 4c. Raw token-ID mode (`codec == nullptr`): contiguous single-token integers
        {
            SuffixAutomaton sam;
            // Record: [2000, 2001, (100+n), 2002, (500+n*n)] for n=1,2,3 -> predict n=4 -> 104, 516
            for (int n = 1; n <= 3; ++n) {
                sam.feed({2000, 2001, 100 + n, 2002, 500 + n * n});
            }
            SamTreeProposal cp;
            const int cnt = sam.propose_counter_continuation(10, cp, nullptr);
            CHECK(cnt == 10);
            CHECK(cp.from_counter);
            CHECK(cp.tokens[0] == 2000 && cp.tokens[1] == 2001 && cp.tokens[2] == 104 &&
                  cp.tokens[3] == 2002 && cp.tokens[4] == 516);
            CHECK(cp.tokens[5] == 2000 && cp.tokens[6] == 2001 && cp.tokens[7] == 105 &&
                  cp.tokens[8] == 2002 && cp.tokens[9] == 525);
        }

        // 4d. Random non-repeating prose must NOT trigger false counter proposals!
        {
            SuffixAutomaton sam;
            uint64_t rng = 0xDEADBEEFCAFE1234ULL;
            for (int i = 0; i < 200; ++i) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                sam.feed_one(static_cast<int32_t>(5000 + (rng % 30000u)));
            }
            SamTreeProposal cp;
            CHECK(sam.propose_counter_continuation(15, cp, &codec) == 0);
        }

        std::printf("[PASS] Test 4: Per-request counter detector (n->n+1, n^2, carries 9->10/81->100, raw mode)\n");
    }

    // -----------------------------------------------------------------------
    // Test 5: Latency Benchmark (< 5 us per decode step on 8,192-token stream!)
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton sam(65536);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto rand_u32 = [&]() -> uint32_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return static_cast<uint32_t>(rng);
        };

        // Build 8,192-token multi-branch code/JSON prompt
        std::vector<std::vector<int32_t>> prefixes(16);
        for (size_t i = 0; i < prefixes.size(); ++i) {
            prefixes[i].resize(6);
            for (size_t j = 0; j < 6; ++j) prefixes[i][j] = static_cast<int32_t>(1000 + i * 32 + j);
        }
        std::vector<int32_t> prompt;
        prompt.reserve(8192);
        while (prompt.size() < 8192) {
            const size_t pid = rand_u32() % prefixes.size();
            for (int32_t t : prefixes[pid]) {
                if (prompt.size() < 8192) prompt.push_back(t);
            }
            // Pick one of 3 distinct branch continuations for this prefix
            const int32_t br = static_cast<int32_t>(rand_u32() % 3u);
            for (int k = 0; k < 8 && prompt.size() < 8192; ++k) {
                prompt.push_back(static_cast<int32_t>(5000 + pid * 100 + br * 20 + k));
            }
            prompt.push_back(static_cast<int32_t>(30000 + (rand_u32() % 4096u)));
        }

        sam.feed(prompt);

        CounterTokenCodec codec;
        for (int d = 0; d < 10; ++d) codec.digit_tok[d] = 50 + d;

        // Build 2,000-step decode workload
        std::vector<int32_t> decode;
        decode.reserve(2000);
        while (decode.size() < 2000) {
            const size_t pid = rand_u32() % prefixes.size();
            for (int32_t t : prefixes[pid]) {
                if (decode.size() < 2000) decode.push_back(t);
            }
            const int32_t br = static_cast<int32_t>(rand_u32() % 3u);
            for (int k = 0; k < 6 && decode.size() < 2000; ++k) {
                decode.push_back(static_cast<int32_t>(5000 + pid * 100 + br * 20 + k));
            }
        }

        int tree_hits = 0;
        int multi_branch_hits = 0;
        int total_nodes = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) {
            sam.feed_one(decode[static_cast<size_t>(i)]);
            SamTreeProposal tp;
            if (sam.propose_tree(15, 3, tp) > 0) {
                ++tree_hits;
                if (tp.num_branches >= 2) ++multi_branch_hits;
                total_nodes += tp.num_nodes;
            } else {
                sam.propose_counter_continuation(15, tp, &codec);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us_per_step = std::chrono::duration<double, std::micro>(t1 - t0).count() / 2000.0;

        // Also benchmark pure counter continuation latency directly
        SuffixAutomaton sam_cnt(4096);
        for (int n = 1; n <= 4; ++n) {
            sam_cnt.feed({1000, 1001, 50 + n, 1002, 50 + (n * n) / 10, 50 + (n * n) % 10, 1003});
        }
        int cnt_ok = 0;
        const auto c0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 2000; ++it) {
            SamTreeProposal cp;
            cnt_ok += (sam_cnt.propose_counter_continuation(15, cp, &codec) > 0) ? 1 : 0;
        }
        const auto c1 = std::chrono::steady_clock::now();
        const double counter_us = std::chrono::duration<double, std::micro>(c1 - c0).count() / 2000.0;

        std::printf("[BENCH] SamTree (8K ctx, 2000 steps): %.3f us/step (hits=%d, multi_br=%d, avg_nodes=%.2f)\n",
                    us_per_step, tree_hits, multi_branch_hits,
                    tree_hits > 0 ? static_cast<double>(total_nodes) / tree_hits : 0.0);
        std::printf("[BENCH] Counter detector (2000 calls): %.3f us/call (ok=%d/2000)\n",
                    counter_us, cnt_ok);

        CHECK(us_per_step < 5.0);
        CHECK(counter_us < 5.0);
        CHECK(multi_branch_hits > 100);
        CHECK(cnt_ok == 2000);
        std::printf("[PASS] Test 5: Latency strictly < 5 us/step (%.3f us tree, %.3f us counter)\n",
                    us_per_step, counter_us);
    }

    std::printf("ALL V12 SAM-TREE & COUNTER TESTS PASSED!\n");
    return 0;
}
