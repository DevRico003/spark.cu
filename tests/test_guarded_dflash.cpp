#include "../src/guarded_dflash.hpp"
#include "../src/think_guard.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #test); \
        std::exit(1); \
    } \
} while (false)

struct Output {
    int32_t tool_key_resamples = 0, tool_envelope_changes = 0;
    bool tool_key_failed = false;
};

struct Filter {
    bool complete = false;
    bool can_finish() const { return complete; }
};

static constexpr int width = 16;
struct Round {
    chonk::SpecialTokenIds ids;
    sparkcu::ToolEnvelope envelope;
    Filter filter;
    Output out;
    std::array<int32_t, width> tokens{};
    std::array<int32_t, width * 512> candidates{};
    std::array<float, width * 512> values{};
    int visits = 0;
    int veto = -1;
    bool allow_resample = true;

    Round() {
        for (int i = 0; i < width; ++i) {
            tokens[i] = 1000 + i;
            candidates[i * 512 + 511] = 2000 + i;
            values[i * 512 + 511] = float(-1 - i);
        }
    }

    int verify(int count, bool has_candidates = true) {
        return sparkcu::guarded_dflash_prefix(filter, envelope, ids, tokens.data(), count,
            has_candidates ? candidates.data() : nullptr, values.data(), out,
            [&](int32_t& token, const int32_t* row_ids, const float* row_vals, int row) {
                CHECK(row == visits++);
                CHECK(row_ids[511] == 2000 + row && row_vals[511] == float(-1 - row));
                if (row != veto) return true;
                if (!allow_resample) return false;
                ++out.tool_key_resamples;
                token = row_ids[511];
                return true;
            });
    }
};

static void rollback_rows() {
    for (int n : {1, 4, 6, 8, 16}) {
        for (int row = 0; row < n; ++row) {
            for (bool allowed : {false, true}) {
                Round r;
                r.veto = row;
                r.allow_resample = allowed;
                const int emitted = r.verify(n);
                CHECK(emitted - 1 == row);
                CHECK(r.visits == emitted);
                CHECK(r.out.tool_key_failed == !allowed);
                CHECK(r.out.tool_key_resamples == int(allowed));
                for (int i = 0; i < n; ++i)
                    CHECK(r.tokens[i] == ((allowed && i == row) ? 2000 + i : 1000 + i));
            }
        }
        Round clear;
        CHECK(clear.verify(n) == n);
        CHECK(clear.visits == n && !clear.out.tool_key_failed);
    }

    Round missing;
    CHECK(missing.verify(4, false) == 1);
    CHECK(missing.out.tool_key_failed && missing.visits == 0);
}

static void envelope_boundaries() {
    Round r;
    const auto& ids = r.ids;
    auto prefix = std::make_shared<const std::vector<int32_t>>(
        std::vector<int32_t>{ids.tool_calls, 1001, ids.args});
    int32_t start = ids.think;
    r.envelope.start(start, ids, prefix, false);
    r.tokens[1] = ids.think_end;
    CHECK(r.verify(8) == 3);
    CHECK(r.tokens[2] == ids.tool_calls && r.out.tool_envelope_changes == 1);
    CHECK(r.visits == 3 && !r.out.tool_key_failed);

    Round end;
    int32_t tool = ids.tool_calls;
    auto short_prefix = std::make_shared<const std::vector<int32_t>>(
        std::vector<int32_t>{ids.tool_calls});
    end.envelope.start(tool, ids, short_prefix, false);
    end.filter.complete = true;
    CHECK(end.verify(8) == 1);
    CHECK(end.tokens[0] == ids.eos);
    CHECK(end.out.tool_envelope_changes == 1 && end.visits == 1);
}

static void budget_before_guard() {
    for (int budget : {0, 1, 5}) {
        Round r;
        r.tokens[2] = r.ids.think;
        const int cap = chonk::truncate_spec_emit_for_think_budget(r.tokens.data(), 16, r.ids.think, budget);
        r.veto = cap;
        CHECK(r.verify(cap) == 3 + budget);
        CHECK(r.visits == cap && !r.out.tool_key_resamples);
    }
}

int main() {
    rollback_rows();
    envelope_boundaries();
    budget_before_guard();
    std::puts("Guarded DFlash prefix checks passed");
}
