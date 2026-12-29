#pragma once

#include "tool_envelope.hpp"

#include <cstdint>

namespace sparkcu {

// A changed token is valid, but later rows were verified against the old token.
template <class Filter, class Output, class Check>
int guarded_dflash_prefix(Filter& filter, ToolEnvelope& envelope, const chonk::SpecialTokenIds& special,
                          int32_t* tokens, int count, const int32_t* ids, const float* vals,
                          Output& out, Check check) {
    if (!ids || !vals) {
        out.tool_key_failed = true;
        return 1;  // Only the input anchor remains valid for rollback.
    }
    for (int i = 0; i < count; ++i) {
        const bool changed = envelope.apply(tokens[i], special, filter.can_finish(), out.tool_envelope_changes);
        if (!check(tokens[i], ids + i * 512, vals + i * 512, i)) out.tool_key_failed = true;
        if (changed || out.tool_key_failed || out.tool_key_resamples) return i + 1;
    }
    return count;
}

} // namespace sparkcu
