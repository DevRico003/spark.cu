#pragma once

#include "tekken.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sparkcu {

// A single named call fixes the envelope, never the object's field values.
class ToolEnvelope {
    std::shared_ptr<const std::vector<int32_t>> prefix_;
    size_t index_ = 0;
    bool thinking_ = false, first_ = true;
    int32_t changed_ = 0;

    int32_t consume(int32_t token, const chonk::SpecialTokenIds& ids, bool complete) {
        if (!prefix_) return token;
        if (first_) {
            first_ = false;
            if (token == ids.think) thinking_ = true;
        }
        if (thinking_) {
            if (token == ids.think_end || token == ids.eos) {
                thinking_ = false;
                // End reasoning without terminating the required call.
                changed_ += token != ids.think_end;
                return ids.think_end;
            }
            if (token != ids.tool_calls) return token;
            thinking_ = false;
        }
        const int32_t expected = index_ < prefix_->size() ? (*prefix_)[index_++] :
                                 complete ? ids.eos : token;
        changed_ += expected != token;
        return expected;
    }

public:
    void start(int32_t& token, const chonk::SpecialTokenIds& ids,
               const std::shared_ptr<const std::vector<int32_t>>& prefix, bool thinking) {
        *this = {};
        prefix_ = prefix;
        thinking_ = thinking;
        token = consume(token, ids, false);
    }

    bool apply(int32_t& token, const chonk::SpecialTokenIds& ids, bool complete, int32_t& changes) {
        const int32_t previous = token;
        token = consume(token, ids, complete);
        changes += changed_;
        changed_ = 0;
        return previous != token;
    }
};

} // namespace sparkcu
