#pragma once

#include "tekken.hpp"
#include "unique_keys.hpp"

#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace sparkcu {

// Mirror the SSE parser so text and reasoning never enter the JSON tracker.
class ToolKeyFilter {
    chonk::MistralV15StreamParser parser_;
    chonk::StreamingUtf8Decoder utf8_;
    std::shared_ptr<const std::set<std::string>> names_;
    std::shared_ptr<const ToolKeySchema> schema_;
    UniqueKeys keys_;
    int32_t tool_calls_, eos_;

public:
    ToolKeyFilter(const chonk::SpecialTokenIds& ids,
                  std::shared_ptr<const std::set<std::string>> names,
                  std::shared_ptr<const ToolKeySchema> schema = {})
        : parser_(ids), names_(std::move(names)), schema_(std::move(schema)),
          tool_calls_(ids.tool_calls), eos_(ids.eos) {
        keys_.restrict_schema(schema_.get());
        if (names_ && !names_->empty()) keys_.restrict_names(names_.get());
    }

    bool accept(int32_t id, bool special, std::string_view bytes) {
        if (id == eos_ || (!parser_.in_tool_call() && id != tool_calls_)) return true;
        auto parser = parser_;
        auto utf8 = utf8_;
        std::string piece;
        if (special) utf8.flush(piece);
        else utf8.push(bytes, piece);
        bool ok = true;
        parser.on_token(id, piece, [&](const chonk::StreamEvent& event) {
            if (event.kind == chonk::StreamEventKind::ToolCallArgsDelta)
                ok = keys_.append(event.text);
        });
        // Legacy buffered arrays would discard duplicate keys during conversion.
        if (!ok || parser.legacy_tool_array()) return false;
        if (id == tool_calls_) keys_.reset();
        parser_ = std::move(parser);
        utf8_ = utf8;
        return true;
    }

    int32_t forced_token(const chonk::TekkenTokenizer& tok) const {
        const char c = keys_.forced_byte();
        if (!c) return -1;
        const std::string_view byte(&c, 1);
        const auto ids = tok.encode_single_thread(byte);
        if (ids.size() != 1 || tok.is_special(ids[0]) || tok.token_bytes(ids[0]) != byte) return -1;
        return ids[0];
    }

    bool accept(const chonk::TekkenTokenizer& tok, int32_t id) {
        if (id < 0 || id >= tok.vocab_size()) return false;
        return accept(id, tok.is_special(id), tok.token_bytes(id, false));
    }
};

} // namespace sparkcu
