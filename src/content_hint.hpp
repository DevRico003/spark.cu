#pragma once

#include <cstdint>
#include <string>

namespace chonk {

struct ContentHintState {
    bool think_ended = false;
    bool checked = false;
    bool json_promote_pending = false;
    std::string sniff;

    void reset() {
        think_ended = false;
        checked = false;
        json_promote_pending = false;
        sniff.clear();
    }

    void mark_forced_think_close() {
        think_ended = true;
    }

    template <typename DecodeFn>
    void observe(int32_t think_end_tok, const int32_t* emitted, int n_emit, DecodeFn&& decode) {
        if (checked) return;
        for (int j = 0; j < n_emit && !checked; ++j) {
            const int32_t tk = emitted[j];
            if (!think_ended) {
                if (tk == think_end_tok) think_ended = true;
                continue;
            }
            if (tk == think_end_tok) continue;
            const std::string piece = decode(tk);
            if (piece.empty()) continue;
            sniff += piece;
            const size_t q = sniff.find_first_not_of(" \t\r\n");
            if (q != std::string::npos) {
                checked = true;
                json_promote_pending = (sniff[q] == '[' || sniff[q] == '{');
            }
        }
    }
};

}  // namespace chonk
