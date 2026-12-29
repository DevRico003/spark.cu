#pragma once

#include <cstdlib>

namespace chonk {

static inline int parse_prefill_chunk_value(const char* e) {
    if (!e || !e[0]) return 0;
    const int n = std::atoi(e);
    return (n >= 2048 && n <= 32768) ? n : 0;
}

static inline int parse_prefill_chunk_env() {
    static const int v = parse_prefill_chunk_value(std::getenv("SPARK_PREFILL_CHUNK"));
    return v;
}

static inline bool has_explicit_prefill_chunk() {
    return parse_prefill_chunk_env() > 0;
}

static inline int effective_prefill_chunk(int fallback) {
    const int v = parse_prefill_chunk_env();
    return v > 0 ? v : fallback;
}

}  // namespace chonk
