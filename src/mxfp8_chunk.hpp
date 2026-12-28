#pragma once

#include <cstdlib>

namespace chonk {

static inline int mxfp8_chunk_align(int raw) {
    return raw >= 16 ? (raw & ~15) : 0;
}

// Opt-in MXFP8 prefill M-chunking (rows per GEMM chunk; aligned down to 16; 0 = disabled).
static inline int mxfp8_chunk_m() {
    static const int chunk = []() {
        const char* e = std::getenv("SPARK_MX_CHUNK_M");
        return mxfp8_chunk_align((e && e[0] != '\0') ? std::atoi(e) : 0);
    }();
    return chunk;
}

}  // namespace chonk
