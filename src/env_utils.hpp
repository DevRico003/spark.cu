#pragma once

#include <cstdlib>

namespace chonk {

static inline bool env_is_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

static inline bool env_bool(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    return std::atoi(e) != 0;
}

static inline int env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    return std::atoi(e);
}

static inline float env_float(const char* name, float def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    return static_cast<float>(std::atof(e));
}

}  // namespace chonk
