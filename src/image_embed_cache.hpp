#pragma once

#include <charconv>
#include <cstddef>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <utility>

namespace sparkcu {

inline size_t image_cache_limit(const char* setting) {
    if (!setting || !*setting) return 0;
    constexpr size_t mib = 1024 * 1024;
    const char* end = setting + std::strlen(setting);
    size_t units = 0;
    const auto parsed = std::from_chars(setting, end, units);
    if (parsed.ec != std::errc{} || parsed.ptr != end ||
        units > std::numeric_limits<size_t>::max() / mib) return 0;
    return units * mib;
}

// One encoder and one ordered CUDA stream per scheduler. A prompt pins its entries
// until all prefills finish. Only exact, self-contained inputs can hit.
template <typename Image>
class ImageEmbedCache {
    struct Entry {
        std::string uri;
        std::shared_ptr<const Image> image;
        size_t bytes;
    };
    std::list<Entry> recent_;
    const size_t limit_;
    size_t bytes_ = 0, hits_ = 0, misses_ = 0;

public:
    explicit ImageEmbedCache(size_t limit) : limit_(limit) {}

    size_t bytes() const { return bytes_; }
    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    bool eligible(const std::string& uri) const {
        return limit_ && uri.size() < limit_ && uri.compare(0, 5, "data:") == 0;
    }

    std::shared_ptr<const Image> find(const std::string& uri) {
        if (!eligible(uri)) return {};
        for (auto it = recent_.begin(); it != recent_.end(); ++it) {
            if (it->uri != uri) continue;
            recent_.splice(recent_.begin(), recent_, it);
            ++hits_;
            return it->image;
        }
        ++misses_;
        return {};
    }

    // Called after a miss. Charge both the input key and all owned image buffers.
    void insert(const std::string& uri, const std::shared_ptr<const Image>& image, size_t buffers) {
        if (!image || !eligible(uri) || buffers > limit_ || uri.size() > limit_ - buffers) return;
        Entry entry{uri, image, buffers};
        const size_t overhead = sizeof(Entry) + sizeof(Image) + entry.uri.capacity() + 1;
        if (overhead > limit_ - buffers) return;
        entry.bytes += overhead;
        auto it = recent_.end();
        while (bytes_ > limit_ - entry.bytes) {
            if (it == recent_.begin()) return;
            --it;
            if (it->image.use_count() > 1) continue;
            bytes_ -= it->bytes;
            it = recent_.erase(it);
        }
        recent_.push_front(std::move(entry));
        bytes_ += recent_.front().bytes;
    }
};

} // namespace sparkcu
