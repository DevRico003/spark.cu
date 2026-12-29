#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace chonk {

class StopSequenceMatcher {
public:
    explicit StopSequenceMatcher(std::vector<std::string> stops) {
        for (auto& s : stops) {
            if (!s.empty()) stops_.push_back(std::move(s));
        }
        for (const auto& s : stops_) max_len_ = std::max(max_len_, s.size());
    }

    bool empty() const { return stops_.empty(); }
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; }

    // Feed decoded text; appends the safe-to-emit prefix to `out`. Returns true once a
    // stop sequence is matched (subsequent calls are no-ops).
    bool feed(std::string_view chunk, std::string& out) {
        if (stopped_) return true;
        if (stops_.empty()) { out.append(chunk.data(), chunk.size()); return false; }
        buf_.append(chunk.data(), chunk.size());
        const auto hit = find_earliest(buf_);
        if (hit.first != std::string::npos) {
            out.append(buf_.data(), hit.first);
            matched_ = stops_[hit.second];
            stopped_ = true;
            buf_.clear();
            return true;
        }
        const size_t hold = (max_len_ > 1) ? (max_len_ - 1) : 0;
        size_t cut = buf_.size() > hold ? (buf_.size() - hold) : 0;
        if (cut > 0 && cut < buf_.size()) {
            while (cut > 0 && (static_cast<unsigned char>(buf_[cut]) & 0xC0) == 0x80) --cut;
        }
        if (cut > 0) {
            out.append(buf_.data(), cut);
            buf_.erase(0, cut);
        }
        return false;
    }

    void flush(std::string& out) {
        if (stopped_) { buf_.clear(); return; }
        if (!buf_.empty()) {
            out.append(buf_.data(), buf_.size());
            buf_.clear();
        }
    }

private:
    static std::pair<size_t, size_t> find_earliest(const std::string& text,
                                                   const std::vector<std::string>& stops) {
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t i = 0; i < stops.size(); ++i) {
            const size_t pos = text.find(stops[i]);
            if (pos == std::string::npos) continue;
            if (pos < best_pos || (pos == best_pos && stops[i].size() > stops[best_idx].size())) {
                best_pos = pos;
                best_idx = i;
            }
        }
        return {best_pos, best_idx};
    }

    std::pair<size_t, size_t> find_earliest(const std::string& text) const {
        return find_earliest(text, stops_);
    }

    std::vector<std::string> stops_;
    std::string buf_;
    std::string matched_;
    size_t max_len_ = 0;
    bool stopped_ = false;
};

// Non-streaming helper: truncate `text` at the earliest stop occurrence. Returns true when
// a stop was matched and stores the matched sequence in `matched`.
inline bool truncate_at_stop(std::string& text,
                             const std::vector<std::string>& stops,
                             std::string& matched) {
    size_t best_pos = std::string::npos;
    const std::string* best_stop = nullptr;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        const size_t pos = text.find(s);
        if (pos == std::string::npos) continue;
        if (pos < best_pos || (pos == best_pos && (best_stop == nullptr || s.size() > best_stop->size()))) {
            best_pos = pos;
            best_stop = &s;
        }
    }
    if (best_pos == std::string::npos || best_stop == nullptr) return false;
    text.resize(best_pos);
    matched = *best_stop;
    return true;
}

}  // namespace chonk
