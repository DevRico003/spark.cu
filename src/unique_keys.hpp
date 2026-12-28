#pragma once

#include "tool_key_schema.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sparkcu {

// Only JSON tool arguments enter this tracker. The caller still validates the full document.
class UniqueKeys {
    struct Frame {
        bool object;
        int node;
        std::unordered_set<std::string> keys;
    };

    // A speculative token may close several objects, or open and close a whole row.
    // Keep only its additions until all of its bytes pass.
    struct Trial {
        const std::vector<Frame>& base;
        std::size_t depth;
        std::vector<std::string> additions;
        std::vector<Frame> opened;

        explicit Trial(const std::vector<Frame>& stack) : base(stack), depth(stack.size()) {}

        bool in_object() const {
            return opened.empty() ? (depth && base[depth - 1].object) : opened.back().object;
        }

        const Frame* top() const {
            if (!opened.empty()) return &opened.back();
            return depth ? &base[depth - 1] : nullptr;
        }

        void pop() {
            if (!opened.empty()) {
                opened.pop_back();
            } else if (depth) {
                --depth;
                additions.clear();
            }
        }

        bool used(const std::string& key) const {
            if (!opened.empty()) return opened.back().keys.count(key) != 0;
            return base[depth - 1].keys.count(key) ||
                   std::find(additions.begin(), additions.end(), key) != additions.end();
        }

        bool has_completion(const std::set<std::string>& names, const std::string& prefix) const {
            for (auto it = names.lower_bound(prefix); it != names.end(); ++it) {
                if (it->compare(0, prefix.size(), prefix) != 0) break;
                if (!used(*it)) return true;
            }
            return false;
        }

        bool insert(std::string key) {
            if (!opened.empty()) return opened.back().keys.insert(std::move(key)).second;
            if (used(key)) return false;
            additions.push_back(std::move(key));
            return true;
        }

        void commit(std::vector<Frame>& stack) {
            stack.resize(depth);
            for (auto& key : additions) stack.back().keys.insert(std::move(key));
            for (auto& frame : opened) stack.push_back(std::move(frame));
        }
    };

    static void utf8(std::string& out, std::uint32_t c) {
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            return;
        }
        if (c >= 0x10000) {
            out.push_back(static_cast<char>(0xf0 | (c >> 18)));
            out.push_back(static_cast<char>(0x80 | ((c >> 12) & 63)));
        } else if (c >= 0x800) {
            out.push_back(static_cast<char>(0xe0 | (c >> 12)));
        }
        out.push_back(static_cast<char>((c < 0x800 ? 0xc0 : 0x80) | ((c >> 6) & 63)));
        out.push_back(static_cast<char>(0x80 | (c & 63)));
    }

    // A token may split an escape or a surrogate pair in a member name.
    struct Cursor {
        int next_member = -1;
        bool expect_key = false;
        bool can_close = false;
        bool need_colon = false;
        bool quoted = false;
        bool escaped = false;
        int digits_left = 0;
        std::uint32_t code = 0, high = 0;
        std::string key;

        void flush_high() {
            if (high) utf8(key, high);
            high = 0;
        }

        bool hex_digit(char c) {
            code <<= 4;
            if (c >= '0' && c <= '9') code |= c - '0';
            else if (c >= 'a' && c <= 'f') code |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') code |= c - 'A' + 10;
            else return false;
            if (--digits_left) return true;
            if (high && code >= 0xdc00 && code <= 0xdfff) {
                code = 0x10000 + ((high - 0xd800) << 10) + (code - 0xdc00);
                high = 0;
            }
            flush_high();
            if (code >= 0xd800 && code <= 0xdbff) high = code;
            else utf8(key, code);
            return true;
        }

        bool escape(char c) {
            if (c == 'u') {
                digits_left = 4;
                code = 0;
                return true;
            }
            flush_high();
            switch (c) {
                case '"': case '/': case '\\': key.push_back(c); break;
                case 'b': key.push_back('\b'); break;
                case 'f': key.push_back('\f'); break;
                case 'n': key.push_back('\n'); break;
                case 'r': key.push_back('\r'); break;
                case 't': key.push_back('\t'); break;
                default: return false;
            }
            return true;
        }

        bool scan(std::string_view bytes, Trial& trial, const std::set<std::string>* fallback,
                  const ToolKeySchema* schema) {
            auto allowed = [&]() {
                if (schema && trial.top()) {
                    if (const auto* local = schema->names(trial.top()->node)) return local;
                }
                return fallback;
            };
            for (char c : bytes) {
                if (quoted) {
                    if (digits_left) {
                        if (!hex_digit(c)) return false;
                    } else if (escaped) {
                        escaped = false;
                        if (expect_key && !escape(c)) return false;
                    } else if (c == '\\') {
                        escaped = true;
                    } else if (c == '"') {
                        if (expect_key) {
                            flush_high();
                            if (const auto* names = allowed(); names && !names->count(key)) return false;
                            if (schema) next_member = schema->member(trial.top()->node, key);
                            if (!trial.insert(std::move(key))) return false;
                            key.clear();
                            need_colon = true;
                        }
                        quoted = expect_key = false;
                    } else if (expect_key) {
                        if (static_cast<unsigned char>(c) < 0x20) return false;
                        flush_high();
                        key.push_back(c);
                    }
                    continue;
                }
                if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
                if (need_colon) {
                    if (c != ':') return false;
                    need_colon = false;
                    continue;
                }
                if (expect_key && c != '"' && !(can_close && c == '}')) return false;
                switch (c) {
                    case '"': quoted = true; break;
                    case '{': case '[': {
                        int node = -1;
                        if (schema) {
                            const auto* parent = trial.top();
                            if (!parent) node = schema->root();
                            else if (parent->object) node = next_member;
                            else node = schema->item(parent->node);
                        }
                        next_member = -1;
                        can_close = expect_key = c == '{';
                        trial.opened.push_back({expect_key, node, {}});
                        break;
                    }
                    case '}': case ']':
                        trial.pop();
                        expect_key = false;
                        break;
                    case ',':
                        can_close = false;
                        expect_key = trial.in_object();
                        if (expect_key) {
                            const auto* names = allowed();
                            if (names && !trial.has_completion(*names, {})) return false;
                        }
                        break;
                }
            }
            if (!quoted || !expect_key) return true;
            const auto* names = allowed();
            return !names || trial.has_completion(*names, key);
        }
    };

    const std::set<std::string>* names_ = nullptr;
    const ToolKeySchema* schema_ = nullptr;
    Cursor cursor_;
    std::vector<Frame> stack_;

public:
    // The caller owns the optional vocabulary. Open maps must leave this unset.
    void restrict_names(const std::set<std::string>* names) { names_ = names; }

    void restrict_schema(const ToolKeySchema* schema) { schema_ = schema; }

    // Only advance syntax or a nonempty prefix with a single possible next ASCII byte.
    char forced_byte() const {
        if (cursor_.need_colon) return ':';
        if (!cursor_.expect_key || !cursor_.quoted || cursor_.escaped || cursor_.digits_left ||
            cursor_.high || cursor_.key.empty() || stack_.empty()) return 0;
        const auto& frame = stack_.back();
        const auto* names = schema_ ? schema_->names(frame.node) : nullptr;
        if (!names) names = names_;
        if (!names) return 0;
        const auto& prefix = cursor_.key;
        char result = 0;
        for (auto it = names->lower_bound(prefix); it != names->end(); ++it) {
            if (it->compare(0, prefix.size(), prefix) != 0) break;
            if (frame.keys.count(*it)) continue;
            const bool end = it->size() == prefix.size();
            const char c = end ? '"' : (*it)[prefix.size()];
            if (!end && (c < 0x20 || static_cast<unsigned char>(c) >= 0x7f ||
                         c == '"' || c == '\\')) return 0;
            if (result && c != result) return 0;
            result = c;
        }
        return result;
    }

    bool allows(std::string_view bytes) const {
        Trial trial(stack_);
        return Cursor(cursor_).scan(bytes, trial, names_, schema_);
    }

    bool append(std::string_view bytes) {
        Trial trial(stack_);
        Cursor next = cursor_;
        if (!next.scan(bytes, trial, names_, schema_)) return false;
        cursor_ = std::move(next);
        trial.commit(stack_);
        return true;
    }

    void reset() {
        cursor_ = {};
        stack_.clear();
    }
};

} // namespace sparkcu
