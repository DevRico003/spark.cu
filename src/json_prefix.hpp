#pragma once

#include <string>
#include <string_view>

namespace sparkcu {

// A single RFC 8259 value, fed by the stream's UTF-8 decoder.
class JsonPrefix {
    enum class State {
        Value, FirstItem, FirstKey, Key, Colon, After, Invalid,
        String, Escape, Hex, Literal,
        Minus, Zero, Integer, Dot, Fraction, Exponent, Sign, Power
    };
    State state_ = State::Value;
    // Small-string storage keeps shallow parser snapshots allocation-free.
    std::string closers_;
    std::string_view literal_;
    int hex_left_ = 0;
    bool key_ = false;

    bool number_complete() const {
        return state_ == State::Zero || state_ == State::Integer ||
               state_ == State::Fraction || state_ == State::Power;
    }

    bool consume(unsigned char c) {
        const bool digit = '0' <= c && c <= '9';
        switch (state_) {
            case State::String:
                if (c < 0x20) return false;
                if (c == '\\') state_ = State::Escape;
                if (c == '"') state_ = key_ ? State::Colon : State::After;
                return true;
            case State::Escape:
                if (c == 'u') {
                    hex_left_ = 4;
                    state_ = State::Hex;
                } else {
                    if (std::string_view("\"\\/bfnrt").find(c) == std::string_view::npos) return false;
                    state_ = State::String;
                }
                return true;
            case State::Hex:
                if (!digit && !(c >= 'A' && c <= 'F') && !(c >= 'a' && c <= 'f')) return false;
                if (--hex_left_ == 0) state_ = State::String;
                return true;
            case State::Literal:
                if (literal_.front() != c) return false;
                literal_.remove_prefix(1);
                if (literal_.empty()) state_ = State::After;
                return true;
            case State::Minus:
                if (!digit) return false;
                state_ = c == '0' ? State::Zero : State::Integer;
                return true;
            case State::Dot:
                state_ = State::Fraction;
                return digit;
            case State::Exponent:
                if (c == '+' || c == '-') {
                    state_ = State::Sign;
                    return true;
                }
                [[fallthrough]];
            case State::Sign:
                state_ = State::Power;
                return digit;
            default:
                break;
        }

        // A delimiter ends a number and also belongs to the enclosing container.
        if (number_complete()) {
            if (digit) return state_ != State::Zero;
            if (c == '.' && (state_ == State::Zero || state_ == State::Integer)) {
                state_ = State::Dot;
                return true;
            }
            if ((c == 'e' || c == 'E') && state_ != State::Power) {
                state_ = State::Exponent;
                return true;
            }
            state_ = State::After;
        }

        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return true;
        if (state_ == State::After || state_ == State::FirstItem || state_ == State::FirstKey) {
            if (closers_.empty()) return false;
            if (c == closers_.back()) {
                closers_.pop_back();
                state_ = State::After;
                return true;
            }
            if (state_ == State::After) {
                if (c != ',') return false;
                state_ = closers_.back() == '}' ? State::Key : State::Value;
                return true;
            }
            state_ = state_ == State::FirstItem ? State::Value : State::Key;
        }
        if (state_ == State::Colon) {
            state_ = State::Value;
            return c == ':';
        }
        if (c == '"') {
            key_ = state_ == State::Key;
            state_ = State::String;
            return true;
        }
        if (state_ != State::Value) return false;
        switch (c) {
            case '{': closers_.push_back('}'); state_ = State::FirstKey; break;
            case '[': closers_.push_back(']'); state_ = State::FirstItem; break;
            case 't': literal_ = "rue"; state_ = State::Literal; break;
            case 'f': literal_ = "alse"; state_ = State::Literal; break;
            case 'n': literal_ = "ull"; state_ = State::Literal; break;
            case '-': state_ = State::Minus; break;
            case '0': state_ = State::Zero; break;
            default:
                if (!digit) return false;
                state_ = State::Integer;
        }
        return true;
    }

public:
    bool append(std::string_view bytes) {
        if (state_ == State::Invalid) return false;
        for (unsigned char c : bytes) {
            if (!consume(c)) {
                state_ = State::Invalid;
                return false;
            }
        }
        return true;
    }

    // A terminal number may still grow until a delimiter or the end of the stream.
    bool complete() const {
        return closers_.empty() && (state_ == State::After || number_complete());
    }

    void reset() { *this = JsonPrefix{}; }
};

} // namespace sparkcu
