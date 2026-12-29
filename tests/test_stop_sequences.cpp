#include "../src/stop_sequences.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace chonk;

int main() {
    // Earliest stop wins and matched stop is recorded.
    {
        StopSequenceMatcher m({"END", "STOP"});
        std::string out;
        assert(!m.feed("hello ", out));
        assert(!m.feed("world ST", out));
        assert(m.feed("OP tail", out));
        assert(out == "hello world ");
        assert(m.stopped() && m.matched() == "STOP");
        std::string tail;
        m.flush(tail);
        assert(tail.empty());
    }

    // Stop sequence spanning token boundaries.
    {
        StopSequenceMatcher m({"<|end|>"});
        std::string out;
        const char* chunks[] = {"abc<|", "end", "|>ignored"};
        bool hit = false;
        for (const char* c : chunks) hit = m.feed(c, out);
        assert(hit);
        assert(out == "abc");
        assert(m.matched() == "<|end|>");
    }

    // A long stop holds back at most max_len - 1 bytes; short strings flush cleanly.
    {
        StopSequenceMatcher m({"ABCDEF"});
        std::string out;
        assert(!m.feed("hello", out));
        assert(out.empty()); // last 5 bytes held as possible stop prefix
        std::string tail;
        m.flush(tail);
        assert(tail == "hello");
    }

    // UTF-8 boundary: never split a multibyte code point while holding a suffix.
    {
        StopSequenceMatcher m({"ZZ"});
        std::string out;
        assert(!m.feed("caf\xC3\xA9", out));
        std::string tail;
        m.flush(tail);
        out += tail;
        assert(out == "caf\xC3\xA9");
        // No partial code point may have been emitted before the flush.
        assert(tail == "\xC3\xA9");
    }

    // Multiple stops: earliest occurrence, longest match on a tie.
    {
        StopSequenceMatcher m({"xx", "ab", "abc"});
        std::string out;
        assert(m.feed("--abc--xx", out));
        assert(out == "--");
        assert(m.matched() == "abc");
    }

    // Non-streaming truncation helper.
    {
        std::string text = "one STOP two END three";
        std::string matched;
        assert(truncate_at_stop(text, {"END", "STOP"}, matched));
        assert(text == "one ");
        assert(matched == "STOP");
        std::string untouched = "no marker here";
        std::string none;
        assert(!truncate_at_stop(untouched, {"STOP", ""}, none));
        assert(untouched == "no marker here" && none.empty());
    }

    std::puts("test_stop_sequences: ALL PASSED");
    return 0;
}
