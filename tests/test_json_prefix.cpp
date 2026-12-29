#include "../src/json_prefix.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <string_view>

using sparkcu::JsonPrefix;

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #test); \
        std::exit(1); \
    } \
} while (false)

static void split_everywhere(std::string_view text, bool complete) {
    for (size_t split = 0; split <= text.size(); ++split) {
        JsonPrefix parser;
        CHECK(parser.append(text.substr(0, split)));
        JsonPrefix trial = parser;
        CHECK(trial.append(text.substr(split)));
        CHECK(trial.complete() == complete);
    }
}

static std::string generate(std::mt19937& rng, unsigned depth) {
    static const char* atoms[] = {"null", "true", "false", "0", "-2.3E-7", R"("a\"}]")", R"("\u0041")"};
    if (!depth || rng() % 3 == 0) return atoms[rng() % 7];
    const bool object = rng() % 2;
    std::string out = object ? "{" : "[";
    const auto count = rng() % 4;
    for (unsigned i = 0; i < count; ++i) {
        if (i) out += ",\n ";
        if (object) out += "\"k" + std::to_string(i) + "\" : ";
        out += generate(rng, depth - 1);
    }
    out += object ? "}" : "]";
    return out;
}

int main() {
    split_everywhere(std::string(128, '[') + R"({"x":0})" + std::string(128, ']'), true);
    for (const auto* valid : {
        "null", "false", " true\r\n", "-0", "10.45e-02", "1E+9", "-9e0", "0.0", "1e400",
        R"("")", R"("\"\\\/\b\f\n\r\t\u004F")", R"(["\uD834\uDD1E","ä","中","𝄞"])",
        R"({"":{},"[]":[true,false,null,{},[],{"a":[-0,1.3e+8]}]})", " { \n \"a\" \t:\r 3 } ",
        R"({"key":"} ] , \"","key":0})"
    }) split_everywhere(valid, true);

    for (const auto* prefix : {
        "", " ", "{", "[", "[{},", "{\"a\"", "{\"a\":", "[true", "n", "fa", "tru", "fals",
        "-", "0.", "1e", "-2E+", "9.00e-", "\"", "\"\\", "\"\\u", "\"\\udb0"
    }) split_everywhere(prefix, false);

    // Every string ends at the first impossible byte.
    for (const auto* bad : {
        "}", "]", "{]", "[}", "[,", "{,", "{k", "[1,]", "{\"x\":1,}", "{\"x\":}",
        "{\"a\"[", "{\"a\":1]", "{\"a\":[{}}", "[1 2", "[truef", "{}}", "[]0", "null,",
        "01", "-01", "+", ".", "1.e", "1.1.", "1E ", "1e+-", "1e0e", "- ", "N", "fA", "tr ",
        "\"\\q", "\"\\u0g", "\"\x1f", "\"\n", "\"\t", "'"
    }) {
        std::string_view input(bad);
        JsonPrefix parser;
        CHECK(parser.append(input.substr(0, input.size() - 1)));
        CHECK(!parser.append(input.substr(input.size() - 1)));
        CHECK(!parser.complete() && !parser.append(""));
        parser.reset();
        CHECK(parser.append("0") && parser.complete());
        CHECK(parser.append(".") && !parser.complete());
        CHECK(parser.append("5") && parser.complete());
    }

    std::mt19937 rng(12345);
    for (int i = 0; i < 5000; ++i) {
        const auto text = generate(rng, 6);
        std::string_view input(text);
        JsonPrefix parser;
        while (!input.empty()) {
            auto part = input.substr(0, 1 + rng() % 11);
            CHECK(parser.append(part));
            input.remove_prefix(part.size());
        }
        CHECK(parser.complete());
        CHECK(!parser.append(" ,"));
    }
    std::puts("JSON prefix checks passed");
}
