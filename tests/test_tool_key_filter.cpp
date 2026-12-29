#include "../src/tool_key_filter.hpp"
#include "../src/tool_envelope.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #test); \
        std::exit(1); \
    } \
} while (false)

using Names = std::set<std::string>;

struct Stream {
    chonk::SpecialTokenIds ids;
    sparkcu::ToolKeyFilter filter;

    explicit Stream(Names names = {})
        : filter(ids, std::make_shared<const Names>(std::move(names))) {}

    bool text(std::string_view bytes) { return filter.accept(1024, false, bytes); }
    void control(int32_t id) { CHECK(filter.accept(id, true, {})); }

    void begin() {
        control(ids.tool_calls);
        CHECK(text("lookup"));
        control(ids.args);
    }
};

static void tool_boundaries() {
    Stream s;
    CHECK(s.text(R"([TOOL_CALLS]lookup[ARGS]{"x":1,"x":2})"));
    s.control(s.ids.think);
    CHECK(s.text(R"({"x":1,"x":2})"));
    s.control(s.ids.think_end);
    s.begin();
    CHECK(s.text(R"({"x":1,"x)"));
    CHECK(!s.text(R"(":2})"));
    CHECK(s.text(R"(2":[{"x":1},{"x":2}]})"));
    s.begin();
    CHECK(s.text(R"({"x":2,"note":"\"x\"")"));
    CHECK(!s.text(R"(,"x":3})"));
    CHECK(s.text("}"));
    s.control(s.ids.eos);
}

static void closed_names() {
    Stream s({"id", "ids", "label"});
    s.begin();
    CHECK(s.text(R"({"id":1,"id)"));
    CHECK(!s.text(R"(":2})"));
    CHECK(!s.text("ent"));
    CHECK(s.text(R"(s":[1,2],")"));
    CHECK(!s.text("i"));
    CHECK(!s.text("unknown"));
    CHECK(s.text(R"(label":"unknown"})"));
    s.begin();
    CHECK(!s.text(R"({"unknown":1})"));
    CHECK(s.text(R"({"id":2})"));
}

static void utf8_rollback() {
    Stream s({"ä", "å"});
    s.begin();
    CHECK(s.text(R"({"\u00e4":1,")"));
    CHECK(s.text("\xC3"));
    // Both alternatives need the same pending lead byte.
    CHECK(!s.text("\xA4\":2}"));
    CHECK(s.text("\xA5\":2}"));
}

static void implicit_args() {
    Stream s;
    s.control(s.ids.tool_calls);
    CHECK(s.text(" "));
    CHECK(!s.text(R"( [{"name":"lookup","arguments":{"k":1,"k":2}}])"));
    CHECK(!s.text(R"(lookup{"k":1,"k":2})"));
    CHECK(!s.text("["));
    CHECK(s.text(R"(lookup{"k":1)"));
    CHECK(!s.text(R"(,"k":2})"));
    CHECK(s.text(R"(,"x":2})"));

    s.control(s.ids.tool_calls);
    CHECK(s.text("lookup"));
    s.control(s.ids.call_id);
    CHECK(s.text(R"(abcdef123{"x":0,)"));
    CHECK(!s.text(R"("x":1})"));
    CHECK(s.text(R"("k":1})"));
}

static void schema_syntax() {
    chonk::SpecialTokenIds ids;
    auto schema = std::make_shared<sparkcu::ToolKeySchema>(chonk::json::parse(
        R"({"type":"object","additionalProperties":false,"properties":{"rows":{}}})"));
    sparkcu::ToolKeyFilter filter(ids, std::make_shared<const Names>(), schema, true);
    CHECK(filter.accept(ids.tool_calls, true, {}));
    CHECK(filter.accept(1024, false, "show"));
    CHECK(filter.accept(ids.args, true, {}));
    CHECK(!filter.accept(1024, false, "   [1]"));
    CHECK(!filter.accept(1024, false, R"({"bad")"));
    CHECK(filter.accept(1024, false, R"({"rows":[{"a":1})"));
    CHECK(!filter.accept(1024, false, "}, "));
    CHECK(!filter.accept(ids.eos, true, {}));
    CHECK(!filter.accept(ids.tool_calls, true, {}));
    CHECK(!filter.accept(1024, false, R"(,{"x":0,"x":1})"));
    CHECK(filter.accept(1024, false, R"(,{"x":0}]})"));
    CHECK(filter.can_finish());
    CHECK(!filter.accept(1024, false, "{}"));
    CHECK(filter.accept(ids.eos, true, {}));
}

static void candidate_checks() {
    chonk::SpecialTokenIds ids;
    auto schema = std::make_shared<sparkcu::ToolKeySchema>(chonk::json::parse(
        R"({"type":"object","additionalProperties":false,"properties":{"rows":{}}})"));
    sparkcu::ToolKeyFilter filter(ids, std::make_shared<const Names>(), schema, true);
    CHECK(filter.accept(ids.tool_calls, true, {}));
    CHECK(filter.accept(1024, false, "show"));
    CHECK(filter.accept(ids.args, true, {}));
    const auto probe = [&](std::string_view bytes) {
        const bool complete = filter.can_finish();
        auto copy = filter;
        const bool expected = copy.accept(1024, false, bytes);
        for (int i = 0; i < 2; ++i) {
            CHECK(filter.allows(1024, false, bytes) == expected);
            CHECK(filter.can_finish() == complete);
        }
        return expected;
    };
    CHECK(probe(R"({"rows":[]})"));
    CHECK(!probe("[]"));
    CHECK(!probe(R"({"other":[])"));
    CHECK(filter.accept(1024, false, R"({"rows":[{"ä":0,")"));
    CHECK(filter.accept(1024, false, "\xC3"));
    CHECK(!probe("\xA4\":1}]}"));
    CHECK(probe("\xA5\":1}]}"));
    CHECK(!filter.allows(ids.eos, true, {}));
    CHECK(filter.accept(1024, false, "\xA5\":1"));
    CHECK(!probe(R"(,"ä":2}]})"));
    CHECK(!probe(R"(,"å":2}]})"));
    CHECK(probe(R"(},{"ä":2}]})"));
    CHECK(probe("}]}"));
    CHECK(filter.accept(1024, false, "}]}"));
    CHECK(filter.allows(ids.tool_calls, true, {}));
    CHECK(filter.can_finish());
}

static void single_call() {
    chonk::SpecialTokenIds ids;
    auto prefix = std::make_shared<const std::vector<int32_t>>(
        std::vector<int32_t>{ids.tool_calls, 3002, ids.args});
    sparkcu::ToolEnvelope envelope;
    int32_t token = ids.think, changes = 0;
    envelope.start(token, ids, prefix, false);
    CHECK(token == ids.think);
    token = 3123;
    CHECK(!envelope.apply(token, ids, false, changes) && token == 3123);
    token = ids.think_end;
    CHECK(!envelope.apply(token, ids, false, changes) && token == ids.think_end);
    token = 3005;
    CHECK(envelope.apply(token, ids, false, changes) && token == ids.tool_calls);
    token = 3002;
    CHECK(!envelope.apply(token, ids, false, changes) && token == 3002);
    token = ids.args;
    CHECK(!envelope.apply(token, ids, false, changes));
    token = 3123;
    CHECK(!envelope.apply(token, ids, false, changes) && token == 3123);
    token = ids.tool_calls;
    CHECK(envelope.apply(token, ids, true, changes) && token == ids.eos && changes == 2);
    token = 3123;
    envelope.start(token, ids, prefix, false);
    CHECK(token == ids.tool_calls);
    token = 3002;
    CHECK(!envelope.apply(token, ids, false, changes) && changes == 3);
    token = 3123;
    envelope.start(token, ids, {}, false);
    CHECK(token == 3123);
    CHECK(!envelope.apply(token, ids, true, changes) && token == 3123);
    for (bool preopened : {false, true}) {
        changes = 0;
        token = preopened ? ids.eos : ids.think;
        envelope.start(token, ids, prefix, preopened);
        if (!preopened) {
            CHECK(token == ids.think);
            token = ids.eos;
            CHECK(envelope.apply(token, ids, false, changes));
        }
        CHECK(token == ids.think_end);
        for (auto part : *prefix) {
            token = part;
            CHECK(!envelope.apply(token, ids, false, changes));
        }
        CHECK(changes == 1);
        token = ids.eos;
        CHECK(!envelope.apply(token, ids, true, changes) && token == ids.eos);
    }
    token = ids.eos;
    envelope.start(token, ids, {}, true);
    CHECK(token == ids.eos);
}

int main() {
    candidate_checks();
    single_call();
    schema_syntax();
    tool_boundaries();
    closed_names();
    utf8_rollback();
    implicit_args();
    std::puts("Tool key filter checks passed");
}
