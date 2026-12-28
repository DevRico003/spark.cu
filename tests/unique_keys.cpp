#include "../src/unique_keys.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <string_view>

using sparkcu::UniqueKeys;

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #test); \
        std::exit(1); \
    } \
} while (false)

static void split_everywhere(std::string_view input, bool valid,
                             const std::set<std::string>* names = nullptr) {
    for (std::size_t n = 1; n <= input.size(); ++n) {
        UniqueKeys guard;
        guard.restrict_names(names);
        bool accepted = true;
        for (std::size_t i = 0; i < input.size(); i += n) {
            const auto part = input.substr(i, n);
            const bool preview = guard.allows(part);
            CHECK(guard.allows(part) == preview);
            CHECK(guard.append(part) == preview);
            if (!preview) {
                CHECK(!guard.allows(part));
                accepted = false;
                break;
            }
        }
        CHECK(accepted == valid);
    }
}

int main() {
    split_everywhere(R"({"rows":[{"value":1},{"value":2}],"value":{"value":"value"}})", true);
    split_everywhere(R"({"rows":[{"value":1},{"value":2,"value":3}]})", false);
    split_everywhere(R"(["name","name",{"name":[{"name":true}],"name":null}])", false);
    split_everywhere(R"({"":0,"a":0,"aa":0,"A":0,"ä":0,"a\u0308":1})", true);
    split_everywhere(R"({"":0,"":null})", false);
    split_everywhere(R"({"a":1,"b":{"c":[],"d":{"e":[]}},"a":0})", false);
    split_everywhere(R"({"a":1,"b":{},"c":[{"a":2},{"a":3}],"d":4})", true);
    split_everywhere(R"({"a": ",\"a\":1 [} {\\ \"", "b": ["\"", ",", "a", "a"]})", true);
    split_everywhere("{ \n\t\"x\" :null,\r\n \"x\" \t : 2}", false);
    split_everywhere(R"({"value":true,"\u0076a\u006cue":false})", false);
    split_everywhere(R"({"value":true,"\\u0076alue":false})", true);
    split_everywhere(R"({"a/b":0,"a\/b":1})", false);
    split_everywhere(R"({"a\"\\\b\f\n\r\t":0,"a\u0022\u005c\u0008\u000c\u000A\u000D\u0009":0})", false);
    split_everywhere(R"({"x\u0000y":0,"x":1})", true);
    split_everywhere(R"({"Ö€中":0,"\u00D6\u20ac\u4e2d":0})", false);
    split_everywhere(R"({"🚀":0,"\uD83D\uDe80":1})", false);
    split_everywhere(R"({"\ud800\ud800\udc00":0,"\uD800𐀀":1})", false);
    split_everywhere(R"({"x":0,"y":1}{"x":0,"y":1})", true);

    UniqueKeys guard;
    CHECK(guard.append(R"({"k":1,"k)"));
    CHECK(!guard.allows("\""));
    CHECK(!guard.append(R"(":2,"other":3})"));
    CHECK(guard.append(R"(2":"v","other":3})"));
    guard.reset();
    CHECK(guard.append(R"({"a":{"b":1)"));
    CHECK(!guard.append(R"(,"c":{},"d":[1,2]},"a":0)"));
    CHECK(!guard.append(R"(,"b")"));
    CHECK(guard.append(R"(,"c":{},"d":[1,2]},"z":0})"));
    guard.reset();
    CHECK(guard.append(R"({"x":1,)"));
    CHECK(!guard.append(R"("y":{},"z":[{"x":5}],"y":6)"));
    CHECK(guard.append(R"("y":true,"z":false})"));

    const std::set<std::string> names{"value", "value2", "values", "a", "ä", "👋"};
    split_everywhere(R"({"value":1,"value2":"unknown","values":[{"value":0}]})", true, &names);
    split_everywhere(R"({"value":1,"va\u006cue":2})", false, &names);
    split_everywhere(R"({"a":0,"\u00E4":0,"\ud83d\udc4b":true})", true, &names);
    split_everywhere(R"({"ä":0,"👋":0,"a":0})", true, &names);
    split_everywhere(R"({"\u0078":false})", false, &names);
    split_everywhere(R"({"a":1,"z":true})", false, &names);
    guard.reset();
    guard.restrict_names(&names);
    CHECK(guard.append(R"({"value":1,"value)"));
    CHECK(!guard.append("\""));
    CHECK(!guard.append("x"));
    CHECK(guard.append(R"(2":1,"values":1,")"));
    CHECK(!guard.allows("v"));
    CHECK(!guard.append("value"));
    CHECK(guard.append(R"(a":1})"));
    guard.reset();
    CHECK(!guard.append(R"({"unknown)"));
    CHECK(guard.append(R"({"a":1,"v)"));
    CHECK(!guard.append("Z"));
    CHECK(guard.append(R"(alue":"anything"})"));
    guard.reset();
    CHECK(guard.append(R"({"a":1, )"));
    for (auto bad : {"}", "]", "0", "nil", ",", ":", "{"}) CHECK(!guard.append(bad));
    CHECK(!guard.append(R"("\u0061)"));
    CHECK(!guard.append(R"("\u000q)"));
    CHECK(!guard.append(R"("\x)"));
    CHECK(!guard.append(R"("ü)"));
    CHECK(!guard.append(R"("ä"=)"));
    CHECK(guard.append(R"("\u00e4":2})"));
    const std::set<std::string> single{"only"};
    guard.reset();
    guard.restrict_names(&single);
    CHECK(guard.append(R"({"only":1)"));
    CHECK(!guard.append(","));
    CHECK(guard.append("}"));
    guard.restrict_names(nullptr);
    guard.reset();
    CHECK(guard.append(R"({"unknown":1})"));
    sparkcu::ToolKeySchema schema(chonk::json::parse(R"({
        "type":"object","additionalProperties":false,"properties":{
          "items":{"type":"array","items":{"$ref":"#/$defs/Row"}},
          "other":{"type":"object"}
        },
        "$defs":{"Row":{"type":"object","additionalProperties":false,"properties":{
          "id":{},"ids":{},"label":{},"detail":{"type":"object",
          "additionalProperties":false,"properties":{"label_quote":{}}}
        }}}
    })"));
    guard.reset();
    guard.restrict_schema(&schema);
    CHECK(guard.append(R"({"items":[{"label":"x",")"));
    CHECK(!guard.append("label_quot"));
    CHECK(!guard.append(R"(detail":{"label_quote":1},"detail":)"));
    CHECK(guard.append(R"(detail":{"label_quot)"));
    CHECK(guard.forced_byte() == 'e');
    CHECK(guard.append("e"));
    CHECK(guard.forced_byte() == '"');
    CHECK(guard.append("\""));
    CHECK(guard.forced_byte() == ':');
    CHECK(guard.append(R"(:"text"},"id)"));
    CHECK(guard.forced_byte() == 0);
    CHECK(guard.append(R"(":1,"id)"));
    CHECK(guard.forced_byte() == 's');
    CHECK(guard.append(R"(s":[]},{"id":1}],"other":{"arbitrary":1)"));
    CHECK(!guard.append(R"(,"arbitrary":2)"));
    CHECK(guard.append("}}"));
    std::puts("Unique key checks passed");
}
