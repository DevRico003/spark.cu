#include "../src/tool_key_schema.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

#define CHECK(test) do { \
    if (!(test)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #test); \
        std::exit(1); \
    } \
} while (false)

using chonk::json::parse;
using sparkcu::ToolKeySchema;
using Names = std::set<std::string>;

static void nested_property_sets() {
    const ToolKeySchema schema(parse(R"({
        "$defs": {
            "Line": {
                "type":"object", "additionalProperties":false,
                "properties":{
                    "name":{"type":"string"},
                    "options":{"anyOf":[{"$ref":"#/$defs/Options"},{"type":"null"}]}
                }
            },
            "Options":{
                "type":"object", "additionalProperties":false,
                "properties":{"size":{"type":"integer"},"t\u00f6ne":{"type":"string"}}
            }
        },
        "type":"object", "additionalProperties":false,
        "properties":{
            "groups":{"type":"array","items":{"type":"array","items":{"$ref":"#/$defs/Line"}}},
            "fallback":{"anyOf":[{"type":"null"},{"$ref":"#/$defs/Options"}]},
            "tags":{"type":"object","additionalProperties":{"type":"string"}},
            "empty":{"type":"object","additionalProperties":false}
        }
    })"));
    const int root = schema.root();
    CHECK(schema.names(root) && *schema.names(root) == Names({"groups","fallback","tags","empty"}));
    const int groups = schema.member(root, "groups");
    CHECK(!schema.names(groups));
    const int line = schema.item(schema.item(groups));
    CHECK(schema.names(line) && *schema.names(line) == Names({"name","options"}));
    CHECK(!schema.names(line)->count("size"));
    const int options = schema.member(line, "options");
    CHECK(options == schema.member(root, "fallback"));
    CHECK(schema.names(options) && *schema.names(options) == Names({"size","töne"}));
    CHECK(schema.member(root, "tags") == -1);
    CHECK(schema.member(root, "missing") == -1);
    const auto* empty = schema.names(schema.member(root, "empty"));
    CHECK(empty && empty->empty());
    CHECK(schema.item(root) == -1);
    for (int id : {-1, 99999}) {
        CHECK(schema.member(id, "options") == -1);
        CHECK(schema.item(id) == -1);
        CHECK(!schema.names(id));
    }
}

static void unsupported_schemas() {
    for (const char* json : {
        R"(false)", R"(null)", R"({})",
        R"({"type":"object","properties":{"a":{}}})",
        R"({"type":"object","additionalProperties":true})",
        R"({"type":"object","additionalProperties":false,"properties":[]})",
        R"({"type":"object","additionalProperties":false,"patternProperties":{"x":{}}})",
        R"({"type":"array","prefixItems":[{}],"items":{"type":"object","additionalProperties":false}})",
        R"({"anyOf":[{"type":"object","additionalProperties":false},{"type":"object"}]})",
        R"({"$ref":"https://example.org/schema"})",
        R"({"$ref":"#/$defs/Missing","$defs":{}})",
        R"({"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}}})"
    }) {
        ToolKeySchema schema(parse(json));
        CHECK(schema.root() == -1);
    }
}

static void bounded_traversal() {
    std::string source = R"({"type":"object","additionalProperties":false})";
    for (int i = 0; i < 80; ++i) source = R"({"type":"array","items":)" + source + "}";
    CHECK(ToolKeySchema(parse(source)).root() == -1);

    source = R"({"type":"object","additionalProperties":false,"properties":{)";
    for (int i = 0; i < 17000; ++i) source += "\"" + std::to_string(i) + "\":{},";
    source += R"("last":{}}})";
    CHECK(ToolKeySchema(parse(source)).root() == -1);
}

int main() {
    nested_property_sets();
    unsupported_schemas();
    bounded_traversal();
    std::puts("Tool key schema checks passed");
}
