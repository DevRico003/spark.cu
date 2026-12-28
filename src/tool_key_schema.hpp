#pragma once

#include "json_min.hpp"

#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sparkcu {

// A negative node leaves the subtree unrestricted. The client still validates every value.
class ToolKeySchema {
    using Value = chonk::json::Value;
    using Names = std::set<std::string>;

    struct Node {
        bool object = false;
        Names names;
        std::unordered_map<std::string, int> members;
        int item = -1;
    };

    std::vector<Node> nodes_;
    int root_ = -1;

    struct Compiler {
        const Value* defs;
        std::vector<Node>& nodes;
        std::unordered_map<const Value*, int> seen;
        size_t remaining = 16384;

        int build(const Value* v, unsigned depth) {
            if (!v || !v->is_object() || depth >= 64 || !remaining) return -1;
            // Reuse shared definitions and stop reference cycles during compilation.
            auto entry = seen.emplace(v, -1);
            int& id = entry.first->second;
            if (!entry.second) return id;
            --remaining;
            if (v->has("$id") || v->has("oneOf") || v->has("allOf") ||
                v->has("if") || v->has("patternProperties")) return -1;

            if (const auto* ref = v->get("$ref")) {
                if (!defs || !ref->is_string() || v->has("anyOf")) return -1;
                const auto& path = ref->s_val;
                if (path.compare(0, 8, "#/$defs/") != 0 ||
                    path.find_first_of("/~%#", 8) != std::string::npos) return -1;
                return id = build(defs->get(path.substr(8)), depth + 1);
            }
            if (const auto* choices = v->get("anyOf")) {
                if (!choices->is_array() || choices->a_val.size() != 2) return -1;
                for (int i = 0; i < 2; ++i) {
                    const auto* type = choices->a_val[i].get("type");
                    if (type && type->is_string() && type->s_val == "null")
                        return id = build(&choices->a_val[1 - i], depth + 1);
                }
                return -1;
            }

            const auto* type = v->get("type");
            if (!type || !type->is_string()) return -1;
            Node node;
            if (type->s_val == "object") {
                const auto* extra = v->get("additionalProperties");
                if (!extra || !extra->is_bool() || extra->b_val) return -1;
                node.object = true;
                if (const auto* props = v->get("properties")) {
                    if (!props->is_object() || props->o_val.size() > remaining) return -1;
                    // Never truncate a vocabulary when the compilation budget runs out.
                    remaining -= props->o_val.size();
                    for (const auto& member : props->o_val) {
                        node.names.insert(member.first);
                        const int child = build(&member.second, depth + 1);
                        if (child >= 0) node.members.emplace(member.first, child);
                    }
                }
            } else if (type->s_val == "array" && !v->has("prefixItems")) {
                node.item = build(v->get("items"), depth + 1);
                if (node.item < 0) return -1;
            } else {
                return -1;
            }
            id = static_cast<int>(nodes.size());
            nodes.push_back(std::move(node));
            return id;
        }
    };

    const Node* get(int id) const {
        return id >= 0 && static_cast<size_t>(id) < nodes_.size() ? &nodes_[id] : nullptr;
    }

public:
    explicit ToolKeySchema(const Value& schema) {
        Compiler compiler{schema.get("$defs"), nodes_, {}};
        root_ = compiler.build(&schema, 0);
    }

    int root() const { return root_; }

    int member(int object_node, const std::string& decoded_name) const {
        const auto* node = get(object_node);
        if (!node) return -1;
        const auto child = node->members.find(decoded_name);
        return child == node->members.end() ? -1 : child->second;
    }

    int item(int array_node) const {
        const auto* node = get(array_node);
        return node ? node->item : -1;
    }

    const Names* names(int object_node) const {
        const auto* node = get(object_node);
        return node && node->object ? &node->names : nullptr;
    }
};

} // namespace sparkcu
