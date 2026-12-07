// Correlated Value Propagation (CVP).
//
// The pass walks the dominator tree of every function definition and pushes
// facts along control-flow edges whose entry block is *exclusively* entered
// from the dominating branch header. A fact proven on such an edge is immutable
// for the whole dominated subtree of the entry block, because every path that
// reaches the subtree must have taken that edge.
//
// Three fact kinds are tracked:
//   * boolean truth facts (`cond == true/false`), optionally decomposed through
//     `and`/`or`/`not` chains on scalar booleans,
//   * integer interval facts for scalar `int8/16/32/64` and `uint8/16/32/64`
//     values (the signed and unsigned domains are kept separate so that a
//     `uint64_t` value can never overflow the signed representation),
//   * relational facts (`lhs <op> rhs`) for scalar integer comparisons, which is
//     what turns `if (p.x < w & p.y < h) { if (p.x < w) ... }` into a constant
//     even when `w` is a runtime kernel argument rather than a constant.
//
// Floating-point equality is deliberately never propagated: `+0.0` compares
// equal to `-0.0`, and replacing one with the other changes `rcp`/`copysign`.

#include <luisa/xir/passes/cvp.h>

#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/user.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include <cstring>
#include <limits>

namespace luisa::compute::xir {

namespace detail {

namespace cvp_detail {

// ---------------------------------------------------------------------------
// scalar integer domain description
// ---------------------------------------------------------------------------

struct IntTypeInfo {
    bool is_unsigned{false};
    uint32_t bit_width{0u};
    int64_t s_min{0};
    int64_t s_max{0};
    uint64_t u_min{0u};
    uint64_t u_max{0u};
};

[[nodiscard]] static bool int_type_info(const Type *type, IntTypeInfo &info) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    if (type->is_int8()) {
        info.is_unsigned = false;
        info.bit_width = 8u;
        info.s_min = -128;
        info.s_max = 127;
        info.u_min = 0u;
        info.u_max = 255u;
        return true;
    }
    if (type->is_uint8()) {
        info.is_unsigned = true;
        info.bit_width = 8u;
        info.s_min = 0;
        info.s_max = 255;
        info.u_min = 0u;
        info.u_max = 255u;
        return true;
    }
    if (type->is_int16()) {
        info.is_unsigned = false;
        info.bit_width = 16u;
        info.s_min = -32768;
        info.s_max = 32767;
        info.u_min = 0u;
        info.u_max = 65535u;
        return true;
    }
    if (type->is_uint16()) {
        info.is_unsigned = true;
        info.bit_width = 16u;
        info.s_min = 0;
        info.s_max = 65535;
        info.u_min = 0u;
        info.u_max = 65535u;
        return true;
    }
    if (type->is_int32()) {
        info.is_unsigned = false;
        info.bit_width = 32u;
        info.s_min = std::numeric_limits<int32_t>::min();
        info.s_max = std::numeric_limits<int32_t>::max();
        info.u_min = 0u;
        info.u_max = std::numeric_limits<uint32_t>::max();
        return true;
    }
    if (type->is_uint32()) {
        info.is_unsigned = true;
        info.bit_width = 32u;
        info.s_min = 0;
        info.s_max = std::numeric_limits<uint32_t>::max();
        info.u_min = 0u;
        info.u_max = std::numeric_limits<uint32_t>::max();
        return true;
    }
    if (type->is_int64()) {
        info.is_unsigned = false;
        info.bit_width = 64u;
        info.s_min = std::numeric_limits<int64_t>::min();
        info.s_max = std::numeric_limits<int64_t>::max();
        info.u_min = 0u;
        info.u_max = std::numeric_limits<uint64_t>::max();
        return true;
    }
    if (type->is_uint64()) {
        info.is_unsigned = true;
        info.bit_width = 64u;
        info.s_min = 0;
        info.s_max = std::numeric_limits<int64_t>::max();
        info.u_min = 0u;
        info.u_max = std::numeric_limits<uint64_t>::max();
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// integer interval in the *value type's* own domain
// ---------------------------------------------------------------------------

struct Range {
    bool is_unsigned{false};
    int64_t s_lo{0};
    int64_t s_hi{0};
    uint64_t u_lo{0u};
    uint64_t u_hi{0u};
};

[[nodiscard]] static Range full_range(const IntTypeInfo &info) noexcept {
    Range range;
    range.is_unsigned = info.is_unsigned;
    if (info.is_unsigned) {
        range.u_lo = info.u_min;
        range.u_hi = info.u_max;
    } else {
        range.s_lo = info.s_min;
        range.s_hi = info.s_max;
    }
    return range;
}

[[nodiscard]] static Range point_range(bool is_unsigned, int64_t s_value, uint64_t u_value) noexcept {
    Range range;
    range.is_unsigned = is_unsigned;
    if (is_unsigned) {
        range.u_lo = u_value;
        range.u_hi = u_value;
    } else {
        range.s_lo = s_value;
        range.s_hi = s_value;
    }
    return range;
}

// Returns false when the intersection is empty or the two ranges live in
// different domains. The caller must then simply keep the previous fact: an
// empty intersection means the current path cannot be taken, so *any* superset
// (including the un-narrowed interval) remains a sound over-approximation.
[[nodiscard]] static bool range_intersect(Range &dst, const Range &src) noexcept {
    if (dst.is_unsigned != src.is_unsigned) { return false; }
    if (dst.is_unsigned) {
        auto lo = dst.u_lo > src.u_lo ? dst.u_lo : src.u_lo;
        auto hi = dst.u_hi < src.u_hi ? dst.u_hi : src.u_hi;
        if (lo > hi) { return false; }
        dst.u_lo = lo;
        dst.u_hi = hi;
        return true;
    }
    auto lo = dst.s_lo > src.s_lo ? dst.s_lo : src.s_lo;
    auto hi = dst.s_hi < src.s_hi ? dst.s_hi : src.s_hi;
    if (lo > hi) { return false; }
    dst.s_lo = lo;
    dst.s_hi = hi;
    return true;
}

[[nodiscard]] static bool range_is_point(const Range &range) noexcept {
    return range.is_unsigned ? range.u_lo == range.u_hi : range.s_lo == range.s_hi;
}

// ---------------------------------------------------------------------------
// comparison helpers
// ---------------------------------------------------------------------------

[[nodiscard]] static bool is_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL: return true;
        default: return false;
    }
}

// `a <op> b` -> `b <flipped> a`
[[nodiscard]] static ArithmeticOp flip_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS_EQUAL;
        default: return op;
    }
}

// logical negation of a comparison
[[nodiscard]] static ArithmeticOp negate_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_EQUAL: return ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL: return ArithmeticOp::BINARY_EQUAL;
        default: return op;
    }
}

// Tri-state implication: does `fact` prove `query`?
//   1  -> `query` is always true
//   0  -> `query` is always false
//  -1  -> nothing proven
[[nodiscard]] static int imply_comparison(ArithmeticOp fact, ArithmeticOp query) noexcept {
    if (fact == query) { return 1; }
    switch (fact) {
        case ArithmeticOp::BINARY_LESS:
            switch (query) {
                case ArithmeticOp::BINARY_LESS_EQUAL:
                case ArithmeticOp::BINARY_NOT_EQUAL: return 1;
                case ArithmeticOp::BINARY_GREATER:
                case ArithmeticOp::BINARY_GREATER_EQUAL:
                case ArithmeticOp::BINARY_EQUAL: return 0;
                default: return -1;
            }
        case ArithmeticOp::BINARY_LESS_EQUAL:
            return query == ArithmeticOp::BINARY_GREATER ? 0 : -1;
        case ArithmeticOp::BINARY_GREATER:
            switch (query) {
                case ArithmeticOp::BINARY_GREATER_EQUAL:
                case ArithmeticOp::BINARY_NOT_EQUAL: return 1;
                case ArithmeticOp::BINARY_LESS:
                case ArithmeticOp::BINARY_LESS_EQUAL:
                case ArithmeticOp::BINARY_EQUAL: return 0;
                default: return -1;
            }
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            return query == ArithmeticOp::BINARY_LESS ? 0 : -1;
        case ArithmeticOp::BINARY_EQUAL:
            switch (query) {
                case ArithmeticOp::BINARY_LESS_EQUAL:
                case ArithmeticOp::BINARY_GREATER_EQUAL: return 1;
                case ArithmeticOp::BINARY_LESS:
                case ArithmeticOp::BINARY_GREATER:
                case ArithmeticOp::BINARY_NOT_EQUAL: return 0;
                default: return -1;
            }
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return query == ArithmeticOp::BINARY_EQUAL ? 0 : -1;
        default: return -1;
    }
}

// Narrow `[lo, hi]` with the fact `value <op> c`. Returns false when the fact is
// unsatisfiable within the type's own range (caller discards the fact).
template<typename T>
[[nodiscard]] static bool narrow_interval(
    T &lo, T &hi, ArithmeticOp op, T c, T type_min, T type_max) noexcept {
    if (lo > hi) { return false; }
    switch (op) {
        case ArithmeticOp::BINARY_LESS: {
            // v < type_min is unsatisfiable; otherwise v <= c - 1 (no underflow
            // because c > type_min is checked first).
            if (c <= type_min) { return false; }
            auto upper = static_cast<T>(c - T{1});
            if (upper < hi) { hi = upper; }
            break;
        }
        case ArithmeticOp::BINARY_LESS_EQUAL: {
            if (c < hi) { hi = c; }
            break;
        }
        case ArithmeticOp::BINARY_GREATER: {
            if (c >= type_max) { return false; }
            auto lower = static_cast<T>(c + T{1});
            if (lower > lo) { lo = lower; }
            break;
        }
        case ArithmeticOp::BINARY_GREATER_EQUAL: {
            if (c > lo) { lo = c; }
            break;
        }
        case ArithmeticOp::BINARY_EQUAL: {
            if (c > lo) { lo = c; }
            if (c < hi) { hi = c; }
            break;
        }
        case ArithmeticOp::BINARY_NOT_EQUAL: {
            if (c == lo && c == hi) { return false; }
            if (c == lo) {
                lo = static_cast<T>(c + T{1});
            } else if (c == hi) {
                hi = static_cast<T>(c - T{1});
            }
            // An interior hole cannot be represented by an interval; keeping the
            // over-approximation is sound.
            break;
        }
        default: break;
    }
    return lo <= hi;
}

[[nodiscard]] static bool narrow_range_by_constant(
    Range &range, ArithmeticOp op, const IntTypeInfo &info,
    int64_t s_value, uint64_t u_value) noexcept {
    if (range.is_unsigned) {
        return narrow_interval(range.u_lo, range.u_hi, op, u_value, info.u_min, info.u_max);
    }
    return narrow_interval(range.s_lo, range.s_hi, op, s_value, info.s_min, info.s_max);
}

// ---------------------------------------------------------------------------
// constant decoding / creation
// ---------------------------------------------------------------------------

[[nodiscard]] static bool read_int_constant(
    const Constant *constant, int64_t &s_value, uint64_t &u_value) noexcept {
    if (constant == nullptr) { return false; }
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    auto *data = constant->data();
    if (type->is_int8()) {
        int8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        s_value = v;
        u_value = static_cast<uint64_t>(static_cast<uint8_t>(v));
        return true;
    }
    if (type->is_uint8()) {
        uint8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        u_value = v;
        s_value = static_cast<int64_t>(v);
        return true;
    }
    if (type->is_int16()) {
        int16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        s_value = v;
        u_value = static_cast<uint64_t>(static_cast<uint16_t>(v));
        return true;
    }
    if (type->is_uint16()) {
        uint16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        u_value = v;
        s_value = static_cast<int64_t>(v);
        return true;
    }
    if (type->is_int32()) {
        int32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        s_value = v;
        u_value = static_cast<uint64_t>(static_cast<uint32_t>(v));
        return true;
    }
    if (type->is_uint32()) {
        uint32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        u_value = v;
        s_value = static_cast<int64_t>(v);
        return true;
    }
    if (type->is_int64()) {
        int64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        s_value = v;
        u_value = static_cast<uint64_t>(v);
        return true;
    }
    if (type->is_uint64()) {
        uint64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        u_value = v;
        s_value = 0;
        return true;
    }
    return false;
}

[[nodiscard]] static Constant *create_int_constant(
    Module *module, const Type *type, bool is_unsigned,
    int64_t s_value, uint64_t u_value) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    std::byte buffer[sizeof(uint64_t)] = {};
    if (type->is_int8()) {
        auto v = static_cast<int8_t>(s_value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_uint8()) {
        auto v = static_cast<uint8_t>(u_value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_int16()) {
        auto v = static_cast<int16_t>(s_value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_uint16()) {
        auto v = static_cast<uint16_t>(u_value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_int32()) {
        auto v = static_cast<int32_t>(s_value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_uint32()) {
        auto v = static_cast<uint32_t>(u_value);
        std::memcpy(buffer, &v, sizeof(v));
    } else if (type->is_int64()) {
        std::memcpy(buffer, &s_value, sizeof(s_value));
    } else if (type->is_uint64()) {
        std::memcpy(buffer, &u_value, sizeof(u_value));
    } else {
        (void)is_unsigned;
        return nullptr;
    }
    return module->create_constant(type, buffer);
}

[[nodiscard]] static Constant *create_bool_constant(Module *module, bool value) noexcept {
    if (module == nullptr) { return nullptr; }
    return module->create_constant(Type::of<bool>(), &value);
}

// ---------------------------------------------------------------------------
// scoped fact state
// ---------------------------------------------------------------------------

class FactState {

public:
    struct Entry {
        bool is_bool{true};
        bool bool_value{false};
        Range range{};
        BasicBlock *scope{nullptr};
    };

    struct Relation {
        Value *lhs{nullptr};
        ArithmeticOp op{ArithmeticOp::BINARY_EQUAL};
        Value *rhs{nullptr};
        BasicBlock *scope{nullptr};
    };

private:
    struct UndoRecord {
        Value *value{nullptr};
        bool existed{false};
        Entry previous{};
    };

    struct Mark {
        size_t undo_count{0u};
        size_t relation_count{0u};
    };

    luisa::unordered_map<Value *, Entry> _entries;
    luisa::vector<UndoRecord> _undo;
    luisa::vector<Mark> _marks;

public:
    luisa::vector<Relation> relations;

    void begin_scope() noexcept {
        _marks.push_back(Mark{_undo.size(), relations.size()});
    }

    void rollback_scope() noexcept {
        if (_marks.empty()) { return; }
        auto mark = _marks.back();
        _marks.pop_back();
        while (relations.size() > mark.relation_count) { relations.pop_back(); }
        while (_undo.size() > mark.undo_count) {
            auto record = _undo.back();
            _undo.pop_back();
            if (record.existed) {
                _entries.insert_or_assign(record.value, record.previous);
            } else {
                _entries.erase(record.value);
            }
        }
    }

    void record_bool(Value *value, bool truth, BasicBlock *scope) noexcept {
        if (value == nullptr) { return; }
        auto iter = _entries.find(value);
        if (iter != _entries.end() && iter->second.is_bool &&
            iter->second.bool_value == truth && iter->second.scope == scope) {
            return;
        }
        UndoRecord record;
        record.value = value;
        record.existed = iter != _entries.end();
        if (record.existed) { record.previous = iter->second; }
        _undo.push_back(record);
        Entry entry;
        entry.is_bool = true;
        entry.bool_value = truth;
        entry.scope = scope;
        _entries.insert_or_assign(value, entry);
    }

    void record_range(Value *value, Range range, BasicBlock *scope) noexcept {
        if (value == nullptr) { return; }
        auto iter = _entries.find(value);
        if (iter != _entries.end()) {
            if (iter->second.is_bool) { return; }
            if (!range_intersect(range, iter->second.range)) {
                // Unsatisfiable narrowing: keep the existing over-approximation.
                return;
            }
        }
        UndoRecord record;
        record.value = value;
        record.existed = iter != _entries.end();
        if (record.existed) { record.previous = iter->second; }
        _undo.push_back(record);
        Entry entry;
        entry.is_bool = false;
        entry.range = range;
        entry.scope = scope;
        _entries.insert_or_assign(value, entry);
    }

    void record_relation(Value *lhs, ArithmeticOp op, Value *rhs, BasicBlock *scope) noexcept {
        if (lhs == nullptr || rhs == nullptr || lhs == rhs || scope == nullptr) { return; }
        // Relational queries are a linear scan, so the fact set is bounded.
        if (relations.size() >= 256u) { return; }
        for (auto &&relation : relations) {
            if (relation.lhs == lhs && relation.op == op &&
                relation.rhs == rhs && relation.scope == scope) {
                return;
            }
        }
        relations.push_back(Relation{lhs, op, rhs, scope});
    }

    [[nodiscard]] const Entry *bool_entry(Value *value) const noexcept {
        if (value == nullptr) { return nullptr; }
        auto iter = _entries.find(value);
        if (iter == _entries.end() || !iter->second.is_bool) { return nullptr; }
        return &iter->second;
    }

    [[nodiscard]] const Entry *range_entry(Value *value) const noexcept {
        if (value == nullptr) { return nullptr; }
        auto iter = _entries.find(value);
        if (iter == _entries.end() || iter->second.is_bool) { return nullptr; }
        return &iter->second;
    }
};

// ---------------------------------------------------------------------------
// edge exclusivity
// ---------------------------------------------------------------------------

// A block-dominance query alone is not an edge-dominance proof: every block
// dominates itself, including a merge block that is also selected as one arm,
// and a sibling arm may cross-enter the selected arm. A fact is valid
// throughout `target`'s dominated subtree only when `header -> target` is its
// sole external entry. Predecessors dominated by `target` are internal
// back-edges and therefore preserve the immutable SSA fact.
[[nodiscard]] static bool condition_edge_is_exclusive_entry(
    BasicBlock *header, BasicBlock *target, BasicBlock *merge_or_null,
    const DomTree &dom_tree) noexcept {
    if (header == nullptr || target == nullptr) { return false; }
    if (target == header || target == merge_or_null) { return false; }
    if (!dom_tree.contains(target)) { return false; }
    auto exclusive = true;
    target->traverse_predecessors(
        false, [&](BasicBlock *predecessor) noexcept {
            if (predecessor != header &&
                (!dom_tree.contains(predecessor) ||
                 !dom_tree.dominates(target, predecessor))) {
                exclusive = false;
            }
        });
    return exclusive;
}

// ---------------------------------------------------------------------------
// dominator-tree scoped walker
// ---------------------------------------------------------------------------

class CVPWalker {

private:
    Module *_module{nullptr};
    FunctionDefinition *_def{nullptr};
    const DomTree *_dom_tree{nullptr};
    FactState _facts;
    CVPInfo *_info{nullptr};
    luisa::unordered_map<Instruction *, bool> _erased;
    luisa::vector<Instruction *> _deferred_erasure;

private:
    // --- replacement helpers ------------------------------------------------

    [[nodiscard]] Constant *replacement_for(Value *value, BasicBlock *origin) const noexcept {
        if (value == nullptr) { return nullptr; }
        auto *type = value->type();
        if (type == nullptr) { return nullptr; }
        if (auto *entry = _facts.bool_entry(value); entry != nullptr && type->is_bool()) {
            if (origin != nullptr && !_dom_tree->dominates(entry->scope, origin)) {
                return nullptr;
            }
            return create_bool_constant(_module, entry->bool_value);
        }
        if (auto *entry = _facts.range_entry(value); entry != nullptr) {
            if (!range_is_point(entry->range)) { return nullptr; }
            if (origin != nullptr && !_dom_tree->dominates(entry->scope, origin)) {
                return nullptr;
            }
            return create_int_constant(
                _module, type, entry->range.is_unsigned,
                entry->range.s_lo, entry->range.u_lo);
        }
        return nullptr;
    }

    void rewrite_operands(Instruction *inst) noexcept {
        if (inst == nullptr || inst->operand_count() == 0u) { return; }
        auto *phi = inst->isa<PhiInst>() ? static_cast<PhiInst *>(inst) : nullptr;
        auto uses = inst->operand_uses();
        for (auto i = 0u; i < uses.size(); ++i) {
            auto *use = uses[i];
            if (use == nullptr) { continue; }
            auto *value = use->value();
            if (value == nullptr) { continue; }
            auto tag = value->derived_value_tag();
            // Constants (and every other global/anonymous value) are never
            // replaced: a fact about an SSA/argument value is only meaningful
            // for values that carry a definition.
            if (tag != DerivedValueTag::INSTRUCTION &&
                tag != DerivedValueTag::ARGUMENT) {
                continue;
            }
            // A Phi evaluates its incoming value on the *predecessor* edge, not
            // inside the Phi's block, so the fact must also hold at the end of
            // the incoming block.
            BasicBlock *origin = nullptr;
            if (phi != nullptr) {
                if (i >= phi->incoming_count()) { continue; }
                origin = phi->incoming(i).block;
                if (origin == nullptr) { continue; }
            }
            auto *replacement = replacement_for(value, origin);
            if (replacement == nullptr || replacement == value) { continue; }
            User::set_operand_use_value(use, replacement);
            _info->replaced_inst_count++;
        }
    }

    // --- range queries ------------------------------------------------------

    [[nodiscard]] bool known_range(const Value *value, Range &range) const noexcept {
        if (value == nullptr || value->type() == nullptr) { return false; }
        IntTypeInfo info;
        if (!int_type_info(value->type(), info)) { return false; }
        if (value->isa<Constant>()) {
            auto *constant = static_cast<const Constant *>(value);
            int64_t s_value = 0;
            uint64_t u_value = 0u;
            if (!read_int_constant(constant, s_value, u_value)) { return false; }
            range = point_range(info.is_unsigned, s_value, u_value);
            return true;
        }
        auto *entry = _facts.range_entry(const_cast<Value *>(value));
        if (entry == nullptr) { return false; }
        range = entry->range;
        return true;
    }

    [[nodiscard]] bool prove_by_intervals(
        Value *lhs, Value *rhs, ArithmeticOp op, const IntTypeInfo &info,
        bool &result) const noexcept {
        Range lhs_range;
        Range rhs_range;
        if (!known_range(lhs, lhs_range) || !known_range(rhs, rhs_range)) {
            return false;
        }
        if (lhs_range.is_unsigned != rhs_range.is_unsigned) { return false; }
        if (info.is_unsigned) {
            auto a_lo = lhs_range.u_lo;
            auto a_hi = lhs_range.u_hi;
            auto b_lo = rhs_range.u_lo;
            auto b_hi = rhs_range.u_hi;
            switch (op) {
                case ArithmeticOp::BINARY_LESS:
                    if (a_hi < b_lo) { result = true; return true; }
                    if (a_lo >= b_hi) { result = false; return true; }
                    return false;
                case ArithmeticOp::BINARY_LESS_EQUAL:
                    if (a_hi <= b_lo) { result = true; return true; }
                    if (a_lo > b_hi) { result = false; return true; }
                    return false;
                case ArithmeticOp::BINARY_GREATER:
                    if (a_lo > b_hi) { result = true; return true; }
                    if (a_hi <= b_lo) { result = false; return true; }
                    return false;
                case ArithmeticOp::BINARY_GREATER_EQUAL:
                    if (a_lo >= b_hi) { result = true; return true; }
                    if (a_hi < b_lo) { result = false; return true; }
                    return false;
                case ArithmeticOp::BINARY_EQUAL:
                    if (a_lo == a_hi && b_lo == b_hi) {
                        result = a_lo == b_lo;
                        return true;
                    }
                    if (a_hi < b_lo || b_hi < a_lo) { result = false; return true; }
                    return false;
                case ArithmeticOp::BINARY_NOT_EQUAL:
                    if (a_lo == a_hi && b_lo == b_hi) {
                        result = a_lo != b_lo;
                        return true;
                    }
                    if (a_hi < b_lo || b_hi < a_lo) { result = true; return true; }
                    return false;
                default: return false;
            }
        }
        auto a_lo = lhs_range.s_lo;
        auto a_hi = lhs_range.s_hi;
        auto b_lo = rhs_range.s_lo;
        auto b_hi = rhs_range.s_hi;
        switch (op) {
            case ArithmeticOp::BINARY_LESS:
                if (a_hi < b_lo) { result = true; return true; }
                if (a_lo >= b_hi) { result = false; return true; }
                return false;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                if (a_hi <= b_lo) { result = true; return true; }
                if (a_lo > b_hi) { result = false; return true; }
                return false;
            case ArithmeticOp::BINARY_GREATER:
                if (a_lo > b_hi) { result = true; return true; }
                if (a_hi <= b_lo) { result = false; return true; }
                return false;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                if (a_lo >= b_hi) { result = true; return true; }
                if (a_hi < b_lo) { result = false; return true; }
                return false;
            case ArithmeticOp::BINARY_EQUAL:
                if (a_lo == a_hi && b_lo == b_hi) {
                    result = a_lo == b_lo;
                    return true;
                }
                if (a_hi < b_lo || b_hi < a_lo) { result = false; return true; }
                return false;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                if (a_lo == a_hi && b_lo == b_hi) {
                    result = a_lo != b_lo;
                    return true;
                }
                if (a_hi < b_lo || b_hi < a_lo) { result = true; return true; }
                return false;
            default: return false;
        }
    }

    [[nodiscard]] bool prove_by_relations(
        Value *lhs, Value *rhs, ArithmeticOp op, bool &result) const noexcept {
        for (auto &&relation : _facts.relations) {
            ArithmeticOp query = op;
            if (relation.lhs == lhs && relation.rhs == rhs) {
                // same orientation
            } else if (relation.lhs == rhs && relation.rhs == lhs) {
                query = flip_comparison(op);
            } else {
                continue;
            }
            auto implied = imply_comparison(relation.op, query);
            if (implied == 1) {
                result = true;
                return true;
            }
            if (implied == 0) {
                result = false;
                return true;
            }
        }
        return false;
    }

    void fold_comparison(Instruction *inst) noexcept {
        if (inst == nullptr || !inst->isa<ArithmeticInst>()) { return; }
        // An annotated instruction has a unique metadata owner; replacing it
        // with a pooled constant would drop that owner.
        if (!inst->metadata_list().empty()) { return; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        auto op = arith->op();
        if (!is_comparison_op(op) || arith->operand_count() < 2u) { return; }
        auto *type = arith->type();
        if (type == nullptr || !type->is_bool()) { return; }
        auto *lhs = arith->operand(0u);
        auto *rhs = arith->operand(1u);
        if (lhs == nullptr || rhs == nullptr) { return; }
        auto *operand_type = lhs->type();
        if (operand_type == nullptr || operand_type != rhs->type()) { return; }
        IntTypeInfo info;
        if (!int_type_info(operand_type, info)) { return; }
        auto proven = false;
        auto value = false;
        if (prove_by_intervals(lhs, rhs, op, info, value)) {
            proven = true;
        } else if (prove_by_relations(lhs, rhs, op, value)) {
            proven = true;
        }
        if (!proven) { return; }
        auto *constant = create_bool_constant(_module, value);
        if (constant == nullptr) { return; }
        arith->replace_all_uses_with(constant);
        _info->replaced_inst_count++;
        if (arith->use_list().empty() && arith->metadata_list().empty()) {
            // Deferred: facts recorded by this walk keep raw `Value *` keys, so
            // freeing an instruction now could let a later allocation reuse the
            // address and alias a stale fact entry. The dead instruction is
            // peeled once the walk is complete.
            _erased.insert_or_assign(arith, true);
            _deferred_erasure.push_back(arith);
        }
    }

    // --- edge facts ---------------------------------------------------------

    void add_truth_facts(Value *value, bool truth, BasicBlock *scope, int depth) noexcept {
        if (value == nullptr || scope == nullptr || depth > 8) { return; }
        auto *type = value->type();
        if (type == nullptr || !type->is_scalar() || !type->is_bool()) { return; }
        ArithmeticInst *arith = nullptr;
        if (value->isa<Instruction>()) {
            auto *inst = static_cast<Instruction *>(value);
            if (inst->isa<ArithmeticInst>()) {
                arith = static_cast<ArithmeticInst *>(inst);
            }
        }
        _facts.record_bool(value, truth, scope);
        if (arith == nullptr) { return; }
        auto op = arith->op();
        auto count = arith->operand_count();
        // `BINARY_BIT_AND` / `BINARY_BIT_OR` are the XIR encoding of the scalar
        // boolean and/or operators as well; both are eager, so the implication
        // holds for either interpretation.
        if ((truth && op == ArithmeticOp::BINARY_BIT_AND) ||
            (!truth && op == ArithmeticOp::BINARY_BIT_OR)) {
            if (count != 2u) { return; }
            add_truth_facts(arith->operand(0u), truth, scope, depth + 1);
            add_truth_facts(arith->operand(1u), truth, scope, depth + 1);
            return;
        }
        if (op == ArithmeticOp::UNARY_BIT_NOT && count == 1u) {
            add_truth_facts(arith->operand(0u), !truth, scope, depth + 1);
            return;
        }
        if (!is_comparison_op(op) || count != 2u) { return; }
        auto *lhs = arith->operand(0u);
        auto *rhs = arith->operand(1u);
        if (lhs == nullptr || rhs == nullptr) { return; }
        auto *operand_type = lhs->type();
        if (operand_type == nullptr || operand_type != rhs->type()) { return; }
        IntTypeInfo info;
        // Integer-only: relational facts on floating-point operands are unsound
        // for `==` (+0/-0) and unhelpful for ordered comparisons (NaN).
        if (!int_type_info(operand_type, info)) { return; }
        auto effective = truth ? op : negate_comparison(op);
        _facts.record_relation(lhs, effective, rhs, scope);
        // Narrow the interval of the non-constant side.
        if (rhs->isa<Constant>()) {
            narrow_with_constant(lhs, effective, static_cast<Constant *>(rhs), info, scope);
        } else if (lhs->isa<Constant>()) {
            narrow_with_constant(rhs, flip_comparison(effective), static_cast<Constant *>(lhs), info, scope);
        }
    }

    void narrow_with_constant(
        Value *value, ArithmeticOp op, Constant *constant,
        const IntTypeInfo &info, BasicBlock *scope) noexcept {
        if (value == nullptr || constant == nullptr || value->isa<Constant>()) { return; }
        if (value->type() != constant->type()) { return; }
        int64_t s_value = 0;
        uint64_t u_value = 0u;
        if (!read_int_constant(constant, s_value, u_value)) { return; }
        Range range = full_range(info);
        if (auto *entry = _facts.range_entry(value); entry != nullptr) {
            range = entry->range;
        }
        if (!narrow_range_by_constant(range, op, info, s_value, u_value)) { return; }
        _facts.record_range(value, range, scope);
    }

    // Decode a raw switch case label in the selector's own integer domain.
    [[nodiscard]] static bool decode_case_value(
        const IntTypeInfo &info, uint64_t raw, int64_t &s_value, uint64_t &u_value) noexcept {
        if (info.bit_width == 0u || info.bit_width > 64u) { return false; }
        uint64_t mask = info.bit_width == 64u
                            ? ~uint64_t{0u}
                            : ((uint64_t{1u} << info.bit_width) - uint64_t{1u});
        auto bits = raw & mask;
        u_value = bits;
        if (info.is_unsigned) {
            s_value = 0;
        } else if (info.bit_width == 64u) {
            int64_t signed_bits = 0;
            std::memcpy(&signed_bits, &bits, sizeof(signed_bits));
            s_value = signed_bits;
        } else {
            auto sign_bit = uint64_t{1u} << (info.bit_width - 1u);
            s_value = (bits & sign_bit) != 0u
                          ? static_cast<int64_t>(bits | ~mask)
                          : static_cast<int64_t>(bits);
        }
        return true;
    }

    void add_case_facts(Value *selector, uint64_t raw_case_value, BasicBlock *scope) noexcept {
        if (selector == nullptr || selector->isa<Constant>() || scope == nullptr) { return; }
        IntTypeInfo info;
        if (!int_type_info(selector->type(), info)) { return; }
        int64_t s_value = 0;
        uint64_t u_value = 0u;
        if (!decode_case_value(info, raw_case_value, s_value, u_value)) { return; }
        auto range = point_range(info.is_unsigned, s_value, u_value);
        _facts.record_range(selector, range, scope);
    }

    void apply_conditional_edge(
        Value *condition, BasicBlock *true_block, BasicBlock *false_block,
        BasicBlock *merge_block, BasicBlock *header, BasicBlock *target) noexcept {
        if (condition == nullptr) { return; }
        if (true_block == false_block) { return; }
        bool truth = false;
        if (target == true_block) {
            truth = true;
        } else if (target != false_block) {
            return;
        }
        if (!condition_edge_is_exclusive_entry(header, target, merge_block, *_dom_tree)) {
            return;
        }
        add_truth_facts(condition, truth, target, 0);
    }

    void apply_indexed_branch_edge(
        IndexedBranchTerminatorInstruction *inst, BasicBlock *merge_block,
        BasicBlock *header, BasicBlock *target) noexcept {
        if (inst == nullptr || target == nullptr) { return; }
        if (target == merge_block) { return; }
        // The default edge carries a "not any case" fact, which is not an exact
        // value; only case edges are propagated.
        if (inst->default_block() == target) { return; }
        auto case_count = inst->case_count();
        size_t matched_index = case_count;
        for (auto i = 0u; i < case_count; ++i) {
            if (inst->case_block(i) == target) {
                if (matched_index != case_count) {
                    // Two case labels share the target: the edge is ambiguous.
                    return;
                }
                matched_index = i;
            }
        }
        if (matched_index == case_count) { return; }
        auto case_value = inst->case_value(matched_index);
        for (auto i = 0u; i < case_count; ++i) {
            if (i != matched_index && inst->case_value(i) == case_value) {
                // Duplicate label: the reached block is implementation defined.
                return;
            }
        }
        if (!condition_edge_is_exclusive_entry(header, target, merge_block, *_dom_tree)) {
            return;
        }
        add_case_facts(inst->value(), case_value, target);
    }

    void apply_edge_facts(BasicBlock *header, BasicBlock *target) noexcept {
        if (header == nullptr || target == nullptr) { return; }
        auto *terminator = header->terminator();
        if (terminator == nullptr) { return; }
        if (terminator->isa<IfInst>()) {
            auto *if_inst = static_cast<IfInst *>(terminator);
            apply_conditional_edge(
                if_inst->condition(), if_inst->true_block(), if_inst->false_block(),
                if_inst->merge_block(), header, target);
        } else if (terminator->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(terminator);
            apply_conditional_edge(
                branch->condition(), branch->true_block(), branch->false_block(),
                nullptr, header, target);
        } else if (terminator->isa<SwitchInst>()) {
            auto *switch_inst = static_cast<SwitchInst *>(terminator);
            apply_indexed_branch_edge(
                static_cast<IndexedBranchTerminatorInstruction *>(switch_inst),
                switch_inst->merge_block(), header, target);
        } else if (terminator->isa<IndexedBranchInst>()) {
            auto *indexed = static_cast<IndexedBranchInst *>(terminator);
            apply_indexed_branch_edge(
                static_cast<IndexedBranchTerminatorInstruction *>(indexed),
                nullptr, header, target);
        }
    }

    // --- traversal ----------------------------------------------------------

    void visit_block(BasicBlock *block, const DomTreeNode *node, int depth) noexcept {
        if (block == nullptr || node == nullptr || depth > 4096) { return; }
        luisa::vector<Instruction *> instructions;
        for (auto *inst : block->instructions()) {
            instructions.push_back(inst);
        }
        for (auto *inst : instructions) {
            if (inst == nullptr || _erased.contains(inst)) { continue; }
            rewrite_operands(inst);
            if (_erased.contains(inst)) { continue; }
            fold_comparison(inst);
        }
        for (auto *child : node->children()) {
            if (child == nullptr || child->block() == nullptr) { continue; }
            if (!_dom_tree->contains(child->block())) { continue; }
            _facts.begin_scope();
            apply_edge_facts(block, child->block());
            visit_block(child->block(), child, depth + 1);
            _facts.rollback_scope();
        }
    }

public:
    CVPWalker(Module *module, FunctionDefinition *def,
              const DomTree *dom_tree, CVPInfo *info) noexcept
        : _module{module}, _def{def}, _dom_tree{dom_tree}, _info{info} {}

    void run() noexcept {
        if (_def == nullptr || _dom_tree == nullptr || _info == nullptr) { return; }
        auto *root = _dom_tree->root();
        if (root == nullptr || root->block() == nullptr) { return; }
        visit_block(root->block(), root, 0);
        for (auto *inst : _deferred_erasure) {
            if (inst == nullptr || !inst->is_linked()) { continue; }
            if (inst->use_list().empty() && inst->metadata_list().empty()) {
                inst->remove_self();
            }
        }
    }
};

}// namespace cvp_detail

static void cvp_pass_on_function(FunctionDefinition *def, CVPInfo &info) noexcept {
    if (def == nullptr || !def->is_definition() || def->body_block() == nullptr) { return; }
    auto *module = def->parent_module();
    if (module == nullptr) { return; }
    auto dom_tree = compute_dom_tree(def);
    if (dom_tree.root() == nullptr) { return; }
    cvp_detail::CVPWalker walker{module, def, &dom_tree, &info};
    walker.run();
}

}// namespace detail

CVPInfo cvp_pass_run_on_function(FunctionDefinition *def) noexcept {
    CVPInfo info;
    detail::cvp_pass_on_function(def, info);
    return info;
}

CVPInfo cvp_pass_run_on_module(Module *module, PassReport *report) noexcept {
    CVPInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            if (auto def = f->definition()) {
                detail::cvp_pass_on_function(def, info);
            }
        }
    }
    if (report != nullptr) {
        report->set("replaced_inst", info.replaced_inst_count);
    }
    return info;
}

}// namespace luisa::compute::xir
