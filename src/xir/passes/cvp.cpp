// Correlated Value Propagation (CVP).
//
// The pass walks the dominator tree of every function definition and pushes
// facts along control-flow edges whose entry block is *exclusively* entered
// from the dominating branch header. A fact proven on such an edge is immutable
// for the whole dominated subtree of the entry block, because every path that
// reaches the subtree must have taken that edge.
//
// Fact kinds tracked:
//   * boolean truth facts (`cond == true/false`), optionally decomposed through
//     `and`/`or`/`not` chains on scalar booleans,
//   * integer interval facts for scalar `int8/16/32/64` and `uint8/16/32/64`
//     values (the signed and unsigned domains are kept separate so that a
//     `uint64_t` value can never overflow the signed representation), plus
//     explicit non-zero / not-minus-one exclusions for interior holes,
//   * relational facts (`lhs <op> rhs`) for scalar integer comparisons, which is
//     what turns `if (p.x < w & p.y < h) { if (p.x < w) ... }` into a constant
//     even when `w` is a runtime kernel argument rather than a constant,
//   * dominating `AssumeInst` facts, recorded for the remainder of the block
//     and every dominated subtree.
//
// Forward range derivation propagates intervals through MIN/MAX/CLAMP/ABS,
// bit masks, shifts, MOD, POPCOUNT/CLZ/CTZ, integer casts and SELECT, refined
// by KnownBits. Floating-point equality is deliberately never propagated:
// `+0.0` compares equal to `-0.0`, and replacing one with the other changes
// `rcp`/`copysign`.

#include <luisa/xir/passes/cvp.h>

#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/user.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "../pointer_containers.h"

#include <cstring>
#include <limits>
#include <utility>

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
    // Interior exclusions that an interval cannot express.
    bool excludes_zero{false};
    bool excludes_neg_one{false};
};

[[nodiscard]] static uint64_t width_mask_for(uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] static int64_t sign_extend_bits(
    uint64_t bits, uint32_t width) noexcept {
    auto mask = width_mask_for(width);
    auto masked = bits & mask;
    if (width > 0u && width < 64u) {
        auto sign_bit = uint64_t{1u} << (width - 1u);
        if ((masked & sign_bit) != 0u) { masked |= ~mask; }
    }
    int64_t result = 0;
    std::memcpy(&result, &masked, sizeof(result));
    return result;
}

[[nodiscard]] static void update_exclusion_flags(
    Range &range, const IntTypeInfo &info) noexcept {
    if (range.is_unsigned != info.is_unsigned) { return; }
    if (range.is_unsigned) {
        if (range.u_lo > 0u) { range.excludes_zero = true; }
    } else {
        if (range.s_lo > 0 || range.s_hi < 0) { range.excludes_zero = true; }
        if (range.s_lo > -1 || range.s_hi < -1) { range.excludes_neg_one = true; }
    }
}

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

[[nodiscard]] static Range point_range(
    bool is_unsigned, int64_t s_value, uint64_t u_value) noexcept {
    Range range;
    range.is_unsigned = is_unsigned;
    if (is_unsigned) {
        range.u_lo = u_value;
        range.u_hi = u_value;
        if (u_value != 0u) { range.excludes_zero = true; }
    } else {
        range.s_lo = s_value;
        range.s_hi = s_value;
        if (s_value != 0) { range.excludes_zero = true; }
        if (s_value != -1) { range.excludes_neg_one = true; }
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
    } else {
        auto lo = dst.s_lo > src.s_lo ? dst.s_lo : src.s_lo;
        auto hi = dst.s_hi < src.s_hi ? dst.s_hi : src.s_hi;
        if (lo > hi) { return false; }
        dst.s_lo = lo;
        dst.s_hi = hi;
    }
    dst.excludes_zero = dst.excludes_zero || src.excludes_zero;
    dst.excludes_neg_one = dst.excludes_neg_one || src.excludes_neg_one;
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
            // An interior hole cannot be represented by an interval; the
            // exclusion flags keep the fact for zero / minus-one.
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
        const Value *value{nullptr};
        bool existed{false};
        Entry previous{};
    };

    struct Mark {
        size_t undo_count{0u};
        size_t relation_count{0u};
    };

    detail::DensePointerMap<const Value *, Entry> _entries;
    luisa::vector<UndoRecord> _undo;
    luisa::vector<Mark> _marks;

public:
    luisa::vector<Relation> relations;
    mutable KnownBitsCache *known_bits_cache{nullptr};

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

    [[nodiscard]] const Entry *bool_entry(const Value *value) const noexcept {
        if (value == nullptr) { return nullptr; }
        auto iter = _entries.find(value);
        if (iter == _entries.end() || !iter->second.is_bool) { return nullptr; }
        return &iter->second;
    }

    [[nodiscard]] const Entry *range_entry(const Value *value) const noexcept {
        if (value == nullptr) { return nullptr; }
        auto iter = _entries.find(value);
        if (iter == _entries.end() || iter->second.is_bool) { return nullptr; }
        return &iter->second;
    }
};

// ---------------------------------------------------------------------------
// fact collection
// ---------------------------------------------------------------------------

void narrow_with_constant(
    FactState &facts, Value *value, ArithmeticOp op, Constant *constant,
    const IntTypeInfo &info, BasicBlock *scope) noexcept;

void record_truth_facts(
    FactState &facts, Value *value, bool truth,
    BasicBlock *scope, int depth) noexcept {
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
    facts.record_bool(value, truth, scope);
    if (arith == nullptr) { return; }
      auto op = arith->op();
      auto count = arith->operand_count();
      if (op == ArithmeticOp::EXPECT && count == 2u) {
          // EXPECT returns operand(0); propagate any truth fact to the value.
          record_truth_facts(facts, arith->operand(0u), truth, scope, depth + 1);
          return;
      }
      // `BINARY_BIT_AND` / `BINARY_BIT_OR` are the XIR encoding of the scalar
    // boolean and/or operators as well; both are eager, so the implication
    // holds for either interpretation.
    if ((truth && op == ArithmeticOp::BINARY_BIT_AND) ||
        (!truth && op == ArithmeticOp::BINARY_BIT_OR)) {
        if (count != 2u) { return; }
        record_truth_facts(facts, arith->operand(0u), truth, scope, depth + 1);
        record_truth_facts(facts, arith->operand(1u), truth, scope, depth + 1);
        return;
    }
    if (op == ArithmeticOp::UNARY_BIT_NOT && count == 1u) {
        record_truth_facts(facts, arith->operand(0u), !truth, scope, depth + 1);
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
    facts.record_relation(lhs, effective, rhs, scope);
    // Narrow the interval of the non-constant side.
    if (rhs->isa<Constant>()) {
        narrow_with_constant(facts, lhs, effective, static_cast<Constant *>(rhs), info, scope);
    } else if (lhs->isa<Constant>()) {
        narrow_with_constant(facts, rhs, flip_comparison(effective), static_cast<Constant *>(lhs), info, scope);
    }
}

void narrow_with_constant(
    FactState &facts, Value *value, ArithmeticOp op, Constant *constant,
    const IntTypeInfo &info, BasicBlock *scope) noexcept {
    if (value == nullptr || constant == nullptr || value->isa<Constant>()) { return; }
    if (value->type() != constant->type()) { return; }
    int64_t s_value = 0;
    uint64_t u_value = 0u;
    if (!read_int_constant(constant, s_value, u_value)) { return; }
    Range range = full_range(info);
    if (auto *entry = facts.range_entry(value); entry != nullptr) {
        if (entry->range.is_unsigned == info.is_unsigned) {
            range = entry->range;
        }
    }
    if (!narrow_range_by_constant(range, op, info, s_value, u_value)) { return; }
    if (op == ArithmeticOp::BINARY_NOT_EQUAL) {
        auto is_zero = info.is_unsigned ? (u_value == 0u) : (s_value == 0);
        if (is_zero) { range.excludes_zero = true; }
        if (!info.is_unsigned && s_value == -1) { range.excludes_neg_one = true; }
    }
    update_exclusion_flags(range, info);
    facts.record_range(value, range, scope);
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

void add_case_facts(
    FactState &facts, Value *selector,
    uint64_t raw_case_value, BasicBlock *scope) noexcept {
    if (selector == nullptr || selector->isa<Constant>() || scope == nullptr) { return; }
    IntTypeInfo info;
    if (!int_type_info(selector->type(), info)) { return; }
    int64_t s_value = 0;
    uint64_t u_value = 0u;
    if (!decode_case_value(info, raw_case_value, s_value, u_value)) { return; }
    auto range = point_range(info.is_unsigned, s_value, u_value);
    facts.record_range(selector, range, scope);
}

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

void apply_conditional_edge(
    FactState &facts, const DomTree &dom_tree, Value *condition,
    BasicBlock *true_block, BasicBlock *false_block,
    BasicBlock *merge_block, BasicBlock *header, BasicBlock *target) noexcept {
    if (condition == nullptr) { return; }
    if (true_block == false_block) { return; }
    bool truth = false;
    if (target == true_block) {
        truth = true;
    } else if (target != false_block) {
        return;
    }
    if (!condition_edge_is_exclusive_entry(header, target, merge_block, dom_tree)) {
        return;
    }
    record_truth_facts(facts, condition, truth, target, 0);
}

void apply_indexed_branch_edge(
    FactState &facts, const DomTree &dom_tree,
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
    if (!condition_edge_is_exclusive_entry(header, target, merge_block, dom_tree)) {
        return;
    }
    add_case_facts(facts, inst->value(), case_value, target);
}

void apply_edge_facts(
    FactState &facts, const DomTree &dom_tree,
    BasicBlock *header, BasicBlock *target) noexcept {
    if (header == nullptr || target == nullptr) { return; }
    auto *terminator = header->terminator();
    if (terminator == nullptr) { return; }
    if (terminator->isa<IfInst>()) {
        auto *if_inst = static_cast<IfInst *>(terminator);
        apply_conditional_edge(
            facts, dom_tree, if_inst->condition(), if_inst->true_block(),
            if_inst->false_block(), if_inst->merge_block(), header, target);
    } else if (terminator->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(terminator);
        apply_conditional_edge(
            facts, dom_tree, branch->condition(), branch->true_block(),
            branch->false_block(), nullptr, header, target);
    } else if (terminator->isa<SwitchInst>()) {
        auto *switch_inst = static_cast<SwitchInst *>(terminator);
        apply_indexed_branch_edge(
            facts, dom_tree,
            static_cast<IndexedBranchTerminatorInstruction *>(switch_inst),
            switch_inst->merge_block(), header, target);
    } else if (terminator->isa<IndexedBranchInst>()) {
        auto *indexed = static_cast<IndexedBranchInst *>(terminator);
        apply_indexed_branch_edge(
            facts, dom_tree,
            static_cast<IndexedBranchTerminatorInstruction *>(indexed),
            nullptr, header, target);
    }
}

// ---------------------------------------------------------------------------
// forward range derivation
// ---------------------------------------------------------------------------

[[nodiscard]] static constexpr uint32_t kMaxRangeDeriveDepth = 6u;

[[nodiscard]] static bool derive_range(
    const FactState *facts, const Value *value, Range &out,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept;
[[nodiscard]] static bool prove_bool_constant(
    const FactState *facts, const Value *condition, bool &result,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept;
[[nodiscard]] static bool prove_comparison(
    const FactState *facts, const ArithmeticInst *arith, bool &result,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept;

[[nodiscard]] static bool prove_by_relations(
    const FactState &facts, const Value *lhs, const Value *rhs,
    ArithmeticOp op, bool &result) noexcept {
    for (auto &&relation : facts.relations) {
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

[[nodiscard]] static bool prove_by_intervals(
    const FactState *facts, const Value *lhs, const Value *rhs,
    ArithmeticOp op, const IntTypeInfo &info, bool &result,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept {
    Range lhs_range;
    Range rhs_range;
    if (!derive_range(facts, lhs, lhs_range, depth, active) ||
        !derive_range(facts, rhs, rhs_range, depth, active)) {
        return false;
    }
    if (lhs_range.is_unsigned != info.is_unsigned ||
        rhs_range.is_unsigned != info.is_unsigned) {
        return false;
    }
    auto is_zero_point = [&](const Range &range) noexcept {
        return info.is_unsigned
                   ? (range.u_lo == 0u && range.u_hi == 0u)
                   : (range.s_lo == 0 && range.s_hi == 0);
    };
    auto is_neg_one_point = [&](const Range &range) noexcept {
        return !info.is_unsigned && range.s_lo == -1 && range.s_hi == -1;
    };
    if (op == ArithmeticOp::BINARY_EQUAL || op == ArithmeticOp::BINARY_NOT_EQUAL) {
        auto non_equal_result = op == ArithmeticOp::BINARY_NOT_EQUAL;
        if ((is_zero_point(rhs_range) && lhs_range.excludes_zero) ||
            (is_zero_point(lhs_range) && rhs_range.excludes_zero) ||
            (is_neg_one_point(rhs_range) && lhs_range.excludes_neg_one) ||
            (is_neg_one_point(lhs_range) && rhs_range.excludes_neg_one)) {
            result = non_equal_result;
            return true;
        }
    }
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

[[nodiscard]] static bool prove_comparison(
    const FactState *facts, const ArithmeticInst *arith, bool &result,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept {
    if (arith == nullptr) { return false; }
    auto op = arith->op();
    if (!is_comparison_op(op) || arith->operand_count() < 2u) { return false; }
    auto *lhs = arith->operand(0u);
    auto *rhs = arith->operand(1u);
    if (lhs == nullptr || rhs == nullptr) { return false; }
    auto *operand_type = lhs->type();
    if (operand_type == nullptr || operand_type != rhs->type()) { return false; }
    IntTypeInfo info;
    if (!int_type_info(operand_type, info)) { return false; }
    if (prove_by_intervals(facts, lhs, rhs, op, info, result, depth, active)) {
        return true;
    }
    if (facts != nullptr && prove_by_relations(*facts, lhs, rhs, op, result)) {
        return true;
    }
    return false;
}

[[nodiscard]] static bool prove_bool_constant(
    const FactState *facts, const Value *condition, bool &result,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept {
    if (condition == nullptr || condition->type() == nullptr) { return false; }
    auto *condition_type = condition->type();
    if (!condition_type->is_scalar() || !condition_type->is_bool()) {
        return false;
    }
    if (condition->isa<Constant>()) {
        auto *constant = static_cast<const Constant *>(condition);
        if (constant->data() == nullptr) { return false; }
        bool value = false;
        std::memcpy(&value, constant->data(), sizeof(value));
        result = value;
        return true;
    }
    if (facts != nullptr) {
        if (auto *entry = facts->bool_entry(condition); entry != nullptr) {
            result = entry->bool_value;
            return true;
        }
    }
    if (!condition->isa<Instruction>() || depth > 8u) { return false; }
    auto *inst = static_cast<const Instruction *>(condition);
    for (auto *active_value : active) {
        if (active_value == condition) { return false; }
    }
    active.emplace_back(condition);
    auto proven = false;
    if (inst->isa<ArithmeticInst>()) {
        auto *arith = static_cast<const ArithmeticInst *>(inst);
          auto op = arith->op();
          if (op == ArithmeticOp::EXPECT && arith->operand_count() == 2u) {
              proven = prove_bool_constant(
                  facts, arith->operand(0u), result, depth + 1u, active);
          } else if (op == ArithmeticOp::UNARY_BIT_NOT && arith->operand_count() == 1u) {
            auto *operand = arith->operand(0u);
            bool inner = false;
            if (prove_bool_constant(
                    facts, operand, inner, depth + 1u, active)) {
                result = !inner;
                proven = true;
            }
        } else if ((op == ArithmeticOp::BINARY_BIT_AND ||
                    op == ArithmeticOp::BINARY_BIT_OR) &&
                   arith->operand_count() == 2u) {
            auto *a = arith->operand(0u);
            auto *b = arith->operand(1u);
            bool a_value = false;
            bool b_value = false;
            auto a_proven = prove_bool_constant(
                facts, a, a_value, depth + 1u, active);
            auto b_proven = prove_bool_constant(
                facts, b, b_value, depth + 1u, active);
            if (op == ArithmeticOp::BINARY_BIT_AND) {
                if ((a_proven && !a_value) || (b_proven && !b_value)) {
                    result = false;
                    proven = true;
                } else if (a_proven && b_proven) {
                    result = a_value && b_value;
                    proven = true;
                }
            } else {
                if ((a_proven && a_value) || (b_proven && b_value)) {
                    result = true;
                    proven = true;
                } else if (a_proven && b_proven) {
                    result = false;
                    proven = true;
                }
            }
        } else if (is_comparison_op(op)) {
            proven = prove_comparison(facts, arith, result, depth + 1u, active);
        }
    }
    active.pop_back();
    return proven;
}

[[nodiscard]] static bool derive_instruction_range(
    const FactState *facts, const Instruction *inst, const IntTypeInfo &info,
    uint32_t depth, luisa::vector<const Value *> &active, Range &out) noexcept {
    if (inst == nullptr) { return false; }
    auto *type = inst->type();
    if (type == nullptr) { return false; }
    if (inst->isa<ArithmeticInst>()) {
        auto *arith = static_cast<const ArithmeticInst *>(inst);
          auto op = arith->op();
          auto count = arith->operand_count();
          switch (op) {
              case ArithmeticOp::EXPECT: {
                  if (count != 2u) { return false; }
                  auto *value = arith->operand(0u);
                  if (value == nullptr || value->type() != type) { return false; }
                  return derive_range(facts, value, out, depth + 1u, active);
              }
              case ArithmeticOp::MIN:
            case ArithmeticOp::MAX: {
                if (count != 2u) { return false; }
                auto *a = arith->operand(0u);
                auto *b = arith->operand(1u);
                if (a == nullptr || b == nullptr ||
                    a->type() != type || b->type() != type) {
                    return false;
                }
                Range a_range{};
                Range b_range{};
                if (!derive_range(facts, a, a_range, depth + 1u, active) ||
                    !derive_range(facts, b, b_range, depth + 1u, active)) {
                    return false;
                }
                if (a_range.is_unsigned != info.is_unsigned ||
                    b_range.is_unsigned != info.is_unsigned) {
                    return false;
                }
                Range result = full_range(info);
                if (info.is_unsigned) {
                    if (op == ArithmeticOp::MIN) {
                        result.u_lo = a_range.u_lo < b_range.u_lo ? a_range.u_lo : b_range.u_lo;
                        result.u_hi = a_range.u_hi < b_range.u_hi ? a_range.u_hi : b_range.u_hi;
                    } else {
                        result.u_lo = a_range.u_lo > b_range.u_lo ? a_range.u_lo : b_range.u_lo;
                        result.u_hi = a_range.u_hi > b_range.u_hi ? a_range.u_hi : b_range.u_hi;
                    }
                    if (result.u_lo > result.u_hi) { return false; }
                } else {
                    if (op == ArithmeticOp::MIN) {
                        result.s_lo = a_range.s_lo < b_range.s_lo ? a_range.s_lo : b_range.s_lo;
                        result.s_hi = a_range.s_hi < b_range.s_hi ? a_range.s_hi : b_range.s_hi;
                    } else {
                        result.s_lo = a_range.s_lo > b_range.s_lo ? a_range.s_lo : b_range.s_lo;
                        result.s_hi = a_range.s_hi > b_range.s_hi ? a_range.s_hi : b_range.s_hi;
                    }
                    if (result.s_lo > result.s_hi) { return false; }
                }
                out = result;
                return true;
            }
            case ArithmeticOp::CLAMP: {
                if (count != 3u) { return false; }
                auto *x = arith->operand(0u);
                auto *lo = arith->operand(1u);
                auto *hi = arith->operand(2u);
                if (x == nullptr || lo == nullptr || hi == nullptr ||
                    x->type() != type || lo->type() != type || hi->type() != type) {
                    return false;
                }
                Range x_range{};
                Range lo_range{};
                Range hi_range{};
                if (!derive_range(facts, x, x_range, depth + 1u, active) ||
                    !derive_range(facts, lo, lo_range, depth + 1u, active) ||
                    !derive_range(facts, hi, hi_range, depth + 1u, active)) {
                    return false;
                }
                if (x_range.is_unsigned != info.is_unsigned ||
                    lo_range.is_unsigned != info.is_unsigned ||
                    hi_range.is_unsigned != info.is_unsigned) {
                    return false;
                }
                Range result = full_range(info);
                if (info.is_unsigned) {
                    // Only narrow when `lo <= hi` is guaranteed.
                    if (lo_range.u_hi > hi_range.u_lo) { return false; }
                    auto lower = x_range.u_lo > lo_range.u_lo ? x_range.u_lo : lo_range.u_lo;
                    lower = lower < hi_range.u_lo ? lower : hi_range.u_lo;
                    auto upper = x_range.u_hi > lo_range.u_hi ? x_range.u_hi : lo_range.u_hi;
                    upper = upper < hi_range.u_hi ? upper : hi_range.u_hi;
                    if (lower > upper) { return false; }
                    result.u_lo = lower;
                    result.u_hi = upper;
                } else {
                    if (lo_range.s_hi > hi_range.s_lo) { return false; }
                    auto lower = x_range.s_lo > lo_range.s_lo ? x_range.s_lo : lo_range.s_lo;
                    lower = lower < hi_range.s_lo ? lower : hi_range.s_lo;
                    auto upper = x_range.s_hi > lo_range.s_hi ? x_range.s_hi : lo_range.s_hi;
                    upper = upper < hi_range.s_hi ? upper : hi_range.s_hi;
                    if (lower > upper) { return false; }
                    result.s_lo = lower;
                    result.s_hi = upper;
                }
                out = result;
                return true;
            }
            case ArithmeticOp::ABS: {
                if (count != 1u || info.is_unsigned) { return false; }
                auto *x = arith->operand(0u);
                if (x == nullptr || x->type() != type) { return false; }
                Range x_range{};
                if (!derive_range(facts, x, x_range, depth + 1u, active)) {
                    return false;
                }
                if (x_range.is_unsigned != info.is_unsigned) { return false; }
                // `abs(INT_MIN)` wraps to INT_MIN on the supported two's
                // complement semantics; keep the full range when INT_MIN can
                // occur.
                if (x_range.s_lo <= info.s_min) { return false; }
                Range result = full_range(info);
                if (x_range.s_lo >= 0) {
                    result.s_lo = x_range.s_lo;
                    result.s_hi = x_range.s_hi;
                } else if (x_range.s_hi <= 0) {
                    result.s_lo = -x_range.s_hi;
                    result.s_hi = -x_range.s_lo;
                } else {
                    auto negated_lo = -x_range.s_lo;
                    auto max_value = negated_lo > x_range.s_hi ? negated_lo : x_range.s_hi;
                    result.s_lo = 0;
                    result.s_hi = max_value;
                }
                if (result.s_lo < info.s_min) { result.s_lo = info.s_min; }
                if (result.s_hi > info.s_max) { result.s_hi = info.s_max; }
                if (result.s_lo > result.s_hi) { return false; }
                out = result;
                return true;
            }
            case ArithmeticOp::BINARY_BIT_AND: {
                if (count != 2u) { return false; }
                auto *a = arith->operand(0u);
                auto *b = arith->operand(1u);
                if (a == nullptr || b == nullptr ||
                    a->type() != type || b->type() != type) {
                    return false;
                }
                const Value *x = nullptr;
                const Constant *mask_constant = nullptr;
                if (b->isa<Constant>()) {
                    mask_constant = static_cast<const Constant *>(b);
                    x = a;
                } else if (a->isa<Constant>()) {
                    mask_constant = static_cast<const Constant *>(a);
                    x = b;
                } else {
                    return false;
                }
                int64_t mask_signed = 0;
                uint64_t mask_bits = 0u;
                if (!read_int_constant(mask_constant, mask_signed, mask_bits)) {
                    return false;
                }
                (void)mask_signed;
                mask_bits &= width_mask_for(info.bit_width);
                Range x_range{};
                if (!derive_range(facts, x, x_range, depth + 1u, active)) {
                    return false;
                }
                if (x_range.is_unsigned != info.is_unsigned) { return false; }
                if (info.is_unsigned) {
                    Range result = full_range(info);
                    result.u_lo = 0u;
                    result.u_hi = x_range.u_hi < mask_bits ? x_range.u_hi : mask_bits;
                    out = result;
                    return true;
                }
                auto sign_bit = uint64_t{1u} << (info.bit_width - 1u);
                if ((mask_bits & sign_bit) != 0u) { return false; }
                auto signed_mask = static_cast<int64_t>(mask_bits);
                Range result = full_range(info);
                result.s_lo = 0;
                if (x_range.s_lo >= 0) {
                    result.s_hi = x_range.s_hi < signed_mask ? x_range.s_hi : signed_mask;
                } else {
                    result.s_hi = signed_mask;
                }
                if (result.s_lo > result.s_hi) { return false; }
                out = result;
                return true;
            }
            case ArithmeticOp::BINARY_SHIFT_RIGHT: {
                if (count != 2u) { return false; }
                auto *x = arith->operand(0u);
                auto *amount = arith->operand(1u);
                if (x == nullptr || amount == nullptr ||
                    x->type() != type || !amount->isa<Constant>()) {
                    return false;
                }
                int64_t amount_signed = 0;
                uint64_t amount_unsigned = 0u;
                if (!read_int_constant(
                        static_cast<const Constant *>(amount),
                        amount_signed, amount_unsigned)) {
                    return false;
                }
                IntTypeInfo amount_info;
                if (!int_type_info(amount->type(), amount_info)) { return false; }
                auto shift = amount_info.is_unsigned
                                 ? amount_unsigned
                                 : (amount_signed >= 0
                                        ? static_cast<uint64_t>(amount_signed)
                                        : ~uint64_t{0u});
                if (shift >= info.bit_width) { return false; }
                Range x_range{};
                if (!derive_range(facts, x, x_range, depth + 1u, active)) {
                    return false;
                }
                if (x_range.is_unsigned != info.is_unsigned) { return false; }
                auto k = static_cast<uint32_t>(shift);
                Range result = full_range(info);
                if (info.is_unsigned) {
                    result.u_lo = x_range.u_lo >> k;
                    result.u_hi = x_range.u_hi >> k;
                    out = result;
                    return true;
                }
                if (x_range.s_lo >= 0) {
                    result.s_lo = x_range.s_lo >> k;
                    result.s_hi = x_range.s_hi >> k;
                    out = result;
                    return true;
                }
                return false;
            }
            case ArithmeticOp::POPCOUNT:
            case ArithmeticOp::CLZ:
            case ArithmeticOp::CTZ: {
                if (count != 1u) { return false; }
                auto *x = arith->operand(0u);
                if (x == nullptr || x->type() == nullptr) { return false; }
                IntTypeInfo operand_info;
                if (!int_type_info(x->type(), operand_info)) { return false; }
                auto upper = static_cast<uint64_t>(operand_info.bit_width);
                Range result = full_range(info);
                if (info.is_unsigned) {
                    result.u_lo = 0u;
                    result.u_hi = upper < info.u_max ? upper : info.u_max;
                    if (result.u_lo > result.u_hi) { return false; }
                } else {
                    auto upper_signed = static_cast<int64_t>(upper);
                    result.s_lo = 0;
                    result.s_hi = upper_signed < info.s_max ? upper_signed : info.s_max;
                    if (result.s_lo > result.s_hi) { return false; }
                }
                out = result;
                return true;
            }
            case ArithmeticOp::BINARY_MOD: {
                if (count != 2u) { return false; }
                auto *x = arith->operand(0u);
                auto *divisor = arith->operand(1u);
                if (x == nullptr || divisor == nullptr ||
                    x->type() != type || divisor->type() != type ||
                    !divisor->isa<Constant>()) {
                    return false;
                }
                int64_t divisor_signed = 0;
                uint64_t divisor_unsigned = 0u;
                if (!read_int_constant(
                        static_cast<const Constant *>(divisor),
                        divisor_signed, divisor_unsigned)) {
                    return false;
                }
                Range x_range{};
                if (!derive_range(facts, x, x_range, depth + 1u, active)) {
                    return false;
                }
                if (x_range.is_unsigned != info.is_unsigned) { return false; }
                Range result = full_range(info);
                if (info.is_unsigned) {
                    if (divisor_unsigned == 0u) { return false; }
                    auto upper = divisor_unsigned - 1u;
                    result.u_lo = 0u;
                    result.u_hi = x_range.u_hi < upper ? x_range.u_hi : upper;
                } else {
                    if (divisor_signed <= 0 || x_range.s_lo < 0) { return false; }
                    auto upper = divisor_signed - 1;
                    result.s_lo = 0;
                    result.s_hi = x_range.s_hi < upper ? x_range.s_hi : upper;
                }
                out = result;
                return true;
            }
            case ArithmeticOp::SELECT: {
                if (count != 3u) { return false; }
                auto *false_value = arith->operand(0u);
                auto *true_value = arith->operand(1u);
                auto *condition = arith->operand(2u);
                if (false_value == nullptr || true_value == nullptr ||
                    condition == nullptr) {
                    return false;
                }
                if (false_value->type() != type || true_value->type() != type) {
                    return false;
                }
                bool condition_value = false;
                if (prove_bool_constant(
                        facts, condition, condition_value, depth + 1u, active)) {
                    auto *selected = condition_value ? true_value : false_value;
                    return derive_range(facts, selected, out, depth + 1u, active);
                }
                Range false_range{};
                Range true_range{};
                if (!derive_range(facts, false_value, false_range, depth + 1u, active) ||
                    !derive_range(facts, true_value, true_range, depth + 1u, active)) {
                    return false;
                }
                if (false_range.is_unsigned != info.is_unsigned ||
                    true_range.is_unsigned != info.is_unsigned) {
                    return false;
                }
                Range result = full_range(info);
                result.excludes_zero =
                    false_range.excludes_zero && true_range.excludes_zero;
                result.excludes_neg_one =
                    false_range.excludes_neg_one && true_range.excludes_neg_one;
                if (info.is_unsigned) {
                    result.u_lo = false_range.u_lo < true_range.u_lo ? false_range.u_lo : true_range.u_lo;
                    result.u_hi = false_range.u_hi > true_range.u_hi ? false_range.u_hi : true_range.u_hi;
                } else {
                    result.s_lo = false_range.s_lo < true_range.s_lo ? false_range.s_lo : true_range.s_lo;
                    result.s_hi = false_range.s_hi > true_range.s_hi ? false_range.s_hi : true_range.s_hi;
                }
                out = result;
                return true;
            }
            default: return false;
        }
    }
    if (inst->isa<CastInst>()) {
        auto *cast = static_cast<const CastInst *>(inst);
        if (cast->op() != CastOp::STATIC_CAST) { return false; }
        auto *source = cast->value();
        if (source == nullptr || source->type() == nullptr) { return false; }
        auto *source_type = source->type();
        if (source_type->is_scalar() && source_type->is_bool()) {
            Range result = full_range(info);
            if (info.is_unsigned) {
                result.u_lo = 0u;
                result.u_hi = 1u;
            } else {
                result.s_lo = 0;
                result.s_hi = 1;
            }
            out = result;
            return true;
        }
        IntTypeInfo source_info;
        if (!int_type_info(source_type, source_info)) { return false; }
        Range source_range{};
        if (!derive_range(facts, source, source_range, depth + 1u, active)) {
            return false;
        }
        if (source_range.is_unsigned != source_info.is_unsigned) { return false; }
        if (source_info.is_unsigned) {
            if (info.is_unsigned) {
                if (info.bit_width < source_info.bit_width) { return false; }
                Range result = full_range(info);
                result.u_lo = source_range.u_lo;
                result.u_hi = source_range.u_hi;
                result.excludes_zero = source_range.excludes_zero;
                out = result;
                return true;
            }
            if (source_range.u_hi <= static_cast<uint64_t>(info.s_max)) {
                Range result = full_range(info);
                result.s_lo = static_cast<int64_t>(source_range.u_lo);
                result.s_hi = static_cast<int64_t>(source_range.u_hi);
                result.excludes_zero = source_range.excludes_zero;
                result.excludes_neg_one = source_range.excludes_neg_one;
                out = result;
                return true;
            }
            return false;
        }
        if (!info.is_unsigned) {
            if (info.bit_width < source_info.bit_width) { return false; }
            Range result = full_range(info);
            result.s_lo = source_range.s_lo;
            result.s_hi = source_range.s_hi;
            result.excludes_zero = source_range.excludes_zero;
            result.excludes_neg_one = source_range.excludes_neg_one;
            out = result;
            return true;
        }
        if (info.bit_width >= source_info.bit_width && source_range.s_lo >= 0) {
            Range result = full_range(info);
            result.u_lo = static_cast<uint64_t>(source_range.s_lo);
            result.u_hi = static_cast<uint64_t>(source_range.s_hi);
            result.excludes_zero = source_range.excludes_zero;
            out = result;
            return true;
        }
        return false;
    }
    return false;
}

[[nodiscard]] static bool derive_range(
    const FactState *facts, const Value *value, Range &out,
    uint32_t depth, luisa::vector<const Value *> &active) noexcept {
    if (value == nullptr || value->type() == nullptr) { return false; }
    IntTypeInfo info;
    if (!int_type_info(value->type(), info)) { return false; }
    if (value->isa<Constant>()) {
        int64_t s_value = 0;
        uint64_t u_value = 0u;
        if (!read_int_constant(
                static_cast<const Constant *>(value), s_value, u_value)) {
            return false;
        }
        out = point_range(info.is_unsigned, s_value, u_value);
        return true;
    }
    Range range = full_range(info);
    if (facts != nullptr) {
        if (auto *entry = facts->range_entry(value); entry != nullptr) {
            if (entry->range.is_unsigned == info.is_unsigned) {
                range = entry->range;
            }
        }
    }
    // Refine by KnownBits.
    auto known = facts != nullptr && facts->known_bits_cache != nullptr ?
                     compute_known_bits(value, facts->known_bits_cache) :
                     compute_known_bits(value, 6u);
    if (known.bit_width == info.bit_width && !known.has_conflict()) {
        auto mask = width_mask_for(info.bit_width);
        auto low_bits = known.one & mask;
        auto high_bits = (~known.zero) & mask;
        Range known_range = full_range(info);
        if (info.is_unsigned) {
            if (low_bits <= high_bits) {
                known_range.u_lo = low_bits;
                known_range.u_hi = high_bits;
                if ((known.one & mask) != 0u) {
                    known_range.excludes_zero = true;
                }
                (void)range_intersect(range, known_range);
            }
        } else {
            auto sign_bit = uint64_t{1u} << (info.bit_width - 1u);
            int64_t signed_lo = 0;
            int64_t signed_hi = 0;
            if ((known.zero & sign_bit) != 0u ||
                (known.one & sign_bit) != 0u) {
                signed_lo = sign_extend_bits(low_bits, info.bit_width);
                signed_hi = sign_extend_bits(high_bits, info.bit_width);
            } else {
                signed_lo = sign_extend_bits(
                    low_bits | sign_bit, info.bit_width);
                signed_hi = sign_extend_bits(
                    high_bits & ~sign_bit, info.bit_width);
            }
            if (signed_lo <= signed_hi) {
                known_range.s_lo = signed_lo;
                known_range.s_hi = signed_hi;
                if ((known.one & mask) != 0u) {
                    known_range.excludes_zero = true;
                }
                if ((known.zero & mask) != 0u) {
                    known_range.excludes_neg_one = true;
                }
                (void)range_intersect(range, known_range);
            }
        }
    }
    if (value->isa<Instruction>()) {
        if (depth >= kMaxRangeDeriveDepth) {
            out = range;
            return true;
        }
        auto *inst = static_cast<const Instruction *>(value);
        auto on_active_path = false;
        for (auto *active_value : active) {
            if (active_value == value) {
                on_active_path = true;
                break;
            }
        }
        if (!on_active_path) {
            active.emplace_back(value);
            Range rule{};
            if (derive_instruction_range(
                    facts, inst, info, depth, active, rule)) {
                update_exclusion_flags(rule, info);
                if (range_intersect(rule, range)) {
                    range = rule;
                }
            }
            active.pop_back();
        }
    }
    out = range;
    return true;
}

// ---------------------------------------------------------------------------
// dominator-tree scoped walker
// ---------------------------------------------------------------------------

struct CVPWalker {

private:
    Module *_module{nullptr};
    FunctionDefinition *_def{nullptr};
    const DomTree *_dom_tree{nullptr};
    CVPInfo *_info{nullptr};
    detail::DensePointerSet<Instruction *> _erased;
    luisa::vector<Instruction *> _deferred_erasure;
    FactState _facts;
    KnownBitsCache _known_bits_cache;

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

    void defer_erase(Instruction *inst) noexcept {
        if (inst == nullptr) { return; }
        _erased.emplace(inst);
        if (inst->is_linked() && inst->use_list().empty() &&
            inst->metadata_list().empty()) {
            _deferred_erasure.push_back(inst);
        }
    }

    void replace_inst(
        Instruction *inst, Value *replacement, size_t &counter) noexcept {
        if (inst == nullptr || replacement == nullptr || replacement == inst) {
            return;
        }
        if (replacement->type() != inst->type()) { return; }
        inst->replace_all_uses_with(replacement);
        _known_bits_cache.invalidate(inst);
        ++counter;
        defer_erase(inst);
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
            _known_bits_cache.invalidate(inst);
            _info->replaced_inst_count++;
        }
    }

    // --- range-powered simplifications --------------------------------------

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
        auto value = false;
        luisa::vector<const Value *> active;
        if (!prove_comparison(&_facts, arith, value, 0, active)) { return; }
        auto *constant = create_bool_constant(_module, value);
        if (constant == nullptr) { return; }
        arith->replace_all_uses_with(constant);
        ++_info->replaced_inst_count;
        defer_erase(arith);
    }

    void simplify_arithmetic(Instruction *inst) noexcept {
        if (inst == nullptr || !inst->is_linked() ||
            !inst->isa<ArithmeticInst>()) {
            return;
        }
        if (!inst->metadata_list().empty()) { return; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        auto *type = arith->type();
        if (type == nullptr) { return; }
          auto op = arith->op();
          auto count = arith->operand_count();

          if (op == ArithmeticOp::EXPECT) {
              if (count != 2u) { return; }
              auto *value = arith->operand(0u);
              if (value == nullptr || value->type() != type) { return; }
              // Only eliminate EXPECT once the value itself is a constant;
              // a non-constant value must keep the probability hint.
              if (value->isa<Constant>()) {
                  replace_inst(arith, value, _info->simplified_inst_count);
              }
              return;
          }

          // SELECT(false_val, true_val, cond)
        if (op == ArithmeticOp::SELECT) {
            if (count != 3u) { return; }
            auto *false_value = arith->operand(0u);
            auto *true_value = arith->operand(1u);
            auto *condition = arith->operand(2u);
            if (false_value == nullptr || true_value == nullptr ||
                condition == nullptr) {
                return;
            }
            if (false_value->type() != type || true_value->type() != type) {
                return;
            }
            if (false_value == true_value) {
                replace_inst(arith, false_value, _info->simplified_inst_count);
                return;
            }
            if (condition->type() == nullptr ||
                !condition->type()->is_scalar() ||
                !condition->type()->is_bool()) {
                return;
            }
            auto condition_value = false;
            luisa::vector<const Value *> active;
            if (prove_bool_constant(
                    &_facts, condition, condition_value, 0, active)) {
                replace_inst(
                    arith, condition_value ? true_value : false_value,
                    _info->simplified_inst_count);
            }
            return;
        }

        IntTypeInfo info;
        if (!int_type_info(type, info)) { return; }

        if (op == ArithmeticOp::BINARY_DIV || op == ArithmeticOp::BINARY_MOD) {
            // Signed non-negative strength reduction: for `x >= 0`, signed
            // division/modulo by a positive power of two matches a shift /
            // mask. Negative or unknown signed dividends must never be
            // converted (signed division rounds toward zero).
            if (count != 2u || info.is_unsigned) { return; }
            auto *lhs = arith->operand(0u);
            auto *rhs = arith->operand(1u);
            if (lhs == nullptr || rhs == nullptr ||
                lhs->type() != type || rhs->type() != type ||
                !rhs->isa<Constant>()) {
                return;
            }
            int64_t divisor_signed = 0;
            uint64_t divisor_unsigned = 0u;
            if (!read_int_constant(
                    static_cast<const Constant *>(rhs),
                    divisor_signed, divisor_unsigned)) {
                return;
            }
            if (divisor_signed <= 0) { return; }
            auto divisor = static_cast<uint64_t>(divisor_signed);
            if ((divisor & (divisor - 1u)) != 0u) { return; }
            uint32_t shift = 0u;
            while (((divisor >> shift) & 1u) == 0u) { ++shift; }
            if (shift >= info.bit_width) { return; }
            Range lhs_range{};
            luisa::vector<const Value *> active;
            if (!derive_range(&_facts, lhs, lhs_range, 0, active)) { return; }
            if (lhs_range.is_unsigned != info.is_unsigned ||
                lhs_range.s_lo < 0) {
                return;
            }
            if (op == ArithmeticOp::BINARY_DIV) {
                if (shift == 0u) {
                    replace_inst(
                        arith, lhs, _info->simplified_inst_count);
                    return;
                }
                auto *shift_constant = create_int_constant(
                    _module, type, false,
                    static_cast<int64_t>(shift),
                    static_cast<uint64_t>(shift));
                if (shift_constant == nullptr) { return; }
                XIRBuilder builder;
                builder.set_insertion_point(arith->prev());
                auto *shifted = builder.call(
                    type, ArithmeticOp::BINARY_SHIFT_RIGHT,
                    {lhs, shift_constant});
                if (shifted == nullptr) { return; }
                replace_inst(
                    arith, shifted, _info->strength_reduced_inst_count);
            } else {
                auto mask_value = static_cast<int64_t>(divisor - 1u);
                auto *mask_constant = create_int_constant(
                    _module, type, false, mask_value,
                    static_cast<uint64_t>(mask_value));
                if (mask_constant == nullptr) { return; }
                XIRBuilder builder;
                builder.set_insertion_point(arith->prev());
                auto *masked = builder.call(
                    type, ArithmeticOp::BINARY_BIT_AND,
                    {lhs, mask_constant});
                if (masked == nullptr) { return; }
                replace_inst(
                    arith, masked, _info->strength_reduced_inst_count);
            }
            return;
        }

        if (op == ArithmeticOp::ABS) {
            if (count != 1u || info.is_unsigned) { return; }
            auto *operand = arith->operand(0u);
            if (operand == nullptr || operand->type() != type) { return; }
            Range operand_range{};
            luisa::vector<const Value *> active;
            if (!derive_range(&_facts, operand, operand_range, 0, active)) {
                return;
            }
            if (operand_range.is_unsigned != info.is_unsigned ||
                operand_range.s_lo < 0) {
                return;
            }
            replace_inst(arith, operand, _info->simplified_inst_count);
            return;
        }

        if (op == ArithmeticOp::MIN || op == ArithmeticOp::MAX) {
            if (count != 2u) { return; }
            auto *x = arith->operand(0u);
            auto *y = arith->operand(1u);
            if (x == nullptr || y == nullptr ||
                x->type() != type || y->type() != type) {
                return;
            }
            Range x_range{};
            Range y_range{};
            luisa::vector<const Value *> active;
            if (!derive_range(&_facts, x, x_range, 0, active) ||
                !derive_range(&_facts, y, y_range, 0, active)) {
                return;
            }
            if (x_range.is_unsigned != info.is_unsigned ||
                y_range.is_unsigned != info.is_unsigned) {
                return;
            }
            Value *chosen = nullptr;
            if (info.is_unsigned) {
                if (x_range.u_hi <= y_range.u_lo) {
                    chosen = op == ArithmeticOp::MIN ? x : y;
                } else if (y_range.u_hi <= x_range.u_lo) {
                    chosen = op == ArithmeticOp::MIN ? y : x;
                }
            } else {
                if (x_range.s_hi <= y_range.s_lo) {
                    chosen = op == ArithmeticOp::MIN ? x : y;
                } else if (y_range.s_hi <= x_range.s_lo) {
                    chosen = op == ArithmeticOp::MIN ? y : x;
                }
            }
            if (chosen != nullptr) {
                replace_inst(arith, chosen, _info->simplified_inst_count);
            }
            return;
        }

        if (op == ArithmeticOp::CLAMP) {
            if (count != 3u) { return; }
            auto *x = arith->operand(0u);
            auto *lo = arith->operand(1u);
            auto *hi = arith->operand(2u);
            if (x == nullptr || lo == nullptr || hi == nullptr ||
                x->type() != type || lo->type() != type || hi->type() != type) {
                return;
            }
            Range x_range{};
            Range lo_range{};
            Range hi_range{};
            luisa::vector<const Value *> active;
            if (!derive_range(&_facts, x, x_range, 0, active) ||
                !derive_range(&_facts, lo, lo_range, 0, active) ||
                !derive_range(&_facts, hi, hi_range, 0, active)) {
                return;
            }
            if (x_range.is_unsigned != info.is_unsigned ||
                lo_range.is_unsigned != info.is_unsigned ||
                hi_range.is_unsigned != info.is_unsigned) {
                return;
            }
            auto inside = false;
            if (info.is_unsigned) {
                inside = lo_range.u_hi <= x_range.u_lo &&
                         x_range.u_hi <= hi_range.u_lo;
            } else {
                inside = lo_range.s_hi <= x_range.s_lo &&
                         x_range.s_hi <= hi_range.s_lo;
            }
            if (inside) {
                replace_inst(arith, x, _info->simplified_inst_count);
            }
            return;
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
            if (inst->isa<AssumeInst>()) {
                auto *assume = static_cast<AssumeInst *>(inst);
                if (assume->condition() != nullptr) {
                    record_truth_facts(
                        _facts, assume->condition(), true, block, 0);
                }
                continue;
            }
            fold_comparison(inst);
            if (_erased.contains(inst)) { continue; }
            simplify_arithmetic(inst);
        }
        for (auto *child : node->children()) {
            if (child == nullptr || child->block() == nullptr) { continue; }
            if (!_dom_tree->contains(child->block())) { continue; }
            _facts.begin_scope();
            apply_edge_facts(_facts, *_dom_tree, block, child->block());
            visit_block(child->block(), child, depth + 1);
            _facts.rollback_scope();
        }
    }

public:
    CVPWalker(Module *module, FunctionDefinition *def,
              const DomTree *dom_tree, CVPInfo *info) noexcept
        : _module{module}, _def{def}, _dom_tree{dom_tree}, _info{info} {
        _facts.known_bits_cache = &_known_bits_cache;
    }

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

// ---------------------------------------------------------------------------
// read-only analysis helpers
// ---------------------------------------------------------------------------

[[nodiscard]] static bool build_facts_at(
    const DomTree &dom_tree, BasicBlock *target_block,
    const Instruction *at_instruction, FactState &facts) noexcept {
    if (target_block == nullptr || dom_tree.root() == nullptr ||
        dom_tree.root()->block() == nullptr ||
        !dom_tree.contains(target_block)) {
        return false;
    }
    luisa::vector<BasicBlock *> path;
    auto *cursor = target_block;
    size_t guard = 0u;
    while (cursor != nullptr && guard++ < 4096u) {
        path.emplace_back(cursor);
        auto *idom = dom_tree.immediate_dominator(cursor);
        if (idom == nullptr) { break; }
        cursor = idom;
    }
    for (size_t i = 0u, j = path.size(); i + 1u < j; ++i, --j) {
        auto *tmp = path[i];
        path[i] = path[j - 1u];
        path[j - 1u] = tmp;
    }
    if (path.empty() || path.front() != dom_tree.root()->block()) {
        return false;
    }
    for (size_t i = 1u; i < path.size(); ++i) {
        apply_edge_facts(facts, dom_tree, path[i - 1u], path[i]);
    }
    for (size_t i = 0u; i < path.size(); ++i) {
        auto *block = path[i];
        auto is_target = block == target_block;
        for (auto *inst : block->instructions()) {
            if (is_target && at_instruction != nullptr &&
                inst == at_instruction) {
                break;
            }
            if (!inst->isa<AssumeInst>()) { continue; }
            auto *assume = static_cast<AssumeInst *>(inst);
            if (assume->condition() != nullptr) {
                record_truth_facts(
                    facts, assume->condition(), true, block, 0);
            }
        }
    }
    return true;
}

[[nodiscard]] static bool is_proven_nonzero_with_facts(
    const FactState &facts, const Value *value) noexcept {
    if (value == nullptr || value->type() == nullptr) { return false; }
    IntTypeInfo info;
    if (!int_type_info(value->type(), info)) { return false; }
    Range range{};
    luisa::vector<const Value *> active;
    if (!derive_range(&facts, value, range, 0, active)) { return false; }
    if (range.is_unsigned != info.is_unsigned) { return false; }
    if (info.is_unsigned) {
        return range.u_lo > 0u || range.excludes_zero;
    }
    return range.s_lo > 0 || range.s_hi < 0 || range.excludes_zero;
}

[[nodiscard]] static bool is_safe_integer_div_or_mod_with_facts(
    const FactState &facts, const Value *lhs, const Value *rhs) noexcept {
    if (lhs == nullptr || rhs == nullptr) { return false; }
    auto *lhs_type = lhs->type();
    auto *rhs_type = rhs->type();
    if (lhs_type == nullptr || lhs_type != rhs_type) { return false; }
    IntTypeInfo info;
    if (!int_type_info(lhs_type, info)) { return false; }
    Range rhs_range{};
    {
        luisa::vector<const Value *> active;
        if (!derive_range(&facts, rhs, rhs_range, 0, active)) { return false; }
    }
    if (rhs_range.is_unsigned != info.is_unsigned) { return false; }
    if (info.is_unsigned) {
        return rhs_range.u_lo > 0u || rhs_range.excludes_zero;
    }
    auto rhs_nonzero = rhs_range.s_lo > 0 || rhs_range.s_hi < 0 ||
                       rhs_range.excludes_zero;
    if (!rhs_nonzero) { return false; }
    auto rhs_not_neg_one = rhs_range.s_lo > -1 || rhs_range.s_hi < -1 ||
                           rhs_range.excludes_neg_one;
    if (rhs_not_neg_one) { return true; }
    Range lhs_range{};
    {
        luisa::vector<const Value *> active;
        if (!derive_range(&facts, lhs, lhs_range, 0, active)) { return false; }
    }
    if (lhs_range.is_unsigned != info.is_unsigned) { return false; }
    return lhs_range.s_lo > info.s_min;
}

} // namespace cvp_detail

static void cvp_pass_on_function(FunctionDefinition *def, CVPInfo &info) noexcept {
    if (def == nullptr || !def->is_definition() || def->body_block() == nullptr) { return; }
    if (function_has_coro_ops(def)) { return; }
    auto *module = def->parent_module();
    if (module == nullptr) { return; }
    auto dom_tree = compute_dom_tree(def);
    if (dom_tree.root() == nullptr) { return; }
    cvp_detail::CVPWalker walker{module, def, &dom_tree, &info};
    walker.run();
}

} // namespace detail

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
        report->set("strength_reduced_inst", info.strength_reduced_inst_count);
        report->set("simplified_inst", info.simplified_inst_count);
    }
    return info;
}

// ---------------------------------------------------------------------------
// CVPAnalysis
// ---------------------------------------------------------------------------

struct CVPAnalysis::Impl {
    const FunctionDefinition *definition{nullptr};
    DomTree dom_tree;
    bool analyzed{false};
    mutable detail::DensePointerMap<const BasicBlock *,
                                   detail::cvp_detail::FactState>
        block_full_facts;
    mutable KnownBitsCache known_bits_cache;

    explicit Impl(const FunctionDefinition *def) noexcept
        : definition{def},
          dom_tree{compute_dom_tree(const_cast<FunctionDefinition *>(def))} {
        analyzed = dom_tree.root() != nullptr &&
                   dom_tree.root()->block() != nullptr;
    }

    [[nodiscard]] const detail::cvp_detail::FactState *
    ensure_full_facts(const BasicBlock *target) const noexcept {
        if (!analyzed || target == nullptr ||
            !dom_tree.contains(const_cast<BasicBlock *>(target))) {
            return nullptr;
        }
        auto *root = dom_tree.root() == nullptr ?
                         nullptr :
                         dom_tree.root()->block();
        if (root == nullptr) { return nullptr; }
        luisa::vector<const BasicBlock *> chain;
        auto *cursor = target;
        size_t guard = 0u;
        while (cursor != nullptr && guard++ < 4096u) {
            if (block_full_facts.contains(cursor)) { break; }
            chain.emplace_back(cursor);
            if (cursor == root) { break; }
            cursor = dom_tree.immediate_dominator(
                const_cast<BasicBlock *>(cursor));
        }
        if (cursor == nullptr ||
            (!block_full_facts.contains(cursor) && cursor != root)) {
            return nullptr;
        }
        for (auto iter = chain.rbegin(); iter != chain.rend(); ++iter) {
            auto *block = *iter;
            detail::cvp_detail::FactState facts;
            facts.known_bits_cache = &known_bits_cache;
            auto *idom = dom_tree.immediate_dominator(
                const_cast<BasicBlock *>(block));
            if (idom != nullptr) {
                auto cached = block_full_facts.find(idom);
                if (cached == block_full_facts.end()) { return nullptr; }
                facts = cached->second;
                detail::cvp_detail::apply_edge_facts(
                    facts, dom_tree, idom,
                    const_cast<BasicBlock *>(block));
            } else if (block != root) {
                return nullptr;
            }
            for (auto *inst : const_cast<BasicBlock *>(block)->instructions()) {
                if (!inst->isa<AssumeInst>()) { continue; }
                auto *assume = static_cast<AssumeInst *>(inst);
                if (assume->condition() != nullptr) {
                    detail::cvp_detail::record_truth_facts(
                        facts, assume->condition(), true,
                        const_cast<BasicBlock *>(block), 0);
                }
            }
            block_full_facts.emplace(block, std::move(facts));
        }
        auto iter = block_full_facts.find(target);
        return iter == block_full_facts.end() ? nullptr : &iter->second;
    }

    [[nodiscard]] bool build_facts_at(
        const BasicBlock *target_block,
        const Instruction *at_instruction,
        detail::cvp_detail::FactState &facts) const noexcept {
        if (!analyzed || target_block == nullptr ||
            !dom_tree.contains(const_cast<BasicBlock *>(target_block))) {
            return false;
        }
        if (at_instruction == nullptr) {
            auto *full = ensure_full_facts(target_block);
            if (full == nullptr) { return false; }
            facts = *full;
            facts.known_bits_cache = &known_bits_cache;
            return true;
        }
        facts.known_bits_cache = &known_bits_cache;
        auto *idom = dom_tree.immediate_dominator(
            const_cast<BasicBlock *>(target_block));
        if (idom != nullptr) {
            auto *parent_full = ensure_full_facts(idom);
            if (parent_full == nullptr) { return false; }
            facts = *parent_full;
            facts.known_bits_cache = &known_bits_cache;
            detail::cvp_detail::apply_edge_facts(
                facts, dom_tree, idom,
                const_cast<BasicBlock *>(target_block));
        } else {
            auto *root = dom_tree.root() == nullptr ?
                             nullptr :
                             dom_tree.root()->block();
            if (root != target_block) { return false; }
        }
        for (auto *inst : const_cast<BasicBlock *>(target_block)->instructions()) {
            if (inst == at_instruction) { break; }
            if (!inst->isa<AssumeInst>()) { continue; }
            auto *assume = static_cast<AssumeInst *>(inst);
            if (assume->condition() != nullptr) {
                detail::cvp_detail::record_truth_facts(
                    facts, assume->condition(), true,
                    const_cast<BasicBlock *>(target_block), 0);
            }
        }
        facts.known_bits_cache = &known_bits_cache;
        return true;
    }
};

CVPAnalysis::CVPAnalysis() noexcept = default;
CVPAnalysis::~CVPAnalysis() noexcept = default;
CVPAnalysis::CVPAnalysis(CVPAnalysis &&) noexcept = default;
CVPAnalysis &CVPAnalysis::operator=(CVPAnalysis &&) noexcept = default;

void CVPAnalysis::analyze(FunctionDefinition *def) noexcept {
    if (def == nullptr || !def->is_definition() || def->body_block() == nullptr) {
        clear();
        return;
    }
    auto impl = luisa::make_unique<Impl>(def);
    if (!impl->analyzed) {
        clear();
        return;
    }
    _impl = std::move(impl);
}

void CVPAnalysis::clear() noexcept {
    _impl.reset();
}

bool CVPAnalysis::is_proven_nonzero(
    const Value *value, const BasicBlock *at) const noexcept {
    if (_impl == nullptr || !_impl->analyzed ||
        value == nullptr || at == nullptr) {
        return false;
    }
    detail::cvp_detail::FactState facts;
    if (!_impl->build_facts_at(at, nullptr, facts)) {
        return false;
    }
    return detail::cvp_detail::is_proven_nonzero_with_facts(facts, value);
}

bool CVPAnalysis::is_proven_nonzero(
    const Value *value, const Instruction *at_instruction) const noexcept {
    if (_impl == nullptr || !_impl->analyzed ||
        value == nullptr || at_instruction == nullptr) {
        return false;
    }
    auto *block = const_cast<BasicBlock *>(at_instruction->parent_block());
    if (block == nullptr) { return false; }
    detail::cvp_detail::FactState facts;
    if (!_impl->build_facts_at(block, at_instruction, facts)) {
        return false;
    }
    return detail::cvp_detail::is_proven_nonzero_with_facts(facts, value);
}

bool CVPAnalysis::is_safe_integer_div_or_mod(
    const Value *lhs, const Value *rhs, const BasicBlock *at) const noexcept {
    if (_impl == nullptr || !_impl->analyzed ||
        lhs == nullptr || rhs == nullptr || at == nullptr) {
        return false;
    }
    detail::cvp_detail::FactState facts;
    if (!_impl->build_facts_at(at, nullptr, facts)) {
        return false;
    }
    return detail::cvp_detail::is_safe_integer_div_or_mod_with_facts(
        facts, lhs, rhs);
}

bool CVPAnalysis::is_safe_integer_div_or_mod(
    const Value *lhs, const Value *rhs,
    const Instruction *at_instruction) const noexcept {
    if (_impl == nullptr || !_impl->analyzed ||
        lhs == nullptr || rhs == nullptr || at_instruction == nullptr) {
        return false;
    }
    auto *block = const_cast<BasicBlock *>(at_instruction->parent_block());
    if (block == nullptr) { return false; }
    detail::cvp_detail::FactState facts;
    if (!_impl->build_facts_at(block, at_instruction, facts)) {
        return false;
    }
    return detail::cvp_detail::is_safe_integer_div_or_mod_with_facts(
        facts, lhs, rhs);
}

}// namespace luisa::compute::xir
