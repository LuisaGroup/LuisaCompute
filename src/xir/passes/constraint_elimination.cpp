// Constraint Elimination (difference-constraint solver over dominator tree).

#include <luisa/xir/passes/constraint_elimination.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include <luisa/ast/type.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/user.h>
#include <luisa/xir/value.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace constraint_elimination_detail {

// ---------------------------------------------------------------------------
// Overflow-safe 128-bit signed integer (MSVC x64 has no __int128).
// Two's complement representation: value = hi * 2^64 + lo, lo in [0, 2^64-1].
// ---------------------------------------------------------------------------

struct WideInt {
    int64_t hi{0};
    uint64_t lo{0u};

    static constexpr WideInt from_int64(int64_t v) noexcept {
        return WideInt{v < 0 ? int64_t{-1} : int64_t{0}, static_cast<uint64_t>(v)};
    }
    static constexpr WideInt from_uint64(uint64_t v) noexcept {
        return WideInt{int64_t{0}, v};
    }
    [[nodiscard]] constexpr bool is_negative() const noexcept {
        return hi < 0;
    }
    [[nodiscard]] constexpr bool is_zero() const noexcept {
        return hi == 0 && lo == 0u;
    }
};

[[nodiscard]] static constexpr WideInt wide_add(WideInt a, WideInt b) noexcept {
    uint64_t lo = a.lo + b.lo;
    uint64_t carry = (lo < a.lo) ? 1u : 0u;
    uint64_t hi_bits =
        static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
    return WideInt{std::bit_cast<int64_t>(hi_bits), lo};
}

[[nodiscard]] static constexpr WideInt wide_neg(WideInt a) noexcept {
    if (a.lo == 0u) {
        uint64_t hi_bits = uint64_t{0u} - static_cast<uint64_t>(a.hi);
        return WideInt{std::bit_cast<int64_t>(hi_bits), 0u};
    }
    uint64_t lo = uint64_t{0u} - a.lo;
    uint64_t hi_bits =
        uint64_t{0u} - static_cast<uint64_t>(a.hi) - 1u;
    return WideInt{std::bit_cast<int64_t>(hi_bits), lo};
}

[[nodiscard]] static constexpr WideInt wide_sub(WideInt a, WideInt b) noexcept {
    return wide_add(a, wide_neg(b));
}

[[nodiscard]] static constexpr bool wide_lt(WideInt a, WideInt b) noexcept {
    if (a.hi != b.hi) { return a.hi < b.hi; }
    return a.lo < b.lo;
}

[[nodiscard]] static constexpr bool wide_eq(WideInt a, WideInt b) noexcept {
    return a.hi == b.hi && a.lo == b.lo;
}

[[nodiscard]] static constexpr bool wide_le(WideInt a, WideInt b) noexcept {
    return !wide_lt(b, a);
}

// ---------------------------------------------------------------------------
// Scalar integer domain description
// ---------------------------------------------------------------------------

struct IntDomain {
    bool is_unsigned{false};
    uint32_t bit_width{0u};
    int64_t s_min{0};
    int64_t s_max{0};
    uint64_t u_max{0u};
    WideInt min_value{};
    WideInt max_value{};
};

[[nodiscard]] static uint64_t width_mask_for(uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] static int64_t sign_extend_bits(
    uint64_t bits, uint32_t width) noexcept {
    if (width == 0u) { return 0; }
    if (width >= 64u) {
        int64_t result = 0;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }
    auto mask = width_mask_for(width);
    bits &= mask;
    auto sign_bit = uint64_t{1u} << (width - 1u);
    if ((bits & sign_bit) != 0u) { bits |= ~mask; }
    int64_t result = 0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

[[nodiscard]] static bool int_domain_of(
    const Type *type, IntDomain &domain) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    if (type->is_int8()) {
        domain = {false, 8u, -128, 127, 255u,
                  WideInt::from_int64(-128),
                  WideInt::from_int64(127)};
        return true;
    }
    if (type->is_uint8()) {
        domain = {true, 8u, 0, 255, 255u,
                  WideInt::from_uint64(0u),
                  WideInt::from_uint64(255u)};
        return true;
    }
    if (type->is_int16()) {
        domain = {false, 16u, -32768, 32767, 65535u,
                  WideInt::from_int64(-32768),
                  WideInt::from_int64(32767)};
        return true;
    }
    if (type->is_uint16()) {
        domain = {true, 16u, 0, 65535, 65535u,
                  WideInt::from_uint64(0u),
                  WideInt::from_uint64(65535u)};
        return true;
    }
    if (type->is_int32()) {
        domain = {false, 32u,
                  std::numeric_limits<int32_t>::min(),
                  std::numeric_limits<int32_t>::max(),
                  std::numeric_limits<uint32_t>::max(),
                  WideInt::from_int64(std::numeric_limits<int32_t>::min()),
                  WideInt::from_int64(std::numeric_limits<int32_t>::max())};
        return true;
    }
    if (type->is_uint32()) {
        domain = {true, 32u, 0,
                  std::numeric_limits<int32_t>::max(),
                  std::numeric_limits<uint32_t>::max(),
                  WideInt::from_uint64(0u),
                  WideInt::from_uint64(std::numeric_limits<uint32_t>::max())};
        return true;
    }
    if (type->is_int64()) {
        domain = {false, 64u,
                  std::numeric_limits<int64_t>::min(),
                  std::numeric_limits<int64_t>::max(),
                  std::numeric_limits<uint64_t>::max(),
                  WideInt::from_int64(std::numeric_limits<int64_t>::min()),
                  WideInt::from_int64(std::numeric_limits<int64_t>::max())};
        return true;
    }
    if (type->is_uint64()) {
        domain = {true, 64u, 0,
                  std::numeric_limits<int64_t>::max(),
                  std::numeric_limits<uint64_t>::max(),
                  WideInt::from_uint64(0u),
                  WideInt::from_uint64(std::numeric_limits<uint64_t>::max())};
        return true;
    }
    return false;
}

[[nodiscard]] static bool decode_int_constant(
    const Constant *constant, const IntDomain &domain,
    WideInt &out) noexcept {
    if (constant == nullptr || constant->type() == nullptr ||
        constant->data() == nullptr) {
        return false;
    }
    auto *type = constant->type();
    auto *data = constant->data();
    if (domain.is_unsigned) {
        if (type->is_uint8()) {
            uint8_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            out = WideInt::from_uint64(v);
            return true;
        }
        if (type->is_uint16()) {
            uint16_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            out = WideInt::from_uint64(v);
            return true;
        }
        if (type->is_uint32()) {
            uint32_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            out = WideInt::from_uint64(v);
            return true;
        }
        if (type->is_uint64()) {
            uint64_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            out = WideInt::from_uint64(v);
            return true;
        }
        return false;
    }
    if (type->is_int8()) {
        int8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = WideInt::from_int64(v);
        return true;
    }
    if (type->is_int16()) {
        int16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = WideInt::from_int64(v);
        return true;
    }
    if (type->is_int32()) {
        int32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = WideInt::from_int64(v);
        return true;
    }
    if (type->is_int64()) {
        int64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        out = WideInt::from_int64(v);
        return true;
    }
    return false;
}

[[nodiscard]] static bool decode_constant_bits_any(
    const Constant *constant, uint64_t &bits) noexcept {
    if (constant == nullptr || constant->type() == nullptr ||
        constant->data() == nullptr) {
        return false;
    }
    auto *type = constant->type();
    auto *data = constant->data();
    if (type->is_int8()) {
        int8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = static_cast<uint8_t>(v);
        return true;
    }
    if (type->is_uint8()) {
        uint8_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = v;
        return true;
    }
    if (type->is_int16()) {
        int16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = static_cast<uint16_t>(v);
        return true;
    }
    if (type->is_uint16()) {
        uint16_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = v;
        return true;
    }
    if (type->is_int32()) {
        int32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = static_cast<uint32_t>(v);
        return true;
    }
    if (type->is_uint32()) {
        uint32_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = v;
        return true;
    }
    if (type->is_int64()) {
        int64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = static_cast<uint64_t>(v);
        return true;
    }
    if (type->is_uint64()) {
        uint64_t v = 0;
        std::memcpy(&v, data, sizeof(v));
        bits = v;
        return true;
    }
    return false;
}

[[nodiscard]] static bool is_comparison_arithmetic_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static ArithmeticOp negate_comparison_arithmetic_op(
    ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
            return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_LESS_EQUAL:
            return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER:
            return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_EQUAL:
            return ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return ArithmeticOp::BINARY_EQUAL;
        default:
            return op;
    }
}

[[nodiscard]] static bool is_undefined_base(const Value *value) noexcept {
    return value != nullptr &&
           value->derived_value_tag() == DerivedValueTag::UNDEFINED;
}

// ---------------------------------------------------------------------------
// KnownBits interval helpers
// ---------------------------------------------------------------------------

[[nodiscard]] static int64_t known_bits_signed_max(
    const KnownBits &known, uint32_t width) noexcept {
    auto mask = width_mask_for(width);
    auto unknown = (~(known.zero | known.one)) & mask;
    auto sign_mask = uint64_t{1u} << (width - 1u);
    auto max_bits = (known.one | (unknown & ~sign_mask)) & mask;
    return sign_extend_bits(max_bits, width);
}

[[nodiscard]] static int64_t known_bits_signed_min(
    const KnownBits &known, uint32_t width) noexcept {
    auto mask = width_mask_for(width);
    auto unknown = (~(known.zero | known.one)) & mask;
    auto sign_mask = uint64_t{1u} << (width - 1u);
    auto min_bits = (known.one | (unknown & sign_mask)) & mask;
    return sign_extend_bits(min_bits, width);
}

// ---------------------------------------------------------------------------
// SCEV provider (lazily analyzed only when no-wrap checks need it)
// ---------------------------------------------------------------------------

class SCEVProvider {

private:
    FunctionDefinition *_def{nullptr};
    luisa::unique_ptr<SCEVAnalysis> _analysis;
    bool _attempted{false};
    bool _available{false};

public:
    explicit SCEVProvider(FunctionDefinition *def) noexcept : _def{def} {}

    [[nodiscard]] const SCEV *get(const Value *value) noexcept {
        if (!_attempted) {
            _attempted = true;
            if (_def != nullptr && _def->body_block() != nullptr) {
                _analysis = luisa::make_unique<SCEVAnalysis>();
                auto info = _analysis->analyze(_def);
                _available = info.succeeded() && _analysis->is_current();
            }
        }
        if (!_available || value == nullptr ||
            !value->isa<Instruction>()) {
            return nullptr;
        }
        return _analysis->get(value);
    }
};

// ---------------------------------------------------------------------------
// Scoped difference-constraint system
// ---------------------------------------------------------------------------

class DifferenceSystem {

public:
    struct Edge {
        uint32_t from{0u};
        uint32_t to{0u};
        WideInt weight{};
    };
    struct Variable {
        const Value *value{nullptr};
        IntDomain domain{};
    };
    struct ScopeMark {
        size_t variable_count{0u};
        size_t edge_count{0u};
        size_t explicit_count{0u};
    };

private:
    struct SourceCache {
        uint64_t version{0u};
        bool valid{false};
        luisa::vector<WideInt> dist;
        luisa::vector<uint8_t> reachable;
    };

    uint32_t _max_variables{32u};
    uint32_t _max_constraints{64u};
    luisa::vector<Variable> _variables;
    luisa::unordered_map<const Value *, uint32_t> _variable_by_value;
    luisa::vector<Edge> _edges;
    size_t _explicit_count{0u};
    uint64_t _version{1u};
    mutable luisa::vector<SourceCache> _source_cache;
    mutable uint64_t _negative_cycle_checked_version{0u};
    mutable bool _has_negative_cycle{false};

    void bump_version() noexcept { ++_version; }

public:
    DifferenceSystem(uint32_t max_variables, uint32_t max_constraints) noexcept
        : _max_variables{max_variables},
          _max_constraints{max_constraints} {}

    [[nodiscard]] uint32_t node_count() const noexcept {
        return static_cast<uint32_t>(_variables.size() + 1u);
    }

    // Returns 0 for the zero node (nullptr), UINT32_MAX for unregistered.
    [[nodiscard]] uint32_t find_node(const Value *value) const noexcept {
        if (value == nullptr) { return 0u; }
        auto iter = _variable_by_value.find(value);
        return iter == _variable_by_value.end() ? std::numeric_limits<uint32_t>::max() :
                                                  iter->second;
    }

    [[nodiscard]] bool is_registered(const Value *value) const noexcept {
        return value == nullptr || _variable_by_value.contains(value);
    }

    [[nodiscard]] size_t variable_count() const noexcept {
        return _variables.size();
    }

    [[nodiscard]] ScopeMark push_scope() const noexcept {
        return ScopeMark{_variables.size(), _edges.size(), _explicit_count};
    }

    void pop_scope(ScopeMark mark) noexcept {
        if (_variables.size() == mark.variable_count &&
            _edges.size() == mark.edge_count &&
            _explicit_count == mark.explicit_count) {
            return;
        }
        while (_variables.size() > mark.variable_count) {
            _variable_by_value.erase(_variables.back().value);
            _variables.pop_back();
        }
        _edges.resize(mark.edge_count);
        _explicit_count = mark.explicit_count;
        bump_version();
    }

    [[nodiscard]] bool can_add_constraints(size_t count) const noexcept {
        return _explicit_count + count <=
               static_cast<size_t>(_max_constraints);
    }

    [[nodiscard]] uint32_t max_variables() const noexcept {
        return _max_variables;
    }

    [[nodiscard]] bool ensure_variable(
        const Value *value, const IntDomain &domain,
        uint32_t &node) noexcept {
        if (value == nullptr) {
            node = 0u;
            return true;
        }
        if (auto iter = _variable_by_value.find(value);
            iter != _variable_by_value.end()) {
            node = iter->second;
            return true;
        }
        if (_variables.size() >= static_cast<size_t>(_max_variables)) {
            return false;
        }
        node = static_cast<uint32_t>(_variables.size() + 1u);
        _variables.push_back(Variable{value, domain});
        _variable_by_value.emplace(value, node);
        // Implicit mathematical domain bounds:
        //   value(v) - value(zero) <= max  => edge 0 -> v
        //   value(zero) - value(v) <= -min => edge v -> 0
        _edges.push_back(Edge{0u, node, domain.max_value});
        _edges.push_back(Edge{node, 0u, wide_neg(domain.min_value)});
        bump_version();
        return true;
    }

    // Edge `from -> to` with weight `w` encodes value(to) - value(from) <= w.
    void add_explicit_constraint(
        uint32_t from, uint32_t to, WideInt weight) noexcept {
        if (!can_add_constraints(1u)) { return; }
        _edges.push_back(Edge{from, to, weight});
        ++_explicit_count;
        bump_version();
    }

private:
    void ensure_negative_cycle_checked() const noexcept {
        if (_negative_cycle_checked_version == _version) { return; }
        size_t n = _variables.size() + 1u;
        luisa::vector<WideInt> dist(n, WideInt{});
        auto changed = false;
        for (size_t iteration = 0u; iteration < n; ++iteration) {
            changed = false;
            for (auto &&edge : _edges) {
                auto candidate = wide_add(dist[edge.from], edge.weight);
                if (wide_lt(candidate, dist[edge.to])) {
                    dist[edge.to] = candidate;
                    changed = true;
                }
            }
            if (!changed) { break; }
        }
        _has_negative_cycle = changed;
        _negative_cycle_checked_version = _version;
    }

public:
    // Tightest proven upper bound on value(to) - value(from).
    [[nodiscard]] bool shortest_path(
        uint32_t from, uint32_t to, WideInt &out) const noexcept {
        ensure_negative_cycle_checked();
        if (_has_negative_cycle) { return false; }
        size_t n = _variables.size() + 1u;
        if (from >= n || to >= n) { return false; }
        if (_source_cache.size() < n) {
            _source_cache.resize(n);
        }
        auto &cache = _source_cache[from];
        if (!cache.valid || cache.version != _version ||
            cache.dist.size() != n) {
            cache.dist.assign(n, WideInt{});
            cache.reachable.assign(n, 0u);
            cache.dist[from] = WideInt{};
            cache.reachable[from] = 1u;
            for (size_t iteration = 0u; iteration + 1u < n; ++iteration) {
                auto changed = false;
                for (auto &&edge : _edges) {
                    if (cache.reachable[edge.from] == 0u) { continue; }
                    auto candidate =
                        wide_add(cache.dist[edge.from], edge.weight);
                    if (cache.reachable[edge.to] == 0u ||
                        wide_lt(candidate, cache.dist[edge.to])) {
                        cache.dist[edge.to] = candidate;
                        cache.reachable[edge.to] = 1u;
                        changed = true;
                    }
                }
                if (!changed) { break; }
            }
            cache.version = _version;
            cache.valid = true;
        }
        if (cache.reachable[to] == 0u) { return false; }
        out = cache.dist[to];
        return true;
    }
};

// ---------------------------------------------------------------------------
// Exclusive-edge check (same contract as CVP)
// ---------------------------------------------------------------------------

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
// Dominator-tree constraint-elimination walker
// ---------------------------------------------------------------------------

struct AffineValue {
    const Value *base{nullptr};// nullptr denotes the mathematical zero node
    WideInt offset{};
    bool valid{false};
};

class ConstraintEliminationWalker {

private:
    Module *_module{nullptr};
    FunctionDefinition *_def{nullptr};
    const DomTree *_dom_tree{nullptr};
    ConstraintEliminationOptions _options{};
    ConstraintEliminationInfo *_info{nullptr};

    DifferenceSystem _signed_system;
    DifferenceSystem _unsigned_system;
    SCEVProvider _scev_provider;
    luisa::unordered_map<const Value *, KnownBits> _known_bits_cache;
    luisa::unordered_set<Instruction *> _erased;
    luisa::vector<Instruction *> _deferred_erasure;

private:
    [[nodiscard]] DifferenceSystem &system_for(const IntDomain &domain) noexcept {
        return domain.is_unsigned ? _unsigned_system : _signed_system;
    }
    [[nodiscard]] const DifferenceSystem &system_for(
        const IntDomain &domain) const noexcept {
        return domain.is_unsigned ? _unsigned_system : _signed_system;
    }

    [[nodiscard]] KnownBits known_bits_of(const Value *value) noexcept {
        if (auto iter = _known_bits_cache.find(value);
            iter != _known_bits_cache.end()) {
            return iter->second;
        }
        auto known = compute_known_bits(value);
        _known_bits_cache.emplace(value, known);
        return known;
    }

    [[nodiscard]] bool system_proves_le(
        const Value *value, const WideInt &bound,
        const IntDomain &domain) noexcept {
        auto &system = system_for(domain);
        auto node = system.find_node(value);
        if (node == std::numeric_limits<uint32_t>::max()) { return false; }
        WideInt dist{};
        if (!system.shortest_path(0u, node, dist)) { return false; }
        return wide_le(dist, bound);
    }

    [[nodiscard]] bool system_proves_ge(
        const Value *value, const WideInt &bound,
        const IntDomain &domain) noexcept {
        auto &system = system_for(domain);
        auto node = system.find_node(value);
        if (node == std::numeric_limits<uint32_t>::max()) { return false; }
        WideInt dist{};
        if (!system.shortest_path(node, 0u, dist)) { return false; }
        return !wide_lt(wide_neg(dist), bound);
    }

    [[nodiscard]] bool known_bits_proves_le(
        const Value *value, const WideInt &bound,
        const IntDomain &domain) noexcept {
        auto known = known_bits_of(value);
        if (known.bit_width != domain.bit_width || known.has_conflict()) {
            return false;
        }
        if (domain.is_unsigned) {
            auto max_bits = (~known.zero) & width_mask_for(domain.bit_width);
            return wide_le(WideInt::from_uint64(max_bits), bound);
        }
        auto max_signed = known_bits_signed_max(known, domain.bit_width);
        return wide_le(WideInt::from_int64(max_signed), bound);
    }

    [[nodiscard]] bool known_bits_proves_ge(
        const Value *value, const WideInt &bound,
        const IntDomain &domain) noexcept {
        auto known = known_bits_of(value);
        if (known.bit_width != domain.bit_width || known.has_conflict()) {
            return false;
        }
        if (domain.is_unsigned) {
            auto min_bits = known.one & width_mask_for(domain.bit_width);
            return !wide_lt(WideInt::from_uint64(min_bits), bound);
        }
        auto min_signed = known_bits_signed_min(known, domain.bit_width);
        return !wide_lt(WideInt::from_int64(min_signed), bound);
    }

    [[nodiscard]] static bool decode_scev_constant_signed(
        const SCEV *scev, const IntDomain &domain, int64_t &out) noexcept {
        if (scev == nullptr || scev->kind() != SCEV::Kind::CONSTANT) {
            return false;
        }
        auto *constant =
            static_cast<const SCEVConstant *>(scev)->constant();
        if (constant == nullptr || constant->type() == nullptr ||
            constant->type()->size() * 8u != domain.bit_width ||
            constant->type()->is_uint() != domain.is_unsigned) {
            return false;
        }
        uint64_t bits = 0u;
        if (!decode_constant_bits_any(constant, bits)) { return false; }
        out = sign_extend_bits(bits, domain.bit_width);
        return true;
    }

    // `offset` is the mathematical offset applied to `other` (e.g. `other + C`
    // decomposes with `offset = C`; `other - C` decomposes with `offset = -C`).
    // A `SCEVAddRec` on a loop induction PHI only guarantees no-wrap for the
    // recurrence step itself inside the loop (never for arbitrary `phi + C`
    // evaluated in the header before the exit check or after the loop exits).
    [[nodiscard]] bool is_loop_recurrence_step(
        const Value *other, const Value *expr,
        const SCEVAddRec *rec) const noexcept {
        if (other == nullptr || expr == nullptr || rec == nullptr) {
            return false;
        }
        if (!other->isa<PhiInst>() || !expr->isa<Instruction>()) {
            return false;
        }
        auto *phi = static_cast<const PhiInst *>(other);
        auto *header = rec->loop_header();
        if (header == nullptr || phi->parent_block() != header) {
            return false;
        }
        auto *expr_inst = static_cast<const Instruction *>(expr);
        auto *expr_block = const_cast<BasicBlock *>(expr_inst->parent_block());
        if (expr_block == nullptr ||
            !_dom_tree->contains(header) ||
            !_dom_tree->contains(expr_block) ||
            !_dom_tree->dominates(header, expr_block)) {
            return false;
        }
        // Only treat `expr` as the proven no-wrap step when it is an actual
        // backedge incoming of `phi` from a latch dominated by `header`.
        // For multi-block header-tested loops the latch is strictly dominated
        // by `header` (not `header` itself, where an increment before the exit
        // branch could wrap on the exit iteration).
        auto is_header_tested =
            header->terminator() != nullptr &&
            header->terminator()->isa<ConditionalBranchInst>() &&
            expr_block == header;
        if (is_header_tested) {
            // Single-block loop: only safe when the terminator does not exit
            // before `expr` wraps; be conservative unless `expr_block != header`.
            return false;
        }
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            auto *incoming_block = const_cast<BasicBlock *>(incoming.block);
            if (incoming.value == expr && incoming_block != nullptr &&
                _dom_tree->contains(incoming_block) &&
                _dom_tree->dominates(header, incoming_block)) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool scev_proves_no_wrap(
        const Value *other, const Value *expr, const WideInt &offset,
        const IntDomain &domain) noexcept {
        if (domain.is_unsigned) {
            if (offset.is_negative() || offset.is_zero()) { return false; }
            if (auto *scev = _scev_provider.get(other);
                scev != nullptr && scev->kind() == SCEV::Kind::ADD_REC) {
                auto *rec = static_cast<const SCEVAddRec *>(scev);
                if (!rec->has_nuw()) { return false; }
                if (!is_loop_recurrence_step(other, expr, rec)) {
                    return false;
                }
                int64_t stride = 0;
                if (!decode_scev_constant_signed(rec->stride(), domain, stride)) {
                    return false;
                }
                if (stride <= 0) { return false; }
                return wide_eq(offset, WideInt::from_int64(stride));
            }
            return false;
        }
        if (auto *scev = _scev_provider.get(other);
            scev != nullptr && scev->kind() == SCEV::Kind::ADD_REC) {
            auto *rec = static_cast<const SCEVAddRec *>(scev);
            if (!rec->has_nsw()) { return false; }
            if (!is_loop_recurrence_step(other, expr, rec)) {
                return false;
            }
            int64_t stride = 0;
            if (!decode_scev_constant_signed(rec->stride(), domain, stride)) {
                return false;
            }
            auto stride_wide = WideInt::from_int64(stride);
            return wide_eq(offset, stride_wide);
        }
        return false;
    }

    [[nodiscard]] bool proves_no_wrap(
        const Value *other, const Value *expr, const WideInt &offset,
        const IntDomain &domain) noexcept {
        if (offset.is_zero()) { return true; }
        if (domain.is_unsigned) {
            if (offset.is_negative()) {
                // Need other >= -offset (no unsigned underflow).
                auto lower = wide_neg(offset);
                if (system_proves_ge(other, lower, domain)) { return true; }
                if (known_bits_proves_ge(other, lower, domain)) { return true; }
                return false;
            }
            // Need other <= type_max - offset (no unsigned overflow).
            auto upper = wide_sub(domain.max_value, offset);
            if (system_proves_le(other, upper, domain)) { return true; }
            if (known_bits_proves_le(other, upper, domain)) { return true; }
            return scev_proves_no_wrap(other, expr, offset, domain);
        }
        if (!offset.is_negative()) {
            // Need other <= type_max - offset.
            auto upper = wide_sub(domain.max_value, offset);
            if (system_proves_le(other, upper, domain)) { return true; }
            if (known_bits_proves_le(other, upper, domain)) { return true; }
            return scev_proves_no_wrap(other, expr, offset, domain);
        }
        // Need other >= type_min - offset.
        auto lower = wide_sub(domain.min_value, offset);
        if (system_proves_ge(other, lower, domain)) { return true; }
        if (known_bits_proves_ge(other, lower, domain)) { return true; }
        return scev_proves_no_wrap(other, expr, offset, domain);
    }

    [[nodiscard]] AffineValue decompose_affine(
        const Value *value, const IntDomain &domain) noexcept {
        AffineValue result;
        if (value == nullptr || value->type() == nullptr) { return result; }
        IntDomain actual;
        if (!int_domain_of(value->type(), actual) ||
            actual.is_unsigned != domain.is_unsigned ||
            actual.bit_width != domain.bit_width) {
            return result;
        }
        if (value->isa<Constant>()) {
            WideInt constant_value;
            if (!decode_int_constant(
                    static_cast<const Constant *>(value), domain,
                    constant_value)) {
                return result;
            }
            result.base = nullptr;
            result.offset = constant_value;
            result.valid = true;
            return result;
        }
        auto plain_base = [&]() noexcept {
            result.base = value;
            result.offset = WideInt{};
            result.valid = true;
            return result;
        };
        if (!value->isa<ArithmeticInst>()) { return plain_base(); }
        auto *arith = static_cast<const ArithmeticInst *>(value);
        if (arith->operand_count() != 2u) { return plain_base(); }
        auto op = arith->op();
        if (op != ArithmeticOp::BINARY_ADD &&
            op != ArithmeticOp::BINARY_SUB) {
            return plain_base();
        }
        auto *op0 = arith->operand(0u);
        auto *op1 = arith->operand(1u);
        if (op0 == nullptr || op1 == nullptr ||
            op0->type() != value->type() ||
            op1->type() != value->type()) {
            return plain_base();
        }
        const Value *other = nullptr;
        const Constant *constant = nullptr;
        if (op == ArithmeticOp::BINARY_ADD) {
            if (op1->isa<Constant>() && !op0->isa<Constant>()) {
                other = op0;
                constant = static_cast<const Constant *>(op1);
            } else if (op0->isa<Constant>() && !op1->isa<Constant>()) {
                other = op1;
                constant = static_cast<const Constant *>(op0);
            } else {
                return plain_base();
            }
        } else if (op1->isa<Constant>() && !op0->isa<Constant>()) {
            other = op0;
            constant = static_cast<const Constant *>(op1);
        } else {
            return plain_base();
        }
        WideInt constant_offset;
        if (!decode_int_constant(constant, domain, constant_offset)) {
            return plain_base();
        }
        if (constant_offset.is_zero()) {
            result.base = other;
            result.offset = WideInt{};
            result.valid = true;
            return result;
        }
        auto offset = op == ArithmeticOp::BINARY_SUB ?
                          wide_neg(constant_offset) :
                          constant_offset;
        if (!proves_no_wrap(other, value, offset, domain)) {
            return plain_base();
        }
        result.base = other;
        result.offset = offset;
        result.valid = true;
        return result;
    }

    void add_comparison_fact(
        ArithmeticOp op, const Value *lhs, const Value *rhs) noexcept {
        if (lhs == nullptr || rhs == nullptr) { return; }
        auto *operand_type = lhs->type();
        if (operand_type == nullptr || operand_type != rhs->type()) {
            return;
        }
        IntDomain domain;
        if (!int_domain_of(operand_type, domain)) { return; }
        if (lhs == rhs) { return; }
        size_t needed_edges = 0u;
        switch (op) {
            case ArithmeticOp::BINARY_LESS:
            case ArithmeticOp::BINARY_LESS_EQUAL:
            case ArithmeticOp::BINARY_GREATER:
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                needed_edges = 1u;
                break;
            case ArithmeticOp::BINARY_EQUAL:
                needed_edges = 2u;
                break;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                // A disjunction cannot be represented as difference edges.
                return;
            default:
                return;
        }
        auto &system = system_for(domain);
        auto lhs_affine = decompose_affine(lhs, domain);
        auto rhs_affine = decompose_affine(rhs, domain);
        if (!lhs_affine.valid || !rhs_affine.valid) { return; }
        if (is_undefined_base(lhs_affine.base) ||
            is_undefined_base(rhs_affine.base)) {
            return;
        }
        if (!system.can_add_constraints(needed_edges)) { return; }
        const Value *bases[2] = {lhs_affine.base, rhs_affine.base};
        size_t new_variables = 0u;
        for (size_t i = 0u; i < 2u; ++i) {
            auto *base = bases[i];
            if (base == nullptr || system.is_registered(base)) { continue; }
            auto duplicate = false;
            for (size_t j = 0u; j < i; ++j) {
                if (bases[j] == base) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) { ++new_variables; }
        }
        if (system.variable_count() + new_variables >
            static_cast<size_t>(_options.max_variables)) {
            return;
        }
        uint32_t lhs_node = 0u;
        uint32_t rhs_node = 0u;
        if (!system.ensure_variable(lhs_affine.base, domain, lhs_node)) {
            return;
        }
        if (!system.ensure_variable(rhs_affine.base, domain, rhs_node)) {
            return;
        }
        auto k = wide_sub(lhs_affine.offset, rhs_affine.offset);
        switch (op) {
            case ArithmeticOp::BINARY_LESS:
                // lhs - rhs <= -1  <=>  L - R <= -1 - k
                system.add_explicit_constraint(
                    rhs_node, lhs_node,
                    wide_sub(WideInt::from_int64(-1), k));
                break;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                // lhs - rhs <= 0  <=>  L - R <= -k
                system.add_explicit_constraint(
                    rhs_node, lhs_node, wide_neg(k));
                break;
            case ArithmeticOp::BINARY_GREATER:
                // rhs - lhs <= -1  <=>  R - L <= k - 1
                system.add_explicit_constraint(
                    lhs_node, rhs_node,
                    wide_sub(k, WideInt::from_int64(1)));
                break;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                // rhs - lhs <= 0  <=>  R - L <= k
                system.add_explicit_constraint(
                    lhs_node, rhs_node, k);
                break;
            case ArithmeticOp::BINARY_EQUAL:
                system.add_explicit_constraint(
                    rhs_node, lhs_node, wide_neg(k));
                system.add_explicit_constraint(
                    lhs_node, rhs_node, k);
                break;
            default:
                break;
        }
    }

    [[nodiscard]] luisa::optional<bool> query_comparison(
        ArithmeticOp op, const Value *lhs, const Value *rhs) noexcept {
        if (lhs == nullptr || rhs == nullptr) { return luisa::nullopt; }
        auto *operand_type = lhs->type();
        if (operand_type == nullptr || operand_type != rhs->type()) {
            return luisa::nullopt;
        }
        IntDomain domain;
        if (!int_domain_of(operand_type, domain)) { return luisa::nullopt; }
        if (!is_comparison_arithmetic_op(op)) { return luisa::nullopt; }
        if (lhs == rhs) {
            switch (op) {
                case ArithmeticOp::BINARY_LESS:
                case ArithmeticOp::BINARY_GREATER:
                case ArithmeticOp::BINARY_NOT_EQUAL:
                    return false;
                case ArithmeticOp::BINARY_LESS_EQUAL:
                case ArithmeticOp::BINARY_GREATER_EQUAL:
                case ArithmeticOp::BINARY_EQUAL:
                    return true;
                default:
                    return luisa::nullopt;
            }
        }
        auto lhs_affine = decompose_affine(lhs, domain);
        auto rhs_affine = decompose_affine(rhs, domain);
        if (!lhs_affine.valid || !rhs_affine.valid) {
            return luisa::nullopt;
        }
        if (is_undefined_base(lhs_affine.base) ||
            is_undefined_base(rhs_affine.base)) {
            return luisa::nullopt;
        }
        auto k = wide_sub(lhs_affine.offset, rhs_affine.offset);
        auto have_lr = false;
        auto have_rl = false;
        WideInt d_lr{};
        WideInt d_rl{};
        if (lhs_affine.base == rhs_affine.base) {
            have_lr = true;
            have_rl = true;
            d_lr = WideInt{};
            d_rl = WideInt{};
        } else {
            auto &system = system_for(domain);
            auto lhs_node = system.find_node(lhs_affine.base);
            auto rhs_node = system.find_node(rhs_affine.base);
            if (lhs_node != std::numeric_limits<uint32_t>::max() &&
                rhs_node != std::numeric_limits<uint32_t>::max()) {
                // L - R <= d_lr via path R -> L.
                have_lr = system.shortest_path(rhs_node, lhs_node, d_lr);
                // R - L <= d_rl via path L -> R.
                have_rl = system.shortest_path(lhs_node, rhs_node, d_rl);
            }
        }
        auto implied_lhs_le_rhs = [&]() noexcept {
            // (L - R) + k <= 0
            return have_lr && wide_le(wide_add(d_lr, k), WideInt{});
        };
        auto implied_lhs_lt_rhs = [&]() noexcept {
            // (L - R) + k <= -1
            return have_lr &&
                   wide_le(wide_add(d_lr, k), WideInt::from_int64(-1));
        };
        auto implied_lhs_ge_rhs = [&]() noexcept {
            // (R - L) - k <= 0
            return have_rl && wide_le(wide_sub(d_rl, k), WideInt{});
        };
        auto implied_lhs_gt_rhs = [&]() noexcept {
            // (R - L) - k <= -1
            return have_rl &&
                   wide_le(wide_sub(d_rl, k), WideInt::from_int64(-1));
        };
        switch (op) {
            case ArithmeticOp::BINARY_LESS:
                if (implied_lhs_lt_rhs()) { return true; }
                if (implied_lhs_ge_rhs()) { return false; }
                return luisa::nullopt;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                if (implied_lhs_le_rhs()) { return true; }
                if (implied_lhs_gt_rhs()) { return false; }
                return luisa::nullopt;
            case ArithmeticOp::BINARY_GREATER:
                if (implied_lhs_gt_rhs()) { return true; }
                if (implied_lhs_le_rhs()) { return false; }
                return luisa::nullopt;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                if (implied_lhs_ge_rhs()) { return true; }
                if (implied_lhs_lt_rhs()) { return false; }
                return luisa::nullopt;
            case ArithmeticOp::BINARY_EQUAL:
                if (implied_lhs_le_rhs() && implied_lhs_ge_rhs()) {
                    return true;
                }
                if (implied_lhs_lt_rhs() || implied_lhs_gt_rhs()) {
                    return false;
                }
                return luisa::nullopt;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                if (implied_lhs_lt_rhs() || implied_lhs_gt_rhs()) {
                    return true;
                }
                if (implied_lhs_le_rhs() && implied_lhs_ge_rhs()) {
                    return false;
                }
                return luisa::nullopt;
            default:
                return luisa::nullopt;
        }
    }

    void record_truth_facts(
        const Value *value, bool truth, int depth) noexcept {
        if (value == nullptr || depth > 8) { return; }
        auto *type = value->type();
        if (type == nullptr || !type->is_scalar() || !type->is_bool()) {
            return;
        }
        if (!value->isa<Instruction>()) { return; }
        auto *inst = static_cast<const Instruction *>(value);
        if (!inst->isa<ArithmeticInst>()) { return; }
        auto *arith = static_cast<const ArithmeticInst *>(inst);
        auto op = arith->op();
        auto count = arith->operand_count();
        if ((truth && op == ArithmeticOp::BINARY_BIT_AND) ||
            (!truth && op == ArithmeticOp::BINARY_BIT_OR)) {
            if (count != 2u) { return; }
            record_truth_facts(arith->operand(0u), truth, depth + 1);
            record_truth_facts(arith->operand(1u), truth, depth + 1);
            return;
        }
        if (op == ArithmeticOp::UNARY_BIT_NOT && count == 1u) {
            record_truth_facts(arith->operand(0u), !truth, depth + 1);
            return;
        }
        if (!is_comparison_arithmetic_op(op) || count != 2u) { return; }
        auto *lhs = arith->operand(0u);
        auto *rhs = arith->operand(1u);
        if (lhs == nullptr || rhs == nullptr) { return; }
        auto *operand_type = lhs->type();
        if (operand_type == nullptr || operand_type != rhs->type()) {
            return;
        }
        IntDomain domain;
        if (!int_domain_of(operand_type, domain)) { return; }
        auto effective = truth ? op : negate_comparison_arithmetic_op(op);
        add_comparison_fact(effective, lhs, rhs);
    }

    void apply_conditional_edge(
        const Value *condition, BasicBlock *true_block,
        BasicBlock *false_block, BasicBlock *merge_block,
        BasicBlock *header, BasicBlock *target) noexcept {
        if (condition == nullptr || true_block == false_block) { return; }
        bool truth = false;
        if (target == true_block) {
            truth = true;
        } else if (target != false_block) {
            return;
        }
        if (!condition_edge_is_exclusive_entry(
                header, target, merge_block, *_dom_tree)) {
            return;
        }
        record_truth_facts(condition, truth, 0);
    }

    void apply_edge_facts(
        BasicBlock *header, BasicBlock *target) noexcept {
        if (header == nullptr || target == nullptr || header == target) {
            return;
        }
        if (!header->is_terminated()) { return; }
        auto *terminator = header->terminator();
        if (terminator == nullptr) { return; }
        if (terminator->isa<ConditionalBranchInst>()) {
            auto *branch =
                static_cast<ConditionalBranchInst *>(terminator);
            apply_conditional_edge(
                branch->condition(), branch->true_block(),
                branch->false_block(), nullptr, header, target);
        } else if (terminator->isa<IfInst>()) {
            auto *if_inst = static_cast<IfInst *>(terminator);
            apply_conditional_edge(
                if_inst->condition(), if_inst->true_block(),
                if_inst->false_block(), if_inst->merge_block(),
                header, target);
        }
    }

    void defer_erase(Instruction *inst) noexcept {
        if (inst == nullptr) { return; }
        _erased.emplace(inst);
        _deferred_erasure.emplace_back(inst);
    }

    void process_arithmetic(ArithmeticInst *arith) noexcept {
        if (arith == nullptr || !arith->is_linked()) { return; }
        auto *type = arith->type();
        if (type == nullptr || !type->is_scalar()) { return; }
        auto op = arith->op();
        auto count = arith->operand_count();
        if (is_comparison_arithmetic_op(op) && count == 2u &&
            type->is_bool()) {
            if (!arith->metadata_list().empty()) { return; }
            auto result = query_comparison(
                op, arith->operand(0u), arith->operand(1u));
            if (!result.has_value()) { return; }
            bool value = *result;
            auto *constant = _module->create_constant(type, &value);
            if (constant == nullptr || constant->type() != type) {
                return;
            }
            arith->replace_all_uses_with(constant);
            ++_info->eliminated_comparison_count;
            defer_erase(arith);
            return;
        }
        if ((op == ArithmeticOp::MIN || op == ArithmeticOp::MAX) &&
            count == 2u) {
            auto *x = arith->operand(0u);
            auto *y = arith->operand(1u);
            if (x == nullptr || y == nullptr ||
                x->type() != type || y->type() != type) {
                return;
            }
            IntDomain domain;
            if (!int_domain_of(type, domain)) { return; }
            if (arith->metadata_list().empty()) {
                auto comparison = query_comparison(
                    ArithmeticOp::BINARY_LESS_EQUAL, x, y);
                if (comparison.has_value()) {
                    Value *chosen = nullptr;
                    if (*comparison) {
                        chosen = op == ArithmeticOp::MIN ? x : y;
                    } else {
                        chosen = op == ArithmeticOp::MIN ? y : x;
                    }
                    if (chosen != nullptr && chosen->type() == type) {
                        arith->replace_all_uses_with(chosen);
                        ++_info->folded_min_max_count;
                        defer_erase(arith);
                        return;
                    }
                }
            }
            if (op == ArithmeticOp::MIN) {
                add_comparison_fact(
                    ArithmeticOp::BINARY_LESS_EQUAL, arith, x);
                add_comparison_fact(
                    ArithmeticOp::BINARY_LESS_EQUAL, arith, y);
            } else {
                add_comparison_fact(
                    ArithmeticOp::BINARY_GREATER_EQUAL, arith, x);
                add_comparison_fact(
                    ArithmeticOp::BINARY_GREATER_EQUAL, arith, y);
            }
        }
    }

    void process_block(BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || _erased.contains(inst)) { continue; }
            if (inst->isa<AssumeInst>()) {
                auto *assume = static_cast<AssumeInst *>(inst);
                if (assume->condition() != nullptr) {
                    record_truth_facts(assume->condition(), true, 0);
                }
                continue;
            }
            if (inst->isa<ArithmeticInst>()) {
                process_arithmetic(static_cast<ArithmeticInst *>(inst));
            }
        }
    }

    void visit_subtree(const DomTreeNode *node, int depth) noexcept {
        if (node == nullptr || node->block() == nullptr || depth > 4096) {
            return;
        }
        process_block(node->block());
        for (auto *child : node->children()) {
            if (child == nullptr || child->block() == nullptr) { continue; }
            if (!_dom_tree->contains(child->block())) { continue; }
            auto signed_mark = _signed_system.push_scope();
            auto unsigned_mark = _unsigned_system.push_scope();
            apply_edge_facts(node->block(), child->block());
            visit_subtree(child, depth + 1);
            _signed_system.pop_scope(signed_mark);
            _unsigned_system.pop_scope(unsigned_mark);
        }
    }

    void erase_deferred() noexcept {
        for (auto *inst : _deferred_erasure) {
            if (inst == nullptr || !inst->is_linked()) { continue; }
            if (inst->use_list().empty() &&
                inst->metadata_list().empty()) {
                inst->remove_self();
            }
        }
    }

public:
    ConstraintEliminationWalker(
        Module *module, FunctionDefinition *def,
        const DomTree *dom_tree, ConstraintEliminationOptions options,
        ConstraintEliminationInfo *info) noexcept
        : _module{module},
          _def{def},
          _dom_tree{dom_tree},
          _options{options},
          _info{info},
          _signed_system{options.max_variables, options.max_constraints},
          _unsigned_system{options.max_variables, options.max_constraints},
          _scev_provider{def} {
        static_cast<void>(_def);
    }

    void run() noexcept {
        if (_dom_tree == nullptr || _module == nullptr) { return; }
        auto *root = _dom_tree->root();
        if (root == nullptr || root->block() == nullptr) { return; }
        auto signed_mark = _signed_system.push_scope();
        auto unsigned_mark = _unsigned_system.push_scope();
        visit_subtree(root, 0);
        _signed_system.pop_scope(signed_mark);
        _unsigned_system.pop_scope(unsigned_mark);
        erase_deferred();
    }
};

[[nodiscard]] static bool function_has_coro_instructions(
    FunctionDefinition *def) noexcept {
    if (def == nullptr) { return true; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { continue; }
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE:
                    return true;
                default:
                    break;
            }
        }
    }
    return false;
}

[[nodiscard]] static ConstraintEliminationInfo
constraint_elimination_pass_on_function(
    FunctionDefinition *def,
    ConstraintEliminationOptions options) noexcept {
    ConstraintEliminationInfo info;
    if (def == nullptr || !def->is_definition() ||
        def->body_block() == nullptr) {
        return info;
    }
    if (contains_structured_control_flow(def)) { return info; }
    if (function_has_coro_instructions(def)) { return info; }
    auto *module = def->parent_module();
    if (module == nullptr) { return info; }
    auto dom_tree = compute_dom_tree(def);
    if (dom_tree.root() == nullptr ||
        dom_tree.root()->block() == nullptr) {
        return info;
    }
    ConstraintEliminationWalker walker{
        module, def, &dom_tree, options, &info};
    walker.run();
    return info;
}

} // namespace constraint_elimination_detail

ConstraintEliminationInfo constraint_elimination_pass_run_on_function(
    FunctionDefinition *def,
    ConstraintEliminationOptions options) noexcept {
    return constraint_elimination_detail::
        constraint_elimination_pass_on_function(def, options);
}

ConstraintEliminationInfo constraint_elimination_pass_run_on_module(
    Module *module, ConstraintEliminationOptions options,
    PassReport *report) noexcept {
    ConstraintEliminationInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto sub = constraint_elimination_detail::
                constraint_elimination_pass_on_function(
                    function->definition(), options);
            info.eliminated_comparison_count +=
                sub.eliminated_comparison_count;
            info.folded_min_max_count += sub.folded_min_max_count;
        }
    }
    if (report != nullptr) {
        report->set("eliminated_comparison",
                    info.eliminated_comparison_count);
        report->set("folded_min_max", info.folded_min_max_count);
    }
    return info;
}

} // namespace luisa::compute::xir

