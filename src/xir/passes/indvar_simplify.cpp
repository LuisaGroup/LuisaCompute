#include <luisa/xir/passes/indvar_simplify.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/core/logging.h>
#include <luisa/xir/module.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>

#include "helpers.h"
#include "natural_loop.h"

#include <limits>
#include <luisa/xir/builder.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>

namespace luisa::compute::xir {

namespace {

[[nodiscard]] bool is_iv_increment(Instruction *inst, PhiInst *phi) noexcept {
    if (!inst->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    if (arith->op() != ArithmeticOp::BINARY_ADD) { return false; }
    for (size_t i = 0; i < arith->operand_count(); ++i) {
        if (arith->operand(i) == phi) { return true; }
    }
    return false;
}

struct IVInfo {
    PhiInst *phi;
    Instruction *increment;
    Value *stride_val;
    bool has_constant_stride;
    int64_t stride_const;
};

[[nodiscard]] bool try_build_iv_info(PhiInst *phi, LoopInst *loop, IVInfo &out) noexcept {
    auto *update = loop->update_block();
    if (!update) { return false; }

    Value *start_val = nullptr;
    Value *recur_val = nullptr;
    for (size_t i = 0; i < phi->incoming_count(); ++i) {
        auto inc = phi->incoming(i);
        if (inc.block == update) {
            recur_val = inc.value;
        } else {
            start_val = inc.value;
        }
    }
    if (!start_val || !recur_val) { return false; }
    if (!recur_val->isa<Instruction>()) { return false; }
    auto *recur_inst = static_cast<Instruction *>(recur_val);
    if (!is_iv_increment(recur_inst, phi)) { return false; }

    auto *arith = static_cast<ArithmeticInst *>(recur_inst);
    Value *stride_val = nullptr;
    for (size_t i = 0; i < arith->operand_count(); ++i) {
        if (arith->operand(i) != phi) { stride_val = arith->operand(i); }
    }
    if (!stride_val) { return false; }

    bool has_const_stride = false;
    int64_t stride_const = 0;
    if (stride_val->isa<Constant>()) {
        auto *c = static_cast<Constant *>(stride_val);
        auto *ty = c->type();
        if (ty->is_int32()) {
            has_const_stride = true;
            stride_const = static_cast<int64_t>(c->as<int32_t>());
        } else if (ty->is_uint32()) {
            has_const_stride = true;
            stride_const = static_cast<int64_t>(c->as<uint32_t>());
        } else if (ty->is_int64()) {
            has_const_stride = true;
            stride_const = c->as<int64_t>();
        }
    }

    out.phi = phi;
    out.increment = recur_inst;
    out.stride_val = stride_val;
    out.has_constant_stride = has_const_stride;
    out.stride_const = stride_const;
    return true;
}

void remove_dead_iv(IVInfo &iv, IndVarSimplifyInfo &info) noexcept {
    // Deadness does not imply that semantic/debug metadata has a valid
    // replacement owner. Preserve annotated recurrence nodes.
    if (!iv.phi->metadata_list().empty() ||
        !iv.increment->metadata_list().empty()) {
        return;
    }
    for (auto *use : iv.phi->use_list()) {
        auto *user = use->user();
        if (user == iv.increment) { continue; }
        if (user == iv.phi) { continue; }
        return;
    }
    // The increment is also a value. If anything other than the recurrence
    // phi observes it, deleting the apparent phi/increment cycle would leave
    // that user dangling.
    for (auto *use : iv.increment->use_list()) {
        if (use->user() != iv.phi) { return; }
    }
    // Break the recurrence through the public phi API before deleting either
    // instruction so both use lists stay valid throughout the mutation.
    for (size_t i = iv.phi->incoming_count(); i-- > 0u;) {
        if (iv.phi->incoming(i).value == iv.increment) {
            iv.phi->remove_incoming(i);
        }
    }
    iv.increment->remove_self();
    iv.phi->remove_self();
    info.removed_dead_iv_count++;
}

// ---------------------------------------------------------------------------
// W3.1b: canonical induction-exit normalization and integer-width unification
// ---------------------------------------------------------------------------

[[nodiscard]] uint32_t integer_bit_width(const Type *type) noexcept {
    if (type == nullptr || !(type->is_int() || type->is_uint())) { return 0u; }
    return static_cast<uint32_t>(type->size() * 8u);
}

[[nodiscard]] bool decode_constant_int64(const Value *value, int64_t &out) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int8()) {
        out = constant->as<int8_t>();
    } else if (type->is_uint8()) {
        out = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        out = constant->as<int16_t>();
    } else if (type->is_uint16()) {
        out = constant->as<uint16_t>();
    } else if (type->is_int32()) {
        out = constant->as<int32_t>();
    } else if (type->is_uint32()) {
        out = constant->as<uint32_t>();
    } else if (type->is_int64()) {
        out = constant->as<int64_t>();
    } else if (type->is_uint64()) {
        auto unsigned_value = constant->as<uint64_t>();
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        out = static_cast<int64_t>(unsigned_value);
    } else {
        return false;
    }
    return true;
}

[[nodiscard]] uint64_t truncate_integer_bits(uint64_t value,
                                             uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    if (width >= 64u) { return value; }
    return value & ((uint64_t{1u} << width) - 1u);
}

// |stride| as an unsigned magnitude. Negating INT64_MIN directly would be
// undefined, so the magnitude is derived from the bit pattern instead.
[[nodiscard]] uint64_t integer_stride_magnitude(int64_t stride) noexcept {
    return stride > 0 ?
               static_cast<uint64_t>(stride) :
               static_cast<uint64_t>(-(stride + 1)) + 1u;
}

// Peel one or more scalar boolean negations. `peeled` receives the layers from
// the outermost inwards so a caller can drop the dead chain in the same order.
[[nodiscard]] Value *peel_boolean_negations(
    Value *condition, bool &negated,
    luisa::vector<Instruction *> &peeled) noexcept {
    // The bound keeps a malformed self-referential chain from spinning.
    for (auto depth = 0u; depth < 8u; ++depth) {
        if (condition == nullptr || !condition->isa<Instruction>()) { break; }
        auto *inst = static_cast<Instruction *>(condition);
        if (!inst->isa<ArithmeticInst>()) { break; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arith->operand_count() != 1u ||
            arith->type() == nullptr || !arith->type()->is_bool()) {
            break;
        }
        auto *operand = arith->operand(0u);
        if (operand == nullptr || operand->type() == nullptr ||
            !operand->type()->is_bool()) {
            break;
        }
        peeled.emplace_back(inst);
        negated = !negated;
        condition = operand;
    }
    return condition;
}

// Decode `iv + C` / `iv - C` into a non-zero constant stride.
[[nodiscard]] bool decode_recurrence_stride(
    Value *recurrence, PhiInst *iv, int64_t &stride) noexcept {
    if (recurrence == nullptr || !recurrence->isa<ArithmeticInst>() || iv == nullptr) {
        return false;
    }
    auto *arith = static_cast<ArithmeticInst *>(recurrence);
    if (arith->operand_count() != 2u || arith->type() != iv->type()) { return false; }
    Value *stride_value = nullptr;
    auto negate = false;
    if (arith->op() == ArithmeticOp::BINARY_ADD) {
        if (arith->operand(0u) == iv) {
            stride_value = arith->operand(1u);
        } else if (arith->operand(1u) == iv) {
            stride_value = arith->operand(0u);
        }
    } else if (arith->op() == ArithmeticOp::BINARY_SUB &&
               arith->operand(0u) == iv) {
        stride_value = arith->operand(1u);
        negate = true;
    }
    if (stride_value == nullptr) { return false; }
    int64_t value = 0;
    if (!decode_constant_int64(stride_value, value)) { return false; }
    if (negate) {
        if (value == std::numeric_limits<int64_t>::min()) { return false; }
        value = -value;
    }
    if (value == 0) { return false; }
    stride = value;
    return true;
}

// A canonical `iv != bound` induction exit test in `header`.
struct NotEqualExitMatch {
    ConditionalBranchInst *branch{nullptr};
    ArithmeticInst *comparison{nullptr};
    Value *bound{nullptr};
    bool induction_is_lhs{false};
    luisa::vector<Instruction *> peeled;
};

// Match `cond_br` in `header` as a test that continues the loop exactly while
// `iv != bound`, peeling any number of scalar boolean negations.
[[nodiscard]] bool match_not_equal_exit(
    BasicBlock *header, BasicBlock *body_target, BasicBlock *exit_target,
    PhiInst *iv, NotEqualExitMatch &match) noexcept {
    if (header == nullptr || body_target == nullptr ||
        exit_target == nullptr || iv == nullptr ||
        body_target == exit_target || !header->is_terminated()) {
        return false;
    }
    auto *terminator = header->terminator();
    if (!terminator->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(terminator);
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    auto continues_on_true = true_target == body_target;
    if (continues_on_true) {
        if (false_target != exit_target) { return false; }
    } else if (false_target != body_target || true_target != exit_target) {
        return false;
    }
    auto negated = false;
    luisa::vector<Instruction *> peeled;
    auto *condition = peel_boolean_negations(branch->condition(), negated, peeled);
    if (condition == nullptr || !condition->isa<ArithmeticInst>()) { return false; }
    auto *comparison = static_cast<ArithmeticInst *>(condition);
    if (comparison->operand_count() != 2u) { return false; }
    // Continuation polarity is expressed for the peeled comparison: an odd
    // number of negations swaps which comparison result continues the loop.
    auto continues_on_comparison_true = negated ? !continues_on_true :
                                                  continues_on_true;
    auto op = comparison->op();
    auto is_not_equal_test =
        (op == ArithmeticOp::BINARY_NOT_EQUAL && continues_on_comparison_true) ||
        (op == ArithmeticOp::BINARY_EQUAL && !continues_on_comparison_true);
    if (!is_not_equal_test) { return false; }
    Value *bound = nullptr;
    auto induction_is_lhs = false;
    if (comparison->operand(0u) == iv) {
        bound = comparison->operand(1u);
        induction_is_lhs = true;
    } else if (comparison->operand(1u) == iv) {
        bound = comparison->operand(0u);
    } else {
        return false;
    }
    if (bound == nullptr) { return false; }
    match = NotEqualExitMatch{
        .branch = branch,
        .comparison = comparison,
        .bound = bound,
        .induction_is_lhs = induction_is_lhs,
        .peeled = std::move(peeled)};
    return true;
}

// Exact proof that `iv != bound` and the ordered comparison `iv < bound` /
// `iv > bound` agree on every value the canonical recurrence can produce.
//
// With a constant start and bound the proof is that the recurrence lands on
// `bound` exactly: every intermediate value then stays inside
// [start, bound] (or [bound, start]) and cannot wrap the induction type.
[[nodiscard]] bool prove_not_equal_equals_ordered(
    const Type *type, const Value *start, const Value *bound, int64_t stride,
    bool bound_is_loop_invariant) noexcept {
    if (type == nullptr || !(type->is_int() || type->is_uint()) || stride == 0) {
        return false;
    }
    auto positive = stride > 0;
    auto step = integer_stride_magnitude(stride);
    int64_t start_value = 0;
    int64_t bound_value = 0;
    auto start_is_constant = decode_constant_int64(start, start_value);
    auto bound_is_constant = decode_constant_int64(bound, bound_value);
    if (start_is_constant && bound_is_constant) {
        if (type->is_uint()) {
            // `decode_constant_int64` rejects unsigned values above INT64_MAX,
            // so a negative result here is impossible; reject defensively.
            if (start_value < 0 || bound_value < 0) { return false; }
            auto unsigned_start = static_cast<uint64_t>(start_value);
            auto unsigned_bound = static_cast<uint64_t>(bound_value);
            if (positive ? unsigned_start > unsigned_bound :
                           unsigned_start < unsigned_bound) {
                return false;
            }
            auto distance = positive ?
                                unsigned_bound - unsigned_start :
                                unsigned_start - unsigned_bound;
            return distance % step == 0u;
        }
        if (positive ? start_value > bound_value :
                       start_value < bound_value) {
            return false;
        }
        // Unsigned subtraction yields the exact mathematical distance even when
        // the signed endpoints straddle zero.
        auto distance = positive ?
                            static_cast<uint64_t>(bound_value) -
                                static_cast<uint64_t>(start_value) :
                            static_cast<uint64_t>(start_value) -
                                static_cast<uint64_t>(bound_value);
        return distance % step == 0u;
    }
    // A non-constant bound is only sound for the unsigned unit-stride
    // `for (i = 0; i != n; ++i)` shape: `0 <= bound` holds for every unsigned
    // value and a unit step cannot jump over it. A signed bound may be
    // negative, where the recurrence would wrap through INT_MAX first.
    return positive && type->is_uint() && step == 1u &&
           bound_is_loop_invariant && start_is_constant && start_value == 0;
}

// Rewrite a canonical `cond_br(iv != bound, body, exit)` exit test into
// `cond_br(iv < bound, body, exit)` for a positive stride and
// `cond_br(iv > bound, body, exit)` for a negative one.
[[nodiscard]] bool rewrite_not_equal_exit_to_ordered(
    BasicBlock *header, BasicBlock *body_target, BasicBlock *exit_target,
    PhiInst *iv, Value *start, int64_t stride,
    bool bound_is_loop_invariant) noexcept {
    if (header == nullptr || iv == nullptr || start == nullptr) { return false; }
    NotEqualExitMatch match;
    if (!match_not_equal_exit(header, body_target, exit_target, iv, match)) {
        return false;
    }
    // Replacing or deleting an annotated instruction would leave its metadata
    // without a unique owner.
    if (!match.branch->metadata_list().empty() ||
        !match.comparison->metadata_list().empty()) {
        return false;
    }
    for (auto *peeled : match.peeled) {
        if (!peeled->metadata_list().empty()) { return false; }
    }
    if (!prove_not_equal_equals_ordered(
            iv->type(), start, match.bound, stride,
            bound_is_loop_invariant)) {
        return false;
    }
    auto *previous = match.branch->prev();
    if (previous == nullptr) { return false; }
    XIRBuilder builder;
    builder.set_insertion_point(previous);
    auto *ordered = builder.call(
        Type::of<bool>(),
        stride > 0 ? ArithmeticOp::BINARY_LESS : ArithmeticOp::BINARY_GREATER,
        {iv, match.bound});
    if (ordered == nullptr) { return false; }
    // Canonicalize polarity as well: the loop body is always the true target,
    // so any surrounding boolean negation disappears with the old condition.
    match.branch->set_condition(ordered);
    match.branch->set_true_target(body_target);
    match.branch->set_false_target(exit_target);
    // Drop the replaced comparison chain when nothing else observes it.
    luisa::vector<ManagedPtr<Instruction>> removed;
    for (auto *peeled : match.peeled) {
        if (!peeled->use_list().empty() || !peeled->metadata_list().empty()) {
            break;
        }
        removed.emplace_back(peeled->remove_self());
    }
    if (match.comparison->use_list().empty() &&
        match.comparison->metadata_list().empty()) {
        removed.emplace_back(match.comparison->remove_self());
    }
    return true;
}

// Collect the blocks of a structured `LoopInst`: the entry block plus every
// block reachable from it without crossing the merge block.
[[nodiscard]] luisa::unordered_set<BasicBlock *> collect_structured_loop_region(
    LoopInst *loop, BasicBlock *entry) noexcept {
    luisa::unordered_set<BasicBlock *> region;
    if (loop == nullptr || entry == nullptr) { return region; }
    auto *merge = loop->merge_block();
    luisa::vector<BasicBlock *> worklist;
    worklist.emplace_back(entry);
    region.emplace(entry);
    while (!worklist.empty()) {
        auto *block = worklist.back();
        worklist.pop_back();
        if (block == nullptr || !block->is_terminated()) { continue; }
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor == nullptr || successor == merge) { return; }
            if (region.emplace(successor).second) {
                worklist.emplace_back(successor);
            }
        });
    }
    return region;
}

[[nodiscard]] bool value_is_region_invariant(
    const Value *value, const luisa::unordered_set<BasicBlock *> &region) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return true; }
    auto *block = static_cast<const Instruction *>(value)->parent_block();
    return block == nullptr || !region.contains(const_cast<BasicBlock *>(block));
}

[[nodiscard]] bool all_uses_are_within_region(
    Instruction *value, const luisa::unordered_set<BasicBlock *> &region) noexcept {
    if (value == nullptr || region.empty()) { return false; }
    for (auto *use : value->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *block = static_cast<Instruction *>(user)->parent_block();
        if (block == nullptr || !region.contains(block)) { return false; }
    }
    return true;
}

// Replace every use of `value` whose user lives inside `region`.
void replace_uses_within_region(
    Instruction *value, Value *replacement,
    const luisa::unordered_set<BasicBlock *> &region) noexcept {
    luisa::vector<Use *> uses;
    for (auto *use : value->use_list()) { uses.emplace_back(use); }
    for (auto *use : uses) {
        auto *user = use->user();
        auto *user_block = (user != nullptr && user->isa<Instruction>()) ?
                               static_cast<Instruction *>(user)->parent_block() :
                               nullptr;
        if (user_block == nullptr || !region.contains(user_block)) { continue; }
        auto owned_use = use->remove_self();
        owned_use->set_value(replacement);
        if (replacement != nullptr) {
            replacement->use_list().push_front(std::move(owned_use));
        }
    }
}

// Unify the integer width of every in-region `STATIC_CAST` of one canonical
// induction phi: collapse lossless extension/truncation round-trips and hoist a
// single canonical cast per duplicated target type into `header`.
//
// Uses are only rewritten when their block is inside `region`, so the hoisted
// header cast always dominates them.
void unify_induction_cast_widths(
    PhiInst *iv, BasicBlock *header,
    const luisa::unordered_set<BasicBlock *> &region,
    IndVarSimplifyInfo &info) noexcept {
    if (iv == nullptr || header == nullptr || region.empty()) { return; }
    auto *iv_type = iv->type();
    auto iv_width = integer_bit_width(iv_type);
    if (iv_width == 0u) { return; }
    // The hoisted cast is materialized after the header's phi run.
    Instruction *last_phi = nullptr;
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        last_phi = inst;
    }
    if (last_phi == nullptr) { return; }

    luisa::vector<CastInst *> extensions;
    luisa::vector<CastInst *> round_trips;
    for (auto *block : region) {
        block->traverse_instructions([&](Instruction *inst) noexcept {
            if (!inst->isa<CastInst>()) { return; }
            auto *cast = static_cast<CastInst *>(inst);
            if (cast->op() != CastOp::STATIC_CAST ||
                !cast->metadata_list().empty()) {
                return;
            }
            if (cast->value() == iv) {
                if (integer_bit_width(cast->type()) != 0u) {
                    extensions.emplace_back(cast);
                }
                return;
            }
            // `static_cast<T_iv>(static_cast<T_mid>(iv))` is `iv` whenever the
            // intermediate width is lossless for the induction type, because
            // truncation preserves the low bits of both zero- and sign-extension.
            if (cast->type() != iv_type || !all_uses_are_within_region(cast, region)) {
                return;
            }
            auto *inner = cast->value();
            if (inner == nullptr || !inner->isa<CastInst>()) { return; }
            auto *inner_cast = static_cast<CastInst *>(inner);
            if (inner_cast->op() != CastOp::STATIC_CAST ||
                inner_cast->value() != iv ||
                !inner_cast->metadata_list().empty()) {
                return;
            }
            if (integer_bit_width(inner_cast->type()) < iv_width) { return; }
            round_trips.emplace_back(cast);
        });
    }

    // (a) Collapse `trunc(zext(iv))` / `trunc(sext(iv))` back to `iv`.
    for (auto *cast : round_trips) {
        if (!cast->is_linked() || !all_uses_are_within_region(cast, region)) {
            continue;
        }
        replace_uses_within_region(cast, iv, region);
        if (cast->use_list().empty()) {
            cast->remove_self();
            info.simplified_iv_count++;
        }
    }

    // (b) De-duplicate identical target types into one header cast.
    luisa::vector<const Type *> group_types;
    luisa::vector<luisa::vector<CastInst *>> groups;
    for (auto *cast : extensions) {
        if (!cast->is_linked()) { continue; }
        auto *target = cast->type();
        auto found = false;
        for (auto i = 0u; i < group_types.size(); ++i) {
            if (group_types[i] == target) {
                groups[i].emplace_back(cast);
                found = true;
                break;
            }
        }
        if (found) { continue; }
        group_types.emplace_back(target);
        groups.emplace_back();
        groups.back().emplace_back(cast);
    }
    for (auto i = 0u; i < groups.size(); ++i) {
        auto &group = groups[i];
        if (group.size() < 2u) { continue; }
        auto all_local = true;
        for (auto *cast : group) {
            if (!all_uses_are_within_region(cast, region)) {
                all_local = false;
                break;
            }
        }
        if (!all_local) { continue; }
        CastInst *canonical = nullptr;
        for (auto *cast : group) {
            if (cast->parent_block() == header) {
                canonical = cast;
                break;
            }
        }
        if (canonical == nullptr) {
            XIRBuilder builder;
            builder.set_insertion_point(last_phi);
            canonical = builder.cast_(group_types[i], CastOp::STATIC_CAST, iv);
        }
        if (canonical == nullptr) { continue; }
        for (auto *cast : group) {
            if (cast == canonical) { continue; }
            replace_uses_within_region(cast, canonical, region);
            if (cast->use_list().empty()) { cast->remove_self(); }
        }
        info.simplified_iv_count++;
    }
}

void process_loop(LoopInst *loop, IndVarSimplifyInfo &info) noexcept {
    auto *prepare = loop->prepare_block();
    auto *update = loop->update_block();
    if (!prepare || !update) { return; }

    auto *prep_term = prepare->terminator();
    if (!prep_term || !prep_term->isa<ConditionalBranchInst>()) { return; }

    auto *owner = loop->parent_block();
    auto *body = loop->body_block();
    auto *merge = loop->merge_block();
    auto region = collect_structured_loop_region(loop, prepare);

    // (W3.1b) Canonicalize an `iv != N` / `!(iv == N)` exit test into the
    // ordered form that downstream unrolling and vectorization recognize.
    if (owner != nullptr && body != nullptr && merge != nullptr) {
        auto *branch = static_cast<ConditionalBranchInst *>(prep_term);
        BasicBlock *body_target = nullptr;
        BasicBlock *exit_target = nullptr;
        if (branch->true_block() == body && branch->false_block() == merge) {
            body_target = body;
            exit_target = merge;
        } else if (branch->false_block() == body &&
                   branch->true_block() == merge) {
            body_target = body;
            exit_target = merge;
        }
        if (body_target != nullptr) {
            for (auto *inst : prepare->instructions()) {
                if (inst->is_terminator()) { break; }
                if (!inst->isa<PhiInst>()) { continue; }
                auto *phi = static_cast<PhiInst *>(inst);
                auto *phi_type = phi->type();
                if (phi_type == nullptr ||
                    !(phi_type->is_int() || phi_type->is_uint())) {
                    continue;
                }
                if (phi->incoming_count() != 2u) { continue; }
                Value *start = nullptr;
                Value *recurrence = nullptr;
                for (auto i = 0u; i < 2u; ++i) {
                    auto incoming = phi->incoming(i);
                    if (incoming.block == owner) {
                        start = incoming.value;
                    } else if (incoming.block == update) {
                        recurrence = incoming.value;
                    }
                }
                if (start == nullptr || recurrence == nullptr) { continue; }
                int64_t stride = 0;
                if (!decode_recurrence_stride(recurrence, phi, stride)) { continue; }
                NotEqualExitMatch match;
                if (!match_not_equal_exit(
                        prepare, body_target, exit_target, phi, match)) {
                    continue;
                }
                if (rewrite_not_equal_exit_to_ordered(
                        prepare, body_target, exit_target, phi, start, stride,
                        value_is_region_invariant(match.bound, region))) {
                    info.simplified_iv_count++;
                    break;
                }
            }
        }
    }

    // (W3.1b) Unify the integer width of every canonical induction phi.
    if (!region.empty()) {
        for (auto *inst : prepare->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            auto *phi_type = phi->type();
            if (phi_type == nullptr ||
                !(phi_type->is_int() || phi_type->is_uint())) {
                continue;
            }
            unify_induction_cast_widths(phi, prepare, region, info);
        }
    }

    luisa::vector<IVInfo> ivs;
    for (auto *inst : prepare->instructions()) {
        if (inst->is_terminator()) { break; }
        if (!inst->isa<PhiInst>()) { continue; }
        auto *phi = static_cast<PhiInst *>(inst);
        IVInfo iv;
        if (try_build_iv_info(phi, loop, iv)) {
            ivs.push_back(iv);
        }
    }

    for (auto &iv : ivs) {
        remove_dead_iv(iv, info);
    }
}

void indvar_simplify_on_function_def(FunctionDefinition *def, IndVarSimplifyInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    static_cast<void>(scev_pass_run_on_function(def));

    luisa::vector<LoopInst *> loops;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<LoopInst>()) {
            loops.push_back(static_cast<LoopInst *>(inst));
        }
    });

    for (auto *loop : loops) {
        process_loop(loop, info);
    }
}

namespace {

// A scaled-IV expression eligible for strength reduction: either mul(iv, C)
// or add(mul(iv, C), base) with a loop-invariant base. The accumulator
// represents scale * iv (+ base) and is advanced by stride * scale each
// iteration, eliminating the per-iteration multiply.
struct ScaledIVCandidate {
    ArithmeticInst *root;// the instruction replaced by the accumulator
    ArithmeticInst *mul; // the inner multiply
    Value *base;         // loop-invariant addend, nullptr for the bare multiply
    int64_t scale;
};

[[nodiscard]] Value *make_wrapped_integer_constant(
    Module *module, const Type *type, uint64_t bits) noexcept {
    auto width = integer_bit_width(type);
    if (width == 0u) { return nullptr; }
    bits = truncate_integer_bits(bits, width);
    if (type->is_int8()) {
        auto value = luisa::bit_cast<int8_t>(static_cast<uint8_t>(bits));
        return module->create_constant(type, &value);
    }
    if (type->is_uint8()) {
        auto value = static_cast<uint8_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_int16()) {
        auto value = luisa::bit_cast<int16_t>(static_cast<uint16_t>(bits));
        return module->create_constant(type, &value);
    }
    if (type->is_uint16()) {
        auto value = static_cast<uint16_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_int32()) {
        auto value = luisa::bit_cast<int32_t>(static_cast<uint32_t>(bits));
        return module->create_constant(type, &value);
    }
    if (type->is_uint32()) {
        auto value = static_cast<uint32_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_int64()) {
        auto value = luisa::bit_cast<int64_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_uint64()) {
        return module->create_constant(type, &bits);
    }
    return nullptr;
}

[[nodiscard]] bool match_scaled_iv(ArithmeticInst *inst, PhiInst *iv,
                                   const NaturalLoop &loop,
                                   int64_t &scale_out) noexcept {
    if (inst->operand_count() != 2u) { return false; }
    auto op = inst->op();
    if (op == ArithmeticOp::BINARY_MUL) {
        for (auto i = 0u; i < 2u; ++i) {
            if (inst->operand(i) == iv) {
                if (decode_constant_int64(inst->operand(1u - i), scale_out)) {
                    return true;
                }
            }
        }
        return false;
    }
    if (op == ArithmeticOp::BINARY_SHIFT_LEFT) {
        if (inst->operand(0u) == iv && iv->type()->is_uint()) {
            int64_t shift = 0;
            auto width = integer_bit_width(iv->type());
            if (decode_constant_int64(inst->operand(1u), shift) &&
                shift >= 0 && static_cast<uint64_t>(shift) < width &&
                shift < 63) {
                scale_out = int64_t{1} << shift;
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_loop_invariant_value(const Value *value, const NaturalLoop &loop) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *block = static_cast<const Instruction *>(value)->parent_block();
    return block == nullptr || !loop.contains(const_cast<BasicBlock *>(block));
}

// Normalize `i != N` / `!(i == N)` exit tests of one plain-CFG natural loop so
// `analyze_loop_bounds` subsequently reports a strict ordered comparison.
void normalize_iv_exit_tests_on_plain_cfg(
    const NaturalLoop &loop, IndVarSimplifyInfo &info) noexcept {
    if (loop.header == nullptr || loop.preheader == nullptr ||
        loop.latches.size() != 1u || loop.exit_edges.size() != 1u ||
        loop.exit_edges.front().first != loop.header ||
        !loop.header->is_terminated()) {
        return;
    }
    auto *latch = loop.latches.front();
    auto *terminator = loop.header->terminator();
    if (!terminator->isa<ConditionalBranchInst>()) { return; }
    auto *branch = static_cast<ConditionalBranchInst *>(terminator);
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    BasicBlock *body_target = nullptr;
    BasicBlock *exit_target = nullptr;
    if (loop.contains(true_target) && !loop.contains(false_target)) {
        body_target = true_target;
        exit_target = false_target;
    } else if (loop.contains(false_target) && !loop.contains(true_target)) {
        body_target = false_target;
        exit_target = true_target;
    } else {
        return;
    }
    if (exit_target != loop.exit_edges.front().second) { return; }
    for (auto *inst : loop.header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto *phi_type = phi->type();
        if (phi_type == nullptr || !(phi_type->is_int() || phi_type->is_uint())) {
            continue;
        }
        if (phi->incoming_count() != 2u) { continue; }
        Value *start = nullptr;
        Value *recurrence = nullptr;
        for (auto i = 0u; i < 2u; ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == loop.preheader) {
                start = incoming.value;
            } else if (incoming.block == latch) {
                recurrence = incoming.value;
            }
        }
        if (start == nullptr || recurrence == nullptr) { continue; }
        int64_t stride = 0;
        if (!decode_recurrence_stride(recurrence, phi, stride)) { continue; }
        NotEqualExitMatch match;
        if (!match_not_equal_exit(loop.header, body_target, exit_target, phi, match)) {
            continue;
        }
        if (rewrite_not_equal_exit_to_ordered(
                loop.header, body_target, exit_target, phi, start, stride,
                is_loop_invariant_value(match.bound, loop))) {
            info.simplified_iv_count++;
            break;
        }
    }
}

[[nodiscard]] luisa::unordered_set<BasicBlock *> natural_loop_region(
    const NaturalLoop &loop) noexcept {
    luisa::unordered_set<BasicBlock *> region;
    if (loop.header != nullptr) { region.emplace(loop.header); }
    for (auto *block : loop.body_blocks) {
        if (block != nullptr) { region.emplace(block); }
    }
    return region;
}

// Unify the integer width of every canonical induction phi of one plain-CFG
// natural loop.
void unify_iv_cast_widths_on_plain_cfg(
    const NaturalLoop &loop, IndVarSimplifyInfo &info) noexcept {
    if (loop.header == nullptr) { return; }
    auto region = natural_loop_region(loop);
    if (region.empty()) { return; }
    for (auto *inst : loop.header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto *phi_type = phi->type();
        if (phi_type == nullptr || !(phi_type->is_int() || phi_type->is_uint())) {
            continue;
        }
        unify_induction_cast_widths(phi, loop.header, region, info);
    }
}

// Widen one proven no-wrap induction variable to the width its own in-loop
// casts already require, deleting the per-iteration extension. The proof that
// the narrow recurrence never wraps (including the final failing increment) is
// exactly `LoopBoundsInfo::trip_count_is_constant`.
void widen_induction_variable(
    FunctionDefinition *def, const NaturalLoop &loop,
    IndVarSimplifyInfo &info) noexcept {
    if (def == nullptr) { return; }
    auto bounds = analyze_loop_bounds(loop);
    if (!bounds.is_valid() || !bounds.stride_is_constant || bounds.stride <= 0) {
        return;
    }
    if (!bounds.normalized_strict_less || !bounds.trip_count_is_constant) {
        return;
    }
    auto *iv = bounds.induction_phi;
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    if (iv == nullptr || header == nullptr || preheader == nullptr ||
        loop.latches.size() != 1u || iv->incoming_count() != 2u ||
        !iv->metadata_list().empty()) {
        return;
    }
    auto *latch = loop.latches.front();
    auto *iv_type = iv->type();
    auto iv_width = integer_bit_width(iv_type);
    if (iv_width == 0u) { return; }
    auto *module = def->parent_module();
    if (module == nullptr) { return; }
    int64_t start_value = 0;
    int64_t bound_value = 0;
    if (!decode_constant_int64(bounds.start_value, start_value) ||
        !decode_constant_int64(bounds.bound_value, bound_value)) {
        return;
    }
    Instruction *recurrence = nullptr;
    for (auto i = 0u; i < 2u; ++i) {
        auto incoming = iv->incoming(i);
        if (incoming.block == latch && incoming.value != nullptr &&
            incoming.value->isa<Instruction>()) {
            recurrence = static_cast<Instruction *>(incoming.value);
        }
    }
    auto *comparison = bounds.comparison_inst;
    // The exit comparison must live in the header: rewriting an out-of-loop
    // comparison would silently change the value other users observe.
    if (recurrence == nullptr || comparison == nullptr ||
        comparison->parent_block() != header ||
        !recurrence->metadata_list().empty() ||
        !comparison->metadata_list().empty()) {
        return;
    }
    // Classify every observer of the induction phi. Widening is only allowed
    // when the recurrence, the exit comparison, and same-signedness extensions
    // are the only users: any residual narrow use keeps the old recurrence
    // alive and the extension would not be eliminated.
    luisa::vector<CastInst *> extensions;
    for (auto *use : iv->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst == recurrence || user_inst == comparison) { continue; }
        if (!user_inst->isa<CastInst>()) { return; }
        auto *cast = static_cast<CastInst *>(user_inst);
        if (cast->op() != CastOp::STATIC_CAST ||
            !cast->metadata_list().empty()) {
            return;
        }
        auto *target = cast->type();
        auto target_width = integer_bit_width(target);
        if (target_width <= iv_width || target_width > 64u) { return; }
        // Only an exact zero- or sign-extension preserves the integer value.
        if (target->is_uint() != iv_type->is_uint()) { return; }
        auto *block = cast->parent_block();
        if (block == nullptr || !loop.contains(block)) { return; }
        for (auto *cast_use : cast->use_list()) {
            auto *cast_user = cast_use->user();
            if (cast_user == nullptr || !cast_user->isa<Instruction>()) { return; }
            auto *cast_block =
                static_cast<Instruction *>(cast_user)->parent_block();
            if (cast_block == nullptr || !loop.contains(cast_block)) { return; }
        }
        extensions.emplace_back(cast);
    }
    if (extensions.empty()) { return; }
    auto *wide_type = extensions.front()->type();
    for (auto *cast : extensions) {
        if (cast->type() != wide_type) { return; }
    }
    // The recurrence must be observed by the induction phi only.
    for (auto *use : recurrence->use_list()) {
        if (use->user() != iv) { return; }
    }
    // Signedness-preserving widening keeps the constant bit pattern intact.
    auto *wide_start = make_wrapped_integer_constant(
        module, wide_type, static_cast<uint64_t>(start_value));
    auto *wide_stride = make_wrapped_integer_constant(
        module, wide_type, static_cast<uint64_t>(bounds.stride));
    auto *wide_bound = make_wrapped_integer_constant(
        module, wide_type, static_cast<uint64_t>(bound_value));
    if (wide_start == nullptr || wide_stride == nullptr || wide_bound == nullptr) {
        return;
    }
    Instruction *last_phi = nullptr;
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        last_phi = inst;
    }
    if (last_phi == nullptr) { return; }
    auto *latch_terminator = latch->terminator();
    if (latch_terminator == nullptr) { return; }
    XIRBuilder builder;
    builder.set_insertion_point(last_phi);
    auto *wide_iv = builder.phi(wide_type);
    // Place the widened recurrence in the latch right before its terminator,
    // matching `strength_reduce_loop_ivs` and avoiding extra work on loop exit.
    builder.set_insertion_point(latch_terminator->prev());
    auto *wide_increment = builder.call(
        wide_type, ArithmeticOp::BINARY_ADD, {wide_iv, wide_stride});
    wide_iv->add_incoming(wide_start, preheader);
    wide_iv->add_incoming(wide_increment, latch);
    // Rewrite the exit comparison into the wide domain, then drop the casts.
    for (auto i = 0u; i < comparison->operand_count(); ++i) {
        auto *operand = comparison->operand(i);
        if (operand == iv) {
            comparison->set_operand(i, wide_iv);
        } else if (operand == bounds.bound_value) {
            comparison->set_operand(i, wide_bound);
        }
    }
    for (auto *cast : extensions) {
        cast->replace_all_uses_with(wide_iv);
        if (cast->use_list().empty()) { cast->remove_self(); }
    }
    for (auto i = iv->incoming_count(); i-- > 0u;) {
        iv->remove_incoming(i);
    }
    recurrence->remove_self();
    iv->remove_self();
    info.simplified_iv_count++;
}

// Run every plain-CFG induction-variable simplification on one function in a
// single dominance/loop discovery pass.
void simplify_plain_cfg_ivs(FunctionDefinition *def,
                            IndVarSimplifyInfo &info) noexcept {
    if (def == nullptr || contains_structured_control_flow(def)) { return; }
    auto dom_tree = compute_dom_tree(def);
    auto loops = discover_natural_loops(def, dom_tree);
    for (auto &loop : loops) {
        normalize_iv_exit_tests_on_plain_cfg(loop, info);
        unify_iv_cast_widths_on_plain_cfg(loop, info);
        widen_induction_variable(def, loop, info);
    }
}

void strength_reduce_loop_ivs(FunctionDefinition *def, const NaturalLoop &loop,
                              IndVarSimplifyInfo &info) noexcept {
    auto bounds = analyze_loop_bounds(loop);
    if (!bounds.is_valid() || !bounds.stride_is_constant || bounds.stride == 0) { return; }
    auto *iv = bounds.induction_phi;
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    if (preheader == nullptr || loop.latches.size() != 1u) { return; }
    auto *latch = loop.latches.front();

    // Collect candidates from the whole loop body.
    luisa::vector<ScaledIVCandidate> candidates;
    auto scan_block = [&](BasicBlock *block) noexcept {
        block->traverse_instructions([&](Instruction *inst) noexcept {
            if (!inst->isa<ArithmeticInst>()) { return; }
            auto *arith = static_cast<ArithmeticInst *>(inst);
            int64_t scale = 0;
            if (match_scaled_iv(arith, iv, loop, scale)) {
                candidates.emplace_back(ScaledIVCandidate{
                    .root = arith, .mul = arith, .base = nullptr, .scale = scale});
                return;
            }
            if (arith->op() == ArithmeticOp::BINARY_ADD && arith->operand_count() == 2u) {
                for (auto i = 0u; i < 2u; ++i) {
                    auto *maybe_mul = arith->operand(i);
                    auto *base = arith->operand(1u - i);
                    if (maybe_mul != nullptr && maybe_mul->isa<ArithmeticInst>() &&
                        is_loop_invariant_value(base, loop)) {
                        auto *mul = static_cast<ArithmeticInst *>(maybe_mul);
                        if (match_scaled_iv(mul, iv, loop, scale)) {
                            candidates.emplace_back(ScaledIVCandidate{
                                .root = arith, .mul = mul, .base = base, .scale = scale});
                            return;
                        }
                    }
                }
            }
        });
    };
    scan_block(header);
    for (auto *block : loop.body_blocks) { scan_block(block); }
    if (candidates.empty()) { return; }

    // Drop bare-multiply candidates whose every in-loop use is a matched
    // add chain; the chain's accumulator already covers the multiply.
    for (auto i = candidates.size(); i-- > 0u;) {
        auto &candidate = candidates[i];
        if (candidate.base != nullptr) { continue; }
        auto covered_by_chain = false;
        auto has_other_uses = false;
        for (auto *use : candidate.mul->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto is_chain_root = false;
            for (auto &other : candidates) {
                if (other.base != nullptr && other.root == user) {
                    is_chain_root = true;
                    break;
                }
            }
            if (is_chain_root) {
                covered_by_chain = true;
            } else if (user != candidate.mul) {
                has_other_uses = true;
            }
        }
        if (covered_by_chain && !has_other_uses) {
            candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }
    if (candidates.empty()) { return; }

    // Do not strength-reduce a value that feeds the induction recurrence.
    auto recurrence = static_cast<Instruction *>(nullptr);
    for (auto i = 0u; i < iv->incoming_count(); ++i) {
        if (iv->incoming(i).block == latch &&
            iv->incoming(i).value->isa<Instruction>()) {
            recurrence = static_cast<Instruction *>(iv->incoming(i).value);
        }
    }

    auto *module = def->parent_module();
    auto *iv_type = iv->type();
    auto iv_width = integer_bit_width(iv_type);
    if (iv_width == 0u) { return; }
    for (auto &candidate : candidates) {
        if (candidate.root == recurrence || candidate.mul == recurrence) { continue; }
        // Replacing only a subset of an annotated value's uses would split
        // one metadata owner into two values with no generally valid policy
        // for semantic metadata. Leave annotated candidates intact.
        if (!candidate.root->metadata_list().empty()) { continue; }
        auto feeds_iv = false;
        for (auto *use : candidate.root->use_list()) {
            if (use->user() == iv) { feeds_iv = true; }
        }
        if (feeds_iv) { continue; }
        // Collect replacement uses before mutating. A candidate with no
        // in-loop users must not create a dead accumulator or report a change.
        luisa::vector<Use *> in_loop_uses;
        for (auto *use : candidate.root->use_list()) {
            auto *user = use->user();
            if (user != nullptr && user->isa<Instruction>()) {
                auto *user_block =
                    static_cast<Instruction *>(user)->parent_block();
                if (user_block != nullptr && loop.contains(user_block)) {
                    in_loop_uses.emplace_back(use);
                }
            }
        }
        if (in_loop_uses.empty()) { continue; }

        auto scale_bits = truncate_integer_bits(
            static_cast<uint64_t>(candidate.scale), iv_width);
        auto stride_bits = truncate_integer_bits(
            static_cast<uint64_t>(bounds.stride), iv_width);
        auto increment_bits = truncate_integer_bits(
            stride_bits * scale_bits, iv_width);
        XIRBuilder builder;
        // Start value in the preheader: scale * iv_start (+ base).
        auto *preheader_terminator = preheader->terminator();
        if (preheader_terminator == nullptr) { continue; }
        builder.set_insertion_point(preheader_terminator->prev());
        auto *scale_const =
            make_wrapped_integer_constant(module, iv_type, scale_bits);
        if (scale_const == nullptr) { continue; }
        auto *start = builder.call(iv_type, ArithmeticOp::BINARY_MUL,
                                   {bounds.start_value, scale_const});
        if (candidate.base != nullptr) {
            start = builder.call(iv_type, ArithmeticOp::BINARY_ADD,
                                 {candidate.base, start});
        }
        // Accumulator phi at the end of the header's phi run.
        Instruction *last_phi = nullptr;
        for (auto *inst : header->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            last_phi = inst;
        }
        if (last_phi != nullptr) {
            builder.set_insertion_point(last_phi);
        } else {
            builder.set_insertion_point(header);
        }
        auto *acc = builder.phi(iv_type);
        // Advance in the latch: acc + stride * scale.
        auto *latch_terminator = latch->terminator();
        LUISA_ASSERT(latch_terminator != nullptr,
                     "Natural loop latch must be terminated.");
        builder.set_insertion_point(latch_terminator->prev());
        auto *increment_const = make_wrapped_integer_constant(
            module, iv_type, increment_bits);
        LUISA_ASSERT(increment_const != nullptr,
                     "Induction variable must have an integer type.");
        auto *acc_next = builder.call(iv_type, ArithmeticOp::BINARY_ADD,
                                      {acc, increment_const});
        acc->add_incoming(start, preheader);
        acc->add_incoming(acc_next, latch);
        // Replace in-loop uses of the candidate root with the accumulator.
        for (auto *use : in_loop_uses) {
            auto owned_use = use->remove_self();
            owned_use->set_value(acc);
            acc->use_list().push_front(std::move(owned_use));
        }
        info.simplified_iv_count++;
    }
}

void strength_reduce_indvars_on_plain_cfg(FunctionDefinition *def,
                                          IndVarSimplifyInfo &info) noexcept {
    if (def == nullptr || contains_structured_control_flow(def)) { return; }
    auto dom_tree = compute_dom_tree(def);
    auto loops = discover_natural_loops(def, dom_tree);
    for (auto &loop : loops) {
        strength_reduce_loop_ivs(def, loop, info);
    }
}

}// namespace

}// namespace

IndVarSimplifyInfo indvar_simplify_pass_run_on_function(
    FunctionDefinition *def, IndVarSimplifyOptions options) noexcept {
    IndVarSimplifyInfo info;
    if (def != nullptr) {
        indvar_simplify_on_function_def(def, info);
        simplify_plain_cfg_ivs(def, info);
        if (options.enable_iv_strength_reduction) {
            strength_reduce_indvars_on_plain_cfg(def, info);
        }
    }
    return info;
}

IndVarSimplifyInfo indvar_simplify_pass_run_on_function(FunctionDefinition *def) noexcept {
    return indvar_simplify_pass_run_on_function(def, IndVarSimplifyOptions{});
}

IndVarSimplifyInfo indvar_simplify_pass_run_on_module(
    Module *module, IndVarSimplifyOptions options, PassReport *report) noexcept {
    IndVarSimplifyInfo info;
    if (module != nullptr) {
        for (auto *f : module->function_list()) {
            if (auto *def = f == nullptr ? nullptr : f->definition()) {
                indvar_simplify_on_function_def(def, info);
                simplify_plain_cfg_ivs(def, info);
                if (options.enable_iv_strength_reduction) {
                    strength_reduce_indvars_on_plain_cfg(def, info);
                }
            }
        }
    }
    if (report != nullptr) {
        report->set("simplified_iv", info.simplified_iv_count);
        report->set("removed_dead_iv", info.removed_dead_iv_count);
    }
    return info;
}

IndVarSimplifyInfo indvar_simplify_pass_run_on_module(Module *module, PassReport *report) noexcept {
    return indvar_simplify_pass_run_on_module(module, IndVarSimplifyOptions{}, report);
}

}// namespace luisa::compute::xir
