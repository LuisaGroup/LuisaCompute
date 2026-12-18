#include "control_flow_optimization.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

#include "structural_closure.h"

namespace lc::spirv {

using namespace luisa;
using namespace luisa::compute;
namespace xir = luisa::compute::xir;

namespace {

// Upper bound accepted for `LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP`: a larger value is
// clamped instead of rejected so a typo can never disable the code-size guard
// entirely.
constexpr uint64_t kMaxConfigurableTripCount = 65536u;

struct IntegralTypeBounds {
    bool is_signed{false};
    int64_t min_s{0};
    int64_t max_s{0};
    uint64_t max_u{0u};
};

[[nodiscard]] bool get_integral_type_bounds(
    const Type *type, IntegralTypeBounds &bounds) noexcept {
    if (type == nullptr) { return false; }
    switch (type->tag()) {
        case Type::Tag::INT8:
            bounds = {.is_signed = true,
                      .min_s = std::numeric_limits<int8_t>::min(),
                      .max_s = std::numeric_limits<int8_t>::max()};
            return true;
        case Type::Tag::INT16:
            bounds = {.is_signed = true,
                      .min_s = std::numeric_limits<int16_t>::min(),
                      .max_s = std::numeric_limits<int16_t>::max()};
            return true;
        case Type::Tag::INT32:
            bounds = {.is_signed = true,
                      .min_s = std::numeric_limits<int32_t>::min(),
                      .max_s = std::numeric_limits<int32_t>::max()};
            return true;
        case Type::Tag::INT64:
            bounds = {.is_signed = true,
                      .min_s = std::numeric_limits<int64_t>::min(),
                      .max_s = std::numeric_limits<int64_t>::max()};
            return true;
        case Type::Tag::UINT8:
            bounds = {.is_signed = false,
                      .max_u = std::numeric_limits<uint8_t>::max()};
            return true;
        case Type::Tag::UINT16:
            bounds = {.is_signed = false,
                      .max_u = std::numeric_limits<uint16_t>::max()};
            return true;
        case Type::Tag::UINT32:
            bounds = {.is_signed = false,
                      .max_u = std::numeric_limits<uint32_t>::max()};
            return true;
        case Type::Tag::UINT64:
            bounds = {.is_signed = false,
                      .max_u = std::numeric_limits<uint64_t>::max()};
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool extract_typed_integral_constant(
    const xir::Value *value, const Type *expected_type,
    int64_t &out_s, uint64_t &out_u) noexcept {
    if (value == nullptr || expected_type == nullptr ||
        !value->isa<xir::Constant>()) {
        return false;
    }
    auto *constant = static_cast<const xir::Constant *>(value);
    if (constant->type() != expected_type) { return false; }
    out_s = 0;
    out_u = 0u;
    switch (expected_type->tag()) {
        case Type::Tag::INT8: {
            int8_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_s = v;
            return true;
        }
        case Type::Tag::INT16: {
            int16_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_s = v;
            return true;
        }
        case Type::Tag::INT32: {
            int32_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_s = v;
            return true;
        }
        case Type::Tag::INT64: {
            int64_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_s = v;
            return true;
        }
        case Type::Tag::UINT8: {
            uint8_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_u = v;
            return true;
        }
        case Type::Tag::UINT16: {
            uint16_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_u = v;
            return true;
        }
        case Type::Tag::UINT32: {
            uint32_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_u = v;
            return true;
        }
        case Type::Tag::UINT64: {
            uint64_t v{};
            std::memcpy(&v, constant->data(), sizeof(v));
            out_u = v;
            return true;
        }
        default: return false;
    }
}

[[nodiscard]] const xir::ArithmeticInst *as_arithmetic(
    const xir::Value *value) noexcept {
    return value != nullptr && value->isa<xir::ArithmeticInst>() ?
               static_cast<const xir::ArithmeticInst *>(value) :
               nullptr;
}

// Swaps the operand order of a binary relation.
[[nodiscard]] xir::ArithmeticOp flip_relation(
    xir::ArithmeticOp op) noexcept {
    switch (op) {
        case xir::ArithmeticOp::BINARY_LESS:
            return xir::ArithmeticOp::BINARY_GREATER;
        case xir::ArithmeticOp::BINARY_LESS_EQUAL:
            return xir::ArithmeticOp::BINARY_GREATER_EQUAL;
        case xir::ArithmeticOp::BINARY_GREATER:
            return xir::ArithmeticOp::BINARY_LESS;
        case xir::ArithmeticOp::BINARY_GREATER_EQUAL:
            return xir::ArithmeticOp::BINARY_LESS_EQUAL;
        case xir::ArithmeticOp::BINARY_EQUAL:
            return xir::ArithmeticOp::BINARY_EQUAL;
        case xir::ArithmeticOp::BINARY_NOT_EQUAL:
            return xir::ArithmeticOp::BINARY_NOT_EQUAL;
        default: return op;
    }
}

// Logical negation of a binary relation.
[[nodiscard]] xir::ArithmeticOp negate_relation(
    xir::ArithmeticOp op) noexcept {
    switch (op) {
        case xir::ArithmeticOp::BINARY_LESS:
            return xir::ArithmeticOp::BINARY_GREATER_EQUAL;
        case xir::ArithmeticOp::BINARY_LESS_EQUAL:
            return xir::ArithmeticOp::BINARY_GREATER;
        case xir::ArithmeticOp::BINARY_GREATER:
            return xir::ArithmeticOp::BINARY_LESS_EQUAL;
        case xir::ArithmeticOp::BINARY_GREATER_EQUAL:
            return xir::ArithmeticOp::BINARY_LESS;
        case xir::ArithmeticOp::BINARY_EQUAL:
            return xir::ArithmeticOp::BINARY_NOT_EQUAL;
        case xir::ArithmeticOp::BINARY_NOT_EQUAL:
            return xir::ArithmeticOp::BINARY_EQUAL;
        default: return op;
    }
}

// Relations the exact trip-count proof understands as a *continue* condition.
[[nodiscard]] bool is_provable_relation(xir::ArithmeticOp op) noexcept {
    return op == xir::ArithmeticOp::BINARY_LESS ||
           op == xir::ArithmeticOp::BINARY_LESS_EQUAL ||
           op == xir::ArithmeticOp::BINARY_GREATER ||
           op == xir::ArithmeticOp::BINARY_GREATER_EQUAL ||
           op == xir::ArithmeticOp::BINARY_NOT_EQUAL;
}

// The instruction must be safe to duplicate or hint for unrolling: no
// synchronization/subgroup convergence-sensitive ops, no allocas, no calls,
// no atomics, no diagnostics. Ordinary arithmetic, memory/resource/ray-query
// accesses, and internal structured control flow stay eligible within the
// checked expanded-instruction budget.
[[nodiscard]] bool payload_is_duplicable(const xir::Instruction *instruction) noexcept {
    if (instruction == nullptr) { return false; }
    switch (instruction->derived_instruction_tag()) {
        case xir::DerivedInstructionTag::ARITHMETIC:
        case xir::DerivedInstructionTag::CAST:
        case xir::DerivedInstructionTag::PHI:
        case xir::DerivedInstructionTag::BRANCH:
        case xir::DerivedInstructionTag::CONDITIONAL_BRANCH:
        case xir::DerivedInstructionTag::IF:
        case xir::DerivedInstructionTag::SWITCH:
        case xir::DerivedInstructionTag::BREAK:
        case xir::DerivedInstructionTag::CONTINUE:
        case xir::DerivedInstructionTag::GEP:
        case xir::DerivedInstructionTag::LOAD:
        case xir::DerivedInstructionTag::STORE:
        case xir::DerivedInstructionTag::RESOURCE_QUERY:
        case xir::DerivedInstructionTag::RESOURCE_READ:
        case xir::DerivedInstructionTag::RESOURCE_WRITE:
            return true;
        default:
            // Nested loops (LOOP, SIMPLE_LOOP), ray-query state, ALLOCA,
            // ATOMIC, THREAD_GROUP, CALL, OUTLINE, PRINT, CLOCK, ASSERT,
            // RETURN, UNREACHABLE stay rejected. spirv-opt's LoopUnroller
            // requires child loops to be unrolled first (bottom-up), which a
            // single pre-emission Unroll hint on an outer loop cannot prove.
            return false;
    }
}

[[nodiscard]] bool block_payload_is_duplicable(
    const xir::BasicBlock *block,
    const xir::Instruction *expected_terminator) noexcept {
    if (block == nullptr) { return false; }
    for (auto *instruction : block->instructions()) {
        if (instruction == expected_terminator) { continue; }
        if (!payload_is_duplicable(instruction)) { return false; }
    }
    return true;
}

// SPIRV-Tools' LoopUnroller::CanPerformUnroll documents that only the loop
// induction Phi may live in the header until the module is in LCSAA form, but
// its implementation does not enforce that check: fully unrolling a loop whose
// header carries non-induction Phis fed by an internal selection merge drops
// the loop-carried accumulator updates. Only hint Unroll when the induction
// variable is the sole header Phi.
[[nodiscard]] bool header_has_only_induction_phi(
    const xir::BasicBlock *header,
    const xir::PhiInst *induction) noexcept {
    if (header == nullptr || induction == nullptr) { return false; }
    for (auto *instruction : header->instructions()) {
        if (instruction->isa<xir::PhiInst>() && instruction != induction) {
            return false;
        }
    }
    return true;
}

// Collect all blocks belonging to the loop body between `body` and `update`.
// Rejects early exits to `merge`, jumps back to `prepare`, returns/unreachables,
// and any branch/break/continue targeting outside the loop body.
[[nodiscard]] bool collect_loop_body_blocks(
    const xir::LoopInst *loop,
    luisa::vector<const xir::BasicBlock *> &out_blocks) noexcept {
    auto *prepare = loop->prepare_block();
    auto *body = loop->body_block();
    auto *update = loop->update_block();
    auto *merge = loop->merge_block();
    luisa::unordered_set<const xir::BasicBlock *> visited;
    luisa::vector<const xir::BasicBlock *> worklist;
    auto enqueue = [&](const xir::BasicBlock *target) noexcept -> bool {
        if (target == nullptr || target == merge || target == prepare) {
            return false;
        }
        if (target == update) { return true; }
        if (visited.emplace(target).second) {
            worklist.emplace_back(target);
        }
        return true;
    };
    if (!enqueue(body)) { return false; }
    while (!worklist.empty()) {
        auto *bb = worklist.back();
        worklist.pop_back();
        out_blocks.emplace_back(bb);
        auto *term = bb->terminator();
        if (term == nullptr) { return false; }
        switch (term->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::BRANCH: {
                auto *br = static_cast<const xir::BranchInst *>(term);
                if (!enqueue(br->target_block())) { return false; }
                break;
            }
            case xir::DerivedInstructionTag::CONDITIONAL_BRANCH: {
                auto *cbr = static_cast<const xir::ConditionalBranchInst *>(term);
                if (!enqueue(cbr->true_block()) || !enqueue(cbr->false_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::IF: {
                auto *if_inst = static_cast<const xir::IfInst *>(term);
                if (!enqueue(if_inst->true_block()) ||
                    !enqueue(if_inst->false_block()) ||
                    !enqueue(if_inst->merge_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::SWITCH: {
                auto *sw = static_cast<const xir::SwitchInst *>(term);
                if (!enqueue(sw->default_block()) || !enqueue(sw->merge_block())) {
                    return false;
                }
                for (auto i = 0u; i < sw->case_count(); ++i) {
                    if (!enqueue(sw->case_block(i))) { return false; }
                }
                break;
            }
            case xir::DerivedInstructionTag::LOOP: {
                auto *inner = static_cast<const xir::LoopInst *>(term);
                if (!enqueue(inner->prepare_block()) ||
                    !enqueue(inner->body_block()) ||
                    !enqueue(inner->update_block()) ||
                    !enqueue(inner->merge_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::SIMPLE_LOOP: {
                auto *inner = static_cast<const xir::SimpleLoopInst *>(term);
                if (!enqueue(inner->body_block()) ||
                    !enqueue(inner->merge_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::BREAK: {
                auto *brk = static_cast<const xir::BreakInst *>(term);
                // Only breaks targeting an inner loop's merge block stay inside
                // the outer loop; breaking to outer `merge` is rejected by enqueue.
                if (!enqueue(brk->target_block())) { return false; }
                break;
            }
            case xir::DerivedInstructionTag::CONTINUE: {
                auto *cont = static_cast<const xir::ContinueInst *>(term);
                if (!enqueue(cont->target_block())) { return false; }
                break;
            }
            default:
                return false;
        }
    }
    return !out_blocks.empty();
}

[[nodiscard]] size_t block_instruction_count(const xir::BasicBlock *block) noexcept {
    if (block == nullptr) { return 0u; }
    auto count = size_t{0u};
    for (auto *instruction : block->instructions()) {
        static_cast<void>(instruction);
        count++;
    }
    return count;
}

// A block that leaves the loop immediately: either it *is* the merge block, or it
// is a single-instruction stub that branch/breaks straight to the merge block.
[[nodiscard]] bool is_loop_exit_block(
    const xir::BasicBlock *block, const xir::BasicBlock *merge) noexcept {
    if (block == nullptr) { return false; }
    if (block == merge) { return true; }
    if (block_instruction_count(block) != 1u) { return false; }
    auto *term = block->terminator();
    if (term == nullptr) { return false; }
    switch (term->derived_instruction_tag()) {
        case xir::DerivedInstructionTag::BREAK:
            return static_cast<const xir::BreakInst *>(term)->target_block() ==
                   merge;
        case xir::DerivedInstructionTag::BRANCH:
            return static_cast<const xir::BranchInst *>(term)->target_block() ==
                   merge;
        default: return false;
    }
}

[[nodiscard]] bool is_break_to(const xir::BasicBlock *block,
                              const xir::BasicBlock *merge) noexcept {
    if (block == nullptr || block == merge) { return false; }
    if (block_instruction_count(block) != 1u) { return false; }
    auto *term = block->terminator();
    return term != nullptr &&
           term->derived_instruction_tag() ==
               xir::DerivedInstructionTag::BREAK &&
           static_cast<const xir::BreakInst *>(term)->target_block() == merge;
}

[[nodiscard]] bool is_branch_to(const xir::BasicBlock *block,
                               const xir::BasicBlock *target) noexcept {
    if (block == nullptr) { return false; }
    if (block_instruction_count(block) != 1u) { return false; }
    auto *term = block->terminator();
    return term != nullptr &&
           term->derived_instruction_tag() ==
               xir::DerivedInstructionTag::BRANCH &&
           static_cast<const xir::BranchInst *>(term)->target_block() == target;
}

// Collects the blocks reachable from `continue_entry` inside one `SimpleLoopInst`.
// Exactly one latch block may branch/continue back to the loop header `body`;
// every early exit (`merge`, `owner`, the header exit stub, a return, ...) makes
// the loop unprovable.
[[nodiscard]] bool collect_simple_loop_body_blocks(
    const xir::BasicBlock *body, const xir::BasicBlock *merge,
    const xir::BasicBlock *owner, const xir::BasicBlock *exit_stub,
    const xir::BasicBlock *continue_entry,
    luisa::vector<const xir::BasicBlock *> &out_blocks,
    const xir::BasicBlock *&out_latch) noexcept {
    out_latch = nullptr;
    if (continue_entry == nullptr || continue_entry == body ||
        continue_entry == merge || continue_entry == owner ||
        continue_entry == exit_stub) {
        return false;
    }
    luisa::unordered_set<const xir::BasicBlock *> visited;
    luisa::vector<const xir::BasicBlock *> worklist;
    auto enqueue = [&](const xir::BasicBlock *target) noexcept -> bool {
        if (target == nullptr || target == merge || target == owner ||
            target == body || target == exit_stub) {
            return false;
        }
        if (visited.emplace(target).second) {
            worklist.emplace_back(target);
        }
        return true;
    };
    // Only a `Branch`/`Continue` may close the loop, and only exactly one block
    // may do so: a second latch would duplicate a backedge the unrolled loop
    // cannot represent.
    auto note_backedge = [&](const xir::BasicBlock *from) noexcept -> bool {
        if (out_latch != nullptr && out_latch != from) { return false; }
        out_latch = from;
        return true;
    };
    if (!enqueue(continue_entry)) { return false; }
    while (!worklist.empty()) {
        auto *bb = worklist.back();
        worklist.pop_back();
        out_blocks.emplace_back(bb);
        auto *term = bb->terminator();
        if (term == nullptr) { return false; }
        switch (term->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::BRANCH: {
                auto *target =
                    static_cast<const xir::BranchInst *>(term)->target_block();
                if (target == body) {
                    if (!note_backedge(bb)) { return false; }
                    break;
                }
                if (!enqueue(target)) { return false; }
                break;
            }
            case xir::DerivedInstructionTag::CONTINUE: {
                auto *target =
                    static_cast<const xir::ContinueInst *>(term)->target_block();
                if (target == body) {
                    if (!note_backedge(bb)) { return false; }
                    break;
                }
                if (!enqueue(target)) { return false; }
                break;
            }
            case xir::DerivedInstructionTag::CONDITIONAL_BRANCH: {
                auto *cbr =
                    static_cast<const xir::ConditionalBranchInst *>(term);
                // A conditional backedge is never one canonical latch.
                if (cbr->true_block() == body || cbr->false_block() == body) {
                    return false;
                }
                if (!enqueue(cbr->true_block()) ||
                    !enqueue(cbr->false_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::IF: {
                auto *if_inst = static_cast<const xir::IfInst *>(term);
                if (!enqueue(if_inst->true_block()) ||
                    !enqueue(if_inst->false_block()) ||
                    !enqueue(if_inst->merge_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::SWITCH: {
                auto *sw = static_cast<const xir::SwitchInst *>(term);
                if (!enqueue(sw->default_block()) ||
                    !enqueue(sw->merge_block())) {
                    return false;
                }
                for (auto i = 0u; i < sw->case_count(); ++i) {
                    if (!enqueue(sw->case_block(i))) { return false; }
                }
                break;
            }
            case xir::DerivedInstructionTag::LOOP: {
                auto *inner = static_cast<const xir::LoopInst *>(term);
                if (!enqueue(inner->prepare_block()) ||
                    !enqueue(inner->body_block()) ||
                    !enqueue(inner->update_block()) ||
                    !enqueue(inner->merge_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::SIMPLE_LOOP: {
                auto *inner = static_cast<const xir::SimpleLoopInst *>(term);
                if (!enqueue(inner->body_block()) ||
                    !enqueue(inner->merge_block())) {
                    return false;
                }
                break;
            }
            case xir::DerivedInstructionTag::BREAK: {
                auto *target =
                    static_cast<const xir::BreakInst *>(term)->target_block();
                if (target == body) { return false; }
                if (!enqueue(target)) { return false; }
                break;
            }
            default:
                return false;
        }
    }
    return !out_blocks.empty() && out_latch != nullptr;
}

[[nodiscard]] SpirvLoopControlDecision reject(luisa::string reason) noexcept {
    SpirvLoopControlDecision decision;
    decision.reason = std::move(reason);
    return decision;
}

// `SPIRV-Tools`' `LoopUnroller` only remaps external uses of loop-header PHIs
// to the final unrolled iteration. A non-PHI value defined in the loop header
// and consumed outside the loop would keep pointing at iteration 0, so any
// such loop must stay unmarked.
[[nodiscard]] bool header_has_non_phi_external_use(
    const xir::BasicBlock *header,
    const luisa::unordered_set<const xir::BasicBlock *> &loop_blocks) noexcept {
    if (header == nullptr) { return false; }
    for (auto *inst : header->instructions()) {
        if (inst == nullptr || inst->isa<xir::PhiInst>() ||
            inst->is_terminator()) {
            continue;
        }
        for (auto *use : inst->use_list()) {
            auto *user = use->user();
            if (user == nullptr) { continue; }
            if (!user->isa<xir::Instruction>()) { return true; }
            auto *user_block =
                static_cast<const xir::Instruction *>(user)->parent_block();
            if (user_block == nullptr || !loop_blocks.contains(user_block)) {
                return true;
            }
        }
    }
    return false;
}

struct TripCountProof {
    bool succeeded{false};
    uint64_t trip_count{0u};
    luisa::string reason;
};

[[nodiscard]] TripCountProof trip_count_failure(luisa::string reason) noexcept {
    return TripCountProof{.succeeded = false,
                          .trip_count = 0u,
                          .reason = std::move(reason)};
}

// Shared exact trip-count and no-wrap proof of a counted loop, used by both
// `LoopInst` (prepare/body/update/merge) and `SimpleLoopInst` (single-exit
// header). `relation` is already normalized to the *continue* comparison
// `induction <relation> bound`, `backedge_block` is the only block allowed to
// feed the step incoming, and `is_entry_incoming` decides which non-backedge
// predecessors may carry the constant initial value.
template<typename EntryIncomingPredicate>
[[nodiscard]] TripCountProof prove_loop_trip_count(
    const xir::PhiInst *induction, const xir::Value *bound_value,
    xir::ArithmeticOp relation, const xir::BasicBlock *backedge_block,
    EntryIncomingPredicate is_entry_incoming,
    uint64_t max_trip_count) noexcept {
    if (induction == nullptr) {
        return trip_count_failure("loop condition has no induction Phi operand");
    }
    const Type *induction_type = induction->type();
    IntegralTypeBounds bounds{};
    if (!get_integral_type_bounds(induction_type, bounds)) {
        return trip_count_failure(
            "induction Phi does not have a supported scalar integer type");
    }
    int64_t bound_s = 0;
    uint64_t bound_u = 0u;
    if (!extract_typed_integral_constant(
            bound_value, induction_type, bound_s, bound_u)) {
        return trip_count_failure(
            "loop bound is not an exact typed integral constant");
    }

    // Exactly one incoming from the latch (the step) and one from the entry edge
    // (the initial value).
    int64_t initial_s = 0;
    uint64_t initial_u = 0u;
    bool step_is_positive = false;
    uint64_t step_magnitude = 0u;
    auto step_found = false;
    auto initial_found = false;
    for (auto i = 0u; i < induction->incoming_count(); ++i) {
        auto incoming = induction->incoming(i);
        if (incoming.block == backedge_block) {
            if (step_found) {
                return trip_count_failure(
                    "induction Phi has more than one backedge incoming");
            }
            auto *next = as_arithmetic(incoming.value);
            if (next == nullptr || next->operand_count() != 2u ||
                next->type() != induction_type) {
                return trip_count_failure(
                    "induction step is not a two-operand arithmetic op");
            }
            auto *step_lhs = next->operand(0u);
            auto *step_rhs = next->operand(1u);
            const xir::Value *other = nullptr;
            auto add = next->op() == xir::ArithmeticOp::BINARY_ADD;
            auto sub = next->op() == xir::ArithmeticOp::BINARY_SUB;
            if (!add && !sub) {
                return trip_count_failure(
                    "induction step is not an add or subtract");
            }
            if (step_lhs == induction) {
                other = step_rhs;
            } else if (add && step_rhs == induction) {
                other = step_lhs;
            } else {
                return trip_count_failure(
                    "induction step does not use the induction Phi");
            }
            int64_t raw_step_s = 0;
            uint64_t raw_step_u = 0u;
            if (!extract_typed_integral_constant(
                    other, induction_type, raw_step_s, raw_step_u)) {
                return trip_count_failure(
                    "induction step is not an exact typed integral constant");
            }
            if (bounds.is_signed) {
                if (raw_step_s == 0) {
                    return trip_count_failure("induction step is zero");
                }
                if (add) {
                    step_is_positive = raw_step_s > 0;
                    step_magnitude = step_is_positive ?
                                         static_cast<uint64_t>(raw_step_s) :
                                         (uint64_t{0} - static_cast<uint64_t>(raw_step_s));
                } else {
                    if (raw_step_s == bounds.min_s) {
                        return trip_count_failure(
                            "signed subtraction step hits minimum type bound");
                    }
                    step_is_positive = raw_step_s < 0;
                    step_magnitude = step_is_positive ?
                                         (uint64_t{0} - static_cast<uint64_t>(raw_step_s)) :
                                         static_cast<uint64_t>(raw_step_s);
                }
            } else {
                if (raw_step_u == 0u) {
                    return trip_count_failure("induction step is zero");
                }
                step_is_positive = add;
                step_magnitude = raw_step_u;
            }
            step_found = true;
        } else {
            if (initial_found) {
                return trip_count_failure(
                    "induction Phi has more than one entry incoming");
            }
            if (!is_entry_incoming(incoming.block)) {
                return trip_count_failure(
                    "induction Phi entry incoming is not the loop preheader");
            }
            if (!extract_typed_integral_constant(
                    incoming.value, induction_type, initial_s, initial_u)) {
                return trip_count_failure(
                    "induction initial value is not an exact typed constant");
            }
            initial_found = true;
        }
    }
    if (!step_found || !initial_found) {
        return trip_count_failure(
            "induction Phi is not a two-incoming counted loop");
    }

    // Convert the comparison into an exact trip count in unsigned arithmetic,
    // and prove the induction variable cannot wrap past the type bounds before
    // exiting. A relative bound >= 2^31 is left to the ordinary loop path.
    constexpr auto bound_limit = uint64_t{1} << 31;
    uint64_t dist = 0u;
    uint64_t headroom = 0u;
    uint64_t trip_count = 0u;
    if (relation == xir::ArithmeticOp::BINARY_NOT_EQUAL) {
        // `i != bound` exits exactly on the bound, so the distance to the bound
        // has to be a whole number of steps and must not be reachable only by
        // wrapping around the type.
        if (step_is_positive) {
            if (bounds.is_signed) {
                if (bound_s < initial_s) {
                    return trip_count_failure(
                        "not-equal loop would wrap before reaching bound");
                }
                if (bound_s == initial_s) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = static_cast<uint64_t>(bound_s) -
                       static_cast<uint64_t>(initial_s);
                headroom = static_cast<uint64_t>(bounds.max_s) -
                           static_cast<uint64_t>(initial_s);
            } else {
                if (bound_u < initial_u) {
                    return trip_count_failure(
                        "not-equal loop would wrap before reaching bound");
                }
                if (bound_u == initial_u) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = bound_u - initial_u;
                headroom = bounds.max_u - initial_u;
            }
        } else {
            if (bounds.is_signed) {
                if (initial_s < bound_s) {
                    return trip_count_failure(
                        "not-equal loop would wrap before reaching bound");
                }
                if (initial_s == bound_s) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = static_cast<uint64_t>(initial_s) -
                       static_cast<uint64_t>(bound_s);
                headroom = static_cast<uint64_t>(initial_s) -
                           static_cast<uint64_t>(bounds.min_s);
            } else {
                if (initial_u < bound_u) {
                    return trip_count_failure(
                        "not-equal loop would wrap before reaching bound");
                }
                if (initial_u == bound_u) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = initial_u - bound_u;
                headroom = initial_u;
            }
        }
        if (step_magnitude == 0u || (dist % step_magnitude) != 0u) {
            return trip_count_failure(
                "not-equal loop step does not divide distance to bound");
        }
        if (dist > headroom) {
            return trip_count_failure(
                "induction variable can wrap before loop exit");
        }
        trip_count = dist / step_magnitude;
        if (trip_count == 0u || trip_count > max_trip_count) {
            return trip_count_failure(
                "loop trip count is not an exact small constant");
        }
    } else {
        const bool increasing =
            relation == xir::ArithmeticOp::BINARY_LESS ||
            relation == xir::ArithmeticOp::BINARY_LESS_EQUAL;
        const bool strict =
            relation == xir::ArithmeticOp::BINARY_LESS ||
            relation == xir::ArithmeticOp::BINARY_GREATER;
        if (increasing) {
            if (!step_is_positive) {
                return trip_count_failure(
                    "increasing comparison with non-positive step");
            }
            if (bounds.is_signed) {
                if (bound_s < initial_s) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = static_cast<uint64_t>(bound_s) -
                       static_cast<uint64_t>(initial_s);
                headroom = static_cast<uint64_t>(bounds.max_s) -
                           static_cast<uint64_t>(initial_s);
            } else {
                if (bound_u < initial_u) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = bound_u - initial_u;
                headroom = bounds.max_u - initial_u;
            }
        } else {
            if (step_is_positive) {
                return trip_count_failure(
                    "decreasing comparison with non-negative step");
            }
            if (bounds.is_signed) {
                if (initial_s < bound_s) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = static_cast<uint64_t>(initial_s) -
                       static_cast<uint64_t>(bound_s);
                headroom = static_cast<uint64_t>(initial_s) -
                           static_cast<uint64_t>(bounds.min_s);
            } else {
                if (initial_u < bound_u) {
                    return trip_count_failure("loop trip count is zero");
                }
                dist = initial_u - bound_u;
                headroom = initial_u;
            }
        }
        if (dist >= bound_limit) {
            return trip_count_failure(
                "loop trip count exceeds the proof limit");
        }
        if (strict) {
            if (dist == 0u) {
                return trip_count_failure("loop trip count is zero");
            }
            trip_count = ((dist - 1u) / step_magnitude) + 1u;
        } else {
            trip_count = (dist / step_magnitude) + 1u;
        }
        if (trip_count == 0u || trip_count > max_trip_count) {
            return trip_count_failure(
                "loop trip count is not an exact small constant");
        }
        if (step_magnitude == 0u ||
            trip_count > headroom / step_magnitude) {
            return trip_count_failure(
                "induction variable can wrap before loop exit");
        }
    }

    return TripCountProof{.succeeded = true,
                          .trip_count = trip_count,
                          .reason = "exact constant trip count within the "
                                    "code-size budget"};
}

// Parses `LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP`: a strict base-10, unsigned decimal
// integer with no sign, no surrounding whitespace and no trailing characters,
// clamped to |kMaxConfigurableTripCount|. Anything else keeps the default.
[[nodiscard]] bool parse_unroll_max_trip(const char *text,
                                        uint64_t &out_value) noexcept {
    if (text == nullptr || *text == '\0') { return false; }
    // Reject a sign or leading whitespace before handing the text to strtoull.
    if (*text < '0' || *text > '9') { return false; }
    errno = 0;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (end == text || end == nullptr || *end != '\0') { return false; }
    if (errno == ERANGE) { return false; }
    out_value = std::min<uint64_t>(static_cast<uint64_t>(parsed),
                                   kMaxConfigurableTripCount);
    return true;
}

}// namespace

ControlFlowOptimizationPlan::Options
ControlFlowOptimizationPlan::Options::from_environment() noexcept {
    Options options;
    // A/B switch for measurement: `LUISA_SPIRV_LOOP_HINTS=0` keeps every loop at
    // MaskNone. Both variables are part of the shader cache identity (see
    // xir_spirv_environment_hash in the Vulkan backend).
    if (auto value = luisa::get_environment_variable("LUISA_SPIRV_LOOP_HINTS")) {
        auto text = luisa::string_view{*value};
        if (text == "0" || text == "false" || text == "FALSE") {
            options.enable_loop_unroll = false;
        }
    }
    // Exact trip-count ceiling. `LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP=0` rejects every
    // loop, which makes the whole feature measurable against a MaskNone build.
    if (auto value =
            luisa::get_environment_variable("LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP")) {
        uint64_t configured = 0u;
        if (parse_unroll_max_trip(value->c_str(), configured)) {
            options.max_trip_count = configured;
        }
    }
    return options;
}

SpirvLoopControlDecision plan_spirv_loop_control(
    const xir::LoopInst *loop,
    ControlFlowOptimizationPlan::Options options) noexcept {
    if (loop == nullptr) { return reject("missing loop"); }
    if (!options.enable_loop_unroll) {
        return reject("loop unrolling disabled by policy");
    }
    auto *prepare = loop->prepare_block();
    auto *body = loop->body_block();
    auto *update = loop->update_block();
    auto *merge = loop->merge_block();
    if (prepare == nullptr || body == nullptr || update == nullptr ||
        merge == nullptr) {
        return reject("malformed structural loop roles");
    }
    if (prepare == body || prepare == update || body == update ||
        merge == prepare || merge == body || merge == update) {
        return reject("malformed structural loop roles");
    }

    // A counted loop needs exactly one entry edge and one backedge through the
    // declared update block.
    auto *prepare_terminator = prepare->terminator();
    if (prepare_terminator == nullptr ||
        prepare_terminator->derived_instruction_tag() !=
            xir::DerivedInstructionTag::CONDITIONAL_BRANCH) {
        return reject("loop prepare is not a conditional branch");
    }
    auto *condition_branch =
        static_cast<const xir::ConditionalBranchInst *>(prepare_terminator);
    if (condition_branch->true_block() != body ||
        condition_branch->false_block() != merge) {
        return reject("noncanonical loop prepare targets");
    }
    luisa::vector<const xir::BasicBlock *> body_blocks;
    if (!collect_loop_body_blocks(loop, body_blocks)) {
        return reject("loop body has an early exit or unsupported control flow");
    }
    {
        luisa::unordered_set<const xir::BasicBlock *> loop_blocks;
        loop_blocks.emplace(prepare);
        loop_blocks.emplace(update);
        for (auto *bb : body_blocks) { loop_blocks.emplace(bb); }
        if (header_has_non_phi_external_use(prepare, loop_blocks)) {
            return reject("loop header defines a non-PHI value used outside "
                          "the loop");
        }
    }
    auto *update_terminator = update->terminator();
    if (update_terminator == nullptr ||
        update_terminator->derived_instruction_tag() !=
            xir::DerivedInstructionTag::BRANCH) {
        return reject("loop update has an early exit or nested construct");
    }
    if (static_cast<const xir::BranchInst *>(update_terminator)->target_block() !=
        prepare) {
        return reject("loop update does not branch back to its prepare block");
    }

    // The prepare terminator must compare a single induction Phi against an
    // exact integral constant bound.
    auto *comparison = as_arithmetic(condition_branch->condition());
    if (comparison == nullptr || comparison->operand_count() != 2u) {
        return reject("loop condition is not a two-operand arithmetic compare");
    }
    if (!is_provable_relation(comparison->op())) {
        return reject("loop condition is not a provable comparison");
    }

    const xir::PhiInst *induction = nullptr;
    const xir::Value *bound_value = nullptr;
    // Normalize the comparison to `phi <relation> bound`; a bound on the left
    // side flips the relation.
    auto relation = comparison->op();
    auto *lhs = comparison->operand(0u);
    auto *rhs = comparison->operand(1u);
    if (lhs != nullptr && lhs->isa<xir::PhiInst>()) {
        induction = static_cast<const xir::PhiInst *>(lhs);
        bound_value = rhs;
    } else if (rhs != nullptr && rhs->isa<xir::PhiInst>()) {
        induction = static_cast<const xir::PhiInst *>(rhs);
        bound_value = lhs;
        relation = flip_relation(relation);
    } else {
        return reject("loop condition has no induction Phi operand");
    }
    if (induction->parent_block() != prepare) {
        return reject("induction Phi is not owned by the loop prepare block");
    }
    if (!header_has_only_induction_phi(prepare, induction)) {
        return reject("loop header carries non-induction phis");
    }
    auto proof = prove_loop_trip_count(
        induction, bound_value, relation, update,
        [](const xir::BasicBlock *) noexcept { return true; },
        options.max_trip_count);
    if (!proof.succeeded) { return reject(std::move(proof.reason)); }
    const auto trip_count = proof.trip_count;

    // No payload may be duplicated unless every instruction in the loop region
    // is safe to duplicate/hint.
    if (!block_payload_is_duplicable(prepare, prepare_terminator) ||
        !block_payload_is_duplicable(update, update_terminator)) {
        return reject("loop payload is not safe to duplicate");
    }
    auto body_instructions = block_instruction_count(prepare) +
                             block_instruction_count(update);
    for (auto *bb : body_blocks) {
        if (!block_payload_is_duplicable(bb, nullptr)) {
            return reject("loop payload is not safe to duplicate");
        }
        body_instructions += block_instruction_count(bb);
    }

    // The expanded body is the checked code-size cost of the decision.
    auto budget = static_cast<uint64_t>(body_instructions) * trip_count;
    if (budget > options.max_expanded_instructions) {
        return reject("unrolled loop exceeds the code-size budget");
    }

    SpirvLoopControlDecision decision;
    decision.mask = spv::LoopControlMask::Unroll;
    decision.trip_count = trip_count;
    decision.expanded_instruction_budget = budget;
    decision.reason = "exact constant trip count within the code-size budget";
    return decision;
}

namespace {

struct SimpleLoopHeaderShape {
    const xir::Value *condition{nullptr};
    const xir::BasicBlock *continue_entry{nullptr};
    // The block that leaves the loop, when it is a stub rather than the loop
    // merge block itself.
    const xir::BasicBlock *exit_stub{nullptr};
    // The one-instruction `Branch(if_merge)` arm of an `IfInst` header.
    const xir::BasicBlock *passthrough_arm{nullptr};
    bool exit_on_true{false};
    bool succeeded{false};
    luisa::string reason;
};

// Recognizes the two canonical single-exit header shapes of a `SimpleLoopInst`:
//   (1) `OpBranchConditional cond, <exit>, <continue>` and
//   (2) the `$while` shape the AST translator emits, an `IfInst` whose break arm
//       leaves the loop and whose other arm branches to the `if` merge block.
[[nodiscard]] SimpleLoopHeaderShape plan_simple_loop_header(
    const xir::BasicBlock *body, const xir::BasicBlock *merge) noexcept {
    auto fail = [](luisa::string reason) noexcept {
        SimpleLoopHeaderShape shape;
        shape.reason = std::move(reason);
        return shape;
    };
    auto *header = body->terminator();
    if (header == nullptr) {
        return fail("simple loop body has no terminator");
    }
    SimpleLoopHeaderShape shape;
    switch (header->derived_instruction_tag()) {
        case xir::DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *condition_branch =
                static_cast<const xir::ConditionalBranchInst *>(header);
            auto *true_block = condition_branch->true_block();
            auto *false_block = condition_branch->false_block();
            const bool true_exits = is_loop_exit_block(true_block, merge);
            const bool false_exits = is_loop_exit_block(false_block, merge);
            if (true_exits == false_exits) {
                return fail("simple loop header has no unique exit edge");
            }
            auto *exit_arm = true_exits ? true_block : false_block;
            auto *continue_arm = true_exits ? false_block : true_block;
            if (continue_arm == nullptr || continue_arm == body ||
                continue_arm == merge) {
                return fail("simple loop header continue target is invalid");
            }
            shape.exit_on_true = true_exits;
            shape.exit_stub = exit_arm == merge ? nullptr : exit_arm;
            shape.continue_entry = continue_arm;
            shape.condition = condition_branch->condition();
            break;
        }
        case xir::DerivedInstructionTag::IF: {
            auto *if_inst = static_cast<const xir::IfInst *>(header);
            auto *if_merge = if_inst->merge_block();
            if (if_merge == nullptr || if_merge == body || if_merge == merge) {
                return fail("simple loop header if-merge is invalid");
            }
            auto *true_block = if_inst->true_block();
            auto *false_block = if_inst->false_block();
            auto exits = [&](const xir::BasicBlock *block) noexcept {
                return block == merge || is_break_to(block, merge);
            };
            const bool true_exits = exits(true_block);
            const bool false_exits = exits(false_block);
            if (true_exits == false_exits) {
                return fail("simple loop header if has no unique break arm");
            }
            auto *exit_arm = true_exits ? true_block : false_block;
            auto *continue_arm = true_exits ? false_block : true_block;
            shape.exit_on_true = true_exits;
            shape.exit_stub = exit_arm == merge ? nullptr : exit_arm;
            if (exit_arm == if_merge) {
                // After `indvar_simplify` canonicalizes `!(k != N)` into
                // `k < N`, `restructure_cfg` places the loop body directly in
                // `continue_arm` (ending in `continue`) and folds the break
                // arm into `if_merge` (`exit_arm == if_merge`).
                if (continue_arm == nullptr || continue_arm == body ||
                    continue_arm == merge || continue_arm == if_merge) {
                    return fail("simple loop header if has invalid continue arm");
                }
                shape.passthrough_arm = nullptr;
                shape.continue_entry = continue_arm;
            } else {
                // After CFG simplification a `$while` loop's `IfInst` often
                // folds the empty passthrough arm straight into `if_merge`
                // (`continue_arm == if_merge`). Accept both the folded and
                // unfolded single-passthrough forms.
                if (continue_arm != if_merge &&
                    !is_branch_to(continue_arm, if_merge)) {
                    return fail("simple loop header if has no passthrough arm");
                }
                shape.passthrough_arm =
                    continue_arm == if_merge ? nullptr : continue_arm;
                shape.continue_entry = if_merge;
            }
            shape.condition = if_inst->condition();
            break;
        }
        default:
            return fail("simple loop header is not a conditional construct");
    }
    if (shape.condition == nullptr) {
        return fail("simple loop header has no condition");
    }
    shape.succeeded = true;
    return shape;
}

}// namespace

SpirvLoopControlDecision plan_spirv_loop_control(
    const xir::SimpleLoopInst *loop,
    ControlFlowOptimizationPlan::Options options) noexcept {
    if (loop == nullptr) { return reject("missing simple loop"); }
    if (!options.enable_loop_unroll) {
        return reject("loop unrolling disabled by policy");
    }
    auto *body = loop->body_block();
    auto *merge = loop->merge_block();
    auto *owner = loop->parent_block();
    if (body == nullptr || merge == nullptr || owner == nullptr) {
        return reject("malformed simple loop roles");
    }
    if (body == merge || body == owner || merge == owner) {
        return reject("malformed simple loop roles");
    }

    auto header = plan_simple_loop_header(body, merge);
    if (!header.succeeded) { return reject(std::move(header.reason)); }

    // The header condition is the *exit* condition when the break arm is the
    // true arm, so peel any logical negation first: it only toggles which arm
    // leaves the loop.
    const xir::Value *condition = header.condition;
    auto exit_on_true = header.exit_on_true;
    while (true) {
        auto *negation = as_arithmetic(condition);
        if (negation == nullptr ||
            negation->op() != xir::ArithmeticOp::UNARY_BIT_NOT ||
            negation->operand_count() != 1u ||
            negation->type() == nullptr ||
            !negation->type()->is_bool()) {
            break;
        }
        condition = negation->operand(0u);
        exit_on_true = !exit_on_true;
    }

    auto *comparison = as_arithmetic(condition);
    if (comparison == nullptr || comparison->operand_count() != 2u) {
        return reject("simple loop header is not a two-operand compare");
    }
    // Normalize to the *continue* relation: exiting on `cond` means continuing on
    // `!cond`. `i == bound` therefore continues as `i != bound`, while an
    // `i == bound` continue condition has no exact trip count.
    auto relation = exit_on_true ? negate_relation(comparison->op())
                                 : comparison->op();
    const xir::PhiInst *induction = nullptr;
    const xir::Value *bound_value = nullptr;
    auto *lhs = comparison->operand(0u);
    auto *rhs = comparison->operand(1u);
    if (lhs != nullptr && lhs->isa<xir::PhiInst>()) {
        induction = static_cast<const xir::PhiInst *>(lhs);
        bound_value = rhs;
    } else if (rhs != nullptr && rhs->isa<xir::PhiInst>()) {
        induction = static_cast<const xir::PhiInst *>(rhs);
        bound_value = lhs;
        relation = flip_relation(relation);
    } else {
        return reject("simple loop header has no induction Phi operand");
    }
    if (!is_provable_relation(relation)) {
        return reject("simple loop continue condition is not a provable "
                      "comparison");
    }
    if (induction->parent_block() != body) {
        return reject("induction Phi is not owned by the simple loop header");
    }
    if (!header_has_only_induction_phi(body, induction)) {
        return reject("simple loop header carries non-induction phis");
    }

    luisa::vector<const xir::BasicBlock *> body_blocks;
    const xir::BasicBlock *latch_block = nullptr;
    if (!collect_simple_loop_body_blocks(
            body, merge, owner, header.exit_stub, header.continue_entry,
            body_blocks, latch_block)) {
        return reject("simple loop body has an early exit, a secondary exit, "
                      "or an unsupported control flow");
    }
    {
        luisa::unordered_set<const xir::BasicBlock *> loop_blocks;
        loop_blocks.emplace(body);
        if (header.exit_stub != nullptr) {
            loop_blocks.emplace(header.exit_stub);
        }
        if (header.passthrough_arm != nullptr) {
            loop_blocks.emplace(header.passthrough_arm);
        }
        for (auto *bb : body_blocks) { loop_blocks.emplace(bb); }
        if (header_has_non_phi_external_use(body, loop_blocks)) {
            return reject("loop header defines a non-PHI value used outside "
                          "the loop");
        }
    }

    auto is_entry_incoming = [&](const xir::BasicBlock *block) noexcept {
        if (block == nullptr) { return false; }
        if (block == owner) { return true; }
        if (block == body || block == merge || block == header.exit_stub ||
            block == header.passthrough_arm) {
            return false;
        }
        return std::find(body_blocks.begin(), body_blocks.end(), block) ==
               body_blocks.end();
    };
    auto proof = prove_loop_trip_count(
        induction, bound_value, relation, latch_block, is_entry_incoming,
        options.max_trip_count);
    if (!proof.succeeded) { return reject(std::move(proof.reason)); }
    const auto trip_count = proof.trip_count;

    if (!block_payload_is_duplicable(body, body->terminator())) {
        return reject("loop payload is not safe to duplicate");
    }
    auto body_instructions = block_instruction_count(body);
    for (auto *bb : body_blocks) {
        if (!block_payload_is_duplicable(bb, nullptr)) {
            return reject("loop payload is not safe to duplicate");
        }
        body_instructions += block_instruction_count(bb);
    }
    for (auto *extra : {header.exit_stub, header.passthrough_arm}) {
        if (extra == nullptr) { continue; }
        if (!block_payload_is_duplicable(extra, nullptr)) {
            return reject("loop payload is not safe to duplicate");
        }
        body_instructions += block_instruction_count(extra);
    }

    auto budget = static_cast<uint64_t>(body_instructions) * trip_count;
    if (budget > options.max_expanded_instructions) {
        return reject("unrolled loop exceeds the code-size budget");
    }

    SpirvLoopControlDecision decision;
    decision.mask = spv::LoopControlMask::Unroll;
    decision.trip_count = trip_count;
    decision.expanded_instruction_budget = budget;
    decision.reason = "exact constant trip count within the code-size budget";
    return decision;
}

ControlFlowOptimizationPlan ControlFlowOptimizationPlan::create(
    const xir::FunctionDefinition *function,
    Options options) noexcept {
    ControlFlowOptimizationPlan plan;
    if (function == nullptr || !options.enable_loop_unroll) { return plan; }
    auto closure = collect_spirv_codegen_structural_closure(function);
    for (auto *block : closure) {
        for (auto *instruction : block->instructions()) {
            if (instruction == nullptr) { continue; }
            switch (instruction->derived_instruction_tag()) {
                case xir::DerivedInstructionTag::LOOP: {
                    auto *loop = static_cast<const xir::LoopInst *>(instruction);
                    plan._loop_decisions.emplace(
                        loop, plan_spirv_loop_control(loop, options));
                    break;
                }
                case xir::DerivedInstructionTag::SIMPLE_LOOP: {
                    auto *loop =
                        static_cast<const xir::SimpleLoopInst *>(instruction);
                    plan._simple_loop_decisions.emplace(
                        loop, plan_spirv_loop_control(loop, options));
                    break;
                }
                default: break;
            }
        }
    }
    return plan;
}

const SpirvLoopControlDecision &ControlFlowOptimizationPlan::loop_control(
    const xir::LoopInst *loop) const noexcept {
    auto iter = _loop_decisions.find(loop);
    return iter == _loop_decisions.end() ? _default_decision : iter->second;
}

const SpirvLoopControlDecision &ControlFlowOptimizationPlan::loop_control(
    const xir::SimpleLoopInst *loop) const noexcept {
    auto iter = _simple_loop_decisions.find(loop);
    return iter == _simple_loop_decisions.end() ? _default_decision
                                                : iter->second;
}

}// namespace lc::spirv
