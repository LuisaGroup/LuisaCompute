#pragma once

#include <luisa/core/dll_export.h>
#include <luisa/xir/function.h>
#include <luisa/xir/op.h>
#include <luisa/xir/instruction.h>
#include <luisa/ast/type.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/function_attrs.h>

namespace luisa::compute::xir {

static constexpr uint32_t TERMINAL_TOKEN = 0xFFFFFFFFu;

class AllocaInst;
class PhiInst;
class Value;
class Instruction;
class XIRBuilder;
class FunctionDefinition;

struct InstructionCloneValueResolver;

[[nodiscard]] LUISA_XIR_API Value *trace_pointer_base_value(Value *pointer) noexcept;
[[nodiscard]] LUISA_XIR_API AllocaInst *trace_pointer_base_local_alloca_inst(Value *pointer) noexcept;
// Returns true if the function still contains structured control-flow
// instructions that are not native raw-CFG terminators. IndexedBranchInst is
// the raw multi-way branch; SwitchInst is always structured.
[[nodiscard]] LUISA_XIR_API bool contains_structured_control_flow(FunctionDefinition *function) noexcept;
[[nodiscard]] LUISA_XIR_API bool remove_redundant_phi_instruction(PhiInst *phi) noexcept;
// Live annotated Phis are not folded into shared values because there would be
// no unique replacement metadata owner. Null inputs are no-ops.
[[nodiscard]] LUISA_XIR_API bool simplify_phi_instruction(PhiInst *phi, const DomTree *dom_tree = nullptr) noexcept;
// When lowering is required, Phi metadata is cloned onto the generated load.
LUISA_XIR_API void lower_phi_node_to_local_variable(PhiInst *phi) noexcept;
LUISA_XIR_API void hoist_alloca_instructions_to_entry_block(FunctionDefinition *f) noexcept;

[[nodiscard]] bool eval_scalar_op(const Type *type, ArithmeticOp op,
                                  void *data,
                                  const void *op0_data,
                                  const Type *op1_type,
                                  const void *op1_data,
                                  const void *op2_data) noexcept;
[[nodiscard]] bool eval_pow_int_op(const Type *result_type,
                                   const Type *exponent_type,
                                   void *data,
                                   const void *base_data,
                                   const void *exponent_data) noexcept;

struct InstructionMemoryInfo {
    MemoryScope scope{MemoryScope::NONE};
    MemoryEffects effects{MemoryEffects::NONE};
    bool is_volatile{false};

    [[nodiscard]] constexpr bool is_pure() const noexcept {
        return effects == MemoryEffects::NONE && !is_volatile;
    }
    [[nodiscard]] constexpr bool reads_memory() const noexcept {
        return has_read(effects);
    }
    [[nodiscard]] constexpr bool writes_memory() const noexcept {
        return has_write(effects);
    }
    [[nodiscard]] constexpr bool is_removable_if_unused() const noexcept {
        return !has_write(effects) && !is_volatile;
    }
    [[nodiscard]] constexpr bool is_safe_to_value_number() const noexcept {
        return is_pure();
    }
};

[[nodiscard]] LUISA_XIR_API InstructionMemoryInfo get_memory_info(Instruction *inst) noexcept;
[[nodiscard]] LUISA_XIR_API InstructionMemoryInfo get_memory_info(
    Instruction *inst, const FunctionAttrsAnalysis *attrs) noexcept;

[[nodiscard]] inline bool has_single_use(const Value *value) noexcept {
    if (value == nullptr) { return false; }
    auto &&uses = value->use_list();
    return !uses.empty() && uses.front()->next() == nullptr;
}

[[nodiscard]] inline bool has_at_most_one_use(const Value *value) noexcept {
    if (value == nullptr) { return true; }
    auto &&uses = value->use_list();
    return uses.empty() || uses.front()->next() == nullptr;
}

[[nodiscard]] inline bool has_exact_two_uses(const Value *value) noexcept {
    if (value == nullptr) { return false; }
    auto &&uses = value->use_list();
    if (uses.empty()) { return false; }
    auto *first = uses.front();
    auto *second = first->next();
    return second != nullptr && second->next() == nullptr;
}

[[nodiscard]] inline bool has_exact_use_count(const Value *value,
                                               size_t expected) noexcept {
    if (expected == 0u) { return value == nullptr || value->use_list().empty(); }
    if (value == nullptr) { return false; }
    if (expected == 1u) { return has_single_use(value); }
    if (expected == 2u) { return has_exact_two_uses(value); }
    size_t count = 0u;
    for (auto *use : value->use_list()) {
        static_cast<void>(use);
        if (++count > expected) { return false; }
    }
    return count == expected;
}

[[nodiscard]] constexpr bool is_task_region_control_flow(DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case DerivedInstructionTag::AWAIT:
        case DerivedInstructionTag::ASYNC:
        case DerivedInstructionTag::SPAWN:
        case DerivedInstructionTag::JOIN: return true;
        default: return false;
    }
}

// Entering and completing a task can both move execution to another
// continuation, even for an otherwise suspension-free group.
[[nodiscard]] constexpr bool is_coro_control_flow(DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case DerivedInstructionTag::AWAIT:
        case DerivedInstructionTag::ASYNC:
        case DerivedInstructionTag::SPAWN:
        case DerivedInstructionTag::JOIN:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE: return true;
        default: return false;
    }
}

[[nodiscard]] LUISA_XIR_API bool function_has_coro_ops(
    const FunctionDefinition *def) noexcept;

// For local rewrites which need neither dominance nor execution order.
// A suspend has no ordinary successor. Scan owned blocks in this case so
// that a resume and its successors get the same cleanup as the entry.
// Preserve the usual traversal order for functions without suspension.
template<typename Visit>
void traverse_local_instructions(FunctionDefinition *definition, Visit &&visit) noexcept {
    for (auto *block : definition->basic_blocks()) {
        if (block->is_terminated() &&
            block->terminator()->derived_instruction_tag() == DerivedInstructionTag::CORO_SUSPEND) {
            for (auto *owned : definition->basic_blocks()) {
                owned->traverse_instructions(visit);
            }
            return;
        }
    }
    definition->traverse_instructions(visit);
}

[[nodiscard]] LUISA_XIR_API bool function_has_any_call(
    const FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API bool module_has_any_call(
    const Module *module) noexcept;
[[nodiscard]] LUISA_XIR_API bool function_may_have_loops(
    const FunctionDefinition *def) noexcept;

// Returns whether evaluating an arithmetic operation is total for every
// verifier-accepted operand bit pattern and has no implicit control/resource
// effect. The implementation is an explicit whitelist: newly added operations
// fail closed until their speculation contract is audited.
[[nodiscard]] LUISA_XIR_API bool is_arithmetic_op_safe_to_speculate(
    ArithmeticOp op) noexcept;

// Returns true when `value` is a pure non-terminator instruction whose
// transitive users (within `max_depth`) are all `AssumeInst`s, and at least
// one `AssumeInst` uses it directly or transitively. Such values only keep
// optimization hints alive and must not inflate loop / branch code-size or
// register-pressure estimates.
[[nodiscard]] LUISA_XIR_API bool is_ephemeral_value(
    const Value *value, size_t max_depth = 8u) noexcept;

// Counts uses of `value` that are not `AssumeInst`s and do not belong to a
// transitive chain of ephemeral values feeding only `AssumeInst`s.
[[nodiscard]] LUISA_XIR_API size_t count_non_assume_uses(
    const Value *value) noexcept;

}// namespace luisa::compute::xir
