#pragma once

#include <luisa/xir/instruction.h>

namespace luisa::compute::xir {

enum struct CoroDedicatedSlotKind : uint8_t {
    NONE = 0u,
    DEDICATED = 1u,
    SHARED_READ = 2u,
};

class LUISA_XIR_API AllocaInst final : public InstructionOpMixin<AllocaOp, DerivedInstruction<AllocaInst, DerivedInstructionTag::ALLOCA>> {
private:
    // Nonzero only for the static activation's return selector. Keeping this
    // slot explicit preserves matched call/return analysis through promotion.
    uint32_t _coro_return_selector{0u};
    // Marks slots that must occupy dedicated coroutine frame fields (and
    // distinguishes shared_read columns eligible for cross-block reload).
    CoroDedicatedSlotKind _coro_dedicated_slot_kind{CoroDedicatedSlotKind::NONE};
public:
    [[nodiscard]] uint32_t coro_return_selector() const noexcept { return _coro_return_selector; }
    void set_coro_return_selector(uint32_t id) noexcept { _coro_return_selector = id; }
    [[nodiscard]] bool coro_dedicated_slot() const noexcept {
        return _coro_dedicated_slot_kind != CoroDedicatedSlotKind::NONE;
    }
    [[nodiscard]] bool coro_shared_read_slot() const noexcept {
        return _coro_dedicated_slot_kind == CoroDedicatedSlotKind::SHARED_READ;
    }
    [[nodiscard]] CoroDedicatedSlotKind coro_dedicated_slot_kind() const noexcept {
        return _coro_dedicated_slot_kind;
    }
    void set_coro_dedicated_slot(bool dedicated) noexcept {
        _coro_dedicated_slot_kind = dedicated ? CoroDedicatedSlotKind::DEDICATED : CoroDedicatedSlotKind::NONE;
    }
    void set_coro_dedicated_slot_kind(CoroDedicatedSlotKind kind) noexcept {
        _coro_dedicated_slot_kind = kind;
    }
    AllocaInst(BasicBlock *parent_block, const Type *type, AllocaOp op) noexcept;
    [[nodiscard]] auto is_local() const noexcept { return op() == AllocaOp::LOCAL; }
    [[nodiscard]] auto is_shared() const noexcept { return op() == AllocaOp::SHARED; }
    [[nodiscard]] bool is_lvalue() const noexcept override { return true; }
    [[nodiscard]] AllocaInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

}// namespace luisa::compute::xir
