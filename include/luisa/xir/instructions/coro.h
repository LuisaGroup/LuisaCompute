#pragma once

#include <luisa/ast/coro_suspend.h>
#include <luisa/xir/instruction.h>

namespace luisa::compute::xir {

// A group launches *all* its named regions. Its only CFG successors are
// the region entries. The continuation is not an extra executable edge.
// Mutable captures are ordinary enclosing lvalues. Results become visible
// together on completion, never through a phi selecting one sibling.
class LUISA_XIR_API TaskGroupTerminator : public ControlFlowMergeMixin<TerminatorInstruction> {
private:
    struct Task {
        luisa::string name;
        bool inline_task;
    };
    luisa::vector<Task> _tasks;

public:
    using Super::Super;
    [[nodiscard]] auto task_count() const noexcept { return _tasks.size(); }
    [[nodiscard]] const auto &task_name(size_t i) const noexcept { return _tasks[i].name; }
    [[nodiscard]] bool task_is_inline(size_t i) const noexcept { return _tasks[i].inline_task; }
    [[nodiscard]] BasicBlock *task_block(size_t i) noexcept;
    [[nodiscard]] const BasicBlock *task_block(size_t i) const noexcept;
    void add_task(luisa::string name, BasicBlock *entry, bool inline_task = false) noexcept;
    void copy_tasks_from(const TaskGroupTerminator &other, InstructionCloneValueResolver *resolver = nullptr) noexcept;
};

// Each async region has one entry. All normal exits, including local early
// returns, terminate in AsyncInst targeting this await's merge block.
class LUISA_XIR_API AwaitInst final : public DerivedInstruction<AwaitInst, DerivedInstructionTag::AWAIT, TaskGroupTerminator> {
public:
    using Super::Super;
    [[nodiscard]] AwaitInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

class LUISA_XIR_API AsyncInst final : public DerivedBranchInstruction<AsyncInst, DerivedInstructionTag::ASYNC> {
private:
    bool _inline_task{false};

public:
    using Super::Super;
    [[nodiscard]] bool is_inline() const noexcept { return _inline_task; }
    void set_inline(bool value) noexcept { _inline_task = value; }
    [[nodiscard]] AsyncInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

// Raw CFG retains the non-edge continuation for pairing and validation.
// Each JoinInst contributes one arrival for its task. Only the final
// arrival of this parent invocation releases its continuation.
class LUISA_XIR_API SpawnInst final : public DerivedInstruction<SpawnInst, DerivedInstructionTag::SPAWN, TaskGroupTerminator> {
public:
    using Super::Super;
    [[nodiscard]] SpawnInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

class LUISA_XIR_API JoinInst final : public DerivedBranchInstruction<JoinInst, DerivedInstructionTag::JOIN> {
public:
    using Super::Super;
    [[nodiscard]] JoinInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

enum struct CoroSuspendBridgeAccess : uint8_t {
    READ = 0u,
    WRITE = 1u,
    READ_WRITE = 2u,
};

// Note: this instruction must be the terminator of a basic block.
class LUISA_XIR_API CoroSuspendInst final : public DerivedTerminatorInstruction<CoroSuspendInst, DerivedInstructionTag::CORO_SUSPEND> {

private:
    uint32_t _token;
    luisa::string _name;
    // Scheduler-visible values are part of the coroutine ABI rather than
    // diagnostic names attached to ordinary SSA values. Operand zero remains
    // the optional materialized frame; operands [1, n) are explicitly named
    // values. Distillation makes each exported value resident on this exact
    // suspension edge, where a scheduler can inspect the waiting frame before
    // the target continuation resumes.
    luisa::vector<luisa::string> _frame_export_names;
    // The complete normalized extension objects are retained here. Their
    // CoroSuspendBinding indices resolve into the trailing owner operands;
    // bindings are only one part of each extension's schema.
    luisa::vector<CoroSuspendExtensionPtr> _extensions;
    size_t _extension_binding_value_count{0u};
    // Strongly-typed cross-domain scheduler bridge slots (e.g. $await/$async
    // join counter, parent_slot, shared_read/seed/writeback dedicated allocas).
    // Trailing operands after extension bindings; never fabricated as user
    // CoroSuspendExtension objects.
    luisa::vector<CoroSuspendBridgeAccess> _bridge_slot_accesses;

public:
    static constexpr size_t operand_index_frame = 0u;
    static constexpr size_t operand_index_frame_export_offset = 1u;

public:
    CoroSuspendInst(BasicBlock *parent_block, uint32_t token, luisa::string name, Value *frame) noexcept;
    CoroSuspendInst(BasicBlock *parent_block, uint32_t token,
                    luisa::string name, Value *frame,
                    luisa::span<const luisa::string> frame_export_names,
                    luisa::span<Value *const> frame_export_values) noexcept;
    CoroSuspendInst(
        BasicBlock *parent_block, uint32_t token,
        luisa::string name, Value *frame,
        luisa::span<const luisa::string> frame_export_names,
        luisa::span<Value *const> frame_export_values,
        luisa::vector<CoroSuspendExtensionPtr> extensions,
        luisa::span<Value *const> extension_binding_values,
        luisa::span<const CoroSuspendBridgeAccess> bridge_slot_accesses = {},
        luisa::span<Value *const> bridge_slot_values = {}) noexcept;

    [[nodiscard]] auto token() const noexcept { return _token; }
    [[nodiscard]] const luisa::string &name() const noexcept { return _name; }
    [[nodiscard]] auto frame() noexcept { return operand(operand_index_frame); }
    [[nodiscard]] auto frame() const noexcept { return operand(operand_index_frame); }
    [[nodiscard]] auto frame_export_count() const noexcept {
        return _frame_export_names.size();
    }
    [[nodiscard]] auto frame_export_names() const noexcept {
        return luisa::span<const luisa::string>{_frame_export_names};
    }
    [[nodiscard]] auto frame_export_name(size_t index) const noexcept
        -> const luisa::string & {
        return _frame_export_names[index];
    }
    [[nodiscard]] auto frame_export_value(size_t index) noexcept {
        return operand(operand_index_frame_export_offset + index);
    }
    [[nodiscard]] auto frame_export_value(size_t index) const noexcept {
        return operand(operand_index_frame_export_offset + index);
    }
    [[nodiscard]] auto extensions() const noexcept {
        return luisa::span<const CoroSuspendExtensionPtr>{_extensions};
    }
    [[nodiscard]] auto extension_binding_value_count() const noexcept {
        return _extension_binding_value_count;
    }
    [[nodiscard]] auto operand_index_extension_binding_offset() const noexcept {
        return operand_index_frame_export_offset + frame_export_count();
    }
    [[nodiscard]] auto extension_binding_value(size_t index) noexcept {
        return operand(operand_index_extension_binding_offset() + index);
    }
    [[nodiscard]] auto extension_binding_value(size_t index) const noexcept {
        return operand(operand_index_extension_binding_offset() + index);
    }
    [[nodiscard]] auto bridge_slot_count() const noexcept {
        return _bridge_slot_accesses.size();
    }
    [[nodiscard]] auto bridge_slot_accesses() const noexcept {
        return luisa::span<const CoroSuspendBridgeAccess>{_bridge_slot_accesses};
    }
    [[nodiscard]] auto bridge_slot_access(size_t index) const noexcept {
        return _bridge_slot_accesses[index];
    }
    [[nodiscard]] auto operand_index_bridge_slot_offset() const noexcept {
        return operand_index_extension_binding_offset() + _extension_binding_value_count;
    }
    [[nodiscard]] auto bridge_slot_value(size_t index) noexcept {
        return operand(operand_index_bridge_slot_offset() + index);
    }
    [[nodiscard]] auto bridge_slot_value(size_t index) const noexcept {
        return operand(operand_index_bridge_slot_offset() + index);
    }

    template<typename Visitor>
    decltype(auto) accept(Visitor &&visitor) noexcept {
        return visitor(*this);
    }

    template<typename Visitor>
    decltype(auto) accept(Visitor &&visitor) const noexcept {
        return visitor(*this);
    }

    [[nodiscard]] CoroSuspendInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

class LUISA_XIR_API CoroResumeInst final : public DerivedInstruction<CoroResumeInst, DerivedInstructionTag::CORO_RESUME> {

private:
    uint32_t _token;

public:
    static constexpr size_t operand_index_frame = 0u;

public:
    CoroResumeInst(BasicBlock *parent_block, uint32_t token, Value *frame) noexcept;

    [[nodiscard]] auto token() const noexcept { return _token; }
    [[nodiscard]] auto frame() noexcept { return operand(operand_index_frame); }
    [[nodiscard]] auto frame() const noexcept { return operand(operand_index_frame); }

    template<typename Visitor>
    decltype(auto) accept(Visitor &&visitor) noexcept {
        return visitor(*this);
    }

    template<typename Visitor>
    decltype(auto) accept(Visitor &&visitor) const noexcept {
        return visitor(*this);
    }

    [[nodiscard]] CoroResumeInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

class LUISA_XIR_API CoroTerminateInst final : public DerivedTerminatorInstruction<CoroTerminateInst, DerivedInstructionTag::CORO_TERMINATE> {

public:
    explicit CoroTerminateInst(BasicBlock *parent_block) noexcept;

    template<typename Visitor>
    decltype(auto) accept(Visitor &&visitor) noexcept {
        return visitor(*this);
    }

    template<typename Visitor>
    decltype(auto) accept(Visitor &&visitor) const noexcept {
        return visitor(*this);
    }

    [[nodiscard]] CoroTerminateInst *clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept override;
};

}// namespace luisa::compute::xir
