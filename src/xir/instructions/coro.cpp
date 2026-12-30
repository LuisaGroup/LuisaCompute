#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/core/logging.h>

#include <luisa/xir/basic_block.h>

namespace luisa::compute::xir {

BasicBlock *TaskGroupTerminator::task_block(size_t i) noexcept {
    return static_cast<BasicBlock *>(operand(i));
}

const BasicBlock *TaskGroupTerminator::task_block(size_t i) const noexcept {
    return static_cast<const BasicBlock *>(operand(i));
}

void TaskGroupTerminator::add_task(luisa::string name, BasicBlock *entry, bool inline_task) noexcept {
    _tasks.emplace_back(Task{std::move(name), inline_task});
    add_operand(entry);
}

void TaskGroupTerminator::copy_tasks_from(const TaskGroupTerminator &other, InstructionCloneValueResolver *resolver) noexcept {
    auto block = [resolver](const BasicBlock *src) noexcept {
        return resolver ? static_cast<BasicBlock *>(resolver->resolve(src)) : const_cast<BasicBlock *>(src);
    };
    set_merge_block(block(other.merge_block()));
    for (auto i = 0u; i < other.task_count(); ++i) {
        add_task(other.task_name(i), block(other.task_block(i)), other.task_is_inline(i));
    }
}

AwaitInst *AwaitInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    auto *inst = b.await_();
    inst->copy_tasks_from(*this, &resolver);
    return inst;
}

AsyncInst *AsyncInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    return b.async_(static_cast<BasicBlock *>(resolver.resolve(target_block())), is_inline());
}

SpawnInst *SpawnInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    auto *inst = b.spawn();
    inst->copy_tasks_from(*this, &resolver);
    return inst;
}

JoinInst *JoinInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    return b.join(static_cast<BasicBlock *>(resolver.resolve(target_block())));
}

CoroSuspendInst::CoroSuspendInst(BasicBlock *parent_block, uint32_t token, luisa::string name, Value *frame) noexcept
    : CoroSuspendInst{parent_block, token, std::move(name), frame,
                      {}, {}} {}

CoroSuspendInst::CoroSuspendInst(
    BasicBlock *parent_block, uint32_t token, luisa::string name,
    Value *frame, luisa::span<const luisa::string> frame_export_names,
    luisa::span<Value *const> frame_export_values) noexcept
    : CoroSuspendInst{parent_block, token, std::move(name), frame,
                      frame_export_names, frame_export_values,
                      {}, {}} {}

CoroSuspendInst::CoroSuspendInst(
    BasicBlock *parent_block, uint32_t token, luisa::string name,
    Value *frame, luisa::span<const luisa::string> frame_export_names,
    luisa::span<Value *const> frame_export_values,
    luisa::vector<CoroSuspendExtensionPtr> extensions,
    luisa::span<Value *const> extension_binding_values,
    luisa::span<const CoroSuspendBridgeAccess> bridge_slot_accesses,
    luisa::span<Value *const> bridge_slot_values) noexcept
    : Super{parent_block}, _token{token}, _name{std::move(name)},
      _frame_export_names{frame_export_names.begin(),
                          frame_export_names.end()},
      _extensions{std::move(extensions)},
      _extension_binding_value_count{
          extension_binding_values.size()},
      _bridge_slot_accesses{bridge_slot_accesses.begin(),
                            bridge_slot_accesses.end()} {
    LUISA_ASSERT(
        frame_export_names.size() == frame_export_values.size(),
        "Coroutine suspension frame export name/value counts differ.");
    LUISA_ASSERT(
        bridge_slot_accesses.size() == bridge_slot_values.size(),
        "Coroutine suspension bridge slot access/value counts differ.");
    reserve_operands(operand_index_frame_export_offset +
                     frame_export_values.size() +
                     extension_binding_values.size() +
                     bridge_slot_values.size());
    add_operand(frame);
    for (auto *value : frame_export_values) { add_operand(value); }
    for (auto *value : extension_binding_values) { add_operand(value); }
    for (auto *value : bridge_slot_values) { add_operand(value); }
}

CoroSuspendInst *CoroSuspendInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    luisa::vector<Value *> values;
    values.reserve(frame_export_count());
    for (size_t i = 0u; i < frame_export_count(); ++i) {
        values.emplace_back(resolver.resolve(frame_export_value(i)));
    }
    luisa::vector<CoroSuspendExtensionPtr> extensions;
    extensions.reserve(_extensions.size());
    for (auto &&extension : _extensions) {
        extensions.emplace_back(extension->clone());
    }
    luisa::vector<Value *> binding_values;
    binding_values.reserve(extension_binding_value_count());
    for (size_t i = 0u; i < extension_binding_value_count(); ++i) {
        binding_values.emplace_back(
            resolver.resolve(extension_binding_value(i)));
    }
    luisa::vector<Value *> bridge_values;
    bridge_values.reserve(bridge_slot_count());
    for (size_t i = 0u; i < bridge_slot_count(); ++i) {
        bridge_values.emplace_back(
            resolver.resolve(bridge_slot_value(i)));
    }
    return b.coro_suspend(
        token(), luisa::string{name()}, resolver.resolve(frame()),
        frame_export_names(), luisa::span{values},
        std::move(extensions), luisa::span{binding_values},
        bridge_slot_accesses(), luisa::span{bridge_values});
}

CoroResumeInst::CoroResumeInst(BasicBlock *parent_block, uint32_t token, Value *frame) noexcept
    : Super{parent_block, nullptr}, _token{token} {
    set_operands(std::array{frame});
}

CoroResumeInst *CoroResumeInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    return b.coro_resume(token(), resolver.resolve(frame()));
}

CoroTerminateInst::CoroTerminateInst(BasicBlock *parent_block) noexcept
    : Super{parent_block} {}

CoroTerminateInst *CoroTerminateInst::clone(XIRBuilder &b, InstructionCloneValueResolver &resolver) const noexcept {
    return b.coro_terminate();
}

}
