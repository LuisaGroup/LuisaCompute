#pragma once

#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir::detail {

// The parallel region has the same CFG edges in either form. Unlike a
// selection, it neither tests a selector nor chooses one incoming result.
// Preserve the pairing through round trips even when a task has many exits.
template<bool Structured>
[[nodiscard]] size_t convert_task_control_flow(FunctionDefinition *def) noexcept {
    using Group = std::conditional_t<Structured, SpawnInst, AwaitInst>;
    using Arrival = std::conditional_t<Structured, JoinInst, AsyncInst>;
    size_t groups = 0u;
    XIRBuilder b;
    for (auto *block : def->basic_blocks()) {
        if (!block->is_terminated()) { continue; }
        auto *term = block->terminator();
        if (!term->isa<Group>() && !term->isa<Arrival>()) { continue; }
        b.set_insertion_point(term->prev());
        Instruction *replacement;
        if (term->isa<Group>()) {
            auto *dst = [&]() -> TaskGroupTerminator * {
                if constexpr (Structured) { return b.await_(); }
                else { return b.spawn(); }
            }();
            dst->copy_tasks_from(*static_cast<Group *>(term));
            replacement = dst;
            ++groups;
        } else {
            auto *target = static_cast<Arrival *>(term)->target_block();
            if constexpr (Structured) { replacement = b.async_(target); }
            else { replacement = b.join(target); }
        }
        for (auto *md : term->metadata_list()) {
            replacement->metadata_list().push_front(md->clone());
        }
        term->remove_self();
    }
    return groups;
}

}// namespace luisa::compute::xir::detail
