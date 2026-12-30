#pragma once

#include <type_traits>
#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/passes/task_regions.h>

namespace luisa::compute::xir::detail {

// The parallel region has the same CFG edges in either form. Unlike a
// selection, it neither tests a selector nor chooses one incoming result.
// Preserve the pairing through round trips even when a task has many exits.
template<bool Structured>
[[nodiscard]] size_t convert_task_control_flow(FunctionDefinition *def) noexcept {
    using Group = std::conditional_t<Structured, SpawnInst, AwaitInst>;
    using Arrival = std::conditional_t<Structured, JoinInst, AsyncInst>;
    // Raw joins carry no placement. Recover every normal exit, including
    // resumes and nested groups, from the owning spawn before rewriting it.
    luisa::unordered_set<const BasicBlock *> inline_exits;
    if constexpr (Structured) {
        bool has_tasks = false;
        for (auto *bb : def->basic_blocks()) {
            if (bb->is_terminated() && bb->terminator()->isa<SpawnInst>()) {
                has_tasks = true;
                break;
            }
        }
        if (has_tasks) {
            auto regions = collect_task_regions(def);
            LUISA_ASSERT(regions.succeeded(), "Invalid task group: {}", regions.error);
            for (auto &&region : regions.groups) {
                if (!region.group->isa<SpawnInst>()) { continue; }
                for (size_t i = 0; i < region.tasks.size(); ++i) {
                    if (!region.group->task_is_inline(i)) { continue; }
                    for (auto *bb : region.tasks[i]) {
                        auto *term = bb->terminator();
                        if (term->isa<JoinInst>() && term->operand(0u) == region.group->merge_block()) {
                            inline_exits.emplace(bb);
                        }
                    }
                }
            }
        }
    }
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
            if constexpr (Structured) { replacement = b.async_(target, inline_exits.contains(block)); }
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
