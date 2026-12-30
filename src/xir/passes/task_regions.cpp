#include <luisa/xir/passes/task_regions.h>

#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/phi.h>

namespace luisa::compute::xir {

TaskRegions collect_task_regions(const FunctionDefinition *def) noexcept {
    TaskRegions result;
    if (def == nullptr) { return result; }
    luisa::unordered_set<const BasicBlock *> continuations;
    size_t arrivals = 0u;
    for (auto *bb : def->basic_blocks()) {
        if (!bb->is_terminated()) { continue; }
        auto *term = bb->terminator();
        if (term->isa<AwaitInst>() || term->isa<SpawnInst>()) {
            auto *group = static_cast<const TaskGroupTerminator *>(term);
            auto *merge = group->merge_block();
            if (group->task_count() == 0u || group->task_count() != group->operand_count() ||
                merge == nullptr || merge == bb || merge->parent_function() != def ||
                !continuations.emplace(merge).second) {
                return {.error = "Invalid or shared task group continuation."};
            }
            if (auto *first = merge->instructions().head_sentinel()->next();
                !first->is_sentinel() && first->isa<PhiInst>()) {
                return {.error = "Parallel task results cannot be selected by a phi."};
            }
            result.groups.emplace_back().group = group;
        } else if (term->isa<AsyncInst>() || term->isa<JoinInst>()) {
            ++arrivals;
        }
    }
    if (result.groups.empty()) {
        if (arrivals != 0u) { return {.error = "Task completion outside a group."}; }
        return result;
    }

    // A resume may be reachable only via its token. It remains part of
    // the task that suspended, even if ordinary CFG edges were simplified.
    luisa::unordered_map<uint32_t, const BasicBlock *> resumes;
    for (auto *bb : def->basic_blocks()) {
        for (auto *inst : bb->instructions()) {
            if (inst->isa<CoroResumeInst>()) {
                resumes.emplace(static_cast<const CoroResumeInst *>(inst)->token(), bb);
            }
        }
    }

    luisa::unordered_set<const BasicBlock *> completed;
    for (auto &region : result.groups) {
        auto *group = region.group;
        auto *merge = group->merge_block();
        auto structured = group->isa<AwaitInst>();
        luisa::unordered_map<const BasicBlock *, size_t> owner;
        for (auto i = 0u; i < group->task_count(); ++i) {
            if (group->task_name(i).empty() || group->operand(i) == nullptr ||
                !group->operand(i)->isa<BasicBlock>()) {
                return {.error = "A task requires a name and a block."};
            }
            auto *entry = group->task_block(i);
            auto &blocks = region.tasks.emplace_back();
            luisa::vector<const BasicBlock *> pending{entry};
            while (!pending.empty()) {
                auto *bb = pending.back();
                pending.pop_back();
                if (bb == merge || bb == group->parent_block() || bb->parent_function() != def ||
                    !bb->is_terminated()) {
                    return {.error = "Task bypasses its completion edge."};
                }
                auto [pos, inserted] = owner.try_emplace(bb, i);
                if (!inserted) {
                    if (pos->second != i) { return {.error = "Sibling tasks share control flow."}; }
                    continue;
                }
                blocks.emplace_back(bb);
                auto *term = bb->terminator();
                if (term->isa<AsyncInst>() || term->isa<JoinInst>()) {
                    if (term->operand_count() != 1u) { return {.error = "Malformed task completion."}; }
                    if (term->operand(0u) == merge) {
                        if (structured != term->isa<AsyncInst>()) {
                            return {.error = "Task completion does not match its group."};
                        }
                        if (structured && static_cast<const AsyncInst *>(term)->is_inline() != group->task_is_inline(i)) {
                            return {.error = "Async completion disagrees with its task placement."};
                        }
                        completed.emplace(bb);
                        continue;
                    }
                    // Inner completions remain part of the enclosing task.
                } else if (term->isa<CoroSuspendInst>()) {
                    auto token = static_cast<const CoroSuspendInst *>(term)->token();
                    auto it = resumes.find(token);
                    if (it == resumes.end()) { return {.error = "Task suspension has no resume."}; }
                    pending.emplace_back(it->second);
                } else if (term->derived_instruction_tag() == DerivedInstructionTag::RETURN ||
                           term->isa<CoroTerminateInst>()) {
                    return {.error = "A task cannot exit its parent function."};
                }
                bb->traverse_successors(true, [&](const BasicBlock *succ) noexcept {
                    pending.emplace_back(succ);
                });
            }
        }
        // Neither an extra predecessor into an individual task nor an
        // ordinary branch into the continuation constitutes an arrival.
        bool invalid = false;
        for (auto [bb, index] : owner) {
            bb->traverse_predecessors(true, [&](const BasicBlock *pred) noexcept {
                if (pred == group->parent_block() && bb == group->task_block(index)) { return; }
                auto iter = owner.find(pred);
                invalid |= iter == owner.end() || iter->second != index;
            });
            // A value defined in one task cannot escape as an SSA value,
            // even for a single task where ordinary dominance would allow it.
            for (auto *inst : bb->instructions()) {
                for (auto *use : inst->use_list()) {
                    auto *user = use->user();
                    if (user == nullptr || !user->isa<Instruction>()) { continue; }
                    auto iter = owner.find(static_cast<const Instruction *>(user)->parent_block());
                    invalid |= iter == owner.end() || iter->second != index;
                }
            }
        }
        merge->traverse_predecessors(false, [&](const BasicBlock *pred) noexcept {
            invalid |= !owner.contains(pred) || !completed.contains(pred);
        });
        if (invalid) { return {.error = "An edge or value crosses a task boundary."}; }
    }
    if (completed.size() != arrivals) { return {.error = "Unpaired task completion."}; }
    return result;
}

}// namespace luisa::compute::xir
