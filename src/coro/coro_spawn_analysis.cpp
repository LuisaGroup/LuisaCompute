#include "coro_spawn_internal.h"

#include <algorithm>
#include <limits>
#include <utility>

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/deque.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/hash.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/task_regions.h>

namespace luisa::compute::detail {
namespace {

void collect_scalar_leaves_impl(
    const Type *type,
    luisa::vector<uint32_t> &path,
    luisa::vector<ScalarLeafDesc> &out) noexcept {
    LUISA_ASSERT(type != nullptr, "Null type inside $await capture flattening.");
    if (type->is_bool()) {
        out.emplace_back(ScalarLeafDesc{
            .access_chain = path,
            .logical_type = type,
            .carrier_type = Type::of<uint32_t>(),
            .widened_bool = true});
        return;
    }
    if (type->is_scalar()) {
        out.emplace_back(ScalarLeafDesc{
            .access_chain = path,
            .logical_type = type,
            .carrier_type = type,
            .widened_bool = false});
        return;
    }
    switch (type->tag()) {
        case Type::Tag::VECTOR:
        case Type::Tag::ARRAY: {
            for (size_t i = 0u; i < type->dimension(); ++i) {
                path.emplace_back(static_cast<uint32_t>(i));
                collect_scalar_leaves_impl(type->element(), path, out);
                path.pop_back();
            }
            break;
        }
        case Type::Tag::MATRIX: {
            auto *col_type = Type::vector(type->element(), type->dimension());
            for (size_t i = 0u; i < type->dimension(); ++i) {
                path.emplace_back(static_cast<uint32_t>(i));
                collect_scalar_leaves_impl(col_type, path, out);
                path.pop_back();
            }
            break;
        }
        case Type::Tag::STRUCTURE: {
            auto members = type->members();
            for (size_t i = 0u; i < members.size(); ++i) {
                path.emplace_back(static_cast<uint32_t>(i));
                collect_scalar_leaves_impl(members[i], path, out);
                path.pop_back();
            }
            break;
        }
        default:
            LUISA_ERROR_WITH_LOCATION(
                "Unsupported capture type '{}' inside $await.",
                type->description());
    }
}

void mark_matching_leaves(
    luisa::span<const ScalarLeafDesc> leaves,
    luisa::span<const uint32_t> prefix,
    luisa::vector<uint8_t> &flags, uint8_t bits = 1u) noexcept {
    for (size_t i = 0u; i < leaves.size(); ++i) {
        const auto &lp = leaves[i].access_chain;
        if (prefix.size() <= lp.size() &&
            std::equal(prefix.begin(), prefix.end(), lp.begin())) {
            flags[i] |= bits;
        } else if (lp.size() <= prefix.size() &&
                   std::equal(lp.begin(), lp.end(), prefix.begin())) {
            flags[i] |= bits;
        }
    }
}

}// namespace

SpawnSiteDesc find_spawn_site(xir::FunctionDefinition *def) noexcept {
    auto groups = xir::collect_task_regions(def);
    LUISA_ASSERT(groups.succeeded(), "Invalid coroutine task graph: {}", groups.error);
    if (groups.groups.empty()) { return {}; }

    // Extract an outermost group. Nested groups travel with their owning
    // region and are compiled only after its parent bindings are established.
    luisa::unordered_set<const xir::BasicBlock *> children;
    for (auto &&region : groups.groups) {
        for (auto &&blocks : region.tasks) {
            for (auto *bb : blocks) { children.emplace(bb); }
        }
    }
    auto order = collect_all_blocks_rpo(def);
    for (auto &&region : groups.groups) {
        if (children.contains(region.group->parent_block())) { continue; }
        LUISA_ASSERT(region.group->isa<xir::SpawnInst>(), "Expected a destructured task group.");
        SpawnSiteDesc desc;
        desc.group = static_cast<xir::SpawnInst *>(const_cast<xir::TaskGroupTerminator *>(region.group));
        luisa::unordered_map<xir::Value *, uint32_t> indices;
        for (auto i = 0u; i < region.tasks.size(); ++i) {
            auto &job = desc.jobs.emplace_back();
            job.name = desc.group->task_name(i);
            job.entry = desc.group->task_block(i);
            for (auto *bb : region.tasks[i]) { job.members.emplace(bb); }
            for (auto *bb : order) {
                if (job.members.contains(bb)) { job.blocks.emplace_back(bb); }
            }

            // An entry alloca used only within this region belongs entirely
            // to the child. In particular it must never seed a parent spill.
            auto local_to_job = [&](xir::AllocaInst *a) noexcept {
                if (!a->is_local()) { return false; }
                for (auto *use : a->use_list()) {
                    auto *user = use->user();
                    if (!user->isa<xir::Instruction>() ||
                        !job.members.contains(static_cast<xir::Instruction *>(user)->parent_block())) {
                        return false;
                    }
                }
                return true;
            };
            luisa::unordered_set<xir::Value *> seen;
            for (auto *bb : job.blocks) {
                for (auto *inst : bb->instructions()) {
                    for (auto *use : inst->operand_uses()) {
                        auto *v = use->value();
                        if (v == nullptr || !seen.emplace(v).second) { continue; }
                        if (v->isa<xir::Instruction>()) {
                            if (job.members.contains(static_cast<xir::Instruction *>(v)->parent_block())) { continue; }
                            if (v->isa<xir::AllocaInst>() && local_to_job(static_cast<xir::AllocaInst *>(v))) {
                                job.locals.emplace_back(static_cast<xir::AllocaInst *>(v));
                                continue;
                            }
                        } else if (!v->isa<xir::Argument>()) {
                            // A special register is read by the executing worker at
                            // the point of use. Clone the operand like other globals.
                            // An earlier snapshot is an instruction or local instead.
                            continue;
                        }
                        auto [it, inserted] = indices.try_emplace(v, static_cast<uint32_t>(desc.captures.size()));
                        if (inserted) {
                            const auto *type = v->type();
                            LUISA_ASSERT(type != nullptr, "Untyped task capture.");
                            if (v->is_lvalue()) {
                                auto *base = v;
                                while (base->isa<xir::GEPInst>()) {
                                    base = static_cast<xir::GEPInst *>(base)->base();
                                }
                                LUISA_ASSERT(!base->isa<xir::AllocaInst>() ||
                                                 !static_cast<xir::AllocaInst *>(base)->is_shared(),
                                             "$async cannot capture workgroup shared storage. "
                                             "Task continuations can run on different workgroups.");
                            }
                            auto resource = type->is_resource() || type->is_custom();
                            desc.captures.emplace_back(SpawnCaptureDesc{
                                .value = v,
                                .name = luisa::format("capture_{}", it->second),
                                .type = type,
                                .is_lvalue = !resource && v->is_lvalue(),
                                .is_resource = resource});
                        }
                        job.capture_indices.emplace_back(it->second);
                    }
                }
            }
        }
        return desc;
    }
    LUISA_ERROR_WITH_LOCATION("No outermost task group.");
}

luisa::vector<ScalarLeafDesc> flatten_type_leaves(const Type *type) noexcept {
    luisa::vector<ScalarLeafDesc> leaves;
    luisa::vector<uint32_t> path;
    collect_scalar_leaves_impl(type, path, leaves);
    return leaves;
}

xir::AllocaInst *create_local_alloca(
    xir::FunctionDefinition *def,
    const Type *type,
    luisa::string_view name) noexcept {
    xir::XIRBuilder b;
    b.set_insertion_point(def->body_block()->instructions().head_sentinel());
    auto *alloca = b.alloca_local(type);
    alloca->set_name(name);
    return alloca;
}

xir::AllocaInst *create_dedicated_alloca(
    xir::FunctionDefinition *def,
    const Type *type,
    luisa::string_view name,
    bool shared_read) noexcept {
    auto *alloca = create_local_alloca(def, type, name);
    alloca->set_coro_dedicated_slot_kind(
        shared_read ? xir::CoroDedicatedSlotKind::SHARED_READ :
                      xir::CoroDedicatedSlotKind::DEDICATED);
    return alloca;
}

xir::Value *make_leaf_pointer(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *base_ptr,
    const ScalarLeafDesc &leaf) noexcept {
    if (leaf.access_chain.empty()) { return base_ptr; }
    luisa::vector<xir::Value *> indices;
    indices.reserve(leaf.access_chain.size());
    for (uint32_t idx : leaf.access_chain) {
        indices.emplace_back(module->create_constant(Type::of<uint32_t>(), &idx));
    }
    return b.gep(leaf.logical_type, base_ptr, indices);
}

xir::Value *encode_leaf_to_carrier(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *raw_val,
    bool widened_bool) noexcept {
    if (!widened_bool) { return raw_val; }
    auto *one = module->create_constant_one(Type::of<uint32_t>());
    auto *zero = module->create_constant_zero(Type::of<uint32_t>());
    return b.call(Type::of<uint32_t>(), xir::ArithmeticOp::SELECT, {zero, one, raw_val});
}

xir::Value *decode_carrier_to_leaf(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *carrier_val,
    bool widened_bool) noexcept {
    if (!widened_bool) { return carrier_val; }
    auto *zero = module->create_constant_zero(Type::of<uint32_t>());
    return b.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {carrier_val, zero});
}

namespace {

// A value can survive a suspension even though the resume block is not
// an operand of the suspend terminator. Use the same edges for the region
// traversal and for demand on the values entering each task.
class TaskControlFlow {
private:
    luisa::unordered_map<uint32_t, xir::BasicBlock *> _resume;

public:
    explicit TaskControlFlow(xir::FunctionDefinition *def) noexcept {
        for (auto *bb : def->basic_blocks()) {
            for (auto *inst : bb->instructions()) {
                if (inst->isa<xir::CoroResumeInst>()) {
                    _resume.emplace(static_cast<xir::CoroResumeInst *>(inst)->token(), bb);
                }
            }
        }
    }

    template<typename Visit>
    void successors(xir::BasicBlock *bb, Visit &&visit) const noexcept {
        if (!bb->is_terminated()) { return; }
        bb->traverse_successors(true, [&](xir::BasicBlock *next) { visit(next); });
        if (bb->terminator()->isa<xir::CoroSuspendInst>()) {
            auto token = static_cast<xir::CoroSuspendInst *>(bb->terminator())->token();
            if (auto it = _resume.find(token); it != _resume.end()) { visit(it->second); }
        }
    }
};

}// namespace

luisa::vector<xir::BasicBlock *> collect_all_blocks_rpo(
    xir::FunctionDefinition *def) noexcept {
    luisa::vector<xir::BasicBlock *> post_order;
    if (def == nullptr || def->body_block() == nullptr) { return post_order; }

    TaskControlFlow cfg{def};
    luisa::unordered_set<xir::BasicBlock *> visited;
    struct Frame {
        xir::BasicBlock *bb{nullptr};
        luisa::vector<xir::BasicBlock *> succs;
        size_t next{0u};
    };
    auto push_dfs = [&](xir::BasicBlock *start) noexcept {
        if (start == nullptr || !visited.emplace(start).second) { return; }
        luisa::vector<Frame> stack;
        auto gather_succs = [&](xir::BasicBlock *bb) noexcept {
            luisa::vector<xir::BasicBlock *> succs;
            cfg.successors(bb, [&](xir::BasicBlock *s) { succs.emplace_back(s); });
            return succs;
        };
        stack.emplace_back(Frame{start, gather_succs(start), 0u});
        while (!stack.empty()) {
            auto &top = stack.back();
            if (top.next < top.succs.size()) {
                auto *s = top.succs[top.next++];
                if (visited.emplace(s).second) {
                    stack.emplace_back(Frame{s, gather_succs(s), 0u});
                }
            } else {
                post_order.emplace_back(top.bb);
                stack.pop_back();
            }
        }
    };
    push_dfs(def->body_block());
    for (auto *bb : def->basic_blocks()) {
        push_dfs(bb);
    }
    std::reverse(post_order.begin(), post_order.end());
    return post_order;
}

ResolvedLvalueTarget resolve_lvalue_target(xir::Value *val) noexcept {
    luisa::vector<xir::GEPInst *> steps;
    while (val && val->isa<xir::GEPInst>()) {
        auto *gep = static_cast<xir::GEPInst *>(val);
        steps.emplace_back(gep);
        val = gep->base();
    }
    if (!val || !val->isa<xir::AllocaInst>() ||
        !static_cast<xir::AllocaInst *>(val)->is_local()) { return {}; }
    ResolvedLvalueTarget res{};
    res.alloca = static_cast<xir::AllocaInst *>(val);
    // Stop at the first unknown index from the root. An unknown element
    // of a.b[i] can alias other elements of a.b, but never a.c.
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
        const auto *gep = *it;
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            uint64_t idx = 0u;
            if (!xir::try_decode_constant_nonnegative_integer(gep->index(i), idx) ||
                idx > std::numeric_limits<uint32_t>::max()) {
                res.exact = false;
                return res;
            }
            res.path.emplace_back(static_cast<uint32_t>(idx));
        }
    }
    return res;
}

void analyze_job_capture_accesses(
    const SpawnJobDesc &job,
    luisa::span<const SpawnCaptureDesc> site_captures,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves,
    luisa::vector<CaptureLeafAccess> &out_access_by_capture) noexcept {
    out_access_by_capture.assign(site_captures.size(), CaptureLeafAccess{});
    for (size_t c = 0u; c < site_captures.size(); ++c) {
        out_access_by_capture[c].read_leaves.assign(capture_leaves[c].size(), 0u);
        out_access_by_capture[c].write_leaves.assign(capture_leaves[c].size(), 0u);
    }

    auto *job_fn = job.entry->parent_function();

    struct PointerTrack {
        xir::Function *fn{nullptr};
        xir::Value *val{nullptr};
        size_t cap_idx{0u};
        luisa::vector<uint32_t> path;
        bool exact{true};
    };

    struct PointerVisitKey {
        const xir::Value *val{nullptr};
        size_t cap_idx{0u};
        bool exact{true};
        luisa::vector<uint32_t> path;
        [[nodiscard]] bool operator==(const PointerVisitKey &rhs) const noexcept {
            return val == rhs.val && cap_idx == rhs.cap_idx &&
                   exact == rhs.exact && path == rhs.path;
        }
    };
    struct PointerVisitKeyHash {
        [[nodiscard]] uint64_t operator()(const PointerVisitKey &k) const noexcept {
            uint64_t h = luisa::hash64(&k.val, sizeof(k.val), luisa::hash64_default_seed);
            h = luisa::hash64(&k.cap_idx, sizeof(k.cap_idx), h);
            const uint8_t ex = k.exact ? 1u : 0u;
            h = luisa::hash64(&ex, sizeof(ex), h);
            if (!k.path.empty()) {
                h = luisa::hash64(k.path.data(), k.path.size() * sizeof(uint32_t), h);
            }
            return h;
        }
    };

    luisa::vector<PointerTrack> worklist;
    luisa::unordered_set<PointerVisitKey, PointerVisitKeyHash> visited_tracks;
    auto enqueue_track = [&](xir::Function *fn, xir::Value *val, size_t cap_idx,
                             luisa::vector<uint32_t> path, bool exact) noexcept {
        PointerVisitKey key{.val = val, .cap_idx = cap_idx, .exact = exact, .path = path};
        if (visited_tracks.emplace(std::move(key)).second) {
            worklist.emplace_back(PointerTrack{fn, val, cap_idx, std::move(path), exact});
        }
    };

    for (auto cap_idx : job.capture_indices) {
        auto *arg = site_captures[cap_idx].value;
        const auto &cap = site_captures[cap_idx];
        // Resources are bound by the kernel. The task group always joins, so
        // scalar liveness is the only access information needed here.
        if (cap.is_resource) { continue; }
        if (!cap.is_lvalue) {
            if (!arg->use_list().empty()) {
                std::fill(out_access_by_capture[cap_idx].read_leaves.begin(),
                          out_access_by_capture[cap_idx].read_leaves.end(), uint8_t{1u});
            }
            continue;
        }
        enqueue_track(job_fn, arg, cap_idx, {}, true);
    }

    while (!worklist.empty()) {
        auto item = std::move(worklist.back());
        worklist.pop_back();
        auto &acc = out_access_by_capture[item.cap_idx];
        const auto &leaves = capture_leaves[item.cap_idx];
        const auto read_kind = item.exact ? CaptureLeafAccess::projected : CaptureLeafAccess::indexed;

        for (auto *use : item.val->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<xir::Instruction>()) { continue; }
            auto *inst = static_cast<xir::Instruction *>(user);
            if (item.fn == job_fn && !job.members.contains(inst->parent_block())) { continue; }
            if (inst->isa<xir::GEPInst>() &&
                static_cast<xir::GEPInst *>(inst)->base() == item.val) {
                auto *gep = static_cast<xir::GEPInst *>(inst);
                auto next_path = item.path;
                bool next_exact = item.exact;
                if (next_exact) {
                    for (size_t i = 0u; i < gep->index_count(); ++i) {
                        uint64_t idx = 0u;
                        if (xir::try_decode_constant_nonnegative_integer(gep->index(i), idx) &&
                            idx <= std::numeric_limits<uint32_t>::max()) {
                            next_path.emplace_back(static_cast<uint32_t>(idx));
                        } else {
                            next_exact = false;
                            break;
                        }
                    }
                }
                enqueue_track(item.fn, gep, item.cap_idx, std::move(next_path), next_exact);
            } else if (inst->isa<xir::LoadInst>() &&
                       static_cast<xir::LoadInst *>(inst)->variable() == item.val) {
                mark_matching_leaves(leaves, item.path, acc.read_leaves, read_kind);
            } else if (inst->isa<xir::StoreInst>() &&
                       static_cast<xir::StoreInst *>(inst)->variable() == item.val) {
                mark_matching_leaves(leaves, item.path, acc.write_leaves);
            } else if (inst->isa<xir::AtomicInst>() &&
                       static_cast<xir::AtomicInst *>(inst)->base() == item.val) {
                mark_matching_leaves(leaves, item.path, acc.read_leaves, read_kind);
                mark_matching_leaves(leaves, item.path, acc.write_leaves);
            } else if (inst->isa<xir::CallInst>()) {
                auto *call = static_cast<xir::CallInst *>(inst);
                auto *callee = call->callee();
                auto *callee_def = callee ? callee->definition() : nullptr;
                if (callee_def == nullptr) {
                    mark_matching_leaves(leaves, item.path, acc.read_leaves, read_kind);
                    mark_matching_leaves(leaves, item.path, acc.write_leaves);
                    continue;
                }
                auto ait = callee->arguments().begin();
                for (size_t ai = 0u; ai < call->argument_count(); ++ai, ++ait) {
                    if (call->argument(ai) == item.val && ait != callee->arguments().end()) {
                        auto *formal = *ait;
                        if (formal->is_reference()) {
                            enqueue_track(callee, formal, item.cap_idx, item.path, item.exact);
                        } else {
                            mark_matching_leaves(leaves, item.path, acc.read_leaves, read_kind);
                        }
                    }
                }
            } else {
                mark_matching_leaves(leaves, item.path, acc.read_leaves, read_kind);
                mark_matching_leaves(leaves, item.path, acc.write_leaves);
            }
        }
    }
}

namespace {

// Inspect callees as well. A true cut keeps the parent schedulable
// alongside its siblings until this activation reaches the group join.

[[nodiscard]] bool tasks_may_yield(luisa::span<const SpawnJobDesc> jobs) noexcept {
    luisa::unordered_set<const xir::Function *> seen;
    luisa::vector<xir::BasicBlock *> pending;
    for (auto &job : jobs) {
        for (auto *bb : job.blocks) { pending.emplace_back(bb); }
    }
    while (!pending.empty()) {
        auto *bb = pending.back();
        pending.pop_back();
        for (auto *inst : bb->instructions()) {
            if (inst->isa<xir::CoroSuspendInst>() || inst->isa<xir::CoroResumeInst>() ||
                inst->isa<xir::SpawnInst>() || inst->isa<xir::AwaitInst>()) {
                return true;
            }
            if (!inst->isa<xir::CallInst>()) { continue; }
            auto *callee = static_cast<xir::CallInst *>(inst)->callee();
            if (seen.emplace(callee).second) {
                if (auto *def = callee->definition()) {
                    for (auto *block : def->basic_blocks()) { pending.emplace_back(block); }
                }
            }
        }
    }
    return false;
}

// A snapshot is copied as a whole for correctness. Charge a shared SSA
// projection only for the parts consumed by the task. Unknown subscripts
// do not prove reuse of any particular part of the value.
void mark_snapshot_reads(
    const SpawnJobDesc &job, const xir::Value *value,
    luisa::span<const ScalarLeafDesc> leaves,
    luisa::vector<uint32_t> &path, luisa::vector<uint8_t> &read) noexcept {
    for (auto *use : value->use_list()) {
        auto *user = use->user();
        if (!user || !user->isa<xir::Instruction>()) { continue; }
        auto *inst = static_cast<const xir::Instruction *>(user);
        if (!job.members.contains(inst->parent_block())) { continue; }
        if (inst->isa<xir::ArithmeticInst>() &&
            static_cast<const xir::ArithmeticInst *>(inst)->op() == xir::ArithmeticOp::EXTRACT &&
            inst->operand(0u) == value) {
            auto depth = path.size();
            for (size_t i = 1u; i < inst->operand_count(); ++i) {
                uint64_t index = 0u;
                if (!xir::try_decode_constant_nonnegative_integer(inst->operand(i), index) ||
                    index > std::numeric_limits<uint32_t>::max()) { break; }
                path.emplace_back(static_cast<uint32_t>(index));
            }
            if (path.size() - depth + 1u == inst->operand_count()) {
                mark_snapshot_reads(job, inst, leaves, path, read);
            }
            path.resize(depth);
        } else {
            mark_matching_leaves(leaves, path, read);
            return;
        }
    }
}

[[nodiscard]] bool share_wide_inputs(
    const SpawnSiteDesc &site,
    luisa::span<const luisa::vector<ScalarLeafDesc>> leaves,
    luisa::span<const luisa::vector<CaptureLeafAccess>> access) noexcept {
    // Non-replayable storage needed by all tasks. Count each carrier
    // once, even if it is referenced by several projections in one task.
    constexpr size_t min_shared_bytes = 128u;
    size_t common = 0u;
    luisa::vector<uint32_t> path;
    luisa::vector<uint8_t> use;
    for (auto c : site.jobs.front().capture_indices) {
        if (leaves[c].empty()) { continue; }
        auto shared = access.front()[c].read_leaves;
        const auto &capture = site.captures[c];
        for (size_t j = 0; j < site.jobs.size(); ++j) {
            const auto &mask = access[j][c];
            auto projected = !capture.is_lvalue && leaves[c].size() > 1u;
            if (projected) {
                use.assign(shared.size(), 0u);
                mark_snapshot_reads(site.jobs[j], capture.value, leaves[c], path, use);
            }
            for (size_t i = 0; i < shared.size(); ++i) {
                // A dynamic lookup materializes a table. It does not
                // prove reuse of all another task's constant projections.
                if (site.jobs.size() == 1u) {
                    // A private update still consumes its old value. A
                    // definite overwrite before any read costs no input.
                    shared[i] = mask.needs_input(i);
                } else {
                    shared[i] &= mask.read_leaves[i];
                    if (mask.write_leaves[i]) { shared[i] = 0u; }
                }
                if (projected && !use[i]) { shared[i] = 0u; }
            }
        }
        for (size_t i = 0; i < shared.size(); ++i) {
            if (shared[i]) { common += leaves[c][i].carrier_type->size(); }
        }
        if (common >= min_shared_bytes) {
            return !tasks_may_yield({site.jobs.data(), site.jobs.size() - 1u});
        }
    }
    return false;
}

// Once aliasing jobs form one component, a ready parent component can
// finish in the producer. Suspending before it would spill its private
// inputs just to resume immediately. Do not cross a real cut or move an
// entry phi to a different predecessor. Recollect captures after rewiring.
[[nodiscard]] bool inline_ready_task(const SpawnSiteDesc &site, size_t index) noexcept {
    LUISA_ASSERT(site.jobs.size() > 1u && index < site.jobs.size(), "Invalid inline task.");
    const auto &parent = site.jobs[index];
    if (tasks_may_yield({&parent, 1u})) { return false; }
    for (auto &job : site.jobs) {
        if (job.entry->instructions().front()->isa<xir::PhiInst>()) { return false; }
    }
    auto *group = site.group;
    auto *merge = group->merge_block();
    auto *admit = group->parent_block()->parent_function()->create_basic_block();
    xir::XIRBuilder b;
    b.set_insertion_point(group->prev());
    b.br(parent.entry);
    for (auto *bb : parent.blocks) {
        auto *term = bb->terminator();
        if (term->isa<xir::JoinInst>() &&
            static_cast<xir::JoinInst *>(term)->target_block() == merge) {
            b.set_insertion_point(term->prev());
            b.br(admit);
            term->remove_self();
        }
    }
    b.set_insertion_point(admit);
    auto *remaining = b.spawn();
    remaining->set_merge_block(merge);
    for (size_t i = 0; i < site.jobs.size(); ++i) {
        if (i == index) { continue; }
        remaining->add_task(site.jobs[i].name, site.jobs[i].entry);
    }
    group->remove_self();
    return true;
}

}// namespace

// Alloca identity is local to a parent activation. Tasks that access the
// same scalar, with at least one writer, cannot use independent seed and
// writeback slots. Keep each such component on a single continuation chain.
// This is one legal interleaving of the task bodies. A suspension still
// suspends the chain and nested groups retain their own completion edges.
bool coalesce_tasks(
    const SpawnSiteDesc &site,
    luisa::span<const luisa::vector<ScalarLeafDesc>> leaves,
    luisa::span<const luisa::vector<CaptureLeafAccess>> access,
    bool fuse_tasks) noexcept {
    const auto n = site.jobs.size();
    // Even one child can capture a local and a second view of it.
    // Independent child slots would break their aliasing relationship.
    if (n == 0u) { return false; }
    luisa::vector<size_t> groups(n);
    for (size_t i = 0; i < n; ++i) { groups[i] = i; }
    auto combine = [&](size_t a, size_t b) noexcept {
        const auto first = std::min(groups[a], groups[b]);
        const auto other = std::max(groups[a], groups[b]);
        if (first != other) {
            for (auto &group : groups) {
                if (group == other) { group = first; }
            }
        }
    };
    auto has_access = [](const auto &bits) noexcept {
        return std::find(bits.begin(), bits.end(), uint8_t{1u}) != bits.end();
    };
    // Usually a captured lvalue is the alloca itself. An access chain
    // created outside the group can instead be a separate capture of
    // the same storage. Never materialize two copies of an aliased view.
    struct Projection {
        ResolvedLvalueTarget target;
        bool writes;
    };
    luisa::unordered_map<xir::AllocaInst *, luisa::vector<Projection>> views;
    // A parent has one continuation. Chain all pinned tasks, along with
    // any dependent siblings, in source order. Unrelated components can
    // still run independently while the parent is suspended.
    auto pinned = n;
    for (size_t i = 0u; i < n; ++i) {
        if (site.group->task_is_inline(i)) {
            if (pinned == n) { pinned = i; }
            else { combine(pinned, i); }
        }
    }
    bool keep_in_parent = n == 1u && pinned != n;
    for (size_t c = 0u; c < site.captures.size(); ++c) {
        const auto &capture = site.captures[c];
        if (!capture.is_lvalue) { continue; }
        bool writes = false;
        for (size_t i = 0u; i < n; ++i) {
            auto &mask = access[i][c].write_leaves;
            if (!has_access(mask)) { continue; }
            writes = true;
            for (size_t j = 0u; j < n; ++j) {
                if (groups[i] == groups[j]) { continue; }
                const auto &other = access[j][c];
                for (size_t k = 0u; k < mask.size(); ++k) {
                    if (mask[k] && (other.read_leaves[k] || other.write_leaves[k])) {
                        combine(i, j);
                        break;
                    }
                }
            }
        }
        auto target = resolve_lvalue_target(capture.value);
        if (target.alloca == nullptr) { continue; }
        auto &peers = views[target.alloca];
        for (auto &&peer : peers) {
            if (!(writes || peer.writes)) { continue; }
            const auto &a = peer.target.path;
            const auto &b = target.path;
            if (std::equal(a.begin(), a.begin() + std::min(a.size(), b.size()), b.begin())) {
                keep_in_parent = true;
                break;
            }
        }
        if (keep_in_parent) { break; }
        peers.emplace_back(Projection{std::move(target), writes});
    }
    // After a ready inline prefix, the sole remaining task cannot overlap
    // any sibling. Apply the same transfer cost test to its own inputs. Its
    // actual suspend points still participate in normal frame allocation.
    if (pinned == n && fuse_tasks && share_wide_inputs(site, leaves, access)) {
        keep_in_parent = true;
    }
    if (keep_in_parent) {
        std::fill(groups.begin(), groups.end(), 0u);
    }

    // Chain arrivals within each component. Only the last member arrives
    // at the original join. Redirect no arrivals from inner task groups.
    luisa::vector<size_t> next(n, n);
    luisa::vector<size_t> heads(n, n);
    size_t components = 0u;
    for (auto i = n; i-- != 0u;) {
        auto &head = heads[groups[i]];
        if (head == n) { ++components; }
        next[i] = head;
        head = i;
    }
    if (components == n && !keep_in_parent) {
        return pinned != n && inline_ready_task(site, pinned);
    }
    auto *group = site.group;
    auto *merge = group->merge_block();
    xir::XIRBuilder b;
    for (size_t i = 0u; i < n; ++i) {
        if (next[i] == n && components > 1u) { continue; }
        auto *target = next[i] == n ? merge : site.jobs[next[i]].entry;
        for (auto *bb : site.jobs[i].blocks) {
            auto *term = bb->terminator();
            if (term->isa<xir::JoinInst>() &&
                static_cast<xir::JoinInst *>(term)->target_block() == merge) {
                b.set_insertion_point(term->prev());
                b.br(target);
                term->remove_self();
            }
        }
    }
    b.set_insertion_point(group->prev());
    if (components == 1u) {
        b.br(site.jobs.front().entry);
    } else {
        auto *replacement = b.spawn();
        replacement->set_merge_block(merge);
        for (auto i : heads) {
            if (i != n) {
                const bool inline_task = pinned != n && groups[i] == groups[pinned];
                replacement->add_task(site.jobs[i].name, site.jobs[i].entry, inline_task);
            }
        }
    }
    group->remove_self();
    return true;
}

void plan_task_transfers(
    xir::FunctionDefinition *parent_def, const SpawnSiteDesc &site,
    size_t first_child, luisa::span<const luisa::vector<ScalarLeafDesc>> leaves,
    luisa::span<luisa::vector<CaptureLeafAccess>> accesses) noexcept {
    // Only writable captures can lose their input or their result. A
    // projected root may alias another view. Keep both transfers unless
    // the complete local and each store address are known.
    struct Leaf {
        size_t capture;
        size_t field;
    };
    luisa::vector<Leaf> watched;
    luisa::unordered_map<const xir::AllocaInst *, luisa::vector<size_t>> indices;
    for (size_t j = first_child; j < site.jobs.size(); ++j) {
        for (auto c : site.jobs[j].capture_indices) {
            auto &access = accesses[j][c];
            access.seed = access.write_leaves;
            access.publish = access.write_leaves;
            auto *p = site.captures[c].value;
            if (!p->isa<xir::AllocaInst>() || !static_cast<xir::AllocaInst *>(p)->is_local()) { continue; }
            for (size_t i = 0; i < access.write_leaves.size(); ++i) {
                if (!access.write_leaves[i]) { continue; }
                indices[static_cast<xir::AllocaInst *>(p)].emplace_back(watched.size());
                watched.emplace_back(Leaf{c, i});
            }
        }
    }
    if (watched.empty()) { return; }

    // Forward may-reach analysis. Each bit represents one incoming value
    // that has not yet been read or overwritten. Union at a merge keeps
    // the old value when a store can be skipped. A constant store removes
    // only its own subtree. Unknown indices never prove a kill.
    using Mask = luisa::vector<uint64_t>;
    auto bit = [](size_t k) noexcept { return uint64_t{1u} << (k % 64u); };
    auto mask = [&] { return Mask((watched.size() + 63u) / 64u, 0u); };
    auto *merge = site.group->merge_block();
    TaskControlFlow cfg{parent_def};
    auto demand = [&](xir::BasicBlock *entry, Mask initial, const Mask *live_out) noexcept {
        auto read = mask();
        luisa::unordered_map<xir::BasicBlock *, Mask> seen;
        luisa::deque<xir::BasicBlock *> work;
        seen.emplace(entry, std::move(initial));
        work.emplace_back(entry);
        while (!work.empty()) {
            auto *bb = work.front();
            work.pop_front();
            auto pending = seen.at(bb);
            auto visit = [&](xir::Value *ptr, bool store) noexcept {
                auto target = resolve_lvalue_target(ptr);
                auto it = indices.find(target.alloca);
                if (it == indices.end() || (store && !target.exact)) { return; }
                for (auto k : it->second) {
                    auto &word = pending[k / 64u];
                    if ((word & bit(k)) == 0u) { continue; }
                    auto [c, f] = watched[k];
                    auto &&path = leaves[c][f].access_chain;
                    if (target.path.size() <= path.size() &&
                        std::equal(target.path.begin(), target.path.end(), path.begin())) {
                        if (!store) { read[k / 64u] |= bit(k); }
                        word &= ~bit(k);
                    }
                }
            };
            for (auto *inst : bb->instructions()) {
                if (inst->isa<xir::GEPInst>()) { continue; }
                if (inst->isa<xir::StoreInst>()) {
                    visit(static_cast<xir::StoreInst *>(inst)->variable(), true);
                    continue;
                }
                // An atomic, call or extension may observe the previous
                // contents. Do not infer total assignment through a reference.
                for (auto *use : inst->operand_uses()) {
                    if (auto *p = use->value(); p && p->is_lvalue()) { visit(p, false); }
                }
            }
            bool any = false;
            for (size_t i = 0; i < pending.size(); ++i) {
                pending[i] &= ~read[i];
                any |= pending[i] != 0u;
            }
            if (!any) { continue; }
            cfg.successors(bb, [&](xir::BasicBlock *next) noexcept {
                if (live_out && next == merge) {
                    // A normal exit with no assignment must publish the
                    // incoming value if the parent will consume it.
                    for (size_t i = 0; i < read.size(); ++i) { read[i] |= pending[i] & (*live_out)[i]; }
                    return;
                }
                auto [it, added] = seen.try_emplace(next, pending);
                if (!added) {
                    for (size_t i = 0; i < pending.size(); ++i) {
                        added |= (pending[i] & ~it->second[i]) != 0u;
                        it->second[i] |= pending[i];
                    }
                }
                if (added) { work.emplace_back(next); }
            });
        }
        return read;
    };

    auto all = mask();
    for (size_t k = 0; k < watched.size(); ++k) { all[k / 64u] |= bit(k); }
    auto live = demand(merge, std::move(all), nullptr);
    for (size_t j = first_child; j < site.jobs.size(); ++j) {
        auto writes = mask();
        bool any = false;
        for (size_t k = 0; k < watched.size(); ++k) {
            auto [c, f] = watched[k];
            if (accesses[j][c].write_leaves[f]) {
                writes[k / 64u] |= bit(k);
                any = true;
            }
        }
        if (!any) { continue; }
        auto inputs = demand(site.jobs[j].entry, std::move(writes), &live);
        for (size_t k = 0; k < watched.size(); ++k) {
            auto [c, f] = watched[k];
            auto &access = accesses[j][c];
            if (access.write_leaves[f]) {
                access.publish[f] = (live[k / 64u] & bit(k)) != 0u;
                access.seed[f] = (inputs[k / 64u] & bit(k)) != 0u;
            }
        }
    }
}

void coro_spawn_rematerialize_cross_block_shared_reads(
    xir::Function *coro_func) noexcept {
    if (coro_func == nullptr || coro_func->definition() == nullptr) { return; }
    auto *def = coro_func->definition();

    luisa::unordered_set<const xir::AllocaInst *> shared_read_allocas;
    for (auto *bb : def->basic_blocks()) {
        for (auto *inst : bb->instructions()) {
            if (!inst->isa<xir::AllocaInst>()) { continue; }
            auto *a = static_cast<xir::AllocaInst *>(inst);
            if (a->coro_shared_read_slot()) {
                shared_read_allocas.emplace(a);
            }
        }
    }
    if (shared_read_allocas.empty()) { return; }

    luisa::vector<xir::LoadInst *> loads;
    luisa::unordered_map<const xir::Instruction *, size_t> ordinals;
    for (auto *bb : def->basic_blocks()) {
        size_t ord = 0u;
        for (auto *inst : bb->instructions()) {
            ordinals.emplace(inst, ord++);
            if (inst->isa<xir::LoadInst>()) {
                auto *ld = static_cast<xir::LoadInst *>(inst);
                if (ld->variable()->isa<xir::AllocaInst>() &&
                    shared_read_allocas.contains(static_cast<const xir::AllocaInst *>(ld->variable()))) {
                    loads.emplace_back(ld);
                }
            }
        }
    }

    xir::XIRBuilder b;
    for (auto *ld : loads) {
        auto *def_bb = ld->parent_block();
        luisa::vector<xir::BasicBlock *> block_order;
        luisa::unordered_map<xir::BasicBlock *, luisa::vector<xir::Use *>> uses_by_block;
        luisa::unordered_map<xir::BasicBlock *, std::pair<size_t, xir::Instruction *>> earliest;
        for (auto *use : ld->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<xir::Instruction>()) { continue; }
            auto *uinst = static_cast<xir::Instruction *>(user);
            auto *ubb = uinst->parent_block();
            if (ubb == def_bb) { continue; }
            size_t ord = ordinals.at(uinst);
            auto [it, ins] = uses_by_block.try_emplace(ubb);
            if (ins) {
                block_order.emplace_back(ubb);
                earliest.emplace(ubb, std::pair{ord, uinst});
            } else if (ord < earliest.at(ubb).first) {
                earliest.at(ubb) = std::pair{ord, uinst};
            }
            it->second.emplace_back(use);
        }
        for (auto *ubb : block_order) {
            auto *anchor = earliest.at(ubb).second;
            b.set_insertion_point(anchor->prev());
            auto *fresh = b.load(ld->type(), ld->variable());
            for (auto *u : uses_by_block.at(ubb)) {
                xir::User::set_operand_use_value(u, fresh);
            }
        }
    }
}

}// namespace luisa::compute::detail
