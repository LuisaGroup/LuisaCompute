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
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/metadata/coro_spawn.h>

namespace luisa::compute::detail {
namespace {

void collect_scalar_leaves_impl(
    const Type *type,
    luisa::vector<uint32_t> &path,
    luisa::vector<ScalarLeafDesc> &out) noexcept {
    LUISA_ASSERT(type != nullptr, "Null type inside $spawn capture flattening.");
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
                "Unsupported capture type '{}' inside $spawn.",
                type->description());
    }
}

void mark_matching_leaves(
    luisa::span<const ScalarLeafDesc> leaves,
    luisa::span<const uint32_t> prefix,
    bool exact_prefix,
    luisa::vector<uint8_t> &flags) noexcept {
    for (size_t i = 0u; i < leaves.size(); ++i) {
        if (!exact_prefix) {
            flags[i] = 1u;
            continue;
        }
        const auto &lp = leaves[i].access_chain;
        if (prefix.size() <= lp.size() &&
            std::equal(prefix.begin(), prefix.end(), lp.begin())) {
            flags[i] = 1u;
        } else if (lp.size() <= prefix.size() &&
                   std::equal(lp.begin(), lp.end(), prefix.begin())) {
            flags[i] = 1u;
        }
    }
}

void record_callee_resource_usage(
    xir::Function *callee,
    size_t formal_idx,
    luisa::unordered_set<const xir::Value *> &visited,
    bool &out_read,
    bool &out_write) noexcept {
    if (callee == nullptr || callee->definition() == nullptr) {
        out_read = true;
        out_write = true;
        return;
    }
    auto ait = callee->arguments().begin();
    for (size_t k = 0u; k < formal_idx && ait != callee->arguments().end(); ++k, ++ait) {}
    if (ait == callee->arguments().end()) { return; }
    auto *formal = *ait;
    if (!visited.emplace(formal).second) { return; }
    for (auto *use : formal->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<xir::Instruction>()) { continue; }
        auto *inst = static_cast<xir::Instruction *>(user);
        switch (inst->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::RESOURCE_READ:
            case xir::DerivedInstructionTag::RESOURCE_QUERY:
            case xir::DerivedInstructionTag::RAY_QUERY_LOOP:
            case xir::DerivedInstructionTag::RAY_QUERY_DISPATCH:
            case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE:
            case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
                out_read = true;
                break;
            case xir::DerivedInstructionTag::RESOURCE_WRITE:
                out_write = true;
                break;
            case xir::DerivedInstructionTag::ATOMIC:
            case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
                out_read = true;
                out_write = true;
                break;
            case xir::DerivedInstructionTag::CALL: {
                auto *c = static_cast<xir::CallInst *>(inst);
                for (size_t ai = 0u; ai < c->argument_count(); ++ai) {
                    if (c->argument(ai) == formal) {
                        record_callee_resource_usage(c->callee(), ai, visited, out_read, out_write);
                    }
                }
                break;
            }
            default:
                out_read = true;
                out_write = true;
                break;
        }
    }
}

}// namespace

bool is_spawn_helper_function(const xir::Function *f) noexcept {
    return f != nullptr && f->find_metadata<xir::CoroSpawnMD>() != nullptr;
}

SpawnSiteDesc inspect_spawn_site_callable(xir::Function *site_fn) noexcept {
    LUISA_ASSERT(site_fn != nullptr && site_fn->definition() != nullptr,
                 "Invalid coroutine $spawn site callable.");
    auto *site_md = site_fn->find_metadata<xir::CoroSpawnMD>();
    LUISA_ASSERT(site_md != nullptr && site_md->descriptor.role == xir::CoroSpawnRole::SITE,
                 "Expected callable with CoroSpawnRole::SITE metadata.");
    SpawnSiteDesc desc;
    desc.site_callable = site_fn;

    luisa::unordered_map<const xir::Value *, uint32_t> arg_to_cap;
    uint32_t cap_i = 0u;
    for (auto *a : site_fn->arguments()) {
        const auto *t = a->type();
        const bool is_res = a->is_resource() || (t != nullptr && (t->is_resource() || t->is_custom()));
        const bool is_lv = !is_res && a->is_reference();
        luisa::string cname = a->name().has_value() ?
                                  luisa::string{*a->name()} :
                                  luisa::format("cap_{}", cap_i);
        desc.captures.emplace_back(SpawnCaptureDesc{
            .name = std::move(cname),
            .type = t,
            .is_lvalue = is_lv,
            .is_resource = is_res});
        arg_to_cap.emplace(a, cap_i++);
    }

    auto *bb = site_fn->definition()->body_block();
    LUISA_ASSERT(bb != nullptr, "Coro-spawn site callable missing body block.");
    for (auto *inst : bb->instructions()) {
        if (!inst->isa<xir::CallInst>()) { continue; }
        auto *call = static_cast<xir::CallInst *>(inst);
        auto *job_fn = call->callee();
        auto *job_md = job_fn != nullptr ? job_fn->find_metadata<xir::CoroSpawnMD>() : nullptr;
        LUISA_ASSERT(job_md != nullptr && job_md->descriptor.role == xir::CoroSpawnRole::JOB,
                     "Coro-spawn site callable invokes non-job callee.");
        SpawnJobDesc jdesc;
        jdesc.name = job_md->descriptor.name;
        jdesc.job_callable = job_fn;
        jdesc.job_index = job_md->descriptor.job_index;
        jdesc.capture_indices.reserve(call->argument_count());
        for (size_t ai = 0u; ai < call->argument_count(); ++ai) {
            auto it = arg_to_cap.find(call->argument(ai));
            LUISA_ASSERT(it != arg_to_cap.end(),
                         "Coro-spawn site job argument does not map to a site argument.");
            jdesc.capture_indices.emplace_back(it->second);
        }
        desc.jobs.emplace_back(std::move(jdesc));
    }
    return desc;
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

luisa::vector<xir::BasicBlock *> collect_all_blocks_rpo(
    xir::FunctionDefinition *def) noexcept {
    luisa::vector<xir::BasicBlock *> post_order;
    if (def == nullptr || def->body_block() == nullptr) { return post_order; }

    luisa::unordered_map<uint32_t, xir::BasicBlock *> resume_blocks;
    for (auto *bb : def->basic_blocks()) {
        for (auto *inst : bb->instructions()) {
            if (inst->isa<xir::CoroResumeInst>()) {
                resume_blocks.emplace(static_cast<xir::CoroResumeInst *>(inst)->token(), bb);
                break;
            }
        }
    }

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
            bb->traverse_successors(true, [&](xir::BasicBlock *s) noexcept {
                if (s != nullptr) { succs.emplace_back(s); }
            });
            if (bb->is_terminated() && bb->terminator()->isa<xir::CoroSuspendInst>()) {
                auto tok = static_cast<xir::CoroSuspendInst *>(bb->terminator())->token();
                if (auto it = resume_blocks.find(tok); it != resume_blocks.end()) {
                    succs.emplace_back(it->second);
                }
            }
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
    luisa::vector<luisa::vector<uint32_t>> reversed;
    bool exact = true;
    while (val != nullptr && val->isa<xir::GEPInst>()) {
        auto *gep = static_cast<xir::GEPInst *>(val);
        auto &seg = reversed.emplace_back();
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            uint64_t idx = 0u;
            if (xir::try_decode_constant_nonnegative_integer(gep->index(i), idx) &&
                idx <= std::numeric_limits<uint32_t>::max()) {
                seg.emplace_back(static_cast<uint32_t>(idx));
            } else {
                exact = false;
                break;
            }
        }
        val = gep->base();
    }
    ResolvedLvalueTarget res{};
    if (val != nullptr && val->isa<xir::AllocaInst>() &&
        static_cast<xir::AllocaInst *>(val)->is_local()) {
        res.alloca = static_cast<xir::AllocaInst *>(val);
        res.exact_path = exact;
        if (exact) {
            for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) {
                res.path.insert(res.path.end(), it->begin(), it->end());
            }
        }
    } else {
        res.exact_path = false;
    }
    return res;
}

void analyze_job_capture_accesses(
    xir::Function *job_fn,
    luisa::span<const SpawnCaptureDesc> site_captures,
    luisa::span<const uint32_t> job_capture_indices,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves,
    luisa::vector<CaptureLeafAccess> &out_access_by_capture) noexcept {
    out_access_by_capture.assign(site_captures.size(), CaptureLeafAccess{});
    for (size_t c = 0u; c < site_captures.size(); ++c) {
        out_access_by_capture[c].read_leaves.assign(capture_leaves[c].size(), 0u);
        out_access_by_capture[c].write_leaves.assign(capture_leaves[c].size(), 0u);
    }

    auto *def = job_fn->definition();
    if (def == nullptr) { return; }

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
        if (!exact) { path.clear(); }
        PointerVisitKey key{.val = val, .cap_idx = cap_idx, .exact = exact, .path = path};
        if (visited_tracks.emplace(std::move(key)).second) {
            worklist.emplace_back(PointerTrack{fn, val, cap_idx, std::move(path), exact});
        }
    };

    luisa::vector<xir::Argument *> args;
    for (auto *a : job_fn->arguments()) { args.emplace_back(a); }
    for (size_t j = 0u; j < job_capture_indices.size(); ++j) {
        const size_t cap_idx = job_capture_indices[j];
        auto *arg = args[j];
        const auto &cap = site_captures[cap_idx];
        if (!cap.is_lvalue && !cap.is_resource) {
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
        const auto &cap = site_captures[item.cap_idx];
        auto &acc = out_access_by_capture[item.cap_idx];
        const auto &leaves = capture_leaves[item.cap_idx];

        for (auto *use : item.val->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<xir::Instruction>()) { continue; }
            auto *inst = static_cast<xir::Instruction *>(user);
            if (cap.is_resource) {
                switch (inst->derived_instruction_tag()) {
                    case xir::DerivedInstructionTag::RESOURCE_READ:
                    case xir::DerivedInstructionTag::RESOURCE_QUERY:
                        acc.read_resource = true;
                        break;
                    case xir::DerivedInstructionTag::RESOURCE_WRITE:
                        acc.write_resource = true;
                        break;
                    case xir::DerivedInstructionTag::ATOMIC:
                        acc.read_resource = true;
                        acc.write_resource = true;
                        break;
                    case xir::DerivedInstructionTag::RAY_QUERY_LOOP:
                    case xir::DerivedInstructionTag::RAY_QUERY_DISPATCH:
                    case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE:
                    case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
                        acc.read_resource = true;
                        break;
                    case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
                        acc.read_resource = true;
                        acc.write_resource = true;
                        break;
                    case xir::DerivedInstructionTag::CALL: {
                        auto *call = static_cast<xir::CallInst *>(inst);
                        auto *callee = call->callee();
                        auto *callee_def = callee ? callee->definition() : nullptr;
                        if (callee_def == nullptr) {
                            acc.read_resource = true;
                            acc.write_resource = true;
                            break;
                        }
                        auto ait = callee->arguments().begin();
                        for (size_t ai = 0u; ai < call->argument_count(); ++ai, ++ait) {
                            if (call->argument(ai) == item.val && ait != callee->arguments().end()) {
                                auto *formal = *ait;
                                enqueue_track(callee, formal, item.cap_idx, {}, true);
                            }
                        }
                        break;
                    }
                    default:
                        acc.read_resource = true;
                        acc.write_resource = true;
                        break;
                }
                continue;
            }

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
                mark_matching_leaves(leaves, item.path, item.exact, acc.read_leaves);
            } else if (inst->isa<xir::StoreInst>() &&
                       static_cast<xir::StoreInst *>(inst)->variable() == item.val) {
                mark_matching_leaves(leaves, item.path, item.exact, acc.write_leaves);
            } else if (inst->isa<xir::AtomicInst>() &&
                       static_cast<xir::AtomicInst *>(inst)->base() == item.val) {
                mark_matching_leaves(leaves, item.path, item.exact, acc.read_leaves);
                mark_matching_leaves(leaves, item.path, item.exact, acc.write_leaves);
            } else if (inst->isa<xir::CallInst>()) {
                auto *call = static_cast<xir::CallInst *>(inst);
                auto *callee = call->callee();
                auto *callee_def = callee ? callee->definition() : nullptr;
                if (callee_def == nullptr) {
                    mark_matching_leaves(leaves, item.path, item.exact, acc.read_leaves);
                    mark_matching_leaves(leaves, item.path, item.exact, acc.write_leaves);
                    continue;
                }
                auto ait = callee->arguments().begin();
                for (size_t ai = 0u; ai < call->argument_count(); ++ai, ++ait) {
                    if (call->argument(ai) == item.val && ait != callee->arguments().end()) {
                        auto *formal = *ait;
                        if (formal->is_reference()) {
                            enqueue_track(callee, formal, item.cap_idx, item.path, item.exact);
                        } else {
                            mark_matching_leaves(leaves, item.path, item.exact, acc.read_leaves);
                        }
                    }
                }
            } else {
                mark_matching_leaves(leaves, item.path, item.exact, acc.read_leaves);
                mark_matching_leaves(leaves, item.path, item.exact, acc.write_leaves);
            }
        }
    }
}

PostSpawnUsage analyze_post_spawn_usage(
    xir::FunctionDefinition *parent_def,
    xir::CallInst *site_call,
    luisa::span<const SpawnCaptureDesc> captures,
    luisa::span<xir::Value *const> parent_operands,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves) noexcept {
    PostSpawnUsage usage;
    if (parent_def == nullptr || site_call == nullptr) { return usage; }

    luisa::unordered_map<const xir::AllocaInst *, luisa::span<const ScalarLeafDesc>> watched_allocas;
    for (size_t c = 0u; c < captures.size(); ++c) {
        if (captures[c].is_lvalue && parent_operands[c] != nullptr) {
            if (auto *alloca = resolve_lvalue_target(parent_operands[c]).alloca) {
                watched_allocas.emplace(alloca, luisa::span{capture_leaves[c]});
                usage.leaf_used_after[alloca].assign(capture_leaves[c].size(), 0u);
            }
        }
    }

    luisa::unordered_map<uint32_t, xir::BasicBlock *> resume_blocks;
    for (auto *bb : parent_def->basic_blocks()) {
        for (auto *inst : bb->instructions()) {
            if (inst->isa<xir::CoroResumeInst>()) {
                resume_blocks.emplace(static_cast<xir::CoroResumeInst *>(inst)->token(), bb);
                break;
            }
        }
    }

    luisa::unordered_set<xir::BasicBlock *> reachable_blocks;
    luisa::deque<xir::BasicBlock *> work;
    auto enqueue_block_succs = [&](xir::BasicBlock *bb) noexcept {
        if (bb == nullptr) { return; }
        bb->traverse_successors(true, [&](xir::BasicBlock *succ) noexcept {
            if (succ != nullptr && reachable_blocks.emplace(succ).second) {
                work.emplace_back(succ);
            }
        });
        if (bb->is_terminated() && bb->terminator()->isa<xir::CoroSuspendInst>()) {
            auto tok = static_cast<xir::CoroSuspendInst *>(bb->terminator())->token();
            if (auto it = resume_blocks.find(tok);
                it != resume_blocks.end() && reachable_blocks.emplace(it->second).second) {
                work.emplace_back(it->second);
            }
        }
    };
    auto *call_bb = site_call->parent_block();
    enqueue_block_succs(call_bb);
    while (!work.empty()) {
        auto *bb = work.front();
        work.pop_front();
        enqueue_block_succs(bb);
    }

    auto scan_instruction = [&](xir::Instruction *inst) noexcept {
        if (inst == nullptr) { return; }
        auto mark_alloca_read = [&](xir::Value *ptr) noexcept {
            auto target = resolve_lvalue_target(ptr);
            if (target.alloca == nullptr) { return; }
            auto it = watched_allocas.find(target.alloca);
            if (it == watched_allocas.end()) { return; }
            mark_matching_leaves(it->second, target.path, target.exact_path, usage.leaf_used_after[target.alloca]);
        };

        switch (inst->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::LOAD:
                mark_alloca_read(static_cast<xir::LoadInst *>(inst)->variable());
                break;
            case xir::DerivedInstructionTag::STORE:
                break;
            case xir::DerivedInstructionTag::ATOMIC: {
                auto *at = static_cast<xir::AtomicInst *>(inst);
                mark_alloca_read(at->base());
                if (at->base() != nullptr && at->base()->type() != nullptr && at->base()->type()->is_resource()) {
                    usage.used_resources.emplace(at->base());
                    usage.written_resources.emplace(at->base());
                }
                break;
            }
            case xir::DerivedInstructionTag::RESOURCE_READ:
            case xir::DerivedInstructionTag::RESOURCE_QUERY:
            case xir::DerivedInstructionTag::RAY_QUERY_LOOP:
            case xir::DerivedInstructionTag::RAY_QUERY_DISPATCH:
            case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE:
            case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
                for (auto *u : inst->operand_uses()) {
                    if (auto *v = u->value(); v != nullptr && v->type() != nullptr && v->type()->is_resource()) {
                        usage.used_resources.emplace(v);
                    }
                }
                break;
            case xir::DerivedInstructionTag::RESOURCE_WRITE:
            case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
                for (auto *u : inst->operand_uses()) {
                    if (auto *v = u->value(); v != nullptr && v->type() != nullptr && v->type()->is_resource()) {
                        usage.used_resources.emplace(v);
                        usage.written_resources.emplace(v);
                    }
                }
                break;
            case xir::DerivedInstructionTag::CALL: {
                auto *c = static_cast<xir::CallInst *>(inst);
                auto *callee = c->callee();
                for (size_t ai = 0u; ai < c->argument_count(); ++ai) {
                    auto *arg = c->argument(ai);
                    if (arg == nullptr) { continue; }
                    if (arg->type() != nullptr && arg->type()->is_resource()) {
                        luisa::unordered_set<const xir::Value *> visited;
                        bool r = false, w = false;
                        record_callee_resource_usage(callee, ai, visited, r, w);
                        if (r || w) { usage.used_resources.emplace(arg); }
                        if (w) { usage.written_resources.emplace(arg); }
                    } else if (arg->is_lvalue()) {
                        mark_alloca_read(arg);
                    }
                }
                break;
            }
            case xir::DerivedInstructionTag::CORO_SUSPEND: {
                auto *sp = static_cast<xir::CoroSuspendInst *>(inst);
                for (auto *u : sp->operand_uses()) {
                    if (auto *v = u->value(); v != nullptr && v->is_lvalue()) {
                        mark_alloca_read(v);
                    }
                }
                break;
            }
            default:
                break;
        }
    };

    if (!reachable_blocks.contains(call_bb)) {
        for (auto *inst = site_call->next(); !inst->is_sentinel(); inst = inst->next()) {
            scan_instruction(inst);
        }
    }
    for (auto *bb : reachable_blocks) {
        for (auto *inst : bb->instructions()) {
            scan_instruction(inst);
        }
    }
    return usage;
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
