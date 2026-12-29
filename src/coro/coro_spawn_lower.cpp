#include "coro_spawn_lower.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

#include <luisa/ast/coro_suspend.h>
#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/deque.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/metadata/signature_constraint.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/coro_call.h>
#include <luisa/xir/passes/destructure_cfg.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/undefined.h>

namespace luisa::compute::detail {

struct CoroGraphSpawnAccessor {
    static luisa::vector<coro::CoroGraph::FrameDomain> &frame_domains(coro::CoroGraph &g) noexcept {
        return g._frame_domains;
    }
    static coro::CoroGraph::FrameDomain &add_frame_domain(coro::CoroGraph &g) noexcept {
        return g._frame_domains.emplace_back();
    }
    static luisa::vector<coro::CoroGraph::Node> &nodes(coro::CoroGraph &g) noexcept {
        return g._nodes;
    }
    static luisa::vector<coro::CoroGraph::Edge> &edges(coro::CoroGraph &g) noexcept {
        return g._edges;
    }
    static luisa::vector<coro::CoroGraph::Boundary> &boundaries(coro::CoroGraph &g) noexcept {
        return g._boundaries;
    }
    static coro::CoroGraph::SpawnEdge &add_spawn_edge(coro::CoroGraph &g) noexcept {
        return g._spawn_edges.emplace_back();
    }
    static coro::CoroGraph::JoinEdge &add_join_edge(coro::CoroGraph &g) noexcept {
        return g._join_edges.emplace_back();
    }
    static void rebuild_indices(coro::CoroGraph &g) noexcept {
        g._token_to_index.clear();
        g._name_to_index.clear();
        for (size_t i = 0u; i < g._nodes.size(); ++i) {
            auto &node = g._nodes[i];
            node.index = i;
            if (node.role == coro::CoroGraph::Node::Role::continuation ||
                node.role == coro::CoroGraph::Node::Role::child_prologue ||
                node.role == coro::CoroGraph::Node::Role::child_join_exit) {
                auto inserted = g._token_to_index.emplace(node.token, i).second;
                LUISA_ASSERT(inserted,
                             "Unified CoroGraph has duplicate token {} (node '{}').",
                             node.token, node.name);
            }
            if (!node.name.empty()) {
                g._name_to_index.try_emplace(node.name, i);
            }
        }
    }
};

}// namespace luisa::compute::detail

namespace luisa::compute::detail {
namespace {

constexpr luisa::string_view kDedicatedSlotComment = "luisa.coro.dedicated_slot";
constexpr luisa::string_view kDedicatedSharedReadComment = "luisa.coro.dedicated_slot.shared_read";
constexpr luisa::string_view kSchemaAdmit = "luisa.coro.spawn.admit";
constexpr luisa::string_view kSchemaJoin = "luisa.coro.spawn.join";
constexpr luisa::string_view kSchemaChildEntry = "luisa.coro.spawn.child_entry";
constexpr luisa::string_view kSchemaChildJoin = "luisa.coro.spawn.child_join";

[[nodiscard]] bool is_spawn_internal_schema(luisa::string_view schema) noexcept {
    return schema == kSchemaAdmit ||
           schema == kSchemaJoin ||
           schema == kSchemaChildEntry ||
           schema == kSchemaChildJoin;
}

[[nodiscard]] bool is_spawn_helper_function(const xir::Function *f) noexcept {
    if (f == nullptr) { return false; }
    auto name = f->name().value_or("");
    return name.starts_with("__luisa_coro_spawn_site_") ||
           name.starts_with("__luisa_coro_spawn_job_");
}

struct ScalarLeafDesc {
    luisa::vector<uint32_t> access_chain;
    const Type *logical_type{nullptr};
    const Type *carrier_type{nullptr};
    bool widened_bool{false};
};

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

[[nodiscard]] luisa::vector<ScalarLeafDesc> flatten_type_leaves(const Type *type) noexcept {
    luisa::vector<ScalarLeafDesc> leaves;
    luisa::vector<uint32_t> path;
    collect_scalar_leaves_impl(type, path, leaves);
    return leaves;
}

[[nodiscard]] xir::AllocaInst *create_local_alloca(
    xir::FunctionDefinition *def,
    const Type *type,
    luisa::string_view name) noexcept {
    xir::XIRBuilder b;
    b.set_insertion_point(def->body_block()->instructions().head_sentinel());
    auto *alloca = b.alloca_local(type);
    alloca->set_name(name);
    return alloca;
}

[[nodiscard]] xir::AllocaInst *create_dedicated_alloca(
    xir::FunctionDefinition *def,
    const Type *type,
    luisa::string_view name,
    bool shared_read = false) noexcept {
    auto *alloca = create_local_alloca(def, type, name);
    alloca->add_comment(shared_read ? kDedicatedSharedReadComment : kDedicatedSlotComment);
    return alloca;
}

[[nodiscard]] xir::Value *make_leaf_pointer(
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

[[nodiscard]] xir::Value *encode_leaf_to_carrier(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *raw_val,
    bool widened_bool) noexcept {
    if (!widened_bool) { return raw_val; }
    auto *one = module->create_constant_one(Type::of<uint32_t>());
    auto *zero = module->create_constant_zero(Type::of<uint32_t>());
    return b.call(Type::of<uint32_t>(), xir::ArithmeticOp::SELECT, {zero, one, raw_val});
}

[[nodiscard]] xir::Value *decode_carrier_to_leaf(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *carrier_val,
    bool widened_bool) noexcept {
    if (!widened_bool) { return carrier_val; }
    auto *zero = module->create_constant_zero(Type::of<uint32_t>());
    return b.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {carrier_val, zero});
}

// Compute structurally reachable RPO order across BOTH structured & unstructured
// XIR blocks, jumping across CoroSuspendInst -> CoroResumeInst continuation edges.
[[nodiscard]] luisa::vector<xir::BasicBlock *> collect_all_blocks_rpo(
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

// Track static constant GEP chains if every index along the chain is a non-negative constant.
struct ResolvedLvalueTarget {
    xir::AllocaInst *alloca{nullptr};
    luisa::vector<uint32_t> path;
    bool exact_path{true};
};

[[nodiscard]] ResolvedLvalueTarget resolve_lvalue_target(xir::Value *val) noexcept {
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

struct CaptureLeafAccess {
    luisa::vector<uint8_t> read_leaves;
    luisa::vector<uint8_t> write_leaves;
    bool read_resource{false};
    bool write_resource{false};
};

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

void analyze_job_capture_accesses(
    xir::Function *job_fn,
    luisa::span<const xir::AST2XIRSpawnCapture> site_captures,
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

    luisa::vector<PointerTrack> worklist;
    luisa::unordered_set<const xir::Value *> visited_vals;

    luisa::vector<xir::Argument *> args;
    for (auto *a : job_fn->arguments()) { args.emplace_back(a); }
    for (size_t j = 0u; j < job_capture_indices.size(); ++j) {
        const size_t cap_idx = job_capture_indices[j];
        auto *arg = args[j];
        const auto &cap = site_captures[cap_idx];
        if (!cap.is_lvalue && !cap.is_resource) {
            // Read-only value parameter.
            if (!arg->use_list().empty()) {
                std::fill(out_access_by_capture[cap_idx].read_leaves.begin(),
                          out_access_by_capture[cap_idx].read_leaves.end(), uint8_t{1u});
            }
            continue;
        }
        worklist.emplace_back(PointerTrack{job_fn, arg, cap_idx, {}, true});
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
                                if (visited_vals.emplace(formal).second) {
                                    worklist.emplace_back(PointerTrack{callee, formal, item.cap_idx, {}, true});
                                }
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

            // Lvalue pointer use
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
                if (visited_vals.emplace(gep).second) {
                    worklist.emplace_back(PointerTrack{item.fn, gep, item.cap_idx, std::move(next_path), next_exact});
                }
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
                            if (visited_vals.emplace(formal).second) {
                                worklist.emplace_back(PointerTrack{
                                    callee, formal, item.cap_idx, item.path, item.exact});
                            }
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

struct PostSpawnUsage {
    luisa::unordered_map<const xir::AllocaInst *, luisa::vector<uint8_t>> leaf_used_after;
    luisa::unordered_set<const xir::Value *> used_resources;
    luisa::unordered_set<const xir::Value *> written_resources;
    bool conservative_all_allocas{false};
};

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

[[nodiscard]] PostSpawnUsage analyze_post_spawn_usage(
    xir::FunctionDefinition *parent_def,
    xir::CallInst *site_call,
    luisa::span<const xir::AST2XIRSpawnCapture> captures,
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

    // BFS blocks strictly reachable AFTER site_call's block terminator (including CoroSuspend->CoroResume).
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
        auto mark_alloca_partial_store = [&](xir::Value *ptr) noexcept {
            // Note: storing into a local in parent only counts as using a leaf after if also read,
            // UNLESS overwriting with read-modify-write via AtomicInst or CallInst ref.
            static_cast<void>(ptr);
        };

        switch (inst->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::LOAD:
                mark_alloca_read(static_cast<xir::LoadInst *>(inst)->variable());
                break;
            case xir::DerivedInstructionTag::STORE:
                mark_alloca_partial_store(static_cast<xir::StoreInst *>(inst)->variable());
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
            case xir::DerivedInstructionTag::RESOURCE_QUERY: {
                for (auto *u : inst->operand_uses()) {
                    if (auto *v = u->value(); v != nullptr && v->type() != nullptr && v->type()->is_resource()) {
                        usage.used_resources.emplace(v);
                    }
                }
                break;
            }
            case xir::DerivedInstructionTag::RESOURCE_WRITE: {
                for (auto *u : inst->operand_uses()) {
                    if (auto *v = u->value(); v != nullptr && v->type() != nullptr && v->type()->is_resource()) {
                        usage.used_resources.emplace(v);
                        usage.written_resources.emplace(v);
                    }
                }
                break;
            }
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
                        // Reference or array/struct passed into call: conservatively read & observed.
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

    // Scan strictly post-call instructions inside call_bb (unless call_bb is itself
    // in reachable_blocks via a loop backedge, in which case all of call_bb is scanned below).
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

// Generic function/body cloner with cross-module translation and nested $spawn remapping.
struct XIRModuleCloneContext {
    xir::Module *src_module{nullptr};
    xir::Module *dst_module{nullptr};
    const xir::AST2XIRSpawnTable *src_spawn_table{nullptr};
    xir::AST2XIRSpawnTable *dst_spawn_table{nullptr};
    SpawnTokenAllocator *token_allocator{nullptr};
    luisa::unordered_map<const xir::Function *, xir::Function *> func_map;
    luisa::unordered_map<const xir::Constant *, xir::Constant *> const_map;
    luisa::unordered_map<const xir::Undefined *, xir::Undefined *> undef_map;
    luisa::unordered_map<xir::DerivedSpecialRegisterTag, xir::SpecialRegister *> sreg_map;
    bool remap_cloned_coro_tokens{true};

    [[nodiscard]] xir::Function *get_or_clone_function(const xir::Function *src_fn) noexcept;

    [[nodiscard]] xir::Value *resolve_global_value(const xir::Value *v) noexcept {
        if (v == nullptr) { return nullptr; }
        if (dst_module == src_module) { return const_cast<xir::Value *>(v); }
        switch (v->derived_value_tag()) {
            case xir::DerivedValueTag::CONSTANT: {
                auto *c = static_cast<const xir::Constant *>(v);
                if (auto it = const_map.find(c); it != const_map.end()) { return it->second; }
                auto *nc = dst_module->create_constant(c->type(), c->data());
                const_map.emplace(c, nc);
                return nc;
            }
            case xir::DerivedValueTag::UNDEFINED: {
                auto *u = static_cast<const xir::Undefined *>(v);
                if (auto it = undef_map.find(u); it != undef_map.end()) { return it->second; }
                auto *nu = dst_module->create_undefined(u->type());
                undef_map.emplace(u, nu);
                return nu;
            }
            case xir::DerivedValueTag::SPECIAL_REGISTER: {
                auto tag = static_cast<const xir::SpecialRegister *>(v)->derived_special_register_tag();
                if (auto it = sreg_map.find(tag); it != sreg_map.end()) { return it->second; }
                auto *ns = dst_module->create_special_register(tag);
                sreg_map.emplace(tag, ns);
                return ns;
            }
            case xir::DerivedValueTag::FUNCTION:
                return get_or_clone_function(static_cast<const xir::Function *>(v));
            default:
                return nullptr;
        }
    }
};

struct LocalCloneResolver final : xir::InstructionCloneValueResolver {
    XIRModuleCloneContext *ctx{nullptr};
    luisa::unordered_map<const xir::Value *, xir::Value *> value_map;

    xir::Value *resolve(const xir::Value *value) noexcept override {
        if (value == nullptr) { return nullptr; }
        if (auto it = value_map.find(value); it != value_map.end()) { return it->second; }
        if (auto *g = ctx->resolve_global_value(value)) { return g; }
        LUISA_ERROR_WITH_LOCATION(
            "Unresolved value in XIR cloning (tag={}).",
            static_cast<uint32_t>(value->derived_value_tag()));
    }
};

void clone_block_instructions_with_remap(
    XIRModuleCloneContext &ctx,
    LocalCloneResolver &resolver,
    xir::FunctionDefinition *dst_fn,
    const xir::FunctionDefinition *src_fn,
    xir::BasicBlock *dst_entry_bb,
    xir::BasicBlock *return_target_bb,
    luisa::span<xir::Value *const> arg_replacements,
    bool clone_allocas_to_body_head) noexcept {
    // Map arguments
    size_t ai = 0u;
    for (auto *arg : src_fn->arguments()) {
        LUISA_ASSERT(ai < arg_replacements.size(), "Argument replacement count mismatch.");
        resolver.value_map.emplace(arg, arg_replacements[ai++]);
    }

    // Collect source blocks in RPO and pre-allocate all destination blocks (except entry -> dst_entry_bb).
    auto blocks = collect_all_blocks_rpo(const_cast<xir::FunctionDefinition *>(src_fn));
    for (auto *bb : src_fn->basic_blocks()) {
        if (bb == src_fn->body_block()) {
            resolver.value_map.emplace(bb, dst_entry_bb);
        } else {
            auto *nbb = dst_fn->create_basic_block();
            if (auto n = bb->name()) { nbb->set_name(*n); }
            resolver.value_map.emplace(bb, nbb);
        }
    }

    // Assign fresh tokens to any existing CoroSuspendInst/CoroResumeInst inside src_fn so cloned bodies
    // never collide across call sites or domains.
    luisa::unordered_map<uint32_t, uint32_t> local_token_remap;
    if (ctx.remap_cloned_coro_tokens && ctx.token_allocator != nullptr) {
        for (auto *bb : blocks) {
            for (auto *inst : bb->instructions()) {
                if (inst->isa<xir::CoroSuspendInst>()) {
                    auto old_tok = static_cast<const xir::CoroSuspendInst *>(inst)->token();
                    if (local_token_remap.find(old_tok) == local_token_remap.end()) {
                        local_token_remap.emplace(old_tok, ctx.token_allocator->allocate());
                    }
                }
            }
        }
    }

    // Pre-clone all local/shared AllocaInsts into dst_fn->body_block() head so allocas always dominate
    // every block in dst_fn (critical when splicing into admit_resume_bb or child_entry_resume_bb).
    xir::XIRBuilder alloca_b;
    alloca_b.set_insertion_point(dst_fn->body_block()->instructions().head_sentinel());
    for (auto *bb : blocks) {
        for (auto *inst : bb->instructions()) {
            if (!inst->isa<xir::AllocaInst>()) { continue; }
            xir::XIRBuilder direct_b;
            if (clone_allocas_to_body_head) {
                auto *cloned = static_cast<xir::AllocaInst *>(inst->clone_with_metadata(alloca_b, resolver));
                resolver.value_map.emplace(inst, cloned);
            }
        }
    }

    // Clone all remaining instructions in RPO block order.
    for (auto *src_bb : blocks) {
        auto *dst_bb = static_cast<xir::BasicBlock *>(resolver.value_map.at(src_bb));
        xir::XIRBuilder b;
        b.set_insertion_point(dst_bb);
        for (auto *inst : src_bb->instructions()) {
            if (inst->isa<xir::AllocaInst>()) {
                if (!clone_allocas_to_body_head) {
                    auto *cloned = inst->clone_with_metadata(b, resolver);
                    resolver.value_map.emplace(inst, cloned);
                }
                continue;
            }
            if (inst->isa<xir::ReturnInst>()) {
                if (return_target_bb != nullptr) {
                    b.br(return_target_bb);
                } else {
                    auto *cloned = inst->clone_with_metadata(b, resolver);
                    resolver.value_map.emplace(inst, cloned);
                }
                continue;
            }
            if (inst->isa<xir::CoroSuspendInst>() && !local_token_remap.empty()) {
                auto *sp = static_cast<const xir::CoroSuspendInst *>(inst);
                auto it = local_token_remap.find(sp->token());
                uint32_t tok = it != local_token_remap.end() ? it->second : sp->token();
                luisa::vector<xir::Value *> ex_vals;
                ex_vals.reserve(sp->frame_export_count());
                for (size_t i = 0u; i < sp->frame_export_count(); ++i) {
                    ex_vals.emplace_back(resolver.resolve(sp->frame_export_value(i)));
                }
                luisa::vector<CoroSuspendExtensionPtr> exts;
                exts.reserve(sp->extensions().size());
                for (auto &&e : sp->extensions()) { exts.emplace_back(e->clone()); }
                luisa::vector<xir::Value *> bind_vals;
                bind_vals.reserve(sp->extension_binding_value_count());
                for (size_t i = 0u; i < sp->extension_binding_value_count(); ++i) {
                    bind_vals.emplace_back(resolver.resolve(sp->extension_binding_value(i)));
                }
                auto *cloned = b.coro_suspend(
                    tok, luisa::string{sp->name()}, resolver.resolve(sp->frame()),
                    sp->frame_export_names(), ex_vals, std::move(exts), bind_vals);
                for (auto *md : sp->metadata_list()) { cloned->metadata_list().push_front(md->clone()); }
                resolver.value_map.emplace(inst, cloned);
                continue;
            }
            if (inst->isa<xir::CoroResumeInst>() && !local_token_remap.empty()) {
                auto *rs = static_cast<const xir::CoroResumeInst *>(inst);
                auto it = local_token_remap.find(rs->token());
                uint32_t tok = it != local_token_remap.end() ? it->second : rs->token();
                auto *cloned = b.coro_resume(tok, resolver.resolve(rs->frame()));
                for (auto *md : rs->metadata_list()) { cloned->metadata_list().push_front(md->clone()); }
                resolver.value_map.emplace(inst, cloned);
                continue;
            }
            auto *cloned = inst->clone_with_metadata(b, resolver);
            resolver.value_map.emplace(inst, cloned);
        }
    }
}

xir::Function *XIRModuleCloneContext::get_or_clone_function(const xir::Function *src_fn) noexcept {
    if (src_fn == nullptr) { return nullptr; }
    if (dst_module == src_module) { return const_cast<xir::Function *>(src_fn); }
    if (auto it = func_map.find(src_fn); it != func_map.end()) { return it->second; }

    if (src_fn->isa<xir::ExternalFunction>()) {
        auto *ext = dst_module->create_external_function(src_fn->type());
        if (auto n = src_fn->name()) { ext->set_name(*n); }
        for (auto *arg : src_fn->arguments()) {
            auto *na = ext->create_argument(arg->type(), arg->is_reference());
            if (auto an = arg->name()) { na->set_name(*an); }
        }
        for (auto *md : src_fn->metadata_list()) { ext->metadata_list().push_front(md->clone()); }
        func_map.emplace(src_fn, ext);
        return ext;
    }

    auto *src_def = src_fn->definition();
    auto *dst_fn = dst_module->create_callable(src_fn->type());
    func_map.emplace(src_fn, dst_fn);
    if (auto n = src_fn->name()) { dst_fn->set_name(*n); }
    for (auto *md : src_fn->metadata_list()) {
        dst_fn->metadata_list().push_front(md->clone());
    }
    luisa::vector<xir::Value *> arg_vals;
    arg_vals.reserve(src_fn->arguments().count_size());
    for (auto *arg : src_fn->arguments()) {
        auto *na = dst_fn->create_argument(arg->type(), arg->is_reference());
        if (auto an = arg->name()) { na->set_name(*an); }
        for (auto *md : arg->metadata_list()) { na->metadata_list().push_front(md->clone()); }
        arg_vals.emplace_back(na);
    }
    if (src_def != nullptr && src_def->body_block() != nullptr) {
        auto *dst_body = dst_fn->create_body_block();
        LocalCloneResolver r;
        r.ctx = this;
        clone_block_instructions_with_remap(
            *this, r, dst_fn, src_def, dst_body, nullptr, arg_vals, false);
    }

    // If this cloned callable is a nested $spawn site helper, mirror its AST2XIRSpawnSiteRecord
    // into dst_spawn_table recursively (including all job callables)!
    if (src_spawn_table != nullptr && dst_spawn_table != nullptr) {
        for (auto &rec : src_spawn_table->sites) {
            if (rec.site_callable == src_fn) {
                xir::AST2XIRSpawnSiteRecord copied = rec;
                copied.parent_function = nullptr;
                copied.site_callable = dst_fn;
                copied.site_call = nullptr;
                for (auto &job : copied.jobs) {
                    job.job_callable = get_or_clone_function(job.job_callable);
                }
                dst_spawn_table->sites.emplace_back(std::move(copied));
                break;
            }
        }
    }
    return dst_fn;
}

[[nodiscard]] xir::CoroSuspendInst *clone_suspend_with_token(
    xir::CoroSuspendInst *sp,
    uint32_t new_token) noexcept {
    xir::XIRBuilder b;
    b.set_insertion_point(sp->prev());
    luisa::vector<xir::Value *> ex_vals;
    ex_vals.reserve(sp->frame_export_count());
    for (size_t i = 0u; i < sp->frame_export_count(); ++i) {
        ex_vals.emplace_back(sp->frame_export_value(i));
    }
    luisa::vector<CoroSuspendExtensionPtr> exts;
    exts.reserve(sp->extensions().size());
    for (auto &&e : sp->extensions()) { exts.emplace_back(e->clone()); }
    luisa::vector<xir::Value *> bind_vals;
    bind_vals.reserve(sp->extension_binding_value_count());
    for (size_t i = 0u; i < sp->extension_binding_value_count(); ++i) {
        bind_vals.emplace_back(sp->extension_binding_value(i));
    }
    auto *ns = b.coro_suspend(
        new_token, luisa::string{sp->name()}, sp->frame(),
        sp->frame_export_names(), ex_vals, std::move(exts), bind_vals);
    for (auto *md : sp->metadata_list()) { ns->metadata_list().push_front(md->clone()); }
    sp->set_operands({});
    sp->remove_self();
    return ns;
}

[[nodiscard]] xir::CoroResumeInst *clone_resume_with_token(
    xir::CoroResumeInst *rs,
    uint32_t new_token) noexcept {
    xir::XIRBuilder b;
    b.set_insertion_point(rs->prev());
    auto *nr = b.coro_resume(new_token, rs->frame());
    for (auto *md : rs->metadata_list()) { nr->metadata_list().push_front(md->clone()); }
    rs->set_operands({});
    rs->remove_self();
    return nr;
}

// Erase dead spawn helpers and any callables made unreachable by erasing them.
void erase_spawn_helpers_and_dead_callables(
    xir::Module *module,
    xir::Function *root_func,
    const xir::AST2XIRSpawnTable &spawn_table) noexcept {
    luisa::unordered_set<xir::Function *> helpers;
    for (auto &rec : spawn_table.sites) {
        if (rec.site_callable != nullptr) { helpers.emplace(rec.site_callable); }
        for (auto &job : rec.jobs) {
            if (job.job_callable != nullptr) { helpers.emplace(job.job_callable); }
        }
    }
    for (auto *f : module->function_list()) {
        if (is_spawn_helper_function(f)) {
            helpers.emplace(f);
        }
    }
    if (helpers.empty()) { return; }

    // Break operands inside helpers first so callers can be erased cleanly in any order.
    for (auto *h : helpers) {
        if (auto *def = h->definition()) {
            for (auto *bb : def->basic_blocks()) {
                for (auto *inst : bb->instructions()) {
                    inst->set_operands({});
                }
            }
        }
    }
    luisa::vector<xir::Function *> helper_list{helpers.begin(), helpers.end()};
    for (auto *h : helper_list) {
        LUISA_ASSERT(h->use_list().empty(),
                     "Spawn helper '{}' still has remaining uses after lowering.",
                     h->name().value_or(""));
        h->remove_self();
    }

    // Collect callables reachable from root_func and drop any orphaned non-root callables.
    luisa::unordered_set<xir::Function *> reachable;
    luisa::vector<xir::Function *> work{root_func};
    while (!work.empty()) {
        auto *f = work.back();
        work.pop_back();
        if (!reachable.emplace(f).second) { continue; }
        if (auto *def = f->definition()) {
            for (auto *bb : def->basic_blocks()) {
                for (auto *inst : bb->instructions()) {
                    for (auto *u : inst->operand_uses()) {
                        if (auto *v = u->value(); v != nullptr && v->isa<xir::Function>()) {
                            work.emplace_back(static_cast<xir::Function *>(v));
                        }
                    }
                }
            }
        }
    }
    for (;;) {
        xir::Function *to_remove = nullptr;
        for (auto *f : module->function_list()) {
            if (f == root_func || !f->isa<xir::CallableFunction>() || reachable.contains(f)) {
                continue;
            }
            if (f->find_metadata<xir::SignatureConstraintMD>() != nullptr) { continue; }
            if (f->use_list().empty()) {
                to_remove = f;
                break;
            }
        }
        if (to_remove == nullptr) { break; }
        to_remove->remove_self();
    }
}

}// namespace

void SpawnTokenAllocator::reserve_existing_tokens(const xir::Module *module) noexcept {
    if (module == nullptr) { return; }
    for (auto *f : module->function_list()) {
        reserve_existing_tokens(f);
    }
}

void SpawnTokenAllocator::reserve_existing_tokens(const xir::Function *function) noexcept {
    if (function == nullptr) { return; }
    if (auto *def = function->definition()) {
        for (auto *bb : def->basic_blocks()) {
            for (auto *inst : bb->instructions()) {
                if (inst->isa<xir::CoroSuspendInst>()) {
                    reserve(static_cast<const xir::CoroSuspendInst *>(inst)->token());
                } else if (inst->isa<xir::CoroResumeInst>()) {
                    reserve(static_cast<const xir::CoroResumeInst *>(inst)->token());
                }
            }
        }
    }
}

void SpawnTokenAllocator::reserve(uint32_t token) noexcept {
    constexpr uint32_t kCoroTerminalToken = 0xFFFFFFFFu;
    if (token != 0u && token != kCoroTerminalToken) {
        _used.emplace(token);
    }
}

bool SpawnTokenAllocator::is_reserved(uint32_t token) const noexcept {
    return token != 0u && _used.contains(token);
}

uint32_t SpawnTokenAllocator::allocate() noexcept {
    constexpr uint32_t kCoroTerminalToken = 0xFFFFFFFFu;
    while (_next != kCoroTerminalToken && _used.contains(_next)) {
        ++_next;
    }
    LUISA_ASSERT(_next != kCoroTerminalToken,
                 "Coroutine spawn token space is exhausted.");
    auto tok = _next++;
    _used.emplace(tok);
    return tok;
}

DomainSpawnLoweringResult coro_spawn_lower_domain_sites(
    xir::Module *module,
    xir::Function *coro_func,
    luisa::span<const TopRootArgumentSpec> top_root_arguments,
    const xir::AST2XIRSpawnTable &spawn_table,
    SpawnTokenAllocator &token_allocator,
    const xir::XIRPassVerificationTransaction *verification_transaction,
    bool verify_intermediate_xir,
    size_t &next_site_global_id) noexcept {

    DomainSpawnLoweringResult result;
    if (spawn_table.sites.empty() || module == nullptr || coro_func == nullptr) {
        return result;
    }
    auto *def = coro_func->definition();
    LUISA_ASSERT(def != nullptr && def->body_block() != nullptr,
                 "Invalid coroutine function in spawn lowering.");

    // Quick lookup from site_callable -> AST2XIRSpawnSiteRecord.
    luisa::unordered_map<const xir::Function *, const xir::AST2XIRSpawnSiteRecord *> site_by_fn;
    for (auto &rec : spawn_table.sites) {
        if (rec.site_callable != nullptr) {
            site_by_fn.emplace(rec.site_callable, &rec);
        }
    }

    // Pending child job descriptors synthesized in Phase B after all Phase A stealing +
    // coro_call reruns in `coro_func` have finished (preventing any token collision).
    struct PendingChildBuild {
        size_t site_idx{0u};
        size_t job_idx{0u};
        const xir::AST2XIRSpawnSiteRecord *record{nullptr};
        luisa::vector<CaptureLeafAccess> job_accesses;
        luisa::vector<luisa::vector<ScalarLeafDesc>> capture_leaves;
        // Parent resource operands mapped to top_root_arguments index (`-1` if not resource).
        luisa::vector<size_t> resource_root_arg_index;
    };
    luisa::vector<PendingChildBuild> pending_children;

    // Reverse lookup from coro_func argument pointer -> index in top_root_arguments
    // (coro_func has arguments matching [0..top_root_arguments.size()-1]).
    luisa::unordered_map<const xir::Value *, size_t> arg_to_root_idx;
    size_t cur_arg_idx = 0u;
    for (auto *arg : coro_func->arguments()) {
        if (cur_arg_idx < top_root_arguments.size()) {
            arg_to_root_idx.emplace(arg, cur_arg_idx);
        }
        ++cur_arg_idx;
    }

    // Phase A: iteratively discover and lower live `$spawn` CallInsts in `coro_func`.
    for (;;) {
        xir::CallInst *next_call = nullptr;
        const xir::AST2XIRSpawnSiteRecord *site_record = nullptr;
        for (auto *bb : def->basic_blocks()) {
            for (auto *inst : bb->instructions()) {
                if (!inst->isa<xir::CallInst>()) { continue; }
                auto *c = static_cast<xir::CallInst *>(inst);
                if (auto it = site_by_fn.find(c->callee()); it != site_by_fn.end()) {
                    next_call = c;
                    site_record = it->second;
                    break;
                }
            }
            if (next_call != nullptr) { break; }
        }
        if (next_call == nullptr) { break; }

        const size_t site_idx = next_site_global_id++;
        auto &site_out = result.sites.emplace_back();
        site_out.site_index = site_idx;
        site_out.spawn_name = site_record->name;

        const size_t num_caps = site_record->captures.size();
        const size_t num_jobs = site_record->jobs.size();
        LUISA_ASSERT(next_call->argument_count() == num_caps,
                     "$spawn site call argument count mismatch.");

        luisa::vector<xir::Value *> parent_ops(num_caps, nullptr);
        luisa::vector<size_t> res_root_arg_idx(num_caps, static_cast<size_t>(-1));
        for (size_t c = 0u; c < num_caps; ++c) {
            parent_ops[c] = next_call->argument(c);
            if (site_record->captures[c].is_resource) {
                auto it = arg_to_root_idx.find(parent_ops[c]);
                LUISA_ASSERT(it != arg_to_root_idx.end(),
                             "$spawn captured resource '{}' does not trace to a coroutine root argument.",
                             site_record->captures[c].name);
                res_root_arg_idx[c] = it->second;
            }
        }

        // Flatten captures to primitive scalar leaves and analyze job + post-spawn usage.
        luisa::vector<luisa::vector<ScalarLeafDesc>> capture_leaves(num_caps);
        for (size_t c = 0u; c < num_caps; ++c) {
            if (!site_record->captures[c].is_resource) {
                capture_leaves[c] = flatten_type_leaves(site_record->captures[c].type);
            }
        }

        luisa::vector<luisa::vector<CaptureLeafAccess>> job_accesses(num_jobs);
        for (size_t m = 0u; m < num_jobs; ++m) {
            auto &jr = site_record->jobs[m];
            analyze_job_capture_accesses(
                jr.job_callable, site_record->captures, jr.capture_indices,
                capture_leaves, job_accesses[m]);
        }

        auto post_usage = analyze_post_spawn_usage(
            def, next_call, site_record->captures, parent_ops, capture_leaves);

        // Determine per-job detach vs join.
        luisa::vector<uint8_t> job_is_joined(num_jobs, 0u);
        bool any_joined = false;
        for (size_t m = 0u; m < num_jobs; ++m) {
            bool joined = false;
            for (size_t c = 0u; c < num_caps; ++c) {
                auto &acc = job_accesses[m][c];
                const auto &cap = site_record->captures[c];
                if (cap.is_resource) {
                    if (acc.write_resource && post_usage.used_resources.contains(parent_ops[c])) {
                        joined = true;
                        break;
                    }
                    if (acc.read_resource && post_usage.written_resources.contains(parent_ops[c])) {
                        joined = true;
                        break;
                    }
                } else if (cap.is_lvalue) {
                    if (auto *alloca = resolve_lvalue_target(parent_ops[c]).alloca) {
                        auto it = post_usage.leaf_used_after.find(alloca);
                        if (it != post_usage.leaf_used_after.end()) {
                            for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                                if (acc.write_leaves[li] != 0u && it->second[li] != 0u) {
                                    joined = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (joined) { break; }
            }
            // Wait: if two sibling jobs write/read the same shared resource, join the reader/writer.
            if (!joined) {
                for (size_t c = 0u; c < num_caps; ++c) {
                    if (!site_record->captures[c].is_resource) { continue; }
                    if (job_accesses[m][c].write_resource) {
                        for (size_t k = 0u; k < num_jobs; ++k) {
                            if (k != m && (job_accesses[k][c].read_resource || job_accesses[k][c].write_resource)) {
                                joined = true;
                                break;
                            }
                        }
                    }
                }
            }
            job_is_joined[m] = joined ? 1u : 0u;
            any_joined |= joined;
        }
        site_out.is_joined = any_joined;

        // First-Job Continuation Stealing check:
        // Steal job[0] inline into `coro_func` iff site has >= 2 jobs, job[0] is joined,
        // and no leaf read or written by job[0] is written by any non-stolen sibling job[1..].
        bool steal_first = any_joined &&
                           num_jobs >= 2u &&
                           job_is_joined[0] != 0u;
        if (steal_first) {
            for (size_t c = 0u; c < num_caps && steal_first; ++c) {
                if (!site_record->captures[c].is_lvalue) { continue; }
                for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                    const bool j0_touches =
                        job_accesses[0][c].read_leaves[li] != 0u ||
                        job_accesses[0][c].write_leaves[li] != 0u;
                    if (!j0_touches) { continue; }
                    for (size_t k = 1u; k < num_jobs; ++k) {
                        if (job_accesses[k][c].write_leaves[li] != 0u) {
                            steal_first = false;
                            break;
                        }
                    }
                    if (!steal_first) { break; }
                }
            }
        }
        site_out.has_stolen_job = steal_first;

        // Split `call_bb` cleanly at `next_call`: move instructions after `next_call`
        // + terminator into `after_spawn_bb`, leaving `call_bb` open for `cond_br`.
        auto *call_bb = next_call->parent_block();
        auto *after_spawn_bb = def->parent_module() ? coro_func->create_basic_block() : nullptr;
        after_spawn_bb->set_name(luisa::format("__luisa_spawn_after_{}", site_idx));
        {
            luisa::vector<xir::Instruction *> tail_insts;
            for (auto *inst = next_call->next(); !inst->is_sentinel(); inst = inst->next()) {
                tail_insts.emplace_back(inst);
            }
            xir::XIRBuilder ab;
            ab.set_insertion_point(after_spawn_bb);
            for (auto *ti : tail_insts) {
                ab.append(ti->remove_self());
            }
        }

        // Create pre-admit scalar bridge allocas in `coro_func` at body_block head.
        xir::XIRBuilder pre_b;
        pre_b.set_insertion_point(call_bb);

        // If any capture is a non-lvalue non-resource SSA value, stage into a temporary alloca
        // so leaf projection / GEP reads work uniformly.
        luisa::vector<xir::Value *> parent_lvalue_ptrs(num_caps, nullptr);
        for (size_t c = 0u; c < num_caps; ++c) {
            const auto &cap = site_record->captures[c];
            if (cap.is_resource) { continue; }
            if (cap.is_lvalue) {
                parent_lvalue_ptrs[c] = parent_ops[c];
            } else {
                auto *tmp = create_local_alloca(
                    def, cap.type, luisa::format("__spawn_{}_ssa_stage_{}", site_idx, c));
                pre_b.store(tmp, parent_ops[c]);
                parent_lvalue_ptrs[c] = tmp;
            }
        }

        // Allocate scheduler metadata alloca: join_counter.
        const size_t first_child_idx = steal_first ? 1u : 0u;
        auto *join_counter_alloca = create_dedicated_alloca(
            def, Type::of<uint32_t>(), luisa::format("__spawn_{}_join_counter", site_idx));
        site_out.join_counter_binding_name = "join_counter";

        const luisa::string site_label = !site_out.spawn_name.empty() ?
                                             site_out.spawn_name :
                                             luisa::format("spawn{}", site_idx);
        auto make_job_label = [&](size_t raw_idx, luisa::string_view job_name) noexcept -> luisa::string {
            if (!job_name.empty()) {
                return !site_out.spawn_name.empty() ?
                           luisa::format("{}.{}", site_out.spawn_name, job_name) :
                           luisa::string{job_name};
            }
            return luisa::format("{}.job{}", site_label, raw_idx);
        };

        uint32_t init_join_count = steal_first ? 1u : 0u;
        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            const size_t ci = jm - first_child_idx;
            auto &jp = site_out.jobs.emplace_back();
            jp.job_index = ci;
            jp.job_name = site_record->jobs[jm].name;
            jp.domain_name = make_job_label(jm, jp.job_name);
            jp.is_joined = job_is_joined[jm] != 0u;
            if (jp.is_joined) {
                ++init_join_count;
            }
        }
        pre_b.store(join_counter_alloca, module->create_constant(Type::of<uint32_t>(), &init_join_count));

        // Classify per-parent-leaf inputs (`parent_in_allocas`) and writebacks (`parent_wb_allocas`).
        // Key by `(cap_idx, leaf_idx)` so multiple jobs sharing the same read-only or writeback
        // parent leaf bind to the exact same parent bridge alloca.
        struct ParentLeafSlot {
            luisa::string in_binding_name;
            luisa::string wb_binding_name;
            xir::AllocaInst *in_alloca{nullptr};
            xir::AllocaInst *wb_alloca{nullptr};
            bool needed_as_input{false};
            bool needed_as_writeback{false};
        };
        luisa::vector<luisa::vector<ParentLeafSlot>> parent_leaf_slots(num_caps);
        for (size_t c = 0u; c < num_caps; ++c) {
            parent_leaf_slots[c].resize(capture_leaves[c].size());
        }

        // Track non-stolen job inputs and writebacks.
        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            const size_t ci = jm - first_child_idx;
            auto &jp = site_out.jobs[ci];
            const auto &jr = site_record->jobs[jm];

            for (uint32_t cap_idx : jr.capture_indices) {
                const auto &cap = site_record->captures[cap_idx];
                if (cap.is_resource) { continue; }
                const auto &leaves = capture_leaves[cap_idx];
                const auto &acc = job_accesses[jm][cap_idx];
                for (size_t li = 0u; li < leaves.size(); ++li) {
                    const bool r = acc.read_leaves[li] != 0u;
                    const bool w = acc.write_leaves[li] != 0u;
                    if (!r && !w) { continue; }
                    const auto &leaf = leaves[li];
                    auto &pls = parent_leaf_slots[cap_idx][li];
                    luisa::string logical_name = cap.name;
                    for (uint32_t ch : leaf.access_chain) {
                        logical_name.append(luisa::format(".{}", ch));
                    }

                    bool used_after = false;
                    if (w && jp.is_joined) {
                        used_after = true;
                        if (auto *alloca = resolve_lvalue_target(parent_ops[cap_idx]).alloca) {
                            auto it = post_usage.leaf_used_after.find(alloca);
                            used_after = (it != post_usage.leaf_used_after.end() && it->second[li] != 0u);
                        }
                        if (used_after) {
                            pls.needed_as_writeback = true;
                            if (pls.wb_alloca == nullptr) {
                                pls.wb_binding_name = luisa::format("wb_{}_{}", cap_idx, li);
                                pls.wb_alloca = create_dedicated_alloca(
                                    def, leaf.carrier_type,
                                    luisa::format("__spawn_{}_wb_{}_{}", site_idx, cap_idx, li));
                            } else {
                                LUISA_ERROR_WITH_LOCATION(
                                    "Static sibling $job bodies inside the same $spawn site cannot both write back to parent scalar '{}'.",
                                    logical_name);
                            }
                            jp.writeback_bindings.emplace_back(LoweredFieldBinding{
                                .parent_binding_name = pls.wb_binding_name,
                                .child_binding_name = luisa::format("wb_{}_{}", cap_idx, li),
                                .logical_name = logical_name,
                                .logical_type = leaf.logical_type,
                                .carrier_type = leaf.carrier_type,
                                .widened_bool = leaf.widened_bool,
                                .access_chain = leaf.access_chain});
                        }
                    }

                    // Inputs: if job is detached, ALL reads use `seed`. If joined, read-only uses `shared_read`,
                    // while RMW (`r && w`) or writeback-needing write (`used_after` so conditional writes
                    // preserve initial parent value) uses `seed`.
                    if (r || used_after) {
                        pls.needed_as_input = true;
                        if (pls.in_alloca == nullptr) {
                            pls.in_binding_name = luisa::format("in_{}_{}", cap_idx, li);
                            pls.in_alloca = create_dedicated_alloca(
                                def, leaf.carrier_type,
                                luisa::format("__spawn_{}_in_{}_{}", site_idx, cap_idx, li));
                        }
                        LoweredFieldBinding fb{
                            .parent_binding_name = pls.in_binding_name,
                            .child_binding_name = luisa::format("in_{}_{}", cap_idx, li),
                            .logical_name = logical_name,
                            .logical_type = leaf.logical_type,
                            .carrier_type = leaf.carrier_type,
                            .widened_bool = leaf.widened_bool,
                            .access_chain = leaf.access_chain};
                        if (jp.is_joined && !w) {
                            jp.shared_read_bindings.emplace_back(std::move(fb));
                        } else {
                            jp.seed_bindings.emplace_back(std::move(fb));
                        }
                    }
                }
            }

            // Record PendingChildBuild for Phase B synthesis.
            pending_children.emplace_back(PendingChildBuild{
                .site_idx = result.sites.size() - 1u,
                .job_idx = ci,
                .record = site_record,
                .job_accesses = job_accesses[jm],
                .capture_leaves = capture_leaves,
                .resource_root_arg_index = res_root_arg_idx});
        }

        // Snapshot all parent inputs & pre-initialize writeback allocas before `spawn.admit`.
        for (size_t c = 0u; c < num_caps; ++c) {
            if (site_record->captures[c].is_resource) { continue; }
            for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                auto &pls = parent_leaf_slots[c][li];
                if (!pls.needed_as_input && !pls.needed_as_writeback) { continue; }
                const auto &leaf = capture_leaves[c][li];
                auto *ptr = make_leaf_pointer(module, pre_b, parent_lvalue_ptrs[c], leaf);
                auto *val = pre_b.load(leaf.logical_type, ptr);
                auto *carrier = encode_leaf_to_carrier(module, pre_b, val, leaf.widened_bool);
                if (pls.needed_as_input) {
                    pre_b.store(pls.in_alloca, carrier);
                }
                if (pls.needed_as_writeback) {
                    pre_b.store(pls.wb_alloca, carrier);
                }
            }
        }

        // Build suspend bindings helper for both admit and (optional) join suspends.
        auto make_parent_suspend_payload = [&](luisa::string_view schema) {
            luisa::vector<CoroSuspendBinding> bspecs;
            luisa::vector<xir::Value *> bvals;
            auto append = [&](luisa::string name, xir::Value *val) {
                uint32_t idx = static_cast<uint32_t>(bvals.size());
                bvals.emplace_back(val);
                bspecs.emplace_back(CoroSuspendBinding{
                    std::move(name),
                    CoroSuspendBindingAccess::read_write,
                    CoroSuspendBindingLifetime::queued,
                    idx});
            };
            append("join_counter", join_counter_alloca);
            for (size_t c = 0u; c < num_caps; ++c) {
                for (size_t li = 0u; li < parent_leaf_slots[c].size(); ++li) {
                    auto &pls = parent_leaf_slots[c][li];
                    if (pls.in_alloca != nullptr) { append(pls.in_binding_name, pls.in_alloca); }
                    if (pls.wb_alloca != nullptr) { append(pls.wb_binding_name, pls.wb_alloca); }
                }
            }
            luisa::vector<CoroSuspendAttribute> attrs;
            attrs.emplace_back(CoroSuspendAttribute{"site", uint64_t{site_idx}});
            luisa::vector<CoroSuspendExtensionPtr> exts;
            exts.emplace_back(make_coro_suspend_extension_data(
                luisa::string{schema}, 1u, CoroSuspendFallback::ignore,
                std::move(bspecs), std::move(attrs)));
            return std::pair{std::move(exts), std::move(bvals)};
        };

        auto emit_unpack_writebacks = [&](xir::XIRBuilder &ub) noexcept {
            for (size_t c = 0u; c < num_caps; ++c) {
                if (site_record->captures[c].is_resource) { continue; }
                for (size_t li = 0u; li < parent_leaf_slots[c].size(); ++li) {
                    auto &pls = parent_leaf_slots[c][li];
                    if (!pls.needed_as_writeback) { continue; }
                    const auto &leaf = capture_leaves[c][li];
                    auto *carrier = ub.load(leaf.carrier_type, pls.wb_alloca);
                    auto *val = decode_carrier_to_leaf(module, ub, carrier, leaf.widened_bool);
                    auto *ptr = make_leaf_pointer(module, ub, parent_lvalue_ptrs[c], leaf);
                    ub.store(ptr, val);
                }
            }
        };

        const uint32_t admit_token = token_allocator.allocate();
        site_out.spawn_token = admit_token;
        site_out.admit_suspend_name =
            steal_first ?
                make_job_label(0u, site_record->jobs[0].name) :
                (site_out.is_joined ? luisa::format("{}.join", site_label) :
                                      luisa::format("{}.after", site_label));

        auto *admit_suspend_bb = coro_func->create_basic_block();
        admit_suspend_bb->set_name(luisa::format("__luisa_spawn_admit_susp_{}", site_idx));
        auto *admit_resume_bb = coro_func->create_basic_block();
        admit_resume_bb->set_name(luisa::format("__luisa_spawn_admit_res_{}", site_idx));

        pre_b.cond_br(module->create_constant_one(Type::of<bool>()), admit_suspend_bb, admit_resume_bb);

        {
            xir::XIRBuilder sb;
            sb.set_insertion_point(admit_suspend_bb);
            auto [exts, bvals] = make_parent_suspend_payload(kSchemaAdmit);
            sb.coro_suspend(admit_token, site_out.admit_suspend_name, nullptr,
                            {}, {}, std::move(exts), bvals);
        }

        xir::XIRBuilder rb;
        rb.set_insertion_point(admit_resume_bb);
        rb.coro_resume(admit_token, nullptr);

        if (!steal_first) {
            site_out.join_token = admit_token;
            emit_unpack_writebacks(rb);
            rb.br(after_spawn_bb);
        } else {
            const uint32_t join_token = token_allocator.allocate();
            site_out.join_token = join_token;
            site_out.join_suspend_name = luisa::format("{}.join", site_label);

            auto *stolen_done_bb = coro_func->create_basic_block();
            stolen_done_bb->set_name(luisa::format("__luisa_spawn_stolen_done_{}", site_idx));
            auto *join_suspend_bb = coro_func->create_basic_block();
            join_suspend_bb->set_name(luisa::format("__luisa_spawn_join_susp_{}", site_idx));
            auto *join_resume_bb = coro_func->create_basic_block();
            join_resume_bb->set_name(luisa::format("__luisa_spawn_join_res_{}", site_idx));

            // Splice jobs[0] directly inside admit_resume_bb -> stolen_done_bb.
            const auto &stolen_rec = site_record->jobs[0];
            luisa::vector<xir::Value *> stolen_arg_repl;
            stolen_arg_repl.reserve(stolen_rec.capture_indices.size());
            for (uint32_t cap_idx : stolen_rec.capture_indices) {
                stolen_arg_repl.emplace_back(parent_ops[cap_idx]);
            }
            XIRModuleCloneContext clone_ctx{
                .src_module = module,
                .dst_module = module,
                .src_spawn_table = &spawn_table,
                .dst_spawn_table = nullptr,
                .token_allocator = &token_allocator,
                .remap_cloned_coro_tokens = true};
            LocalCloneResolver lres;
            lres.ctx = &clone_ctx;
            clone_block_instructions_with_remap(
                clone_ctx, lres, def, stolen_rec.job_callable->definition(),
                admit_resume_bb, stolen_done_bb, stolen_arg_repl, true);

            // At stolen_done_bb: suspend into spawn.join -> unpack sibling writebacks -> after_spawn_bb.
            {
                xir::XIRBuilder jb;
                jb.set_insertion_point(stolen_done_bb);
                jb.cond_br(module->create_constant_one(Type::of<bool>()),
                           join_suspend_bb, join_resume_bb);
            }
            {
                xir::XIRBuilder jsb;
                jsb.set_insertion_point(join_suspend_bb);
                auto [exts, bvals] = make_parent_suspend_payload(kSchemaJoin);
                jsb.coro_suspend(join_token, site_out.join_suspend_name, nullptr,
                                 {}, {}, std::move(exts), bvals);
            }
            {
                xir::XIRBuilder jrb;
                jrb.set_insertion_point(join_resume_bb);
                jrb.coro_resume(join_token, nullptr);
                emit_unpack_writebacks(jrb);
                jrb.br(after_spawn_bb);
            }
        }

        // Remove original call instruction now that admit/join/after_spawn replaced it.
        next_call->set_operands({});
        next_call->remove_self();

        // If stolen job spliced suspending callables or structured control flow, normalize `coro_func`.
        if (steal_first) {
            auto sub_call_info = xir::coro_call_pass_run_on_function(coro_func);
            result.extra_coro_call_count += sub_call_info.callable_count;
            auto destr_info = xir::destructure_cfg_pass_run_on_function(
                coro_func,
                {.verification_transaction =
                     verify_intermediate_xir ? nullptr : verification_transaction});
            result.nested_pass_boundary_verifier_count += destr_info.boundary_verifier_count;
            LUISA_ASSERT(destr_info.succeeded(),
                         "Destructuring stolen $spawn job inside coroutine failed.");
            token_allocator.reserve_existing_tokens(coro_func);
        }
    }

    // Reserve any tokens already existing in `coro_func` before building child modules.
    token_allocator.reserve_existing_tokens(coro_func);

    // Phase B: synthesize an independent `xir::Module` + `child_root` for each non-stolen child job.
    for (auto &pb : pending_children) {
        auto &site_out = result.sites[pb.site_idx];
        auto &jp = site_out.jobs[pb.job_idx];
        const auto *site_rec = pb.record;
        const size_t raw_job_idx = (site_out.has_stolen_job ? 1u : 0u) + pb.job_idx;
        const auto &job_rec = site_rec->jobs[raw_job_idx];
        auto *src_job_fn = job_rec.job_callable;
        LUISA_ASSERT(src_job_fn != nullptr && src_job_fn->definition() != nullptr,
                     "Spawn job callable has no definition.");

        auto child_mod = luisa::make_unique<xir::Module>();
        auto *child_root = child_mod->create_callable(nullptr);
        child_root->set_name(luisa::format("__luisa_spawn_child_root_s{}_j{}",
                                            site_out.site_index, pb.job_idx));

        // 1-to-1 copy of top-level coroutine's arguments so `subroutine_source_argument_indices`
        // resolves directly against `_coro_func.arguments()` without adapter wrappers.
        luisa::vector<xir::Argument *> child_root_args;
        child_root_args.reserve(top_root_arguments.size());
        for (const auto &spec : top_root_arguments) {
            auto *na = spec.type->is_resource() ?
                           static_cast<xir::Argument *>(child_root->create_resource_argument(spec.type)) :
                           child_root->create_argument(spec.type, spec.is_reference);
            if (!spec.name.empty()) { na->set_name(spec.name); }
            child_root_args.emplace_back(na);
        }

        auto *child_def = child_root->definition();
        auto *entry_bb = child_def->create_body_block();
        auto *susp_bb = child_root->create_basic_block();
        auto *res_bb = child_root->create_basic_block();
        auto *exit_bb = jp.is_joined ? child_root->create_basic_block() : nullptr;

        entry_bb->set_name("__child_prologue");
        susp_bb->set_name("__child_entry_susp");
        res_bb->set_name("__child_entry_res");
        if (exit_bb != nullptr) { exit_bb->set_name("__child_join_exit"); }

        // Entry bridge allocas in child_root.
        luisa::vector<CoroSuspendBinding> entry_bindings;
        luisa::vector<xir::Value *> entry_vals;
        auto add_entry_bind = [&](luisa::string name, xir::AllocaInst *a,
                                  CoroSuspendBindingAccess access = CoroSuspendBindingAccess::write) {
            uint32_t idx = static_cast<uint32_t>(entry_vals.size());
            entry_vals.emplace_back(a);
            entry_bindings.emplace_back(CoroSuspendBinding{
                std::move(name), access, CoroSuspendBindingLifetime::queued, idx});
        };

        xir::AllocaInst *parent_slot_alloca = nullptr;
        if (jp.is_joined) {
            jp.parent_slot_binding_name = "parent_slot";
            parent_slot_alloca = create_dedicated_alloca(
                child_def, Type::of<uint32_t>(), "__child_parent_slot");
            add_entry_bind(jp.parent_slot_binding_name, parent_slot_alloca);
        }

        luisa::unordered_map<luisa::string, xir::AllocaInst *> child_shared_allocas;
        luisa::unordered_map<luisa::string, xir::AllocaInst *> child_seed_allocas;
        luisa::unordered_map<luisa::string, xir::AllocaInst *> child_wb_allocas;

        for (auto &fb : jp.shared_read_bindings) {
            auto *a = create_dedicated_alloca(
                child_def, fb.carrier_type, fb.child_binding_name, true);
            child_shared_allocas.emplace(fb.child_binding_name, a);
            add_entry_bind(fb.child_binding_name, a);
        }
        for (auto &fb : jp.seed_bindings) {
            auto *a = create_dedicated_alloca(
                child_def, fb.carrier_type, fb.child_binding_name, false);
            child_seed_allocas.emplace(fb.child_binding_name, a);
            add_entry_bind(fb.child_binding_name, a);
        }
        for (auto &fb : jp.writeback_bindings) {
            auto *a = create_dedicated_alloca(
                child_def, fb.carrier_type, fb.child_binding_name, false);
            child_wb_allocas.emplace(fb.child_binding_name, a);
        }

        // Allocate local capture aggregates in child_def (mapping job_fn arguments).
        luisa::unordered_map<size_t, xir::AllocaInst *> cap_local_aggs;
        for (uint32_t cap_idx : job_rec.capture_indices) {
            const auto &cap = site_rec->captures[cap_idx];
            if (cap.is_resource || cap_local_aggs.contains(cap_idx)) { continue; }
            auto *agg = create_local_alloca(child_def, cap.type, cap.name);
            cap_local_aggs.emplace(cap_idx, agg);
        }

        jp.child_entry_token = token_allocator.allocate();
        jp.child_entry_suspend_name = jp.domain_name;

        {
            xir::XIRBuilder eb;
            eb.set_insertion_point(entry_bb);
            eb.cond_br(child_mod->create_constant_one(Type::of<bool>()), susp_bb, res_bb);

            xir::XIRBuilder sb;
            sb.set_insertion_point(susp_bb);
            luisa::vector<CoroSuspendExtensionPtr> exts;
            exts.emplace_back(make_coro_suspend_extension_data(
                luisa::string{kSchemaChildEntry}, 1u, CoroSuspendFallback::ignore,
                std::move(entry_bindings), {}));
            sb.coro_suspend(jp.child_entry_token, jp.child_entry_suspend_name, nullptr,
                            {}, {}, std::move(exts), entry_vals);
        }

        // In res_bb: emit CoroResumeInst, unpack shared_read & seed carriers into local captures,
        // and prepare argument replacements for cloning `src_job_fn` body.
        xir::XIRBuilder rb;
        rb.set_insertion_point(res_bb);
        rb.coro_resume(jp.child_entry_token, nullptr);

        luisa::unordered_map<luisa::string, const LoweredFieldBinding *> shared_by_name;
        for (auto &fb : jp.shared_read_bindings) { shared_by_name.emplace(fb.child_binding_name, &fb); }
        luisa::unordered_map<luisa::string, const LoweredFieldBinding *> seed_by_name;
        for (auto &fb : jp.seed_bindings) { seed_by_name.emplace(fb.child_binding_name, &fb); }

        for (auto &[cidx, agg] : cap_local_aggs) {
            const auto &leaves = pb.capture_leaves[cidx];
            for (size_t li = 0u; li < leaves.size(); ++li) {
                const auto &leaf = leaves[li];
                auto key = luisa::format("in_{}_{}", cidx, li);
                xir::AllocaInst *src_bridge = nullptr;
                if (auto it = child_shared_allocas.find(key); it != child_shared_allocas.end()) {
                    src_bridge = it->second;
                } else if (auto it2 = child_seed_allocas.find(key); it2 != child_seed_allocas.end()) {
                    src_bridge = it2->second;
                }
                if (src_bridge == nullptr) { continue; }
                auto *carrier = rb.load(leaf.carrier_type, src_bridge);
                auto *val = decode_carrier_to_leaf(child_mod.get(), rb, carrier, leaf.widened_bool);
                auto *ptr = make_leaf_pointer(child_mod.get(), rb, agg, leaf);
                rb.store(ptr, val);
            }
        }

        luisa::vector<xir::Value *> child_job_args;
        luisa::unordered_map<size_t, xir::Value *> child_ssa_val_args;
        for (uint32_t cap_idx : job_rec.capture_indices) {
            const auto &cap = site_rec->captures[cap_idx];
            if (cap.is_resource) {
                child_job_args.emplace_back(child_root_args[pb.resource_root_arg_index[cap_idx]]);
            } else if (cap.is_lvalue) {
                child_job_args.emplace_back(cap_local_aggs.at(cap_idx));
            } else {
                auto [it, ins] = child_ssa_val_args.try_emplace(cap_idx, nullptr);
                if (ins) {
                    it->second = rb.load(cap.type, cap_local_aggs.at(cap_idx));
                }
                child_job_args.emplace_back(it->second);
            }
        }

        XIRModuleCloneContext child_clone_ctx{
            .src_module = module,
            .dst_module = child_mod.get(),
            .src_spawn_table = &spawn_table,
            .dst_spawn_table = &jp.child_spawn_table,
            .token_allocator = &token_allocator,
            .remap_cloned_coro_tokens = true};
        LocalCloneResolver child_res;
        child_res.ctx = &child_clone_ctx;
        clone_block_instructions_with_remap(
            child_clone_ctx, child_res, child_def, src_job_fn->definition(),
            res_bb, exit_bb, child_job_args, true);

        // Synthesize exit join suspend (`__child_spawn_join`) if `jp.is_joined`.
        if (jp.is_joined) {
            jp.child_exit_token = token_allocator.allocate();
            jp.child_join_suspend_name = luisa::format("{}.join_exit", jp.domain_name);

            auto *exit_susp_bb = child_root->create_basic_block();
            auto *exit_res_bb = child_root->create_basic_block();
            exit_susp_bb->set_name("__child_join_susp");
            exit_res_bb->set_name("__child_join_res");

            xir::XIRBuilder eb;
            eb.set_insertion_point(exit_bb);
            // Store written leaves from `cap_local_aggs` into `%child_wb_leaf_*`.
            luisa::unordered_map<luisa::string, std::pair<size_t, size_t>> wb_coords;
            for (size_t c = 0u; c < site_rec->captures.size(); ++c) {
                for (size_t li = 0u; li < pb.capture_leaves[c].size(); ++li) {
                    wb_coords.emplace(luisa::format("wb_{}_{}", c, li), std::pair{c, li});
                }
            }
            for (auto &fb : jp.writeback_bindings) {
                auto [cidx, li] = wb_coords.at(fb.child_binding_name);
                const auto &leaf = pb.capture_leaves[cidx][li];
                auto *ptr = make_leaf_pointer(child_mod.get(), eb, cap_local_aggs.at(cidx), leaf);
                auto *val = eb.load(leaf.logical_type, ptr);
                auto *carrier = encode_leaf_to_carrier(child_mod.get(), eb, val, leaf.widened_bool);
                eb.store(child_wb_allocas.at(fb.child_binding_name), carrier);
            }
            eb.cond_br(child_mod->create_constant_one(Type::of<bool>()), exit_susp_bb, exit_res_bb);

            luisa::vector<CoroSuspendBinding> join_bindings;
            luisa::vector<xir::Value *> join_vals;
            auto add_join_bind = [&](luisa::string name, xir::AllocaInst *a) {
                uint32_t idx = static_cast<uint32_t>(join_vals.size());
                join_vals.emplace_back(a);
                join_bindings.emplace_back(CoroSuspendBinding{
                    std::move(name), CoroSuspendBindingAccess::read_write,
                    CoroSuspendBindingLifetime::queued, idx});
            };
            add_join_bind(jp.parent_slot_binding_name, parent_slot_alloca);
            for (auto &fb : jp.writeback_bindings) {
                add_join_bind(fb.child_binding_name, child_wb_allocas.at(fb.child_binding_name));
            }
            {
                xir::XIRBuilder jsb;
                jsb.set_insertion_point(exit_susp_bb);
                luisa::vector<CoroSuspendExtensionPtr> exts;
                exts.emplace_back(make_coro_suspend_extension_data(
                    luisa::string{kSchemaChildJoin}, 1u, CoroSuspendFallback::ignore,
                    std::move(join_bindings), {}));
                jsb.coro_suspend(jp.child_exit_token, jp.child_join_suspend_name, nullptr,
                                 {}, {}, std::move(exts), join_vals);
            }
            {
                xir::XIRBuilder jrb;
                jrb.set_insertion_point(exit_res_bb);
                jrb.coro_resume(jp.child_exit_token, nullptr);
                jrb.return_void();
            }
        }

        // Handle any disconnected dead blocks inside `exit_bb`? `exit_bb` is reachable if any ReturnInst existed;
        // if src_job_fn ended only in unreachable/terminate, leave it cleanly terminated.
        if (exit_bb != nullptr && exit_bb->use_list().empty() && !exit_bb->is_terminated()) {
            xir::XIRBuilder db;
            db.set_insertion_point(exit_bb);
            db.unreachable_();
        }

        jp.child_module = std::move(child_mod);
        jp.child_root = child_root;
    }

    erase_spawn_helpers_and_dead_callables(module, coro_func, spawn_table);
    return result;
}

void coro_spawn_ensure_unique_domain_tokens(
    xir::Function *coro_func,
    SpawnTokenAllocator &token_allocator,
    luisa::unordered_set<uint32_t> &reserved_elsewhere) noexcept {
    if (coro_func == nullptr || coro_func->definition() == nullptr) { return; }
    auto *def = coro_func->definition();
    luisa::unordered_map<uint32_t, uint32_t> remapped;
    luisa::vector<xir::CoroSuspendInst *> suspends;
    luisa::vector<xir::CoroResumeInst *> resumes;
    for (auto *bb : def->basic_blocks()) {
        for (auto *inst : bb->instructions()) {
            if (inst->isa<xir::CoroSuspendInst>()) {
                auto *sp = static_cast<xir::CoroSuspendInst *>(inst);
                if (reserved_elsewhere.contains(sp->token())) {
                    suspends.emplace_back(sp);
                } else {
                    token_allocator.reserve(sp->token());
                    reserved_elsewhere.emplace(sp->token());
                }
            } else if (inst->isa<xir::CoroResumeInst>()) {
                auto *rs = static_cast<xir::CoroResumeInst *>(inst);
                if (reserved_elsewhere.contains(rs->token())) {
                    resumes.emplace_back(rs);
                }
            }
        }
    }
    for (auto *sp : suspends) {
        auto old_tok = sp->token();
        auto [it, ins] = remapped.try_emplace(old_tok, 0u);
        if (ins) {
            it->second = token_allocator.allocate();
            reserved_elsewhere.emplace(it->second);
        }
        static_cast<void>(clone_suspend_with_token(sp, it->second));
    }
    for (auto *rs : resumes) {
        if (auto it = remapped.find(rs->token()); it != remapped.end()) {
            static_cast<void>(clone_resume_with_token(rs, it->second));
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
            if (auto *md = a->find_metadata<xir::CommentMD>()) {
                if (md->comment() == kDedicatedSharedReadComment) {
                    shared_read_allocas.emplace(a);
                }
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

namespace {

[[nodiscard]] size_t find_boundary_field_index(
    const coro::CoroGraph::Boundary &boundary,
    luisa::string_view schema,
    luisa::string_view binding_name) noexcept {
    for (size_t ei = 0u; ei < boundary.extensions.size(); ++ei) {
        auto &ext = boundary.extensions[ei];
        if (ext == nullptr || ext->schema() != schema) { continue; }
        for (auto &sb : ext->bindings()) {
            if (sb.name != binding_name) { continue; }
            LUISA_ASSERT(sb.index < boundary.bindings.size(),
                         "Spawn boundary binding '{}' index {} out of range.",
                         binding_name, sb.index);
            auto &acc = boundary.bindings[sb.index];
            LUISA_ASSERT(!acc.pieces().empty(),
                         "Spawn boundary binding '{}' has no physical frame piece.",
                         binding_name);
            LUISA_ASSERT(acc.pieces().size() == 1u && !acc.pieces().front().bit_offset.has_value(),
                         "Spawn boundary scalar carrier '{}' must map to a single un-packed frame field.",
                         binding_name);
            return acc.pieces().front().field_index;
        }
    }
    LUISA_ERROR_WITH_LOCATION(
        "Missing spawn binding '{}' on boundary schema '{}'.",
        binding_name, schema);
}

[[nodiscard]] const coro::CoroGraph::Boundary *find_boundary_by_token(
    const coro::CoroGraph &g,
    size_t token,
    luisa::string_view schema) noexcept {
    for (auto &b : g.boundaries()) {
        if (b.token != token) { continue; }
        for (auto &ext : b.extensions) {
            if (ext != nullptr && ext->schema() == schema) {
                return &b;
            }
        }
    }
    return nullptr;
}

}// namespace

MergedSpawnDomainsResult coro_spawn_finalize_and_merge(
    luisa::vector<CompiledCoroDomainData> &domains,
    SpawnTokenAllocator &token_allocator) noexcept {

    MergedSpawnDomainsResult out;
    LUISA_ASSERT(!domains.empty(), "Expected at least root domain 0.");

    // Step 1: Assign global node offsets & resolve internal boundary field mappings BEFORE stripping
    // `"luisa.coro.spawn.*"` extensions from each domain's local CoroGraph.
    const size_t num_domains = domains.size();
    luisa::vector<size_t> domain_node_offset(num_domains, 0u);
    luisa::vector<uint32_t> child_prologue_tokens(num_domains, 0u);
    size_t total_nodes = 0u;
    for (size_t d = 0u; d < num_domains; ++d) {
        domain_node_offset[d] = total_nodes;
        total_nodes += domains[d].graph.node_count();
        if (d > 0u) {
            child_prologue_tokens[d] = token_allocator.allocate();
        }
    }

    auto &dst_nodes = CoroGraphSpawnAccessor::nodes(out.graph);
    auto &dst_edges = CoroGraphSpawnAccessor::edges(out.graph);
    auto &dst_boundaries = CoroGraphSpawnAccessor::boundaries(out.graph);
    dst_nodes.reserve(total_nodes);

    out.graph.set_call_graph(domains[0].graph.call_graph());
    out.continuation_definitions.reserve(total_nodes);
    out.trigger_tokens.reserve(total_nodes);
    out.subroutine_source_argument_indices.reserve(total_nodes);

    luisa::vector<luisa::string> domain_names(num_domains);
    domain_names[0] = "root";
    for (size_t d = 0u; d < num_domains; ++d) {
        for (auto &ls : domains[d].spawn_lowering.sites) {
            for (auto &lj : ls.jobs) {
                if (lj.child_domain_id < num_domains) {
                    domain_names[lj.child_domain_id] = lj.domain_name;
                }
            }
        }
    }

    // Build FrameDomains[0..G] and map global SpawnEdge & JoinEdge tables.
    for (size_t d = 0u; d < num_domains; ++d) {
        auto &dom = domains[d];
        auto &fd = CoroGraphSpawnAccessor::add_frame_domain(out.graph);
        fd.domain_id = d;
        fd.depth = dom.depth;
        fd.entry_node_index = domain_node_offset[d];
        fd.name = domain_names[d];
        fd.frame_desc = dom.frame_desc;

        const size_t offset = domain_node_offset[d];
        const size_t local_count = dom.graph.node_count();

        // Collect child_join_exit token if this child domain is joined.
        luisa::unordered_set<size_t> child_exit_tokens;
        for (auto &b : dom.graph.boundaries()) {
            for (auto &ext : b.extensions) {
                if (ext != nullptr && ext->schema() == kSchemaChildJoin) {
                    child_exit_tokens.emplace(b.token);
                }
            }
        }

        for (size_t li = 0u; li < local_count; ++li) {
            auto node = dom.graph.node(li);
            node.index = offset + li;
            node.domain_id = d;
            node.depth = dom.depth;
            if (d > 0u && li == 0u) {
                node.role = coro::CoroGraph::Node::Role::child_prologue;
                node.token = child_prologue_tokens[d];
                node.name = luisa::format("{}.prologue", domain_names[d]);
            } else if (d > 0u && child_exit_tokens.contains(node.token)) {
                node.role = coro::CoroGraph::Node::Role::child_join_exit;
                node.is_terminal = true;
            } else {
                node.role = coro::CoroGraph::Node::Role::continuation;
            }
            for (auto &t : node.targets) { t += offset; }
            dst_nodes.emplace_back(std::move(node));

            out.continuation_definitions.emplace_back(dom.continuation_definitions[li]);
            out.trigger_tokens.emplace_back(static_cast<uint32_t>(dst_nodes.back().token));
            out.subroutine_source_argument_indices.emplace_back(
                dom.subroutine_source_argument_indices[li]);
        }

        for (auto &e : dom.graph.edges()) {
            auto edge = e;
            edge.from_index += offset;
            edge.to_index += offset;
            dst_edges.emplace_back(std::move(edge));
        }

        for (auto &b : dom.graph.boundaries()) {
            bool is_spawn_internal = false;
            for (auto &ext : b.extensions) {
                if (ext != nullptr && is_spawn_internal_schema(ext->schema())) {
                    is_spawn_internal = true;
                    break;
                }
            }
            if (is_spawn_internal) { continue; }
            coro::CoroGraph::Boundary copy;
            copy.index = dst_boundaries.size();
            copy.from_index = b.from_index + offset;
            copy.to_index = b.to_index + offset;
            copy.token = b.token;
            copy.extensions.reserve(b.extensions.size());
            for (auto &ext : b.extensions) {
                copy.extensions.emplace_back(ext == nullptr ? nullptr : ext->clone());
            }
            copy.bindings = b.bindings;
            copy.source_store = b.source_store;
            copy.target_live = b.target_live;
            copy.stages = b.stages;
            dst_boundaries.emplace_back(std::move(copy));
        }
    }

    // Step 2: Populate SpawnEdge and JoinEdge using physical field indices from local Boundaries
    // AND resolve `parent_slot_field` on each joined child FrameDomain.
    for (size_t d = 0u; d < num_domains; ++d) {
        auto &dom = domains[d];
        const size_t p_offset = domain_node_offset[d];
        for (auto &ls : dom.spawn_lowering.sites) {
            const auto *admit_b = find_boundary_by_token(dom.graph, ls.spawn_token, kSchemaAdmit);
            LUISA_ASSERT(admit_b != nullptr, "Missing spawn.admit boundary for site {}.", ls.site_index);
            const auto *join_b = ls.has_stolen_job ?
                                     find_boundary_by_token(dom.graph, ls.join_token, kSchemaJoin) :
                                     admit_b;
            LUISA_ASSERT(join_b != nullptr, "Missing spawn.join boundary for site {}.", ls.site_index);

            auto &se = CoroGraphSpawnAccessor::add_spawn_edge(out.graph);
            se.site_index = ls.site_index;
            se.name = ls.spawn_name;
            se.parent_domain_id = d;
            se.depth = dom.depth;
            se.spawn_token = ls.spawn_token;
            se.is_joined = ls.is_joined;
            se.has_stolen_job = ls.has_stolen_job;
            se.from_node_index = p_offset + admit_b->from_index;

            if (ls.has_stolen_job) {
                se.stolen_entry_token = ls.spawn_token;
                se.stolen_entry_node_index = p_offset + admit_b->to_index;
                se.join_token = ls.join_token;
                se.join_wait_node_index = p_offset + join_b->from_index;
                se.after_spawn_token = ls.join_token;
                se.after_spawn_node_index = p_offset + join_b->to_index;
            } else {
                se.after_spawn_token = ls.spawn_token;
                se.after_spawn_node_index = p_offset + admit_b->to_index;
            }
            se.join_counter_field = find_boundary_field_index(*admit_b, kSchemaAdmit, ls.join_counter_binding_name);

            se.jobs.reserve(ls.jobs.size());
            for (auto &lj : ls.jobs) {
                const size_t cd = lj.child_domain_id;
                const auto &cdom = domains[cd];
                const size_t c_offset = domain_node_offset[cd];
                const auto *centry_b = find_boundary_by_token(cdom.graph, lj.child_entry_token, kSchemaChildEntry);
                LUISA_ASSERT(centry_b != nullptr, "Missing child_entry boundary for domain {}.", cd);

                auto &jg = se.jobs.emplace_back();
                jg.job_index = lj.job_index;
                jg.child_domain_id = cd;
                jg.child_entry_token = lj.child_entry_token;
                jg.child_entry_node_index = c_offset + centry_b->to_index;
                jg.name = lj.job_name;
                jg.is_joined = lj.is_joined;

                luisa::optional<size_t> c_parent_slot_field;
                if (lj.is_joined) {
                    c_parent_slot_field = find_boundary_field_index(
                        *centry_b, kSchemaChildEntry, lj.parent_slot_binding_name);
                }
                // Populate FrameDomain::parent_slot_field cleanly via accessor:
                CoroGraphSpawnAccessor::frame_domains(out.graph)[cd].parent_slot_field =
                    c_parent_slot_field;

                auto map_fields = [&](luisa::span<const LoweredFieldBinding> src,
                                      const coro::CoroGraph::Boundary &parent_b,
                                      luisa::string_view parent_schema,
                                      const coro::CoroGraph::Boundary &child_b,
                                      luisa::string_view child_schema,
                                      bool use_parent_name,
                                      luisa::vector<coro::CoroGraph::SpawnFieldMapping> &dst) {
                    dst.reserve(src.size());
                    for (auto &fb : src) {
                        dst.emplace_back(coro::CoroGraph::SpawnFieldMapping{
                            .parent_field_index = find_boundary_field_index(
                                parent_b, parent_schema,
                                use_parent_name ? fb.parent_binding_name : fb.child_binding_name),
                            .child_field_index = find_boundary_field_index(
                                child_b, child_schema, fb.child_binding_name),
                            .name = fb.logical_name,
                            .type = fb.logical_type,
                            .carrier_type = fb.carrier_type,
                            .widened_bool = fb.widened_bool,
                            .access_chain = fb.access_chain,
                            .bit_offset = luisa::nullopt});
                    }
                };

                map_fields(lj.shared_read_bindings, *admit_b, kSchemaAdmit, *centry_b, kSchemaChildEntry, true, jg.shared_read_mappings);
                map_fields(lj.seed_bindings, *admit_b, kSchemaAdmit, *centry_b, kSchemaChildEntry, true, jg.seed_mappings);

                if (lj.is_joined) {
                    const auto *cjoin_b = find_boundary_by_token(cdom.graph, lj.child_exit_token, kSchemaChildJoin);
                    LUISA_ASSERT(cjoin_b != nullptr, "Missing child_join boundary for domain {}.", cd);

                    auto &je = CoroGraphSpawnAccessor::add_join_edge(out.graph);
                    je.site_index = ls.site_index;
                    je.job_index = lj.job_index;
                    je.child_domain_id = cd;
                    je.child_exit_token = lj.child_exit_token;
                    je.child_exit_node_index = c_offset + cjoin_b->to_index;
                    je.parent_domain_id = d;
                    je.after_spawn_node_index = se.after_spawn_node_index;
                    je.after_spawn_token = se.after_spawn_token;
                    map_fields(lj.writeback_bindings, *join_b,
                               ls.has_stolen_job ? kSchemaJoin : kSchemaAdmit,
                               *cjoin_b, kSchemaChildJoin, true, je.writeback_mappings);
                }
            }

            // Ensure SpawnEdge's parent transport fields stay present across admit / after_spawn
            // edges for both PersistentThreads (loads input_fields before running jobs) and Wavefront.
            auto append_uniq = [](luisa::vector<size_t> &vec, size_t v) noexcept {
                if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
                    vec.emplace_back(v);
                }
            };
            luisa::vector<size_t> parent_spawn_fields;
            if (se.join_counter_field) { parent_spawn_fields.emplace_back(*se.join_counter_field); }
            for (auto &jg : se.jobs) {
                for (auto &m : jg.shared_read_mappings) { append_uniq(parent_spawn_fields, m.parent_field_index); }
                for (auto &m : jg.seed_mappings) { append_uniq(parent_spawn_fields, m.parent_field_index); }
            }
            const size_t admit_target_idx = se.has_stolen_job ?
                                                *se.stolen_entry_node_index :
                                                se.after_spawn_node_index;
            auto &after_node = dst_nodes[se.after_spawn_node_index];
            luisa::vector<size_t> touched_from_nodes;
            append_uniq(touched_from_nodes, se.from_node_index);
            if (se.join_wait_node_index) {
                append_uniq(touched_from_nodes, *se.join_wait_node_index);
            }
            for (auto &e : dst_edges) {
                if (e.to_index != admit_target_idx && e.to_index != se.after_spawn_node_index) {
                    continue;
                }
                append_uniq(touched_from_nodes, e.from_index);
                for (size_t f : parent_spawn_fields) {
                    append_uniq(dst_nodes[e.from_index].output_fields, f);
                    append_uniq(e.store_fields, f);
                    if (e.to_index == se.after_spawn_node_index) {
                        append_uniq(e.load_fields, f);
                    }
                }
                luisa::sort(e.store_fields.begin(), e.store_fields.end());
                luisa::sort(e.load_fields.begin(), e.load_fields.end());
            }
            for (size_t f : parent_spawn_fields) {
                append_uniq(dst_nodes[se.from_node_index].output_fields, f);
                if (se.join_wait_node_index) {
                    append_uniq(dst_nodes[*se.join_wait_node_index].output_fields, f);
                }
                append_uniq(after_node.input_fields, f);
                append_uniq(after_node.relocation_fields, f);
            }
            for (size_t from_ni : touched_from_nodes) {
                luisa::sort(dst_nodes[from_ni].output_fields.begin(),
                            dst_nodes[from_ni].output_fields.end());
            }
            luisa::sort(after_node.input_fields.begin(), after_node.input_fields.end());
            luisa::sort(after_node.relocation_fields.begin(), after_node.relocation_fields.end());
        }
    }

    CoroGraphSpawnAccessor::rebuild_indices(out.graph);
    return out;
}

void coro_spawn_clone_domain_continuations_into_root_module(
    xir::Module *root_module,
    const CompiledCoroDomainData &domain,
    luisa::vector<const xir::FunctionDefinition *> &in_out_continuation_defs) noexcept {
    LUISA_ASSERT(root_module != nullptr && domain.module != nullptr,
                 "Invalid modules when consolidating multi-domain XIR.");
    XIRModuleCloneContext ctx{
        .src_module = domain.module.get(),
        .dst_module = root_module,
        .src_spawn_table = nullptr,
        .dst_spawn_table = nullptr,
        .token_allocator = nullptr,
        .remap_cloned_coro_tokens = false};

    for (auto *src_def : domain.continuation_definitions) {
        LUISA_ASSERT(src_def != nullptr, "Null child continuation definition.");
        auto *cloned = ctx.get_or_clone_function(src_def);
        LUISA_ASSERT(cloned != nullptr && cloned->definition() != nullptr,
                     "Failed to clone child continuation into root module.");
        if (auto n = src_def->name()) {
            cloned->set_name(luisa::format("{}_d{}", *n, domain.domain_id));
        }
        in_out_continuation_defs.emplace_back(cloned->definition());
    }
}

}// namespace luisa::compute::detail
