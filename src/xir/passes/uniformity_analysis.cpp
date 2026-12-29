#include <luisa/xir/passes/uniformity_analysis.h>

#include <algorithm>
#include <utility>

#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/call_graph.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/function_attrs.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/post_dom_tree.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/undefined.h>

#include "../pointer_containers.h"
#include "helpers.h"

namespace luisa::compute::xir {

namespace uniformity_analysis_detail {

[[nodiscard]] static bool is_fragment(const Function *function) noexcept {
    return function->isa<RasterStageFunction>() &&
           static_cast<const RasterStageFunction *>(function)->stage() == RasterStage::FRAGMENT;
}

[[nodiscard]] static bool uniform_root(const Argument *arg) noexcept {
    if (!arg || !(arg->is_resource() || arg->is_value())) { return false; }
    auto f = arg->parent_function();
    return f && (f->isa<KernelFunction>() || (f->isa<RasterStageFunction>() && f->arguments().front() != arg));
}

// KERNEL_ID denotes PrimitiveID in a fragment shader. Follow callers for
// isolated callable analysis, including shared helpers and recursive cycles.
[[nodiscard]] static bool called_from_fragment(const Function *function) noexcept {
    if (!function->isa<CallableFunction>()) { return is_fragment(function); }
    detail::DensePointerSet<const Function *> seen;
    luisa::vector<const Function *> pending{function};
    while (!pending.empty()) {
        auto *callee = pending.back();
        pending.pop_back();
        if (!seen.emplace(callee).second) { continue; }
        for (auto *use : const_cast<Function *>(callee)->use_list()) {
            auto *user = use->user();
            auto *call = user && user->isa<CallInst>() ? static_cast<CallInst *>(user) : nullptr;
            auto *caller = call ? call->parent_function() : nullptr;
            if (!caller || call->callee() != callee || use != call->operand_use(CallInst::operand_index_callee)) {
                if (!function->parent_module()) { return true; }
                for (auto *root : function->parent_module()->function_list()) {
                    if (is_fragment(root)) { return true; }
                }
                continue;
            }
            if (is_fragment(caller)) { return true; }
            if (caller->isa<CallableFunction>()) { pending.emplace_back(caller); }
        }
    }
    return false;
}

[[nodiscard]] static bool is_uniform_special_register(
    DerivedSpecialRegisterTag tag, bool kernel_id_uniform,
    bool subgroup_scope) noexcept {
    using T = DerivedSpecialRegisterTag;
    switch (tag) {
        case T::BLOCK_ID:
        case T::BLOCK_SIZE:
        case T::DISPATCH_SIZE:
        case T::WARP_SIZE:
        case T::SUBGROUP_COUNT: return true;
        case T::KERNEL_ID: return kernel_id_uniform;
        // SUBGROUP_ID is invariant across all lanes of one subgroup, so it is
        // uniform in the subgroup scope but not across the whole workgroup.
        case T::SUBGROUP_ID: return subgroup_scope;
        // Lane masks vary per lane.
        case T::WARP_LANE_MASK_EQ:
        case T::WARP_LANE_MASK_GE:
        case T::WARP_LANE_MASK_GT:
        case T::WARP_LANE_MASK_LE:
        case T::WARP_LANE_MASK_LT: return false;
        default: return false;
    }
}

[[nodiscard]] static InstructionMemoryInfo memory_info(
    const Instruction *inst) noexcept {
    return get_memory_info(const_cast<Instruction *>(inst));
}

[[nodiscard]] static bool is_texture_sample_query_op(
    ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL:
        case ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
        case ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL:
        case ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
        case ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            return true;
        default: return false;
    }
}

[[nodiscard]] static bool is_uniform_resource_query_op(
    ResourceQueryOp op) noexcept {
    if (is_texture_sample_query_op(op)) { return true; }
    switch (op) {
        case ResourceQueryOp::BUFFER_SIZE:
        case ResourceQueryOp::BYTE_BUFFER_SIZE:
        case ResourceQueryOp::TEXTURE2D_SIZE:
        case ResourceQueryOp::TEXTURE3D_SIZE:
        case ResourceQueryOp::BINDLESS_BUFFER_SIZE:
        case ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL:
        case ResourceQueryOp::BUFFER_DEVICE_ADDRESS:
        case ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS:
        case ResourceQueryOp::ACCEL_SIZE:
        case ResourceQueryOp::LOCAL_DEVICE_ADDRESS:
            return true;
        // Ray-tracing traversal, stateful query constructors and any future
        // opcodes stay conservatively divergent.
        default: return false;
    }
}

[[nodiscard]] static bool is_uniform_resource_read_op(
    ResourceReadOp op) noexcept {
    switch (op) {
        case ResourceReadOp::BUFFER_READ:
        case ResourceReadOp::BYTE_BUFFER_READ:
        case ResourceReadOp::TEXTURE2D_READ:
        case ResourceReadOp::TEXTURE3D_READ:
        case ResourceReadOp::BINDLESS_BUFFER_READ:
        case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
        case ResourceReadOp::BINDLESS_TEXTURE2D_READ:
        case ResourceReadOp::BINDLESS_TEXTURE3D_READ:
        case ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
        case ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
            return true;
        default: return false;
    }
}

[[nodiscard]] static bool is_operand_uniform_thread_group_op(
    ThreadGroupOp op) noexcept {
    return op == ThreadGroupOp::WARP_READ_LANE ||
           op == ThreadGroupOp::WARP_BROADCAST ||
           op == ThreadGroupOp::WARP_BALLOT_FIND_MSB ||
           op == ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT ||
           op == ThreadGroupOp::WARP_MATCH_ANY;
}

[[nodiscard]] static bool is_subgroup_uniform_thread_group_op(
    ThreadGroupOp op) noexcept {
    switch (op) {
        case ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
        case ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
        case ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
        case ThreadGroupOp::WARP_ACTIVE_MAX:
        case ThreadGroupOp::WARP_ACTIVE_MIN:
        case ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case ThreadGroupOp::WARP_ACTIVE_SUM:
        case ThreadGroupOp::WARP_ACTIVE_ALL:
        case ThreadGroupOp::WARP_ACTIVE_ANY:
        case ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
        case ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
            return true;
        // WARP_READ_LANE, WARP_BROADCAST, WARP_BALLOT_FIND_MSB,
        // WARP_BALLOT_BIT_EXTRACT and WARP_MATCH_ANY are handled separately
        // because they additionally require uniform operands. Prefix/clustered/multi-prefix ops,
        // shuffles, quad ops, WARP_ROTATE, WARP_IS_FIRST_ACTIVE_LANE,
        // WARP_INVERSE_BALLOT, raster quad derivatives, reordering and
        // barriers are always per-lane or non-value results.
        default: return false;
    }
}

// Flattens a GEP chain rooted at `expected_base` into its aggregate indices
// (base-to-leaf order). Returns false if the chain is malformed or too deep.
[[nodiscard]] static bool flatten_gep_indices(
    const Value *pointer, const AllocaInst *expected_base,
    luisa::vector<const Value *> &indices) noexcept {
    indices.clear();
    luisa::vector<const GEPInst *> chain;
    const Value *current = pointer;
    while (current != nullptr && current->isa<GEPInst>()) {
        if (chain.size() >= 64u) { return false; }
        auto *gep = static_cast<const GEPInst *>(current);
        chain.emplace_back(gep);
        current = gep->base();
    }
    if (current == nullptr ||
        (expected_base != nullptr &&
         current != static_cast<const Value *>(expected_base))) {
        return false;
    }
    for (auto iter = chain.rbegin(); iter != chain.rend(); ++iter) {
        auto *gep = *iter;
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            auto *index = gep->index(i);
            if (index == nullptr) { return false; }
            indices.emplace_back(index);
        }
    }
    return true;
}

[[nodiscard]] static bool local_pointers_must_alias(
    const AllocaInst *alloca, const Value *a, const Value *b) noexcept {
    if (a == b) { return true; }
    luisa::vector<const Value *> path_a;
    luisa::vector<const Value *> path_b;
    if (!flatten_gep_indices(a, alloca, path_a) ||
        !flatten_gep_indices(b, alloca, path_b)) {
        return false;
    }
    if (path_a.size() != path_b.size()) { return false; }
    for (size_t i = 0u; i < path_a.size(); ++i) {
        if (path_a[i] == path_b[i]) { continue; }
        uint64_t value_a = 0u;
        uint64_t value_b = 0u;
        if (try_decode_constant_nonnegative_integer(path_a[i], value_a) &&
            try_decode_constant_nonnegative_integer(path_b[i], value_b) &&
            value_a == value_b) {
            continue;
        }
        return false;
    }
    return true;
}

// A local alloca load can only be proven uniform when the alloca's address
// never escapes: it may only be used by loads, stores (as the written
// address, never as the stored value), and address GEPs.
[[nodiscard]] static bool local_alloca_does_not_escape(
    const AllocaInst *alloca, const Function *function) noexcept {
    if (alloca == nullptr || function == nullptr ||
        alloca->parent_function() != function || !alloca->is_local()) {
        return false;
    }
    detail::DensePointerSet<const Value *> visited;
    luisa::vector<const Value *> worklist;
    visited.emplace(alloca);
    worklist.emplace_back(alloca);
    while (!worklist.empty()) {
        auto *value = worklist.back();
        worklist.pop_back();
        for (auto *use : const_cast<Value *>(value)->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return false; }
              auto *inst = static_cast<Instruction *>(user);
              if (inst->parent_function() != function) { return false; }
              switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::LOAD: {
                    auto *load = static_cast<LoadInst *>(inst);
                    if (load->operand_count() != 1u ||
                        use != load->operand_use(0u)) {
                        return false;
                    }
                    break;
                }
                case DerivedInstructionTag::STORE: {
                    auto *store = static_cast<StoreInst *>(inst);
                    if (use != store->operand_use(
                                   StoreInst::operand_index_variable)) {
                        return false;
                    }
                    break;
                }
                case DerivedInstructionTag::GEP: {
                    auto *gep = static_cast<GEPInst *>(inst);
                    if (use != gep->operand_use(GEPInst::operand_index_base)) {
                        return false;
                    }
                    if (visited.emplace(gep).second) {
                        worklist.emplace_back(gep);
                    }
                    break;
                }
                default: return false;
            }
        }
    }
    return true;
}

struct ReachingStoreInfo {
    const StoreInst *store{nullptr};
    luisa::vector<const Value *> indices;
};

struct LocalLoadInfo {
    luisa::vector<const Value *> load_indices;
    luisa::vector<ReachingStoreInfo> reaching_stores;
};

// Immutable per-function structural analyses shared by every scope solver and
// every interprocedural iteration. Building this cache once removes repeated
// PostDom/MemorySSA/local-load/resource-read construction from module mode and
// from the WORKGROUP/SUBGROUP dual-scope runs.
struct FunctionUniformityCache {
    const Function *_function{nullptr};
    FunctionDefinition *_definition{nullptr};
    bool _plain_cfg{false};
    bool _module_mode{false};
    luisa::vector<const BasicBlock *> _blocks;
    detail::DensePointerSet<const BasicBlock *> _block_set;
    const BasicBlock *_entry_block{nullptr};
    DomTree _dom_tree;
    PostDomTree _post_dom_tree;
    MemorySSA _memory_ssa;
    detail::DensePointerMap<const Instruction *, LocalLoadInfo> _local_loads;
    detail::DensePointerSet<const Instruction *> _eligible_resource_reads;
    // Plain-CFG worklist dependency tables.
    detail::DensePointerMap<const BasicBlock *,
                            luisa::vector<const BasicBlock *>>
        _control_dependents;
    detail::DensePointerSet<const BasicBlock *> _always_divergent_blocks;
    detail::DensePointerMap<const BasicBlock *,
                            luisa::vector<const Instruction *>>
        _control_dependent_insts;
    detail::DensePointerMap<const Value *,
                            luisa::vector<const Instruction *>>
        _value_dependent_insts;

    void build(const Function *function,
               FunctionDefinition *definition,
               luisa::span<const BasicBlock *const> blocks,
               bool module_mode,
               const FunctionAttrsAnalysis *function_attrs = nullptr) noexcept {
        _function = function;
        _definition = definition;
        _module_mode = module_mode;
        _entry_block = definition == nullptr ? nullptr :
                                                 definition->body_block();
        _blocks.clear();
        _block_set.clear();
        _blocks.reserve(blocks.size());
        _block_set.reserve(blocks.size());
        for (auto *block : blocks) {
            if (block == nullptr || block->parent_function() != function) {
                continue;
            }
            if (_block_set.emplace(block).second) {
                _blocks.emplace_back(block);
            }
        }
        _plain_cfg = definition != nullptr &&
                     !contains_structured_control_flow(definition);
        if (_plain_cfg) {
            detail::DensePointerSet<const BasicBlock *> reachable;
            if (definition->body_block() != nullptr) {
                definition->traverse_basic_blocks(
                    [&](const BasicBlock *block) noexcept {
                        if (block != nullptr) { reachable.emplace(block); }
                    });
            }
            for (auto *block : reachable) {
                if (!_block_set.contains(block)) {
                    _plain_cfg = false;
                    break;
                }
            }
        }
        if (_plain_cfg && _function != nullptr && definition != nullptr) {
            auto *mutable_function = const_cast<Function *>(_function);
            bool needs_post_dom = _module_mode;
            bool needs_memory_ssa = false;
            for (auto *block : _blocks) {
                for (auto *inst : block->instructions()) {
                    switch (inst->derived_instruction_tag()) {
                        case DerivedInstructionTag::PHI:
                        case DerivedInstructionTag::CALL:
                        case DerivedInstructionTag::RESOURCE_READ:
                            needs_post_dom = true;
                            break;
                        case DerivedInstructionTag::THREAD_GROUP: {
                            auto op = static_cast<const ThreadGroupInst *>(inst)->op();
                            if (op != ThreadGroupOp::WARP_BALLOT_FIND_MSB &&
                                op != ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT) {
                                needs_post_dom = true;
                            }
                            break;
                        }
                        case DerivedInstructionTag::RESOURCE_QUERY:
                            if (is_texture_sample_query_op(
                                    static_cast<const ResourceQueryInst *>(inst)->op())) {
                                needs_post_dom = true;
                            }
                            break;
                        case DerivedInstructionTag::LOAD: {
                            needs_post_dom = true;
                            auto *load = static_cast<const LoadInst *>(inst);
                            if (!memory_info(load).is_volatile &&
                                trace_pointer_base_local_alloca_inst(
                                    const_cast<Value *>(load->variable())) != nullptr) {
                                needs_memory_ssa = true;
                            }
                            break;
                        }
                        default: break;
                    }
                }
            }
            if (needs_post_dom) {
                _post_dom_tree = compute_post_dom_tree(
                    mutable_function,
                    PostDomTreeOptions{.account_for_infinite_paths = true,
                                       .ignore_unreachable = false});
            }
            if (needs_memory_ssa) {
                _dom_tree = compute_dom_tree(mutable_function);
                _memory_ssa.build(definition, _dom_tree);
                _precompute_local_loads();
            }
        }
        _precompute_resource_reads(function_attrs);
        if (_plain_cfg) { _build_dependency_tables(); }
    }

    [[nodiscard]] bool _collect_reaching_stores_impl(
        const LoadInst *load, const AllocaInst *alloca,
        const MemoryAccess *initial_state,
        luisa::vector<ReachingStoreInfo> &result) const noexcept {
        if (load == nullptr || alloca == nullptr || initial_state == nullptr) {
            return false;
        }
        detail::DensePointerSet<const MemoryAccess *> visited;
        luisa::vector<const MemoryAccess *> worklist;
        worklist.emplace_back(initial_state);
        auto budget = static_cast<uint32_t>(
            std::min<size_t>(std::max<size_t>(4096u, _blocks.size() * 64u), 65536u));
        while (!worklist.empty()) {
            if (budget-- == 0u) { return false; }
            auto *state = worklist.back();
            worklist.pop_back();
            if (state == nullptr) { return false; }
            if (!visited.emplace(state).second) { continue; }
            switch (state->kind()) {
                case MemoryAccessKind::LIVE_ON_ENTRY:
                    return false;
                case MemoryAccessKind::USE: {
                    auto *previous = state->defining_access();
                    if (previous == nullptr) { return false; }
                    worklist.emplace_back(previous);
                    break;
                }
                case MemoryAccessKind::DEF: {
                    if (state->is_clobber_all()) { return false; }
                    auto *def_inst = state->instruction();
                    if (def_inst == nullptr) { return false; }
                    auto alias = alias_analysis_query(
                        const_cast<Instruction *>(
                            static_cast<const Instruction *>(load)),
                        const_cast<Instruction *>(def_inst));
                    if (alias == AliasResult::NoAlias) {
                        auto *previous = state->defining_access();
                        if (previous == nullptr) { return false; }
                        worklist.emplace_back(previous);
                        break;
                    }
                    if (!def_inst->isa<StoreInst>()) { return false; }
                    auto *store = static_cast<const StoreInst *>(def_inst);
                    if (store->value() == nullptr || store->variable() == nullptr) {
                        return false;
                    }
                    auto *base = trace_pointer_base_value(
                        const_cast<Value *>(store->variable()));
                    if (base != static_cast<const Value *>(alloca)) {
                        return false;
                    }
                    ReachingStoreInfo store_info;
                    store_info.store = store;
                    if (!flatten_gep_indices(store->variable(), alloca,
                                             store_info.indices)) {
                        return false;
                    }
                    bool must_alias = local_pointers_must_alias(
                        alloca, load->variable(), store->variable());
                    result.emplace_back(std::move(store_info));
                    if (!must_alias) {
                        auto *previous = state->defining_access();
                        if (previous == nullptr) { return false; }
                        worklist.emplace_back(previous);
                    }
                    break;
                }
                case MemoryAccessKind::PHI: {
                    if (state->incoming_count() == 0u) { return false; }
                    for (size_t i = 0u; i < state->incoming_count(); ++i) {
                        auto incoming = state->incoming(i);
                        if (incoming.access == nullptr) { return false; }
                        worklist.emplace_back(incoming.access);
                    }
                    break;
                }
                default: return false;
            }
        }
        return true;
    }

    void _precompute_local_loads() noexcept {
        if (!_memory_ssa.is_valid()) { return; }
        // Memoize the (otherwise O(uses)) escape check per AllocaInst.
        detail::DensePointerMap<const AllocaInst *, bool> non_escaping;
        for (auto *block : _blocks) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<LoadInst>()) { continue; }
                auto *load = static_cast<const LoadInst *>(inst);
                if (memory_info(load).is_volatile) { continue; }
                auto *variable = const_cast<Value *>(load->variable());
                auto *alloca = trace_pointer_base_local_alloca_inst(variable);
                if (alloca == nullptr ||
                    alloca->parent_function() != _function) {
                    continue;
                }
                auto escaped_iter = non_escaping.find(alloca);
                if (escaped_iter == non_escaping.end()) {
                    auto ok = local_alloca_does_not_escape(alloca, _function);
                    escaped_iter = non_escaping.emplace(alloca, ok).first;
                }
                if (!escaped_iter->second) { continue; }
                LocalLoadInfo info;
                if (!flatten_gep_indices(load->variable(), alloca,
                                         info.load_indices)) {
                    continue;
                }
                auto *access =
                    _memory_ssa.get_access(load, MemoryPartition::LOCAL);
                if (access == nullptr ||
                    access->kind() != MemoryAccessKind::USE ||
                    access->defining_access() == nullptr) {
                    continue;
                }
                if (!_collect_reaching_stores_impl(
                        load, alloca, access->defining_access(),
                        info.reaching_stores)) {
                    continue;
                }
                if (info.reaching_stores.empty()) { continue; }
                _local_loads.emplace(load, std::move(info));
            }
        }
    }

    void _precompute_resource_reads(
        const FunctionAttrsAnalysis *function_attrs) noexcept {
        if (_definition == nullptr || _function == nullptr) { return; }
        if (_module_mode && _function->isa<CallableFunction>()) { return; }
        luisa::vector<const BasicBlock *> scan_blocks;
        if (_plain_cfg) {
            scan_blocks = _blocks;
        } else {
            for (auto *block : _definition->basic_blocks()) {
                if (block != nullptr &&
                    block->parent_function() == _function) {
                    scan_blocks.emplace_back(block);
                }
            }
        }
        // Single O(N) write summary replacing per-read O(N) rescans.
        detail::DensePointerSet<const Value *> written_resources;
        written_resources.reserve(8u);
        auto has_unknown_global_write = false;
        for (auto *block : scan_blocks) {
            if (block == nullptr) { continue; }
            for (auto *inst : block->instructions()) {
                switch (inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::RESOURCE_WRITE: {
                        auto *write = static_cast<const ResourceWriteInst *>(inst);
                        if (write->op() == ResourceWriteOp::DEVICE_ADDRESS_WRITE ||
                            is_bindless_resource_op(write->op()) ||
                            write->operand_count() == 0u ||
                            write->operand(0u) == nullptr) {
                            has_unknown_global_write = true;
                            break;
                        }
                        written_resources.emplace(write->operand(0u));
                        break;
                    }
                    case DerivedInstructionTag::ATOMIC: {
                        auto *atomic = static_cast<const AtomicInst *>(inst);
                        auto *base = trace_pointer_base_value(
                            const_cast<Value *>(atomic->base()));
                        if (base == nullptr) {
                            has_unknown_global_write = true;
                            break;
                        }
                        if (base->isa<AllocaInst>()) {
                            auto *alloca = static_cast<const AllocaInst *>(base);
                            if (!alloca->is_local() && !alloca->is_shared()) {
                                has_unknown_global_write = true;
                            }
                        } else if (base->isa<Argument>() &&
                                   base->type() != nullptr &&
                                   base->type()->is_resource()) {
                            written_resources.emplace(base);
                        } else {
                            has_unknown_global_write = true;
                        }
                        break;
                    }
                    case DerivedInstructionTag::CALL: {
                        // Calls may write global/bindless/device-address memory
                        // without taking the resource as an explicit operand,
                        // unless interprocedural FunctionAttrsAnalysis proves
                        // the callee never writes memory.
                        auto *call = static_cast<const CallInst *>(inst);
                        auto *callee = call->callee();
                        auto callee_is_readonly = false;
                        if (function_attrs != nullptr && callee != nullptr) {
                            if (auto *fx = function_attrs->get(callee);
                                fx != nullptr &&
                                (fx->is_pure() || fx->is_readonly())) {
                                callee_is_readonly = true;
                            }
                        }
                        if (!callee_is_readonly) {
                            has_unknown_global_write = true;
                        }
                        break;
                    }
                    default: break;
                }
            }
        }
        if (has_unknown_global_write) { return; }
        for (auto *block : _blocks) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<ResourceReadInst>()) { continue; }
                auto *read = static_cast<const ResourceReadInst *>(inst);
                if (!is_uniform_resource_read_op(read->op()) ||
                    memory_info(read).is_volatile) {
                    continue;
                }
                if (read->operand_count() == 0u) { continue; }
                auto *resource = read->operand(0u);
                if (resource == nullptr ||
                    written_resources.contains(resource)) {
                    continue;
                }
                _eligible_resource_reads.emplace(read);
            }
        }
    }

    void _build_dependency_tables() noexcept {
        _control_dependents.clear();
        _always_divergent_blocks.clear();
        _control_dependent_insts.clear();
        _value_dependent_insts.clear();
        for (auto *block : _blocks) {
            auto *node = _post_dom_tree.node_or_null(
                const_cast<BasicBlock *>(block));
            auto always_divergent = node == nullptr;
            if (node != nullptr) {
                for (auto *frontier : node->frontiers()) {
                    auto *frontier_block =
                        frontier == nullptr ? nullptr : frontier->block();
                    if (frontier_block == nullptr ||
                        !_block_set.contains(frontier_block)) {
                        always_divergent = true;
                        break;
                    }
                    _control_dependents[frontier_block].emplace_back(block);
                }
            }
            if (always_divergent) { _always_divergent_blocks.emplace(block); }
        }
        auto add_control_dep = [&](const BasicBlock *block,
                                   const Instruction *inst) noexcept {
            if (block != nullptr && inst != nullptr) {
                _control_dependent_insts[block].emplace_back(inst);
            }
        };
        auto add_value_dep = [&](const Value *value,
                                 const Instruction *inst) noexcept {
            if (value != nullptr && inst != nullptr) {
                _value_dependent_insts[value].emplace_back(inst);
            }
        };
        for (auto *block : _blocks) {
            for (auto *inst : block->instructions()) {
                switch (inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::PHI: {
                        auto *phi = static_cast<const PhiInst *>(inst);
                        add_control_dep(block, inst);
                        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                            add_control_dep(phi->incoming(i).block, inst);
                        }
                        break;
                    }
                    case DerivedInstructionTag::LOAD: {
                        add_control_dep(block, inst);
                        auto iter = _local_loads.find(inst);
                        if (iter != _local_loads.end()) {
                            for (auto *index : iter->second.load_indices) {
                                add_value_dep(index, inst);
                            }
                            for (auto &&store_info : iter->second.reaching_stores) {
                                if (store_info.store == nullptr) { continue; }
                                add_control_dep(store_info.store->parent_block(), inst);
                                add_value_dep(store_info.store->value(), inst);
                                for (auto *index : store_info.indices) {
                                    add_value_dep(index, inst);
                                }
                            }
                        }
                        break;
                    }
                    case DerivedInstructionTag::RESOURCE_READ:
                        add_control_dep(block, inst);
                        break;
                    case DerivedInstructionTag::RESOURCE_QUERY: {
                        auto *query = static_cast<const ResourceQueryInst *>(inst);
                        if (is_texture_sample_query_op(query->op())) {
                            add_control_dep(block, inst);
                        }
                        break;
                    }
                    case DerivedInstructionTag::CALL:
                        add_control_dep(block, inst);
                        break;
                    case DerivedInstructionTag::THREAD_GROUP: {
                        auto *group = static_cast<const ThreadGroupInst *>(inst);
                        auto op = group->op();
                        if (op != ThreadGroupOp::WARP_BALLOT_FIND_MSB &&
                            op != ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT) {
                            add_control_dep(block, inst);
                        }
                        break;
                    }
                    default: break;
                }
            }
        }
    }
};

// Sound dual-scope uniformity engine for a single function.
//
// The engine starts every whitelisted instruction as uniform and monotonically
// propagates divergence until fixed point (greatest fixed point inside the
// locally-sound whitelist). Control divergence is updated incrementally in
// plain CFG mode, so loop-carried PHIs with uniform trips converge to uniform
// while any divergent branch, PHI or unsupported operation propagates
// divergence.
class UniformityEngine {

private:
    const FunctionUniformityCache &_cache;
    const Function *_function{nullptr};
    FunctionDefinition *_definition{nullptr};
    UniformityScope _scope{UniformityScope::WORKGROUP};
    bool _plain_cfg{false};
    bool _module_mode{false};
    bool _kernel_id_uniform;

    const luisa::vector<const BasicBlock *> &_blocks;
    const detail::DensePointerSet<const BasicBlock *> &_block_set;
    const BasicBlock *_entry_block{nullptr};

    const detail::DensePointerMap<const Argument *, bool> *_argument_seeds{nullptr};
    const detail::DensePointerMap<const Function *, bool> *_callee_return_uniform{nullptr};

    detail::DensePointerSet<const Instruction *> _uniform_values;
    detail::DensePointerSet<const BasicBlock *> _control_divergent;

    // Shared structural analyses owned by the function cache.
    const DomTree &_dom_tree;
    const PostDomTree &_post_dom_tree;
    const MemorySSA &_memory_ssa;
    const detail::DensePointerMap<const Instruction *, LocalLoadInfo> &_local_loads;
    const detail::DensePointerSet<const Instruction *> &_eligible_resource_reads;

public:
    UniformityEngine(const FunctionUniformityCache &cache,
                     UniformityScope scope,
                     const detail::DensePointerMap<const Argument *, bool> *argument_seeds,
                     const detail::DensePointerMap<const Function *, bool> *callee_return_uniform,
                     bool module_mode, bool kernel_id_uniform) noexcept
        : _cache{cache}, _function{cache._function},
          _definition{cache._definition}, _scope{scope},
          _plain_cfg{cache._plain_cfg}, _module_mode{module_mode}, _kernel_id_uniform{kernel_id_uniform},
          _blocks{cache._blocks}, _block_set{cache._block_set},
          _entry_block{cache._entry_block}, _argument_seeds{argument_seeds},
          _callee_return_uniform{callee_return_uniform},
          _dom_tree{cache._dom_tree}, _post_dom_tree{cache._post_dom_tree},
          _memory_ssa{cache._memory_ssa}, _local_loads{cache._local_loads},
          _eligible_resource_reads{cache._eligible_resource_reads} {}

    void run() noexcept {
        luisa::vector<const Instruction *> pending;
        detail::DensePointerSet<const Instruction *> queued;
        auto enqueue_inst = [&](const Instruction *inst) noexcept {
            if (inst == nullptr || !_uniform_values.contains(inst)) { return; }
            if (queued.emplace(inst).second) { pending.emplace_back(inst); }
        };
        for (auto *block : _blocks) {
            for (auto *inst : block->instructions()) {
                if (is_candidate(inst) &&
                    _uniform_values.emplace(inst).second) {
                    enqueue_inst(inst);
                }
            }
        }
        if (!_plain_cfg) {
            _control_divergent = _compute_control_divergent();
            auto budget = _uniform_values.size() + _blocks.size() + 8u;
            for (size_t iteration = 0u;; ++iteration) {
                bool changed = false;
                while (!pending.empty()) {
                    auto *inst = pending.back();
                    pending.pop_back();
                    queued.erase(inst);
                    if (!_uniform_values.contains(inst)) { continue; }
                    if (!_evaluate(inst)) {
                        _uniform_values.erase(inst);
                        changed = true;
                        for (auto *use : inst->use_list()) {
                            auto *user = use == nullptr ? nullptr : use->user();
                            if (user != nullptr && user->isa<Instruction>()) {
                                enqueue_inst(static_cast<const Instruction *>(user));
                            }
                        }
                    }
                }
                auto next_divergent = _compute_control_divergent();
                if (!sets_equal(next_divergent, _control_divergent)) {
                    _control_divergent = std::move(next_divergent);
                    changed = true;
                    // Control divergence changed; re-evaluate every remaining
                    // candidate conservatively in the structured fallback.
                    for (auto *block : _blocks) {
                        for (auto *inst : block->instructions()) {
                            enqueue_inst(inst);
                        }
                    }
                }
                if (!changed) { break; }
                if (iteration >= budget) {
                    // Defense in depth: the propagation lattice is monotone and
                    // bounded, so this should never trigger. Fail closed.
                    _uniform_values.clear();
                    _control_divergent = _compute_control_divergent();
                    break;
                }
            }
            return;
        }

        // Plain CFG: propagate divergence monotonically from initially
        // uniform candidates. Blocks only become control-divergent, and
        // candidates only leave the uniform set, so each fact changes at most
        // once and dependency tables let us avoid full-function rescans.
        luisa::vector<const BasicBlock *> divergent_worklist;
        auto mark_block_divergent = [&](const BasicBlock *block) noexcept {
            if (block == nullptr || !_block_set.contains(block)) { return; }
            if (_control_divergent.emplace(block).second) {
                divergent_worklist.emplace_back(block);
            }
        };
        for (auto *block : _blocks) {
            if (_cache._always_divergent_blocks.contains(block) ||
                _block_branch_is_divergent(block)) {
                mark_block_divergent(block);
            }
        }
        auto drain_divergent_blocks = [&]() noexcept {
            while (!divergent_worklist.empty()) {
                auto *controller = divergent_worklist.back();
                divergent_worklist.pop_back();
                auto dep_iter = _cache._control_dependents.find(controller);
                if (dep_iter != _cache._control_dependents.end()) {
                    for (auto *dependent : dep_iter->second) {
                        mark_block_divergent(dependent);
                    }
                }
                auto inst_iter =
                    _cache._control_dependent_insts.find(controller);
                if (inst_iter != _cache._control_dependent_insts.end()) {
                    for (auto *dependent : inst_iter->second) {
                        enqueue_inst(dependent);
                    }
                }
            }
        };
        drain_divergent_blocks();
        while (!pending.empty()) {
            auto *inst = pending.back();
            pending.pop_back();
            queued.erase(inst);
            if (!_uniform_values.contains(inst)) { continue; }
            if (_evaluate(inst)) { continue; }
            _uniform_values.erase(inst);
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) { continue; }
                auto *user_inst = static_cast<const Instruction *>(user);
                enqueue_inst(user_inst);
                switch (user_inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::CONDITIONAL_BRANCH:
                    case DerivedInstructionTag::INDEXED_BRANCH:
                        mark_block_divergent(user_inst->parent_block());
                        break;
                    default: break;
                }
            }
            auto value_iter = _cache._value_dependent_insts.find(inst);
            if (value_iter != _cache._value_dependent_insts.end()) {
                for (auto *dependent : value_iter->second) {
                    enqueue_inst(dependent);
                }
            }
            drain_divergent_blocks();
        }
    }

    [[nodiscard]] bool is_uniform_value(const Value *value) const noexcept {
        if (value == nullptr) { return false; }
        switch (value->derived_value_tag()) {
            case DerivedValueTag::CONSTANT: return true;
            case DerivedValueTag::SPECIAL_REGISTER: {
                auto *reg = static_cast<const SpecialRegister *>(value);
                return is_uniform_special_register(
                    reg->derived_special_register_tag(), _kernel_id_uniform,
                    _scope == UniformityScope::SUBGROUP);
            }
            case DerivedValueTag::ARGUMENT: {
                auto *arg = static_cast<const Argument *>(value);
                if (arg->parent_function() != _function) { return false; }
                if (!arg->is_value() && !arg->is_resource()) { return false; }
                if (uniform_root(arg)) {
                    return true;
                }
                if (_argument_seeds != nullptr) {
                    auto iter = _argument_seeds->find(arg);
                    return iter != _argument_seeds->end() && iter->second;
                }
                return false;
            }
            case DerivedValueTag::INSTRUCTION:
                return _uniform_values.contains(
                    static_cast<const Instruction *>(value));
            default: return false;
        }
    }

    [[nodiscard]] bool is_block_control_divergent(
        const BasicBlock *block) const noexcept {
        if (block == nullptr || !_block_set.contains(block)) { return true; }
        return _control_divergent.contains(block);
    }

    [[nodiscard]] const detail::DensePointerSet<const Instruction *> &
    uniform_values() const noexcept { return _uniform_values; }

private:
    [[nodiscard]] static bool sets_equal(
        const detail::DensePointerSet<const BasicBlock *> &a,
        const detail::DensePointerSet<const BasicBlock *> &b) noexcept {
        if (a.size() != b.size()) { return false; }
        for (auto *block : a) {
            if (!b.contains(block)) { return false; }
        }
        return true;
    }

    [[nodiscard]] bool all_operands_uniform(
        const Instruction *inst) const noexcept {
        for (size_t i = 0u, n = inst->operand_count(); i < n; ++i) {
            auto *operand = inst->operand(i);
            if (operand == nullptr || !is_uniform_value(operand)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool is_candidate(const Instruction *inst) const noexcept {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP:
                return memory_info(inst).is_pure();
            case DerivedInstructionTag::ALLOCA:
                return static_cast<const AllocaInst *>(inst)->is_shared();
            case DerivedInstructionTag::PHI:
                return _plain_cfg;
            case DerivedInstructionTag::LOAD:
                return _plain_cfg && _local_loads.contains(inst);
            case DerivedInstructionTag::RESOURCE_READ:
                return _eligible_resource_reads.contains(inst);
            case DerivedInstructionTag::RESOURCE_QUERY: {
                auto *query = static_cast<const ResourceQueryInst *>(inst);
                return is_uniform_resource_query_op(query->op());
            }
            case DerivedInstructionTag::THREAD_GROUP: {
                if (_scope != UniformityScope::SUBGROUP) { return false; }
                auto *group = static_cast<const ThreadGroupInst *>(inst);
                return is_operand_uniform_thread_group_op(group->op()) ||
                       is_subgroup_uniform_thread_group_op(group->op());
            }
            case DerivedInstructionTag::CALL: {
                if (!_module_mode || inst->type() == nullptr) { return false; }
                auto *call = static_cast<const CallInst *>(inst);
                auto *callee = call->callee();
                return callee != nullptr && callee->isa<CallableFunction>();
            }
            default: return false;
        }
    }

    [[nodiscard]] bool _block_branch_is_divergent(
        const BasicBlock *block) const noexcept {
        if (block == nullptr || !_block_set.contains(block) ||
            !block->is_terminated()) {
            return true;
        }
        auto *term = block->terminator();
        switch (term->derived_instruction_tag()) {
            case DerivedInstructionTag::CONDITIONAL_BRANCH: {
                auto *branch =
                    static_cast<const ConditionalBranchInst *>(term);
                auto *condition = branch->condition();
                return condition == nullptr || !is_uniform_value(condition);
            }
            case DerivedInstructionTag::INDEXED_BRANCH: {
                auto *branch = static_cast<const IndexedBranchInst *>(term);
                auto *value = branch->value();
                return value == nullptr || !is_uniform_value(value);
            }
            case DerivedInstructionTag::BRANCH:
            case DerivedInstructionTag::RETURN:
            case DerivedInstructionTag::UNREACHABLE: return false;
            default:
                // Raster discard, coroutine suspension and any future control
                // terminator are conservatively treated as divergent.
                return true;
        }
    }

    [[nodiscard]] bool _structured_has_divergent_control() const noexcept {
        if (_definition == nullptr) { return false; }
        // Inspect every owned block: structured role blocks (loop bodies,
        // if arms, switch cases) are not always reachable through raw operand
        // successors, and an explicit block span may omit some of them.
        for (auto *block : _definition->basic_blocks()) {
            if (block == nullptr ||
                block->parent_function() != _function) {
                continue;
            }
            if (!block->is_terminated()) { return true; }
            auto *term = block->terminator();
            switch (term->derived_instruction_tag()) {
                case DerivedInstructionTag::IF: {
                    auto *if_inst = static_cast<const IfInst *>(term);
                    auto *condition = if_inst->condition();
                    if (condition == nullptr ||
                        !is_uniform_value(condition)) {
                        return true;
                    }
                    break;
                }
                case DerivedInstructionTag::SWITCH: {
                    auto *switch_inst = static_cast<const SwitchInst *>(term);
                    auto *value = switch_inst->value();
                    if (value == nullptr || !is_uniform_value(value)) {
                        return true;
                    }
                    break;
                }
                case DerivedInstructionTag::CONDITIONAL_BRANCH: {
                    auto *branch =
                        static_cast<const ConditionalBranchInst *>(term);
                    auto *condition = branch->condition();
                    if (condition == nullptr ||
                        !is_uniform_value(condition)) {
                        return true;
                    }
                    break;
                }
                case DerivedInstructionTag::INDEXED_BRANCH: {
                    auto *branch =
                        static_cast<const IndexedBranchInst *>(term);
                    auto *value = branch->value();
                    if (value == nullptr || !is_uniform_value(value)) {
                        return true;
                    }
                    break;
                }
                default: break;
            }
            for (auto *inst : block->instructions()) {
                switch (inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::RAY_QUERY_LOOP:
                    case DerivedInstructionTag::RAY_QUERY_DISPATCH:
                    case DerivedInstructionTag::RAY_QUERY_PIPELINE:
                    case DerivedInstructionTag::RASTER_DISCARD:
                    case DerivedInstructionTag::AWAIT:
                    case DerivedInstructionTag::ASYNC:
                    case DerivedInstructionTag::SPAWN:
                    case DerivedInstructionTag::JOIN:
                    case DerivedInstructionTag::CORO_SUSPEND:
                    case DerivedInstructionTag::CORO_RESUME:
                    case DerivedInstructionTag::CORO_TERMINATE:
                        return true;
                    default: break;
                }
            }
        }
        return false;
    }

    [[nodiscard]] detail::DensePointerSet<const BasicBlock *>
    _compute_control_divergent() const noexcept {
        detail::DensePointerSet<const BasicBlock *> divergent;
        if (_plain_cfg) {
            luisa::vector<const BasicBlock *> worklist;
            detail::DensePointerMap<const BasicBlock *,
                                    luisa::vector<const BasicBlock *>>
                dependents;
            for (auto *block : _blocks) {
                auto *node = _post_dom_tree.node_or_null(
                    const_cast<BasicBlock *>(block));
                if (node == nullptr) {
                    if (divergent.emplace(block).second) {
                        worklist.emplace_back(block);
                    }
                    continue;
                }
                for (auto *frontier : node->frontiers()) {
                    if (frontier == nullptr || frontier->block() == nullptr ||
                        !_block_set.contains(frontier->block())) {
                        if (divergent.emplace(block).second) {
                            worklist.emplace_back(block);
                        }
                        break;
                    }
                    dependents[frontier->block()].emplace_back(block);
                }
            }
            for (auto *block : _blocks) {
                if (_block_branch_is_divergent(block)) {
                    if (divergent.emplace(block).second) {
                        worklist.emplace_back(block);
                    }
                }
            }
            while (!worklist.empty()) {
                auto *controller = worklist.back();
                worklist.pop_back();
                auto iter = dependents.find(controller);
                if (iter == dependents.end()) { continue; }
                for (auto *dependent : iter->second) {
                    if (divergent.emplace(dependent).second) {
                        worklist.emplace_back(dependent);
                    }
                }
            }
            return divergent;
        }
        // Structured CFG fallback: a divergent structured branch makes every
        // non-entry block conservatively control-divergent (entry executes for
        // every invocation when the function is entered under uniform control).
        if (_structured_has_divergent_control()) {
            for (auto *block : _blocks) {
                if (block != _entry_block) { divergent.emplace(block); }
            }
        }
        return divergent;
    }

    [[nodiscard]] bool _evaluate(const Instruction *inst) noexcept {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP: {
                if (!memory_info(inst).is_pure()) { return false; }
                for (size_t i = 0u, n = inst->operand_count(); i < n; ++i) {
                    auto *operand = inst->operand(i);
                    if (operand == nullptr ||
                        operand->isa<BasicBlock>() ||
                        operand->isa<Function>() ||
                        !is_uniform_value(operand)) {
                        return false;
                    }
                }
                return true;
            }
            case DerivedInstructionTag::ALLOCA:
                return static_cast<const AllocaInst *>(inst)->is_shared();
            case DerivedInstructionTag::PHI:
                return _evaluate_phi(static_cast<const PhiInst *>(inst));
            case DerivedInstructionTag::LOAD:
                return _evaluate_load(static_cast<const LoadInst *>(inst));
            case DerivedInstructionTag::RESOURCE_READ: {
                if (!_eligible_resource_reads.contains(inst)) { return false; }
                if (is_block_control_divergent(inst->parent_block())) {
                    return false;
                }
                return all_operands_uniform(inst);
            }
            case DerivedInstructionTag::RESOURCE_QUERY: {
                auto *query = static_cast<const ResourceQueryInst *>(inst);
                auto op = query->op();
                if (!is_uniform_resource_query_op(op)) { return false; }
                if (is_texture_sample_query_op(op) &&
                    is_block_control_divergent(inst->parent_block())) {
                    return false;
                }
                return all_operands_uniform(inst);
            }
            case DerivedInstructionTag::THREAD_GROUP: {
                if (_scope != UniformityScope::SUBGROUP) { return false; }
                auto *group = static_cast<const ThreadGroupInst *>(inst);
                auto op = group->op();
                // Pure ballot-mask helpers depend solely on their explicit operands
                // (not the active mask), so control divergence does not affect them.
                if (op == ThreadGroupOp::WARP_BALLOT_FIND_MSB) {
                    return group->operand_count() == 1u &&
                           all_operands_uniform(inst);
                }
                if (op == ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT) {
                    return group->operand_count() == 2u &&
                           all_operands_uniform(inst);
                }
                // Active-mask-dependent subgroup ops can produce different results
                // across divergent control-flow cohorts (or read an inactive lane).
                if (is_block_control_divergent(inst->parent_block())) {
                    return false;
                }
                if (op == ThreadGroupOp::WARP_READ_LANE ||
                    op == ThreadGroupOp::WARP_BROADCAST) {
                    if (group->operand_count() != 2u) { return false; }
                    auto *lane = group->operand(1u);
                    return lane != nullptr && is_uniform_value(lane);
                }
                if (op == ThreadGroupOp::WARP_MATCH_ANY) {
                    return group->operand_count() == 1u &&
                           all_operands_uniform(inst);
                }
                return is_subgroup_uniform_thread_group_op(op);
            }
            case DerivedInstructionTag::CALL: {
                if (!_module_mode) { return false; }
                auto *call = static_cast<const CallInst *>(inst);
                if (inst->type() == nullptr) { return false; }
                auto *callee = call->callee();
                if (callee == nullptr || !callee->isa<CallableFunction>()) {
                    return false;
                }
                if (_callee_return_uniform == nullptr) { return false; }
                auto iter = _callee_return_uniform->find(callee);
                if (iter == _callee_return_uniform->end() || !iter->second) {
                    return false;
                }
                return !is_block_control_divergent(call->parent_block());
            }
            default: return false;
        }
    }

    [[nodiscard]] bool _evaluate_phi(const PhiInst *phi) const noexcept {
        if (!_plain_cfg) { return false; }
        if (phi->incoming_count() == 0u) { return false; }
        if (is_block_control_divergent(phi->parent_block())) { return false; }
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.value == nullptr || incoming.block == nullptr) {
                return false;
            }
            if (!is_uniform_value(incoming.value)) { return false; }
            if (is_block_control_divergent(incoming.block)) { return false; }
        }
        return true;
    }

    [[nodiscard]] bool _evaluate_load(const LoadInst *load) const noexcept {
        if (!_plain_cfg) { return false; }
        auto iter = _local_loads.find(load);
        if (iter == _local_loads.end()) { return false; }
        if (is_block_control_divergent(load->parent_block())) { return false; }
        const auto &info = iter->second;
        for (auto *index : info.load_indices) {
            if (!is_uniform_value(index)) { return false; }
        }
        for (const auto &store_info : info.reaching_stores) {
            auto *store = store_info.store;
            if (store == nullptr || store->value() == nullptr) { return false; }
            if (!is_uniform_value(store->value())) { return false; }
            if (is_block_control_divergent(store->parent_block())) {
                return false;
            }
            for (auto *index : store_info.indices) {
                if (!is_uniform_value(index)) { return false; }
            }
        }
        return true;
    }
};

}// namespace uniformity_analysis_detail

void UniformityAnalysis::clear() noexcept {
    _workgroup_uniform.clear();
    _subgroup_uniform.clear();
    _function = nullptr;
    _kernel_id_uniform = true;
    _kernel_id_by_function.clear();
}

void UniformityAnalysis::analyze(const Function *function) noexcept {
    luisa::vector<const BasicBlock *> blocks;
    if (function != nullptr) {
        auto *definition = const_cast<Function *>(function)->definition();
        if (definition != nullptr) {
            if (contains_structured_control_flow(definition)) {
                for (auto *block : definition->basic_blocks()) {
                    if (block != nullptr &&
                        block->parent_function() == function) {
                        blocks.emplace_back(block);
                    }
                }
            } else if (definition->body_block() != nullptr) {
                definition->traverse_basic_blocks(
                    [&](const BasicBlock *block) noexcept {
                        if (block != nullptr &&
                            block->parent_function() == function) {
                            blocks.emplace_back(block);
                        }
                    });
            }
        }
    }
    analyze(function, luisa::span<const BasicBlock *const>{
                          blocks.data(), blocks.size()});
}

void UniformityAnalysis::analyze(
    const Function *function,
    luisa::span<const BasicBlock *const> blocks) noexcept {
    clear();
    _function = function;
    if (function == nullptr) { return; }
    auto *definition = const_cast<Function *>(function)->definition();
    if (definition == nullptr) { return; }

    _kernel_id_uniform = !uniformity_analysis_detail::called_from_fragment(function);
    uniformity_analysis_detail::FunctionUniformityCache cache;
    cache.build(function, definition, blocks, false);

    auto run_scope = [&](UniformityScope scope,
                         luisa::unordered_map<const Value *, bool> &map) noexcept {
        uniformity_analysis_detail::UniformityEngine engine{
            cache, scope, nullptr, nullptr, false, _kernel_id_uniform};
        engine.run();
        if (function->isa<KernelFunction>() || function->isa<RasterStageFunction>()) {
            for (auto *argument : function->arguments()) {
                if (uniformity_analysis_detail::uniform_root(argument)) {
                    map.emplace(static_cast<const Value *>(argument), true);
                }
            }
        }
        for (auto *inst : engine.uniform_values()) {
            map.emplace(static_cast<const Value *>(inst), true);
        }
    };
    run_scope(UniformityScope::WORKGROUP, _workgroup_uniform);
    run_scope(UniformityScope::SUBGROUP, _subgroup_uniform);
}

void UniformityAnalysis::analyze_module(const Module *module) noexcept {
    clear();
    if (module == nullptr) { return; }

    struct FunctionInfo {
        const Function *function{nullptr};
        FunctionDefinition *definition{nullptr};
        bool is_entry_root{false};
        bool is_callable{false};
        bool address_taken{false};
        bool reachable_from_entry{false};
        bool reachable_from_fragment{false};
        luisa::vector<const Argument *> arguments;
        luisa::vector<const BasicBlock *> blocks;
    };

    luisa::vector<FunctionInfo> infos;
    detail::DensePointerMap<const Function *, size_t> index_of;
    for (auto *raw : module->function_list()) {
        if (raw == nullptr) { continue; }
        const Function *function = raw;
        FunctionInfo info;
        info.function = function;
        info.definition = const_cast<Function *>(function)->definition();
        info.is_entry_root = function->isa<KernelFunction>() ||
                             function->isa<RasterStageFunction>();
        info.is_callable = function->isa<CallableFunction>();
        for (auto *argument : function->arguments()) {
            if (argument != nullptr) {
                info.arguments.emplace_back(argument);
            }
        }
        if (info.definition != nullptr) {
            if (contains_structured_control_flow(info.definition)) {
                for (auto *block : info.definition->basic_blocks()) {
                    if (block != nullptr &&
                        block->parent_function() == function) {
                        info.blocks.emplace_back(block);
                    }
                }
            } else if (info.definition->body_block() != nullptr) {
                info.definition->traverse_basic_blocks(
                    [&](const BasicBlock *block) noexcept {
                        if (block != nullptr) {
                            info.blocks.emplace_back(block);
                        }
                    });
            }
        }
        index_of.emplace(function, infos.size());
        infos.emplace_back(std::move(info));
    }

    auto *mutable_module = const_cast<Module *>(module);
    auto call_graph = compute_call_graph(mutable_module);
    detail::DensePointerMap<const Function *, luisa::vector<CallInst *>> call_sites;
    detail::DensePointerMap<const Function *, luisa::vector<const Function *>> callees;
    for (auto &info : infos) {
        if (info.definition == nullptr) { continue; }
        for (auto *edge : call_graph.call_edges(info.definition)) {
            if (edge == nullptr) { continue; }
            auto *callee = edge->callee();
            if (callee == nullptr) { continue; }
            call_sites[callee].emplace_back(edge);
            callees[info.function].emplace_back(callee);
        }
    }

    // A CallableFunction is only summarized when every use of it is a normal
    // CallInst callee edge inside this module.
    for (auto &info : infos) {
        if (!info.is_callable || info.function == nullptr) { continue; }
        for (auto *use : const_cast<Function *>(info.function)->use_list()) {
            if (use == nullptr) {
                info.address_taken = true;
                break;
            }
            auto *user = use->user();
            if (user == nullptr || !user->isa<CallInst>()) {
                info.address_taken = true;
                break;
            }
            auto *call = static_cast<CallInst *>(user);
            if (call->callee() != info.function ||
                use != call->operand_use(CallInst::operand_index_callee)) {
                info.address_taken = true;
                break;
            }
            auto *caller = call->parent_function();
            if (caller == nullptr || !index_of.contains(caller)) {
                info.address_taken = true;
                break;
            }
        }
    }

    // Reachability from entry roots (kernels / raster stages).
    luisa::vector<const Function *> reach_queue;
    for (auto &info : infos) {
        if (info.is_entry_root && info.definition != nullptr) {
            info.reachable_from_entry = true;
            info.reachable_from_fragment = uniformity_analysis_detail::is_fragment(info.function);
            if (info.reachable_from_fragment) { _kernel_id_uniform = false; }
            reach_queue.emplace_back(info.function);
        }
    }
    if (!_kernel_id_uniform) {
        for (auto &info : infos) {
            if (info.address_taken && !info.reachable_from_fragment) {
                info.reachable_from_fragment = true;
                reach_queue.emplace_back(info.function);
            }
        }
    }
    while (!reach_queue.empty()) {
        auto *caller = reach_queue.back();
        reach_queue.pop_back();
        auto from_entry = infos[index_of.find(caller)->second].reachable_from_entry;
        auto fragment = infos[index_of.find(caller)->second].reachable_from_fragment;
        auto iter = callees.find(caller);
        if (iter == callees.end()) { continue; }
        for (auto *callee : iter->second) {
            auto idx_iter = index_of.find(callee);
            if (idx_iter == index_of.end()) { continue; }
            auto &callee_info = infos[idx_iter->second];
            if ((from_entry && !callee_info.reachable_from_entry) || (fragment && !callee_info.reachable_from_fragment)) {
                callee_info.reachable_from_fragment |= fragment;
                callee_info.reachable_from_entry |= from_entry;
                reach_queue.emplace_back(callee);
            }
        }
    }

    struct FunctionSummary {
        detail::DensePointerMap<const Argument *, bool> arg_uniform[2]{};
        bool return_uniform[2]{false, false};
    };
    detail::DensePointerMap<const Function *, FunctionSummary> summaries;
    size_t summary_lattice_height = 0u;
    for (auto &info : infos) {
        if (!info.is_callable) { continue; }
        summaries.emplace(info.function, FunctionSummary{});
        summary_lattice_height += info.arguments.size() + 1u;
    }
    size_t max_iterations = summary_lattice_height + 2u;

    // Structural analyses are function-local and immutable across scopes and
    // interprocedural summary iterations; build them once. In module mode we
    // also consult FunctionAttrsAnalysis (when calls exist) so calls to
    // provably pure/readonly callables do not needlessly clobber uniform
    // resource reads.
    FunctionAttrsAnalysis function_attrs;
    const FunctionAttrsAnalysis *function_attrs_ptr = nullptr;
    if (module_has_any_call(module)) {
        function_attrs.analyze(module);
        function_attrs_ptr = &function_attrs;
    }
    luisa::vector<luisa::unique_ptr<uniformity_analysis_detail::FunctionUniformityCache>>
        caches(infos.size());
    for (size_t i = 0u; i < infos.size(); ++i) {
        auto &info = infos[i];
        if (info.definition == nullptr) { continue; }
        caches[i] =
            luisa::make_unique<uniformity_analysis_detail::FunctionUniformityCache>();
        caches[i]->build(info.function, info.definition, info.blocks, true,
                         function_attrs_ptr);
    }

    for (auto &info : infos) {
        _kernel_id_by_function.emplace(info.function, !info.reachable_from_fragment);
    }
    auto run_scope = [&](size_t scope_index, UniformityScope scope,
                         luisa::unordered_map<const Value *, bool> &scope_map) noexcept {
        bool converged = false;
        for (size_t iteration = 0u; iteration < max_iterations; ++iteration) {
            detail::DensePointerMap<const Function *, bool> return_uniform_map;
            for (auto &entry : summaries) {
                if (entry.second.return_uniform[scope_index]) {
                    return_uniform_map.emplace(entry.first, true);
                }
            }

            luisa::vector<luisa::unique_ptr<uniformity_analysis_detail::UniformityEngine>>
                engines(infos.size());
            for (size_t i = 0u; i < infos.size(); ++i) {
                auto &info = infos[i];
                if (info.definition == nullptr) { continue; }
                const detail::DensePointerMap<const Argument *, bool> *seed_map = nullptr;
                if (info.is_callable) {
                    auto iter = summaries.find(info.function);
                    if (iter != summaries.end()) {
                        seed_map = &iter->second.arg_uniform[scope_index];
                    }
                }
                engines[i] =
                    luisa::make_unique<uniformity_analysis_detail::UniformityEngine>(
                        *caches[i], scope, seed_map, &return_uniform_map, true,
                        !info.reachable_from_fragment);
                engines[i]->run();
            }

            struct PendingUpdate {
                size_t info_index{0};
                luisa::vector<const Argument *> added_args;
                bool add_return{false};
            };
            luisa::vector<PendingUpdate> updates;

            for (size_t ci = 0u; ci < infos.size(); ++ci) {
                auto &info = infos[ci];
                if (!info.is_callable || info.definition == nullptr ||
                    !info.reachable_from_entry || info.address_taken) {
                    continue;
                }
                auto summary_iter = summaries.find(info.function);
                if (summary_iter == summaries.end()) { continue; }
                auto &summary = summary_iter->second;
                auto *own_engine = engines[ci].get();
                if (own_engine == nullptr) { continue; }
                auto site_iter = call_sites.find(info.function);
                if (site_iter == call_sites.end() || site_iter->second.empty()) {
                    continue;
                }

                bool all_sites_valid = true;
                struct ResolvedSite {
                    const CallInst *call{nullptr};
                    const uniformity_analysis_detail::UniformityEngine *caller{nullptr};
                };
                luisa::vector<ResolvedSite> resolved_sites;
                resolved_sites.reserve(site_iter->second.size());
                for (auto *site : site_iter->second) {
                    if (site == nullptr) {
                        all_sites_valid = false;
                        break;
                    }
                    auto *caller_function = site->parent_function();
                    auto caller_iter = index_of.find(caller_function);
                    if (caller_function == nullptr ||
                        caller_iter == index_of.end() ||
                        caller_iter->second >= engines.size() ||
                        engines[caller_iter->second] == nullptr) {
                        all_sites_valid = false;
                        break;
                    }
                    auto *caller_engine = engines[caller_iter->second].get();
                    if (caller_engine->is_block_control_divergent(
                            site->parent_block())) {
                        all_sites_valid = false;
                        break;
                    }
                    resolved_sites.emplace_back(ResolvedSite{site, caller_engine});
                }

                PendingUpdate update;
                update.info_index = ci;

                if (all_sites_valid) {
                    for (size_t k = 0u; k < info.arguments.size(); ++k) {
                        auto *argument = info.arguments[k];
                        if (argument == nullptr ||
                            (!argument->is_value() && !argument->is_resource())) {
                            continue;
                        }
                        auto existing = summary.arg_uniform[scope_index].find(argument);
                        if (existing != summary.arg_uniform[scope_index].end() &&
                            existing->second) {
                            continue;
                        }
                        bool uniform = true;
                        for (const auto &resolved : resolved_sites) {
                            auto *site = resolved.call;
                            if (site->argument_count() != info.arguments.size() ||
                                site->argument(k) == nullptr ||
                                !resolved.caller->is_uniform_value(site->argument(k))) {
                                uniform = false;
                                break;
                            }
                        }
                        if (uniform) {
                            update.added_args.emplace_back(argument);
                        }
                    }
                }

                if (!summary.return_uniform[scope_index] &&
                    info.function->type() != nullptr) {
                    bool has_return = false;
                    bool uniform_return = true;
                    for (auto *block : info.blocks) {
                        if (block == nullptr || !block->is_terminated()) {
                            continue;
                        }
                        auto *term = block->terminator();
                        if (!term->isa<ReturnInst>()) { continue; }
                        has_return = true;
                        auto *ret = static_cast<const ReturnInst *>(term);
                        auto *return_value = ret->return_value();
                        if (return_value == nullptr ||
                            !own_engine->is_uniform_value(return_value) ||
                            own_engine->is_block_control_divergent(block)) {
                            uniform_return = false;
                            break;
                        }
                    }
                    if (has_return && uniform_return) {
                        update.add_return = true;
                    }
                }

                if (!update.added_args.empty() || update.add_return) {
                    updates.emplace_back(std::move(update));
                }
            }

            if (updates.empty()) {
                converged = true;
                // Publish final per-function value facts and summary arguments.
                for (auto &info : infos) {
                    if (info.is_entry_root) {
                        for (auto *argument : info.arguments) {
                            if (uniformity_analysis_detail::uniform_root(argument)) {
                                scope_map.emplace(
                                    static_cast<const Value *>(argument), true);
                            }
                        }
                    }
                    if (info.is_callable) {
                        auto summary_iter = summaries.find(info.function);
                        if (summary_iter != summaries.end()) {
                            for (auto &entry :
                                 summary_iter->second.arg_uniform[scope_index]) {
                                if (entry.second) {
                                    scope_map.emplace(
                                        static_cast<const Value *>(entry.first),
                                        true);
                                }
                            }
                        }
                    }
                }
                for (auto &engine : engines) {
                    if (engine == nullptr) { continue; }
                    for (auto *inst : engine->uniform_values()) {
                        scope_map.emplace(static_cast<const Value *>(inst), true);
                    }
                }
                break;
            }

            for (auto &update : updates) {
                auto &info = infos[update.info_index];
                auto &summary = summaries.find(info.function)->second;
                for (auto *argument : update.added_args) {
                    summary.arg_uniform[scope_index].emplace(argument, true);
                }
                if (update.add_return) {
                    summary.return_uniform[scope_index] = true;
                }
            }
        }
        if (!converged) {
            // Fail closed if the summary iteration budget is ever exhausted.
            scope_map.clear();
            for (auto &info : infos) {
                if (info.is_entry_root) {
                    for (auto *argument : info.arguments) {
                        if (uniformity_analysis_detail::uniform_root(argument)) {
                            scope_map.emplace(
                                static_cast<const Value *>(argument), true);
                        }
                    }
                }
            }
        }
    };

    run_scope(0u, UniformityScope::WORKGROUP, _workgroup_uniform);
    run_scope(1u, UniformityScope::SUBGROUP, _subgroup_uniform);
}

bool UniformityAnalysis::is_uniform(const Value *value) const noexcept {
    return is_uniform(value, UniformityScope::WORKGROUP);
}

bool UniformityAnalysis::is_uniform(const Value *value,
                                    UniformityScope scope) const noexcept {
    return is_uniform_in(_function, value, scope);
}
bool UniformityAnalysis::is_uniform_in(const Function *function, const Value *value, UniformityScope scope) const noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT: return true;
        case DerivedValueTag::SPECIAL_REGISTER: {
            auto *reg = static_cast<const SpecialRegister *>(value);
            auto uniform = _kernel_id_uniform;
            if (function && function != _function) {
                auto it = _kernel_id_by_function.find(function);
                uniform = it != _kernel_id_by_function.end() && it->second;
            }
            return uniformity_analysis_detail::is_uniform_special_register(
                reg->derived_special_register_tag(), uniform,
                scope == UniformityScope::SUBGROUP);
        }
        case DerivedValueTag::ARGUMENT: {
            auto &map = scope == UniformityScope::WORKGROUP ?
                            _workgroup_uniform :
                            _subgroup_uniform;
            if (auto iter = map.find(value); iter != map.end()) {
                return iter->second;
            }
            // Backward-compatible kernel argument fallback for direct queries
            // without a recorded analysis entry.
            auto *argument = static_cast<const Argument *>(value);
            return _function != nullptr &&
                   argument->parent_function() == _function && uniformity_analysis_detail::uniform_root(argument);
        }
        case DerivedValueTag::INSTRUCTION: {
            auto &map = scope == UniformityScope::WORKGROUP ?
                            _workgroup_uniform :
                            _subgroup_uniform;
            auto iter = map.find(value);
            return iter != map.end() && iter->second;
        }
        default: return false;
    }
}

}// namespace luisa::compute::xir
