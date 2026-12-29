#include <algorithm>
#include <utility>

#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/assert.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/autodiff.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/debug_break.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/outline.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/print.h>
#include <luisa/xir/instructions/raster_discard.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/passes/function_attrs.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace function_attrs_detail {

[[nodiscard]] static MemoryScope max_memory_scope(MemoryScope a, MemoryScope b) noexcept {
    return static_cast<uint8_t>(a) < static_cast<uint8_t>(b) ? b : a;
}

[[nodiscard]] static bool is_implicit_lod_texture_sample(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static bool is_stateful_ray_query_op(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::RAY_TRACING_QUERY_ALL:
        case ResourceQueryOp::RAY_TRACING_QUERY_ANY:
        case ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
        case ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static bool is_ray_tracing_query_op(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
        case ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
        case ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
        case ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
        case ResourceQueryOp::RAY_TRACING_TRACE_ANY:
        case ResourceQueryOp::RAY_TRACING_QUERY_ALL:
        case ResourceQueryOp::RAY_TRACING_QUERY_ANY:
        case ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX:
        case ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_SRT:
        case ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
        case ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
        case ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
        case ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static bool is_thread_group_convergent(ThreadGroupOp op) noexcept {
    switch (op) {
        case ThreadGroupOp::SHADER_EXECUTION_REORDER:
        case ThreadGroupOp::RASTER_QUAD_DDX:
        case ThreadGroupOp::RASTER_QUAD_DDY:
        case ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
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
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_PREFIX_SUM:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_READ_LANE:
        case ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BROADCAST:
        case ThreadGroupOp::WARP_SHUFFLE_XOR:
        case ThreadGroupOp::WARP_SHUFFLE_UP:
        case ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
        case ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BALLOT_FIND_MSB:
        case ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
        case ThreadGroupOp::WARP_INVERSE_BALLOT:
        case ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
        case ThreadGroupOp::WARP_MATCH_ANY:
        case ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_CLUSTERED_SUM:
        case ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case ThreadGroupOp::WARP_CLUSTERED_MIN:
        case ThreadGroupOp::WARP_CLUSTERED_MAX:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
        case ThreadGroupOp::QUAD_READ_LANE_AT:
        case ThreadGroupOp::QUAD_SWAP_X:
        case ThreadGroupOp::QUAD_SWAP_Y:
        case ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case ThreadGroupOp::QUAD_ALL:
        case ThreadGroupOp::QUAD_ANY:
        case ThreadGroupOp::WARP_ROTATE:
        case ThreadGroupOp::SYNCHRONIZE_BLOCK:
        case ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
        case ThreadGroupOp::SPLIT_BARRIER_WAIT:
        // CUDA-only warpgroup register reallocation: sync.aligned requires
        // uniform warpgroup execution, so it is a convergent operation.
        case ThreadGroupOp::SET_MAX_NREG:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static bool is_thread_group_volatile(ThreadGroupOp op) noexcept {
    switch (op) {
        case ThreadGroupOp::SYNCHRONIZE_BLOCK:
        case ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
        case ThreadGroupOp::RASTER_SET_Z_DEPTH:
        case ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL:
        case ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL:
        case ThreadGroupOp::GRAPH_SET_CONDITIONAL:
        case ThreadGroupOp::GRAPH_LAUNCH:
        case ThreadGroupOp::GET_CURRENT_GRAPH_EXEC:
        case ThreadGroupOp::GRAPH_NODE_SET_PARAM:
        case ThreadGroupOp::GRAPH_NODE_SET_GRID_DIM:
        case ThreadGroupOp::GRAPH_NODE_SET_ENABLED:
        case ThreadGroupOp::GRID_DEPENDENCY_SYNCHRONIZE:
        case ThreadGroupOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION:
        case ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
        case ThreadGroupOp::SPLIT_BARRIER_WAIT:
        // CUDA-only hardware hints / warpgroup register reallocation are
        // side-effecting: never removed and never reordered across barriers.
        case ThreadGroupOp::PREFETCH_L2:
        case ThreadGroupOp::SET_MAX_NREG:
            return true;
        default:
            return false;
    }
}

struct ArgIndexMap {
    luisa::unordered_map<const Argument *, uint32_t> indices;
    luisa::vector<const Argument *> arguments;

    void build(const Function *function) noexcept {
        indices.clear();
        arguments.clear();
        uint32_t index = 0u;
        for (auto *arg : function->arguments()) {
            indices.emplace(arg, index++);
            arguments.emplace_back(arg);
        }
    }
};

[[nodiscard]] static FunctionEffects fail_closed_effects(size_t arg_count) noexcept {
    FunctionEffects fx;
    fx.memory_scope = MemoryScope::GLOBAL;
    fx.memory_effects = MemoryEffects::READ_WRITE;
    fx.is_volatile_or_sync = true;
    fx.is_convergent = true;
    fx.may_not_return = true;
    fx.reads_only_args = false;
    fx.uses_special_register = true;
    fx.arg_effects.assign(arg_count, MemoryEffects::READ_WRITE);
    return fx;
}

[[nodiscard]] static const FunctionEffects *find_known(
    const luisa::unordered_map<const Function *, FunctionEffects> &known,
    const Function *callee) noexcept {
    if (callee == nullptr) { return nullptr; }
    auto iter = known.find(callee);
    return iter == known.end() ? nullptr : &iter->second;
}

[[nodiscard]] static bool merge_unknown_callee(FunctionEffects &fx) noexcept {
    auto changed = false;
    auto set_flag = [&](bool &flag) noexcept {
        if (!flag) {
            flag = true;
            changed = true;
        }
    };
    set_flag(fx.is_volatile_or_sync);
    set_flag(fx.is_convergent);
    set_flag(fx.may_not_return);
    set_flag(fx.uses_special_register);
    if (fx.reads_only_args) {
        fx.reads_only_args = false;
        changed = true;
    }
    auto scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
    if (scope != fx.memory_scope) {
        fx.memory_scope = scope;
        changed = true;
    }
    auto effects = fx.memory_effects | MemoryEffects::READ_WRITE;
    if (effects != fx.memory_effects) {
        fx.memory_effects = effects;
        changed = true;
    }
    for (auto &arg_effect : fx.arg_effects) {
        auto merged = arg_effect | MemoryEffects::READ_WRITE;
        if (merged != arg_effect) {
            arg_effect = merged;
            changed = true;
        }
    }
    return changed;
}

[[nodiscard]] static bool merge_callee_effects(
    const Function *caller,
    CallInst *call,
    const FunctionEffects *callee_fx,
    const ArgIndexMap &caller_args,
    const luisa::unordered_set<const Value *> &escaped_allocas,
    FunctionEffects &fx) noexcept {
    if (callee_fx == nullptr) {
        return merge_unknown_callee(fx);
    }
    auto changed = false;
    auto set_flag = [&](bool &flag, bool value) noexcept {
        if (value && !flag) {
            flag = true;
            changed = true;
        }
    };
    set_flag(fx.is_volatile_or_sync, callee_fx->is_volatile_or_sync);
    set_flag(fx.is_convergent, callee_fx->is_convergent);
    set_flag(fx.may_not_return, callee_fx->may_not_return);
    set_flag(fx.uses_special_register, callee_fx->uses_special_register);
    if (!callee_fx->reads_only_args) {
        if (fx.reads_only_args) {
            fx.reads_only_args = false;
            changed = true;
        }
        auto scope = max_memory_scope(fx.memory_scope, callee_fx->memory_scope);
        if (scope != fx.memory_scope) {
            fx.memory_scope = scope;
            changed = true;
        }
        auto effects = fx.memory_effects | callee_fx->memory_effects;
        if (effects != fx.memory_effects) {
            fx.memory_effects = effects;
            changed = true;
        }
    }
    auto arg_count = call->argument_count();
    for (size_t j = 0u; j < callee_fx->arg_effects.size(); ++j) {
        auto effect = callee_fx->arg_effects[j];
        if (effect == MemoryEffects::NONE) { continue; }
        auto *actual = j < arg_count ? call->argument(j) : nullptr;
        auto *root = trace_pointer_base_value(actual);
        if (root != nullptr && root->isa<AllocaInst>()) {
            auto *alloca = static_cast<AllocaInst *>(root);
            if (alloca->parent_function() == caller) {
                if (alloca->is_local()) {
                    if (!escaped_allocas.contains(alloca)) {
                        // Private to the caller: invisible to the caller's callers.
                        continue;
                    }
                    // Escaped LOCAL alloca passed to an argmemonly callee:
                    // effects are visible through the escaped address.
                    if (fx.reads_only_args) {
                        fx.reads_only_args = false;
                        changed = true;
                    }
                    auto effects = fx.memory_effects | effect;
                    if (effects != fx.memory_effects) {
                        fx.memory_effects = effects;
                        changed = true;
                    }
                    auto scope = max_memory_scope(fx.memory_scope,
                                                  MemoryScope::GLOBAL);
                    if (scope != fx.memory_scope) {
                        fx.memory_scope = scope;
                        changed = true;
                    }
                    continue;
                }
                if (alloca->is_shared()) {
                    if (fx.reads_only_args) {
                        fx.reads_only_args = false;
                        changed = true;
                    }
                    auto effects = fx.memory_effects | effect;
                    if (effects != fx.memory_effects) {
                        fx.memory_effects = effects;
                        changed = true;
                    }
                    auto scope = max_memory_scope(fx.memory_scope, MemoryScope::SHARED);
                    if (scope != fx.memory_scope) {
                        fx.memory_scope = scope;
                        changed = true;
                    }
                    continue;
                }
            }
        } else if (root != nullptr && root->isa<Argument>()) {
            auto iter = caller_args.indices.find(static_cast<const Argument *>(root));
            if (iter != caller_args.indices.end() &&
                static_cast<Argument *>(root)->parent_function() == caller) {
                auto formal_index = iter->second;
                if (formal_index < fx.arg_effects.size()) {
                    auto merged = fx.arg_effects[formal_index] | effect;
                    if (merged != fx.arg_effects[formal_index]) {
                        fx.arg_effects[formal_index] = merged;
                        changed = true;
                    }
                }
                auto effects = fx.memory_effects | effect;
                if (effects != fx.memory_effects) {
                    fx.memory_effects = effects;
                    changed = true;
                }
                auto scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                if (scope != fx.memory_scope) {
                    fx.memory_scope = scope;
                    changed = true;
                }
                continue;
            }
        }
        // Unknown or escaping actual argument: keep the caller non-argmemonly
        // and conservatively bias the fallback summary to GLOBAL.
        if (fx.reads_only_args) {
            fx.reads_only_args = false;
            changed = true;
        }
        auto effects = fx.memory_effects | effect;
        if (effects != fx.memory_effects) {
            fx.memory_effects = effects;
            changed = true;
        }
        auto scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
        if (scope != fx.memory_scope) {
            fx.memory_scope = scope;
            changed = true;
        }
    }
    return changed;
}

// Collects local allocas owned by `function` that may escape to memory
// observable outside the function. Passing a local alloca to a known
// argmemonly callee does not count as escaping: the callee's arg effects are
// mapped back onto the caller's private alloca and remain private.
static void collect_escaped_local_allocas(
    const Function *function,
    const luisa::unordered_map<const Function *, FunctionEffects> &known,
    const luisa::unordered_set<const Function *> *deferred_callees,
    luisa::unordered_set<const Value *> &escaped) noexcept {
    auto *mutable_function = const_cast<Function *>(function);
    for (auto *block : mutable_function->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            if (!inst->isa<AllocaInst>()) { continue; }
            auto *alloca = static_cast<AllocaInst *>(inst);
            if (!alloca->is_local() || alloca->parent_function() != function) {
                continue;
            }
            if (escaped.contains(alloca)) { continue; }
            auto is_escaped = false;
            luisa::vector<const Value *> worklist;
            luisa::unordered_set<const Value *> visited;
            worklist.emplace_back(alloca);
            while (!worklist.empty() && !is_escaped) {
                auto *pointer = worklist.back();
                worklist.pop_back();
                if (!visited.emplace(pointer).second) { continue; }
                for (auto &&use : const_cast<Value *>(pointer)->use_list()) {
                    auto *user = use->user();
                    if (user == nullptr || !user->isa<Instruction>()) {
                        is_escaped = true;
                        break;
                    }
                    auto *user_inst = static_cast<Instruction *>(user);
                    switch (user_inst->derived_instruction_tag()) {
                        case DerivedInstructionTag::LOAD: {
                            auto *load = static_cast<LoadInst *>(user_inst);
                            if (use != load->operand_use(0u) ||
                                load->variable() != pointer) {
                                is_escaped = true;
                            }
                            break;
                        }
                        case DerivedInstructionTag::STORE: {
                            auto *store = static_cast<StoreInst *>(user_inst);
                            if (use != store->operand_use(StoreInst::operand_index_variable) ||
                                store->variable() != pointer) {
                                // Stored as a value: the address escapes.
                                is_escaped = true;
                            }
                            break;
                        }
                        case DerivedInstructionTag::GEP: {
                            auto *gep = static_cast<GEPInst *>(user_inst);
                            if (use != gep->operand_use(GEPInst::operand_index_base) ||
                                gep->base() != pointer) {
                                is_escaped = true;
                            } else {
                                worklist.emplace_back(gep);
                            }
                            break;
                        }
                        case DerivedInstructionTag::ATOMIC: {
                            auto *atomic = static_cast<AtomicInst *>(user_inst);
                            if (use != atomic->base_use() ||
                                atomic->base() != pointer) {
                                is_escaped = true;
                            }
                            break;
                        }
                        case DerivedInstructionTag::CALL: {
                            auto *call = static_cast<CallInst *>(user_inst);
                            if (use == call->operand_use(CallInst::operand_index_callee)) {
                                is_escaped = true;
                                break;
                            }
                            auto *callee = call->callee();
                            if (deferred_callees != nullptr &&
                                deferred_callees->contains(callee)) {
                                is_escaped = true;
                                break;
                            }
                            auto *callee_fx = find_known(known, callee);
                            if (callee_fx == nullptr || !callee_fx->reads_only_args) {
                                is_escaped = true;
                            }
                            break;
                        }
                        default: {
                            // LOCAL_DEVICE_ADDRESS, PHI, SELECT, RETURN, etc.
                            // can leak or transform the address.
                            is_escaped = true;
                            break;
                        }
                    }
                    if (is_escaped) { break; }
                }
            }
            if (is_escaped) { escaped.emplace(alloca); }
        }
    }
}

[[nodiscard]] static bool has_back_edge(FunctionDefinition *def) noexcept {
    auto *entry = def->body_block();
    if (entry == nullptr) { return false; }
    struct Frame {
        BasicBlock *block;
        luisa::vector<BasicBlock *> successors;
        size_t next{0u};
    };
    luisa::unordered_map<const BasicBlock *, uint8_t> color;
    luisa::vector<Frame> stack;
    auto push_block = [&](BasicBlock *block) noexcept {
        Frame frame;
        frame.block = block;
        if (block->is_terminated()) {
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                if (succ != nullptr) { frame.successors.emplace_back(succ); }
            });
        }
        stack.emplace_back(std::move(frame));
    };
    color.emplace(entry, 1u);
    push_block(entry);
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next < frame.successors.size()) {
            auto *succ = frame.successors[frame.next++];
            auto iter = color.find(succ);
            if (iter == color.end()) {
                color.emplace(succ, 1u);
                push_block(succ);
            } else if (iter->second == 1u) {
                return true;
            }
        } else {
            color[frame.block] = 2u;
            stack.pop_back();
        }
    }
    return false;
}

struct ScanContext {
    const Function *function{nullptr};
    FunctionDefinition *definition{nullptr};
    const ArgIndexMap *args{nullptr};
    const luisa::unordered_set<const Value *> *escaped_allocas{nullptr};
    const luisa::unordered_map<const Function *, FunctionEffects> *known{nullptr};
    const luisa::unordered_set<const Function *> *deferred_callees{nullptr};
};

static void record_pointer_access(
    const ScanContext &ctx, Value *pointer, MemoryEffects effect,
    FunctionEffects &fx) noexcept {
    auto *root = trace_pointer_base_value(pointer);
    if (root != nullptr && root->isa<AllocaInst>()) {
        auto *alloca = static_cast<AllocaInst *>(root);
        if (alloca->parent_function() == ctx.function) {
            if (alloca->is_local() &&
                !ctx.escaped_allocas->contains(alloca)) {
                // Internal thread-private stack slot: invisible to callers.
                return;
            }
            if (alloca->is_local()) {
                // Escaped local alloca: conservative unknown memory.
                fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                fx.memory_effects = fx.memory_effects | effect;
                fx.reads_only_args = false;
                return;
            }
            // SHARED alloca.
            fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::SHARED);
            fx.memory_effects = fx.memory_effects | effect;
            fx.reads_only_args = false;
            return;
        }
    }
    if (root != nullptr && root->isa<Argument>() &&
        static_cast<Argument *>(root)->parent_function() == ctx.function &&
        root->is_lvalue()) {
        auto iter = ctx.args->indices.find(static_cast<const Argument *>(root));
        if (iter != ctx.args->indices.end() &&
            iter->second < fx.arg_effects.size()) {
            auto &arg_effect = fx.arg_effects[iter->second];
            arg_effect = arg_effect | effect;
            fx.memory_effects = fx.memory_effects | effect;
            // A ReferenceArgument has no intrinsic address space, so keep the
            // conservative fallback scope while preserving argmemonly facts.
            fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
            return;
        }
    }
    // Unknown pointer base (phi/select/call result/etc.): fail closed and
    // attribute the ambiguity conservatively across all reference arguments.
    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
    fx.memory_effects = fx.memory_effects | effect;
    fx.reads_only_args = false;
    for (size_t i = 0u; i < ctx.args->arguments.size() && i < fx.arg_effects.size(); ++i) {
        if (ctx.args->arguments[i]->is_reference()) {
            fx.arg_effects[i] = fx.arg_effects[i] | MemoryEffects::READ_WRITE;
        }
    }
}

static void scan_function_body(const ScanContext &ctx, FunctionEffects &fx) noexcept {
    auto *function = ctx.function;
    auto *def = ctx.definition;
    fx.arg_effects.assign(ctx.args->arguments.size(), MemoryEffects::NONE);
    fx.reads_only_args = true;
    // Any loop/backedge/non-returning construct disables dead-call deletion.
    if (has_back_edge(def)) { fx.may_not_return = true; }

    auto *mutable_function = const_cast<Function *>(function);
    for (auto *block : mutable_function->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            for (size_t i = 0u, n = inst->operand_count(); i < n; ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr && operand->isa<SpecialRegister>()) {
                    fx.uses_special_register = true;
                    break;
                }
            }
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::ARITHMETIC:
                case DerivedInstructionTag::CAST:
                case DerivedInstructionTag::GEP:
                case DerivedInstructionTag::PHI:
                case DerivedInstructionTag::BRANCH:
                case DerivedInstructionTag::CONDITIONAL_BRANCH:
                case DerivedInstructionTag::INDEXED_BRANCH:
                case DerivedInstructionTag::RETURN:
                case DerivedInstructionTag::ALLOCA:
                case DerivedInstructionTag::IF:
                case DerivedInstructionTag::SWITCH:
                case DerivedInstructionTag::BREAK:
                case DerivedInstructionTag::CONTINUE: break;
                case DerivedInstructionTag::LOAD: {
                    auto *load = static_cast<LoadInst *>(inst);
                    record_pointer_access(ctx, load->variable(),
                                          MemoryEffects::READ, fx);
                    break;
                }
                case DerivedInstructionTag::STORE: {
                    auto *store = static_cast<StoreInst *>(inst);
                    record_pointer_access(ctx, store->variable(),
                                          MemoryEffects::WRITE, fx);
                    break;
                }
                case DerivedInstructionTag::ATOMIC: {
                    auto *atomic = static_cast<AtomicInst *>(inst);
                    fx.is_volatile_or_sync = true;
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                    auto *base = trace_pointer_base_value(atomic->base());
                    if (base != nullptr && base->isa<AllocaInst>()) {
                        auto *alloca = static_cast<AllocaInst *>(base);
                        if (alloca->parent_function() == function &&
                            alloca->is_shared()) {
                            fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::SHARED);
                            fx.reads_only_args = false;
                            break;
                        }
                    }
                    if (base != nullptr && base->isa<Argument>()) {
                        auto *arg = static_cast<Argument *>(base);
                        if (arg->parent_function() == function &&
                            (arg->is_reference() || arg->is_resource())) {
                            auto iter = ctx.args->indices.find(arg);
                            if (iter != ctx.args->indices.end() &&
                                iter->second < fx.arg_effects.size()) {
                                fx.arg_effects[iter->second] =
                                    fx.arg_effects[iter->second] | MemoryEffects::READ_WRITE;
                                fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                                break;
                            }
                        }
                    }
                    // Local alloca atomics and unknown bases fail closed.
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.reads_only_args = false;
                    break;
                }
                case DerivedInstructionTag::RESOURCE_READ: {
                    auto *read = static_cast<ResourceReadInst *>(inst);
                    auto mem = get_memory_info(inst);
                    if (mem.is_volatile) { fx.is_volatile_or_sync = true; }
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ;
                    auto op = read->op();
                    auto bindless = is_bindless_resource_op(op) ||
                                    op == ResourceReadOp::DEVICE_ADDRESS_READ;
                    if (bindless) {
                        fx.reads_only_args = false;
                    } else {
                        auto *resource = read->operand_count() > 0u ? read->operand(0u) : nullptr;
                        auto *arg = resource != nullptr && resource->isa<Argument>() &&
                                            static_cast<Argument *>(resource)->parent_function() == function &&
                                            static_cast<Argument *>(resource)->is_resource() ?
                                        static_cast<const Argument *>(resource) :
                                        nullptr;
                        auto iter = arg != nullptr ? ctx.args->indices.find(arg) : ctx.args->indices.end();
                        if (iter != ctx.args->indices.end() &&
                            iter->second < fx.arg_effects.size()) {
                            fx.arg_effects[iter->second] = fx.arg_effects[iter->second] | MemoryEffects::READ;
                        } else {
                            fx.reads_only_args = false;
                        }
                    }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_WRITE: {
                    auto *write = static_cast<ResourceWriteInst *>(inst);
                    auto mem = get_memory_info(inst);
                    if (mem.is_volatile) { fx.is_volatile_or_sync = true; }
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | MemoryEffects::WRITE;
                    auto op = write->op();
                    auto bindless = is_bindless_resource_op(op) ||
                                    op == ResourceWriteOp::DEVICE_ADDRESS_WRITE;
                    if (bindless) {
                        fx.reads_only_args = false;
                    } else {
                        auto *resource = write->operand_count() > 0u ? write->operand(0u) : nullptr;
                        auto *arg = resource != nullptr && resource->isa<Argument>() &&
                                            static_cast<Argument *>(resource)->parent_function() == function &&
                                            static_cast<Argument *>(resource)->is_resource() ?
                                        static_cast<const Argument *>(resource) :
                                        nullptr;
                        auto iter = arg != nullptr ? ctx.args->indices.find(arg) : ctx.args->indices.end();
                        if (iter != ctx.args->indices.end() &&
                            iter->second < fx.arg_effects.size()) {
                            fx.arg_effects[iter->second] = fx.arg_effects[iter->second] | MemoryEffects::WRITE;
                        } else {
                            fx.reads_only_args = false;
                        }
                    }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_QUERY: {
                    auto *query = static_cast<ResourceQueryInst *>(inst);
                    auto op = query->op();
                    if (is_implicit_lod_texture_sample(op)) {
                        fx.is_convergent = true;
                    }
                    if (is_stateful_ray_query_op(op)) {
                        fx.is_volatile_or_sync = true;
                    }
                    auto mem = get_memory_info(inst);
                    if (mem.is_pure()) { break; }
                    if (mem.is_volatile) { fx.is_volatile_or_sync = true; }
                    if (is_ray_tracing_query_op(op)) {
                        // Observes acceleration-structure state that resource
                        // writes may mutate in the same invocation.
                        fx.is_volatile_or_sync = true;
                    }
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | mem.effects;
                    auto bindless = is_bindless_resource_op(op);
                    if (bindless) {
                        fx.reads_only_args = false;
                    } else {
                        auto *resource = query->operand_count() > 0u ? query->operand(0u) : nullptr;
                        auto *arg = resource != nullptr && resource->isa<Argument>() &&
                                            static_cast<Argument *>(resource)->parent_function() == function &&
                                            static_cast<Argument *>(resource)->is_resource() ?
                                        static_cast<const Argument *>(resource) :
                                        nullptr;
                        auto iter = arg != nullptr ? ctx.args->indices.find(arg) : ctx.args->indices.end();
                        if (iter != ctx.args->indices.end() &&
                            iter->second < fx.arg_effects.size()) {
                            fx.arg_effects[iter->second] = fx.arg_effects[iter->second] | mem.effects;
                        } else {
                            fx.reads_only_args = false;
                        }
                    }
                    break;
                }
                case DerivedInstructionTag::RAY_QUERY_OBJECT_READ: {
                    auto *query_read = static_cast<RayQueryObjectReadInst *>(inst);
                    fx.is_volatile_or_sync = true;
                    record_pointer_access(ctx, query_read->operand_count() > 0u ? query_read->operand(0u) : nullptr,
                                          MemoryEffects::READ, fx);
                    break;
                }
                case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE: {
                    auto *query_write = static_cast<RayQueryObjectWriteInst *>(inst);
                    fx.is_volatile_or_sync = true;
                    record_pointer_access(ctx, query_write->operand_count() > 0u ? query_write->operand(0u) : nullptr,
                                          MemoryEffects::WRITE, fx);
                    break;
                }
                case DerivedInstructionTag::RAY_QUERY_LOOP:
                case DerivedInstructionTag::RAY_QUERY_DISPATCH: {
                    fx.is_volatile_or_sync = true;
                    fx.may_not_return = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    break;
                }
                case DerivedInstructionTag::RAY_QUERY_PIPELINE: {
                    // Callback dispatch can reach arbitrary code.
                    fx.is_volatile_or_sync = true;
                    fx.is_convergent = true;
                    fx.may_not_return = true;
                    fx.reads_only_args = false;
                    fx.uses_special_register = true;
                    fx.memory_scope = MemoryScope::GLOBAL;
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                    break;
                }
                case DerivedInstructionTag::THREAD_GROUP: {
                    auto *thread_group = static_cast<ThreadGroupInst *>(inst);
                    auto op = thread_group->op();
                    if (is_thread_group_convergent(op)) {
                        fx.is_convergent = true;
                    }
                    if (is_thread_group_volatile(op)) {
                        fx.is_volatile_or_sync = true;
                        fx.reads_only_args = false;
                        fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                        if (op == ThreadGroupOp::GET_CURRENT_GRAPH_EXEC) {
                            fx.memory_effects = fx.memory_effects | MemoryEffects::READ;
                        } else {
                            fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                        }
                    }
                    break;
                }
                case DerivedInstructionTag::PRINT:
                case DerivedInstructionTag::ASSERT:
                case DerivedInstructionTag::DEBUG_BREAK:
                case DerivedInstructionTag::ASSUME: {
                    fx.is_volatile_or_sync = true;
                    if (inst->derived_instruction_tag() == DerivedInstructionTag::PRINT ||
                        inst->derived_instruction_tag() == DerivedInstructionTag::ASSERT) {
                        fx.reads_only_args = false;
                    }
                    break;
                }
                case DerivedInstructionTag::CLOCK: {
                    fx.is_volatile_or_sync = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ;
                    break;
                }
                case DerivedInstructionTag::RASTER_DISCARD: {
                    fx.is_volatile_or_sync = true;
                    fx.may_not_return = true;
                    break;
                }
                case DerivedInstructionTag::UNREACHABLE: {
                    fx.may_not_return = true;
                    break;
                }
                case DerivedInstructionTag::LOOP:
                case DerivedInstructionTag::SIMPLE_LOOP: {
                    fx.may_not_return = true;
                    break;
                }
                case DerivedInstructionTag::AUTODIFF_SCOPE:
                case DerivedInstructionTag::AUTODIFF_INTRINSIC: {
                    fx.is_volatile_or_sync = true;
                    fx.may_not_return = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = MemoryScope::GLOBAL;
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                    break;
                }
                case DerivedInstructionTag::AWAIT:
                case DerivedInstructionTag::ASYNC:
                case DerivedInstructionTag::SPAWN:
                case DerivedInstructionTag::JOIN:
                case DerivedInstructionTag::CORO_SUSPEND: {
                    fx.is_volatile_or_sync = true;
                    fx.may_not_return = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                    break;
                }
                case DerivedInstructionTag::CORO_RESUME: {
                    fx.is_volatile_or_sync = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                    break;
                }
                case DerivedInstructionTag::CORO_TERMINATE: {
                    fx.is_volatile_or_sync = true;
                    fx.may_not_return = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    break;
                }
                case DerivedInstructionTag::OUTLINE: {
                    fx.is_volatile_or_sync = true;
                    fx.reads_only_args = false;
                    fx.memory_scope = max_memory_scope(fx.memory_scope, MemoryScope::GLOBAL);
                    fx.memory_effects = fx.memory_effects | MemoryEffects::READ_WRITE;
                    break;
                }
                case DerivedInstructionTag::CALL: {
                    auto *call = static_cast<CallInst *>(inst);
                    auto *callee = call->callee();
                    if (callee != nullptr && ctx.deferred_callees != nullptr &&
                        ctx.deferred_callees->contains(callee)) {
                        // Intra-SCC edge: handled by the SCC fixed point.
                        break;
                    }
                    auto *callee_fx = find_known(*ctx.known, callee);
                    (void)merge_callee_effects(
                        function, call, callee_fx, *ctx.args,
                        *ctx.escaped_allocas, fx);
                    break;
                }
            }
        }
    }
}

struct SccData {
    luisa::vector<uint32_t> members;
    bool recursive{false};
};

}// namespace function_attrs_detail

void FunctionAttrsAnalysis::clear() noexcept {
    _effects.clear();
}

bool FunctionAttrsAnalysis::empty() const noexcept {
    return _effects.empty();
}

const FunctionEffects *FunctionAttrsAnalysis::get(const Function *fn) const noexcept {
    if (fn == nullptr) { return nullptr; }
    auto iter = _effects.find(fn);
    return iter == _effects.end() ? nullptr : &iter->second;
}

void FunctionAttrsAnalysis::analyze(const Module *module) noexcept {
    using namespace function_attrs_detail;
    clear();
    if (module == nullptr) { return; }

    luisa::vector<const Function *> functions;
    functions.reserve(module->function_list().count_size());
    for (auto *function : module->function_list()) {
        if (function != nullptr && function->parent_module() == module) {
            functions.emplace_back(function);
        }
    }
    if (functions.empty()) { return; }

    // Fast path: without any CallInst there are no interprocedural edges or
    // recursive SCCs. Summarize each function independently without building
    // call edges or running Tarjan SCC.
    if (!module_has_any_call(module)) {
        for (auto *function : functions) {
            ArgIndexMap args;
            args.build(function);
            auto *def = const_cast<Function *>(function)->definition();
            if (def == nullptr || def->body_block() == nullptr) {
                _effects.emplace(function,
                                 fail_closed_effects(args.arguments.size()));
                continue;
            }
            luisa::unordered_set<const Value *> escaped_allocas;
            collect_escaped_local_allocas(
                function, _effects, nullptr, escaped_allocas);
            ScanContext ctx{
                .function = function,
                .definition = def,
                .args = &args,
                .escaped_allocas = &escaped_allocas,
                .known = &_effects,
                .deferred_callees = nullptr};
            FunctionEffects fx;
            scan_function_body(ctx, fx);
            _effects.emplace(function, std::move(fx));
        }
        return;
    }

    luisa::unordered_map<const Function *, uint32_t> function_index;
    function_index.reserve(functions.size());
    for (uint32_t i = 0u; i < functions.size(); ++i) {
        function_index.emplace(functions[i], i);
    }

    // Direct call edges. Calls in unreachable owned blocks still create a
    // conservative edge so an SCC is never split incorrectly.
    luisa::vector<luisa::vector<uint32_t>> edges(functions.size());
    luisa::vector<bool> has_self_edge(functions.size(), false);
    for (uint32_t i = 0u; i < functions.size(); ++i) {
        auto *function = functions[i];
        auto *mutable_function = const_cast<Function *>(function);
        for (auto *block : mutable_function->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<CallInst>()) { continue; }
                auto *call = static_cast<CallInst *>(inst);
                auto *callee = call->callee();
                if (callee == nullptr ||
                    call->operand(CallInst::operand_index_callee) != callee) {
                    continue;
                }
                auto iter = function_index.find(callee);
                if (iter == function_index.end()) { continue; }
                auto callee_index = iter->second;
                if (callee_index == i) {
                    has_self_edge[i] = true;
                } else {
                    edges[i].emplace_back(callee_index);
                }
            }
        }
    }

    // Iterative Tarjan SCC. SCCs are popped in reverse topological order:
    // every callee SCC is produced before any caller SCC.
    constexpr auto kUnknownIndex = ~uint32_t{0u};
    luisa::vector<uint32_t> index(functions.size(), kUnknownIndex);
    luisa::vector<uint32_t> lowlink(functions.size(), 0u);
    luisa::vector<uint8_t> on_stack(functions.size(), 0u);
    luisa::vector<uint32_t> tarjan_stack;
    luisa::vector<SccData> sccs;
    struct TarjanFrame {
        uint32_t vertex;
        size_t next_edge;
    };
    luisa::vector<TarjanFrame> frames;
    uint32_t next_index = 0u;
    for (uint32_t root = 0u; root < functions.size(); ++root) {
        if (index[root] != kUnknownIndex) { continue; }
        index[root] = lowlink[root] = next_index++;
        on_stack[root] = 1u;
        tarjan_stack.emplace_back(root);
        frames.emplace_back(TarjanFrame{root, 0u});
        while (!frames.empty()) {
            auto &frame = frames.back();
            auto v = frame.vertex;
            if (frame.next_edge < edges[v].size()) {
                auto w = edges[v][frame.next_edge++];
                if (index[w] == kUnknownIndex) {
                    index[w] = lowlink[w] = next_index++;
                    on_stack[w] = 1u;
                    tarjan_stack.emplace_back(w);
                    frames.emplace_back(TarjanFrame{w, 0u});
                } else if (on_stack[w] != 0u) {
                    lowlink[v] = std::min(lowlink[v], index[w]);
                }
            } else {
                frames.pop_back();
                if (!frames.empty()) {
                    auto parent = frames.back().vertex;
                    lowlink[parent] = std::min(lowlink[parent], lowlink[v]);
                }
                if (lowlink[v] == index[v]) {
                    SccData scc;
                    for (;;) {
                        auto w = tarjan_stack.back();
                        tarjan_stack.pop_back();
                        on_stack[w] = 0u;
                        scc.members.emplace_back(w);
                        if (w == v) { break; }
                    }
                    scc.recursive = scc.members.size() > 1u;
                    if (!scc.recursive) {
                        scc.recursive = has_self_edge[scc.members.front()];
                    }
                    sccs.emplace_back(std::move(scc));
                }
            }
        }
    }

    for (auto &scc : sccs) {
        luisa::vector<ArgIndexMap> arg_maps(scc.members.size());
        luisa::unordered_map<const Function *, uint32_t> member_index;
        if (scc.recursive) {
            member_index.reserve(scc.members.size());
            for (uint32_t local = 0u; local < scc.members.size(); ++local) {
                member_index.emplace(functions[scc.members[local]], local);
            }
        }
        luisa::vector<FunctionEffects> effects(scc.members.size());
        luisa::vector<luisa::unordered_set<const Value *>> member_escaped_allocas(
            scc.members.size());
        for (uint32_t local = 0u; local < scc.members.size(); ++local) {
            auto *function = functions[scc.members[local]];
            arg_maps[local].build(function);
            auto *def = const_cast<Function *>(function)->definition();
            if (def == nullptr || def->body_block() == nullptr) {
                effects[local] = fail_closed_effects(arg_maps[local].arguments.size());
                continue;
            }
            if (scc.recursive) {
                effects[local].may_not_return = true;
            }
            auto &escaped_allocas = member_escaped_allocas[local];
            luisa::unordered_set<const Function *> deferred_callees;
            if (scc.recursive) {
                deferred_callees.reserve(scc.members.size());
                for (auto member : scc.members) {
                    deferred_callees.emplace(functions[member]);
                }
            }
            collect_escaped_local_allocas(
                function, _effects,
                scc.recursive ? &deferred_callees : nullptr,
                escaped_allocas);
            ScanContext ctx{
                .function = function,
                .definition = def,
                .args = &arg_maps[local],
                .escaped_allocas = &escaped_allocas,
                .known = &_effects,
                .deferred_callees = scc.recursive ? &deferred_callees : nullptr};
            scan_function_body(ctx, effects[local]);
        }
        if (scc.recursive) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (uint32_t local = 0u; local < scc.members.size(); ++local) {
                    auto *function = functions[scc.members[local]];
                    auto *mutable_function = const_cast<Function *>(function);
                    for (auto *block : mutable_function->basic_blocks()) {
                        for (auto *inst : block->instructions()) {
                            if (!inst->isa<CallInst>()) { continue; }
                            auto *call = static_cast<CallInst *>(inst);
                            auto *callee = call->callee();
                            if (callee == nullptr) {
                                changed |= merge_unknown_callee(effects[local]);
                                continue;
                            }
                            auto iter = member_index.find(callee);
                            if (iter == member_index.end()) { continue; }
                            changed |= merge_callee_effects(
                                function, call, &effects[iter->second],
                                arg_maps[local],
                                member_escaped_allocas[local],
                                effects[local]);
                        }
                    }
                }
            }
        }
        for (uint32_t local = 0u; local < scc.members.size(); ++local) {
            _effects.emplace(functions[scc.members[local]],
                             std::move(effects[local]));
        }
    }
}

}// namespace luisa::compute::xir
