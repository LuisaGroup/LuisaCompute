#include <luisa/xir/passes/func_specialization.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/const_fold.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/switch.h>

#include <algorithm>
#include <cstring>
#include <utility>

#include "helpers.h"

namespace luisa::compute::xir {

namespace func_specialization_detail {

[[nodiscard]] static Argument *argument_at(Function *function, size_t index) noexcept {
    if (function == nullptr) { return nullptr; }
    size_t current = 0u;
    for (auto *arg : function->arguments()) {
        if (current == index) { return arg; }
        ++current;
    }
    return nullptr;
}

[[nodiscard]] static bool constants_equal(const Constant *a, const Constant *b) noexcept {
    if (a == b) { return true; }
    if (a == nullptr || b == nullptr) { return false; }
    auto *type = a->type();
    if (type == nullptr || type != b->type()) { return false; }
    auto size = type->size();
    if (size == 0u) { return true; }
    auto *lhs = a->data();
    auto *rhs = b->data();
    if (lhs == nullptr || rhs == nullptr) { return false; }
    return std::memcmp(lhs, rhs, size) == 0;
}

[[nodiscard]] static size_t count_function_instructions(const FunctionDefinition *def) noexcept {
    if (def == nullptr) { return 0u; }
    size_t count = 0u;
    for (auto *block : def->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            static_cast<void>(inst);
            ++count;
        }
    }
    return count;
}

[[nodiscard]] static size_t count_module_instructions(const Module *module) noexcept {
    if (module == nullptr) { return 0u; }
    size_t count = 0u;
    for (auto *fn : module->function_list()) {
        if (auto *def = fn->definition()) {
            count += count_function_instructions(def);
        }
    }
    return count;
}

[[nodiscard]] static bool has_coroutine_ops(const FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    auto found = false;
    def->traverse_instructions([&](const Instruction *inst) noexcept {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::CORO_SUSPEND:
            case DerivedInstructionTag::CORO_RESUME:
            case DerivedInstructionTag::CORO_TERMINATE:
                found = true;
                break;
            default:
                break;
        }
    });
    return found;
}

[[nodiscard]] static bool is_specializable_scalar_type(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    switch (type->tag()) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64:
        case Type::Tag::FLOAT16:
        case Type::Tag::BFLOAT16:
        case Type::Tag::FLOAT32:
        case Type::Tag::FLOAT64:
            return true;
        default:
            return false;
    }
}

// Traces a formal value argument through a short acyclic chain of pure scalar
// arithmetic / cast / phi operations and reports whether it reaches a branch
// condition, switch selector, or SELECT condition.
[[nodiscard]] static bool feeds_control_flow(Value *root) noexcept {
    if (root == nullptr) { return false; }
    struct WorkItem {
        Value *value;
        uint32_t depth;
    };
    constexpr uint32_t max_depth = 4u;
    luisa::vector<WorkItem> work;
    luisa::unordered_set<Value *> visited;
    work.emplace_back(WorkItem{root, 0u});
    while (!work.empty()) {
        auto item = work.back();
        work.pop_back();
        if (item.value == nullptr || item.depth > max_depth) { continue; }
        if (!visited.emplace(item.value).second) { continue; }
        for (auto &&use : item.value->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *inst = static_cast<Instruction *>(user);
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CONDITIONAL_BRANCH:
                case DerivedInstructionTag::IF: {
                    if (use == inst->operand_use(ConditionalBranchTerminatorInstruction::operand_index_condition)) {
                        return true;
                    }
                    break;
                }
                case DerivedInstructionTag::INDEXED_BRANCH:
                case DerivedInstructionTag::SWITCH: {
                    if (use == inst->operand_use(IndexedBranchTerminatorInstruction::operand_index_value)) {
                        return true;
                    }
                    break;
                }
                case DerivedInstructionTag::ARITHMETIC: {
                    auto *arith = static_cast<ArithmeticInst *>(inst);
                    if (arith->op() == ArithmeticOp::SELECT &&
                        arith->operand_count() == 3u &&
                        use == arith->operand_use(2u)) {
                        // XIR SELECT operand order: (false_val, true_val, cond).
                        return true;
                    }
                    if (item.depth < max_depth) {
                        work.emplace_back(WorkItem{arith, item.depth + 1u});
                    }
                    break;
                }
                case DerivedInstructionTag::CAST:
                case DerivedInstructionTag::PHI: {
                    if (item.depth < max_depth) {
                        work.emplace_back(WorkItem{inst, item.depth + 1u});
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    return false;
}

[[nodiscard]] static bool has_cycle_reaching_self(
    FunctionDefinition *candidate,
    const luisa::unordered_map<FunctionDefinition *, luisa::vector<FunctionDefinition *>> &edges) noexcept {
    if (candidate == nullptr) { return false; }
    luisa::unordered_set<FunctionDefinition *> visited;
    luisa::vector<FunctionDefinition *> stack;
    auto push_callees = [&](FunctionDefinition *from) noexcept {
        if (auto iter = edges.find(from); iter != edges.end()) {
            for (auto *callee : iter->second) {
                if (callee == candidate) { return true; }
                stack.emplace_back(callee);
            }
        }
        return false;
    };
    if (push_callees(candidate)) { return true; }
    while (!stack.empty()) {
        auto *current = stack.back();
        stack.pop_back();
        if (current == nullptr || !visited.emplace(current).second) { continue; }
        if (push_callees(current)) { return true; }
    }
    return false;
}

[[nodiscard]] static luisa::unordered_map<FunctionDefinition *, luisa::vector<FunctionDefinition *>>
build_call_edges(Module *module) noexcept {
    luisa::unordered_map<FunctionDefinition *, luisa::vector<FunctionDefinition *>> edges;
    if (module == nullptr) { return edges; }
    for (auto *fn : module->function_list()) {
        auto *def = fn->definition();
        if (def == nullptr) { continue; }
        auto &out = edges[def];
        for (auto *block : def->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<CallInst>()) { continue; }
                auto *call = static_cast<CallInst *>(inst);
                auto *callee = call->callee() == nullptr ? nullptr : call->callee()->definition();
                if (callee == nullptr) { continue; }
                if (auto iter = std::find(out.begin(), out.end(), callee); iter == out.end()) {
                    out.emplace_back(callee);
                }
            }
        }
    }
    return edges;
}

struct SpecializationPattern {
    // Sorted by formal argument index (built in formal argument order).
    luisa::vector<std::pair<size_t, Constant *>> args;
    [[nodiscard]] bool empty() const noexcept { return args.empty(); }
    [[nodiscard]] bool matches(const SpecializationPattern &other) const noexcept {
        if (args.size() != other.args.size()) { return false; }
        for (size_t i = 0u; i < args.size(); ++i) {
            if (args[i].first != other.args[i].first ||
                !constants_equal(args[i].second, other.args[i].second)) {
                return false;
            }
        }
        return true;
    }
};

struct PatternHash {
    [[nodiscard]] uint64_t operator()(const SpecializationPattern &pattern) const noexcept {
        uint64_t hash = 0x9e3779b97f4a7c15ull;
        for (auto &entry : pattern.args) {
            auto *c = entry.second;
            uint64_t const_hash = 0ull;
            if (c != nullptr && c->type() != nullptr) {
                const_hash = luisa::hash_combine({
                    luisa::hash_value(reinterpret_cast<uint64_t>(c->type())),
                    luisa::hash_value(static_cast<uint64_t>(c->type()->size())),
                });
                const auto *bytes = static_cast<const uint8_t *>(c->data());
                const auto size = c->type()->size();
                if (bytes != nullptr && size > 0u) {
                    const_hash = luisa::hash_combine({
                        const_hash,
                        luisa::hash64(bytes, size, luisa::hash64_default_seed),
                    });
                }
            }
            hash = luisa::hash_combine({
                hash,
                luisa::hash_value(static_cast<uint64_t>(entry.first)),
                const_hash,
            });
        }
        return hash;
    }
};

struct PatternEqual {
    [[nodiscard]] bool operator()(const SpecializationPattern &a,
                                  const SpecializationPattern &b) const noexcept {
        return a.matches(b);
    }
};

struct SpecializationGroup {
    SpecializationPattern pattern;
    luisa::vector<CallInst *> calls;
};

[[nodiscard]] static CallableFunction *clone_callable_function(
    Module *module,
    CallableFunction *source,
    size_t clone_index,
    luisa::unordered_map<const Value *, Value *> &mapping) noexcept {
    struct MapCloneResolver final : InstructionCloneValueResolver {
        luisa::unordered_map<const Value *, Value *> *map;
        [[nodiscard]] Value *resolve(const Value *value) noexcept override {
            if (value == nullptr) { return nullptr; }
            if (auto iter = map->find(value); iter != map->end()) {
                return iter->second;
            }
            return const_cast<Value *>(value);
        }
    };
    auto *cloned = module->create_callable(source->type());
    if (auto name = source->name()) {
        cloned->set_name(luisa::format("{}_spec{}", *name, clone_index));
    } else {
        cloned->set_name(luisa::format("callable_spec{}", clone_index));
    }
    for (auto *metadata : source->metadata_list()) {
        cloned->metadata_list().push_front(metadata->clone());
    }
    MapCloneResolver resolver;
    resolver.map = &mapping;
    for (auto *arg : source->arguments()) {
        Argument *new_arg = nullptr;
        if (arg->is_reference()) {
            new_arg = cloned->create_reference_argument(arg->type());
        } else if (arg->is_resource()) {
            new_arg = cloned->create_resource_argument(arg->type());
        } else {
            new_arg = cloned->create_value_argument(arg->type());
        }
        if (auto name = arg->name()) { new_arg->set_name(*name); }
        for (auto *metadata : arg->metadata_list()) {
            new_arg->metadata_list().push_front(metadata->clone());
        }
        mapping.try_emplace(arg, new_arg);
    }
    luisa::vector<BasicBlock *> source_blocks;
    for (auto *block : source->basic_blocks()) {
        auto *new_block = cloned->create_basic_block();
        if (auto name = block->name()) { new_block->set_name(*name); }
        for (auto *metadata : block->metadata_list()) {
            new_block->metadata_list().push_front(metadata->clone());
        }
        mapping.try_emplace(block, new_block);
        source_blocks.emplace_back(block);
    }
    if (auto *body = source->body_block()) {
        if (auto *new_body = resolver.resolve(body)) {
            cloned->set_body_block(static_cast<BasicBlock *>(new_body));
        }
    }
    // Pass 1: clone every instruction in block order. Backward value references
    // and all block references resolve immediately; forward references (e.g.
    // loop-carried PHI backedge values) temporarily keep the source value.
    XIRBuilder builder;
    for (auto *block : source_blocks) {
        auto *new_block = static_cast<BasicBlock *>(resolver.resolve(block));
        builder.set_insertion_point(new_block);
        for (auto *inst : block->instructions()) {
            auto *new_inst = inst->clone_with_metadata(builder, resolver);
            if (auto name = inst->name()) { new_inst->set_name(*name); }
            mapping.try_emplace(inst, new_inst);
        }
    }
    // Pass 2: rewrite operands that still point at source instructions to the
    // cloned instructions. This makes forward references and PHIs exact.
    for (auto *block : source_blocks) {
        auto *new_block = static_cast<BasicBlock *>(resolver.resolve(block));
        for (auto *new_inst : new_block->instructions()) {
            for (size_t i = 0u; i < new_inst->operand_count(); ++i) {
                auto *operand = new_inst->operand(i);
                if (operand == nullptr) { continue; }
                if (auto iter = mapping.find(operand);
                    iter != mapping.end() && iter->second != operand) {
                    new_inst->set_operand(i, iter->second);
                }
            }
        }
    }
    return cloned;
}

[[nodiscard]] static bool validate_call_sites_and_collect(
    CallableFunction *function,
    luisa::vector<CallInst *> &call_sites) noexcept {
    call_sites.clear();
    for (auto &&use : function->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<CallInst>()) { return false; }
        auto *call = static_cast<CallInst *>(user);
        if (call->callee() != function ||
            use != call->operand_use(CallInst::operand_index_callee) ||
            call->argument_count() != function->arguments().count_size()) {
            return false;
        }
        call_sites.emplace_back(call);
    }
    return !call_sites.empty();
}

}// namespace func_specialization_detail

FuncSpecializationInfo func_specialization_pass_run_on_module(
    Module *module,
    FuncSpecializationOptions options,
    PassReport *report) noexcept {
    using namespace func_specialization_detail;
    FuncSpecializationInfo info;
    if (module != nullptr && options.max_specializations_per_function > 0u) {
        const auto initial_insts = count_module_instructions(module);
        auto current_insts = initial_insts;
        const auto call_edges = build_call_edges(module);

        // Collect candidates first so cloning cannot invalidate iteration.
        luisa::vector<CallableFunction *> candidates;
        for (auto *fn : module->function_list()) {
            auto *def = fn->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            if (def->derived_function_tag() != DerivedFunctionTag::CALLABLE) { continue; }
            if (!def->isa<CallableFunction>()) { continue; }
            if (has_coroutine_ops(def)) { continue; }
            if (has_cycle_reaching_self(def, call_edges)) { continue; }
            if (def->arguments().count_size() == 0u) { continue; }
            const auto inst_count = count_function_instructions(def);
            if (inst_count > options.max_specialized_function_insts) { continue; }
            candidates.emplace_back(static_cast<CallableFunction *>(def));
        }

        size_t clone_index = 0u;
        for (auto *function : candidates) {
            luisa::vector<CallInst *> call_sites;
            if (!validate_call_sites_and_collect(function, call_sites)) {
                continue;
            }
            // Determine profitable scalar formal value arguments.
            luisa::vector<size_t> profitable_args;
            {
                size_t index = 0u;
                for (auto *arg : function->arguments()) {
                    if (arg->is_value() && is_specializable_scalar_type(arg->type()) &&
                        feeds_control_flow(arg)) {
                        profitable_args.emplace_back(index);
                    }
                    ++index;
                }
            }
            if (profitable_args.empty()) { continue; }

            // Group call sites by their tuple of profitable constant arguments.
            luisa::vector<SpecializationGroup> groups;
            auto has_generic_call = false;
            for (auto *call : call_sites) {
                SpecializationPattern pattern;
                for (auto arg_index : profitable_args) {
                    if (arg_index >= call->argument_count()) { continue; }
                    auto *formal = argument_at(function, arg_index);
                    auto *actual = call->argument(arg_index);
                    if (formal == nullptr || actual == nullptr ||
                        !actual->isa<Constant>()) {
                        continue;
                    }
                    auto *constant = static_cast<Constant *>(actual);
                    if (constant->type() != formal->type()) { continue; }
                    pattern.args.emplace_back(arg_index, constant);
                }
                if (pattern.empty()) {
                    has_generic_call = true;
                    continue;
                }
                auto found = false;
                for (auto &group : groups) {
                    if (group.pattern.matches(pattern)) {
                        group.calls.emplace_back(call);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    SpecializationGroup group;
                    group.pattern = std::move(pattern);
                    group.calls.emplace_back(call);
                    groups.emplace_back(std::move(group));
                }
            }
            // Need at least two distinct argument patterns across call sites:
            // a single constant pattern shared by every call site is already
            // handled by ipsccp without cloning.
            if (groups.empty() ||
                (groups.size() == 1u && !has_generic_call)) {
                continue;
            }

            const auto inst_count = count_function_instructions(function);
            size_t created = 0u;
            for (auto &group : groups) {
                if (created >= options.max_specializations_per_function) { break; }
                // Code-size guard: clone size must fit the module growth budget.
                if (initial_insts == 0u) { break; }
                auto projected = static_cast<double>(current_insts + inst_count);
                auto limit = static_cast<double>(initial_insts) *
                             static_cast<double>(options.max_total_module_growth_ratio);
                if (projected > limit) { break; }

                luisa::unordered_map<const Value *, Value *> mapping;
                ++clone_index;
                auto *cloned = clone_callable_function(module, function, clone_index, mapping);
                for (auto &[arg_index, constant] : group.pattern.args) {
                    auto *source_arg = argument_at(function, arg_index);
                    if (source_arg == nullptr || constant == nullptr) { continue; }
                    auto iter = mapping.find(source_arg);
                    if (iter == mapping.end() || iter->second == nullptr) { continue; }
                    auto *cloned_arg = static_cast<Argument *>(iter->second);
                    if (cloned_arg->type() == constant->type()) {
                        cloned_arg->replace_all_uses_with(constant);
                    }
                }
                for (auto *call : group.calls) {
                    call->set_callee(cloned);
                    info.redirected_call_count++;
                }
                // Collapse the specialized body immediately. Plain-CFG clones
                // run the same SCCP/CFG/DCE cleanup as the factory pipeline;
                // structured clones only fold values and drop dead code.
                if (!contains_structured_control_flow(cloned)) {
                    static_cast<void>(sccp_pass_run_on_function(cloned));
                    static_cast<void>(simplify_cfg_pass_run_on_function(cloned));
                    static_cast<void>(dce_pass_run_on_function(cloned));
                } else {
                    static_cast<void>(const_fold_pass_run_on_function(cloned));
                    static_cast<void>(dce_pass_run_on_function(cloned));
                }
                info.specialized_function_count++;
                created++;
                current_insts += inst_count;
            }
        }
    }
    if (report != nullptr) {
        report->set("specialized_function", info.specialized_function_count);
        report->set("redirected_call", info.redirected_call_count);
    }
    return info;
}

}// namespace luisa::compute::xir
