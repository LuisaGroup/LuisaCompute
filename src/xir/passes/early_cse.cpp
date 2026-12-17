#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {

namespace {

struct InstKey {
    DerivedInstructionTag tag;
    luisa::vector<const Value *> operands;
    const Type *type;
    const Function *callee{nullptr};
    uint64_t sub_op{0};

    bool operator==(const InstKey &other) const noexcept {
        if (tag != other.tag || type != other.type || sub_op != other.sub_op ||
            callee != other.callee ||
            operands.size() != other.operands.size()) {
            return false;
        }
        for (size_t i = 0; i < operands.size(); ++i) {
            if (operands[i] != other.operands[i]) { return false; }
        }
        return true;
    }
};

struct InstKeyHash {
    size_t operator()(const InstKey &key) const noexcept {
        uint64_t h = key.sub_op;
        h = luisa::hash_combine({h, static_cast<uint64_t>(key.tag)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.type)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.callee)});
        for (auto *op : key.operands) {
            h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(op)});
        }
        return static_cast<size_t>(h);
    }
};

// MemorySSA-keyed read identity: the clobbering access distinguishes two
// otherwise identical reads separated by an aliasing write, while NoAlias
// writes in between resolve to the same clobber and keep the key identical.
struct MemoryReadKey {
    DerivedInstructionTag tag;
    const Type *type;
    uint64_t sub_op{0};
    uint32_t clobber_id{0u};
    luisa::vector<const Value *> operands;

    bool operator==(const MemoryReadKey &other) const noexcept {
        if (tag != other.tag || type != other.type || sub_op != other.sub_op ||
            clobber_id != other.clobber_id ||
            operands.size() != other.operands.size()) {
            return false;
        }
        for (size_t i = 0; i < operands.size(); ++i) {
            if (operands[i] != other.operands[i]) { return false; }
        }
        return true;
    }
};

struct MemoryReadKeyHash {
    size_t operator()(const MemoryReadKey &key) const noexcept {
        uint64_t h = key.sub_op;
        h = luisa::hash_combine({h, static_cast<uint64_t>(key.tag)});
        h = luisa::hash_combine({h, static_cast<uint64_t>(key.clobber_id)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.type)});
        for (auto *op : key.operands) {
            h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(op)});
        }
        return static_cast<size_t>(h);
    }
};

[[nodiscard]] bool can_eliminate_as_duplicate(
    Instruction *inst, const FunctionAttrsAnalysis *attrs) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP: return true;
        case DerivedInstructionTag::RESOURCE_QUERY:
            return get_memory_info(inst, attrs).is_safe_to_value_number();
        case DerivedInstructionTag::CALL: {
            if (attrs == nullptr) { return false; }
            auto *call = static_cast<CallInst *>(inst);
            auto *fx = attrs->get(call->callee());
            return fx != nullptr && fx->is_pure() && !fx->uses_special_register;
        }
        default: return false;
    }
}

[[nodiscard]] InstKey make_key(const Instruction *inst) noexcept {
    InstKey key;
    key.tag = inst->derived_instruction_tag();
    key.type = inst->type();
    key.operands.reserve(inst->operand_count());
    for (size_t i = 0; i < inst->operand_count(); ++i) {
        key.operands.push_back(inst->operand(i));
    }
    // Capture instruction sub-op (e.g., ADD vs MUL for arithmetic).
    if (key.tag == DerivedInstructionTag::ARITHMETIC) {
        key.sub_op = static_cast<uint64_t>(static_cast<const ArithmeticInst *>(inst)->op());
    } else if (key.tag == DerivedInstructionTag::CAST) {
        key.sub_op = static_cast<uint64_t>(static_cast<const CastInst *>(inst)->op());
    } else if (key.tag == DerivedInstructionTag::RESOURCE_QUERY) {
        auto query = static_cast<const ResourceQueryInst *>(inst);
        key.sub_op =
            static_cast<uint64_t>(query->op()) |
            (static_cast<uint64_t>(
                 query->bindless_access().encoded())
             << 32u);
    } else if (key.tag == DerivedInstructionTag::CALL) {
        key.callee = static_cast<const CallInst *>(inst)->callee();
    }
    return key;
}

[[nodiscard]] MemoryReadKey make_memory_read_key(Instruction *inst,
                                                 uint32_t clobber_id) noexcept {
    MemoryReadKey key;
    key.tag = inst->derived_instruction_tag();
    key.type = inst->type();
    key.clobber_id = clobber_id;
    if (key.tag == DerivedInstructionTag::RESOURCE_READ) {
        auto *read = static_cast<ResourceReadInst *>(inst);
        key.sub_op =
            static_cast<uint64_t>(read->op()) |
            (static_cast<uint64_t>(read->bindless_access().encoded()) << 32u);
        key.operands.reserve(inst->operand_count());
        for (size_t i = 0; i < inst->operand_count(); ++i) {
            key.operands.push_back(inst->operand(i));
        }
    } else if (key.tag == DerivedInstructionTag::LOAD) {
        key.sub_op = 0u;
        key.operands.push_back(static_cast<LoadInst *>(inst)->variable());
    }
    return key;
}

// Conservative bounded search: returns true when `root` may transitively
// depend on `target` (or the budget is exhausted), preventing a forwarded
// store value from creating a self-referential SSA cycle through a phi.
[[nodiscard]] bool value_depends_on(Value *root, Value *target) noexcept {
    if (root == nullptr || target == nullptr) { return false; }
    if (root == target) { return true; }
    luisa::vector<Value *> worklist;
    detail::DensePointerMap<Value *, uint8_t> visited;
    worklist.emplace_back(root);
    auto budget = size_t{256u};
    while (!worklist.empty()) {
        if (budget == 0u) { return true; }
        --budget;
        auto *value = worklist.back();
        worklist.pop_back();
        if (value == nullptr || !visited.emplace(value, 1u).second) { continue; }
        if (value == target) { return true; }
        if (value->isa<Instruction>()) {
            auto *inst = static_cast<Instruction *>(value);
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr) { worklist.emplace_back(operand); }
            }
        }
    }
    return false;
}

[[nodiscard]] EarlyCSEInfo early_cse_on_definition(
    FunctionDefinition *def, const FunctionAttrsAnalysis *attrs) noexcept {
    EarlyCSEInfo info{};
    if (def == nullptr || def->body_block() == nullptr) { return info; }

    auto dom_tree = compute_dom_tree(def);
    MemorySSA memory_ssa;
    auto use_memory_ssa = !contains_structured_control_flow(def) &&
                          !memory_ssa_function_has_coro_ops(def);
    if (use_memory_ssa) {
        memory_ssa.build(def, dom_tree, attrs);
    }
    auto *mssa = use_memory_ssa && memory_ssa.is_valid() ? &memory_ssa : nullptr;

    luisa::vector<Instruction *> to_remove;
    luisa::unordered_map<InstKey, Instruction *, InstKeyHash> seen;
    luisa::unordered_map<MemoryReadKey, Instruction *, MemoryReadKeyHash> seen_memory;

    auto process_block = [&](BasicBlock *bb) noexcept {
        seen.clear();
        seen_memory.clear();
        for (auto *inst : bb->instructions()) {
            if (can_eliminate_as_duplicate(inst, attrs)) {
                auto key = make_key(inst);
                auto it = seen.find(key);
                if (it != seen.end()) {
                    // Replacing with a shared earlier instruction cannot preserve
                    // metadata ownership unambiguously. This applies in both
                    // directions: an annotated duplicate must retain its own
                    // identity, and an annotated leader must not acquire the uses
                    // (and source identity) of an otherwise unannotated duplicate.
                    if (inst->metadata_list().empty() &&
                        it->second->metadata_list().empty()) {
                        inst->replace_all_uses_with(it->second);
                        to_remove.push_back(inst);
                        ++info.eliminated_inst_count;
                    }
                } else {
                    seen.emplace(std::move(key), inst);
                }
                continue;
            }
            if (mssa == nullptr) { continue; }
            MemoryPartition partition{};
            if (!memory_ssa_is_dedup_candidate_read(inst, partition)) { continue; }
            auto *read_access = mssa->get_access(inst, partition);
            if (read_access == nullptr ||
                read_access->kind() != MemoryAccessKind::USE) {
                continue;
            }
            auto *clobber = mssa->get_clobbering_access(read_access);
            if (clobber == nullptr) { continue; }

            // Store-to-load forwarding: only when the store IS the clobbering
            // MemoryDef, the locations alias MustAlias, and the types match.
            if (clobber->kind() == MemoryAccessKind::DEF &&
                !clobber->is_clobber_all() &&
                inst->metadata_list().empty()) {
                auto *def_inst = clobber->instruction();
                MemoryPartition write_partition{};
                auto *def_block = def_inst == nullptr ? nullptr :
                                                       def_inst->parent_block();
                if (def_inst != nullptr && def_block != nullptr &&
                    dom_tree.contains(def_block) && dom_tree.contains(bb) &&
                    dom_tree.dominates(def_block, bb) &&
                    memory_ssa_is_forwardable_write(def_inst, write_partition) &&
                    write_partition == partition &&
                    alias_analysis_query(def_inst, inst) == AliasResult::MustAlias) {
                    auto *written = memory_ssa_written_value(def_inst);
                    if (written != nullptr && written != inst &&
                        written->type() != nullptr &&
                        written->type() == inst->type() &&
                        !value_depends_on(written, inst)) {
                        inst->replace_all_uses_with(written);
                        to_remove.push_back(inst);
                        ++info.eliminated_inst_count;
                        continue;
                    }
                }
            }

            // Same-block redundant read CSE keyed on the clobbering access.
            auto key = make_memory_read_key(inst, clobber->id());
            auto it = seen_memory.find(key);
            if (it != seen_memory.end()) {
                auto *leader = it->second;
                if (inst->metadata_list().empty() &&
                    leader->metadata_list().empty()) {
                    inst->replace_all_uses_with(leader);
                    to_remove.push_back(inst);
                    ++info.eliminated_inst_count;
                }
            } else {
                seen_memory.emplace(std::move(key), inst);
            }
        }
    };

    def->traverse_basic_blocks([&](BasicBlock *bb) noexcept {
        process_block(bb);
    });

    for (auto *inst : to_remove) {
        inst->remove_self();
    }

    return info;
}

}// namespace

namespace {

[[nodiscard]] bool early_cse_function_has_call_instruction(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    for (auto *block : def->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            if (inst->isa<CallInst>()) { return true; }
        }
    }
    return false;
}

}// namespace

EarlyCSEInfo early_cse_pass_run_on_function(Function *function) noexcept {
    if (function == nullptr || !function->is_definition()) { return {}; }
    auto *def = static_cast<FunctionDefinition *>(function);
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *attrs = nullptr;
    if (function->parent_module() != nullptr &&
        early_cse_function_has_call_instruction(def)) {
        local_attrs.analyze(function->parent_module());
        attrs = &local_attrs;
    }
    return early_cse_on_definition(def, attrs);
}

EarlyCSEInfo early_cse_pass_run_on_module(Module *module, PassReport *report) noexcept {
    EarlyCSEInfo total{};
    if (module != nullptr) {
        FunctionAttrsAnalysis attrs;
        const FunctionAttrsAnalysis *attrs_ptr = nullptr;
        if (module_has_any_call(module)) {
            attrs.analyze(module);
            attrs_ptr = &attrs;
        }
        for (auto *f : module->function_list()) {
            if (f == nullptr || !f->is_definition()) { continue; }
            auto info = early_cse_on_definition(
                static_cast<FunctionDefinition *>(f), attrs_ptr);
            total.eliminated_inst_count += info.eliminated_inst_count;
        }
    }
    if (report != nullptr) {
        report->set("early_cse_eliminated", total.eliminated_inst_count);
    }
    return total;
}

}// namespace luisa::compute::xir
