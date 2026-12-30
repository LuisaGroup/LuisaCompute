#pragma once

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>

namespace luisa::compute::xir {

// Duplicate a direct, non-recursive definition in its original module.
// Callers supply an empty map and may use the resolved operands to specialize
// the clone. Function, argument and block metadata are copied exactly once.
[[nodiscard]] inline CallableFunction *clone_callable_function(
    Module *module,
    CallableFunction *source,
    luisa::string_view suffix,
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
    for (auto *metadata : source->metadata_list()) {
        cloned->metadata_list().push_front(metadata->clone());
    }
    cloned->set_name(luisa::format("{}_{}", source->name().value_or("callable"), suffix));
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
        for (auto *metadata : arg->metadata_list()) {
            new_arg->metadata_list().push_front(metadata->clone());
        }
        mapping.try_emplace(arg, new_arg);
    }
    luisa::vector<BasicBlock *> source_blocks;
    for (auto *block : source->basic_blocks()) {
        auto *new_block = cloned->create_basic_block();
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

}// namespace luisa::compute::xir
