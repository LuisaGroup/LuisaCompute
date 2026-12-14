#include "layout.h"

#include <luisa/core/stl/format.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/resource.h>

#include "../../argument_block_layout.h"
#include "type.h"

namespace lc::dxil {

namespace {

using luisa::compute::Function;
using luisa::compute::Type;

// The HLSL `_Args` struct (and therefore the runtime encoder) keeps only the
// "cbuffer" arguments in the linear block; every resource handle is bound
// separately, so it contributes no bytes. The opaque `IndirectDispatchBuffer` is a
// bound descriptor (`SavedArgument::struct_size == 0`), so it contributes none
// either - its capacity travels in the trailer instead.
[[nodiscard]] bool is_argument_block_member(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (is_indirect_dispatch_buffer_type(type)) { return false; }
    switch (type->tag()) {
        case Type::Tag::BUFFER:
        case Type::Tag::TEXTURE:
        case Type::Tag::BINDLESS_ARRAY:
        case Type::Tag::ACCEL: return false;
        default: return true;
    }
}

// The resource kinds that own a trailer word: buffer, bindless array, acceleration
// structure, direct texture (whose word carries its view base mip), and the
// indirect dispatch buffer (whose word carries its *slot capacity*).
[[nodiscard]] bool owns_trailer_word(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (is_indirect_dispatch_buffer_type(type)) { return true; }
    switch (type->tag()) {
        case Type::Tag::BUFFER:
        case Type::Tag::TEXTURE:
        case Type::Tag::BINDLESS_ARRAY:
        case Type::Tag::ACCEL: return true;
        default: return false;
    }
}

}// namespace

size_t count_resource_trailer_words(Function kernel) noexcept {
    if (!kernel) { return 0u; }
    // Only the unbound (dispatch-site) arguments own a validation word: the DX
    // runtime disables validation collection while it visits the shader's captured
    // `arg_bindings()` and enables it again for `cmd->arguments()`, and the unbound
    // span is exactly that suffix of the AST argument list.
    auto count = size_t{0u};
    for (auto argument : kernel.unbound_arguments()) {
        if (owns_trailer_word(argument.type())) { ++count; }
    }
    return count;
}

bool module_has_direct_size_query(const xir::Module *module) noexcept {
    if (module == nullptr) { return false; }
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        for (auto *block : definition->basic_blocks()) {
            {
                for (auto *instruction : block->instructions()) {
                    if (instruction->derived_instruction_tag() !=
                        xir::DerivedInstructionTag::RESOURCE_QUERY) {
                        continue;
                    }
                    auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
                    switch (query->op()) {
                        case xir::ResourceQueryOp::BUFFER_SIZE:
                        case xir::ResourceQueryOp::BYTE_BUFFER_SIZE:
                        case xir::ResourceQueryOp::ACCEL_SIZE: return true;
                        default: break;
                    }
                }
            }
        }
    }
    return false;
}

bool module_has_direct_texture_gradient(const xir::Module *module) noexcept {
    if (module == nullptr) { return false; }
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        for (auto *block : definition->basic_blocks()) {
            for (auto *instruction : block->instructions()) {
                if (instruction->derived_instruction_tag() !=
                    xir::DerivedInstructionTag::RESOURCE_QUERY) {
                    continue;
                }
                switch (static_cast<const xir::ResourceQueryInst *>(instruction)->op()) {
                    case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
                    case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
                    case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
                    case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
                        return true;
                    default: break;
                }
            }
        }
    }
    return false;
}

bool module_has_indirect_dispatch_write(const xir::Module *module) noexcept {
    if (module == nullptr) { return false; }
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        for (auto *block : definition->basic_blocks()) {
            for (auto *instruction : block->instructions()) {
                if (instruction->derived_instruction_tag() !=
                    xir::DerivedInstructionTag::RESOURCE_WRITE) {
                    continue;
                }
                auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
                switch (write->op()) {
                    case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT:
                    case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL: return true;
                    default: break;
                }
            }
        }
    }
    return false;
}

DxilUniformPlan plan_argument_block(Function kernel, size_t validation_word_count) noexcept {
    DxilUniformPlan plan;
    plan.validation_word_count = validation_word_count;
    if (!kernel) {
        plan.valid = false;
        plan.diagnostic = "_Global layout requires a non-empty AST kernel";
        return plan;
    }
    auto arguments = kernel.arguments();
    auto required_words = count_resource_trailer_words(kernel);
    if (validation_word_count != 0u && validation_word_count != required_words) {
        plan.valid = false;
        plan.diagnostic = luisa::format(
            "the resource trailer needs exactly one word per buffer, texture, "
            "bindless array and acceleration structure argument ({}), but {} word(s) were "
            "requested",
            required_words, validation_word_count);
        return plan;
    }
    auto layout = lc::ArgumentBlockLayout{};
    plan.placements.reserve(arguments.size());
    for (auto i = 0u; i < arguments.size(); ++i) {
        auto argument = arguments[i];
        auto type = argument.type();
        if (!is_argument_block_member(type)) { continue; }
        if (type == nullptr || type->size() == 0u) {
            plan.valid = false;
            plan.diagnostic = luisa::format(
                "kernel argument {} has no inline representation", i);
            return plan;
        }
        auto alignment = type->alignment();
        auto offset = size_t{0u};
        if (!layout.append(type->size(), alignment, offset)) {
            plan.valid = false;
            plan.diagnostic = luisa::format(
                "_Global layout failed for argument {} (type '{}'): {}",
                i, type->description(),
                lc::argument_block_layout_status_name(layout.status()));
            return plan;
        }
        plan.placements.emplace_back(DxilUniformArgPlacement{
            .ast_arg_index = i,
            .byte_offset = offset,
            .type = type});
    }
    // Optional trailing resource-validation words (4-byte each). They trail *all*
    // uniform bytes, exactly like the host encoder flushes `pending_validations`.
    if (validation_word_count != 0u) {
        auto trailer = lc::ArgumentBlockTrailerLayout{
            .metadata_count = 0u,
            .metadata_stride = 0u,
            .metadata_alignment = 1u,
            .validation_count = validation_word_count,
            .validation_stride = sizeof(uint32_t),
            .validation_alignment = alignof(uint32_t),
            .word_alignment = sizeof(uint32_t)};
        auto placement = lc::ArgumentBlockTrailerPlacement{};
        if (!layout.append_trailers(trailer, placement)) {
            plan.valid = false;
            plan.diagnostic = luisa::format(
                "_Global validation trailer failed: {}",
                lc::argument_block_layout_status_name(layout.status()));
            return plan;
        }
        plan.validation_offset_bytes = placement.validation_offset;
        // The host appends one word per *unbound* argument, in AST argument order
        // (`LCCmdBuffer::pending_validations`), so the assignment starts at the end
        // of the captured bindings.
        auto word_index = size_t{0u};
        auto first_unbound = kernel.bound_arguments().size();
        for (auto i = first_unbound; i < arguments.size(); ++i) {
            if (!owns_trailer_word(arguments[i].type())) { continue; }
            plan.trailer_words.emplace_back(DxilTrailerWordPlacement{
                .ast_arg_index = i,
                .byte_offset = placement.validation_offset +
                               word_index * sizeof(uint32_t)});
            ++word_index;
        }
        if (word_index != validation_word_count) {
            plan.valid = false;
            plan.diagnostic = luisa::format(
                "internal error: {} trailer word(s) were assigned but {} were "
                "requested",
                word_index, validation_word_count);
            return plan;
        }
    }
    if (!layout.finalize_words(sizeof(uint32_t))) {
        plan.valid = false;
        plan.diagnostic = luisa::format(
            "_Global word alignment failed: {}",
            lc::argument_block_layout_status_name(layout.status()));
        return plan;
    }
    plan.total_size_bytes = layout.size();
    return plan;
}

}// namespace lc::dxil