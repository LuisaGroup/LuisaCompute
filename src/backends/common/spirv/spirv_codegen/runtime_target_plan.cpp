#include "runtime_target_plan.h"

#include "argument_usage.h"
#include "structural_closure.h"

#include <luisa/ast/type.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>

namespace lc::spirv {

using namespace luisa;
using namespace luisa::compute;

namespace {

[[nodiscard]] bool spirv_type_requires_long_vector_ext(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    switch (type->tag()) {
        case Type::Tag::COOPERATIVE_VECTOR:
            return type->dimension() < 2u || type->dimension() > 4u;
        case Type::Tag::VECTOR:
        case Type::Tag::MATRIX:
        case Type::Tag::ARRAY:
        case Type::Tag::BUFFER:
            return spirv_type_requires_long_vector_ext(type->element());
        case Type::Tag::STRUCTURE:
            for (auto *member : type->members()) {
                if (spirv_type_requires_long_vector_ext(member)) { return true; }
            }
            return false;
        default: return false;
    }
}

[[nodiscard]] bool spirv_decode_cooperative_interpretation(
    const xir::Value *value, CoopRefVecType &kind) noexcept {
    uint64_t raw = 0u;
    if (value == nullptr ||
                !xir::try_decode_constant_nonnegative_integer(value, raw) ||
                raw > static_cast<uint64_t>(CoopRefVecType::FLOAT8_E5M2)) {
        return false;
    }
    kind = static_cast<CoopRefVecType>(raw);
    return true;
}

[[nodiscard]] bool thread_group_op_uses_value_type(
    xir::ThreadGroupOp op) noexcept {
    switch (op) {
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
        case xir::ThreadGroupOp::WARP_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT:
        case xir::ThreadGroupOp::WARP_READ_LANE:
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case xir::ThreadGroupOp::WARP_BROADCAST:
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
        case xir::ThreadGroupOp::WARP_MATCH_ANY:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
        case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
        case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case xir::ThreadGroupOp::WARP_ROTATE:
            return true;
        default: return false;
    }
}

// bfloat16 has no native subgroup value instruction on Vulkan; value-moving
// operations bitcast to i16 and therefore need shaderSubgroupExtendedTypes +
// shaderInt16. Arithmetic/comparison operations widen to float32 and do not.
[[nodiscard]] bool thread_group_op_bitcasts_bfloat16(
    xir::ThreadGroupOp op) noexcept {
    switch (op) {
        case xir::ThreadGroupOp::WARP_BROADCAST:
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case xir::ThreadGroupOp::WARP_READ_LANE:
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case xir::ThreadGroupOp::WARP_MATCH_ANY:
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case xir::ThreadGroupOp::WARP_ROTATE:
            return true;
        default: return false;
    }
}

}// namespace

bool spirv_subgroup_type_requires_extended_types(
    const Type *type) noexcept {
    while (type != nullptr &&
           (type->is_vector() || type->is_matrix())) {
        type = type->element();
    }
    // The 4-bit quantized types INT4/FP4_E2M1 share Type::is_scalar() but have
    // no SPIR-V scalar value representation and no subgroup instruction. Treat
    // them as fail-closed here as well (defense in depth for callers that
    // bypassed dialect validation); codegen rejects them outright in
    // `_require_subgroup_type` and the runtime plan emits a direct diagnostic.
    return type != nullptr &&
           (type->is_int8() || type->is_uint8() ||
            type->is_int16() || type->is_uint16() ||
            type->is_int64() || type->is_uint64() ||
            type->is_float16() || type->is_int4() || type->is_fp4());
}

SpirvRuntimeTargetPlanResult plan_spirv_runtime_target_contract(
    luisa::span<const xir::Function *const> functions,
    SpirvBindlessResourceUsage xir_bindless,
    const SpirvTargetFeatures &features) noexcept {
    SpirvRuntimeTargetPlanResult result;
    result.plan.bindless_resources = xir_bindless;

    const xir::Function *ray_function = nullptr;
    const xir::Instruction *ray_instruction = nullptr;
    const xir::Function *subgroup_function = nullptr;
    const xir::Instruction *subgroup_instruction = nullptr;
    const xir::Function *clock_function = nullptr;
    const xir::Instruction *clock_instruction = nullptr;
    const xir::Function *device_address_function = nullptr;
    const xir::Instruction *device_address_instruction = nullptr;
    const bool uses_ext_cooperative_vector =
        !features.cooperative_vector && features.cooperative_vector_ext;
    const xir::Function *long_vector_function = nullptr;
    const xir::Instruction *long_vector_instruction = nullptr;
    for (auto *function : functions) {
        if (function == nullptr || !function->is_definition()) { continue; }
        if (uses_ext_cooperative_vector) {
            for (auto *argument : function->arguments()) {
                if (argument != nullptr &&
                    spirv_type_requires_long_vector_ext(argument->type())) {
                    result.plan.required_features |=
                        target_feature::shader_long_vector;
                    if (long_vector_function == nullptr) {
                        long_vector_function = function;
                    }
                }
            }
        }
        traverse_spirv_codegen_structural_instructions(
            function->definition(),
            [&](const xir::Instruction *instruction) noexcept {
                if (instruction == nullptr) { return; }
                if (uses_ext_cooperative_vector) {
                    auto inspect_long_vector_type =
                        [&](const Type *type) noexcept {
                            if (!spirv_type_requires_long_vector_ext(type)) {
                                return;
                            }
                            result.plan.required_features |=
                                target_feature::shader_long_vector;
                            if (long_vector_function == nullptr) {
                                long_vector_function = function;
                                long_vector_instruction = instruction;
                            }
                        };
                    inspect_long_vector_type(instruction->type());
                    for (auto i = size_t{0u}; i < instruction->operand_count(); ++i) {
                        if (auto *operand = instruction->operand(i)) {
                            inspect_long_vector_type(operand->type());
                        }
                    }
                    if (instruction->isa<xir::ResourceReadInst>()) {
                        auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
                        auto op = read->op();
                        auto bindless = op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL ||
                                    op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
                        auto mul_add = op == xir::ResourceReadOp::COOPERATIVE_MUL_ADD ||
                                   op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
                        auto mul = op == xir::ResourceReadOp::COOPERATIVE_MUL ||
                                 op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL ||
                                 mul_add;
                        if (mul) {
                            auto input_index = bindless ? (mul_add ? 5u : 3u) : (mul_add ? 4u : 2u);
                            auto interp_index = input_index + 1u;
                            CoopRefVecType kind{};
                            if (read->operand_count() > interp_index &&
                                spirv_decode_cooperative_interpretation(read->operand(interp_index), kind) &&
                                (kind == CoopRefVecType::FLOAT8_E4M3 ||
                                kind == CoopRefVecType::FLOAT8_E5M2)) {
                                result.diagnostics.emplace_back(SpirvRuntimeTargetDiagnostic{
                                    .function = function,
                                    .instruction = instruction,
                                    .feature = 0u,
                                    .message = "SPV_EXT_cooperative_vector matrix multiply with an "
                                                "FP8 matrix interpretation cannot use the canonical RowMajorEXT "
                                                "(Vulkan requires InferencingOptimalEXT or TrainingOptimalEXT)."});
                            }
                        }
                    }
                    if (instruction->isa<xir::ResourceWriteInst>()) {
                        auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
                        if (write->op() == xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE) {
                            result.diagnostics.emplace_back(SpirvRuntimeTargetDiagnostic{
                                .function = function,
                                .instruction = instruction,
                                .feature = 0u,
                                .message = "SPV_EXT_cooperative_vector lowering does not support "
                                            "cooperative_vector_accumulate (there is no EXT reduce-sum-accumulate "
                                            "instruction)."});
                        } else if (write->op() == xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE &&
                                             write->operand_count() == 5u) {
                            auto *a = write->operand(2);
                            auto *b = write->operand(3);
                            auto is_float16_vector = [](const xir::Value *value) noexcept {
                                return value != nullptr && value->type() != nullptr &&
                                        value->type()->is_cooperative_vector() &&
                                        value->type()->element() != nullptr &&
                                        value->type()->element()->is_float16();
                            };
                            CoopRefVecType kind{};
                            auto matrix_kind_ok =
                                spirv_decode_cooperative_interpretation(write->operand(4), kind) &&
                                (kind == CoopRefVecType::FLOAT16 || kind == CoopRefVecType::FLOAT32);
                            if (!is_float16_vector(a) || !is_float16_vector(b) || !matrix_kind_ok) {
                                result.diagnostics.emplace_back(SpirvRuntimeTargetDiagnostic{
                                    .function = function,
                                    .instruction = instruction,
                                    .feature = 0u,
                                    .message = "SPV_EXT_cooperative_vector outer product requires Float16 "
                                                "A/B vectors and a Float16 or Float32 accumulator matrix."});
                            }
                        }
                    }
                }
                if (!result.plan.uses_semantic_ray_query) {
                    auto tag = instruction->derived_instruction_tag();
                    auto is_ray_query_instruction =
                        tag == xir::DerivedInstructionTag::RAY_QUERY_LOOP ||
                        tag == xir::DerivedInstructionTag::RAY_QUERY_DISPATCH ||
                        tag == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ ||
                        tag == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE ||
                        tag == xir::DerivedInstructionTag::RAY_QUERY_PIPELINE;
                    if (instruction->isa<xir::ResourceQueryInst>()) {
                        is_ray_query_instruction |=
                            spirv_resource_query_requires_accel_traversal_descriptor(
                                static_cast<const xir::ResourceQueryInst *>(instruction)->op());
                    }
                    if (is_ray_query_instruction) {
                        result.plan.uses_semantic_ray_query = true;
                        ray_function = function;
                        ray_instruction = instruction;
                    }
                }
                if (instruction->isa<xir::ThreadGroupInst>()) {
                    auto *thread_group =
                        static_cast<const xir::ThreadGroupInst *>(instruction);
                    if (thread_group_op_uses_value_type(thread_group->op()) &&
                        thread_group->operand_count() != 0u &&
                        thread_group->operand(0u) != nullptr) {
                        auto *value_type = thread_group->operand(0u)->type();
                        auto *scalar = value_type;
                        while (scalar != nullptr &&
                               (scalar->is_vector() || scalar->is_matrix())) {
                            scalar = scalar->element();
                        }
                        if (scalar != nullptr &&
                            (scalar->is_int4() || scalar->is_fp4())) {
                            result.diagnostics.emplace_back(
                                SpirvRuntimeTargetDiagnostic{
                                    .function = function,
                                    .instruction = instruction,
                                    .feature = 0u,
                                    .message = luisa::format(
                                        "Subgroup operation '{}' does not support "
                                        "the 4-bit quantized type {}; INT4 and "
                                        "FP4_E2M1 have no Vulkan subgroup value "
                                        "representation.",
                                        xir::to_string(thread_group->op()),
                                        scalar->description())});
                        } else if (!result.plan.uses_subgroup_extended_types &&
                                   (spirv_subgroup_type_requires_extended_types(
                                        value_type) ||
                                    (scalar != nullptr &&
                                     scalar->is_bfloat16() &&
                                     thread_group_op_bitcasts_bfloat16(
                                         thread_group->op())))) {
                            result.plan.uses_subgroup_extended_types = true;
                            subgroup_function = function;
                            subgroup_instruction = instruction;
                        }
                    }
                }
                if (!result.plan.uses_shader_device_clock &&
                    instruction->derived_instruction_tag() ==
                        xir::DerivedInstructionTag::CLOCK) {
                    result.plan.uses_shader_device_clock = true;
                    clock_function = function;
                    clock_instruction = instruction;
                }
                if (!result.plan.uses_buffer_device_address &&
                    instruction->isa<xir::ResourceQueryInst>()) {
                    auto op = static_cast<const xir::ResourceQueryInst *>(
                                  instruction)
                                  ->op();
                    if (op == xir::ResourceQueryOp::BUFFER_DEVICE_ADDRESS ||
                        op == xir::ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS) {
                        result.plan.uses_buffer_device_address = true;
                        device_address_function = function;
                        device_address_instruction = instruction;
                    }
                }
            });
    }

    auto uses_sampled_heap =
        result.plan.bindless_resources.texture_2d ||
        result.plan.bindless_resources.texture_3d;
    if (uses_sampled_heap ||
        result.plan.bindless_resources.buffer_heap) {
        result.plan.required_features |=
            target_feature::descriptor_indexing |
            target_feature::runtime_descriptor_array |
            target_feature::descriptor_binding_partially_bound;
    }
    if (uses_sampled_heap) {
        result.plan.required_features |=
            target_feature::descriptor_binding_sampled_image_update_after_bind;
    }
    if (result.plan.bindless_resources.buffer_heap) {
        result.plan.required_features |=
            target_feature::descriptor_binding_storage_buffer_update_after_bind;
    }
    if (result.plan.uses_semantic_ray_query) {
        result.plan.required_features |= target_feature::ray_query;
    }
    if (result.plan.uses_subgroup_extended_types) {
        result.plan.required_features |=
            target_feature::subgroup_extended_types;
    }
    if (result.plan.uses_shader_device_clock) {
        result.plan.required_features |=
            target_feature::shader_device_clock;
    }
    if (result.plan.uses_buffer_device_address) {
        result.plan.required_features |=
            target_feature::buffer_device_address |
            target_feature::shader_int64;
    }

    result.missing_features =
        result.plan.required_features & ~features.enabled_mask();
    for (auto feature : list_spirv_target_features(
             result.missing_features)) {
        auto semantic_ray = feature.bit == target_feature::ray_query;
        auto subgroup_extended =
            feature.bit == target_feature::subgroup_extended_types;
        auto shader_clock =
            feature.bit == target_feature::shader_device_clock;
        auto device_address =
            feature.bit == target_feature::buffer_device_address ||
            (feature.bit == target_feature::shader_int64 &&
             result.plan.uses_buffer_device_address);
        auto long_vector =
            feature.bit == target_feature::shader_long_vector;
        result.diagnostics.emplace_back(
            SpirvRuntimeTargetDiagnostic{
                .function = semantic_ray ? ray_function :
                            subgroup_extended ? subgroup_function :
                            shader_clock ? clock_function :
                            device_address ? device_address_function :
                            long_vector ? long_vector_function :
                                                nullptr,
                .instruction = semantic_ray ? ray_instruction :
                               subgroup_extended ? subgroup_instruction :
                               shader_clock ? clock_instruction :
                               device_address ? device_address_instruction :
                               long_vector ? long_vector_instruction :
                                                   nullptr,
                .feature = feature.bit,
                .message = luisa::format(
                    "Native XIR-to-SPIR-V runtime target plan requires feature '{}'.",
                    feature.name)});
    }
    return result;
}

}// namespace lc::spirv
