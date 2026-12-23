// Tests for the immutable Vulkan runtime-feature plan that precedes binding.

#include "ut/ut.hpp"

#include <array>
#include <cstdint>

#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>

#include "spirv_codegen/runtime_target_plan.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;

namespace {

[[nodiscard]] lc::spirv::SpirvRuntimeTargetPlanResult plan_one(
    const xir::Function *function,
    lc::spirv::SpirvBindlessResourceUsage xir_bindless,
    lc::spirv::SpirvTargetFeatures features = {}) noexcept {
    std::array functions{function};
    return lc::spirv::plan_spirv_runtime_target_contract(
        luisa::span<const xir::Function *const>{
            functions.data(), functions.size()},
        xir_bindless, features);
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "spirv_runtime_plan_uses_reachable_xir_for_bindless_heaps"_test = [] {
        constexpr lc::spirv::SpirvBindlessResourceUsage xir_usage{
            .buffer_heap = true,
            .buffer_metadata = true};
        constexpr auto expected =
            lc::spirv::target_feature::descriptor_indexing |
            lc::spirv::target_feature::runtime_descriptor_array |
            lc::spirv::target_feature::descriptor_binding_partially_bound |
            lc::spirv::target_feature::descriptor_binding_storage_buffer_update_after_bind;
        auto missing = plan_one(
            nullptr, xir_usage);
        expect(!missing.succeeded());
        expect(eq(missing.plan.required_features, expected));
        expect(eq(missing.missing_features, expected));
        expect(missing.plan.bindless_resources.buffer_heap);
        expect(missing.plan.bindless_resources.buffer_metadata);
        expect(!missing.plan.bindless_resources.texture_2d);
        expect(!missing.plan.bindless_resources.texture_3d);
        expect(eq(missing.diagnostics.size(), 4u));

        auto supported = plan_one(
            nullptr, xir_usage,
            lc::spirv::SpirvTargetFeatures::from_enabled_mask(
                expected));
        expect(supported.succeeded());
        expect(eq(supported.plan.required_features, expected));
        expect(eq(supported.missing_features, 0u));
    };

    "spirv_runtime_plan_keeps_metadata_only_queries_local"_test = [] {
        constexpr lc::spirv::SpirvBindlessResourceUsage xir_usage{
            .buffer_metadata = true};
        auto result = plan_one(nullptr, xir_usage);
        expect(result.succeeded());
        expect(!result.plan.bindless_resources.buffer_heap);
        expect(result.plan.bindless_resources.buffer_metadata);
        expect(!result.plan.bindless_resources.texture_2d);
        expect(!result.plan.bindless_resources.texture_3d);
        expect(eq(result.plan.required_features, 0u));
        expect(eq(result.missing_features, 0u));
    };

    "spirv_runtime_plan_preflights_semantic_ray_query_only"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *accel = kernel->create_resource_argument(
            Type::of<Accel>());
        auto *ray = module.create_constant_zero(Type::of<Ray>());
        auto *mask = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *trace = builder.call(
            Type::of<bool>(), ResourceQueryOp::RAY_TRACING_TRACE_ANY,
            {accel, ray, mask});
        builder.return_void();

        auto missing = plan_one(kernel, {});
        expect(!missing.succeeded());
        expect(eq(missing.missing_features,
                  lc::spirv::target_feature::ray_query));
        expect(missing.plan.uses_semantic_ray_query);
        expect(eq(missing.diagnostics.size(), 1u));
        if (!missing.diagnostics.empty()) {
            expect(missing.diagnostics.front().function == kernel);
            expect(missing.diagnostics.front().instruction == trace);
        }

        auto supported = plan_one(
            kernel, {},
            lc::spirv::SpirvTargetFeatures{
                .ray_query = true});
        expect(supported.succeeded());
        expect(eq(supported.plan.required_features,
                  lc::spirv::target_feature::ray_query));
    };

    "spirv_runtime_plan_does_not_treat_instance_queries_as_ray_traversal"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *accel = kernel->create_resource_argument(
            Type::of<Accel>());
        auto *instance = module.create_constant_zero(
            Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *user_id = builder.call(
            Type::of<uint32_t>(),
            ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID,
            {accel, instance});
        builder.return_void();

        auto result = plan_one(kernel, {});
        expect(result.succeeded());
        expect(!result.plan.uses_semantic_ray_query);
        expect(eq(result.plan.required_features, 0u));
        expect(eq(result.missing_features, 0u));
        expect(result.diagnostics.empty());
        expect(user_id != nullptr);
    };

    "spirv_runtime_plan_preflights_subgroup_extended_value_types"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *value = kernel->create_value_argument(
            Type::of<int16_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *sum = builder.call(
            Type::of<int16_t>(), ThreadGroupOp::WARP_ACTIVE_SUM,
            {value});
        builder.return_void();

        auto missing = plan_one(kernel, {});
        expect(!missing.succeeded());
        expect(eq(missing.missing_features,
                  lc::spirv::target_feature::subgroup_extended_types));
        expect(missing.plan.uses_subgroup_extended_types);
        expect(eq(missing.diagnostics.size(), 1u));
        if (!missing.diagnostics.empty()) {
            expect(missing.diagnostics.front().function == kernel);
            expect(missing.diagnostics.front().instruction == sum);
        }

        auto supported = plan_one(
            kernel, {},
            lc::spirv::SpirvTargetFeatures{
                .subgroup_extended_types = true});
        expect(supported.succeeded());
        expect(eq(supported.plan.required_features,
                  lc::spirv::target_feature::subgroup_extended_types));
    };

    "spirv_runtime_plan_preflights_device_clock"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *clock = builder.clock();
        builder.return_void();

        auto missing = plan_one(kernel, {});
        expect(!missing.succeeded());
        expect(missing.plan.uses_shader_device_clock);
        expect(eq(missing.plan.required_features,
                  lc::spirv::target_feature::shader_device_clock));
        expect(eq(missing.missing_features,
                  lc::spirv::target_feature::shader_device_clock));
        expect(eq(missing.diagnostics.size(), 1u));
        if (!missing.diagnostics.empty()) {
            expect(missing.diagnostics.front().function == kernel);
            expect(missing.diagnostics.front().instruction == clock);
        }

        auto supported = plan_one(
            kernel, {},
            lc::spirv::SpirvTargetFeatures{
                .shader_device_clock = true});
        expect(supported.succeeded());
        expect(supported.plan.uses_shader_device_clock);
        expect(eq(supported.plan.required_features,
                  lc::spirv::target_feature::shader_device_clock));
    };

    "spirv_runtime_plan_preflights_buffer_device_address"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *address = builder.call(
            Type::of<uint64_t>(),
            ResourceQueryOp::BUFFER_DEVICE_ADDRESS, {buffer});
        builder.return_void();

        constexpr auto required =
            lc::spirv::target_feature::buffer_device_address |
            lc::spirv::target_feature::shader_int64;
        auto missing = plan_one(kernel, {});
        expect(!missing.succeeded());
        expect(missing.plan.uses_buffer_device_address);
        expect(eq(missing.plan.required_features, required));
        expect(eq(missing.missing_features, required));
        expect(eq(missing.diagnostics.size(), 2u));
        for (auto &&diagnostic : missing.diagnostics) {
            expect(diagnostic.function == kernel);
            expect(diagnostic.instruction == address);
        }

        auto supported = plan_one(
            kernel, {},
            lc::spirv::SpirvTargetFeatures::from_enabled_mask(required));
        expect(supported.succeeded());
        expect(supported.plan.uses_buffer_device_address);
        expect(eq(supported.plan.required_features, required));
    };
    "spirv_runtime_plan_ext_coop_vector_long_vector_contract"_test = [] {
        for (auto n : {2u, 3u, 4u}) {
            Module module;
            auto *kernel = module.create_kernel();
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            const float one = 1.0f;
            auto *one_constant = module.create_constant(Type::of<float>(), &one);
            auto *splat = builder.call(
                Type::cooperative_vector(Type::of<float>(), n),
                ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
            builder.return_void();
            auto plan = plan_one(kernel, {}, lc::spirv::SpirvTargetFeatures{.cooperative_vector_ext = true});
            expect(plan.succeeded());
            expect(eq(plan.plan.required_features, 0u));
            expect(eq(plan.missing_features, 0u));
            expect(plan.diagnostics.empty());
        }
        for (auto n : {5u, 8u}) {
            Module module;
            auto *kernel = module.create_kernel();
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            const float one = 1.0f;
            auto *one_constant = module.create_constant(Type::of<float>(), &one);
            auto *splat = builder.call(
                Type::cooperative_vector(Type::of<float>(), n),
                ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
            builder.return_void();
            lc::spirv::SpirvTargetFeatures ext_features{};
            ext_features.cooperative_vector_ext = true;
            auto missing = plan_one(kernel, {}, ext_features);
            expect(!missing.succeeded());
            expect(eq(missing.plan.required_features, lc::spirv::target_feature::shader_long_vector));
            expect(eq(missing.missing_features, lc::spirv::target_feature::shader_long_vector));
            expect(eq(missing.diagnostics.size(), 1u));
            if (!missing.diagnostics.empty()) {
                expect(missing.diagnostics.front().function == kernel);
                expect(missing.diagnostics.front().instruction == splat);
                expect(missing.diagnostics.front().message.find("shaderLongVector") != luisa::string::npos);
            }
            ext_features.shader_long_vector = true;
            auto supported = plan_one(kernel, {}, ext_features);
            expect(supported.succeeded());
            expect(eq(supported.plan.required_features, lc::spirv::target_feature::shader_long_vector));
            expect(eq(supported.missing_features, 0u));
            expect(supported.diagnostics.empty());
            auto nv = plan_one(kernel, {}, lc::spirv::SpirvTargetFeatures{.cooperative_vector = true});
            expect(nv.succeeded());
            expect(eq(nv.plan.required_features, 0u));
            expect(nv.diagnostics.empty());
        }
    };
    "spirv_runtime_plan_ext_rejects_cooperative_vector_accumulate"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<void>()));
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        constexpr auto n = 4u;
        const float one = 1.0f;
        auto *one_constant = module.create_constant(Type::of<float>(), &one);
        auto *v = builder.call(Type::cooperative_vector(Type::of<float>(), n), ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
        auto *offset = module.create_constant_zero(Type::of<uint32_t>());
        auto *accumulate = builder.call(ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE, {buffer, offset, v});
        builder.return_void();
        auto ext = plan_one(kernel, {}, lc::spirv::SpirvTargetFeatures{.cooperative_vector_ext = true});
        expect(!ext.succeeded());
        expect(eq(ext.missing_features, 0u));
        expect(eq(ext.diagnostics.size(), 1u));
        if (!ext.diagnostics.empty()) {
            expect(ext.diagnostics.front().function == kernel);
            expect(ext.diagnostics.front().instruction == accumulate);
            expect(ext.diagnostics.front().message.find("cooperative_vector_accumulate") != luisa::string::npos);
        }
        auto nv = plan_one(kernel, {}, lc::spirv::SpirvTargetFeatures{.cooperative_vector = true});
        expect(nv.succeeded());
        expect(nv.diagnostics.empty());
        lc::spirv::SpirvTargetFeatures both{};
        both.cooperative_vector = true;
        both.cooperative_vector_ext = true;
        auto nv_precedence = plan_one(kernel, {}, both);
        expect(nv_precedence.succeeded());
        expect(nv_precedence.diagnostics.empty());
    };
    "spirv_runtime_plan_ext_rejects_fp8_matrix_multiply"_test = [] {
        using namespace lc::spirv;
        constexpr std::array ops{
            ResourceReadOp::COOPERATIVE_MUL,
            ResourceReadOp::BINDLESS_COOPERATIVE_MUL,
            ResourceReadOp::COOPERATIVE_MUL_ADD,
            ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD};
        auto run_case = [&](ResourceReadOp op, CoopRefVecType matrix_kind, bool expect_reject) {
            auto bindless = op == ResourceReadOp::BINDLESS_COOPERATIVE_MUL ||
                op == ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
            auto mul_add = op == ResourceReadOp::COOPERATIVE_MUL_ADD ||
                op == ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
            Module module;
            auto *kernel = module.create_kernel();
            auto *matrix_resource = bindless ?
                kernel->create_resource_argument(Type::of<BindlessArray>()) :
                kernel->create_resource_argument(Type::buffer(Type::of<void>()));
            auto *bias_resource = (!bindless && mul_add) ?
                kernel->create_resource_argument(Type::buffer(Type::of<void>())) : nullptr;
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            constexpr auto n = 4u;
            const float one = 1.0f;
            auto *one_constant = module.create_constant(Type::of<float>(), &one);
            auto *coop_type = Type::cooperative_vector(Type::of<float>(), n);
            auto *input = builder.call(coop_type, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
            auto *offset = module.create_constant_zero(Type::of<uint32_t>());
            const uint32_t one_u32 = 1u;
            auto *slot_one = module.create_constant(Type::of<uint32_t>(), &one_u32);
            const uint32_t interp_raw = static_cast<uint32_t>(matrix_kind);
            auto *interp = module.create_constant(Type::of<uint32_t>(), &interp_raw);
            xir::ResourceReadInst *mul = nullptr;
            if (bindless) {
                if (mul_add) {
                    mul = builder.call(coop_type, op, {matrix_resource, offset, offset, slot_one, offset, input, interp, interp});
                } else {
                    mul = builder.call(coop_type, op, {matrix_resource, offset, offset, input, interp});
                }
            } else if (mul_add) {
                mul = builder.call(coop_type, op, {matrix_resource, offset, bias_resource, offset, input, interp, interp});
            } else {
                mul = builder.call(coop_type, op, {matrix_resource, offset, input, interp});
            }
            builder.return_void();
            auto xir_bindless = bindless ?
                SpirvBindlessResourceUsage{.buffer_heap = true, .buffer_metadata = true} :
                SpirvBindlessResourceUsage{};
            SpirvTargetFeatures ext_features{};
            ext_features.cooperative_vector_ext = true;
            if (bindless) {
                ext_features.descriptor_indexing = true;
                ext_features.runtime_descriptor_array = true;
                ext_features.descriptor_binding_partially_bound = true;
                ext_features.descriptor_binding_storage_buffer_update_after_bind = true;
            }
            auto ext = plan_one(kernel, xir_bindless, ext_features);
            if (expect_reject) {
                expect(!ext.succeeded());
                expect(eq(ext.missing_features, 0u));
                expect(eq(ext.diagnostics.size(), 1u));
                if (!ext.diagnostics.empty()) {
                    expect(ext.diagnostics.front().function == kernel);
                    expect(ext.diagnostics.front().instruction == mul);
                    expect(ext.diagnostics.front().message.find("FP8 matrix interpretation") != luisa::string::npos);
                }
            } else {
                expect(ext.succeeded());
                expect(eq(ext.missing_features, 0u));
                expect(ext.diagnostics.empty());
            }
            auto check_nv = [&](bool enable_ext) {
                SpirvTargetFeatures features = ext_features;
                features.cooperative_vector = true;
                features.cooperative_vector_ext = enable_ext;
                auto nv = plan_one(kernel, xir_bindless, features);
                expect(nv.succeeded());
                expect(nv.diagnostics.empty());
            };
            check_nv(false);
            check_nv(true);
        };
        for (auto op : ops) {
            run_case(op, CoopRefVecType::FLOAT8_E4M3, true);
            run_case(op, CoopRefVecType::FLOAT8_E5M2, true);
            run_case(op, CoopRefVecType::FLOAT32, false);
        }
    };
    "spirv_runtime_plan_ext_outer_product_type_contract"_test = [] {
        using namespace lc::spirv;
        struct Case {
            CoopRefVecType vector_kind;
            CoopRefVecType matrix_kind;
            bool accepted;
        };
        constexpr std::array cases{
            Case{CoopRefVecType::FLOAT16, CoopRefVecType::FLOAT16, true},
            Case{CoopRefVecType::FLOAT16, CoopRefVecType::FLOAT32, true},
            Case{CoopRefVecType::FLOAT32, CoopRefVecType::FLOAT32, false},
            Case{CoopRefVecType::FLOAT32, CoopRefVecType::FLOAT16, false},
            Case{CoopRefVecType::FLOAT16, CoopRefVecType::INT32, false},
            Case{CoopRefVecType::FLOAT16, CoopRefVecType::FLOAT8_E4M3, false}};
        for (auto test_case : cases) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<void>()));
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            constexpr auto n = 4u;
            auto vector_element = test_case.vector_kind == CoopRefVecType::FLOAT16 ?
                Type::of<half>() : Type::of<float>();
            auto *vector_constant = [&]() {
                if (test_case.vector_kind == CoopRefVecType::FLOAT16) {
                    const uint16_t one_bits = 0x3c00u;
                    return module.create_constant(Type::of<half>(), &one_bits);
                }
                const float one = 1.0f;
                return module.create_constant(Type::of<float>(), &one);
            }();
            auto *a = builder.call(Type::cooperative_vector(vector_element, n), ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {vector_constant});
            auto *b = builder.call(Type::cooperative_vector(vector_element, n), ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {vector_constant});
            auto *offset = module.create_constant_zero(Type::of<uint32_t>());
            const uint32_t interp_raw = static_cast<uint32_t>(test_case.matrix_kind);
            auto *interp = module.create_constant(Type::of<uint32_t>(), &interp_raw);
            auto *outer = builder.call(ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE, {buffer, offset, a, b, interp});
            builder.return_void();
            auto ext = plan_one(kernel, {}, SpirvTargetFeatures{.cooperative_vector_ext = true});
            if (test_case.accepted) {
                expect(ext.succeeded());
                expect(eq(ext.plan.required_features, 0u));
                expect(ext.diagnostics.empty());
            } else {
                expect(!ext.succeeded());
                expect(eq(ext.missing_features, 0u));
                expect(eq(ext.diagnostics.size(), 1u));
                if (!ext.diagnostics.empty()) {
                    expect(ext.diagnostics.front().function == kernel);
                    expect(ext.diagnostics.front().instruction == outer);
                    expect(ext.diagnostics.front().message.find("outer product requires Float16") != luisa::string::npos);
                }
            }
            SpirvTargetFeatures nv_features{.cooperative_vector = true};
            auto nv = plan_one(kernel, {}, nv_features);
            expect(nv.succeeded());
            expect(nv.diagnostics.empty());
            nv_features.cooperative_vector_ext = true;
            auto nv_precedence = plan_one(kernel, {}, nv_features);
            expect(nv_precedence.succeeded());
            expect(nv_precedence.diagnostics.empty());
        }
    };
}
