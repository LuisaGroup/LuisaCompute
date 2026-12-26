// Test for exact-XIR bindless resource usage at the native SPIR-V ABI boundary.
// This test covers:
// - XIR bindless usage that is absent from the ABI-identical AST function
// - unbounded buffer/texture heaps and bindless buffer-view metadata
// - Vulkan 1.2 validation of the resulting native SPIR-V module

#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp11>
#include <unordered_set>

#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/optional.h>

#include "spirv_codegen/bindless_usage.h"
#include "spirv_codegen/entry.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void set_environment_variable(const char *name,
                              const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

class ScopedEnvironmentVariable {
private:
    const char *_name;
    luisa::optional<std::string> _previous;

public:
    ScopedEnvironmentVariable(const char *name,
                              const char *value) noexcept
        : _name{name} {
        if (auto previous = std::getenv(name)) {
            _previous.emplace(previous);
        }
        set_environment_variable(name, value);
    }
    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(
            _name, _previous ? _previous->c_str() : nullptr);
    }
    ScopedEnvironmentVariable(
        const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(
        const ScopedEnvironmentVariable &) = delete;
};

[[nodiscard]] size_t count_properties(
    luisa::span<const lc::spirv::Property> properties,
    lc::spirv::ShaderVariableType type,
    uint32_t array_size) noexcept {
    return static_cast<size_t>(std::ranges::count_if(
        properties, [=](auto &&property) noexcept {
            return property.type == type &&
                   property.array_size == array_size;
        }));
}

[[nodiscard]] const lc::spirv::Property *find_property(
    luisa::span<const lc::spirv::Property> properties,
    lc::spirv::ShaderVariableType type,
    uint32_t array_size) noexcept {
    auto iter = std::ranges::find_if(
        properties, [=](auto &&property) noexcept {
            return property.type == type &&
                   property.array_size == array_size;
        });
    return iter == properties.end() ? nullptr : &*iter;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "spirv_bindless_xir_usage_classifies_metadata_only_buffer_queries"_test = [] {
        auto buffer_size = lc::spirv::spirv_bindless_resource_usage(
            ResourceQueryOp::BINDLESS_BUFFER_SIZE);
        auto byte_buffer_size = lc::spirv::spirv_bindless_resource_usage(
            ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE);
        expect(!buffer_size.buffer_heap);
        expect(buffer_size.buffer_metadata);
        expect(!byte_buffer_size.buffer_heap);
        expect(byte_buffer_size.buffer_metadata);
        expect(!buffer_size.texture_2d && !buffer_size.texture_3d);
        expect(!byte_buffer_size.texture_2d &&
               !byte_buffer_size.texture_3d);

        constexpr BindlessResourceAccess typed{.typed = true};
        auto typed_buffer_size =
            lc::spirv::spirv_bindless_resource_usage(
                ResourceQueryOp::BINDLESS_BUFFER_SIZE, typed);
        auto typed_byte_buffer_size =
            lc::spirv::spirv_bindless_resource_usage(
                ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE, typed);
        auto typed_device_address =
            lc::spirv::spirv_bindless_resource_usage(
                ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS, typed);
        // Typed and untyped buffer access share one metadata record: it carries
        // the descriptor index, the byte bias and the 64-bit device address, so
        // a typed size/bias query still binds the per-array metadata descriptor
        // even though the length itself is read from the slot record.
        expect(!typed_buffer_size.buffer_heap &&
               typed_buffer_size.buffer_metadata);
        expect(!typed_byte_buffer_size.buffer_heap &&
               typed_byte_buffer_size.buffer_metadata);
        expect(!typed_device_address.buffer_heap &&
               typed_device_address.buffer_metadata)
            << "typed and untyped buffer access share the per-array metadata "
               "record (descriptor index, bias and device address)";
    };

    "spirv_bindless_xir_usage_typed_buffers_share_the_untyped_metadata_record"_test = [] {
        // The typed descriptor index and byte bias live in the per-array
        // metadata record, so typed and untyped buffer access share one layout
        // and must classify exactly alike.
        constexpr BindlessResourceAccess typed{.typed = true};
        constexpr BindlessResourceAccess untyped{};
        constexpr std::array reads{
            ResourceReadOp::BINDLESS_BUFFER_READ,
            ResourceReadOp::BINDLESS_BYTE_BUFFER_READ,
            ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD};
        constexpr std::array writes{
            ResourceWriteOp::BINDLESS_BUFFER_WRITE,
            ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE,
            ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE};
        auto expect_same_descriptors =
            [](lc::spirv::SpirvBindlessResourceUsage typed_usage,
               lc::spirv::SpirvBindlessResourceUsage untyped_usage,
               luisa::string_view label) noexcept {
                expect(typed_usage.buffer_heap) << label;
                expect(typed_usage.buffer_metadata) << label;
                expect(typed_usage.buffer_heap == untyped_usage.buffer_heap)
                    << label;
                expect(typed_usage.buffer_write == untyped_usage.buffer_write)
                    << label;
                expect(typed_usage.buffer_metadata ==
                       untyped_usage.buffer_metadata)
                    << label;
                expect(typed_usage.texture_2d == untyped_usage.texture_2d &&
                       typed_usage.texture_3d == untyped_usage.texture_3d)
                    << label;
            };
        for (auto op : reads) {
            expect(!lc::spirv::spirv_bindless_resource_usage(op, typed).buffer_write);
            expect_same_descriptors(
                lc::spirv::spirv_bindless_resource_usage(op, typed),
                lc::spirv::spirv_bindless_resource_usage(op, untyped),
                "typed and untyped reads must bind the same descriptors");
        }
        for (auto op : writes) {
            auto usage = lc::spirv::spirv_bindless_resource_usage(op, typed);
            expect(usage.buffer_write);
            // A subsequent read must not restore NonWritable on aliases.
            lc::spirv::SpirvBindlessResourceUsage merged{};
            merged.merge(usage);
            merged.merge(lc::spirv::spirv_bindless_resource_usage(ResourceReadOp::BINDLESS_BUFFER_READ));
            expect(merged.buffer_write);
            expect_same_descriptors(
                usage,
                lc::spirv::spirv_bindless_resource_usage(op, untyped),
                "typed and untyped writes must bind the same descriptors");
        }
    };

    "spirv_bindless_xir_usage_classifies_every_supported_resource_domain"_test = [] {
        auto expect_domain = [](lc::spirv::SpirvBindlessResourceUsage usage,
                                bool buffer_heap, bool buffer_metadata,
                                bool texture_2d,
                                bool texture_3d) noexcept {
            expect(usage.buffer_heap == buffer_heap);
            expect(usage.buffer_metadata == buffer_metadata);
            expect(usage.texture_2d == texture_2d);
            expect(usage.texture_3d == texture_3d);
        };
        constexpr std::array buffer_queries{
            ResourceQueryOp::BINDLESS_BUFFER_SIZE,
            ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE,
            ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS};
        constexpr std::array texture_2d_queries{
            ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,
            ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER};
        constexpr std::array texture_3d_queries{
            ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER,
            ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER};
        for (auto op : buffer_queries) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                false, true, false, false);
        }
        for (auto op : texture_2d_queries) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                false, false, true, false);
        }
        for (auto op : texture_3d_queries) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                false, false, false, true);
        }

        constexpr std::array buffer_reads{
            ResourceReadOp::BINDLESS_BUFFER_READ,
            ResourceReadOp::BINDLESS_BYTE_BUFFER_READ};
        constexpr std::array texture_2d_reads{
            ResourceReadOp::BINDLESS_TEXTURE2D_READ,
            ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL};
        constexpr std::array texture_3d_reads{
            ResourceReadOp::BINDLESS_TEXTURE3D_READ,
            ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL};
        for (auto op : buffer_reads) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                true, true, false, false);
        }
        for (auto op : texture_2d_reads) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                false, false, true, false);
        }
        for (auto op : texture_3d_reads) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                false, false, false, true);
        }

        constexpr std::array buffer_writes{
            ResourceWriteOp::BINDLESS_BUFFER_WRITE,
            ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE};
        for (auto op : buffer_writes) {
            expect_domain(
                lc::spirv::spirv_bindless_resource_usage(op),
                true, true, false, false);
        }

        expect_domain(lc::spirv::spirv_bindless_resource_usage(
                          ResourceQueryOp::TEXTURE2D_SAMPLE),
                      false, false, false, false);
        expect_domain(lc::spirv::spirv_bindless_resource_usage(
                          ResourceReadOp::BUFFER_READ),
                      false, false, false, false);
        expect_domain(lc::spirv::spirv_bindless_resource_usage(
                          ResourceWriteOp::TEXTURE2D_WRITE),
                      false, false, false, false);
    };

    "spirv_bindless_size_only_uses_exact_per_argument_local_metadata"_test = [] {
        Kernel1D ast_kernel = [](BindlessVar, BindlessVar) noexcept {};
        auto ast_function = ast_kernel.function()->function();

        Module module;
        auto *xir_kernel = module.create_kernel();
        xir_kernel->set_block_size(ast_function.block_size());
        static_cast<void>(xir_kernel->create_resource_argument(
            Type::from("bindless_array")));
        auto *used_bindless = xir_kernel->create_resource_argument(
            Type::from("bindless_array"));
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(xir_kernel->create_body_block());
        static_cast<void>(builder.call(
            Type::of<uint32_t>(),
            ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE,
            {used_bindless, zero}));
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        auto result = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_function, &module,
            ShaderOption{.enable_cache = false}, {});

        expect(!result.useBufferBindless);
        expect(!result.useTex2DBindless);
        expect(!result.useTex3DBindless);
        expect(eq(result.required_target_features, 0u));
        constexpr auto unbounded =
            std::numeric_limits<uint32_t>::max();
        auto properties = luisa::span{
            result.properties.data(), result.properties.size()};
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SRVBufferHeap,
                      unbounded),
                  0u));
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::StructuredBuffer,
                      1u),
                  2u));
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SPIRVBindlessBufferMetadata,
                      1u),
                  1u));
        auto *metadata = find_property(
            properties,
            lc::spirv::ShaderVariableType::SPIRVBindlessBufferMetadata,
            1u);
        expect(metadata != nullptr &&
               metadata->space_index == 0u &&
               metadata->register_index == 2u);

        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        expect(tools.Validate(
            result.spv_bin.data(), result.spv_bin.size()));
    };

    "spirv_typed_bindless_size_binds_the_shared_metadata_descriptor"_test = [] {
        Kernel1D ast_kernel = [](BindlessVar) noexcept {};
        auto ast_function = ast_kernel.function()->function();

        Module module;
        auto *xir_kernel = module.create_kernel();
        xir_kernel->set_block_size(ast_function.block_size());
        auto *bindless = xir_kernel->create_resource_argument(
            Type::from("bindless_array"));
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(xir_kernel->create_body_block());
        static_cast<void>(builder.call(
            Type::of<uint32_t>(),
            ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE,
            {bindless, zero}, {.typed = true}));
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        auto result = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_function, &module,
            ShaderOption{.enable_cache = false}, {});

        expect(!result.useBufferBindless);
        auto properties = luisa::span{
            result.properties.data(), result.properties.size()};
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::StructuredBuffer,
                      1u),
                  1u));
        // The length is read from the four-word slot record, but the typed
        // descriptor index and byte bias come from the per-array metadata
        // record that typed and untyped access share, so that descriptor has to
        // be bound as well.
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SPIRVBindlessBufferMetadata,
                      1u),
                  1u))
            << "typed size must bind the shared per-array metadata record";

        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        expect(tools.Validate(
            result.spv_bin.data(), result.spv_bin.size()));
    };

    "spirv_bindless_device_address_uses_metadata_without_buffer_heap"_test = [] {
        Kernel1D ast_kernel = [](BindlessVar) noexcept {};
        auto ast_function = ast_kernel.function()->function();

        Module module;
        auto *xir_kernel = module.create_kernel();
        xir_kernel->set_block_size(ast_function.block_size());
        auto *bindless = xir_kernel->create_resource_argument(
            Type::from("bindless_array"));
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(xir_kernel->create_body_block());
        static_cast<void>(builder.call(
            Type::of<uint64_t>(),
            ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS,
            {bindless, zero}));
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        constexpr auto required =
            lc::spirv::target_feature::buffer_device_address |
            lc::spirv::target_feature::shader_int64;
        auto result = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_function, &module,
            ShaderOption{.enable_cache = false},
            lc::spirv::SpirvTargetFeatures::from_enabled_mask(required));

        expect(!result.useBufferBindless)
            << "address metadata does not require the unbounded buffer heap";
        expect(eq(result.required_target_features, required));
        constexpr auto unbounded =
            std::numeric_limits<uint32_t>::max();
        auto properties = luisa::span{
            result.properties.data(), result.properties.size()};
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SRVBufferHeap,
                      unbounded),
                  0u));
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SPIRVBindlessBufferMetadata,
                      1u),
                  1u));

        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        expect(tools.Validate(
            result.spv_bin.data(), result.spv_bin.size()));
    };

    "spirv_direct_texture_properties_are_not_unbounded_bindless_heaps"_test = [] {
        auto check = [](luisa::compute::Function ast_function,
                        uint32_t dimension) noexcept {
            Module module;
            auto *xir_kernel = module.create_kernel();
            xir_kernel->set_block_size(ast_function.block_size());
            static_cast<void>(xir_kernel->create_resource_argument(
                Type::texture(Type::of<float>(), dimension)));
            XIRBuilder builder;
            builder.set_insertion_point(
                xir_kernel->create_body_block());
            builder.return_void();

            expect(xir_verify_module(&module).succeeded());
            ScopedEnvironmentVariable disable_spirv_optimization{
                "LUISA_SPIRV_OPT_LEVEL", "0"};
            ScopedEnvironmentVariable clear_spirv_pass_override{
                "LUISA_SPIRV_OPT_PASSES", nullptr};
            auto result =
                lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                    ast_function, &module,
                    ShaderOption{.enable_cache = false}, {});

            constexpr auto unbounded =
                std::numeric_limits<uint32_t>::max();
            auto properties = luisa::span{
                result.properties.data(),
                result.properties.size()};
            expect(eq(count_properties(
                          properties,
                          lc::spirv::ShaderVariableType::
                              SRVTextureHeap,
                          1u),
                      1u));
            expect(eq(count_properties(
                          properties,
                          lc::spirv::ShaderVariableType::
                              SRVTextureHeap,
                          unbounded),
                      0u));
            expect(!result.useTex2DBindless);
            expect(!result.useTex3DBindless);

            spvtools::SpirvTools tools{
                SPV_ENV_VULKAN_1_2};
            expect(tools.Validate(
                result.spv_bin.data(),
                result.spv_bin.size()));
        };

        Kernel1D image_kernel = [](ImageFloat) noexcept {};
        check(image_kernel.function()->function(), 2u);
        Kernel1D volume_kernel = [](VolumeFloat) noexcept {};
        check(volume_kernel.function()->function(), 3u);
    };

    "spirv_bindless_exact_xir_usage_drives_descriptor_abi"_test = [] {
        Kernel1D ast_kernel = [](BindlessVar) noexcept {};
        auto ast_function = ast_kernel.function()->function();

        Module module;
        auto *xir_kernel = module.create_kernel();
        xir_kernel->set_block_size(ast_function.block_size());
        auto *bindless = xir_kernel->create_resource_argument(
            Type::from("bindless_array"));
        auto *body = xir_kernel->create_body_block();
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        static_cast<void>(builder.call(
            Type::of<uint2>(),
            ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE,
            {bindless, zero}));
        static_cast<void>(builder.call(
            Type::of<uint32_t>(),
            ResourceReadOp::BINDLESS_BUFFER_READ,
            {bindless, zero, zero}));
        builder.return_void();

        expect(xir_verify_module(&module).succeeded())
            << "the exact-XIR fixture must be generically valid";

        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        constexpr auto all_target_features =
            lc::spirv::SpirvTargetFeatures::from_enabled_mask(
                // The two purely optional emission optimizations are exercised by
                // their own fixtures; enabling them here would add their
                // requirement bit to the exact descriptor-ABI mask asserted below.
                // The 32-bit denormal execution modes are device float-controls
                // policy, declared for every kernel, so they are pinned by the
                // target-feature tests and stay off this descriptor-ABI fixture.
                lc::spirv::target_feature::known_mask &
                    ~(lc::spirv::target_feature::shader_expect_assume |
                      lc::spirv::target_feature::shader_replicated_composites |
                      lc::spirv::target_feature::denorm_preserve_float32 |
                      lc::spirv::target_feature::denorm_flush_float32));
        auto result = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_function, &module,
            ShaderOption{.enable_cache = false},
            all_target_features);

        expect(result.useBufferBindless)
            << "the exact XIR buffer read must enable the buffer heap";
        expect(result.useTex2DBindless)
            << "the exact XIR texture-size query must enable the 2D heap";
        expect(!result.useTex3DBindless)
            << "no 3D bindless operation was emitted";

        constexpr auto unbounded =
            std::numeric_limits<uint32_t>::max();
        auto properties = luisa::span{
            result.properties.data(), result.properties.size()};
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SRVBufferHeap,
                      unbounded),
                  1u));
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SRVTextureHeap,
                      unbounded),
                  1u));
        expect(eq(count_properties(
                      properties,
                      lc::spirv::ShaderVariableType::SPIRVBindlessBufferMetadata,
                      1u),
                  1u));

        auto *buffer_heap = find_property(
            properties,
            lc::spirv::ShaderVariableType::SRVBufferHeap,
            unbounded);
        auto *texture_heap = find_property(
            properties,
            lc::spirv::ShaderVariableType::SRVTextureHeap,
            unbounded);
        auto *metadata = find_property(
            properties,
            lc::spirv::ShaderVariableType::SPIRVBindlessBufferMetadata,
            1u);
        expect(buffer_heap != nullptr &&
               buffer_heap->space_index == 2u &&
               buffer_heap->register_index == 0u);
        expect(texture_heap != nullptr &&
               texture_heap->space_index == 3u &&
               texture_heap->register_index == 0u);
        expect(metadata != nullptr &&
               metadata->space_index == 0u &&
               metadata->register_index == 1u);

        constexpr auto expected_features =
            lc::spirv::target_feature::sampled_image_array_dynamic_indexing |
            lc::spirv::target_feature::storage_buffer_array_dynamic_indexing |
            lc::spirv::target_feature::descriptor_indexing |
            lc::spirv::target_feature::runtime_descriptor_array |
            lc::spirv::target_feature::descriptor_binding_partially_bound |
            lc::spirv::target_feature::descriptor_binding_sampled_image_update_after_bind |
            lc::spirv::target_feature::descriptor_binding_storage_buffer_update_after_bind;
        expect(eq(result.required_target_features,
                  expected_features));

        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        expect(tools.Validate(
            result.spv_bin.data(), result.spv_bin.size()))
            << "exact-XIR bindless SPIR-V must validate for Vulkan 1.2";
    };

    "spirv_bindless_uint4_alignment_base_word_and_cse"_test = [] {
        auto decode_name = [](const uint32_t *words, uint32_t max_words) noexcept {
            std::string out;
            for (uint32_t w = 0u; w < max_words; ++w) {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    auto c = static_cast<char>((words[w] >> (b * 8u)) & 0xffu);
                    if (c == '\0') { return out; }
                    out.push_back(c);
                }
            }
            return out;
        };
        struct SpvStats {
            size_t shift_left{0u};
            size_t dynamic_shift_left{0u};
            size_t shift_right{0u};
            size_t atomic_cmpxchg{0u};
            size_t ugreater_than{0u};
            size_t select{0u};
            size_t bitwise_or{0u};
            size_t aligned_16_loads{0u};
            size_t aligned_8_loads{0u};
            size_t aligned_4_loads{0u};
            size_t aligned_16_stores{0u};
            size_t aligned_8_stores{0u};
            size_t aligned_4_stores{0u};
            size_t bdmeta_loads{0u};
            size_t heap_access_chains{0u};
        };
        auto inspect = [&](const std::vector<uint32_t> &bin) noexcept -> SpvStats {
            SpvStats s{};
            std::unordered_set<uint32_t> bdmeta_vars, bdmeta_ptrs, heap_vars, heap_ptrs, const_ids;
            for (size_t i = 5u; i < bin.size();) {
                auto op = static_cast<spv::Op>(bin[i] & 0xffffu);
                auto wc = bin[i] >> 16u;
                if (wc == 0u || i + wc > bin.size()) { break; }
                if (op == spv::Op::OpName && wc >= 3u) {
                    auto name = decode_name(&bin[i + 2u], wc - 2u);
                    if (name.starts_with("_bdmeta_")) { bdmeta_vars.insert(bin[i + 1u]); }
                }
                if (op == spv::Op::OpDecorate && wc >= 4u &&
                    static_cast<spv::Decoration>(bin[i + 2u]) == spv::Decoration::DescriptorSet &&
                    bin[i + 3u] >= 2u) {
                    heap_vars.insert(bin[i + 1u]);
                }
                if (op == spv::Op::OpConstant && wc >= 3u) {
                    const_ids.insert(bin[i + 2u]);
                }
                i += wc;
            }
            for (size_t i = 5u; i < bin.size();) {
                auto op = static_cast<spv::Op>(bin[i] & 0xffffu);
                auto wc = bin[i] >> 16u;
                if (wc == 0u || i + wc > bin.size()) { break; }
                const auto *ops = &bin[i];
                switch (op) {
                    case spv::Op::OpAccessChain:
                    case spv::Op::OpInBoundsAccessChain:
                        if (wc >= 4u) {
                            if (bdmeta_vars.contains(ops[3]) || bdmeta_ptrs.contains(ops[3])) {
                                bdmeta_ptrs.insert(ops[2]);
                            }
                            if (heap_vars.contains(ops[3])) {
                                ++s.heap_access_chains;
                                heap_ptrs.insert(ops[2]);
                            } else if (heap_ptrs.contains(ops[3])) {
                                heap_ptrs.insert(ops[2]);
                            }
                        }
                        break;
                    case spv::Op::OpShiftLeftLogical:
                        ++s.shift_left;
                        if (wc >= 5u && !const_ids.contains(ops[4])) {
                            ++s.dynamic_shift_left;
                        }
                        break;
                    case spv::Op::OpShiftRightLogical: ++s.shift_right; break;
                    case spv::Op::OpAtomicCompareExchange:
                    case spv::Op::OpAtomicCompareExchangeWeak: ++s.atomic_cmpxchg; break;
                    case spv::Op::OpUGreaterThan: ++s.ugreater_than; break;
                    case spv::Op::OpSelect: ++s.select; break;
                    case spv::Op::OpBitwiseOr: ++s.bitwise_or; break;
                    case spv::Op::OpLoad: {
                        if (wc >= 4u && bdmeta_ptrs.contains(ops[3])) { ++s.bdmeta_loads; }
                        if (wc >= 6u && heap_ptrs.contains(ops[3]) &&
                            (ops[4] & static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)) != 0u) {
                            if (ops[5] == 16u) { ++s.aligned_16_loads; }
                            else if (ops[5] == 8u) { ++s.aligned_8_loads; }
                            else if (ops[5] == 4u) { ++s.aligned_4_loads; }
                        }
                        break;
                    }
                    case spv::Op::OpStore: {
                        if (wc >= 5u && heap_ptrs.contains(ops[1]) &&
                            (ops[3] & static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)) != 0u) {
                            if (ops[4] == 16u) { ++s.aligned_16_stores; }
                            else if (ops[4] == 8u) { ++s.aligned_8_stores; }
                            else if (ops[4] == 4u) { ++s.aligned_4_stores; }
                        }
                        break;
                    }
                    default: break;
                }
                i += wc;
            }
            return s;
        };

        // Use pure addition and no shifts/selects in kernel arithmetic so every
        // shift/select/or/aligned load in the SPIR-V belongs purely to buffer lowering.
        Kernel1D read_kernel = [](BindlessVar pages, BufferUInt4 out) noexcept {
            set_block_size(64u);
            UInt tid = dispatch_id().x;
            UInt slot = tid & 255u;
            UInt base = tid * 4u;
            auto buf = pages.buffer<uint4>(slot);
            auto a = buf.read(base);
            auto b = buf.read(base + 1u);
            auto c = buf.read(base + 2u);
            auto d = buf.read(base + 3u);
            out.write(tid, a + b + c + d);
        };
        Kernel1D write_kernel = [](BindlessVar pages) noexcept {
            set_block_size(64u);
            UInt tid = dispatch_id().x;
            UInt slot = tid & 255u;
            UInt base = tid * 4u;
            auto buf = pages.buffer<uint4>(slot);
            UInt4 v = make_uint4(tid, tid + 1u, tid + 2u, tid + 3u);
            buf.write(base, v);
            buf.write(base + 1u, v + make_uint4(1u));
            buf.write(base + 2u, v + make_uint4(2u));
            buf.write(base + 3u, v + make_uint4(3u));
        };

        auto features = lc::spirv::SpirvTargetFeatures::from_enabled_mask(
            lc::spirv::target_feature::known_mask);
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};

        for (const char *opt_level : {"0", "2"}) {
            ScopedEnvironmentVariable set_opt{"LUISA_SPIRV_OPT_LEVEL", opt_level};
            ScopedEnvironmentVariable clear_passes{"LUISA_SPIRV_OPT_PASSES", nullptr};
            bool is_o0 = std::string_view{opt_level} == "0";

            // Read path check
            auto r_res = lc::spirv::SpirvCodegenEntry::compile_spirv(
                read_kernel.function()->function(),
                ShaderOption{.enable_cache = false}, features, false);
            expect(!r_res.spv_bin.empty());
            expect(tools.Validate(r_res.spv_bin.data(), r_res.spv_bin.size()))
                << "bindless uint4 read must validate at O" << opt_level;
            auto rs = inspect(r_res.spv_bin);
            if (is_o0) {
                expect(eq(rs.shift_left, 0u)) << "no shift-left emitted at O0";
            }
            expect(eq(rs.dynamic_shift_left, 0u)) << "no cross-word dynamic shift-stitching at O" << opt_level;
            expect(eq(rs.ugreater_than, 0u)) << "no cross-word boundary check at O" << opt_level;
            expect(eq(rs.select, 0u)) << "no cross-word select at O" << opt_level;
            expect(eq(rs.bitwise_or, 0u)) << "no cross-word bitwise-or at O" << opt_level;
            expect(eq(rs.atomic_cmpxchg, 0u));
            expect(eq(rs.aligned_16_loads, 4u)) << "4 uint4 reads => 4 Aligned 16 heap loads";
            expect(eq(rs.aligned_8_loads, 4u)) << "4 uint4 reads => 4 Aligned 8 heap loads";
            expect(eq(rs.aligned_4_loads, 8u)) << "4 uint4 reads => 8 Aligned 4 heap loads";
            expect(eq(rs.shift_right, 4u)) << "exactly 1 base_word >> 2 per uint4 read";
            expect(eq(rs.bdmeta_loads, 2u)) << "1 descriptor_index + 1 bias load from _bdmeta_";
            if (is_o0) {
                expect(eq(rs.heap_access_chains, 1u))
                    << "at O0, 4 same-block reads share 1 bdls heap OpAccessChain";
            }

            // Write path check
            auto w_res = lc::spirv::SpirvCodegenEntry::compile_spirv(
                write_kernel.function()->function(),
                ShaderOption{.enable_cache = false}, features, false);
            expect(!w_res.spv_bin.empty());
            expect(tools.Validate(w_res.spv_bin.data(), w_res.spv_bin.size()))
                << "bindless uint4 write must validate at O" << opt_level;
            auto ws = inspect(w_res.spv_bin);
            expect(eq(ws.atomic_cmpxchg, 0u)) << "aligned uint4 writes must emit zero CAS loops";
            if (is_o0) {
                expect(eq(ws.shift_left, 0u)) << "no shift-left emitted at O0";
            }
            expect(eq(ws.dynamic_shift_left, 0u)) << "no cross-word dynamic shift at O" << opt_level;
            expect(eq(ws.aligned_16_stores, 4u));
            expect(eq(ws.aligned_8_stores, 4u));
            expect(eq(ws.aligned_4_stores, 8u));
            expect(eq(ws.shift_right, 4u)) << "exactly 1 base_word >> 2 per uint4 write";
            expect(eq(ws.bdmeta_loads, 2u)) << "1 descriptor_index + 1 bias load from _bdmeta_";
            if (is_o0) {
                expect(eq(ws.heap_access_chains, 1u))
                    << "at O0, 4 same-block writes share 1 bdls heap OpAccessChain";
            }
        }
    };

    "spirv_bindless_buffer_branch_dominance_safety"_test = [] {
        Kernel1D if_else_merge = [](BindlessVar pages, BufferUInt4 out) noexcept {
            set_block_size(64u);
            UInt tid = dispatch_id().x;
            UInt slot = tid & 255u;
            UInt base = tid * 4u;
            UInt4 acc = make_uint4(0u);
            $if ((tid & 1u) == 0u) {
                acc = pages.buffer<uint4>(slot).read(base);
            } $else {
                acc = pages.buffer<uint4>(slot).read(base + 1u);
            };
            auto tail = pages.buffer<uint4>(slot).read(base + 2u);
            out.write(tid, acc + tail);
        };
        Kernel1D if_only_merge = [](BindlessVar pages, BufferUInt4 out) noexcept {
            set_block_size(64u);
            UInt tid = dispatch_id().x;
            UInt slot = tid & 255u;
            UInt base = tid * 4u;
            UInt4 acc = make_uint4(3u);
            $if ((tid & 3u) != 0u) {
                acc = pages.buffer<uint4>(slot).read(base);
            };
            auto tail = pages.buffer<uint4>(slot).read(base + 1u);
            out.write(tid, acc ^ tail);
        };
        auto features = lc::spirv::SpirvTargetFeatures::from_enabled_mask(
            lc::spirv::target_feature::known_mask);
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        for (const char *opt_level : {"0", "2"}) {
            ScopedEnvironmentVariable set_opt{"LUISA_SPIRV_OPT_LEVEL", opt_level};
            ScopedEnvironmentVariable clear_passes{"LUISA_SPIRV_OPT_PASSES", nullptr};
            for (auto fn : {if_else_merge.function()->function(),
                            if_only_merge.function()->function()}) {
                auto res = lc::spirv::SpirvCodegenEntry::compile_spirv(
                    fn, ShaderOption{.enable_cache = false}, features, false);
                expect(!res.spv_bin.empty());
                expect(tools.Validate(res.spv_bin.data(), res.spv_bin.size()))
                    << "branch dominance check failed at O" << opt_level;
            }
        }
    };
}
