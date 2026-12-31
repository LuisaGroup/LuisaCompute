// Test for the Vulkan persisted shader-artifact contract and production codec.
// This test covers complete compute/raster round trips, integrity failures,
// Vulkan SPIR-V validation, entry-point stages, and feature reconciliation.

#include "ut/ut.hpp"

#include "shader_artifact_codec.h"
#include "shader_binary_contract.h"
#include "shader_interface_plan.h"

#include <luisa/core/binary_io.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>

#if defined(LUISA_XIR_TO_SPIRV) || defined(LUISA_AST_LLVM_TO_SPIRV)
#include <spirv-tools/libspirv.hpp>
#endif

#include <array>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace luisa;
using namespace boost::ut;
using namespace boost::ut::literals;
using namespace std::string_view_literals;

namespace {

[[nodiscard]] vstd::MD5 test_md5(vstd::string_view value) {
    return vstd::MD5{value};
}

class MemoryBinaryStream final : public BinaryStream {
private:
    luisa::vector<std::byte> _data;
    size_t _position{};

public:
    explicit MemoryBinaryStream(luisa::span<const std::byte> data)
        : _data{data.begin(), data.end()} {}

    [[nodiscard]] size_t length() const noexcept override {
        return _data.size();
    }

    [[nodiscard]] size_t pos() const noexcept override {
        return _position;
    }

    void read(luisa::span<std::byte> dst) noexcept override {
        if (_position > _data.size() ||
            dst.size() > _data.size() - _position) {
            std::memset(dst.data(), 0, dst.size());
            _position = _data.size();
            return;
        }
        std::memcpy(dst.data(), _data.data() + _position, dst.size());
        _position += dst.size();
    }
};

class MemoryBinaryIO final : public BinaryIO {
private:
    struct Entry {
        luisa::string name;
        luisa::vector<std::byte> bytes;
    };

    mutable Entry _bytecode;
    mutable Entry _cache;
    mutable Entry _internal;

    [[nodiscard]] static luisa::unique_ptr<BinaryStream> _read(
        const Entry &entry, luisa::string_view name) noexcept {
        if (entry.name != name || entry.bytes.empty()) { return nullptr; }
        return luisa::make_unique<MemoryBinaryStream>(
            luisa::span<const std::byte>{entry.bytes});
    }

    [[nodiscard]] static luisa::filesystem::path _write(
        Entry &entry, luisa::string_view name,
        luisa::span<const std::byte> data) noexcept {
        entry.name = name;
        entry.bytes.assign(data.begin(), data.end());
        return {};
    }

public:
    void clear_shader_cache() const noexcept override {
        _cache = {};
    }

    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_shader_bytecode(
        luisa::string_view name) const noexcept override {
        return _read(_bytecode, name);
    }

    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_shader_cache(
        luisa::string_view name) const noexcept override {
        return _read(_cache, name);
    }

    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_internal_shader(
        luisa::string_view name) const noexcept override {
        return _read(_internal, name);
    }

    luisa::filesystem::path write_shader_bytecode(
        luisa::string_view name,
        luisa::span<const std::byte> data) const noexcept override {
        return _write(_bytecode, name, data);
    }

    luisa::filesystem::path write_shader_cache(
        luisa::string_view name,
        luisa::span<const std::byte> data) const noexcept override {
        return _write(_cache, name, data);
    }

    luisa::filesystem::path write_internal_shader(
        luisa::string_view name,
        luisa::span<const std::byte> data) const noexcept override {
        return _write(_internal, name, data);
    }
};

[[nodiscard]] std::vector<uint32_t> assemble_shader_module(
    lc::vk::detail::ShaderArtifactSpirvStage stage,
    luisa::string_view extra_capabilities = {}, luisa::string_view globals = {}) {
#if defined(LUISA_XIR_TO_SPIRV) || defined(LUISA_AST_LLVM_TO_SPIRV)
    auto execution_model = luisa::string_view{};
    auto execution_modes = std::string{};
    switch (stage) {
        case lc::vk::detail::ShaderArtifactSpirvStage::COMPUTE:
            execution_model = "GLCompute";
            execution_modes = "OpExecutionMode %main LocalSize 1 1 1\n";
            break;
        case lc::vk::detail::ShaderArtifactSpirvStage::VERTEX:
            execution_model = "Vertex";
            break;
        case lc::vk::detail::ShaderArtifactSpirvStage::FRAGMENT:
            execution_model = "Fragment";
            execution_modes = "OpExecutionMode %main OriginUpperLeft\n";
            break;
    }
    auto assembly = std::string{"OpCapability Shader\n"};
    assembly.append(extra_capabilities);
    assembly.append("OpMemoryModel Logical GLSL450\nOpEntryPoint ");
    assembly.append(execution_model);
    assembly.append(" %main \"main\"\n");
    assembly.append(execution_modes);
    assembly.append(globals);
    assembly.append(
        "%void = OpTypeVoid\n"
        "%fn = OpTypeFunction %void\n"
        "%main = OpFunction %void None %fn\n"
        "%entry = OpLabel\n"
        "OpReturn\n"
        "OpFunctionEnd\n");
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    std::string asm_error;
    tools.SetMessageConsumer([&](spv_message_level_t, const char *,
                                 const spv_position_t &pos, const char *msg) {
        if (!asm_error.empty()) { asm_error.append("; "); }
        asm_error.append("line ").append(std::to_string(pos.line + 1u))
            .append(": ").append(msg ? msg : "");
    });
    std::vector<uint32_t> words;
    LUISA_ASSERT(tools.Assemble(assembly, &words),
                 "Failed to assemble the Vulkan shader-artifact fixture: {}",
                 asm_error);
    return words;
#else
    static_cast<void>(stage);
    static_cast<void>(extra_capabilities);
    static_cast<void>(globals);
    return {};
#endif
}

[[nodiscard]] vstd::MD5 byte_md5(
    luisa::span<const std::byte> bytes) {
    return vstd::MD5{vstd::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size()}};
}

void replace_compute_header(
    luisa::vector<std::byte> &bytes,
    const lc::vk::detail::ShaderSerHeader &header) {
    LUISA_ASSERT(bytes.size() >= sizeof(header));
    std::memcpy(bytes.data(), &header, sizeof(header));
}

[[nodiscard]] lc::vk::detail::ShaderSerHeader compute_header(
    luisa::span<const std::byte> bytes) {
    lc::vk::detail::ShaderSerHeader header{};
    LUISA_ASSERT(bytes.size() >= sizeof(header));
    std::memcpy(&header, bytes.data(), sizeof(header));
    return header;
}

[[nodiscard]] constexpr lc::shader_abi::Property sampler_property() noexcept {
    return {
        lc::shader_abi::ShaderVariableType::SamplerHeap, 1u, 0u,
        lc::vk::detail::descriptor_interface_sampler_count};
}

[[nodiscard]] std::array<lc::shader_abi::Property, 5u>
compute_round_trip_properties() noexcept {
    return {
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u, 1u, 1u},
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 2u, 1u},
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 3u, 1u},
        sampler_property()};
}

[[nodiscard]] std::array<lc::shader_abi::Property, 4u>
compute_printer_properties() noexcept {
    return {
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 1u, 1u},
        lc::shader_abi::Property{lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 2u, 1u},
        sampler_property()};
}

[[nodiscard]] lc::vk::SavedArgument uniform_int_argument() noexcept {
    auto argument = lc::vk::SavedArgument{};
    argument.tag = luisa::compute::Type::Tag::INT32;
    argument.var_usage = luisa::compute::Usage::READ;
    argument.struct_size = sizeof(int32_t);
    return argument;
}

[[nodiscard]] lc::vk::detail::ShaderSerHeader
make_compute_semantic_header() {
    using namespace lc::vk::detail;
    ShaderSerHeader header{
        .header_ver = kShaderSerVersion,
        .pipeline_ver = kXIRPipelineVersion,
        .md5 = test_md5("compute-shader"),
        .type_md5 = test_md5("compute-type"),
        .property_md5 = test_md5("compute-properties"),
        .argument_md5 = test_md5("compute-arguments"),
        .spv_md5 = test_md5("compute-spirv"),
        .property_size = 7u,
        .spv_byte_size = 44u,
        .block_size = {8u, 4u, 2u},
        .kernel_arg_count = 3u,
        .printer_count = 2u,
        .printer_size_bytes = 17u,
        .printer_md5 = test_md5("compute-printers"),
        .validation_count = 5u,
        .required_subgroup_size = 32u,
        .constant_ubo_size = 29u,
        .constant_ubo_md5 = test_md5("compute-constants"),
        .use_bindless_buffer = 1u,
        .use_bindless_tex2d = 0u,
        .use_bindless_tex3d = 1u,
        .codegen_dialect = static_cast<uint8_t>(
            ShaderCodegenDialect::XIR_SPIRV),
          .required_spirv_features =
              lc::spirv::target_feature::sampler_anisotropy |
              lc::spirv::target_feature::shader_int64,
          .required_spirv_features2 =
              lc::spirv::target_feature_v2::subgroup_rotate |
              lc::spirv::target_feature_v2::maximal_reconvergence,
          .require_full_subgroups = 1u};
      header.semantic_header_md5 = shader_semantic_header_md5(header);
      return header;
  }

[[nodiscard]] lc::vk::detail::RasterSerHeader
make_raster_semantic_header() {
    using namespace lc::vk::detail;
    RasterSerHeader header{
        .header_ver = kShaderSerVersion,
        .pipeline_ver = kXIRPipelineVersion,
        .md5 = test_md5("raster-shader"),
        .type_md5 = test_md5("raster-type"),
        .property_md5 = test_md5("raster-properties"),
        .argument_md5 = test_md5("raster-arguments"),
        .vert_spv_md5 = test_md5("raster-vertex"),
        .pixel_spv_md5 = test_md5("raster-pixel"),
        .property_size = 5u,
        .vert_spv_byte_size = 60u,
        .pixel_spv_byte_size = 68u,
        .kernel_arg_count = 4u,
        .printer_count = 1u,
        .printer_size_bytes = 13u,
        .printer_md5 = test_md5("raster-printers"),
        .validation_count = 9u,
        .use_bindless_buffer = 0u,
        .use_bindless_tex2d = 1u,
        .use_bindless_tex3d = 1u,
        .codegen_dialect = static_cast<uint8_t>(
            ShaderCodegenDialect::HLSL_SPIRV),
          .required_spirv_features =
              lc::spirv::target_feature::sampler_anisotropy |
              lc::spirv::target_feature::shader_int64,
          .required_spirv_features2 =
              lc::spirv::target_feature_v2::subgroup_rotate |
              lc::spirv::target_feature_v2::maximal_reconvergence};
      header.semantic_header_md5 = raster_semantic_header_md5(header);
      return header;
  }

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "vk_native_bindless_metadata_is_an_exact_optional_argument_role"_test = [] {
        using namespace lc::vk;
        using namespace lc::vk::detail;
        using lc::shader_abi::Property;
        using lc::shader_abi::ShaderVariableType;
        constexpr auto unbounded =
            std::numeric_limits<uint32_t>::max();
        auto bindless_argument = SavedArgument{};
        bindless_argument.tag =
            luisa::compute::Type::Tag::BINDLESS_ARRAY;
        bindless_argument.var_usage = luisa::compute::Usage::READ_WRITE;
        bindless_argument.set_native_bindless_roles(
            lc::spirv::kernel_argument_role::none);
        constexpr std::array typed_properties{
            Property{ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 1u, 1u},
            Property{ShaderVariableType::SamplerHeap, 1u, 0u,
                     descriptor_interface_sampler_count},
            Property{ShaderVariableType::SRVBufferHeap, 2u, 0u,
                     unbounded}};
        constexpr std::array mixed_properties{
            Property{ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
            Property{ShaderVariableType::SPIRVBindlessBufferMetadata,
                     0u, 1u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 2u, 1u},
            Property{ShaderVariableType::SamplerHeap, 1u, 0u,
                     descriptor_interface_sampler_count},
            Property{ShaderVariableType::SRVBufferHeap, 2u, 0u,
                     unbounded}};
        auto request = [&](auto &&properties) noexcept {
            return ShaderInterfaceRequest{
                .properties = properties,
                .arguments = luisa::span{&bindless_argument, 1u},
                .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
                .dialect = ShaderCodegenDialect::XIR_SPIRV,
                .use_buffer_bindless = true};
        };

        auto typed = plan_shader_interface(
            request(luisa::span{typed_properties}));
        expect(static_cast<bool>(typed))
            << shader_interface_error_name(typed.error);
        expect(eq(typed.resource_binding_count, 1u));
        expect(eq(typed.local_binding_count, 2u));

        auto mixed = plan_shader_interface(
            request(luisa::span{mixed_properties}));
        expect(static_cast<bool>(mixed))
            << shader_interface_error_name(mixed.error);
        expect(eq(mixed.resource_binding_count, 2u));
        expect(eq(mixed.local_binding_count, 3u));
    };

    "vk_native_texture_metadata_requires_the_argument_buffer"_test = [] {
        using namespace lc::vk;
        using namespace lc::vk::detail;
        using lc::shader_abi::Property;
        using lc::shader_abi::ShaderVariableType;
        auto texture = SavedArgument{};
        texture.tag = luisa::compute::Type::Tag::TEXTURE;
        texture.var_usage = luisa::compute::Usage::READ;
        texture.set_buffer_metadata_index(0u);
        constexpr std::array with_argument_buffer{
            Property{ShaderVariableType::SamplerHeap, 1u, 0u,
                     descriptor_interface_sampler_count},
            Property{ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
            Property{ShaderVariableType::SRVTextureHeap, 0u, 1u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 2u, 1u}};
        constexpr std::array without_argument_buffer{
            Property{ShaderVariableType::SamplerHeap, 1u, 0u,
                     descriptor_interface_sampler_count},
            Property{ShaderVariableType::SRVTextureHeap, 0u, 0u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 1u, 1u}};
        auto request = [&](auto &&properties) noexcept {
            return ShaderInterfaceRequest{
                .properties = properties,
                .arguments = luisa::span{&texture, 1u},
                .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
                .dialect = ShaderCodegenDialect::XIR_SPIRV};
        };

        auto valid = plan_shader_interface(
            request(luisa::span{with_argument_buffer}));
        expect(static_cast<bool>(valid))
            << shader_interface_error_name(valid.error);
        expect(eq(valid.argument_buffer_binding_count, 1u));
        expect(eq(valid.resource_binding_count, 1u));

        auto missing_buffer = plan_shader_interface(
            request(luisa::span{without_argument_buffer}));
        expect(missing_buffer.error ==
               ShaderInterfaceError::ARGUMENT_BUFFER_BINDING_MISMATCH);

        texture.resource_aux = SavedArgument::invalid_buffer_metadata_index;
        auto missing_metadata = plan_shader_interface(
            request(luisa::span{with_argument_buffer}));
        expect(missing_metadata.error ==
               ShaderInterfaceError::DIALECT_ARGUMENT_TRAILER_MISMATCH);
    };

    "vk_shader_binary_sizes_are_overflow_checked"_test = [] {
        uint64_t value = 0u;
        expect(lc::vk::detail::checked_binary_product(7u, 11u, value));
        expect(eq(value, 77u));
        expect(!lc::vk::detail::checked_binary_product(
            std::numeric_limits<uint64_t>::max(), 2u, value));

        expect(lc::vk::detail::checked_binary_total(
            5u, {7u, 11u, 13u}, value));
        expect(eq(value, 36u));
        expect(!lc::vk::detail::checked_binary_total(
            std::numeric_limits<uint64_t>::max() - 1u,
            {1u, 1u}, value));
    };

    "vk_shader_binary_spirv_framing_is_exact"_test = [] {
        constexpr std::array<uint32_t, 5u> header{
            0x07230203u, 0x00010500u, 0u, 1u, 0u};
        expect(lc::vk::detail::valid_spirv_byte_size(sizeof(header)));
        expect(!lc::vk::detail::valid_spirv_byte_size(sizeof(header) - 1u));
        expect(lc::vk::detail::valid_spirv_header(header));

        auto invalid_magic = header;
        invalid_magic[0] = 0u;
        expect(!lc::vk::detail::valid_spirv_header(invalid_magic));
        auto invalid_bound = header;
        invalid_bound[3] = 0u;
        expect(!lc::vk::detail::valid_spirv_header(invalid_bound));
        auto invalid_schema = header;
        invalid_schema[4] = 1u;
        expect(!lc::vk::detail::valid_spirv_header(invalid_schema));

        expect(!lc::vk::detail::valid_spirv_byte_size(
            lc::vk::detail::max_spirv_module_byte_size + sizeof(uint32_t)))
            << "a word-aligned but implausibly large module must be rejected before allocation";
    };

    "vk_pipeline_cache_artifact_rejects_truncation_and_corruption"_test = [] {
        using namespace lc::vk::detail;
        std::array<std::byte, 32u> payload{};
        for (auto i = 0u; i < payload.size(); ++i) {
            payload[i] = static_cast<std::byte>(i);
        }
        PipelineCacheArtifactHeader header{
            .payload_size = payload.size(),
            .payload_md5 = pipeline_cache_payload_md5(payload)};
        constexpr auto header_size =
            sizeof(PipelineCacheArtifactHeader);
        expect(valid_pipeline_cache_artifact_framing(
            header, header_size + payload.size()));
        expect(valid_pipeline_cache_artifact_payload(header, payload));
        expect(!valid_pipeline_cache_artifact_framing(
            header, header_size + payload.size() - 1u));
        expect(!valid_pipeline_cache_artifact_framing(
            header, header_size + payload.size() + 1u));

        auto corrupted = payload;
        corrupted.back() ^= std::byte{0x80u};
        expect(!valid_pipeline_cache_artifact_payload(
            header, corrupted));

        auto bad_magic = header;
        bad_magic.magic ^= 1u;
        expect(!valid_pipeline_cache_artifact_framing(
            bad_magic, header_size + payload.size()));
        auto bad_version = header;
        bad_version.version++;
        expect(!valid_pipeline_cache_artifact_framing(
            bad_version, header_size + payload.size()));
        auto bad_reserved = header;
        bad_reserved.reserved = 1u;
        expect(!valid_pipeline_cache_artifact_framing(
            bad_reserved, header_size + payload.size()));
        auto oversized = header;
        oversized.payload_size =
            max_pipeline_cache_byte_size + 1u;
        expect(!valid_pipeline_cache_artifact_framing(
            oversized, header_size + oversized.payload_size));
    };

    "vk_shader_binary_table_limits_fail_closed_before_allocation"_test = [] {
        using namespace lc::vk::detail;
        expect(valid_shader_table_sizes(
            max_shader_property_count,
            max_shader_argument_count,
            max_shader_printer_count,
            max_shader_printer_payload_size));
        expect(!valid_shader_table_sizes(
            max_shader_property_count + 1u, 0u, 0u, 0u));
        expect(!valid_shader_table_sizes(
            0u, max_shader_argument_count + 1u, 0u, 0u));
        expect(!valid_shader_table_sizes(
            0u, 0u, max_shader_printer_count + 1u, 0u));
        expect(!valid_shader_table_sizes(
            0u, 0u, 0u, max_shader_printer_payload_size + 1u));
    };

    "vk_shader_binary_flags_are_canonical_bytes"_test = [] {
        using lc::vk::detail::valid_binary_flag;
        expect(valid_binary_flag(0u));
        expect(valid_binary_flag(1u));
        expect(!valid_binary_flag(2u));
        expect(!valid_binary_flag(std::numeric_limits<uint8_t>::max()));
    };

    "vk_shader_constant_payload_uses_one_fresh_and_cache_contract"_test = [] {
        using namespace lc::vk::detail;
        constexpr uint64_t device_limit = 16u * 1024u;
        expect(valid_shader_constant_payload_size(
            device_limit, device_limit));
        expect(!valid_shader_constant_payload_size(
            device_limit + 1u, device_limit));

        constexpr auto unlimited_device =
            std::numeric_limits<uint64_t>::max();
        expect(valid_shader_constant_payload_size(
            max_shader_constant_payload_size, unlimited_device));
        expect(!valid_shader_constant_payload_size(
            max_shader_constant_payload_size + 1u,
            unlimited_device));
    };

    "vk_shader_binary_spirv_feature_requirements_fail_closed"_test = [] {
        using namespace lc::spirv;
        constexpr auto required =
            target_feature::sampler_anisotropy |
            target_feature::shader_int64;

        constexpr auto exact = check_spirv_target_feature_requirements(
            required, required);
        expect(static_cast<bool>(exact));
        expect(eq(exact.unknown_required_bits, 0u));
        expect(eq(exact.missing_required_bits, 0u));

        constexpr auto superset = check_spirv_target_feature_requirements(
            required,
            required | target_feature::ray_query);
        expect(static_cast<bool>(superset));

        constexpr auto missing = check_spirv_target_feature_requirements(
            required, target_feature::sampler_anisotropy);
        expect(!static_cast<bool>(missing));
        expect(eq(missing.unknown_required_bits, 0u));
        expect(eq(missing.missing_required_bits,
                  target_feature::shader_int64));
        constexpr auto missing_list = list_spirv_target_features(
            missing.missing_required_bits);
        expect(eq(missing_list.count, 1u));
        expect(missing_list.features[0].name == "shaderInt64"sv);

        constexpr SpirvTargetFeatureMask unknown_bit = 1ull << 63u;
        constexpr auto unknown = check_spirv_target_feature_requirements(
            required | unknown_bit, target_feature::known_mask);
        expect(!static_cast<bool>(unknown));
        expect(eq(unknown.unknown_required_bits, unknown_bit));
        expect(eq(unknown.missing_required_bits, 0u));
    };

    "vk_compute_semantic_header_is_canonical_and_covers_every_field"_test = [] {
        using namespace lc::vk::detail;
        auto header = make_compute_semantic_header();
        expect(valid_shader_semantic_header(header));
        expect(header.pipeline_ver == luisa::compute::xir::pipeline_revision);
        // Keep the golden byte vector independent of pipeline cache invalidation.
        // Exercise the live revision in all field mutation checks below.
        auto canonical = header;
        canonical.pipeline_ver = 13u;
        expect(shader_semantic_header_md5(canonical).to_string(false) ==
               "667c3a98fa1c6297283fb473333a0dce"sv)
            << "the compute semantic header must retain its canonical "
               "little-endian field order";
        expect(eq(shader_semantic_header_byte_size, 241u));

                  expect(valid_min_spirv_version(0x00010200u));
          expect(valid_min_spirv_version(0x00010500u));
          expect(valid_min_spirv_version(0x00010600u));
          expect(!valid_min_spirv_version(0x00010100u));
          expect(!valid_min_spirv_version(0x00010201u));
          expect(!valid_min_spirv_version(0x00010700u));
          expect(!valid_min_spirv_version(0x00020200u));
          auto rejects = [&](luisa::string_view field, auto mutate) {
            auto tampered = header;
            mutate(tampered);
            expect(!valid_shader_semantic_header(tampered))
                << "compute semantic digest omitted field " << field;
        };
        rejects("header_ver", [](auto &h) { h.header_ver++; });
        rejects("pipeline_ver", [](auto &h) { h.pipeline_ver++; });
        rejects("md5", [](auto &h) { h.md5 = test_md5("tampered"); });
        rejects("type_md5", [](auto &h) { h.type_md5 = test_md5("tampered"); });
        rejects("property_md5", [](auto &h) { h.property_md5 = test_md5("tampered"); });
        rejects("argument_md5", [](auto &h) { h.argument_md5 = test_md5("tampered"); });
        rejects("spv_md5", [](auto &h) { h.spv_md5 = test_md5("tampered"); });
        rejects("property_size", [](auto &h) { h.property_size++; });
        rejects("spv_byte_size", [](auto &h) { h.spv_byte_size++; });
        rejects("block_size[0]", [](auto &h) { h.block_size[0]++; });
        rejects("block_size[1]", [](auto &h) { h.block_size[1]++; });
        rejects("block_size[2]", [](auto &h) { h.block_size[2]++; });
        rejects("kernel_arg_count", [](auto &h) { h.kernel_arg_count++; });
        rejects("printer_count", [](auto &h) { h.printer_count++; });
        rejects("printer_size_bytes", [](auto &h) { h.printer_size_bytes++; });
        rejects("printer_md5", [](auto &h) { h.printer_md5 = test_md5("tampered"); });
        rejects("validation_count", [](auto &h) { h.validation_count++; });
        rejects("required_subgroup_size", [](auto &h) { h.required_subgroup_size++; });
        rejects("constant_ubo_size", [](auto &h) { h.constant_ubo_size++; });
        rejects("constant_ubo_md5", [](auto &h) { h.constant_ubo_md5 = test_md5("tampered"); });
        rejects("use_bindless_buffer", [](auto &h) { h.use_bindless_buffer ^= 1u; });
        rejects("use_bindless_tex2d", [](auto &h) { h.use_bindless_tex2d ^= 1u; });
        rejects("use_bindless_tex3d", [](auto &h) { h.use_bindless_tex3d ^= 1u; });
        rejects("codegen_dialect", [](auto &h) {
            h.codegen_dialect = static_cast<uint8_t>(
                ShaderCodegenDialect::LLVM_SPIRV);
        });
        rejects("required_spirv_features", [](auto &h) {
            h.required_spirv_features ^=
                lc::spirv::target_feature::ray_query;
        });
        rejects("indirect_spv_byte_size", [](auto &h) { h.indirect_spv_byte_size++; });
        rejects("indirect_spv_md5", [](auto &h) {
            h.indirect_spv_md5 = test_md5("tampered");
        });
          rejects("push_constant_size", [](auto &h) { h.push_constant_size++; });
          rejects("required_spirv_features2", [](auto &h) {
              h.required_spirv_features2 ^=
                  lc::spirv::target_feature_v2::subgroup_quad;
          });
            rejects("require_full_subgroups", [](auto &h) {
                h.require_full_subgroups ^= 1u;
            });
            rejects("min_spirv_version", [](auto &h) {
                h.min_spirv_version = 0x00010300u;
            });
          rejects("semantic_header_md5", [](auto &h) {
              h.semantic_header_md5 = vstd::MD5{};
          });
      };

    "vk_raster_semantic_header_is_canonical_and_covers_every_field"_test = [] {
        using namespace lc::vk::detail;
        auto header = make_raster_semantic_header();
        expect(valid_raster_semantic_header(header));
        expect(header.pipeline_ver == luisa::compute::xir::pipeline_revision);
        // Keep the golden byte vector independent of pipeline cache invalidation.
        // Exercise the live revision in all field mutation checks below.
        auto canonical = header;
        canonical.pipeline_ver = 13u;
        expect(raster_semantic_header_md5(canonical).to_string(false) ==
               "d2bbd406a54d5d107fc0484df1a12368"sv)
            << "the raster semantic header must retain its canonical "
               "little-endian field order";
        expect(eq(raster_semantic_header_byte_size, 196u));

        auto rejects = [&](luisa::string_view field, auto mutate) {
            auto tampered = header;
            mutate(tampered);
            expect(!valid_raster_semantic_header(tampered))
                << "raster semantic digest omitted field " << field;
        };
        rejects("header_ver", [](auto &h) { h.header_ver++; });
        rejects("pipeline_ver", [](auto &h) { h.pipeline_ver++; });
        rejects("md5", [](auto &h) { h.md5 = test_md5("tampered"); });
        rejects("type_md5", [](auto &h) { h.type_md5 = test_md5("tampered"); });
        rejects("property_md5", [](auto &h) { h.property_md5 = test_md5("tampered"); });
        rejects("argument_md5", [](auto &h) { h.argument_md5 = test_md5("tampered"); });
        rejects("vert_spv_md5", [](auto &h) { h.vert_spv_md5 = test_md5("tampered"); });
        rejects("pixel_spv_md5", [](auto &h) { h.pixel_spv_md5 = test_md5("tampered"); });
        rejects("property_size", [](auto &h) { h.property_size++; });
        rejects("vert_spv_byte_size", [](auto &h) { h.vert_spv_byte_size++; });
        rejects("pixel_spv_byte_size", [](auto &h) { h.pixel_spv_byte_size++; });
        rejects("kernel_arg_count", [](auto &h) { h.kernel_arg_count++; });
        rejects("printer_count", [](auto &h) { h.printer_count++; });
        rejects("printer_size_bytes", [](auto &h) { h.printer_size_bytes++; });
        rejects("printer_md5", [](auto &h) { h.printer_md5 = test_md5("tampered"); });
        rejects("validation_count", [](auto &h) { h.validation_count++; });
        rejects("use_bindless_buffer", [](auto &h) { h.use_bindless_buffer ^= 1u; });
        rejects("use_bindless_tex2d", [](auto &h) { h.use_bindless_tex2d ^= 1u; });
        rejects("use_bindless_tex3d", [](auto &h) { h.use_bindless_tex3d ^= 1u; });
        rejects("codegen_dialect", [](auto &h) {
            h.codegen_dialect = static_cast<uint8_t>(
                ShaderCodegenDialect::LLVM_SPIRV);
        });
          rejects("required_spirv_features", [](auto &h) {
              h.required_spirv_features ^=
                  lc::spirv::target_feature::ray_query;
          });
            rejects("required_spirv_features2", [](auto &h) {
                h.required_spirv_features2 ^=
                    lc::spirv::target_feature_v2::subgroup_quad;
            });
            rejects("min_spirv_version", [](auto &h) {
                h.min_spirv_version = 0x00010300u;
            });
            rejects("semantic_header_md5", [](auto &h) {
              h.semantic_header_md5 = vstd::MD5{};
          });
      };

      "vk_shader_binary_has_at_most_one_native_indirect_descriptor"_test = [] {
        using lc::shader_abi::Property;
        using lc::shader_abi::ShaderVariableType;
        constexpr Property ordinary{
            ShaderVariableType::StructuredBuffer, 0u, 0u, 1u};
        constexpr Property indirect_1{
            ShaderVariableType::SPIRVIndirectDispatch, 0u, 1u, 1u};
        constexpr Property indirect_2{
            ShaderVariableType::SPIRVIndirectDispatch, 0u, 2u, 1u};

        constexpr std::array no_indirect{ordinary};
        constexpr std::array one_indirect{ordinary, indirect_1};
        constexpr std::array duplicate_indirect{
            ordinary, indirect_1, indirect_2};
        expect(lc::vk::detail::valid_indirect_dispatch_property_contract(
            no_indirect, false));
        expect(lc::vk::detail::valid_indirect_dispatch_property_contract(
            one_indirect, true));
        expect(!lc::vk::detail::valid_indirect_dispatch_property_contract(
            one_indirect, false))
            << "raster and non-native property tables must reject the hidden descriptor";
        expect(!lc::vk::detail::valid_indirect_dispatch_property_contract(
            duplicate_indirect, true))
            << "runtime binding has exactly one hidden metadata slot";
    };

    "vk_shader_binary_printer_records_are_bounded_and_canonical"_test = [] {
        constexpr std::array valid{
            'x', '=', '\0', 'u', 'i', 'n', 't', '\0',
            'y', '\0', 'f', 'l', 'o', 'a', 't', '\0'};
        std::vector<std::pair<luisa::string_view, luisa::string_view>> records;
        auto accepted = lc::vk::detail::for_each_printer_record(
            luisa::span{valid}, 2u,
            [&](auto name, auto type) { records.emplace_back(name, type); });
        expect(accepted);
        expect(eq(records.size(), 2u));
        expect(records[0].first == "x="sv);
        expect(records[0].second == "uint"sv);
        expect(records[1].first == "y"sv);
        expect(records[1].second == "float"sv);

        constexpr std::array missing_type_terminator{
            'x', '\0', 'u', 'i', 'n', 't'};
        expect(!lc::vk::detail::for_each_printer_record(
            luisa::span{missing_type_terminator}, 1u,
            [](auto, auto) noexcept {}));
        expect(!lc::vk::detail::for_each_printer_record(
            luisa::span{valid}, 1u,
            [](auto, auto) noexcept {}))
            << "trailing bytes must not be silently ignored";
        expect(!lc::vk::detail::for_each_printer_record(
            luisa::span{valid}, 9u,
            [](auto, auto) noexcept {}))
            << "record count must fit at least two terminators per record";
    };

#if defined(LUISA_XIR_TO_SPIRV) || defined(LUISA_AST_LLVM_TO_SPIRV)
    "vk_compute_shader_artifact_codec_round_trips_through_binary_io"_test = [] {
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        auto properties = compute_round_trip_properties();
        std::array arguments{uniform_int_argument()};
        auto printer_argument_pack = luisa::compute::Type::structure(
            {luisa::compute::Type::from("uint")});
        std::array printers{
            std::pair{luisa::string{"value={}"},
                      printer_argument_pack}};
        constexpr std::array constant_data{
            std::byte{0x11u}, std::byte{0x22u},
            std::byte{0x33u}, std::byte{0x44u}};
        auto shader_md5 = test_md5("codec-compute-shader");
        auto type_md5 = test_md5("codec-compute-types");
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .arguments = arguments,
             .shader_md5 = shader_md5,
             .type_md5 = type_md5,
             .block_size = {8u, 4u, 1u},
             .spirv = spirv,
             .printers = printers,
             .constant_ubo_data = constant_data,
             .required_subgroup_size = 32u,
             .codegen_dialect = ShaderCodegenDialect::HLSL_SPIRV,
               .required_spirv_features =
               // Includes the two newest append-only bits, so the writer and
               // reader are pinned for shaderReplicatedComposites and
               // shaderExpectAssume as well.
                   lc::spirv::target_feature::sampler_anisotropy |
                   lc::spirv::target_feature::shader_replicated_composites |
                   lc::spirv::target_feature::shader_expect_assume,
               .required_spirv_features2 =
                   lc::spirv::target_feature_v2::subgroup_rotate |
                   lc::spirv::target_feature_v2::subgroup_quad_control,
               .require_full_subgroups = 1u,
               .min_spirv_version = 0x00010300u});

        MemoryBinaryIO io;
        static_cast<void>(io.write_shader_bytecode(
            "compute.vk", bytes));
        auto stream = io.read_shader_bytecode("compute.vk");
        expect(stream != nullptr);
        auto decoded = decode_compute_shader_artifact(
            *stream, shader_md5, type_md5,
            ShaderCodegenDialect::HLSL_SPIRV);
        expect(static_cast<bool>(decoded))
            << shader_artifact_codec_error_name(decoded.error);
        expect(eq(decoded.artifact.properties.size(), properties.size()));
        for (size_t i = 0u; i < properties.size(); ++i) {
            expect(decoded.artifact.properties[i].type == properties[i].type);
            expect(eq(decoded.artifact.properties[i].space_index,
                      properties[i].space_index));
            expect(eq(decoded.artifact.properties[i].register_index,
                      properties[i].register_index));
            expect(eq(decoded.artifact.properties[i].array_size,
                      properties[i].array_size));
        }
        expect(eq(decoded.artifact.arguments.size(), arguments.size()));
        expect(decoded.artifact.arguments[0].tag == arguments[0].tag);
        expect(decoded.artifact.arguments[0].var_usage ==
               arguments[0].var_usage);
        expect(eq(decoded.artifact.arguments[0].struct_size,
                  arguments[0].struct_size));
        expect(eq(decoded.artifact.arguments[0].buffer_metadata_index(),
                  arguments[0].buffer_metadata_index()));
        expect(decoded.artifact.spirv ==
               luisa::vector<uint32_t>{spirv.begin(), spirv.end()});
        expect(eq(decoded.artifact.printers.size(), 1u));
        expect(decoded.artifact.printers[0].first == "value={}"sv);
        expect(decoded.artifact.printers[0].second ==
               printer_argument_pack);
        expect(decoded.artifact.constant_ubo_data ==
               luisa::vector<std::byte>{
                   constant_data.begin(), constant_data.end()});
        expect(eq(decoded.artifact.header.block_size[0], 8u));
        expect(eq(decoded.artifact.header.block_size[1], 4u));
          expect(eq(decoded.artifact.header.required_subgroup_size, 32u));
          expect(eq(decoded.artifact.header.require_full_subgroups, uint8_t{1u}));
          expect(eq(
              decoded.artifact.header.required_spirv_features,
              lc::spirv::target_feature::sampler_anisotropy |
              lc::spirv::target_feature::shader_replicated_composites |
              lc::spirv::target_feature::shader_expect_assume));
            expect(eq(
                decoded.artifact.header.required_spirv_features2,
                lc::spirv::target_feature_v2::subgroup_rotate |
                lc::spirv::target_feature_v2::subgroup_quad_control));
            expect(eq(decoded.artifact.header.min_spirv_version, 0x00010300u));
        };

      "vk_compute_shader_artifact_rejects_unknown_mask2_and_noncanonical_full_subgroups"_test = [] {
          using namespace lc::vk::detail;
          auto spirv = assemble_shader_module(
              ShaderArtifactSpirvStage::COMPUTE);
          auto properties = compute_round_trip_properties();
          std::array arguments{uniform_int_argument()};
          auto printer_argument_pack = luisa::compute::Type::structure(
              {luisa::compute::Type::from("uint")});
          std::array printers{
              std::pair{luisa::string{"value={}"},
                        printer_argument_pack}};
          constexpr std::array constant_data{
              std::byte{0x11u}, std::byte{0x22u},
              std::byte{0x33u}, std::byte{0x44u}};
          auto shader_md5 = test_md5("codec-mask2-reject-shader");
          auto type_md5 = test_md5("codec-mask2-reject-types");
          auto bytes = encode_compute_shader_artifact(
              {.properties = properties,
               .arguments = arguments,
               .shader_md5 = shader_md5,
               .type_md5 = type_md5,
               .block_size = {8u, 4u, 1u},
               .spirv = spirv,
               .printers = printers,
               .constant_ubo_data = constant_data,
               .codegen_dialect = ShaderCodegenDialect::HLSL_SPIRV,
               .required_spirv_features2 =
                   lc::spirv::target_feature_v2::subgroup_rotate});
          auto header = compute_header(bytes);
          expect(eq(header.required_spirv_features2,
                    lc::spirv::target_feature_v2::subgroup_rotate));
          expect(eq(header.require_full_subgroups, uint8_t{0u}));

          // Mutating either new semantic-header field without recomputing the
          // canonical digest must fail closed.
          {
              auto tampered = bytes;
              auto tampered_header = header;
              tampered_header.required_spirv_features2 ^=
                  lc::spirv::target_feature_v2::subgroup_quad;
              replace_compute_header(tampered, tampered_header);
              MemoryBinaryStream stream{tampered};
              auto decoded = decode_compute_shader_artifact(stream);
              expect(decoded.error ==
                     ShaderArtifactCodecError::INVALID_HEADER);
          }
          {
              auto tampered = bytes;
              auto tampered_header = header;
              tampered_header.require_full_subgroups = 1u;
              replace_compute_header(tampered, tampered_header);
              MemoryBinaryStream stream{tampered};
              auto decoded = decode_compute_shader_artifact(stream);
              expect(decoded.error ==
                     ShaderArtifactCodecError::INVALID_HEADER);
          }

          // Even with a recomputed digest, unknown mask2 bits and non-canonical
          // binary flags are rejected by the header validator.
          {
              auto tampered = bytes;
              auto tampered_header = header;
              tampered_header.required_spirv_features2 |= 1ull << 63u;
              tampered_header.semantic_header_md5 =
                  shader_semantic_header_md5(tampered_header);
              replace_compute_header(tampered, tampered_header);
              MemoryBinaryStream stream{tampered};
              auto decoded = decode_compute_shader_artifact(stream);
              expect(decoded.error ==
                     ShaderArtifactCodecError::INVALID_HEADER);
          }
          {
              auto tampered = bytes;
              auto tampered_header = header;
              tampered_header.require_full_subgroups = 2u;
              tampered_header.semantic_header_md5 =
                  shader_semantic_header_md5(tampered_header);
              replace_compute_header(tampered, tampered_header);
              MemoryBinaryStream stream{tampered};
              auto decoded = decode_compute_shader_artifact(stream);
              expect(decoded.error ==
                     ShaderArtifactCodecError::INVALID_HEADER);
          }
      };

      "vk_compute_shader_artifact_dual_dispatch_variants_round_trip"_test = [] {
        using namespace lc::vk::detail;
        auto direct_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        auto indirect_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        std::array properties{
            sampler_property(),
            lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch,
                0u, 0u, 1u}};
        constexpr auto push_constant_size = 48u;
        auto shader_md5 = test_md5("codec-dual-variant-shader");
        auto type_md5 = test_md5("codec-dual-variant-types");
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .shader_md5 = shader_md5,
             .type_md5 = type_md5,
             .block_size = {16u, 1u, 1u},
             .spirv = direct_spirv,
             .indirect_spirv = indirect_spirv,
             .push_constant_size = push_constant_size,
             .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV});
        auto header = compute_header(bytes);
        expect(eq(header.indirect_spv_byte_size,
                  static_cast<uint64_t>(indirect_spirv.size() *
                                        sizeof(uint32_t))));
        expect(eq(header.push_constant_size, push_constant_size));
        expect(header.indirect_spv_md5 == byte_md5(luisa::span<const std::byte>{
                  reinterpret_cast<const std::byte *>(indirect_spirv.data()),
                  indirect_spirv.size() * sizeof(uint32_t)}))
            << "dual-variant artifact must digest the indirect SPIR-V module";

        MemoryBinaryIO io;
        static_cast<void>(io.write_shader_cache("compute-dual.vk", bytes));
        auto stream = io.read_shader_cache("compute-dual.vk");
        expect(stream != nullptr);
        auto decoded = decode_compute_shader_artifact(
            *stream, shader_md5, type_md5,
            ShaderCodegenDialect::XIR_SPIRV);
        expect(static_cast<bool>(decoded))
            << shader_artifact_codec_error_name(decoded.error);
        expect(decoded.artifact.spirv ==
               luisa::vector<uint32_t>{direct_spirv.begin(), direct_spirv.end()});
        expect(decoded.artifact.indirect_spirv ==
               luisa::vector<uint32_t>{indirect_spirv.begin(), indirect_spirv.end()});
        expect(eq(decoded.artifact.header.push_constant_size,
                  push_constant_size));
        expect(eq(decoded.artifact.header.indirect_spv_byte_size,
                  header.indirect_spv_byte_size));

        // A self-consistent artifact whose *indirect* variant is invalid
        // SPIR-V must fail validation at module index 1.
        auto malformed = bytes;
        auto indirect_offset =
            sizeof(ShaderSerHeader) +
            static_cast<size_t>(header.property_size) *
                sizeof(lc::shader_abi::Property) +
            static_cast<size_t>(header.kernel_arg_count) *
                sizeof(lc::vk::SavedArgument) +
            static_cast<size_t>(header.spv_byte_size);
        auto invalid_id_bound = 1u;
        std::memcpy(malformed.data() + indirect_offset + 3u * sizeof(uint32_t),
                    &invalid_id_bound, sizeof(invalid_id_bound));
        auto malformed_header = compute_header(malformed);
        auto indirect_bytes = luisa::span<const std::byte>{
            malformed.data() + indirect_offset,
            static_cast<size_t>(malformed_header.indirect_spv_byte_size)};
        malformed_header.indirect_spv_md5 = byte_md5(indirect_bytes);
        malformed_header.semantic_header_md5 =
            shader_semantic_header_md5(malformed_header);
        replace_compute_header(malformed, malformed_header);
        MemoryBinaryStream malformed_stream{malformed};
        auto malformed_result = decode_compute_shader_artifact(malformed_stream);
        expect(malformed_result.error ==
               ShaderArtifactCodecError::INVALID_SPIRV)
            << "a self-consistent dual-variant artifact must still validate "
               "the indirect SPIR-V module";
        expect(eq(malformed_result.failed_spirv_module_index, size_t{1u}))
            << "the indirect module must be reported as module index 1";
    };

    "vk_native_accel_role_word_round_trips_through_artifact_codec"_test = [] {
        using namespace lc::vk;
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        std::array properties{
            sampler_property(),
            lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::SPIRVAccelInstance,
                0u, 0u, 1u},
            lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch,
                0u, 1u, 1u}};
        std::array<SavedArgument, 1u> arguments{};
        arguments[0u].tag = luisa::compute::Type::Tag::ACCEL;
        arguments[0u].var_usage = luisa::compute::Usage::READ;
        arguments[0u].set_native_accel_roles(
            SavedArgument::native_accel_role_instance);
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .arguments = arguments,
             .shader_md5 = test_md5("codec-native-accel-role"),
             .type_md5 = test_md5("codec-native-accel-role-types"),
             .block_size = {1u, 1u, 1u},
             .spirv = spirv,
             .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV});
        MemoryBinaryStream stream{bytes};
        auto decoded = decode_compute_shader_artifact(stream);
        expect(static_cast<bool>(decoded))
            << shader_artifact_codec_error_name(decoded.error);
        expect(eq(decoded.artifact.arguments.size(), size_t{1u}));
        expect(eq(
            decoded.artifact.arguments[0u].resource_aux,
            SavedArgument::native_accel_role_instance));
        expect(decoded.artifact.arguments[0u]
                   .native_accel_uses_instance_buffer());
        expect(!decoded.artifact.arguments[0u]
                    .native_accel_uses_traversal());
    };

    "vk_native_unused_accel_owns_no_fallback_descriptors"_test = [] {
        using namespace lc::vk;
        using namespace lc::vk::detail;
        using lc::shader_abi::Property;
        using lc::shader_abi::ShaderVariableType;
        using luisa::compute::Type;
        using luisa::compute::Usage;

        auto unused_accel = SavedArgument{};
        unused_accel.tag = Type::Tag::ACCEL;
        unused_accel.var_usage = Usage::NONE;
        unused_accel.set_native_accel_roles(
            lc::spirv::kernel_argument_role::none);

        // A native shader whose only accel argument was proven unused by
        // optimized XIR has no SPIRVAccel* property at all. Even when the
        // caller requests the fallback-RTX shape (as the artifact codec
        // always does), that zero-role native accel owns zero descriptors.
        std::array<SavedArgument, 1u> only_unused_accel{unused_accel};
        constexpr std::array minimal_properties{
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 0u, 1u},
            sampler_property()};
        for (bool fallback_rtx : {false, true}) {
            auto plan = plan_shader_interface(
                {.properties = minimal_properties,
                 .arguments = only_unused_accel,
                 .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
                 .dialect = ShaderCodegenDialect::XIR_SPIRV,
                 .fallback_rtx = fallback_rtx});
            expect(static_cast<bool>(plan))
                << shader_interface_error_name(plan.error);
            expect(eq(plan.argument_buffer_binding_count, 0u));
            expect(eq(plan.resource_binding_count, 0u));
            expect(eq(plan.indirect_binding_count, 1u));
            expect(eq(plan.local_binding_count, 1u));
        }

        // Mixed used and unused native accels count only the persisted
        // hardware role properties of the used arguments.
        std::array<SavedArgument, 3u> mixed_accels{};
        mixed_accels[0u].tag = Type::Tag::ACCEL;
        mixed_accels[0u].var_usage = Usage::READ;
        mixed_accels[0u].set_native_accel_roles(
            SavedArgument::native_accel_role_traversal);
        mixed_accels[1u] = unused_accel;
        mixed_accels[2u].tag = Type::Tag::ACCEL;
        mixed_accels[2u].var_usage = Usage::READ;
        mixed_accels[2u].set_native_accel_roles(
            SavedArgument::native_accel_role_instance);
        constexpr std::array mixed_properties{
            Property{ShaderVariableType::SPIRVAccel, 0u, 0u, 1u},
            Property{ShaderVariableType::SPIRVAccelInstance, 0u, 1u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 2u, 1u},
            sampler_property()};
        auto mixed = plan_shader_interface(
            {.properties = mixed_properties,
             .arguments = mixed_accels,
             .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
             .dialect = ShaderCodegenDialect::XIR_SPIRV,
             .fallback_rtx = true});
        expect(static_cast<bool>(mixed))
            << shader_interface_error_name(mixed.error);
        expect(eq(mixed.resource_binding_count, 2u));
        expect(eq(mixed.local_binding_count, 3u));

        // A stray hardware descriptor for a zero-role native accel is not a
        // valid interface either.
        constexpr std::array stray_properties{
            Property{ShaderVariableType::SPIRVAccel, 0u, 0u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 1u, 1u},
            sampler_property()};
        auto stray = plan_shader_interface(
            {.properties = stray_properties,
             .arguments = only_unused_accel,
             .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
             .dialect = ShaderCodegenDialect::XIR_SPIRV,
             .fallback_rtx = true});
        expect(!static_cast<bool>(stray));

        // Legacy HLSL fallback artifacts still declare plain storage-buffer
        // views per accel argument (two unless write-only).
        std::array<SavedArgument, 2u> legacy_accels{};
        legacy_accels[0u].tag = Type::Tag::ACCEL;
        legacy_accels[0u].var_usage = Usage::READ;
        legacy_accels[1u].tag = Type::Tag::ACCEL;
        legacy_accels[1u].var_usage = Usage::WRITE;
        constexpr std::array legacy_properties{
            Property{ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
            Property{ShaderVariableType::StructuredBuffer, 0u, 1u, 1u},
            Property{ShaderVariableType::RWStructuredBuffer, 0u, 2u, 1u},
            Property{ShaderVariableType::ConstantValue, 0u, 0u, 1u},
            Property{ShaderVariableType::ConstantValue, 0u, 0u, 1u},
            sampler_property()};
        auto legacy = plan_shader_interface(
            {.properties = legacy_properties,
             .arguments = legacy_accels,
             .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
             .dialect = ShaderCodegenDialect::HLSL_SPIRV,
             .fallback_rtx = true});
        expect(static_cast<bool>(legacy))
            << shader_interface_error_name(legacy.error);
        expect(eq(legacy.resource_binding_count, 3u));
        expect(eq(legacy.local_binding_count, 3u));
    };

    "vk_native_unused_accel_round_trips_through_artifact_codec"_test = [] {
        using namespace lc::vk;
        using namespace lc::vk::detail;
        using lc::shader_abi::Property;
        using lc::shader_abi::ShaderVariableType;
        using luisa::compute::Type;
        using luisa::compute::Usage;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);

        // Mirrors a staged wavefront continuation whose SVM buffers, read/write
        // texture, and scalar uniforms are live while both captured accel
        // arguments were eliminated by XIR optimization.
        std::array<SavedArgument, 6u> arguments{};
        arguments[0u].tag = Type::Tag::BUFFER;
        arguments[0u].var_usage = Usage::READ_WRITE;
        arguments[0u].struct_size = 16u;
        arguments[0u].set_buffer_metadata_index(0u);
        arguments[1u].tag = Type::Tag::TEXTURE;
        arguments[1u].var_usage = Usage::READ_WRITE;
        arguments[1u].set_buffer_metadata_index(1u);
        for (size_t i = 2u; i < 4u; ++i) {
            arguments[i].tag = Type::Tag::ACCEL;
            arguments[i].var_usage = Usage::NONE;
            arguments[i].set_native_accel_roles(
                lc::spirv::kernel_argument_role::none);
        }
        arguments[4u] = uniform_int_argument();
        arguments[5u].tag = Type::Tag::BUFFER;
        arguments[5u].var_usage = Usage::NONE;
        arguments[5u].struct_size = 4u;
        arguments[5u].set_buffer_metadata_index(2u);

        constexpr std::array properties{
            Property{ShaderVariableType::StructuredBuffer, 0u, 0u, 1u},
            Property{ShaderVariableType::RWStructuredBuffer, 0u, 1u, 1u},
            Property{ShaderVariableType::SRVTextureHeap, 0u, 2u, 1u},
            Property{ShaderVariableType::UAVTextureHeap, 0u, 3u, 1u},
            Property{ShaderVariableType::StructuredBuffer, 0u, 4u, 1u},
            Property{ShaderVariableType::SPIRVIndirectDispatch, 0u, 5u, 1u},
            sampler_property()};
        auto plan = plan_shader_interface(
            {.properties = properties,
             .arguments = arguments,
             .stage_mask = DescriptorInterfaceStageMask::COMPUTE,
             .dialect = ShaderCodegenDialect::XIR_SPIRV,
             .fallback_rtx = true});
        expect(static_cast<bool>(plan))
            << shader_interface_error_name(plan.error);
        expect(eq(plan.argument_buffer_binding_count, 1u));
        expect(eq(plan.resource_binding_count, 4u));
        expect(eq(plan.indirect_binding_count, 1u));
        expect(eq(plan.local_binding_count, 6u));

        auto shader_md5 = test_md5("codec-native-unused-accel");
        auto type_md5 = test_md5("codec-native-unused-accel-types");
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .arguments = arguments,
             .shader_md5 = shader_md5,
             .type_md5 = type_md5,
             .block_size = {32u, 1u, 1u},
             .spirv = spirv,
             .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV});
        MemoryBinaryStream stream{bytes};
        auto decoded = decode_compute_shader_artifact(
            stream, shader_md5, type_md5,
            ShaderCodegenDialect::XIR_SPIRV);
        expect(static_cast<bool>(decoded))
            << shader_artifact_codec_error_name(decoded.error);
        expect(eq(decoded.artifact.arguments.size(), arguments.size()));
        expect(eq(decoded.artifact.properties.size(), properties.size()));
        for (size_t i = 2u; i < 4u; ++i) {
            expect(decoded.artifact.arguments[i].tag == Type::Tag::ACCEL);
            expect(decoded.artifact.arguments[i].var_usage == Usage::NONE);
            expect(decoded.artifact.arguments[i].has_explicit_native_accel_roles());
            expect(eq(decoded.artifact.arguments[i].native_accel_roles(), 0u));
        }
    };

    "vk_compute_shader_artifact_expanded_argument_limit_round_trips_through_cache"_test = [] {
        using namespace lc::vk;
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        auto round_trip_args = [&](size_t buffer_arg_count, size_t total_arg_count,
                                   luisa::string_view label) {
            luisa::vector<lc::shader_abi::Property> properties;
            luisa::vector<SavedArgument> arguments;
            arguments.reserve(total_arg_count);
            uint32_t reg = 0u;
            const bool has_uniform = total_arg_count > buffer_arg_count;
            const bool need_arg_buf = has_uniform || buffer_arg_count > 0u;
            if (need_arg_buf) {
                properties.push_back(
                    {lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, reg++, 1u});
            }
            for (size_t i = 0u; i < buffer_arg_count; ++i) {
                SavedArgument arg{};
                arg.tag = luisa::compute::Type::Tag::BUFFER;
                arg.var_usage = luisa::compute::Usage::READ;
                arg.struct_size = 4u;
                arg.set_buffer_metadata_index(static_cast<uint32_t>(i));
                arguments.push_back(arg);
                properties.push_back(
                    {lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, reg++, 1u});
            }
            for (size_t i = buffer_arg_count; i < total_arg_count; ++i) {
                arguments.push_back(uniform_int_argument());
            }
            properties.push_back(
                {lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch, 0u, reg++, 1u});
            properties.push_back(sampler_property());

            auto shader_md5 = test_md5(label);
            auto type_md5 = test_md5("wide-arg-types");
            auto bytes = encode_compute_shader_artifact(
                {.properties = properties,
                 .arguments = arguments,
                 .shader_md5 = shader_md5,
                 .type_md5 = type_md5,
                 .block_size = {32u, 1u, 1u},
                 .spirv = spirv,
                 .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV});

            MemoryBinaryIO io;
            const luisa::string cache_name{label};
            static_cast<void>(io.write_shader_cache(cache_name, bytes));
            auto stream = io.read_shader_cache(cache_name);
            expect(stream != nullptr);
            auto decoded = decode_compute_shader_artifact(
                *stream, shader_md5, type_md5,
                ShaderCodegenDialect::XIR_SPIRV);
            expect(static_cast<bool>(decoded))
                << shader_artifact_codec_error_name(decoded.error);
            expect(eq(decoded.artifact.header.kernel_arg_count,
                      static_cast<uint32_t>(total_arg_count)));
            expect(eq(decoded.artifact.arguments.size(), total_arg_count));
            expect(eq(decoded.artifact.properties.size(), properties.size()));
            for (size_t i = 0u; i < total_arg_count; ++i) {
                expect(decoded.artifact.arguments[i].tag == arguments[i].tag);
                expect(decoded.artifact.arguments[i].var_usage ==
                       arguments[i].var_usage);
                expect(eq(decoded.artifact.arguments[i].struct_size,
                          arguments[i].struct_size));
                expect(eq(decoded.artifact.arguments[i].buffer_metadata_index(),
                          arguments[i].buffer_metadata_index()));
            }
            return bytes;
        };

        // 1) Loft VT scale (>64): 64 buffers + 2 uniforms = 66 arguments, 67 properties.
        static_cast<void>(round_trip_args(64u, 66u, "wide-args-66"));
        // 2) Full expanded cap: 256 arguments (max_shader_argument_count).
        auto max_bytes = round_trip_args(
            240u, static_cast<size_t>(max_shader_argument_count), "wide-args-256");

        // 3) Fail closed above max_shader_argument_count (257).
        auto header = compute_header(max_bytes);
        header.kernel_arg_count =
            static_cast<uint32_t>(max_shader_argument_count) + 1u;
        header.semantic_header_md5 = shader_semantic_header_md5(header);
        replace_compute_header(max_bytes, header);
        MemoryBinaryStream oversized_stream{max_bytes};
        auto oversized = decode_compute_shader_artifact(oversized_stream);
        expect(!static_cast<bool>(oversized));
    };

#ifdef LUISA_XIR_TO_SPIRV
    "vk_xir_raster_codec_checks_rehashed_stage_and_layout"_test = [] {
        using namespace lc::vk::detail;
        auto vertex = assemble_shader_module(ShaderArtifactSpirvStage::VERTEX);
        auto fragment = assemble_shader_module(ShaderArtifactSpirvStage::FRAGMENT);
        std::array properties{sampler_property()};
        auto key = test_md5("xir-raster");
        auto types = test_md5("xir-types");
        lc::vk::RasterStageABI abi{};
        abi.layout.color_count = 1u;
        auto &mesh = abi.layout.mesh;
        mesh.stream_count = mesh.attribute_count = 1u;
        mesh.attributes[0] = {compute::VertexAttributeType::Position, static_cast<uint8_t>(compute::PixelFormat::RGBA32F), 0u, 0u};
        mesh.strides[0] = 16u;
        auto bytes = encode_raster_shader_artifact(
            {.properties = properties, .shader_md5 = key, .type_md5 = types, .vertex_spirv = vertex, .pixel_spirv = fragment, .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV, .raster_abi = abi});
        auto decode = [&](const auto &data) {
            MemoryBinaryStream stream{data};
            return decode_raster_shader_artifact(stream, key, types, ShaderCodegenDialect::XIR_SPIRV);
        };
        auto result = decode(bytes);
        expect(static_cast<bool>(result)) << shader_artifact_codec_error_name(result.error);
        if (!result) { return; }
        expect(result.artifact.raster_abi.layout.mesh == mesh);
        expect(result.artifact.vertex_spirv == luisa::vector<uint32_t>{vertex.begin(), vertex.end()});
        expect(result.artifact.pixel_spirv == luisa::vector<uint32_t>{fragment.begin(), fragment.end()});
        // The extension ends with the semantic header digest and its own
        // digest. Recompute both so rejection must come from inner validation.
        auto payload = bytes.size() - sizeof(properties) - (vertex.size() + fragment.size()) * sizeof(uint32_t);
        auto digest = payload - sizeof(vstd::MD5);
        auto rehash = [&](auto &blob) {
            auto checksum = byte_md5(luisa::span<const std::byte>{blob}.subspan(sizeof(RasterSerHeader), digest - sizeof(RasterSerHeader)));
            std::memcpy(blob.data() + digest, &checksum, sizeof(checksum));
        };
        auto bad = bytes;
        auto previous = lc::vk::kRasterCodegenRevision - 1u;
        std::memcpy(bad.data() + sizeof(RasterSerHeader) + sizeof(abi), &previous, sizeof(previous));
        rehash(bad);
        expect(decode(bad).error == ShaderArtifactCodecError::INVALID_HEADER);
        bad = bytes;
        abi.captures = 1u;
        std::memcpy(bad.data() + sizeof(RasterSerHeader), &abi, sizeof(abi));
        rehash(bad);
        expect(decode(bad).error == ShaderArtifactCodecError::INVALID_HEADER);
        bad = bytes;
        RasterSerHeader header{};
        std::memcpy(&header, bad.data(), sizeof(header));
        auto start = payload + sizeof(properties);
        std::memcpy(bad.data() + start, fragment.data(), header.pixel_spv_byte_size);
        std::memcpy(bad.data() + start + header.pixel_spv_byte_size, vertex.data(), header.vert_spv_byte_size);
        std::swap(header.vert_spv_byte_size, header.pixel_spv_byte_size);
        std::swap(header.vert_spv_md5, header.pixel_spv_md5);
        header.semantic_header_md5 = raster_semantic_header_md5(header);
        std::memcpy(bad.data(), &header, sizeof(header));
        std::memcpy(bad.data() + digest - sizeof(vstd::MD5), &header.semantic_header_md5, sizeof(vstd::MD5));
        rehash(bad);
        auto swapped = decode(bad);
        expect(swapped.error == ShaderArtifactCodecError::INVALID_SPIRV) << shader_artifact_codec_error_name(swapped.error);
    };
#endif

    "vk_raster_shader_artifact_codec_round_trips_through_binary_io"_test = [] {
        using namespace lc::vk::detail;
        auto vertex = assemble_shader_module(
            ShaderArtifactSpirvStage::VERTEX);
        auto fragment = assemble_shader_module(
            ShaderArtifactSpirvStage::FRAGMENT);
        std::array properties{sampler_property()};
        auto shader_md5 = test_md5("codec-raster-shader");
        auto type_md5 = test_md5("codec-raster-types");
          auto bytes = encode_raster_shader_artifact(
              {.properties = properties,
               .shader_md5 = shader_md5,
               .type_md5 = type_md5,
               .vertex_spirv = vertex,
               .pixel_spirv = fragment,
               .codegen_dialect = ShaderCodegenDialect::HLSL_SPIRV,
               .required_spirv_features2 =
                   lc::spirv::target_feature_v2::subgroup_clock |
                   lc::spirv::target_feature_v2::subgroup_partitioned_ext});

        MemoryBinaryIO io;
        static_cast<void>(io.write_shader_cache("raster.vk", bytes));
        auto stream = io.read_shader_cache("raster.vk");
        expect(stream != nullptr);
        auto decoded = decode_raster_shader_artifact(
            *stream, shader_md5, type_md5,
            ShaderCodegenDialect::HLSL_SPIRV);
        expect(static_cast<bool>(decoded))
            << shader_artifact_codec_error_name(decoded.error);
        expect(eq(decoded.artifact.properties.size(), 1u));
        expect(decoded.artifact.vertex_spirv ==
               luisa::vector<uint32_t>{vertex.begin(), vertex.end()});
        expect(decoded.artifact.pixel_spirv ==
               luisa::vector<uint32_t>{fragment.begin(), fragment.end()});
          expect(decoded.artifact.arguments.empty());
          expect(decoded.artifact.printers.empty());
          expect(eq(
              decoded.artifact.header.required_spirv_features2,
              lc::spirv::target_feature_v2::subgroup_clock |
              lc::spirv::target_feature_v2::subgroup_partitioned_ext));

          MemoryBinaryStream wrong_dialect_stream{bytes};
        auto wrong_dialect = decode_raster_shader_artifact(
            wrong_dialect_stream, shader_md5, type_md5,
            ShaderCodegenDialect::XIR_SPIRV);
        expect(wrong_dialect.error ==
               ShaderArtifactCodecError::CODEGEN_DIALECT_MISMATCH);

        MemoryBinaryStream truncated{
            luisa::span<const std::byte>{bytes.data(), bytes.size() - 1u}};
        auto truncated_result = decode_raster_shader_artifact(
            truncated, shader_md5, type_md5);
        expect(truncated_result.error ==
               ShaderArtifactCodecError::INVALID_SECTION_SIZES);

        auto tampered = bytes;
        tampered.back() ^= std::byte{0x40u};
        MemoryBinaryStream tampered_stream{tampered};
        auto tampered_result = decode_raster_shader_artifact(
            tampered_stream, shader_md5, type_md5);
        expect(tampered_result.error ==
               ShaderArtifactCodecError::SECTION_DIGEST_MISMATCH);
    };

    "vk_shader_artifact_codec_rejects_truncation_and_tampering"_test = [] {
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        std::array properties{sampler_property()};
        auto shader_md5 = test_md5("codec-integrity-shader");
        auto type_md5 = test_md5("codec-integrity-types");
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .shader_md5 = shader_md5,
             .type_md5 = type_md5,
             .block_size = {1u, 1u, 1u},
             .spirv = spirv,
             .codegen_dialect = ShaderCodegenDialect::HLSL_SPIRV});

        // A self-consistent artifact from the preceding XIR pipeline
        // must miss, independently of its checksums and source identity.
        auto stale = bytes;
        auto old_header = compute_header(stale);
        expect(old_header.pipeline_ver == luisa::compute::xir::pipeline_revision);
        --old_header.pipeline_ver;
        old_header.semantic_header_md5 = shader_semantic_header_md5(old_header);
        replace_compute_header(stale, old_header);
        MemoryBinaryStream old_stream{stale};
        auto old = decode_compute_shader_artifact(old_stream, shader_md5, type_md5);
        expect(old.error == ShaderArtifactCodecError::INVALID_HEADER);

        MemoryBinaryStream truncated{
            luisa::span<const std::byte>{bytes.data(), bytes.size() - 1u}};
        auto truncated_result = decode_compute_shader_artifact(
            truncated, shader_md5, type_md5);
        expect(truncated_result.error ==
               ShaderArtifactCodecError::INVALID_SECTION_SIZES);

        auto tampered = bytes;
        tampered.back() ^= std::byte{0x80u};
        MemoryBinaryStream tampered_stream{tampered};
        auto tampered_result = decode_compute_shader_artifact(
            tampered_stream, shader_md5, type_md5);
        expect(tampered_result.error ==
               ShaderArtifactCodecError::SECTION_DIGEST_MISMATCH);

        auto wrong_type_stream = MemoryBinaryStream{bytes};
        auto identity_result = decode_compute_shader_artifact(
            wrong_type_stream, shader_md5, test_md5("wrong-types"));
        expect(identity_result.error ==
               ShaderArtifactCodecError::IDENTITY_MISMATCH);

        MemoryBinaryStream wrong_dialect_stream{bytes};
        auto dialect_result = decode_compute_shader_artifact(
            wrong_dialect_stream, shader_md5, type_md5,
            ShaderCodegenDialect::XIR_SPIRV);
        expect(dialect_result.error ==
               ShaderArtifactCodecError::CODEGEN_DIALECT_MISMATCH);
    };

    "vk_shader_artifact_codec_validates_spirv_after_recomputed_hashes"_test = [] {
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        std::array properties{
            sampler_property(),
            lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch,
                0u, 0u, 1u}};
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .shader_md5 = test_md5("codec-malformed-spirv"),
             .type_md5 = test_md5("codec-malformed-types"),
             .block_size = {1u, 1u, 1u},
             .spirv = spirv,
             .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV});
        auto header = compute_header(bytes);
        auto spirv_offset = sizeof(ShaderSerHeader) +
                            header.property_size * sizeof(lc::shader_abi::Property) +
                            header.kernel_arg_count * sizeof(lc::vk::SavedArgument);
        // Keep instruction framing and the compute "main" entry point intact,
        // but make every declared result id exceed the module id bound. This
        // passes the codec's structural preflight and must reach SPIRV-Tools.
        auto invalid_id_bound = 1u;
        std::memcpy(
            bytes.data() + spirv_offset + 3u * sizeof(uint32_t),
            &invalid_id_bound, sizeof(invalid_id_bound));
        auto spirv_bytes = luisa::span<const std::byte>{
            bytes.data() + spirv_offset,
            static_cast<size_t>(header.spv_byte_size)};
        header.spv_md5 = byte_md5(spirv_bytes);
        header.semantic_header_md5 = shader_semantic_header_md5(header);
        replace_compute_header(bytes, header);

        MemoryBinaryStream stream{bytes};
        auto decoded = decode_compute_shader_artifact(stream);
        expect(decoded.error == ShaderArtifactCodecError::INVALID_SPIRV)
            << "a self-consistent section hash must not bypass Vulkan SPIR-V validation";
    };

    "vk_shader_artifact_codec_rejects_self_consistent_invalid_printer_records"_test = [] {
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE);
        auto properties = compute_printer_properties();
        std::array arguments{uniform_int_argument()};
        auto printer_argument_pack = luisa::compute::Type::structure(
            {luisa::compute::Type::from("uint")});
        std::array printers{
            std::pair{luisa::string{"value={}"},
                      printer_argument_pack}};
        auto bytes = encode_compute_shader_artifact(
            {.properties = properties,
             .arguments = arguments,
             .shader_md5 = test_md5("codec-invalid-printer"),
             .type_md5 = test_md5("codec-invalid-printer-types"),
             .block_size = {1u, 1u, 1u},
             .spirv = spirv,
             .printers = printers,
             .codegen_dialect = ShaderCodegenDialect::HLSL_SPIRV});
        auto header = compute_header(bytes);
        auto printer_offset = sizeof(ShaderSerHeader) +
                              header.property_size * sizeof(lc::shader_abi::Property) +
                              header.kernel_arg_count * sizeof(lc::vk::SavedArgument) +
                              header.spv_byte_size;
        constexpr auto format = "value={}"sv;
        auto decode_after_rehash = [printer_offset](
                                       luisa::vector<std::byte> candidate) {
            auto candidate_header = compute_header(candidate);
            auto printer_bytes = luisa::span<const std::byte>{
                candidate.data() + printer_offset,
                static_cast<size_t>(candidate_header.printer_size_bytes)};
            candidate_header.printer_md5 = byte_md5(printer_bytes);
            candidate_header.semantic_header_md5 =
                shader_semantic_header_md5(candidate_header);
            replace_compute_header(candidate, candidate_header);
            MemoryBinaryStream stream{candidate};
            return decode_compute_shader_artifact(stream).error;
        };

        auto invalid_type = bytes;
        auto type_offset = printer_offset + format.size() + 1u;
        invalid_type[type_offset] = std::byte{'!'};
        expect(decode_after_rehash(std::move(invalid_type)) ==
               ShaderArtifactCodecError::INVALID_PRINTER_PAYLOAD)
            << "a self-consistent artifact must reject an invalid printer type "
               "without entering Type::from's fatal parser";

        auto invalid_format = bytes;
        invalid_format[printer_offset + format.size() - 1u] =
            std::byte{'x'};
        expect(decode_after_rehash(std::move(invalid_format)) ==
               ShaderArtifactCodecError::INVALID_PRINTER_PAYLOAD)
            << "a self-consistent artifact must reject a format string that "
               "would violate ShaderPrintFormatter's brace contract";
    };

    "vk_shader_artifact_codec_rejects_a_valid_module_for_the_wrong_stage"_test = [] {
        using namespace lc::vk::detail;
        auto vertex = assemble_shader_module(
            ShaderArtifactSpirvStage::VERTEX);
        std::array modules{
            luisa::span<const uint32_t>{vertex}};
        constexpr std::array expected_stages{
            ShaderArtifactSpirvStage::COMPUTE};
        auto validation = validate_spirv_artifact_modules(
            ShaderCodegenDialect::HLSL_SPIRV, 0u,
            modules, expected_stages);
        expect(validation.error ==
               ShaderArtifactCodecError::INVALID_SPIRV)
            << "Vulkan validation alone does not prove that an artifact's "
               "entry point matches its pipeline stage";
        expect(eq(validation.failed_module_index, 0u));
    };

    "vk_native_raster_artifact_reconciles_graphics_capabilities"_test = [] {
        using namespace lc::vk::detail;
        using namespace lc::spirv::raster_feature;
        using Stage = ShaderArtifactSpirvStage;
        auto vertex = assemble_shader_module(Stage::VERTEX, "OpCapability SampleRateShading\n");
        auto fragment = assemble_shader_module(
            Stage::FRAGMENT, "OpCapability Geometry\n"
                             "OpCapability FragmentBarycentricKHR\n"
                             "OpCapability DemoteToHelperInvocationEXT\n"
                             "OpExtension \"SPV_EXT_demote_to_helper_invocation\"\n"
                             "OpExtension \"SPV_KHR_fragment_shader_barycentric\"\n");
        std::array modules{luisa::span<const uint32_t>{vertex}, luisa::span<const uint32_t>{fragment}};
        constexpr std::array stages{Stage::VERTEX, Stage::FRAGMENT};
        auto check = [&](uint32_t features) {
            return validate_spirv_artifact_modules(ShaderCodegenDialect::XIR_SPIRV, 0u, modules, stages, features);
        };
        auto exact = check(kCapabilityMask);
        expect(static_cast<bool>(exact)) << exact.diagnostics;
        expect(eq(exact.reconciled_raster_features, kCapabilityMask));
        for (auto bit : {kFragmentShaderBarycentric, kGeometryShader, kSampleRateShading,
                         kShaderDemoteToHelperInvocation}) {
            auto omitted = check(kCapabilityMask & ~bit);
            expect(omitted.error == ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH);
            expect(eq(omitted.reconciled_raster_features, kCapabilityMask));
        }
        auto ordinary = assemble_shader_module(Stage::FRAGMENT);
        modules[1] = ordinary;
        auto stale = check(kCapabilityMask);
        expect(stale.error == ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH);
        expect(eq(stale.reconciled_raster_features, kSampleRateShading));
        // No OpImageWrite remains, but the storage image still needs the
        // pipeline store feature unless the variable itself is NonWritable.
        constexpr auto image =
            "OpDecorate %uav DescriptorSet 0\n"
            "OpDecorate %uav Binding 0\n"
            "%f = OpTypeFloat 32\n"
            "%img = OpTypeImage %f 2D 0 0 0 2 Rgba32f\n"
            "%ptr = OpTypePointer UniformConstant %img\n"
            "%uav = OpVariable %ptr UniformConstant\n";
        auto vs = assemble_shader_module(Stage::VERTEX, {}, image);
        auto ps = assemble_shader_module(Stage::FRAGMENT, {}, image);
        modules = {luisa::span<const uint32_t>{vs}, luisa::span<const uint32_t>{ps}};
        constexpr auto stores = kVertexPipelineStoresAndAtomics | kFragmentStoresAndAtomics;
        auto missing = check(0u);
        expect(missing.error == ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH) << missing.diagnostics;
        expect(eq(missing.reconciled_raster_features, stores));
        expect(static_cast<bool>(check(stores)));
        auto readonly = assemble_shader_module(Stage::FRAGMENT, {}, std::string{"OpDecorate %uav NonWritable\n"} + image);
        modules[1] = readonly;
        expect(static_cast<bool>(check(kVertexPipelineStoresAndAtomics)));
        constexpr auto block =
            "OpDecorate %buf DescriptorSet 0\n"
            "OpDecorate %buf Binding 0\n"
            "OpDecorate %block Block\n"
            "OpMemberDecorate %block 0 Offset 0\n"
            "OpMemberDecorate %block 1 Offset 4\n"
            "OpMemberDecorate %block 0 NonWritable\n"
            "%f = OpTypeFloat 32\n"
            "%block = OpTypeStruct %f %f\n"
            "%ptr = OpTypePointer StorageBuffer %block\n"
            "%buf = OpVariable %ptr StorageBuffer\n";
        auto partial = assemble_shader_module(Stage::FRAGMENT, {}, block);
        modules[1] = partial;
        expect(static_cast<bool>(check(stores)));
        auto immutable = assemble_shader_module(Stage::FRAGMENT, {}, std::string{"OpMemberDecorate %block 1 NonWritable\n"} + block);
        modules[1] = immutable;
        expect(static_cast<bool>(check(kVertexPipelineStoresAndAtomics)));
        auto unknown = check(1u << 31u);
        expect(unknown.error == ShaderArtifactCodecError::INVALID_HEADER);
    };

    "vk_native_shader_artifact_codec_reconciles_exact_and_union_masks"_test = [] {
        using namespace lc::vk::detail;
        auto int64_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE,
            "OpCapability Int64\n");
        auto float64_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE,
            "OpCapability Float64\n");
        constexpr auto emission_owned =
            lc::spirv::target_feature::sampler_anisotropy;
        constexpr auto expected_union =
            emission_owned |
            lc::spirv::target_feature::shader_int64 |
            lc::spirv::target_feature::shader_float64;
        std::array modules{
            luisa::span<const uint32_t>{int64_spirv},
            luisa::span<const uint32_t>{float64_spirv}};
        constexpr std::array stages{
            ShaderArtifactSpirvStage::COMPUTE,
            ShaderArtifactSpirvStage::COMPUTE};
        auto exact = validate_spirv_artifact_modules(
            ShaderCodegenDialect::XIR_SPIRV, expected_union,
            modules, stages);
        expect(static_cast<bool>(exact));
        expect(eq(exact.reconciled_features, expected_union));

        auto omitted = validate_spirv_artifact_modules(
            ShaderCodegenDialect::XIR_SPIRV, emission_owned,
            modules, stages);
        expect(omitted.error ==
               ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH);
        expect(eq(omitted.reconciled_features, expected_union));
    };

    "vk_native_shader_artifact_codec_rejects_mask_tampering_but_llvm_does_not_reconcile"_test = [] {
        using namespace lc::vk::detail;
        auto spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE,
            "OpCapability Int64\n");
        std::array native_properties{
            lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch,
                0u, 0u, 1u},
            sampler_property()};
        constexpr auto native_requirements =
            lc::spirv::target_feature::shader_int64 |
            lc::spirv::target_feature::sampler_anisotropy;
        auto native_bytes = encode_compute_shader_artifact(
            {.properties = native_properties,
             .shader_md5 = test_md5("codec-native-mask"),
             .type_md5 = test_md5("codec-native-types"),
             .block_size = {1u, 1u, 1u},
             .spirv = spirv,
             .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV,
             .required_spirv_features = native_requirements});
        auto native_header = compute_header(native_bytes);
        native_header.required_spirv_features =
            lc::spirv::target_feature::sampler_anisotropy;
        native_header.semantic_header_md5 =
            shader_semantic_header_md5(native_header);
        replace_compute_header(native_bytes, native_header);
        MemoryBinaryStream native_stream{native_bytes};
        auto native_decoded = decode_compute_shader_artifact(native_stream);
        expect(native_decoded.error ==
               ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH);

        std::array llvm_properties{sampler_property()};
        auto llvm_bytes = encode_compute_shader_artifact(
            {.properties = llvm_properties,
             .shader_md5 = test_md5("codec-llvm-mask"),
             .type_md5 = test_md5("codec-llvm-types"),
             .block_size = {1u, 1u, 1u},
             .spirv = spirv,
             .codegen_dialect = ShaderCodegenDialect::LLVM_SPIRV,
             .required_spirv_features =
                 lc::spirv::target_feature::sampler_anisotropy});
        MemoryBinaryStream llvm_stream{llvm_bytes};
        auto llvm_decoded = decode_compute_shader_artifact(llvm_stream);
        expect(static_cast<bool>(llvm_decoded))
            << "LLVM artifacts must validate SPIR-V but retain their own persisted feature contract";
        expect(eq(
            llvm_decoded.artifact.header.required_spirv_features,
            lc::spirv::target_feature::sampler_anisotropy));
    };
    "vk_shader_artifact_codec_reconciles_ext_cooperative_vector_and_isolates_nv"_test = [] {
        using namespace lc::vk::detail;
        using namespace lc::spirv;
        constexpr auto ext_bit = target_feature::cooperative_vector_ext;
        constexpr auto nv_bit = target_feature::cooperative_vector;
        expect(eq(ext_bit & nv_bit, 0u));
        auto ext_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE,
            "OpCapability CooperativeVectorEXT\n"
            "OpExtension \"SPV_EXT_cooperative_vector\"\n");
        auto training_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE,
            "OpCapability CooperativeVectorTrainingEXT\n"
            "OpExtension \"SPV_EXT_cooperative_vector\"\n");
        auto nv_spirv = assemble_shader_module(
            ShaderArtifactSpirvStage::COMPUTE,
            "OpCapability CooperativeVectorNV\n"
            "OpExtension \"SPV_NV_cooperative_vector\"\n");
        constexpr std::array stages{ShaderArtifactSpirvStage::COMPUTE};
        for (const auto &module : {ext_spirv, training_spirv}) {
            std::array modules{luisa::span<const uint32_t>{module}};
            auto exact = validate_spirv_artifact_modules(
                ShaderCodegenDialect::XIR_SPIRV, ext_bit, modules, stages);
            expect(static_cast<bool>(exact)) << exact.diagnostics;
            expect(eq(exact.reconciled_features, ext_bit));
            auto omitted = validate_spirv_artifact_modules(
                ShaderCodegenDialect::XIR_SPIRV, 0u, modules, stages);
            expect(omitted.error == ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH);
            expect(eq(omitted.reconciled_features, ext_bit));
            auto wrong = validate_spirv_artifact_modules(
                ShaderCodegenDialect::XIR_SPIRV, nv_bit, modules, stages);
            expect(wrong.error == ShaderArtifactCodecError::NATIVE_FEATURE_MASK_MISMATCH);
            expect(eq(wrong.reconciled_features, ext_bit));
        }
        std::array nv_modules{luisa::span<const uint32_t>{nv_spirv}};
        auto nv_exact = validate_spirv_artifact_modules(
            ShaderCodegenDialect::XIR_SPIRV, nv_bit, nv_modules, stages);
        expect(static_cast<bool>(nv_exact)) << nv_exact.diagnostics;
        expect(eq(nv_exact.reconciled_features, nv_bit));
        expect(eq(nv_exact.reconciled_features & ext_bit, 0u));
        // Device compatibility is strict across the NV/EXT split.
        constexpr auto nv_device = nv_bit;
        constexpr auto ext_device = ext_bit;
        auto ext_on_nv = check_spirv_target_feature_requirements(ext_bit, nv_device);
        expect(!static_cast<bool>(ext_on_nv));
        expect(eq(ext_on_nv.missing_required_bits, ext_bit));
        expect(eq(ext_on_nv.unknown_required_bits, 0u));
        expect(static_cast<bool>(check_spirv_target_feature_requirements(ext_bit, ext_device)));
        auto nv_on_ext = check_spirv_target_feature_requirements(nv_bit, ext_device);
        expect(!static_cast<bool>(nv_on_ext));
        expect(eq(nv_on_ext.missing_required_bits, nv_bit));
        expect(eq(nv_on_ext.unknown_required_bits, 0u));
        expect(static_cast<bool>(check_spirv_target_feature_requirements(nv_bit, nv_device)));
        // Persisted feature masks round-trip through the compute artifact codec.
        std::array native_properties{
            lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch,
                0u, 0u, 1u},
            sampler_property()};
        auto shader_md5 = test_md5("codec-ext-coopvec");
        auto type_md5 = test_md5("codec-ext-coopvec-types");
        auto bytes = encode_compute_shader_artifact(
            {.properties = native_properties,
            .shader_md5 = shader_md5,
            .type_md5 = type_md5,
            .block_size = {1u, 1u, 1u},
            .spirv = ext_spirv,
            .codegen_dialect = ShaderCodegenDialect::XIR_SPIRV,
            .required_spirv_features = ext_bit});
        MemoryBinaryStream stream{bytes};
        auto decoded = decode_compute_shader_artifact(
            stream, shader_md5, type_md5,
            ShaderCodegenDialect::XIR_SPIRV);
        expect(static_cast<bool>(decoded))
            << shader_artifact_codec_error_name(decoded.error)
            << " " << decoded.diagnostics;
        expect(eq(decoded.artifact.header.required_spirv_features, ext_bit));
        expect(eq(decoded.artifact.header.required_spirv_features & nv_bit, 0u));
        expect(decoded.artifact.spirv ==
            luisa::vector<uint32_t>{ext_spirv.begin(), ext_spirv.end()});
    };
#endif
}
