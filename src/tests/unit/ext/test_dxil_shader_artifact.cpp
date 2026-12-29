// Host test for the native DirectX shader artifact (v9 `XIR_DXIL` dialect),
// target `test_dxil_shader_artifact` of the M1c plan.
//
// The whole test runs on a plain host process: `ShaderSerializer::SerializeNativeRaw`
// and `ShaderSerializer::ParseNativeArtifact` are the device-free halves of the
// artifact contract, so no D3D12 device, no GPU and no DXC is needed. Every case
// mutates a *real* artifact produced from a real `lc::dxil::compile_dxil` result, so
// the checks are exercised against the actual writer/reader pair:
//
//   1  valid round trip recovers properties, saved arguments, container bytes,
//      block size, validation count, dialect, shader model and feature mask;
//   2  header version 7 (legacy HLSL) is rejected;
//   3  dialect `LegacyHLSL` / an unknown dialect are rejected;
//   4  a foreign codegen ABI version is rejected;
//   5  a shader model above the device maximum is rejected, an equal one is not;
//   6  an unsupported target-feature bit is rejected;
//   7  truncation at every section boundary fails closed (no crash, no over-read);
//   8  a single flipped payload byte is caught by the checksum;
//   9  a corrupted `DXBC` magic is caught even with a recomputed checksum;
//  10  `checkMD5` / `typeMD5` mismatches are rejected;
//  11  the thread-group shape is validated against the D3D12 limits;
//  12  the required shader model must be a real Shader Model 6.5..6.9 value;
//  13  the DXIL payload must be a self-consistent `DXBC` container with a `DXIL`
//      part (size, part table, part offsets, part payloads, part kind);
//  14  every persisted `Property::type` must be a real `ShaderVariableType`;
//  15  every persisted `SavedArgument` must carry a real `Type::Tag` and usage
//      flags inside `Usage::READ_WRITE`;
//  16  the v9 packed wave-size metadata round-trips (single, SM 6.8 range and
//      `require_full_subgroups`) and writes its reserved tail as zero;
//  17  D-X4 load-time validation reconciles the required wave size against the
//      device wave-size interval, wave-operation capability and shader model,
//      including when `checkMD5 == nullopt`.
//
// The translation unit includes no HLSL header, no DXC header and no D3D12 device.
#include "ut/ut.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/raster/raster_kernel.h>

// Must come after the LUISA headers: it pulls in <Windows.h>/<d3dx12.h>, whose
// `min`/`max` macros would otherwise break the STL headers above.
#include "Shader/ShaderSerializer.h"
#include "Shader/NativeRasterArtifact.h"
#include "dxil_codegen/raster.h"

#include "dxil_codegen/entry.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

// The artifact contract lives in `lc::dx` (it is the DirectX container format), so
// the names are pulled in explicitly rather than with a `using namespace`.
using lc::dx::kMinNativeCodeBytes;
using lc::dx::kNativeHeaderVersion;
using lc::dx::NativeDeviceWaveSizeLimits;
using lc::dx::NativeShaderArtifactMetadata;
using lc::dx::NativeShaderHeader;
using lc::dx::NativeWaveSizeMetadata;
using lc::dx::ParsedNativeArtifact;
using lc::dx::SavedArgument;
using lc::dx::ShaderArtifactDialect;
using lc::dx::ShaderSerializer;
using lc::dx::shader_model_to_header_value;

namespace {

constexpr auto k_block_size = luisa::uint3{256u, 1u, 1u};

/// A structurally valid (but not device-usable) root-signature blob. The reader
/// only requires it to be nonempty and inside the buffer; a real device would
/// reject these bytes in `CreateRootSignature`, which is exactly why the host
/// test can exercise the format without a device.
[[nodiscard]] vstd::vector<std::byte> dummy_root_signature() noexcept {
    vstd::vector<std::byte> bytes;
    bytes.resize(48u);
    for (auto i : vstd::range(bytes.size())) {
        bytes[i] = static_cast<std::byte>(0x40u + (i & 0x0fu));
    }
    return bytes;
}

/// `SavedArgument` vector built from the compiler's own ABI view, mirroring what
/// `ComputeShader::compile_native_dxil` persists.
[[nodiscard]] vstd::vector<SavedArgument> saved_arguments(const DxilResult &result) noexcept {
    vstd::vector<SavedArgument> args;
    args.reserve(result.argument_usages.size());
    for (auto &&usage_and_var : result.argument_usages) {
        args.emplace_back(usage_and_var.second, usage_and_var.first);
    }
    return args;
}

[[nodiscard]] NativeWaveSizeMetadata wave_size_metadata_of(const DxilResult &result) noexcept {
    NativeWaveSizeMetadata metadata{};
    if (!result.wave_size.has_value()) { return metadata; }
    auto const &wave = *result.wave_size;
    metadata.lane_count = static_cast<uint8_t>(wave.lane_count);
    metadata.min_lanes = static_cast<uint8_t>(wave.min_lanes);
    metadata.max_lanes = static_cast<uint8_t>(wave.max_lanes);
    metadata.preferred_lanes = static_cast<uint8_t>(wave.preferred_lanes);
    return metadata;
}

[[nodiscard]] NativeShaderArtifactMetadata metadata_of(const DxilResult &result) noexcept {
    auto model = result.shader_model;
    return NativeShaderArtifactMetadata{
        .codegen_abi_version = result.codegen_abi_version,
        .required_shader_model = shader_model_to_header_value(model.major, model.minor),
        .required_target_features = static_cast<uint64_t>(result.required_target_features),
        .required_wave_size = wave_size_metadata_of(result)};
}

/// Everything one artifact case needs, kept alive for the whole case.
struct ArtifactFixture {
    DxilResult result;
    NativeShaderArtifactMetadata metadata{};
    vstd::vector<std::byte> root_sig;
    vstd::MD5 compile_key;
    vstd::vector<std::byte> bytes;
};

[[nodiscard]] ArtifactFixture make_fixture(Function kernel) noexcept {
    ArtifactFixture fixture;
    fixture.result = compile_dxil(kernel, ShaderOption{.enable_cache = false},
                                  make_default_test_target(5u));
    if (!fixture.result.succeeded()) {
        LUISA_ERROR("fixture compile failed:\n{}", fixture.result.format_diagnostics());
    }
    fixture.metadata = metadata_of(fixture.result);
    fixture.root_sig = dummy_root_signature();
    fixture.compile_key = vstd::MD5{vstd::string_view{"native-dxil-artifact-test-key"}};
    auto args = saved_arguments(fixture.result);
    fixture.bytes = ShaderSerializer::SerializeNativeRaw(
        fixture.metadata,
        fixture.result.properties,
        args,
        {fixture.root_sig.data(), fixture.root_sig.size()},
        {reinterpret_cast<std::byte const *>(fixture.result.dxil_container.data()),
         luisa::size_bytes(fixture.result.dxil_container)},
        fixture.compile_key,
        fixture.result.type_md5,
        0u,
        fixture.result.validation_count,
        k_block_size,
        fixture.result.printers);
    return fixture;
}

[[nodiscard]] vstd::span<std::byte const> view(vstd::vector<std::byte> const &bytes) noexcept {
    return {bytes.data(), bytes.size()};
}

[[nodiscard]] uint64_t checksum_of(vstd::span<std::byte const> payload) noexcept {
    return luisa::hash64(payload.data(), payload.size(), luisa::hash64_default_seed);
}

/// Reads the header out of an artifact.
[[nodiscard]] NativeShaderHeader read_header(vstd::vector<std::byte> const &bytes) noexcept {
    NativeShaderHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    return header;
}

void write_header(vstd::vector<std::byte> &bytes, NativeShaderHeader const &header) noexcept {
    std::memcpy(bytes.data(), &header, sizeof(header));
}

/// Recomputes the stored payload checksum, so a mutation that is *supposed* to be
/// caught by a different check (framing, magic, ...) is not caught by the checksum.
void refresh_checksum(vstd::vector<std::byte> &bytes) noexcept {
    auto header = read_header(bytes);
    header.payloadChecksum = checksum_of(view(bytes).subspan(sizeof(NativeShaderHeader)));
    write_header(bytes, header);
}

/// Parses with the device-like limits of a Shader Model 6.6 / featureless device.
[[nodiscard]] bool parse(vstd::vector<std::byte> const &bytes,
                         ParsedNativeArtifact &out,
                         vstd::string *error = nullptr,
                         uint32_t max_shader_model = shader_model_to_header_value(6u, 6u),
                         uint64_t supported_features = 0ull,
                         vstd::optional<vstd::MD5> const &check_md5 = {},
                         vstd::optional<vstd::MD5> const &type_md5 = {},
                         NativeDeviceWaveSizeLimits wave_limits = NativeDeviceWaveSizeLimits{
                             .min_lanes = 32u, .max_lanes = 32u, .wave_ops_supported = true}) noexcept {
    return ShaderSerializer::ParseNativeArtifact(
        view(bytes), check_md5, type_md5, max_shader_model, supported_features,
        out, error, wave_limits);
}

/// Asserts that a parse fails and that the rejection reason mentions `needle`,
/// so a failure is attributed to the check under test instead of any other one.
void expect_rejected(vstd::vector<std::byte> const &bytes,
                     luisa::string_view needle,
                     uint32_t max_shader_model = shader_model_to_header_value(6u, 6u),
                     uint64_t supported_features = 0ull,
                     vstd::optional<vstd::MD5> const &check_md5 = {},
                     vstd::optional<vstd::MD5> const &type_md5 = {},
                     NativeDeviceWaveSizeLimits wave_limits = NativeDeviceWaveSizeLimits{
                         .min_lanes = 32u, .max_lanes = 32u, .wave_ops_supported = true}) {
    ParsedNativeArtifact parsed;
    vstd::string error;
    auto accepted = parse(bytes, parsed, &error, max_shader_model, supported_features,
                          check_md5, type_md5, wave_limits);
    expect(!accepted) << "the artifact must be rejected";
    expect(!error.empty()) << "a rejection must report a reason";
    if (!needle.empty()) {
        expect(luisa::string_view{error}.find(needle) != luisa::string_view::npos)
            << "unexpected rejection reason: " << error.c_str();
    }
}

[[nodiscard]] bool has_diagnostic_containing(vstd::string const &text,
                                             luisa::string_view needle) noexcept {
    return luisa::string_view{text}.find(needle) != luisa::string_view::npos;
}

/// Byte offset of the DXIL container inside an artifact.
[[nodiscard]] size_t code_offset_of(NativeShaderHeader const &header) noexcept {
    return sizeof(NativeShaderHeader) +
           header.propertyCount * sizeof(lc::shader_abi::Property) +
           header.kernelArgCount * sizeof(SavedArgument) +
           static_cast<size_t>(header.rootSigBytes);
}

/// Little-endian u32 accessors over the artifact bytes, so a corruption case reads
/// and writes header fields exactly the way the reader does.
[[nodiscard]] uint32_t read_u32(vstd::vector<std::byte> const &bytes,
                                size_t offset) noexcept {
    return static_cast<uint32_t>(bytes[offset]) |
           (static_cast<uint32_t>(bytes[offset + 1u]) << 8u) |
           (static_cast<uint32_t>(bytes[offset + 2u]) << 16u) |
           (static_cast<uint32_t>(bytes[offset + 3u]) << 24u);
}

void write_u32(vstd::vector<std::byte> &bytes, size_t offset, uint32_t value) noexcept {
    bytes[offset] = static_cast<std::byte>(value & 0xffu);
    bytes[offset + 1u] = static_cast<std::byte>((value >> 8u) & 0xffu);
    bytes[offset + 2u] = static_cast<std::byte>((value >> 16u) & 0xffu);
    bytes[offset + 3u] = static_cast<std::byte>((value >> 24u) & 0xffu);
}

/// Absolute offset of the `DXIL` part header inside an artifact's container, or
/// `0` when the artifact carries none.
[[nodiscard]] size_t dxil_part_offset(vstd::vector<std::byte> const &bytes,
                                      size_t code_begin) noexcept {
    auto part_count = read_u32(bytes, code_begin + 28u);
    for (auto i = 0u; i < part_count; ++i) {
        auto part = static_cast<size_t>(read_u32(bytes, code_begin + 32u + 4u * i));
        if (bytes[code_begin + part] == static_cast<std::byte>('D') &&
            bytes[code_begin + part + 1u] == static_cast<std::byte>('X') &&
            bytes[code_begin + part + 2u] == static_cast<std::byte>('I') &&
            bytes[code_begin + part + 3u] == static_cast<std::byte>('L')) {
            return code_begin + part;
        }
    }
    return 0u;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "native_raster_artifact_checks_stage_pair_and_layout_after_rehash"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        RasterStageKernel vertex = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel pixel = [](Float4 p, Float scale) noexcept { return p * scale; };
        RasterKernel<decltype(vertex), decltype(pixel)> kernel{vertex, pixel};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto pair = compile_dxil_raster(plan, {}, make_default_test_target());
        expect(pair.succeeded()) << pair.vertex.format_diagnostics() << pair.fragment.format_diagnostics();
        if (!pair.succeeded()) { return; }
        auto root = dummy_root_signature();
        lc::dx::RasterArtifactDXIL artifact{};
        artifact.header.layout = {plan.mesh, 1u, lc::raster::Depth::none};
        artifact.header.key = 123u;
        artifact.header.abi = kDxilCodegenAbiVersion;
        artifact.header.shader_model = 0x65u;
        artifact.header.types = plan.type_hash;
        artifact.properties = std::move(pair.vertex.properties);
        for (auto &[variable, usage] : pair.vertex.argument_usages) {
            artifact.arguments.emplace_back(usage, variable);
        }
        artifact.root = view(root);
        artifact.vertex = std::move(pair.vertex.dxil_container);
        artifact.fragment = std::move(pair.fragment.dxil_container);
        auto bytes = lc::dx::encode_raster_dxil(artifact);
        lc::dx::RasterArtifactDXIL decoded{};
        auto decode = [&](const auto &blob, uint64_t key = 123u) {
            return lc::dx::decode_raster_dxil(view(blob), std::array{Type::of<float>()}, 0u,
                                              key, 0x65u, 0u, decoded);
        };
        expect(decode(bytes));
        expect(decoded.header.layout.mesh == plan.mesh && decoded.arguments.size() == 1u);
        expect(std::ranges::equal(decoded.vertex, artifact.vertex));
        expect(std::ranges::equal(decoded.fragment, artifact.fragment));
        expect(decoded.root.size() == root.size());
        expect(!decode(bytes, 124u));
        auto broken = bytes;
        broken.back() ^= std::byte{1u};
        expect(!decode(broken));
        // Re-encoding computes the real checksum over each malformed payload.
        --artifact.header.revision;
        expect(!decode(lc::dx::encode_raster_dxil(artifact)));
        ++artifact.header.revision;
        --artifact.header.abi;
        expect(!decode(lc::dx::encode_raster_dxil(artifact)));
        ++artifact.header.abi;
        std::swap(artifact.vertex, artifact.fragment);
        expect(!decode(lc::dx::encode_raster_dxil(artifact)));
        std::swap(artifact.vertex, artifact.fragment);
        artifact.header.layout.mesh.strides[0] = 15u;
        expect(!decode(lc::dx::encode_raster_dxil(artifact)));
        artifact.header.layout.mesh = plan.mesh;
        artifact.properties[0].space_index = 0u;
        expect(!decode(lc::dx::encode_raster_dxil(artifact)));
        expect(decode(bytes));
    };

    // -----------------------------------------------------------------------
    // 1. Valid round trip
    // -----------------------------------------------------------------------
    "native_artifact_round_trip_recovers_every_section"_test = [] {
        Kernel1D kernel = [](BufferFloat out, Float scale, Float bias) noexcept {
            out.write(dispatch_x(), dispatch_x().cast<float>() * scale + bias);
        };
        auto fixture = make_fixture(kernel.function()->function());
        expect(fixture.result.succeeded());

        ParsedNativeArtifact parsed;
        vstd::string error;
        expect(parse(fixture.bytes, parsed, &error)) << error.c_str();

        // Dialect / version / ABI / target requirements.
        auto header = read_header(fixture.bytes);
        expect(header.headerVersion == kNativeHeaderVersion);
        expect(header.dialect == static_cast<uint32_t>(ShaderArtifactDialect::XIR_DXIL));
        expect(parsed.metadata.codegen_abi_version == kDxilCodegenAbiVersion);
        expect(parsed.metadata.required_shader_model ==
               shader_model_to_header_value(6u, 5u));
        expect(parsed.metadata.required_target_features ==
               static_cast<uint64_t>(fixture.result.required_target_features));

        // Sections.
        expect(parsed.properties.size() == fixture.result.properties.size());
        for (auto i : vstd::range(parsed.properties.size())) {
            auto stored = parsed.properties[i];
            auto expected = fixture.result.properties[i];
            expect(stored.type == expected.type);
            expect(stored.space_index == expected.space_index);
            expect(stored.register_index == expected.register_index);
            expect(stored.array_size == expected.array_size);
        }
        expect(parsed.kernel_args.size() == fixture.result.argument_usages.size());
        // Field-by-field: `SavedArgument` has padding, so a raw memcmp against a
        // freshly built vector would compare indeterminate bytes.
        auto expected_args = saved_arguments(fixture.result);
        auto args_equal = parsed.kernel_args.size() == expected_args.size();
        for (auto i = 0u; args_equal && i < parsed.kernel_args.size(); ++i) {
            auto const &stored = parsed.kernel_args[i];
            auto const &expected = expected_args[i];
            args_equal = stored.tag == expected.tag &&
                         stored.var_usage == expected.var_usage &&
                         stored.is_raw_byte_buffer == expected.is_raw_byte_buffer &&
                         stored.struct_size == expected.struct_size;
        }
        expect(args_equal) << "the persisted saved arguments do not round-trip";
        expect(parsed.root_sig_bytes.size_bytes() == fixture.root_sig.size());
        expect(std::memcmp(parsed.root_sig_bytes.data(), fixture.root_sig.data(),
                           fixture.root_sig.size()) == 0);
        expect(parsed.code_bytes.size_bytes() ==
               luisa::size_bytes(fixture.result.dxil_container));
        expect(std::memcmp(parsed.code_bytes.data(),
                           fixture.result.dxil_container.data(),
                           parsed.code_bytes.size_bytes()) == 0);
        // The recovered container must still be a valid DXBC/DXIL container.
        expect(is_dxbc_container(parsed.code_bytes));
        auto validation_error = luisa::string{};
        expect(validate_dxil_container(parsed.code_bytes, &validation_error))
            << validation_error.c_str();

        // Scalars.
        expect(parsed.block_size.x == k_block_size.x &&
               parsed.block_size.y == k_block_size.y &&
               parsed.block_size.z == k_block_size.z);
        expect(parsed.validation_count == fixture.result.validation_count);
        expect(parsed.printers.size() == fixture.result.printers.size());
        expect(parsed.md5 == fixture.compile_key);
        expect(parsed.type_md5 == fixture.result.type_md5);
        expect(parsed.payload_checksum ==
               checksum_of(view(fixture.bytes).subspan(sizeof(NativeShaderHeader))));
        expect(parsed.payload_checksum != 0ull);
        // A matching key pair must also be accepted.
        ParsedNativeArtifact keyed;
        expect(parse(fixture.bytes, keyed, nullptr,
                     shader_model_to_header_value(6u, 6u), 0ull,
                     vstd::optional<vstd::MD5>{fixture.compile_key},
                     vstd::optional<vstd::MD5>{fixture.result.type_md5}));
    };

    // -----------------------------------------------------------------------
    // 2. Legacy header version is rejected, not reinterpreted
    // -----------------------------------------------------------------------
    "native_artifact_rejects_legacy_header_version"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        header.headerVersion = 7ull;// the legacy HLSL artifact version
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "header version");
        ParsedNativeArtifact parsed;
        vstd::string error;
        expect(!parse(fixture.bytes, parsed, &error));
        expect(has_diagnostic_containing(error, "7"));
        // An unknown future version is rejected the same way.
        header.headerVersion = kNativeHeaderVersion + 1u;
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "header version");
    };

    // -----------------------------------------------------------------------
    // 3. Dialect is explicit
    // -----------------------------------------------------------------------
    "native_artifact_rejects_non_xir_dialect"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        header.dialect = static_cast<uint32_t>(ShaderArtifactDialect::LegacyHLSL);
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "dialect");
        header.dialect = 99u;
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "dialect");
        // Restoring the XIR dialect makes the same bytes valid again, which proves
        // the rejection was the dialect check and nothing else.
        header.dialect = static_cast<uint32_t>(ShaderArtifactDialect::XIR_DXIL);
        write_header(fixture.bytes, header);
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr));
    };

    // -----------------------------------------------------------------------
    // 4. Codegen ABI version must match
    // -----------------------------------------------------------------------
    "native_artifact_rejects_foreign_codegen_abi"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        header.codegenAbiVersion = kDxilCodegenAbiVersion - 1u;
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "codegen ABI version");
        header.codegenAbiVersion = 0u;
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "codegen ABI version");
    };

    // -----------------------------------------------------------------------
    // 5. Shader-model requirement vs. device maximum
    // -----------------------------------------------------------------------
    "native_artifact_rejects_shader_model_above_device"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        // The artifact is a 6.5 module; require 6.9 and hand it to a 6.6 device.
        header.requiredShaderModel = shader_model_to_header_value(6u, 9u);
        write_header(fixture.bytes, header);
        expect_rejected(fixture.bytes, "shader model",
                        shader_model_to_header_value(6u, 6u));
        // The same artifact on a 6.9 device is acceptable.
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr,
                     shader_model_to_header_value(6u, 9u), 0ull));
        // And a 6.5 requirement on a 6.6 device is acceptable as well.
        header.requiredShaderModel = shader_model_to_header_value(6u, 5u);
        write_header(fixture.bytes, header);
        expect(parse(fixture.bytes, parsed, nullptr,
                     shader_model_to_header_value(6u, 6u), 0ull));
        // A device below the requirement (6.5 module on a 6.4 device) still fails.
        expect_rejected(fixture.bytes, "shader model",
                        shader_model_to_header_value(6u, 4u));
    };

    // -----------------------------------------------------------------------
    // 6. Target feature requirement mask
    // -----------------------------------------------------------------------
    "native_artifact_feature_mask_is_enforced"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto artifact = make_fixture(kernel.function()->function());
        auto header = read_header(artifact.bytes);
        // `Dot4AddPacked` is bit 11; a device that supports no feature must reject
        // a module that requires it.
        auto unsupported_bit = static_cast<uint64_t>(DxilTargetFeatureMask::Dot4AddPacked);
        header.requiredTargetFeatures |= unsupported_bit;
        write_header(artifact.bytes, header);
        expect_rejected(artifact.bytes, "target feature", shader_model_to_header_value(6u, 6u), 0ull);
        // The same artifact is accepted when the device advertises the bit.
        ParsedNativeArtifact parsed;
        expect(parse(artifact.bytes, parsed, nullptr,
                     shader_model_to_header_value(6u, 6u), unsupported_bit));
        // A different unsupported bit still fails.
        expect_rejected(artifact.bytes, "target feature",
                        shader_model_to_header_value(6u, 6u),
                        static_cast<uint64_t>(DxilTargetFeatureMask::Bindless));
    };

    // -----------------------------------------------------------------------
    // 6b. M4d-1: every optional capability reconciles exactly
    "native_artifact_reconciles_every_optional_feature"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto artifact = make_fixture(kernel.function()->function());
        // The persisted mask of a plain binary32 module is empty, so each added bit is
        // exactly one device requirement.
        expect(artifact.metadata.required_target_features == 0ull);
        struct Case {
            DxilTargetFeatureMask feature;
            const char *name;
        };
        const Case cases[] = {
            {DxilTargetFeatureMask::Native8Bit, "Native8Bit"},
            {DxilTargetFeatureMask::Native16Bit, "Native16Bit"},
            {DxilTargetFeatureMask::Float64, "Float64"},
            {DxilTargetFeatureMask::Dot2AddHalf, "Dot2AddHalf"},
            {DxilTargetFeatureMask::Dot4AddPacked, "Dot4AddPacked"}};
        for (auto &&c : cases) {
            auto bytes = artifact.bytes;
            auto header = read_header(bytes);
            auto bit = static_cast<uint64_t>(c.feature);
            header.requiredTargetFeatures |= bit;
            write_header(bytes, header);
            // A device that does not advertise the bit rejects the artifact...
            ParsedNativeArtifact parsed;
            auto error = luisa::string{};
            expect(!parse(bytes, parsed, &error,
                          shader_model_to_header_value(6u, 9u), 0ull))
                << c.name << ": a device without the capability must reject the artifact";
            expect(error.find("target feature") != luisa::string::npos) << error;
            // ...and the device that advertises it accepts the same bytes.
            expect(parse(bytes, parsed, nullptr,
                         shader_model_to_header_value(6u, 9u), bit))
                << c.name << ": the matching device must accept the artifact";
            expect(parsed.metadata.required_target_features == bit);
        }
        // A native-8-bit artifact also requires SM 6.9, and the two requirements are
        // reconciled independently.
        auto bytes = artifact.bytes;
        auto header = read_header(bytes);
        header.requiredShaderModel = shader_model_to_header_value(6u, 9u);
        header.requiredTargetFeatures |= static_cast<uint64_t>(
            DxilTargetFeatureMask::Native8Bit);
        write_header(bytes, header);
        ParsedNativeArtifact parsed;
        expect(parse(bytes, parsed, nullptr, shader_model_to_header_value(6u, 9u),
                     static_cast<uint64_t>(DxilTargetFeatureMask::Native8Bit)));
        expect_rejected(bytes, "shader model", shader_model_to_header_value(6u, 6u),
                        static_cast<uint64_t>(DxilTargetFeatureMask::Native8Bit));
    };

    // -----------------------------------------------------------------------
    // 6c. D-X4: v9 packed wave-size metadata round-trip
    // -----------------------------------------------------------------------
    static_assert(sizeof(NativeWaveSizeMetadata) == 8u,
                  "the wave-size metadata block is exactly 8 packed bytes");
    static_assert(sizeof(NativeShaderHeader) == 128u,
                  "the v9 native artifact header is 128 bytes");

    "native_artifact_wave_size_round_trip"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto encode = [&](NativeShaderArtifactMetadata metadata) {
            auto args = saved_arguments(fixture.result);
            return ShaderSerializer::SerializeNativeRaw(
                metadata, fixture.result.properties, args,
                {fixture.root_sig.data(), fixture.root_sig.size()},
                {reinterpret_cast<std::byte const *>(fixture.result.dxil_container.data()),
                 luisa::size_bytes(fixture.result.dxil_container)},
                fixture.compile_key, fixture.result.type_md5, 0u,
                fixture.result.validation_count, k_block_size, fixture.result.printers);
        };
        // The default fixture has no wave-size requirement, and the v9 header
        // writes the whole packed block as zero.
        auto default_header = read_header(fixture.bytes);
        expect(default_header.requiredWaveSize.lane_count == 0u);
        expect(default_header.requiredWaveSize.min_lanes == 0u);
        expect(default_header.requiredWaveSize.max_lanes == 0u);
        expect(default_header.requiredWaveSize.preferred_lanes == 0u);
        expect(default_header.requiredWaveSize.require_full_subgroups == 0u);
        expect(default_header.requiredWaveSize.reserved[0] == 0u &&
               default_header.requiredWaveSize.reserved[1] == 0u &&
               default_header.requiredWaveSize.reserved[2] == 0u);
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr));
        expect(parsed.metadata.required_wave_size.lane_count == 0u);

        // Single fixed wave size (SM 6.6+).
        auto single = fixture.metadata;
        single.required_shader_model = shader_model_to_header_value(6u, 6u);
        single.required_wave_size = {};
        single.required_wave_size.lane_count = 64u;
        auto single_bytes = encode(single);
        ParsedNativeArtifact single_parsed;
        vstd::string single_error;
        expect(parse(single_bytes, single_parsed, &single_error,
                     shader_model_to_header_value(6u, 6u), 0ull,
                     vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{},
                     NativeDeviceWaveSizeLimits{.min_lanes = 32u,
                                                .max_lanes = 64u,
                                                .wave_ops_supported = true}))
            << single_error.c_str();
        expect(single_parsed.metadata.required_shader_model ==
               shader_model_to_header_value(6u, 6u));
        expect(single_parsed.metadata.required_wave_size.lane_count == 64u);
        expect(single_parsed.metadata.required_wave_size.min_lanes == 0u);
        expect(single_parsed.metadata.required_wave_size.max_lanes == 0u);
        expect(single_parsed.metadata.required_wave_size.preferred_lanes == 0u);
        expect(single_parsed.metadata.required_wave_size.require_full_subgroups == 0u);
        expect(read_header(single_bytes).requiredWaveSize.reserved[0] == 0u);

        // SM 6.8 ranged wave size with a preferred lane count and full-subgroup flag.
        auto ranged = fixture.metadata;
        ranged.required_shader_model = shader_model_to_header_value(6u, 8u);
        ranged.required_wave_size = {};
        ranged.required_wave_size.min_lanes = 32u;
        ranged.required_wave_size.max_lanes = 64u;
        ranged.required_wave_size.preferred_lanes = 32u;
        ranged.required_wave_size.require_full_subgroups = 1u;
        // A producer-supplied non-zero reserved tail must still be written as zero.
        ranged.required_wave_size.reserved[0] = 0x7fu;
        ranged.required_wave_size.reserved[1] = 0x7fu;
        ranged.required_wave_size.reserved[2] = 0x7fu;
        auto ranged_bytes = encode(ranged);
        auto ranged_header = read_header(ranged_bytes);
        expect(ranged_header.requiredWaveSize.reserved[0] == 0u &&
               ranged_header.requiredWaveSize.reserved[1] == 0u &&
               ranged_header.requiredWaveSize.reserved[2] == 0u)
            << "the reserved tail must be written as zero";
        ParsedNativeArtifact ranged_parsed;
        expect(parse(ranged_bytes, ranged_parsed, nullptr,
                     shader_model_to_header_value(6u, 8u), 0ull,
                     vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{},
                     NativeDeviceWaveSizeLimits{.min_lanes = 32u,
                                                .max_lanes = 64u,
                                                .wave_ops_supported = true}));
        expect(ranged_parsed.metadata.required_wave_size.lane_count == 0u);
        expect(ranged_parsed.metadata.required_wave_size.min_lanes == 32u);
        expect(ranged_parsed.metadata.required_wave_size.max_lanes == 64u);
        expect(ranged_parsed.metadata.required_wave_size.preferred_lanes == 32u);
        expect(ranged_parsed.metadata.required_wave_size.require_full_subgroups == 1u);
    };

    // -----------------------------------------------------------------------
    // 6d. D-X4: wave-size requirement vs. device interval and wave-ops support
    // -----------------------------------------------------------------------
    "native_artifact_reconciles_wave_size_against_device"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto with_wave = [&](uint8_t lane, uint8_t min_lanes, uint8_t max_lanes,
                             uint8_t preferred, uint32_t sm_minor = 8u) {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.requiredShaderModel = shader_model_to_header_value(6u, sm_minor);
            header.requiredWaveSize = {};
            header.requiredWaveSize.lane_count = lane;
            header.requiredWaveSize.min_lanes = min_lanes;
            header.requiredWaveSize.max_lanes = max_lanes;
            header.requiredWaveSize.preferred_lanes = preferred;
            write_header(bytes, header);
            return bytes;
        };
        auto const fixed32 = NativeDeviceWaveSizeLimits{
            .min_lanes = 32u, .max_lanes = 32u, .wave_ops_supported = true};
        auto const range32_64 = NativeDeviceWaveSizeLimits{
            .min_lanes = 32u, .max_lanes = 64u, .wave_ops_supported = true};
        auto const no_wave_ops = NativeDeviceWaveSizeLimits{
            .min_lanes = 32u, .max_lanes = 64u, .wave_ops_supported = false};

        auto single64 = with_wave(64u, 0u, 0u, 0u, 6u);
        auto single32 = with_wave(32u, 0u, 0u, 0u, 6u);
        auto range32_64_bytes = with_wave(0u, 32u, 64u, 32u, 8u);
        auto range16_32 = with_wave(0u, 16u, 32u, 0u, 8u);

        // A single required wave size must be inside [WaveLaneCountMin, WaveLaneCountMax].
        expect_rejected(single64, "interval", shader_model_to_header_value(6u, 6u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, fixed32);
        ParsedNativeArtifact parsed;
        expect(parse(single64, parsed, nullptr, shader_model_to_header_value(6u, 6u),
                     0ull, vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, range32_64));
        expect(parse(single32, parsed, nullptr, shader_model_to_header_value(6u, 6u),
                     0ull, vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, fixed32));

        // A required range must be fully contained in the device interval.
        expect_rejected(range32_64_bytes, "interval", shader_model_to_header_value(6u, 8u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, fixed32);
        expect_rejected(range16_32, "interval", shader_model_to_header_value(6u, 8u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, range32_64);
        expect(parse(range32_64_bytes, parsed, nullptr, shader_model_to_header_value(6u, 8u),
                     0ull, vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, range32_64));

        // A device without wave operations rejects any wave-size requirement.
        expect_rejected(single32, "wave operations", shader_model_to_header_value(6u, 6u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, no_wave_ops);
        expect_rejected(range32_64_bytes, "wave operations", shader_model_to_header_value(6u, 8u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, no_wave_ops);
    };

    // -----------------------------------------------------------------------
    // 6e. D-X4: the required shader model gates single and ranged wave sizes
    // -----------------------------------------------------------------------
    "native_artifact_wave_size_requires_shader_model"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto with_wave = [&](uint8_t lane, uint8_t min_lanes, uint8_t max_lanes,
                             uint8_t preferred, uint32_t sm_minor) {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.requiredShaderModel = shader_model_to_header_value(6u, sm_minor);
            header.requiredWaveSize = {};
            header.requiredWaveSize.lane_count = lane;
            header.requiredWaveSize.min_lanes = min_lanes;
            header.requiredWaveSize.max_lanes = max_lanes;
            header.requiredWaveSize.preferred_lanes = preferred;
            write_header(bytes, header);
            return bytes;
        };
        auto const limits = NativeDeviceWaveSizeLimits{
            .min_lanes = 32u, .max_lanes = 64u, .wave_ops_supported = true};

        // Single wave size is an SM 6.6 feature: an inconsistent artifact is
        // rejected on its own declaration...
        auto single_on_65 = with_wave(32u, 0u, 0u, 0u, 5u);
        expect_rejected(single_on_65, "wave size", shader_model_to_header_value(6u, 6u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        expect_rejected(single_on_65, "6.6", shader_model_to_header_value(6u, 6u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        // ...and on a device whose shader model is below 6.6.
        auto single_on_66 = with_wave(32u, 0u, 0u, 0u, 6u);
        expect_rejected(single_on_66, "wave size", shader_model_to_header_value(6u, 5u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        expect_rejected(single_on_66, "6.6", shader_model_to_header_value(6u, 5u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);

        // Ranged wave size is an SM 6.8 feature.
        auto range_on_67 = with_wave(0u, 32u, 64u, 32u, 7u);
        expect_rejected(range_on_67, "wave size", shader_model_to_header_value(6u, 8u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        expect_rejected(range_on_67, "6.8", shader_model_to_header_value(6u, 8u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        auto range_on_68 = with_wave(0u, 32u, 64u, 32u, 8u);
        expect_rejected(range_on_68, "wave size", shader_model_to_header_value(6u, 7u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        expect_rejected(range_on_68, "6.8", shader_model_to_header_value(6u, 7u), 0ull,
                        vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        ParsedNativeArtifact parsed;
        expect(parse(single_on_66, parsed, nullptr, shader_model_to_header_value(6u, 6u),
                     0ull, vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits));
        expect(parse(range_on_68, parsed, nullptr, shader_model_to_header_value(6u, 8u),
                     0ull, vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits));
    };

    // -----------------------------------------------------------------------
    // 6f. D-X4: malformed packed wave-size metadata fails closed
    // -----------------------------------------------------------------------
    "native_artifact_rejects_malformed_wave_size_metadata"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto mutate = [&](auto &&fn) {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.requiredShaderModel = shader_model_to_header_value(6u, 8u);
            header.requiredWaveSize = {};
            fn(header);
            write_header(bytes, header);
            return bytes;
        };
        auto const limits = NativeDeviceWaveSizeLimits{
            .min_lanes = 32u, .max_lanes = 64u, .wave_ops_supported = true};
        auto reject = [&](vstd::vector<std::byte> const &bytes, luisa::string_view needle) {
            expect_rejected(bytes, needle, shader_model_to_header_value(6u, 8u), 0ull,
                            vstd::optional<vstd::MD5>{}, vstd::optional<vstd::MD5>{}, limits);
        };

        // Lane counts must be a power of two in [4, 128].
        reject(mutate([](auto &h) { h.requiredWaveSize.lane_count = 48u; }), "wave size");
        reject(mutate([](auto &h) { h.requiredWaveSize.lane_count = 3u; }), "wave size");
        reject(mutate([](auto &h) { h.requiredWaveSize.lane_count = 130u; }), "wave size");
        // A single size cannot be combined with a range.
        reject(mutate([](auto &h) {
                   h.requiredWaveSize.lane_count = 32u;
                   h.requiredWaveSize.min_lanes = 32u;
               }),
               "wave size");
        // A range must be ordered and its preferred count must lie inside it.
        reject(mutate([](auto &h) {
                   h.requiredWaveSize.min_lanes = 64u;
                   h.requiredWaveSize.max_lanes = 32u;
               }),
               "wave size");
        reject(mutate([](auto &h) {
                   h.requiredWaveSize.min_lanes = 32u;
                   h.requiredWaveSize.max_lanes = 64u;
                   h.requiredWaveSize.preferred_lanes = 128u;
               }),
               "wave size");
        // The packed reserved tail and the 0/1 flag are checked explicitly.
        reject(mutate([](auto &h) { h.requiredWaveSize.reserved[0] = 1u; }), "reserved");
        reject(mutate([](auto &h) { h.requiredWaveSize.reserved[2] = 1u; }), "reserved");
        reject(mutate([](auto &h) { h.requiredWaveSize.require_full_subgroups = 2u; }),
               "require_full_subgroups");
    };

    // -----------------------------------------------------------------------
    // 6g. D-X4: load-time validation runs even when no compile key is supplied
    // -----------------------------------------------------------------------
    "native_artifact_load_validation_ignores_missing_compile_key"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        vstd::optional<vstd::MD5> const no_key{};
        vstd::optional<vstd::MD5> const no_type_key{};

        // An out-of-interval wave size is rejected with `checkMD5 == nullopt`.
        auto wave_bytes = fixture.bytes;
        auto wave_header = read_header(wave_bytes);
        wave_header.requiredShaderModel = shader_model_to_header_value(6u, 6u);
        wave_header.requiredWaveSize = {};
        wave_header.requiredWaveSize.lane_count = 64u;
        write_header(wave_bytes, wave_header);
        expect_rejected(wave_bytes, "interval", shader_model_to_header_value(6u, 6u), 0ull,
                        no_key, no_type_key,
                        NativeDeviceWaveSizeLimits{.min_lanes = 32u,
                                                   .max_lanes = 32u,
                                                   .wave_ops_supported = true});

        // Device shader-model / feature mismatches are equally unconditional.
        expect_rejected(wave_bytes, "shader model", shader_model_to_header_value(6u, 5u), 0ull,
                        no_key, no_type_key,
                        NativeDeviceWaveSizeLimits{.min_lanes = 32u,
                                                   .max_lanes = 64u,
                                                   .wave_ops_supported = true});
        auto feature_bytes = fixture.bytes;
        auto feature_header = read_header(feature_bytes);
        feature_header.requiredTargetFeatures |= static_cast<uint64_t>(
            DxilTargetFeatureMask::QuadVote);
        write_header(feature_bytes, feature_header);
        expect_rejected(feature_bytes, "target feature", shader_model_to_header_value(6u, 6u),
                        0ull, no_key, no_type_key);

        // The same artifact is accepted when the device can honour every requirement.
        ParsedNativeArtifact parsed;
        auto valid_bytes = fixture.bytes;
        auto valid_header = read_header(valid_bytes);
        valid_header.requiredShaderModel = shader_model_to_header_value(6u, 6u);
        valid_header.requiredWaveSize = {};
        valid_header.requiredWaveSize.lane_count = 32u;
        write_header(valid_bytes, valid_header);
        vstd::string error;
        expect(parse(valid_bytes, parsed, &error, shader_model_to_header_value(6u, 6u),
                     0ull, no_key, no_type_key,
                     NativeDeviceWaveSizeLimits{.min_lanes = 32u,
                                                .max_lanes = 32u,
                                                .wave_ops_supported = true}))
            << error.c_str();
        expect(parsed.metadata.required_wave_size.lane_count == 32u);
    };

    // 7. Truncation at every boundary fails closed
    // -----------------------------------------------------------------------
    "native_artifact_rejects_truncation_at_every_boundary"_test = [] {
        Kernel1D kernel = [](BufferFloat out, Float scale) noexcept {
            out.write(dispatch_x(), dispatch_x().cast<float>() * scale);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        auto const total = fixture.bytes.size();
        auto const after_header = sizeof(NativeShaderHeader);
        auto const after_properties = after_header + header.propertyCount * sizeof(lc::shader_abi::Property);
        auto const after_args = after_properties + header.kernelArgCount * sizeof(SavedArgument);
        auto const after_root_sig = after_args + static_cast<size_t>(header.rootSigBytes);
        auto const after_code = after_root_sig + static_cast<size_t>(header.codeBytes);
        expect(after_code == total) << "the fixture must not carry a printer table";

        std::vector<size_t> lengths{
            0u, 1u, after_header / 2u, after_header - 1u, after_header, after_header + 1u,
            after_properties > 0u ? after_properties - 1u : 0u, after_properties,
            after_args > 0u ? after_args - 1u : 0u, after_args,
            after_root_sig > 0u ? after_root_sig - 1u : 0u, after_root_sig,
            after_code > 0u ? after_code - 1u : 0u};
        for (auto length : lengths) {
            if (length > total) { continue; }
            vstd::vector<std::byte> truncated{fixture.bytes.begin(),
                                              fixture.bytes.begin() + length};
            ParsedNativeArtifact parsed;
            vstd::string error;
            expect(!parse(truncated, parsed, &error))
                << "truncation to " << length << " byte(s) must be rejected";
            expect(!error.empty()) << "a truncated artifact must report a reason";
        }
        // The untruncated artifact still parses: the loop above fails for the
        // stated reason, not because the fixture broke.
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr));
    };

    // -----------------------------------------------------------------------
    // 8. Payload bitflip is caught by the checksum
    // -----------------------------------------------------------------------
    "native_artifact_detects_payload_bitflip"_test = [] {
        Kernel1D kernel = [](BufferFloat out, Float scale) noexcept {
            out.write(dispatch_x(), dispatch_x().cast<float>() * scale);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        auto const code_begin = sizeof(NativeShaderHeader) +
                                header.propertyCount * sizeof(lc::shader_abi::Property) +
                                header.kernelArgCount * sizeof(SavedArgument) +
                                static_cast<size_t>(header.rootSigBytes);
        // Flip one byte inside the DXIL container (well past the DXBC magic so the
        // framing check cannot be the one that fires).
        auto flipped = fixture.bytes;
        flipped[code_begin + 12u] ^= static_cast<std::byte>(0x01);
        expect_rejected(flipped, "checksum");
        // Flipping a byte inside the properties section is caught too.
        auto flipped_props = fixture.bytes;
        if (header.propertyCount > 0u) {
            flipped_props[sizeof(NativeShaderHeader)] ^= static_cast<std::byte>(0x80);
            expect_rejected(flipped_props, "checksum");
        }
    };

    // -----------------------------------------------------------------------
    // 9. Corrupted `DXBC` magic is caught independently of the checksum
    // -----------------------------------------------------------------------
    "native_artifact_rejects_corrupted_dxbc_magic"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        auto const code_begin = sizeof(NativeShaderHeader) +
                                header.propertyCount * sizeof(lc::shader_abi::Property) +
                                header.kernelArgCount * sizeof(SavedArgument) +
                                static_cast<size_t>(header.rootSigBytes);
        auto corrupted = fixture.bytes;
        corrupted[code_begin] = static_cast<std::byte>('X');
        // Recompute the checksum so only the magic check can reject it.
        refresh_checksum(corrupted);
        ParsedNativeArtifact parsed;
        vstd::string error;
        expect(!parse(corrupted, parsed, &error));
        expect(has_diagnostic_containing(error, "DXBC"))
            << "unexpected rejection reason: " << error.c_str();
        // A too-small container is rejected before the magic check.
        auto shrunk = fixture.bytes;
        auto small_header = read_header(shrunk);
        small_header.codeBytes = kMinNativeCodeBytes - 1u;
        write_header(shrunk, small_header);
        expect_rejected(shrunk, "below the");
    };

    // -----------------------------------------------------------------------
    // 10. Optional key mismatches
    // -----------------------------------------------------------------------
    "native_artifact_rejects_key_mismatches"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto other_key = vstd::MD5{vstd::string_view{"a-different-compile-key"}};
        auto other_type = vstd::MD5{vstd::string_view{"a-different-type-identity"}};
        expect(other_key != fixture.compile_key);
        expect(other_type != fixture.result.type_md5);
        ParsedNativeArtifact parsed;
        vstd::string error;
        // Matching keys are accepted.
        expect(parse(fixture.bytes, parsed, &error,
                     shader_model_to_header_value(6u, 6u), 0ull,
                     vstd::optional<vstd::MD5>{fixture.compile_key},
                     vstd::optional<vstd::MD5>{fixture.result.type_md5}))
            << error.c_str();
        // A wrong compile key is rejected.
        expect(!parse(fixture.bytes, parsed, &error,
                      shader_model_to_header_value(6u, 6u), 0ull,
                      vstd::optional<vstd::MD5>{other_key}));
        expect(has_diagnostic_containing(error, "compile key"));
        // A wrong argument type identity is rejected.
        expect(!parse(fixture.bytes, parsed, &error,
                      shader_model_to_header_value(6u, 6u), 0ull,
                      vstd::optional<vstd::MD5>{fixture.compile_key},
                      vstd::optional<vstd::MD5>{other_type}));
        expect(has_diagnostic_containing(error, "type identity"));
    };

    // -----------------------------------------------------------------------
    // 11. The thread-group shape is part of the ABI
    // -----------------------------------------------------------------------
    "native_artifact_rejects_invalid_block_size"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        struct Shape {
            uint32_t x, y, z;
        };
        // Every shape is inside the D3D12 limits for at least one component but
        // violates one of them (or the 1024-thread budget) overall.
        const Shape shapes[] = {
            {0u, 1u, 1u},     // zero x
            {1u, 0u, 1u},     // zero y
            {1u, 1u, 0u},     // zero z
            {1025u, 1u, 1u},  // x above 1024
            {1u, 1025u, 1u},  // y above 1024
            {1u, 1u, 65u},    // z above 64
            {1024u, 2u, 1u},  // every component legal, 2048 threads
            {32u, 32u, 2u},   // every component legal, 2048 threads
        };
        for (auto &&shape : shapes) {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.blockSize[0] = shape.x;
            header.blockSize[1] = shape.y;
            header.blockSize[2] = shape.z;
            write_header(bytes, header);
            expect_rejected(bytes, "block size");
        }
        // The fixture's own shape is legal, and so is the largest legal one.
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr));
        auto largest = fixture.bytes;
        auto header = read_header(largest);
        header.blockSize[0] = 1024u;
        header.blockSize[1] = 1u;
        header.blockSize[2] = 1u;
        write_header(largest, header);
        expect(parse(largest, parsed, nullptr));
    };

    // -----------------------------------------------------------------------
    // 12. The required shader model must be a real Shader Model 6.5..6.9 value
    // -----------------------------------------------------------------------
    "native_artifact_rejects_invalid_shader_model_encoding"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        // 6.5..6.11 is the whole range the native compiler can emit, so anything
        // else is rejected structurally - even on a device that reports a model
        // whose comparison would otherwise succeed.
        const uint32_t models[] = {
            shader_model_to_header_value(6u, 0u),// 6.0
            shader_model_to_header_value(6u, 4u),// 6.4
            shader_model_to_header_value(6u, 12u),// 6.12
            0x6fu,                               // 6.15
            shader_model_to_header_value(7u, 0u),// 7.0
            0u,                                  // no requirement at all
        };
        for (auto model : models) {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.requiredShaderModel = model;
            write_header(bytes, header);
            expect_rejected(bytes, "not a Shader Model",
                            shader_model_to_header_value(6u, 11u));
        }
        // SM 6.10 and 6.11 artifacts round-trip when the device supports them.
        for (auto minor : {10u, 11u}) {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.requiredShaderModel = shader_model_to_header_value(6u, minor);
            write_header(bytes, header);
            refresh_checksum(bytes);
            ParsedNativeArtifact parsed;
            expect(parse(bytes, parsed, nullptr,
                         shader_model_to_header_value(6u, minor)));
        }
        // Min-only single WaveSize (lane_count=0, min_lanes=32, max_lanes=0)
        // is a valid SM 6.6 single wave size, not an SM 6.8 range.
        {
            auto bytes = fixture.bytes;
            auto header = read_header(bytes);
            header.requiredShaderModel = shader_model_to_header_value(6u, 6u);
            header.requiredWaveSize.lane_count = 0u;
            header.requiredWaveSize.min_lanes = 32u;
            header.requiredWaveSize.max_lanes = 0u;
            header.requiredWaveSize.preferred_lanes = 0u;
            write_header(bytes, header);
            refresh_checksum(bytes);
            ParsedNativeArtifact parsed;
            expect(parse(bytes, parsed, nullptr,
                         shader_model_to_header_value(6u, 6u)));
        }
        // The unmodified 6.5 requirement still parses.
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr));
    };

    // -----------------------------------------------------------------------
    // 13. The DXIL payload must be a self-consistent DXBC container
    // -----------------------------------------------------------------------
    "native_artifact_validates_dxbc_container_structure"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto const code_begin = code_offset_of(read_header(fixture.bytes));
        // The fixture is a real container: declared size == stored size, at least
        // one part and a `DXIL` part.
        expect(read_u32(fixture.bytes, code_begin + 24u) ==
               luisa::size_bytes(fixture.result.dxil_container));
        expect(read_u32(fixture.bytes, code_begin + 28u) >= 1u);
        expect(dxil_part_offset(fixture.bytes, code_begin) != 0u);

        // (a) the declared container size disagrees with the stored size.
        {
            auto bytes = fixture.bytes;
            write_u32(bytes, code_begin + 24u, read_u32(bytes, code_begin + 24u) - 4u);
            refresh_checksum(bytes);
            expect_rejected(bytes, "declares");
        }
        // (b) a container without parts.
        {
            auto bytes = fixture.bytes;
            write_u32(bytes, code_begin + 28u, 0u);
            refresh_checksum(bytes);
            expect_rejected(bytes, "no part");
        }
        // (c) a part count whose table does not fit inside the container.
        {
            auto bytes = fixture.bytes;
            write_u32(bytes, code_begin + 28u, 0x00ffffffu);
            refresh_checksum(bytes);
            expect_rejected(bytes, "part table");
        }
        // (d) a part offset that points back into the part table.
        {
            auto bytes = fixture.bytes;
            write_u32(bytes, code_begin + 32u, 32u);
            refresh_checksum(bytes);
            expect_rejected(bytes, "part table");
        }
        // (e) a part header outside the container.
        {
            auto bytes = fixture.bytes;
            write_u32(bytes, code_begin + 32u, 0xfffffff0u);
            refresh_checksum(bytes);
            expect_rejected(bytes, "outside");
        }
        // (f) a part payload that runs past the end of the container.
        {
            auto bytes = fixture.bytes;
            auto part = static_cast<size_t>(read_u32(bytes, code_begin + 32u));
            write_u32(bytes, code_begin + part + 4u, 0xffffffffu);
            refresh_checksum(bytes);
            expect_rejected(bytes, "runs past");
        }
        // (g) a structurally valid container without any `DXIL` part is not a
        // loadable DXIL module.
        {
            auto bytes = fixture.bytes;
            auto part = dxil_part_offset(bytes, code_begin);
            expect(part != 0u);
            if (part != 0u) {
                bytes[part] = static_cast<std::byte>('X');
                refresh_checksum(bytes);
                expect_rejected(bytes, "no DXIL part");
            }
        }
    };

    // -----------------------------------------------------------------------
    // 14. A persisted binding kind must be a real `ShaderVariableType`
    // -----------------------------------------------------------------------
    "native_artifact_rejects_invalid_property_type"_test = [] {
        Kernel1D kernel = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        expect(header.propertyCount >= 1u);
        auto const type_offset = sizeof(NativeShaderHeader) +
                                 offsetof(lc::shader_abi::Property, type);
        // `SPIRVIndirectDispatch` is the last enumerator, so 15 and above are not
        // binding kinds at all.
        for (auto invalid : {0x0fu, 0x40u, 0xffu}) {
            auto bytes = fixture.bytes;
            bytes[type_offset] = static_cast<std::byte>(invalid);
            refresh_checksum(bytes);
            expect_rejected(bytes, "binding type");
        }
        // Restoring a real binding kind makes the identical bytes valid again,
        // which proves the rejection was the enum check and nothing else.
        auto restored = fixture.bytes;
        restored[type_offset] = static_cast<std::byte>(
            static_cast<uint8_t>(fixture.result.properties[0].type));
        ParsedNativeArtifact parsed;
        expect(parse(restored, parsed, nullptr));
    };

    // -----------------------------------------------------------------------
    // 15. A persisted saved argument must carry a real tag and real usage flags
    // -----------------------------------------------------------------------
    "native_artifact_rejects_invalid_saved_argument"_test = [] {
        Kernel1D kernel = [](BufferFloat out, Float scale) noexcept {
            out.write(dispatch_x(), dispatch_x().cast<float>() * scale);
        };
        auto fixture = make_fixture(kernel.function()->function());
        auto header = read_header(fixture.bytes);
        expect(header.kernelArgCount >= 1u);
        auto const args_begin = sizeof(NativeShaderHeader) +
                                header.propertyCount * sizeof(lc::shader_abi::Property);
        // `Usage` is a flag set with `READ_WRITE` (0x3) as its widest legal value.
        for (auto invalid : {4u, 0x10u, 0xffffffffu}) {
            auto bytes = fixture.bytes;
            std::memcpy(bytes.data() + args_begin + offsetof(SavedArgument, var_usage),
                        &invalid, sizeof(invalid));
            refresh_checksum(bytes);
            expect_rejected(bytes, "usage flags");
        }
        // `Type::Tag::BFLOAT16` is the last enumerator.
        auto invalid_tag = 0xffu;
        {
            auto bytes = fixture.bytes;
            std::memcpy(bytes.data() + args_begin + offsetof(SavedArgument, tag),
                        &invalid_tag, sizeof(invalid_tag));
            refresh_checksum(bytes);
            expect_rejected(bytes, "type tag");
        }
        // The unmodified arguments are accepted (tag/usage are in range).
        ParsedNativeArtifact parsed;
        expect(parse(fixture.bytes, parsed, nullptr));
    };

    // -----------------------------------------------------------------------
    // Serialization is deterministic: the artifact bytes are a pure function of
    // the compile result plus the metadata, which is what makes the AOT artifact
    // reproducible across machines.
    // -----------------------------------------------------------------------
    "native_artifact_serialization_is_deterministic"_test = [] {
        Kernel1D kernel = [](BufferFloat out, Float scale) noexcept {
            out.write(dispatch_x(), dispatch_x().cast<float>() * scale);
        };
        auto first = make_fixture(kernel.function()->function());
        auto second = make_fixture(kernel.function()->function());
        expect(first.bytes.size() == second.bytes.size());
        expect(std::memcmp(first.bytes.data(), second.bytes.data(),
                           first.bytes.size()) == 0);
    };

    return 0;
}