#pragma once
#include <cstddef>
#include <luisa/core/dll_export.h>
#include <d3dx12.h>
#include <Shader/Shader.h>
#include <luisa/core/binary_io.h>
#include <luisa/core/stl/optional.h>
#include <luisa/vstl/md5.h>

// The native artifact API is deliberately reachable from a host test that links the
// module (it is the only way to exercise the on-disk format without a device), so
// the entry points below are exported from the shared library. The import side is
// intentionally empty: MSVC import libraries also provide the undecorated thunks, so
// the same header works for a shared build and for a static one.
#if defined(LC_DX_ARTIFACT_EXPORTS)
#define LC_DX_ARTIFACT_API LUISA_DECLSPEC_DLL_EXPORT
#else
#define LC_DX_ARTIFACT_API
#endif

namespace lc::dx {

class ComputeShader;
#ifndef LUISA_ENABLE_XIR
class RasterShader;
#endif

// ---------------------------------------------------------------------------
// Native shader artifact contract
//
// Every artifact written by the DirectX backend starts with a `NativeHeader`.
// Two dialects exist:
//
//   * `LegacyHLSL` (header version 7): the payload carries a DXIL container
//     produced by DXC from generated HLSL text.
//   * `XIR_DXIL`    (header version 9): the payload carries a DXIL container
//     produced by the native XIR -> DXIL compiler, plus the exact codegen ABI
//     version and the target requirements (including the wave-size contract)
//     the container depends on.
//
// The dialect is an explicit field (not an inference from the payload) so a v7
// artifact is *rejected*, never reinterpreted, by the native reader: silently
// accepting it would let a shader compiled against a different codegen contract
// be loaded on a device that cannot honour it.
// ---------------------------------------------------------------------------
enum class ShaderArtifactDialect : uint32_t {
    LegacyHLSL = 0u,
    XIR_DXIL = 1u,
};

/// Header version of the native (dialect `XIR_DXIL`) artifact layout.
/// Version 9 adds the packed `NativeWaveSizeMetadata` requirement block.
static constexpr uint64_t kNativeHeaderVersion = 9ull;

/// Smallest DXIL container the native reader accepts. A real compute container
/// is far larger; the bound only rejects obviously truncated payloads before the
/// `DXBC` framing check runs.
static constexpr uint32_t kMinNativeCodeBytes = 32u;

/// Wave-size contract persisted with one native artifact.
///
/// The struct is packed into exactly 8 bytes with no padding, so the artifact
/// header has the same layout on every compiler/target. `lane_count != 0` is a
/// fixed single wave size (SM 6.6+ `WaveSize` metadata); otherwise
/// `min_lanes`/`max_lanes`/`preferred_lanes` describe an SM 6.8+ ranged
/// `WaveSize(min, max, preferred)` requirement. All-zero means "no wave-size
/// requirement". `require_full_subgroups` is a 0/1 flag; `reserved` must stay
/// zero and is validated by the reader.
struct NativeWaveSizeMetadata {
    uint8_t lane_count{0u};
    uint8_t min_lanes{0u};
    uint8_t max_lanes{0u};
    uint8_t preferred_lanes{0u};
    uint8_t require_full_subgroups{0u};
    uint8_t reserved[3]{0u, 0u, 0u};
};
static_assert(std::is_trivially_copyable_v<NativeWaveSizeMetadata>,
              "the native wave-size metadata is written with memcpy");
static_assert(sizeof(NativeWaveSizeMetadata) == 8u,
              "the native wave-size metadata must be exactly 8 packed bytes");

/// The target requirements of one native artifact.
///
/// `required_shader_model` uses the `D3D_SHADER_MODEL` encoding (`major << 4 |
/// minor`), i.e. `0x65` for Shader Model 6.5 and `0x69` for 6.9, so it can be
/// compared against `FeatureCheck::highest_shader_model()` without translation.
/// `required_target_features` is the `lc::dxil::DxilTargetFeatureMask` bit set the
/// emitted module really depends on. `required_wave_size` is the exact wave-size
/// contract (`WaveSize`/`WaveSizeRange` metadata) the module asks for.
struct NativeShaderArtifactMetadata {
    uint32_t codegen_abi_version{1u};
    uint32_t required_shader_model{0x65u};
    uint64_t required_target_features{0ull};
    NativeWaveSizeMetadata required_wave_size{};
};

/// Device wave-size facts a loaded artifact is reconciled against (D-X4).
///
/// `wave_ops_supported == false` rejects any artifact that asks for a wave size;
/// otherwise the requested single size or range must sit inside
/// `[min_lanes, max_lanes]`, matching the `FeatureCheck` probe of the device.
struct NativeDeviceWaveSizeLimits {
    uint32_t min_lanes{0u};
    uint32_t max_lanes{0u};
    bool wave_ops_supported{false};
};

/// The persisted header of a native artifact.
///
/// The struct is trivially copyable and written/read with `memcpy`, so it is the
/// single source of truth for the on-disk layout. It is exposed publicly because
/// `ParseNativeArtifact` reports it back and because the artifact tests mutate it
/// field by field.
struct NativeShaderHeader {
    uint64_t headerVersion;
    uint32_t dialect;
    uint32_t codegenAbiVersion;
    uint32_t requiredShaderModel;
    uint32_t reserved0{0u};
    uint64_t requiredTargetFeatures;
    NativeWaveSizeMetadata requiredWaveSize;
    vstd::MD5 md5;
    vstd::MD5 typeMD5;
    uint64_t rootSigBytes;
    uint64_t codeBytes;
    uint32_t blockSize[3];
    uint32_t propertyCount;
    uint32_t bindless_count;
    uint32_t kernelArgCount;
    uint32_t printerCount;
    uint32_t validationCount;
    uint64_t payloadChecksum;
};
static_assert(std::is_trivially_copyable_v<NativeShaderHeader>,
              "the native artifact header is written with memcpy");
static_assert(sizeof(NativeShaderHeader) == 128u,
              "the native artifact header layout is part of the on-disk format");
static_assert(offsetof(NativeShaderHeader, requiredWaveSize) == 32u,
              "the native wave-size block sits after requiredTargetFeatures");
static_assert(offsetof(NativeShaderHeader, payloadChecksum) == 120u,
              "the payload checksum stays the final header field");

/// Everything `ParseNativeArtifact` recovers from one native artifact.
///
/// `root_sig_bytes` / `code_bytes` are views into the caller's buffer, so a
/// successful parse is only valid while that buffer is alive; `DeSerializeNative`
/// keeps it alive until the pipeline state has been created.
struct ParsedNativeArtifact {
    NativeShaderArtifactMetadata metadata{};
    vstd::MD5 md5{};
    vstd::MD5 type_md5{};
    uint32_t bindless_count{0u};
    uint32_t validation_count{0u};
    luisa::uint3 block_size{0u, 0u, 0u};
    vstd::vector<shader_abi::Property> properties;
    vstd::vector<SavedArgument> kernel_args;
    vstd::span<std::byte const> root_sig_bytes;
    vstd::span<std::byte const> code_bytes;
    vstd::vector<std::pair<vstd::string, Type const *>> printers;
    uint64_t payload_checksum{0ull};
};

/// The shader-model encoding shared by the artifact header and the device
/// feature check (`0x65` == Shader Model 6.5, `0x69` == 6.9).
[[nodiscard]] constexpr uint32_t shader_model_to_header_value(uint32_t major, uint32_t minor) noexcept {
    return (major << 4u) | (minor & 0x0fu);
}

/// Highest shader model the device can run, in header encoding.
[[nodiscard]] LC_DX_ARTIFACT_API uint32_t native_device_max_shader_model(Device const &device) noexcept;

/// The `lc::dxil::DxilTargetFeatureMask` bits the device can actually honour.
[[nodiscard]] LC_DX_ARTIFACT_API uint64_t native_device_supported_target_features(Device const &device) noexcept;

class ShaderSerializer {
    friend class ComputeShader;
    static size_t SerializeRootSig(
        vstd::span<shader_abi::Property const> properties,
        vstd::vector<std::byte> &result,
        bool isRasterShader,
        bool append_object_id = true);
    static ComPtr<ID3D12RootSignature> DeSerializeRootSig(
        ID3D12Device *device,
        vstd::span<std::byte const> bytes);

public:
    // `append_object_id` appends the DSL raster path's one-dword root constant for
    // `RasterMesh::object_id`. A native raster shader reserves that dword inside
    // its own root-constant block instead (see the ConstantValue case below), so
    // it passes false; every existing caller keeps the default and is unaffected.
    static ComPtr<ID3DBlob> SerializeRootSig(
        vstd::span<shader_abi::Property const> properties, bool isRasterShader,
        bool append_object_id = true);

#ifdef LUISA_ENABLE_XIR
    // -----------------------------------------------------------------------
    // Native (XIR -> DXIL) artifact API
    // -----------------------------------------------------------------------

    /// Packs a native artifact from an already serialized root signature.
    ///
    /// This overload touches no D3D12 object at all, which is what makes the
    /// artifact format testable on a plain host process: the caller supplies the
    /// root-signature blob (from `SerializeRootSig` on a device, or arbitrarily
    /// shaped bytes in a format test).
    ///
    /// Layout: `NativeShaderHeader`, then, in order, `properties`, `kernelArgs`,
    /// the serialized root signature, the DXIL container and the printer table.
    /// `payloadChecksum` is `luisa::hash64` over exactly that payload, so any
    /// single-bit corruption anywhere behind the header is detected.
    [[nodiscard]] LC_DX_ARTIFACT_API static vstd::vector<std::byte> SerializeNativeRaw(
        NativeShaderArtifactMetadata metadata,
        vstd::span<shader_abi::Property const> properties,
        vstd::span<SavedArgument const> kernelArgs,
        vstd::span<std::byte const> rootSigBytes,
        vstd::span<std::byte const> codeBytes,
        vstd::MD5 const &checkMD5,
        vstd::MD5 const &typeMD5,
        uint bindlessCount,
        uint validationCount,
        uint3 blockSize,
        vstd::span<std::pair<vstd::string, Type const *> const> printers);

    /// Packs a native artifact, serializing the root signature from `properties`.
    /// `outRootSig`, when given, receives the same root-signature bytes that were
    /// embedded, so the caller can create the `ID3D12RootSignature` without
    /// re-serializing.
    [[nodiscard]] LC_DX_ARTIFACT_API static vstd::vector<std::byte> SerializeNative(
        NativeShaderArtifactMetadata metadata,
        vstd::span<shader_abi::Property const> properties,
        vstd::span<SavedArgument const> kernelArgs,
        vstd::span<std::byte const> codeBytes,
        vstd::MD5 const &checkMD5,
        vstd::MD5 const &typeMD5,
        uint bindlessCount,
        uint validationCount,
        uint3 blockSize,
        vstd::span<std::pair<vstd::string, Type const *> const> printers,
        vstd::vector<std::byte> *outRootSig = nullptr);

    /// Validates one native artifact without touching a device.
    ///
    /// Fails closed (returns `false`, writes `out_error` when given, and leaves
    /// `out` in an unspecified state) on: a truncated header, an unknown or legacy
    /// header version, a non-`XIR_DXIL` dialect, a foreign codegen ABI version, a
    /// shader model outside Shader Model 6.5..6.9 or above
    /// `maxSupportedShaderModel`, a thread-group shape outside the D3D12 limits
    /// (1..1024 x 1..1024 x 1..64 and at most 1024 threads), a feature bit outside
    /// `supportedTargetFeatures`, a wave-size requirement that is malformed, that
    /// the device cannot honour (`waveLimits` / shader model), a container that is
    /// too small or is not a self-consistent `DXBC` container carrying at least one
    /// `DXIL` part, an empty root signature, any section that does not fit inside
    /// `bytes` (overflow-safe arithmetic), any trailing garbage, a payload checksum
    /// mismatch, a `checkMD5`/`typeMD5` disagreement, or a persisted
    /// `Property`/`SavedArgument` whose enum fields are not valid enumerators.
    ///
    /// Every target requirement (shader model, feature mask and wave size) is
    /// reconciled unconditionally, even when `checkMD5` is empty (`load_shader`
    /// passes no compile key).
    [[nodiscard]] LC_DX_ARTIFACT_API static bool ParseNativeArtifact(
        vstd::span<std::byte const> bytes,
        vstd::optional<vstd::MD5> const &checkMD5,
        vstd::optional<vstd::MD5> const &typeMD5,
        uint32_t maxSupportedShaderModel,
        uint64_t supportedTargetFeatures,
        ParsedNativeArtifact &out,
        vstd::string *out_error = nullptr,
        NativeDeviceWaveSizeLimits waveLimits = {});

    /// Reads, validates and instantiates one native artifact: root signature +
    /// compute pipeline state. Returns `nullptr` (never aborts) when the file is
    /// missing, the artifact is rejected or the pipeline state cannot be created.
    static LC_DX_ARTIFACT_API ComputeShader *DeSerializeNative(
        luisa::string_view fileName,
        luisa::string_view psoName,
        CacheType cacheType,
        Device *device,
        luisa::BinaryIO const &streamFunc,
        luisa::compute::Profiler *profiler,
        vstd::optional<vstd::MD5> const &checkMD5,
        vstd::optional<vstd::MD5> const &typeMD5,
        vstd::vector<luisa::compute::Argument> &&bindings,
        bool &clearCache);

    /// True only when `fileName` holds a *valid* native artifact whose key matches
    /// `checkMD5`. A legacy v7 artifact never matches, so an AOT write is not
    /// skipped because of a stale HLSL-era file.
    [[nodiscard]] LC_DX_ARTIFACT_API static bool CheckNativeMD5(
        vstd::string_view fileName,
        vstd::MD5 const &checkMD5,
        luisa::BinaryIO const &streamFunc);
#else
    static vstd::vector<std::byte> Serialize(
        vstd::span<shader_abi::Property const> properties,
        vstd::span<SavedArgument const> kernelArgs,
        vstd::span<std::byte const> binByte,
        vstd::MD5 const &checkMD5,
        vstd::MD5 const &typeMD5,
        uint bindlessCount,
        uint validation_count,
        uint3 blockSize,
        vstd::span<std::pair<vstd::string, Type const*> const> printers);
    static vstd::vector<std::byte> RasterSerialize(
        vstd::span<shader_abi::Property const> properties,
        vstd::span<SavedArgument const> kernelArgs,
        vstd::span<std::byte const> vertBin,
        vstd::span<std::byte const> pixelBin,
        vstd::MD5 const &checkMD5,
        vstd::MD5 const &typeMD5,
        uint bindlessCount,
        uint validation_count,
        vstd::span<std::pair<vstd::string, Type const*> const> printers);
    static ComputeShader *DeSerialize(
        luisa::string_view fileName,
        luisa::string_view psoName,
        CacheType cacheType,
        Device *device,
        luisa::BinaryIO const &streamFunc,
        luisa::compute::Profiler* profiler,
        vstd::optional<vstd::MD5> const &checkMD5,
        vstd::optional<vstd::MD5> const &typeMD5,
        vstd::vector<luisa::compute::Argument> &&bindings,
        bool &clearCache);
    static RasterShader *RasterDeSerialize(
        luisa::string_view fileName,
        CacheType cacheType,
        Device *device,
        luisa::BinaryIO const &streamFunc,
        vstd::optional<vstd::MD5> const &ilMd5,
        vstd::optional<vstd::MD5> const &typeMD5);
    static bool CheckMD5(
        vstd::string_view fileName,
        vstd::MD5 const &checkMD5,
        luisa::BinaryIO const &streamFunc);
#endif
    static vstd::vector<SavedArgument> SerializeKernel(Function kernel);
    static vstd::vector<SavedArgument> SerializeKernel(
        vstd::IRange<std::pair<Variable, Usage>> &arguments);
    ShaderSerializer() = delete;
    ~ShaderSerializer() = delete;
};

}// namespace lc::dx