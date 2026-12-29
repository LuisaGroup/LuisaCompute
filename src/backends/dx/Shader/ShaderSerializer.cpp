#include <Shader/ShaderSerializer.h>
#include <Shader/ComputeShader.h>
#ifndef LUISA_ENABLE_XIR
#include <Shader/RasterShader.h>
#endif
#include <DXRuntime/GlobalSamplers.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>
#include <luisa/ast/type.h>
#ifdef LUISA_ENABLE_XIR
#include <DXRuntime/Device.h>
#include <Resource/FeatureCheck.h>
#include <dxil_codegen/target.h>
#endif

namespace lc::dx {
namespace shader_ser {
#ifndef LUISA_ENABLE_XIR
struct Header {
    uint64 headerVersion;
    vstd::MD5 md5;
    vstd::MD5 typeMD5;
    uint64 rootSigBytes;
    uint64 codeBytes;
    uint blockSize[3];
    uint propertyCount;
    uint bindless_count;
    uint kernelArgCount;
    uint printerCount;
    uint validationCount;
};
struct RasterHeader {
    uint64 headerVersion;
    vstd::MD5 md5;
    vstd::MD5 typeMD5;
    uint64 rootSigBytes;
    uint64 vertCodeBytes;
    uint64 pixelCodeBytes;
    uint propertyCount;
    uint bindless_count;
    uint kernelArgCount;
    uint printerCount;
    uint validationCount;
};
#endif
}// namespace shader_ser
// The printer table of the legacy (v7 HLSL) artifact format. The native
// `XIR_DXIL` reader owns its own bounds-checked printer parser
// (`NativeShaderArtifact.cpp`), so these helpers are not compiled at all in a
// strict XIR build.
#ifndef LUISA_ENABLE_XIR
namespace detail {
void SerPrinterSize(std::pair<vstd::string, Type const *> const &printer, vstd::vector<std::byte> &vec) {
    std::pair<size_t, size_t> strAndTypeSize{printer.first.size(), printer.second->description().size()};
    auto lastSize = vec.size();
    luisa::enlarge_by(vec, strAndTypeSize.first + strAndTypeSize.second + sizeof(strAndTypeSize));
    auto ptr = vec.data() + lastSize;
    std::memcpy(ptr, &strAndTypeSize, sizeof(strAndTypeSize));
    ptr += sizeof(strAndTypeSize);
    std::memcpy(ptr, printer.first.data(), strAndTypeSize.first);
    ptr += strAndTypeSize.first;
    std::memcpy(ptr, printer.second->description().data(), strAndTypeSize.second);
}
std::pair<vstd::string, Type const *> DeserPrinterSize(BinaryStream *streamer) {
    std::pair<size_t, size_t> strAndTypeSize;
    streamer->read({reinterpret_cast<std::byte *>(&strAndTypeSize), sizeof(strAndTypeSize)});
    std::pair<vstd::string, Type const *> r;
    r.first.resize(strAndTypeSize.first);
    streamer->read({reinterpret_cast<std::byte *>(r.first.data()), strAndTypeSize.first});
    BinaryBlob typeDesc = streamer->read(strAndTypeSize.second);
    r.second = Type::from(vstd::string_view{reinterpret_cast<char const *>(typeDesc.data()), typeDesc.size()});
    return r;
}
}// namespace detail
#endif// LUISA_ENABLE_XIR
#ifndef LUISA_ENABLE_XIR
static constexpr size_t kRootSigReserveSize = 16384;
static constexpr uint64 kHeaderVersion = 7ull;// version 7: keep uniform t0/space0 direct and skip uniform+bindless prefix in spill layout
#endif

#ifdef LUISA_ENABLE_XIR
// ===========================================================================
// Native (XIR -> DXIL) device-dependent artifact helpers
// (Device-free SerializeNativeRaw / ParseNativeArtifact / CheckNativeMD5 live
// in NativeShaderArtifact.cpp so host-only tests can compile/link them without
// a D3D12 device or backend MODULE_LIBRARY dependency.)
// ===========================================================================

uint32_t native_device_max_shader_model(Device const &device) noexcept {
    auto &feature_check = const_cast<Device &>(device).feature_check;
    // `D3D_SHADER_MODEL` is already encoded as `(major << 4) | minor`, the same
    // representation as `shader_model_to_header_value`; keep the exact probe
    // result (6.0..6.11) instead of rounding it to 6.5/6.6/6.9.
    auto highest = static_cast<uint32_t>(feature_check.highest_shader_model());
    return highest >= shader_model_to_header_value(6u, 0u) ?
               highest :
               shader_model_to_header_value(6u, 0u);
}

uint64_t native_device_supported_target_features(Device const &device) noexcept {
    using lc::dxil::DxilTargetFeatureMask;
    auto &feature_check = const_cast<Device &>(device).feature_check;
    auto highest_shader_model = static_cast<uint32_t>(feature_check.highest_shader_model());
    auto shader_model_at_least = [highest_shader_model](uint32_t major, uint32_t minor) noexcept {
        return highest_shader_model >= shader_model_to_header_value(major, minor);
    };
    uint64_t mask = 0ull;
    if (feature_check.wave_operation_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::WaveOps);
        // SM 6.5 wave collectives (`WaveMatch`, `WaveMultiPrefix*`).
        if (shader_model_at_least(6u, 5u)) {
            mask |= static_cast<uint64_t>(DxilTargetFeatureMask::WaveMatch) |
                    static_cast<uint64_t>(DxilTargetFeatureMask::WaveMultiPrefix);
        }
        // SM 6.7 quad vote (`dx.op.quadVote`).
        if (shader_model_at_least(6u, 7u)) {
            mask |= static_cast<uint64_t>(DxilTargetFeatureMask::QuadVote);
        }
        // SM 6.8 ranged `WaveSize(min, max, preferred)` metadata (tag 23).
        if (shader_model_at_least(6u, 8u)) {
            mask |= static_cast<uint64_t>(DxilTargetFeatureMask::WaveSizeRangeSM68);
        }
        // SM 6.10 group-relative wave index (`dx.op.getGroupWaveIndex`).
        if (shader_model_at_least(6u, 10u)) {
            mask |= static_cast<uint64_t>(DxilTargetFeatureMask::GroupWaveId);
        }
    }
    if (feature_check.shader_model_6_6_supported() &&
        feature_check.wave_operation_supported()) {
        // `[WaveSize]`/wave-size metadata became valid in Shader Model 6.6 and
        // still requires the device wave-operation capability.
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::WaveSizeControl);
    }
    if (feature_check.bindless_binding_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Bindless);
    }
    // M3b: the SM 6.6 64-bit atomic forms a kernel may require. A 64-bit atomic
    // kernel persists this bit in its artifact, so a device that cannot run it must
    // reject the cached container instead of binding it.
    if (feature_check.int64_atomics_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Int64Atomics);
    }
    if (feature_check.raytracing_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::InlineRayQuery);
    }
    // M4d-1: the exact device-side answer for the remaining artifact requirements,
    // so a persisted `Native8Bit` / `Native16Bit` / `Float64` / `Dot2AddHalf` /
    // `Dot4AddPacked` module is only bound to a device that can really run it.
    if (feature_check.native_8bit_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Native8Bit);
    }
    if (feature_check.native_16bit_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Native16Bit);
    }
    if (feature_check.float64_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Float64);
    }
    if (feature_check.dot2_add_half_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Dot2AddHalf);
    }
    if (feature_check.dot4_add_packed_supported()) {
        mask |= static_cast<uint64_t>(DxilTargetFeatureMask::Dot4AddPacked);
    }
    return mask;
}

vstd::vector<std::byte> ShaderSerializer::SerializeNative(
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
    vstd::vector<std::byte> *outRootSig) {
    auto root_sig_blob = SerializeRootSig(properties, false);
    vstd::span<std::byte const> root_sig{
        reinterpret_cast<std::byte const *>(root_sig_blob->GetBufferPointer()),
        root_sig_blob->GetBufferSize()};
    if (outRootSig != nullptr) {
        outRootSig->clear();
        vstd::push_back_all(*outRootSig, root_sig);
    }
    return SerializeNativeRaw(
        metadata, properties, kernelArgs, root_sig, codeBytes,
        checkMD5, typeMD5, bindlessCount, validationCount, blockSize, printers);
}

ComputeShader *ShaderSerializer::DeSerializeNative(
    vstd::string_view name,
    luisa::string_view psoName,
    CacheType cacheType,
    Device *device,
    luisa::BinaryIO const &streamFunc,
    luisa::compute::Profiler *profiler,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::optional<vstd::MD5> const &typeMD5,
    vstd::vector<luisa::compute::Argument> &&bindings,
    bool &clearCache) {
    if (profiler) [[unlikely]] {
        profiler->before_load_shader_bytecode(name);
    }
    auto binStream = read_binary_io(cacheType, &streamFunc, name);
    if (binStream == nullptr) {
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(name, false);
        }
        return nullptr;
    }
    // Read the artifact in one go so parsing works on a flat, immutable buffer
    // (the section views handed to `CreateRootSignature`/the PSO description point
    // into it and must stay alive until the pipeline state exists).
    auto blob = binStream->read(binStream->length());
    ParsedNativeArtifact parsed;
    vstd::string parse_error;
    auto &feature_check = device->feature_check;
    auto wave_ops_supported = feature_check.wave_operation_supported();
    auto wave_min = feature_check.wave_lane_count_min();
    auto wave_max = feature_check.wave_lane_count_max();
    if (wave_ops_supported) {
        // Mirror the target snapshot normalization: some drivers leave one of
        // the two bounds unset, and a reversed pair is treated as a fixed wave.
        if (wave_min == 0u) { wave_min = wave_max; }
        if (wave_max == 0u) { wave_max = wave_min; }
        if (wave_min > wave_max) { wave_max = wave_min; }
    }
    if (!ParseNativeArtifact(
            {reinterpret_cast<std::byte const *>(blob.data()), blob.size()},
            checkMD5,
            typeMD5,
            native_device_max_shader_model(*device),
            native_device_supported_target_features(*device),
            parsed,
            &parse_error,
            NativeDeviceWaveSizeLimits{
                .min_lanes = wave_min,
                .max_lanes = wave_max,
                .wave_ops_supported = wave_ops_supported})) {
        LUISA_VERBOSE("Native DXIL artifact '{}' rejected: {}", name, parse_error);
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(name, false);
        }
        return nullptr;
    }
    auto root_sig = DeSerializeRootSig(device->device, parsed.root_sig_bytes);
    if (root_sig == nullptr) {
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(name, false);
        }
        return nullptr;
    }
    if (profiler) [[unlikely]] {
        profiler->after_load_shader_bytecode(name, true);
        profiler->before_load_shader_cache(name, psoName);
    }
    auto psoCode = [&] {
        auto psoStream = streamFunc.read_shader_cache(psoName);
        if (psoStream != nullptr && psoStream->length() > 0) {
            return psoStream->read(~0ull);
        }
        return BinaryBlob{};
    }();
    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc = {};
    psoDesc.NodeMask = 0;
    psoDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    if (device->feature_check.cluster_acceleration_structure_supported() &&
        device->raytracing2) {
        psoDesc.Flags |= D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS;
    }
    psoDesc.pRootSignature = root_sig.Get();
    psoDesc.CS.pShaderBytecode = parsed.code_bytes.data();
    psoDesc.CS.BytecodeLength = parsed.code_bytes.size_bytes();
    psoDesc.CachedPSO.CachedBlobSizeInBytes = psoCode.size();
    ComPtr<ID3D12PipelineState> pso;
    auto create_pipe = [&] {
        return device->device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(pso.GetAddressOf()));
    };
    if (psoCode.empty()) {
        clearCache = true;
        psoDesc.CachedPSO.pCachedBlob = nullptr;
        psoDesc.CachedPSO.CachedBlobSizeInBytes = 0;
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_cache(name, psoName, false);
            profiler->before_compile_shader_cache(name, psoName);
        }
        if (FAILED(create_pipe())) {
            if (profiler) [[unlikely]] {
                profiler->after_compile_shader_cache(name, psoName);
            }
            LUISA_WARNING("Native DXIL artifact '{}' cannot create a compute pipeline state.", name);
            return nullptr;
        }
        if (profiler) [[unlikely]] {
            profiler->after_compile_shader_cache(name, psoName);
        }
    } else {
        psoDesc.CachedPSO.pCachedBlob = psoCode.data();
        psoDesc.CachedPSO.CachedBlobSizeInBytes = psoCode.size();
        auto pso_gen_result = create_pipe();
        if (pso_gen_result != S_OK) {
            if (profiler) [[unlikely]] {
                profiler->after_load_shader_cache(name, psoName, false);
                profiler->before_compile_shader_cache(name, psoName);
            }
            // PSO cache miss (driver/hardware mismatch): discard and rebuild.
            clearCache = true;
            LUISA_VERBOSE("{} pipeline cache illegal, discarded.", name);
            psoDesc.CachedPSO.CachedBlobSizeInBytes = 0;
            psoDesc.CachedPSO.pCachedBlob = nullptr;
            if (FAILED(create_pipe())) {
                if (profiler) [[unlikely]] {
                    profiler->after_compile_shader_cache(name, psoName);
                }
                LUISA_WARNING("Native DXIL artifact '{}' cannot create a compute pipeline state.", name);
                return nullptr;
            }
            if (profiler) [[unlikely]] {
                profiler->after_compile_shader_cache(name, psoName);
            }
        } else if (profiler) [[unlikely]] {
            profiler->after_load_shader_cache(name, psoName, true);
        }
    }
    auto cs = new ComputeShader(
        parsed.block_size,
        device,
        std::move(parsed.properties),
        std::move(parsed.kernel_args),
        std::move(bindings),
        std::move(parsed.printers),
        std::move(root_sig),
        std::move(pso),
        parsed.validation_count);
    cs->_bindless_count = parsed.bindless_count;
    cs->set_label(name);
    return cs;
}
#endif// LUISA_ENABLE_XIR

#ifndef LUISA_ENABLE_XIR
vstd::vector<std::byte>
    ShaderSerializer::Serialize(
        vstd::span<shader_abi::Property const> properties,
        vstd::span<SavedArgument const> kernelArgs,
        vstd::span<std::byte const> binByte,
        vstd::MD5 const &checkMD5,
        vstd::MD5 const &typeMD5,
        uint bindless_count,
        uint validation_count,
        uint3 blockSize,
        vstd::span<std::pair<vstd::string, Type const *> const> printers) {
    using namespace shader_ser;
    vstd::vector<std::byte> result;
    result.reserve(sizeof(Header) + binByte.size_bytes() + properties.size_bytes() + kernelArgs.size_bytes() + kRootSigReserveSize);
    luisa::enlarge_by(result, sizeof(Header));
    for (auto &i : printers) {
        detail::SerPrinterSize(i, result);
    }
    Header header = {
        .headerVersion = kHeaderVersion,
        .md5 = checkMD5,
        .typeMD5 = typeMD5,
        .rootSigBytes = (uint64)SerializeRootSig(properties, result, false),
        .codeBytes = (uint64)binByte.size(),
        .propertyCount = static_cast<uint>(properties.size()),
        .bindless_count = bindless_count,
        .kernelArgCount = static_cast<uint>(kernelArgs.size()),
        .printerCount = static_cast<uint>(printers.size()),
        .validationCount = validation_count};
    for (auto i : vstd::range(3)) {
        header.blockSize[i] = blockSize[i];
    }
    *reinterpret_cast<Header *>(result.data()) = header;
    vstd::push_back_all(result, binByte);
    vstd::push_back_all(result,
                        reinterpret_cast<std::byte const *>(properties.data()),
                        properties.size_bytes());
    vstd::push_back_all(result,
                        reinterpret_cast<std::byte const *>(kernelArgs.data()),
                        kernelArgs.size_bytes());
    return result;
}
vstd::vector<std::byte> ShaderSerializer::RasterSerialize(
    vstd::span<shader_abi::Property const> properties,
    vstd::span<SavedArgument const> kernelArgs,
    vstd::span<std::byte const> vertBin,
    vstd::span<std::byte const> pixelBin,
    vstd::MD5 const &checkMD5,
    vstd::MD5 const &typeMD5,
    uint bindless_count,
    uint validation_count,
    vstd::span<std::pair<vstd::string, Type const *> const> printers) {
    using namespace shader_ser;
    vstd::vector<std::byte> result;
    result.reserve(sizeof(RasterHeader) + vertBin.size_bytes() + pixelBin.size_bytes() + properties.size_bytes() + kernelArgs.size_bytes() + kRootSigReserveSize);
    luisa::enlarge_by(result, sizeof(RasterHeader));
    RasterHeader header = {
        .headerVersion = kHeaderVersion,
        .md5 = checkMD5,
        .typeMD5 = typeMD5,
        .rootSigBytes = (uint64)SerializeRootSig(properties, result, true),
        .vertCodeBytes = (uint64)vertBin.size(),
        .pixelCodeBytes = (uint64)pixelBin.size(),
        .propertyCount = static_cast<uint>(properties.size()),
        .bindless_count = bindless_count,
        .kernelArgCount = static_cast<uint>(kernelArgs.size()),
        .printerCount = static_cast<uint>(printers.size()),
        .validationCount = validation_count};
    *reinterpret_cast<RasterHeader *>(result.data()) = std::move(header);
    for (auto &i : printers) {
        detail::SerPrinterSize(i, result);
    }
    vstd::push_back_all(result, vertBin);
    vstd::push_back_all(result, pixelBin);
    vstd::push_back_all(result,
                        reinterpret_cast<std::byte const *>(properties.data()),
                        properties.size_bytes());
    vstd::push_back_all(result,
                        reinterpret_cast<std::byte const *>(kernelArgs.data()),
                        kernelArgs.size_bytes());
    return result;
}
bool ShaderSerializer::CheckMD5(
    vstd::string_view fileName,
    vstd::MD5 const &checkMD5,
    luisa::BinaryIO const &streamFunc) {
    using namespace shader_ser;
    auto binStream = streamFunc.read_shader_bytecode(fileName);
    if (binStream == nullptr) return false;
    std::pair<uint64, vstd::MD5> versionAndMD5;
    binStream->read({reinterpret_cast<std::byte *>(&versionAndMD5),
                     sizeof(versionAndMD5)});

    return versionAndMD5.first == kHeaderVersion && versionAndMD5.second == checkMD5;
}
ComputeShader *ShaderSerializer::DeSerialize(
    vstd::string_view name,
    luisa::string_view psoName,
    CacheType cacheType,
    Device *device,
    luisa::BinaryIO const &streamFunc,
    luisa::compute::Profiler *profiler,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::optional<vstd::MD5> const &typeMD5,
    vstd::vector<luisa::compute::Argument> &&bindings,
    bool &clearCache) {
    if (profiler) [[unlikely]] {
        profiler->before_load_shader_bytecode(name);
    }
    using namespace shader_ser;
    auto binStream = read_binary_io(cacheType, &streamFunc, name);
    if (binStream == nullptr || binStream->length() <= sizeof(Header)) {
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(name, false);
        }
        return nullptr;
    }
    Header header;
    binStream->read({reinterpret_cast<std::byte *>(&header),
                     sizeof(Header)});
    if (header.headerVersion != kHeaderVersion || (checkMD5 && header.md5 != *checkMD5)) {
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(name, false);
        }
        return nullptr;
    }
    // TODO: printer
    vstd::vector<std::pair<vstd::string, Type const *>> printers;
    vstd::push_back_func(
        printers,
        header.printerCount,
        [&](size_t i) {
            return detail::DeserPrinterSize(binStream.get());
        });
    size_t targetSize =
        header.rootSigBytes +
        header.codeBytes +
        header.propertyCount * sizeof(shader_abi::Property) +
        header.kernelArgCount * sizeof(SavedArgument);
    if (typeMD5 && (*typeMD5 != header.typeMD5)) [[unlikely]] {
        LUISA_WARNING("Shader {} arguments unmatch to requirement!", name);
        return nullptr;
    }
    BinaryBlob binCode = binStream->read(targetSize);
    BinaryBlob psoCode;
    auto psoStream = streamFunc.read_shader_cache(psoName);
    if (psoStream != nullptr && psoStream->length() > 0) {
        psoCode = psoStream->read(~0ull);
    }
    auto binPtr = binCode.data();
    auto rootSig = DeSerializeRootSig(
        device->device,
        {reinterpret_cast<std::byte const *>(binPtr), header.rootSigBytes});
    binPtr += header.rootSigBytes;
    if (profiler) [[unlikely]] {
        profiler->after_load_shader_bytecode(name, true);
        profiler->before_load_shader_cache(name, psoName);
    }
    // Try pipeline library
    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc;
    psoDesc.NodeMask = 0;
    psoDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    if (device->feature_check.cluster_acceleration_structure_supported() &&
        device->raytracing2) {
        psoDesc.Flags |= D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS;
    }
    psoDesc.pRootSignature = rootSig.Get();
    ComPtr<ID3D12PipelineState> pso;
    psoDesc.CS.pShaderBytecode = binPtr;
    psoDesc.CS.BytecodeLength = header.codeBytes;
    binPtr += header.codeBytes;
    psoDesc.CachedPSO.CachedBlobSizeInBytes = psoCode.size();
    auto createPipe = [&] {
        return device->device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(pso.GetAddressOf()));
    };
    // use PSO cache
    if (psoCode.empty()) {
        // No PSO
        clearCache = true;
        psoDesc.CachedPSO.pCachedBlob = nullptr;
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_cache(name, psoName, false);
            profiler->before_compile_shader_cache(name, psoName);
        }
        ThrowIfFailed(createPipe());
        if (profiler) [[unlikely]] {
            profiler->after_compile_shader_cache(name, psoName);
        }
    } else {
        psoDesc.CachedPSO.pCachedBlob = psoCode.data();
        auto psoGenSuccess = createPipe();
        if (psoGenSuccess != S_OK) {
            if (profiler) [[unlikely]] {
                profiler->after_load_shader_cache(name, psoName, false);
                profiler->before_compile_shader_cache(name, psoName);
            }
            // PSO cache miss(probably driver's version or hardware transformed), discard cache
            clearCache = true;
            LUISA_VERBOSE("{} pipeline cache illegal, discarded.", name);
            if (pso == nullptr) {
                psoDesc.CachedPSO.CachedBlobSizeInBytes = 0;
                psoDesc.CachedPSO.pCachedBlob = nullptr;
                ThrowIfFailed(createPipe());
            }
            if (profiler) [[unlikely]] {
                profiler->after_compile_shader_cache(name, psoName);
            }
        } else {
            if (profiler) [[unlikely]] {
                profiler->after_load_shader_cache(name, psoName, true);
            }
        }
    }
    vstd::vector<shader_abi::Property> properties;
    vstd::vector<SavedArgument> kernelArgs;
    luisa::enlarge_by(properties, header.propertyCount);
    luisa::enlarge_by(kernelArgs, header.kernelArgCount);
    std::memcpy(properties.data(), binPtr, luisa::size_bytes(properties));
    binPtr += luisa::size_bytes(properties);
    std::memcpy(kernelArgs.data(), binPtr, luisa::size_bytes(kernelArgs));

    auto cs = new ComputeShader(
        uint3(header.blockSize[0], header.blockSize[1], header.blockSize[2]),
        device,
        std::move(properties),
        std::move(kernelArgs),
        std::move(bindings),
        std::move(printers),
        std::move(rootSig),
        std::move(pso),
        header.validationCount);
    cs->_bindless_count = header.bindless_count;
    cs->set_label(name);
    return cs;
}
RasterShader *ShaderSerializer::RasterDeSerialize(
    luisa::string_view name,
    CacheType cacheType,
    Device *device,
    luisa::BinaryIO const &streamFunc,
    vstd::optional<vstd::MD5> const &ilMd5,
    vstd::optional<vstd::MD5> const &typeMD5) {
    using namespace shader_ser;
    auto binStream = read_binary_io(cacheType, &streamFunc, name);
    if (binStream == nullptr || binStream->length() <= sizeof(RasterHeader)) {
        if (binStream) {
            LUISA_INFO("size {}", binStream->length());
        }
        return nullptr;
    }
    RasterHeader header;
    binStream->read(
        {reinterpret_cast<std::byte *>(&header),
         sizeof(RasterHeader)});
    if (header.headerVersion != kHeaderVersion || (ilMd5 && header.md5 != *ilMd5)) return nullptr;
    // TODO: printer
    vstd::vector<std::pair<vstd::string, Type const *>> printers;
    vstd::push_back_func(
        printers,
        header.printerCount,
        [&](size_t i) {
            return detail::DeserPrinterSize(binStream.get());
        });
    size_t targetSize =
        header.rootSigBytes +
        header.vertCodeBytes +
        header.pixelCodeBytes +
        header.propertyCount * sizeof(shader_abi::Property) +
        header.kernelArgCount * sizeof(SavedArgument);
    if (typeMD5 && (*typeMD5 != header.typeMD5)) [[unlikely]] {
        LUISA_WARNING("Shader {} arguments unmatch to requirement!", name);
        return nullptr;
    }
    BinaryBlob binCode = binStream->read(targetSize);
    auto binPtr = binCode.data();
    auto rootSig = DeSerializeRootSig(
        device->device,
        {reinterpret_cast<std::byte const *>(binPtr), header.rootSigBytes});
    binPtr += header.rootSigBytes;
    vstd::vector<std::byte> vertBin;
    luisa::enlarge_by(vertBin, header.vertCodeBytes);
    std::memcpy(vertBin.data(), binPtr, header.vertCodeBytes);
    binPtr += header.vertCodeBytes;
    vstd::vector<std::byte> pixelBin;
    luisa::enlarge_by(pixelBin, header.pixelCodeBytes);
    std::memcpy(pixelBin.data(), binPtr, header.pixelCodeBytes);
    binPtr += header.pixelCodeBytes;
    vstd::vector<shader_abi::Property> properties;
    vstd::vector<SavedArgument> kernelArgs;
    luisa::enlarge_by(properties, header.propertyCount);
    luisa::enlarge_by(kernelArgs, header.kernelArgCount);
    std::memcpy(properties.data(), binPtr, luisa::size_bytes(properties));
    binPtr += luisa::size_bytes(properties);
    std::memcpy(kernelArgs.data(), binPtr, luisa::size_bytes(kernelArgs));
    auto s = new RasterShader(
        device,
        header.md5,
        std::move(properties),
        std::move(kernelArgs),
        std::move(rootSig),
        std::move(printers),
        std::move(vertBin),
        std::move(pixelBin),
        header.validationCount);
    s->_bindless_count = header.bindless_count;
    return s;
}
#endif// LUISA_ENABLE_XIR

ComPtr<ID3DBlob> ShaderSerializer::SerializeRootSig(
    vstd::span<shader_abi::Property const> properties, bool isRasterShader,
    bool append_object_id) {
    // The object-id parameter belongs to the raster path: a compute root signature
    // never had it, so the flag can only ever *remove* it (which is what a native
    // raster shader wants - it reserves the dword inside its own block).
    auto raster_object_id = isRasterShader && append_object_id;
    const bool spill = Shader::needs_descriptor_table_spill(properties, raster_object_id);
    vstd::fixed_vector<CD3DX12_ROOT_PARAMETER, 32> allParameter;
    allParameter.reserve(properties.size() + 3u);
    vstd::fixed_vector<CD3DX12_DESCRIPTOR_RANGE, 32> allRange;
    vstd::vector<CD3DX12_DESCRIPTOR_RANGE> spilledSrvRanges;
    vstd::vector<CD3DX12_DESCRIPTOR_RANGE> spilledUavRanges;
    if (!spill) {
        for (auto &&var : properties) {
            switch (var.type) {
                case shader_abi::ShaderVariableType::UAVBufferHeap:
                case shader_abi::ShaderVariableType::UAVTextureHeap:
                case shader_abi::ShaderVariableType::CBVBufferHeap:
                case shader_abi::ShaderVariableType::SamplerHeap:
                case shader_abi::ShaderVariableType::SRVBufferHeap:
                case shader_abi::ShaderVariableType::SRVTextureHeap: {
                    allRange.emplace_back();
                } break;
                default:
                    break;
            }
        }
    } else {
        for (auto &&var : properties) {
            if (Shader::is_spilled_srv(var)) {
                CD3DX12_DESCRIPTOR_RANGE range;
                range.Init(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1u, var.register_index, var.space_index, static_cast<UINT>(spilledSrvRanges.size()));
                spilledSrvRanges.emplace_back(range);
            } else if (Shader::is_spilled_uav(var)) {
                CD3DX12_DESCRIPTOR_RANGE range;
                range.Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, var.register_index, var.space_index, static_cast<UINT>(spilledUavRanges.size()));
                spilledUavRanges.emplace_back(range);
            } else {
                switch (var.type) {
                    case shader_abi::ShaderVariableType::UAVBufferHeap:
                    case shader_abi::ShaderVariableType::UAVTextureHeap:
                    case shader_abi::ShaderVariableType::CBVBufferHeap:
                    case shader_abi::ShaderVariableType::SamplerHeap:
                    case shader_abi::ShaderVariableType::SRVBufferHeap:
                    case shader_abi::ShaderVariableType::SRVTextureHeap: {
                        allRange.emplace_back();
                    } break;
                    default:
                        break;
                }
            }
        }
    }
    size_t offset = 0;
    for (auto &&var : properties) {
        if (spill && (Shader::is_spilled_srv(var) || Shader::is_spilled_uav(var))) {
            continue;
        }
        switch (var.type) {
            case shader_abi::ShaderVariableType::SRVTextureHeap:
            case shader_abi::ShaderVariableType::SRVBufferHeap: {
                CD3DX12_DESCRIPTOR_RANGE &range = allRange[offset];
                offset++;
                range.Init(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, var.array_size, var.register_index, var.space_index);
                allParameter.emplace_back().InitAsDescriptorTable(1, &range);
            } break;
            case shader_abi::ShaderVariableType::CBVBufferHeap: {
                CD3DX12_DESCRIPTOR_RANGE &range = allRange[offset];
                offset++;
                range.Init(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, var.array_size, var.register_index, var.space_index);
                allParameter.emplace_back().InitAsDescriptorTable(1, &range);
            } break;
            case shader_abi::ShaderVariableType::SamplerHeap: {
                CD3DX12_DESCRIPTOR_RANGE &range = allRange[offset];
                offset++;
                range.Init(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, var.array_size, var.register_index, var.space_index);
                allParameter.emplace_back().InitAsDescriptorTable(1, &range);
            } break;
            case shader_abi::ShaderVariableType::UAVTextureHeap:
            case shader_abi::ShaderVariableType::UAVBufferHeap: {
                CD3DX12_DESCRIPTOR_RANGE &range = allRange[offset];
                offset++;
                range.Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, var.array_size, var.register_index, var.space_index);
                allParameter.emplace_back().InitAsDescriptorTable(1, &range);
            } break;
            case shader_abi::ShaderVariableType::ConstantBuffer:
                allParameter.emplace_back().InitAsConstantBufferView(var.register_index, var.space_index);
                break;
            case shader_abi::ShaderVariableType::ConstantValue:
                allParameter.emplace_back().InitAsConstants(var.space_index, var.register_index);
                break;
            case shader_abi::ShaderVariableType::StructuredBuffer:
                allParameter.emplace_back().InitAsShaderResourceView(var.register_index, var.space_index);
                break;
            case shader_abi::ShaderVariableType::RWStructuredBuffer:
                allParameter.emplace_back().InitAsUnorderedAccessView(var.register_index, var.space_index);
                break;
            default: LUISA_ASSUME(false); break;
        }
    }
    if (!spilledSrvRanges.empty()) {
        allParameter.emplace_back().InitAsDescriptorTable(
            static_cast<UINT>(spilledSrvRanges.size()), spilledSrvRanges.data());
    }
    if (!spilledUavRanges.empty()) {
        allParameter.emplace_back().InitAsDescriptorTable(
            static_cast<UINT>(spilledUavRanges.size()), spilledUavRanges.data());
    }
    if (raster_object_id) {
        allParameter.emplace_back().InitAsConstants(1, 0);
    }
    CD3DX12_VERSIONED_ROOT_SIGNATURE_DESC rootSigDesc(
        allParameter.size(), allParameter.data(),
        0, nullptr,
        isRasterShader ? D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT : D3D12_ROOT_SIGNATURE_FLAG_NONE);
    Microsoft::WRL::ComPtr<ID3DBlob> serializedRootSig;
    Microsoft::WRL::ComPtr<ID3DBlob> errorBlob;
    ThrowIfFailed(D3D12SerializeVersionedRootSignature(
        &rootSigDesc,
        serializedRootSig.GetAddressOf(), errorBlob.GetAddressOf()));
    if (errorBlob && errorBlob->GetBufferSize() > 0) [[unlikely]] {
        LUISA_ERROR("Serialize root signature error: {}", vstd::string_view(reinterpret_cast<char const *>(errorBlob->GetBufferPointer()), errorBlob->GetBufferSize()));
    }
    return serializedRootSig;
}
size_t ShaderSerializer::SerializeRootSig(
    vstd::span<shader_abi::Property const> properties,
    vstd::vector<std::byte> &result,
    bool isRasterShader,
    bool append_object_id) {
    auto lastSize = result.size();
    auto blob = SerializeRootSig(properties, isRasterShader, append_object_id);
    vstd::push_back_all(
        result,
        (std::byte const *)blob->GetBufferPointer(),
        blob->GetBufferSize());
    return result.size() - lastSize;
}
ComPtr<ID3D12RootSignature> ShaderSerializer::DeSerializeRootSig(
    ID3D12Device *device,
    vstd::span<std::byte const> bytes) {
    ComPtr<ID3D12RootSignature> rootSig;
    ThrowIfFailed(device->CreateRootSignature(
        0,
        bytes.data(),
        bytes.size(),
        IID_PPV_ARGS(rootSig.GetAddressOf())));
    return rootSig;
}
vstd::vector<SavedArgument> ShaderSerializer::SerializeKernel(Function kernel) {
    LUISA_ASSUME(kernel.tag() != Function::Tag::CALLABLE);
    auto &&args = kernel.arguments();
    vstd::vector<SavedArgument> result;
    vstd::push_back_func(result, args.size(), [&](size_t i) {
        auto &&var = args[i];
        return SavedArgument(kernel, var);
    });
    return result;
}

vstd::vector<SavedArgument> ShaderSerializer::SerializeKernel(
    vstd::IRange<std::pair<Variable, Usage>> &arguments) {
    vstd::vector<SavedArgument> result;
    for (auto &&i : arguments) {
        result.emplace_back(i.second, i.first);
    }
    return result;
}
}// namespace lc::dx