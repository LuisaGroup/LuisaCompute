#include <Shader/ComputeShader.h>
#include <Shader/ShaderSerializer.h>
#include <Resource/BindlessArray.h>
#include <Resource/TopAccel.h>
#ifndef LUISA_ENABLE_XIR
#include "../../common/hlsl/hlsl_codegen.h"
#include "../../common/hlsl/shader_compiler.h"
#endif
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/host_profiler.h>
#include <luisa/vstl/md5.h>
#include "../../common/backend_print_code.h"
#include "../../common/env_flag.h"
#include "../../common/shader_artifact_manifest.h"
#include "../../common/profile_markers.h"
#ifdef LUISA_ENABLE_XIR
#include "../../common/shader_abi/type_md5.h"
#include <DXRuntime/Device.h>
#include <Resource/FeatureCheck.h>
#endif
namespace lc::dx {
#ifndef LUISA_ENABLE_XIR
class StringViewBinaryStream : public BinaryStream {

public:
    luisa::string_view strv;
    size_t _pos{};
    StringViewBinaryStream(luisa::string_view strv) : strv(strv) {}
    [[nodiscard]] size_t length() const noexcept override { return strv.size(); }
    [[nodiscard]] size_t pos() const noexcept override { return _pos; }
    void read(luisa::span<std::byte> dst) noexcept override {
        LUISA_DEBUG_ASSERT(dst.size() + _pos <= strv.size());
        std::memcpy(dst.data(), strv.data() + _pos, dst.size());
        _pos += dst.size();
    }
    ~StringViewBinaryStream() noexcept = default;
};
#endif// LUISA_ENABLE_XIR

luisa::unique_ptr<luisa::BinaryStream> read_binary_io(CacheType type, luisa::BinaryIO const *binIo, luisa::string_view name) {
    switch (type) {
        case CacheType::ByteCode:
            return binIo->read_shader_bytecode(name);
        case CacheType::Cache:
            return binIo->read_shader_cache(name);
        case CacheType::Internal: {
            if (auto cached = binIo->read_internal_shader(name)) {
                return cached;
            }
#ifndef LUISA_ENABLE_XIR
            auto internal_data = hlsl::CodegenUtility::ReadInternalHLSLFile(name);
            if (!internal_data.empty()) {
                return luisa::make_unique<StringViewBinaryStream>(internal_data);
            }
#endif
            // The native profile has no embedded HLSL source to fall back to: an
            // internal shader must exist as a prebuilt native artifact.
            return {};
        }
    }
    return luisa::unique_ptr<luisa::BinaryStream>{};
}
#ifdef LUISA_ENABLE_XIR
// ===========================================================================
// Native XIR -> DXIL compute shader
// ===========================================================================
namespace {

/// `SavedArgument` vector for a native compile.
///
/// The native compiler reports the exact `(Variable, Usage)` pair of every kernel
/// argument, so the runtime synchronization table is built from the compiler's own
/// ABI view instead of re-deriving it from the AST. When the compiler reports
/// nothing (a shader synthesized without an AST kernel, e.g. a hand-written XIR
/// module) the AST fallback keeps the runtime table well-formed.
[[nodiscard]] vstd::vector<SavedArgument> native_saved_arguments(
    Function kernel, lc::dxil::DxilResult const &result) {
    vstd::vector<SavedArgument> args;
    if (!result.argument_usages.empty()) {
        args.reserve(result.argument_usages.size());
        for (auto &&usage_and_var : result.argument_usages) {
            args.emplace_back(usage_and_var.second, usage_and_var.first);
        }
    } else if (kernel.builder() != nullptr) {
        args = ShaderSerializer::SerializeKernel(kernel);
    }
    if (result.validation_count != 0u) {
        auto first_unbound = kernel.bound_arguments().size();
        for (auto i = first_unbound; i < args.size(); ++i) {
            if (args[i].tag == Type::Tag::TEXTURE) {
                args[i].has_texture_base_level = true;
            }
        }
    }
    return args;
}

/// Persisted wave-size contract for one compile result. Codegen only emits
/// `WaveSize`/`WaveSizeRange` metadata on SM 6.6+, so `result.wave_size` is the
/// exact requirement the module depends on (`nullopt` = no requirement).
[[nodiscard]] NativeWaveSizeMetadata native_wave_size_metadata(
    luisa::optional<luisa::dxil::WaveSize> const &wave_size) noexcept {
    NativeWaveSizeMetadata metadata{};
    if (!wave_size.has_value()) { return metadata; }
    auto const &wave = *wave_size;
    // `WaveSize::is_valid` bounds every field to a power of two in [4, 128], so
    // the uint8_t fields can never truncate a valid requirement.
    if (!wave.is_valid() || wave.lane_count > 0xffu || wave.min_lanes > 0xffu ||
        wave.max_lanes > 0xffu || wave.preferred_lanes > 0xffu) {
        return metadata;
    }
    metadata.lane_count = static_cast<uint8_t>(wave.lane_count);
    metadata.min_lanes = static_cast<uint8_t>(wave.min_lanes);
    metadata.max_lanes = static_cast<uint8_t>(wave.max_lanes);
    metadata.preferred_lanes = static_cast<uint8_t>(wave.preferred_lanes);
    return metadata;
}

/// The target requirements recorded in the artifact for one compile result.
[[nodiscard]] NativeShaderArtifactMetadata native_artifact_metadata(
    lc::dxil::DxilResult const &result) noexcept {
    auto shader_model = result.shader_model;
    auto required_model = shader_model.is_valid() ?
                              shader_model_to_header_value(shader_model.major, shader_model.minor) :
                              shader_model_to_header_value(6u, 5u);
    return NativeShaderArtifactMetadata{
        .codegen_abi_version = result.codegen_abi_version,
        .required_shader_model = required_model,
        .required_target_features = static_cast<uint64_t>(result.required_target_features),
        .required_wave_size = native_wave_size_metadata(result.wave_size)};
}

/// Number of bindless descriptor tables the dispatch path has to push.
[[nodiscard]] uint native_bindless_table_count(lc::dxil::DxilResult const &result) noexcept {
    uint count = 0u;
    if (result.use_buffer_bindless) { count++; }
    if (result.use_tex2d_bindless) { count++; }
    if (result.use_tex3d_bindless) { count++; }
    return count;
}

}// namespace

ComputeShader *ComputeShader::load_preset_compute(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Device *device,
    vstd::span<Type const *const> types,
    vstd::string_view fileName) {
    auto pso_name = Shader::pso_name(device, fileName);
    bool old_deleted = false;
    // A preset is always bytecode: it was written by `save_native_dxil` (AOT) and
    // carries its own compile key, so no MD5 has to be supplied here. The argument
    // type identity still has to match, because the caller reconstructs the
    // argument list from its own types.
    auto result = ShaderSerializer::DeSerializeNative(
        fileName,
        pso_name,
        CacheType::ByteCode,
        device,
        *file_io,
        profiler,
        {},
        lc::shader_abi::get_type_md5(types),
        {},
        old_deleted);
    if (result && old_deleted) {
        result->_save_pso(result->pso(), pso_name, file_io, device);
    }
    return result;
}

void ComputeShader::record_native_dxil_manifest(
    Function kernel,
    lc::dxil::DxilResult const &result,
    luisa::string_view label,
    luisa::string_view shader_name,
    uint3 block_size,
    luisa::string_view stats_file_path,
    double compile_ms) noexcept {
    if (!luisa::compute::detail::shader_manifest_enabled() ||
        result.dxil_container.empty() || label.empty() ||
        kernel.builder() == nullptr) {
        return;
    }
    auto artifact_path = luisa::compute::detail::shader_manifest_write_bytes(
        luisa::format("{}.dxil", label),
        {reinterpret_cast<std::byte const *>(result.dxil_container.data()),
         luisa::size_bytes(result.dxil_container)});
    auto disassembly_path = result.disassembly.empty() ?
                                luisa::string{} :
                                luisa::compute::detail::shader_manifest_write_text(
                                    luisa::format("{}.dump.ll", label),
                                    {result.disassembly.data(), result.disassembly.size()});
    luisa::compute::detail::ShaderArtifactRecord record{};
    record.backend = "dx";
    record.ast_kernel_name = luisa::string{kernel.name()};
    record.kernel_hash = luisa::format("{:016x}", kernel.hash());
    record.shader_name = luisa::string{shader_name};
    record.symbol = luisa::string{label};
    record.block_size = block_size;
    record.codegen_route = "xir_dxil";
    record.artifact_path = artifact_path;
    record.artifact_format = "dxil";
    record.disassembly_path = disassembly_path;
    record.stats_path = luisa::string{stats_file_path};
    record.compile_ms = compile_ms;
    luisa::compute::detail::shader_manifest_append(record);
}

ComputeShader *ComputeShader::compile_native_dxil(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Device *device,
    Function kernel,
    vstd::function<lc::dxil::DxilResult()> const &codegen,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::vector<luisa::compute::Argument> &&bindings,
    uint3 blockSize,
    vstd::string_view fileName,
    CacheType cacheType,
    bool bypass_cache_read,
    luisa::string_view stats_file_path,
    luisa::string_view label_override) {
    const bool profile_compile = lc::dxil::is_compilation_profiling_enabled();
    auto label = [&]() -> luisa::string {
        if (!label_override.empty()) { return luisa::string{label_override}; }
        if (!fileName.empty()) { return luisa::string{fileName}; }
        if (kernel.builder() != nullptr && !kernel.name().empty()) { return luisa::string{kernel.name()}; }
        return luisa::format("kernel_{:016x}", kernel.hash());
    };
    const bool record_manifest =
        luisa::compute::detail::shader_manifest_enabled() &&
        kernel.builder() != nullptr;
    if (!fileName.empty() && !bypass_cache_read && !record_manifest) {
        auto _hp_cache = luisa::host_profiler::zone("luisa.dx.shader_cache");
        // Cached path: the artifact is validated against the device's shader model
        // and feature mask, so an artifact built for a newer target is rejected
        // here (and rebuilt) instead of being handed to `CreateComputePipelineState`.
        vstd::string pso_name = Shader::pso_name(device, fileName);
        bool old_deleted = false;
        Clock deserialize_clock;
        // The cache probe gets its own copy of the bindings: a miss has to build the
        // shader with the *original* list, and a moved-from vector would silently
        // disable the fast bind path of a freshly compiled shader.
        auto probe_bindings = bindings;
        auto cached = ShaderSerializer::DeSerializeNative(
            fileName,
            pso_name,
            cacheType,
            device,
            *file_io,
            profiler,
            checkMD5,
            {},
            std::move(probe_bindings),
            old_deleted);
        if (cached != nullptr) {
            if (profile_compile) {
                LUISA_INFO("DX native DXIL cache hit '{}' ({}): {:.3f} ms",
                           label(), fileName, deserialize_clock.toc());
            }
            auto label_text = label();
            cached->set_label(vstd::string_view{label_text.data(), label_text.size()});
            if (old_deleted) {
                cached->_save_pso(cached->pso(), pso_name, file_io, device);
            }
            return cached;
        }
    }
    // Miss (or uncached): run the native compiler exactly once.
    Clock codegen_clock;
    auto result = codegen();
    if (!result.succeeded()) {
        LUISA_ERROR("Native XIR-to-DXIL compilation failed:\n{}", result.format_diagnostics());
    }
    if (profile_compile) {
        LUISA_INFO("DX native XIR->DXIL '{}' ({} B): {:.3f} ms",
                   label(), result.dxil_container.size(), codegen_clock.toc());
    }
    // `LUISA_DUMP_DXIL` writes the raw container and its disassembly;
    // `LUISA_DUMP_SOURCE` is the backend-neutral dump-source switch and must
    // produce the same readable disassembly, otherwise it only fills
    // `DxilResult::disassembly` and leaves nothing on disk (the native profile
    // never generates HLSL). Keep the raw container opt-in to the DXIL-specific
    // flag so a source dump does not also copy multi-megabyte binaries.
    auto dump_dxil = lc::dxil::is_dxil_dump_enabled();
    auto dump_disassembly =
        dump_dxil || lc::dxil::is_source_dump_enabled();
    if (dump_disassembly && file_io != nullptr) {
        auto dump_stem = label();
        if (dump_dxil && !result.dxil_container.empty()) {
            auto raw_name = luisa::format("{}.dump.dxil", dump_stem);
            static_cast<void>(file_io->write_shader_cache(
                raw_name,
                {reinterpret_cast<std::byte const *>(result.dxil_container.data()),
                 luisa::size_bytes(result.dxil_container)}));
        }
        if (dump_disassembly && !result.disassembly.empty()) {
            auto ll_name = luisa::format("{}.dump.ll", dump_stem);
            static_cast<void>(file_io->write_shader_cache(
                ll_name,
                {reinterpret_cast<std::byte const *>(result.disassembly.data()),
                 result.disassembly.size()}));
            LUISA_INFO("DX native DXIL dump written: {} ({} B)", ll_name, result.disassembly.size());
        }
    }
    if (record_manifest) {
        auto manifest_label = label();
        record_native_dxil_manifest(
            kernel, result,
            manifest_label,
            luisa::string_view{fileName.data(), fileName.size()},
            blockSize, stats_file_path, codegen_clock.toc());
    }
    auto kernel_args = native_saved_arguments(kernel, result);
    auto bindless_count = native_bindless_table_count(result);
    auto validation_count = result.validation_count;
    auto metadata = native_artifact_metadata(result);

    // Root signature: serialized once, reused for the PSO and for the artifact.
    vstd::vector<std::byte> root_sig_bytes;
    if (!fileName.empty()) {
        // `SerializeNative` produces the artifact and hands back the exact
        auto _hp_cache = luisa::host_profiler::zone("luisa.dx.shader_cache");
        // root-signature bytes it embedded.
        auto serialized = ShaderSerializer::SerializeNative(
            metadata,
            result.properties,
            kernel_args,
            {reinterpret_cast<std::byte const *>(result.dxil_container.data()),
             luisa::size_bytes(result.dxil_container)},
            checkMD5.value_or(vstd::MD5{}),
            result.type_md5,
            bindless_count,
            validation_count,
            blockSize,
            result.printers,
            &root_sig_bytes);
        if (profile_compile) {
            auto label_text = label();
            LUISA_INFO("DX native DXIL artifact '{}': {} B (dxil {} B)",
                       label_text, serialized.size(), result.dxil_container.size());
        }
        auto bytes = luisa::span<std::byte const>{
            reinterpret_cast<std::byte const *>(serialized.data()),
            luisa::size_bytes(serialized)};
        switch (cacheType) {
            case CacheType::ByteCode:
                static_cast<void>(file_io->write_shader_bytecode(fileName, bytes));
                break;
            case CacheType::Cache:
                static_cast<void>(file_io->write_shader_cache(fileName, bytes));
                break;
            case CacheType::Internal:
                static_cast<void>(file_io->write_internal_shader(fileName, bytes));
                break;
        }
    } else {
        auto root_sig_blob = ShaderSerializer::SerializeRootSig(result.properties, false);
        root_sig_bytes.clear();
        vstd::push_back_all(
            root_sig_bytes,
            {reinterpret_cast<std::byte const *>(root_sig_blob->GetBufferPointer()),
             root_sig_blob->GetBufferSize()});
    }
    if (profiler) [[unlikely]] {
        profiler->before_compile_shader_cache(fileName, fileName);
    }
    Clock pso_clock;
    auto _hp_pipeline = luisa::host_profiler::zone("luisa.dx.pipeline_create");
    ComPtr<ID3D12RootSignature> root_sig;
    ThrowIfFailed(device->device->CreateRootSignature(
        0,
        root_sig_bytes.data(),
        root_sig_bytes.size(),
        IID_PPV_ARGS(root_sig.GetAddressOf())));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
    pso_desc.NodeMask = 0;
    pso_desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    if (device->feature_check.cluster_acceleration_structure_supported() &&
        device->raytracing2) {
        pso_desc.Flags |= D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS;
    }
    pso_desc.pRootSignature = root_sig.Get();
    pso_desc.CS.pShaderBytecode = result.dxil_container.data();
    pso_desc.CS.BytecodeLength = luisa::size_bytes(result.dxil_container);
    ComPtr<ID3D12PipelineState> pso;
    ThrowIfFailed(device->device->CreateComputePipelineState(
        &pso_desc, IID_PPV_ARGS(pso.GetAddressOf())));
    if (profiler) [[unlikely]] {
        profiler->after_compile_shader_cache(fileName, fileName);
    }
    if (profile_compile) {
        LUISA_INFO("DX native CreateComputePipelineState '{}' (dxil={} B): {:.3f} ms",
                   label(), result.dxil_container.size(), pso_clock.toc());
    }
    auto cs = new ComputeShader(
        blockSize,
        device,
        std::move(result.properties),
        std::move(kernel_args),
        std::move(bindings),
        std::move(result.printers),
        std::move(root_sig),
        std::move(pso),
        validation_count);
    cs->_bindless_count = bindless_count;
    {
        auto label_text = label();
        cs->set_label(vstd::string_view{label_text.data(), label_text.size()});
    }
    if (!fileName.empty()) {
        vstd::string pso_name = Shader::pso_name(device, fileName);
        cs->_save_pso(cs->pso(), pso_name, file_io, device);
    }
    return cs;
}

bool ComputeShader::save_native_dxil(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Function kernel,
    lc::dxil::DxilResult const &result,
    vstd::MD5 const &checkMD5,
    vstd::string_view fileName) {
    if (!result.succeeded()) {
        LUISA_WARNING("Native XIR-to-DXIL compilation for '{}' failed; no artifact written.\n{}",
                      fileName, result.format_diagnostics());
        return false;
    }
    // An existing artifact with the same compile key is already correct: the key
    // covers the kernel, the target policy and every option that changes the
    // emitted module, so re-writing it would only touch the filesystem.
    if (ShaderSerializer::CheckNativeMD5(fileName, checkMD5, *file_io)) {
        LUISA_VERBOSE("Native DXIL artifact '{}' is up to date; skipping the write.", fileName);
        return true;
    }
    if (profiler) [[unlikely]] {
        profiler->before_compile_shader_bytecode(fileName);
    }
    auto kernel_args = native_saved_arguments(kernel, result);
    auto metadata = native_artifact_metadata(result);
    auto serialized = ShaderSerializer::SerializeNative(
        metadata,
        result.properties,
        kernel_args,
        {reinterpret_cast<std::byte const *>(result.dxil_container.data()),
         luisa::size_bytes(result.dxil_container)},
        checkMD5,
        result.type_md5,
        native_bindless_table_count(result),
        result.validation_count,
        result.block_size,
        result.printers);
    static_cast<void>(file_io->write_shader_bytecode(
        fileName,
        {reinterpret_cast<std::byte const *>(serialized.data()), luisa::size_bytes(serialized)}));
    if (profiler) [[unlikely]] {
        profiler->after_compile_shader_bytecode(fileName);
    }
    LUISA_VERBOSE("Wrote native DXIL artifact '{}' ({} B, dxil {} B).",
                  fileName, serialized.size(), result.dxil_container.size());
    return true;
}
#else// LUISA_ENABLE_XIR
ComputeShader *ComputeShader::load_preset_compute(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Device *device,
    vstd::span<Type const *const> types,
    vstd::string_view fileName) {
    auto pso_name = Shader::pso_name(device, fileName);
    bool old_deleted = false;
    auto result = ShaderSerializer::DeSerialize(
        fileName,
        pso_name,
        CacheType::ByteCode,
        device,
        *file_io,
        profiler,
        {},
        hlsl::CodegenUtility::GetTypeMD5(types),
        {},
        old_deleted);
    //Cached

    if (result) {
        if (old_deleted) {
            result->_save_pso(result->pso(), pso_name, file_io, device);
        }
    }
    return result;
}
ComputeShader *ComputeShader::_compile_compute_impl(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Device *device,
    Function kernel,
    vstd::function<hlsl::CodegenResult()> const &codegen,
    vstd::function<uint(hlsl::CodegenResult const &)> const &choose_shader_model,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::vector<luisa::compute::Argument> &&bindings,
    uint3 blockSize,
    vstd::string_view fileName,
    CacheType cacheType,
    bool enableUnsafeMath,
    bool debug,
    vstd::optional<uint> explicit_validation_count) {
    const bool profile_compile =
        luisa::compute::detail::env_flag("LUISA_DX_PROFILE_COMPILATION");
    auto compile_new_compute = [&](bool WriteCache, vstd::string_view pso_name) {
        auto str = codegen();
        const uint shader_model = choose_shader_model(str);
        const uint effective_validation_count =
            explicit_validation_count.value_or(str.validation_count);
        vstd::MD5 md5;
        if (WriteCache) {
            if (checkMD5) {
                md5 = *checkMD5;
            } else {
                md5 = vstd::MD5({reinterpret_cast<uint8_t const *>(str.result.data() + str.immutableHeaderSize), str.result.size() - str.immutableHeaderSize});
            }
        }

        if (luisa::compute::backend_print_code_enabled()) {
            auto dump_name = [&]() -> luisa::string {
                if (!fileName.empty()) return luisa::string{fileName.data(), fileName.size()};
                if (!kernel.name().empty()) return luisa::string{kernel.name()};
                return luisa::format("{:x}", kernel.hash());
            }();
            auto dump_file_name = luisa::format("hlsl_output_{}.hlsl", dump_name);
            if (auto f = fopen(dump_file_name.c_str(), "wb")) {
                fwrite(str.result.data(), str.result.size(), 1, f);
                fclose(f);
            }
        }
        if (profiler) [[unlikely]] {
            profiler->before_compile_shader_bytecode(fileName);
        }
        Clock phase_clock;
        auto comp_result = Device::compiler()->compile_compute(
            str.result.view(),
            true,
            shader_model,
            enableUnsafeMath,
            false, debug);
        if (profile_compile) {
            auto label = (kernel.builder() != nullptr && !kernel.name().empty()) ?
                             luisa::string{kernel.name()} :
                             luisa::string{fileName};
            LUISA_INFO("DX DXC compile '{}' (sm={}, hlsl={} B): {:.3f} ms",
                       label, shader_model, str.result.size(), phase_clock.toc());
        }
        if (profiler) [[unlikely]] {
            profiler->after_compile_shader_bytecode(fileName);
        }
        return comp_result.multi_visit_or(
            vstd::UndefEval<ComputeShader *>{},
            [&](hlsl::ComUniquePtr<IDxcBlob> &buffer) {
                uint bdls_buffer_count = 0;
                if (str.useBufferBindless) bdls_buffer_count++;
                if (str.useTex2DBindless) bdls_buffer_count++;
                if (str.useTex3DBindless) bdls_buffer_count++;
                auto kernel_args = [&] {
                    if (kernel.builder() == nullptr) {
                        return vstd::vector<SavedArgument>();
                    } else {
                        return ShaderSerializer::SerializeKernel(kernel);
                    }
                }();
                if (WriteCache) {
                    auto ser_data = ShaderSerializer::Serialize(
                        str.properties,
                        kernel_args,
                        {reinterpret_cast<std::byte const *>(buffer->GetBufferPointer()),
                         buffer->GetBufferSize()},
                        md5,
                        str.typeMD5,
                        bdls_buffer_count,
                        str.validation_count,
                        blockSize,
                        str.printers);
                    write_binary_io(cacheType, file_io, fileName, {reinterpret_cast<std::byte const *>(ser_data.data()), luisa::size_bytes(ser_data)});
                }
                phase_clock.tic();
                auto cs = new ComputeShader(
                    blockSize,
                    std::move(str.properties),
                    std::move(kernel_args),
                    {reinterpret_cast<std::byte const *>(buffer->GetBufferPointer()),
                     buffer->GetBufferSize()},
                    std::move(bindings),
                    std::move(str.printers),
                    effective_validation_count,
                    device);
                if (profile_compile) {
                    auto label = (kernel.builder() != nullptr && !kernel.name().empty()) ?
                                     luisa::string{kernel.name()} :
                                     luisa::string{fileName};
                    LUISA_INFO("DX CreateComputePipelineState '{}' (dxil={} B): {:.3f} ms",
                               label, buffer->GetBufferSize(), phase_clock.toc());
                }
                cs->_bindless_count = bdls_buffer_count;
                {
                    auto label = kernel.name().empty() ?
                                     luisa::format("kernel_{:016x}", kernel.hash()) :
                                     luisa::string{kernel.name()};
                    cs->set_label(vstd::string_view{label.data(), label.size()});
                }
                if (WriteCache) {
                    cs->_save_pso(cs->pso(), pso_name, file_io, device);
                }
                return cs;
            },
            [](auto &&err) {
                LUISA_ERROR("Compile Error: {}", err);
                return nullptr;
            });
    };
    if (!fileName.empty()) {
        vstd::string pso_name = Shader::pso_name(device, fileName);
        bool old_deleted = false;
        Clock deser_clock;
        //Cached
        auto result = ShaderSerializer::DeSerialize(
            fileName,
            pso_name,
            cacheType,
            device,
            *file_io,
            profiler,
            checkMD5,
            {},
            std::move(bindings),
            old_deleted);
        if (result) {
            if (profile_compile) {
                auto label = (kernel.builder() != nullptr && !kernel.name().empty()) ?
                                 luisa::string{kernel.name()} :
                                 luisa::string{fileName};
                LUISA_INFO("DX cache hit '{}' ({}): {:.3f} ms",
                           label, fileName, deser_clock.toc());
            }
            if (old_deleted) {
                result->_save_pso(result->pso(), pso_name, file_io, device);
            }
            return result;
        }
        if (cacheType == CacheType::Internal) [[unlikely]] {
            LUISA_VERBOSE("Cached internal DXIL {} is missing or outdated; recompiling.", fileName);
            result = compile_new_compute(true, pso_name);
#ifndef NDEBUG
// TODO save
#endif
            return result;
        }

        return compile_new_compute(true, pso_name);
    } else {
        return compile_new_compute(false, {});
    }
}

ComputeShader *ComputeShader::compile_compute(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Device *device,
    Function kernel,
    vstd::function<hlsl::CodegenResult()> const &codegen,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::vector<luisa::compute::Argument> &&bindings,
    uint3 blockSize,
    uint shaderModel,
    vstd::string_view fileName,
    CacheType cacheType,
    bool enableUnsafeMath,
    bool debug,
    uint validation_count) {
    return _compile_compute_impl(
        file_io,
        profiler,
        device,
        kernel,
        codegen,
        [shaderModel](hlsl::CodegenResult const &) { return shaderModel; },
        checkMD5,
        std::move(bindings),
        blockSize,
        fileName,
        cacheType,
        enableUnsafeMath,
        debug,
        validation_count);
}
ComputeShader *ComputeShader::compile_compute(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Device *device,
    Function kernel,
    vstd::function<hlsl::CodegenResult()> const &codegen,
    vstd::function<uint(hlsl::CodegenResult const &)> const &choose_shader_model,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::vector<luisa::compute::Argument> &&bindings,
    uint3 blockSize,
    vstd::string_view fileName,
    CacheType cacheType,
    bool enableUnsafeMath,
    bool debug) {
    return _compile_compute_impl(
        file_io,
        profiler,
        device,
        kernel,
        codegen,
        choose_shader_model,
        checkMD5,
        std::move(bindings),
        blockSize,
        fileName,
        cacheType,
        enableUnsafeMath,
        debug,
        {});
}
bool ComputeShader::save_compute(
    BinaryIO const *file_io,
    luisa::compute::Profiler *profiler,
    Function kernel,
    hlsl::CodegenResult &str,
    uint3 blockSize,
    uint shaderModel,
    vstd::string_view fileName,
    bool enableUnsafeMath,
    bool debug) {
    vstd::MD5 md5({reinterpret_cast<uint8_t const *>(str.result.data() + str.immutableHeaderSize), str.result.size() - str.immutableHeaderSize});
    if (luisa::compute::backend_print_code_enabled()) {
        auto dump_name = [&]() -> luisa::string {
            if (!fileName.empty()) return luisa::string{fileName.data(), fileName.size()};
            if (!kernel.name().empty()) return luisa::string{kernel.name()};
            return luisa::format("{:x}", kernel.hash());
        }();
        auto dump_file_name = luisa::format("hlsl_output_{}.hlsl", dump_name);
        auto f = fopen(dump_file_name.c_str(), "wb");
        if (f) {
            fwrite(str.result.data(), str.result.size(), 1, f);
            fclose(f);
        }
    }
    if (profiler) [[unlikely]] {
        profiler->before_load_shader_bytecode(fileName);
    }
    if (ShaderSerializer::CheckMD5(fileName, md5, *file_io)) {
        LUISA_VERBOSE("Shader '{}' bytecode cache hit (MD5 match), skipping DXC recompile.", fileName);
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(fileName, true);
        }
        return true;
    } else {
        if (profiler) [[unlikely]] {
            profiler->after_load_shader_bytecode(fileName, false);
        }
    }
    auto compiler = Device::compiler();
    if (compiler) {
        if (profiler) [[unlikely]] {
            profiler->before_compile_shader_bytecode(fileName);
        }
        auto comp_result = compiler->compile_compute(
            str.result.view(),
            true,
            shaderModel,
            enableUnsafeMath,
            false, debug);
        if (profiler) [[unlikely]] {
            profiler->after_compile_shader_bytecode(fileName);
        }
        if (comp_result.is_type_of<vstd::string>()) {
            LUISA_WARNING("DXC compute-shader compile error for '{}': {}",
                           fileName, comp_result.get<1>());
            return false;
        }
        auto &buffer = comp_result.get<0>();
        auto kernel_args = ShaderSerializer::SerializeKernel(kernel);
        uint bdls_buffer_count = 0;
        if (str.useBufferBindless) bdls_buffer_count++;
        if (str.useTex2DBindless) bdls_buffer_count++;
        if (str.useTex3DBindless) bdls_buffer_count++;
        auto ser_data = ShaderSerializer::Serialize(
            str.properties,
            kernel_args,
            {reinterpret_cast<std::byte const *>(buffer->GetBufferPointer()),
             buffer->GetBufferSize()},
            md5,
            str.typeMD5,
            bdls_buffer_count,
            str.validation_count,
            blockSize,
            str.printers);
        static_cast<void>(file_io->write_shader_bytecode(fileName, {reinterpret_cast<std::byte const *>(ser_data.data()), luisa::size_bytes(ser_data)}));
    } else {
        // write HLSL code if compiler not initialized
        static_cast<void>(file_io->write_shader_bytecode(fileName, {reinterpret_cast<std::byte const *>(str.result.data()), str.result.size()}));
    }
    return true;
}
#endif// LUISA_ENABLE_XIR

ID3D12CommandSignature *ComputeShader::cmd_sig() const {
    std::lock_guard lck(_cmd_sig_mtx);
    if (_cmd_sig) return _cmd_sig.Get();
    D3D12_COMMAND_SIGNATURE_DESC desc{};
    D3D12_INDIRECT_ARGUMENT_DESC ind_desc[2];
    std::memset(ind_desc, 0, vstd::array_byte_size(ind_desc));
    ind_desc[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
    auto &c = ind_desc[0].Constant;
    c.RootParameterIndex = 0;
    c.DestOffsetIn32BitValues = 0;
    c.Num32BitValuesToSet = 4;
    ind_desc[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    desc.ByteStride = kDispatchIndirectStride;
    desc.NumArgumentDescs = 2;
    desc.pArgumentDescs = ind_desc;
    ThrowIfFailed(_device->device->CreateCommandSignature(&desc, root_sig(), IID_PPV_ARGS(&_cmd_sig)));
    return _cmd_sig.Get();
}

ComputeShader::ComputeShader(
    uint3 blockSize,
    vstd::vector<shader_abi::Property> &&prop,
    vstd::vector<SavedArgument> &&args,
    vstd::span<std::byte const> binData,
    vstd::vector<luisa::compute::Argument> &&bindings,
    vstd::vector<std::pair<vstd::string, Type const *>> &&printers,
    uint validation_count,
    Device *device)
    : Shader(std::move(prop), std::move(args), device->device, std::move(printers), validation_count, false),
      _arg_bindings(std::move(bindings)),
      _device(device),
      _block_size(blockSize) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc = {};
    psoDesc.pRootSignature = root_sig();
    psoDesc.CS.pShaderBytecode = binData.data();
    psoDesc.CS.BytecodeLength = binData.size();
    psoDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    if (device->feature_check.cluster_acceleration_structure_supported() &&
        device->raytracing2) {
        psoDesc.Flags |= D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS;
    }
    ThrowIfFailed(device->device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(_pso.GetAddressOf())));
    _init_captured_preprocess();
}
ComputeShader::ComputeShader(
    uint3 blockSize,
    Device *device,
    vstd::vector<shader_abi::Property> &&prop,
    vstd::vector<SavedArgument> &&args,
    vstd::vector<luisa::compute::Argument> &&bindings,
    vstd::vector<std::pair<vstd::string, Type const *>> &&printers,
    ComPtr<ID3D12RootSignature> &&root_sig,
    ComPtr<ID3D12PipelineState> &&pso,
    uint validation_count)
    : Shader(std::move(prop), std::move(args), std::move(root_sig), std::move(printers), validation_count),
      _arg_bindings(std::move(bindings)),
      _device(device),
      _block_size(blockSize) {
    this->_pso = std::move(pso);
    _init_captured_preprocess();
}

void ComputeShader::_init_captured_preprocess() {
    for (auto const &arg : _arg_bindings) {
        if (arg.tag == luisa::compute::Argument::Tag::UNIFORM) {
            _captured_has_uniforms = true;
            break;
        }
    }
    if (_arg_bindings.empty() || _captured_has_uniforms ||
        _arg_bindings.size() > _kernel_arguments.size()) {
        return;
    }
    bool can_fast = true;
    for (size_t i = 0u; i < _arg_bindings.size() && can_fast; ++i) {
        auto const &arg = _arg_bindings[i];
        auto const &saved = _kernel_arguments[i];
        bool const is_write =
            (static_cast<uint>(saved.var_usage) &
             static_cast<uint>(luisa::compute::Usage::WRITE)) != 0u;
        switch (arg.tag) {
            case luisa::compute::Argument::Tag::BUFFER: {
                if (arg.buffer.handle == 0u) {
                    can_fast = false;
                    break;
                }
                auto const *res =
                    reinterpret_cast<Buffer const *>(arg.buffer.handle);
                auto const tag = res->get_tag();
                if (tag != Resource::Tag::DefaultBuffer &&
                    tag != Resource::Tag::SparseBuffer &&
                    tag != Resource::Tag::ExternalBuffer) {
                    can_fast = false;
                    break;
                }
                BufferView bv{res, arg.buffer.offset, arg.buffer.size};
                if (is_write) {
                    _captured_writable_buffers.emplace_back(bv);
                } else {
                    _captured_readonly_buffers.emplace_back(bv);
                }
            } break;
            case luisa::compute::Argument::Tag::BINDLESS_ARRAY: {
                if (arg.bindless_array.handle == 0u) {
                    can_fast = false;
                    break;
                }
                _captured_bindless.emplace_back(
                    reinterpret_cast<BindlessArray *>(arg.bindless_array.handle));
            } break;
            case luisa::compute::Argument::Tag::ACCEL: {
                if (arg.accel.handle == 0u) {
                    can_fast = false;
                    break;
                }
                _captured_accels.emplace_back(arg.accel.handle, is_write);
            } break;
            default:
                can_fast = false;
                break;
        }
    }
    if (can_fast) {
        _captured_can_fast_preprocess = true;
        _captured_bind_props.clear();
        _captured_accel_inst_patches.clear();
        _captured_prop_is_dynamic.clear();
        for (size_t i = 0u; i < _arg_bindings.size(); ++i) {
            auto const &arg = _arg_bindings[i];
            auto const &saved = _kernel_arguments[i];
            bool const is_write =
                (static_cast<uint>(saved.var_usage) &
                 static_cast<uint>(luisa::compute::Usage::WRITE)) != 0u;
            switch (arg.tag) {
                case luisa::compute::Argument::Tag::BUFFER: {
                    auto const *res =
                        reinterpret_cast<Buffer const *>(arg.buffer.handle);
                    const uint64 byte_size = arg.buffer.size > 0u ?
                                                 arg.buffer.size :
                                                 (res->GetByteSize() - arg.buffer.offset);
                    _captured_bind_props.emplace_back(
                        BufferView(res, arg.buffer.offset, byte_size));
                    _captured_prop_is_dynamic.emplace_back(0u);
                } break;
                case luisa::compute::Argument::Tag::BINDLESS_ARRAY: {
                    auto const *arr =
                        reinterpret_cast<BindlessArray const *>(arg.bindless_array.handle);
                    _captured_bind_props.emplace_back(
                        BufferView(arr->BindlessBuffer(), 0));
                    _captured_prop_is_dynamic.emplace_back(0u);
                } break;
                case luisa::compute::Argument::Tag::ACCEL: {
                    auto const *accel =
                        reinterpret_cast<TopAccel const *>(arg.accel.handle);
                    if (!is_write) {
                        _captured_bind_props.emplace_back(accel);
                        _captured_prop_is_dynamic.emplace_back(1u);
                    }
                    _captured_accel_inst_patches.emplace_back(CapturedAccelInstPatch{
                        .prop_offset = static_cast<uint32_t>(_captured_bind_props.size()),
                        .accel = accel});
                    auto const *inst_buf = accel->GetInstBuffer();
                    _captured_bind_props.emplace_back(
                        inst_buf != nullptr ? BufferView(inst_buf) : BufferView(nullptr, 0u, 0u));
                    _captured_prop_is_dynamic.emplace_back(1u);
                } break;
                default:
                    break;
            }
        }
        _captured_can_fast_bind = true;
    } else {
        _captured_readonly_buffers.clear();
        _captured_writable_buffers.clear();
        _captured_bindless.clear();
        _captured_accels.clear();
        _captured_bind_props.clear();
        _captured_accel_inst_patches.clear();
        _captured_prop_is_dynamic.clear();
        _captured_can_fast_bind = false;
    }
}

ComputeShader::~ComputeShader() {
}
void ComputeShader::set_label(vstd::string_view label) {
    _label = vstd::string{label};
    if (this->_pso && !_label.empty() &&
        luisa::compute::detail::profile_markers_enabled()) {
        // Labels are produced from ASCII kernel/file names; widen byte-for-byte.
        vstd::vector<wchar_t> wide;
        luisa::enlarge_by(wide, _label.size() + 1u);
        for (auto i = 0u; i < _label.size(); ++i) {
            wide[i] = static_cast<wchar_t>(static_cast<unsigned char>(_label[i]));
        }
        wide[_label.size()] = 0;
        this->_pso->SetName(wide.data());
    }
}
}// namespace lc::dx
