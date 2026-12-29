#include <Shader/BuiltinKernel.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/logging.h>
#ifdef LUISA_ENABLE_XIR
#include <DXRuntime/Device.h>
#include <Shader/ShaderSerializer.h>
#include "../../common/shader_abi/type_md5.h"
#include <dxil_codegen/builtins.h>
#include <dxil_codegen/target.h>
#else
#include "../common/hlsl/hlsl_codegen.h"
#endif

namespace lc::dx {

#ifdef LUISA_ENABLE_XIR
// ---------------------------------------------------------------------------
// Native XIR -> DXIL profile
//
// Every builtin in this module is produced by the native DXIL codegen
// (`lc::dxil::build_native_builtin_*`), stored as a v9 `XIR_DXIL` internal
// artifact and instantiated through the native container path: no HLSL source, no
// HLSL-derived `.bytes` file and no external DXC compiler or validator is read,
// linked or invoked (plan 08 §1/§6).
//
// BC6H/BC7 texture compression is *not* one of those builtins: it is implemented
// directly by the native XIR -> DXIL compute kernels of `DxTexCompressExt`
// (`DXApi/dx_tex_compress_native.cpp`), which compile through `Device::compile`
// with the ordinary native path. The legacy seven-pass HLSL BC builtin slots
// (`bc6_encode_block`, `bc6_trymode_g10cs`, ... `bc7_encode_block`) therefore have
// no native producer and return `nullptr`: `Device::LazyLoadShader::check()` reads
// a `nullptr` as "not available", so nothing can dispatch them, and no feature
// depends on them any more.
// ---------------------------------------------------------------------------
namespace {

// Deterministic native cache identity of one internal builtin: the semantic
// builtin ID, the codegen ABI version and the exact target policy. No source text,
// DXC version or include hash participates (plan 08 §7).
[[nodiscard]] vstd::MD5 native_builtin_cache_md5(luisa::string_view builtin_id,
                                                 const lc::dxil::DxilTarget &target) noexcept {
    using namespace std::string_view_literals;
    uint64_t data[] = {
        luisa::hash_value("luisa-dx-native-builtin"sv),
        luisa::hash_value(builtin_id),
        static_cast<uint64_t>(lc::dxil::kDxilCodegenAbiVersion),
        static_cast<uint64_t>(target.max_shader_model.major) |
            (static_cast<uint64_t>(target.max_shader_model.minor) << 8u),
        target.compute_cache_policy_hash(luisa::compute::ShaderOption{},
                                         luisa::dxil::OptLevel::O3),
    };
    return vstd::MD5{vstd::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(data), sizeof(data)}};
}

// Wraps a produced native builtin artifact into the compiler result the native
// container path consumes.
[[nodiscard]] lc::dxil::DxilResult to_dxil_result(lc::dxil::DxilBuiltinArtifact &&artifact,
                                                  const lc::dxil::DxilTarget &target) noexcept {
    lc::dxil::DxilResult result;
    result.codegen_abi_version = artifact.codegen_abi_version;
    result.shader_model = artifact.required_shader_model;
    // The builtin builder hands `target.default_wave_size` directly to
    // `set_compute_props`, which turns it into `WaveSize` metadata on SM 6.6+.
    // Persist the same requirement in the artifact so D-X4 load-time validation
    // can reconcile it with the device.
    result.wave_size = target.max_shader_model.at_least(6u, 6u) ?
                           target.default_wave_size :
                           luisa::nullopt;
    result.required_target_features = artifact.required_target_features;
    if (result.wave_size.has_value() &&
        target.max_shader_model.at_least(6u, 6u)) {
        result.required_target_features |= lc::dxil::DxilTargetFeatureMask::WaveSizeControl;
    }
    result.block_size = artifact.block_size;
    result.validation_count = 0u;
    result.type_md5 = lc::shader_abi::get_type_md5(vstd::span<Type const *const>{});
    result.properties = std::move(artifact.properties);
    result.dxil_container = std::move(artifact.dxil_bytes);
    result.diagnostics.reserve(artifact.diagnostics.size());
    for (auto &&diagnostic : artifact.diagnostics) {
        result.diagnostics.emplace_back(std::move(diagnostic));
    }
    return result;
}

// Loads one internal builtin through the native XIR -> DXIL producer. The
// identity, the cache file name and the block size are all the caller supplies,
// so `bindless_upload`, `accel_process` and `cluster_build_info` share byte for
// byte identical caching, error reporting and native container plumbing (plans
// 05 §7 and 08 §6).
//
// `builtin_id`/`cache_name` must outlive the call: every caller passes a string
// literal.
template<typename BuiltinFn>
[[nodiscard]] ComputeShader *load_native_builtin(Device *device,
                                                 luisa::string_view builtin_id,
                                                 luisa::string_view cache_name,
                                                 luisa::uint3 block_size,
                                                 BuiltinFn &&builder_fn) {
    // The exact target snapshot of this device (the same one user compute uses).
    auto target = detail::native_dxil_target(device);
    auto cache_md5 = native_builtin_cache_md5(builtin_id, target);
    auto codegen = [target, builtin_id,
                    builder_fn = std::forward<BuiltinFn>(builder_fn)]() noexcept
        -> lc::dxil::DxilResult {
        auto artifact = builder_fn(target);
        auto errors = luisa::string{};
        for (auto &&diagnostic : artifact.diagnostics) {
            if (diagnostic.severity == lc::dxil::DxilDiagnosticSeverity::Error) {
                errors += luisa::format("[{}] {}\n", diagnostic.stage, diagnostic.message);
            }
        }
        if (!errors.empty()) {
            LUISA_WARNING("Native DXIL builtin '{}' failed:\n{}", builtin_id, errors);
        }
        return to_dxil_result(std::move(artifact), target);
    };
    // The compile-probe hit path, the artifact write and the root
    // signature/PSO creation are all owned by the native container path.
    return ComputeShader::compile_native_dxil(
        device->file_io,
        device->profiler,
        device,
        luisa::compute::Function{},
        codegen,
        cache_md5,
        {},
        block_size,
        cache_name,
        CacheType::Internal);
}

}// namespace

ComputeShader *BuiltinKernel::load_bindless_set_kernel(Device *device) {
    return load_native_builtin(
        device, "bindless_upload"sv, "load_bdls.dxil"sv, luisa::uint3(256u, 1u, 1u),
        [](const lc::dxil::DxilTarget &target) noexcept {
            return lc::dxil::build_native_builtin_bindless_upload(target);
        });
}

ComputeShader *BuiltinKernel::load_accel_set_kernel(Device *device) {
    return load_native_builtin(
        device, "accel_process"sv, "set_accel4.dxil"sv, luisa::uint3(256u, 1u, 1u),
        [](const lc::dxil::DxilTarget &target) noexcept {
            return lc::dxil::build_native_builtin_accel_process(target);
        });
}

ComputeShader *BuiltinKernel::load_cluster_build_info_kernel(Device *device) {
    return load_native_builtin(
        device, "cluster_build_info"sv, "cluster_build_info.dxil"sv,
        luisa::uint3(256u, 1u, 1u),
        [](const lc::dxil::DxilTarget &target) noexcept {
            return lc::dxil::build_native_builtin_cluster_build_info(target);
        });
}

ComputeShader *BuiltinKernel::load_bc6_try_mode_g10cs_kernel(Device *) {
    // No native producer: BC6H compression is a `DxTexCompressExt` kernel, not a
    // builtin (see the module comment above).
    return nullptr;
}

ComputeShader *BuiltinKernel::load_bc6_try_mode_le10cs_kernel(Device *) {
    return nullptr;
}

ComputeShader *BuiltinKernel::load_bc6_encode_block_cs_kernel(Device *) {
    return nullptr;
}

ComputeShader *BuiltinKernel::load_bc7_try_mode_456cs_kernel(Device *) {
    return nullptr;
}

ComputeShader *BuiltinKernel::load_bc7_try_mode_137cs_kernel(Device *) {
    return nullptr;
}

ComputeShader *BuiltinKernel::load_bc7_try_mode_02cs_kernel(Device *) {
    return nullptr;
}

ComputeShader *BuiltinKernel::load_bc7_encode_block_cs_kernel(Device *) {
    return nullptr;
}

#else// LUISA_ENABLE_XIR

ComputeShader *BuiltinKernel::load_accel_set_kernel(Device *device) {
    auto func = [&] {
        hlsl::CodegenResult code;
        code.useBufferBindless = false;
        code.useTex2DBindless = false;
        code.useTex3DBindless = false;
        code.result << hlsl::CodegenUtility::ReadInternalHLSLFile("accel_process.bytes");
        code.properties.resize(3);
        auto &global = code.properties[0];
        global.array_size = 1;
        global.register_index = 0;
        global.space_index = 0;
        global.type = shader_abi::ShaderVariableType::ConstantBuffer;
        auto &set_buffer = code.properties[1];
        set_buffer.array_size = 1;
        set_buffer.register_index = 0;
        set_buffer.space_index = 0;
        set_buffer.type = shader_abi::ShaderVariableType::StructuredBuffer;
        auto &inst_buffer = code.properties[2];
        inst_buffer.array_size = 1;
        inst_buffer.register_index = 0;
        inst_buffer.space_index = 0;
        inst_buffer.type = shader_abi::ShaderVariableType::RWStructuredBuffer;
        return code;
    };
    return ComputeShader::compile_compute(
        device->file_io,
        device->profiler,
        device,
        {},
        func,
        vstd::optional<vstd::MD5>{},
        vstd::vector<luisa::compute::Argument>{},
        uint3(256, 1, 1),
        62,
        "set_accel4.dxil"sv,
        CacheType::Internal, true, false,
        0);
}

ComputeShader *BuiltinKernel::load_cluster_build_info_kernel(Device *device) {
    auto func = [&] {
        hlsl::CodegenResult code;
        code.useBufferBindless = false;
        code.useTex2DBindless = false;
        code.useTex3DBindless = false;
        code.result << hlsl::CodegenUtility::ReadInternalHLSLFile("cluster_build_info.bytes");
        code.properties.resize(10);
        auto set_property = [](shader_abi::Property &property,
                               shader_abi::ShaderVariableType type,
                               uint register_index) {
            property.array_size = 1;
            property.register_index = register_index;
            property.space_index = 0;
            property.type = type;
        };
        set_property(code.properties[0], shader_abi::ShaderVariableType::ConstantBuffer, 0);
        set_property(code.properties[1], shader_abi::ShaderVariableType::StructuredBuffer, 0);
        for (auto i = 0u; i < 8u; ++i) {
            set_property(code.properties[i + 2u],
                         shader_abi::ShaderVariableType::RWStructuredBuffer, i);
        }
        return code;
    };
    return ComputeShader::compile_compute(
        device->file_io,
        device->profiler,
        device,
        {},
        func,
        vstd::optional<vstd::MD5>{},
        vstd::vector<luisa::compute::Argument>{},
        uint3(256, 1, 1),
        62,
        "cluster_build_info.dxil"sv,
        CacheType::Internal, true, false,
        0);
}

ComputeShader *BuiltinKernel::load_bindless_set_kernel(Device *device) {
    auto func = [&] {
        hlsl::CodegenResult code;
        code.useBufferBindless = false;
        code.useTex2DBindless = false;
        code.useTex3DBindless = false;
        code.result << hlsl::CodegenUtility::ReadInternalHLSLFile("bindless_upload.bytes");
        code.properties.resize(3);
        auto &global = code.properties[0];
        global.array_size = 1;
        global.register_index = 0;
        global.space_index = 0;
        global.type = shader_abi::ShaderVariableType::ConstantBuffer;
        auto &set_buffer = code.properties[1];
        set_buffer.array_size = 1;
        set_buffer.register_index = 0;
        set_buffer.space_index = 0;
        set_buffer.type = shader_abi::ShaderVariableType::StructuredBuffer;
        auto &inst_buffer = code.properties[2];
        inst_buffer.array_size = 1;
        inst_buffer.register_index = 0;
        inst_buffer.space_index = 0;
        inst_buffer.type = shader_abi::ShaderVariableType::RWStructuredBuffer;
        return code;
    };
    return ComputeShader::compile_compute(
        device->file_io,
        device->profiler,
        device,
        {},
        func,
        vstd::optional<vstd::MD5>{},
        vstd::vector<luisa::compute::Argument>{},
        uint3(256, 1, 1),
        62,
        "load_bdls.dxil"sv,
        CacheType::Internal, true, false,
        0);
}

namespace detail {
static ComputeShader *_load_bc_kernel(
    Device *device,
    vstd::function<vstd::string_view()> const &include_code,
    vstd::function<vstd::string_view()> const &kernel_code,
    vstd::string_view code_path) {
    auto inc_code = include_code();
    auto ker_code = kernel_code();
    vstd::string combined_src;
    combined_src.reserve(inc_code.size() + ker_code.size());
    combined_src << inc_code << ker_code;
    vstd::MD5 hlsl_md5({reinterpret_cast<uint8_t const *>(combined_src.data()),
                        combined_src.size()});
    auto func = [&] {
        hlsl::CodegenResult code;
        code.useBufferBindless = false;
        code.useTex2DBindless = false;
        code.useTex3DBindless = false;
        code.result.reserve(combined_src.size());
        code.result << combined_src;
        code.properties.resize(4);
        auto &global_buffer = code.properties[0];
        global_buffer.array_size = 1;
        global_buffer.register_index = 0;
        global_buffer.space_index = 0;
        global_buffer.type = shader_abi::ShaderVariableType::ConstantBuffer;
        auto &g_input = code.properties[1];
        g_input.array_size = 1;
        g_input.register_index = 0;
        g_input.space_index = 0;
        g_input.type = shader_abi::ShaderVariableType::SRVTextureHeap;
        auto &g_in_buff = code.properties[2];
        g_in_buff.array_size = 1;
        g_in_buff.register_index = 1;
        g_in_buff.space_index = 0;
        g_in_buff.type = shader_abi::ShaderVariableType::StructuredBuffer;
        auto &g_out_buff = code.properties[3];
        g_out_buff.array_size = 1;
        g_out_buff.register_index = 0;
        g_out_buff.space_index = 0;
        g_out_buff.type = shader_abi::ShaderVariableType::RWStructuredBuffer;
        return code;
    };
    vstd::string file_name;
    vstd::string_view ext_name = ".dxil"sv;
    file_name.reserve(code_path.size() + ext_name.size());
    file_name << code_path << ext_name;
    return ComputeShader::compile_compute(
        device->file_io,
        device->profiler,
        device,
        {},
        func,
        vstd::optional<vstd::MD5>{hlsl_md5},
        vstd::vector<luisa::compute::Argument>{},
        uint3(64, 1, 1),
        62u,
        file_name,
        CacheType::Internal, true, false,
        0);
}

static vstd::string_view _bc6_header() {
    static auto bc6_header = hlsl::CodegenUtility::ReadInternalHLSLFile("bc6_header");
    return {bc6_header.data(), bc6_header.size()};
}
static vstd::string_view _bc7_header() {
    static auto bc7_header = hlsl::CodegenUtility::ReadInternalHLSLFile("bc7_header");
    return {bc7_header.data(), bc7_header.size()};
}
}// namespace detail

ComputeShader *BuiltinKernel::load_bc6_try_mode_g10cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc6_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc6_trymode_g10cs"); },
        "bc6_trymodeg10"sv);
}
ComputeShader *BuiltinKernel::load_bc6_try_mode_le10cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc6_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc6_trymode_le10cs"); },
        "bc6_trymodele10"sv);
}
ComputeShader *BuiltinKernel::load_bc6_encode_block_cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc6_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc6_encode_block"); },
        "bc6_encodeblock"sv);
}
ComputeShader *BuiltinKernel::load_bc7_try_mode_456cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc7_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc7_trymode_456cs"); },
        "bc7_trymode456"sv);
}
ComputeShader *BuiltinKernel::load_bc7_try_mode_137cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc7_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc7_trymode_137cs"); },
        "bc7_trymode137"sv);
}
ComputeShader *BuiltinKernel::load_bc7_try_mode_02cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc7_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc7_trymode_02cs"); },
        "bc7_trymode02"sv);
}
ComputeShader *BuiltinKernel::load_bc7_encode_block_cs_kernel(Device *device) {
    return detail::_load_bc_kernel(
        device,
        [&] { return detail::_bc7_header(); },
        [&] { return hlsl::CodegenUtility::ReadInternalHLSLFile("bc7_encode_block"); },
        "bc7_encodeblock"sv);
}

#endif// LUISA_ENABLE_XIR
}// namespace lc::dx