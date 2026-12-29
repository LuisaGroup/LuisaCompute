#ifdef LUISA_ENABLE_XIR

#include <DXApi/ext.h>
#include <DXRuntime/Device.h>
#include <Shader/BuiltinKernel.h>
#include <Shader/NativeRasterArtifact.h>
#include <Shader/XIRRasterShader.h>
#include <dxil_codegen/raster.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>

namespace lc::dx {
namespace {

[[nodiscard]] bool supports_raster(Device &device, const RasterHeaderDXIL &h) noexcept {
    if (h.barycentrics && !device.feature_check.barycentrics_supported()) { return false; }
    return h.shader_model <= native_device_max_shader_model(device) &&
           (h.features & ~native_device_supported_target_features(device)) == 0u;
}

[[nodiscard]] ResourceCreationInfo instantiate(Device &device, RasterArtifactDXIL &a,
                                               vstd::vector<Argument> &bindings, bool cache) noexcept {
    ComPtr<ID3D12RootSignature> root;
    if (FAILED(device.device->CreateRootSignature(0u, a.root.data(), a.root.size(), IID_PPV_ARGS(&root)))) {
        return ResourceCreationInfo::make_invalid();
    }
    auto shader = new XIRRasterShader{&device, std::move(a), std::move(root), std::move(bindings), cache};
    return {.handle = reinterpret_cast<uint64_t>(shader), .native_handle = shader->root_sig()};
}

[[nodiscard]] ResourceCreationInfo read_raster(Device &device, bool fallback_rtx, CacheType cache, luisa::string_view name,
                                               luisa::span<const Type *const> types,
                                               vstd::vector<Argument> &bindings,
                                               luisa::optional<uint64_t> key) noexcept {
    auto invalid = ResourceCreationInfo::make_invalid();
    auto loaded = false;
    if (device.profiler) [[unlikely]] { device.profiler->before_load_shader_bytecode(name); }
    auto report = vstd::scope_exit([&] {
        if (device.profiler) [[unlikely]] { device.profiler->after_load_shader_bytecode(name, loaded); }
    });
    auto stream = read_binary_io(cache, device.file_io, name);
    if (!stream || stream->length() < sizeof(RasterHeaderDXIL)) { return invalid; }
    auto blob = stream->read(~size_t{0u});
    RasterArtifactDXIL a;
    if (!decode_raster_dxil({blob.data(), blob.size()}, types, bindings.size(), key,
                            native_device_max_shader_model(device), native_device_supported_target_features(device), a) ||
        !supports_raster(device, a.header)) { return invalid; }
    if (fallback_rtx && std::any_of(a.arguments.begin(), a.arguments.end(),
                                              [](auto &&arg) { return arg.tag == Type::Tag::ACCEL; })) {
        return invalid;
    }
    // The codec verifies the native ABI and the stage headers. In strict
    // mode validate both cached/AOT programs just as the JIT builder does.
    if (dxil::is_native_xir_dxil_required() &&
        (!luisa::dxil::Builder::validate(a.vertex).valid || !luisa::dxil::Builder::validate(a.fragment).valid)) {
        LUISA_WARNING("LUISA_DX_REQUIRE_NATIVE_XIR_DXIL rejected invalid raster bytecode '{}'.", name);
        return invalid;
    }
    auto info = instantiate(device, a, bindings, true);
    loaded = info.valid();
    return info;
}

}// namespace

ResourceCreationInfo DxRasterExt::create_raster_shader(const MeshFormat &mesh_format, Function vert,
                                                       Function pixel, const ShaderOption &cache_option) noexcept {
    auto &device = _native_device;
    auto profile = cache_option.time_trace || dxil::is_compilation_profiling_enabled();
    luisa::Clock timer;
    auto plan = raster::make_plan(mesh_format, vert, pixel, cache_option);
    if (!plan.diagnostic.empty()) {
        LUISA_WARNING("Invalid native raster {} interface. {}",
                      plan.diagnostic_stage == raster::Stage::vertex ? "vertex" : "fragment", plan.diagnostic);
        return ResourceCreationInfo::make_invalid();
    }
    auto target = detail::native_dxil_target(&device);
    // `native_dxil_target` (`build_dxil_target`) keeps the device's
    // `enable_wave_ops` and `[wave_lane_count_min, wave_lane_count_max]` interval
    // unchanged: SM 6.0+ wave intrinsics are stage-legal in vertex and pixel
    // shaders as well as compute (quad ops are pixel/compute-only). DXIL
    // `WaveSize` metadata is compute/node-only (`SmWaveSizeOnComputeOrNode`), so
    // the raster target never emits the compute default wave-size preference.
    target.default_wave_size = luisa::nullopt;
    target.use_fallback_rtx = _fallback_rtx;
    target.enable_ray_query = !_fallback_rtx && device.feature_check.raytracing_supported();
    if (!target.validate()) {
        LUISA_WARNING("Invalid DXIL raster target. {}", target.validate_reason());
        return ResourceCreationInfo::make_invalid();
    }
    auto level = dxil::resolve_dxil_opt_level(cache_option.enable_driver_optimization);
    auto key = luisa::hash_combine({kRasterDxilMagic, kRasterCodegenRevision, dxil::kDxilCodegenAbiVersion, plan.hash(cache_option),
                                    target.compute_cache_policy_hash(cache_option, level)});
    auto cache = cache_option.name.empty() ? CacheType::Cache : CacheType::ByteCode;
    auto name = cache_option.name;
    if (cache_option.enable_cache && name.empty()) { name = luisa::format("raster_{:016x}.dxil", key); }
    if ((!cache_option.name.empty() || cache_option.enable_cache) && cache_option.stats_file_path.empty() && !cache_option.compile_only && !dxil::is_dxil_dump_enabled() && !dxil::is_source_dump_enabled()) {
        luisa::fixed_vector<const Type *, 16u> types;
        for (auto root : plan.roots) { types.emplace_back(root.type); }
        auto cached = read_raster(device, _fallback_rtx, cache, name, types, plan.bindings, key);
        if (cached.valid()) {
            if (profile) { LUISA_INFO("DXIL raster cache hit '{}' in {:.3f} ms", name, timer.toc()); }
            return cached;
        }
    }
    if (device.profiler) [[unlikely]] { device.profiler->before_compile_shader_bytecode(name); }
    auto result = dxil::compile_dxil_raster(plan, cache_option, target);
    if (device.profiler) [[unlikely]] { device.profiler->after_compile_shader_bytecode(name); }
    if (!result.succeeded()) {
        LUISA_WARNING("Native XIR raster DXIL compilation failed. Vertex {}. Fragment {}.",
                      result.vertex.format_diagnostics(), result.fragment.format_diagnostics());
        return ResourceCreationInfo::make_invalid();
    }
    RasterArtifactDXIL a;
    auto &vs = result.vertex;
    auto &ps = result.fragment;
    if (dxil::is_native_xir_dxil_required() &&
        (vs.codegen_abi_version != dxil::kDxilCodegenAbiVersion || ps.codegen_abi_version != dxil::kDxilCodegenAbiVersion ||
         vs.shader_model.kind != luisa::dxil::ShaderKind::Vertex || ps.shader_model.kind != luisa::dxil::ShaderKind::Pixel)) {
        LUISA_WARNING("LUISA_DX_REQUIRE_NATIVE_XIR_DXIL requires a native vertex and pixel shader pair.");
        return ResourceCreationInfo::make_invalid();
    }
    if (!vs.disassembly.empty() || !ps.disassembly.empty()) {
        LUISA_INFO("Raster vertex {}\n{}\nRaster fragment {}\n{}",
                   vs.format_diagnostics(), vs.disassembly, ps.format_diagnostics(), ps.disassembly);
    }
    auto &h = a.header;
    h.layout = plan.interface_layout(result.depth);
    h.barycentrics = result.barycentrics;
    h.key = key;
    h.types = plan.type_hash;
    h.captures = static_cast<uint32_t>(plan.bindings.size());
    h.abi = vs.codegen_abi_version;
    h.features = static_cast<uint64_t>(vs.required_target_features);
    h.shader_model = std::max(shader_model_to_header_value(vs.shader_model.major, vs.shader_model.minor),
                              shader_model_to_header_value(ps.shader_model.major, ps.shader_model.minor));
    h.validation = vs.validation_count;
    h.bindless = vs.use_buffer_bindless + vs.use_tex2d_bindless + vs.use_tex3d_bindless;
    if (!supports_raster(device, h)) {
        LUISA_WARNING("Device lacks a required DXIL raster capability.");
        return ResourceCreationInfo::make_invalid();
    }
    a.arguments.reserve(vs.argument_usages.size());
    for (auto &[variable, usage] : vs.argument_usages) {
        a.arguments.emplace_back(usage, variable);
    }
    if (h.validation != 0u) {
        for (auto &arg : a.arguments) {
            if (arg.tag == Type::Tag::TEXTURE) {
                arg.has_texture_base_level = true;
            }
        }
    }
    a.properties = std::move(vs.properties);
    a.printers = std::move(vs.printers);
    a.vertex = std::move(vs.dxil_container);
    a.fragment = std::move(ps.dxil_container);
    // Object, base instance and base vertex share b0. The root signature
    // must not append a second object-id constant.
    auto root = ShaderSerializer::SerializeRootSig(a.properties, true, false);
    a.root = {static_cast<const std::byte *>(root->GetBufferPointer()), root->GetBufferSize()};
    if (!cache_option.name.empty() || cache_option.enable_cache) {
        auto bytes = encode_raster_dxil(a);
        write_binary_io(cache, device.file_io, name, bytes);
    }
    if (profile) {
        LUISA_INFO("DXIL raster compile '{}' in {:.3f} ms ({} vertex bytes, {} pixel bytes)",
                   name, timer.toc(), a.vertex.size(), a.fragment.size());
    }
    if (cache_option.compile_only) { return ResourceCreationInfo::make_invalid(); }
    return instantiate(device, a, plan.bindings, cache_option.enable_cache);
}

ResourceCreationInfo DxRasterExt::load_raster_shader(luisa::span<const Type *const> types,
                                                     luisa::string_view ser_path) noexcept {
    vstd::vector<Argument> bindings;
    auto info = read_raster(_native_device, _fallback_rtx, CacheType::ByteCode, ser_path, types, bindings, luisa::nullopt);
    if (!info.valid()) { LUISA_WARNING("Invalid or incompatible native DXIL raster artifact '{}'.", ser_path); }
    return info;
}

void DxRasterExt::destroy_raster_shader(uint64_t handle) noexcept {
    if (handle == invalid_resource_handle) { return; }
    delete reinterpret_cast<XIRRasterShader *>(handle);
    _native_device.note_shader_destroyed();
}

}// namespace lc::dx
#endif
