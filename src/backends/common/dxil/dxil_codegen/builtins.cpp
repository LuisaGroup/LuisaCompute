#include "builtins.h"

#include <array>

#include <luisa/core/stl/format.h>

namespace lc::dxil {

namespace {

using namespace luisa;

void add_diagnostic(DxilBuiltinArtifact &artifact, DxilDiagnosticSeverity severity,
                    luisa::string_view stage, luisa::string message) noexcept {
    artifact.diagnostics.emplace_back(DxilDiagnostic{
        .severity = severity,
        .stage = luisa::string{stage},
        .message = std::move(message)});
}

void append_builder_diagnostics(DxilBuiltinArtifact &artifact,
                                luisa::string_view stage,
                                const luisa::dxil::Diagnostics &diagnostics) noexcept {
    for (auto &&message : diagnostics.messages) {
        auto severity = message.severity == luisa::dxil::DiagnosticSeverity::Info ?
                            DxilDiagnosticSeverity::Info :
                        message.severity == luisa::dxil::DiagnosticSeverity::Warning ?
                            DxilDiagnosticSeverity::Warning :
                            DxilDiagnosticSeverity::Error;
        add_diagnostic(artifact, severity, stage, message.message);
    }
}

// Builds, validates and digests one produced module. Every builtin shares this
// tail so the contract cannot drift between them: an artifact is only ever
// returned with a validated container and its MD5 identity, and every failure
// keeps the full builder diagnostic vector.
void finish_artifact(DxilBuiltinArtifact &artifact, luisa::dxil::Builder &builder,
                     luisa::string_view builtin_id) noexcept {
    luisa::dxil::BuildOptions options;
    options.opt_level = luisa::dxil::OptLevel::O3;
    options.debug_name = luisa::string{builtin_id};
    auto build_result = builder.build(options);
    if (!build_result.ok()) {
        append_builder_diagnostics(artifact, "build", build_result.diagnostics);
        if (build_result.diagnostics.messages.empty()) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                           luisa::format("the {} DXIL builder produced no container",
                                         builtin_id));
        }
        return;
    }
    auto validation = luisa::dxil::Builder::validate(build_result.container_bytes);
    if (!validation.valid) {
        append_builder_diagnostics(artifact, "validate", validation.diagnostics);
        if (validation.diagnostics.messages.empty()) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "validate",
                           luisa::format("the {} DXIL container did not validate",
                                         builtin_id));
        }
        return;
    }
    artifact.digest = vstd::MD5{
        vstd::span<const uint8_t>{
            reinterpret_cast<const uint8_t *>(build_result.container_bytes.data()),
            build_result.container_bytes.size()}};
    artifact.dxil_bytes = std::move(build_result.container_bytes);
}

}// namespace

bool DxilBuiltinArtifact::has_errors() const noexcept {
    for (auto &&diagnostic : diagnostics) {
        if (diagnostic.severity == DxilDiagnosticSeverity::Error) { return true; }
    }
    return false;
}

DxilBuiltinArtifact build_native_builtin_bindless_upload(const DxilTarget &target) noexcept {
    DxilBuiltinArtifact artifact;
    artifact.builtin_id = luisa::string{"bindless_upload"};
    artifact.codegen_abi_version = kDxilCodegenAbiVersion;
    artifact.required_shader_model = target.max_shader_model;
    artifact.required_target_features = DxilTargetFeatureMask::None;
    artifact.block_size = luisa::uint3{256u, 1u, 1u};
    if (!target.validate()) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "target",
                       luisa::format("invalid DxilTarget: {}", target.validate_reason()));
        return artifact;
    }
    // The manifest is the exact property list `BindlessArray.cpp` binds:
    // `properties[0]` constant buffer, `properties[1]` slot-source SRV,
    // `properties[2]` slot-table UAV (all `b0`/`t0`/`u0` in space 0, size 1).
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 0u, 1u});

    luisa::dxil::Builder builder{target.max_shader_model, "bindless_upload"};
    auto i32 = builder.make_int_type(32u);
    auto f32 = builder.make_float_type(32u);

    // `b0, space 0`: `{ uint dsp; }`, padded to one 16-byte constant register so
    // `CBufferLoadLegacy(0)` is always in range.
    std::array<luisa::dxil::TypeId, 1u> global_members{i32};
    auto global_layout = builder.make_struct_type(
        luisa::span<const luisa::dxil::TypeId>{global_members.data(), global_members.size()},
        "bindless_upload_global_layout");
    luisa::dxil::CBufferDesc cbuffer;
    cbuffer.name = luisa::string{"_Global"};
    cbuffer.struct_type = global_layout;
    cbuffer.size_in_bytes = 16u;
    cbuffer.reg_slot = 0u;
    cbuffer.reg_space = 0u;
    cbuffer.range_size = 1u;
    auto global_resource = builder.add_cbuffer(cbuffer);

    // `t0, space 0`: the 16-byte `BindlessElement { uint idx; uint e[3]; }` source
    // array. The element type is declared as one `i32` with the exact struct
    // stride, so every word is read by its byte offset inside the element
    // (a structured handle with stride 16, exactly as the host uploads it).
    luisa::dxil::SRVDesc source;
    source.name = luisa::string{"_Src"};
    source.kind = luisa::dxil::ResourceKind::StructuredBuffer;
    source.comp_type = luisa::dxil::CompType::Invalid;
    source.struct_type_or_elem_type = i32;
    source.struct_stride = 16u;
    source.reg_slot = 0u;
    source.reg_space = 0u;
    source.range_size = 1u;
    auto source_resource = builder.add_srv(source);

    // `u0, space 0`: the 12-byte `BindlessStruct { uint buffer, tex2D, tex3D; }`
    // slot table.
    luisa::dxil::UAVDesc destination;
    destination.name = luisa::string{"_Dst"};
    destination.kind = luisa::dxil::ResourceKind::StructuredBuffer;
    destination.comp_type = luisa::dxil::CompType::Invalid;
    destination.struct_type_or_elem_type = i32;
    destination.struct_stride = 12u;
    destination.reg_slot = 0u;
    destination.reg_space = 0u;
    destination.range_size = 1u;
    auto destination_resource = builder.add_uav(destination);
    if (!global_resource || !source_resource || !destination_resource) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to declare the bindless_upload resources");
        return artifact;
    }

    auto void_type = builder.make_void_type();
    auto function_type = builder.make_function_type(
        void_type, luisa::span<const luisa::dxil::TypeId>{});
    auto entry_function = builder.make_function(function_type, "main");
    auto entry_block = builder.make_block(entry_function, "entry");
    auto body_block = builder.make_block(entry_function, "body");
    auto exit_block = builder.make_block(entry_function, "exit");
    if (!entry_function || !entry_block || !body_block || !exit_block) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the bindless_upload DXIL entry point");
        return artifact;
    }
    builder.set_build_point(entry_block);
    builder.set_entry_function(entry_function, "main");
    builder.set_compute_props(artifact.block_size, target.default_wave_size);

    auto annotate = [&](luisa::dxil::ValueId handle,
                        const luisa::dxil::ResourcePropertiesDesc &props)
        -> luisa::dxil::ValueId {
        if (!target.max_shader_model.at_least(6u, 6u)) { return handle; }
        return builder.annotate_handle(handle, props);
    };
    auto global_handle = builder.create_resource_handle(global_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::CBuffer;
        props.kind = luisa::dxil::ResourceKind::CBuffer;
        global_handle = annotate(global_handle, props);
    }
    auto source_handle = builder.create_resource_handle(source_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::SRV;
        props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = 16u;
        source_handle = annotate(source_handle, props);
    }
    auto destination_handle = builder.create_resource_handle(destination_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::UAV;
        props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = 12u;
        destination_handle = annotate(destination_handle, props);
    }
    if (!global_handle || !source_handle || !destination_handle) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the bindless_upload resource handles");
        return artifact;
    }
    // `uint id : SV_DISPATCHTHREADID` is the flat `x` component of the dispatch
    // thread id (`dx.op.threadId`), exactly what the HLSL source reads.
    auto zero = builder.make_int_constant(32u, 0u);
    auto thread_id = builder.create_dxil_op(
        luisa::dxil::DxilOpCode::ThreadId, i32,
        luisa::span<const luisa::dxil::ValueId>{&zero, 1u}, "dx.op.threadId");
    if (!thread_id) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read the dispatch thread id");
        return artifact;
    }
    auto metadata = builder.create_cbuffer_load_legacy(global_handle, zero, i32);
    if (!metadata) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read the bindless_upload update count");
        return artifact;
    }
    std::array<uint32_t, 1u> lane{0u};
    auto count = builder.create_extract_value(
        metadata, luisa::span<const uint32_t>{lane.data(), lane.size()});
    auto out_of_range = builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, thread_id, count);
    builder.create_cond_branch(out_of_range, exit_block, body_block);

    builder.set_build_point(body_block);
    // Read the four words of `_Src[id]` by their byte offsets inside the 16-byte
    // element (`{ idx, e.a, e.b, e.c }`).
    auto load_word = [&](uint32_t byte_offset) noexcept {
        auto offset = builder.make_int_constant(32u, byte_offset);
        auto loaded = builder.create_buffer_load(source_handle, thread_id, offset, i32);
        if (!loaded) { return luisa::dxil::ValueId{}; }
        return builder.create_extract_value(
            loaded, luisa::span<const uint32_t>{lane.data(), lane.size()});
    };
    auto slot = load_word(0u);
    auto word0 = load_word(4u);
    auto word1 = load_word(8u);
    auto word2 = load_word(12u);
    if (!slot || !word0 || !word1 || !word2) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read a bindless_upload source element");
        return artifact;
    }
    // `_Dst[s.idx] = s.e;` - three consecutive words at the 12-byte slot start.
    std::array<luisa::dxil::ValueId, 4u> values{word0, word1, word2, luisa::dxil::ValueId{}};
    builder.create_buffer_store(destination_handle, slot, zero, values, 0x7u, i32);
    builder.create_branch(exit_block);

    builder.set_build_point(exit_block);
    builder.create_return();

    // Keep `f32` referenced so a future FP path cannot silently diverge from the
    // declared component type; the builtin itself is integer-only.
    (void)f32;

    luisa::dxil::BuildOptions options;
    options.opt_level = luisa::dxil::OptLevel::O3;
    options.debug_name = luisa::string{"bindless_upload"};
    auto build_result = builder.build(options);
    if (!build_result.ok()) {
        append_builder_diagnostics(artifact, "build", build_result.diagnostics);
        if (build_result.diagnostics.messages.empty()) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                           "the bindless_upload DXIL builder produced no container");
        }
        return artifact;
    }
    auto validation = luisa::dxil::Builder::validate(build_result.container_bytes);
    if (!validation.valid) {
        append_builder_diagnostics(artifact, "validate", validation.diagnostics);
        if (validation.diagnostics.messages.empty()) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "validate",
                           "the bindless_upload DXIL container did not validate");
        }
        return artifact;
    }
    artifact.digest = vstd::MD5{
        vstd::span<const uint8_t>{
            reinterpret_cast<const uint8_t *>(build_result.container_bytes.data()),
            build_result.container_bytes.size()}};
    artifact.dxil_bytes = std::move(build_result.container_bytes);
    return artifact;
}

DxilBuiltinArtifact build_native_builtin_accel_process(const DxilTarget &target) noexcept {
    DxilBuiltinArtifact artifact;
    artifact.builtin_id = luisa::string{"accel_process"};
    artifact.codegen_abi_version = kDxilCodegenAbiVersion;
    artifact.required_shader_model = target.max_shader_model;
    // Pure `i32` loads/stores and arithmetic: no 64-bit, no 16-bit, no wave or
    // bindless feature is required by the emitted module.
    artifact.required_target_features = DxilTargetFeatureMask::None;
    artifact.block_size = luisa::uint3{256u, 1u, 1u};
    if (!target.validate()) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "target",
                       luisa::format("invalid DxilTarget: {}", target.validate_reason()));
        return artifact;
    }
    // The manifest is the exact `BindProperty properties[3]` list
    // `TopAccel::Build()` binds: the constant block, the pending instance-record
    // SRV and the instance buffer UAV, all `b0`/`t0`/`u0` in space 0 with size 1.
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 0u, 1u});

    luisa::dxil::Builder builder{target.max_shader_model, "accel_process"};
    auto i32 = builder.make_int_type(32u);

    // `b0, space 0`: `{ uint dsp; uint count; }`, padded to one 16-byte constant
    // register so `CBufferLoadLegacy(0)` is always in range.
    std::array<luisa::dxil::TypeId, 2u> global_members{i32, i32};
    auto global_layout = builder.make_struct_type(
        luisa::span<const luisa::dxil::TypeId>{global_members.data(), global_members.size()},
        "accel_process_global_layout");
    luisa::dxil::CBufferDesc cbuffer;
    cbuffer.name = luisa::string{"_Global"};
    cbuffer.struct_type = global_layout;
    cbuffer.size_in_bytes = 16u;
    cbuffer.reg_slot = 0u;
    cbuffer.reg_space = 0u;
    cbuffer.range_size = 1u;
    auto global_resource = builder.add_cbuffer(cbuffer);

    // `t0, space 0`: the 64-byte `InputInst` record. The element type is declared
    // as one `i32` with the exact struct stride, so every word is read by its byte
    // offset inside the element.
    luisa::dxil::SRVDesc source;
    source.name = luisa::string{"_SetBuffer"};
    source.kind = luisa::dxil::ResourceKind::StructuredBuffer;
    source.comp_type = luisa::dxil::CompType::Invalid;
    source.struct_type_or_elem_type = i32;
    source.struct_stride = 64u;
    source.reg_slot = 0u;
    source.reg_space = 0u;
    source.range_size = 1u;
    auto source_resource = builder.add_srv(source);

    // `u0, space 0`: the 64-byte `MeshInst` instance record.
    luisa::dxil::UAVDesc destination;
    destination.name = luisa::string{"_InstBuffer"};
    destination.kind = luisa::dxil::ResourceKind::StructuredBuffer;
    destination.comp_type = luisa::dxil::CompType::Invalid;
    destination.struct_type_or_elem_type = i32;
    destination.struct_stride = 64u;
    destination.reg_slot = 0u;
    destination.reg_space = 0u;
    destination.range_size = 1u;
    auto destination_resource = builder.add_uav(destination);
    if (!global_resource || !source_resource || !destination_resource) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to declare the accel_process resources");
        return artifact;
    }

    auto void_type = builder.make_void_type();
    auto function_type = builder.make_function_type(
        void_type, luisa::span<const luisa::dxil::TypeId>{});
    auto entry_function = builder.make_function(function_type, "main");
    auto entry_block = builder.make_block(entry_function, "entry");
    auto read_block = builder.make_block(entry_function, "read");
    auto body_block = builder.make_block(entry_function, "body");
    auto exit_block = builder.make_block(entry_function, "exit");
    if (!entry_function || !entry_block || !read_block || !body_block || !exit_block) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the accel_process DXIL entry point");
        return artifact;
    }
    builder.set_build_point(entry_block);
    builder.set_entry_function(entry_function, "main");
    builder.set_compute_props(artifact.block_size, target.default_wave_size);

    auto annotate = [&](luisa::dxil::ValueId handle,
                        const luisa::dxil::ResourcePropertiesDesc &props)
        -> luisa::dxil::ValueId {
        if (!target.max_shader_model.at_least(6u, 6u)) { return handle; }
        return builder.annotate_handle(handle, props);
    };
    auto global_handle = builder.create_resource_handle(global_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::CBuffer;
        props.kind = luisa::dxil::ResourceKind::CBuffer;
        global_handle = annotate(global_handle, props);
    }
    auto source_handle = builder.create_resource_handle(source_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::SRV;
        props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = 64u;
        source_handle = annotate(source_handle, props);
    }
    auto destination_handle = builder.create_resource_handle(destination_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::UAV;
        props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = 64u;
        destination_handle = annotate(destination_handle, props);
    }
    if (!global_handle || !source_handle || !destination_handle) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the accel_process resource handles");
        return artifact;
    }
    auto iconst = [&](uint32_t value) noexcept {
        return builder.make_int_constant(32u, value);
    };
    auto zero = iconst(0u);
    auto lane_value = [&](luisa::dxil::ValueId aggregate, uint32_t element) noexcept {
        std::array<uint32_t, 1u> element_index{element};
        return builder.create_extract_value(
            aggregate, luisa::span<const uint32_t>{element_index.data(), element_index.size()});
    };
    // `uint id : SV_DISPATCHTHREADID`.
    auto thread_id = builder.create_dxil_op(
        luisa::dxil::DxilOpCode::ThreadId, i32,
        luisa::span<const luisa::dxil::ValueId>{&zero, 1u}, "dx.op.threadId");
    auto metadata = builder.create_cbuffer_load_legacy(global_handle, zero, i32);
    if (!thread_id || !metadata) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read the dispatch thread id or the accel_process "
                       "dispatch constants");
        return artifact;
    }
    auto dispatch_size = lane_value(metadata, 0u);
    auto instance_capacity = lane_value(metadata, 1u);
    builder.create_cond_branch(
        builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, thread_id, dispatch_size),
        exit_block, read_block);

    builder.set_build_point(read_block);
    // The two trailing words of `_SetBuffer[id]`: `index:24 | vis_mask:8` at byte
    // offset 56 and `user_id:24 | flags:8` at byte offset 60.
    auto load_source_word = [&](uint32_t byte_offset) noexcept {
        auto loaded = builder.create_buffer_load(source_handle, thread_id,
                                                 iconst(byte_offset), i32);
        if (!loaded) { return luisa::dxil::ValueId{}; }
        return lane_value(loaded, 0u);
    };
    auto word14 = load_source_word(56u);
    auto word15 = load_source_word(60u);
    if (!word14 || !word15) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read an accel_process source record");
        return artifact;
    }
    auto mesh_index = builder.create_bin_op(luisa::dxil::BinaryOp::And, word14,
                                            iconst(0x00ffffffu));
    auto visibility_mask = builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word14,
                                                 iconst(24u));
    auto user_id = builder.create_bin_op(luisa::dxil::BinaryOp::And, word15,
                                         iconst(0x00ffffffu));
    auto flags = builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word15, iconst(24u));
    builder.create_cond_branch(
        builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, mesh_index, instance_capacity),
        exit_block, body_block);

    builder.set_build_point(body_block);
    // The flag bits of one pending instance update (`AccelSetCmd`).
    constexpr auto flag_mesh = 1u << 0u;      // publish `accelStructPtr`
    constexpr auto flag_transform = 1u << 1u; // publish `p0..p2`
    constexpr auto flag_opaque_on = 1u << 2u; // force `Flags = 4`
    constexpr auto flag_opaque_off = 1u << 3u;// force `Flags = 8`
    constexpr auto flag_visibility = 1u << 4u;// publish `InstanceMask`
    constexpr auto flag_user_id = 1u << 5u;   // publish `InstanceID`
    constexpr auto flag_opaque = flag_opaque_on | flag_opaque_off;
    auto has_flag = [&](uint32_t bit) noexcept {
        auto masked = builder.create_bin_op(luisa::dxil::BinaryOp::And, flags,
                                            iconst(bit));
        return builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, masked, zero);
    };
    // `if (cond) { then_body(); }`, leaving the insertion point in the merge block
    // so the four field updates stay in source order.
    auto emit_if = [&](luisa::dxil::ValueId condition, luisa::string_view name,
                       auto &&then_body) noexcept {
        auto then_block = builder.make_block(
            entry_function, luisa::format("{}.then", name));
        auto merge_block = builder.make_block(
            entry_function, luisa::format("{}.merge", name));
        builder.create_cond_branch(condition, then_block, merge_block);
        builder.set_build_point(then_block);
        then_body();
        builder.create_branch(merge_block);
        builder.set_build_point(merge_block);
    };
    // `_InstBuffer[index].p0/p1/p2 = v.p0/p1/p2`, i.e. three 4-word copies. Word
    // copies are bit-exact for the `float4` payload the record declares.
    emit_if(has_flag(flag_transform), "transform", [&] {
        for (auto row = 0u; row < 3u; ++row) {
            auto byte_offset = row * 16u;
            auto loaded = builder.create_buffer_load(source_handle, thread_id,
                                                     iconst(byte_offset), i32);
            std::array<luisa::dxil::ValueId, 4u> words{};
            for (auto element = 0u; element < 4u; ++element) {
                words[element] = lane_value(loaded, element);
            }
            builder.create_buffer_store(destination_handle, mesh_index,
                                        iconst(byte_offset), words, 0xfu, i32);
        }
    });
    // Word 12 (`InstanceID:24 | InstanceMask:8`): one read-modify-write of the
    // whole dword per published field, so the neighbouring bitfield survives. The
    // two updates are selected branchlessly inside the single conditional.
    emit_if(has_flag(flag_visibility | flag_user_id), "word12", [&] {
        auto loaded = builder.create_buffer_load(destination_handle, mesh_index,
                                                 iconst(48u), i32);
        auto old_word = lane_value(loaded, 0u);
        auto with_visibility = builder.create_bin_op(
            luisa::dxil::BinaryOp::Or,
            builder.create_bin_op(luisa::dxil::BinaryOp::And, old_word,
                                  iconst(0x00ffffffu)),
            builder.create_bin_op(luisa::dxil::BinaryOp::Shl, visibility_mask,
                                  iconst(24u)));
        auto masked_word = builder.create_select(has_flag(flag_visibility),
                                                 with_visibility, old_word);
        auto with_user_id = builder.create_bin_op(
            luisa::dxil::BinaryOp::Or,
            builder.create_bin_op(luisa::dxil::BinaryOp::And, masked_word,
                                  iconst(0xff000000u)),
            user_id);
        auto updated = builder.create_select(has_flag(flag_user_id), with_user_id,
                                            masked_word);
        builder.create_buffer_store(destination_handle, mesh_index, iconst(48u),
                                    std::array<luisa::dxil::ValueId, 4u>{
                                        updated, luisa::dxil::ValueId{},
                                        luisa::dxil::ValueId{}, luisa::dxil::ValueId{}},
                                    0x1u, i32);
    });
    // Word 13 (`InstanceContributionToHitGroupIndex:24 | Flags:8`): the low 24 bits
    // are cleared unconditionally, the flag byte is only rewritten for an opaque
    // update (4 = opaque on, 8 = opaque off) and preserved otherwise.
    {
        auto loaded = builder.create_buffer_load(destination_handle, mesh_index,
                                                 iconst(52u), i32);
        auto old_word = lane_value(loaded, 0u);
        auto forced_flags = builder.create_select(has_flag(flag_opaque_on),
                                                  iconst(4u << 24u),
                                                  iconst(8u << 24u));
        auto updated = builder.create_select(
            has_flag(flag_opaque), forced_flags,
            builder.create_bin_op(luisa::dxil::BinaryOp::And, old_word,
                                  iconst(0xff000000u)));
        builder.create_buffer_store(destination_handle, mesh_index, iconst(52u),
                                    std::array<luisa::dxil::ValueId, 4u>{
                                        updated, luisa::dxil::ValueId{},
                                        luisa::dxil::ValueId{}, luisa::dxil::ValueId{}},
                                    0x1u, i32);
    }
    // `_InstBuffer[index].accelStructPtr = v.mesh`: the `uint2` at byte offset 48
    // of the source record, published at byte offset 56 of the instance record.
    emit_if(has_flag(flag_mesh), "mesh", [&] {
        auto loaded = builder.create_buffer_load(source_handle, thread_id,
                                                 iconst(48u), i32);
        std::array<luisa::dxil::ValueId, 4u> words{};
        for (auto element = 0u; element < 2u; ++element) {
            words[element] = lane_value(loaded, element);
        }
        builder.create_buffer_store(destination_handle, mesh_index, iconst(56u),
                                    words, 0x3u, i32);
    });
    builder.create_branch(exit_block);

    builder.set_build_point(exit_block);
    builder.create_return();

    finish_artifact(artifact, builder, "accel_process");
    return artifact;
}

DxilBuiltinArtifact build_native_builtin_cluster_build_info(const DxilTarget &target) noexcept {
    DxilBuiltinArtifact artifact;
    artifact.builtin_id = luisa::string{"cluster_build_info"};
    artifact.codegen_abi_version = kDxilCodegenAbiVersion;
    artifact.required_shader_model = target.max_shader_model;
    // Every 64-bit value is emitted as two `i32` words, so the module needs
    // neither `Int64Ops` nor `Native16Bit` (it also never uses `i16`/`i64`).
    artifact.required_target_features = DxilTargetFeatureMask::None;
    artifact.block_size = luisa::uint3{256u, 1u, 1u};
    if (!target.validate()) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "target",
                       luisa::format("invalid DxilTarget: {}", target.validate_reason()));
        return artifact;
    }
    // The manifest is the exact `BindProperty properties[10]` list `ClusterAccel`
    // binds: constant block (`b0`), the `ClusterBuildInfo` source (`t0`), then the
    // eight UAVs `u0..u7` in bind order (three argument arrays, one counter array,
    // three destination arrays, one address array), all in space 0 with size 1.
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, 0u, 1u});
    for (auto slot = 0u; slot < 8u; ++slot) {
        artifact.properties.emplace_back(lc::shader_abi::Property{
            lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, slot, 1u});
    }

    luisa::dxil::Builder builder{target.max_shader_model, "cluster_build_info"};
    auto i32 = builder.make_int_type(32u);

    // `b0, space 0`: `{ uint count; uint clas_stride; uint2 pool_base; }`, exactly
    // the `ConvertConstants` the host uploads (two words of address).
    std::array<luisa::dxil::TypeId, 4u> global_members{i32, i32, i32, i32};
    auto global_layout = builder.make_struct_type(
        luisa::span<const luisa::dxil::TypeId>{global_members.data(), global_members.size()},
        "cluster_build_info_global_layout");
    luisa::dxil::CBufferDesc cbuffer;
    cbuffer.name = luisa::string{"_Global"};
    cbuffer.struct_type = global_layout;
    cbuffer.size_in_bytes = 16u;
    cbuffer.reg_slot = 0u;
    cbuffer.reg_space = 0u;
    cbuffer.range_size = 1u;
    auto global_resource = builder.add_cbuffer(cbuffer);

    // `t0, space 0`: the 64-byte `ClusterBuildInfo` record (16 words). As in
    // `accel_process`, the element type is one `i32` with the exact struct stride.
    luisa::dxil::SRVDesc source;
    source.name = luisa::string{"_Source"};
    source.kind = luisa::dxil::ResourceKind::StructuredBuffer;
    source.comp_type = luisa::dxil::CompType::Invalid;
    source.struct_type_or_elem_type = i32;
    source.struct_stride = 64u;
    source.reg_slot = 0u;
    source.reg_space = 0u;
    source.range_size = 1u;
    auto source_resource = builder.add_srv(source);

    auto make_uav = [&](luisa::string name, uint32_t reg_slot,
                        uint32_t struct_stride) noexcept {
        luisa::dxil::UAVDesc desc;
        desc.name = std::move(name);
        desc.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        desc.comp_type = luisa::dxil::CompType::Invalid;
        desc.struct_type_or_elem_type = i32;
        desc.struct_stride = struct_stride;
        desc.reg_slot = reg_slot;
        desc.reg_space = 0u;
        desc.range_size = 1u;
        return builder.add_uav(desc);
    };
    // `u0..u2`: one 80-byte `DxClasBuildArgs` array per index format.
    std::array<luisa::dxil::ResourceId, 3u> args_resources{};
    std::array<uint32_t, 3u> args_strides{80u, 80u, 80u};
    for (auto format = 0u; format < 3u; ++format) {
        args_resources[format] = make_uav(
            luisa::format("_ArgsUInt{}", 8u << format), format, args_strides[format]);
    }
    // `u3`: one counter slot per index format (`RWStructuredBuffer<uint>`, i.e. a
    // structured buffer with a 4-byte stride).
    auto counts_resource = make_uav(luisa::string{"_Counts"}, 3u, 4u);
    // `u4..u6`: the published CLAS address of the slot each record landed in.
    std::array<luisa::dxil::ResourceId, 3u> destinations_resources{};
    for (auto format = 0u; format < 3u; ++format) {
        destinations_resources[format] = make_uav(
            luisa::format("_DestinationsUInt{}", 8u << format), 4u + format, 8u);
    }
    // `u7`: the CLAS address of every input record, in input order.
    auto addresses_resource = make_uav(luisa::string{"_ClasAddresses"}, 7u, 8u);
    if (!global_resource || !source_resource || !counts_resource ||
        !addresses_resource) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to declare the cluster_build_info resources");
        return artifact;
    }
    for (auto format = 0u; format < 3u; ++format) {
        if (!args_resources[format] || !destinations_resources[format]) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                           "failed to declare the cluster_build_info per-format resources");
            return artifact;
        }
    }

    auto void_type = builder.make_void_type();
    auto function_type = builder.make_function_type(
        void_type, luisa::span<const luisa::dxil::TypeId>{});
    auto entry_function = builder.make_function(function_type, "main");
    auto entry_block = builder.make_block(entry_function, "entry");
    auto read_block = builder.make_block(entry_function, "read");
    auto validate_block = builder.make_block(entry_function, "validate");
    auto pack_block = builder.make_block(entry_function, "pack");
    auto dispatch_block = builder.make_block(entry_function, "dispatch");
    auto uint8_block = builder.make_block(entry_function, "args_uint8");
    auto uint16_block = builder.make_block(entry_function, "args_uint16");
    auto uint32_block = builder.make_block(entry_function, "args_uint32");
    auto exit_block = builder.make_block(entry_function, "exit");
    if (!entry_function || !entry_block || !read_block || !validate_block ||
        !pack_block || !dispatch_block || !uint8_block || !uint16_block ||
        !uint32_block || !exit_block) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the cluster_build_info DXIL entry point");
        return artifact;
    }
    builder.set_build_point(entry_block);
    builder.set_entry_function(entry_function, "main");
    builder.set_compute_props(artifact.block_size, target.default_wave_size);

    auto annotate = [&](luisa::dxil::ValueId handle,
                        const luisa::dxil::ResourcePropertiesDesc &props)
        -> luisa::dxil::ValueId {
        if (!target.max_shader_model.at_least(6u, 6u)) { return handle; }
        return builder.annotate_handle(handle, props);
    };
    auto annotate_structured = [&](luisa::dxil::ValueId handle,
                                   luisa::dxil::ResourceClass res_class,
                                   uint32_t struct_stride) noexcept {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = res_class;
        props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = struct_stride;
        return annotate(handle, props);
    };
    auto global_handle = builder.create_resource_handle(global_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::CBuffer;
        props.kind = luisa::dxil::ResourceKind::CBuffer;
        global_handle = annotate(global_handle, props);
    }
    auto source_handle = annotate_structured(
        builder.create_resource_handle(source_resource),
        luisa::dxil::ResourceClass::SRV, 64u);
    std::array<luisa::dxil::ValueId, 3u> args_handles{};
    std::array<luisa::dxil::ValueId, 3u> destinations_handles{};
    for (auto format = 0u; format < 3u; ++format) {
        args_handles[format] = annotate_structured(
            builder.create_resource_handle(args_resources[format]),
            luisa::dxil::ResourceClass::UAV, args_strides[format]);
        destinations_handles[format] = annotate_structured(
            builder.create_resource_handle(destinations_resources[format]),
            luisa::dxil::ResourceClass::UAV, 8u);
    }
    auto counts_handle = annotate_structured(
        builder.create_resource_handle(counts_resource),
        luisa::dxil::ResourceClass::UAV, 4u);
    auto addresses_handle = annotate_structured(
        builder.create_resource_handle(addresses_resource),
        luisa::dxil::ResourceClass::UAV, 8u);
    if (!global_handle || !source_handle || !counts_handle || !addresses_handle) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the cluster_build_info resource handles");
        return artifact;
    }
    for (auto format = 0u; format < 3u; ++format) {
        if (!args_handles[format] || !destinations_handles[format]) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                           "failed to create the cluster_build_info per-format handles");
            return artifact;
        }
    }

    auto iconst = [&](uint32_t value) noexcept {
        return builder.make_int_constant(32u, value);
    };
    auto zero = iconst(0u);
    auto lane_value = [&](luisa::dxil::ValueId aggregate, uint32_t element) noexcept {
        std::array<uint32_t, 1u> element_index{element};
        return builder.create_extract_value(
            aggregate, luisa::span<const uint32_t>{element_index.data(), element_index.size()});
    };
    auto band = [&](luisa::dxil::ValueId lhs, luisa::dxil::ValueId rhs) noexcept {
        return builder.create_bin_op(luisa::dxil::BinaryOp::And, lhs, rhs);
    };
    auto bor = [&](luisa::dxil::ValueId lhs, luisa::dxil::ValueId rhs) noexcept {
        return builder.create_bin_op(luisa::dxil::BinaryOp::Or, lhs, rhs);
    };
    auto eq = [&](luisa::dxil::ValueId lhs, luisa::dxil::ValueId rhs) noexcept {
        return builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, lhs, rhs);
    };
    auto ne = [&](luisa::dxil::ValueId lhs, luisa::dxil::ValueId rhs) noexcept {
        return builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, lhs, rhs);
    };
    auto ugt = [&](luisa::dxil::ValueId lhs, luisa::dxil::ValueId rhs) noexcept {
        return builder.create_cmp(luisa::dxil::CmpPred::ICmpUGT, lhs, rhs);
    };
    auto ult = [&](luisa::dxil::ValueId lhs, luisa::dxil::ValueId rhs) noexcept {
        return builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, lhs, rhs);
    };

    // `uint id : SV_DISPATCHTHREADID`, then `_Count` / `_ClasStride` / the two
    // `_ClasPoolBase` words out of `b0`.
    auto thread_id = builder.create_dxil_op(
        luisa::dxil::DxilOpCode::ThreadId, i32,
        luisa::span<const luisa::dxil::ValueId>{&zero, 1u}, "dx.op.threadId");
    auto metadata = builder.create_cbuffer_load_legacy(global_handle, zero, i32);
    if (!thread_id || !metadata) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read the dispatch thread id or the cluster_build_info "
                       "conversion constants");
        return artifact;
    }
    auto record_count = lane_value(metadata, 0u);
    auto clas_stride = lane_value(metadata, 1u);
    auto pool_base_lo = lane_value(metadata, 2u);
    auto pool_base_hi = lane_value(metadata, 3u);
    builder.create_cond_branch(
        builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, thread_id, record_count),
        exit_block, read_block);

    builder.set_build_point(read_block);
    // All 16 words of `_Source[id]`, in four 16-byte loads:
    //   w0/w1 cluster_id, cluster_flags, w2/w3 the two packed words,
    //   w4 index|vertex stride, w5 geometry|micromap stride,
    //   w6..w15 the five 64-bit addresses (low word first).
    std::array<luisa::dxil::ValueId, 16u> word{};
    for (auto chunk = 0u; chunk < 4u; ++chunk) {
        auto loaded = builder.create_buffer_load(source_handle, thread_id,
                                                 iconst(chunk * 16u), i32);
        for (auto element = 0u; element < 4u; ++element) {
            word[chunk * 4u + element] = lane_value(loaded, element);
        }
    }
    for (auto &&value : word) {
        if (!value) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                           "failed to read a cluster_build_info source record");
            return artifact;
        }
    }
    auto index_format = band(builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                  word[2], iconst(24u)),
                             iconst(0x0fu));
    auto format = builder.create_select(
        eq(index_format, iconst(1u)), iconst(0u),
        builder.create_select(
            eq(index_format, iconst(2u)), iconst(1u),
            builder.create_select(eq(index_format, iconst(4u)), iconst(2u),
                                  iconst(3u))));
    // `_ClasAddresses[id] = 0;` - published before any validation, so a rejected
    // record never keeps a stale address.
    builder.create_buffer_store(addresses_handle, thread_id, zero,
                                std::array<luisa::dxil::ValueId, 4u>{
                                    zero, zero, luisa::dxil::ValueId{},
                                    luisa::dxil::ValueId{}},
                                0x3u, i32);
    builder.create_cond_branch(
        bor(eq(format, iconst(3u)), eq(word[0], iconst(0xffffffffu))),
        exit_block, validate_block);

    builder.set_build_point(validate_block);
    auto triangle_count = band(word[2], iconst(0x1ffu));
    auto vertex_count = band(builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                  word[2], iconst(9u)),
                             iconst(0x1ffu));
    auto truncate_bits = band(builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                   word[2], iconst(18u)),
                              iconst(0x3fu));
    auto opacity_format = band(builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                     word[2], iconst(28u)),
                               iconst(0x0fu));
    auto index_buffer_stride = band(word[4], iconst(0xffffu));
    auto vertex_buffer_stride = builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                      word[4], iconst(16u));
    auto geometry_buffer_stride = band(word[5], iconst(0xffffu));
    auto opacity_index_buffer_stride = builder.create_bin_op(
        luisa::dxil::BinaryOp::LShr, word[5], iconst(16u));
    // `index_size` is 1, 2 or 4, so `stride % index_size` is the `index_size - 1`
    // mask; the same reasoning turns the two `% 4u` tests into `& 3u`.
    auto index_size = builder.create_select(
        eq(format, zero), iconst(1u),
        builder.create_select(eq(format, iconst(1u)), iconst(2u), iconst(4u)));
    auto reject = bor(
        bor(bor(ugt(triangle_count, iconst(256u)),
                ugt(vertex_count, iconst(256u))),
            bor(ugt(truncate_bits, iconst(32u)),
                ugt(index_buffer_stride, iconst(4u)))),
        bor(
            bor(bor(band(ne(index_buffer_stride, zero),
                         ne(band(index_buffer_stride,
                                 builder.create_bin_op(luisa::dxil::BinaryOp::Sub,
                                                       index_size, iconst(1u))),
                            zero)),
                    ne(band(vertex_buffer_stride, iconst(3u)), zero)),
                ne(band(geometry_buffer_stride, iconst(3u)), zero)),
            bor(bor(band(bor(ne(triangle_count, zero), ne(vertex_count, zero)),
                         eq(bor(word[8], word[9]), zero)),
                    band(ne(triangle_count, zero), eq(bor(word[6], word[7]), zero))),
                bor(bor(ne(opacity_format, zero),
                        ne(bor(word[12], word[13]), zero)),
                    ne(bor(word[14], word[15]), zero)))));
    builder.create_cond_branch(reject, exit_block, pack_block);

    builder.set_build_point(pack_block);
    // `DxClasBuildArgs`, 20 words = 80 bytes, in exact field order. The two
    // 16-bit stride pairs are swapped relative to the source record:
    // `VertexBufferStride` / `OpacityMicromapIndexBufferStride` occupy the low
    // halves of d5 / d6 respectively.
    std::array<luisa::dxil::ValueId, 20u> args{};
    args[0u] = word[0];                             // ClusterID
    args[1u] = band(word[1], iconst(1u));           // ClusterFlags
    args[2u] = bor(triangle_count,                  // TriangleCount
                   builder.create_bin_op(luisa::dxil::BinaryOp::Shl, vertex_count,
                                         iconst(16u)));// UniqueVertexIndexCount
    args[3u] = band(word[3], iconst(0xc0ffffffu));  // BaseGeometryIndexAndFlags
    args[4u] = zero;                                // OpacityMicromapBaseLocation
    args[5u] = bor(vertex_buffer_stride,            // VertexBufferStride
                   builder.create_bin_op(luisa::dxil::BinaryOp::Shl,
                                         index_buffer_stride,
                                         iconst(16u)));// IndexBufferStride
    args[6u] = bor(opacity_index_buffer_stride,     // OpacityMicromapIndexBufferStride
                   builder.create_bin_op(luisa::dxil::BinaryOp::Shl,
                                         geometry_buffer_stride,
                                         iconst(16u)));// GeometryIndexAndFlagsArrayStride
    args[7u] = truncate_bits;                       // PositionTruncateBitCount | padding
    args[8u] = word[8];                             // VertexBuffer (lo)
    args[9u] = word[9];                             // VertexBuffer (hi)
    args[10u] = word[6];                            // IndexBuffer (lo)
    args[11u] = word[7];                            // IndexBuffer (hi)
    args[12u] = word[10];                           // GeometryIndexAndFlagsArray (lo)
    args[13u] = word[11];                           // GeometryIndexAndFlagsArray (hi)
    args[14u] = zero;                               // GeometryIndexAndFlagsIndexBuffer (lo)
    args[15u] = zero;                               // GeometryIndexAndFlagsIndexBuffer (hi)
    args[16u] = word[12];                           // OpacityMicromapArray (lo)
    args[17u] = word[13];                           // OpacityMicromapArray (hi)
    args[18u] = word[14];                           // OpacityMicromapIndexBuffer (lo)
    args[19u] = word[15];                           // OpacityMicromapIndexBuffer (hi)

    // `destination = pool_base + (uint64)id * (uint64)_ClasStride`, computed with
    // pure `i32` arithmetic: four 16x16 partial products for the widening multiply
    // (`p0..p3` are at most `0xfffe0001`, so `mid_lo <= 0x2fffd` and
    // `prod_hi <= 0xffffffff` - the high word never overflows), then a 64-bit add
    // with an explicit carry.
    auto multiplicand_lo = band(thread_id, iconst(0xffffu));
    auto multiplicand_hi = builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                 thread_id, iconst(16u));
    auto multiplier_lo = band(clas_stride, iconst(0xffffu));
    auto multiplier_hi = builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                               clas_stride, iconst(16u));
    auto p0 = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, multiplicand_lo,
                                    multiplier_lo);
    auto p1 = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, multiplicand_lo,
                                    multiplier_hi);
    auto p2 = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, multiplicand_hi,
                                    multiplier_lo);
    auto p3 = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, multiplicand_hi,
                                    multiplier_hi);
    auto middle = builder.create_bin_op(
        luisa::dxil::BinaryOp::Add,
        builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                              builder.create_bin_op(luisa::dxil::BinaryOp::LShr, p0,
                                                    iconst(16u)),
                              band(p1, iconst(0xffffu))),
        band(p2, iconst(0xffffu)));
    auto product_lo = bor(band(p0, iconst(0xffffu)),
                          builder.create_bin_op(luisa::dxil::BinaryOp::Shl, middle,
                                                iconst(16u)));
    auto product_hi = builder.create_bin_op(
        luisa::dxil::BinaryOp::Add,
        builder.create_bin_op(luisa::dxil::BinaryOp::Add, p3,
                              builder.create_bin_op(luisa::dxil::BinaryOp::LShr, p1,
                                                    iconst(16u))),
        builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                              builder.create_bin_op(luisa::dxil::BinaryOp::LShr, p2,
                                                    iconst(16u)),
                              builder.create_bin_op(luisa::dxil::BinaryOp::LShr, middle,
                                                    iconst(16u))));
    auto destination_lo = builder.create_bin_op(luisa::dxil::BinaryOp::Add, pool_base_lo,
                                                product_lo);
    auto carry = builder.create_cast(luisa::dxil::CastOp::ZExt,
                                     ult(destination_lo, pool_base_lo), i32);
    auto destination_hi = builder.create_bin_op(
        luisa::dxil::BinaryOp::Add,
        builder.create_bin_op(luisa::dxil::BinaryOp::Add, pool_base_hi, product_hi),
        carry);
    builder.create_buffer_store(addresses_handle, thread_id, zero,
                                std::array<luisa::dxil::ValueId, 4u>{
                                    destination_lo, destination_hi,
                                    luisa::dxil::ValueId{}, luisa::dxil::ValueId{}},
                                0x3u, i32);
    builder.create_cond_branch(eq(format, zero), uint8_block, dispatch_block);

    builder.set_build_point(dispatch_block);
    builder.create_cond_branch(eq(format, iconst(1u)), uint16_block, uint32_block);

    // `InterlockedAdd(_Counts[format], 1u, slot); _Args[slot] = dst;
    //  _Destinations[slot] = destination;`
    auto emit_format_output = [&](luisa::dxil::ValueId args_handle,
                                  luisa::dxil::ValueId destinations_handle,
                                  uint32_t format_index) noexcept {
        // The structured-buffer atomic coordinate is `{index, byte offset, undef}`,
        // exactly the shape `atomic.cpp` emits for a word slot (`slot.coord()`), and
        // the pre-increment value is the destination slot index.
        std::array<luisa::dxil::ValueId, 3u> coord{iconst(format_index), zero,
                                                   luisa::dxil::ValueId{}};
        auto slot = builder.create_atomic_bin_op(counts_handle, luisa::dxil::AtomicOp::Add,
                                                 coord, iconst(1u));
        for (auto chunk = 0u; chunk < 5u; ++chunk) {
            std::array<luisa::dxil::ValueId, 4u> words{
                args[chunk * 4u + 0u], args[chunk * 4u + 1u],
                args[chunk * 4u + 2u], args[chunk * 4u + 3u]};
            builder.create_buffer_store(args_handle, slot, iconst(chunk * 16u),
                                        words, 0xfu, i32);
        }
        builder.create_buffer_store(destinations_handle, slot, zero,
                                    std::array<luisa::dxil::ValueId, 4u>{
                                        destination_lo, destination_hi,
                                        luisa::dxil::ValueId{},
                                        luisa::dxil::ValueId{}},
                                    0x3u, i32);
        builder.create_branch(exit_block);
    };
    builder.set_build_point(uint8_block);
    emit_format_output(args_handles[0u], destinations_handles[0u], 0u);
    builder.set_build_point(uint16_block);
    emit_format_output(args_handles[1u], destinations_handles[1u], 1u);
    builder.set_build_point(uint32_block);
    emit_format_output(args_handles[2u], destinations_handles[2u], 2u);

    builder.set_build_point(exit_block);
    builder.create_return();

    finish_artifact(artifact, builder, "cluster_build_info");
    return artifact;
}

DxilBuiltinArtifact build_native_builtin_accel_archive_checksum(const DxilTarget &target) noexcept {
    DxilBuiltinArtifact artifact;
    artifact.builtin_id = luisa::string{"accel_archive_checksum"};
    artifact.codegen_abi_version = kDxilCodegenAbiVersion;
    artifact.required_shader_model = target.max_shader_model;
    // The kernel is a pure `i32` permutation: no 64-bit, 16-bit or wave feature.
    artifact.required_target_features = DxilTargetFeatureMask::None;
    artifact.block_size = luisa::uint3{256u, 1u, 1u};
    if (!target.validate()) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "target",
                       luisa::format("invalid DxilTarget: {}", target.validate_reason()));
        return artifact;
    }
    // The manifest is the exact binding list `dx_accel_archive_ext.cpp` binds: the
    // five root constants (`b0`), the source byte address buffer (`t0`) and the
    // 16-byte hash accumulator (`u0`), all in space 0 with size 1. A raw byte
    // buffer is declared with the structured-buffer binding kind, exactly like
    // every other byte buffer of this backend (`RootSigLayout` decides the raw view).
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u, 0u, 1u});
    artifact.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u, 0u, 1u});

    luisa::dxil::Builder builder{target.max_shader_model, "accel_archive_checksum"};
    auto i32 = builder.make_int_type(32u);

    // `b0, space 0`: `{ uint total_words, tail_mask, base_byte_offset, start_word,
    // grid_stride; }`, padded to two 16-byte constant registers, which is exactly
    // the `row 0`/`row 1` pair the kernel reads below.
    std::array<luisa::dxil::TypeId, 5u> params_members{i32, i32, i32, i32, i32};
    auto params_layout = builder.make_struct_type(
        luisa::span<const luisa::dxil::TypeId>{params_members.data(), params_members.size()},
        "accel_archive_checksum_params_layout");
    luisa::dxil::CBufferDesc params;
    params.name = luisa::string{"Params"};
    params.struct_type = params_layout;
    params.size_in_bytes = 32u;
    params.reg_slot = 0u;
    params.reg_space = 0u;
    params.range_size = 1u;
    auto params_resource = builder.add_cbuffer(params);

    // `t0, space 0`: the serialized archive payload as one raw byte image.
    luisa::dxil::SRVDesc source;
    source.name = luisa::string{"src_buf"};
    source.kind = luisa::dxil::ResourceKind::RawBuffer;
    source.comp_type = luisa::dxil::CompType::I32;
    source.reg_slot = 0u;
    source.reg_space = 0u;
    source.range_size = 1u;
    auto source_resource = builder.add_srv(source);

    // `u0, space 0`: the 16-byte checksum accumulator (`4 x u32` lanes).
    luisa::dxil::UAVDesc destination;
    destination.name = luisa::string{"out_hash"};
    destination.kind = luisa::dxil::ResourceKind::RawBuffer;
    destination.comp_type = luisa::dxil::CompType::I32;
    destination.reg_slot = 0u;
    destination.reg_space = 0u;
    destination.range_size = 1u;
    auto destination_resource = builder.add_uav(destination);
    if (!params_resource || !source_resource || !destination_resource) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to declare the accel_archive_checksum resources");
        return artifact;
    }

    // The four reduction lanes as one `[256 x i32]` thread-group array each, in
    // address space 3, named exactly like the source kernel's `s0..s3`.
    auto tgsm_array = builder.make_array_type(i32, 256u);
    std::array<luisa::dxil::ValueId, 4u> lanes{};
    for (auto i = 0u; i < 4u; ++i) {
        lanes[i] = builder.add_group_shared_global(
            tgsm_array, luisa::format("s{}", i), 4u);
        if (!lanes[i]) {
            add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                           "failed to declare the accel_archive_checksum thread-group "
                           "reduction arrays");
            return artifact;
        }
    }

    auto void_type = builder.make_void_type();
    auto function_type = builder.make_function_type(
        void_type, luisa::span<const luisa::dxil::TypeId>{});
    auto entry_function = builder.make_function(function_type, "main");
    auto entry_block = builder.make_block(entry_function, "entry");
    auto exit_block = builder.make_block(entry_function, "exit");
    if (!entry_function || !entry_block || !exit_block) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the accel_archive_checksum DXIL entry point");
        return artifact;
    }
    builder.set_build_point(entry_block);
    builder.set_entry_function(entry_function, "main");
    builder.set_compute_props(artifact.block_size, target.default_wave_size);

    auto annotate = [&](luisa::dxil::ValueId handle,
                        const luisa::dxil::ResourcePropertiesDesc &props)
        -> luisa::dxil::ValueId {
        if (!target.max_shader_model.at_least(6u, 6u)) { return handle; }
        return builder.annotate_handle(handle, props);
    };
    auto params_handle = builder.create_resource_handle(params_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::CBuffer;
        props.kind = luisa::dxil::ResourceKind::CBuffer;
        params_handle = annotate(params_handle, props);
    }
    auto source_handle = builder.create_resource_handle(source_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::SRV;
        props.kind = luisa::dxil::ResourceKind::RawBuffer;
        source_handle = annotate(source_handle, props);
    }
    auto destination_handle = builder.create_resource_handle(destination_resource);
    {
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::UAV;
        props.kind = luisa::dxil::ResourceKind::RawBuffer;
        destination_handle = annotate(destination_handle, props);
    }
    if (!params_handle || !source_handle || !destination_handle) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to create the accel_archive_checksum resource handles");
        return artifact;
    }
    auto iconst = [&](uint32_t value) noexcept {
        return builder.make_int_constant(32u, value);
    };
    auto zero = iconst(0u);
    auto lane_value = [&](luisa::dxil::ValueId aggregate, uint32_t element) noexcept {
        std::array<uint32_t, 1u> element_index{element};
        return builder.create_extract_value(
            aggregate, luisa::span<const uint32_t>{element_index.data(), element_index.size()});
    };
    // `gtid.x : SV_GroupThreadID` and `dtid.x : SV_DispatchThreadID`.
    auto group_thread_id = builder.create_dxil_op(
        luisa::dxil::DxilOpCode::ThreadIdInGroup, i32,
        luisa::span<const luisa::dxil::ValueId>{&zero, 1u}, "dx.op.threadIdInGroup");
    auto thread_id = builder.create_dxil_op(
        luisa::dxil::DxilOpCode::ThreadId, i32,
        luisa::span<const luisa::dxil::ValueId>{&zero, 1u}, "dx.op.threadId");
    auto row0 = builder.create_cbuffer_load_legacy(params_handle, iconst(0u), i32);
    auto row1 = builder.create_cbuffer_load_legacy(params_handle, iconst(1u), i32);
    if (!group_thread_id || !thread_id || !row0 || !row1) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to read the accel_archive_checksum dispatch state");
        return artifact;
    }
    auto total_words = lane_value(row0, 0u);
    auto tail_mask = lane_value(row0, 1u);
    auto base_byte_offset = lane_value(row0, 2u);
    auto start_word = lane_value(row0, 3u);
    auto grid_stride = lane_value(row1, 0u);
    auto start_index = builder.create_bin_op(
        luisa::dxil::BinaryOp::Add, start_word, thread_id);

    // `for (uint idx = start_word + dtid.x; idx < total_words; idx += grid_stride)`
    auto pre_loop_block = builder.build_point();
    luisa::dxil::Builder::Loop loop{builder, "checksum_words"};
    auto index_phi = builder.create_phi(i32, 2u, "idx");
    std::array<luisa::dxil::ValueId, 4u> accumulator_phi{};
    for (auto i = 0u; i < 4u; ++i) {
        accumulator_phi[i] = builder.create_phi(
            i32, 2u, luisa::format("acc{}", i));
    }
    auto in_range = builder.create_cmp(luisa::dxil::CmpPred::ICmpULT,
                                       index_phi, total_words);
    loop.make_begin_body(in_range);

    auto byte_offset = builder.create_bin_op(
        luisa::dxil::BinaryOp::Add, base_byte_offset,
        builder.create_bin_op(luisa::dxil::BinaryOp::Mul, index_phi, iconst(4u)));
    auto loaded = builder.create_raw_buffer_load(
        source_handle, byte_offset, luisa::dxil::ValueId{}, 0x1u, 4u, i32);
    if (!loaded) {
        add_diagnostic(artifact, DxilDiagnosticSeverity::Error, "build",
                       "failed to emit the accel_archive_checksum source load");
        return artifact;
    }
    auto word = lane_value(loaded, 0u);
    // `if (idx + 1u == total_words) { w &= tail_mask; }` as one branchless select,
    // which keeps the loop a single block.
    auto is_tail = builder.create_cmp(
        luisa::dxil::CmpPred::ICmpEQ,
        builder.create_bin_op(luisa::dxil::BinaryOp::Add, index_phi, iconst(1u)),
        total_words);
    auto mixed_word = builder.create_select(
        is_tail,
        builder.create_bin_op(luisa::dxil::BinaryOp::And, word, tail_mask),
        word);
    // x = w ^ (idx * 0x9E3779B1u + 0x85EBCA6Bu), then the 32-bit avalanche.
    auto x = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, mixed_word,
        builder.create_bin_op(
            luisa::dxil::BinaryOp::Add,
            builder.create_bin_op(luisa::dxil::BinaryOp::Mul, index_phi, iconst(0x9E3779B1u)),
            iconst(0x85EBCA6Bu)));
    x = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, x,
        builder.create_bin_op(luisa::dxil::BinaryOp::LShr, x, iconst(16u)));
    x = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, x, iconst(0x7FEB352Du));
    x = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, x,
        builder.create_bin_op(luisa::dxil::BinaryOp::LShr, x, iconst(15u)));
    x = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, x, iconst(0x846CA68Bu));
    x = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, x,
        builder.create_bin_op(luisa::dxil::BinaryOp::LShr, x, iconst(16u)));
    // y = (w + 0x27D4EB2Du) ^ ((idx ^ 0xA5A55A5Au) * 0xC2B2AE35u), then its own
    // avalanche (note the 13-bit middle shift).
    auto y = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor,
        builder.create_bin_op(luisa::dxil::BinaryOp::Add, mixed_word, iconst(0x27D4EB2Du)),
        builder.create_bin_op(
            luisa::dxil::BinaryOp::Mul,
            builder.create_bin_op(luisa::dxil::BinaryOp::Xor, index_phi, iconst(0xA5A55A5Au)),
            iconst(0xC2B2AE35u)));
    y = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, y,
        builder.create_bin_op(luisa::dxil::BinaryOp::LShr, y, iconst(16u)));
    y = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, y, iconst(0x85EBCA6Bu));
    y = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, y,
        builder.create_bin_op(luisa::dxil::BinaryOp::LShr, y, iconst(13u)));
    y = builder.create_bin_op(luisa::dxil::BinaryOp::Mul, y, iconst(0xC2B2AE35u));
    y = builder.create_bin_op(
        luisa::dxil::BinaryOp::Xor, y,
        builder.create_bin_op(luisa::dxil::BinaryOp::LShr, y, iconst(16u)));
    // a0 += x; a1 ^= x; a2 += y; a3 ^= y;
    std::array<luisa::dxil::ValueId, 4u> next_accumulator{
        builder.create_bin_op(luisa::dxil::BinaryOp::Add, accumulator_phi[0u], x),
        builder.create_bin_op(luisa::dxil::BinaryOp::Xor, accumulator_phi[1u], x),
        builder.create_bin_op(luisa::dxil::BinaryOp::Add, accumulator_phi[2u], y),
        builder.create_bin_op(luisa::dxil::BinaryOp::Xor, accumulator_phi[3u], y)};
    loop.make_continue();
    auto next_index = builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                             index_phi, grid_stride);
    loop.make_back_edge();
    builder.add_phi_incoming(index_phi, start_index, pre_loop_block);
    builder.add_phi_incoming(index_phi, next_index, loop.latch_block());
    for (auto i = 0u; i < 4u; ++i) {
        builder.add_phi_incoming(accumulator_phi[i], zero, pre_loop_block);
        builder.add_phi_incoming(accumulator_phi[i], next_accumulator[i],
                                 loop.latch_block());
    }

    // `s0..s3[gtid.x] = a0..a3; GroupMemoryBarrierWithGroupSync();`
    auto tgsm_slot = [&](luisa::dxil::ValueId array, luisa::dxil::ValueId index) noexcept {
        std::array<luisa::dxil::ValueId, 2u> indices{zero, index};
        return builder.create_gep(tgsm_array, array,
                                 luisa::span<const luisa::dxil::ValueId>{
                                     indices.data(), indices.size()});
    };
    auto group_sync = [&] {
        // `GroupMemoryBarrierWithGroupSync()` == sync + TGSM fence.
        builder.create_barrier(luisa::dxil::BarrierMode::SyncThreadGroup |
                               luisa::dxil::BarrierMode::TGSMFence);
    };
    for (auto i = 0u; i < 4u; ++i) {
        builder.create_store(accumulator_phi[i], tgsm_slot(lanes[i], group_thread_id), 4u);
    }
    group_sync();

    // Unrolled tree reduction: for stride = 128, 64, 32, 16, 8, 4, 2, 1 emit
    //   if (tid < stride) { s0[tid] += s0[tid + stride]; s1[tid] ^= ...; ... }
    // followed by one group barrier in the merge block, so the whole reduction is
    // eight uniform, fully unrolled steps.
    for (auto stride : {128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
        auto then_block = builder.make_block(
            entry_function, luisa::format("reduce{}.then", stride));
        auto merge_block = builder.make_block(
            entry_function, luisa::format("reduce{}.merge", stride));
        auto in_range_stride = builder.create_cmp(
            luisa::dxil::CmpPred::ICmpULT, group_thread_id, iconst(stride));
        builder.create_cond_branch(in_range_stride, then_block, merge_block);
        builder.set_build_point(then_block);
        auto partner = builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                             group_thread_id, iconst(stride));
        constexpr luisa::dxil::BinaryOp kAccumulateOp[4u]{
            luisa::dxil::BinaryOp::Add, luisa::dxil::BinaryOp::Xor,
            luisa::dxil::BinaryOp::Add, luisa::dxil::BinaryOp::Xor};
        for (auto i = 0u; i < 4u; ++i) {
            auto here = tgsm_slot(lanes[i], group_thread_id);
            auto there = tgsm_slot(lanes[i], partner);
            auto lhs = builder.create_load(here, 4u);
            auto rhs = builder.create_load(there, 4u);
            builder.create_store(builder.create_bin_op(kAccumulateOp[i], lhs, rhs),
                                 here, 4u);
        }
        builder.create_branch(merge_block);
        builder.set_build_point(merge_block);
        group_sync();
    }

    // `if (tid == 0u) { InterlockedAdd/Xor(out_hash, 0/4/8/12, s0..s3[0]); }`
    auto hash_then = builder.make_block(entry_function, "hash.then");
    auto hash_merge = builder.make_block(entry_function, "hash.merge");
    builder.create_cond_branch(
        builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, group_thread_id, zero),
        hash_then, hash_merge);
    builder.set_build_point(hash_then);
    constexpr luisa::dxil::AtomicOp kHashOp[4u]{
        luisa::dxil::AtomicOp::Add, luisa::dxil::AtomicOp::Xor,
        luisa::dxil::AtomicOp::Add, luisa::dxil::AtomicOp::Xor};
    for (auto i = 0u; i < 4u; ++i) {
        auto value = builder.create_load(tgsm_slot(lanes[i], zero), 4u);
        // The raw-buffer atomic coordinate is `{ byte offset, undef, undef }`,
        // exactly the shape `atomic.cpp` emits for a byte-addressed slot.
        std::array<luisa::dxil::ValueId, 3u> coord{
            iconst(i * 4u), luisa::dxil::ValueId{}, luisa::dxil::ValueId{}};
        builder.create_atomic_bin_op(destination_handle, kHashOp[i], coord, value);
    }
    builder.create_branch(hash_merge);
    builder.set_build_point(hash_merge);
    builder.create_branch(exit_block);

    builder.set_build_point(exit_block);
    builder.create_return();

    finish_artifact(artifact, builder, "accel_archive_checksum");
    return artifact;
}

}// namespace lc::dxil