// Boost.UT test suite for the public luisa::dxil::Builder facade
// (src/ext/dxil_builder).
//
// Coverage (see src/ext/dxil_builder/plans/06_verification_and_test_plan.md §1.1):
//   1  worked_example_rwbuffer_compute          - cs_6_0 RWBuffer<float> store
//   2  opt_levels_o0_to_o3_parity               - O0/O1/O2/O3 pipeline parity
//   3  graphics_vs_ps_signatures_and_viewid     - vs_6_0 / ps_6_0 signatures
//   4  cbuffer_srv_uav_sampler_resources        - cs_6_5 legacy + cs_6_6 heaps
//   5  structured_control_flow_and_phi          - cs_6_2 if/loop/switch/phi/TGSM/f16
//   6  wave_ops_and_precise_propagation         - cs_6_5 wave ops + precise FP
//   7  root_signature_embedding_and_validation  - RTS0 part + metadata stripping
//   8  raytracing_library_rdat                  - lib_6_3 RDAT + subobjects
//   9  disassemble_roundtrip_annotations        - annotated text + raw bitcode
//  10  invalid_ir_diagnostics_no_throw          - hard-failure contract
//  11  parallel_fiber_and_thread_safety         - byte identical concurrent builds
//  12  external_dxil_dll_oracle                 - Microsoft dxil.dll (@Windows)
//  13  gpu_native_shader_dx_smoke               - D3D12 NativeShaderExt (--gpu)
//
// The translation unit only includes public headers: no LLVM, DXC or Win32
// header is visible, and the whole file stays inside the project's no-throw
// boundary (failures are reported through BuildResult / ValidationResult /
// DisassembleResult diagnostics).

#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <luisa/core/basic_types.h>
#include <luisa/core/clock.h>
#include <luisa/core/dynamic_module.h>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/vstl/hash_map.h>
#if defined(_WIN32)
#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#endif

#include <dxil_builder/dxil_builder.h>

using namespace luisa;
using namespace luisa::dxil;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

// ===========================================================================
// Small text / byte helpers (no <windows.h> or <dxcapi.h> anywhere)
// ===========================================================================

[[nodiscard]] bool contains(luisa::string_view text, luisa::string_view needle) noexcept {
    return text.find(needle) != luisa::string_view::npos;
}

template<typename T, size_t N>
[[nodiscard]] luisa::span<const T> span_of(const std::array<T, N> &values) noexcept {
    return luisa::span<const T>{values.data(), N};
}

[[nodiscard]] luisa::string_view view_of(const luisa::vector<std::byte> &bytes) noexcept {
    return luisa::string_view{reinterpret_cast<const char *>(bytes.data()), bytes.size()};
}

[[nodiscard]] uint32_t u32_at(luisa::span<const std::byte> bytes, size_t offset) noexcept {
    if (offset + 4u > bytes.size()) { return 0u; }
    auto byte_at = [&bytes](size_t i) noexcept {
        return static_cast<uint32_t>(std::to_integer<uint8_t>(bytes[i]));
    };
    return byte_at(offset) |
           (byte_at(offset + 1u) << 8u) |
           (byte_at(offset + 2u) << 16u) |
           (byte_at(offset + 3u) << 24u);
}

[[nodiscard]] uint32_t fourcc_of(const char *code) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(code[0])) |
           (static_cast<uint32_t>(static_cast<uint8_t>(code[1])) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(code[2])) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(code[3])) << 24u);
}

// On-disk DXBC framing (little endian):
//   0   u32  HeaderFourCC ('DXBC')
//   4   u8   Hash[16]
//   20  u16  Version.Major, u16 Version.Minor
//   24  u32  ContainerSizeInBytes
//   28  u32  PartCount
//   32  u32  PartOffset[PartCount]  (offsets of DxilPartHeader records)
// A DxilPartHeader is {u32 PartFourCC; u32 PartSize;} followed by the payload.
constexpr size_t kContainerFixedHeaderSize = 32u;
constexpr size_t kContainerHashOffset = 4u;
constexpr size_t kContainerHashSize = 16u;
constexpr size_t kContainerPartCountOffset = 28u;

[[nodiscard]] bool is_dxbc_container(luisa::span<const std::byte> bytes) noexcept {
    return bytes.size() >= kContainerFixedHeaderSize &&
           u32_at(bytes, 0u) == fourcc_of("DXBC");
}

[[nodiscard]] bool container_has_part(luisa::span<const std::byte> bytes,
                                      const char *fourcc) noexcept {
    if (!is_dxbc_container(bytes)) { return false; }
    auto part_count = u32_at(bytes, kContainerPartCountOffset);
    if (part_count == 0u || part_count > 512u) { return false; }
    auto table_end = kContainerFixedHeaderSize + static_cast<size_t>(part_count) * 4u;
    if (table_end > bytes.size()) { return false; }
    auto wanted = fourcc_of(fourcc);
    for (auto i = 0u; i < part_count; i++) {
        auto offset = u32_at(bytes, kContainerFixedHeaderSize + static_cast<size_t>(i) * 4u);
        if (static_cast<size_t>(offset) + 8u > bytes.size()) { continue; }
        if (u32_at(bytes, offset) == wanted) { return true; }
    }
    return false;
}

[[nodiscard]] bool container_hash_is_non_zero(luisa::span<const std::byte> bytes) noexcept {
    if (bytes.size() < kContainerHashOffset + kContainerHashSize) { return false; }
    for (auto i = 0u; i < kContainerHashSize; i++) {
        if (std::to_integer<uint8_t>(bytes[kContainerHashOffset + i]) != 0u) { return true; }
    }
    return false;
}

[[nodiscard]] std::array<std::byte, kContainerHashSize>
container_hash_bytes(luisa::span<const std::byte> bytes) noexcept {
    std::array<std::byte, kContainerHashSize> result{};
    if (bytes.size() >= kContainerHashOffset + kContainerHashSize) {
        std::copy_n(bytes.begin() + kContainerHashOffset, kContainerHashSize,
                    result.begin());
    }
    return result;
}

// Counts real IR lines of a textual DXIL dump (comments, metadata and the
// bitcode's boilerplate prologue are ignored).
[[nodiscard]] size_t count_ir_lines(luisa::string_view text) noexcept {
    size_t count = 0u;
    size_t pos = 0u;
    while (pos < text.size()) {
        auto end = text.find('\n', pos);
        if (end == luisa::string_view::npos) { end = text.size(); }
        auto begin = pos;
        pos = end + 1u;
        while (begin < end && (text[begin] == ' ' || text[begin] == '\t' ||
                               text[begin] == '\r')) {
            ++begin;
        }
        auto line = text.substr(begin, end - begin);
        if (line.empty()) { continue; }
        if (line.front() == ';' || line.front() == '}' || line.front() == '!') { continue; }
        if (line.starts_with("declare ") || line.starts_with("define ") ||
            line.starts_with("attributes #") || line.starts_with("target ") ||
            line.starts_with("source_filename") || line.starts_with("uselistorder")) {
            continue;
        }
        if (line.front() == '%') { continue; }// named type definitions
        count++;
    }
    return count;
}

[[nodiscard]] size_t count_occurrences(luisa::string_view text,
                                       luisa::string_view needle) noexcept {
    if (needle.empty()) { return 0u; }
    size_t count = 0u;
    size_t pos = 0u;
    while ((pos = text.find(needle, pos)) != luisa::string_view::npos) {
        count++;
        pos += needle.size();
    }
    return count;
}

[[nodiscard]] luisa::string_view text_of(const DisassembleResult &result) noexcept {
    return luisa::string_view{result.text.data(), result.text.size()};
}

[[nodiscard]] luisa::string_view view_of(const luisa::string &text) noexcept {
    return luisa::string_view{text.data(), text.size()};
}

[[nodiscard]] bool same_bytes(const luisa::vector<std::byte> &lhs,
                             const luisa::vector<std::byte> &rhs) noexcept {
    return lhs.size() == rhs.size() &&
           (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0);
}

// ===========================================================================
// External dxil.dll oracle registry
// ===========================================================================
//
// Tests 1..8 publish their containers so the (Windows-only) external validator
// oracle can re-check them against Microsoft's signed dxil.dll.

struct OracleSample {
    luisa::string label;
    luisa::vector<std::byte> container;
};

luisa::vector<OracleSample> g_oracle_samples;

void publish_sample(luisa::string_view label,
                    const luisa::vector<std::byte> &container) noexcept {
    if (container.empty()) { return; }
    g_oracle_samples.push_back(
        OracleSample{luisa::string{label.data(), label.size()}, container});
}

luisa::filesystem::path g_executable_directory;

// ===========================================================================
// Shader construction helpers
// ===========================================================================

[[nodiscard]] FunctionId add_entry_function(Builder &builder,
                                            luisa::string_view name,
                                            BlockId &out_entry) noexcept {
    auto void_type = builder.make_void_type();
    auto function_type = builder.make_function_type(void_type, luisa::span<const TypeId>{});
    auto function = builder.make_function(function_type, name);
    out_entry = builder.make_block(function, "entry");
    builder.set_build_point(out_entry);
    return function;
}

[[nodiscard]] ResourceId add_raw_uav(Builder &builder, luisa::string_view name,
                                     uint32_t slot) noexcept {
    UAVDesc desc;
    desc.name = luisa::string{name.data(), name.size()};
    desc.kind = ResourceKind::RawBuffer;
    desc.comp_type = CompType::U32;
    desc.reg_slot = slot;
    desc.range_size = 1u;
    return builder.add_uav(desc);
}

// ---- Test 1: the workflow showcase shader ---------------------------------
//
//   RWBuffer<float> output : register(u0);
//   [numthreads(64,1,1)] void main() { output[tid.x] = (float)tid.x * 2.0f; }

[[nodiscard]] BuildResult build_worked_example(const BuildOptions &options = {}) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "worked_example"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);

    UAVDesc uav;
    uav.name = "output";
    uav.kind = ResourceKind::TypedBuffer;
    uav.comp_type = CompType::F32;
    uav.reg_slot = 0u;
    uav.range_size = 1u;
    auto resource = builder.add_uav(uav);
    auto handle = builder.create_resource_handle(resource);

    auto tid = builder.create_thread_id(0u);
    auto tid_as_float = builder.create_cast(CastOp::UIToFP, tid, f32);
    auto scale = builder.make_float_constant(2.0f);
    auto value = builder.create_bin_op(BinaryOp::FMul, tid_as_float, scale);
    // A typed UAV store must write all four components (DXC replicates the value
    // of `RWBuffer<float>` exactly like this, with a 0b1111 write mask).
    builder.create_buffer_store(handle, tid, ValueId{},
                                std::array<ValueId, 4u>{value, value, value, value},
                                0xFu, f32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    return builder.build(options);
}

// ---- Test 2: O0..O3 parity shader ----------------------------------------
//
// Redundant arithmetic on an alloca-promoted local, a dead `if (false)` arm, an
// unused second UAV and a fully unrollable 4-iteration loop.

[[nodiscard]] BuildResult build_opt_parity_shader(OptLevel opt_level) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "opt_parity"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto i32 = builder.make_int_type(32u);

    auto live = add_raw_uav(builder, "live", 0u);
    auto dead = add_raw_uav(builder, "dead", 1u);
    (void)dead;// declared but never turned into a handle -> must vanish at O1+

    auto live_handle = builder.create_resource_handle(live);
    auto tid = builder.create_thread_id(0u);

    // Stack local promoted by the pre-canonicalization mem2reg pass.
    auto slot = builder.create_alloca(i32, ValueId{}, 4u, "slot");
    auto three = builder.make_int_constant(32u, 3u);
    auto seed = builder.create_bin_op(BinaryOp::Mul, tid, three);
    builder.create_store(seed, slot, 4u);
    auto local = builder.create_load(slot, 4u);

    // Redundant arithmetic: (a*2 + a*2) - a*4 == 0.
    auto two = builder.make_int_constant(32u, 2u);
    auto four = builder.make_int_constant(32u, 4u);
    auto lhs = builder.create_bin_op(BinaryOp::Mul, local, two);
    auto rhs = builder.create_bin_op(BinaryOp::Mul, local, two);
    auto sum = builder.create_bin_op(BinaryOp::Add, lhs, rhs);
    auto scaled = builder.create_bin_op(BinaryOp::Mul, local, four);
    auto folded = builder.create_bin_op(BinaryOp::Sub, sum, scaled);

    // Dead branch: `if (false) { store }`.
    auto never = builder.make_bool_constant(false);
    {
        Builder::If guarded{builder, never};
        builder.create_buffer_store(live_handle, tid, ValueId{},
                                    std::array<ValueId, 4u>{scaled, ValueId{}, ValueId{}, ValueId{}},
                                    0x1u, i32);
    }

    // `[unroll]` loop: s = sum_{i<4} i, with header PHIs.
    ValueId loop_sum{};
    auto loop_preheader = builder.build_point();
    {
        Builder::Loop loop{builder, "unroll"};
        auto index = builder.create_phi(i32, 2u, "i");
        auto accumulator = builder.create_phi(i32, 2u, "acc");
        auto zero = builder.make_int_constant(32u, 0u);
        auto trip = builder.make_int_constant(32u, 4u);
        builder.add_phi_incoming(index, zero, loop_preheader);
        builder.add_phi_incoming(accumulator, zero, loop_preheader);
        auto cond = builder.create_cmp(CmpPred::ICmpULT, index, trip);
        loop.make_begin_body(cond);
        auto next_accumulator = builder.create_bin_op(BinaryOp::Add, accumulator, index);
        builder.add_phi_incoming(accumulator, next_accumulator, loop.body_block());
        loop.make_continue();
        auto one = builder.make_int_constant(32u, 1u);
        auto next_index = builder.create_bin_op(BinaryOp::Add, index, one);
        builder.add_phi_incoming(index, next_index, loop.latch_block());
        loop.make_back_edge(LoopUnrollHint::Full);
        loop_sum = accumulator;
    }

    auto combined = builder.create_bin_op(BinaryOp::Add, folded, loop_sum);
    builder.create_raw_buffer_store(
        live_handle, tid, ValueId{},
        std::array<ValueId, 4u>{combined, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, i32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);

    BuildOptions options;
    options.opt_level = opt_level;
    options.run_mem2reg_before_canon = true;
    return builder.build(options);
}

// ---- Test 3: vertex / pixel shaders --------------------------------------

[[nodiscard]] SignatureElementDesc make_semantic(
    luisa::string_view name, SemanticKind kind, uint32_t semantic_index,
    uint32_t columns,
    InterpolationMode interp_mode = InterpolationMode::Undefined) noexcept {
    SignatureElementDesc desc;
    desc.semantic_name = luisa::string{name.data(), name.size()};
    desc.semantic_index = semantic_index;
    desc.kind = kind;
    desc.comp_type = CompType::F32;
    desc.interp_mode = interp_mode;
    desc.rows = 1u;
    desc.cols = columns;
    return desc;
}

[[nodiscard]] BuildResult build_vertex_shader() noexcept {
    Builder builder{ShaderModel::vs(6u, 0u), "vs_signature"};
    BlockId entry{};
    auto function = add_entry_function(builder, "vs_main", entry);
    auto position_in = builder.add_input_signature_element(
        make_semantic("SV_Position", SemanticKind::Position, 0u, 4u));
    auto uv_in = builder.add_input_signature_element(
        make_semantic("TEXCOORD", SemanticKind::Arbitrary, 0u, 2u));
    auto position_out = builder.add_output_signature_element(
        make_semantic("SV_Position", SemanticKind::Position, 0u, 4u));
    auto uv_out = builder.add_output_signature_element(
        make_semantic("TEXCOORD", SemanticKind::Arbitrary, 0u, 2u));
    expect(builder.pack_signatures());

    auto zero = builder.make_int_constant(32u, 0u);
    for (auto column = 0u; column < 4u; column++) {
        auto value = builder.create_load_input(position_in, zero,
                                               static_cast<uint8_t>(column));
        builder.create_store_output(position_out, zero,
                                    static_cast<uint8_t>(column), value);
    }
    for (auto column = 0u; column < 2u; column++) {
        auto value = builder.create_load_input(uv_in, zero,
                                               static_cast<uint8_t>(column));
        builder.create_store_output(uv_out, zero,
                                    static_cast<uint8_t>(column), value);
    }
    builder.create_return();
    builder.set_entry_function(function, "vs_main");

    BuildOptions options;
    options.emit_reflection = true;// STAT part -> ViewID dependency tables
    return builder.build(options);
}

[[nodiscard]] BuildResult build_pixel_shader() noexcept {
    Builder builder{ShaderModel::ps(6u, 0u), "ps_signature"};
    BlockId entry{};
    auto function = add_entry_function(builder, "ps_main", entry);

    auto position_in = builder.add_input_signature_element(
        make_semantic("SV_Position", SemanticKind::Position, 0u, 4u));
    auto uv_in = builder.add_input_signature_element(
        make_semantic("TEXCOORD", SemanticKind::Arbitrary, 0u, 2u,
                      InterpolationMode::Linear));
    auto target_out = builder.add_output_signature_element(
        make_semantic("SV_Target", SemanticKind::Target, 0u, 1u));
    expect(builder.pack_signatures());

    auto zero = builder.make_int_constant(32u, 0u);
    // Touch SV_Position so the ViewID dependency tables are non-trivial.
    auto w = builder.create_load_input(position_in, zero, 3u);
    auto u = builder.create_load_input(uv_in, zero, 0u);
    auto v = builder.create_load_input(uv_in, zero, 1u);
    auto sum = builder.create_bin_op(BinaryOp::FAdd, u, v);
    auto color = builder.create_bin_op(BinaryOp::FMul, sum, w);
    builder.create_store_output(target_out, zero, 0u, color);
    builder.create_return();
    builder.set_entry_function(function, "ps_main");

    BuildOptions options;
    options.emit_reflection = true;
    return builder.build(options);
}

// ---- Test 4: resource zoo ------------------------------------------------

[[nodiscard]] BuildResult build_resource_zoo_sm65() noexcept {
    Builder builder{ShaderModel::cs(6u, 5u), "resource_zoo_65"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto u32 = builder.make_int_type(32u);
    auto f32 = builder.make_float_type(32u);

    // b0: constant buffer with one float field.
    StructFieldDesc field;
    field.name = "scale";
    field.type = f32;
    field.offset_in_bytes = 0u;
    field.comp_type = CompType::F32;
    field.rows = 1u;
    field.cols = 1u;
    auto cbuffer_struct = builder.make_struct_type_with_annotations(span_of(std::array<StructFieldDesc, 1u>{field}),
                                                                   "ScaleConstants");
    CBufferDesc cbuffer;
    cbuffer.name = "constants";
    cbuffer.struct_type = cbuffer_struct;
    cbuffer.size_in_bytes = 16u;
    cbuffer.reg_slot = 0u;
    auto cbuffer_resource = builder.add_cbuffer(cbuffer);

    // t0: ByteAddressBuffer SRV.
    SRVDesc raw_srv;
    raw_srv.name = "input_bytes";
    raw_srv.kind = ResourceKind::RawBuffer;
    raw_srv.comp_type = CompType::U32;
    raw_srv.reg_slot = 0u;
    auto srv_resource = builder.add_srv(raw_srv);

    // u0: RWByteAddressBuffer UAV.
    auto uav_resource = add_raw_uav(builder, "output_bytes", 0u);

    // t1 + s0: Texture2D<float4> and a sampler.
    SRVDesc texture;
    texture.name = "albedo";
    texture.kind = ResourceKind::Texture2D;
    texture.comp_type = CompType::F32;
    texture.reg_slot = 1u;
    auto texture_resource = builder.add_srv(texture);
    SamplerDesc sampler;
    sampler.name = "linear_sampler";
    sampler.reg_slot = 0u;
    auto sampler_resource = builder.add_sampler(sampler);

    auto zero = builder.make_int_constant(32u, 0u);
    auto tid = builder.create_thread_id(0u);

    auto cbuffer_handle = builder.create_resource_handle(cbuffer_resource);
    auto cbuffer_value = builder.create_cbuffer_load_legacy(cbuffer_handle, zero, f32);
    auto scale = builder.create_extract_value(cbuffer_value,
                                              span_of(std::array<uint32_t, 1u>{0u}));

    auto srv_handle = builder.create_resource_handle(srv_resource);
    auto srv_value = builder.create_raw_buffer_load(srv_handle, zero, ValueId{},
                                                    0x1u, 4u, u32);
    auto loaded = builder.create_extract_value(srv_value,
                                               span_of(std::array<uint32_t, 1u>{0u}));

    auto texture_handle = builder.create_resource_handle(texture_resource);
    auto sampler_handle = builder.create_resource_handle(sampler_resource);
    std::array<ValueId, 3u> no_offset{ValueId{}, ValueId{}, ValueId{}};

    auto texel = builder.create_texture_load(texture_handle, zero,
                                             std::array<ValueId, 3u>{loaded, loaded, ValueId{}},
                                             no_offset, f32);
    auto texel_x = builder.create_extract_value(texel,
                                                span_of(std::array<uint32_t, 1u>{0u}));

    auto one_as_float = builder.make_float_constant(1.0f);
    TextureSampleArgs sample_args;
    sample_args.coord = std::array<ValueId, 4u>{texel_x, texel_x, ValueId{}, ValueId{}};
    sample_args.offset = no_offset;
    sample_args.lod_or_bias = one_as_float;
    auto sampled = builder.create_texture_sample(DxilOpCode::SampleLevel,
                                                 texture_handle, sampler_handle,
                                                 sample_args, f32);
    auto sampled_x = builder.create_extract_value(sampled,
                                                  span_of(std::array<uint32_t, 1u>{0u}));

    auto result = builder.create_bin_op(BinaryOp::FMul, sampled_x, scale);
    auto result_bits = builder.create_cast(CastOp::BitCast, result, u32);

    auto uav_handle = builder.create_resource_handle(uav_resource);
    builder.create_raw_buffer_store(uav_handle, tid, ValueId{},
                                    std::array<ValueId, 4u>{result_bits, ValueId{}, ValueId{}, ValueId{}},
                                    0x1u, 4u, u32);
    (void)builder.create_atomic_bin_op(uav_handle, AtomicOp::Add,
                                       std::array<ValueId, 3u>{tid, ValueId{}, ValueId{}},
                                       result_bits);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    return builder.build();
}

[[nodiscard]] BuildResult build_resource_zoo_sm66() noexcept {
    Builder builder{ShaderModel::cs(6u, 6u), "resource_zoo_66"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto u32 = builder.make_int_type(32u);

    auto tid = builder.create_thread_id(0u);

    // Dynamic descriptor heap access: no register-bound resource at all.
    auto heap_handle = builder.create_handle_from_heap(tid, /*is_sampler_heap=*/false,
                                                       /*non_uniform=*/false);
    ResourcePropertiesDesc properties;
    properties.res_class = ResourceClass::UAV;
    properties.kind = ResourceKind::RawBuffer;
    properties.comp_type = CompType::U32;
    properties.comp_count = 4u;
    auto handle = builder.annotate_handle(heap_handle, properties);

    auto scale = builder.make_int_constant(32u, 3u);
    auto value = builder.create_bin_op(BinaryOp::Mul, tid, scale);
    builder.create_raw_buffer_store(handle, tid, ValueId{},
                                    std::array<ValueId, 4u>{value, ValueId{}, ValueId{}, ValueId{}},
                                    0x1u, 4u, u32);
    (void)builder.create_atomic_bin_op(handle, AtomicOp::Add,
                                       std::array<ValueId, 3u>{tid, ValueId{}, ValueId{}},
                                       value);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    return builder.build();
}

// ---- Test 5: structured control flow -------------------------------------

[[nodiscard]] BuildResult build_structured_control_flow(luisa::string &out_pre_opt_ir) noexcept {
    Builder builder{ShaderModel::cs(6u, 2u), "structured_cf"};
    builder.set_use_min_precision(false);// native 16-bit types
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto u32 = builder.make_int_type(32u);
    auto i16 = builder.make_int_type(16u);

    auto uav_resource = add_raw_uav(builder, "output_bytes", 0u);
    auto uav_handle = builder.create_resource_handle(uav_resource);

    auto groupshared = builder.add_group_shared_global(u32, "scratch", 4u);
    auto zero = builder.make_int_constant(32u, 0u);
    auto one = builder.make_int_constant(32u, 1u);
    auto two = builder.make_int_constant(32u, 2u);
    auto tid = builder.create_thread_id(0u);
    auto slot = builder.create_gep(u32, groupshared,
                                   span_of(std::array<ValueId, 1u>{zero}));
    builder.create_store(tid, slot, 4u);

    auto condition = builder.create_cmp(CmpPred::ICmpULT, tid, zero);
    auto second = builder.create_cmp(CmpPred::ICmpEQ, tid, zero);
    // Native 16-bit math: half and short, both must survive as f16/i16.
    auto half_a = builder.make_float16_constant(luisa::half{1.5f});
    auto half_b = builder.make_float16_constant(luisa::half{2.5f});
    // Kept runtime-dependent so the native f16 arithmetic is not constant folded
    // away and stays visible in the final DXIL.
    auto half_sum = builder.create_select(second, half_a, half_b);
    auto short_a = builder.make_int_constant(16u, 7u);
    auto short_b = builder.make_int_constant(16u, 5u);
    auto short_sum = builder.create_bin_op(BinaryOp::Add, short_a, short_b);
    auto short_wide = builder.create_cast(CastOp::SExt, short_sum, u32);
    auto half_bits = builder.create_cast(CastOp::BitCast, half_sum, i16);
    auto half_bits_wide = builder.create_cast(CastOp::SExt, half_bits, u32);

    builder.create_barrier(BarrierMode::UAVFenceThreadGroup |
                           BarrierMode::TGSMFence |
                           BarrierMode::SyncThreadGroup);

    // Nested selections: the outer one has an else arm, the inner one does not.
    // Both arms publish through groupshared memory so no PHI is required.
    {
        Builder::If outer{builder, condition};
        {
            Builder::If inner{builder, second};
            auto value = builder.create_bin_op(BinaryOp::Add, short_wide, one);
            builder.create_store(value, slot, 4u);
        }
        outer.make_begin_else();
        auto value = builder.create_bin_op(BinaryOp::Add, short_wide, two);
        builder.create_store(value, slot, 4u);
        outer.make_end_if();
    }
    auto after_if = builder.create_load(slot, 4u);

    // Counted loop with header PHIs and an explicit unroll count.
    ValueId counted_total{};
    auto counted_preheader = builder.build_point();
    {
        Builder::Loop loop{builder, "counted"};
        auto index = builder.create_phi(u32, 2u, "i");
        auto accumulator = builder.create_phi(u32, 2u, "acc");
        auto trip = builder.make_int_constant(32u, 4u);
        builder.add_phi_incoming(index, zero, counted_preheader);
        builder.add_phi_incoming(accumulator, after_if, counted_preheader);
        auto cond = builder.create_cmp(CmpPred::ICmpULT, index, trip);
        loop.make_begin_body(cond);
        auto next_accumulator = builder.create_bin_op(BinaryOp::Add, accumulator, index);
        builder.add_phi_incoming(accumulator, next_accumulator, loop.body_block());
        loop.make_continue();
        auto next_index = builder.create_bin_op(BinaryOp::Add, index, one);
        builder.add_phi_incoming(index, next_index, loop.latch_block());
        loop.make_back_edge(LoopUnrollHint::Count, 4u);
        counted_total = accumulator;
    }

    // Runtime-bounded loop guarded by the thread id.
    ValueId runtime_total{};
    auto runtime_preheader = builder.build_point();
    {
        auto limit = builder.create_bin_op(BinaryOp::And, tid,
                                           builder.make_int_constant(32u, 7u));
        Builder::Loop loop{builder, "runtime"};
        auto counter = builder.create_phi(u32, 2u, "n");
        auto total = builder.create_phi(u32, 2u, "total");
        builder.add_phi_incoming(counter, zero, runtime_preheader);
        builder.add_phi_incoming(total, counted_total, runtime_preheader);
        auto cond = builder.create_cmp(CmpPred::ICmpULT, counter, limit);
        loop.make_begin_body(cond);
        auto next_total = builder.create_bin_op(BinaryOp::Add, total, counter);
        builder.add_phi_incoming(total, next_total, loop.body_block());
        loop.make_continue();
        auto next_counter = builder.create_bin_op(BinaryOp::Add, counter, one);
        builder.add_phi_incoming(counter, next_counter, loop.latch_block());
        loop.make_back_edge(LoopUnrollHint::None);
        runtime_total = total;
    }

    // Switch over the thread id (mod 3) with two cases and a default arm.
    auto selector = builder.create_bin_op(BinaryOp::URem, tid,
                                          builder.make_int_constant(32u, 3u));
    auto case_a = builder.make_block(function, "switch.a");
    auto case_b = builder.make_block(function, "switch.b");
    auto default_block = builder.make_block(function, "switch.default");
    auto join_block = builder.make_block(function, "switch.join");
    auto switch_inst = builder.create_switch(selector, default_block, 2u);
    builder.add_switch_case(switch_inst, builder.make_int_constant(32u, 0u), case_a);
    builder.add_switch_case(switch_inst, builder.make_int_constant(32u, 1u), case_b);

    builder.set_build_point(case_a);
    auto value_a = builder.create_bin_op(BinaryOp::Add, counted_total, runtime_total);
    builder.create_branch(join_block);
    builder.set_build_point(case_b);
    auto value_b = builder.create_bin_op(BinaryOp::Sub, counted_total, runtime_total);
    builder.create_branch(join_block);
    builder.set_build_point(default_block);
    auto value_default = builder.create_bin_op(BinaryOp::Xor, counted_total, runtime_total);
    builder.create_branch(join_block);

    builder.set_build_point(join_block);
    auto merged = builder.create_phi(u32, 3u, "merged");
    builder.add_phi_incoming(merged, value_a, case_a);
    builder.add_phi_incoming(merged, value_b, case_b);
    builder.add_phi_incoming(merged, value_default, default_block);

    auto reloaded = builder.create_load(slot, 4u);
    auto combined = builder.create_bin_op(BinaryOp::Add, merged, reloaded);
    auto combined_with_half = builder.create_bin_op(BinaryOp::Add, combined, half_bits_wide);
    builder.create_raw_buffer_store(
        uav_handle, tid, ValueId{},
        std::array<ValueId, 4u>{combined_with_half, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, u32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    out_pre_opt_ir = builder.dump_pre_opt_ir();
    return builder.build();
}

// ---- Test 6: wave ops + precise FP ---------------------------------------

[[nodiscard]] BuildResult build_wave_precise_shader(const BuildOptions &options) noexcept {
    Builder builder{ShaderModel::cs(6u, 5u), "wave_precise"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);

    auto uav_resource = add_raw_uav(builder, "output_bytes", 0u);
    auto uav_handle = builder.create_resource_handle(uav_resource);

    auto tid = builder.create_thread_id(0u);
    auto a = builder.create_cast(CastOp::UIToFP, tid, f32);
    auto b = builder.make_float_constant(3.25f);

    // (a + b) - a is foldable to `b` unless the precise markers protect it.
    auto sum = builder.create_bin_op(BinaryOp::FAdd, a, b);
    auto difference = builder.create_bin_op(BinaryOp::FSub, sum, a);
    builder.mark_precise(difference);

    auto wave_add = builder.create_wave_op(
        DxilOpCode::WaveActiveOp, f32,
        span_of(std::array<ValueId, 3u>{difference,
                                        builder.make_int_constant(8u, 0u),
                                        builder.make_int_constant(8u, 0u)}));
    auto lane_first = builder.create_wave_op(
        DxilOpCode::WaveReadLaneFirst, f32,
        span_of(std::array<ValueId, 1u>{difference}));

    auto combined = builder.create_bin_op(BinaryOp::FAdd, wave_add, lane_first);
    auto combined_bits = builder.create_cast(CastOp::BitCast, combined,
                                             builder.make_int_type(32u));
    builder.create_raw_buffer_store(uav_handle, tid, ValueId{},
                                    std::array<ValueId, 4u>{combined_bits, ValueId{}, ValueId{}, ValueId{}},
                                    0x1u, 4u, builder.make_int_type(32u));
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    return builder.build(options);
}

// ---- Test 7: root signature ---------------------------------------------

[[nodiscard]] BuildResult build_root_signature_shader() noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "root_signature"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);
    auto u32 = builder.make_int_type(32u);

    auto uav_resource = add_raw_uav(builder, "output_bytes", 0u);
    StructFieldDesc field;
    field.name = "value";
    field.type = f32;
    field.offset_in_bytes = 0u;
    field.comp_type = CompType::F32;
    field.rows = 1u;
    field.cols = 1u;
    auto cbuffer_struct = builder.make_struct_type_with_annotations(
        span_of(std::array<StructFieldDesc, 1u>{field}), "RootConstants");
    CBufferDesc cbuffer;
    cbuffer.name = "constants";
    cbuffer.struct_type = cbuffer_struct;
    cbuffer.size_in_bytes = 16u;
    cbuffer.reg_slot = 0u;
    auto cbuffer_resource = builder.add_cbuffer(cbuffer);

    RootSignatureDesc root_signature;
    root_signature.version = RootSignatureVersion::Version_1_1;
    root_signature.flags = RootSignatureFlags::None;
    root_signature.parameters.push_back(
        RootParameterDesc::root_cbv(0u, 0u, ShaderVisibility::All));
    std::vector<DescriptorRange> heap_ranges;
    DescriptorRange uav_range;
    uav_range.range_type = DescriptorRangeType::UAV;
    uav_range.num_descriptors = 1u;
    uav_range.base_shader_register = 0u;
    uav_range.register_space = 0u;
    heap_ranges.push_back(uav_range);
    root_signature.parameters.push_back(
        RootParameterDesc::descriptor_table(
            luisa::vector<DescriptorRange>{heap_ranges.begin(), heap_ranges.end()},
            ShaderVisibility::All));
    expect(builder.set_root_signature(root_signature));

    auto handle = builder.create_resource_handle(uav_resource);
    auto cbuffer_handle = builder.create_resource_handle(cbuffer_resource);
    auto zero = builder.make_int_constant(32u, 0u);
    auto cbuffer_value = builder.create_cbuffer_load_legacy(cbuffer_handle, zero, f32);
    auto scale = builder.create_extract_value(cbuffer_value,
                                              span_of(std::array<uint32_t, 1u>{0u}));
    auto bits = builder.create_cast(CastOp::BitCast, scale, u32);
    auto tid = builder.create_thread_id(0u);
    builder.create_raw_buffer_store(handle, tid, ValueId{},
                                    std::array<ValueId, 4u>{bits, ValueId{}, ValueId{}, ValueId{}},
                                    0x1u, 4u, u32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    return builder.build();
}

// ---- Test 8: ray tracing library ----------------------------------------

[[nodiscard]] BuildResult build_raytracing_library() noexcept {
    Builder builder{ShaderModel::lib(6u, 3u), "rt_library"};
    auto void_type = builder.make_void_type();
    auto function_type = builder.make_function_type(void_type, luisa::span<const TypeId>{});
    auto function = builder.make_function(function_type, "raygen_main");
    auto entry = builder.make_block(function, "entry");
    builder.set_build_point(entry);

    auto u32 = builder.make_int_type(32u);
    auto uav_resource = add_raw_uav(builder, "output_bytes", 0u);

    RayTracingProps props;
    props.kind = RayTracingShaderKind::RayGeneration;
    builder.set_ray_tracing_entry_props(function, props);

    SubobjectDesc state_object;
    state_object.name = "state_object_config";
    state_object.kind = SubobjectKind::StateObjectConfig;
    state_object.state_object_flags =
        StateObjectFlags::AllowLocalDependenciesOnExternalDefinitions;
    builder.add_subobject(state_object);

    SubobjectDesc pipeline_config;
    pipeline_config.name = "pipeline_config";
    pipeline_config.kind = SubobjectKind::RaytracingPipelineConfig;
    pipeline_config.max_trace_recursion_depth = 2u;
    builder.add_subobject(pipeline_config);

    auto handle = builder.create_resource_handle(uav_resource);
    auto zero = builder.make_int_constant(32u, 0u);
    auto value = builder.create_bin_op(BinaryOp::Add, zero,
                                       builder.make_int_constant(32u, 1u));
    builder.create_raw_buffer_store(handle, zero, ValueId{},
                                    std::array<ValueId, 4u>{value, ValueId{}, ValueId{}, ValueId{}},
                                    0x1u, 4u, u32);
    builder.create_return();
    return builder.build();
}

}// namespace

// ===========================================================================
// 1 - worked_example_rwbuffer_compute
// ===========================================================================

void register_worked_example() {

    "worked_example_rwbuffer_compute"_test = [] {
        Clock clock;
        auto result = build_worked_example();
        LUISA_INFO("dxil: worked example built in {:.2f} ms ({} container bytes).",
                   clock.toc(), result.container_bytes.size());

        expect(result.ok()) << result.diagnostics.format_all().c_str();
        if (!result.ok()) { return; }
        publish_sample("worked_example", result.container_bytes);

        // DXBC framing.
        auto bytes = luisa::span<const std::byte>{result.container_bytes};
        expect(is_dxbc_container(bytes));
        expect(container_hash_is_non_zero(bytes))
            << "DxilContainerHeader::Hash must be filled by the retail hasher";
        expect(container_has_part(bytes, "SFI0"));
        expect(container_has_part(bytes, "PSV0"));
        expect(container_has_part(bytes, "HASH"));
        expect(container_has_part(bytes, "DXIL"));
        auto hash_is_non_zero = result.shader_hash.to_string() != "00000000000000000000000000000000";
        expect(hash_is_non_zero)
            << "BuildResult::shader_hash must be the container HASH digest";

        auto validation = Builder::validate(result.container_bytes);
        expect(validation.ok()) << validation.diagnostics.format_all().c_str();

        auto disassembly = Builder::disassemble(result.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (!disassembly.ok()) { return; }
        auto text = text_of(disassembly);
        expect(contains(text, "dx.op.threadId.i32"));
        expect(contains(text, "dx.op.bufferStore.f32"));
        // Annotated instruction comments come from DxcAssemblyAnnotationWriter and
        // match dxc.exe byte for byte (e.g. "; ThreadId(component)").
        expect(contains(text, "; ThreadId("));
        expect(contains(text, "; BufferStore("));
        expect(contains(text, "; Resource Bindings:"));
        expect(contains(text, "NumThreads=(64,1,1)"));
    };
}

// ===========================================================================
// 2 - opt_levels_o0_to_o3_parity
// ===========================================================================

void register_opt_levels() {

    "opt_levels_o0_to_o3_parity"_test = [] {
        std::array<BuildResult, 4u> results{};
        constexpr std::array<OptLevel, 4u> levels{OptLevel::O0, OptLevel::O1,
                                                  OptLevel::O2, OptLevel::O3};
        std::array<luisa::string, 4u> texts{};
        for (auto i = 0u; i < levels.size(); i++) {
            Clock clock;
            results[i] = build_opt_parity_shader(levels[i]);
            LUISA_INFO("dxil: O{} build took {:.2f} ms ({} bytes).", i, clock.toc(),
                       results[i].container_bytes.size());
            expect(results[i].ok())
                << "opt level O" << i << ": " << results[i].diagnostics.format_all().c_str();
            if (!results[i].ok()) { continue; }
            publish_sample(luisa::format("opt_level_O{}", i), results[i].container_bytes);
            auto validation = Builder::validate(results[i].container_bytes);
            expect(validation.ok()) << "O" << i << ": " << validation.diagnostics.format_all().c_str();
            auto disassembly = Builder::disassemble(results[i].container_bytes);
            expect(disassembly.ok()) << "O" << i << ": " << disassembly.diagnostics.format_all().c_str();
            if (disassembly.ok()) { texts[i] = disassembly.text; }
        }

        // The declared-but-unused UAV must never reach dx.resources: every
        // optimization level runs dead-global elimination before resource
        // legalization, so the unreferenced symbol (and its resource record)
        // disappears.
        for (auto i = 0u; i < 4u; i++) {
            if (texts[i].empty()) { continue; }
            expect(!contains(view_of(texts[i]), " dead "))
                << "O" << i << " must drop the unused UAV from dx.resources";
        }

        if (!texts[0].empty() && !texts[3].empty()) {
            auto o0_lines = count_ir_lines(view_of(texts[0]));
            auto o3_lines = count_ir_lines(view_of(texts[3]));
            LUISA_INFO("dxil: IR line counts O0={} O3={}.", o0_lines, o3_lines);
            expect(o3_lines < o0_lines)
                << "O3 must emit strictly fewer instructions than O0";
            // The [unroll] loop must be gone at O3 (fully unrolled).
            expect(count_occurrences(view_of(texts[3]), ".header") == 0u)
                << "the fully-hinted loop must be unrolled at O3";
        }
    };
}

// ===========================================================================
// 3 - graphics_vs_ps_signatures_and_viewid
// ===========================================================================

void register_graphics() {

    "graphics_vs_ps_signatures_and_viewid"_test = [] {
        auto vertex = build_vertex_shader();
        expect(vertex.ok()) << "vs: " << vertex.diagnostics.format_all().c_str();
        auto pixel = build_pixel_shader();
        expect(pixel.ok()) << "ps: " << pixel.diagnostics.format_all().c_str();
        if (!vertex.ok() || !pixel.ok()) { return; }
        publish_sample("vs_signature", vertex.container_bytes);
        publish_sample("ps_signature", pixel.container_bytes);

        auto vs_bytes = luisa::span<const std::byte>{vertex.container_bytes};
        expect(container_has_part(vs_bytes, "ISG1"));
        expect(container_has_part(vs_bytes, "OSG1"));
        expect(container_has_part(vs_bytes, "PSV0"));

        auto ps_bytes = luisa::span<const std::byte>{pixel.container_bytes};
        expect(container_has_part(ps_bytes, "ISG1"));
        expect(container_has_part(ps_bytes, "OSG1"));
        expect(container_has_part(ps_bytes, "PSV0"));

        expect(Builder::validate(vertex.container_bytes).ok()) << vertex.diagnostics.format_all().c_str();
        expect(Builder::validate(pixel.container_bytes).ok()) << pixel.diagnostics.format_all().c_str();

        for (auto *container : {&vertex.container_bytes, &pixel.container_bytes}) {
            auto disassembly = Builder::disassemble(*container);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { continue; }
            auto text = text_of(disassembly);
            expect(contains(text, "; Input signature:"));
            expect(contains(text, "; Output signature:"));
            expect(contains(text, "; ViewId state:"));
            expect(contains(text, "EntryFunctionName"));
        }
    };
}

// ===========================================================================
// 4 - cbuffer_srv_uav_sampler_resources
// ===========================================================================

void register_resource_zoo() {

    "cbuffer_srv_uav_sampler_resources"_test = [] {
        auto sm65 = build_resource_zoo_sm65();
        expect(sm65.ok()) << "cs_6_5: " << sm65.diagnostics.format_all().c_str();
        if (sm65.ok()) {
            publish_sample("resource_zoo_65", sm65.container_bytes);
            auto disassembly = Builder::disassemble(sm65.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (disassembly.ok()) {
                auto text = text_of(disassembly);
                expect(contains(text, "dx.op.createHandle"));
                expect(contains(text, "dx.op.cbufferLoadLegacy"));
                expect(contains(text, "dx.op.rawBufferLoad"));
                expect(contains(text, "dx.op.textureLoad"));
                expect(contains(text, "dx.op.sampleLevel"));
                expect(contains(text, "dx.op.atomicBinOp"));
            }
        }

        auto sm66 = build_resource_zoo_sm66();
        expect(sm66.ok()) << "cs_6_6: " << sm66.diagnostics.format_all().c_str();
        if (!sm66.ok()) { return; }
        publish_sample("resource_zoo_66", sm66.container_bytes);
        auto disassembly = Builder::disassemble(sm66.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (!disassembly.ok()) { return; }
        auto text = text_of(disassembly);
        expect(contains(text, "dx.op.createHandleFromHeap"))
            << "SM 6.6 dynamic descriptor heaps must lower to createHandleFromHeap";
        expect(contains(text, "dx.op.annotateHandle"))
            << "SM 6.6 handles must be annotated with resource properties";
        // `DxilTranslateRawBuffer` may specialize a full-width raw store into its
        // typed equivalent, so both spellings are acceptable.
        expect(contains(text, "rawBufferStore") || contains(text, "bufferStore"));
    };
}

// ===========================================================================
// 5 - structured_control_flow_and_phi
// ===========================================================================

void register_structured_control_flow() {

    "structured_control_flow_and_phi"_test = [] {
        luisa::string pre_opt_ir;
        auto result = build_structured_control_flow(pre_opt_ir);
        expect(result.ok()) << result.diagnostics.format_all().c_str();
        if (!result.ok()) { return; }
        publish_sample("structured_control_flow", result.container_bytes);

        expect(Builder::validate(result.container_bytes).ok());
        auto disassembly = Builder::disassemble(result.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (!disassembly.ok()) { return; }
        auto text = text_of(disassembly);
        expect(contains(text, "dx.op.barrier"));
        expect(contains(text, "switch "));
        expect(contains(text, "phi i32"));
        // Native 16-bit types and groupshared memory must be present in the
        // module the builder emitted; O3 folds the (constant) arithmetic and the
        // TGSM traffic away, so they are verified on the pre-optimization IR.
        auto pre_opt = view_of(pre_opt_ir);
        expect(contains(pre_opt, "addrspace(3)"))
            << "groupshared memory must live in address space 3";
        expect(contains(pre_opt, "half "))
            << "native 16-bit floats must survive set_use_min_precision(false)";
        expect(contains(pre_opt, "i16 ")) << "native 16-bit integers must be emitted";
        expect(contains(pre_opt, "llvm.loop.unroll.count")) << "[unroll(4)] metadata";

    };
}

// ===========================================================================
// 6 - wave_ops_and_precise_propagation
// ===========================================================================

void register_wave_and_precise() {

    "wave_ops_and_precise_propagation"_test = [] {
        Clock clock;
        BuildOptions options;
        options.opt_level = OptLevel::O3;
        auto result = build_wave_precise_shader(options);
        LUISA_INFO("dxil: wave/precise O3 build took {:.2f} ms.", clock.toc());
        expect(result.ok()) << result.diagnostics.format_all().c_str();
        if (!result.ok()) { return; }
        publish_sample("wave_precise", result.container_bytes);

        expect(Builder::validate(result.container_bytes).ok());
        auto disassembly = Builder::disassemble(result.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (!disassembly.ok()) { return; }
        auto text = text_of(disassembly);
        expect(contains(text, "WaveActiveOp"));
        expect(contains(text, "WaveReadLaneFirst"));
        expect(contains(text, "dx.op.waveActiveOp.f32"));
        expect(contains(text, "dx.op.waveReadLaneFirst.f32"));
        // Precise propagation must keep (a + b) - a from folding into b.
        expect(contains(text, "fadd float"))
            << "the precise fadd must not be folded away";
        expect(contains(text, "fsub float"))
            << "the precise fsub must not be folded into a single value";
        // Precise values must not carry fast-math flags.
        expect(!contains(text, "fadd fast")) << "the precise fadd must stay strict";
        expect(!contains(text, "fsub fast")) << "the precise fsub must stay strict";
    };
}

// ===========================================================================
// 7 - root_signature_embedding_and_validation
// ===========================================================================

void register_root_signature() {

    "root_signature_embedding_and_validation"_test = [] {
        auto result = build_root_signature_shader();
        expect(result.ok()) << result.diagnostics.format_all().c_str();
        if (!result.ok()) { return; }
        publish_sample("root_signature", result.container_bytes);

        auto bytes = luisa::span<const std::byte>{result.container_bytes};
        expect(container_has_part(bytes, "RTS0"))
            << "a serialized root signature must be embedded as an RTS0 part";
        expect(container_has_part(bytes, "PSV0"));
        expect(Builder::validate(result.container_bytes).ok());

        auto disassembly = Builder::disassemble(result.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (!disassembly.ok()) { return; }
        auto text = text_of(disassembly);
        expect(!contains(text, "dx.rootSignature"))
            << "the root signature metadata must be stripped from the final DXIL";
        expect(contains(text, "dx.op.cbufferLoadLegacy"));
        // `DxilTranslateRawBuffer` may specialize a full-width raw store into its
        // typed equivalent, so both spellings are acceptable.
        expect(contains(text, "rawBufferStore") || contains(text, "bufferStore"));
    };
}

// ===========================================================================
// 8 - raytracing_library_rdat
// ===========================================================================

void register_raytracing_library() {

    "raytracing_library_rdat"_test = [] {
        auto result = build_raytracing_library();
        expect(result.ok()) << result.diagnostics.format_all().c_str();
        if (!result.ok()) { return; }
        publish_sample("rt_library", result.container_bytes);

        auto bytes = luisa::span<const std::byte>{result.container_bytes};
        expect(container_has_part(bytes, "RDAT"))
            << "lib_6_3 must emit the RDAT runtime data part";
        expect(container_has_part(bytes, "SFI0"));
        expect(container_has_part(bytes, "DXIL"));
        expect(Builder::validate(result.container_bytes).ok());

        auto disassembly = Builder::disassemble(result.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (!disassembly.ok()) { return; }
        auto text = text_of(disassembly);
        expect(contains(text, "raygen_main")) << "the library entry must be listed";
        expect(contains(text, "state_object_config")) << "subobject info must be printed";
    };
}

// ===========================================================================
// 9 - disassemble_roundtrip_annotations
// ===========================================================================

void register_disassemble_roundtrip() {

    "disassemble_roundtrip_annotations"_test = [] {
        BuildOptions options;
        options.emit_bitcode = true;
        auto result = build_worked_example(options);
        expect(result.ok()) << result.diagnostics.format_all().c_str();
        if (!result.ok()) { return; }

        auto container = Builder::disassemble(result.container_bytes);
        expect(container.ok()) << container.diagnostics.format_all().c_str();
        if (container.ok()) {
            auto text = text_of(container);
            expect(contains(text, "; shader hash:"));
            expect(contains(text, "; Pipeline Runtime Information:"));
            expect(contains(text, "; Resource Bindings:"));
            expect(contains(text, "; ThreadId("));
            expect(contains(text, "; BufferStore("));
            expect(contains(text, "target triple = \"dxil-ms-dx\""));
        }

        // Raw LLVM 3.7 bitcode is accepted by the same entry point.
        expect(!result.bitcode_bytes.empty())
            << "emit_bitcode must publish the canonical bitcode";
        auto raw = Builder::disassemble(result.bitcode_bytes);
        expect(raw.ok()) << raw.diagnostics.format_all().c_str();
        if (raw.ok()) {
            auto text = text_of(raw);
            expect(contains(text, "dx.op.threadId.i32"));
            expect(contains(text, "; ThreadId("));
        // The annotation writer rebuilds the resource table from the DXIL
        // metadata, so raw bitcode carries it too.
        expect(contains(text, "; Resource Bindings:"));
        }

        // Handle types must be usable as keys of both hash-map flavours.
        luisa::unordered_map<ValueId, uint32_t> value_slots;
        value_slots.emplace(ValueId{1u}, 10u);
        value_slots.emplace(ValueId{2u}, 20u);
        value_slots[ValueId{3u}] = 30u;
        expect(value_slots.size() == 3u);
        expect(value_slots.at(ValueId{1u}) == 10u);
        expect(value_slots.at(ValueId{3u}) == 30u);
        expect(value_slots.find(ValueId{42u}) == value_slots.end());

        vstd::HashMap<TypeId, uint32_t> type_limits;
        auto inserted = type_limits.try_emplace(TypeId{1u}, 4u);
        expect(static_cast<bool>(inserted.first));
        expect(inserted.second) << "the first insert must report success";
        auto duplicate = type_limits.try_emplace(TypeId{1u}, 8u);
        expect(!duplicate.second) << "a duplicate insert must be rejected";
        type_limits.try_emplace(TypeId{2u}, 16u);
        expect(type_limits.size() == 2u);
        expect(type_limits.find(TypeId{1u}).value() == 4u);
        expect(!static_cast<bool>(type_limits.find(TypeId{99u})));
        expect(TypeId{7u}.hash() == luisa::hash<TypeId>{}(TypeId{7u}))
            << "TypeId::hash must agree with luisa::hash<TypeId>";
    };
}

// ===========================================================================
// 10 - invalid_ir_diagnostics_no_throw
// ===========================================================================

void register_invalid_ir() {

    "invalid_ir_diagnostics_no_throw"_test = [] {
        // (a) An unsupported target profile is rejected by the constructor.
        {
            Builder builder{ShaderModel{ShaderKind::Compute, 6u, 40u}, "bad_target"};
            auto result = builder.build();
            expect(!result.ok());
            expect(!result.diagnostics.messages.empty());
        }
        // (b) A builder without an entry function cannot build.
        {
            Builder builder{ShaderModel::cs(6u, 0u), "no_entry"};
            expect(builder.build().ok() == false);
        }
        // (c) Mismatched dx.op operand list / illegal overload type.
        {
            Builder builder{ShaderModel::cs(6u, 0u), "bad_opcode"};
            BlockId entry{};
            auto function = add_entry_function(builder, "main", entry);
            auto f32 = builder.make_float_type(32u);
            // ThreadId takes exactly one i32 operand and is i32-overloaded.
            auto wrong = builder.create_dxil_op(DxilOpCode::ThreadId, f32,
                                                luisa::span<const ValueId>{});
            expect(!static_cast<bool>(wrong));
            auto nan = builder.make_float_constant(0.0f);
            builder.create_buffer_store(ValueId{}, ValueId{}, ValueId{},
                                        std::array<ValueId, 4u>{nan, ValueId{}, ValueId{}, ValueId{}},
                                        0x1u, f32);
            builder.create_return();
            builder.set_entry_function(function, "main");
            builder.set_compute_props(1u, 1u, 1u);
            auto result = builder.build();
            expect(!result.ok());
            expect(!result.diagnostics.messages.empty());
        }
        // (d) A builder instance can only be compiled once.
        {
            Builder builder{ShaderModel::cs(6u, 0u), "double_build"};
            BlockId entry{};
            auto function = add_entry_function(builder, "main", entry);
            builder.create_return();
            builder.set_entry_function(function, "main");
            builder.set_compute_props(1u, 1u, 1u);
            auto first = builder.build();
            expect(first.ok()) << first.diagnostics.format_all().c_str();
            auto second = builder.build();
            expect(!second.ok());
            expect(!second.diagnostics.messages.empty());
        }
        // (e) Garbage inputs to the static utilities never terminate the process.
        {
            std::array<std::byte, 64u> garbage{};
            for (auto i = 0u; i < garbage.size(); i++) {
                garbage[i] = static_cast<std::byte>(0xA5u ^ static_cast<uint8_t>(i));
            }
            std::array<std::byte, 64u> fake_container{};
            fake_container[0] = std::byte{'D'};
            fake_container[1] = std::byte{'X'};
            fake_container[2] = std::byte{'B'};
            fake_container[3] = std::byte{'C'};
            std::array<std::byte, 34u> too_small{};
            too_small[0] = std::byte{'D'};
            too_small[1] = std::byte{'X'};
            too_small[2] = std::byte{'B'};
            too_small[3] = std::byte{'C'};

            for (auto candidate : {luisa::span<const std::byte>{},
                                   luisa::span<const std::byte>{garbage},
                                   luisa::span<const std::byte>{fake_container},
                                   luisa::span<const std::byte>{too_small}}) {
                auto validation = Builder::validate(candidate);
                expect(!validation.valid);
                expect(!validation.diagnostics.messages.empty());
                auto disassembly = Builder::disassemble(candidate);
                expect(!disassembly.ok());
                expect(!disassembly.diagnostics.messages.empty());
        // None of these buffers is a well-formed DXBC container, so the retail
        // hasher declines to sign them instead of writing out of bounds.
        expect(Builder::sign_retail_hash(candidate).empty());
            }
        }
        // (f) A truncated real container is rejected.
        {
            auto result = build_worked_example();
            if (result.ok()) {
                auto truncated = luisa::span<const std::byte>{result.container_bytes}
                                     .first(40u);
                auto validation = Builder::validate(truncated);
                expect(!validation.valid);
                expect(!validation.diagnostics.messages.empty());
            }
        }
    };
}

// ===========================================================================
// 11 - parallel_fiber_and_thread_safety
// ===========================================================================

void register_parallel_builds() {

    "parallel_fiber_and_thread_safety"_test = [] {
        constexpr uint32_t kJobs = 16u;
        BuildOptions options;
        options.opt_level = OptLevel::O3;

        luisa::vector<luisa::vector<std::byte>> containers(kJobs);
        luisa::vector<luisa::Hash128> hashes(kJobs);
        luisa::vector<bool> succeeded(kJobs, false);

        auto build_one = [&](uint32_t index) {
            auto result = build_worked_example(options);
            succeeded[index] = result.ok();
            if (!result.ok()) { return; }
            auto validation = Builder::validate(result.container_bytes);
            auto disassembly = Builder::disassemble(result.container_bytes);
            succeeded[index] = validation.ok() && disassembly.ok() &&
                               contains(text_of(disassembly), "dx.op.bufferStore.f32");
            containers[index] = result.container_bytes;
            hashes[index] = result.shader_hash;
        };

        // (a) luisa::fiber::scheduler + luisa::fiber::parallel
        Clock fiber_clock;
        {
            luisa::fiber::scheduler scheduler{};
            luisa::fiber::parallel(kJobs, [&](uint32_t index) { build_one(index); });
        }
        LUISA_INFO("dxil: {} fiber-parallel builds took {:.2f} ms.", kJobs, fiber_clock.toc());

        for (auto i = 0u; i < kJobs; i++) {
            expect(succeeded[i]) << "fiber job " << i << " failed";
            if (!succeeded[i]) { return; }
            expect(same_bytes(containers[i], containers[0u]))
                << "fiber job " << i << " produced a different container";
            auto same_hash = hashes[i].to_string() == hashes[0u].to_string();
            expect(same_hash) << "fiber job " << i << " produced a different shader hash";
        }

        // (b) OS threads
        Clock thread_clock;
        std::vector<std::vector<std::byte>> os_containers(kJobs);
        std::vector<luisa::Hash128> os_hashes(kJobs);
        std::vector<char> os_ok(kJobs, 0);
        {
            std::vector<std::thread> workers;
            workers.reserve(kJobs);
            for (auto i = 0u; i < kJobs; i++) {
                workers.emplace_back([&, i] {
                    auto result = build_worked_example(options);
                    os_ok[i] = result.ok() ? 1 : 0;
                    if (!result.ok()) { return; }
                    os_containers[i].assign(result.container_bytes.begin(),
                                            result.container_bytes.end());
                    os_hashes[i] = result.shader_hash;
                });
            }
            for (auto &worker : workers) { worker.join(); }
        }
        LUISA_INFO("dxil: {} thread-parallel builds took {:.2f} ms.", kJobs, thread_clock.toc());

        for (auto i = 0u; i < kJobs; i++) {
            expect(os_ok[i] != 0) << "thread job " << i << " failed";
            if (os_ok[i] == 0) { return; }
            expect(os_containers[i].size() == containers[0u].size());
            expect(std::memcmp(os_containers[i].data(), containers[0u].data(),
                               containers[0u].size()) == 0)
                << "thread job " << i << " produced a different container";
            auto same_hash = os_hashes[i].to_string() == hashes[0u].to_string();
            expect(same_hash) << "thread job " << i << " produced a different shader hash";
        }
    };
}

// ===========================================================================
// 12 - external Microsoft dxil.dll oracle (Windows only)
// ===========================================================================

#ifdef _WIN32
namespace oracle {

// Minimal COM ABI. Only the vtable slots we actually call are described; this
// keeps <windows.h>, <unknwn.h> and <dxcapi.h> out of the test translation unit.
using hresult = long;
constexpr hresult s_ok = 0L;
constexpr hresult e_fail = -2147467259L;// E_FAIL
constexpr hresult e_nointerface = -2147467262L;
constexpr hresult e_pointer = -2147467261L;

struct guid {
    uint32_t data1;
    uint16_t data2;
    uint16_t data3;
    uint8_t data4[8];
};

constexpr guid iid_unknown{0x00000000u, 0x0000u, 0x0000u,
                           {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
constexpr guid iid_dxc_blob{0x8ba5fb08u, 0x5195u, 0x40e2u,
                            {0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02}};
constexpr guid iid_dxc_validator{0xa6e82bd2u, 0x1fd7u, 0x4826u,
                                 {0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a}};
constexpr guid clsid_dxc_validator{0x8ca3e215u, 0xf728u, 0x4cf3u,
                                   {0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1}};

constexpr uint32_t dxc_validator_flags_in_place_edit = 1u;

[[nodiscard]] bool succeeded(hresult value) noexcept { return value >= 0; }

// IUnknown: 0 QueryInterface, 1 AddRef, 2 Release.
// IDxcBlob: 3 GetBufferPointer, 4 GetBufferSize.
// IDxcOperationResult: 3 GetStatus, 4 GetResult, 5 GetErrorBuffer.
using query_interface_fn = hresult (*)(void *self, const guid *iid, void **out);
using release_fn = unsigned long (*)(void *self);
using get_buffer_pointer_fn = void *(*)(void *self);
using get_buffer_size_fn = size_t (*)(void *self);
using get_status_fn = hresult (*)(void *self, hresult *status);
using get_error_buffer_fn = hresult (*)(void *self, void **errors);

[[nodiscard]] void *com_slot(void *object, unsigned index) noexcept {
    return static_cast<void **>(*static_cast<void ***>(object))[index];
}

template<typename Fn, typename... Args>
[[nodiscard]] auto com_call(void *object, unsigned index, Args... args) noexcept {
    return reinterpret_cast<Fn>(com_slot(object, index))(object, args...);
}

void com_release(void *object) noexcept {
    if (object != nullptr) { (void)com_call<release_fn>(object, 2u); }
}

// A minimal writable IDxcBlob; the validator edits the buffer in place.
struct blob {
    void **vtable;
    std::byte *data;
    size_t size;
    long references;
};

hresult blob_query_interface(void *self, const guid *iid, void **out) noexcept {
    if (out == nullptr) { return e_pointer; }
    if (iid == nullptr) { return e_pointer; }
    auto same = [iid](const guid &other) noexcept {
        return std::memcmp(iid, &other, sizeof(guid)) == 0;
    };
    if (same(iid_dxc_blob) || same(iid_unknown)) {
        *out = self;
        static_cast<blob *>(self)->references++;
        return s_ok;
    }
    *out = nullptr;
    return e_nointerface;
}

unsigned long blob_add_ref(void *self) noexcept {
    return static_cast<unsigned long>(++static_cast<blob *>(self)->references);
}

unsigned long blob_release(void *self) noexcept {
    return static_cast<unsigned long>(--static_cast<blob *>(self)->references);
}

void *blob_get_buffer_pointer(void *self) noexcept {
    return static_cast<blob *>(self)->data;
}

size_t blob_get_buffer_size(void *self) noexcept {
    return static_cast<blob *>(self)->size;
}

void *g_blob_vtable[5u] = {
    reinterpret_cast<void *>(&blob_query_interface),
    reinterpret_cast<void *>(&blob_add_ref),
    reinterpret_cast<void *>(&blob_release),
    reinterpret_cast<void *>(&blob_get_buffer_pointer),
    reinterpret_cast<void *>(&blob_get_buffer_size),
};

using dxc_create_instance_proc = hresult(const guid *clsid, const guid *iid, void **out);

// Reproduces the dxcvalidator.cpp hash-and-update step through Microsoft's
// signed dxil.dll: zero the header digest, validate with InPlaceEdit, and read
// the digest back.
struct validate_outcome {
    bool created{false};
    bool call_succeeded{false};
    bool status_succeeded{false};
    bool hash_matches{false};
    std::string errors;
};

[[nodiscard]] luisa::filesystem::path find_dxil_dll() noexcept {
    std::error_code error;
    auto candidate_is_file = [](const luisa::filesystem::path &path) noexcept {
        std::error_code ec;
        return luisa::filesystem::is_regular_file(path, ec) && !ec;
    };

    luisa::vector<luisa::filesystem::path> direct;
    if (!g_executable_directory.empty()) {
        direct.push_back(g_executable_directory / "dxil.dll");
    }
    {
        std::error_code ec;
        auto cwd = luisa::filesystem::current_path(ec);
        if (!ec) { direct.push_back(cwd / "dxil.dll"); }
    }
    direct.push_back(luisa::filesystem::path{"D:/DirectXShaderCompiler/build/Release/dxil.dll"});
    direct.push_back(luisa::filesystem::path{"D:/DirectXShaderCompiler/build/Release/bin/dxil.dll"});
    for (auto &path : direct) {
        if (candidate_is_file(path)) { return path; }
    }

    // SDKs/dx_sdk_*/dxil.dll next to the executable or any of its ancestors.
    auto directory = g_executable_directory;
    for (auto depth = 0u; depth < 8u && !directory.empty(); depth++) {
        auto sdk_root = directory / "SDKs";
        if (candidate_is_file(sdk_root) == false &&
            luisa::filesystem::is_directory(sdk_root, error) && !error) {
            for (auto it = luisa::filesystem::directory_iterator{sdk_root, error};
                 !error && it != luisa::filesystem::directory_iterator{};
                 it.increment(error)) {
                std::error_code inner;
                if (!it->is_directory(inner) || inner) { continue; }
                auto path = it->path() / "dxil.dll";
                if (candidate_is_file(path)) { return path; }
            }
            error.clear();
        }
        if (!directory.has_parent_path() || directory.parent_path() == directory) { break; }
        directory = directory.parent_path();
    }
    return {};
}

[[nodiscard]] validate_outcome validate_with_dxil_dll(
    const luisa::filesystem::path &module_path,
    const luisa::vector<std::byte> &container) noexcept {
    validate_outcome outcome;
    auto module = DynamicModule::load_exact(module_path);
    if (!module) {
        outcome.errors = "failed to load dxil.dll";
        return outcome;
    }
    auto create_instance = module.function<dxc_create_instance_proc>("DxcCreateInstance");
    if (create_instance == nullptr) {
        outcome.errors = "DxcCreateInstance is not exported by dxil.dll";
        return outcome;
    }
    void *validator = nullptr;
    auto hr = create_instance(&clsid_dxc_validator, &iid_dxc_validator, &validator);
    if (!succeeded(hr) || validator == nullptr) {
        outcome.errors = "DxcCreateInstance(CLSID_DxcValidator) failed";
        return outcome;
    }
    outcome.created = true;

    std::vector<std::byte> buffer{container.begin(), container.end()};
    if (buffer.size() < kContainerFixedHeaderSize) {
        outcome.errors = "container too small";
        com_release(validator);
        return outcome;
    }
    std::fill_n(buffer.begin() + kContainerHashOffset, kContainerHashSize, std::byte{0});

    blob shader_blob{};
    shader_blob.vtable = g_blob_vtable;
    shader_blob.data = buffer.data();
    shader_blob.size = buffer.size();
    shader_blob.references = 1;

    void *operation_result = nullptr;
    hr = com_call<hresult (*)(void *, void *, uint32_t, void **)>(
        validator, 3u, static_cast<void *>(&shader_blob),
        dxc_validator_flags_in_place_edit, &operation_result);
    outcome.call_succeeded = succeeded(hr);
    if (operation_result != nullptr) {
        hresult status = e_fail;
        (void)com_call<get_status_fn>(operation_result, 3u, &status);
        outcome.status_succeeded = succeeded(status);
        void *error_blob = nullptr;
        if (succeeded(com_call<get_error_buffer_fn>(operation_result, 5u, &error_blob)) &&
            error_blob != nullptr) {
            auto *text = static_cast<const char *>(
                com_call<get_buffer_pointer_fn>(error_blob, 3u));
            auto size = com_call<get_buffer_size_fn>(error_blob, 4u);
            if (text != nullptr && size != 0u) {
                outcome.errors.assign(text, size);
            }
            com_release(error_blob);
        }
        com_release(operation_result);
    }
    com_release(validator);

    auto expected = container_hash_bytes(luisa::span<const std::byte>{container});
    auto actual = container_hash_bytes(luisa::span<const std::byte>{
        reinterpret_cast<const std::byte *>(buffer.data()), buffer.size()});
    outcome.hash_matches = std::memcmp(expected.data(), actual.data(),
                                       kContainerHashSize) == 0;
    return outcome;
}

}// namespace oracle
#endif

void register_external_oracle() {

    "external_dxil_dll_oracle"_test = [] {
#ifdef _WIN32
        auto module_path = oracle::find_dxil_dll();
        if (module_path.empty()) {
            LUISA_WARNING("dxil: no Microsoft dxil.dll found; the external oracle is skipped.");
            expect(true);
            return;
        }
        LUISA_INFO("dxil: external oracle uses '{}'.",
                   luisa::to_string(module_path));

        if (g_oracle_samples.empty()) {
            auto fallback = build_worked_example();
            if (fallback.ok()) { publish_sample("oracle_fallback", fallback.container_bytes); }
        }
        expect(!g_oracle_samples.empty());
        if (g_oracle_samples.empty()) { return; }

        for (const auto &sample : g_oracle_samples) {
            auto outcome = oracle::validate_with_dxil_dll(module_path, sample.container);
            if (!outcome.created) {
                LUISA_WARNING("dxil: dxil.dll oracle unavailable ({}); skipped.",
                              outcome.errors.c_str());
                expect(true);
                return;
            }
            expect(outcome.call_succeeded)
                << sample.label.c_str() << ": Validate failed: " << outcome.errors.c_str();
            expect(outcome.status_succeeded)
                << sample.label.c_str() << ": validation status: " << outcome.errors.c_str();
            expect(outcome.hash_matches)
                << sample.label.c_str()
                << ": Builder::sign_retail_hash disagrees with Microsoft dxil.dll";
            LUISA_INFO("dxil: dxil.dll oracle '{}' -> status ok, hash {}.",
                       sample.label.c_str(),
                       outcome.hash_matches ? "match" : "MISMATCH");
        }
#else
        LUISA_INFO("dxil: external dxil.dll oracle is Windows only; skipped.");
        expect(true);
#endif
    };
}

// ===========================================================================
// Test 13: Optional DirectX 12 GPU execution smoke test (--gpu on Windows)
// ===========================================================================

void register_gpu_native_shader_smoke(bool enable_gpu, const char *program_path) {
    "gpu_native_shader_dx_smoke"_test = [enable_gpu, program_path] {
#if defined(_WIN32)
        if (!enable_gpu) {
            LUISA_INFO("dxil: GPU smoke test skipped (pass --gpu to run on D3D12).");
            expect(true);
            return;
        }
        // Build a cs_6_0 RWByteAddressBuffer compute shader:
        //   RWByteAddressBuffer output : register(u0);
        //   [numthreads(64, 1, 1)]
        //   void main(uint3 tid : SV_DispatchThreadID) {
        //       output.Store(tid.x * 4, asuint((float)tid.x * 2.0f));
        //   }
        Builder builder{ShaderModel::cs(6u, 0u), "gpu_smoke"};
        auto i32 = builder.make_int_type(32u);
        auto f32 = builder.make_float_type(32u);
        auto fn = builder.make_function(
            builder.make_function_type(builder.make_void_type(), {}), "main");
        auto entry = builder.make_block(fn, "entry");
        builder.set_build_point(entry);
        builder.set_entry_function(fn, "main");
        builder.set_compute_props(64u, 1u, 1u);

        UAVDesc uav_desc;
        uav_desc.name = "output";
        uav_desc.kind = ResourceKind::RawBuffer;
        uav_desc.comp_type = CompType::I32;
        uav_desc.reg_slot = 0u;
        uav_desc.reg_space = 0u;
        auto uav = builder.add_uav(uav_desc);

        auto handle = builder.create_resource_handle(uav);
        auto tid_x = builder.create_thread_id(0u);
        auto byte_offset = builder.create_bin_op(BinaryOp::Mul, tid_x, builder.make_int_constant(32u, 4u));
        auto tid_f = builder.create_cast(CastOp::UIToFP, tid_x, f32);
        auto doubled = builder.create_bin_op(BinaryOp::FMul, tid_f, builder.make_float_constant(2.0f));
        auto bits = builder.create_cast(CastOp::BitCast, doubled, i32);
        builder.create_raw_buffer_store(
            handle, byte_offset, ValueId{},
            {bits, ValueId{}, ValueId{}, ValueId{}}, 0x1u, 4u, i32);
        builder.create_return();

        auto build_res = builder.build();
        expect(build_res.ok()) << build_res.diagnostics.format_all().c_str();
        if (!build_res.ok()) { return; }

        luisa::compute::Context ctx{program_path != nullptr ? program_path : ""};
        auto device = ctx.create_device("dx");
        auto *native_ext = device.extension<luisa::compute::NativeShaderExt>();
        expect(native_ext != nullptr);
        if (native_ext == nullptr) { return; }

        luisa::compute::NativeShaderCompileResult compile_res;
        compile_res.binary = std::move(build_res.container_bytes);
        compile_res.language = luisa::compute::NativeShaderLanguage::HLSL;
        compile_res.stage = luisa::compute::NativeShaderStage::Compute;
        compile_res.block_size = luisa::uint3{64u, 1u, 1u};
        compile_res.shader_model = 60u;
        compile_res.entry_point = "main";
        luisa::compute::NativeShaderResourceBinding binding;
        binding.kind = luisa::compute::NativeShaderResourceKind::RWByteAddressBuffer;
        binding.register_index = 0u;
        binding.space_index = 0u;
        binding.array_size = 1u;
        binding.usage = luisa::compute::Usage::READ_WRITE;
        compile_res.bindings.push_back(binding);

        auto metadata = native_ext->load(compile_res);
        expect(metadata.valid()) << "NativeShaderExt failed to load DXIL container";
        if (!metadata.valid()) { return; }
        luisa::compute::NativeShader shader{*native_ext, std::move(metadata)};

        constexpr uint32_t kCount = 256u;
        auto stream = device.create_stream();
        auto out_buf = device.create_buffer<float>(kCount);
        luisa::vector<float> host(kCount, -1.0f);

        auto launcher = shader.launcher();
        launcher.add_buffer_by_index(0u, out_buf.view(), luisa::compute::Usage::WRITE);
        luisa::compute::CommandList cmdlist;
        cmdlist << std::move(launcher).build(luisa::uint3{kCount, 1u, 1u})
                << out_buf.copy_to(host.data());
        stream << cmdlist.commit() << luisa::compute::synchronize();

        uint32_t mismatches = 0u;
        for (uint32_t i = 0u; i < kCount; ++i) {
            if (host[i] != static_cast<float>(i) * 2.0f) { ++mismatches; }
        }
        expect(eq(mismatches, 0u)) << "GPU readback mismatched expected tid.x * 2.0f";
        LUISA_INFO("dxil: D3D12 GPU NativeShaderExt smoke test verified {} elements (host[0]={}, host[255]={}).",
                   kCount, host[0], host[kCount - 1u]);
#else
        (void)enable_gpu;
        (void)program_path;
        LUISA_INFO("dxil: D3D12 GPU smoke test is Windows only; skipped.");
        expect(true);
#endif
    };
}

// ===========================================================================
// main
// ===========================================================================

int main(int argc, char *argv[]) {
    bool enable_gpu = false;
    luisa::vector<const char *> ut_argv;
    ut_argv.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        if (i > 0 && argv[i] != nullptr && std::string_view{argv[i]} == "--gpu") {
            enable_gpu = true;
            continue;
        }
        ut_argv.push_back(argv[i]);
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        static_cast<int>(ut_argv.size()), ut_argv.data());
    log_level_info();
    if (argc > 0 && argv[0] != nullptr) {
        luisa::filesystem::path executable;
        if (luisa::path_from_narrow(argv[0], executable) && executable.has_parent_path()) {
            g_executable_directory = executable.parent_path();
        }
    }

    register_worked_example();
    register_opt_levels();
    register_graphics();
    register_resource_zoo();
    register_structured_control_flow();
    register_wave_and_precise();
    register_root_signature();
    register_raytracing_library();
    register_disassemble_roundtrip();
    register_invalid_ir();
    register_parallel_builds();
    register_external_oracle();
    register_gpu_native_shader_smoke(enable_gpu, argc > 0 ? argv[0] : nullptr);
    return 0;
}