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
//  12  exact_float_bits_constants               - bit-exact f16/f32/f64 payloads
//  13  external_dxil_dll_oracle                 - Microsoft dxil.dll (@Windows,
//                                                 disabled in LUISA_ENABLE_XIR
//                                                 builds: internal validation is
//                                                 used instead of any dxil.dll)
//  14  gpu_native_shader_dx_smoke               - D3D12 NativeShaderExt (--gpu;
//                                                 HLSL-tagged path excluded in
//                                                 LUISA_ENABLE_XIR builds, where
//                                                 the same container is verified
//                                                 with validate + retail hashing)
//  15  builder_regressions - precise-on-constant is a no-op, fused FMad
// constant folding, zero-filled hoisted constant
// arrays, a conditional self-loop, and inline-ray-query
// constant origin/direction operands and block order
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
// The external dxil.dll oracle is the only consumer of DynamicModule, and it is
// compiled out in strict XIR builds, so the header is not pulled in there.
#if defined(_WIN32) && !defined(LUISA_ENABLE_XIR)
#include <luisa/core/dynamic_module.h>
#endif
// The HLSL-tagged NativeShaderExt / D3D12 smoke test is excluded from strict XIR
// builds (LUISA_ENABLE_XIR), so none of its runtime headers are included then.
#if defined(_WIN32) && !defined(LUISA_ENABLE_XIR)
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

// APInt-style signed decimal, i.e. how LLVM 3.7 prints an integer constant.
[[nodiscard]] int32_t as_signed_i32(uint32_t bits) noexcept {
    return bits <= 0x7FFFFFFFu ? static_cast<int32_t>(bits)
                               : -static_cast<int32_t>(~bits) - 1;
}

// Zero padded uppercase hexadecimal, for diagnostic messages.
[[nodiscard]] luisa::string hex_bits(uint64_t value, uint32_t digits) noexcept {
    constexpr std::string_view kDigits = "0123456789ABCDEF";
    luisa::string result(digits, '0');
    for (auto i = 0u; i < digits; i++) {
        result[digits - 1u - i] = kDigits[static_cast<size_t>((value >> (4u * i)) & 0xFu)];
    }
    return result;
}

// True if the textual DXIL keeps the UAV store that was emitted. Optimizing
// pipelines may lower `dx.op.rawBufferStore` to the equivalent typed
// `dx.op.bufferStore`, so both spellings are accepted.
[[nodiscard]] bool contains_uav_store(luisa::string_view text) noexcept {
    return contains(text, "dx.op.rawBufferStore") ||
           contains(text, "dx.op.bufferStore");
}

// Counts `literal` occurrences that are *not* a prefix of a longer decimal, so
// "i32 1" never matches the prefix of "i32 16".
[[nodiscard]] size_t count_exact_literals(luisa::string_view text,
                                          luisa::string_view literal) noexcept {
    if (literal.empty()) { return 0u; }
    size_t count = 0u;
    size_t pos = 0u;
    while ((pos = text.find(literal, pos)) != luisa::string_view::npos) {
        auto end = pos + literal.size();
        if (end >= text.size() || text[end] < '0' || text[end] > '9') { count++; }
        pos = end;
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

// ---- Test 12: bit-exact IEEE-754 constant constructors -------------------
//
// The encodings that a host FPU round trip (or APFloat(float)/APFloat(double))
// would destroy: -0.0, +/-inf, a quiet NaN with a specific payload and the
// smallest positive subnormal, for all three widths.
//
// The shader bitcasts every constant to an integer and stores it into a
// RWByteAddressBuffer.  ConstantFold::FoldBitCast folds the cast (and the
// i64 -> i32 hi/lo split), so the decimal integer literal in the IR dump *is*
// the IEEE-754 payload, which makes the assertion independent of the
// assembler's floating point notation.  Every constant additionally feeds a
// non-foldable FP consumer (fadd/select) so the textual float literal
// (-0.000000e+00, 0x7FF0000000000000, 0xH8000, ...) is checked as well.

struct HalfBitsCase {
    const char *label;
    uint16_t bits;
    const char *fp_literal;// literal printed for the f16-typed (select) use
};

constexpr std::array<HalfBitsCase, 5u> kHalfBitsCases{{
    {"negative_zero", 0x8000u, "0xH8000"},
    {"positive_infinity", 0x7C00u, "0xH7C00"},
    {"negative_infinity", 0xFC00u, "0xHFC00"},
    {"quiet_nan_payload", 0x7E12u, "0xH7E12"},
    {"smallest_subnormal", 0x0001u, "0xH0001"},
}};

struct FloatBitsCase {
    const char *label;
    uint32_t bits;
    const char *fp_literal;// literal printed for the f32-typed (fadd) use
};

constexpr std::array<FloatBitsCase, 5u> kFloatBitsCases{{
    {"negative_zero", 0x80000000u, "-0.000000e+00"},
    {"positive_infinity", 0x7F800000u, "0x7FF0000000000000"},
    {"negative_infinity", 0xFF800000u, "0xFFF0000000000000"},
    // binary32 -> binary64 widening keeps the NaN payload: the 23-bit fraction
    // 0x401234 is shifted left by 29 bits -> 0x7FF8024680000000.
    {"quiet_nan_payload", 0x7FC01234u, "0x7FF8024680000000"},
    {"smallest_subnormal", 0x00000001u, "0x36A0000000000000"},
}};

struct DoubleBitsCase {
    const char *label;
    uint64_t bits;
    const char *fp_literal;// literal printed for the f64-typed (fadd) use
};

constexpr std::array<DoubleBitsCase, 5u> kDoubleBitsCases{{
    {"negative_zero", 0x8000000000000000ull, "-0.000000e+00"},
    {"positive_infinity", 0x7FF0000000000000ull, "0x7FF0000000000000"},
    {"negative_infinity", 0xFFF0000000000000ull, "0xFFF0000000000000"},
    {"quiet_nan_payload", 0x7FF8000000001234ull, "0x7FF8000000001234"},
    // The only binary64 subnormal in the 4.94e-324 decade: the assembler prints
    // it in %e form because re-parsing that literal yields the same bit pattern.
    {"smallest_subnormal", 0x0000000000000001ull, "4.940656e-324"},
}};

// Payloads that only reach the builder through the value-passing constructors.
constexpr uint32_t kFloatValueNanBits = 0x7FC0DEADu;
constexpr uint64_t kDoubleValueNanBits = 0x7FF800000000BEEFull;

[[nodiscard]] BuildResult build_exact_bits_shader(OptLevel opt_level,
                                                 luisa::string *out_pre_opt_ir) noexcept {
    Builder builder{ShaderModel::cs(6u, 2u), "exact_float_bits"};
    builder.set_use_min_precision(false);// native f16, mirrors test 5
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto u32 = builder.make_int_type(32u);
    auto i16 = builder.make_int_type(16u);
    auto i64 = builder.make_int_type(64u);
    auto f32 = builder.make_float_type(32u);
    auto f64 = builder.make_float_type(64u);

    auto resource = add_raw_uav(builder, "bits", 0u);
    auto handle = builder.create_resource_handle(resource);
    auto tid = builder.create_thread_id(0u);

    uint32_t next_slot = 0u;
    auto store_payload = [&](ValueId value) {
        builder.create_raw_buffer_store(
            handle, builder.make_int_constant(32u, 4u * next_slot++), ValueId{},
            std::array<ValueId, 4u>{value, ValueId{}, ValueId{}, ValueId{}},
            0x1u, 4u, u32);
    };

    // 16-bit payloads survive as half -> i16 -> i32 (zero extended).
    auto is_thread_zero = builder.create_cmp(CmpPred::ICmpEQ, tid,
                                             builder.make_int_constant(32u, 0u));
    auto half_zero = builder.make_float16_bits_constant(0x0000u);
    for (const auto &test_case : kHalfBitsCases) {
        auto value = builder.make_float16_bits_constant(test_case.bits);
        store_payload(builder.create_cast(
            CastOp::ZExt, builder.create_cast(CastOp::BitCast, value, i16), u32));
        // Runtime-dependent (never folded) use that keeps the f16 literal alive.
        (void)builder.create_select(is_thread_zero, value, half_zero);
    }

    // 32-bit payloads are a single bitcast.
    auto tid_f32 = builder.create_cast(CastOp::UIToFP, tid, f32);
    for (const auto &test_case : kFloatBitsCases) {
        auto value = builder.make_float32_bits_constant(test_case.bits);
        store_payload(builder.create_cast(CastOp::BitCast, value, u32));
        (void)builder.create_bin_op(BinaryOp::FAdd, tid_f32, value);
    }

    // 64-bit payloads are split into their low/high 32-bit halves.
    auto tid_f64 = builder.create_cast(CastOp::UIToFP, tid, f64);
    auto high_shift = builder.make_int_constant(64u, 32u);
    auto store_bits64 = [&](ValueId bits) {
        store_payload(builder.create_cast(CastOp::Trunc, bits, u32));
        store_payload(builder.create_cast(
            CastOp::Trunc,
            builder.create_bin_op(BinaryOp::LShr, bits, high_shift), u32));
    };
    for (const auto &test_case : kDoubleBitsCases) {
        auto value = builder.make_float64_bits_constant(test_case.bits);
        store_bits64(builder.create_cast(CastOp::BitCast, value, i64));
        (void)builder.create_bin_op(BinaryOp::FAdd, tid_f64, value);
    }

    // The value-passing constructors (make_float_constant/make_double_constant)
    // must be bit-exact as well: a host NaN payload and the sign of -0.0 have to
    // survive the float/double parameter round trip (std::memcpy path).
    auto nan32_bits = kFloatValueNanBits;
    float nan32 = 0.0f;
    std::memcpy(&nan32, &nan32_bits, sizeof(nan32));
    store_payload(builder.create_cast(CastOp::BitCast,
                                     builder.make_float_constant(nan32), u32));
    store_payload(builder.create_cast(CastOp::BitCast,
                                     builder.make_float_constant(-0.0f), u32));

    auto nan64_bits = kDoubleValueNanBits;
    double nan64 = 0.0;
    std::memcpy(&nan64, &nan64_bits, sizeof(nan64));
    store_bits64(builder.create_cast(CastOp::BitCast,
                                     builder.make_double_constant(nan64), i64));
    store_bits64(builder.create_cast(CastOp::BitCast,
                                     builder.make_double_constant(-0.0), i64));

    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    if (out_pre_opt_ir != nullptr) { *out_pre_opt_ir = builder.dump_pre_opt_ir(); }
    BuildOptions options;
    options.opt_level = opt_level;
    return builder.build(options);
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

    "inlining_fmad_folded_to_arithmetic"_test = [] {
        // Cloning helper(0, x*x) simplifies mad(0, 0, x*x) to an instruction
        // that is neither a constant nor a call. It must not enter the call graph.
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            Builder b{ShaderModel::cs(6u, 0u), "inline_fmad"};
            b.set_default_fast_math_flags(FastMathFlags::fast());
            auto f32 = b.make_float_type(32u);
            std::array params{f32, f32};
            auto fn_type = b.make_function_type(f32, span_of(params));
            auto helper = b.make_function(fn_type, "helper", Linkage::Internal, true);
            b.set_build_point(b.make_block(helper, "entry"));
            auto a = b.function_param(helper, 0u);
            auto c = b.function_param(helper, 1u);
            std::array args{a, a, c};
            b.create_return(b.create_dxil_op(DxilOpCode::FMad, f32, span_of(args)));

            BlockId entry{};
            auto main_fn = add_entry_function(b, "main", entry);
            auto tid = b.create_thread_id(0u);
            auto x = b.create_cast(CastOp::UIToFP, tid, f32);
            auto square = b.create_bin_op(BinaryOp::FMul, x, x);
            std::array operands{b.make_float_constant(0.0f), square};
            auto value = b.create_call(helper, span_of(operands));
            auto uav = b.create_resource_handle(add_raw_uav(b, "out", 0u));
            auto i32 = b.make_int_type(32u);
            auto offset = b.create_bin_op(BinaryOp::Mul, tid, b.make_int_constant(32u, 4u));
            auto bits = b.create_cast(CastOp::BitCast, value, i32);
            b.create_raw_buffer_store(uav, offset, ValueId{},
                                      {bits, ValueId{}, ValueId{}, ValueId{}}, 0x1u, 4u, i32);
            b.create_return();
            b.set_entry_function(main_fn, "main");
            b.set_compute_props(64u, 1u, 1u);

            BuildOptions options{};
            options.opt_level = level;
            auto result = b.build(options);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            auto validation = Builder::validate(result.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
            auto decoded = Builder::disassemble(result.container_bytes);
            expect(decoded.ok()) << decoded.diagnostics.format_all().c_str();
            if (!decoded.ok()) { continue; }
            auto text = text_of(decoded);
            expect(contains(text, "fmul"));
            expect(!contains(text, "call float @helper("));
        }
    };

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
// 12 - exact_float_bits_constants
// ===========================================================================

void register_exact_float_bits() {

    "exact_float_bits_constants"_test = [] {
        // ---- (a) pre-optimization IR: the folded integer literals are the
        //          exact IEEE-754 payloads of the constructors -------------
        luisa::string pre_opt_ir;
        auto o0_result = build_exact_bits_shader(OptLevel::O0, &pre_opt_ir);
        expect(o0_result.ok()) << o0_result.diagnostics.format_all().c_str();
        if (!o0_result.ok()) { return; }
        publish_sample("exact_float_bits_O0", o0_result.container_bytes);

        expect(!pre_opt_ir.empty()) << "dump_pre_opt_ir must publish the emitted IR";
        if (pre_opt_ir.empty()) { return; }
        auto ir = view_of(pre_opt_ir);

        // Every constructor emits the payload verbatim: the integer literals
        // below are produced by ConstantFold::FoldBitCast from the APFloat bits,
        // so they can only match if the constant was built bit-exactly.
        // (Some payloads coincide across widths - 0x0001 and 0x8000'0000 are
        // shared - hence "at least once" here and exact counts below.)
        for (const auto &test_case : kHalfBitsCases) {
            auto literal = luisa::format("i32 {}", as_signed_i32(test_case.bits));
            expect(count_exact_literals(ir, view_of(literal)) >= 1u)
                << test_case.label << ": half payload 0x"
                << hex_bits(test_case.bits, 4u).c_str() << " is not in the pre-opt IR";
            expect(contains(ir, test_case.fp_literal))
                << test_case.label << ": f16 literal " << test_case.fp_literal << " missing";
        }

        for (const auto &test_case : kFloatBitsCases) {
            auto literal = luisa::format("i32 {}", as_signed_i32(test_case.bits));
            expect(count_exact_literals(ir, view_of(literal)) >= 1u)
                << test_case.label << ": float32 payload 0x"
                << hex_bits(test_case.bits, 8u).c_str() << " is not in the pre-opt IR";
            expect(contains(ir, test_case.fp_literal))
                << test_case.label << ": f32 literal " << test_case.fp_literal << " missing";
        }

        // double -> i64 bitcast -> (lo, hi): two literals per constant.
        for (const auto &test_case : kDoubleBitsCases) {
            auto low = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(test_case.bits)));
            auto high = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(test_case.bits >> 32u)));
            expect(count_exact_literals(ir, view_of(low)) >= 1u)
                << test_case.label << ": low half of 0x"
                << hex_bits(test_case.bits, 16u).c_str() << " is not in the pre-opt IR";
            expect(count_exact_literals(ir, view_of(high)) >= 1u)
                << test_case.label << ": high half of 0x"
                << hex_bits(test_case.bits, 16u).c_str() << " is not in the pre-opt IR";
            expect(contains(ir, test_case.fp_literal))
                << test_case.label << ": f64 literal " << test_case.fp_literal << " missing";
        }

        // A NaN payload is unique to its constructor call, so an exact count also
        // proves the payload was not collapsed onto the canonical quiet NaN
        // (which would print a zero payload instead).
        expect(count_exact_literals(ir, "i32 32274") == 1u)// 0x7E12
            << "the f16 quiet NaN payload must survive verbatim";
        expect(count_exact_literals(ir, "i32 2143294004") == 1u)// 0x7FC01234
            << "the f32 quiet NaN payload must survive verbatim";
        expect(count_exact_literals(ir, "i32 4660") == 1u)// low half of 0x7FF8000000001234
            << "the f64 quiet NaN payload must survive verbatim";

        // -0.0 keeps its sign bit through the decimal notation, and +-inf are
        // widened to the IEEE-754 binary64 hex form (float and double variants
        // share the same literal, hence the count of two).
        expect(count_occurrences(ir, "-0.000000e+00") == 2u)
            << "-0.0 must print with its sign for both float and double";
        expect(count_occurrences(ir, "0x7FF0000000000000") == 2u)
            << "+inf must print exactly";
        expect(count_occurrences(ir, "0xFFF0000000000000") == 2u)
            << "-inf must print exactly";

        // ---- (b) the value-passing constructors are bit-exact as well ------
        auto nan32_literal = luisa::format("i32 {}", as_signed_i32(kFloatValueNanBits));
        expect(count_exact_literals(ir, view_of(nan32_literal)) == 1u)
            << "make_float_constant must forward the NaN payload 0x"
            << hex_bits(kFloatValueNanBits, 8u).c_str() << " verbatim";
        auto nan64_low = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(kDoubleValueNanBits)));
        auto nan64_high = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(kDoubleValueNanBits >> 32u)));
        expect(count_exact_literals(ir, view_of(nan64_low)) == 1u)
            << "make_double_constant must forward the NaN payload 0x"
            << hex_bits(kDoubleValueNanBits, 16u).c_str() << " verbatim";
        // 0x7FF80000 also appears as the high half of 0x7FF8000000001234.
        expect(count_exact_literals(ir, view_of(nan64_high)) >= 2u)
            << "make_double_constant must forward the NaN payload 0x"
            << hex_bits(kDoubleValueNanBits, 16u).c_str() << " verbatim";
        // make_float_constant(-0.0f) / make_double_constant(-0.0): 0x8000'0000
        // and 0x8000'0000'0000'0000 add two more "-2147483648" halves on top of
        // the bit-constructor cases of 0x80000000 and 0x8000000000000000.
        expect(count_exact_literals(ir, "i32 -2147483648") == 4u)
            << "the sign of -0.0 must survive the float/double value paths";

        // ---- (c) the O0 container keeps the payloads after legalization ----
        auto o0_validation = Builder::validate(o0_result.container_bytes);
        expect(o0_validation.ok()) << o0_validation.diagnostics.format_all().c_str();
        auto o0_disassembly = Builder::disassemble(o0_result.container_bytes);
        expect(o0_disassembly.ok()) << o0_disassembly.diagnostics.format_all().c_str();
        if (!o0_disassembly.ok()) { return; }
        auto o0_text = text_of(o0_disassembly);
        expect(contains_uav_store(o0_text))
            << "the payload stores must survive O0 legalization";
        expect(contains(o0_text, "NumThreads=(64,1,1)"));
        for (const auto &test_case : kFloatBitsCases) {
            auto literal = luisa::format("i32 {}", as_signed_i32(test_case.bits));
            expect(count_exact_literals(o0_text, view_of(literal)) >= 1u)
                << test_case.label << ": float32 payload lost at O0";
        }
        for (const auto &test_case : kDoubleBitsCases) {
            auto high = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(test_case.bits >> 32u)));
            expect(count_exact_literals(o0_text, view_of(high)) >= 1u)
                << test_case.label << ": high half of a double payload lost at O0";
        }

        // ---- (d) O2 must neither canonicalize a NaN nor drop a -0.0 --------
        auto o2_result = build_exact_bits_shader(OptLevel::O2, nullptr);
        expect(o2_result.ok()) << o2_result.diagnostics.format_all().c_str();
        if (!o2_result.ok()) { return; }
        publish_sample("exact_float_bits_O2", o2_result.container_bytes);
        auto o2_validation = Builder::validate(o2_result.container_bytes);
        expect(o2_validation.ok()) << o2_validation.diagnostics.format_all().c_str();
        auto o2_disassembly = Builder::disassemble(o2_result.container_bytes);
        expect(o2_disassembly.ok()) << o2_disassembly.diagnostics.format_all().c_str();
        if (!o2_disassembly.ok()) { return; }
        auto o2_text = text_of(o2_disassembly);
        expect(contains_uav_store(o2_text))
            << "the payload stores must survive O2 optimization";
        for (const auto &test_case : kFloatBitsCases) {
            auto literal = luisa::format("i32 {}", as_signed_i32(test_case.bits));
            expect(count_exact_literals(o2_text, view_of(literal)) >= 1u)
                << test_case.label << ": float32 payload changed at O2";
        }
        for (const auto &test_case : kDoubleBitsCases) {
            auto low = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(test_case.bits)));
            auto high = luisa::format("i32 {}", as_signed_i32(static_cast<uint32_t>(test_case.bits >> 32u)));
            expect(count_exact_literals(o2_text, view_of(low)) >= 1u)
                << test_case.label << ": low half of a double payload changed at O2";
            expect(count_exact_literals(o2_text, view_of(high)) >= 1u)
                << test_case.label << ": high half of a double payload changed at O2";
        }
    };
}

// ===========================================================================
// 13 - external Microsoft dxil.dll oracle (Windows only, never in XIR builds)
// ===========================================================================

// Strict XIR builds (LUISA_ENABLE_XIR) must never look for, load or call an
// external Microsoft dxil.dll: the oracle namespace - and with it every
// DynamicModule / COM ABI declaration below - is compiled out entirely and the
// test falls back to the in-tree Builder::validate() path.
#if defined(_WIN32) && !defined(LUISA_ENABLE_XIR)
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
#if defined(LUISA_ENABLE_XIR)
        // Strict XIR builds are self-contained: no external dxil.dll probing of
        // any kind (no file search, no DynamicModule::load_exact, no COM call).
        // The very same samples are re-checked with the in-tree validator.
        LUISA_INFO("dxil: external dxil.dll probing is disabled in strict XIR builds "
                   "(LUISA_ENABLE_XIR); validating {} sample(s) with Builder::validate instead.",
                   g_oracle_samples.size());
        if (g_oracle_samples.empty()) {
            auto fallback = build_worked_example();
            if (fallback.ok()) { publish_sample("oracle_fallback", fallback.container_bytes); }
        }
        expect(!g_oracle_samples.empty());
        if (g_oracle_samples.empty()) { return; }
        for (const auto &sample : g_oracle_samples) {
            auto validation = Builder::validate(sample.container);
            expect(validation.ok())
                << sample.label.c_str() << ": " << validation.diagnostics.format_all().c_str();
            expect(!Builder::sign_retail_hash(sample.container).empty())
                << sample.label.c_str() << ": the retail hasher must sign the container";
        }
#elif defined(_WIN32)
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
// Test 14: Optional DirectX 12 GPU execution smoke test (--gpu on Windows)
// ===========================================================================
//
// The `gpu_smoke` container is built on every platform so that the very same
// DXIL is available to the D3D12 NativeShaderExt path (Windows, non-XIR builds)
// and to the host-side validation fallback (strict XIR builds).

// Builds a cs_6_0 RWByteAddressBuffer compute shader:
//   RWByteAddressBuffer output : register(u0);
//   [numthreads(64, 1, 1)]
//   void main(uint3 tid : SV_DispatchThreadID) {
//       output.Store(tid.x * 4, asuint((float)tid.x * 2.0f));
//   }
[[nodiscard]] BuildResult build_gpu_smoke_shader() noexcept {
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

    return builder.build();
}

void register_gpu_native_shader_smoke(bool enable_gpu, const char *program_path) {
    "gpu_native_shader_dx_smoke"_test = [enable_gpu, program_path] {
#if defined(LUISA_ENABLE_XIR)
        // Strict XIR builds never touch the HLSL-tagged NativeShaderExt path
        // (its header is not even included), so the smoke test degrades to
        // host-side verification of the identical `gpu_smoke` container.
        (void)program_path;
        if (enable_gpu) {
            LUISA_WARNING("dxil: HLSL-tagged NativeShaderExt is excluded in strict XIR builds "
                          "(LUISA_ENABLE_XIR); D3D12 GPU execution is skipped and the gpu_smoke "
                          "container is verified on the host instead (the native binary path "
                          "will replace it once available).");
        } else {
            LUISA_INFO("dxil: GPU smoke test skipped (pass --gpu to run on D3D12); verifying the "
                       "gpu_smoke container on the host instead.");
        }

        auto build_res = build_gpu_smoke_shader();
        expect(build_res.ok()) << build_res.diagnostics.format_all().c_str();
        if (!build_res.ok()) { return; }
        publish_sample("gpu_smoke", build_res.container_bytes);

        auto validation = Builder::validate(build_res.container_bytes);
        expect(validation.ok()) << validation.diagnostics.format_all().c_str();
        auto bytes = luisa::span<const std::byte>{build_res.container_bytes};
        expect(is_dxbc_container(bytes));
        expect(container_has_part(bytes, "DXIL"));
        expect(container_hash_is_non_zero(bytes))
            << "the retail hasher must fill DxilContainerHeader::Hash";
        auto resigned = Builder::sign_retail_hash(bytes);
        expect(!resigned.empty()) << "the retail hasher must accept the container";
        expect(same_bytes(resigned, build_res.container_bytes))
            << "retail hashing must be idempotent";
        auto disassembly = Builder::disassemble(build_res.container_bytes);
        expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
        if (disassembly.ok()) {
            auto text = text_of(disassembly);
            expect(contains_uav_store(text))
                << "the gpu_smoke UAV store must survive legalization";
            expect(contains(text, "NumThreads=(64,1,1)"));
        }
        LUISA_INFO("dxil: LUISA_ENABLE_XIR build - gpu_smoke container verified on the host "
                   "({} bytes, hash {}).",
                   build_res.container_bytes.size(),
                   build_res.shader_hash.to_string().c_str());
#elif defined(_WIN32)
        if (!enable_gpu) {
            LUISA_INFO("dxil: GPU smoke test skipped (pass --gpu to run on D3D12).");
            expect(true);
            return;
        }
        auto build_res = build_gpu_smoke_shader();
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
// 15 - builder/pipeline regression fixes (registered last)
//
// Each shader below reproduces one construct that used to be rejected by the
// builder itself (a diagnostic instead of a container) or produced DXIL the
// validator rejects, so the test only has to assert "builds and validates".
// ===========================================================================

// `-1 * 2^-46`: the exact fused result of
// FMad(1 + 2^-23, 1 - 2^-23, -1). The unfused (multiply, then add) evaluation
// rounds 1 - 2^-46 to 1.0f and folds the whole expression to +0.0f instead.
constexpr uint32_t kFmadFoldedBits = 0xA8800000u;

// `Builder::mark_precise` must accept a value that IRBuilder already folded into
// a constant (`make_float_constant`, or an FAdd of two constants): a constant and
// a function argument can never be reassociated or contracted, so the marker is a
// mathematical no-op instead of a hard error.
[[nodiscard]] BuildResult build_precise_constant_shader(OptLevel opt_level) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "precise_constant"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);
    auto u32 = builder.make_int_type(32u);
    auto uav = add_raw_uav(builder, "output", 0u);
    auto handle = builder.create_resource_handle(uav);
    auto tid = builder.create_thread_id(0u);
    auto literal = builder.make_float_constant(1.5f);
    auto folded = builder.create_bin_op(BinaryOp::FAdd, literal,
                                        builder.make_float_constant(2.0f));
    builder.mark_precise(literal);
    builder.mark_precise(folded);
    auto bits = builder.create_cast(CastOp::BitCast, folded, u32);
    builder.create_raw_buffer_store(
        handle, tid, ValueId{},
        std::array<ValueId, 4u>{bits, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, u32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    BuildOptions options;
    options.opt_level = opt_level;
    return builder.build(options);
}

// `out[i] = FMad(1 + 2^-23, 1 - 2^-23, -1)`: the constant folding of the native
// `dx.op.fmad` (opcode 46) must be *fused*, otherwise the value folds to +0.0f.
[[nodiscard]] BuildResult build_fmad_fold_shader(OptLevel opt_level) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "fmad_fold"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);
    auto u32 = builder.make_int_type(32u);
    auto uav = add_raw_uav(builder, "output", 0u);
    auto handle = builder.create_resource_handle(uav);
    auto tid = builder.create_thread_id(0u);
    auto a = builder.make_float_constant(1.0f + 0x1p-23f);
    auto b = builder.make_float_constant(1.0f - 0x1p-23f);
    auto c = builder.make_float_constant(-1.0f);
    auto product = builder.create_dxil_op(
        DxilOpCode::FMad, f32, span_of(std::array<ValueId, 3u>{a, b, c}));
    auto bits = builder.create_cast(CastOp::BitCast, product, u32);
    builder.create_raw_buffer_store(
        handle, tid, ValueId{},
        std::array<ValueId, 4u>{bits, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, u32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    BuildOptions options;
    options.opt_level = opt_level;
    return builder.build(options);
}

// A local constant array whose slots 1 and 3 are never written. `HoistConstantArray`
// turns it into a global constant initializer; the unwritten slots must be
// zero-filled instead of staying `undef` (a driver-hostile constant array).
[[nodiscard]] BuildResult build_hoisted_constant_array_shader(OptLevel opt_level) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "hoisted_constant_array"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);
    auto i32 = builder.make_int_type(32u);
    auto uav = add_raw_uav(builder, "output", 0u);
    auto handle = builder.create_resource_handle(uav);
    auto tid = builder.create_thread_id(0u);
    auto array_type = builder.make_array_type(f32, 4u);
    auto table = builder.create_alloca(array_type, ValueId{}, 16u, "table");
    auto zero_index = builder.make_int_constant(32u, 0u);
    auto write_slot = [&](uint32_t slot, float value) noexcept {
        std::array<ValueId, 2u> indices{zero_index,
                                        builder.make_int_constant(32u, slot)};
        auto element = builder.create_gep(array_type, table, span_of(indices));
        builder.create_store(builder.make_float_constant(value), element, 4u);
    };
    write_slot(0u, 1.0f);
    write_slot(2u, 3.0f);
    // A dynamic index keeps the alloca alive (no mem2reg/SROA promotion), which is
    // exactly the frontend shape the hoisting pass was written for.
    auto mask = builder.make_int_constant(32u, 3u);
    auto index = builder.create_bin_op(BinaryOp::And, tid, mask);
    std::array<ValueId, 2u> read_indices{zero_index, index};
    auto element = builder.create_gep(array_type, table, span_of(read_indices));
    auto value = builder.create_load(element, 4u);
    auto bits = builder.create_cast(CastOp::BitCast, value, i32);
    builder.create_raw_buffer_store(
        handle, tid, ValueId{},
        std::array<ValueId, 4u>{bits, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, i32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    BuildOptions options;
    options.opt_level = opt_level;
    return builder.build(options);
}

// `[unroll]` accumulator loop: the shader the generic-unroll policy is measured
// on. `DxilLoopUnroll` (which always runs) owns the explicit hint, so the module
// must build and validate even when the generic LLVM unrollers are disabled.
[[nodiscard]] BuildResult build_loop_policy_shader(const BuildOptions &options,
                                                   bool all_resources_bound) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "loop_policy"};
    if (all_resources_bound) { builder.set_all_resources_bound(true); }
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto i32 = builder.make_int_type(32u);
    auto uav = add_raw_uav(builder, "output", 0u);
    auto handle = builder.create_resource_handle(uav);
    auto tid = builder.create_thread_id(0u);
    auto zero = builder.make_int_constant(32u, 0u);
    auto one = builder.make_int_constant(32u, 1u);
    auto trip = builder.make_int_constant(32u, 8u);
    ValueId sum{};
    auto loop_preheader = builder.build_point();
    {
        Builder::Loop loop{builder, "accumulate"};
        auto index = builder.create_phi(i32, 2u, "i");
        auto accumulator = builder.create_phi(i32, 2u, "acc");
        builder.add_phi_incoming(index, zero, loop_preheader);
        builder.add_phi_incoming(accumulator, zero, loop_preheader);
        auto cond = builder.create_cmp(CmpPred::ICmpULT, index, trip);
        loop.make_begin_body(cond);
        auto next_accumulator = builder.create_bin_op(BinaryOp::Add, accumulator, index);
        builder.add_phi_incoming(accumulator, next_accumulator, loop.body_block());
        loop.make_continue();
        auto next_index = builder.create_bin_op(BinaryOp::Add, index, one);
        builder.add_phi_incoming(index, next_index, loop.latch_block());
        loop.make_back_edge(LoopUnrollHint::Full);
        sum = accumulator;
    }
    builder.create_raw_buffer_store(
        handle, tid, ValueId{},
        std::array<ValueId, 4u>{sum, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, i32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    return builder.build(options);
}

// `DxilMDHelper::kDxilShaderFlagsTag` is 0 and its payload is a 64-bit constant, so
// the raw `DxilShaderFlags` value of the entry properties can be read straight out
// of the disassembly text (`!N = !{..., i32 0, i64 <raw>, ...}`).
[[nodiscard]] luisa::optional<uint64_t> shader_flags_of(luisa::string_view text) noexcept {
    constexpr luisa::string_view tag = "i32 0, i64 ";
    auto position = text.find(tag);
    if (position == luisa::string_view::npos) { return luisa::nullopt; }
    position += tag.size();
    auto value = uint64_t{0u};
    auto digits = 0u;
    while (position < text.size() && text[position] >= '0' && text[position] <= '9') {
        value = value * 10u + static_cast<uint64_t>(text[position] - '0');
        position++;
        digits++;
    }
    if (digits == 0u) { return luisa::nullopt; }
    return value;
}

// `DxilConstants::kAllResourcesBound` (D3D12_SB_GLOBAL_FLAG_ALL_RESOURCES_BOUND).
constexpr uint64_t kAllResourcesBoundFlag = 0x100u;

// The `OtherDest == BB` shape of `SimplifyCondBranchToCondBranch`: `entry` branches
// to `spin`/`common` and the block `spin` holds only `br cond, common, spin`, i.e.
// a conditional self-loop. Folding that to one branch used to synthesize an
// exitless `infloop: br label %infloop` block, which DXIL validation rejects with
// "Loop must have break.".
[[nodiscard]] BuildResult build_conditional_self_loop_shader(OptLevel opt_level) noexcept {
    Builder builder{ShaderModel::cs(6u, 0u), "conditional_self_loop"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto i32 = builder.make_int_type(32u);
    auto uav = add_raw_uav(builder, "output", 0u);
    auto handle = builder.create_resource_handle(uav);
    auto tid = builder.create_thread_id(0u);
    auto loaded = builder.create_raw_buffer_load(handle, tid, ValueId{},
                                                 0x1u, 4u, i32);
    std::array<uint32_t, 1u> lane{0u};
    auto input = builder.create_extract_value(loaded, span_of(lane));
    auto low = builder.create_cmp(CmpPred::ICmpULT, input,
                                  builder.make_int_constant(32u, 5u));
    auto high = builder.create_cmp(CmpPred::ICmpULT, input,
                                   builder.make_int_constant(32u, 10u));
    auto common = builder.make_block(function, "common");
    auto spin = builder.make_block(function, "spin");
    builder.create_cond_branch(low, common, spin);
    // `spin` holds nothing but its conditional branch: one edge keeps looping.
    builder.set_build_point(spin);
    builder.create_cond_branch(high, common, spin);
    builder.set_build_point(common);
    auto value = builder.create_bin_op(BinaryOp::Add, tid,
                                       builder.make_int_constant(32u, 1u));
    builder.create_raw_buffer_store(
        handle, tid, ValueId{},
        std::array<ValueId, 4u>{value, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, i32);
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    BuildOptions options;
    options.opt_level = opt_level;
    return builder.build(options);
}

// One inline ray query in a cs_6_5 shader. The `TraceRayInline` origin is the
// compile-time constant +0.0f on all three axes and the direction has two literal
// zeros, which is the argument pattern NVIDIA's driver compilers mis-handle when
// the same query handle also reads *both* `CandidateObjectRayOrigin` and
// `CandidateObjectRayDirection`.
[[nodiscard]] BuildResult build_inline_ray_query_shader(OptLevel opt_level,
                                                       bool read_object_origin,
                                                       bool read_object_direction,
                                                       bool forward_reference = false) noexcept {
    Builder builder{ShaderModel::cs(6u, 5u), "inline_ray_query"};
    BlockId entry{};
    auto function = add_entry_function(builder, "main", entry);
    auto f32 = builder.make_float_type(32u);
    auto i32 = builder.make_int_type(32u);
    auto uav = add_raw_uav(builder, "output", 0u);
    auto output_handle = builder.create_resource_handle(uav);
    SRVDesc tlas;
    tlas.name = "scene";
    tlas.kind = ResourceKind::RTAccelerationStructure;
    // The validator rejects an `RTAccelerationStructure` descriptor whose
    // component type is `Invalid`, so the unused channel is pinned to i32.
    tlas.comp_type = CompType::I32;
    tlas.reg_slot = 0u;
    tlas.range_size = 1u;
    auto scene = builder.create_resource_handle(builder.add_srv(tlas));
    auto tid = builder.create_thread_id(0u);
    auto flags = builder.make_int_constant(32u, 0u);// RAY_FLAG_NONE (RayQueryAll)
    auto mask = builder.make_int_constant(32u, 0xffu);
    auto zero = builder.make_float_constant(0.0f);
    auto one = builder.make_float_constant(1.0f);
    BlockId candidate{}, done{};
    if (forward_reference) {
        // Deliberately append the defining block after the block using the
        // handle. Two data-dependent branches keep the blocks distinct.
        candidate = builder.make_block(function, "candidate");
        auto allocate = builder.make_block(function, "allocate");
        done = builder.make_block(function, "done");
        builder.create_cond_branch(builder.create_cmp(CmpPred::ICmpNE, tid, flags), allocate, done);
        builder.set_build_point(allocate);
    }
    auto query = builder.create_dxil_op(
        DxilOpCode::AllocateRayQuery, TypeId{},
        span_of(std::array<ValueId, 1u>{flags}));
    std::array<ValueId, 12u> trace{query, scene, flags, mask,
                                   zero, zero, zero,// origin: compile-time +0.0f
                                   zero,            // t_min
                                   one, zero, zero, // direction: (1, 0, 0)
                                   one};            // t_max
    builder.create_dxil_op(DxilOpCode::RayQuery_TraceRayInline, TypeId{},
                           span_of(trace));
    if (forward_reference) {
        auto proceed = builder.create_dxil_op(DxilOpCode::RayQuery_Proceed, builder.make_bool_type(),
                                              span_of(std::array<ValueId, 1u>{query}));
        builder.create_cond_branch(proceed, candidate, done);
        builder.set_build_point(candidate);
    }
    auto sum = zero;
    auto accumulate = [&](DxilOpCode op) noexcept {
        for (auto lane = 0u; lane < 3u; ++lane) {
            auto component = builder.create_dxil_op(
                op, f32,
                span_of(std::array<ValueId, 2u>{
                    query, builder.make_int_constant(8u, lane)}));
            sum = builder.create_bin_op(BinaryOp::FAdd, sum, component);
        }
    };
    if (read_object_origin) {
        accumulate(DxilOpCode::RayQuery_CandidateObjectRayOrigin);
    }
    if (read_object_direction) {
        accumulate(DxilOpCode::RayQuery_CandidateObjectRayDirection);
    }
    auto bits = builder.create_cast(CastOp::BitCast, sum, i32);
    builder.create_raw_buffer_store(
        output_handle, tid, ValueId{},
        std::array<ValueId, 4u>{bits, ValueId{}, ValueId{}, ValueId{}},
        0x1u, 4u, i32);
    if (forward_reference) {
        builder.create_branch(done);
        builder.set_build_point(done);
    }
    builder.create_return();
    builder.set_entry_function(function, "main");
    builder.set_compute_props(64u, 1u, 1u);
    BuildOptions options;
    options.opt_level = opt_level;
    return builder.build(options);
}

// The textual `dx.op.rayQuery_TraceRayInline` *call* (not its declaration),
// arguments included: the opcode constant `i32 179` only appears at a call site.
[[nodiscard]] luisa::string_view trace_ray_inline_call(luisa::string_view text) noexcept {
    auto position = size_t{0u};
    while (position < text.size()) {
        auto end = text.find('\n', position);
        if (end == luisa::string_view::npos) { end = text.size(); }
        auto line = text.substr(position, end - position);
        if (line.find("dx.op.rayQuery_TraceRayInline") != luisa::string_view::npos &&
            line.find("i32 179") != luisa::string_view::npos) {
            return line;
        }
        position = end + 1u;
    }
    return {};
}

// Splits the operand list of a printed DXIL call (`name(op0, op1, ...)`), so a
// test can assert on one argument position instead of the whole line.
[[nodiscard]] luisa::vector<luisa::string_view>
call_operands(luisa::string_view call) noexcept {
    luisa::vector<luisa::string_view> operands;
    auto open = call.find('(');
    if (open == luisa::string_view::npos) { return operands; }
    auto depth = 1u;
    auto begin = open + 1u;
    for (auto i = begin; i < call.size(); ++i) {
        if (call[i] == '(') {
            ++depth;
        } else if (call[i] == ')') {
            if (--depth == 0u) {
                operands.emplace_back(call.substr(begin, i - begin));
                break;
            }
        } else if (call[i] == ',' && depth == 1u) {
            operands.emplace_back(call.substr(begin, i - begin));
            begin = i + 1u;
        }
    }
    for (auto &operand : operands) {
        while (!operand.empty() && operand.front() == ' ') {
            operand.remove_prefix(1u);
        }
        while (!operand.empty() && operand.back() == ' ') {
            operand.remove_suffix(1u);
        }
    }
    return operands;
}

// The origin (5..7) and direction (9..11) operand slots of the printed
// `dx.op.rayQuery_TraceRayInline` call, i.e. exactly the operands the driver
// workaround rewrites. Operand 0 is the i32 opcode, 1 the query handle, 2 the
// acceleration structure, 3 the ray flags, 4 the instance mask, 8 tMin and 12
// tMax are deliberately not included.
constexpr std::array<uint32_t, 6u> kRayInlineOriginAndDirectionOperands{
    5u, 6u, 7u, 9u, 10u, 11u};

void register_builder_regressions() {

    "precise_constant_operand_is_accepted_as_a_noop"_test = [] {
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            auto result = build_precise_constant_shader(level);
            // `mark_precise` on a folded constant used to record an error
            // diagnostic, so `build()` failed and produced no container.
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            publish_sample("precise_constant", result.container_bytes);
            auto validation = Builder::validate(result.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
            auto disassembly = Builder::disassemble(result.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { continue; }
            expect(contains_uav_store(text_of(disassembly)))
                << "the folded constant must still reach the UAV store";
        }
    };

    "fmad_constant_folds_with_fused_multiply_add"_test = [] {
        // The builder folds a constant `dx.op.fmad` at every optimization level, so
        // both levels must land on the *fused* result: `1 - 2^-46` is not
        // representable, which makes the product round to 1.0f and the unfused
        // `multiply, then add` evaluation collapse to +0.0f.
        auto expected = luisa::format("i32 {}", as_signed_i32(kFmadFoldedBits));
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            auto result = build_fmad_fold_shader(level);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            auto validation = Builder::validate(result.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
            auto disassembly = Builder::disassemble(result.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { continue; }
            if (level == OptLevel::O3) {
                publish_sample("fmad_fold", result.container_bytes);
            }
            auto text = text_of(disassembly);
            expect(count_exact_literals(text, view_of(expected)) >= 1u)
                << "FMad must fold to -2^-46 (bits 0xA8800000), not to +0.0f:\n"
                << luisa::string{text}.c_str();
            expect(!contains(text, "dx.op.tertiary.f32(i32 46") &&
                   !contains(text, "dx.op.fmad.f32"))
                << "the constant `dx.op.fmad` must be folded away";
        }
    };

    "hoisted_constant_array_zero_fills_unwritten_slots"_test = [] {
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            auto result = build_hoisted_constant_array_shader(level);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            auto validation = Builder::validate(result.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
            auto disassembly = Builder::disassemble(result.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { continue; }
            auto text = text_of(disassembly);
            auto position = text.find(".hca");
            if (level == OptLevel::O0) {
                // Hoisting is an optimizing-level transformation; at O0 the local
                // array (and its unwritten slots) must simply still validate.
                expect(contains(text, "alloca")) << "O0 must keep the local array";
                continue;
            }
            expect(position != luisa::string_view::npos)
                << "O3 must hoist the constant array into a global initializer";
            if (position == luisa::string_view::npos) { continue; }
            publish_sample("hoisted_constant_array", result.container_bytes);
            auto end = text.find('\n', position);
            if (end == luisa::string_view::npos) { end = text.size(); }
            auto initializer = luisa::string_view{text}.substr(position, end - position);
            expect(!contains(initializer, "undef"))
                << "an unwritten array slot must be zero-filled, not `undef`: "
                << luisa::string{initializer}.c_str();
            expect(count_occurrences(initializer, "float 0.000000e+00") == 2u)
                << "the two unwritten slots must both be zero-filled: "
                << luisa::string{initializer}.c_str();
        }
    };

    "simplify_cfg_keeps_a_conditional_self_loop_valid"_test = [] {
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            auto result = build_conditional_self_loop_shader(level);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            auto validation = Builder::validate(result.container_bytes);
            // The rejected form is ValidationRule::FlowDeadLoop ("Loop must have
            // break.") on the synthesized exitless `infloop` block.
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
        }
        auto o3 = build_conditional_self_loop_shader(OptLevel::O3);
        if (o3.ok()) {
            publish_sample("conditional_self_loop", o3.container_bytes);
            auto disassembly = Builder::disassemble(o3.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { return; }
            auto text = text_of(disassembly);
            expect(!contains(text, "infloop"))
                << "the fold must be declined instead of synthesizing an exitless loop";
        }
    };

    "inline_ray_query_allocation_precedes_cross_block_use"_test = [] {
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            auto result = build_inline_ray_query_shader(level, true, false, true);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            auto disassembly = Builder::disassemble(result.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { continue; }
            auto text = text_of(disassembly);
            auto alloc = text.find("call i32 @dx.op.allocateRayQuery(");
            auto proceed = text.find("call i1 @dx.op.rayQuery_Proceed.");
            auto branch = text.find("br i1 ", proceed);
            auto use = text.find("call float @dx.op.rayQuery_StateVector.");
            expect(alloc < proceed && proceed < branch && branch < use && use != text.npos)
                << "the emitted ray-query handle must precede its candidate-block use";
        }
    };

    "inline_ray_query_zero_operands_become_opaque"_test = [] {
        for (auto level : {OptLevel::O0, OptLevel::O3}) {
            // Both candidate-object ray components are read: the compile-time
            // +0.0f operands must be replaced by an opaque runtime zero.
            auto guarded = build_inline_ray_query_shader(level, true, true);
            expect(guarded.ok()) << guarded.diagnostics.format_all().c_str();
            if (!guarded.ok()) { continue; }
            publish_sample("inline_ray_query", guarded.container_bytes);
            auto validation = Builder::validate(guarded.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
            auto disassembly = Builder::disassemble(guarded.container_bytes);
            expect(disassembly.ok()) << disassembly.diagnostics.format_all().c_str();
            if (!disassembly.ok()) { continue; }
            auto text = text_of(disassembly);
            expect(contains(text, "dx.op.rayQuery_TraceRayInline"))
                << "the inline trace must survive:\n"
                << luisa::string{text}.c_str();
            // DXIL names both vector state getters `rayQuery_StateVector` and
            // distinguishes them by opcode: 205 origin, 206 direction.
            expect(contains(text, "i32 205"))
                << "the query must read the candidate object-space ray origin";
            expect(contains(text, "i32 206"))
                << "the query must read the candidate object-space ray direction";
            auto call = trace_ray_inline_call(text);
            expect(!call.empty());
            auto operands = call_operands(call);
            expect(operands.size() == 13u)
                << "the trace call must keep its 12 operands (plus the opcode), got "
                << operands.size() << ":\n"
                << luisa::string{call}.c_str();
            for (auto index : kRayInlineOriginAndDirectionOperands) {
                if (index >= operands.size()) { continue; }
                expect(operands[index] != "float 0.000000e+00")
                    << "operand " << index
                    << " must become an opaque runtime zero, got '"
                    << luisa::string{operands[index]}.c_str() << "'";
            }

            // Reading only the origin is not the driver-hostile combination, so the
            // literal +0.0f operands are left untouched.
            auto plain = build_inline_ray_query_shader(level, true, false);
            expect(plain.ok()) << plain.diagnostics.format_all().c_str();
            if (!plain.ok()) { continue; }
            auto plain_validation = Builder::validate(plain.container_bytes);
            expect(plain_validation.ok())
                << plain_validation.diagnostics.format_all().c_str();
            auto plain_disassembly = Builder::disassemble(plain.container_bytes);
            expect(plain_disassembly.ok())
                << plain_disassembly.diagnostics.format_all().c_str();
            if (!plain_disassembly.ok()) { continue; }
            auto plain_text = text_of(plain_disassembly);
            auto plain_call = trace_ray_inline_call(plain_text);
            expect(!plain_call.empty());
            auto plain_operands = call_operands(plain_call);
            expect(plain_operands.size() == 13u);
            auto literal_zeros = size_t{0u};
            for (auto index : kRayInlineOriginAndDirectionOperands) {
                if (index < plain_operands.size() &&
                    plain_operands[index] == "float 0.000000e+00") {
                    ++literal_zeros;
                }
            }
            expect(literal_zeros == 5u)
                << "without both candidate-object ray reads the literal +0.0f "
                   "operands must all stay (3 origin + 2 direction), got "
                << literal_zeros << ": " << luisa::string{plain_call}.c_str();
        }
    };

    "build_options_policy_and_all_resources_bound"_test = [] {
        // Defaults must match upstream DXC: a 5-iteration aggressive fixed point
        // and generic LLVM loop unrolling enabled.
        BuildOptions defaults;
        expect(defaults.aggressive_opt_max_iterations == 5u)
            << "the aggressive fixed-point budget must match DXC's default of 5";
        expect(defaults.enable_generic_loop_unroll)
            << "generic LLVM loop unrolling is enabled by default";
        // Disabling the generic unrollers must still produce a valid container for
        // a shader with an explicit `[unroll]` loop: `DxilLoopUnroll` always runs
        // and owns the hint, so no requested unrolling is silently dropped.
        for (auto level : {OptLevel::O0, OptLevel::O2, OptLevel::O3}) {
            BuildOptions options;
            options.opt_level = level;
            options.enable_generic_loop_unroll = false;
            auto result = build_loop_policy_shader(options, false);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { continue; }
            auto validation = Builder::validate(result.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
        }
        // `set_all_resources_bound(true)` must reach the emitted shader flags
        // (`D3D12_SB_GLOBAL_FLAG_ALL_RESOURCES_BOUND`), which is what legacy DXC
        // emits for every compile.
        BuildOptions options;
        auto plain = build_loop_policy_shader(options, false);
        expect(plain.ok()) << plain.diagnostics.format_all().c_str();
        auto bound = build_loop_policy_shader(options, true);
        expect(bound.ok()) << bound.diagnostics.format_all().c_str();
        if (!plain.ok() || !bound.ok()) { return; }
        for (auto *container : {&plain.container_bytes, &bound.container_bytes}) {
            auto validation = Builder::validate(*container);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();
        }
        auto plain_disassembly = Builder::disassemble(plain.container_bytes);
        expect(plain_disassembly.ok()) << plain_disassembly.diagnostics.format_all().c_str();
        auto bound_disassembly = Builder::disassemble(bound.container_bytes);
        expect(bound_disassembly.ok()) << bound_disassembly.diagnostics.format_all().c_str();
        if (!plain_disassembly.ok() || !bound_disassembly.ok()) { return; }
        auto plain_text = text_of(plain_disassembly);
        auto bound_text = text_of(bound_disassembly);
        auto plain_flags = shader_flags_of(plain_text);
        auto bound_flags = shader_flags_of(bound_text);
        expect(plain_flags.has_value())
            << "the shader-flags metadata must be visible in the disassembly:\n"
            << luisa::string{plain_text}.c_str();
        expect(bound_flags.has_value())
            << "the shader-flags metadata must be visible in the disassembly:\n"
            << luisa::string{bound_text}.c_str();
        if (!plain_flags.has_value() || !bound_flags.has_value()) { return; }
        expect((*bound_flags & kAllResourcesBoundFlag) != 0u)
            << "set_all_resources_bound(true) must set the AllResourcesBound flag, "
            << "got 0x" << hex_bits(*bound_flags, 8u).c_str();
        expect((*plain_flags & kAllResourcesBoundFlag) == 0u)
            << "the flag must stay clear when it is not requested, got 0x"
            << hex_bits(*plain_flags, 8u).c_str();
    };

    "emits_llvm_ident_metadata_for_driver_compatibility"_test = [] {
        auto assert_ident_present = [](const BuildOptions &options, bool check_raw_bitcode) {
            auto result = build_worked_example(options);
            expect(result.ok()) << result.diagnostics.format_all().c_str();
            if (!result.ok()) { return; }

            auto validation = Builder::validate(result.container_bytes);
            expect(validation.ok()) << validation.diagnostics.format_all().c_str();

            auto container = Builder::disassemble(result.container_bytes);
            expect(container.ok()) << container.diagnostics.format_all().c_str();
            if (container.ok()) {
                auto text = text_of(container);
                expect(contains(text, "!llvm.ident ="))
                    << "container DXIL must include !llvm.ident metadata";
                expect(contains(text, "luisa-dxil"))
                    << "container DXIL must carry the luisa-dxil identifier";
            }

            if (check_raw_bitcode) {
                expect(!result.bitcode_bytes.empty());
                auto raw = Builder::disassemble(result.bitcode_bytes);
                expect(raw.ok()) << raw.diagnostics.format_all().c_str();
                if (raw.ok()) {
                    auto text = text_of(raw);
                    expect(contains(text, "!llvm.ident ="))
                        << "raw bitcode must include !llvm.ident metadata";
                    expect(contains(text, "luisa-dxil"))
                        << "raw bitcode must carry the luisa-dxil identifier";
                }
            }
        };

        {
            BuildOptions options;
            options.emit_bitcode = true;
            assert_ident_present(options, true);
        }
        {
            BuildOptions options;
            options.strip_reflection = true;
            assert_ident_present(options, false);
        }
        {
            BuildOptions options;
            options.emit_reflection = true;
            options.strip_reflection = true;
            assert_ident_present(options, false);
        }
        {
            BuildOptions options;
            options.opt_level = OptLevel::O0;
            options.skip_optimization = true;
            assert_ident_present(options, false);
        }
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
    register_exact_float_bits();
    register_builder_regressions();
    register_external_oracle();
    register_gpu_native_shader_smoke(enable_gpu, argc > 0 ? argv[0] : nullptr);
    return 0;
}