// Device-free native DX shader artifact serialization and validation (v9 XIR_DXIL).
// Kept in its own translation unit so both `luisa-compute-backend-dx` and host-only
// unit tests (`test_dxil_shader_artifact`) can link/compile it without any D3D12
// device or backend MODULE_LIBRARY dependency.

#ifdef LUISA_ENABLE_XIR

#include <Shader/ShaderSerializer.h>
#include <Shader/NativeRasterArtifact.h>
#include <dxil_codegen/target.h>
#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>

#include <cstddef>
#include <cstring>

namespace lc::dx {

namespace {

void ser_printer_entry(std::pair<vstd::string, Type const *> const &printer,
                       vstd::vector<std::byte> &vec) {
    std::pair<size_t, size_t> strAndTypeSize{
        printer.first.size(), printer.second->description().size()};
    auto lastSize = vec.size();
    luisa::enlarge_by(vec, strAndTypeSize.first + strAndTypeSize.second + sizeof(strAndTypeSize));
    auto ptr = vec.data() + lastSize;
    std::memcpy(ptr, &strAndTypeSize, sizeof(strAndTypeSize));
    ptr += sizeof(strAndTypeSize);
    std::memcpy(ptr, printer.first.data(), strAndTypeSize.first);
    ptr += strAndTypeSize.first;
    std::memcpy(ptr, printer.second->description().data(), strAndTypeSize.second);
}

/// A bounds-checked forward cursor over the artifact bytes.
///
/// Every read goes through `take` / `take_bytes`, which uses subtraction (never
/// addition) to prove that the requested run is inside the buffer, so a corrupt
/// length field can never wrap around into an in-bounds read.
struct ArtifactCursor {
    vstd::span<std::byte const> bytes;
    size_t offset{0u};
    vstd::string error;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }

    bool fail(luisa::string message) {
        if (ok()) { error = std::move(message); }
        return false;
    }

    [[nodiscard]] size_t remaining() const noexcept {
        return offset <= bytes.size() ? bytes.size() - offset : 0u;
    }

    bool take_bytes(uint64_t count, luisa::string_view what,
                    vstd::span<std::byte const> &out) {
        if (!ok()) { return false; }
        auto available = remaining();
        if (count > static_cast<uint64_t>(available)) {
            return fail(luisa::format(
                "native artifact: '{}' needs {} byte(s) but only {} byte(s) remain",
                what, count, available));
        }
        auto size = static_cast<size_t>(count);
        out = bytes.subspan(offset, size);
        offset += size;
        return true;
    }

    bool take(uint64_t count, size_t elem_size, luisa::string_view what,
              vstd::span<std::byte const> &out) {
        if (!ok()) { return false; }
        if (elem_size == 0u) {
            if (count == 0u) {
                out = {};
                return true;
            }
            return fail(luisa::format("native artifact: '{}' has a zero element size", what));
        }
        auto available = remaining();
        auto limit = static_cast<uint64_t>(available);
        if (count > limit / static_cast<uint64_t>(elem_size)) {
            return fail(luisa::format(
                "native artifact: '{}' needs {} x {} byte(s) but only {} byte(s) remain",
                what, count, elem_size, available));
        }
        return take_bytes(count * static_cast<uint64_t>(elem_size), what, out);
    }
};

[[nodiscard]] uint32_t read_u32_le(std::byte const *bytes) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(bytes[0])) |
           (static_cast<uint32_t>(static_cast<uint8_t>(bytes[1])) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(bytes[2])) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(bytes[3])) << 24u);
}

/// Structure of one `DXBC` container:
///
/// ```
///  0  fourcc 'D','X','B','C'
///  4  checksum[16]
/// 20  version (1)
/// 24  container_size      == the exact byte count of the container
/// 28  part_count
/// 32  part_offset[part_count]  (u32 each, offsets from the container start)
///      each part: fourcc, part_size, payload
/// ```
///
/// The reader requires the container to be exactly self-consistent (declared size
/// equal to the stored size, every part header and payload inside the container,
/// offsets past the part table) and to carry at least one `DXIL` part: a payload
/// that merely starts with `DXBC` is not a loadable DXIL module, so accepting it
/// would let a corrupted artifact reach `CreateComputePipelineState`.
[[nodiscard]] bool validate_dxbc_container(vstd::span<std::byte const> code,
                                           luisa::string &reason) {
    constexpr uint64_t kHeaderBytes = 32ull;
    constexpr uint64_t kPartHeaderBytes = 8ull;
    if (static_cast<uint64_t>(code.size()) < kHeaderBytes) {
        reason = luisa::format(
            "native artifact: the DXIL container is {} byte(s), smaller than the "
            "{} byte DXBC header",
            code.size(), kHeaderBytes);
        return false;
    }
    if (!(code[0] == static_cast<std::byte>('D') &&
          code[1] == static_cast<std::byte>('X') &&
          code[2] == static_cast<std::byte>('B') &&
          code[3] == static_cast<std::byte>('C'))) {
        reason = luisa::string{"native artifact: the DXIL container has no DXBC magic"};
        return false;
    }
    auto container_size = static_cast<uint64_t>(read_u32_le(code.data() + 24u));
    if (container_size != static_cast<uint64_t>(code.size())) {
        reason = luisa::format(
            "native artifact: the DXBC container declares {} byte(s) but {} byte(s) "
            "are stored",
            container_size, code.size());
        return false;
    }
    auto part_count = static_cast<uint64_t>(read_u32_le(code.data() + 28u));
    if (part_count == 0ull) {
        reason = luisa::string{"native artifact: the DXBC container declares no part"};
        return false;
    }
    auto table_bytes = kHeaderBytes + part_count * sizeof(uint32_t);
    if (table_bytes > code.size()) {
        reason = luisa::format(
            "native artifact: the DXBC part table of {} part(s) needs {} byte(s) but "
            "the container is {} byte(s)",
            part_count, table_bytes, code.size());
        return false;
    }
    bool has_dxil_part = false;
    for (uint64_t i = 0ull; i < part_count; ++i) {
        auto offset = static_cast<uint64_t>(
            read_u32_le(code.data() + kHeaderBytes + i * sizeof(uint32_t)));
        if (offset < table_bytes) {
            reason = luisa::format(
                "native artifact: DXBC part #{} starts at offset {} inside the {} byte "
                "part table",
                i, offset, table_bytes);
            return false;
        }
        if (offset + kPartHeaderBytes > code.size()) {
            reason = luisa::format(
                "native artifact: the DXBC part #{} header at offset {} is outside the "
                "{} byte container",
                i, offset, code.size());
            return false;
        }
        auto part_size = static_cast<uint64_t>(read_u32_le(code.data() + offset + 4u));
        if (offset + kPartHeaderBytes + part_size > code.size()) {
            reason = luisa::format(
                "native artifact: the DXBC part #{} payload ({} byte(s) at offset {}) "
                "runs past the {} byte container",
                i, part_size, offset + kPartHeaderBytes, code.size());
            return false;
        }
        if (code[offset] == static_cast<std::byte>('D') &&
            code[offset + 1u] == static_cast<std::byte>('X') &&
            code[offset + 2u] == static_cast<std::byte>('I') &&
            code[offset + 3u] == static_cast<std::byte>('L')) {
            has_dxil_part = true;
        }
    }
    if (!has_dxil_part) {
        reason = luisa::string{"native artifact: the DXBC container carries no DXIL part"};
        return false;
    }
    return true;
}

// Every enumerator of `lc::shader_abi::ShaderVariableType`. The switch is
// exhaustive on purpose: adding a binding kind without teaching the reader about
// it is a compile error here, and a corrupted artifact cannot smuggle an
// arbitrary byte into the root-signature layout.
[[nodiscard]] bool is_valid_property_type(
    lc::shader_abi::ShaderVariableType type) noexcept {
    switch (type) {
        case lc::shader_abi::ShaderVariableType::ConstantBuffer:
        case lc::shader_abi::ShaderVariableType::SRVTextureHeap:
        case lc::shader_abi::ShaderVariableType::UAVTextureHeap:
        case lc::shader_abi::ShaderVariableType::SRVBufferHeap:
        case lc::shader_abi::ShaderVariableType::UAVBufferHeap:
        case lc::shader_abi::ShaderVariableType::CBVBufferHeap:
        case lc::shader_abi::ShaderVariableType::SamplerHeap:
        case lc::shader_abi::ShaderVariableType::StructuredBuffer:
        case lc::shader_abi::ShaderVariableType::RWStructuredBuffer:
        case lc::shader_abi::ShaderVariableType::ConstantValue:
        case lc::shader_abi::ShaderVariableType::SPIRVAccel:
        case lc::shader_abi::ShaderVariableType::SPIRVAccelInstance:
        case lc::shader_abi::ShaderVariableType::SPIRVAccelInstanceRW:
        case lc::shader_abi::ShaderVariableType::SPIRVBindlessBufferMetadata:
        case lc::shader_abi::ShaderVariableType::SPIRVIndirectDispatch:
            return true;
    }
    return false;
}

// Every enumerator of `Type::Tag`. `Type::Tag` is the persisted argument-type
// discriminator, so an unknown value would make `SavedArgument` unusable for the
// runtime barrier/binding decisions the DX command encoder takes from it.
[[nodiscard]] bool is_valid_type_tag(Type::Tag tag) noexcept {
    switch (tag) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64:
        case Type::Tag::FLOAT16:
        case Type::Tag::FLOAT32:
        case Type::Tag::FLOAT64:
        case Type::Tag::FLOAT8_E4M3:
        case Type::Tag::FLOAT8_E5M2:
        case Type::Tag::INT4:
        case Type::Tag::FP4_E2M1:
        case Type::Tag::VECTOR:
        case Type::Tag::MATRIX:
        case Type::Tag::ARRAY:
        case Type::Tag::STRUCTURE:
        case Type::Tag::BUFFER:
        case Type::Tag::TEXTURE:
        case Type::Tag::BINDLESS_ARRAY:
        case Type::Tag::ACCEL:
        case Type::Tag::COOPERATIVE_VECTOR:
        case Type::Tag::COOPERATIVE_VECTOR_REF:
        case Type::Tag::COOPERATIVE_MATRIX_REF:
        case Type::Tag::CUSTOM:
        case Type::Tag::BFLOAT16:
            return true;
    }
    return false;
}

bool parse_printers(ArtifactCursor &cursor, uint32_t printer_count,
                    vstd::vector<std::pair<vstd::string, Type const *>> &out) {
    if (printer_count == 0u) { return true; }
    out.reserve(printer_count);
    for (uint32_t i = 0u; i < printer_count; ++i) {
        vstd::span<std::byte const> sizes;
        if (!cursor.take(1u, sizeof(std::pair<size_t, size_t>), "printer header", sizes)) {
            return false;
        }
        std::pair<size_t, size_t> length_pair;
        std::memcpy(&length_pair, sizes.data(), sizeof(length_pair));
        vstd::span<std::byte const> text;
        if (!cursor.take_bytes(static_cast<uint64_t>(length_pair.first), "printer text", text)) {
            return false;
        }
        vstd::span<std::byte const> type_description;
        if (!cursor.take_bytes(static_cast<uint64_t>(length_pair.second), "printer type", type_description)) {
            return false;
        }
        auto type = Type::from(vstd::string_view{
            reinterpret_cast<char const *>(type_description.data()),
            type_description.size()});
        if (type == nullptr) {
            return cursor.fail(luisa::format(
                "native artifact: printer #{} carries an unrecognized type description", i));
        }
        out.emplace_back(vstd::string{reinterpret_cast<char const *>(text.data()), text.size()}, type);
    }
    return true;
}

void write_property(std::byte *dst, lc::shader_abi::Property const &value) noexcept {
    std::memset(dst, 0, sizeof(value));
    std::memcpy(dst + offsetof(lc::shader_abi::Property, type), &value.type, sizeof(value.type));
    std::memcpy(dst + offsetof(lc::shader_abi::Property, space_index), &value.space_index, sizeof(value.space_index));
    std::memcpy(dst + offsetof(lc::shader_abi::Property, register_index), &value.register_index, sizeof(value.register_index));
    std::memcpy(dst + offsetof(lc::shader_abi::Property, array_size), &value.array_size, sizeof(value.array_size));
}

void write_saved_argument(std::byte *dst, SavedArgument const &value) noexcept {
    std::memset(dst, 0, sizeof(value));
    std::memcpy(dst + offsetof(SavedArgument, tag), &value.tag, sizeof(value.tag));
    std::memcpy(dst + offsetof(SavedArgument, var_usage), &value.var_usage, sizeof(value.var_usage));
    std::memcpy(dst + offsetof(SavedArgument, is_raw_byte_buffer), &value.is_raw_byte_buffer, sizeof(value.is_raw_byte_buffer));
    std::memcpy(dst + offsetof(SavedArgument, has_texture_base_level), &value.has_texture_base_level, sizeof(value.has_texture_base_level));
    std::memcpy(dst + offsetof(SavedArgument, struct_size), &value.struct_size, sizeof(value.struct_size));
}

template<typename T, typename Writer>
void append_field_wise(vstd::vector<std::byte> &payload, vstd::span<T const> items,
                       Writer &&writer) {
    if (items.empty()) { return; }
    auto base = payload.size();
    luisa::enlarge_by(payload, items.size_bytes());
    auto *out = payload.data() + base;
    for (size_t i = 0u; i < items.size(); ++i) {
        writer(out + i * sizeof(T), items[i]);
    }
}

uint64_t payload_checksum_of(vstd::span<std::byte const> payload) noexcept {
    return luisa::hash64(payload.data(), payload.size(), luisa::hash64_default_seed);
}

}// namespace

vstd::vector<std::byte> ShaderSerializer::SerializeNativeRaw(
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
    vstd::span<std::pair<vstd::string, Type const *> const> printers) {
    vstd::vector<std::byte> payload;
    payload.reserve(properties.size_bytes() + kernelArgs.size_bytes() +
                    rootSigBytes.size_bytes() + codeBytes.size_bytes() +
                    printers.size() * 64u);
    auto append = [&payload](vstd::span<std::byte const> section) {
        if (!section.empty()) {
            vstd::push_back_all(payload, section);
        }
    };
    append_field_wise(payload, properties, &write_property);
    append_field_wise(payload, kernelArgs, &write_saved_argument);
    append(rootSigBytes);
    append(codeBytes);
    for (auto &&printer : printers) {
        ser_printer_entry(printer, payload);
    }

    NativeShaderHeader header{};
    std::memset(&header, 0, sizeof(header));
    header.headerVersion = kNativeHeaderVersion;
    header.dialect = static_cast<uint32_t>(ShaderArtifactDialect::XIR_DXIL);
    header.codegenAbiVersion = metadata.codegen_abi_version;
    header.requiredShaderModel = metadata.required_shader_model;
    header.requiredTargetFeatures = metadata.required_target_features;
    // The wave-size block is field-copied so its reserved tail is always written
    // as zero, regardless of what padding bytes a caller may have left set.
    header.requiredWaveSize = NativeWaveSizeMetadata{};
    header.requiredWaveSize.lane_count = metadata.required_wave_size.lane_count;
    header.requiredWaveSize.min_lanes = metadata.required_wave_size.min_lanes;
    header.requiredWaveSize.max_lanes = metadata.required_wave_size.max_lanes;
    header.requiredWaveSize.preferred_lanes = metadata.required_wave_size.preferred_lanes;
    header.requiredWaveSize.require_full_subgroups = metadata.required_wave_size.require_full_subgroups;
    header.md5 = checkMD5;
    header.typeMD5 = typeMD5;
    header.rootSigBytes = static_cast<uint64_t>(rootSigBytes.size_bytes());
    header.codeBytes = static_cast<uint64_t>(codeBytes.size_bytes());
    for (auto i : vstd::range(3)) {
        header.blockSize[i] = blockSize[i];
    }
    header.propertyCount = static_cast<uint32_t>(properties.size());
    header.bindless_count = bindlessCount;
    header.kernelArgCount = static_cast<uint32_t>(kernelArgs.size());
    header.printerCount = static_cast<uint32_t>(printers.size());
    header.validationCount = validationCount;
    header.payloadChecksum = payload_checksum_of(
        {reinterpret_cast<std::byte const *>(payload.data()), payload.size()});

    vstd::vector<std::byte> result;
    result.reserve(sizeof(NativeShaderHeader) + payload.size());
    luisa::enlarge_by(result, sizeof(NativeShaderHeader));
    std::memcpy(result.data(), &header, sizeof(header));
    auto payload_view = vstd::span<std::byte const>{
        reinterpret_cast<std::byte const *>(payload.data()), payload.size()};
    vstd::push_back_all(result, payload_view);
    return result;
}

bool ShaderSerializer::ParseNativeArtifact(
    vstd::span<std::byte const> bytes,
    vstd::optional<vstd::MD5> const &checkMD5,
    vstd::optional<vstd::MD5> const &typeMD5,
    uint32_t maxSupportedShaderModel,
    uint64_t supportedTargetFeatures,
    ParsedNativeArtifact &out,
    vstd::string *out_error,
    NativeDeviceWaveSizeLimits waveLimits) {
    auto reject = [out_error](luisa::string message) noexcept {
        if (out_error != nullptr) { *out_error = std::move(message); }
        return false;
    };
    if (bytes.size() < sizeof(NativeShaderHeader)) {
        return reject(luisa::format(
            "native artifact: {} byte(s) is smaller than the {} byte header",
            bytes.size(), sizeof(NativeShaderHeader)));
    }
    NativeShaderHeader header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.headerVersion != kNativeHeaderVersion) {
        return reject(luisa::format(
            "native artifact: unsupported header version {} (expected {}); a legacy "
            "HLSL-v7 artifact cannot be loaded by the native XIR-to-DXIL reader",
            header.headerVersion, kNativeHeaderVersion));
    }
    if (header.dialect != static_cast<uint32_t>(ShaderArtifactDialect::XIR_DXIL)) {
        return reject(luisa::format(
            "native artifact: unsupported dialect {} (expected {} == XIR_DXIL); "
            "a legacy HLSL artifact is not loadable by the native reader",
            header.dialect,
            static_cast<uint32_t>(ShaderArtifactDialect::XIR_DXIL)));
    }
    if (header.codegenAbiVersion != lc::dxil::kDxilCodegenAbiVersion) {
        return reject(luisa::format(
            "native artifact: codegen ABI version {} does not match the compiler's {}",
            header.codegenAbiVersion, lc::dxil::kDxilCodegenAbiVersion));
    }
    // The header stores the shader model as `major << 4 | minor` (0x65 == 6.5).
    // Only the Shader Model 6.5..6.11 range the native compiler can emit is a valid
    // requirement, whatever the receiving device advertises.
    auto required_major = header.requiredShaderModel >> 4u;
    auto required_minor = header.requiredShaderModel & 0x0fu;
    if (required_major != 6u || required_minor < 5u || required_minor > 11u) {
        return reject(luisa::format(
            "native artifact: required shader model 0x{:x} is not a Shader Model "
            "6.5..6.11 model",
            header.requiredShaderModel));
    }
    // D-X4: the packed wave-size contract. Structurally invalid metadata is
    // rejected first, then the requirement is reconciled against the artifact's
    // own shader model and the receiving device (shader model, wave-operation
    // capability and the [WaveLaneCountMin, WaveLaneCountMax] interval). This
    // check is unconditional: `load_shader` passes no compile key.
    if (header.requiredWaveSize.reserved[0] != 0u ||
        header.requiredWaveSize.reserved[1] != 0u ||
        header.requiredWaveSize.reserved[2] != 0u) {
        return reject(luisa::string{
            "native artifact: wave size metadata reserved bytes must be zero"});
    }
    if (header.requiredWaveSize.require_full_subgroups > 1u) {
        return reject(luisa::format(
            "native artifact: require_full_subgroups must be 0 or 1, got {}",
            header.requiredWaveSize.require_full_subgroups));
    }
    auto required_wave_size = luisa::dxil::WaveSize{
        .lane_count = header.requiredWaveSize.lane_count,
        .min_lanes = header.requiredWaveSize.min_lanes,
        .max_lanes = header.requiredWaveSize.max_lanes,
        .preferred_lanes = header.requiredWaveSize.preferred_lanes};
    if (!required_wave_size.is_valid()) {
        return reject(luisa::format(
            "native artifact: invalid required wave size (lane_count={}, min={}, "
            "max={}, preferred={})",
            required_wave_size.lane_count, required_wave_size.min_lanes,
            required_wave_size.max_lanes, required_wave_size.preferred_lanes));
    }
    auto const single_wave_size =
        required_wave_size.lane_count != 0u ||
        (required_wave_size.min_lanes != 0u && required_wave_size.max_lanes == 0u);
    auto const single_lanes = required_wave_size.lane_count != 0u ?
                                  required_wave_size.lane_count :
                                  required_wave_size.min_lanes;
    auto const ranged_wave_size =
        required_wave_size.lane_count == 0u &&
        required_wave_size.min_lanes != 0u &&
        required_wave_size.max_lanes > required_wave_size.min_lanes;
    if (single_wave_size) {
        if (header.requiredShaderModel < shader_model_to_header_value(6u, 6u)) {
            return reject(luisa::format(
                "native artifact: single required wave size {} requires shader "
                "model 6.6 or higher (artifact declares 0x{:x})",
                single_lanes, header.requiredShaderModel));
        }
        if (maxSupportedShaderModel < shader_model_to_header_value(6u, 6u)) {
            return reject(luisa::format(
                "native artifact: single required wave size {} requires shader "
                "model 6.6 on the device (device supports at most 0x{:x})",
                single_lanes, maxSupportedShaderModel));
        }
        if (!waveLimits.wave_ops_supported) {
            return reject(luisa::format(
                "native artifact: required wave size {} requires wave operations, "
                "which the device does not support",
                single_lanes));
        }
        if (single_lanes < waveLimits.min_lanes ||
            single_lanes > waveLimits.max_lanes) {
            return reject(luisa::format(
                "native artifact: required wave size {} is outside the device "
                "wave-size interval [{}, {}]",
                single_lanes, waveLimits.min_lanes, waveLimits.max_lanes));
        }
    } else if (ranged_wave_size) {
        auto range_max = required_wave_size.max_lanes == 0u ?
                             required_wave_size.min_lanes :
                             required_wave_size.max_lanes;
        if (header.requiredShaderModel < shader_model_to_header_value(6u, 8u)) {
            return reject(luisa::format(
                "native artifact: ranged required wave size [{}, {}] requires "
                "shader model 6.8 or higher (artifact declares 0x{:x})",
                required_wave_size.min_lanes, range_max, header.requiredShaderModel));
        }
        if (maxSupportedShaderModel < shader_model_to_header_value(6u, 8u)) {
            return reject(luisa::format(
                "native artifact: ranged required wave size [{}, {}] requires "
                "shader model 6.8 on the device (device supports at most 0x{:x})",
                required_wave_size.min_lanes, range_max, maxSupportedShaderModel));
        }
        if (!waveLimits.wave_ops_supported) {
            return reject(luisa::format(
                "native artifact: required wave size range [{}, {}] requires wave "
                "operations, which the device does not support",
                required_wave_size.min_lanes, range_max));
        }
        if (required_wave_size.min_lanes < waveLimits.min_lanes ||
            range_max > waveLimits.max_lanes) {
            return reject(luisa::format(
                "native artifact: required wave size range [{}, {}] is outside the "
                "device wave-size interval [{}, {}]",
                required_wave_size.min_lanes, range_max,
                waveLimits.min_lanes, waveLimits.max_lanes));
        }
    }
    if (header.requiredShaderModel > maxSupportedShaderModel) {
        return reject(luisa::format(
            "native artifact: requires shader model 0x{:x} but the device supports at "
            "most 0x{:x}",
            header.requiredShaderModel, maxSupportedShaderModel));
    }
    // The dispatch geometry is part of the ABI: `blockSize` is validated against the
    // D3D12 thread-group limits so a corrupt header can never produce a zero-sized
    // (or oversized) launch.
    if (header.blockSize[0] < 1u || header.blockSize[0] > 1024u ||
        header.blockSize[1] < 1u || header.blockSize[1] > 1024u ||
        header.blockSize[2] < 1u || header.blockSize[2] > 64u ||
        static_cast<uint64_t>(header.blockSize[0]) *
                static_cast<uint64_t>(header.blockSize[1]) *
                static_cast<uint64_t>(header.blockSize[2]) >
            1024ull) {
        return reject(luisa::format(
            "native artifact: invalid block size ({}, {}, {}); a thread group must be "
            "1..1024 x 1..1024 x 1..64 with at most 1024 threads",
            header.blockSize[0], header.blockSize[1], header.blockSize[2]));
    }
    if ((header.requiredTargetFeatures & ~supportedTargetFeatures) != 0ull) {
        return reject(luisa::format(
            "native artifact: requires target feature mask 0x{:x}, which is not a "
            "subset of the supported mask 0x{:x}",
            header.requiredTargetFeatures, supportedTargetFeatures));
    }
    if (header.codeBytes < static_cast<uint64_t>(kMinNativeCodeBytes)) {
        return reject(luisa::format(
            "native artifact: DXIL container is {} byte(s), below the {} byte minimum",
            header.codeBytes, kMinNativeCodeBytes));
    }
    if (header.rootSigBytes == 0ull) {
        return reject(luisa::string{"native artifact: the serialized root signature is empty"});
    }
    if (header.payloadChecksum == 0ull) {
        return reject(luisa::string{"native artifact: the payload checksum is unset"});
    }
    ArtifactCursor cursor{bytes, sizeof(NativeShaderHeader), {}};
    vstd::span<std::byte const> properties_bytes;
    vstd::span<std::byte const> kernel_args_bytes;
    vstd::span<std::byte const> root_sig_bytes;
    vstd::span<std::byte const> code_bytes;
    if (!cursor.take(header.propertyCount, sizeof(shader_abi::Property), "properties", properties_bytes) ||
        !cursor.take(header.kernelArgCount, sizeof(SavedArgument), "kernel arguments", kernel_args_bytes) ||
        !cursor.take_bytes(header.rootSigBytes, "root signature", root_sig_bytes) ||
        !cursor.take_bytes(header.codeBytes, "DXIL container", code_bytes)) {
        return reject(cursor.error);
    }
    luisa::string container_error;
    if (!validate_dxbc_container(code_bytes, container_error)) {
        return reject(std::move(container_error));
    }
    vstd::vector<std::pair<vstd::string, Type const *>> printers;
    if (!parse_printers(cursor, header.printerCount, printers)) {
        return reject(cursor.error);
    }
    if (cursor.offset != bytes.size()) {
        return reject(luisa::format(
            "native artifact: {} trailing byte(s) after the printer table",
            bytes.size() - cursor.offset));
    }
    auto payload = bytes.subspan(sizeof(NativeShaderHeader));
    auto checksum = payload_checksum_of(payload);
    if (checksum != header.payloadChecksum) {
        return reject(luisa::format(
            "native artifact: payload checksum mismatch (stored 0x{:016x}, computed 0x{:016x})",
            header.payloadChecksum, checksum));
    }
    if (checkMD5 && header.md5 != *checkMD5) {
        return reject(luisa::string{"native artifact: the compile key does not match the artifact"});
    }
    if (typeMD5 && header.typeMD5 != *typeMD5) {
        return reject(luisa::string{"native artifact: the argument type identity does not match the artifact"});
    }
    // Semantic validation of the persisted binding metadata. It runs after the
    // payload checksum on purpose: a bitflip is reported as corruption, and only a
    // checksum-consistent artifact can reach these enum checks (which is exactly
    // the case a strict reader has to reject as well - a hand-written or
    // foreign-ABI artifact can carry a checksum-valid but meaningless enum value).
    for (uint32_t i = 0u; i < header.propertyCount; ++i) {
        lc::shader_abi::Property property;
        std::memcpy(&property, properties_bytes.data() + i * sizeof(property),
                    sizeof(property));
        if (!is_valid_property_type(property.type)) {
            return reject(luisa::format(
                "native artifact: property #{} carries the unknown binding type {}",
                i, static_cast<uint32_t>(property.type)));
        }
    }
    for (uint32_t i = 0u; i < header.kernelArgCount; ++i) {
        SavedArgument argument;
        std::memcpy(&argument, kernel_args_bytes.data() + i * sizeof(argument),
                    sizeof(argument));
        if (!is_valid_type_tag(argument.tag)) {
            return reject(luisa::format(
                "native artifact: saved argument #{} carries the unknown type tag {}",
                i, static_cast<uint32_t>(argument.tag)));
        }
        if (static_cast<uint32_t>(argument.var_usage) >
            static_cast<uint32_t>(Usage::READ_WRITE)) {
            return reject(luisa::format(
                "native artifact: saved argument #{} carries the invalid usage flags 0x{:x}",
                i, static_cast<uint32_t>(argument.var_usage)));
        }
    }

    out.metadata = NativeShaderArtifactMetadata{
        .codegen_abi_version = header.codegenAbiVersion,
        .required_shader_model = header.requiredShaderModel,
        .required_target_features = header.requiredTargetFeatures,
        .required_wave_size = header.requiredWaveSize};
    out.md5 = header.md5;
    out.type_md5 = header.typeMD5;
    out.bindless_count = header.bindless_count;
    out.validation_count = header.validationCount;
    out.block_size = uint3{header.blockSize[0], header.blockSize[1], header.blockSize[2]};
    out.properties.clear();
    luisa::enlarge_by(out.properties, header.propertyCount);
    if (!properties_bytes.empty()) {
        std::memcpy(out.properties.data(), properties_bytes.data(), properties_bytes.size_bytes());
    }
    out.kernel_args.clear();
    luisa::enlarge_by(out.kernel_args, header.kernelArgCount);
    if (!kernel_args_bytes.empty()) {
        std::memcpy(out.kernel_args.data(), kernel_args_bytes.data(), kernel_args_bytes.size_bytes());
    }
    out.root_sig_bytes = root_sig_bytes;
    out.code_bytes = code_bytes;
    out.printers = std::move(printers);
    out.payload_checksum = header.payloadChecksum;
    if (out_error != nullptr) { out_error->clear(); }
    return true;
}

bool ShaderSerializer::CheckNativeMD5(
    vstd::string_view fileName,
    vstd::MD5 const &checkMD5,
    luisa::BinaryIO const &streamFunc) {
    auto binStream = streamFunc.read_shader_bytecode(fileName);
    if (binStream == nullptr) { return false; }
    auto blob = binStream->read(binStream->length());
    auto native_device_max = shader_model_to_header_value(6u, 11u);
    auto all_features = ~0ull;
    ParsedNativeArtifact parsed;
    return ParseNativeArtifact(
        {reinterpret_cast<std::byte const *>(blob.data()), blob.size()},
        {checkMD5},
        {},
        native_device_max,
        all_features,
        parsed,
        nullptr,
        NativeDeviceWaveSizeLimits{.min_lanes = 4u,
                                   .max_lanes = 128u,
                                   .wave_ops_supported = true});
}

namespace {

// The DXIL program header encodes ShaderKind in the high half of its
// first word and the major/minor shader model in the low half.
[[nodiscard]] bool raster_program(vstd::span<const std::byte> code, luisa::dxil::ShaderKind kind,
                                  uint32_t model) noexcept {
    luisa::string reason;
    if (!validate_dxbc_container(code, reason)) { return false; }
    auto count = read_u32_le(code.data() + 28u);
    auto found = false;
    for (auto i = 0u; i < count; ++i) {
        auto part = code.data() + read_u32_le(code.data() + 32u + i * sizeof(uint32_t));
        if (std::memcmp(part, "DXIL", 4u) != 0) { continue; }
        auto size = read_u32_le(part + 4u);
        if (found || size < 24u || std::memcmp(part + 16u, "DXIL", 4u) != 0) { return false; }
        auto program = read_u32_le(part + 8u);
        if ((program >> 16u) != static_cast<uint32_t>(kind) ||
            (program & 0xffffu) < 0x65u || (program & 0xffffu) > model ||
            read_u32_le(part + 12u) != size / sizeof(uint32_t)) { return false; }
        found = true;
    }
    return found;
}

[[nodiscard]] bool valid_raster_bindings(const RasterArtifactDXIL &a,
                                         luisa::span<const Type *const> types) noexcept {
    using Kind = shader_abi::ShaderVariableType;
    auto &h = a.header;
    auto &p = a.properties;
    if (p.size() < 2u || p[0].type != Kind::ConstantValue || p[0].space_index != 4u ||
        p[0].register_index != 0u || p[1].type != Kind::SamplerHeap || p[1].array_size != 16u ||
        p[1].space_index != 1u || p[1].register_index != 0u) { return false; }
    auto uniform = h.validation != 0u;
    auto words = 0u;
    for (auto i = 0u; i < types.size(); ++i) {
        auto type = types[i];
        auto expected = SavedArgument{type};
        auto &arg = a.arguments[i];
        if (arg.tag != expected.tag || arg.struct_size != expected.struct_size ||
            arg.is_raw_byte_buffer != expected.is_raw_byte_buffer ||
            arg.has_texture_base_level != (type->is_texture() && h.validation != 0u) ||
            luisa::to_underlying(arg.var_usage) > luisa::to_underlying(Usage::READ_WRITE)) { return false; }
        if (type->is_resource() || type->is_custom()) {
            ++words;
        } else {
            uniform = true;
        }
    }
    if (h.validation && h.validation != words) { return false; }
    auto prefix = 2u + static_cast<uint32_t>(uniform);
    if (p.size() < prefix + h.bindless || (uniform && !detail::is_uniform_arg_buffer_prop(p[2]))) { return false; }
    for (auto i = 0u; i < h.bindless; ++i) {
        auto &heap = p[prefix + i];
        if ((heap.type != Kind::SRVBufferHeap && heap.type != Kind::SRVTextureHeap) ||
            heap.space_index != i + 1u || heap.register_index != 0u || heap.array_size != ~0u) { return false; }
    }
    auto start = prefix + h.bindless;
    if (detail::map_kernel_arg_properties(p, start, a.arguments, !a.printers.empty()) != p.size()) { return false; }
    auto srv = static_cast<uint32_t>(uniform);
    auto uav = static_cast<uint32_t>(h.layout.color_count);
    for (auto i = start; i < p.size(); ++i) {
        auto &prop = p[i];
        auto write = prop.type == Kind::RWStructuredBuffer || prop.type == Kind::UAVTextureHeap;
        if (prop.space_index || prop.array_size != 1u || prop.register_index != (write ? uav++ : srv++)) { return false; }
    }
    return true;
}

}// namespace

vstd::vector<std::byte> encode_raster_dxil(const RasterArtifactDXIL &a) noexcept {
    auto h = a.header;
    h.properties = static_cast<uint32_t>(a.properties.size());
    h.arguments = static_cast<uint32_t>(a.arguments.size());
    h.printers = static_cast<uint32_t>(a.printers.size());
    h.root_bytes = a.root.size();
    h.vertex_bytes = a.vertex.size();
    h.fragment_bytes = a.fragment.size();
    vstd::vector<std::byte> bytes;
    bytes.reserve(sizeof(h) + luisa::size_bytes(a.properties) + luisa::size_bytes(a.arguments) +
                  h.root_bytes + h.vertex_bytes + h.fragment_bytes);
    luisa::enlarge_by(bytes, sizeof(h));
    append_field_wise<shader_abi::Property>(bytes, a.properties, &write_property);
    append_field_wise<SavedArgument>(bytes, a.arguments, &write_saved_argument);
    vstd::push_back_all(bytes, a.root);
    vstd::push_back_all(bytes, vstd::span<const std::byte>{a.vertex});
    vstd::push_back_all(bytes, vstd::span<const std::byte>{a.fragment});
    for (auto &printer : a.printers) { ser_printer_entry(printer, bytes); }
    std::memcpy(bytes.data(), &h, sizeof(h));
    auto digest = payload_checksum_of(vstd::span<const std::byte>{bytes}.subspan(sizeof(h.checksum)));
    std::memcpy(bytes.data(), &digest, sizeof(digest));
    return bytes;
}

bool decode_raster_dxil(vstd::span<const std::byte> bytes, luisa::span<const Type *const> types,
                        size_t captures, luisa::optional<uint64_t> key, uint32_t model, uint64_t features,
                        RasterArtifactDXIL &out) noexcept {
    RasterArtifactDXIL a{};
    auto &h = a.header;
    if (bytes.size() < sizeof(h)) { return false; }
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (h.magic != kRasterDxilMagic || h.abi != dxil::kDxilCodegenAbiVersion ||
        h.revision != kRasterCodegenRevision || h.shader_model < 0x65u || h.shader_model > model || (h.features & ~features) ||
        h.arguments != types.size() || h.captures != captures || h.captures > h.arguments ||
        h.barycentrics > 1u || h.bindless > 3u || !h.root_bytes || !h.layout.valid() ||
        (key && h.key != *key) || h.checksum != payload_checksum_of(bytes.subspan(sizeof(h.checksum))) ||
        h.types != raster::type_hash(types)) { return false; }
    ArtifactCursor cursor{bytes, sizeof(h)};
    vstd::span<const std::byte> props, args, vs, ps;
    if (!cursor.take(h.properties, sizeof(shader_abi::Property), "properties", props) ||
        !cursor.take(h.arguments, sizeof(SavedArgument), "arguments", args) ||
        !cursor.take_bytes(h.root_bytes, "root signature", a.root) ||
        !cursor.take_bytes(h.vertex_bytes, "vertex DXIL", vs) ||
        !cursor.take_bytes(h.fragment_bytes, "pixel DXIL", ps) ||
        !raster_program(vs, luisa::dxil::ShaderKind::Vertex, h.shader_model) ||
        !raster_program(ps, luisa::dxil::ShaderKind::Pixel, h.shader_model) ||
        h.printers > cursor.remaining() / (2u * sizeof(size_t)) ||
        !parse_printers(cursor, h.printers, a.printers) || cursor.remaining() != 0u) { return false; }
    luisa::enlarge_by(a.properties, h.properties);
    luisa::enlarge_by(a.arguments, h.arguments);
    if (!props.empty()) { std::memcpy(a.properties.data(), props.data(), props.size()); }
    if (!args.empty()) { std::memcpy(a.arguments.data(), args.data(), args.size()); }
    if (!valid_raster_bindings(a, types)) { return false; }
    a.vertex.assign(vs.begin(), vs.end());
    a.fragment.assign(ps.begin(), ps.end());
    out = std::move(a);
    return true;
}

}// namespace lc::dx

#endif// LUISA_ENABLE_XIR
