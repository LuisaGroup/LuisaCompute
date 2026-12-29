#include "type.h"

#include <cstring>
#include <limits>

#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>

namespace lc::dxil {

namespace {

using luisa::compute::Type;

[[nodiscard]] constexpr uint32_t align_up(uint32_t value, uint32_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

// The scalar tags the native DXIL target represents natively. Everything else is
// rejected with an actionable reason (never silently emulated).
[[nodiscard]] bool is_supported_scalar_tag(Type::Tag tag) noexcept {
    switch (tag) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::FLOAT16:
        // M4d-2: a software BF16 payload whose register image is the plain `i16`.
        case Type::Tag::BFLOAT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::FLOAT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64:
        case Type::Tag::FLOAT64: return true;
        default: return false;
    }
}

// Physical byte width of one supported scalar (`bool` is exactly one byte).
[[nodiscard]] uint32_t scalar_physical_size(Type::Tag tag) noexcept {
    switch (tag) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8: return 1u;
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::BFLOAT16:
        case Type::Tag::FLOAT16: return 2u;
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::FLOAT32: return 4u;
        case Type::Tag::INT64:
        case Type::Tag::UINT64:
        case Type::Tag::FLOAT64: return 8u;
        default: return 0u;
    }
}

[[nodiscard]] uint32_t scalar_memory_size(Type::Tag tag) noexcept {
    // Local/thread-group memory is a word-granular image: every sub-word scalar
    // (`bool`, `int8`, `uint8`, `int16`, `uint16`, `float16`, `bfloat16`) occupies a
    // full 32-bit slot, so the emitted DXIL never contains an 8-bit or 16-bit memory
    // operation and every leaf access is a plain `i32` word load/store (DXIL forbids
    // both sub-word and vector-typed memory accesses below SM 6.9).
    switch (tag) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::BFLOAT16:
        case Type::Tag::FLOAT16: return 4u;
        default: return scalar_physical_size(tag);
    }
}

[[nodiscard]] uint32_t scalar_size(Type::Tag tag, DxilLayoutKind kind) noexcept {
    return kind == DxilLayoutKind::Memory ? scalar_memory_size(tag) : scalar_physical_size(tag);
}

// Vector alignment: `min(element_size * (lanes == 3 ? 4 : lanes), 16)`, exactly
// the Luisa rule from `src/ast/type.cpp`; the memory layout only changes the
// element size (`bool` -> 4), so a `bool3` memory slot is 12 bytes / 4-aligned.
[[nodiscard]] uint32_t vector_alignment(uint32_t element_size, uint32_t lanes) noexcept {
    auto scaled = element_size * (lanes == 3u ? 4u : lanes);
    return scaled < 16u ? scaled : 16u;
}

[[nodiscard]] uint32_t layout_size(const Type *type, DxilLayoutKind kind) noexcept {
    DxilTypeLayout layout;
    luisa::string diagnostic;
    if (!dxil_type_layout(type, kind, layout, diagnostic)) { return 0u; }
    return layout.size;
}

[[nodiscard]] uint32_t layout_alignment(const Type *type, DxilLayoutKind kind) noexcept {
    DxilTypeLayout layout;
    luisa::string diagnostic;
    if (!dxil_type_layout(type, kind, layout, diagnostic)) { return 0u; }
    return layout.alignment;
}

}// namespace

// ---------------------------------------------------------------------------
// Supported type set
// ---------------------------------------------------------------------------
bool is_dxil_scalar_type(const Type *type) noexcept {
    return type != nullptr && type->is_scalar() && is_supported_scalar_tag(type->tag());
}

luisa::string_view dxil_type_rejection_reason(const Type *type) noexcept {
    using namespace std::string_view_literals;
    if (type == nullptr) { return "the type is null"sv; }
    switch (type->tag()) {
        case Type::Tag::FLOAT8_E4M3:
        case Type::Tag::FLOAT8_E5M2:
        case Type::Tag::INT4:
        case Type::Tag::FP4_E2M1:
            return "sub-byte and 8-bit float scalars are not supported by the "
                   "native XIR-to-DXIL target"sv;
        case Type::Tag::CUSTOM:
            return "custom types have no byte layout the native DXIL target can "
                   "address"sv;
        default: break;
    }
    if (type->is_scalar()) {
        return is_supported_scalar_tag(type->tag()) ?
                   luisa::string_view{} :
                   "the scalar tag is not part of the native DXIL value contract"sv;
    }
    if (type->is_vector()) {
        auto lanes = type->dimension();
        if (lanes < 2u || lanes > 4u) {
            return "only 2/3/4-lane vectors are supported"sv;
        }
        auto *element = type->element();
        if (!is_dxil_scalar_type(element)) {
            return "the vector element is not a supported scalar"sv;
        }
        return {};// supported
    }
    if (type->is_matrix()) {
        auto dimension = type->dimension();
        if (dimension < 2u || dimension > 4u) {
            return "only 2x2/3x3/4x4 matrices are supported"sv;
        }
        return {};
    }
    if (type->is_array() || type->is_cooperative_vector()) {
        auto dimension = type->dimension();
        if (dimension == 0u) {
            return "a zero-length array has no addressable representation"sv;
        }
        auto *element = type->element();
        if (!is_dxil_value_type(element)) {
            return "the array element type is not supported"sv;
        }
        auto element_size = element->size();
        auto limit = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
        if (element_size != 0u && static_cast<size_t>(dimension) > limit / element_size) {
            return "the array size overflows a 32-bit byte count"sv;
        }
        return {};
    }
    if (type->is_structure()) {
        auto members = type->members();
        for (auto *member : members) {
            if (!is_dxil_value_type(member)) {
                return "a structure member type is not supported"sv;
            }
        }
        return {};
    }
    if (type->is_resource()) {
        return "resource handles are not values; they are bound as descriptors"sv;
    }
    return "the type tag is not part of the native DXIL value contract"sv;
}

bool is_dxil_value_type(const Type *type) noexcept {
    return type != nullptr && dxil_type_rejection_reason(type).empty();
}

bool is_indirect_dispatch_buffer_type(const Type *type) noexcept {
    return type != nullptr && type->is_custom() &&
           type->description() == "LC_IndirectDispatchBuffer";
}

uint32_t dxil_scalar_bit_width(const Type *type) noexcept {
    if (type == nullptr) { return 0u; }
    if (type->is_vector() || type->is_matrix()) { type = type->element(); }
    if (type == nullptr || !type->is_scalar()) { return 0u; }
    switch (type->tag()) {
        case Type::Tag::BOOL: return 1u;
        case Type::Tag::INT8:
        case Type::Tag::UINT8: return 8u;
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        // M4d-2: the software BF16 payload is a 16-bit word, exactly like `uint16`.
        case Type::Tag::BFLOAT16:
        case Type::Tag::FLOAT16: return 16u;
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::FLOAT32: return 32u;
        case Type::Tag::INT64:
        case Type::Tag::UINT64:
        case Type::Tag::FLOAT64: return 64u;
        default: return 0u;
    }
}

uint32_t dxil_lane_count(const Type *type) noexcept {
    if (type == nullptr) { return 0u; }
    if (type->is_vector() || type->is_matrix() || type->is_array() || type->is_cooperative_vector()) {
        return type->dimension();
    }
    if (type->is_structure()) { return static_cast<uint32_t>(type->members().size()); }
    return type->is_scalar() ? 1u : 0u;
}

const Type *dxil_scalar_element(const Type *type) noexcept {
    if (type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::VECTOR:
        case Type::Tag::MATRIX:
        case Type::Tag::ARRAY:
        case Type::Tag::COOPERATIVE_VECTOR: return dxil_scalar_element(type->element());
        case Type::Tag::STRUCTURE: {
            auto members = type->members();
            return members.empty() ? nullptr : dxil_scalar_element(members.front());
        }
        default: return type;
    }
}

bool dxil_contains_bool(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_bool()) { return true; }
    if (type->is_vector()) { return type->element() != nullptr && type->element()->is_bool(); }
    if (type->is_matrix()) { return type->element() != nullptr && type->element()->is_bool(); }
    if (type->is_array() || type->is_cooperative_vector()) { return dxil_contains_bool(type->element()); }
    if (type->is_structure()) {
        for (auto *member : type->members()) {
            if (dxil_contains_bool(member)) { return true; }
        }
    }
    return false;
}

bool dxil_is_8bit_integer(const Type *type) noexcept {
    return type != nullptr && type->is_scalar() &&
           (type->tag() == Type::Tag::INT8 || type->tag() == Type::Tag::UINT8);
}

bool dxil_contains_byte_scalar(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (dxil_is_8bit_integer(type)) { return true; }
    if (type->is_vector() || type->is_matrix()) {
        return dxil_is_8bit_integer(type->element());
    }
    if (type->is_array() || type->is_cooperative_vector()) { return dxil_contains_byte_scalar(type->element()); }
    if (type->is_structure()) {
        for (auto *member : type->members()) {
            if (dxil_contains_byte_scalar(member)) { return true; }
        }
    }
    return false;
}

bool dxil_is_bfloat16(const Type *type) noexcept {
    return type != nullptr && type->is_scalar() && type->tag() == Type::Tag::BFLOAT16;
}

bool dxil_has_bfloat16_element(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (dxil_is_bfloat16(type)) { return true; }
    if (type->is_vector() || type->is_matrix() ||
        type->is_array() || type->is_cooperative_vector()) {
        return dxil_has_bfloat16_element(type->element());
    }
    if (type->is_structure()) {
        for (auto *member : type->members()) {
            if (dxil_has_bfloat16_element(member)) { return true; }
        }
    }
    return false;
}

bool dxil_contains_float8_scalar(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_scalar()) { return type->is_float8(); }
    if (type->is_vector() || type->is_matrix() ||
        type->is_array() || type->is_cooperative_vector()) {
        return dxil_contains_float8_scalar(type->element());
    }
    if (type->is_structure()) {
        for (auto *member : type->members()) {
            if (dxil_contains_float8_scalar(member)) { return true; }
        }
    }
    return false;
}

bool dxil_has_float_register(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_vector()) { type = type->element(); }
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::FLOAT16:
        case Type::Tag::FLOAT32:
        case Type::Tag::FLOAT64: return true;
        default: return false;
    }
}

bool is_dxil_switch_selector_type(const Type *type) noexcept {
    return type != nullptr && type->is_scalar() &&
           dxil_switch_selector_bit_width(type) != 0u;
}

uint32_t dxil_switch_selector_bit_width(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return 0u; }
    switch (type->tag()) {
        case Type::Tag::INT8:
        case Type::Tag::UINT8: return 8u;
        case Type::Tag::INT16:
        case Type::Tag::UINT16: return 16u;
        case Type::Tag::INT32:
        case Type::Tag::UINT32: return 32u;
        case Type::Tag::INT64:
        case Type::Tag::UINT64: return 64u;
        default: return 0u;
    }
}

bool is_dxil_switch_selector_signed(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    return type->tag() == Type::Tag::INT8 ||
           type->tag() == Type::Tag::INT16 ||
           type->tag() == Type::Tag::INT32 ||
           type->tag() == Type::Tag::INT64;
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------
bool dxil_type_layout(const Type *type, DxilLayoutKind kind,
                      DxilTypeLayout &layout, luisa::string &diagnostic) noexcept {
    layout = {};
    diagnostic.clear();
    auto reason = dxil_type_rejection_reason(type);
    if (!reason.empty()) {
        diagnostic = luisa::format("type '{}' is not representable: {}",
                                   type == nullptr ? "<null>" : type->description(),
                                   reason);
        return false;
    }
    constexpr auto k_size_limit = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (type->is_scalar()) {
        layout.size = scalar_size(type->tag(), kind);
        layout.alignment = layout.size;
        return true;
    }
    if (type->is_vector()) {
        auto element_size = layout_size(type->element(), kind);
        auto lanes = type->dimension();
        layout.alignment = vector_alignment(element_size, lanes);
        layout.size = align_up(element_size * lanes, layout.alignment);
        return true;
    }
    if (type->is_matrix()) {
        auto column_size = layout_size(type->element(), kind);
        auto lanes = type->dimension();
        auto column_alignment = vector_alignment(column_size, lanes);
        auto column_stride = align_up(column_size * lanes, column_alignment);
        layout.alignment = column_alignment;
        layout.size = column_stride * lanes;
        return true;
    }
    if (type->is_array() || type->is_cooperative_vector()) {
        auto element_layout = DxilTypeLayout{};
        if (!dxil_type_layout(type->element(), kind, element_layout, diagnostic)) { return false; }
        auto dimension = static_cast<uint64_t>(type->dimension());
        if (element_layout.size != 0u && dimension > k_size_limit / element_layout.size) {
            diagnostic = luisa::format("array '{}' overflows a 32-bit byte count",
                                       type->description());
            return false;
        }
        layout.alignment = element_layout.alignment;
        layout.size = static_cast<uint32_t>(element_layout.size * dimension);
        return true;
    }
    // Structure: sequential placement with per-member alignment, then a tail pad
    // to the structure alignment, exactly like `src/ast/type.cpp`.
    auto offset = uint32_t{0u};
    auto max_member_alignment = uint32_t{1u};
    for (auto *member : type->members()) {
        auto member_layout = DxilTypeLayout{};
        if (!dxil_type_layout(member, kind, member_layout, diagnostic)) { return false; }
        if (member_layout.alignment > max_member_alignment) {
            max_member_alignment = member_layout.alignment;
        }
        offset = align_up(offset, member_layout.alignment);
        if (static_cast<uint64_t>(offset) + member_layout.size > k_size_limit) {
            diagnostic = luisa::format("structure '{}' overflows a 32-bit byte count",
                                       type->description());
            return false;
        }
        offset += member_layout.size;
    }
    auto declared_alignment = static_cast<uint32_t>(type->alignment());
    if (kind == DxilLayoutKind::Physical) {
        if (declared_alignment < max_member_alignment) {
            diagnostic = luisa::format("structure '{}' declares alignment {} but a member needs {}",
                                       type->description(), declared_alignment,
                                       max_member_alignment);
            return false;
        }
        layout.alignment = declared_alignment;
        layout.size = align_up(offset, layout.alignment);
        // The physical layout must be bit-identical to the host ABI, otherwise a
        // buffer read/write would address the wrong bytes.
        if (layout.size != static_cast<uint32_t>(type->size()) ||
            layout.alignment != static_cast<uint32_t>(type->alignment())) {
            diagnostic = luisa::format(
                "computed physical layout (size {}, alignment {}) of '{}' disagrees "
                "with the Luisa type (size {}, alignment {})",
                layout.size, layout.alignment, type->description(),
                type->size(), type->alignment());
            return false;
        }
    } else {
        // Word-granular local/thread-group memory widens 1/2-byte scalars to 4
        // bytes, so a member's memory alignment can exceed the physical alignment
        // recorded on the Luisa type (e.g. `struct<4, array<vector<half,2>, 2>>`).
        layout.alignment = std::max({declared_alignment, max_member_alignment, 4u});
        // An empty C++ closure still needs an address when it is passed by
        // reference. Give that zero-payload object a word-aligned slot.
        layout.size = align_up(type->members().empty() ? 4u : offset, layout.alignment);
    }
    return true;
}

bool dxil_aggregate_member(const Type *type, uint32_t index, DxilLayoutKind kind,
                           uint32_t &byte_offset, const Type *&member) noexcept {
    byte_offset = 0u;
    member = nullptr;
    if (type == nullptr) { return false; }
    if (type->is_vector() || type->is_matrix() || type->is_array() || type->is_cooperative_vector()) {
        auto *element = type->element();
        auto lanes = type->dimension();
        if (index >= lanes || element == nullptr) { return false; }
        if (type->is_vector()) {
            member = element;
            byte_offset = index * scalar_size(element->tag(), kind);
            return true;
        }
        if (type->is_matrix()) {
            // Columns are vectors of the element type, padded to the column stride.
            auto column_size = layout_size(type->element(), kind);
            auto column_stride = align_up(column_size * lanes,
                                          vector_alignment(column_size, lanes));
            member = luisa::compute::Type::vector(element, lanes);
            byte_offset = index * column_stride;
            return true;
        }
        member = element;
        byte_offset = index * layout_size(element, kind);
        return true;
    }
    if (type->is_structure()) {
        auto members = type->members();
        if (index >= members.size()) { return false; }
        auto offset = uint32_t{0u};
        for (auto i = 0u; i <= index; ++i) {
            auto *current = members[i];
            offset = align_up(offset, layout_alignment(current, kind));
            if (i == index) {
                byte_offset = offset;
                member = current;
                return true;
            }
            offset += layout_size(current, kind);
        }
        return false;
    }
    return false;
}

uint32_t dxil_aggregate_stride(const Type *type, DxilLayoutKind kind) noexcept {
    if (type == nullptr) { return 0u; }
    if (type->is_vector()) { return scalar_size(type->element()->tag(), kind); }
    if (type->is_matrix()) {
        auto column_size = layout_size(type->element(), kind);
        auto lanes = type->dimension();
        return align_up(column_size * lanes, vector_alignment(column_size, lanes));
    }
    if (type->is_array() || type->is_cooperative_vector()) { return layout_size(type->element(), kind); }
    if (type->is_structure()) {
        return layout_size(type, kind);// a structure is not a repeated level
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Type plan
// ---------------------------------------------------------------------------
luisa::dxil::TypeId DxilTypePlan::register_type(const Type *type) noexcept {
    if (!is_dxil_value_type(type)) { return {}; }
    if (auto iter = _register_types.find(type); iter != _register_types.end()) {
        return iter->second;
    }
    luisa::dxil::TypeId result{};
    if (type->is_scalar()) {
        switch (type->tag()) {
            case Type::Tag::BOOL: result = _builder.make_bool_type(); break;
            // M4d-1: an 8-bit integer is a native `i8` only on an SM 6.9+ target
            // that opted out of emulation; every other target keeps it in the
            // canonical 32-bit register the arithmetic already uses.
            case Type::Tag::INT8:
            case Type::Tag::UINT8: {
                if (!_emulate_8bit) {
                    if (_required_features != nullptr) {
                        *_required_features |= DxilTargetFeatureMask::Native8Bit;
                    }
                    result = _builder.make_int_type(8u);
                } else {
                    result = _builder.make_int_type(32u);
                }
                break;
            }
            case Type::Tag::INT16:
            case Type::Tag::UINT16:
                if (_required_features != nullptr) {
                    *_required_features |= DxilTargetFeatureMask::Native16Bit;
                }
                result = _builder.make_int_type(16u);
                break;
            // M4d-2: the software BF16 payload. DXIL has no `bfloat16_t`, so the
            // register image is the plain `i16` (a `bfloat162/3/4` therefore becomes
            // `<N x i16>`) and every operation widens to `f32` explicitly. The 16-bit
            // register width still needs the shader model's 16-bit support, so the
            // capability bit is recorded exactly like `int16`/`float16`.
            case Type::Tag::BFLOAT16:
                if (_required_features != nullptr) {
                    *_required_features |= DxilTargetFeatureMask::Native16Bit;
                }
                result = _builder.make_int_type(16u);
                break;
            case Type::Tag::FLOAT16:
                if (_required_features != nullptr) {
                    *_required_features |= DxilTargetFeatureMask::Native16Bit;
                }
                result = _builder.make_float_type(16u);
                break;
            case Type::Tag::INT32:
            case Type::Tag::UINT32: result = _builder.make_int_type(32u); break;
            case Type::Tag::FLOAT32: result = _builder.make_float_type(32u); break;
            case Type::Tag::INT64:
            case Type::Tag::UINT64: result = _builder.make_int_type(64u); break;
            case Type::Tag::FLOAT64:
                if (_required_features != nullptr) {
                    *_required_features |= DxilTargetFeatureMask::Float64;
                }
                result = _builder.make_float_type(64u);
                break;
            default: return {};
        }
    } else if (type->is_vector()) {
        auto element = register_type(type->element());
        result = _builder.make_vector_type(element, type->dimension());
    } else if (type->is_matrix()) {
        // A matrix is an ordered column aggregate of logical vectors.
        auto column = matrix_column_type(type);
        result = _builder.make_array_type(column, type->dimension());
    } else if (type->is_array() || type->is_cooperative_vector()) {
        auto element = register_type(type->element());
        result = _builder.make_array_type(element, type->dimension());
    } else if (type->is_structure()) {
        auto members = type->members();
        luisa::vector<luisa::dxil::TypeId> member_types;
        member_types.reserve(members.size());
        for (auto *member : members) {
            auto member_type = register_type(member);
            if (!member_type) { return {}; }
            member_types.emplace_back(member_type);
        }
        result = _builder.make_struct_type(
            luisa::span<const luisa::dxil::TypeId>{member_types.data(), member_types.size()},
            luisa::format("xir_struct_{}", type->index()));
    }
    if (!result) { return {}; }
    _register_types.emplace(type, result);
    return result;
}

luisa::dxil::TypeId DxilTypePlan::matrix_column_type(const Type *type) noexcept {
    if (type == nullptr || !type->is_matrix() || !is_dxil_value_type(type)) { return {}; }
    auto element = register_type(type->element());
    if (!element) { return {}; }
    return _builder.make_vector_type(element, type->dimension());
}

luisa::dxil::TypeId DxilTypePlan::memory_type(const Type *type) noexcept {
    if (!is_dxil_value_type(type)) { return {}; }
    if (auto iter = _memory_types.find(type); iter != _memory_types.end()) {
        return iter->second;
    }
    luisa::dxil::TypeId result{};
    if (type->is_scalar()) {
        // `bool` is a 32-bit slot in memory; every other scalar keeps its width.
        result = type->is_bool() ? _builder.make_int_type(32u) : register_type(type);
    } else if (type->is_vector()) {
        auto element = memory_type(type->element());
        result = _builder.make_vector_type(element, type->dimension());
    } else if (type->is_matrix()) {
        auto column = memory_type(luisa::compute::Type::vector(type->element(), type->dimension()));
        result = _builder.make_array_type(column, type->dimension());
    } else if (type->is_array() || type->is_cooperative_vector()) {
        auto element = memory_type(type->element());
        result = _builder.make_array_type(element, type->dimension());
    } else if (type->is_structure()) {
        auto members = type->members();
        luisa::vector<luisa::dxil::TypeId> member_types;
        member_types.reserve(members.size());
        for (auto *member : members) {
            auto member_type = memory_type(member);
            if (!member_type) { return {}; }
            member_types.emplace_back(member_type);
        }
        result = _builder.make_struct_type(
            luisa::span<const luisa::dxil::TypeId>{member_types.data(), member_types.size()},
            luisa::format("xir_mem_struct_{}", type->index()));
    }
    if (!result) { return {}; }
    _memory_types.emplace(type, result);
    return result;
}

luisa::dxil::TypeId DxilTypePlan::image_type(uint32_t words) noexcept {
    if (words == 0u) { return {}; }
    if (auto iter = _image_types.find(words); iter != _image_types.end()) {
        return iter->second;
    }
    auto result = _builder.make_array_type(_builder.make_int_type(32u), words);
    if (!result) { return {}; }
    _image_types.emplace(words, result);
    return result;
}

uint32_t DxilTypePlan::register_bit_width(const Type *type) noexcept {
    auto *element = dxil_scalar_element(type);
    if (element == nullptr) { return 0u; }
    if (dxil_is_8bit_integer(element)) { return _emulate_8bit ? 32u : 8u; }
    return dxil_scalar_bit_width(element);
}

bool DxilTypePlan::contains_bool(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (auto iter = _contains_bool.find(type); iter != _contains_bool.end()) {
        return iter->second;
    }
    auto result = dxil_contains_bool(type);
    _contains_bool.emplace(type, result);
    return result;
}

namespace {

[[nodiscard]] luisa::dxil::ValueId emit_scalar_constant(luisa::dxil::Builder &builder,
                                                        const Type *type,
                                                        const void *data,
                                                        bool emulate_8bit) noexcept {
    if (type == nullptr || data == nullptr) { return {}; }
    switch (type->tag()) {
        case Type::Tag::BOOL:
            return builder.make_bool_constant(*static_cast<const unsigned char *>(data) != 0u);
        // M4d-1: an 8-bit constant is materialized bit-exactly in the register form
        // of the mode: a canonical 32-bit sign/zero extension when emulated, a native
        // `i8` otherwise.
        case Type::Tag::INT8: {
            auto value = int8_t{};
            std::memcpy(&value, data, sizeof(value));
            if (emulate_8bit) {
                return builder.make_int_constant(32u,
                                                 static_cast<uint64_t>(
                                                     static_cast<int64_t>(value)),
                                                 true);
            }
            return builder.make_int_constant(8u, static_cast<uint64_t>(value), true);
        }
        case Type::Tag::UINT8: {
            auto value = uint8_t{};
            std::memcpy(&value, data, sizeof(value));
            if (emulate_8bit) {
                return builder.make_int_constant(32u, static_cast<uint64_t>(value), false);
            }
            return builder.make_int_constant(8u, static_cast<uint64_t>(value), false);
        }
        case Type::Tag::INT16: {
            auto bits = uint16_t{};
            std::memcpy(&bits, data, sizeof(bits));
            return builder.make_int_constant(16u, bits, true);
        }
        case Type::Tag::UINT16: {
            auto bits = uint16_t{};
            std::memcpy(&bits, data, sizeof(bits));
            return builder.make_int_constant(16u, bits, false);
        }
        case Type::Tag::FLOAT16: {
            auto bits = uint16_t{};
            std::memcpy(&bits, data, sizeof(bits));
            return builder.make_float16_bits_constant(bits);
        }
        // M4d-2: the exact 16-bit payload of the software BF16 value, so -0.0
        // (0x8000) and a NaN payload (0x7fc1) survive bit-for-bit.
        case Type::Tag::BFLOAT16: {
            auto bits = uint16_t{};
            std::memcpy(&bits, data, sizeof(bits));
            return builder.make_int_constant(16u, bits, true);
        }
        case Type::Tag::INT32: {
            auto value = int32_t{};
            std::memcpy(&value, data, sizeof(value));
            return builder.make_int_constant(32u, static_cast<uint64_t>(static_cast<int64_t>(value)), true);
        }
        case Type::Tag::UINT32: {
            auto value = uint32_t{};
            std::memcpy(&value, data, sizeof(value));
            return builder.make_int_constant(32u, static_cast<uint64_t>(value), false);
        }
        case Type::Tag::FLOAT32: {
            auto bits = uint32_t{};
            std::memcpy(&bits, data, sizeof(bits));
            // Bit-exact: NaN payloads, +/-inf and -0.0 survive verbatim.
            return builder.make_float32_bits_constant(bits);
        }
        case Type::Tag::INT64: {
            auto value = int64_t{};
            std::memcpy(&value, data, sizeof(value));
            return builder.make_int_constant(64u, static_cast<uint64_t>(value), true);
        }
        case Type::Tag::UINT64: {
            auto bits = uint64_t{};
            std::memcpy(&bits, data, sizeof(bits));
            return builder.make_int_constant(64u, bits, false);
        }
        case Type::Tag::FLOAT64: {
            auto bits = uint64_t{};
            std::memcpy(&bits, data, sizeof(bits));
            return builder.make_float64_bits_constant(bits);
        }
        default: return {};
    }
}

}// namespace

luisa::dxil::ValueId DxilTypePlan::_emit_constant_at(const Type *type,
                                                     const std::byte *base) noexcept {
    if (type == nullptr || base == nullptr || !is_dxil_value_type(type)) { return {}; }
    if (type->is_scalar()) { return emit_scalar_constant(_builder, type, base, _emulate_8bit); }
    if (type->is_vector()) {
        auto dimension = type->dimension();
        luisa::vector<luisa::dxil::ValueId> lanes;
        lanes.reserve(dimension);
        for (auto i = 0u; i < dimension; ++i) {
            auto byte_offset = uint32_t{0u};
            auto *element = static_cast<const Type *>(nullptr);
            if (!dxil_aggregate_member(type, i, DxilLayoutKind::Physical, byte_offset, element)) {
                return {};
            }
            auto lane = _emit_constant_at(element, base + byte_offset);
            if (!lane) { return {}; }
            lanes.emplace_back(lane);
        }
        return _builder.make_vector_constant(
            luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
    }
    if (type->is_matrix()) {
        auto dimension = type->dimension();
        auto column_type = luisa::compute::Type::vector(type->element(), dimension);
        luisa::vector<luisa::dxil::ValueId> columns;
        columns.reserve(dimension);
        for (auto i = 0u; i < dimension; ++i) {
            auto byte_offset = uint32_t{0u};
            auto *column = static_cast<const Type *>(nullptr);
            if (!dxil_aggregate_member(type, i, DxilLayoutKind::Physical, byte_offset, column)) {
                return {};
            }
            auto value = _emit_constant_at(column_type, base + byte_offset);
            if (!value) { return {}; }
            columns.emplace_back(value);
        }
        auto array_type = register_type(type);
        if (!array_type) { return {}; }
        return _builder.make_array_constant(
            array_type, luisa::span<const luisa::dxil::ValueId>{columns.data(), columns.size()});
    }
    if (type->is_array() || type->is_cooperative_vector()) {
        auto dimension = type->dimension();
        auto *element = type->element();
        auto stride = dxil_aggregate_stride(type, DxilLayoutKind::Physical);
        luisa::vector<luisa::dxil::ValueId> elements;
        elements.reserve(dimension);
        for (auto i = 0u; i < dimension; ++i) {
            auto value = _emit_constant_at(element, base + i * stride);
            if (!value) { return {}; }
            elements.emplace_back(value);
        }
        auto array_type = register_type(type);
        if (!array_type) { return {}; }
        return _builder.make_array_constant(
            array_type, luisa::span<const luisa::dxil::ValueId>{elements.data(), elements.size()});
    }
    auto members = type->members();
    luisa::vector<luisa::dxil::ValueId> values;
    values.reserve(members.size());
    for (auto i = 0u; i < members.size(); ++i) {
        auto byte_offset = uint32_t{0u};
        auto *member = static_cast<const Type *>(nullptr);
        if (!dxil_aggregate_member(type, i, DxilLayoutKind::Physical, byte_offset, member)) {
            return {};
        }
        auto value = _emit_constant_at(member, base + byte_offset);
        if (!value) { return {}; }
        values.emplace_back(value);
    }
    auto struct_type = register_type(type);
    if (!struct_type) { return {}; }
    return _builder.make_struct_constant(
        struct_type, luisa::span<const luisa::dxil::ValueId>{values.data(), values.size()});
}

luisa::dxil::ValueId DxilTypePlan::emit_constant(const Type *type, const void *data) noexcept {
    if (type == nullptr || data == nullptr) { return {}; }
    return _emit_constant_at(type, static_cast<const std::byte *>(data));
}

luisa::dxil::ValueId DxilTypePlan::zero(const Type *type) noexcept {
    auto reg = register_type(type);
    if (!reg) { return {}; }
    return _builder.make_null_constant(reg);
}

}// namespace lc::dxil