#include "aggregate_index.h"

#include <cstring>

#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>

namespace lc::dxil {

using luisa::compute::Type;

bool dxil_constant_index(const xir::Value *value, uint32_t &index) noexcept {
    index = 0u;
    if (value == nullptr || value->derived_value_tag() != xir::DerivedValueTag::CONSTANT) {
        return false;
    }
    auto *constant = static_cast<const xir::Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::UINT32:
            index = constant->as<uint32_t>();
            return true;
        case Type::Tag::INT32: {
            auto signed_index = constant->as<int32_t>();
            if (signed_index < 0) { return false; }
            index = static_cast<uint32_t>(signed_index);
            return true;
        }
        case Type::Tag::UINT64: {
            auto wide = constant->as<uint64_t>();
            if (wide > 0xffffffffull) { return false; }
            index = static_cast<uint32_t>(wide);
            return true;
        }
        case Type::Tag::INT64: {
            auto wide = constant->as<int64_t>();
            if (wide < 0 || static_cast<uint64_t>(wide) > 0xffffffffull) { return false; }
            index = static_cast<uint32_t>(wide);
            return true;
        }
        default: return false;
    }
}

namespace {

[[nodiscard]] bool is_integer_scalar(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64: return true;
        default: return false;
    }
}

}// namespace

bool plan_aggregate_index(const Type *base_type,
                          luisa::span<const xir::Value *const> indices,
                          const Type *result_type,
                          DxilLayoutKind kind,
                          DxilAggregateWalk &walk,
                          luisa::string &diagnostic) noexcept {
    walk = {};
    diagnostic.clear();
    if (base_type == nullptr) {
        diagnostic = "the aggregate base has no type";
        return false;
    }
    auto *current = base_type;
    walk.pointee = current;
    for (auto i = size_t{0u}; i < indices.size(); ++i) {
        auto *index_value = indices[i];
        if (index_value == nullptr) {
            diagnostic = luisa::format("index {} of the aggregate walk is missing", i);
            return false;
        }
        if (current->is_structure()) {
            auto members = current->members();
            auto index = uint32_t{0u};
            if (!dxil_constant_index(index_value, index)) {
                diagnostic = luisa::format(
                    "structure '{}' is indexed with a non-constant value at step {}; a "
                    "structure member index must be a compile-time constant",
                    current->description(), i);
                return false;
            }
            if (index >= members.size()) {
                diagnostic = luisa::format(
                    "structure member index {} is out of bounds for '{}' ({} member(s))",
                    index, current->description(), members.size());
                return false;
            }
            auto byte_offset = uint32_t{0u};
            auto *member = static_cast<const Type *>(nullptr);
            if (!dxil_aggregate_member(current, index, kind, byte_offset, member)) {
                diagnostic = luisa::format("cannot lay out member {} of '{}'",
                                           index, current->description());
                return false;
            }
            auto layout = DxilTypeLayout{};
            if (!dxil_type_layout(member, kind, layout, diagnostic)) { return false; }
            walk.steps.emplace_back(DxilAggregateStep{
                .kind = DxilAggregateStepKind::StructMember,
                .level = current,
                .element = member,
                .stride = 0u,
                .constant_offset = byte_offset,
                .element_alignment = layout.alignment,
                .dynamic = false,
                .index = index,
                .index_value = index_value});
            walk.constant_byte_offset += byte_offset;
            current = member;
            continue;
        }
        if (current->is_array() || current->is_cooperative_vector() || current->is_matrix() || current->is_vector()) {
            auto step_kind = (current->is_array() || current->is_cooperative_vector()) ? DxilAggregateStepKind::ArrayElement :
                             current->is_matrix() ? DxilAggregateStepKind::MatrixColumn :
                                                    DxilAggregateStepKind::VectorLane;
            auto count = current->dimension();
            auto *element = current->is_matrix() ?
                                Type::vector(current->element(), count) :
                                current->element();
            auto stride = dxil_aggregate_stride(current, kind);
            auto layout = DxilTypeLayout{};
            if (!dxil_type_layout(element, kind, layout, diagnostic)) { return false; }
            auto constant_index = uint32_t{0u};
            if (dxil_constant_index(index_value, constant_index)) {
                if (constant_index >= count) {
                    diagnostic = luisa::format(
                        "constant index {} is out of bounds for '{}' ({} element(s))",
                        constant_index, current->description(), count);
                    return false;
                }
                walk.steps.emplace_back(DxilAggregateStep{
                    .kind = step_kind,
                    .level = current,
                    .element = element,
                    .stride = stride,
                    .constant_offset = constant_index * stride,
                    .element_alignment = layout.alignment,
                    .dynamic = false,
                    .index = constant_index,
                    .index_value = index_value});
                walk.constant_byte_offset += constant_index * stride;
            } else {
                if (!is_integer_scalar(index_value->type())) {
                    diagnostic = luisa::format(
                        "index {} of '{}' is not an integer scalar",
                        i, current->description());
                    return false;
                }
                walk.steps.emplace_back(DxilAggregateStep{
                    .kind = step_kind,
                    .level = current,
                    .element = element,
                    .stride = stride,
                    .constant_offset = 0u,
                    .element_alignment = layout.alignment,
                    .dynamic = true,
                    .index = 0u,
                    .index_value = index_value});
                walk.all_constant = false;
            }
            current = element;
            continue;
        }
        diagnostic = luisa::format(
            "step {} indexes '{}', which is not an aggregate", i,
            current->description());
        return false;
    }
    walk.pointee = current;
    if (result_type != nullptr && result_type != current) {
        diagnostic = luisa::format(
            "the aggregate walk reaches '{}' but the instruction produces '{}'",
            current->description(), result_type->description());
        return false;
    }
    return true;
}

}// namespace lc::dxil