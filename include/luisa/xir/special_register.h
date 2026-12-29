#pragma once

#include <luisa/xir/value.h>

namespace luisa::compute::xir {

enum struct DerivedSpecialRegisterTag {
    THREAD_ID,
    BLOCK_ID,
    WARP_LANE_ID,
    DISPATCH_ID,
    KERNEL_ID,
    RASTER_OBJECT_ID,
    RASTER_BARYCENTRICS,
    BLOCK_SIZE,
    WARP_SIZE,
    DISPATCH_SIZE,
    RASTER_FRONT_FACING,
    RASTER_BASE_INSTANCE,
    SUBGROUP_COUNT,
    SUBGROUP_ID,
    WARP_LANE_MASK_EQ,
    WARP_LANE_MASK_GE,
    WARP_LANE_MASK_GT,
    WARP_LANE_MASK_LE,
    WARP_LANE_MASK_LT,
};

[[nodiscard]] constexpr luisa::string_view to_string(DerivedSpecialRegisterTag tag) noexcept {
    using namespace std::string_view_literals;
    switch (tag) {
        case DerivedSpecialRegisterTag::THREAD_ID: return "thread_id"sv;
        case DerivedSpecialRegisterTag::BLOCK_ID: return "block_id"sv;
        case DerivedSpecialRegisterTag::WARP_LANE_ID: return "warp_lane_id"sv;
        case DerivedSpecialRegisterTag::DISPATCH_ID: return "dispatch_id"sv;
        case DerivedSpecialRegisterTag::KERNEL_ID: return "kernel_id"sv;
        case DerivedSpecialRegisterTag::RASTER_OBJECT_ID: return "object_id"sv;
        case DerivedSpecialRegisterTag::RASTER_BARYCENTRICS: return "barycentrics"sv;
        case DerivedSpecialRegisterTag::BLOCK_SIZE: return "block_size"sv;
        case DerivedSpecialRegisterTag::WARP_SIZE: return "warp_size"sv;
        case DerivedSpecialRegisterTag::DISPATCH_SIZE: return "dispatch_size"sv;
        case DerivedSpecialRegisterTag::RASTER_FRONT_FACING: return "front_facing"sv;
        case DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE: return "base_instance"sv;
        case DerivedSpecialRegisterTag::SUBGROUP_COUNT: return "subgroup_count"sv;
        case DerivedSpecialRegisterTag::SUBGROUP_ID: return "subgroup_id"sv;
        case DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ: return "warp_lane_mask_eq"sv;
        case DerivedSpecialRegisterTag::WARP_LANE_MASK_GE: return "warp_lane_mask_ge"sv;
        case DerivedSpecialRegisterTag::WARP_LANE_MASK_GT: return "warp_lane_mask_gt"sv;
        case DerivedSpecialRegisterTag::WARP_LANE_MASK_LE: return "warp_lane_mask_le"sv;
        case DerivedSpecialRegisterTag::WARP_LANE_MASK_LT: return "warp_lane_mask_lt"sv;
    }
    return "unknown"sv;
}

class LUISA_XIR_API SpecialRegister : public DerivedGlobalValue<SpecialRegister, DerivedValueTag::SPECIAL_REGISTER> {
public:
    SpecialRegister(Module *module, const Type *type) noexcept : Super{module, type} {}
    [[nodiscard]] virtual DerivedSpecialRegisterTag derived_special_register_tag() const noexcept = 0;
    LUISA_XIR_DEFINED_ISA_METHOD(SpecialRegister, special_register)
};

class LUISA_XIR_API SentinelSpecialRegister final : public SpecialRegister {
public:
    explicit SentinelSpecialRegister(Module *module) noexcept;
    [[nodiscard]] DerivedSpecialRegisterTag derived_special_register_tag() const noexcept override;
};

using SpecialRegisterList = ManagedIntrusiveList<SpecialRegister, SentinelSpecialRegister>;

namespace detail {

[[nodiscard]] LUISA_XIR_API const Type *special_register_type_uint() noexcept;
[[nodiscard]] LUISA_XIR_API const Type *special_register_type_uint3() noexcept;
[[nodiscard]] LUISA_XIR_API const Type *special_register_type_uint4() noexcept;
[[nodiscard]] LUISA_XIR_API const Type *special_register_type_float3() noexcept;
[[nodiscard]] LUISA_XIR_API const Type *special_register_type_bool() noexcept;

template<typename T>
[[nodiscard]] auto get_special_register_type() noexcept {
    if constexpr (std::is_same_v<T, uint32_t>) {
        return special_register_type_uint();
    } else if constexpr (std::is_same_v<T, uint3>) {
        return special_register_type_uint3();
    } else if constexpr (std::is_same_v<T, uint4>) {
        return special_register_type_uint4();
    } else if constexpr (std::is_same_v<T, float3>) {
        return special_register_type_float3();
    } else if constexpr (std::is_same_v<T, bool>) {
        return special_register_type_bool();
    } else {
        static_assert(always_false_v<T>, "Unsupported special register type.");
    }
}

}// namespace detail

template<typename T, DerivedSpecialRegisterTag Tag>
class DerivedSpecialRegister final : public SpecialRegister {
public:
    using derived_special_register_type = DerivedSpecialRegister;

    explicit DerivedSpecialRegister(Module *module) noexcept
        : SpecialRegister{module, detail::get_special_register_type<T>()} {}

    [[nodiscard]] static constexpr auto
    static_derived_special_register_tag() noexcept { return Tag; }

    [[nodiscard]] DerivedSpecialRegisterTag
    derived_special_register_tag() const noexcept override {
        return static_derived_special_register_tag();
    }
};

// special registers
// note that we add the `SPR` prefix to avoid potential name conflicts with macros
using SPR_ThreadID = DerivedSpecialRegister<uint3, DerivedSpecialRegisterTag::THREAD_ID>;
using SPR_BlockID = DerivedSpecialRegister<uint3, DerivedSpecialRegisterTag::BLOCK_ID>;
using SPR_WarpLaneID = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::WARP_LANE_ID>;
using SPR_DispatchID = DerivedSpecialRegister<uint3, DerivedSpecialRegisterTag::DISPATCH_ID>;
using SPR_KernelID = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::KERNEL_ID>;
using SPR_ObjectID = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::RASTER_OBJECT_ID>;
using SPR_Barycentrics = DerivedSpecialRegister<float3, DerivedSpecialRegisterTag::RASTER_BARYCENTRICS>;
using SPR_BlockSize = DerivedSpecialRegister<uint3, DerivedSpecialRegisterTag::BLOCK_SIZE>;
using SPR_WarpSize = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::WARP_SIZE>;
using SPR_DispatchSize = DerivedSpecialRegister<uint3, DerivedSpecialRegisterTag::DISPATCH_SIZE>;
using SPR_FrontFacing = DerivedSpecialRegister<bool, DerivedSpecialRegisterTag::RASTER_FRONT_FACING>;
using SPR_BaseInstance = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE>;
using SPR_SubgroupCount = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::SUBGROUP_COUNT>;
using SPR_SubgroupId = DerivedSpecialRegister<uint32_t, DerivedSpecialRegisterTag::SUBGROUP_ID>;
using SPR_WarpLaneMaskEq = DerivedSpecialRegister<uint4, DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ>;
using SPR_WarpLaneMaskGe = DerivedSpecialRegister<uint4, DerivedSpecialRegisterTag::WARP_LANE_MASK_GE>;
using SPR_WarpLaneMaskGt = DerivedSpecialRegister<uint4, DerivedSpecialRegisterTag::WARP_LANE_MASK_GT>;
using SPR_WarpLaneMaskLe = DerivedSpecialRegister<uint4, DerivedSpecialRegisterTag::WARP_LANE_MASK_LE>;
using SPR_WarpLaneMaskLt = DerivedSpecialRegister<uint4, DerivedSpecialRegisterTag::WARP_LANE_MASK_LT>;

}// namespace luisa::compute::xir
