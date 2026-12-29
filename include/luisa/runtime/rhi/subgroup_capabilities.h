#pragma once

#include <cstdint>

#ifdef None
#undef None
#endif

namespace luisa::compute {

namespace detail::subgroup_feature_flags {

// Backend-neutral subgroup/warp feature flags. The bit assignments are part of
// the runtime capability ABI and must remain stable.
enum class SubgroupFeatureFlags : uint32_t {
    None = 0u,
    Basic = 1u << 0u,
    Vote = 1u << 1u,
    Arithmetic = 1u << 2u,
    Ballot = 1u << 3u,
    Shuffle = 1u << 4u,
    ShuffleRelative = 1u << 5u,
    Clustered = 1u << 6u,
    Quad = 1u << 7u,
    QuadVote = 1u << 8u,
    Partitioned = 1u << 9u,
    MultiPrefix = 1u << 10u,
    Rotate = 1u << 11u,
    SizeControl = 1u << 12u,
    FullSubgroups = 1u << 13u,
    UniformControlFlow = 1u << 14u,
    SubgroupBarrier = 1u << 15u,
    ExtendedTypesInt8 = 1u << 16u,
    ExtendedTypesInt16 = 1u << 17u,
    ExtendedTypesInt64 = 1u << 18u,
    ExtendedTypesFloat16 = 1u << 19u,
    ExtendedTypesFloat64 = 1u << 20u,
    ExtendedTypesBFloat16 = 1u << 21u,
    SubgroupClock = 1u << 22u,
    RasterStages = 1u << 23u,
};

[[nodiscard]] constexpr SubgroupFeatureFlags operator|(SubgroupFeatureFlags lhs, SubgroupFeatureFlags rhs) noexcept {
    return static_cast<SubgroupFeatureFlags>(
        static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

[[nodiscard]] constexpr SubgroupFeatureFlags operator&(SubgroupFeatureFlags lhs, SubgroupFeatureFlags rhs) noexcept {
    return static_cast<SubgroupFeatureFlags>(
        static_cast<uint32_t>(lhs) & static_cast<uint32_t>(rhs));
}

constexpr SubgroupFeatureFlags &operator|=(SubgroupFeatureFlags &lhs, SubgroupFeatureFlags rhs) noexcept {
    lhs = lhs | rhs;
    return lhs;
}

[[nodiscard]] constexpr bool has_subgroup_feature(SubgroupFeatureFlags value, SubgroupFeatureFlags flag) noexcept {
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0u;
}

}// namespace detail::subgroup_feature_flags

// Keep bitwise operators in the nested enum namespace so ADL resolves them for
// SubgroupFeatureFlags without polluting luisa::compute unqualified lookup
// against the global DSL operators.
using detail::subgroup_feature_flags::has_subgroup_feature;
using detail::subgroup_feature_flags::SubgroupFeatureFlags;

struct SubgroupCapabilities {
    SubgroupFeatureFlags features{};
    uint32_t default_size{0u};
    uint32_t min_size{0u};
    uint32_t max_size{0u};
    bool supported{false};
};

}// namespace luisa::compute
