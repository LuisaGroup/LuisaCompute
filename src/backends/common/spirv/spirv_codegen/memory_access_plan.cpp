#include "memory_access_plan.h"

#include <algorithm>

namespace lc::spirv {

namespace {

[[nodiscard]] constexpr bool is_power_of_two(size_t value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

}// namespace

SpirvAlignedMemoryAccessPlan plan_spirv_aligned_word_access(
    spv::MemoryAccessMask memory_access, size_t byte_alignment,
    size_t access_scalar_size) noexcept {
    SpirvAlignedMemoryAccessPlan plan{.mask = memory_access,
                                      .literal = 0u,
                                      .alignment = byte_alignment};
    // The literal must be at least the largest scalar size of the access and at
    // most the proven alignment. A smaller, non-power-of-two, or unusable proof
    // is left unannotated instead of being rounded up.
    if (access_scalar_size == 0u ||
        !is_power_of_two(access_scalar_size) ||
        access_scalar_size > spirv_max_aligned_access ||
        !is_power_of_two(byte_alignment) ||
        byte_alignment < access_scalar_size ||
        byte_alignment < 2u) {
        return plan;
    }
    auto literal = std::min(byte_alignment, spirv_max_aligned_access);
    plan.mask = static_cast<spv::MemoryAccessMask>(
        memory_access | spv::MemoryAccessMask::Aligned);
    plan.literal = static_cast<uint32_t>(literal);
    return plan;
}

}// namespace lc::spirv
