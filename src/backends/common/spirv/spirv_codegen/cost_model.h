#pragma once

#include <luisa/core/stl/string.h>

#include "../../shader_cost/opcode_cost_table.h"
#include "../../shader_cost/shader_cost_types.h"

namespace lc::spirv {

struct SpirvCostAnalyzeOptions {
    lc::cost::TargetArchProfile profile{lc::cost::TargetArchProfile::GenericGPU};
    bool enable_fast_math{true};
    lc::cost::DynamicWeightConfig dynamic_weights{};
    luisa::string_view stage_name{"spirv"};
};

[[nodiscard]] lc::cost::StageCostReport analyze_spirv_cost(
    luisa::span<const uint32_t> spv_words,
    const SpirvCostAnalyzeOptions &options = {}) noexcept;

}// namespace lc::spirv
