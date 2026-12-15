#pragma once

#include <luisa/core/stl/string.h>

#include "opcode_cost_table.h"
#include "shader_cost_types.h"

namespace lc::cost {

struct PtxCostAnalyzeOptions {
    TargetArchProfile profile{TargetArchProfile::GenericGPU};
    bool enable_fast_math{true};
    DynamicWeightConfig dynamic_weights{};
    luisa::string_view stage_name{"ptx"};
};

[[nodiscard]] StageCostReport analyze_ptx_cost(
    luisa::string_view ptx_text,
    const PtxCostAnalyzeOptions &options = {}) noexcept;

}// namespace lc::cost
