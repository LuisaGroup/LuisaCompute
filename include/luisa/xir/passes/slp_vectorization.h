#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/target_transform_info.h>

namespace luisa::compute::xir {

class PassReport;

struct SLPVectorizationOptions {
    TargetTransformPolicy target_policy{};
    bool enable_fast_math{false};
    bool enable_store_seeds{true};
    bool enable_aggregate_seeds{true};
    bool enable_reduction_seeds{true};
    bool enable_packed_fp16_seeds{true};
};

struct SLPVectorizationInfo {
    size_t vectorized_tree_count{0u};
    size_t vectorized_inst_count{0u};
    size_t rejected_candidate_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return vectorized_tree_count != 0u ||
               vectorized_inst_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API SLPVectorizationInfo
slp_vectorization_pass_run_on_function(
    Function *function, SLPVectorizationOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API SLPVectorizationInfo
slp_vectorization_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;

[[nodiscard]] LUISA_XIR_API SLPVectorizationInfo
slp_vectorization_pass_run_on_module(
    Module *module, SLPVectorizationOptions options,
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
