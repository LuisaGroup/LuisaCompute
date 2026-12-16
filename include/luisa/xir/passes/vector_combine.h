#pragma once

#include <cstddef>

#include <luisa/core/dll_export.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/target_transform_info.h>

namespace luisa::compute::xir {

class PassReport;

// Local, always-profitable vector cleanup pass. Works on both structured and
// plain CFG without mutating CFG edges or terminators (pure intra-block/SSA
// instruction rewrites):
// - dead-lane scalarization: extract(op(a, b), k) -> op(extract(a, k), ...)
//   when only a strict subset of vector lanes is ever extracted;
// - extract-binop AGGREGATE/INSERT recombination into a single vector op;
// - SHUFFLE / EXTRACT / INSERT / AGGREGATE / CAST simplifications;
// - vector bitcast-extract narrowing and single-lane local vector load
//   narrowing;
// - DOT recognition (vec2/vec3/vec4 mul/add/FMA trees) and opt-in DOT2ADD
//   recognition, strictly gated on `enable_fast_math`.
//
// Metadata preservation: 1-to-1 replacements clone the replaced instruction's
// metadata onto the newly created instruction; collapsing an annotated
// instruction into a shared operand or bypassing it without cloning is skipped.
struct VectorCombineOptions {
    TargetTransformPolicy target_policy{};
    bool enable_fast_math{false};
    bool enable_dot_recognition{true};
    // Opt-in target flag when the backend supports DOT2ADD (half2, half2, float).
    bool enable_dot2add_recognition{false};
};

struct VectorCombineInfo {
    // Number of vector arithmetic instructions scalarized because only fewer
    // than all lanes were extracted.
    size_t dead_lane_scalarized_count{0u};
    // Number of AGGREGATE/INSERT roots recombined into a single vector op.
    size_t recombined_vector_op_count{0u};
    // Number of shuffle/extract/insert/aggregate/cast simplifications.
    size_t simplified_shuffle_count{0u};
    // Number of vector bitcasts narrowed to per-lane scalar bitcasts.
    size_t narrowed_bitcast_count{0u};
    // Number of local vector loads narrowed to a single element load.
    size_t narrowed_local_load_count{0u};
    // Number of recognized DOT / DOT2ADD instructions.
    size_t dot_recognized_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return dead_lane_scalarized_count != 0u ||
               recombined_vector_op_count != 0u ||
               simplified_shuffle_count != 0u ||
               narrowed_bitcast_count != 0u ||
               narrowed_local_load_count != 0u ||
               dot_recognized_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API VectorCombineInfo
vector_combine_pass_run_on_function(
    Function *function, VectorCombineOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API VectorCombineInfo
vector_combine_pass_run_on_module(
    Module *module, VectorCombineOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
