#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

// Worklist-driven instruction combining pass for XIR.
// Covers scalar/FP/FMA/div-mod/compare-select canonicalization, cast-chain and
// aggressive trunc narrowing, bitfield/shift/rotate peepholes, and
// vector/aggregate/matrix/GEP folding. Works on both structured and plain CFG
// without mutating CFG edges or terminators (branch/switch conditions are
// updated only through normal SSA use replacement).
//
// Strict-math soundness: FP transforms that are not bit-identical for all
// inputs (FMA contraction, compare inversions, select-to-min/max/clamp,
// reassociation, general reciprocal multiplication, signed-zero-unsafe
// folds) are only performed when `enable_fast_math` is true. Exact
// power-of-two division is folded only when both divisor and reciprocal are
// normal representable powers of two.
//
// Metadata preservation: an instruction carrying metadata is only replaced by
// a newly created 1-to-1 instruction that receives a clone of its metadata;
// collapsing an annotated instruction into a shared operand or pooled
// constant is skipped.

struct InstCombineOptions {
    bool enable_fast_math{false};
    // Explicit opt-in for FMA contraction. Effective only when
    // enable_fast_math is also true; strict math never contracts.
    bool contract_fma{false};
    // Power-of-two exact integer div/mod strength reduction (non-power-of-two
    // magic multipliers are never synthesized in XIR).
    bool reduce_int_div_mod_const{true};
    bool fold_bitfield_and_rotate{true};
    bool fold_vector_and_aggregate{true};
    bool fold_gep_arithmetic{true};
    // TruncInstCombine-style narrowing (i64 -> i32 always; narrower widths
    // require the explicit allow_narrow_* target opt-ins).
    bool aggressive_narrowing{false};
    bool allow_narrow_16bit_int{false};
    bool allow_narrow_8bit_int{false};
    // Compile-time safety cap per function.
    uint32_t max_worklist_steps{65536u};
};

struct InstCombineInfo {
    size_t combined_inst_count{0u};
    size_t fma_contracted_count{0u};
    size_t div_mod_reduced_count{0u};
    size_t cast_eliminated_count{0u};
    size_t vector_agg_folded_count{0u};
    size_t cmp_select_folded_count{0u};
    size_t bitfield_rotate_folded_count{0u};
    size_t gep_folded_count{0u};
    size_t narrowed_inst_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return combined_inst_count != 0u ||
               fma_contracted_count != 0u ||
               div_mod_reduced_count != 0u ||
               cast_eliminated_count != 0u ||
               vector_agg_folded_count != 0u ||
               cmp_select_folded_count != 0u ||
               bitfield_rotate_folded_count != 0u ||
               gep_folded_count != 0u ||
               narrowed_inst_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API InstCombineInfo
inst_combine_pass_run_on_function(
    Function *function, InstCombineOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API InstCombineInfo
inst_combine_pass_run_on_module(
    Module *module, InstCombineOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
