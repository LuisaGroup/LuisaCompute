#pragma once

#include <algorithm>
#include <cmath>

namespace lc::cost {

// Thresholds shared by the codegen_cost_harness oracles. Kept in a small
// header-only unit so the scoring rules can be exercised by host unit tests
// without pulling in the full harness/device stack.
struct OracleThresholds {
    // Oracle 1: tri-backend dynamic ALU parity (body cycles after ABI
    // prologue subtraction). A finding requires both a relative ratio and an
    // absolute delta so tiny kernels cannot be flagged for a small fixed
    // prologue difference.
    static constexpr double parity_ratio{1.5};
    static constexpr double parity_absolute_floor{6.0};
    // Oracle 3: metamorphic equivalence. A 3-cycle ABI/div gap on a 16-cycle
    // kernel is 15.8% relative; the absolute floor retires such noise while
    // keeping real semantic/canonicalization divergences visible.
    static constexpr double metamorphic_relative{0.10};
    static constexpr double metamorphic_absolute_floor{4.0};
    // Oracle 4: lowering blowup measured on the final stage against the XIR
    // baseline, with the backend ABI prologue subtracted.
    static constexpr double lowering_ratio{2.0};
    static constexpr double lowering_absolute_floor{8.0};
};

[[nodiscard]] inline double oracle_ratio(double a, double b) noexcept {
    auto hi = a > b ? a : b;
    auto lo = a > b ? b : a;
    if (hi <= 1.0e-9) { return 0.0; }
    if (lo <= 1.0e-9) { return 1.0e30; }
    return hi / lo;
}

[[nodiscard]] inline double oracle_relative_delta(double a, double b) noexcept {
    auto denom = std::max(1.0e-6, std::max(std::abs(a), std::abs(b)));
    return std::abs(a - b) / denom;
}

struct ParityVerdict {
    double raw_final{0.0};
    double abi_overhead{0.0};
    double body_cycles{0.0};
    double min_body_cycles{0.0};
    double ratio{0.0};
    double abs_delta{0.0};
    bool ratio_exceeded{false};
    bool floor_exceeded{false};
    bool flagged{false};
    bool policy_strict_math{false};
};

[[nodiscard]] inline ParityVerdict evaluate_parity(double raw_final,
                                                   double abi_overhead,
                                                   double min_body_cycles,
                                                   bool strict_math_policy) noexcept {
    ParityVerdict v;
    v.raw_final = raw_final;
    v.abi_overhead = abi_overhead;
    v.body_cycles = std::max(0.0, raw_final - abi_overhead);
    v.min_body_cycles = min_body_cycles;
    v.ratio = min_body_cycles > 0.0 ? v.body_cycles / min_body_cycles :
              (v.body_cycles > 0.0 ? 1.0e30 : 0.0);
    v.abs_delta = std::max(0.0, v.body_cycles - min_body_cycles);
    v.ratio_exceeded = v.ratio > OracleThresholds::parity_ratio;
    v.floor_exceeded = v.abs_delta >= OracleThresholds::parity_absolute_floor;
    v.policy_strict_math = strict_math_policy;
    v.flagged = v.ratio_exceeded && v.floor_exceeded;
    return v;
}

struct MetamorphicVerdict {
    double static_abs_delta{0.0};
    double static_relative{0.0};
    double dynamic_abs_delta{0.0};
    double dynamic_relative{0.0};
    bool static_flagged{false};
    bool dynamic_flagged{false};
    bool ratio_exceeded{false};
    bool floor_exceeded{false};
    bool flagged{false};
};

[[nodiscard]] inline MetamorphicVerdict evaluate_metamorphic(double base_static,
                                                            double pert_static,
                                                            double base_dynamic,
                                                            double pert_dynamic) noexcept {
    MetamorphicVerdict v;
    v.static_abs_delta = std::abs(base_static - pert_static);
    v.static_relative = oracle_relative_delta(base_static, pert_static);
    v.dynamic_abs_delta = std::abs(base_dynamic - pert_dynamic);
    v.dynamic_relative = oracle_relative_delta(base_dynamic, pert_dynamic);
    v.static_flagged = v.static_relative > OracleThresholds::metamorphic_relative &&
                       v.static_abs_delta >= OracleThresholds::metamorphic_absolute_floor;
    v.dynamic_flagged = v.dynamic_relative > OracleThresholds::metamorphic_relative &&
                        v.dynamic_abs_delta >= OracleThresholds::metamorphic_absolute_floor;
    v.ratio_exceeded = v.static_relative > OracleThresholds::metamorphic_relative ||
                       v.dynamic_relative > OracleThresholds::metamorphic_relative;
    v.floor_exceeded = v.static_abs_delta >= OracleThresholds::metamorphic_absolute_floor ||
                       v.dynamic_abs_delta >= OracleThresholds::metamorphic_absolute_floor;
    v.flagged = v.static_flagged || v.dynamic_flagged;
    return v;
}

struct LoweringVerdict {
    double xir_static{0.0};
    double final_static{0.0};
    double abi_prefix_estimate{0.0};
    double body_static{0.0};
    double lowering_delta{0.0};
    double ratio{0.0};
    bool ratio_exceeded{false};
    bool floor_exceeded{false};
    bool flagged{false};
};

[[nodiscard]] inline LoweringVerdict evaluate_lowering(double xir_static,
                                                       double final_static,
                                                       double abi_prefix_estimate) noexcept {
    LoweringVerdict v;
    v.xir_static = xir_static;
    v.final_static = final_static;
    v.abi_prefix_estimate = abi_prefix_estimate;
    v.body_static = std::max(0.0, final_static - abi_prefix_estimate);
    v.lowering_delta = v.body_static - xir_static;
    v.ratio = xir_static > 0.0 ? v.body_static / xir_static : 0.0;
    v.ratio_exceeded = v.ratio > OracleThresholds::lowering_ratio;
    v.floor_exceeded = v.lowering_delta > OracleThresholds::lowering_absolute_floor;
    v.flagged = v.ratio_exceeded && v.floor_exceeded;
    return v;
}

}// namespace lc::cost
