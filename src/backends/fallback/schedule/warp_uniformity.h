#pragma once

#include <span>
#include <unordered_map>

#include "schedule_ir.h"
#include <luisa/core/stl/memory.h>

namespace luisa::compute::xir {
class Function;
class Instruction;
struct NaturalLoop;
class ThreadGroupInst;
class Value;
}// namespace luisa::compute::xir

namespace luisa::compute::fallback::schedule {

// Conservative warp-relative uniformity analysis for Fallback value formation.
// Unlike XIR's SPIR-V-oriented UniformityAnalysis, this class answers whether
// one scalar value can represent all lanes in the current dynamic cohort.
class WarpUniformityAnalysis {

private:
    enum struct State {
        unknown,
        warp_uniform,
        cohort_uniform,
        varying,
    };

    const xir::Function *_function{nullptr};
    std::unordered_map<const xir::Value *, State> _states;

private:
    [[nodiscard]] State _state(const xir::Value *value) const noexcept;
    void _analyze(const xir::Function *function,
                  luisa::span<const ValueClass> parameter_value_classes,
                  luisa::span<const xir::NaturalLoop> natural_loops,
                  bool supplied_natural_loops) noexcept;

public:
    void clear() noexcept;
    void analyze(
        const xir::Function *function,
        luisa::span<const ValueClass> parameter_value_classes = {}) noexcept;
    // Reuse the complete loop analysis of a preflighted plain, reducible CFG.
    // The standalone overload discovers loops itself; an empty list here is
    // valid only when the caller has established that the CFG is acyclic.
    void analyze(
        const xir::Function *function,
        luisa::span<const ValueClass> parameter_value_classes,
        luisa::span<const xir::NaturalLoop> natural_loops) noexcept;

    [[nodiscard]] ValueClass classify(
        const xir::Value *value) const noexcept;
    [[nodiscard]] bool is_uniform(
        const xir::Value *value) const noexcept {
        return schedule::is_uniform(classify(value));
    }
    [[nodiscard]] bool is_warp_uniform(
        const xir::Value *value) const noexcept {
        return classify(value) == ValueClass::warp_uniform;
    }
    [[nodiscard]] bool is_cohort_uniform(
        const xir::Value *value) const noexcept {
        return classify(value) == ValueClass::cohort_uniform;
    }
};

}// namespace luisa::compute::fallback::schedule
