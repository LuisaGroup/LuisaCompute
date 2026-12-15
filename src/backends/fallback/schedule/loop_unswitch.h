#pragma once

#include <luisa/xir/passes/loop_unswitch.h>
#include <luisa/xir/passes/simplify_cfg.h>

namespace luisa::compute::xir {
class Function;
}// namespace luisa::compute::xir

namespace luisa::compute::fallback::schedule {

struct FallbackLoopUnswitchInfo {
    xir::LoopUnswitchInfo unswitch{};
    xir::SimplifyCFGInfo cleanup{};

    [[nodiscard]] bool changed() const noexcept {
        return unswitch.changed() || cleanup.changed();
    }
};

// Hoists one lane-varying but loop-invariant condition out of a positive
// constant-trip, read-only natural loop. This splits the packet once before
// the two loop versions instead of diverging and reconverging on every
// iteration.
[[nodiscard]] FallbackLoopUnswitchInfo
unswitch_invariant_varying_loop_condition(
    xir::Function *function,
    bool enable_guarded_dynamic_trip = true) noexcept;

}// namespace luisa::compute::fallback::schedule
