#pragma once

#include <luisa/xir/module.h>

namespace luisa::compute::xir {

class PassReport;

class Function;

struct SimplifyCFGInfo {
    size_t folded_constant_cond_br_count = 0u;
    size_t folded_switch_count = 0u;
    size_t threaded_empty_block_count = 0u;
    size_t merged_straight_line_count = 0u;
    size_t removed_unreachable_block_count = 0u;
    // A straight-line scan consumes every currently eligible maximal chain.
    // The visit counter includes each live source recheck after a merge.
    size_t straight_line_scan_count = 0u;
    size_t straight_line_block_visit_count = 0u;
    // Plain-CFG-only enhancements (disabled for structured or coroutine
    // functions so existing structured pipelines stay byte-for-byte stable).
    size_t folded_common_successor_count = 0u;
    size_t threaded_same_cond_branch_count = 0u;
    size_t hoisted_common_inst_count = 0u;
    size_t sunk_common_inst_count = 0u;
    size_t simplified_switch_to_branch_or_select_count = 0u;
    size_t folded_empty_diamond_to_select_count = 0u;
    [[nodiscard]] bool changed() const noexcept {
        return folded_constant_cond_br_count != 0u ||
               folded_switch_count != 0u ||
               threaded_empty_block_count != 0u ||
               merged_straight_line_count != 0u ||
               removed_unreachable_block_count != 0u ||
               folded_common_successor_count != 0u ||
               threaded_same_cond_branch_count != 0u ||
               hoisted_common_inst_count != 0u ||
               sunk_common_inst_count != 0u ||
               simplified_switch_to_branch_or_select_count != 0u ||
               folded_empty_diamond_to_select_count != 0u;
    }
};

[[nodiscard]] LUISA_XIR_API SimplifyCFGInfo simplify_cfg_pass_run_on_function(Function *function) noexcept;
[[nodiscard]] LUISA_XIR_API SimplifyCFGInfo simplify_cfg_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
