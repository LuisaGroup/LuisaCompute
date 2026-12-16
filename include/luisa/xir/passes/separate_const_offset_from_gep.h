#pragma once

#include <cstddef>

#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class PassReport;

struct SeparateConstOffsetFromGEPInfo {
    size_t separated_index_count{0u};
    size_t separated_gep_count{0u};
    [[nodiscard]] bool changed() const noexcept {
        return separated_index_count != 0u || separated_gep_count != 0u;
    }
};

// Extracts constant offsets out of integer addressing expressions used by
// resource reads/writes, atomics, and sequential GEP indices, rebuilding the
// canonical `base + const_offset` form. Struct field indices are never touched,
// annotated instructions are opaque boundaries, and no offset is distributed
// across casts unless wrapping is provably absent (casts are opaque leaves).
[[nodiscard]] LUISA_XIR_API SeparateConstOffsetFromGEPInfo
separate_const_offset_from_gep_pass_run_on_function(Function *function) noexcept;
[[nodiscard]] LUISA_XIR_API SeparateConstOffsetFromGEPInfo
separate_const_offset_from_gep_pass_run_on_module(
    Module *module, PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
