#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/ast/function.h>
#include <luisa/ast/type.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/module.h>

#include "target.h"

// Layout of the `_Global` argument block.
//
// Every non-resource AST kernel argument is uploaded by the host as one linear
// byte block and read by the shader through a single `StructuredBuffer<...>`
// SRV bound at `t0, space 0`. The offsets must match the runtime encoder
// exactly, so they are computed from the same `lc::ArgumentBlockLayout` helper
// the Vulkan argument block uses and from `Type::alignment()`/`Type::size()`
// (a `float3` occupies 16 bytes with 16-byte alignment, exactly like the HLSL
// `_Args` struct of the legacy codegen).
//
// Resource trailer (plan 03 §3.2, plan 00 §3.3): the host appends one `uint32`
// word per buffer, bindless-array and acceleration-structure argument *after all
// uniform bytes*, in AST argument order. `DxilUniformPlan::trailer_words` records
// where each of those words lands, so `BUFFER_SIZE`/`BYTE_BUFFER_SIZE` can read
// their own view size instead of relying on a sentinel.
namespace lc::dxil {

namespace xir = luisa::compute::xir;

struct DxilUniformArgPlacement {
    size_t ast_arg_index{0u};
    size_t byte_offset{0u};
    const luisa::compute::Type *type{nullptr};
};

struct DxilTrailerWordPlacement {
    size_t ast_arg_index{0u};
    // Byte offset of this word inside `_Global`, valid when `validation_word_count`
    // is non-zero.
    size_t byte_offset{0u};
};

struct DxilUniformPlan {
    // In AST argument order, one entry per non-resource kernel argument.
    luisa::vector<DxilUniformArgPlacement> placements;
    // In AST argument order, one entry per resource argument that owns a trailer
    // word (buffer, bindless array, acceleration structure).
    luisa::vector<DxilTrailerWordPlacement> trailer_words;
    // Total size of `_Global` in bytes; zero when there is nothing to upload.
    size_t total_size_bytes{0u};
    // Nonzero for an immutable byte-addressed upload. Zero selects the
    // existing single structured element ABI.
    uint32_t raw_alignment{0u};
    // Number of trailing resource-validation words.
    size_t validation_word_count{0u};
    // Byte offset of the first trailer word inside `_Global`.
    size_t validation_offset_bytes{0u};
    // Set when the layout computation failed; `diagnostic` then explains why.
    bool valid{true};
    luisa::string diagnostic;

    [[nodiscard]] bool empty() const noexcept { return total_size_bytes == 0u; }

    // Word placement of one AST argument, or null when it owns no trailer word.
    [[nodiscard]] const DxilTrailerWordPlacement *trailer_word(size_t ast_arg_index) const noexcept {
        for (auto &&word : trailer_words) {
            if (word.ast_arg_index == ast_arg_index) { return &word; }
        }
        return nullptr;
    }
};

// One trailer word per buffer, direct-texture, bindless-array, acceleration-structure and
// indirect-dispatch-buffer argument, in AST argument order - exactly the traversal
// the DX runtime performs when it appends `pending_validations` after the uniform
// payload.
//
// Only the *unbound* arguments are counted: `LCCmdBuffer` sets
// `collect_validation = false` while it visits `cs->arg_bindings()` (the values the
// host captured at compile time) and re-enables it only for `cmd->arguments()`, so
// a captured binding contributes no word.
[[nodiscard]] size_t count_resource_trailer_words(luisa::compute::Function kernel) noexcept;

// True when any reachable instruction of the module queries a direct resource
// size (`BUFFER_SIZE`, `BYTE_BUFFER_SIZE`, `ACCEL_SIZE`). A release shader with
// such a query still needs the complete trailer, because the host encoder has one
// single switch (`validation_count != 0`) for it.
[[nodiscard]] bool module_has_direct_size_query(const xir::Module *module) noexcept;

// Direct gradient sampling needs the bound view's base mip so derivatives can
// be scaled by 2^base before the hardware computes its view-relative LOD.
[[nodiscard]] bool module_has_direct_texture_gradient(const xir::Module *module) noexcept;

// True when any reachable instruction writes a GPU-authored indirect dispatch
// record or its count. Such a shader reads the dispatch-buffer *slot capacity* from
// its own trailer word, so a release build still needs the complete trailer for
// exactly the same single-switch reason as a direct size query.
[[nodiscard]] bool module_has_indirect_dispatch_write(const xir::Module *module) noexcept;

// Computes the exact `_Global` layout for one AST kernel. `validation_word_count`
// reserves trailing 4-byte validation words for resource bounds checking and
// direct size queries; it must equal `count_resource_trailer_words(kernel)` when
// non-zero, and the per-argument word offsets are recorded in `trailer_words`.
[[nodiscard]] DxilUniformPlan plan_argument_block(luisa::compute::Function kernel,
                                                 size_t validation_word_count = 0u) noexcept;

}// namespace lc::dxil