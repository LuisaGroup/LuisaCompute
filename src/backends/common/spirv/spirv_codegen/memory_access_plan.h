#pragma once

#include <cstddef>
#include <cstdint>

#include <SPIRV/spirv.hpp11>

namespace lc::spirv {

// Frozen memory-access mask of one word-ABI load/store.
//
// `mask` is the caller's original mask plus an optional `Aligned` bit, and
// `literal` is the operand that bit requires (0 when no literal is emitted).
// `alignment` is the byte alignment the proof actually established.
struct SpirvAlignedMemoryAccessPlan {
    spv::MemoryAccessMask mask{spv::MemoryAccessMask::MaskNone};
    uint32_t literal{0u};
    size_t alignment{1u};

    [[nodiscard]] bool aligned() const noexcept { return literal != 0u; }
};

// The uint32 word ABI stores every value in 32-bit words, so the default
// largest scalar size an ordinary word load/store can be annotated with is one
// word.
inline constexpr size_t spirv_word_access_scalar_size = 4u;

// SPIR-V caps the useful `Aligned` literal: no access this backend emits is
// wider than a 16-byte vector, and a larger literal only weakens the proof that
// the driver can exploit.
inline constexpr size_t spirv_max_aligned_access = 16u;

// Adds `Aligned` to `memory_access` when, and only when, the existing
// byte-alignment proof is exact.
//
// The literal is the proven alignment clamped to `spirv_max_aligned_access`, so
// a 16-byte-aligned `float4` access now carries `Aligned 16` while an 8-byte
// `double`/`float2` access carries `Aligned 8`. Every other proof keeps the
// current masked access path:
//   - one- and two-byte proofs below the access scalar size are not rounded up;
//   - a proof that is not a power of two is not rounded up;
//   - a proof smaller than the access scalar size is never annotated;
//   - `access_scalar_size` must itself be a power of two no larger than
//     `spirv_max_aligned_access`;
//   - the original bits, in particular `Volatile`, are always preserved.
//
// The function never invents alignment: `byte_alignment` is the caller's exact
// proof (the gcd of the parent proof and every relative aggregate offset, which
// already folds in the direct-buffer descriptor bias proof). A caller that
// shifts an address by four bytes MUST recompute the proof for the shifted
// address: a 16-byte proof for word `i` says nothing about word `i + 1`.
[[nodiscard]] SpirvAlignedMemoryAccessPlan plan_spirv_aligned_word_access(
    spv::MemoryAccessMask memory_access, size_t byte_alignment,
    size_t access_scalar_size = spirv_word_access_scalar_size) noexcept;

}// namespace lc::spirv
