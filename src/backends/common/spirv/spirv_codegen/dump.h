#pragma once

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>

namespace lc::spirv {

// On-error SPIR-V dump.
//
// A module that fails validation or an optimization stage is written to the
// directory resolved by `luisa::compute::detail::dump_root()` (see
// `../../dump_artifact.h`):
//
//   spv_error_<label>.<hash16>.<stage>.spvasm   disassembly (or a hex listing)
//   spv_error_<label>.<hash16>.<stage>.spv      the exact failing words
//
// `label` is the kernel name, `hash` its 64-bit hash (`<hash16>` is the 16
// lowercase hex digits of it) and `stage` the failing stage, e.g.
// "pre-optimization", "optimizer-input" or "commit-candidate". The text file
// starts with a `; === label=… hash=… stage=… words=… ===` header so a dump found
// on disk identifies itself without the caller's log.
//
// The disassembler only runs for a well-formed module header (>= 5 words and the
// SPIR-V magic word 0x07230203, with a structurally consistent instruction
// stream); every other input, including truncated optimizer output, is written
// as a hex listing instead, so a dump never crashes the process it is meant to
// diagnose.
//
// Returns the written `.spvasm` path, or the `.spv` path when only the binary
// could be written. An empty result means dumping is disabled or nothing could
// be written; callers must then keep the message free of a dump path.
[[nodiscard]] luisa::string dump_spirv_artifact(
    luisa::span<const uint32_t> words,
    luisa::string_view label,
    uint64_t hash,
    luisa::string_view stage) noexcept;

}// namespace lc::spirv
