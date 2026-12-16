#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Function;
class Module;
class PassReport;

struct LoadStoreVectorizerOptions {
    // Maximum total vector footprint in bytes (default: 128-bit).
    uint32_t max_vector_bytes{16u};
    // Minimum total vector footprint in bytes. A 2-lane 32-bit vector is
    // 8 bytes, while a 2-lane 16-bit vector is 4 bytes.
    uint32_t min_vector_bytes{8u};
    // Byte-addressed buffer domains.
    bool vectorize_byte_buffers{true};
    bool vectorize_bindless_byte_buffers{true};
    bool vectorize_device_address{true};
    // Workgroup `SHARED` and thread-private `LOCAL` flat array promotions.
    bool vectorize_shared_memory{true};
    bool vectorize_local_memory{true};
    // Allow 8/16-bit scalar element types to participate in vector packing.
    bool allow_subword_pack{true};
    // Opt-in heterogeneous 4-byte coalescing for byte buffers: adjacent
    // `float`/`int32`/`uint32` scalar accesses are merged into a `uint` vector
    // plus per-lane `BITWISE_CAST` instructions.
    bool allow_heterogeneous_byte_buffers{true};
    // Permit vector transactions whose base is not naturally aligned for
    // absolute constant offsets (dynamic bases still require the non-wrap
    // alignment proof).
    bool allow_unaligned_vector_access{false};
};

struct LoadStoreVectorizerInfo {
    size_t vectorized_load_group_count{0u};
    size_t vectorized_store_group_count{0u};
    size_t merged_load_count{0u};
    size_t merged_store_count{0u};
    size_t promoted_alloca_count{0u};

    [[nodiscard]] bool changed() const noexcept {
        return vectorized_load_group_count != 0u ||
               vectorized_store_group_count != 0u ||
               merged_load_count != 0u ||
               merged_store_count != 0u ||
               promoted_alloca_count != 0u;
    }
};

// Coalesces adjacent scalar byte-addressed memory accesses
// (`BYTE_BUFFER_READ`/`WRITE`, `BINDLESS_BYTE_BUFFER_READ`/`WRITE`,
// `DEVICE_ADDRESS_READ`/`WRITE`) into 2- or 4-lane vector transactions inside
// one basic block, using alignment inference (dominating `ASSUME`, loop-PHI
// fixed points, KnownBits, and modular multiplication/shift algebra) plus a
// mathematically airtight non-wrap proof for dynamic `base + const_offset`
// chains. Typed `BUFFER_READ`/`BUFFER_WRITE`, volatile accesses, textures,
// atomics, and annotated writes are never vectorized.
//
// On plain-CFG functions it also promotes flat `Array<T, N>` `SHARED`/`LOCAL`
// allocations to `Array<Vector<T, K>, N / K>` when every access is a valid,
// hazard-free, K-wide aligned chunk, emitting native vector `LoadInst`/
// `StoreInst` operations.
[[nodiscard]] LUISA_XIR_API LoadStoreVectorizerInfo
load_store_vectorizer_pass_run_on_function(
    Function *function,
    LoadStoreVectorizerOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API LoadStoreVectorizerInfo
load_store_vectorizer_pass_run_on_module(
    Module *module,
    LoadStoreVectorizerOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
