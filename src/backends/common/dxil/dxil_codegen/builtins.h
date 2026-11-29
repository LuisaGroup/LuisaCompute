#pragma once

#include <cstddef>
#include <cstdint>

#include <dxil_builder/dxil_builder.h>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/vstl/md5.h>
#include <luisa/vstl/vector.h>

#include "../../shader_abi/shader_property.h"

#include "entry.h"
#include "target.h"

// Native internal DXIL builtins (plan 08 §6, plan 07 M3a).
//
// Every builtin in this module is produced by `luisa::dxil::Builder` alone: no
// HLSL text, no external DXC compiler/validator and no HLSL-derived `.bytes`
// artifact is read, embedded or regenerated. The producer is a plain host
// function, so the whole surface (build, validate, determinism, manifest) is
// testable without a D3D12 device.
namespace lc::dxil {

// One produced builtin: the semantic identity the runtime caches on, the target
// requirements the artifact was built for, the exact resource manifest the DX
// command encoder binds, and the validated container bytes.
struct DxilBuiltinArtifact {
    // Stable semantic identifier (`"bindless_upload"`, ...). Never derived from
    // source text or from a compiler version.
    luisa::string builtin_id;
    // Dialect/ABI version of the code that produced the bytes.
    uint32_t codegen_abi_version{kDxilCodegenAbiVersion};
    // Shader model the container was emitted for.
    luisa::dxil::ShaderModel required_shader_model{};
    // Target capabilities the emitted module really depends on.
    DxilTargetFeatureMask required_target_features{DxilTargetFeatureMask::None};
    // `[numthreads(x, y, z)]` of the produced entry point.
    luisa::uint3 block_size{0u, 0u, 0u};
    // Resource manifest in the exact DX bind order the command encoder uses
    // (`properties[i]` is root parameter `i`).
    vstd::vector<lc::shader_abi::Property> properties;
    // Validated DXBC container.
    luisa::vector<std::byte> dxil_bytes;
    // Digest of `dxil_bytes` (the runtime identity of the artifact).
    vstd::MD5 digest{};
    luisa::vector<DxilDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept {
        return !dxil_bytes.empty() && !has_errors();
    }
    [[nodiscard]] bool has_errors() const noexcept;
};

// ---------------------------------------------------------------------------
// `bindless_upload`
// ---------------------------------------------------------------------------
// The kernel `BindlessArray.cpp` dispatches to publish slot updates
// (`load_bindless_set_kernel`). Its ABI is fixed by the host side:
//
//   cbuffer  b0 space 0 : `{ uint dsp; }`   - the update count
//   SRV      t0 space 0 : `BindlessElement[]` = `{ uint idx; uint e[3]; }`
//                         (16-byte stride, from the temp upload buffer)
//   UAV      u0 space 0 : `Ele[]` = `{ uint a, b, c; }` (12-byte stride, the
//                         `BindlessStruct` slot table)
//   [numthreads(256, 1, 1)], dispatch `(count, 1, 1)`
//
// and the body is exactly
//
//   if (id >= dsp) return;
//   Src s = _Src[id];
//   _Dst[s.idx] = s.e;
//
// i.e. every word of the source element is written verbatim, including the
// `~0u` empty-slot sentinel: the host already decided which words a slot owns,
// so the builtin must neither skip nor reinterpret a sentinel.
[[nodiscard]] DxilBuiltinArtifact
build_native_builtin_bindless_upload(const DxilTarget &target) noexcept;

// ---------------------------------------------------------------------------
// `accel_process`
// ---------------------------------------------------------------------------
// The top-level instance publication kernel of `TopAccel::Build()`
// (`load_accel_set_kernel`). Its ABI is fixed by the host side:
//
//   cbuffer  b0 space 0 : `{ uint dsp; uint count; }` - dispatch size and the
//                         instance capacity the host prebuilt for
//   SRV      t0 space 0 : `InputInst[]`  (64-byte stride, the temp upload of the
//                         pending `AccelSetCmd` records)
//   UAV      u0 space 0 : `MeshInst[]`   (64-byte stride, `instBuffer`)
//   [numthreads(256, 1, 1)], dispatch `(size, 1, 1)`
//
// and the body is exactly
//
//   if (id >= dsp) return;
//   InputInst v = _SetBuffer[id];
//   if (v.index >= count) return;
//   ... conditional field publication selected by `v.flags` ...
//
// i.e. each 24-bit field of the destination instance is only touched when the
// matching flag bit is set, every update is a read-modify-write of the whole
// dword (so the neighbouring bitfield survives), and
// `InstanceContributionToHitGroupIndex` is cleared unconditionally.
[[nodiscard]] DxilBuiltinArtifact
build_native_builtin_accel_process(const DxilTarget &target) noexcept;

// ---------------------------------------------------------------------------
// `cluster_build_info`
// ---------------------------------------------------------------------------
// The CLAS build-argument conversion kernel of `ClusterAccel`
// (`load_cluster_build_info_kernel`). Its ABI is fixed by the host side:
//
//   cbuffer  b0 space 0 : `{ uint count; uint clas_stride; uint2 pool_base; }`
//   SRV      t0 space 0 : `ClusterBuildInfo[]` (64-byte stride)
//   UAV      u0..u2     : `DxClasBuildArgs[]` per index format (80-byte stride)
//   UAV      u3         : `uint _Counts[3]` (4-byte stride, one counter per format)
//   UAV      u4..u6     : `uint64 _Destinations[]` per format (8-byte stride)
//   UAV      u7         : `uint64 _ClasAddresses[]` (8-byte stride)
//   [numthreads(256, 1, 1)], dispatch `(count, 1, 1)`
//
// and the body validates one `ClusterBuildInfo`, publishes its CLAS address and,
// for the well-formed records, bumps the per-format counter and appends the
// packed `DxClasBuildArgs` to that format's output array.
//
// Every 64-bit value is produced by pure `i32` arithmetic (a 32x32 -> 64 widening
// multiply plus a 64-bit add with carry, both stored as two `i32` words), so the
// artifact needs *no* optional DXIL shader feature (`Int64Ops`, `Native16Bit`).
[[nodiscard]] DxilBuiltinArtifact
build_native_builtin_cluster_build_info(const DxilTarget &target) noexcept;

// ---------------------------------------------------------------------------
// `accel_archive_checksum`
// ---------------------------------------------------------------------------
// The archive-content checksum kernel of `DxAccelArchiveExt`
// (`ensure_checksum_kernel`). Its ABI is fixed by the host side:
//
//   root constants b0 space 0 : 5 words `{ total_words, tail_mask,
//                               base_byte_offset, start_word, grid_stride }`
//   SRV            t0 space 0 : `ByteAddressBuffer src_buf` (raw, i32)
//   UAV            u0 space 0 : `RWByteAddressBuffer out_hash` (raw, i32)
//   [numthreads(256, 1, 1)], dispatch `(groups, 1, 1)`
//
// and the body is exactly the stateless 4-lane permutation of the original
// kernel: one grid-stride loop over the words, the two independent bit mixes
// (`x` from the word and the word index, `y` from the word and a scrambled
// index), then a four-array tree reduction in thread-group memory that ends in
// one `InterlockedAdd`/`InterlockedXor` per lane. Every value is 32-bit, every
// right shift is logical, so the artifact needs no optional DXIL feature.
[[nodiscard]] DxilBuiltinArtifact
build_native_builtin_accel_archive_checksum(const DxilTarget &target) noexcept;

}// namespace lc::dxil