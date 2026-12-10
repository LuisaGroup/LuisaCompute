#pragma once

// Optional native cuFile (GPUDirect Storage) surface of the CUDA direct-storage
// backend.
//
// cuFile is *never* a mandatory CUDA-backend dependency: the extension must run
// on a machine without the library, without the `nvidia-fs`/Windows GDS driver
// and without the SDK header.  This translation unit therefore has exactly two
// shapes, selected by whether `<cufile.h>` was visible to the compiler:
//
//  * `LUISA_CUDA_DSTORAGE_HAS_CUFILE` (the SDK header is present): the wrapper
//    may load the library and resolve symbols.  A native route is only usable
//    once the whole negotiation *and* the parameter-block execution path of
//    plan 03 §4/§5/§6 exist; until then `available()` still answers false with
//    a precise reason, and `Auto` keeps using the staged route while `Native`
//    fails closed.
//  * otherwise: a stub with no cuFile declarations at all - no invented ABI
//    signature, no guessed function-pointer type.
//
// Consumers must treat `available() == false` as "no native route": the
// extension reports `supports_native_file_upload == false` and
// `supports_native_file_download == false`, the generic stream-option guard
// rejects a forced `Native` mode before any backend work, and `Auto` selects the
// file I/O staging path.

#include <luisa/core/stl/string.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>

#if defined(__has_include)
#if __has_include(<cufile.h>)
#define LUISA_CUDA_DSTORAGE_HAS_CUFILE 1
#endif
#endif

#ifndef LUISA_CUDA_DSTORAGE_HAS_CUFILE
#define LUISA_CUDA_DSTORAGE_HAS_CUFILE 0
#endif

namespace luisa::compute::cuda::cufile {

/// Process-wide native configuration latched by `CUDADStorageExt::configure()`.
/// A backend without a native engine keeps the values for reporting only.
struct NativeConfig {
    size_t max_direct_io_size_kb{0u};
    size_t max_pinned_memory_size_kb{0u};
    DStorageNativePollMode poll_mode{DStorageNativePollMode::Default};
    size_t poll_threshold_size_kb{0u};
};

/// What the native engine can do on this machine, split by direction because a
/// compatibility-mode read does not imply a hardware-direct write.
struct NativeCapabilities {
    /// True when the library and the driver could be opened.
    bool driver_open{false};
    /// `CU_FILE_STREAMS_SUPPORTED`: the stream API (read/write async) exists.
    bool streams_supported{false};
    /// The file system of the probed path supports native I/O.
    bool file_system_supported{false};
    /// Compatibility mode (buffered) is available; never hardware-direct I/O.
    bool compatibility_mode{false};
    /// True only when a *hardware-direct* read was proven for the probed path.
    bool direct_io_read{false};
    /// True only when a *hardware-direct* write was proven for the probed path.
    bool direct_io_write{false};
};

/// Whether a native route can be used at all.  False is the documented,
/// supported state of this build: the caller falls back to the staged engine
/// (`Auto`) or fails closed (`Native`).
[[nodiscard]] bool available() noexcept;

/// Static, printable explanation of `available() == false` (empty when it is
/// true).  Reported once per backend so a user can see *why* `Native` is
/// rejected instead of guessing.
[[nodiscard]] luisa::string_view unavailable_reason() noexcept;

/// Apply `config` to the native engine.  A backend without a native engine
/// records that the request could not be applied and says why; it never
/// pretends the driver accepted a value.
[[nodiscard]] bool apply_config(const NativeConfig &config,
                                luisa::string &error) noexcept;

/// Probe the native capabilities of `path` for the requested directions.
/// `for_read`/`for_write` select which direction-specific proofs the caller
/// needs; the result is cached per (path, direction) only for symbol/feature
/// negotiation, never for a per-request verdict.
[[nodiscard]] NativeCapabilities negotiate(luisa::string_view path,
                                           bool for_read, bool for_write) noexcept;

/// Register a native-capable CUDA stream.  Returns false (and a diagnostic)
/// when no native engine exists.
[[nodiscard]] bool register_stream(void *cu_stream, luisa::string &error) noexcept;
void unregister_stream(void *cu_stream) noexcept;

/// Register a device buffer range for native I/O.  Returns false when no native
/// engine exists, which is why `supports_device_registration` stays false here.
[[nodiscard]] bool register_buffer(void *device_ptr, size_t size_bytes,
                                   luisa::string &error) noexcept;
void unregister_buffer(void *device_ptr) noexcept;

/// One in-flight native operation's stable parameter/result block.
struct NativeParamBlock {
    size_t file_offset{0u};
    size_t buffer_offset{0u};
    size_t size_bytes{0u};
    /// Native byte count result; a value other than `size_bytes` is an error.
    int64_t transferred{-1};
};

}// namespace luisa::compute::cuda::cufile