#pragma once

#include <cstring>

#include <luisa/core/logging.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/device_interface.h>

namespace lc::validation {
class DStorageExtImpl;
}// namespace lc::validation

namespace luisa::compute {

class Stream;
class DStorageFile;
class DStorageHostMemory;
class DStorageExt;

/// Forward declarations for the (header-only) native-registration wrapper; the
/// definitions live in `dstorage_ext.hpp`, so this interface header stays free
/// of runtime buffer/template dependencies.
template<typename T>
class Buffer;
template<typename T>
class DStorageBufferRegistration;
namespace detail {
template<typename T>
class DStorageBufferRegistrationControl;
}// namespace detail

#ifdef None
#undef None
#endif

enum class DStorageCompression : uint {
    None,
    GDeflate,
    Cascaded,
    LZ4,
    Snappy,
    Bitcomp,
    ANS,
    LZFSE,
    LZMA,
    LZBitmap
};

enum class DStorageCompressionQuality : uint {
    Fastest,
    Default,
    Best
};

/// A stateful, **exclusively owned** compressor.
///
/// One instance must only ever be used by one thread at a time (the backends'
/// native codecs — `IDStorageCompressionCodec`, the nvCOMP managers — are
/// documented as not thread-safe).  Owning an instance lets a caller pay the
/// (potentially expensive) codec construction once and then compress many
/// buffers without any shared lock and, on the GPU backends, without stalling a
/// default stream.
///
/// Unlike `DStorageExt::compress()`, `compress()` writes into a caller-provided
/// buffer, so a repeated compression loop performs **zero allocations**.
class DStorageCompressor {

public:
    virtual ~DStorageCompressor() noexcept = default;

    /// Upper bound, in bytes, of the compressed size of `input_size_bytes`
    /// input bytes.  Always >= `input_size_bytes`.
    [[nodiscard]] virtual size_t compress_bound(size_t input_size_bytes) const noexcept = 0;

    /// Compress `[src, src + src_bytes)` and write the compressed bytes into
    /// `[dst, dst + dst_capacity)` (which must be at least
    /// `compress_bound(src_bytes)` bytes to guarantee success).
    ///
    /// Returns the number of compressed bytes written, or 0 on error (unknown
    /// algorithm, output buffer too small, native codec failure, ...).  Never
    /// throws and never reads/writes outside the two ranges.
    [[nodiscard]] virtual size_t compress(const void *src, size_t src_bytes,
                                          void *dst, size_t dst_capacity) noexcept = 0;
};

/// Scheduling priority of a direct-storage stream.  Backends that own a native
/// queue map this onto their own priority scale (DX: `DSTORAGE_PRIORITY_*`);
/// the host-staged fallbacks accept it and keep their single submission path.
enum class DStoragePriority : uint8_t {
    Low = 0,
    Normal = 1,
    High = 2,
    Realtime = 3
};

enum class DStorageStreamSource : uint {
    MemorySource = 1,
    FileSource = 2,
    // A queue that accepts both file- and memory-sourced requests.  A backend
    // may implement this with two native queues (DX: one per source type), or
    // with a single host path that treats both sources identically (VK staging
    // fallback).
    AnySource = MemorySource | FileSource
};

/// Transfer direction of a direct-storage stream.
///
/// A stream carries data in exactly one direction and the enumeration
/// deliberately has no mixed-direction value: `Upload` moves bytes into the
/// device (a `DStorageReadCommand`, i.e. the only command set this version
/// accepts) and `Download` moves bytes out of the device.  An application that
/// needs both directions creates two streams and orders them with the existing
/// events, so the two paths keep independent native queues, rings and
/// submission policies.
enum class DStorageStreamType : uint8_t {
    Upload = 0,
    Download = 1
};

/// Printable name of `type` (`"Upload"`, `"Download"`, or `"Unknown"` for a
/// value outside the enumeration, which every direction check rejects).
[[nodiscard]] constexpr luisa::string_view dstorage_stream_type_name(
    DStorageStreamType type) noexcept {
    switch (type) {
        case DStorageStreamType::Upload: return "Upload";
        case DStorageStreamType::Download: return "Download";
    }
    return "Unknown";
}

/// Whether `type` is one of the two documented directions.  An out-of-range
/// value is rejected by every direction check instead of being treated as
/// `Upload`.
[[nodiscard]] constexpr bool dstorage_is_known_stream_type(
    DStorageStreamType type) noexcept {
    return type == DStorageStreamType::Upload || type == DStorageStreamType::Download;
}

/// Native/staged selection for the **file** side of a `Download` stream.
///
/// `Auto` prefers native file writes when the backend can prove them and
/// otherwise uses its documented staging path; `Native` requires native file
/// I/O and never silently stages; `HostStaged` forces readback plus host file
/// I/O.  A mode never claims a capability the platform lacks: the backend
/// rejects a mode it cannot honour (fail closed) instead of downgrading it.
enum class DStorageFileIOMode : uint8_t {
    /// prefer native download I/O, otherwise the documented staging path
    Auto = 0,
    /// require native file writes; never silently stage
    Native = 1,
    /// force readback + host file I/O
    HostStaged = 2
};

/// Native/staged selection for the **file** side of an `Upload` stream.
///
/// `Auto` is the default **backend-selected** upload policy: the backend serves
/// the file request through its own documented upload route - CUDA's
/// mmap/pinning/positional-read/nvCOMP pipeline, DirectStorage's queue or
/// Vulkan's transfer/staging path - without the caller naming a concrete
/// implementation.  `Native` requires native file reads and never silently
/// stages; `HostStaged` forces positional reads plus the upload ring where the
/// backend has one.  A mode never claims a capability the platform lacks: the
/// backend rejects a mode it cannot honour (fail closed).
///
/// The numeric values of the remaining modes are preserved (`Auto = 1`,
/// `Native = 2`, `HostStaged = 3`): `0` is deliberately *not* a valid mode, so
/// a value-initialised or mistyped request is rejected by every option check
/// instead of silently selecting a route.
enum class DStorageUploadFileIOMode : uint8_t {
    /// backend-selected upload policy (the default)
    Auto = 1,
    /// require native file reads for file-to-device requests
    Native = 2,
    /// force positional reads + upload ring; only accepted by a backend that
    /// reports `DStorageCapabilities::supports_upload_host_staged_io`
    HostStaged = 3
};

/// Printable name of `mode` (`"Unknown"` for an out-of-range value, which every
/// option check rejects).
[[nodiscard]] constexpr luisa::string_view dstorage_file_io_mode_name(
    DStorageFileIOMode mode) noexcept {
    switch (mode) {
        case DStorageFileIOMode::Auto: return "Auto";
        case DStorageFileIOMode::Native: return "Native";
        case DStorageFileIOMode::HostStaged: return "HostStaged";
    }
    return "Unknown";
}

/// Printable name of `mode` (`"Unknown"` for an out-of-range value, which every
/// option check rejects - including `0`, which is not a mode).
[[nodiscard]] constexpr luisa::string_view dstorage_upload_file_io_mode_name(
    DStorageUploadFileIOMode mode) noexcept {
    switch (mode) {
        case DStorageUploadFileIOMode::Auto: return "Auto";
        case DStorageUploadFileIOMode::Native: return "Native";
        case DStorageUploadFileIOMode::HostStaged: return "HostStaged";
    }
    return "Unknown";
}

struct DStorageStreamOption {
    /// The process-wide default staging buffer size (64 MiB).  DirectStorage
    /// applies this at first use; see the note on `staging_buffer_size`.
    static constexpr size_t default_staging_buffer_size = 64ull * 1024ull * 1024ull;

    DStorageStreamSource source{DStorageStreamSource::FileSource};
    /// Desired staging buffer size.  On DX this is a *process-global* hint
    /// (`IDStorageFactory::SetStagingBufferSize`): it is applied once, before
    /// the first queue is created, and every stream created afterwards must
    /// request a consistent value.  A later, different request is ignored with
    /// a warning rather than failing.  DirectStorage further requires that a
    /// single request never exceeds the staging buffer size.
    size_t staging_buffer_size = default_staging_buffer_size;
    /// Hint for spinning/HDD storage.  Also process-global on DX and latched
    /// by the first stream that requests it (see `DStorageExtImpl::_set_config`).
    bool supports_hdd{false};
    /// Scheduling priority of the stream's native queue.  Defaulted, so every
    /// existing brace-initialisation of this option keeps compiling.
    DStoragePriority priority{DStoragePriority::Normal};
    /// Depth of the native request queue: 0 means "backend default".  DX clamps
    /// an explicit value to
    /// [`DSTORAGE_MIN_QUEUE_CAPACITY`, `DSTORAGE_MAX_QUEUE_CAPACITY`]; the
    /// host-staged backends ignore it (they have no native queue).
    uint32_t queue_capacity{0u};
    /// Transfer direction of the stream.  Appended after every pre-existing
    /// field and defaulted to `Upload`, so every existing aggregate
    /// initialisation -- `DStorageStreamOption{}`,
    /// `DStorageStreamOption{source, staging_buffer_size}` and longer brace
    /// lists -- keeps compiling with its old upload-only meaning.  The fields
    /// above keep their upload semantics; a download stream ignores them.
    ///
    /// `Download` is only accepted by a backend that reports
    /// `DStorageCapabilities::supports_download`.  An upload-only backend (and
    /// every backend of this version) rejects it at stream creation instead of
    /// silently handing back an upload stream.  The direction-specific limits,
    /// I/O modes and alignment hints are the appended fields below.
    DStorageStreamType type{DStorageStreamType::Upload};
    /// ---- appended in the download phase ---------------------------------
    // Every field below is appended after `type` and defaulted, so all
    // pre-existing aggregate initialisations keep compiling with their old
    // upload-only meaning.
    /// File side of a `Download` stream.  Ignored by an upload stream, whose
    /// file route is `upload_file_io_mode`.
    DStorageFileIOMode download_file_io_mode{DStorageFileIOMode::Auto};
    /// File side of an `Upload` stream.  `Auto` (the default) lets the backend
    /// select its documented upload route, i.e. it asks for the backend's
    /// default/automatic policy instead of naming a concrete implementation;
    /// `Native` and `HostStaged` force a route and are rejected when the backend
    /// cannot honour them.
    DStorageUploadFileIOMode upload_file_io_mode{DStorageUploadFileIOMode::Auto};
    /// Download staging/readback memory budget; 0 selects the backend default.
    size_t download_staging_buffer_size{0u};
    /// Bound on outstanding download operations; 0 selects the backend default.
    /// Never reinterpreted as the native upload queue depth above.
    uint32_t download_queue_capacity{0u};
    /// Target staged/copy chunk size of a download; 0 selects the backend
    /// default.
    size_t download_chunk_size{0u};
    /// Bounded readback/I/O ring slots of a download; 0 selects the backend
    /// default (bounded by its memory budget, not by `staging_buffer_size`).
    uint32_t download_ring_slots{0u};
    /// Promise that every native file/device offset and byte count of this
    /// stream is 4 KiB aligned.  A violation is an error, never a silent
    /// unaligned fallback.
    bool page_aligned_io{false};
    /// Require hardware-direct I/O (stricter than `Native`: a compatibility
    /// mode is insufficient).  Contradicts a host-staged file mode, and fails
    /// when the backend cannot prove the mode for the stream's direction.
    bool require_hardware_direct_io{false};
};

/// The file I/O mode the *selected* direction of `option` would use, normalised
/// to `DStorageFileIOMode` so a generic check does not need a direction switch.
/// An upload `Auto` maps to `Auto`: it is the backend's own default route, not a
/// staged/native claim.  An out-of-range upload mode never degenerates into
/// `Auto`.
[[nodiscard]] constexpr DStorageFileIOMode dstorage_selected_file_io_mode(
    const DStorageStreamOption &option) noexcept {
    if (option.type == DStorageStreamType::Download) {
        return option.download_file_io_mode;
    }
    if (option.type != DStorageStreamType::Upload) {
        // An out-of-range direction never silently degenerates into Upload.
        return static_cast<DStorageFileIOMode>(0xffu);
    }
    switch (option.upload_file_io_mode) {
        case DStorageUploadFileIOMode::HostStaged: return DStorageFileIOMode::HostStaged;
        case DStorageUploadFileIOMode::Native: return DStorageFileIOMode::Native;
        case DStorageUploadFileIOMode::Auto: return DStorageFileIOMode::Auto;
    }
    return static_cast<DStorageFileIOMode>(0xffu);
}

/// Whether `option` asks for host-staged (readback/positional) file I/O on the
/// selected direction.  Host-staged I/O is never hardware-direct, which is the
/// documented contradiction `require_hardware_direct_io` must not be combined
/// with.
[[nodiscard]] constexpr bool dstorage_requests_host_staged_io(
    const DStorageStreamOption &option) noexcept {
    return dstorage_selected_file_io_mode(option) == DStorageFileIOMode::HostStaged;
}

/// Self-consistency check of a stream option, independent of any backend.
///
/// Returns an empty view for a usable option and a short, static diagnostic
/// otherwise.  Only *contradictions inside the option itself* are detected
/// here; whether a backend can honour the requested mode is decided by the
/// capability check below and by the backend's own fail-closed check.
[[nodiscard]] constexpr luisa::string_view dstorage_stream_option_error(
    const DStorageStreamOption &option) noexcept {
    if (!dstorage_is_known_stream_type(option.type)) {
        return "unknown stream direction";
    }
    if (option.type == DStorageStreamType::Download) {
        if (option.download_file_io_mode != DStorageFileIOMode::Auto &&
            option.download_file_io_mode != DStorageFileIOMode::Native &&
            option.download_file_io_mode != DStorageFileIOMode::HostStaged) {
            return "unknown download file I/O mode";
        }
    } else {
        if (option.upload_file_io_mode != DStorageUploadFileIOMode::Auto &&
            option.upload_file_io_mode != DStorageUploadFileIOMode::Native &&
            option.upload_file_io_mode != DStorageUploadFileIOMode::HostStaged) {
            return "unknown upload file I/O mode";
        }
    }
    if (option.require_hardware_direct_io && dstorage_requests_host_staged_io(option)) {
        return "require_hardware_direct_io contradicts a host-staged file I/O mode";
    }
    return {};
}

/// Driver polling policy of a backend's native file I/O engine.
///
/// `Default` leaves the driver's own default untouched; `Disabled`/`Enabled`
/// only take effect on a backend whose native API actually exposes the knob.
enum class DStorageNativePollMode : uint8_t {
    Default = 0,
    Disabled = 1,
    Enabled = 2
};

/// Explicit configuration of the native file I/O engine (CUDA: cuFile).
///
/// Every field is a hint that a backend applies *before* it opens its native
/// driver state; a backend without a native engine records the values and
/// reports that no native route exists instead of pretending to apply them.  A
/// zero value means "leave the driver default", which is also what a backend
/// that cannot apply the field must keep.
struct DStorageNativeIOConfig {
    /// Upper bound of one direct I/O request in KiB (0 = driver default).
    size_t max_direct_io_size_kb{0u};
    /// Upper bound of the native engine's pinned memory budget in KiB (0 =
    /// driver default).
    size_t max_pinned_memory_size_kb{0u};
    /// Driver polling policy.
    DStorageNativePollMode poll_mode{DStorageNativePollMode::Default};
    /// Request size, in KiB, above which the driver may poll instead of
    /// interrupting (0 = driver default).
    size_t poll_threshold_size_kb{0u};
};

/// Process-wide configuration of the extension, applied through
/// `DStorageExt::configure()`.  A backend latches these values the first time a
/// native queue (DX) or a stream (VK/CUDA) is created; a later, *conflicting*
/// request is reported instead of silently taking effect.
struct DStorageConfig {
    size_t staging_buffer_size = DStorageStreamOption::default_staging_buffer_size;
    /// Opt into the spinning-disk profile (DX: disables BypassIO and forces the
    /// OS file cache).
    bool supports_hdd{false};
    /// Worker threads used by a backend-managed copy/IO engine: 0 = auto.
    uint32_t io_threads{0u};
    /// Do not use the GPU decompression path even when the backend can.
    bool disable_gpu_decompression{false};
    /// Native (cuFile) engine configuration.  Appended after every
    /// pre-existing field and defaulted, so existing aggregate initialisations
    /// keep their old meaning.
    DStorageNativeIOConfig native_io;
};

/// What the extension on the current device can actually do.  Every field is a
/// conservative report; a caller may probe once and size its work from it.
struct DStorageCapabilities {
    /// Bitmask of `DStorageCompression`: bit `i` means
    /// `supports_compression(static_cast<DStorageCompression>(i))`.  Bit 0
    /// (`None`, a plain copy) is always set.
    uint32_t supported_compressions{1u << 0};
    /// Staging buffer size the backend is actually using (0 = no staging).
    size_t effective_staging_buffer_size{0u};
    /// Largest *compressed* payload one request may carry (0 = unbounded /
    /// only limited by memory).
    size_t max_compressed_request_bytes{0u};
    /// Largest accepted `DStorageStreamOption::queue_capacity`
    /// (0 = unbounded / no native queue).
    size_t max_queue_capacity{0u};
    /// Required alignment of a file source offset (1 = no requirement).
    size_t file_offset_alignment{1u};
    /// Alignment of a pointer handed to `pin_memory()` that the backend can use
    /// without a staging copy.
    size_t host_memory_alignment{4096u};
    /// Preferred row pitch (bytes) of a texture source.  1 means "tightly
    /// packed is fine"; 256 is the D3D12 texture-data pitch alignment.
    size_t preferred_texture_row_pitch{256u};
    /// True when reads can bypass the OS file cache / go straight from the
    /// device to GPU memory (DX BypassIO, CUDA GPUDirect Storage, MTLIO).
    bool hardware_direct_io{false};
    /// True when the backend can decompress on the GPU.
    bool gpu_decompression{false};
    bool supports_sparse_texture{false};
    bool supports_multi_subresource{false};
    /// True when `DStorageExt::allocate_host_memory()` is backed by a real
    /// backend allocation (pinned, DMA-ready memory) instead of being
    /// unavailable.
    bool supports_host_allocation{false};
    /// True when the backend can create a `DStorageStreamType::Download`
    /// stream.  Appended after every pre-existing field and defaulted to
    /// `false`, i.e. an upload-only backend keeps failing closed; upload
    /// support itself is implied by the extension being present at all.  This
    /// is the field `DStorageExt::supports_stream_type()` consults, and that
    /// predicate guards `DStorageExt::create_stream()`, so a backend that
    /// implements downloads must report `true` here in the same change that
    /// gives it a download engine.
    bool supports_download{false};
    /// ---- appended in the download phase ---------------------------------
    // Every field below is appended after the pre-existing ones and defaults to
    // the conservative value (false / "no requirement").  The legacy fields
    // above stay upload-oriented: `hardware_direct_io`,
    // `effective_staging_buffer_size` and `file_offset_alignment` are *not*
    // reused as download values, and no new field is inferred from another.
    /// True when a `Download` stream can copy *sparse tiles* to a file/host
    /// destination.  Means "at least one advertised resource layout is
    /// supported"; per-resource shape/format/queue checks remain authoritative.
    bool supports_sparse_download{false};
    /// True when a download stream can write straight into backend-owned /
    /// pinned host memory (zero-copy), i.e. without a readback ring + memcpy.
    bool supports_zero_copy_host_download{false};
    /// True when a download stream accepts caller-owned external host ranges
    /// (`pin_memory()` / raw pointers) as destinations.
    bool supports_external_host_download{false};
    /// True when an upload stream can read files through a native file API
    /// (cuFile on CUDA) instead of the backend's default upload route.
    bool supports_native_file_upload{false};
    /// True when a download stream can write files through a native file API.
    bool supports_native_file_download{false};
    /// True when the *upload* direction can prove hardware-direct file reads
    /// (BypassIO/GDS).  The presence of a native API alone never proves it.
    bool upload_hardware_direct_io{false};
    /// True when the *download* direction can prove hardware-direct file writes.
    bool download_hardware_direct_io{false};
    /// True when `DStorageExt::register_buffer()` is backed by a real native
    /// registration (CUDA).
    bool supports_device_registration{false};
    /// True when a download stream can write a whole mip chain in one request.
    bool supports_multi_subresource_download{false};
    /// True when a texture download can be served by `VK_EXT_host_image_copy`
    /// (`DStorageTextureDownloadMode::HostImageCopy`).
    bool supports_host_image_copy{false};
    /// Download staging/readback budget the backend actually uses
    /// (0 = no staging / not reported).
    size_t download_staging_buffer_size{0u};
    /// Required alignment of an *upload* file offset (supersedes the legacy
    /// `file_offset_alignment` for the upload direction; 1 = no requirement).
    size_t upload_file_offset_alignment{1u};
    /// Required alignment of a download file offset / size / device offset
    /// (1 = no requirement).
    size_t download_file_offset_alignment{1u};
    size_t download_file_size_alignment{1u};
    size_t download_device_offset_alignment{1u};
    /// True when an *upload* stream can serve `DStorageUploadFileIOMode::
    /// HostStaged` (positional/staged host reads feeding the upload ring).
    ///
    /// Appended and defaulted to `false`, because a forced `HostStaged` request
    /// must never be silently served by another route: DX has no staged upload
    /// path at all and Metal/Metal4 have no upload ring either.  Vulkan's existing
    /// transfer/staging route is exactly the documented host-staged path, and
    /// CUDA's bounded positional-reader/H2D ring (`CUDADStorageUploadEngine`) is
    /// the staged upload route of that backend, so both report `true`.  A backend
    /// that implements the ring only lazily still reports `true`: the capability is
    /// about the route, not about staging memory an `Auto` stream has not pinned
    /// yet (CUDA creates the ring eagerly exactly when `HostStaged` is forced, and
    /// rejects the stream creation if it cannot).  `dstorage_stream_option_error(
    /// option, capabilities)` rejects a forced upload `HostStaged` on every backend
    /// that leaves this `false`.
    bool supports_upload_host_staged_io{false};
};

/// Full generic validation of a stream option against a capability report.
///
/// Returns an empty view when the option may be handed to a backend, otherwise a
/// short, static diagnostic.  Besides the self-consistency checks of
/// `dstorage_stream_option_error(option)` this enforces the documented "never
/// claim a capability the platform lacks" rules: a forced `Native` file mode or
/// `require_hardware_direct_io` on the selected direction is rejected unless the
/// backend reports the matching capability.  On top of that, a forced upload
/// `HostStaged` request needs `supports_upload_host_staged_io`: DX has no staged
/// upload path, so such a request must fail closed instead of being served by the
/// backend's normal (native/mmap) route.  Upload `Auto` needs no generic
/// capability.  Download `HostStaged` and the download geometry fields select a
/// documented staging path that every download-capable backend must provide.
/// A backend still repeats its own checks at dispatch, because validation is
/// optional.
[[nodiscard]] constexpr luisa::string_view dstorage_stream_option_error(
    const DStorageStreamOption &option, const DStorageCapabilities &caps) noexcept {
    if (auto self = dstorage_stream_option_error(option); !self.empty()) {
        return self;
    }
    if (option.type == DStorageStreamType::Download) {
        if (option.download_file_io_mode == DStorageFileIOMode::Native &&
            !caps.supports_native_file_download) {
            return "download Native file I/O requires "
                   "DStorageCapabilities::supports_native_file_download";
        }
        if (option.require_hardware_direct_io && !caps.download_hardware_direct_io) {
            return "require_hardware_direct_io on a download stream requires "
                   "DStorageCapabilities::download_hardware_direct_io";
        }
    } else {
        if (option.upload_file_io_mode == DStorageUploadFileIOMode::Native &&
            !caps.supports_native_file_upload) {
            return "upload Native file I/O requires "
                   "DStorageCapabilities::supports_native_file_upload";
        }
        if (option.upload_file_io_mode == DStorageUploadFileIOMode::HostStaged &&
            !caps.supports_upload_host_staged_io) {
            return "upload HostStaged file I/O requires "
                   "DStorageCapabilities::supports_upload_host_staged_io";
        }
        if (option.require_hardware_direct_io && !caps.upload_hardware_direct_io) {
            return "require_hardware_direct_io on an upload stream requires "
                   "DStorageCapabilities::upload_hardware_direct_io";
        }
    }
    return {};
}

/// Access a `DStorageFile` was opened with.  Read access requires `ReadOnly` /
/// `ReadWrite`; write and growth require `WriteOnly` / `ReadWrite`.
enum class DStorageFileAccess : uint8_t {
    ReadOnly = 0,
    WriteOnly = 1,
    ReadWrite = 2
};

[[nodiscard]] constexpr luisa::string_view dstorage_file_access_name(
    DStorageFileAccess access) noexcept {
    switch (access) {
        case DStorageFileAccess::ReadOnly: return "ReadOnly";
        case DStorageFileAccess::WriteOnly: return "WriteOnly";
        case DStorageFileAccess::ReadWrite: return "ReadWrite";
    }
    return "Unknown";
}

/// Whether `access` permits reading (a source / upload role).
[[nodiscard]] constexpr bool dstorage_file_access_readable(
    DStorageFileAccess access) noexcept {
    return access == DStorageFileAccess::ReadOnly ||
           access == DStorageFileAccess::ReadWrite;
}

/// Whether `access` permits writing and growth (a destination / download role).
[[nodiscard]] constexpr bool dstorage_file_access_writable(
    DStorageFileAccess access) noexcept {
    return access == DStorageFileAccess::WriteOnly ||
           access == DStorageFileAccess::ReadWrite;
}

/// Whether a backend-granted `access` covers everything a caller `requested`.
///
/// A grant that is wider than the request (e.g. `ReadWrite` for a `ReadOnly`
/// open) is legal and is what the handle then reports; a grant that is narrower
/// (e.g. `ReadOnly` for a `ReadWrite` request) is not, and the frontend rejects
/// it instead of widening or mislabeling it.
[[nodiscard]] constexpr bool dstorage_file_access_covers(
    DStorageFileAccess granted, DStorageFileAccess requested) noexcept {
    return (!dstorage_file_access_readable(requested) ||
            dstorage_file_access_readable(granted)) &&
           (!dstorage_file_access_writable(requested) ||
            dstorage_file_access_writable(granted));
}

/// Role of a `DStorageHostMemory` / `pin_memory()` range.  `Upload` and
/// `Bidirectional` may be a `MemorySource`; `Download`-only memory may not, and
/// only `Download` / `Bidirectional` are CPU-readable download destinations.
enum class DStorageHostMemoryUsage : uint8_t {
    Upload = 0,
    Download = 1,
    Bidirectional = 2
};

[[nodiscard]] constexpr luisa::string_view dstorage_host_memory_usage_name(
    DStorageHostMemoryUsage usage) noexcept {
    switch (usage) {
        case DStorageHostMemoryUsage::Upload: return "Upload";
        case DStorageHostMemoryUsage::Download: return "Download";
        case DStorageHostMemoryUsage::Bidirectional: return "Bidirectional";
    }
    return "Unknown";
}

/// Whether a range of `usage` may be handed to a read command as a source.
[[nodiscard]] constexpr bool dstorage_host_memory_is_upload_source(
    DStorageHostMemoryUsage usage) noexcept {
    return usage == DStorageHostMemoryUsage::Upload ||
           usage == DStorageHostMemoryUsage::Bidirectional;
}

/// Access a host range of `usage` carries as a `DStorageFileView`: `Upload` is
/// read-only, `Download` write-only and `Bidirectional` read-write.
[[nodiscard]] constexpr DStorageFileAccess dstorage_host_memory_access(
    DStorageHostMemoryUsage usage) noexcept {
    switch (usage) {
        case DStorageHostMemoryUsage::Upload: return DStorageFileAccess::ReadOnly;
        case DStorageHostMemoryUsage::Download: return DStorageFileAccess::WriteOnly;
        case DStorageHostMemoryUsage::Bidirectional: return DStorageFileAccess::ReadWrite;
    }
    return DStorageFileAccess::ReadOnly;
}

/// Whether a range of `usage` is a CPU-readable download destination.
[[nodiscard]] constexpr bool dstorage_host_memory_is_cpu_readable(
    DStorageHostMemoryUsage usage) noexcept {
    return usage == DStorageHostMemoryUsage::Download ||
           usage == DStorageHostMemoryUsage::Bidirectional;
}

/// Options of `DStorageExt::allocate_host_memory()`.
struct DStorageHostMemoryOption {
    /// Allocate write-combined memory: the CPU writes it without reading back
    /// (fastest for "fill once, DMA once"), but CPU reads are very slow.
    bool write_combined{false};
    /// The host never reads the memory after the GPU did (allows the backend to
    /// pick a write-only mapping).
    bool gpu_read_only{true};
    /// Intended role of the range.  Appended after the pre-existing upload hints
    /// and defaulted to `Upload`, so `DStorageHostMemoryOption{}` and every
    /// legacy brace list keep their old "fill once, DMA once" meaning.
    DStorageHostMemoryUsage usage{DStorageHostMemoryUsage::Upload};
};

/// Options of `DStorageExt::open_file(path, option)`.
///
/// The legacy one-argument `open_file(path)` stays read-only and keeps rejecting
/// an empty file; this overload describes *access*, and the separate
/// `create_file()` entry point exists for truncation/creation.
struct DStorageFileOpenOption {
    /// Tell the OS the file is read sequentially (`FILE_FLAG_SEQUENTIAL_SCAN` /
    /// `POSIX_FADV_SEQUENTIAL`).
    bool sequential_access{true};
    /// Ask for uncached I/O (Direct I/O / GDS hint).  A backend may ignore it.
    bool bypass_os_cache{false};
    /// Allow mapping/pinning the whole file.  `false` (the default) lets a
    /// backend fall back to chunked streaming for a large file instead of
    /// exhausting the address space or the pinned-memory budget.
    bool allow_full_mmap{false};
    /// Requested access.  Appended after every pre-existing field and defaulted
    /// to `ReadOnly`, so existing brace lists keep their read-only meaning.  A
    /// backend that cannot honour a non-read-only value must reject the open
    /// (returning an invalid `DStorageFile`) instead of silently downgrading it,
    /// and must not forward it to the legacy read-only entry point.
    DStorageFileAccess access{DStorageFileAccess::ReadOnly};
    /// Physical reservation/allocation hint used to amortize metadata work of
    /// growth; 0 selects the backend default.  It never makes uncommitted bytes
    /// readable, changes a view's bounds, or licenses writes beyond the request.
    size_t growth_quantum_bytes{0u};
};

/// Options of `DStorageExt::create_file()`.
struct DStorageFileCreateOption {
    bool sequential_access{true};
    bool bypass_os_cache{false};
    /// Request physical initial allocation of `initial_size_bytes`
    /// (POSIX `posix_fallocate`, Windows allocation-info/zero-fill fallbacks;
    /// the privileged `SetFileValidData` is not required).
    bool preallocate{false};
    /// Physical reservation/allocation hint for later growth; 0 = backend
    /// default.  Not a logical size.
    size_t growth_quantum_bytes{0u};
};

// ---------------------------------------------------------------------------
// Asynchronous error reporting & flow control
// ---------------------------------------------------------------------------

/// Classified failure of a direct-storage request, as delivered through
/// `DStorageExt::set_error_callback()` / `DStorageExt::poll_last_error()`.
///
/// A backend maps its own error domain onto this enumeration (DX translates
/// the `DSTORAGE_ERROR_RECORD` HRESULT, VK/CUDA classify the `errno` /
/// `CUresult` / nvCOMP status of the failing read or decoder).
enum class DStorageErrorCode : uint32_t {
    Ok = 0u,
    FileNotFound,
    OutOfRange,
    IoError,
    DecompressionError,
    QueueOverflow,
    Cancelled,
    Unsupported,
    DeviceError,
};

/// One asynchronous direct-storage error.
///
/// `failure_count` is the number of requests the backend observed failing
/// while the record was accumulating (it is 1 for a single reported read and
/// the native queue's `FailureCount` when the error came from a DirectStorage
/// error record).  `cancellation_tag` is the `DStorageReadCommand` /
/// `DStorageReadBatchCommand` tag of the failed request (0 when unknown or
/// untagged), so a caller can correlate the failure with the submission it
/// came from.  `native_error_code` holds the backend-specific code (HRESULT,
/// `errno`, `CUresult`, nvCOMP status, ...) for diagnostics.
struct DStorageErrorRecord {
    DStorageErrorCode code{DStorageErrorCode::Ok};
    uint32_t failure_count{0u};
    int64_t native_error_code{0};
    uint64_t cancellation_tag{0u};
    luisa::string message;
    [[nodiscard]] explicit operator bool() const noexcept {
        return code != DStorageErrorCode::Ok;
    }
};

/// Receives every asynchronous direct-storage error of one stream.
///
/// The callback may be invoked from a backend worker thread (DX reports
/// failures from its callback thread), so implementations must be thread-safe
/// and must not call back into `Stream::synchronize()` on the same stream.
/// Installing a callback is what makes recoverable I/O / decompression /
/// cancellation failures *non-fatal*: without one, a backend keeps the
/// historical fail-loud `LUISA_ERROR` behaviour.
using DStorageErrorCallback = luisa::move_only_function<void(const DStorageErrorRecord &)>;

/// Backlog of one direct-storage stream.
///
/// `available_slots` is `0xffffffffu` for a backend without a native queue
/// (the host-staged VK/CUDA paths): they never reject a request, so the depth
/// is unbounded.  `pending_bytes` is the number of bytes submitted but not yet
/// retired (an approximation on backends that cannot observe the native queue
/// depth, see the per-backend implementation).
struct DStorageQueueStatus {
    uint32_t pending_requests{0u};
    uint32_t available_slots{0xffffffffu};// 0xffffffffu == unbounded
    uint64_t pending_bytes{0u};
};

/// Diagnostic scheduling mode of one direct-storage stream.  This reports an
/// experiment selected through a backend diagnostic control; it never changes
/// the public stream option or turns a serial diagnostic into an Auto policy.
enum class DStorageStreamSchedule : uint8_t {
    NotReported = 0,
    Pipelined = 1,
    Serial = 2,
};

/// Timing evidence available for backend-internal DStorage traces.  Host marker
/// and fence observations are deliberately distinct from real GPU timestamps:
/// fence-only evidence cannot claim an exact active-union of GPU and host work.
enum class DStorageTimestampSource : uint8_t {
    NotReported = 0,
    HostMarker = 1,
    Fence = 2,
    Event = 3,
    GpuTimestamp = 4,
};

/// Stable bit indices of `DStorageStreamInfo::counter_validity_mask`.  Keep these
/// values synchronized with the counter block below; the mask is what separates
/// a measured zero from an unimplemented counter.
enum class DStorageCounterField : uint8_t {
    Commands = 0,
    Descriptors = 1,
    CoalescedCopies = 2,
    CopySubmissions = 3,
    IoSubmissions = 4,
    IoWrites = 5,
    CommandBuffers = 6,
    Fences = 7,
    Events = 8,
    Callbacks = 9,
    SlotAcquires = 10,
    SlotWaits = 11,
    SlotWaitMicroseconds = 12,
    SlotReuses = 13,
    GpuReadyRequests = 14,
    GpuReadyBytes = 15,
    HostRetiredRequests = 16,
    HostRetiredBytes = 17,
    AllocationOperations = 18,
    RegistrationOperations = 19,
    StagedFallbacks = 20,
    DirectIoFailures = 21,
    D2hCopies = 22,
    D2hBytes = 23,
    HostMemcpyBytes = 24,
    RepitchBytes = 25,
    ZeroFillBytes = 26,
    BytesRead = 27,
    BytesWritten = 28,
    ShortWrites = 29,
    TextureStagingAllocations = 30,
    SparseTileCopies = 31,
    MetadataOperations = 32,
    PreallocationOperations = 33,
    AppendReservations = 34,
    CommitStalls = 35,
    FlushOperations = 36,
    FlushMicroseconds = 37,
    DelayInjections = 38,
    InjectedDelayMicroseconds = 39,
    PeakReadbackBytes = 40,
    PeakPinnedBytes = 41,
    PeakDeviceStagingBytes = 42,
    PeakOperationDepth = 43,
    PeakWorkerQueueDepth = 44,
    LockWaitMicroseconds = 45,
    LockHoldMicroseconds = 46,
    PollOperations = 47,
    SpinOperations = 48,
    BlockOperations = 49,
};

[[nodiscard]] constexpr uint64_t dstorage_counter_bit(
    DStorageCounterField field) noexcept {
    return 1ull << static_cast<uint8_t>(field);
}

/// Cumulative, monotonic diagnostics of one direct-storage stream.
///
/// Every field is appended to the reporting contract as a plain integer so the
/// existing by-value query and its validation-layer forward need no new virtual.
/// Zero means either "no activity yet" or "not reported";
/// `DStorageStreamInfo::counters_reported` distinguishes those cases.  Backends
/// update their private storage atomically (or with an equivalent short,
/// measurement-safe protocol) and return a snapshot.  Durations use microseconds
/// and all byte counts include only the named stage, never a harmonic estimate.
struct DStorageStreamCounters {
    uint64_t commands{0u};
    uint64_t descriptors{0u};
    uint64_t coalesced_copies{0u};
    uint64_t copy_submissions{0u};
    uint64_t io_submissions{0u};
    uint64_t io_writes{0u};
    uint64_t command_buffers{0u};
    uint64_t fences{0u};
    uint64_t events{0u};
    uint64_t callbacks{0u};

    uint64_t slot_acquires{0u};
    uint64_t slot_waits{0u};
    uint64_t slot_wait_microseconds{0u};
    uint64_t slot_reuses{0u};
    uint64_t gpu_ready_requests{0u};
    uint64_t gpu_ready_bytes{0u};
    uint64_t host_retired_requests{0u};
    uint64_t host_retired_bytes{0u};

    uint64_t allocation_operations{0u};
    uint64_t registration_operations{0u};
    uint64_t staged_fallbacks{0u};
    uint64_t direct_io_failures{0u};

    uint64_t d2h_copies{0u};
    uint64_t d2h_bytes{0u};
    uint64_t host_memcpy_bytes{0u};
    uint64_t repitch_bytes{0u};
    uint64_t zero_fill_bytes{0u};
    uint64_t bytes_read{0u};
    uint64_t bytes_written{0u};
    uint64_t short_writes{0u};
    uint64_t texture_staging_allocations{0u};
    uint64_t sparse_tile_copies{0u};

    uint64_t metadata_operations{0u};
    uint64_t preallocation_operations{0u};
    uint64_t append_reservations{0u};
    uint64_t commit_stalls{0u};
    uint64_t flush_operations{0u};
    uint64_t flush_microseconds{0u};

    uint64_t delay_injections{0u};
    uint64_t injected_delay_microseconds{0u};

    uint64_t peak_readback_bytes{0u};
    uint64_t peak_pinned_bytes{0u};
    uint64_t peak_device_staging_bytes{0u};
    uint64_t peak_operation_depth{0u};
    uint64_t peak_worker_queue_depth{0u};

    uint64_t lock_wait_microseconds{0u};
    uint64_t lock_hold_microseconds{0u};
    uint64_t poll_operations{0u};
    uint64_t spin_operations{0u};
    uint64_t block_operations{0u};
};

/// Route a single stream actually took, reported by
/// `DStorageExt::query_stream_info()`.
///
/// `available_slots` of `DStorageQueueStatus` keeps its own contract: it reports
/// native upload capacity on an upload stream, free readback/I/O credits on a
/// staged download stream, and native/logical capacity on CUDA native writes.
struct DStorageStreamInfo {
    /// Direction of the stream.  `Upload` is the conservative default, matching
    /// `DStorageStreamOption::type`; a backend that does not override
    /// `query_stream_info_handle()` leaves every other field zero, which is how
    /// a caller tells "not reported" from a real value.
    DStorageStreamType type{DStorageStreamType::Upload};
    /// True when the stream has a registered native upload source/stream
    /// (CUDA cuFile handle) of its own.
    bool native_upload_stream_registered{false};
    /// True when the stream has a registered native download stream of its own.
    /// Never inferred from `native_upload_stream_registered`: the two
    /// directions register independently even for the same file.
    bool native_download_stream_registered{false};
    size_t effective_download_staging_buffer_size{0u};
    uint32_t effective_download_queue_capacity{0u};
    size_t effective_download_chunk_size{0u};
    uint32_t effective_download_ring_slots{0u};
    /// Worker threads this stream's IO engine actually uses (0 = not reported /
    /// worker-free path).  Never silently overrides the process-wide
    /// `DStorageConfig::io_threads` budget.
    uint32_t effective_io_threads{0u};
    /// Bytes of the *upload* staging ring this stream actually allocated
    /// (`0` when the backend has no upload ring - i.e. on a download stream,
    /// whose readback ring is reported through
    /// `effective_download_staging_buffer_size` - or does not report it, and also
    /// while a backend that creates its upload ring lazily has not created it
    /// yet: CUDA only pins staging for an `Auto` stream once a positional
    /// (streaming) read needs it, and eagerly for a forced `HostStaged` stream).
    /// This is the geometry a `DStorageConfig::staging_buffer_size` /
    /// `DStorageStreamOption::staging_buffer_size` resolves to, i.e. the value a
    /// caller can compare against its request.
    size_t effective_staging_buffer_size{0u};

    /// ---- appended in the performance phase -------------------------------
    bool counters_reported{false};
    DStorageStreamSchedule schedule{DStorageStreamSchedule::NotReported};
    DStorageTimestampSource timestamp_source{DStorageTimestampSource::NotReported};
    /// Nonzero only for a real GPU timestamp source on the selected queue.
    uint32_t timestamp_valid_bits{0u};
    DStorageStreamCounters counters{};
    /// Bitset of `DStorageCounterField`.  A counter-based acceptance gate must
    /// test its required bit before interpreting a zero as an actual measurement.
    uint64_t counter_validity_mask{0u};
};

[[nodiscard]] constexpr bool dstorage_counter_is_reported(
    const DStorageStreamInfo &info, DStorageCounterField field) noexcept {
    return info.counters_reported &&
           (info.counter_validity_mask & dstorage_counter_bit(field)) != 0u;
}

/// Route and access state of one `DStorageFile`, reported by
/// `DStorageExt::query_file_info()`.
///
/// `access`, the two sizes and `growth_failed` come from the file's shared
/// control block, so every wrapper copy of one handle reports the same values
/// and growth is visible to all of them.  The remaining fields are backend
/// reports and keep their conservative defaults when the backend does not
/// implement `query_file_info_handle()`.
struct DStorageFileInfo {
    DStorageFileAccess access{DStorageFileAccess::ReadOnly};
    /// Committed logical size, i.e. what `DStorageFile::size_bytes()` returns and
    /// what a new view may address.
    size_t committed_logical_size{0u};
    /// Reservation frontier for diagnostics.  Reserved bytes are *not* readable
    /// through new views until they commit.
    size_t reserved_size{0u};
    /// True when a growth/append operation of this handle failed; further growth
    /// on the handle is rejected until it is closed/recreated.
    bool growth_failed{false};
    /// Effective public upload I/O mode of this handle.  `Auto` means the backend
    /// selected its default/automatic route; it does not identify a concrete
    /// native, mmap, or DirectStorage implementation.  `HostStaged` reports the
    /// positional/host-staged path, and `Native` reports a proven native file-read
    /// route.  `hardware_direct_upload`, capability reports, and
    /// `query_stream_info()` expose separate properties that are not inferred from
    /// this field.  The default is `Auto` when no more specific route is reported.
    DStorageUploadFileIOMode selected_upload_mode{DStorageUploadFileIOMode::Auto};
    /// File I/O mode actually selected for the download direction.
    DStorageFileIOMode selected_download_mode{DStorageFileIOMode::Auto};
    bool hardware_direct_upload{false};
    bool hardware_direct_download{false};
    bool physical_preallocation_completed{false};
    /// True when `Auto` had to avoid a whole-file mapping because an
    /// unbuffered native writer of the same OS file could be alive.
    bool route_limited_by_mapping_coherence{false};
    size_t upload_file_offset_alignment{1u};
    size_t download_file_offset_alignment{1u};
    size_t download_file_size_alignment{1u};
};


/// Portable fallback `DStorageCompressor`: forwards to
/// `DStorageExt::compress()` (which every backend implements) and copies the
/// result into the caller's buffer.
///
/// It is correct everywhere but allocates a temporary `luisa::vector` per call,
/// so every backend that has a native zero-allocation codec (DX:
/// `IDStorageCompressionCodec`; VK: the shared CPU GDeflate codec; CUDA: the
/// nvCOMP/CUDA compressor) overrides `create_compressor()`.
class DefaultDStorageCompressor final : public DStorageCompressor {

private:
    DStorageExt *_ext;
    DStorageCompression _algorithm;
    DStorageCompressionQuality _quality;

public:
    DefaultDStorageCompressor(DStorageExt *ext,
                              DStorageCompression algorithm,
                              DStorageCompressionQuality quality) noexcept
        : _ext{ext}, _algorithm{algorithm}, _quality{quality} {}

    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override {
        return input_size_bytes + (input_size_bytes >> 3u) + 65536u;
    }

    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override;
};

/// Direct storage extension.
///
/// Handle contracts
///   * `DStorageReadCommand::FileSource::handle` is the handle returned by
///     `open_file()` (i.e. `DStorageFile::handle()`).
///   * `DStorageReadCommand::MemorySource::handle` is the handle returned by
///     `pin_memory()` (i.e. a `DStorageFile` created from `pin_host_memory`).
///     The concrete value is **opaque and backend-private**: DX and the VK
///     fallback use the raw host pointer as the handle, while CUDA/Metal use a
///     pointer to an internal object.  Callers must only ever pass the value
///     back through the DStorage API.
///
/// Lifetime
///   A `DStorageReadCommand` carries only the opaque handle, and the backend
///   dereferences the underlying object while the transfer is in flight.
///   Backends therefore *retain* every object a request references and release
///   it once the GPU (or the host copy engine) has finished reading it:
///
///   * `DStorageFile` returned by `open_file()` and `DStorageHostMemory`
///     returned by `allocate_host_memory()` are safe to destroy immediately
///     after the dispatch, i.e. **before** `synchronize()` - the transfer still
///     completes with byte-exact contents.  On Windows the OS file handle stays
///     open a little longer than the `DStorageFile`, so call `synchronize()`
///     before deleting the file from disk (a file that is still open cannot be
///     removed on Windows).
///   * `pin_memory(external_ptr, size)` is different: the *caller* owns
///     `external_ptr`.  Unpinning safely defers the driver unregistration, but
///     the backing memory itself must stay alive and unmodified until the
///     transfers that read it have completed (or use
///     `allocate_host_memory()` for a fire-and-forget lifetime).
///
///   `DStorageFileView` is non-owning and lightweight: a view may be destroyed
///   as soon as the command has been constructed.
class DStorageExt : public DeviceExtension {

public:
    static constexpr luisa::string_view name = "DStorageExt";
    using Compression = DStorageCompression;
    using CompressionQuality = DStorageCompressionQuality;
    static constexpr size_t default_staging_buffer_size =
        DStorageStreamOption::default_staging_buffer_size;

protected:
    friend class DStorageFile;
    friend class DStorageHostMemory;
    friend class lc::validation::DStorageExtImpl;
    /// Releases the native registration from the wrapper's shared control block,
    /// which is the only owner allowed to deregister.
    template<typename T>
    friend class detail::DStorageBufferRegistrationControl;
    struct FileCreationInfo : public ResourceCreationInfo {
        /// Committed logical size of the opened/created file.  A backend may
        /// report a zero-length *writable* file (see `create_file()`); an empty
        /// file is only invalid for the legacy read-only `open_file(path)`
        /// overload, whose backends keep rejecting it.
        size_t size_bytes;
        /// Access the backend actually granted.  Defaulted to `ReadOnly`, so a
        /// backend that only implements read-only opening needs no further
        /// change; `valid()` stays handle-based and never depends on the size or
        /// on the access.
        ///
        /// This value is authoritative: `DStorageExt::open_file(path, option)`
        /// rejects (and closes) a handle whose grant does not cover the requested
        /// access, and `create_file()` rejects a grant that is not writable
        /// instead of widening it.  The shared `DStorageFileControl` records the
        /// granted value, not the requested one.
        DStorageFileAccess access{DStorageFileAccess::ReadOnly};
        /// @brief Native handle of the file, and what a caller may do with it.
        ///
        /// `native_handle` is backend-specific and purely informational for most
        /// backends (CUDA a `CUfileHandle_t`, Vulkan the opened object, ...).
        /// **DirectX**: the handle of a *writable* (created / `ReadWrite`) file is a
        /// `FILE_FLAG_OVERLAPPED` `HANDLE` that the backend already *associated with
        /// its own I/O completion port* in order to serve asynchronous download
        /// writes.  A caller must therefore never issue its own **overlapped** I/O on
          /// that handle: the completion packet would be delivered to the download
          /// engine's workers and reinterpreted as one of its own records. Metadata
          /// queries such as `GetFileSizeEx` remain valid; use the DStorage API for
          /// all file I/O rather than issuing I/O directly on this native handle.
        [[nodiscard]] static auto make_invalid() noexcept {
            return FileCreationInfo{ResourceCreationInfo::make_invalid(), 0u};
        }
    };
    struct PinnedMemoryInfo : public ResourceCreationInfo {
        size_t size_bytes;
        [[nodiscard]] static auto make_invalid() noexcept {
            return PinnedMemoryInfo{ResourceCreationInfo::make_invalid(), 0u};
        }
    };
    /// A backend-allocated host range.  `host_ptr` is the CPU address the
    /// caller writes, `handle`/`native_handle` are what a memory-sourced
    /// `DStorageReadCommand` has to carry (the backend decides).
    struct HostMemoryInfo : public ResourceCreationInfo {
        void *host_ptr{nullptr};
        size_t size_bytes{0u};
        [[nodiscard]] static auto make_invalid() noexcept {
            return HostMemoryInfo{ResourceCreationInfo::make_invalid(), nullptr, 0u};
        }
    };

protected:
    ~DStorageExt() noexcept = default;
    [[nodiscard]] virtual DeviceInterface *device() const noexcept = 0;
    [[nodiscard]] virtual ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept = 0;
    [[nodiscard]] virtual FileCreationInfo open_file_handle(luisa::string_view path) noexcept = 0;
    /// Shared fail-closed gate for an option-aware open.
    ///
    /// A backend whose option-aware entry point is a thin forward to the legacy
    /// read-only opener calls this instead of calling `open_file_handle(path)`
    /// directly, so a writable request is never silently served as a read-only
    /// handle: anything but `ReadOnly` is rejected with a diagnostic.
    [[nodiscard]] FileCreationInfo open_file_handle_read_only_forward(
        luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
        if (option.access != DStorageFileAccess::ReadOnly) {
            LUISA_WARNING_WITH_LOCATION(
                "open_file('{}') requested {} access, but this backend only opens "
                "files read-only; the open is rejected instead of being downgraded.",
                path, dstorage_file_access_name(option.access));
            return FileCreationInfo::make_invalid();
        }
        if (option.access == DStorageFileAccess::ReadOnly &&
            option.growth_quantum_bytes != 0u) {
            LUISA_VERBOSE(
                "open_file('{}'): growth_quantum_bytes is ignored for a "
                "read-only file (nothing can grow it).",
                path);
        }
        return open_file_handle(path);
    }
    /// Option-aware open.  The default only forwards `ReadOnly` requests to the
    /// legacy entry point; a writable request is rejected with a diagnostic
    /// because the legacy overload cannot open one (see
    /// `open_file_handle_read_only_forward()`).
    [[nodiscard]] virtual FileCreationInfo open_file_handle(
        luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
        return open_file_handle_read_only_forward(path, option);
    }
    /// Create or truncate `path` to exactly `initial_size_bytes` bytes.
    ///
    /// The conservative default reports "unsupported" with a diagnostic: a
    /// backend must implement real creation semantics before it may answer with
    /// a handle, so this never pretends that a writable file exists.  A
    /// zero-length file is a valid creation request; the backend decides whether
    /// it can represent it.
    [[nodiscard]] virtual FileCreationInfo create_file_handle(
        luisa::string_view path, size_t initial_size_bytes,
        const DStorageFileCreateOption &option) noexcept {
        (void)option;
        LUISA_WARNING_WITH_LOCATION(
            "create_file('{}', {}) is not implemented by this backend; no file was "
            "created.",
            path, initial_size_bytes);
        return FileCreationInfo::make_invalid();
    }
    virtual void close_file_handle(uint64_t handle) noexcept = 0;
    /// Legacy pin entry point.  Still pure virtual, so every existing backend
    /// keeps implementing exactly what it always did; treat the range as
    /// upload-only (`DStorageHostMemoryUsage::Upload`).
    [[nodiscard]] virtual PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept = 0;
    /// Usage/access-aware pin entry point.
    ///
    /// `DStorageExt::pin_memory(void *, size)` passes `Bidirectional` (a mutable
    /// range may be a download destination) and the `const void *` overload
    /// passes `Upload` (upload-only).  The default forwards to the legacy entry
    /// point, so a backend does not have to implement a new pure virtual just to
    /// keep compiling; it only overrides this when it can pin differently per
    /// usage.  Validation records the argument, which is what keeps a mutable pin
    /// a download destination and a const pin upload-only behind the layer.
    [[nodiscard]] virtual PinnedMemoryInfo pin_host_memory(
        void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
        (void)usage;
        return pin_host_memory(ptr, size_bytes);
    }
    virtual void unpin_host_memory(uint64_t handle) noexcept = 0;
    /// Allocate host memory the backend itself can DMA from without a staging
    /// copy.  The default is "unsupported" (`supports_host_allocation` stays
    /// false in `query_capabilities()`): returning an unpinned pointer while
    /// `free_host_memory_handle()` is not implemented would leak the
    /// allocation, so a backend that can do better overrides both together.
    [[nodiscard]] virtual HostMemoryInfo allocate_host_memory_handle(
        size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
        (void)size_bytes;
        (void)option;
        return HostMemoryInfo::make_invalid();
    }
    /// Releases a handle returned by `allocate_host_memory_handle()`.
    virtual void free_host_memory_handle(uint64_t handle) noexcept { (void)handle; }

    // ---- per-stream asynchronous error reporting & flow control -----------
    // `Stream` is only forward-declared here, so these take the stream's opaque
    // handle; the public `Stream &` overloads below forward to them.  Every one
    // of them has an inline neutral default, so a backend that does not
    // implement the feature (Metal) keeps compiling and keeps its current
    // behaviour.
    /// Install (or clear, with `nullptr`) the callback that receives every
    /// asynchronous error of `stream_handle`.
    virtual void set_stream_error_callback(uint64_t stream_handle,
                                           DStorageErrorCallback callback) noexcept {
        (void)stream_handle;
        (void)callback;
    }
    /// Pop and clear the last asynchronous error of `stream_handle`, after
    /// polling the native queue's error status.
    [[nodiscard]] virtual DStorageErrorRecord poll_stream_last_error(
        uint64_t stream_handle) noexcept {
        (void)stream_handle;
        return {};
    }
    /// Best-effort cancellation of the requests of `stream_handle` whose
    /// cancellation tag matches `(tag & mask) == value`.  Requests that already
    /// completed (or were already submitted to the native queue and finished)
    /// are unaffected, exactly like `IDStorageQueue::CancelRequestsWithTag`.
    virtual void cancel_stream_requests(uint64_t stream_handle,
                                        uint64_t mask, uint64_t value) noexcept {
        (void)stream_handle;
        (void)mask;
        (void)value;
    }
    /// Backlog of `stream_handle`.  The neutral default reports an empty,
    /// unbounded queue.
    [[nodiscard]] virtual DStorageQueueStatus query_stream_queue_status(
        uint64_t stream_handle) const noexcept {
        (void)stream_handle;
        return {};
    }
    /// Route this stream actually took.  The conservative default reports an
    /// empty upload-typed record (`type == Upload`, every effective value 0),
    /// i.e. "not reported"; a backend that implements a download engine overrides
    /// it so a caller can see the selected route instead of guessing it from the
    /// option.
    [[nodiscard]] virtual DStorageStreamInfo query_stream_info_handle(
        uint64_t stream_handle) const noexcept {
        (void)stream_handle;
        return {};
    }
    /// Route and native state of one file handle.  The conservative default is
    /// "not reported"; `DStorageExt::query_file_info()` overlays the frontend's
    /// authoritative access/committed/reserved/growth state on top, so a caller
    /// gets those values on every backend.
    [[nodiscard]] virtual DStorageFileInfo query_file_info_handle(
        uint64_t file_handle) const noexcept {
        (void)file_handle;
        return {};
    }
    /// Register `size_bytes` bytes of `buffer_handle` for native file I/O
    /// (CUDA: `cuFileBufRegister`) and return the registration handle.
    ///
    /// The conservative default returns an invalid `ResourceCreationInfo` and
    /// reports `supports_device_registration == false`, so
    /// `DStorageExt::register_buffer()` fails closed on every backend that
    /// cannot really register.  Registration happens once per wrapper, never per
    /// request, and must not disturb a legacy upload mapping of the same file or
    /// buffer: the two directions register independently.
    [[nodiscard]] virtual ResourceCreationInfo register_buffer_handle(
        uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
        (void)buffer_handle;
        (void)size_bytes;
        (void)type;
        return ResourceCreationInfo::make_invalid();
    }
    /// Release a handle returned by `register_buffer_handle()`.  Called exactly
    /// once per successful registration, from the registration wrapper's control
    /// block, so it must tolerate being deferred until the last in-flight
    /// operation retires.
    virtual void unregister_buffer_handle(uint64_t registration_handle) noexcept {
        (void)registration_handle;
    }


public:
    /// Apply a process-wide configuration.  Must be called before the first
    /// stream/file is created to have any effect; a backend that already
    /// latched a conflicting value reports it and returns false.  The default
    /// accepts everything (a backend without global state has nothing to latch).
    [[nodiscard]] virtual bool configure(const DStorageConfig &config) noexcept {
        (void)config;
        return true;
    }
    /// Report what this device's extension can do.  The default derives the
    /// compression bitmask from `supports_compression()` and leaves every
    /// storage-specific field at its conservative value, so a backend that does
    /// not override it inherits a correct (if minimal) answer.  Defined inline
    /// here rather than in `dstorage_ext.hpp` so that *every* backend TU gets
    /// the definition of this virtual function (a backend that neither overrides
    /// nor includes the hpp would otherwise reference an undefined symbol from
    /// its vtable).
    [[nodiscard]] virtual DStorageCapabilities query_capabilities() const noexcept {
        constexpr DStorageCompression all_compressions[] = {
            DStorageCompression::None,
            DStorageCompression::GDeflate,
            DStorageCompression::Cascaded,
            DStorageCompression::LZ4,
            DStorageCompression::Snappy,
            DStorageCompression::Bitcomp,
            DStorageCompression::ANS,
            DStorageCompression::LZFSE,
            DStorageCompression::LZMA,
            DStorageCompression::LZBitmap,
        };
        DStorageCapabilities caps{};
        uint32_t mask = 0u;
        for (auto i = 0u; i < static_cast<uint32_t>(sizeof(all_compressions) /
                                                    sizeof(all_compressions[0]));
             i++) {
            if (supports_compression(all_compressions[i])) { mask |= 1u << i; }
        }
        caps.supported_compressions = mask;
        return caps;
    }

    /// Whether a stream of `type` can be created on this backend.
    ///
    /// Upload is always supported (this extension exists to move bytes into the
    /// device); Download requires the backend to report
    /// `DStorageCapabilities::supports_download`.  A value outside
    /// `DStorageStreamType` is unsupported.  This is the predicate behind the
    /// fail-closed direction guard of `create_stream()` (and of the validation
    /// layer's forwarding creation path), so an upload-only backend -- e.g.
    /// Metal/Metal4 -- needs no extra code to reject Download.
    [[nodiscard]] bool supports_stream_type(DStorageStreamType type) const noexcept {
        switch (type) {
            case DStorageStreamType::Upload: return true;
            case DStorageStreamType::Download:
                return this->query_capabilities().supports_download;
        }
        return false;
    }

    [[nodiscard]] Stream create_stream(const DStorageStreamOption &option = {}) noexcept;
    /// Open `path` (UTF-8 on every platform, including Windows) as a
    /// direct-storage file.  A 0-byte file yields an **invalid** `DStorageFile`
    /// (`!file`), matching the DX / VK / CUDA backends; a missing or unreadable
    /// path does the same.
    [[nodiscard]] DStorageFile open_file(luisa::string_view path) noexcept;
    /// Option-aware variant of the above (`sequential_access`,
    /// `bypass_os_cache`, `allow_full_mmap`, `access`, `growth_quantum_bytes`).
    ///
    /// Deliberately declared **without** a default argument so that
    /// `open_file(path)` stays the single unambiguous read-only overload.  A
    /// non-read-only request is either honoured by a backend that implements it
    /// or rejected with an invalid file; it is never silently downgraded to a
    /// read-only handle.  The access a backend *grants* (`FileCreationInfo::
    /// access`) is authoritative: a grant that does not cover the request closes
    /// the handle and returns an invalid file instead of widening or mislabeling
    /// it.
    [[nodiscard]] DStorageFile open_file(luisa::string_view path,
                                        const DStorageFileOpenOption &option) noexcept;
    /// Create `path` (or truncate an existing one) to exactly
    /// `initial_size_bytes` bytes and return a writable handle.
    ///
    /// A zero-length writable file is legal, so `create_file(path, 0u)` is the
    /// way to start an append/growing output.  This does **not** relax the legacy
    /// read-only rule: `open_file(path)` on an empty file stays invalid.  When
    /// the backend has no creation path the result is an invalid `DStorageFile`
    /// (with a diagnostic) rather than a fake handle.
    [[nodiscard]] DStorageFile create_file(
        luisa::string_view path, size_t initial_size_bytes,
        const DStorageFileCreateOption &option = {}) noexcept;
    /// Pin `[ptr, ptr + size_bytes)` and return a `DStorageFile` whose views read
    /// it through the `MemorySource` path.  The range must stay alive and
    /// unmodified until the returned file is destroyed.
    ///
    /// A mutable pin carries `DStorageHostMemoryUsage::Bidirectional` and
    /// `ReadWrite` access, so it may also be a download destination; the
    /// `const void *` overload is `Upload`/`ReadOnly` and stays upload-only.
    [[nodiscard]] DStorageFile pin_memory(void *ptr, size_t size_bytes) noexcept;
    /// Same as above for a read-only range.  The returned file only ever reads,
    /// so the constness is purely an input contract of the pin call.
    [[nodiscard]] DStorageFile pin_memory(const void *ptr, size_t size_bytes) noexcept;
    /// Allocate `size_bytes` of host memory the backend can read without a
    /// staging copy, e.g. a write-combined buffer that a stream DMAs straight
    /// into GPU memory.  Returns an invalid `DStorageHostMemory` (`!mem`) when
    /// the backend reports `supports_host_allocation == false`.
    [[nodiscard]] DStorageHostMemory allocate_host_memory(
        size_t size_bytes, const DStorageHostMemoryOption &option = {}) noexcept;

    /// Whether `compress()` accepts the given algorithm.  The default accepts
    /// only `Compression::None` (a plain copy).  Backends that ship a
    /// compressor override this so callers can probe capability up front
    /// instead of hitting a fatal error half-way through a stream.
    [[nodiscard]] virtual bool supports_compression(Compression algorithm) const noexcept {
        return algorithm == Compression::None;
    }

    virtual void compress(const void *data, size_t size_bytes,
                          Compression algorithm, CompressionQuality quality,
                          luisa::vector<std::byte> &result) noexcept = 0;

    /// Create a stateful compressor for `algorithm`.
    ///
    /// Returns `nullptr` when `supports_compression(algorithm)` is false.  The
    /// default implementation returns a `DefaultDStorageCompressor` built on top
    /// of `compress()`; backends with a native codec override this with a
    /// zero-allocation implementation.
    [[nodiscard]] virtual luisa::unique_ptr<DStorageCompressor> create_compressor(
        Compression algorithm,
        CompressionQuality quality = CompressionQuality::Default,
        uint32_t threads = 0u) noexcept {
        (void)threads;
        if (!supports_compression(algorithm)) { return nullptr; }
        return luisa::make_unique<DefaultDStorageCompressor>(this, algorithm, quality);
    }

    // ---- per-stream asynchronous error reporting & flow control -----------
    /// Install (or clear, with a null callback) the handler that receives every
    /// asynchronous error of `stream`.
    ///
    /// While a handler is installed, recoverable I/O, decompression and
    /// cancellation failures are reported through it (and kept in the stream's
    /// last-error slot) instead of aborting the process.  Without one, the
    /// historical fail-loud `LUISA_ERROR` behaviour is preserved.
    void set_error_callback(Stream &stream, DStorageErrorCallback callback) noexcept;
    /// Pop the last asynchronous error of `stream` (and clear it).  A record
    /// whose `code` is `DStorageErrorCode::Ok` means "no error".
    [[nodiscard]] DStorageErrorRecord poll_last_error(Stream &stream) noexcept;
    /// Best-effort cancellation of the requests of `stream` whose cancellation
    /// tag matches `(tag & mask) == mask`-style filtering, i.e.
    /// `(cancellation_tag & mask) == value`.
    void cancel_requests(Stream &stream, uint64_t mask, uint64_t value) noexcept;
    /// Backlog of `stream` (pending requests / free native queue slots / pending
    /// bytes).
    [[nodiscard]] DStorageQueueStatus query_queue_status(const Stream &stream) const noexcept;
    /// Route this stream actually took (direction plus the effective download
    /// geometry and native registration state).  Returns the backend's report;
    /// a backend without a download engine leaves the record at its conservative
    /// default ("not reported").
    [[nodiscard]] DStorageStreamInfo query_stream_info(const Stream &stream) const noexcept;
    /// Route/access state of `file`.  The access, both sizes and the growth
    /// failure flag are read from the file's shared control block, so every
    /// wrapper copy of one handle reports the same values; the backend may add
    /// the selected per-direction route and the alignment/hardware-direct
    /// proof.
    [[nodiscard]] DStorageFileInfo query_file_info(const DStorageFile &file) const noexcept;
    /// Register `buffer` for native file I/O and return an RAII wrapper.
    ///
    /// The wrapper shares a control block that owns a `Buffer<T>` copy plus the
    /// backend's native registration handle, deregisters exactly once, and keeps
    /// the buffer alive; every in-flight native read/write retains the same
    /// block, so destroying the wrapper right after a dispatch is safe.  On a
    /// backend with `DStorageCapabilities::supports_device_registration == false`
    /// the returned wrapper is invalid and no backend call is made (fail closed).
    template<typename T>
    [[nodiscard]] DStorageBufferRegistration<T> register_buffer(Buffer<T> buffer) noexcept;
};

inline size_t DefaultDStorageCompressor::compress(
    const void *src, size_t src_bytes, void *dst, size_t dst_capacity) noexcept {
    if (dst == nullptr || (src == nullptr && src_bytes != 0u)) { return 0u; }
    luisa::vector<std::byte> compressed;
    _ext->compress(src, src_bytes, _algorithm, _quality, compressed);
    if (compressed.empty() || compressed.size() > dst_capacity) { return 0u; }
    std::memcpy(dst, compressed.data(), compressed.size());
    return compressed.size();
}

}// namespace luisa::compute
