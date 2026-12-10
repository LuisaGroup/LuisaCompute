#pragma once

#include <cstring>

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
    /// silently handing back an upload stream.
    DStorageStreamType type{DStorageStreamType::Upload};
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
};

/// Options of `DStorageExt::allocate_host_memory()`.
struct DStorageHostMemoryOption {
    /// Allocate write-combined memory: the CPU writes it without reading back
    /// (fastest for "fill once, DMA once"), but CPU reads are very slow.
    bool write_combined{false};
    /// The host never reads the memory after the GPU did (allows the backend to
    /// pick a write-only mapping).
    bool gpu_read_only{true};
};

/// Options of `DStorageExt::open_file(path, option)`.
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
    struct FileCreationInfo : public ResourceCreationInfo {
        size_t size_bytes;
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
    /// Option-aware open.  The default ignores the options and forwards to the
    /// legacy entry point, so a backend that does not care keeps working.
    [[nodiscard]] virtual FileCreationInfo open_file_handle(
        luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
        (void)option;
        return open_file_handle(path);
    }
    virtual void close_file_handle(uint64_t handle) noexcept = 0;
    [[nodiscard]] virtual PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept = 0;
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
    /// `bypass_os_cache`, `allow_full_mmap`).
    [[nodiscard]] DStorageFile open_file(luisa::string_view path,
                                        const DStorageFileOpenOption &option) noexcept;
    /// Pin `[ptr, ptr + size_bytes)` and return a `DStorageFile` whose views read
    /// it through the `MemorySource` path.  The range must stay alive and
    /// unmodified until the returned file is destroyed.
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
