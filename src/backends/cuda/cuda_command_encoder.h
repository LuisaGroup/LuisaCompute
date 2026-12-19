#pragma once

#include <cuda.h>

#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCuda.h>

#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/core/blob.h>
#include "cuda_stream.h"

namespace luisa::compute {
class CUDAStreamMemOpCommand;
class CUDAMemcpyWithAttrsCommand;
}// namespace luisa::compute

namespace luisa::compute::cuda {

class CUDADevice;
class CUDAMappedFile;
class CUDAPinnedMemory;

/**
 * @brief Command encoder of CUDA
 *
 */
class CUDACommandEncoder : public MutableCommandVisitor {

private:
    /// One queued direct-storage device copy.  The host source is kept next to
    /// the device range so that a run of small copies with a contiguous device
    /// destination can be gathered on the host and moved by a single transfer.
    struct PendingDStorageCopy {
        const std::byte *src_host;
        CUdeviceptr src_dev;
        CUdeviceptr dst_dev;
        size_t size;
        /// True when the copy came from an `UnorderedDestinations` batch: the
        /// caller promised that the destination ranges of that batch are pairwise
        /// disjoint, so `_flush_dstorage_copies()` may hand the whole scattered
        /// batch to one `cuMemcpyBatchAsync` instead of splitting it at every
        /// destination that is not above the previous one.
        bool unordered{false};
    };

private:
    CUDAStream *_stream;
    luisa::vector<CUDACallbackContext *> _callbacks;
    // Staging views, reclaimed by a stream event instead of a host callback.
    luisa::vector<CUDACallbackContext *> _deferred;
    // Direct-storage reads are queued here and emitted in batches; every other
    // command (and commit()) flushes this queue first to preserve stream order.
    luisa::fixed_vector<PendingDStorageCopy, 16u> _pending_dstorage_copies;
    // Descriptor arrays of one `cuMemcpyBatchAsync` flush live here instead of
    // in three per-flush heap vectors.  The arena is lazy, so a stream that
    // never issues a batched direct-storage copy allocates nothing.
    luisa::BlobArena _dstorage_batch_arena;
    // Seeded from the stream at the start of a submission and advanced after
    // every command, so the launch policy always sees the true predecessor of
    // the grid it is about to launch.
    bool _pdl_predecessor_is_kernel{false};
    // ---- Phase 3: deferred source retirement & backlog accounting ---------
    // The direct-storage source whose reference this encoder already took.  It is
    // only used to collapse a contiguous run of copies that read the same handle
    // into one recycler (a 4096-fragment batch then takes one reference, not 4096).
    // Cleared by `commit()`, because the recycler queued there consumes it.
    CUDAMappedFile *_dstorage_retained_file{nullptr};
    CUDAPinnedMemory *_dstorage_retained_pinned{nullptr};
    // Backlog of this submission (`query_queue_status().pending_requests` /
    // `pending_bytes`), moved into a recycler by `commit()`.
    uint32_t _dstorage_backlog_requests{0u};
    uint64_t _dstorage_backlog_bytes{0u};
    // Retain `source` once per run and queue a recycler that releases it once the
    // stream event of this submission fired.
    void _retain_dstorage_file(CUDAMappedFile *file) noexcept;
    void _retain_dstorage_pinned(CUDAPinnedMemory *pinned) noexcept;

private:
    void visit(DStorageReadCommand *command) noexcept;
    void visit(DStorageReadBatchCommand *command) noexcept;
    void visit(DStorageWriteCommand *command) noexcept;
    void visit(DStorageWriteBatchCommand *command) noexcept;
    /// Encode one device-to-file/host request on a `Download` stream.  The
    /// destination kind decides the route: pinned/backend-owned host memory is a
    /// direct D2H, a raw pageable span and a file destination both go through the
    /// stream's bounded readback ring plus a deferred host stage.
    void _encode_dstorage_write(const DStorageWriteCommand::Source &source,
                                const DStorageWriteCommand::Destination &destination,
                                bool flush, uint64_t cancellation_tag) noexcept;

    /// Shared implementation of the two `visit` overloads above: encode one
    /// read descriptor.  `unordered` is the batch promise of the descriptor's
    /// `DStorageReadBatchCommand` (always false for a single read).
    void _encode_dstorage_read(const DStorageReadCommand::Source &source,
                               const DStorageReadCommand::Request &request,
                               DStorageCompression compression,
                               bool compressed, size_t source_size,
                               size_t transfer, bool unordered,
                               uint64_t cancellation_tag = 0u) noexcept;
    /// Serve one file request through the stream's bounded positional-reader/H2D ring
    /// (`CUDADStorageUploadEngine`): positional reads into fixed-size pinned slots on
    /// reader workers, one `cuMemcpyHtoDAsync` per chunk, pipelined and without any
    /// pageable staging or stream-wide synchronization.  Used for every *streaming*
    /// file (no mapping/registration) and for every uncompressed file request of a
    /// stream that forces `DStorageUploadFileIOMode::HostStaged`.
    void _encode_streaming_file_read(CUDAMappedFile *file, size_t offset, size_t size,
                                     const DStorageReadCommand::Request &request,
                                     uint64_t cancellation_tag = 0u) noexcept;
    void _flush_dstorage_copies() noexcept;
    /// Plan 1B (#7): CUDA-only batched stream memory ops.
    void encode_cuda_stream_mem_op(CUDAStreamMemOpCommand *command) noexcept;
    /// Plan 1B (#8): CUDA-only attributed async memcpy.
    void encode_cuda_memcpy_with_attrs(CUDAMemcpyWithAttrsCommand *command) noexcept;

public:
    explicit CUDACommandEncoder(CUDAStream *stream) noexcept
        : _stream{stream} {}

    [[nodiscard]] auto stream() const noexcept { return _stream; }
    void add_callback(CUDACallbackContext *cb) noexcept { _callbacks.emplace_back(cb); }

    // The one entry point every command goes through.
    void visit_command(Command *command) noexcept {
        // A command that launches no grid (a zero-sized dispatch, a copy, a
        // build, ...) is not a kernel predecessor.
        _pdl_predecessor_is_kernel = false;
        // Any ordinary command must observe the queued direct-storage copies in
        // exactly the order they were encoded.
        if (!_pending_dstorage_copies.empty()) { _flush_dstorage_copies(); }
        command->accept(*this);
    }
    void seed_pdl_predecessor(bool is_kernel) noexcept { _pdl_predecessor_is_kernel = is_kernel; }
    [[nodiscard]] bool pdl_predecessor_is_kernel() const noexcept { return _pdl_predecessor_is_kernel; }
    // Called by the shader launch path when it actually enqueued a grid.
    void note_pdl_grid_launched() noexcept { _pdl_predecessor_is_kernel = true; }
    // A command that splices nested commands into the stream but is itself not a
    // kernel launch (the software-ray-tracing build paths).
    void note_pdl_non_kernel_command() noexcept { _pdl_predecessor_is_kernel = false; }

    void visit(BufferUploadCommand *command) noexcept override;
    void visit(BufferDownloadCommand *command) noexcept override;
    void visit(BufferCopyCommand *command) noexcept override;
    void visit(BufferToTextureCopyCommand *command) noexcept override;
    void visit(ShaderDispatchCommand *command) noexcept override;
    void visit(TextureUploadCommand *command) noexcept override;
    void visit(TextureDownloadCommand *command) noexcept override;
    void visit(TextureCopyCommand *command) noexcept override;
    void visit(TextureToBufferCopyCommand *command) noexcept override;
    void visit(AccelBuildCommand *command) noexcept override;
    void visit(MeshBuildCommand *command) noexcept override;
    void visit(CurveBuildCommand *command) noexcept override;
    void visit(BindlessArrayUpdateCommand *command) noexcept override;
    void visit(ProceduralPrimitiveBuildCommand *command) noexcept override;
    void visit(CustomCommand *command) noexcept override;
    /// Encode one direct-storage request.  A direct-storage stream never builds a
    /// generic `CommandList`, so this is its only entry point into the encoder:
    /// reads may join the pending-copy queue, everything else flushes it first.
    void encode_dstorage(const DStorageCommand &command) noexcept;
    void visit(MotionInstanceBuildCommand *command) noexcept override;
    void commit(CommandList::CallbackContainer &&user_callbacks) noexcept;

    template<typename F>
    void with_upload_buffer(size_t size, F &&f) noexcept {
        auto upload_buffer = _stream->upload_pool()->allocate(size);
        f(upload_buffer);
        _deferred.emplace_back(upload_buffer);
    }

    template<typename F>
    void with_download_pool(size_t size, F &&f) noexcept {
        auto download_buffer = _stream->download_pool()->allocate(size);
        f(download_buffer);
        _deferred.emplace_back(download_buffer);
    }

    template<typename F>
    void with_upload_pool_no_fallback(size_t size, F &&f) noexcept {
        auto upload_buffer = _stream->upload_pool()->allocate(size, false);
        f(upload_buffer);
        if (upload_buffer) {
            _deferred.emplace_back(upload_buffer);
        }
    }

    template<typename F>
    void with_download_pool_no_fallback(size_t size, F &&f) noexcept {
        auto download_buffer = _stream->download_pool()->allocate(size, false);
        f(download_buffer);
        if (download_buffer) {
            _deferred.emplace_back(download_buffer);
        }
    }
};

}// namespace luisa::compute::cuda
