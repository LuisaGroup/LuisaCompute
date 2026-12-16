#include <sys/mman.h>
#include <compression.h>

#include <luisa/core/clock.h>
#include <luisa/core/magic_enum.h>
#include <luisa/core/logging.h>
#include <luisa/core/mathematics.h>
#include <luisa/core/stl/filesystem.h>

#include "metal_device.h"
#include "metal_buffer.h"
#include "metal_texture.h"
#include "metal_event.h"
#include "metal_command_encoder.h"
#include "metal_dstorage.h"

namespace luisa::compute::metal {

namespace detail {

[[nodiscard]] inline luisa::optional<compression_algorithm>
compression_cpu_select_algorithm(DStorageCompression c) noexcept {
    switch (c) {
        case DStorageCompression::GDeflate: return COMPRESSION_ZLIB;
        case DStorageCompression::LZ4: return COMPRESSION_LZ4;
        case DStorageCompression::LZFSE: return COMPRESSION_LZFSE;
        case DStorageCompression::LZMA: return COMPRESSION_LZMA;
        case DStorageCompression::LZBitmap: return COMPRESSION_LZBITMAP;
        default: break;
    }
    return luisa::nullopt;
}

}// namespace detail

struct MetalCompressionChunkMetadata {
    uint64_t is_compressed;
    size_t file_offset;
    size_t compressed_size;
};

struct MetalCompressionFileHeader {

    static constexpr auto metal_compression_magic = 0xbadc0feeu;
    using ChunkMetadata = MetalCompressionChunkMetadata;

    uint magic;
    uint padding;
    size_t chunk_size;
    size_t chunk_count;
    [[no_unique_address]] ChunkMetadata chunk_metadata[];
};

static_assert(sizeof(MetalCompressionFileHeader) == 24u);

namespace detail {

[[nodiscard]] auto metal_dstorage_compress_chunk(compression_algorithm algo,
                                                 const void *chunk_data, size_t chunk_size_bytes,
                                                 luisa::vector<std::byte> &result) noexcept {

    auto file_offset = result.size();
    result.resize(result.size() + chunk_size_bytes);

    // initialize the compression stream
    compression_stream stream{};
    auto stream_state = compression_stream_init(&stream, COMPRESSION_STREAM_ENCODE, algo);

    LUISA_ASSERT(stream_state == COMPRESSION_STATUS_OK,
                 "Failed to initialize compression stream.");

    // set input
    stream.dst_ptr = reinterpret_cast<uint8_t *>(result.data() + file_offset);
    stream.dst_size = luisa::size_bytes(result) - file_offset;
    stream.src_ptr = reinterpret_cast<const uint8_t *>(chunk_data);
    stream.src_size = chunk_size_bytes;

    for (; stream_state != COMPRESSION_STATUS_END;
         stream_state = compression_stream_process(&stream, COMPRESSION_STREAM_FINALIZE)) {
        LUISA_ASSERT(stream_state == COMPRESSION_STATUS_OK, "Failed to compress data.");
        auto offset = stream.dst_ptr - reinterpret_cast<uint8_t *>(result.data());
        result.resize(luisa::size_bytes(result) * 2u);
        stream.dst_ptr = reinterpret_cast<uint8_t *>(result.data() + offset);
        stream.dst_size = luisa::size_bytes(result) - offset;
    }
    result.resize(stream.dst_ptr - reinterpret_cast<uint8_t *>(result.data()));
    compression_stream_destroy(&stream);

    return MetalCompressionChunkMetadata{
        .is_compressed = 1u,
        .file_offset = file_offset,
        .compressed_size = result.size() - file_offset};
}

}// namespace detail

void MetalDStorageState::compress(const void *data, size_t size_bytes,
                                Compression algorithm, CompressionQuality quality,
                                luisa::vector<std::byte> &result) noexcept {

    // FIXME: need MTLCompressionContext to correctly create the file headers

    Clock clk;

    if (size_bytes == 0u) {
        LUISA_WARNING_WITH_LOCATION("Empty data to compress.");
        return;
    }

    if (algorithm == DStorageCompression::None) {
        LUISA_WARNING_WITH_LOCATION("No compression algorithm specified. "
                                    "The data will be copied as-is.");
        result.resize(size_bytes);
        std::memcpy(result.data(), data, size_bytes);
        return;
    }

    auto algo = detail::compression_cpu_select_algorithm(algorithm);
    LUISA_ASSERT(algo.has_value(),
                 "Unsupported compression algorithm: {}.",
                 to_string(algorithm));

    auto chunk_size = MTL::IOCompressionContextDefaultChunkSize();
    auto chunk_count = (size_bytes + chunk_size - 1u) / chunk_size;

    auto reserved_size = next_pow2(std::max<size_t>(
        static_cast<size_t>(.2 * static_cast<double>(size_bytes)), chunk_size));
    result.reserve(sizeof(MetalCompressionFileHeader) +
                   sizeof(MetalCompressionChunkMetadata) * chunk_count +
                   reserved_size);
    result.resize(sizeof(MetalCompressionFileHeader) +
                  sizeof(MetalCompressionChunkMetadata) * chunk_count);

    *reinterpret_cast<MetalCompressionFileHeader *>(result.data()) = {
        .magic = MetalCompressionFileHeader::metal_compression_magic,
        .padding = 0u,
        .chunk_size = chunk_size,
        .chunk_count = chunk_count,
    };

    for (auto chunk = 0u; chunk < chunk_count; chunk++) {
        auto chunk_data = reinterpret_cast<const std::byte *>(data) + chunk * chunk_size;
        auto chunk_size_bytes = std::min(chunk_size, size_bytes - chunk * chunk_size);
        auto metadata = detail::metal_dstorage_compress_chunk(
            algo.value(), chunk_data, chunk_size_bytes, result);
        reinterpret_cast<MetalCompressionFileHeader *>(result.data())->chunk_metadata[chunk] = metadata;
    }

    auto ratio = static_cast<double>(luisa::size_bytes(result)) / static_cast<double>(size_bytes);
    LUISA_VERBOSE("Compressed {} bytes to {} bytes (ratio = {}) with {} in {} ms.",
                  size_bytes, luisa::size_bytes(result), ratio, to_string(algorithm), clk.toc());
}

MetalPinnedMemory::MetalPinnedMemory(MTL::Device *device, void *host_ptr, size_t size_bytes, bool write_combined) noexcept
    : _host_ptr{host_ptr}, _size_bytes{size_bytes}, _offset{0u}, _device_buffer{nullptr} {
    Clock clk;
    auto page_size = pagesize();
    auto host_addr = reinterpret_cast<size_t>(host_ptr);
    auto aligned_addr = luisa::align(host_addr, page_size);
    if (host_addr != aligned_addr) { aligned_addr -= page_size; }
    auto aligned_size = luisa::align(host_addr + size_bytes - aligned_addr, page_size);
    if (mlock(reinterpret_cast<void *>(aligned_addr), aligned_size) != 0) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to lock host memory: {}",
            std::strerror(errno));
    } else {
        auto options = MTL::ResourceHazardTrackingModeTracked | MTL::ResourceStorageModeShared;
        if (write_combined) { options |= MTL::ResourceCPUCacheModeWriteCombined; }
        _device_buffer = device->newBuffer(
            reinterpret_cast<void *>(aligned_addr), aligned_size, options,
            ^(void *ptr, NS::UInteger size) noexcept {
                munlock(reinterpret_cast<void *>(aligned_addr), aligned_size);
                LUISA_VERBOSE("Unpinned page-aligned memory "
                              "at 0x{:016x} with size {} bytes.",
                              aligned_addr, aligned_size);
            });
        LUISA_VERBOSE("Pinned host memory in {} ms at 0x{:016x} with size {} bytes "
                      "(page-aligned address = 0x{:016x}, page-aligned size = {}).",
                      clk.toc(), host_addr, size_bytes, aligned_addr, aligned_size);
    }
}

MetalPinnedMemory::~MetalPinnedMemory() noexcept {
    if (_device_buffer) { _device_buffer->release(); }
}

void MetalPinnedMemory::set_name(luisa::string_view name) noexcept {
    if (name.empty()) {
        _device_buffer->setLabel(nullptr);
    } else {
        auto ns_name = NS::String::alloc()->init(
            const_cast<char *>(name.data()), name.size(),
            NS::UTF8StringEncoding, false);
        _device_buffer->setLabel(ns_name);
        ns_name->release();
    }
}

MetalFileHandle::MetalFileHandle(MTL::Device *device,
                                 luisa::string_view path,
                                 size_t size_bytes) noexcept
    : _device{device}, _url{nullptr}, _size_bytes{size_bytes} {
    auto ns_path = NS::String::alloc()->init(
        const_cast<char *>(path.data()), path.size(),
        NS::UTF8StringEncoding, false);
    _url = NS::URL::fileURLWithPath(ns_path)->retain();
    ns_path->release();
}

MTL::IOFileHandle *MetalFileHandle::handle(DStorageCompression compression) noexcept {
    NS::Error *error = nullptr;
    MTL::IOFileHandle *handle = nullptr;
    {
        std::scoped_lock lock{_mutex};
        if (auto iter = _handles.find(to_underlying(compression));
            iter != _handles.end()) { return iter->second; }
        // create the handle if not found
        switch (compression) {
            case DStorageCompression::None: handle = _device->newIOHandle(_url, &error); break;
            case DStorageCompression::GDeflate: handle = _device->newIOHandle(_url, MTL::IOCompressionMethodZlib, &error); break;
            case DStorageCompression::LZ4: handle = _device->newIOHandle(_url, MTL::IOCompressionMethodLZ4, &error); break;
            case DStorageCompression::LZFSE: handle = _device->newIOHandle(_url, MTL::IOCompressionMethodLZFSE, &error); break;
            case DStorageCompression::LZMA: handle = _device->newIOHandle(_url, MTL::IOCompressionMethodLZMA, &error); break;
            case DStorageCompression::LZBitmap: handle = _device->newIOHandle(_url, MTL::IOCompressionMethodLZBitmap, &error); break;
            default: break;
        }
        // add to the handle map
        if (handle) { _handles.emplace(to_underlying(compression), handle); }
    }

    if (handle) {
        LUISA_VERBOSE("Opened file handle (URL: {}) with compression method {}.",
                      _url->description()->utf8String(),
                      to_string(compression));
        return handle;
    }

    if (error) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to open file handle (URL: {}) with compression method {}: {}",
            _url->description()->utf8String(),
            to_string(compression),
            error->localizedDescription()->utf8String());
    } else {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to open file handle (URL: {}) with compression method {}.",
            _url->description()->utf8String(),
            to_string(compression));
    }
    return handle;
}

MetalFileHandle::~MetalFileHandle() noexcept {
    for (auto [_, handle] : _handles) { handle->release(); }
    _url->release();
}

void MetalFileHandle::set_name(luisa::string_view name) noexcept {
    std::scoped_lock lock{_mutex};
    if (name.empty()) {
        for (auto [_, handle] : _handles) { handle->setLabel(nullptr); }
    } else {
        for (auto [c, handle] : _handles) {
            auto compression = static_cast<DStorageCompression>(c);
            auto name_with_compression = luisa::format(
                "{} (compression = {})",
                name, luisa::to_string(compression));
            auto mtl_name = NS::String::alloc()->init(
                name_with_compression.data(),
                name_with_compression.size(),
                NS::UTF8StringEncoding, false);
            handle->setLabel(mtl_name);
            mtl_name->release();
        }
    }
}

MetalIOStream::MetalIOStream(MTL::Device *device) noexcept
    : MetalStream{device, 0u},
      _io_queue{nullptr},
      _io_event{nullptr} {
    auto desc = MTL::IOCommandQueueDescriptor::alloc()->init();
    desc->setType(MTL::IOCommandQueueTypeConcurrent);
    desc->setPriority(MTL::IOPriorityNormal);
    NS::Error *error = nullptr;
    _io_queue = device->newIOCommandQueue(desc, &error);
    if (error) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to create IO command queue: {}",
            error->localizedDescription()->utf8String());
    } else {
        _io_event = device->newSharedEvent();
        LUISA_VERBOSE("Created IO command queue.");
    }
}

MetalIOStream::~MetalIOStream() noexcept {
    if (_io_queue != nullptr && _io_event != nullptr) { synchronize(); }
    if (_io_queue) { _io_queue->release(); }
    if (_io_event) { _io_event->release(); }
}

void MetalIOStream::set_name(luisa::string_view name) noexcept {
    if (name.empty()) {
        _io_queue->setLabel(nullptr);
    } else {
        auto mtl_name = NS::String::alloc()->init(
            const_cast<char *>(name.data()), name.size(),
            NS::UTF8StringEncoding, false);
        _io_queue->setLabel(mtl_name);
        mtl_name->release();
    }
    MetalStream::set_name(name);
}

class MetalIOCommandEncoder final : public MetalCommandEncoder {

private:
    MTL::IOCommandBuffer *_io_command_buffer{nullptr};

private:
    [[nodiscard]] auto _io_stream() noexcept { return static_cast<MetalIOStream *>(stream()); }

    void _prepare_io_command_buffer() noexcept {
        if (!_io_command_buffer) {
            auto queue = _io_stream()->io_queue();
            _io_command_buffer = queue->commandBufferWithUnretainedReferences();
        }
    }

    void _copy_from_file(MTL::IOFileHandle *handle, size_t offset,
                         DStorageReadCommand::Request request) noexcept {
        _prepare_io_command_buffer();
        handle->retain();
        add_callback(FunctionCallbackContext::create(
            [handle]() noexcept { handle->release(); }));
        if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request)) {
            auto r = luisa::get<DStorageReadCommand::BufferRequest>(request);
            auto buffer = reinterpret_cast<MetalBuffer *>(r.handle);
            _io_command_buffer->loadBuffer(buffer->handle(), r.offset_bytes, r.size_bytes, handle, offset);
            buffer->handle()->retain();
            add_callback(FunctionCallbackContext::create(
                [resource = buffer->handle()]() noexcept {
                    resource->release();
                }));
        } else if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(request)) {
            auto r = luisa::get<DStorageReadCommand::TextureRequest>(request);
            auto texture_base = reinterpret_cast<MetalTextureBase *>(r.handle);
            LUISA_ASSERT(texture_base->kind() == MetalTextureBase::Kind::TEXTURE,
                         "DirectStorage cannot write a Metal depth texture.");
            auto texture = static_cast<MetalTexture *>(texture_base);
            auto size = make_uint3(r.size[0], r.size[1], r.size[2]);
            auto pitch_size = pixel_storage_size(r.storage, make_uint3(size.x, 1u, 1u));
            auto image_size = pixel_storage_size(r.storage, make_uint3(size.xy(), 1u));
            _io_command_buffer->loadTexture(texture->handle(), 0u, r.level,
                                            MTL::Size{r.size[0], r.size[1], r.size[2]},
                                            pitch_size, image_size, MTL::Origin{0, 0, 0},
                                            handle, offset);
            texture->handle()->retain();
            add_callback(FunctionCallbackContext::create(
                [resource = texture->handle()]() noexcept {
                    resource->release();
                }));
        } else if (luisa::holds_alternative<DStorageReadCommand::MemoryRequest>(request)) {
            auto r = luisa::get<DStorageReadCommand::MemoryRequest>(request);
            _io_command_buffer->loadBytes(r.data, r.size_bytes, handle, offset);
        } else {
            LUISA_ERROR_WITH_LOCATION("Unsupported request type.");
        }
    }

    void _copy_from_memory(MTL::Buffer *buffer, size_t offset,
                           DStorageReadCommand::Request request) noexcept {
        auto encoder = compute_encoder();
        use_resource(buffer);
        if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request)) {
            auto r = luisa::get<DStorageReadCommand::BufferRequest>(request);
            auto dst = reinterpret_cast<MetalBuffer *>(r.handle);
            use_resource(dst->handle());
            encoder->copyFromBuffer(buffer, offset, dst->handle(), r.offset_bytes, r.size_bytes);
        } else if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(request)) {
            auto r = luisa::get<DStorageReadCommand::TextureRequest>(request);
            auto dst_base = reinterpret_cast<MetalTextureBase *>(r.handle);
            LUISA_ASSERT(dst_base->kind() == MetalTextureBase::Kind::TEXTURE,
                         "DirectStorage cannot write a Metal depth texture.");
            auto dst = static_cast<MetalTexture *>(dst_base);
            use_resource(dst->handle());
            auto size = make_uint3(r.size[0], r.size[1], r.size[2]);
            auto pitch_size = pixel_storage_size(r.storage, make_uint3(size.x, 1u, 1u));
            auto image_size = pixel_storage_size(r.storage, make_uint3(size.xy(), 1u));
            encoder->copyFromBuffer(buffer, offset, pitch_size, image_size,
                                    MTL::Size{r.size[0], r.size[1], r.size[2]},
                                    dst->handle(), 0u, r.level, MTL::Origin{0, 0, 0});
        } else if (luisa::holds_alternative<DStorageReadCommand::MemoryRequest>(request)) {
            auto r = luisa::get<DStorageReadCommand::MemoryRequest>(request);
            with_download_buffer(r.size_bytes, [&](auto download_buffer) noexcept {
                use_resource(download_buffer->buffer());
                encoder->copyFromBuffer(buffer, offset,
                                        download_buffer->buffer(),
                                        download_buffer->offset(),
                                        r.size_bytes);
                add_callback(FunctionCallbackContext::create([download_buffer, data = r.data, size = r.size_bytes] {
                    memcpy(data, download_buffer->data(), size);
                }));
            });
        } else {
            LUISA_ERROR_WITH_LOCATION("Unsupported request type.");
        }
        encoder->endEncoding();
    }

public:
    using MetalCommandEncoder::MetalCommandEncoder;
    MetalStream::SubmissionHandle submit(
        CommandList::CallbackContainer &&user_callbacks) noexcept {
        if (_io_command_buffer) {
            _io_command_buffer->commit();
            _io_command_buffer = nullptr;
            _io_stream()->barrier();
            static_cast<void>(command_buffer());
        }
        return MetalCommandEncoder::submit(std::move(user_callbacks));
    }

    void visit(DStorageReadCommand *command) noexcept {
        if (luisa::holds_alternative<DStorageReadCommand::FileSource>(command->source())) {
            auto src = luisa::get<DStorageReadCommand::FileSource>(command->source());
            auto file = reinterpret_cast<MetalFileHandle *>(src.handle);
            LUISA_ASSERT(src.offset_bytes < file->size() &&
                             src.size_bytes <= file->size() - src.offset_bytes,
                         "Invalid offset or size for DStorageReadCommand.");
            auto file_handle = file->handle(command->compression());
            LUISA_ASSERT(file_handle != nullptr, "Failed to open file handle.");
            _copy_from_file(file_handle, src.offset_bytes, command->request());
        } else if (luisa::holds_alternative<DStorageReadCommand::MemorySource>(command->source())) {
            auto src = luisa::get<DStorageReadCommand::MemorySource>(command->source());
            auto memory = reinterpret_cast<MetalPinnedMemory *>(src.handle);
            if (command->compression() == DStorageCompression::None) {
                LUISA_ASSERT(src.offset_bytes < memory->size() &&
                                 src.size_bytes <= memory->size() - src.offset_bytes,
                             "Invalid offset or size for DStorageReadCommand.");
                _copy_from_memory(memory->device_buffer(),
                                  src.offset_bytes + memory->device_buffer_offset(),
                                  command->request());
            } else {
                auto algorithm = detail::compression_cpu_select_algorithm(command->compression());
                LUISA_ASSERT(algorithm.has_value(),
                             "Unsupported compression algorithm {}.",
                             to_string(command->compression()));
                auto compressed = static_cast<uint8_t *>(memory->host_pointer()) + src.offset_bytes;
                auto header = reinterpret_cast<const MetalCompressionFileHeader *>(compressed);
                auto chunk_size = header->chunk_size;
                auto chunk_count = header->chunk_count;
                if (chunk_count == 0u) {
                    LUISA_WARNING_WITH_LOCATION(
                        "Empty compressed file detected for DStorageReadCommand.");
                    return;
                }
                auto decompressed_size = chunk_size * chunk_count;
                auto scratch_buffer_size = compression_decode_scratch_buffer_size(*algorithm);
                uint8_t *scratch = nullptr;
                if (scratch_buffer_size != 0u) {
                    scratch = luisa::allocate_with_allocator<uint8_t>(scratch_buffer_size);
                    LUISA_VERBOSE("Allocated scratch memory of {} byte(s) "
                                  "for decompression in DStorageReadCommand.",
                                  scratch_buffer_size);
                }
                with_upload_buffer(decompressed_size, [&](MetalStageBufferPool::Allocation *alloc) noexcept {
                    // decompress into the scratch buffer
                    // TODO: parallelize?
                    auto decompressed = reinterpret_cast<uint8_t *>(alloc->data());
                    for (auto chunk = 0u; chunk < chunk_count; chunk++) {
                        auto &&metadata = header->chunk_metadata[chunk];
                        auto compressed_chunk = compressed + metadata.file_offset;
                        auto compressed_size = metadata.compressed_size;
                        auto decompressed_chunk = decompressed + chunk * chunk_size;
                        if (metadata.is_compressed) {
                            auto s = compression_decode_buffer(decompressed_chunk, chunk_size,
                                                               compressed_chunk, compressed_size,
                                                               scratch, *algorithm);
                            if (s != chunk_size && chunk + 1u != chunk_count) {
                                LUISA_WARNING_WITH_LOCATION(
                                    "Failed to decompress chunk #{} of {} for DStorageReadCommand "
                                    "(expected decompressed size = {}, actual = {}).",
                                    chunk, chunk_count, chunk_size, s);
                            }
                        } else {
                            if (compressed_size != chunk_size && chunk + 1u != chunk_count) {
                                LUISA_WARNING_WITH_LOCATION(
                                    "Failed to decompress chunk #{} of {} for DStorageReadCommand "
                                    "(expected decompressed size = {}, actual = {}).",
                                    chunk, chunk_count, chunk_size, compressed_size);
                            }
                            std::memcpy(decompressed_chunk, compressed_chunk,
                                        std::min(compressed_size, chunk_size));
                        }
                    }
                    // copy from scratch buffer to device
                    _copy_from_memory(alloc->buffer(), alloc->offset(), command->request());
                });
                if (scratch) { luisa::deallocate_with_allocator(scratch); }
            }
        } else {
            LUISA_ERROR_WITH_LOCATION(
                "Invalid source type for DStorageReadCommand.");
        }
    }
};

void MetalIOStream::dispatch(DStorageCommandList &&list) noexcept {
    MetalIOCommandEncoder encoder{this};
    _do_dispatch_dstorage(encoder, std::move(list));
}

void MetalIOStream::_encode_dstorage(MetalCommandEncoder &encoder,
                                     const DStorageCommand &command) noexcept {
    auto io_encoder = static_cast<MetalIOCommandEncoder *>(&encoder);
    luisa::visit(
        [&]<typename T>(T &cmd) noexcept {
            if constexpr (std::is_same_v<T, DStorageReadCommand>) {
                io_encoder->visit(&cmd);
            } else {
                LUISA_ERROR_WITH_LOCATION(
                    "A Metal upload stream accepts read requests only; a download "
                    "stream is not supported by this backend.");
            }
        },
        const_cast<DStorageCommand &>(command));
    }

void MetalIOStream::barrier() noexcept {
    LUISA_ASSERT(_io_queue != nullptr && _io_event != nullptr,
                 "Invalid Metal IO stream.");
    _io_queue->enqueueBarrier();
    auto io_event_value = [this] {
        std::scoped_lock lock{_event_mutex};
        return ++_event_value;
    }();
    auto io_command_buffer = _io_queue->commandBufferWithUnretainedReferences();
    io_command_buffer->signalEvent(_io_event, io_event_value);
    io_command_buffer->commit();
    MetalStream::queue()->wait(_io_event, io_event_value);
}

void MetalIOStream::signal(MetalEvent *event, uint64_t value) noexcept {
    barrier();
    MetalStream::signal(event, value);
}

void MetalIOStream::wait(MetalEvent *event, uint64_t value) noexcept {
    auto io_command_buffer = _io_queue->commandBufferWithUnretainedReferences();
    io_command_buffer->wait(event->handle(), value);
    io_command_buffer->commit();
    _io_queue->enqueueBarrier();
    MetalStream::wait(event, value);
}

void MetalIOStream::synchronize() noexcept {
    barrier();
    MetalStream::synchronize();
}

MetalDStorageState::MetalDStorageState(MetalDevice *device) noexcept
    : _device{device} {}

DeviceInterface *MetalDStorageState::device() const noexcept { return _device; }

[[nodiscard]] ResourceCreationInfo MetalDStorageState::create_stream_handle(const DStorageStreamOption &option) noexcept {
    // This backend is upload-only: MTLIO reads files into the device and there
    // is no device-to-host/file download engine.  `Device::create_dstorage_stream()`
    // rejects `Download` through its generic guard already; the explicit check
    // keeps a direct `create_stream_handle()` call (validation off) fail-closed
    // instead of silently building an upload stream for a download request.
    if (option.type != DStorageStreamType::Upload) {
        LUISA_ERROR_WITH_LOCATION(
            "Metal DirectStorage is upload-only; a DStorageStreamType::{} stream "
            "is not supported.",
            dstorage_stream_type_name(option.type));
    }
    return with_autorelease_pool([this] {
        auto p = luisa::new_with_allocator<MetalIOStream>(_device->handle());
        if (!p->valid()) {
            luisa::delete_with_allocator(p);
            return ResourceCreationInfo::make_invalid();
        }
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(p);
        info.native_handle = p->io_queue();
        return info;
    });
}

[[nodiscard]] DStorageFileCreationInfo MetalDStorageState::open_file_handle(luisa::string_view path) noexcept {
    return with_autorelease_pool([=, this] {
        std::error_code ec;
        auto size = luisa::filesystem::file_size(path, ec);
        if (ec) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to open file handle (path: {}): {}",
                path, ec.message());
            return FileCreationInfo::make_invalid();
        }
        auto p = luisa::new_with_allocator<MetalFileHandle>(_device->handle(), path, size);
        FileCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(p);
        info.native_handle = p->url();
        info.size_bytes = size;
        return info;
    });
}

[[nodiscard]] DStoragePinnedMemoryInfo MetalDStorageState::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    return with_autorelease_pool([=, this] {
        auto pinned = luisa::new_with_allocator<MetalPinnedMemory>(_device->handle(), ptr, size_bytes, true);
        if (!pinned->valid()) {
            luisa::delete_with_allocator(pinned);
            return PinnedMemoryInfo::make_invalid();
        }
        PinnedMemoryInfo info{};
        info.handle = reinterpret_cast<uint64_t>(pinned);
        info.native_handle = pinned->host_pointer();
        info.size_bytes = size_bytes;
        return info;
    });
}

void MetalDStorageState::close_file_handle(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto file = reinterpret_cast<MetalFileHandle *>(handle);
        luisa::delete_with_allocator(file);
    });
}

void MetalDStorageState::unpin_host_memory(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto pinned = reinterpret_cast<MetalPinnedMemory *>(handle);
        luisa::delete_with_allocator(pinned);
    });
}

MetalDStorageState *MetalDevice::dstorage_state() noexcept {
    std::scoped_lock lock{_ext_mutex};
    if (!_dstorage) { _dstorage = luisa::make_unique<MetalDStorageState>(this); }
    return _dstorage.get();
}

DStorageCapabilities MetalDevice::query_dstorage_capabilities() const noexcept {
    // MTLIO serves uploads only: no download direction, no writable file, no
    // backend host allocation and no native buffer registration.  `None` (a plain
    // copy) is the only advertised codec.
    DStorageCapabilities caps{};
    caps.supports_upload = true;
    caps.supported_compressions = 1u << static_cast<uint32_t>(DStorageCompression::None);
    // Preserve the old conservative capability report: MTLIO upload exists, but
    // this mechanical migration does not newly advertise hardware-direct or
    // multi-subresource routes that the former extension did not report.
    caps.file_offset_alignment = 1u;
    caps.upload_file_offset_alignment = 1u;
    caps.host_memory_alignment = 4096u;
    caps.preferred_texture_row_pitch = 256u;
    return caps;
}

bool MetalDevice::configure_dstorage(const DStorageConfig &config) noexcept {
    // MTLIO has no process-global configuration, so every configuration is
    // vacuously accepted, matching the former extension's default.
    (void)config;
    return true;
}

ResourceCreationInfo MetalDevice::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    return dstorage_state()->create_stream_handle(option);
}

void MetalDevice::destroy_dstorage_stream(uint64_t stream_handle) noexcept {
    destroy_stream(stream_handle);
}

void MetalDevice::synchronize_dstorage_stream(uint64_t stream_handle) noexcept {
    with_autorelease_pool([=] {
        reinterpret_cast<MetalStream *>(stream_handle)->synchronize();
    });
}

void MetalDevice::dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept {
    with_autorelease_pool([&] {
        reinterpret_cast<MetalStream *>(stream_handle)->dispatch(std::move(list));
    });
}

void MetalDevice::set_dstorage_stream_log_callback(
    uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    set_stream_log_callback(stream_handle, callback);
}

DStorageFileCreationInfo MetalDevice::open_dstorage_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    if (option.access != DStorageFileAccess::ReadOnly) {
        LUISA_WARNING_WITH_LOCATION(
            "open_dstorage_file('{}') requested {} access, but this backend only "
            "opens files read-only; the open is rejected instead of being "
            "downgraded.",
            path, dstorage_file_access_name(option.access));
        return DStorageFileCreationInfo::make_invalid();
    }
    return dstorage_state()->open_file_handle(path);
}

DStorageFileCreationInfo MetalDevice::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    (void)option;
    LUISA_WARNING_WITH_LOCATION(
        "create_dstorage_file('{}', {}) is not implemented by this backend; no file "
        "was created.",
        path, initial_size_bytes);
    return DStorageFileCreationInfo::make_invalid();
}

void MetalDevice::close_dstorage_file(uint64_t file_handle) noexcept {
    dstorage_state()->close_file_handle(file_handle);
}

DStorageFileInfo MetalDevice::query_dstorage_file_info(uint64_t file_handle) const noexcept {
    // Conservative empty report; the frontend overlays its authoritative control
    // block values.
    (void)file_handle;
    return {};
}

DStoragePinnedMemoryInfo MetalDevice::pin_dstorage_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    // MTLIO reads from a caller-pinned range; the usage does not change the pin.
    (void)usage;
    return dstorage_state()->pin_host_memory(ptr, size_bytes);
}

void MetalDevice::unpin_dstorage_memory(uint64_t handle) noexcept {
    dstorage_state()->unpin_host_memory(handle);
}

DStorageHostMemoryInfo MetalDevice::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    (void)size_bytes;
    (void)option;
    LUISA_WARNING_WITH_LOCATION(
        "allocate_dstorage_host_memory is not implemented by this backend; no "
        "allocation was made.");
    return DStorageHostMemoryInfo::make_invalid();
}

void MetalDevice::free_dstorage_host_memory(uint64_t handle) noexcept {
    (void)handle;
    LUISA_WARNING_WITH_LOCATION(
        "free_dstorage_host_memory(0x{:x}): this backend never allocates host "
        "memory for direct storage.",
        handle);
}

void MetalDevice::set_dstorage_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    // The former Metal extension deliberately had a neutral no-op default.
    (void)stream_handle;
    (void)callback;
}

DStorageErrorRecord MetalDevice::poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept {
    (void)stream_handle;
    return {};
}

void MetalDevice::cancel_dstorage_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    // MTLIO exposes no matching cancellation route; retain the old neutral no-op.
    (void)stream_handle;
    (void)mask;
    (void)value;
}

DStorageQueueStatus MetalDevice::query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept {
    (void)stream_handle;
    return {};
}

DStorageStreamInfo MetalDevice::query_dstorage_stream_info(uint64_t stream_handle) const noexcept {
    (void)stream_handle;
    DStorageStreamInfo info{};
    info.type = DStorageStreamType::Upload;
    info.counters_reported = false;
    return info;
}

void MetalDevice::dstorage_compress(const void *data, size_t size_bytes,
                                    DStorageCompression algorithm,
                                    DStorageCompressionQuality quality,
                                    luisa::vector<std::byte> &result) noexcept {
    dstorage_state()->compress(data, size_bytes, algorithm, quality, result);
}

luisa::unique_ptr<DStorageCompressor> MetalDevice::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    (void)threads;
    if (algorithm != DStorageCompression::None) {
        // Only `None` is advertised; a request for a codec this backend does not
        // have fails closed instead of silently pretending a compression happened.
        return nullptr;
    }
    return luisa::make_unique<DefaultDStorageCompressor>(this, algorithm, quality);
}

ResourceCreationInfo MetalDevice::register_dstorage_buffer(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    (void)buffer_handle;
    (void)size_bytes;
    (void)type;
    LUISA_NOT_IMPLEMENTED("Metal register_dstorage_buffer");
    return ResourceCreationInfo::make_invalid();
}

void MetalDevice::unregister_dstorage_buffer(uint64_t registration_handle) noexcept {
    (void)registration_handle;
    LUISA_NOT_IMPLEMENTED("Metal unregister_dstorage_buffer");
}

}// namespace luisa::compute::metal
