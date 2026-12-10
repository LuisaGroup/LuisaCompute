// Direct-storage *download* integration test (phase 03).
//
// It exercises the device-to-host direction of `DStorageExt` on the backends
// that implement it, i.e. currently the CUDA staged engine:
//
// 1. capability/route report (`supports_download`, no native/sparse claim)
// 2. stream direction, ring geometry and `query_stream_info`
// 3. buffer -> raw pageable span (bounded readback ring + deferred host copy)
// 4. buffer -> backend-owned pinned host memory (direct D2H, no ring)
// 5. buffer -> file, fixed write, positioned grow and append
// 6. growth reservation, zero-fill of the reserved gap and commit ordering
// 7. texture -> file with the `Tight` and `RowPitchAligned256` external layouts
// 8. payload-before-event ordering (`stream << write << event.signal`)
// 9. negative capability checks (forced `Native` download stream)
//
// Backends without download support skip the device part after pinning the
// documented "no download" capability.

#include "ut/ut.hpp"
#include "test_device.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <filesystem>
#include <fstream>

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/volume.h>
#include <luisa/runtime/event.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/sparse_image.h>
#include <luisa/runtime/sparse_volume.h>
#include <luisa/runtime/sparse_heap.h>
#include <luisa/runtime/sparse_command_list.h>
#include <luisa/core/logging.h>
#include <luisa/backends/ext/dstorage_ext.hpp>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;

namespace {

constexpr uint32_t kPatternSeed = 0x9e3779b9u;
/// Byte every destination is pre-filled with, so padding/tail bytes that a
/// download fails to publish cannot pass on a zero-filled file or buffer.
constexpr uint8_t kPoison = 0x5a;

/// Page-aligned host scratch: a mutable `pin_memory(void *, size)` range only takes
/// the zero-copy import path when the pointer honours the device's minimum imported
/// host pointer alignment.
struct AlignedHostScratch {
    void *ptr{nullptr};
    explicit AlignedHostScratch(size_t size, size_t alignment = 4096u) noexcept {
#if defined(_WIN32)
        ptr = _aligned_malloc(size, alignment);
#else
        if (::posix_memalign(&ptr, alignment, size) != 0) { ptr = nullptr; }
#endif
    }
    ~AlignedHostScratch() noexcept {
        if (ptr != nullptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }
    AlignedHostScratch(AlignedHostScratch const &) = delete;
    AlignedHostScratch &operator=(AlignedHostScratch const &) = delete;
};

[[nodiscard]] luisa::vector<uint8_t> make_pattern(size_t size, uint32_t seed = kPatternSeed) noexcept {
    luisa::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        auto v = static_cast<uint32_t>(i) * 2654435761u + seed;
        data[i] = static_cast<uint8_t>((v >> 13u) ^ v);
    }
    return data;
}

[[nodiscard]] luisa::filesystem::path temp_path(luisa::string_view name) noexcept {
    auto dir = std::filesystem::temp_directory_path();
    return luisa::filesystem::path{dir / luisa::string{name}};
}

void write_host_file(luisa::filesystem::path const &path, luisa::span<const uint8_t> bytes) noexcept {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

void write_host_file_range(luisa::filesystem::path const &path, size_t offset,
                           luisa::span<const uint8_t> bytes) noexcept {
    std::fstream file{path, std::ios::binary | std::ios::in | std::ios::out};
    file.seekp(static_cast<std::streamoff>(offset));
    file.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    file.flush();
}

[[nodiscard]] luisa::vector<uint8_t> read_host_file(luisa::filesystem::path const &path) noexcept {
    std::ifstream file{path, std::ios::binary};
    return luisa::vector<uint8_t>{std::istreambuf_iterator<char>{file},
                                  std::istreambuf_iterator<char>{}};
}

[[nodiscard]] bool bytes_equal(luisa::span<const uint8_t> a,
                               luisa::span<const uint8_t> b) noexcept {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

/// Submit one sparse map/unmap operation on `stream` and wait for it.
template<typename Update>
void submit_sparse_update(Stream &stream, Update &&update) noexcept {
    SparseCommandList list;
    list << std::forward<Update>(update);
    stream << list.commit() << synchronize();
}

/// Expected bytes of one mip level in the external layout of
/// `layout`/`row_pitch`/`slice_pitch`: the tight rows of `texels` placed at the
/// layout's row pitch, every hole filled with `padding` (0 is what a correct
/// download publishes) and the trailing padding *inside* the returned size.
[[nodiscard]] luisa::vector<uint8_t> expected_texture_bytes(
    luisa::span<const uint8_t> texels, PixelStorage storage, uint32_t width,
    uint32_t height, DStorageTextureLayout layout, uint8_t padding = 0u,
    uint32_t row_pitch_bytes = 0u, uint32_t slice_pitch_bytes = 0u) noexcept {
    auto tight_row = dstorage_texture_tight_row_pitch(storage, width);
    auto rows = dstorage_texture_row_count(storage, height);
    auto row_pitch = dstorage_texture_effective_row_pitch(
        storage, width, layout, row_pitch_bytes);
    auto bytes = dstorage_texture_source_size(
        storage, uint3{width, height, 1u}, layout, row_pitch_bytes,
        slice_pitch_bytes);
    LUISA_ASSERT(texels.size() == tight_row * rows,
                 "the reference rows of a {}x{} texture are {} byte(s), got {}.",
                 width, height, tight_row * rows, texels.size());
    luisa::vector<uint8_t> out(bytes, padding);
    for (auto y = 0u; y < rows; ++y) {
        std::memcpy(out.data() + y * row_pitch,
                    texels.data() + y * tight_row, tight_row);
    }
    return out;
}

/// `expected_texture_bytes` for a `FLOAT1` image.
[[nodiscard]] luisa::vector<uint8_t> expected_float_texture_bytes(
    luisa::span<const float> texels, uint32_t width, uint32_t height,
    DStorageTextureLayout layout, uint8_t padding = 0u,
    uint32_t row_pitch_bytes = 0u, uint32_t slice_pitch_bytes = 0u) noexcept {
    return expected_texture_bytes(
        luisa::span<const uint8_t>{
            reinterpret_cast<const uint8_t *>(texels.data()),
            texels.size() * sizeof(float)},
        PixelStorage::FLOAT1, width, height, layout, padding,
        row_pitch_bytes, slice_pitch_bytes);
}

void test_download(Device &device, luisa::string_view requested_backend) {

    auto *ext = device.extension<DStorageExt>();
    if (ext == nullptr) {
        LUISA_INFO("Skipping direct-storage download test: backend '{}' has no "
                   "DStorageExt.",
                   device.backend_name());
        return;
    }
    auto caps = ext->query_capabilities();

    // ---- 1. capabilities ---------------------------------------------------
    // The test is backend-generic: every row below runs on a backend that really
    // implements the staged download engine (CUDA and Vulkan), and an upload-only
    // backend keeps failing closed instead of being silently skipped.
    if (!caps.supports_download) {
        expect(!caps.supports_zero_copy_host_download)
            << "an upload-only backend must not claim a host download route";
        expect(!caps.supports_external_host_download)
            << "an upload-only backend must not accept raw host destinations";
        expect(!caps.supports_multi_subresource_download);
        LUISA_INFO("Skipping download section: backend '{}' reports no download "
            "engine.",
            device.backend_name());
        return;
    }
    expect(caps.supports_download) << "a download engine is advertised";
    expect(caps.supports_external_host_download) << "raw/pinned destinations are accepted";
    expect(!caps.supports_native_file_upload)
        << "no native file-read engine is claimed";
    expect(!caps.supports_native_file_download)
        << "no native file-write engine is claimed";
    expect(!caps.download_hardware_direct_io) << "staged output is never hardware-direct";
    expect(!caps.upload_hardware_direct_io) << "staged input is never hardware-direct";
    expect(caps.download_staging_buffer_size != 0u) << "the ring budget is reported";
    if (requested_backend == "cuda") {
        expect(caps.supports_zero_copy_host_download) << "pinned destinations are direct D2H";
        expect(caps.supports_multi_subresource_download) << "mip chains are one copy per level";
        expect(!caps.supports_sparse_download) << "CUDA has no sparse download";
        expect(!caps.supports_device_registration) << "no native buffer registration";
    } else if (requested_backend == "vk") {
        // Vulkan: a backend-owned host allocation (and a successful
        // `VK_EXT_external_memory_host` import) is written by the copy itself.  The
        // route needs the *direct* engine, so the debug escape hatch that forces the
        // COPY-stream engine must be reflected in the capability instead of claiming
        // a zero-copy route the stream cannot take.
        auto const direct_env = std::getenv("LUISA_VK_DSTORAGE_DIRECT");
        auto const direct_enabled =
            direct_env == nullptr || !(direct_env[0] == '0' && direct_env[1] == '\0');
        expect(caps.supports_zero_copy_host_download == direct_enabled)
            << "the zero-copy host claim follows the engine that can honour it";
        expect(!caps.supports_device_registration)
            << "Vulkan has no native buffer registration";
        expect(!caps.supports_host_image_copy)
            << "VK_EXT_host_image_copy is never claimed without an implementation";
        expect(caps.download_device_offset_alignment == 4u)
            << "vkCmdCopyBuffer requires 4-byte multiples";
        // Texture / mip-chain / block-compressed sources are read back through
        // `vkCmdCopyImageToBuffer2` on the internal COPY stream, so the whole shared
        // texture matrix runs on Vulkan too, and sparse-tile downloads use the same
        // engine with the resource's own tile stride.
        expect(caps.supports_multi_subresource_download)
            << "the Vulkan engine reads back textures and mip chains";
        expect(caps.supports_sparse_download)
            << "Vulkan implements packed sparse-tile downloads";
    }

    // A backend that can download a mip chain can download one level, so this is the
    // flag every texture row below is gated on: a backend that reports it false fails
    // such a request closed instead of being probed at dispatch.
    auto const texture_download_supported = caps.supports_multi_subresource_download;

    // ---- 2. stream direction and route ------------------------------------
    auto stream = ext->create_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download});
    expect(static_cast<bool>(stream)) << "a download stream must be creatable";
    if (!stream) { return; }
    auto info = ext->query_stream_info(stream);
    expect(info.type == DStorageStreamType::Download) << "the stream reports its direction";
    expect(info.effective_download_ring_slots != 0u) << "ring slots are reported";
    expect(info.effective_download_chunk_size != 0u) << "chunk size is reported";
    expect(info.effective_download_staging_buffer_size != 0u) << "ring budget is reported";
    expect(!info.native_download_stream_registered) << "no native stream registration";
    expect(!info.native_upload_stream_registered) << "directions register independently";

    auto status0 = ext->query_queue_status(stream);
    expect(status0.pending_requests == 0u) << "a fresh stream has no backlog";
    expect(status0.available_slots == info.effective_download_ring_slots)
        << "available slots report the free ring credits";

    auto upload_stream = ext->create_stream(DStorageStreamOption{});
    expect(static_cast<bool>(upload_stream)) << "the legacy upload stream still works";
    auto upload_info = ext->query_stream_info(upload_stream);
    expect(upload_info.type == DStorageStreamType::Upload);
    expect(upload_info.effective_download_ring_slots == 0u)
        << "an upload stream has no download ring";

    // ---- 3. buffer -> raw pageable span -----------------------------------
    constexpr auto kRawSize = size_t{1u} << 20u;// split into several ring chunks
    auto pattern = make_pattern(kRawSize);
    Buffer<float> buffer = device.create_buffer<float>(kRawSize / sizeof(float));
    auto staging_stream = device.create_stream(StreamTag::COPY);
    staging_stream << buffer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kRawSize / sizeof(float)})
                   << synchronize();
    luisa::vector<uint8_t> raw_destination(kRawSize, 0xcd);
    {
        DStorageDeviceView view{buffer};
        auto command = view.copy_to(raw_destination.data(), raw_destination.size());
        stream << std::move(command) << synchronize();
    }
    expect(bytes_equal(raw_destination, pattern))
        << "a raw pageable destination must receive the exact bytes";
    expect(ext->query_queue_status(stream).pending_requests == 0u)
        << "the request retires at its final completion";

    // ---- 4. buffer -> pinned host memory ----------------------------------
    auto pinned = ext->allocate_host_memory(
        kRawSize, DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
    expect(static_cast<bool>(pinned)) << "a Download-usage host allocation is available";
    if (pinned) {
        {
            DStorageDeviceView view{buffer};
            auto command = view.copy_to(pinned);
            stream << std::move(command) << synchronize();
        }
        auto *bytes = static_cast<const uint8_t *>(pinned.native_handle());
        expect(bytes != nullptr);
        expect(bytes != nullptr && std::memcmp(bytes, pattern.data(), kRawSize) == 0)
            << "a pinned destination is written by the D2H copy itself";
    }

    // ---- 5. fixed file write ----------------------------------------------
    auto fixed_path = temp_path("lc_dstorage_download_fixed.bin");
    // The fixed write copies `buffer`, whose contents are `pattern`.
    constexpr auto kFixedSize = kRawSize;
    {
        auto file = ext->create_file(fixed_path.string(), kFixedSize);
        expect(static_cast<bool>(file)) << "create_file must return a writable handle";
        if (file) {
            expect(file.size_bytes() == kFixedSize) << "creation sets the exact size";
            expect(file.is_writable()) << "the created handle is writable";
            auto file_info = ext->query_file_info(file);
            expect(file_info.access == DStorageFileAccess::WriteOnly);
            expect(!file_info.hardware_direct_download);
            expect(file_info.selected_download_mode == DStorageFileIOMode::Auto);
            auto view = file.view();
            expect(view.is_writable());
            {
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(view);
                stream << std::move(command) << synchronize();
            }
            expect(file.size_bytes() == kFixedSize)
                << "a fixed write must not change the size";
        }
    }
    auto fixed_bytes = read_host_file(fixed_path);
    expect(fixed_bytes.size() == kRawSize)
        << "the fixed write copied the whole buffer into the created file";
    expect(bytes_equal(fixed_bytes, pattern))
        << "the fixed write must contain the exact source bytes";

    // ---- 6. append and positioned growth ----------------------------------
    auto grow_path = temp_path("lc_dstorage_download_grow.bin");
    constexpr auto kAppendSize = size_t{64u} * 1024u;
    auto append_bytes = make_pattern(kAppendSize, 0x0badc0deu);
    // The append source has to be exactly the append size: a growing write
    // reserves (and writes) the whole device source.
    Buffer<float> append_buffer = device.create_buffer<float>(kAppendSize / sizeof(float));
    staging_stream << append_buffer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(append_bytes.data()),
                          kAppendSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView append_source{append_buffer};
    {
        auto file = ext->create_file(grow_path.string(), 0u);
        expect(static_cast<bool>(file)) << "a zero-length writable file is valid";
        if (file) {
            expect(file.size_bytes() == 0u);
            expect(file.view().size_bytes() == 0u)
                << "a zero-length view is legal but empty";
            auto request_a = file.append_from(append_source);
            auto receipt_a = request_a.receipt;
            stream << std::move(request_a.command) << synchronize();
            expect(receipt_a->complete()) << "the first append completes";
            expect(receipt_a->offset_bytes() == 0u) << "the first append lands at 0";
            expect(receipt_a->committed_size() == kAppendSize)
                << "the append commits its frontier";
            expect(file.size_bytes() == kAppendSize) << "the shared control block grew";

                auto request_b = file.append_from(append_source);
                auto receipt_b = request_b.receipt;
                stream << std::move(request_b.command) << synchronize();
                expect(receipt_b->offset_bytes() == kAppendSize)
                    << "the second append continues at the frontier";
                expect(file.size_bytes() == 2u * kAppendSize);

                // Poison the physical tail through another handle without telling
                // the backend's size snapshot. Preparing the later growth therefore
                // cannot pass the zero-gap check merely through OS sparse zero fill.
                luisa::vector<uint8_t> physical_tail(3u * kAppendSize, kPoison);
                write_host_file_range(grow_path, 2u * kAppendSize, physical_tail);

                // Positioned growth with a gap: the gap must read as zeros and the
            // frontier must still commit.
            constexpr auto kGapOffset = size_t{4u} * kAppendSize;
            auto request_c = file.copy_from(kGapOffset, append_source);
            expect(request_c != nullptr) << "a positioned grow is manufacturable";
            if (request_c) {
                stream << std::move(request_c) << synchronize();
                expect(file.size_bytes() == kGapOffset + kAppendSize)
                    << "the gap commits the positioned frontier";
            }
        }
    }
    auto grow_bytes = read_host_file(grow_path);
    expect(grow_bytes.size() == 5u * kAppendSize) << "the grown file has the reserved size";
    if (grow_bytes.size() == 5u * kAppendSize) {
        expect(bytes_equal(luisa::span<const uint8_t>{grow_bytes.data(), kAppendSize}, append_bytes))
            << "the first append wrote the exact bytes";
        expect(bytes_equal(luisa::span<const uint8_t>{grow_bytes.data() + kAppendSize, kAppendSize}, append_bytes))
            << "the second append wrote the exact bytes";
        auto gap_ok = true;
        for (auto i = 2u * kAppendSize; i < 4u * kAppendSize; ++i) {
            if (grow_bytes[i] != 0u) {
                gap_ok = false;
                break;
            }
        }
        expect(gap_ok) << "the reserved gap is zero-filled";
        expect(bytes_equal(luisa::span<const uint8_t>{grow_bytes.data() + 4u * kAppendSize, kAppendSize}, append_bytes))
            << "the positioned grow wrote the exact bytes";
    }

    // ---- 6b. configured ring geometry, batching and capacity backpressure ---
    auto small_stream = ext->create_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download,
        .download_staging_buffer_size = 256u * 1024u,
        .download_queue_capacity = 8u,
        .download_chunk_size = 64u * 1024u,
        .download_ring_slots = 4u});
    expect(static_cast<bool>(small_stream)) << "a sized download stream is creatable";
    if (small_stream) {
        auto small_info = ext->query_stream_info(small_stream);
        expect(small_info.effective_download_ring_slots == 4u)
            << "download_ring_slots is honoured";
        expect(small_info.effective_download_chunk_size == 64u * 1024u)
            << "download_chunk_size is honoured";
        expect(small_info.effective_download_queue_capacity == 8u)
            << "download_queue_capacity is honoured";
        expect(small_info.effective_download_staging_buffer_size == 256u * 1024u)
            << "download_staging_buffer_size is honoured";
        expect(ext->query_queue_status(small_stream).available_slots == 4u)
            << "free credits equal the ring slots";
        // A 2 MiB source on a 64 KiB ring is split into many chunks and has to
        // pipeline: the host stage of chunk N runs while chunk N+1 is copied.
        constexpr auto kBigSize = size_t{2u} * 1024u * 1024u;
        auto big_pattern = make_pattern(kBigSize, 0xabcdef01u);
        Buffer<float> big_buffer = device.create_buffer<float>(kBigSize / sizeof(float));
        staging_stream << big_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(big_pattern.data()),
                              kBigSize / sizeof(float)})
                       << synchronize();
        luisa::vector<uint8_t> big_destination(kBigSize, 0xee);
        {
            DStorageDeviceView big_view{big_buffer};
            auto command = big_view.copy_to(big_destination.data(), big_destination.size());
            small_stream << std::move(command) << synchronize();
        }
        expect(bytes_equal(big_destination, big_pattern))
            << "a multi-chunk download keeps the byte order";
        expect(ext->query_queue_status(small_stream).pending_requests == 0u)
            << "all chunks retire";

        // Many queued writes: more than `download_queue_capacity` operations must
        // apply backpressure instead of allocating without bound.
        auto batch_path = temp_path("lc_dstorage_download_batch.bin");
        constexpr auto kEntrySize = size_t{64u} * 1024u;
        constexpr auto kEntries = 12u;
        auto batch_file = ext->create_file(batch_path.string(), kEntrySize * kEntries);
        expect(static_cast<bool>(batch_file));
        if (batch_file) {
            DStorageWriteBatchBuilder builder;
            builder.set_flush_on_completion(true);
            auto batch_view = batch_file.view();
            // Twelve descriptors, each one chunk of the append buffer, into
            // disjoint fixed ranges of the created file.
            DStorageDeviceView entry_source{append_buffer};
            for (auto i = 0u; i < kEntries; ++i) {
                auto view = batch_view.subview(i * kEntrySize, kEntrySize);
                builder.add_fixed(entry_source, view);
            }
            auto batch = builder.build();
            expect(batch->size() == kEntries) << "the batch carries every descriptor";
            small_stream << std::move(batch) << synchronize();
            expect(ext->query_queue_status(small_stream).pending_requests == 0u)
                << "every batch entry retired";
        }
        auto batch_bytes = read_host_file(batch_path);
        auto batch_ok = batch_bytes.size() == kEntrySize * kEntries;
        for (auto i = 0u; batch_ok && i < kEntries; ++i) {
            batch_ok = bytes_equal(
                luisa::span<const uint8_t>{batch_bytes.data() + i * kEntrySize, kEntrySize},
                append_bytes);
        }

        if (texture_download_supported) {
        // ---- 6c. a texture larger than one ring chunk on the small ring -----
        // 400 FLOAT1 texels are a 1600-byte tight row, so a 64 KiB chunk ends in
        // the middle of a row: the engine has to split the row itself (and, for
        // the padded layout, keep every 1792-byte row whole).
        constexpr auto kBigTexWidth = 400u;
        constexpr auto kBigTexHeight = 512u;
        luisa::vector<float> big_texels(size_t{kBigTexWidth} * kBigTexHeight);
        for (auto i = 0u; i < big_texels.size(); ++i) {
            big_texels[i] = static_cast<float>(i) * 1.5f - 7.0f;
        }
        Image<float> big_tex = device.create_image<float>(
            PixelStorage::FLOAT1, kBigTexWidth, kBigTexHeight);
        staging_stream << big_tex.copy_from(luisa::span<const float>{
                              big_texels.data(), big_texels.size()})
                       << synchronize();
        for (auto layout : {DStorageTextureLayout::Tight,
                            DStorageTextureLayout::RowPitchAligned256}) {
            auto expected = expected_float_texture_bytes(
                big_texels, kBigTexWidth, kBigTexHeight, layout);
            expect(expected.size() > small_info.effective_download_chunk_size)
                << "the texture has to be larger than one ring chunk";
            luisa::vector<uint8_t> destination(expected.size(), kPoison);
            {
                DStorageDeviceView source{big_tex, layout};
                auto command = source.copy_to(destination.data(), destination.size());
                small_stream << std::move(command) << synchronize();
            }
            expect(bytes_equal(destination, expected))
                << "a texture larger than one ring chunk must keep its rows";
            expect(ext->query_queue_status(small_stream).pending_requests == 0u)
                << "every texture chunk retired";
        }

        }
        // ---- 6d. two multi-chunk appends in one submission -------------------
        auto grow_multi_path = temp_path("lc_dstorage_download_grow_multi.bin");
        constexpr auto kAppendChunk = size_t{256u} * 1024u;
        auto append_first = make_pattern(kAppendChunk, 0x11111111u);
        auto append_second = make_pattern(kAppendChunk, 0x22222222u);
        Buffer<float> append_first_buffer = device.create_buffer<float>(kAppendChunk / sizeof(float));
        Buffer<float> append_second_buffer = device.create_buffer<float>(kAppendChunk / sizeof(float));
        staging_stream << append_first_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(append_first.data()),
                              kAppendChunk / sizeof(float)})
                       << append_second_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(append_second.data()),
                              kAppendChunk / sizeof(float)})
                       << synchronize();
        {
            auto file = ext->create_file(grow_multi_path.string(), 0u);
            expect(static_cast<bool>(file)) << "a multi-chunk growth file is creatable";
            if (file) {
                DStorageDeviceView first_source{append_first_buffer};
                DStorageDeviceView second_source{append_second_buffer};
                auto request_a = file.append_from(first_source);
                auto request_b = file.append_from(second_source);
                DStorageDeviceView empty_source{append_first_buffer.view(0u, 0u)};
                auto request_empty = file.append_from(empty_source);
                auto receipt_a = request_a.receipt;
                auto receipt_b = request_b.receipt;
                auto receipt_empty = request_empty.receipt;
                expect(receipt_a->pending() && receipt_b->pending() && receipt_empty->pending())
                    << "all append receipts start pending";
                expect(receipt_a->size_bytes() == kAppendChunk);
                // One submission, one synchronize: the second append is encoded
                // while the first one is still in flight, and each of them is
                // split over four 64 KiB ring chunks.
                small_stream << std::move(request_a.command)
                             << std::move(request_b.command)
                             << std::move(request_empty.command) << synchronize();
                expect(receipt_a->complete()) << "the first multi-chunk append completes";
                expect(receipt_b->complete()) << "the second multi-chunk append completes";
                expect(receipt_empty->complete())
                    << "a zero append completes after its ordered predecessors";
                expect(receipt_a->offset_bytes() == 0u) << "the first append starts at 0";
                expect(receipt_b->offset_bytes() == kAppendChunk)
                    << "the second append continues at the frontier";
                expect(receipt_a->committed_size() == kAppendChunk);
                expect(receipt_b->committed_size() == 2u * kAppendChunk);
                expect(receipt_empty->offset_bytes() == 2u * kAppendChunk)
                    << "a zero append uses but does not advance the reservation frontier";
                expect(receipt_empty->committed_size() == 2u * kAppendChunk);
                expect(file.size_bytes() == 2u * kAppendChunk)
                    << "both reservations are committed";
                auto grown_info = ext->query_file_info(file);
                expect(grown_info.committed_logical_size == 2u * kAppendChunk)
                    << "the file report exposes the committed watermark";
                expect(grown_info.reserved_size == 2u * kAppendChunk)
                    << "no reservation is left pending after both commits";
                expect(!grown_info.growth_failed)
                    << "a successful append must not poison growth";
            }
        }
        auto grow_multi_bytes = read_host_file(grow_multi_path);
        expect(grow_multi_bytes.size() == 2u * kAppendChunk);
        if (grow_multi_bytes.size() == 2u * kAppendChunk) {
            expect(bytes_equal(luisa::span<const uint8_t>{
                                   grow_multi_bytes.data(), kAppendChunk},
                               append_first))
                << "the first multi-chunk append wrote the exact bytes";
            expect(bytes_equal(luisa::span<const uint8_t>{
                                   grow_multi_bytes.data() + kAppendChunk, kAppendChunk},
                               append_second))
                << "the second multi-chunk append wrote the exact bytes";
        }
    }

    // The texture / mip-chain / block-compressed rows need a texture readback engine; a
    // backend that reports `supports_multi_subresource_download == false` fails such a
    // request closed, so the rows are skipped instead of asserting on a route the
    // backend explicitly does not claim.
    if (!texture_download_supported) {
        LUISA_INFO("Skipping the texture/mip/BC download rows: backend '{}' does not "
                   "report a texture readback engine.",
                   device.backend_name());
    }
    if (texture_download_supported) {
    // ---- 7. texture -> file, tight and pitch-aligned layouts ---------------
    constexpr auto kWidth = 64u;
    constexpr auto kHeight = 32u;
    luisa::vector<float> texels(kWidth * kHeight);
    for (auto i = 0u; i < texels.size(); ++i) {
        texels[i] = static_cast<float>(i) * 0.5f;
    }
    Image<float> image = device.create_image<float>(PixelStorage::FLOAT1, kWidth, kHeight);
    staging_stream << image.copy_from(luisa::span<const float>{texels.data(), texels.size()})
                   << synchronize();
    auto check_texture_layout = [&](DStorageTextureLayout layout, const char *suffix) noexcept {
        auto path = temp_path(luisa::format("lc_dstorage_download_tex_{}.bin", suffix));
        auto expected = expected_float_texture_bytes(texels, kWidth, kHeight, layout);
        auto file = ext->create_file(path.string(), expected.size());
        expect(static_cast<bool>(file)) << "a texture output file is creatable";
        if (!file) { return; }
        {
            DStorageDeviceView source{image, layout};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the external layout sizes the request";
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, expected))
            << "the texture download must match the external layout bytes";
        // The file is still open, so it cannot be removed on Windows yet.
        LUISA_INFO("Texture ({}) download wrote {} byte(s) to '{}'.",
                   suffix, bytes.size(), path.string());
    };
    check_texture_layout(DStorageTextureLayout::Tight, "tight");
    check_texture_layout(DStorageTextureLayout::RowPitchAligned256, "aligned256");

    // A mip chain is one request: the levels are packed in ascending order, so
    // `supports_multi_subresource_download` is only claimed if that works.
    constexpr auto kMipWidth = 32u;
    constexpr auto kMipHeight = 16u;
    constexpr auto kMipLevels = 2u;
    luisa::vector<float> mip_texels(kMipWidth * kMipHeight);
    for (auto i = 0u; i < mip_texels.size(); ++i) {
        mip_texels[i] = static_cast<float>(i) * 0.25f;
    }
    Image<float> mip_image = device.create_image<float>(
        PixelStorage::FLOAT1, kMipWidth, kMipHeight, kMipLevels);
    staging_stream << mip_image.copy_from(luisa::span<const float>{mip_texels.data(), mip_texels.size()})
                   << synchronize();
    auto check_mip_chain = [&](DStorageTextureLayout layout, const char *suffix) noexcept {
        // The level-1 contents are not something the upload generated, so the
        // *packing* is verified without assuming them: the two-level request must
        // equal the concatenation of the single-level requests, in ascending
        // order, and the level-0 region must be the base level's external bytes.
        auto write_download = [&](DStorageDeviceView const &source,
                                  luisa::string_view name) noexcept {
            auto path = temp_path(luisa::format("lc_dstorage_download_{}.bin", name));
            auto file = ext->create_file(path.string(), source.required_destination_size_bytes());
            expect(static_cast<bool>(file)) << "a mip-chain output file is creatable";
            if (!file) { return luisa::vector<uint8_t>{}; }
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
            return read_host_file(path);
        };
        auto whole = DStorageDeviceView::mips(mip_image, 0u, kMipLevels, layout);
        auto level0 = DStorageDeviceView::mips(mip_image, 0u, 1u, layout);
        auto level1 = DStorageDeviceView::mips(mip_image, 1u, 1u, layout);
        auto bytes_whole = write_download(whole, luisa::format("mips_{}_all", suffix));
        auto bytes_l0 = write_download(level0, luisa::format("mips_{}_l0", suffix));
        auto bytes_l1 = write_download(level1, luisa::format("mips_{}_l1", suffix));
        expect(bytes_l0.size() + bytes_l1.size() == bytes_whole.size())
            << "a mip chain is the packed concatenation of its levels";
        expect(bytes_whole.size() >= bytes_l0.size() &&
               std::memcmp(bytes_whole.data(), bytes_l0.data(), bytes_l0.size()) == 0)
            << "the base level comes first";
        expect(bytes_whole.size() >= bytes_l0.size() + bytes_l1.size() &&
               std::memcmp(bytes_whole.data() + bytes_l0.size(), bytes_l1.data(),
                           bytes_l1.size()) == 0)
            << "the levels are packed in ascending order without a gap";
        auto expected_base = expected_float_texture_bytes(
            luisa::span<const float>{mip_texels.data(), kMipWidth * kMipHeight},
            kMipWidth, kMipHeight, layout);
        expect(bytes_equal(bytes_l0, expected_base))
            << "the base level keeps its external layout";
    };
    check_mip_chain(DStorageTextureLayout::Tight, "tight");
    check_mip_chain(DStorageTextureLayout::RowPitchAligned256, "aligned256");

    // ---- 7b. non-256-aligned rows over pre-poisoned destinations -----------
    // 60 FLOAT1 texels are a 240-byte tight row, so `RowPitchAligned256` really
    // pads (256 vs 240) and the external layout ends 245 bytes after the last
    // copied byte.  Every destination is poisoned with 0x5a *before* the
    // download, so padding (and the trailing tail) that the engine does not
    // overwrite fails this check instead of passing on the OS zero-fill of a
    // fresh file.
    constexpr auto kPadWidth = 60u;
    constexpr auto kPadHeight = 33u;
    luisa::vector<float> pad_texels(size_t{kPadWidth} * kPadHeight);
    for (auto i = 0u; i < pad_texels.size(); ++i) {
        pad_texels[i] = static_cast<float>(i) * 0.75f - 3.0f;
    }
    Image<float> pad_image = device.create_image<float>(
        PixelStorage::FLOAT1, kPadWidth, kPadHeight);
    staging_stream << pad_image.copy_from(luisa::span<const float>{
                          pad_texels.data(), pad_texels.size()})
                   << synchronize();
    auto pad_texel_bytes = luisa::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(pad_texels.data()),
        pad_texels.size() * sizeof(float)};
    auto check_padded_output = [&](DStorageTextureLayout layout, uint32_t custom_row_pitch,
                                   const char *suffix) noexcept {
        auto expected = expected_texture_bytes(
            pad_texel_bytes, PixelStorage::FLOAT1, kPadWidth, kPadHeight,
            layout, 0u, custom_row_pitch, 0u);
        auto poisoned = luisa::vector<uint8_t>(expected.size(), kPoison);
        // (a) file destination
        auto path = temp_path(luisa::format("lc_dstorage_download_pad_{}.bin", suffix));
        auto file = ext->create_file(path.string(), expected.size());
        expect(static_cast<bool>(file)) << "a padded texture output file is creatable";
        if (file) {
            // Poison the whole range through a second handle: the file is created
            // zero filled, so only the download itself can produce the zeros the
            // comparison below expects.
            write_host_file(path, luisa::span<const uint8_t>{poisoned});
            DStorageDeviceView source{pad_image, layout, custom_row_pitch, 0u};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the external layout sizes the request";
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, expected))
            << "a file download must zero the whole external layout ("
            << suffix << ")";
        // (b) raw pageable destination
        {
            luisa::vector<uint8_t> raw(poisoned);
            DStorageDeviceView source{pad_image, layout, custom_row_pitch, 0u};
            auto command = source.copy_to(raw.data(), raw.size());
            stream << std::move(command) << synchronize();
            expect(bytes_equal(raw, expected))
                << "a raw download must zero the whole external layout ("
                << suffix << ")";
        }
        // (c) pinned destination (the zeroing must be stream ordered there, not a
        // host memset of caller memory)
        auto pinned_out = ext->allocate_host_memory(
            expected.size(), DStorageHostMemoryOption{
                                 .usage = DStorageHostMemoryUsage::Download});
        expect(static_cast<bool>(pinned_out))
            << "a padded pinned output range is allocatable";
        if (pinned_out) {
            std::memcpy(pinned_out.native_handle(), poisoned.data(), poisoned.size());
            DStorageDeviceView source{pad_image, layout, custom_row_pitch, 0u};
            auto command = source.copy_to(pinned_out);
            stream << std::move(command) << synchronize();
            auto *got = static_cast<const uint8_t *>(pinned_out.native_handle());
            expect(got != nullptr &&
                   std::memcmp(got, expected.data(), expected.size()) == 0)
                << "a pinned download must zero the whole external layout ("
                << suffix << ")";
        }
    };
    check_padded_output(DStorageTextureLayout::Tight, 0u, "tight");
    check_padded_output(DStorageTextureLayout::RowPitchAligned256, 0u, "aligned256");
    // A caller-specified row pitch (`Custom`) is honoured, with the extra bytes
    // between the rows zeroed as well.
    check_padded_output(DStorageTextureLayout::Custom, 288u, "custom288");

    // ---- 7c. block-compressed output ------------------------------------
    // A BC7 plane has one *source* row per block row: 100x64 texels are 25x16
    // blocks, i.e. 16 rows of 400 bytes (512 for the aligned layout) instead of
    // 64 rows of texels.  Sizing the copy by the texel height would read past the
    // end of the external layout, and a padded layout would leave 112 bytes of
    // every row unzeroed.
    constexpr auto kBcWidth = 100u;
    constexpr auto kBcHeight = 64u;
    auto bc_tight_row = dstorage_texture_tight_row_pitch(PixelStorage::BC7, kBcWidth);
    auto bc_rows = dstorage_texture_row_count(PixelStorage::BC7, kBcHeight);
    expect(bc_rows == kBcHeight / 4u) << "a BC plane has one row per block row";
    expect(bc_tight_row == (kBcWidth / 4u) * 16u)
        << "a BC7 block row is 16 bytes per block";
    luisa::vector<uint8_t> bc_blocks(bc_tight_row * bc_rows);
    for (auto i = 0u; i < bc_blocks.size(); ++i) {
        bc_blocks[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
    }
    Image<float> bc_image = device.create_image<float>(
        PixelStorage::BC7, kBcWidth, kBcHeight);
    staging_stream << bc_image.copy_from(luisa::span<const uint8_t>{
                          bc_blocks.data(), bc_blocks.size()})
                   << synchronize();
    auto check_block_layout = [&](DStorageTextureLayout layout, const char *suffix) noexcept {
        auto expected = expected_texture_bytes(
            luisa::span<const uint8_t>{bc_blocks.data(), bc_blocks.size()},
            PixelStorage::BC7, kBcWidth, kBcHeight, layout);
        auto path = temp_path(luisa::format("lc_dstorage_download_bc7_{}.bin", suffix));
        auto file = ext->create_file(path.string(), expected.size());
        expect(static_cast<bool>(file)) << "a block-compressed output file is creatable";
        if (!file) { return; }
        luisa::vector<uint8_t> poisoned(expected.size(), kPoison);
        write_host_file(path, luisa::span<const uint8_t>{poisoned});
        {
            DStorageDeviceView source{bc_image, layout};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the block-row layout sizes the request";
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, expected))
            << "a block-compressed download must move block rows and zero the row "
               "padding ("
            << suffix << ")";
    };
    check_block_layout(DStorageTextureLayout::Tight, "tight");
    check_block_layout(DStorageTextureLayout::RowPitchAligned256, "aligned256");
    // A block-aligned sub-region (32x32 texels = 8x8 blocks at block (8, 8)) in
    // the tight layout: the copy has to start at block byte 8 * 16 and block row
    // 8.  A region offset that is not block aligned is a fatal contract error in
    // the backend and is therefore not exercised here.
    {
        constexpr auto kRegionBlocks = 8u;
        constexpr auto kRegionBlockOffset = 8u;
        constexpr auto kBlockBytes = 16u;
        luisa::vector<uint8_t> region_expected(
            kRegionBlocks * kBlockBytes * kRegionBlocks);
        for (auto j = 0u; j < kRegionBlocks; ++j) {
            std::memcpy(region_expected.data() + j * kRegionBlocks * kBlockBytes,
                        bc_blocks.data() +
                            (kRegionBlockOffset + j) * bc_tight_row +
                            kRegionBlockOffset * kBlockBytes,
                        kRegionBlocks * kBlockBytes);
        }
        auto path = temp_path("lc_dstorage_download_bc7_region.bin");
        auto file = ext->create_file(path.string(), region_expected.size());
        expect(static_cast<bool>(file)) << "a block-region output file is creatable";
        if (file) {
            luisa::vector<uint8_t> poisoned(region_expected.size(), kPoison);
            write_host_file(path, luisa::span<const uint8_t>{poisoned});
            auto region = uint2{kRegionBlocks * 4u, kRegionBlocks * 4u};
            auto region_offset = uint2{kRegionBlockOffset * 4u, kRegionBlockOffset * 4u};
            DStorageDeviceView source{bc_image, region_offset, region, 0u,
                                      DStorageTextureLayout::Tight};
            expect(source.required_destination_size_bytes() == region_expected.size());
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, region_expected))
            << "a block-aligned sub-region must be read from whole block rows";
    }
    // A BC1 row larger than one slot forces a split in external-byte space.
    // The second chunk must convert its byte offset to a *texel* offset, and the
    // non-block-wide mip edge must clamp the final image extent instead of
    // rounding it beyond the subresource.
    {
        constexpr auto kWideBcWidth = 4093u;
        constexpr auto kWideBcHeight = 4u;
        auto const wide_row = dstorage_texture_tight_row_pitch(
            PixelStorage::BC1, kWideBcWidth);
        auto const wide_rows = dstorage_texture_row_count(
            PixelStorage::BC1, kWideBcHeight);
        expect(wide_row == 8192u && wide_rows == 1u)
            << "the BC1 split-row fixture has two 4 KiB chunks";
        luisa::vector<uint8_t> wide_blocks(wide_row * wide_rows);
        for (auto i = 0u; i < wide_blocks.size(); ++i) {
            wide_blocks[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xffu);
        }
        auto wide_image = device.create_image<float>(
            PixelStorage::BC1, kWideBcWidth, kWideBcHeight);
        staging_stream << wide_image.copy_from(luisa::span<const uint8_t>{
                              wide_blocks.data(), wide_blocks.size()})
                       << synchronize();
        auto split_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 8192u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 2u});
        luisa::vector<uint8_t> destination(wide_blocks.size(), kPoison);
        DStorageDeviceView source{wide_image};
        auto command = source.copy_to(destination.data(), destination.size());
        split_stream << std::move(command) << synchronize();
        auto complete_blocks_equal = true;
        constexpr auto bc1_block_bytes = 8u;
        for (auto row = 0u; row < wide_rows; ++row) {
            auto const block_count = wide_row / bc1_block_bytes;
            for (auto block = 0u; block + 1u < block_count; ++block) {
                auto const offset = row * wide_row + block * bc1_block_bytes;
                complete_blocks_equal &=
                    std::memcmp(destination.data() + offset,
                                wide_blocks.data() + offset,
                                bc1_block_bytes) == 0;
            }
        }
        // Texels outside the image in the final partial block have no portable
        // bit-pattern contract.  Every complete block must nevertheless match,
        // including those in the second slot.
        expect(complete_blocks_equal)
            << "a split BC1 row must use texel offsets and preserve every complete block";
    }
    if (requested_backend == "vk") {
        // The same clipping rule applies to block rows: 66 texel rows produce
        // 17 external BC7 rows, but Vulkan's final image extent must be 66, not 68.
        constexpr auto kEdgeBcHeight = 66u;
        auto const edge_rows = dstorage_texture_row_count(
            PixelStorage::BC7, kEdgeBcHeight);
        luisa::vector<uint8_t> edge_blocks(bc_tight_row * edge_rows);
        for (auto i = 0u; i < edge_blocks.size(); ++i) {
            edge_blocks[i] = static_cast<uint8_t>((i * 29u + 5u) & 0xffu);
        }
        auto edge_image = device.create_image<float>(
            PixelStorage::BC7, kBcWidth, kEdgeBcHeight);
        staging_stream << edge_image.copy_from(luisa::span<const uint8_t>{
                              edge_blocks.data(), edge_blocks.size()})
                       << synchronize();
        luisa::vector<uint8_t> destination(edge_blocks.size(), kPoison);
        DStorageDeviceView source{edge_image, DStorageTextureLayout::Tight};
        auto command = source.copy_to(destination.data(), destination.size());
        stream << std::move(command) << synchronize();
        auto const complete_row_count = kEdgeBcHeight / 4u;
        expect(std::memcmp(destination.data(), edge_blocks.data(),
                           complete_row_count * bc_tight_row) == 0)
            << "a bottom-edge BC7 copy must clamp its block-row image extent";
    }

    // ---- 7d. custom layouts whose pitches are not Vulkan-expressible --------
    // A `Custom` row/slice pitch that is not a 4-byte multiple cannot be described
    // by a `VkBufferImageCopy2::bufferOffset` grid, so the engine has to record one
    // *tight* copy and re-pitch it on the host (the planner contract).  61 R8 texels
    // are a 61-byte tight row and a 61-byte custom row pitch, i.e. neither the row
    // nor the slice start is 4-byte aligned.
    {
        constexpr auto kOddWidth = 61u;
        constexpr auto kOddHeight = 17u;
        constexpr auto kOddDepth = 3u;
        auto odd_tight_row = dstorage_texture_tight_row_pitch(PixelStorage::BYTE1, kOddWidth);
        auto odd_rows = dstorage_texture_row_count(PixelStorage::BYTE1, kOddHeight);
        expect(odd_tight_row % 4u != 0u)
            << "the unaligned row pitch really is not a 4-byte multiple";
        luisa::vector<uint8_t> odd_texels(odd_tight_row * odd_rows);
        for (auto i = 0u; i < odd_texels.size(); ++i) {
            odd_texels[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
        }
        Image<float> odd_image = device.create_image<float>(
            PixelStorage::BYTE1, kOddWidth, kOddHeight);
        staging_stream << odd_image.copy_from(luisa::span<const uint8_t>{
                              odd_texels.data(), odd_texels.size()})
                       << synchronize();
        // (a) 2D image, custom row pitch equal to the tight (unaligned) row.
        {
            auto expected = expected_texture_bytes(
                luisa::span<const uint8_t>{odd_texels.data(), odd_texels.size()},
                PixelStorage::BYTE1, kOddWidth, kOddHeight,
                DStorageTextureLayout::Custom, 0u, kOddWidth, 0u);
            auto path = temp_path("lc_dstorage_download_odd_row.bin");
            auto file = ext->create_file(path.string(), expected.size());
            expect(static_cast<bool>(file))
                << "an unaligned custom output file is creatable";
            if (file) {
                write_host_file(path, luisa::span<const uint8_t>{
                                          luisa::vector<uint8_t>(expected.size(), kPoison)});
                DStorageDeviceView source{odd_image, DStorageTextureLayout::Custom,
                                          kOddWidth, 0u};
                expect(source.required_destination_size_bytes() == expected.size())
                    << "the unaligned custom layout sizes the request";
                auto command = source.copy_to(file.view());
                stream << std::move(command) << synchronize();
                auto bytes = read_host_file(path);
                expect(bytes_equal(bytes, expected))
                    << "a custom row pitch that is not a 4-byte multiple must be "
                       "re-pitched on the host, not rejected";
            }
        }
        // (b) 3D volume with an unaligned slice pitch (`row_pitch * rows + 5`).
        constexpr auto kOddSlicePitch = uint32_t{61u * 17u + 5u};
        luisa::vector<uint8_t> odd_volume_texels(
            size_t{kOddWidth} * kOddHeight * kOddDepth);
        for (auto i = 0u; i < odd_volume_texels.size(); ++i) {
            odd_volume_texels[i] = static_cast<uint8_t>((i * 97u + 3u) & 0xffu);
        }
        Volume<float> odd_volume = device.create_volume<float>(
            PixelStorage::BYTE1, kOddWidth, kOddHeight, kOddDepth);
        staging_stream << odd_volume.copy_from(luisa::span<const uint8_t>{
                              odd_volume_texels.data(), odd_volume_texels.size()})
                       << synchronize();
        {
            auto eff_row = dstorage_texture_effective_row_pitch(
                PixelStorage::BYTE1, kOddWidth, DStorageTextureLayout::Custom, 0u);
            auto eff_slice = dstorage_texture_effective_slice_pitch(
                PixelStorage::BYTE1, uint2{kOddWidth, kOddHeight},
                DStorageTextureLayout::Custom, 0u, kOddSlicePitch);
            auto total = dstorage_texture_source_size(
                PixelStorage::BYTE1, uint3{kOddWidth, kOddHeight, kOddDepth},
                DStorageTextureLayout::Custom, 0u, kOddSlicePitch);
            expect(kOddSlicePitch % 4u != 0u)
                << "the unaligned slice pitch really is not a 4-byte multiple";
            luisa::vector<uint8_t> expected(total, 0u);
            for (auto z = 0u; z < kOddDepth; ++z) {
                for (auto y = 0u; y < odd_rows; ++y) {
                    std::memcpy(expected.data() + z * eff_slice + y * eff_row,
                                odd_volume_texels.data() + (z * odd_rows + y) * odd_tight_row,
                                odd_tight_row);
                }
            }
            luisa::vector<uint8_t> destination(expected.size(), kPoison);
            DStorageDeviceView source{odd_volume, DStorageTextureLayout::Custom,
                                      0u, kOddSlicePitch};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the unaligned custom slice pitch sizes the request";
            auto command = source.copy_to(destination.data(), destination.size());
            stream << std::move(command) << synchronize();
            expect(bytes_equal(destination, expected))
                << "an unaligned custom slice pitch must be re-pitched on the host";
        }

        // ---- 7e. custom slice gap: gap-only chunk windows -------------------
        // `slice_pitch` = 8 KiB with 128 bytes of real data per slice leaves an
        // 8064-byte hole after every slice.  A 4 KiB readback chunk therefore has
        // windows that contain only hole, which must be published as *zeros* and must
        // not emit an image copy at all (a copy there would read the next slice into
        // the wrong slot offset).  The destination is pre-poisoned, so a gap the
        // engine forgets to zero fails the comparison.
        constexpr auto kGapSliceWidth = 8u;
        constexpr auto kGapSliceHeight = 4u;
        constexpr auto kGapSliceDepth = 3u;
        constexpr auto kGapSlicePitch = uint32_t{8192u};
        auto gap_tight_row = dstorage_texture_tight_row_pitch(
            PixelStorage::FLOAT1, kGapSliceWidth);
        auto gap_rows = dstorage_texture_row_count(
            PixelStorage::FLOAT1, kGapSliceHeight);
        luisa::vector<float> gap_volume_texels(
            size_t{kGapSliceWidth} * kGapSliceHeight * kGapSliceDepth);
        for (auto i = 0u; i < gap_volume_texels.size(); ++i) {
            gap_volume_texels[i] = static_cast<float>(i) * 1.25f - 9.0f;
        }
        Volume<float> gap_volume = device.create_volume<float>(
            PixelStorage::FLOAT1, kGapSliceWidth, kGapSliceHeight, kGapSliceDepth);
        staging_stream << gap_volume.copy_from(luisa::span<const float>{
                              gap_volume_texels.data(), gap_volume_texels.size()})
                       << synchronize();
        {
            luisa::vector<uint8_t> gap_expected(
                size_t{kGapSlicePitch} * kGapSliceDepth, 0u);
            for (auto z = 0u; z < kGapSliceDepth; ++z) {
                std::memcpy(gap_expected.data() + z * kGapSlicePitch,
                            gap_volume_texels.data() + z * kGapSliceWidth * kGapSliceHeight,
                            gap_tight_row * gap_rows);
            }
            auto gap_path = temp_path("lc_dstorage_download_slice_gap.bin");
            auto gap_file = ext->create_file(gap_path.string(), gap_expected.size());
            expect(static_cast<bool>(gap_file))
                << "a custom-slice-gap output file is creatable";
            // A 4 KiB chunk turns every hole into a window of its own.
            auto gap_stream = ext->create_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = 8u * 1024u,
                .download_chunk_size = 4096u,
                .download_ring_slots = 2u});
            expect(static_cast<bool>(gap_stream))
                << "a 4 KiB-chunk download stream is creatable";
            if (gap_file && gap_stream) {
                write_host_file(gap_path, luisa::span<const uint8_t>{
                                              luisa::vector<uint8_t>(
                                                  gap_expected.size(), kPoison)});
                DStorageDeviceView source{gap_volume, DStorageTextureLayout::Custom,
                                          0u, kGapSlicePitch};
                expect(source.required_destination_size_bytes() == gap_expected.size())
                    << "the slice-gap layout sizes the request";
                auto command = source.copy_to(gap_file.view());
                gap_stream << std::move(command) << synchronize();
                auto bytes = read_host_file(gap_path);
                expect(bytes_equal(bytes, gap_expected))
                    << "a custom slice gap must be published as zeros, not as an "
                       "out-of-region copy";
            }
            // The same request into a pre-poisoned raw destination.
            luisa::vector<uint8_t> gap_raw(gap_expected.size(), kPoison);
            {
                DStorageDeviceView source{gap_volume, DStorageTextureLayout::Custom,
                                          0u, kGapSlicePitch};
                auto command = source.copy_to(gap_raw.data(), gap_raw.size());
                stream << std::move(command) << synchronize();
            }
            expect(bytes_equal(gap_raw, gap_expected))
                << "a custom slice gap must be zero over a poisoned raw destination";
        }

        // ---- 7f. block-compressed extents that the copy cannot express ------
        // A 5x5 BC7 region at (0, 0) of a 100x64 mip is accepted by the frontend and
        // the planner, but `vkCmdCopyImageToBuffer2` requires the extent to be a
        // multiple of the block size unless it reaches the mip edge on that axis.
        if (requested_backend == "vk") {
            std::atomic_bool reported{false};
            std::atomic<uint32_t> code{0xffffffffu};
            ext->set_error_callback(
                stream, [&](const DStorageErrorRecord &record) noexcept {
                    reported.store(true, std::memory_order_release);
                    code.store(static_cast<uint32_t>(record.code),
                               std::memory_order_release);
                });
            constexpr auto kSubBlockWidth = 5u;
            auto sub_row = dstorage_texture_tight_row_pitch(PixelStorage::BC7, kSubBlockWidth);
            auto sub_rows = dstorage_texture_row_count(PixelStorage::BC7, kSubBlockWidth);
            luisa::vector<uint8_t> sub_destination(sub_row * sub_rows, kPoison);
            {
                DStorageDeviceView source{bc_image, uint2{0u, 0u},
                                          uint2{kSubBlockWidth, kSubBlockWidth}, 0u,
                                          DStorageTextureLayout::Tight};
                auto command = source.copy_to(sub_destination.data(),
                                              sub_destination.size());
                stream << std::move(command) << synchronize();
            }
            expect(reported.load(std::memory_order_acquire))
                << "a sub-block region of a block-compressed texture is rejected";
            expect(code.load(std::memory_order_acquire) ==
                   static_cast<uint32_t>(DStorageErrorCode::Unsupported))
                << "a sub-block region is an Unsupported request error";
            auto all_poison = true;
            for (auto byte : sub_destination) {
                if (byte != kPoison) {
                    all_poison = false;
                    break;
                }
            }
            expect(all_poison)
                << "a rejected block-compressed region must not write anything";
            ext->set_error_callback(stream, nullptr);
        }
    }
    }

// ---- 7g. sparse-tile downloads ----------------------------------------
    // The packed output is the resource's own tile layout: tile `ordinal` at
    // `ordinal * tile_size_bytes`, x fastest and then y/z, with the tight footprint
    // first and every remaining byte up to the stride zero.  The reference is the
    // frontend's own tile readback (`SparseImage::copy_to`), i.e. a trusted
    // image-to-buffer copy of the very same tiles.
    if (caps.supports_sparse_download) {
        // Downloads one tile box into the packed layout and compares every tile
        // against the frontend readback of that tile.  Returns nothing; every step
        // asserts.
        auto check_sparse_image_2d = [&](SparseImage<float> &image, uint32_t level,
                                         uint2 mip_extent,
                                         luisa::span<const float> texels) noexcept {
            auto tile = image.tile_size();
            auto stride = image.tile_size_bytes();
            auto grid = uint2{(mip_extent.x + tile.x - 1u) / tile.x,
                              (mip_extent.y + tile.y - 1u) / tile.y};
            expect(stride != 0u) << "the resource reports its native tile size";
            auto heap = device.allocate_sparse_texture_heap(
                stride * size_t{grid.x} * grid.y);
            expect(static_cast<bool>(heap)) << "a sparse heap is allocatable";
            if (!heap) { return; }
            submit_sparse_update(staging_stream, image.map_tile(uint2{0u, 0u}, grid, level, heap));
            staging_stream << image.copy_from(uint2{0u, 0u}, grid, level, texels.data())
                           << synchronize();
            auto view = DStorageDeviceView::tiles(image, uint2{0u, 0u}, grid, level);
            auto const &layout = view.sparse_layout();
            expect(view.is_sparse_tiles()) << "the view is a sparse tile box";
            expect(layout.tile_size_bytes == stride)
                << "sparse_layout().tile_size_bytes is the resource's tile size";
            expect(luisa::all(layout.tile_shape == make_uint3(tile, 1u)))
                << "sparse_layout().tile_shape is the resource's tile shape";
            auto required = size_t{grid.x} * grid.y * stride;
            expect(view.required_destination_size_bytes() == required)
                << "the packed output is tile_count * native tile size";
            luisa::vector<uint8_t> packed(required, kPoison);
            {
                auto command = view.copy_to(packed.data(), packed.size());
                stream << std::move(command) << synchronize();
            }
            luisa::vector<uint8_t> reference(size_t{mip_extent.x} * mip_extent.y *
                                             sizeof(float));
            staging_stream << image.copy_to(uint2{0u, 0u}, grid, level, reference.data())
                           << synchronize();
            auto tight_row = dstorage_texture_tight_row_pitch(
                PixelStorage::FLOAT1, mip_extent.x);
            // The consumer below decodes the packed output from
            // `DStorageSparseTileLayout` *only* (`tile_shape` + `tile_size_bytes`): every
            // tile is stored at its full native tile-shape pitch, and every texel outside
            // the clipped extent - the row remainder, the rest of the tile rows and the
            // whole tail up to the stride - is zero.  It deliberately knows nothing about
            // the clipped-extent packing the backend used before.
            auto const unit = sizeof(float);
            auto const native_row = size_t{layout.tile_shape.x} * unit;
            auto const native_slice = size_t{layout.tile_shape.y} * native_row;
            auto tiles_ok = true;
            auto padding_ok = true;
            for (auto ty = 0u; ty < grid.y; ++ty) {
                for (auto tx = 0u; tx < grid.x; ++tx) {
                    auto ordinal = size_t{ty} * grid.x + tx;
                    auto ox = tx * tile.x;
                    auto oy = ty * tile.y;
                    auto w = std::min(tile.x, mip_extent.x - ox);
                    auto h = std::min(tile.y, mip_extent.y - oy);
                    auto *out = packed.data() + ordinal * layout.tile_size_bytes;
                    for (auto row = 0u; row < h; ++row) {
                        auto *want = reference.data() +
                                     (size_t{oy + row} * tight_row +
                                      size_t{ox} * unit);
                        if (std::memcmp(out + size_t{row} * native_row, want,
                                        size_t{w} * unit) != 0) {
                            tiles_ok = false;
                        }
                    }
                    // Row `row` is filled up to `w` texels; every byte after that (and
                    // every row past the clipped height) must have stayed zero.
                    for (auto row = 0u; row < layout.tile_shape.y; ++row) {
                        auto const filled = row < h ? size_t{w} * unit : size_t{0u};
                        auto const *row_bytes = out + size_t{row} * native_row;
                        for (auto i = filled; i < native_row; ++i) {
                            if (row_bytes[i] != 0u) {
                                padding_ok = false;
                                break;
                            }
                        }
                    }
                    for (auto i = std::min(stride, native_slice); i < stride; ++i) {
                        if (out[i] != 0u) {
                            padding_ok = false;
                            break;
                        }
                    }
                }
            }
            expect(tiles_ok)
                << "every sparse tile holds its own texels at the native tile pitch";
            expect(padding_ok)
                << "every byte outside the clipped extent up to the stride is zero";
            // An unmapped tile in the box is rejected, never read.
            std::atomic_bool unmapped_reported{false};
            std::atomic<uint32_t> unmapped_code{0xffffffffu};
            ext->set_error_callback(stream,
                                    [&](const DStorageErrorRecord &record) noexcept {
                                        unmapped_reported.store(true, std::memory_order_release);
                                        unmapped_code.store(static_cast<uint32_t>(record.code),
                                                            std::memory_order_release);
                                    });
            auto top_row_unmapped = false;
            if (grid.y > 1u) {
                top_row_unmapped = true;
                auto top = uint2{0u, grid.y - 1u};
                submit_sparse_update(staging_stream, image.unmap_tile(top, uint2{grid.x, 1u}, level));
                luisa::vector<uint8_t> rejected(required, kPoison);
                {
                    auto command = view.copy_to(rejected.data(), rejected.size());
                    stream << std::move(command) << synchronize();
                }
                expect(unmapped_reported.load(std::memory_order_acquire))
                    << "a sparse tile box with an unmapped tile is reported";
                expect(unmapped_code.load(std::memory_order_acquire) ==
                       static_cast<uint32_t>(DStorageErrorCode::Unsupported))
                    << "an unproven residency is an Unsupported request error";
                auto untouched = true;
                for (auto byte : rejected) {
                    if (byte != kPoison) {
                        untouched = false;
                        break;
                    }
                }
                expect(untouched)
                    << "a rejected sparse request must not publish any bytes";
                ext->set_error_callback(stream, nullptr);
            }
            // Release exactly the tiles that are still resident: a heap can only back
            // one live range, so the row above is not remapped just to unmap it again.
            submit_sparse_update(
                staging_stream,
                image.unmap_tile(uint2{0u, 0u},
                                 top_row_unmapped ? uint2{grid.x, grid.y - 1u} : grid,
                                 level));
        };
        // (a) 2D, edge tiles clipped at the mip edge (200x136 with a 64x64 tile grid).
        {
            auto image = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, 200u, 136u, 1u);
            expect(static_cast<bool>(image))
                << "a sparse download test resource is creatable";
            if (image) {
                luisa::vector<float> texels(size_t{200u} * 136u);
                for (auto i = 0u; i < texels.size(); ++i) {
                    texels[i] = static_cast<float>(i) * 0.5f - 4.0f;
                }
                check_sparse_image_2d(image, 0u, uint2{200u, 136u},
                                      luisa::span<const float>{texels});
            }
        }
        // (b) a nonzero mip level.  512x512 with two levels keeps level 1 (256x256)
        // tile-resident: a level smaller than one tile is a mip *tail*, which the tile
        // API cannot represent and which the resource creation rejects.
        {
            auto image = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, 512u, 512u, 2u);
            expect(static_cast<bool>(image))
                << "a multi-level sparse image is creatable";
            if (image) {
                luisa::vector<float> texels(size_t{256u} * 256u);
                for (auto i = 0u; i < texels.size(); ++i) {
                    texels[i] = static_cast<float>(i) * -0.5f + 2.0f;
                }
                check_sparse_image_2d(image, 1u, uint2{256u, 256u},
                                      luisa::span<const float>{texels});
            }
        }
        // (c) a 3D sparse volume: x/y/z-fastest tile order, z-fastest innermost.
        {
            auto volume = device.create_sparse_volume<float>(
                PixelStorage::FLOAT1, 128u, 128u, 16u, 1u);
            expect(static_cast<bool>(volume)) << "a sparse test volume is creatable";
            if (volume) {
                auto tile = volume.tile_size();
                auto stride = volume.tile_size_bytes();
                auto grid = uint3{(128u + tile.x - 1u) / tile.x,
                                  (128u + tile.y - 1u) / tile.y,
                                  (16u + tile.z - 1u) / tile.z};
                auto tiles = size_t{grid.x} * grid.y * grid.z;
                auto heap = device.allocate_sparse_texture_heap(stride * tiles);
                expect(static_cast<bool>(heap))
                    << "a sparse volume heap is allocatable";
                if (heap) {
                    submit_sparse_update(staging_stream, volume.map_tile(uint3{0u}, grid, 0u, heap));
                    luisa::vector<float> texels(size_t{128u} * 128u * 16u);
                    for (auto i = 0u; i < texels.size(); ++i) {
                        texels[i] = static_cast<float>(i) * 0.25f + 1.0f;
                    }
                    staging_stream << volume.copy_from(uint3{0u}, grid, 0u, texels.data())
                                   << synchronize();
                    auto view = DStorageDeviceView::tiles(volume, uint3{0u}, grid, 0u);
                    expect(view.sparse_layout().tile_size_bytes == stride)
                        << "the volume's native tile size drives the layout";
                    auto required = tiles * stride;
                    expect(view.required_destination_size_bytes() == required);
                    luisa::vector<uint8_t> packed(required, kPoison);
                    {
                        auto command = view.copy_to(packed.data(), packed.size());
                        stream << std::move(command) << synchronize();
                    }
                    luisa::vector<uint8_t> reference(texels.size() * sizeof(float));
                    staging_stream << volume.copy_to(uint3{0u}, grid, 0u, reference.data())
                                   << synchronize();
                    expect(std::memcmp(reference.data(), texels.data(),
                                       texels.size() * sizeof(float)) == 0)
                        << "the sparse volume upload/readback round trip is exact";
                    auto ok = true;
                    auto padding_ok = true;
                    auto tight_row = dstorage_texture_tight_row_pitch(
                        PixelStorage::FLOAT1, 128u);
                    // Native-pitch decode (see the 2D check above): rows are stored at
                    // the full tile width, slices of a tile at the full tile height.
                    auto const &volume_layout = view.sparse_layout();
                    auto const volume_unit = sizeof(float);
                    auto const native_row = size_t{volume_layout.tile_shape.x} * volume_unit;
                    auto const native_slice = size_t{volume_layout.tile_shape.y} * native_row;
                    for (size_t ordinal = 0; ordinal < tiles; ++ordinal) {
                        auto z = ordinal / (size_t{grid.x} * grid.y);
                        auto rem = ordinal % (size_t{grid.x} * grid.y);
                        auto y = rem / grid.x;
                        auto x = rem % grid.x;
                        auto ox = x * tile.x;
                        auto oy = y * tile.y;
                        auto oz = z * tile.z;
auto w = std::min<uint32_t>(tile.x, 128u - static_cast<uint32_t>(ox));
            auto h = std::min<uint32_t>(tile.y, 128u - static_cast<uint32_t>(oy));
            auto d = std::min<uint32_t>(tile.z, 16u - static_cast<uint32_t>(oz));
                        auto *out = packed.data() + ordinal * volume_layout.tile_size_bytes;
                        for (auto slice = 0u; slice < d; ++slice) {
                            for (auto row = 0u; row < h; ++row) {
                                auto *want = reference.data() +
                                             (((size_t{oz + slice} * 128u) + oy + row) *
                                                  tight_row + size_t{ox} * sizeof(float));
                                auto const off = size_t{slice} * native_slice +
                                                 size_t{row} * native_row;
                                if (std::memcmp(out + off, want,
                                                size_t{w} * sizeof(float)) != 0) {
                                    ok = false;
                                }
                            }
                        }
                        // Everything outside the clipped extent stays zero: the row
                        // remainder, the rest of the tile rows, the slices past the
                        // clipped depth and the tail up to the stride.  A 3D tile covers
                        // `tile_shape.z` slices, each `tile_shape.y` rows at the native
                        // row pitch.
                        for (auto slice = 0u; slice < volume_layout.tile_shape.z; ++slice) {
                            for (auto row = 0u; row < volume_layout.tile_shape.y; ++row) {
                                auto const filled = (slice < d && row < h)
                                                        ? size_t{w} * volume_unit
                                                        : size_t{0u};
                                auto const *row_bytes = out + size_t{slice} * native_slice +
                                                        size_t{row} * native_row;
                                for (auto i = filled; i < native_row; ++i) {
                                    if (row_bytes[i] != 0u) {
                                        padding_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        for (auto i = std::min(stride, size_t{volume_layout.tile_shape.z} *
                                                          native_slice);
                             i < stride; ++i) {
                            if (out[i] != 0u) {
                                padding_ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) {
                        LUISA_INFO("3D sparse mismatch: tile={} grid={} stride={} tiles={}",
                                   tile, grid, stride, tiles);
                    }
                    expect(ok) << "a 3D sparse tile box is packed x/y/z-fastest";
                    expect(padding_ok)
                        << "a 3D sparse tile's padding up to the stride is zero";
                    submit_sparse_update(staging_stream, volume.unmap_tile(uint3{0u}, grid, 0u));
                }
            }
        }
    } else {
        // A backend that does not advertise sparse downloads must reject a
        // sparse-tile request instead of producing bytes.
        expect(requested_backend != "vk")
            << "the Vulkan backend implements sparse-tile downloads";
    }

    // ---- 8. payload-before-event ordering ---------------------------------
    auto event_path = temp_path("lc_dstorage_download_event.bin");
    {
        auto file = ext->create_file(event_path.string(), kRawSize);
        expect(static_cast<bool>(file));
        if (file) {
            auto event = device.create_event();
            DStorageDeviceView source{buffer};
            auto command = source.copy_to(file.view());
            // The event may only be signalled after the host stage published the
            // bytes, so waiting on it is a complete completion proof.
            stream << std::move(command) << event.signal();
            event.synchronize();
            auto bytes = read_host_file(event_path);
            expect(bytes_equal(bytes, pattern))
                << "the event covers the file bytes, not just the GPU copy";
        }
    }

    // ---- 8b. a user callback observes the published bytes -----------------
    auto callback_path = temp_path("lc_dstorage_download_callback.bin");
    {
        auto file = ext->create_file(callback_path.string(), kRawSize);
        expect(static_cast<bool>(file)) << "a callback ordering output file is creatable";
        if (file) {
            std::atomic_bool bytes_complete{false};
            DStorageDeviceView source{buffer};
            auto command = source.copy_to(file.view());
            CommandList list;
            list << std::move(command);
            // A user callback is a completion observation: the deferred file stage
            // is not part of the CUDA work, so it has to be drained before the
            // callback can run.
            list.add_callback([&bytes_complete, callback_path] {
                auto bytes = read_host_file(callback_path);
                auto expected = make_pattern(kRawSize);
                bytes_complete.store(bytes_equal(bytes, expected),
                                     std::memory_order_release);
            });
            stream << list.commit() << synchronize();
            expect(bytes_complete.load(std::memory_order_acquire))
                << "a user callback must run after the deferred file stage";
        }
    }

    // A command of the opposite direction is a *contract violation* on a Vulkan download
    // stream (the plan requires a stream to be exactly Upload or Download), so the
    // mixed upload+download batch below is only submitted on a backend whose stream
    // accepts both.  Vulkan rejects it loudly, which is what its direction guard is
    // for.
    if (requested_backend != "vk") {
    // ---- 8c. a queued upload must not read a download destination early ---
    // The raw destination is published by a deferred host stage, so an upload that
    // is encoded afterwards in the *same* dispatch must first synchronize and drain
    // that stage - exactly like an overlapping `BufferDownloadCommand`.
    {
        constexpr auto kOverlapSize = size_t{256u} * 1024u;
        auto overlap_pattern = make_pattern(kOverlapSize, 0x5eed5eedu);
        Buffer<float> overlap_source = device.create_buffer<float>(kOverlapSize / sizeof(float));
        Buffer<float> overlap_consumer = device.create_buffer<float>(kOverlapSize / sizeof(float));
        staging_stream << overlap_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(overlap_pattern.data()),
                              kOverlapSize / sizeof(float)})
                       << synchronize();
        luisa::vector<uint8_t> overlap_destination(kOverlapSize, kPoison);
        {
            DStorageDeviceView source{overlap_source};
            auto command = source.copy_to(overlap_destination.data(),
                                          overlap_destination.size());
            stream << std::move(command)
                   << overlap_consumer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(overlap_destination.data()),
                          kOverlapSize / sizeof(float)})
                   << synchronize();
        }
        luisa::vector<uint8_t> overlap_result(kOverlapSize, 0u);
        staging_stream << overlap_consumer.copy_to(luisa::span<float>{
                              reinterpret_cast<float *>(overlap_result.data()),
                              kOverlapSize / sizeof(float)})
                       << synchronize();
        expect(bytes_equal(overlap_result, overlap_pattern))
            << "an upload queued after a download must observe the published bytes";
    }

    }

    // ---- 8d. hostile ring geometry is clamped, never allocated ------------
    auto clamped_stream = ext->create_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download,
        .download_staging_buffer_size = 64u * 1024u,
        .download_queue_capacity = 100000u,
        .download_chunk_size = 8u * 1024u * 1024u,
        .download_ring_slots = 100000u});
    expect(static_cast<bool>(clamped_stream))
        << "a hostile ring geometry must still create a bounded stream";
    if (clamped_stream) {
        auto clamped = ext->query_stream_info(clamped_stream);
        expect(clamped.effective_download_ring_slots <= 64u)
            << "the slot table is bounded";
        expect(clamped.effective_download_chunk_size <= clamped.effective_download_staging_buffer_size)
            << "a chunk never exceeds the budget";
        expect(size_t{clamped.effective_download_ring_slots} *
                   clamped.effective_download_chunk_size <=
               clamped.effective_download_staging_buffer_size)
            << "the ring allocation stays inside the requested budget";
        expect(clamped.effective_download_staging_buffer_size <= 64u * 1024u)
            << "the budget itself is never widened";
        expect(clamped.effective_download_queue_capacity <= 4096u)
            << "the queue capacity is bounded";
        expect(clamped.effective_download_chunk_size >= 4096u)
            << "a chunk is at least one page";
        // A single 8 KiB texture row on a 4 KiB ring chunk: the row itself has to
        // be split (an uncompressed row can be split at any byte), which is the
        // case that used to overrun the slot or reject the whole transfer.
        if (texture_download_supported) {
        // 32768 FLOAT1 texels are a 128 KiB tight row, i.e. twice the 64 KiB chunk of
        // the clamped stream: the engine has to split the row itself.
        constexpr auto kRowSplitWidth = 32768u;
        constexpr auto kRowSplitHeight = 8u;
        luisa::vector<float> row_split_texels(
            size_t{kRowSplitWidth} * kRowSplitHeight);
        for (auto i = 0u; i < row_split_texels.size(); ++i) {
            row_split_texels[i] = static_cast<float>(i) * 0.5f + 1.0f;
        }
        Image<float> row_split_image = device.create_image<float>(
            PixelStorage::FLOAT1, kRowSplitWidth, kRowSplitHeight);
        staging_stream << row_split_image.copy_from(luisa::span<const float>{
                              row_split_texels.data(), row_split_texels.size()})
                       << synchronize();
        auto row_split_expected = expected_float_texture_bytes(
            row_split_texels, kRowSplitWidth, kRowSplitHeight,
            DStorageTextureLayout::Tight);
        expect(row_split_expected.size() / kRowSplitHeight >
               clamped.effective_download_chunk_size)
            << "one texture row has to be larger than the ring chunk";
        luisa::vector<uint8_t> row_split_destination(row_split_expected.size(), kPoison);
        {
            DStorageDeviceView source{row_split_image, DStorageTextureLayout::Tight};
            auto command = source.copy_to(row_split_destination.data(),
                                          row_split_destination.size());
            clamped_stream << std::move(command) << synchronize();
        }
        expect(bytes_equal(row_split_destination, row_split_expected))
            << "a row larger than one slot must be split, not truncated";
    }
        }

    // ---- 8e. mutable pinned host destination (zero-copy or staged) --------
    // `pin_memory(void *, size)` grants a *writable* range: on Vulkan a page-aligned
    // range is imported as a `VkBuffer` with `TRANSFER_DST` (the copy writes it
    // directly), and a range the import refuses (an unaligned pointer, or the import
    // disabled) has to be published through the readback ring instead.
    constexpr auto kPinSize = size_t{64u} * 1024u;
    {
        auto pin_pattern = make_pattern(kPinSize, 0x13572468u);
        Buffer<float> pin_source = device.create_buffer<float>(kPinSize / sizeof(float));
        staging_stream << pin_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(pin_pattern.data()),
                              kPinSize / sizeof(float)})
                       << synchronize();
        AlignedHostScratch scratch{kPinSize};
        expect(scratch.ptr != nullptr) << "a page-aligned host scratch is allocatable";
        if (scratch.ptr != nullptr) {
            auto *raw = static_cast<uint8_t *>(scratch.ptr);
            auto download_into = [&](void *ptr, size_t pin_size, size_t bytes) noexcept {
                auto pinned_file = ext->pin_memory(ptr, pin_size);
                expect(static_cast<bool>(pinned_file)) << "a mutable pin is accepted";
                expect(!pinned_file || pinned_file.is_writable())
                    << "a mutable pin is a legal write destination";
                if (pinned_file) {
                    DStorageDeviceView source{pin_source.view(0u, bytes / sizeof(float))};
                    auto command = source.copy_to(pinned_file.view().subview(0u, bytes));
                    stream << std::move(command) << synchronize();
                }
            };
            // (a) page-aligned: the zero-copy import (when the device has the
            // extension) or the ring publishes the same bytes.
            std::memset(raw, kPoison, kPinSize);
            download_into(raw, kPinSize, kPinSize);
            expect(std::memcmp(raw, pin_pattern.data(), kPinSize) == 0)
                << "a mutable pinned destination must receive the exact bytes";
            // (b) an unaligned view of the same buffer: the import refuses it, so the
            // request must still be correct through the ring.
            std::memset(raw, kPoison, kPinSize);
            download_into(raw + 8u, kPinSize / 2u, kPinSize / 2u);
            expect(std::memcmp(raw + 8u, pin_pattern.data(), kPinSize / 2u) == 0)
                << "an unaligned pinned range must be staged, not corrupted";
            expect(raw[0] == kPoison && raw[7] == kPoison)
                << "an unaligned pinned range must not spill below its first byte";
            // (c) the same range with the host import disabled: the staged route is the
            // only one left, and it has to stay byte exact.
            if (requested_backend == "vk") {
                auto restore = [](const char *name) noexcept {
#if defined(_WIN32)
                    _putenv_s(name, "");
#else
                    ::unsetenv(name);
#endif
                };
#if defined(_WIN32)
                _putenv_s("LUISA_VK_DSTORAGE_HOST_IMPORT", "0");
#else
                ::setenv("LUISA_VK_DSTORAGE_HOST_IMPORT", "0", 1);
#endif
                std::memset(raw, kPoison, kPinSize);
                download_into(raw, kPinSize, kPinSize);
                restore("LUISA_VK_DSTORAGE_HOST_IMPORT");
                expect(std::memcmp(raw, pin_pattern.data(), kPinSize) == 0)
                    << "a pinned destination must be staged when the import is off";
            }
        }
    }

    // ---- 8f. non-coherent host allocation invalidation --------------------
    // A write-combined backend-owned range is not HOST_COHERENT, so the bytes a D2H
    // copy wrote are only visible after the engine invalidates the exact range it
    // published.  Reading it immediately after the copy is what proves that.
    if (ext->query_capabilities().supports_host_allocation) {
        constexpr auto kNonCoherentSize = size_t{256u} * 1024u;
        auto nc_pattern = make_pattern(kNonCoherentSize, 0x24681357u);
        Buffer<float> nc_source = device.create_buffer<float>(
            kNonCoherentSize / sizeof(float));
        staging_stream << nc_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(nc_pattern.data()),
                              kNonCoherentSize / sizeof(float)})
                       << synchronize();
        auto nc_host = ext->allocate_host_memory(
            kNonCoherentSize,
            DStorageHostMemoryOption{.write_combined = true,
                                     .gpu_read_only = false,
                                     .usage = DStorageHostMemoryUsage::Download});
        expect(static_cast<bool>(nc_host))
            << "a write-combined download allocation is available";
        if (nc_host) {
            {
                DStorageDeviceView source{nc_source};
                auto command = source.copy_to(nc_host);
                stream << std::move(command) << synchronize();
            }
            auto *got = static_cast<const uint8_t *>(nc_host.native_handle());
            expect(got != nullptr &&
                   std::memcmp(got, nc_pattern.data(), kNonCoherentSize) == 0)
                << "a non-coherent destination must be invalidated before the host "
                   "reads it";
        }
    }

    // ---- 8g. configured upload ring geometry ------------------------------
    // `configure(staging_buffer_size)` has to reach the *stream* the caller creates
    // afterwards, not only the capability report (the ring used to keep its default
    // depth while both the report and the created-stream log claimed the configured
    // value).
    {
        constexpr auto kConfiguredBudget = size_t{8u} * 1024u * 1024u;
        DStorageConfig config{};
        config.staging_buffer_size = kConfiguredBudget;
        if (ext->configure(config)) {
            expect(ext->query_capabilities().effective_staging_buffer_size ==
                   kConfiguredBudget)
                << "configure() is reported by the capabilities";
            auto configured_upload = ext->create_stream(DStorageStreamOption{});
            expect(static_cast<bool>(configured_upload))
                << "an upload stream after configure() is creatable";
            if (configured_upload) {
                auto geometry = ext->query_stream_info(configured_upload);
                expect(geometry.type == DStorageStreamType::Upload);
                // Only a backend that reports its allocated upload ring can be held to
                // the budget; the Vulkan engine is the one this row is a regression for.
                if (requested_backend == "vk") {
                    expect(geometry.effective_staging_buffer_size != 0u)
                        << "the upload ring geometry is reported";
                    expect(geometry.effective_staging_buffer_size <= kConfiguredBudget)
                        << "the configured staging budget bounds the actual ring";
                }
            }
            // A per-stream option still wins over the configured default.
            auto explicit_upload = ext->create_stream(DStorageStreamOption{
                .staging_buffer_size = 2u * 1024u * 1024u});
            expect(static_cast<bool>(explicit_upload))
                << "an explicit staging_buffer_size stream is creatable";
            if (explicit_upload && requested_backend == "vk") {
                expect(ext->query_stream_info(explicit_upload).effective_staging_buffer_size <=
                       2u * 1024u * 1024u)
                    << "an explicit per-stream budget bounds the actual ring";
            }
        }
    }

    // ---- 8h. ring/queue backpressure on a single-slot stream --------------
    // One credit, one 4 KiB slot and four independent requests: the encoder has to
    // block until a credit/slot returns (never allocate, never truncate) and every
    // byte must still arrive.
    {
        auto tiny_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 4096u,
            .download_queue_capacity = 1u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 1u});
        expect(static_cast<bool>(tiny_stream)) << "a single-slot download stream is creatable";
        if (tiny_stream) {
            auto info_tiny = ext->query_stream_info(tiny_stream);
            expect(info_tiny.effective_download_ring_slots == 1u);
            expect(info_tiny.effective_download_queue_capacity == 1u);
            constexpr auto kTinySize = size_t{4u} * 4096u;
            auto tiny_pattern = make_pattern(kTinySize, 0x0f0f0f0fu);
            Buffer<float> tiny_source = device.create_buffer<float>(
                kTinySize / sizeof(float));
            staging_stream << tiny_source.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(tiny_pattern.data()),
                                  kTinySize / sizeof(float)})
                           << synchronize();
            // Four separate 4 KiB requests: one credit and one slot, so each request
            // waits for the publication of the previous one.
            luisa::vector<uint8_t> tiny_dst(kTinySize, kPoison);
            constexpr auto kTinyElements = 4096u / sizeof(float);
            for (auto i = 0u; i < 4u; ++i) {
                DStorageDeviceView view{
                    tiny_source.view(i * kTinyElements, kTinyElements)};
                auto command = view.copy_to(tiny_dst.data() + i * 4096u, 4096u);
                tiny_stream << std::move(command);
            }
            tiny_stream << synchronize();
            expect(bytes_equal(tiny_dst, tiny_pattern))
                << "a single-slot, single-credit stream must not truncate or reorder";
            expect(ext->query_queue_status(tiny_stream).pending_requests == 0u)
                << "every backpressured request retires";
            expect(ext->query_queue_status(tiny_stream).available_slots == 1u)
                << "the slot credit returns";
        }
    }

    // ---- 8i. positioned grow with a gap larger than one chunk -------------
    if (true) {
        auto gap_path = temp_path("lc_dstorage_download_gap.bin");
        constexpr auto kGapChunk = size_t{64u} * 1024u;
        auto gap_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 256u * 1024u,
            .download_chunk_size = kGapChunk,
            .download_ring_slots = 2u});
        expect(static_cast<bool>(gap_stream)) << "a gap-test download stream is creatable";
        if (gap_stream) {
            auto gap_bytes = make_pattern(kGapChunk, 0x0badf00du);
            Buffer<float> gap_source = device.create_buffer<float>(
                kGapChunk / sizeof(float));
            staging_stream << gap_source.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(gap_bytes.data()),
                                  kGapChunk / sizeof(float)})
                           << synchronize();
            // A 192 KiB hole (three chunks) before the data: the metadata preparation
            // and the gap fill have to happen before the *first* data chunk, and a hole
            // that spans several chunks must be zero anyway.
            constexpr auto kGapOffset = size_t{3u} * kGapChunk;
            auto gap_file = ext->create_file(gap_path.string(), 0u);
            expect(static_cast<bool>(gap_file)) << "a gap-test file is creatable";
            if (gap_file) {
                DStorageDeviceView gap_view{gap_source};
                auto request = gap_file.copy_from(kGapOffset, gap_view);
                expect(request != nullptr) << "a multi-chunk-gap grow is manufacturable";
                if (request != nullptr) {
                    gap_stream << std::move(request) << synchronize();
                }
                expect(gap_file.size_bytes() == kGapOffset + kGapChunk)
                    << "the gap frontier commits";
            }
            auto gap_out = read_host_file(gap_path);
            expect(gap_out.size() == 4u * kGapChunk) << "the grown file has the reserved size";
            if (gap_out.size() == 4u * kGapChunk) {
                auto gap_zero = true;
                for (auto i = size_t{0u}; i < kGapOffset; ++i) {
                    if (gap_out[i] != 0u) {
                        gap_zero = false;
                        break;
                    }
                }
                expect(gap_zero)
                    << "a gap larger than one chunk must be zero-filled end to end";
                expect(std::memcmp(gap_out.data() + kGapOffset, gap_bytes.data(),
                                   kGapChunk) == 0)
                    << "the positioned grow writes the exact bytes";
            }
        }
    }

    // ---- 8j. a failed (cancelled) zero-byte append is terminal ------------
    // A zero-byte append only exists to publish an ordered receipt, so a dropped one
    // must still reach a terminal state instead of leaving the caller polling a
    // `Pending` receipt forever.
    {
        auto cancel_path = temp_path("lc_dstorage_download_cancel.bin");
        auto cancel_file = ext->create_file(cancel_path.string(), 0u);
        expect(static_cast<bool>(cancel_file)) << "a cancel-test file is creatable";
        if (cancel_file) {
            DStorageDeviceView empty_source{append_buffer.view(0u, 0u)};
            auto request = cancel_file.append_from(empty_source);
            auto receipt = request.receipt;
            auto command = std::move(request.command);
            command->set_cancellation_tag(0xc0deu);
            ext->cancel_requests(stream, 0xffffu, 0xc0deu);
            stream << std::move(command) << synchronize();
            expect(!receipt->pending())
                << "a cancelled zero-byte append must reach a terminal state";
            expect(receipt->failed())
                << "a cancelled zero-byte append reports the cancellation";
            expect(cancel_file.size_bytes() == 0u)
                << "a cancelled append must not grow the file";
        }
    }

    // ---- 8k. destroying a stream without synchronizing --------------------
    // The destructor is a completion point: every dispatched request has to be
    // published before the retained file handle is released (and the bytes are on
    // disk), so a caller never has to call synchronize() just to tear down.
    {
        auto teardown_path = temp_path("lc_dstorage_download_teardown.bin");
        auto teardown_file = ext->create_file(teardown_path.string(), kRawSize);
        expect(static_cast<bool>(teardown_file)) << "a teardown file is creatable";
        if (teardown_file) {
            auto teardown_stream = ext->create_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(teardown_stream))
                << "a teardown download stream is creatable";
            if (teardown_stream) {
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(teardown_file.view());
                teardown_stream << std::move(command);
                // No synchronize: the stream goes away with work pending.
            }
            auto teardown_stream_info = ext->query_file_info(teardown_file);
            expect(!teardown_stream_info.growth_failed);
        }
        auto teardown_out = read_host_file(teardown_path);
        expect(bytes_equal(teardown_out, pattern))
            << "destroying a stream without synchronize still publishes the bytes";
    }

    // ---- 8l. page_aligned_io is enforced, never silently rounded ---------
    {
        auto aligned_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .page_aligned_io = true});
        expect(static_cast<bool>(aligned_stream))
            << "a page_aligned_io download stream is creatable";
        if (aligned_stream) {
            std::atomic_bool reported{false};
            std::atomic<uint32_t> code{0xffffffffu};
            ext->set_error_callback(aligned_stream,
                                    [&](const DStorageErrorRecord &record) noexcept {
                                        reported.store(true);
                                        code.store(static_cast<uint32_t>(record.code));
                                    });
            // A 4 KiB-aligned stream rejects a request whose size is not a multiple of
            // 4 KiB (the odd byte count also proves the engine does not round).  The
            // Vulkan engine reports it through the stream's error handler; the CUDA
            // encoder treats it as a fatal contract error instead, which this test
            // cannot observe without aborting, so the row is Vulkan-specific.
            auto aligned_path = temp_path("lc_dstorage_download_aligned.bin");
            auto aligned_file = ext->create_file(aligned_path.string(), 4096u);
            expect(static_cast<bool>(aligned_file))
                << "a page_aligned_io output file is creatable";
            if (aligned_file && requested_backend == "vk") {
                // 1000 texels are 4000 bytes: a valid request, but not 4 KiB aligned.
                DStorageDeviceView source{buffer.view(0u, 1000u)};
                auto command = source.copy_to(aligned_file.view().subview(0u, 4000u));
                aligned_stream << std::move(command) << synchronize();
                expect(reported.load(std::memory_order_acquire))
                    << "an unaligned request on a page_aligned_io stream is reported";
                expect(code.load(std::memory_order_acquire) ==
                       static_cast<uint32_t>(DStorageErrorCode::OutOfRange))
                    << "an unaligned page_aligned_io request is an OutOfRange error";
            }
            // The aligned case still works.
            reported.store(false);
            {
                auto aligned_file = ext->create_file(aligned_path.string(), 4096u);
                if (aligned_file) {
                    DStorageDeviceView source{buffer.view(0u, 1024u)};
                    auto command = source.copy_to(aligned_file.view());
                    aligned_stream << std::move(command) << synchronize();
                }
            }
            expect(!reported.load(std::memory_order_acquire))
                << "an aligned request on a page_aligned_io stream is accepted";
            expect(ext->query_queue_status(aligned_stream).pending_requests == 0u)
                << "a rejected aligned request leaks no backlog counter";
            ext->set_error_callback(aligned_stream, nullptr);
        }
    }

// ---- 8m. injected publication failure: terminal, reported, non-poisoning ---
    // A *fixed* write that fails must reach the error handler and must not poison the
    // handle's growth (only a stage that owns a growth commitment may do that), and a
    // failed publication must be terminal rather than leaving the receipt/backlog
    // behind.  `LUISA_VK_DSTORAGE_FAULT_STAGE` makes the n-th host stage of a stream
    // fail exactly like a failing OS write.
    if (requested_backend == "vk") {
        auto set_env = [](const char *name, const char *value) noexcept {
#if defined(_WIN32)
            _putenv_s(name, value);
#else
            ::setenv(name, value, 1);
#endif
        };
        auto clear_env = [](const char *name) noexcept {
#if defined(_WIN32)
            _putenv_s(name, "");
#else
            ::unsetenv(name);
#endif
        };
        auto fault_path = temp_path("lc_dstorage_download_fault.bin");
        auto fault_file = ext->create_file(fault_path.string(), 4096u);
        expect(static_cast<bool>(fault_file)) << "a fault-test file is creatable";
        set_env("LUISA_VK_DSTORAGE_FAULT_STAGE", "1");
        auto fault_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        clear_env("LUISA_VK_DSTORAGE_FAULT_STAGE");
        expect(static_cast<bool>(fault_stream))
            << "a fault-injecting download stream is creatable";
        if (fault_stream && fault_file) {
            std::atomic_bool fault_reported{false};
            std::atomic<uint32_t> fault_code{0xffffffffu};
            ext->set_error_callback(fault_stream,
                                    [&](const DStorageErrorRecord &record) noexcept {
                                        fault_reported.store(true, std::memory_order_release);
                                        fault_code.store(static_cast<uint32_t>(record.code),
                                                         std::memory_order_release);
                                    });
            // 1. the injected failure of the *fixed* write
            {
                DStorageDeviceView source{buffer.view(0u, 1024u)};
                auto command = source.copy_to(fault_file.view());
                fault_stream << std::move(command) << synchronize();
            }
            expect(fault_reported.load(std::memory_order_acquire))
                << "a publication failure must reach the installed handler";
            expect(fault_code.load(std::memory_order_acquire) ==
                   static_cast<uint32_t>(DStorageErrorCode::IoError))
                << "a failed host stage is an IoError";
            auto last_error = ext->poll_last_error(fault_stream);
            expect(last_error.code == DStorageErrorCode::IoError)
                << "poll_last_error reports the publication failure";
            expect(!ext->query_file_info(fault_file).growth_failed)
                << "a failed fixed write must not poison the handle's growth";
            expect(ext->query_queue_status(fault_stream).pending_requests == 0u)
                << "a failed stage still retires its backlog";
            // 2. a later append on the same handle still succeeds
            auto request = fault_file.append_from(append_source);
            auto receipt = request.receipt;
            fault_stream << std::move(request.command) << synchronize();
            expect(receipt->complete())
                << "an append after a failed fixed write must still complete";
            expect(receipt->offset_bytes() == 4096u)
                << "the append lands at the committed frontier";
            expect(!ext->query_file_info(fault_file).growth_failed)
                << "the handle is still growable";
            ext->set_error_callback(fault_stream, nullptr);
        }
        auto fault_bytes = read_host_file(fault_path);
        expect(fault_bytes.size() == 4096u + kAppendSize)
            << "the failed write leaves the reserved range and the append grows it";
        if (fault_bytes.size() == 4096u + kAppendSize) {
            auto failed_write_is_zero = true;
            for (auto i = size_t{0u}; i < 4096u; ++i) {
                if (fault_bytes[i] != 0u) {
                    failed_write_is_zero = false;
                    break;
                }
            }
            expect(failed_write_is_zero)
                << "a failed fixed write must not publish the readback slot";
            expect(std::memcmp(fault_bytes.data() + 4096u, append_bytes.data(),
                               kAppendSize) == 0)
                << "the append after the failure writes its exact bytes";
        }
    }

    // The rows below pin down Vulkan-specific engine contracts (the deferred
    // publication worker, its event hand-off, the per-stream growth coordinator and
    // the readback-ring clamps), so they only run on the backend they describe.
    if (requested_backend == "vk") {
    // ---- 8n. re-entrant synchronize() from a publication callback ----------
    // The callback runs on the stream's own publication worker, so a
    // `synchronize()` from there must not wait for the queue it is draining and must
    // not zero the live backlog counters (a later stage retirement would underflow
    // them to ~4e9).
    {
        auto reentrant_path = temp_path("lc_dstorage_download_reentrant.bin");
        auto reentrant_file = ext->create_file(reentrant_path.string(), kRawSize);
        expect(static_cast<bool>(reentrant_file))
            << "a re-entrancy output file is creatable";
        if (reentrant_file) {
            auto reentrant_stream = ext->create_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(reentrant_stream))
                << "a re-entrancy download stream is creatable";
            if (reentrant_stream) {
                std::atomic_bool callback_ran{false};
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(reentrant_file.view());
                CommandList list;
                list << std::move(command);
                auto self = reentrant_stream;
                list.add_callback([&callback_ran, self]() mutable {
                    self.synchronize();
                    callback_ran.store(true, std::memory_order_release);
                });
                reentrant_stream << list.commit() << synchronize();
                expect(callback_ran.load(std::memory_order_acquire))
                    << "a re-entrant synchronize() must return";
                expect(ext->query_queue_status(reentrant_stream).pending_requests == 0u)
                    << "a re-entrant synchronize() must not corrupt the backlog counters";
                auto reentrant_bytes = read_host_file(reentrant_path);
                expect(bytes_equal(reentrant_bytes, pattern))
                    << "a re-entrant synchronize() must not lose the published bytes";
            }
        }
    }

    // ---- 8o. an event destroyed right after a deferred signal -------------
    // The publication of that download is still queued when the `Event` wrapper goes
    // out of scope, so the deferred signal must not keep a raw pointer to it (the
    // backend resolves the event through its wait token under the token's lock).
    {
        auto event_path_destroyed = temp_path("lc_dstorage_download_event_uaf.bin");
        auto event_file = ext->create_file(event_path_destroyed.string(), kRawSize);
        expect(static_cast<bool>(event_file))
            << "an event-lifetime output file is creatable";
        if (event_file) {
            {
                auto event = device.create_event();
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(event_file.view());
                stream << std::move(command) << event.signal();
                // `event` is destroyed here while the deferred signal is still queued.
            }
            stream << synchronize();
            auto event_bytes = read_host_file(event_path_destroyed);
            expect(bytes_equal(event_bytes, pattern))
                << "destroying the event wrapper must not drop the publication";
        }
    }

// ---- 8p. two streams growing one file, inverted publication order -----
    // Stream A reserves `[0, 64 KiB)` before stream B reserves `[64 KiB, 128 KiB)`,
    // but A's host stage only runs after a 64 MiB download it queued in front of the
    // append, so B publishes first and the file is already 128 KiB when A's metadata
    // step runs.  `prepare_capacity(64 KiB)` then targets an *already addressable*
    // frontier: that is a success, not a shrink attempt (the old code failed it and
    // poisoned the handle for growth).
    {
        auto cross_path = temp_path("lc_dstorage_download_cross_stream.bin");
        auto cross_file = ext->create_file(cross_path.string(), 0u);
        expect(static_cast<bool>(cross_file))
            << "a cross-stream growth file is creatable";
        constexpr auto kCrossChunk = size_t{64u} * 1024u;
        auto cross_first = make_pattern(kCrossChunk, 0x13579bdfu);
        auto cross_second = make_pattern(kCrossChunk, 0x2468ace0u);
        Buffer<float> cross_first_buffer = device.create_buffer<float>(
            kCrossChunk / sizeof(float));
        Buffer<float> cross_second_buffer = device.create_buffer<float>(
            kCrossChunk / sizeof(float));
        staging_stream << cross_first_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(cross_first.data()),
                              kCrossChunk / sizeof(float)})
                       << cross_second_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(cross_second.data()),
                              kCrossChunk / sizeof(float)})
                       << synchronize();
        if (cross_file) {
            // A large ring keeps the ring from serialising the filler, so the only
            // thing that delays A's append is the GPU/host work already queued.
            auto stream_a = ext->create_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = 64u * 1024u * 1024u,
                .download_chunk_size = 4u * 1024u * 1024u,
                .download_ring_slots = 16u});
            auto stream_b = ext->create_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(stream_a) && static_cast<bool>(stream_b))
                << "two download streams on one file are creatable";
            constexpr auto kSlowChunks = 64u;
            auto slow_path = temp_path("lc_dstorage_download_cross_slow.bin");
            auto slow_file = ext->create_file(slow_path.string(),
                                              kRawSize * kSlowChunks);
            expect(static_cast<bool>(slow_file))
                << "a slow filler file is creatable";
            if (stream_a && stream_b && slow_file) {
                auto slow_view = slow_file.view();
                DStorageDeviceView slow_source{buffer};
                // 64 x 1 MiB of independent filler downloads in front of the append.
                for (auto i = 0u; i < kSlowChunks; ++i) {
                    stream_a << slow_source.copy_to(
                        slow_view.subview(i * kRawSize, kRawSize));
                }
                DStorageDeviceView first_source{cross_first_buffer};
                auto request_a = cross_file.append_from(first_source);
                auto receipt_a = request_a.receipt;
                DStorageDeviceView second_source{cross_second_buffer};
                auto request_b = cross_file.append_from(second_source);
                auto receipt_b = request_b.receipt;
                // A reserves [0, 64 KiB) and queues the append behind the filler.
                stream_a << std::move(request_a.command);
                // B reserves [64 KiB, 128 KiB) and publishes it.
                stream_b << std::move(request_b.command) << synchronize();
                expect(receipt_b->reserved() && !receipt_b->failed())
                    << "the later reservation is taken";
                expect(receipt_b->offset_bytes() == kCrossChunk)
                    << "the second stream appends after the first reservation";
                // The *reservation* frontier is already 128 KiB, but the committed
                // watermark (and therefore the append receipt) may only advance over
                // the contiguous completed prefix, and A's reservation is older.
                expect(ext->query_file_info(cross_file).reserved_size ==
                       2u * kCrossChunk)
                    << "the physical/metadata frontier is already past A's frontier";
                expect(!receipt_a->complete() && !receipt_a->failed())
                    << "the earlier reservation is still in flight, i.e. publication "
                       "order is really inverted";
                expect(ext->query_queue_status(stream_a).pending_requests != 0u)
                    << "the earlier stream is still draining while the later one "
                       "published";
                stream_a << synchronize();
                expect(receipt_a->complete())
                    << "an earlier smaller frontier prepared after a later larger "
                       "physical size must succeed";
                expect(receipt_a->offset_bytes() == 0u);
                expect(receipt_a->committed_size() == kCrossChunk)
                    << "the receipt publishes its own reservation";
                expect(cross_file.size_bytes() == 2u * kCrossChunk)
                    << "committed EOF never shrinks";
                expect(!ext->query_file_info(cross_file).growth_failed)
                    << "the cross-stream growth is not poisoned";
            }
        }
        auto cross_bytes = read_host_file(cross_path);
        expect(cross_bytes.size() == 2u * kCrossChunk);
        if (cross_bytes.size() == 2u * kCrossChunk) {
            expect(std::memcmp(cross_bytes.data(), cross_first.data(), kCrossChunk) == 0)
                << "the earlier reservation wrote its range";
            expect(std::memcmp(cross_bytes.data() + kCrossChunk, cross_second.data(),
                               kCrossChunk) == 0)
                << "the later reservation wrote its range";
        }
    }

    // ---- 8q. hostile ring geometry is clamped, never crashed -------------
    // A sub-page budget is clamped *up* to one page (and reported as such), and a
    // `SIZE_MAX` geometry resolves to the documented clamps instead of an `align_up`
    // overflow, a `clamp(lo > hi)` or a division by zero.
    {
        auto page_path = temp_path("lc_dstorage_download_1k_ring.bin");
        auto page_file = ext->create_file(page_path.string(), 4096u);
        auto page_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 1024u,
            .download_chunk_size = 1024u,
            .download_ring_slots = 1u});
        expect(static_cast<bool>(page_stream))
            << "a 1 KiB download ring must still create a bounded stream";
        if (page_stream) {
            auto page_info = ext->query_stream_info(page_stream);
            expect(page_info.effective_download_chunk_size == 4096u)
                << "a sub-page chunk is clamped up to one page";
            expect(page_info.effective_download_ring_slots == 1u);
            expect(page_info.effective_download_staging_buffer_size == 4096u)
                << "the reported budget is the allocated one, not the request";
            if (page_file) {
                DStorageDeviceView source{buffer.view(0u, 1024u)};
                auto command = source.copy_to(page_file.view());
                page_stream << std::move(command) << synchronize();
                auto page_bytes = read_host_file(page_path);
                expect(page_bytes.size() == 4096u &&
                       std::memcmp(page_bytes.data(), pattern.data(), 4096u) == 0)
                    << "a 1 KiB ring still downloads correctly";
            }
        }
        auto huge_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = std::numeric_limits<size_t>::max(),
            .download_chunk_size = std::numeric_limits<size_t>::max(),
            .download_ring_slots = 1u});
        expect(static_cast<bool>(huge_stream))
            << "a SIZE_MAX ring geometry must resolve to a bounded stream";
        if (huge_stream) {
            auto huge_info = ext->query_stream_info(huge_stream);
            expect(huge_info.effective_download_chunk_size >= 4096u);
            expect(huge_info.effective_download_chunk_size == 64u * 1024u * 1024u)
                << "a SIZE_MAX chunk is clamped to the documented maximum";
            expect(huge_info.effective_download_staging_buffer_size ==
                   size_t{huge_info.effective_download_ring_slots} *
                       huge_info.effective_download_chunk_size)
                << "the reported budget is exactly slot_count * chunk";
            expect(huge_info.effective_download_staging_buffer_size <=
                   (size_t{1u} << 30u))
                << "the ring stays inside the documented budget clamp";
        }
        // The same hostile values on the *upload* side must not break either.
        auto huge_upload = ext->create_stream(DStorageStreamOption{
            .staging_buffer_size = std::numeric_limits<size_t>::max()});
        expect(static_cast<bool>(huge_upload))
            << "a SIZE_MAX staging budget must resolve to a bounded upload ring";
        if (huge_upload && requested_backend == "vk") {
            auto upload_geometry = ext->query_stream_info(huge_upload);
            expect(upload_geometry.effective_staging_buffer_size != 0u);
        }
    }

    // ---- 8r. a download stream reports no upload staging ring -------------
    if (requested_backend == "vk") {
        expect(info.effective_staging_buffer_size == 0u)
            << "a download stream allocates no upload staging ring";
        expect(upload_info.effective_staging_buffer_size != 0u)
            << "an upload stream reports the ring it allocated";
    }

    // ---- 8s. a D2H copy sees an earlier same-queue submission -------------
    // The readback copy *reads* the source in the transfer stage, so the barrier's
    // destination scope must contain `TRANSFER_READ` (the previous pass only listed
    // `TRANSFER_WRITE`, which does not make the producer's writes visible to those
    // reads).  The upload below is recorded on the COPY stream, which submits to the
    // same `VkQueue` as the download engine, so the only thing that can break this is
    // the missing memory dependency.
    {
        constexpr auto kOrderSize = size_t{1u} << 20u;
        auto order_pattern = make_pattern(kOrderSize, 0x5150a5a5u);
        Buffer<float> order_buffer = device.create_buffer<float>(
            kOrderSize / sizeof(float));
        // Deliberately no `synchronize()` between the upload and the download.
        staging_stream << order_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(order_pattern.data()),
                              kOrderSize / sizeof(float)});
        luisa::vector<uint8_t> order_destination(kOrderSize, kPoison);
        {
            DStorageDeviceView source{order_buffer};
            auto command = source.copy_to(order_destination.data(),
                                          order_destination.size());
            stream << std::move(command) << synchronize();
        }
        expect(bytes_equal(order_destination, order_pattern))
            << "a D2H copy must observe the writes of an earlier same-queue "
               "submission";
    }

        }

    // ---- 8t. one readback slot: many windows, no stale piece range --------
    // With a single ring slot the encoder blocks for the slot *after* it recorded the
    // window's pieces, and the publication worker runs the previous stage inside that
    // wait.  The piece list must therefore never be released from the publication
    // path: the previous implementation cleared it there, which made the next window's
    // already-recorded range either stale (a texture read out of range) or absent
    // (a sparse box failing its residency proof, deterministically, because the range
    // check bounds it against the list size).
    if (requested_backend == "vk") {
        constexpr auto kOneSlotWidth = 64u;
        constexpr auto kOneSlotHeight = 64u;
        luisa::vector<float> one_slot_texels(size_t{kOneSlotWidth} * kOneSlotHeight);
        for (auto i = 0u; i < one_slot_texels.size(); ++i) {
            one_slot_texels[i] = static_cast<float>(i) * 0.25f - 3.0f;
        }
        Image<float> one_slot_image = device.create_image<float>(
            PixelStorage::FLOAT1, kOneSlotWidth, kOneSlotHeight);
        staging_stream << one_slot_image.copy_from(luisa::span<const float>{one_slot_texels})
                       << synchronize();
        // 4 KiB windows of a 16 KiB plane: four windows, one slot.
        auto one_slot_stream = ext->create_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 4096u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 1u});
        expect(static_cast<bool>(one_slot_stream))
            << "a one-slot download ring is creatable";
        if (one_slot_stream) {
            expect(ext->query_stream_info(one_slot_stream)
                       .effective_download_ring_slots == 1u)
                << "the ring really has a single slot";
            auto expected = expected_float_texture_bytes(
                luisa::span<const float>{one_slot_texels},
                kOneSlotWidth, kOneSlotHeight, DStorageTextureLayout::Tight);
            luisa::vector<uint8_t> one_slot_output(expected.size(), kPoison);
            {
                DStorageDeviceView source{one_slot_image};
                auto command = source.copy_to(one_slot_output.data(),
                                              one_slot_output.size());
                one_slot_stream << std::move(command) << synchronize();
            }
            expect(bytes_equal(one_slot_output, expected))
                << "a multi-window texture download with one ring slot is exact";
            expect(ext->query_queue_status(one_slot_stream).pending_requests == 0u)
                << "a multi-window one-slot texture download retires its backlog";
        }
        // The sparse equivalent: one tile per window (chunk == native tile stride), so
        // a 2x2 tile box is four windows with one slot, i.e. the same "record pieces,
        // then block for the slot" interleaving - and a stale range is a hard
        // `Unsupported` failure here, not a silent pass.
        if (caps.supports_sparse_download) {
            auto one_slot_sparse = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, 512u, 512u, 1u);
            expect(static_cast<bool>(one_slot_sparse))
                << "a sparse image for the one-slot test is creatable";
            if (one_slot_sparse) {
                auto tile = one_slot_sparse.tile_size();
                auto stride = one_slot_sparse.tile_size_bytes();
                auto grid = uint2{(512u + tile.x - 1u) / tile.x,
                                  (512u + tile.y - 1u) / tile.y};
                auto tiles = size_t{grid.x} * grid.y;
                // The point of this row is a *multi-window* sparse download, so the box
                // must span more than one tile whatever the driver's tile shape is.
                expect(tiles >= 4u) << "the sparse box spans several tile windows";
                auto heap = device.allocate_sparse_texture_heap(stride * tiles);
                expect(static_cast<bool>(heap))
                    << "a sparse heap for the one-slot test is allocatable";
                if (heap) {
                    submit_sparse_update(
                        staging_stream,
                        one_slot_sparse.map_tile(uint2{0u, 0u}, grid, 0u, heap));
                    luisa::vector<float> sparse_texels(size_t{512u} * 512u);
                    for (auto i = 0u; i < sparse_texels.size(); ++i) {
                        sparse_texels[i] = static_cast<float>(i) * -0.125f + 1.5f;
                    }
                    staging_stream << one_slot_sparse.copy_from(
                                          uint2{0u, 0u}, grid, 0u, sparse_texels.data())
                                   << synchronize();
                    auto view = DStorageDeviceView::tiles(
                        one_slot_sparse, uint2{0u, 0u}, grid, 0u);
                    auto const &layout = view.sparse_layout();
                    auto packed_size = view.required_destination_size_bytes();
                    luisa::vector<uint8_t> packed(packed_size, kPoison);
                    auto const chunk = std::max<size_t>(stride, 4096u);
                    auto sparse_one_slot = ext->create_stream(DStorageStreamOption{
                        .type = DStorageStreamType::Download,
                        .download_staging_buffer_size = chunk,
                        .download_chunk_size = chunk,
                        .download_ring_slots = 1u});
                    expect(static_cast<bool>(sparse_one_slot))
                        << "a one-slot sparse download stream is creatable";
                    if (sparse_one_slot) {
                        if (chunk == stride) {
                            expect(ext->query_stream_info(sparse_one_slot)
                                       .effective_download_ring_slots == 1u);
                        }
                        auto command = view.copy_to(packed.data(), packed.size());
                        sparse_one_slot << std::move(command) << synchronize();
                        expect(ext->query_queue_status(sparse_one_slot).pending_requests == 0u)
                            << "a multi-window one-slot sparse download retires its "
                               "backlog";
                    }
                    luisa::vector<uint8_t> sparse_reference(
                        size_t{512u} * 512u * sizeof(float));
                    staging_stream << one_slot_sparse.copy_to(
                                          uint2{0u, 0u}, grid, 0u,
                                          reinterpret_cast<float *>(
                                              sparse_reference.data()))
                                   << synchronize();
                    // Decode from the layout record only (native tile pitch).
                    auto const unit = sizeof(float);
                    auto const native_row = size_t{layout.tile_shape.x} * unit;
                    auto const tight_row = dstorage_texture_tight_row_pitch(
                        PixelStorage::FLOAT1, 512u);
                    auto tiles_ok = true;
                    auto padding_ok = true;
                    for (auto ty = 0u; ty < grid.y; ++ty) {
                        for (auto tx = 0u; tx < grid.x; ++tx) {
                            auto ordinal = size_t{ty} * grid.x + tx;
                            auto ox = tx * tile.x;
                            auto oy = ty * tile.y;
                            auto w = std::min(tile.x, 512u - ox);
                            auto h = std::min(tile.y, 512u - oy);
                            auto *out = packed.data() + ordinal * layout.tile_size_bytes;
                            for (auto row = 0u; row < h; ++row) {
                                auto *want = sparse_reference.data() +
                                             ((size_t{oy + row} * tight_row +
                                               size_t{ox} * unit));
                                if (std::memcmp(out + size_t{row} * native_row, want,
                                                size_t{w} * unit) != 0) {
                                    tiles_ok = false;
                                }
                            }
                            for (auto row = 0u; row < layout.tile_shape.y; ++row) {
                                auto const filled = row < h ? size_t{w} * unit : size_t{0u};
                                auto const *row_bytes = out + size_t{row} * native_row;
                                for (auto i = filled; i < native_row; ++i) {
                                    if (row_bytes[i] != 0u) {
                                        padding_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    expect(tiles_ok)
                        << "a one-slot sparse download packs the native tile pitch";
                    expect(padding_ok)
                        << "a one-slot sparse download zeroes everything outside the "
                           "clipped extent";
                    submit_sparse_update(
                        staging_stream,
                        one_slot_sparse.unmap_tile(uint2{0u, 0u}, grid, 0u));
                }
            }
        }
    }

    // ---- 8u. a middle-chunk failure of a multi-chunk append poisons growth ---
    // Every chunk of a growing request owns the growth commitment, so a failure in the
    // *middle* of the request has to stop the committed watermark and fail the receipt;
    // the previous code only marked the first/last chunk, so the last chunk committed
    // the reservation (and the OS extended the file over the hole) after a middle chunk
    // had failed.
    if (requested_backend == "vk") {
        auto set_env = [](const char *name, const char *value) noexcept {
#if defined(_WIN32)
            _putenv_s(name, value);
#else
            ::setenv(name, value, 1);
#endif
        };
        auto clear_env = [](const char *name) noexcept {
#if defined(_WIN32)
            _putenv_s(name, "");
#else
            ::unsetenv(name);
#endif
        };
        auto multi_path = temp_path("lc_dstorage_download_multi_fault.bin");
        auto multi_file = ext->create_file(multi_path.string(), 0u);
        expect(static_cast<bool>(multi_file)) << "a multi-chunk fault file is creatable";
        constexpr auto kMultiChunk = size_t{4096u};
        constexpr auto kMultiSize = size_t{16u} * 1024u;// four chunks
        auto multi_bytes = make_pattern(kMultiSize, 0x5a5aa5a5u);
        Buffer<float> multi_buffer = device.create_buffer<float>(kMultiSize / sizeof(float));
        staging_stream << multi_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(multi_bytes.data()),
                              kMultiSize / sizeof(float)})
                       << synchronize();
        if (multi_file) {
            // The fault hits the *second* host stage of this fresh stream, i.e. chunk 2
            // of 4 - neither the first nor the last chunk.
            set_env("LUISA_VK_DSTORAGE_FAULT_STAGE", "2");
            auto multi_stream = ext->create_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = kMultiChunk,
                .download_chunk_size = kMultiChunk,
                .download_ring_slots = 1u});
            clear_env("LUISA_VK_DSTORAGE_FAULT_STAGE");
            expect(static_cast<bool>(multi_stream))
                << "a multi-chunk fault stream is creatable";
            if (multi_stream) {
                std::atomic_bool multi_reported{false};
                ext->set_error_callback(multi_stream,
                                        [&](const DStorageErrorRecord &) noexcept {
                                            multi_reported.store(true,
                                                                 std::memory_order_release);
                                        });
                DStorageDeviceView multi_source{multi_buffer};
                auto request = multi_file.append_from(multi_source);
                auto receipt = request.receipt;
                multi_stream << std::move(request.command) << synchronize();
                expect(receipt->failed())
                    << "a middle-chunk failure fails the append receipt";
                expect(!receipt->complete());
                expect(multi_reported.load(std::memory_order_acquire))
                    << "a middle-chunk failure reaches the installed handler";
                auto multi_info = ext->query_file_info(multi_file);
                expect(multi_info.growth_failed)
                    << "a middle chunk of a growing request poisons growth";
                expect(multi_info.committed_logical_size == 0u)
                    << "the committed watermark never advances over a hole";
                expect(ext->query_queue_status(multi_stream).pending_requests == 0u)
                    << "a failed multi-chunk request still retires its backlog";
                ext->set_error_callback(multi_stream, nullptr);
            }
            // The reservation made the whole range *addressable* (`prepare_capacity`), so
            // the file may already be `kMultiSize` bytes; what matters is that no later
            // chunk published its payload: everything after the failed chunk is still the
            // zero the OS produced, and only the chunks before the failure carry data.
            auto multi_out = read_host_file(multi_path);
            expect(multi_out.size() == kMultiSize)
                << "the reservation sizes the addressable range, never the committed one";
            if (multi_out.size() == kMultiSize) {
                expect(bytes_equal(luisa::span<const uint8_t>{multi_out.data(), kMultiChunk},
                                   luisa::span<const uint8_t>{multi_bytes.data(), kMultiChunk}))
                    << "the chunk that published before the failure is exact";
                auto later_chunks_are_zero = true;
                for (auto i = kMultiChunk; i < kMultiSize; ++i) {
                    if (multi_out[i] != 0u) {
                        later_chunks_are_zero = false;
                        break;
                    }
                }
                expect(later_chunks_are_zero)
                    << "no chunk after the failed one publishes its bytes";
            }
        }
    }

    // ---- 8v. an event destroyed immediately after signal(), in a loop -----
    // The publication worker defers the signal, the retirement entries carry the
    // event's wait token, and `~Event` takes that token's lock around its final
    // signaled-value wait *and* the timeline destruction.  Looping it under
    // LUISA_VULKAN_VALIDATION makes the ordering observable: a signal issued after the
    // snapshot used to destroy a semaphore a submitted batch still signalled.
    if (requested_backend == "vk") {
        auto stress_path = temp_path("lc_dstorage_download_event_stress.bin");
        auto stress_file = ext->create_file(stress_path.string(), 4096u);
        expect(static_cast<bool>(stress_file)) << "an event-stress file is creatable";
        if (stress_file) {
            constexpr auto kStressIterations = 128u;
            for (auto i = 0u; i < kStressIterations; ++i) {
                auto event = device.create_event();
                // `view()` takes element counts, so 1024 floats are the 4096 bytes of
                // the fixed destination.
                auto command = DStorageDeviceView{buffer.view(0u, 1024u)}
                                   .copy_to(stress_file.view());
                stream << std::move(command) << event.signal();
                // `event` dies here, while its deferred signal is still queued.
            }
            stream << synchronize();
            auto stress_bytes = read_host_file(stress_path);
            expect(stress_bytes.size() == 4096u &&
                   std::memcmp(stress_bytes.data(), pattern.data(), 4096u) == 0)
                << "every immediate-destruction iteration still published its bytes";
        }
    }

    // ---- 8w. a queued unmap cannot release tiles a submitted copy reads ---
    // The sparse download keeps its read-only residency transaction (and therefore the
    // device-wide sparse registry lock) until the copy's fence completed, exactly like
    // the sparse-binding path.  An unmap queued right after the encode therefore cannot
    // commit while the GPU is still reading the tiles: this row must neither deadlock
    // nor lose a byte.
    if (requested_backend == "vk" && caps.supports_sparse_download) {
        auto race_image = device.create_sparse_image<float>(
            PixelStorage::FLOAT1, 512u, 512u, 1u);
        expect(static_cast<bool>(race_image)) << "a sparse race image is creatable";
        if (race_image) {
            auto tile = race_image.tile_size();
            auto stride = race_image.tile_size_bytes();
            auto grid = uint2{(512u + tile.x - 1u) / tile.x,
                              (512u + tile.y - 1u) / tile.y};
            auto tiles = size_t{grid.x} * grid.y;
            expect(tiles >= 4u) << "the raced box spans several tile windows";
            auto heap = device.allocate_sparse_texture_heap(stride * tiles);
            expect(static_cast<bool>(heap)) << "a sparse race heap is allocatable";
            if (heap) {
                submit_sparse_update(
                    staging_stream,
                    race_image.map_tile(uint2{0u, 0u}, grid, 0u, heap));
                luisa::vector<float> race_texels(size_t{512u} * 512u);
                for (auto i = 0u; i < race_texels.size(); ++i) {
                    race_texels[i] = static_cast<float>(i) * 0.5f - 7.0f;
                }
                staging_stream << race_image.copy_from(uint2{0u, 0u}, grid, 0u,
                                                       race_texels.data())
                               << synchronize();
                auto view = DStorageDeviceView::tiles(race_image, uint2{0u, 0u}, grid, 0u);
                luisa::vector<uint8_t> race_packed(
                    view.required_destination_size_bytes(), kPoison);
                auto const chunk = std::max<size_t>(stride, 4096u);
                auto race_stream = ext->create_stream(DStorageStreamOption{
                    .type = DStorageStreamType::Download,
                    .download_staging_buffer_size = chunk,
                    .download_chunk_size = chunk,
                    .download_ring_slots = 1u});
                expect(static_cast<bool>(race_stream))
                    << "a sparse race stream is creatable";
                if (race_stream) {
                    // Encoded (and submitted) but not synchronized: the unmap below is
                    // queued while the copy may still be reading the tiles.
                    auto command = view.copy_to(race_packed.data(), race_packed.size());
                    race_stream << std::move(command);
                    submit_sparse_update(
                        staging_stream,
                        race_image.unmap_tile(uint2{0u, 0u}, grid, 0u));
                    race_stream << synchronize();
                    auto const unit = sizeof(float);
                    auto const native_row = size_t{tile.x} * unit;
                    auto const tight_row = dstorage_texture_tight_row_pitch(
                        PixelStorage::FLOAT1, 512u);
                    auto const *loaded = reinterpret_cast<const uint8_t *>(race_texels.data());
                    auto race_ok = true;
                    for (auto ty = 0u; ty < grid.y; ++ty) {
                        for (auto tx = 0u; tx < grid.x; ++tx) {
                            auto ordinal = size_t{ty} * grid.x + tx;
                            auto ox = tx * tile.x;
                            auto oy = ty * tile.y;
                            auto w = std::min(tile.x, 512u - ox);
                            auto h = std::min(tile.y, 512u - oy);
                            auto const *out = race_packed.data() +
                                              ordinal * view.sparse_layout().tile_size_bytes;
                            for (auto row = 0u; row < h; ++row) {
                                auto const *want = loaded +
                                                   (size_t{oy + row} * tight_row +
                                                    size_t{ox} * unit);
                                if (std::memcmp(out + size_t{row} * native_row, want,
                                                size_t{w} * unit) != 0) {
                                    race_ok = false;
                                }
                            }
                        }
                    }
                    expect(race_ok)
                        << "a copy whose residency was proven through its fence is exact "
                           "even with an unmap queued right behind it";
                }
            }
        }
    }


    // ---- 9. negative capability checks ------------------------------------
    // Creating a stream with an unsupported option is a fatal contract error in
    // `DStorageExt::create_stream()`, so the documented rejection is observed
    // through the same generic guard the frontend runs (and through the reported
    // capabilities), not by aborting this process.
    expect(!dstorage_stream_option_error(DStorageStreamOption{
                                             .type = DStorageStreamType::Download,
                                             .download_file_io_mode = DStorageFileIOMode::Native},
                                         caps)
                .empty())
        << "a forced Native download stream must fail closed";
    expect(!dstorage_stream_option_error(DStorageStreamOption{
                                             .type = DStorageStreamType::Download,
                                             .require_hardware_direct_io = true},
                                         caps)
                .empty())
        << "require_hardware_direct_io must fail without a native engine";
    // A forced upload `HostStaged` request is legal exactly on a backend that
    // advertises the staged upload ring (Vulkan does, CUDA does not).
    expect(dstorage_stream_option_error(
               DStorageStreamOption{
                   .type = DStorageStreamType::Upload,
                   .upload_file_io_mode = DStorageUploadFileIOMode::HostStaged},
               caps)
               .empty() == caps.supports_upload_host_staged_io)
        << "a forced upload HostStaged request follows the advertised capability";
    expect(dstorage_stream_option_error(DStorageStreamOption{
                                            .type = DStorageStreamType::Download},
                                        caps)
               .empty())
        << "the staged Auto/HostStaged download options stay legal";
    expect(ext->supports_stream_type(DStorageStreamType::Download))
        << "the backend reports Download as supported";
    // Sparse download is claimed exactly where a real route exists (the rows above
    // prove the route on Vulkan); a backend that does not claim it must reject a
    // sparse-tile request instead of producing bytes.
    if (requested_backend != "vk") {
        expect(!caps.supports_sparse_download);
    }

    // Legacy read-only opening is untouched: an empty file is still invalid.
    auto empty_path = temp_path("lc_dstorage_download_empty.bin");
    write_host_file(empty_path, luisa::span<const uint8_t>{});
    auto empty_file = ext->open_file(empty_path.string());
    expect(!empty_file) << "open_file(path) still rejects an empty file";

    // A writable open of an existing file keeps its bytes readable through the
    // positional route and is never mapped as a whole file.
    auto readwrite = ext->open_file(
        fixed_path.string(),
        DStorageFileOpenOption{.allow_full_mmap = true,
                               .access = DStorageFileAccess::ReadWrite});
    expect(static_cast<bool>(readwrite)) << "a ReadWrite open is granted";
    if (readwrite) {
        expect(readwrite.access() == DStorageFileAccess::ReadWrite);
        auto file_info = ext->query_file_info(readwrite);
        expect(!file_info.hardware_direct_upload);
        expect(!file_info.route_limited_by_mapping_coherence);
    }

    LUISA_INFO("Direct-storage download test finished on '{}'.", device.backend_name());
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    auto &device = dc->device;
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    test_download(device, argc > 1 && argv[1] != nullptr ? luisa::string_view{argv[1]} : luisa::string_view{});
    return 0;
}
