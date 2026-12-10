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
#include <filesystem>
#include <fstream>

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/event.h>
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
    if (requested_backend != "cuda") {
        // Upload-only backends must keep failing closed, and nothing below may
        // pretend otherwise.
        expect(!caps.supports_download)
            << "only the CUDA backend advertises download support in this phase";
        LUISA_INFO("Skipping download section: backend '{}' reports no download "
                   "engine.",
                   device.backend_name());
        return;
    }
    expect(caps.supports_download) << "CUDA must advertise the staged download engine";
    expect(caps.supports_zero_copy_host_download) << "pinned destinations are direct D2H";
    expect(caps.supports_external_host_download) << "raw/pinned destinations are accepted";
    expect(caps.supports_multi_subresource_download) << "mip chains are one copy per level";
    expect(!caps.supports_native_file_download) << "no cuFile engine is claimed";
    expect(!caps.supports_native_file_upload) << "no cuFile engine is claimed";
    expect(!caps.download_hardware_direct_io) << "staged output is never hardware-direct";
    expect(!caps.supports_sparse_download) << "CUDA has no sparse download";
    expect(!caps.supports_device_registration) << "no native buffer registration";
    expect(caps.download_staging_buffer_size != 0u) << "the ring budget is reported";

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
        constexpr auto kRowSplitWidth = 2048u;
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
    expect(!dstorage_stream_option_error(DStorageStreamOption{
                                             .type = DStorageStreamType::Upload,
                                             .upload_file_io_mode = DStorageUploadFileIOMode::HostStaged},
                                         caps)
                .empty())
        << "the upload HostStaged ring is not advertised and must be rejected";
    expect(dstorage_stream_option_error(DStorageStreamOption{
                                            .type = DStorageStreamType::Download},
                                        caps)
               .empty())
        << "the staged Auto/HostStaged download options stay legal";
    expect(ext->supports_stream_type(DStorageStreamType::Download))
        << "the backend reports Download as supported";
    // Sparse download is not claimed, so a sparse-tile request has no route (the
    // dispatch rejects it instead of producing bytes).
    expect(!caps.supports_sparse_download);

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