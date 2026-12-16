/*
 * Tutorial 12: Direct Storage (`Device::create_dstorage_stream`) in both directions
 *
 * The runtime direct-storage API moves bytes between the file system / pinned host memory and the
 * GPU without going through LuisaCompute's ordinary upload commands.  This
 * tutorial walks through the whole public contract of the extension on a small,
 * deterministic payload:
 *
 *  1. capability probing and the two stream directions (`Upload` / `Download`);
 *  2. a host pattern -> file -> device buffer upload (the classic read direction);
 *  3. device buffer -> backend-owned host memory and -> raw host memory;
 *  4. device buffer -> a fixed file view, -> a growing file and -> two appends
 *     whose receipts report the reserved offsets and the committed size;
 *  5. uploading the *result* of a download back into the device (the two streams
 *     are ordered with an explicit `synchronize()`, so no event is required);
 *  6. a sparse-tile download, guarded by the reported capability.
 *
 * What you will learn:
 *  - A stream carries exactly one direction: create two streams and order them
 *    explicitly instead of mixing read and write commands on one stream.
 *  - A `DStorageFileView` is an immutable snapshot: a fixed write address a range
 *    inside the committed file and never grows it, while
 *    `DStorageFile::copy_from(offset, ...)` / `append_from(...)` grow a writable
 *    file and zero-fill the reservation gap.
 *  - `DStorageAppendReceipt` is the only way to learn where an append landed; its
 *    `complete()`/`offset_bytes()`/`committed_size()` are only valid after the
 *    stream reached its final synchronization point.
 *  - Sparse tiles are published in the *resource's own* layout
 *    (`DStorageDeviceView::tiles()` + `sparse_layout()`), not in a portable file
 *    format, and CUDA does not support them at all.
 *
 * Backends: `dx` and `vk` implement both directions; `cuda` implements both but has
 * no sparse resources, so the sparse section is skipped there.  Every other backend
 * (e.g. `fallback`) has no direct storage at all and the tutorial exits cleanly with
 * a message.
 *
 * Usage: tutorial_12_dstorage <backend> [--keep-files] [--offline]
 *   --keep-files   keep the temporary directory (default: it is removed)
 *   --offline      accepted for uniformity with the other tutorials; this tutorial
 *                  never opens a window, so it has no other effect.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>

#include <luisa/luisa-compute.h>
#include <luisa/runtime/dstorage.h>

using namespace luisa;
using namespace luisa::compute;

namespace {

/// Payload size of the tutorial.  Small enough to run in a fraction of a second on
/// every backend, large enough that the ring/chunking of a download actually happens.
constexpr size_t kPayloadBytes = 256u * 1024u;
constexpr uint32_t kPatternSeed = 0x9e3779b9u;
/// Guard byte of the host destinations: a download must not touch the byte after
/// its own range.
constexpr uint8_t kGuard = 0xA5u;

/// Deterministic byte pattern, so two runs (and two backends) publish the same bytes.
[[nodiscard]] uint8_t pattern_byte(size_t i) noexcept {
    auto v = static_cast<uint32_t>(i) * 2654435761u + kPatternSeed;
    return static_cast<uint8_t>((v >> 13u) ^ v);
}

[[nodiscard]] luisa::vector<uint8_t> make_pattern(size_t size) noexcept {
    luisa::vector<uint8_t> data(size);
    for (auto i = size_t{0u}; i < size; i++) { data[i] = pattern_byte(i); }
    return data;
}

void write_host_file(std::filesystem::path const &path,
                     luisa::span<const uint8_t> bytes) noexcept {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.flush();
}

[[nodiscard]] luisa::vector<uint8_t> read_host_file(std::filesystem::path const &path) noexcept {
    std::ifstream in{path, std::ios::binary};
    return luisa::vector<uint8_t>{std::istreambuf_iterator<char>{in},
                                  std::istreambuf_iterator<char>{}};
}

[[nodiscard]] bool bytes_equal(luisa::span<const uint8_t> a,
                               luisa::span<const uint8_t> b) noexcept {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

/// Report a byte-exact comparison once, so the console reads like a checklist.
void check(bool ok, char const *what) noexcept {
    // Never fatal: the tutorial reports a failed check and returns a non-zero exit
    // code from `main`, so a reader can see every failing step of one run.
    if (ok) {
        LUISA_INFO("  [ ok ] {}", what);
    } else {
        LUISA_WARNING("  [FAIL] {}", what);
    }
}

/// Removes the temporary directory on scope exit (unless `--keep-files`).
class TempDirectory {

private:
    std::filesystem::path _path;
    bool _keep{false};

public:
    TempDirectory(std::filesystem::path path, bool keep) noexcept
        : _path{std::move(path)}, _keep{keep} {
        std::error_code ec;
        std::filesystem::create_directories(_path, ec);
        if (ec) { LUISA_WARNING("Cannot create \"{}\": {}", _path.string(), ec.message()); }
    }
    TempDirectory(TempDirectory const &) = delete;
    TempDirectory &operator=(TempDirectory const &) = delete;
    ~TempDirectory() noexcept {
        if (_keep) {
            LUISA_INFO("Keeping the temporary directory \"{}\" (--keep-files).", _path.string());
            return;
        }
        std::error_code ec;
        std::filesystem::remove_all(_path, ec);
        if (ec) {
            // Never fatal from a destructor: only report it.
            LUISA_WARNING("Cannot remove \"{}\": {}", _path.string(), ec.message());
        }
    }
    [[nodiscard]] auto const &path() const noexcept { return _path; }
    [[nodiscard]] std::filesystem::path file(luisa::string_view name) const {
        return _path / std::string{name};
    }
};

}// namespace

int main(int argc, char *argv[]) {
    // The tutorial never needs a window, but every other tutorial accepts
    // `--offline`; accept it here too so a uniform command line keeps working.
    luisa::string backend;
    bool keep_files = false;
    for (auto i = 1; i < argc; i++) {
        auto arg = std::string_view{argv[i]};
        if (arg == "--offline") {
            continue;
        } else if (arg == "--keep-files") {
            keep_files = true;
        } else if (!arg.empty() && arg.front() != '-' && backend.empty()) {
            backend = luisa::string{argv[i]};
        } else {
            LUISA_WARNING("Ignoring the unknown argument \"{}\".", arg);
        }
    }
    if (backend.empty()) {
        LUISA_INFO("Usage: {} <backend:dx|vk|cuda|...> [--keep-files] [--offline]",
                   argc > 0 ? argv[0] : "tutorial_12_dstorage");
        return 0;
    }

    Context context{argv[0]};
    Device device = context.create_device(backend);
    auto *ext = &device;
    if (ext == nullptr) {
        LUISA_INFO("Backend \"{}\" has no direct storage "
                   "(the fallback/CPU backends have no direct-storage path), so this "
                   "tutorial has nothing to do here. Run it with dx, vk or cuda.",
                   device.backend_name());
        return 0;
    }

    auto const caps = ext->query_dstorage_capabilities();
    LUISA_INFO("=================================================================");
    LUISA_INFO("Direct storage on '{}'", device.backend_name());
    LUISA_INFO("  supports_download             {}", caps.supports_download);
    LUISA_INFO("  supports_sparse_download      {}", caps.supports_sparse_download);
    LUISA_INFO("  supports_host_allocation      {}", caps.supports_host_allocation);
    LUISA_INFO("  supports_zero_copy_host       {}", caps.supports_zero_copy_host_download);
    LUISA_INFO("  supports_external_host        {}", caps.supports_external_host_download);
    LUISA_INFO("  supports_native_file_upload   {}", caps.supports_native_file_upload);
    LUISA_INFO("  supports_native_file_download {}", caps.supports_native_file_download);
    LUISA_INFO("  download hw-direct            {}", caps.download_hardware_direct_io);
    LUISA_INFO("  download staging budget       {}", caps.download_staging_buffer_size);
    LUISA_INFO("=================================================================");
    if (!caps.supports_download) {
        LUISA_INFO("Backend \"{}\" is upload-only: the download half of this tutorial is "
                   "skipped.",
                   device.backend_name());
    }

    TempDirectory temp_dir{
        std::filesystem::temp_directory_path() / "luisa_tutorial_12_dstorage", keep_files};
    auto const pattern = make_pattern(kPayloadBytes);
    auto any_failed = false;
    auto check_ok = [&any_failed](bool ok, char const *what) noexcept {
        check(ok, what);
        any_failed = any_failed || !ok;
    };

    // ---- 1. an Upload stream: file -> device ------------------------------
    // A stream carries exactly one direction.  `Upload` accepts the read commands
    // (`DStorageFile`/`DStorageFileView::copy_to`), `Download` accepts the write
    // commands (`DStorageDeviceView::copy_to` / `DStorageFile::copy_from`).
    auto input_path = temp_dir.file("input.bin");
    write_host_file(input_path, pattern);
    {
        auto upload_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .source = DStorageStreamSource::FileSource});
        if (!upload_stream) {
            LUISA_ERROR("Cannot create the upload stream.");
            return 1;
        }
        auto input_file = ext->open_dstorage_file(input_path.string());
        if (!input_file) {
            LUISA_ERROR("Cannot open \"{}\".", input_path.string());
            return 1;
        }
        auto buffer = device.create_buffer<uint8_t>(kPayloadBytes);
        upload_stream << input_file.copy_to(buffer) << synchronize();
        LUISA_INFO("Uploaded {} byte(s) from \"{}\" into a device buffer.",
                   kPayloadBytes, input_path.string());

        // ---- 2. the same bytes leave the device again ----------------------
        if (!caps.supports_download) {
            LUISA_INFO("Skipping every download step: this backend reports no download "
                       "engine.");
            return any_failed ? 1 : 0;
        }
        // A Download stream has its own queue/ring, so it is a *separate* stream
        // object.  Ordering between the two directions is explicit (see step 3).
        auto download_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .source = DStorageStreamSource::FileSource,
            .type = DStorageStreamType::Download});
        if (!download_stream) {
            LUISA_ERROR("Cannot create the download stream.");
            return 1;
        }
        auto const stream_info = download_stream.query_info();
        LUISA_INFO("Download stream: type = {}, ring slots = {}, chunk = {} byte(s), "
                   "budget = {} byte(s), io threads = {}.",
                   dstorage_stream_type_name(stream_info.type),
                   stream_info.effective_download_ring_slots,
                   stream_info.effective_download_chunk_size,
                   stream_info.effective_download_staging_buffer_size,
                   stream_info.effective_io_threads);

        // ---- 2a. device buffer -> backend-owned host memory ----------------
        // `allocate_host_memory()` with `DStorageHostMemoryUsage::Download` gives a
        // range the backend itself can write, so a backend that supports the
        // zero-copy route needs no readback ring plus `memcpy`.
        if (caps.supports_host_allocation && caps.supports_zero_copy_host_download) {
            auto owned = ext->allocate_dstorage_host_memory(
                kPayloadBytes, DStorageHostMemoryOption{
                                   .usage = DStorageHostMemoryUsage::Download});
            if (!owned) {
                LUISA_ERROR("Cannot allocate {} byte(s) of Download host memory.",
                            kPayloadBytes);
                any_failed = true;
            } else {
                DStorageDeviceView source{buffer};
                download_stream << source.copy_to(owned) << synchronize();
                check_ok(bytes_equal(
                             luisa::span<const uint8_t>{
                                 static_cast<const uint8_t *>(owned.data()), kPayloadBytes},
                             pattern),
                         "device buffer -> backend-owned host memory");
            }
        } else {
            LUISA_INFO("Skipping the owned-host download: supports_host_allocation = {}, "
                       "supports_zero_copy_host_download = {}.",
                       caps.supports_host_allocation,
                       caps.supports_zero_copy_host_download);
        }

        // ---- 2b. device buffer -> raw host bytes ---------------------------
        // A raw destination has no registered handle: the backend stages it, so the
        // caller's memory has to stay alive and untouched until the final
        // synchronization.  Every guard byte after the range is checked, so a
        // transfer that writes past its destination cannot pass on a single lucky
        // byte.
        if (caps.supports_external_host_download) {
            luisa::vector<uint8_t> raw(kPayloadBytes + 16u, kGuard);
            DStorageDeviceView source{buffer};
            download_stream << source.copy_to(raw.data(), raw.size()) << synchronize();
            auto const raw_payload_ok =
                bytes_equal(luisa::span<const uint8_t>{raw.data(), kPayloadBytes}, pattern);
            auto const raw_guard_ok = std::all_of(
                raw.begin() + static_cast<std::ptrdiff_t>(kPayloadBytes), raw.end(),
                [](uint8_t byte) noexcept { return byte == kGuard; });
            check_ok(raw_payload_ok && raw_guard_ok,
                     "device buffer -> raw host memory (every guard byte preserved)");
        } else {
            LUISA_INFO("Skipping the raw-host download: "
                       "supports_external_host_download is false.");
        }

        // ---- 2c. a *fixed* file write --------------------------------------
        // `DStorageFileView` is an immutable snapshot of a committed range: a fixed
        // write neither grows the file nor touches a byte outside the view.
        auto fixed_path = temp_dir.file("out_fixed.bin");
        auto fixed_written = false;
        {
            auto file = ext->create_dstorage_file(fixed_path.string(), kPayloadBytes);
            if (!file) {
                LUISA_ERROR("Cannot create \"{}\".", fixed_path.string());
                any_failed = true;
            } else {
                DStorageDeviceView source{buffer};
                download_stream << source.copy_to(file.view()) << synchronize();
                check_ok(file.size_bytes() == kPayloadBytes,
                         "a fixed write never changes the file size");
                fixed_written = true;
            }
        }// <- the writable DStorage handle is closed here, before any OS read
        // Reading the file *while* a writable DStorage handle is still open is not
        // portable: Windows refuses a second open of a file opened for writing, and a
        // buffered reader can observe a stale view on other systems.  Every file read
        // of this tutorial therefore happens after the handle was destroyed.
        if (fixed_written) {
            check_ok(bytes_equal(read_host_file(fixed_path), pattern),
                     "device buffer -> fixed file view");
        }

        // ---- 2d. a *growing* file ------------------------------------------
        // `copy_from(offset, source)` may extend the file; the gap between the old
        // committed size and the write is zero-filled by the backend, and
        // `size_bytes()` only advances once the growth committed.
        auto grow_path = temp_dir.file("out_grow.bin");
        auto grown_written = false;
        {
            auto file = ext->create_dstorage_file(grow_path.string(), 0u);
            if (!file) {
                LUISA_ERROR("Cannot create \"{}\".", grow_path.string());
                any_failed = true;
            } else {
                check_ok(file.size_bytes() == 0u,
                         "a created zero-length file is an append/grow output");
                DStorageDeviceView source{buffer};
                download_stream << file.copy_from(0u, source) << synchronize();
                check_ok(file.size_bytes() == kPayloadBytes,
                         "the growing write commits the new size");
                grown_written = true;
            }
        }// <- the writable handle is closed here (the round trip below reopens it)
        if (grown_written) {
            check_ok(bytes_equal(read_host_file(grow_path), pattern),
                     "the grown file holds the exact bytes");
        }

        // ---- 2e. two appends and their receipts ----------------------------
        // An append reserves its range at submission time; the receipt reports the
        // offset and the committed size *after* the stream synchronized.
        auto append_path = temp_dir.file("out_append.bin");
        auto appends_written = false;
        {
            auto file = ext->create_dstorage_file(append_path.string(), 0u);
            if (!file) {
                LUISA_ERROR("Cannot create \"{}\".", append_path.string());
                any_failed = true;
            } else {
                auto const half = kPayloadBytes / 2u;
                auto first = DStorageDeviceView{buffer.view(0u, half)};
                auto second = DStorageDeviceView{buffer.view(half, half)};
                auto request_a = file.append_from(first);
                auto request_b = file.append_from(second);
                auto receipt_a = request_a.receipt;
                auto receipt_b = request_b.receipt;
                check_ok(receipt_a != nullptr && receipt_b != nullptr &&
                             receipt_a->pending() && receipt_b->pending(),
                         "an append receipt starts pending");
                download_stream << std::move(request_a.command)
                                << std::move(request_b.command) << synchronize();
                check_ok(receipt_a != nullptr && receipt_a->complete() &&
                             receipt_a->offset_bytes() == 0u &&
                             receipt_a->committed_size() == half,
                         "the first append reserved [0, half) and committed it");
                check_ok(receipt_b != nullptr && receipt_b->complete() &&
                             receipt_b->offset_bytes() == half &&
                             receipt_b->committed_size() == kPayloadBytes,
                         "the second append continued at the frontier");
                appends_written = true;
            }
        }// <- the writable handle is closed here, before the OS read below
        if (appends_written) {
            check_ok(bytes_equal(read_host_file(append_path), pattern),
                     "the appended file holds both halves in order");
        }

        // ---- 3. upload the download's result back into the device ----------
        // The two streams are ordered explicitly: after the download stream
        // synchronized, the file bytes are durable and an upload stream may read
        // them.  (`Event`s order the two directions without a host round trip on the
        // backends that implement them; `synchronize()` is used here because it
        // exists on every backend, including hosts without the Vulkan ICD the CUDA
        // event implementation needs.)
        if (auto grown = ext->open_dstorage_file(grow_path.string()); grown) {
            auto round_trip = device.create_buffer<uint8_t>(kPayloadBytes);
            upload_stream << grown.copy_to(round_trip) << synchronize();
            luisa::vector<uint8_t> readback(kPayloadBytes);
            auto compute_stream = device.create_stream(StreamTag::COPY);
            compute_stream << round_trip.copy_to(luisa::span{readback}) << synchronize();
            check_ok(bytes_equal(readback, pattern),
                     "download -> upload round trip through the file system");
            // The route of one file handle is a public report, not a guess:
            // `query_file_info()` answers with the *selected* per-direction mode and
            // the access/size state the shared control block holds.
            auto info = ext->query_dstorage_file_info(grown);
            LUISA_INFO("  file route: access = {}, committed = {} byte(s), "
                       "upload mode = {}, download mode = {}.",
                       dstorage_file_access_name(info.access), info.committed_logical_size,
                       dstorage_upload_file_io_mode_name(info.selected_upload_mode),
                       dstorage_file_io_mode_name(info.selected_download_mode));
        } else {
            LUISA_ERROR("Cannot reopen \"{}\" for the round trip.", grow_path.string());
            any_failed = true;
        }

        // ---- 4. sparse-tile download, guarded by the capability ------------
        // Sparse resources are addressed in *tiles*; the published bytes are the
        // resource's own packed tile layout (x fastest, then y, then z), each tile
        // stored at its native shape pitch with every texel outside the clipped
        // extent zeroed.  Keep `DStorageDeviceView::sparse_layout()` with the bytes:
        // the output carries no header.  CUDA has no sparse resources here, so it
        // must skip this section instead of pretending.
        if (!caps.supports_sparse_download || !caps.supports_sparse_texture) {
            LUISA_INFO("Skipping the sparse-tile download: supports_sparse_download = "
                       "{}, supports_sparse_texture = {} on '{}'.",
                       caps.supports_sparse_download, caps.supports_sparse_texture,
                       device.backend_name());
        } else {
            constexpr auto width = 128u;
            constexpr auto height = 128u;
            auto image = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, width, height, 1u);
            if (!image) {
                LUISA_ERROR("Cannot create the sparse test image.");
                any_failed = true;
            } else {
                auto tile = image.tile_size();
                auto stride = image.tile_size_bytes();
                auto grid = uint2{(width + tile.x - 1u) / tile.x,
                                  (height + tile.y - 1u) / tile.y};
                LUISA_INFO("  sparse image {}x{}: tile {}x{} texel(s), {} byte(s) per "
                           "tile, tile grid {}x{}.",
                           width, height, tile.x, tile.y, stride, grid.x, grid.y);
                auto heap = device.allocate_sparse_texture_heap(
                    stride * size_t{grid.x} * grid.y);
                if (!heap) {
                    LUISA_ERROR("Cannot allocate the sparse heap.");
                    any_failed = true;
                } else {
                    luisa::vector<float> texels(size_t{width} * height);
                    for (auto i = size_t{0u}; i < texels.size(); i++) {
                        texels[i] = static_cast<float>(pattern_byte(i) % 32u) * 0.25f;
                    }
                    // Residency is a queue operation: map, fill, then download.
                    SparseCommandList map_list;
                    map_list << image.map_tile(uint2{0u}, grid, 0u, heap);
                    auto staging_stream = device.create_stream(StreamTag::COPY);
                    staging_stream << map_list.commit();
                    staging_stream << image.copy_from(uint2{0u}, grid, 0u, texels.data())
                                   << synchronize();

                    auto sparse_path = temp_dir.file("out_sparse.bin");
                    auto view = DStorageDeviceView::tiles(image, uint2{0u}, grid, 0u);
                    auto const &layout = view.sparse_layout();
                    auto const packed_bytes = view.required_destination_size_bytes();
                    auto const tile_count = size_t{grid.x} * size_t{grid.y};
                    // The packed output size is *exact*: one stride per tile of the
                    // addressed grid, nothing else.  Both public spellings of it (the
                    // view's checked size and the layout's product) have to agree with
                    // the addressable grid, so a consumer never has to guess a header or
                    // a padding convention.
                    check_ok(!layout.output_size_overflow() &&
                                 layout.tile_size_bytes == stride &&
                                 layout.tile_count.x == grid.x &&
                                 layout.tile_count.y == grid.y &&
                                 layout.tile_count.z == 1u &&
                                 layout.output_size_bytes() == packed_bytes &&
                                 packed_bytes == tile_count * stride,
                             "the packed size is exactly tile_count * the resource's tile "
                             "size (checked, no header, no padding)");
                    auto sparse_written = false;
                    {
                        auto file = ext->create_dstorage_file(sparse_path.string(), packed_bytes);
                        if (!file) {
                            LUISA_ERROR("Cannot create \"{}\".", sparse_path.string());
                            any_failed = true;
                        } else {
                            download_stream << view.copy_to(file.view()) << synchronize();
                            sparse_written = true;
                        }
                    }// <- the writable handle is closed here, before the OS read below
                    if (sparse_written) {
                        auto packed = read_host_file(sparse_path);
                        // Decode the output from `sparse_layout()` only: the consumer
                        // knows the tile shape and the stride, nothing else.
                        auto const native_row = size_t{layout.tile_shape.x} * sizeof(float);
                        auto const tile_rows_bytes = native_row * size_t{layout.tile_shape.y};
                        auto const layout_ok = packed.size() == packed_bytes &&
                                               layout.tile_shape.x != 0u &&
                                               layout.tile_shape.y != 0u &&
                                               native_row != 0u &&
                                               tile_rows_bytes <= stride;
                        check_ok(layout_ok,
                                 "the output file holds exactly the packed layout size");
                        // Padding *first*: every byte outside the clipped extent - the
                        // tail of each written row, every unused tile row and the whole
                        // tail of the stride - has to be zero.  Checking it before the
                        // texel comparison means a padding defect can never be hidden
                        // behind a decode step that happens to compare the same area.
                        auto padding_ok = layout_ok;
                        auto texels_ok = layout_ok;
                        if (layout_ok) {
                            for (auto ty = 0u; ty < grid.y; ty++) {
                                for (auto tx = 0u; tx < grid.x; tx++) {
                                    auto const ordinal = size_t{ty} * grid.x + tx;
                                    auto const off = ordinal * stride;
                                    auto const w = std::min(tile.x, width - tx * tile.x);
                                    auto const h = std::min(tile.y, height - ty * tile.y);
                                    auto const *base = packed.data() + off;
                                    // Tail of each written row.
                                    for (auto row = 0u; row < h; row++) {
                                        auto const *row_bytes = base + size_t{row} * native_row;
                                        for (auto i = size_t{w} * sizeof(float); i < native_row; i++) {
                                            if (row_bytes[i] != 0u) { padding_ok = false; }
                                        }
                                    }
                                    // Whole unused tile rows.
                                    for (auto row = h; row < layout.tile_shape.y; row++) {
                                        auto const *row_bytes = base + size_t{row} * native_row;
                                        for (auto i = size_t{0u}; i < native_row; i++) {
                                            if (row_bytes[i] != 0u) { padding_ok = false; }
                                        }
                                    }
                                    // The tail of the stride after the tile rows.
                                    for (auto i = tile_rows_bytes; i < stride; i++) {
                                        if (base[i] != 0u) { padding_ok = false; }
                                    }
                                }
                            }
                        }
                        check_ok(padding_ok,
                                 "every padding byte (row tails, unused rows, stride tail) "
                                 "is zero");
                        if (layout_ok) {
                            for (auto ty = 0u; ty < grid.y; ty++) {
                                for (auto tx = 0u; tx < grid.x; tx++) {
                                    auto const ordinal = size_t{ty} * grid.x + tx;
                                    auto const off = ordinal * stride;
                                    auto const w = std::min(tile.x, width - tx * tile.x);
                                    auto const h = std::min(tile.y, height - ty * tile.y);
                                    for (auto row = 0u; row < h; row++) {
                                        auto const *want = reinterpret_cast<const uint8_t *>(
                                            texels.data() +
                                            size_t{ty * tile.y + row} * width +
                                            size_t{tx * tile.x});
                                        auto const *got = packed.data() + off +
                                                          size_t{row} * native_row;
                                        if (std::memcmp(got, want,
                                                        size_t{w} * sizeof(float)) != 0) {
                                            texels_ok = false;
                                        }
                                    }
                                }
                            }
                        }
                        check_ok(texels_ok, "every sparse tile holds its own texels");
                    }
                    SparseCommandList unmap_list;
                    unmap_list << image.unmap_tile(uint2{0u}, grid, 0u);
                    staging_stream << unmap_list.commit() << synchronize();
                }
            }
        }
    }// <- every DStorageFile / stream dies here, before the directory is removed

    LUISA_INFO("=================================================================");
    if (any_failed) {
        LUISA_WARNING("Tutorial 12 finished with FAILED checks (see above).");
        return 1;
    }
    LUISA_INFO("Tutorial 12 finished: every check passed on '{}'.", device.backend_name());
    return 0;
}