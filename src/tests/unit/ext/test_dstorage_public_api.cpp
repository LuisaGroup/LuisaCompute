// Host-only regression test for the DStorage download-phase public API slice.
//
// Nothing here needs a GPU, a driver, a backend or an OS file: the test pins the
// *frontend* contracts that phase 02's download engines and validation are
// written against.
//
//   * the appended stream-option fields, their conservative defaults and the
//     aggregate-initialisation compatibility of every legacy brace list;
//   * the self-consistency/capability guards
//     (`dstorage_stream_option_error`), including the documented
//     "strict hardware-direct + host-staged" contradiction and the
//     "never claim a native mode the platform lacks" rules;
//   * the new capability/info defaults, file-access and host-usage predicates;
//   * the fail-closed option-aware `open_file_handle()`: a backend that only
//     implements the legacy read-only opener must reject a writable request
//     instead of forwarding it, while `create_file_handle()` defaults to
//     "unsupported" instead of pretending a file exists;
//   * the shared file control block: positioned-grow/append reservation,
//     ordered commit after predecessors, separate monotone/no-shrink behaviour,
//     gap geometry, overflow and growth-failure poisoning;
//   * the append receipt state machine, including payload-before-state
//     publication under a concurrent reader and the
//     "a failed transition never publishes an offset" invariant;
//   * file-destination retention: a command/descriptor/batch keeps the shared
//     control block alive after every wrapper is gone, updates the same state,
//     and a manually built destination without a matching control block stays
//     fail-closed;
//   * the granted-access rules of the option-aware open/creation path
//     (granted access authoritative, no widening, no mislabeling) and the
//     host-memory usage/access mapping;
//   * the usage-aware `pin_host_memory` virtual: mutable pins are Bidirectional/
//     ReadWrite, const pins Upload/ReadOnly, and the default forwards to the
//     legacy entry point;
//   * the fail-closed forced-upload-HostStaged capability guard, checked-size
//     sparse layouts, and the short-fixed-destination rejection;
//   * the write command/descriptor destination semantics (required size,
//     capacity, fixed/grow/append classification, flush flag) and
//     `DStorageDeviceView`'s source sizing.

#include "ut/ut.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

#include <luisa/backends/ext/dstorage_ext.hpp>
#include <luisa/backends/ext/registry.h>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

namespace {

// --- appended stream options keep every legacy aggregate ------------------

static_assert(std::is_aggregate_v<DStorageStreamOption>);
static_assert(std::is_trivially_copyable_v<DStorageStreamOption>);

inline constexpr size_t kStaging = 1u << 20u;

// The two-field shape used by the benchmark and the integration test.
inline constexpr DStorageStreamOption kLegacyTwoField{
    DStorageStreamSource::FileSource, kStaging};
static_assert(kLegacyTwoField.type == DStorageStreamType::Upload);
static_assert(kLegacyTwoField.download_file_io_mode == DStorageFileIOMode::Auto);
static_assert(kLegacyTwoField.upload_file_io_mode == DStorageUploadFileIOMode::Auto);
static_assert(kLegacyTwoField.download_staging_buffer_size == 0u);
static_assert(kLegacyTwoField.download_queue_capacity == 0u);
static_assert(kLegacyTwoField.download_chunk_size == 0u);
static_assert(kLegacyTwoField.download_ring_slots == 0u);
static_assert(kLegacyTwoField.page_aligned_io == false);
static_assert(kLegacyTwoField.require_hardware_direct_io == false);
// The upload route is `Auto` by default: the backend selects its own documented
// upload policy, so the default request must not change the CUDA
// mmap/pinning/nvCOMP pipeline.
static_assert(DStorageStreamOption{}.upload_file_io_mode ==
              DStorageUploadFileIOMode::Auto);
// The remaining upload modes keep their numeric values, and `0` is *not* a mode:
// `Auto` stays 1 (it is not renumbered to zero), so a value-initialised request
// is rejected instead of silently selecting a route.
static_assert(static_cast<uint8_t>(DStorageUploadFileIOMode::Auto) == 1u);
static_assert(static_cast<uint8_t>(DStorageUploadFileIOMode::Native) == 2u);
static_assert(static_cast<uint8_t>(DStorageUploadFileIOMode::HostStaged) == 3u);
// A zero value is *not* a mode: it is rejected by the option check, never
// normalised into a route and never named like one.
inline constexpr DStorageStreamOption kZeroUploadModeOption = [] {
    auto option = kLegacyTwoField;
    option.upload_file_io_mode = static_cast<DStorageUploadFileIOMode>(0u);
    return option;
}();
static_assert(!dstorage_stream_option_error(kZeroUploadModeOption).empty());
static_assert(dstorage_selected_file_io_mode(kZeroUploadModeOption) ==
              static_cast<DStorageFileIOMode>(0xffu));
static_assert(dstorage_upload_file_io_mode_name(
                  static_cast<DStorageUploadFileIOMode>(0u)) == "Unknown");

// The full pre-existing five-field shape still means exactly what it did.
inline constexpr DStorageStreamOption kLegacyFiveField{
    DStorageStreamSource::MemorySource, kStaging, true,
    DStoragePriority::High, 32u};
static_assert(kLegacyFiveField.source == DStorageStreamSource::MemorySource);
static_assert(kLegacyFiveField.supports_hdd == true);
static_assert(kLegacyFiveField.priority == DStoragePriority::High);
static_assert(kLegacyFiveField.queue_capacity == 32u);
static_assert(kLegacyFiveField.type == DStorageStreamType::Upload);

// --- template predicates are usable in constant expressions ----------------

static_assert(dstorage_is_known_stream_type(DStorageStreamType::Upload));
static_assert(dstorage_is_known_stream_type(DStorageStreamType::Download));
static_assert(!dstorage_is_known_stream_type(static_cast<DStorageStreamType>(0x7fu)));

static_assert(dstorage_file_access_readable(DStorageFileAccess::ReadOnly));
static_assert(!dstorage_file_access_writable(DStorageFileAccess::ReadOnly));
static_assert(!dstorage_file_access_readable(DStorageFileAccess::WriteOnly));
static_assert(dstorage_file_access_writable(DStorageFileAccess::WriteOnly));
static_assert(dstorage_file_access_readable(DStorageFileAccess::ReadWrite));
static_assert(dstorage_file_access_writable(DStorageFileAccess::ReadWrite));

static_assert(dstorage_host_memory_is_upload_source(DStorageHostMemoryUsage::Upload));
static_assert(!dstorage_host_memory_is_cpu_readable(DStorageHostMemoryUsage::Upload));
static_assert(!dstorage_host_memory_is_upload_source(DStorageHostMemoryUsage::Download));
static_assert(dstorage_host_memory_is_cpu_readable(DStorageHostMemoryUsage::Download));
static_assert(dstorage_host_memory_is_upload_source(DStorageHostMemoryUsage::Bidirectional));
static_assert(dstorage_host_memory_is_cpu_readable(DStorageHostMemoryUsage::Bidirectional));

// --- the file access/create option surface is appended, not replaced ------

static_assert(std::is_aggregate_v<DStorageFileOpenOption>);
static_assert(std::is_aggregate_v<DStorageFileCreateOption>);
static_assert(std::is_aggregate_v<DStorageHostMemoryOption>);

// The legacy three-field open option still compiles and defaults to read-only.
inline constexpr DStorageFileOpenOption kLegacyOpen{true, false, true};
static_assert(kLegacyOpen.sequential_access);
static_assert(!kLegacyOpen.bypass_os_cache);
static_assert(kLegacyOpen.allow_full_mmap);
static_assert(kLegacyOpen.access == DStorageFileAccess::ReadOnly);
static_assert(kLegacyOpen.growth_quantum_bytes == 0u);

inline constexpr DStorageFileOpenOption kWriteOpen{
    true, false, false, DStorageFileAccess::ReadWrite, 1u << 20u};
static_assert(kWriteOpen.access == DStorageFileAccess::ReadWrite);
static_assert(kWriteOpen.growth_quantum_bytes == (1u << 20u));

inline constexpr DStorageHostMemoryOption kLegacyHostOption{true, false};
static_assert(kLegacyHostOption.write_combined);
static_assert(!kLegacyHostOption.gpu_read_only);
static_assert(kLegacyHostOption.usage == DStorageHostMemoryUsage::Upload);

// --- capability / info records stay conservative ---------------------------

inline constexpr DStorageCapabilities kCaps{};
static_assert(kCaps.supports_download == false);
static_assert(kCaps.supports_sparse_download == false);
static_assert(kCaps.supports_zero_copy_host_download == false);
static_assert(kCaps.supports_external_host_download == false);
static_assert(kCaps.supports_native_file_upload == false);
static_assert(kCaps.supports_native_file_download == false);
static_assert(kCaps.upload_hardware_direct_io == false);
static_assert(kCaps.download_hardware_direct_io == false);
static_assert(kCaps.supports_device_registration == false);
static_assert(kCaps.supports_multi_subresource_download == false);
static_assert(kCaps.supports_host_image_copy == false);
static_assert(kCaps.download_staging_buffer_size == 0u);
// 1 means "no requirement", matching the pre-existing alignment convention (0
// would be meaningless for an alignment).
static_assert(kCaps.upload_file_offset_alignment == 1u);
static_assert(kCaps.download_file_offset_alignment == 1u);
static_assert(kCaps.download_file_size_alignment == 1u);
static_assert(kCaps.download_device_offset_alignment == 1u);

inline constexpr DStorageStreamInfo kStreamInfo{};
static_assert(kStreamInfo.type == DStorageStreamType::Upload);
static_assert(!kStreamInfo.native_upload_stream_registered);
static_assert(!kStreamInfo.native_download_stream_registered);
static_assert(kStreamInfo.effective_download_staging_buffer_size == 0u);
static_assert(kStreamInfo.effective_download_queue_capacity == 0u);
static_assert(kStreamInfo.effective_download_chunk_size == 0u);
static_assert(kStreamInfo.effective_download_ring_slots == 0u);
static_assert(kStreamInfo.effective_io_threads == 0u);
// Performance diagnostics are appended value fields: old aggregate initialisers
// keep their meaning, the neutral backend report claims neither counters nor a
// schedule/timestamp source, and no new virtual is needed behind validation.
static_assert(std::is_aggregate_v<DStorageStreamCounters>);
static_assert(std::is_trivially_copyable_v<DStorageStreamCounters>);
static_assert(std::is_aggregate_v<DStorageStreamInfo>);
static_assert(std::is_trivially_copyable_v<DStorageStreamInfo>);
static_assert(!kStreamInfo.counters_reported);
static_assert(kStreamInfo.schedule == DStorageStreamSchedule::NotReported);
static_assert(kStreamInfo.timestamp_source == DStorageTimestampSource::NotReported);
static_assert(kStreamInfo.timestamp_valid_bits == 0u);
static_assert(kStreamInfo.counters.commands == 0u);
static_assert(kStreamInfo.counters.d2h_bytes == 0u);
static_assert(kStreamInfo.counters.host_retired_bytes == 0u);
static_assert(kStreamInfo.counters.delay_injections == 0u);
static_assert(kStreamInfo.counters.peak_readback_bytes == 0u);
static_assert(kStreamInfo.counter_validity_mask == 0u);
static_assert(!dstorage_counter_is_reported(kStreamInfo, DStorageCounterField::D2hBytes));
static_assert(dstorage_counter_bit(DStorageCounterField::BlockOperations) ==
              (1ull << 49u));
static_assert(static_cast<uint8_t>(DStorageStreamSchedule::Pipelined) == 1u);
static_assert(static_cast<uint8_t>(DStorageStreamSchedule::Serial) == 2u);
static_assert(static_cast<uint8_t>(DStorageTimestampSource::GpuTimestamp) == 4u);

inline constexpr DStorageFileInfo kFileInfo{};
static_assert(kFileInfo.access == DStorageFileAccess::ReadOnly);
static_assert(kFileInfo.committed_logical_size == 0u);
static_assert(kFileInfo.reserved_size == 0u);
static_assert(!kFileInfo.growth_failed);
static_assert(kFileInfo.selected_upload_mode == DStorageUploadFileIOMode::Auto);
static_assert(kFileInfo.selected_download_mode == DStorageFileIOMode::Auto);
static_assert(!kFileInfo.hardware_direct_upload);
static_assert(!kFileInfo.hardware_direct_download);
static_assert(!kFileInfo.physical_preallocation_completed);
static_assert(!kFileInfo.route_limited_by_mapping_coherence);
static_assert(kFileInfo.upload_file_offset_alignment == 1u);
static_assert(kFileInfo.download_file_offset_alignment == 1u);
static_assert(kFileInfo.download_file_size_alignment == 1u);

// --- write flags/UUIDs are appended, never renumbered ----------------------

static_assert(static_cast<uint32_t>(DStorageWriteFlags::None) == 0u);
static_assert(static_cast<uint32_t>(DStorageWriteFlags::FlushOnCompletion) == 1u);
static_assert(static_cast<uint32_t>(DStorageWriteBatchFlags::None) == 0u);
static_assert(static_cast<uint32_t>(DStorageWriteBatchFlags::UnorderedDestinations) == 1u);
static_assert(static_cast<uint32_t>(DStorageWriteBatchFlags::FlushOnCompletion) == 2u);
static_assert(static_cast<uint32_t>(DStorageTextureDownloadMode::Auto) == 0u);
static_assert(static_cast<uint32_t>(DStorageTextureDownloadMode::GpuReadback) == 1u);
static_assert(static_cast<uint32_t>(DStorageTextureDownloadMode::HostImageCopy) == 2u);
// The read UUIDs keep their values and the write UUIDs are appended after them.
static_assert(luisa::to_underlying(CustomCommandUUID::DSTORAGE_READ) == 0x0200u);
static_assert(luisa::to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH) == 0x0201u);
static_assert(luisa::to_underlying(CustomCommandUUID::DSTORAGE_WRITE) == 0x0202u);
static_assert(luisa::to_underlying(CustomCommandUUID::DSTORAGE_WRITE_BATCH) == 0x0203u);

// A minimal extension that only implements the *legacy* read-only open, exactly
// like Metal/Metal4.  It records which entry point a request reached, so the
// access gate of the option-aware default can be observed without a device.
class MockDStorageExt : public DStorageExt {

private:
    bool _supports_download{false};
    uint64_t _next_handle{1u};
    int _legacy_open_count{0};
    int _option_open_count{0};
    int _create_count{0};
    int _legacy_pin_count{0};

public:
    explicit MockDStorageExt(bool supports_download = false) noexcept
        : _supports_download{supports_download} {}

    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept override {
        auto caps = DStorageExt::query_capabilities();
        caps.supports_download = _supports_download;
        return caps;
    }
    [[nodiscard]] int legacy_open_count() const noexcept { return _legacy_open_count; }
    [[nodiscard]] int option_open_count() const noexcept { return _option_open_count; }
    [[nodiscard]] int create_count() const noexcept { return _create_count; }
    [[nodiscard]] int legacy_pin_count() const noexcept { return _legacy_pin_count; }

    // Expose the protected conservative defaults for direct inspection.
    [[nodiscard]] FileCreationInfo probe_option_open(
        luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
        _option_open_count++;
        return DStorageExt::open_file_handle(path, option);
    }
    [[nodiscard]] FileCreationInfo probe_create_file(
        luisa::string_view path, size_t size,
        const DStorageFileCreateOption &option = {}) noexcept {
        _create_count++;
        return DStorageExt::create_file_handle(path, size, option);
    }
    [[nodiscard]] DStorageStreamInfo probe_stream_info(uint64_t handle) const noexcept {
        return query_stream_info_handle(handle);
    }
    [[nodiscard]] DStorageFileInfo probe_file_info(uint64_t handle) const noexcept {
        return query_file_info_handle(handle);
    }
    [[nodiscard]] ResourceCreationInfo probe_register(uint64_t handle,
                                                      size_t size) noexcept {
        return register_buffer_handle(handle, size, DStorageStreamType::Upload);
    }
    /// Exercise the *base* usage-aware pin virtual: it must forward to the
    /// legacy `pin_host_memory` entry point, so a backend that never overrides it
    /// keeps working.
    [[nodiscard]] PinnedMemoryInfo probe_pin_usage(
        void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
        return DStorageExt::pin_host_memory(ptr, size_bytes, usage);
    }

protected:
    [[nodiscard]] DeviceInterface *device() const noexcept override { return nullptr; }
    [[nodiscard]] ResourceCreationInfo create_stream_handle(
        const DStorageStreamOption &) noexcept override {
        return ResourceCreationInfo::make_invalid();
    }
    [[nodiscard]] FileCreationInfo open_file_handle(
        luisa::string_view) noexcept override {
        _legacy_open_count++;
        FileCreationInfo info{};
        info.handle = _next_handle++;
        info.native_handle = nullptr;
        info.size_bytes = 4096u;
        return info;
    }
    void close_file_handle(uint64_t) noexcept override {}
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(
        void *, size_t) noexcept override {
        _legacy_pin_count++;
        return PinnedMemoryInfo::make_invalid();
    }
    void unpin_host_memory(uint64_t) noexcept override {}
    void compress(const void *, size_t, Compression, CompressionQuality,
                  luisa::vector<std::byte> &result) noexcept override {
        result.clear();
    }
};

// A backend that overrides the usage-aware pin overload.  Nothing forces it to:
// the base default forwards to the legacy entry point.  This one records the
// role, which is what validation forwards and what a backend that pins
// differently per usage needs.
class MockUsageAwarePinExt final : public MockDStorageExt {

private:
    int _usage_pin_count{0};
    DStorageHostMemoryUsage _last_usage{DStorageHostMemoryUsage::Upload};

public:
    [[nodiscard]] int usage_pin_count() const noexcept { return _usage_pin_count; }
    [[nodiscard]] auto last_usage() const noexcept { return _last_usage; }
    [[nodiscard]] PinnedMemoryInfo probe_usage_pin(
        void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
        // Unqualified: dispatches to this backend's usage-aware override, which
        // is the seam validation reaches through the base class.
        return pin_host_memory(ptr, size_bytes, usage);
    }

protected:
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(
        void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept override {
        _usage_pin_count++;
        _last_usage = usage;
        // The legacy entry point still does the address-level work.
        return MockDStorageExt::pin_host_memory(ptr, size_bytes);
    }
};

// One device-source request with a known size, without any buffer object.
[[nodiscard]] DStorageWriteCommand::Source buffer_source(uint64_t handle,
                                                         size_t bytes) noexcept {
    return DStorageWriteCommand::BufferSource{
        .handle = handle, .offset_bytes = 0u, .size_bytes = bytes};
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "dstorage_stream_option_appended_fields_default_conservatively"_test = [] {
        DStorageStreamOption option;
        // The selection stays upload-only and the upload route is the
        // backend-selected `Auto` policy by default: nothing about adding downloads
        // changes an existing upload stream.
        expect(option.type == DStorageStreamType::Upload);
        expect(option.upload_file_io_mode == DStorageUploadFileIOMode::Auto);
        expect(option.download_file_io_mode == DStorageFileIOMode::Auto);
        expect(eq(option.download_staging_buffer_size, 0u));
        expect(eq(option.download_queue_capacity, 0u));
        expect(eq(option.download_chunk_size, 0u));
        expect(eq(option.download_ring_slots, 0u));
        expect(!option.page_aligned_io);
        expect(!option.require_hardware_direct_io);
        // The download limits are independent of the upload ones: a legacy queue
        // capacity is never reinterpreted as a host-ring size.
        auto download = kLegacyFiveField;
        download.type = DStorageStreamType::Download;
        expect(eq(download.queue_capacity, 32u));
        expect(eq(download.download_ring_slots, 0u));
        expect(eq(download.download_queue_capacity, 0u));
    };

    "dstorage_stream_option_selected_file_mode"_test = [] {
        // Upload selects the upload field, Download the download field.
        auto upload = kLegacyTwoField;
        // `Auto` is the default and the neutral "backend-selected route" value.
        expect(upload.upload_file_io_mode == DStorageUploadFileIOMode::Auto);
        expect(dstorage_selected_file_io_mode(upload) == DStorageFileIOMode::Auto);
        expect(!dstorage_requests_host_staged_io(upload));

        upload.upload_file_io_mode = DStorageUploadFileIOMode::HostStaged;
        expect(dstorage_selected_file_io_mode(upload) == DStorageFileIOMode::HostStaged);
        expect(dstorage_requests_host_staged_io(upload));

        upload.upload_file_io_mode = DStorageUploadFileIOMode::Native;
        expect(dstorage_selected_file_io_mode(upload) == DStorageFileIOMode::Native);

        auto download = kLegacyTwoField;
        download.type = DStorageStreamType::Download;
        // A download stream ignores the upload mode entirely.
        download.upload_file_io_mode = DStorageUploadFileIOMode::HostStaged;
        expect(!dstorage_requests_host_staged_io(download));
        download.download_file_io_mode = DStorageFileIOMode::HostStaged;
        expect(dstorage_requests_host_staged_io(download));

        // An out-of-range direction never silently degenerates into Upload.
        auto unknown = kLegacyTwoField;
        unknown.type = static_cast<DStorageStreamType>(0x7fu);
        expect(dstorage_selected_file_io_mode(unknown) ==
               static_cast<DStorageFileIOMode>(0xffu));
        // Nor does a zero upload mode degenerate into `Auto`.
        expect(dstorage_selected_file_io_mode(kZeroUploadModeOption) ==
               static_cast<DStorageFileIOMode>(0xffu));
    };

    "dstorage_upload_file_io_mode_names"_test = [] {
        // The three public modes keep their names; a zero value is "Unknown",
        // exactly like any other out-of-range value (there is no fourth mode).
        expect(dstorage_upload_file_io_mode_name(DStorageUploadFileIOMode::Auto) ==
               "Auto");
        expect(dstorage_upload_file_io_mode_name(DStorageUploadFileIOMode::Native) ==
               "Native");
        expect(dstorage_upload_file_io_mode_name(DStorageUploadFileIOMode::HostStaged) ==
               "HostStaged");
        expect(dstorage_upload_file_io_mode_name(
                   static_cast<DStorageUploadFileIOMode>(0u)) == "Unknown");
        expect(dstorage_upload_file_io_mode_name(
                   static_cast<DStorageUploadFileIOMode>(0x7fu)) == "Unknown");
        // The generic normaliser names the default route `Auto` as well, so a
        // caller that reads the *effective* mode never sees a private alias.
        expect(dstorage_file_io_mode_name(dstorage_selected_file_io_mode(
                   DStorageStreamOption{})) == "Auto");
    };

    "dstorage_stream_option_self_consistency"_test = [] {
        // Every legacy option is self-consistent.
        expect(dstorage_stream_option_error(kLegacyTwoField).empty());
        expect(dstorage_stream_option_error(kLegacyFiveField).empty());
        auto download = kLegacyTwoField;
        download.type = DStorageStreamType::Download;
        expect(dstorage_stream_option_error(download).empty());
        // Unknown enumerated values are rejected, not treated as a default.
        auto unknown_type = kLegacyTwoField;
        unknown_type.type = static_cast<DStorageStreamType>(0x7fu);
        expect(!dstorage_stream_option_error(unknown_type).empty());

        auto unknown_download_mode = download;
        unknown_download_mode.download_file_io_mode =
            static_cast<DStorageFileIOMode>(0x7fu);
        expect(!dstorage_stream_option_error(unknown_download_mode).empty());

        auto unknown_upload_mode = kLegacyTwoField;
        unknown_upload_mode.upload_file_io_mode =
            static_cast<DStorageUploadFileIOMode>(0x7fu);
        expect(!dstorage_stream_option_error(unknown_upload_mode).empty());
        // Zero is not a mode either: it must be rejected instead of being read as
        // "the default" (`Auto` is 1, not 0).
        expect(!dstorage_stream_option_error(kZeroUploadModeOption).empty());
        expect(!dstorage_stream_option_error(kZeroUploadModeOption, kCaps).empty());

        // Strict hardware-direct I/O is incompatible with a host-staged route: a
        // host copy is never hardware-direct, so the combination is an error
        // instead of a silent downgrade.
        auto contradiction = kLegacyTwoField;
        contradiction.require_hardware_direct_io = true;
        contradiction.upload_file_io_mode = DStorageUploadFileIOMode::HostStaged;
        expect(!dstorage_stream_option_error(contradiction).empty());
        auto contradiction_download = download;
        contradiction_download.require_hardware_direct_io = true;
        contradiction_download.download_file_io_mode = DStorageFileIOMode::HostStaged;
        expect(!dstorage_stream_option_error(contradiction_download).empty());
    };

    "dstorage_stream_option_capability_guard_fails_closed"_test = [] {
        // A forced native mode is rejected unless the backend reports it, so a
        // native request can never be served by a staged path.
        auto native_upload = kLegacyTwoField;
        native_upload.upload_file_io_mode = DStorageUploadFileIOMode::Native;
        expect(!dstorage_stream_option_error(native_upload, kCaps).empty());

        auto native_download = kLegacyTwoField;
        native_download.type = DStorageStreamType::Download;
        native_download.download_file_io_mode = DStorageFileIOMode::Native;
        expect(!dstorage_stream_option_error(native_download, kCaps).empty());

        // Strict hardware-direct I/O needs the direction-specific proof.
        auto direct_upload = kLegacyTwoField;
        direct_upload.require_hardware_direct_io = true;
        expect(!dstorage_stream_option_error(direct_upload, kCaps).empty());
        auto direct_download = native_download;
        direct_download.download_file_io_mode = DStorageFileIOMode::Auto;
        direct_download.require_hardware_direct_io = true;
        expect(!dstorage_stream_option_error(direct_download, kCaps).empty());

        // ... and becomes acceptable once the backend really reports it.  The
        // legacy `file_offset_alignment`/`hardware_direct_io` fields are *not*
        // consulted for the download direction.
        auto caps = kCaps;
        caps.supports_download = true;
        caps.supports_native_file_upload = true;
        caps.supports_native_file_download = true;
        caps.upload_hardware_direct_io = true;
        caps.download_hardware_direct_io = true;
        expect(dstorage_stream_option_error(native_upload, caps).empty());
        expect(dstorage_stream_option_error(native_download, caps).empty());
        expect(dstorage_stream_option_error(direct_upload, caps).empty());
        expect(dstorage_stream_option_error(direct_download, caps).empty());

        // Host-staged/Auto download I/O needs no extra capability: a
        // download-capable backend must provide its documented staging path.
        auto staged_download = kLegacyTwoField;
        staged_download.type = DStorageStreamType::Download;
        staged_download.download_file_io_mode = DStorageFileIOMode::HostStaged;
        expect(dstorage_stream_option_error(staged_download, kCaps).empty());
    };

    "dstorage_option_aware_open_and_create_fail_closed"_test = [] {
        MockDStorageExt ext;
        // A read-only request is forwarded to the backend's legacy opener.
        DStorageFileOpenOption read_only;
        auto file = ext.probe_option_open("asset.bin", read_only);
        expect(file.valid());
        expect(eq(ext.legacy_open_count(), 1));
        expect(file.access == DStorageFileAccess::ReadOnly);
        expect(eq(file.size_bytes, 4096u));

        // A writable request is *rejected* by the shared gate instead of being
        // forwarded to the read-only overload (which would silently downgrade it).
        DStorageFileOpenOption writable;
        writable.access = DStorageFileAccess::WriteOnly;
        auto rejected = ext.probe_option_open("output.bin", writable);
        expect(!rejected.valid());
        expect(eq(ext.legacy_open_count(), 1));// unchanged: nothing was forwarded
        // `valid()` stays handle-based: an invalid handle with a size/access is
        // still invalid.
        expect(rejected.handle == invalid_resource_handle);

        writable.access = DStorageFileAccess::ReadWrite;
        expect(!ext.probe_option_open("output.bin", writable).valid());
        expect(eq(ext.legacy_open_count(), 1));

        // Creation defaults to "unsupported" and never reports a handle, so a
        // backend cannot pretend a writable file exists.
        auto created = ext.probe_create_file("output.bin", 0u);
        expect(!created.valid());
        expect(eq(ext.create_count(), 1));
        DStorageFileCreateOption create_option;
        create_option.preallocate = true;
        expect(!ext.probe_create_file("output.bin", 16u, create_option).valid());

        // The conservative info/registration defaults are "not reported" / invalid.
        expect(!ext.probe_register(1u, 16u).valid());
        // Calling the public factory also instantiates the whole registration
        // control block on a backend that reports
        // `supports_device_registration == false`, i.e. the fail-closed path
        // compiles and returns an invalid wrapper without any backend work.
        auto no_registration = ext.register_buffer(Buffer<int>{});
        expect(!no_registration.valid());
        expect(no_registration.handle() == invalid_resource_handle);
        auto stream_info = ext.probe_stream_info(0u);
        expect(stream_info.type == DStorageStreamType::Upload);
        expect(eq(stream_info.effective_download_ring_slots, 0u));
        auto file_info = ext.probe_file_info(0u);
        expect(file_info.access == DStorageFileAccess::ReadOnly);
        expect(eq(file_info.committed_logical_size, 0u));
        expect(!file_info.growth_failed);
    };

    "dstorage_stream_direction_guard_is_unchanged"_test = [] {
        MockDStorageExt upload_only{false};
        expect(upload_only.supports_stream_type(DStorageStreamType::Upload));
        expect(!upload_only.supports_stream_type(DStorageStreamType::Download));
        MockDStorageExt with_download{true};
        expect(with_download.supports_stream_type(DStorageStreamType::Download));
        expect(!with_download.supports_stream_type(
            static_cast<DStorageStreamType>(0x7fu)));
    };

    "dstorage_file_control_reserves_grows_and_commits"_test = [] {
        // A read-only file starts committed and cannot grow by accident: the
        // control block reports the committed size as both watermark and frontier.
        DStorageFileControl read_only{7u, DStorageFileAccess::ReadOnly, 1024u};
        expect(eq(read_only.committed_size(), 1024u));
        expect(eq(read_only.reserved_size(), 1024u));
        expect(read_only.readable());
        expect(!read_only.writable());

        DStorageFileControl file{9u, DStorageFileAccess::ReadWrite, 0u};
        expect(eq(file.committed_size(), 0u));
        expect(file.writable());
        expect(file.readable());

        // A positioned grow from offset 0 reserves exactly the data range and
        // commits a zero-fill-free frontier (the data starts at the old frontier).
        auto first = file.reserve_positioned(0u, 4u);
        expect(first.ok());
        expect(eq(first.offset_bytes, 0u));
        expect(eq(first.previous_reserved_size, 0u));
        expect(eq(first.frontier_after, 4u));
        expect(eq(first.fill_size_bytes(), 0u));// the data covers the whole gap
        expect(first.extends_frontier());       // 0 -> 4 exposes new bytes
        expect(eq(file.reserved_size(), 4u));
        // Reserved bytes are not readable until they commit.
        expect(eq(file.committed_size(), 0u));
        expect(file.commit(4u));
        expect(eq(file.committed_size(), 4u));

        // A positioned grow beyond EOF reserves the gap; the gap is what must be
        // zero-filled, and it never covers a byte below the previous frontier.
        auto grown = file.reserve_positioned(8u, 4u);
        expect(grown.ok());
        expect(eq(grown.previous_reserved_size, 4u));
        expect(eq(grown.frontier_after, 12u));
        expect(eq(grown.fill_begin_bytes(), 4u));
        expect(eq(grown.fill_end_bytes(), 12u));
        expect(eq(grown.fill_size_bytes(), 4u));// [4,8) is the gap; [8,12) is data
        expect(eq(file.reserved_size(), 12u));
        expect(eq(file.committed_size(), 4u));

        // An append reserves contiguously at the frontier and reports its offset.
        auto appended = file.reserve_append(6u);
        expect(appended.ok());
        expect(eq(appended.offset_bytes, 12u));
        expect(eq(appended.frontier_after, 18u));
        expect(eq(appended.fill_size_bytes(), 0u));
        expect(eq(file.reserved_size(), 18u));
        // Reserving never publishes EOF: the two unfinished growth sequences
        // (the positioned grow [8,12) and the append [12,18)) are not readable.
        expect(eq(file.committed_size(), 4u));

        // Completion is applied in growth-sequence order, and applying it is the
        // backend coordinator's job (plan 02).  `commit()` is only the primitive
        // that publishes a frontier; it does not observe or sequence other
        // sequences, so the valid order here is predecessor first:
        expect(file.commit(grown.frontier_after));// [8,12) finished
        expect(eq(file.committed_size(), 12u));
        expect(file.commit(appended.frontier_after));// then [12,18)
        expect(eq(file.committed_size(), 18u));
        expect(!file.commit(18u));// already there
        expect(eq(file.committed_size(), 18u));

        // Monotone / no-shrink is a *separate* property: a lower frontier never
        // moves the watermark back, so an out-of-order completion cannot shrink
        // the file.  It is not an ordering guarantee - committing a later
        // frontier while an earlier sequence is unfinished would still expose
        // EOF beyond it, which is exactly why the backend must not do that.
        expect(!file.commit(6u));
        expect(eq(file.committed_size(), 18u));
        expect(!file.commit(0u));
        expect(eq(file.committed_size(), 18u));
        // An overwrite fully inside the committed range reserves nothing.
        auto overwrite = file.reserve_positioned(2u, 4u);
        expect(overwrite.ok());
        expect(eq(overwrite.previous_reserved_size, 18u));
        expect(eq(overwrite.frontier_after, 18u));
        expect(!overwrite.extends_frontier());
        expect(eq(overwrite.fill_size_bytes(), 0u));
        expect(eq(file.reserved_size(), 18u));
    };

    "dstorage_file_control_overflow_and_failure_poison_growth"_test = [] {
        DStorageFileControl file{1u, DStorageFileAccess::ReadWrite, 0u};
        // Overflow is detected before anything is reserved.
        auto overflow = file.reserve_positioned(
            std::numeric_limits<size_t>::max() - 1u, 8u);
        expect(!overflow.ok());
        expect(overflow.status == DStorageFileControl::Reservation::Status::Overflow);
        expect(eq(file.reserved_size(), 0u));
        auto append_overflow = file.reserve_append(std::numeric_limits<size_t>::max());
        expect(append_overflow.ok());
        expect(eq(file.reserved_size(), std::numeric_limits<size_t>::max()));
        expect(!file.reserve_append(1u).ok());

        DStorageFileControl failing{2u, DStorageFileAccess::ReadWrite, 4u};
        expect(!failing.growth_failed());
        failing.report_growth_failure();
        expect(failing.growth_failed());
        // Subsequent growth fails closed ...
        auto poisoned = failing.reserve_positioned(8u, 4u);
        expect(!poisoned.ok());
        expect(poisoned.status == DStorageFileControl::Reservation::Status::GrowthFailed);
        expect(!failing.reserve_append(4u).ok());
        expect(eq(failing.reserved_size(), 4u));
        expect(eq(failing.committed_size(), 4u));

        // ... while an already committed prefix stays valid and an earlier growth
        // sequence can still commit its own frontier.
        DStorageFileControl sequenced{3u, DStorageFileAccess::ReadWrite, 0u};
        auto a = sequenced.reserve_positioned(0u, 4u);
        auto b = sequenced.reserve_positioned(8u, 4u);
        expect(a.ok() && b.ok());
        sequenced.report_growth_failure();
        expect(sequenced.commit(a.frontier_after));
        expect(eq(sequenced.committed_size(), 4u));
        expect(eq(sequenced.reserved_size(), 12u));
    };

    "dstorage_file_control_reservation_is_atomic_across_threads"_test = [] {
        // Same-stream reservations follow record order; different streams sharing
        // one handle are atomic but unordered.  Either way no two reservations may
        // overlap.
        constexpr size_t kThreads = 4u;
        constexpr size_t kPerThread = 64u;
        constexpr size_t kChunk = 16u;
        DStorageFileControl file{4u, DStorageFileAccess::ReadWrite, 0u};
        std::vector<size_t> offsets(kThreads * kPerThread, 0u);
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        std::atomic<bool> all_ok{true};
        for (auto t = 0u; t < kThreads; t++) {
            threads.emplace_back([&file, &offsets, &all_ok, t] {
                for (auto i = 0u; i < kPerThread; i++) {
                    auto reservation = file.reserve_append(kChunk);
                    if (!reservation.ok()) { all_ok.store(false); }
                    offsets[t * kPerThread + i] = reservation.offset_bytes;
                }
            });
        }
        for (auto &thread : threads) { thread.join(); }
        expect(all_ok.load());
        std::vector<size_t> sorted{offsets};
        std::sort(sorted.begin(), sorted.end());
        for (auto i = 0u; i < sorted.size(); i++) {
            expect(eq(sorted[i], static_cast<size_t>(i) * kChunk));
        }
        expect(eq(file.reserved_size(), kThreads * kPerThread * kChunk));
        expect(eq(file.committed_size(), 0u));
    };

    "dstorage_append_receipt_state_machine"_test = [] {
        DStorageAppendReceipt receipt{128u};
        expect(eq(receipt.size_bytes(), 128u));
        expect(receipt.state() == DStorageAppendReceipt::State::Pending);
        expect(receipt.pending());
        expect(!receipt.reserved());
        expect(!receipt.complete());
        expect(!receipt.failed());

        // The offset is only known after the backend reservation.
        expect(receipt.set_reserved(4096u));
        expect(receipt.state() == DStorageAppendReceipt::State::Reserved);
        expect(receipt.reserved());
        expect(eq(receipt.offset_bytes(), 4096u));
        // A second reservation is refused instead of silently relocating the data.
        expect(!receipt.set_reserved(8192u));
        expect(eq(receipt.offset_bytes(), 4096u));

        expect(receipt.set_completed(4224u));
        expect(receipt.complete());
        expect(eq(receipt.committed_size(), 4224u));
        // Terminal: neither a late completion nor a failure may rewrite it.
        expect(!receipt.set_completed(9u));
        expect(!receipt.set_failed());
        expect(eq(receipt.committed_size(), 4224u));

        // A failure before completion keeps the reserved offset readable (so a
        // caller can see what was reserved) but never publishes a size.
        DStorageAppendReceipt failed{16u};
        expect(failed.set_reserved(64u));
        expect(failed.set_failed());
        expect(failed.failed());
        expect(!failed.complete());
        expect(eq(failed.offset_bytes(), 64u));

        // A failure before reservation leaves no offset at all.
        DStorageAppendReceipt never_reserved{8u};
        expect(never_reserved.set_failed());
        expect(never_reserved.failed());
        expect(!never_reserved.reserved());
        expect(!never_reserved.set_reserved(4u));
    };

    "dstorage_write_command_destination_semantics"_test = [] {
        // Growing file destination: unbounded capacity, requires the whole source.
        auto grow = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x1u, 256u),
            DStorageWriteCommand::Destination{DStorageWriteCommand::FileDestination{
                .handle = 11u, .offset_bytes = 0u, .size_bytes = 256u, .mode = DStorageWriteCommand::FileWriteMode::Grow}});
        expect(grow->is_file_destination());
        expect(grow->is_growing());
        expect(!grow->is_fixed());
        expect(!grow->is_append());
        expect(eq(grow->required_destination_size_bytes(), 256u));
        expect(grow->destination_capacity() == std::numeric_limits<size_t>::max());
        expect(eq(grow->effective_transfer_size(), 256u));
        expect(!grow->destination_too_small());
        expect(!grow->flush_on_completion());
        expect(eq(grow->custom_cmd_uuid(),
                  luisa::to_underlying(CustomCommandUUID::DSTORAGE_WRITE)));

        // Fixed destination: capacity is the destination range; a larger source is
        // an error (never a truncated transfer) and a smaller one leaves the tail
        // unchanged.
        auto fixed = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x1u, 128u),
            DStorageWriteCommand::Destination{DStorageWriteCommand::FileDestination{
                .handle = 11u, .offset_bytes = 32u, .size_bytes = 512u, .mode = DStorageWriteCommand::FileWriteMode::Fixed}},
            DStorageTextureDownloadMode::HostImageCopy,
            DStorageWriteFlags::FlushOnCompletion, 77u);
        expect(fixed->is_fixed());
        expect(!fixed->is_growing());
        expect(eq(fixed->destination_capacity(), 512u));
        expect(eq(fixed->effective_transfer_size(), 128u));
        expect(!fixed->destination_too_small());
        expect(fixed->flush_on_completion());
        expect(eq(fixed->cancellation_tag(), 77u));
        expect(fixed->texture_download_mode() == DStorageTextureDownloadMode::HostImageCopy);
        fixed->set_cancellation_tag(78u);
        expect(eq(fixed->cancellation_tag(), 78u));

        auto short_fixed = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x1u, 128u),
            DStorageWriteCommand::Destination{DStorageWriteCommand::FileDestination{
                .handle = 11u, .offset_bytes = 0u, .size_bytes = 64u, .mode = DStorageWriteCommand::FileWriteMode::Fixed}});
        expect(short_fixed->destination_too_small());
        expect(eq(short_fixed->effective_transfer_size(), 64u));

        // Append destination carries the shared receipt.
        auto receipt = luisa::make_shared<DStorageAppendReceipt>(64u);
        auto append = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x2u, 64u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::AppendFileDestination{
                    .handle = 12u, .size_bytes = 64u, .receipt = receipt}});
        expect(append->is_append());
        expect(append->is_growing());
        expect(append->destination_capacity() == std::numeric_limits<size_t>::max());
        expect(append->append_destination() != nullptr);
        expect(append->append_destination()->receipt.get() == receipt.get());

        // Host and raw destinations are bounded by their own range.
        auto memory = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x3u, 64u),
            DStorageWriteCommand::Destination{DStorageWriteCommand::MemoryDestination{
                .handle = 13u, .offset_bytes = 16u, .size_bytes = 64u}});
        expect(memory->is_memory_destination());
        expect(!memory->is_file_destination());
        expect(eq(memory->destination_capacity(), 64u));
        expect(memory->memory_destination() != nullptr);

        auto raw = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x4u, 64u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::RawMemoryDestination{
                    .data = nullptr, .size_bytes = 32u}});
        expect(raw->is_raw_memory_destination());
        expect(raw->destination_too_small());
        // A short raw range keeps the (invalid) clamped size for the diagnostic
        // instead of silently transferring a prefix.
        expect(eq(raw->effective_transfer_size(), 32u));
    };

    "dstorage_write_desc_and_batch_command"_test = [] {
        DStorageWriteDesc grow_desc{
            buffer_source(0x1u, 64u),
            DStorageWriteCommand::Destination{DStorageWriteCommand::FileDestination{
                .handle = 1u, .offset_bytes = 0u, .size_bytes = 64u, .mode = DStorageWriteCommand::FileWriteMode::Grow}},
            DStorageTextureDownloadMode::GpuReadback,
            DStorageWriteFlags::FlushOnCompletion};
        expect(eq(grow_desc.required_destination_size_bytes(), 64u));
        expect(eq(grow_desc.effective_transfer_size(), 64u));
        expect(!grow_desc.destination_too_small());
        expect(grow_desc.flush_on_completion());
        expect(grow_desc.file_destination() != nullptr);
        expect(grow_desc.memory_destination() == nullptr);

        DStorageWriteDesc fixed_desc{
            buffer_source(0x1u, 64u),
            DStorageWriteCommand::Destination{DStorageWriteCommand::FileDestination{
                .handle = 1u, .offset_bytes = 0u, .size_bytes = 16u, .mode = DStorageWriteCommand::FileWriteMode::Fixed}},
            DStorageTextureDownloadMode::Auto,
            DStorageWriteFlags::None};
        expect(fixed_desc.destination_too_small());
        expect(eq(fixed_desc.destination_capacity_bytes(), 16u));
        expect(!fixed_desc.flush_on_completion());

        luisa::vector<DStorageWriteDesc> descs;
        descs.emplace_back(grow_desc);
        descs.emplace_back(fixed_desc);
        // The flags enums deliberately have no `operator|` (a namespace-scope
        // bitwise operator would break the DSL's ADL-only operator lookup), so a
        // combination is spelled out explicitly.
        auto batch_flags = static_cast<DStorageWriteBatchFlags>(
            luisa::to_underlying(DStorageWriteBatchFlags::UnorderedDestinations) |
            luisa::to_underlying(DStorageWriteBatchFlags::FlushOnCompletion));
        DStorageWriteBatchCommand batch{std::move(descs), batch_flags, 5u};
        expect(eq(batch.size(), 2u));
        expect(!batch.empty());
        expect(batch.unordered_destinations());
        expect(batch.flush_on_completion());
        expect(eq(batch.cancellation_tag(), 5u));
        expect(eq(batch.custom_cmd_uuid(),
                  luisa::to_underlying(CustomCommandUUID::DSTORAGE_WRITE_BATCH)));
    };

    "dstorage_device_view_sources_and_sparse_layout"_test = [] {
        // A fake buffer view: the device view only records handle/offset/size, so
        // no device is needed to pin the source sizing.
        BufferView<int> buffer_view{nullptr, 0x1234u, sizeof(int), 16u, 8u, 16u};
        DStorageDeviceView view{buffer_view};
        expect(eq(view.required_destination_size_bytes(), 8u * sizeof(int)));
        expect(!view.is_sparse_tiles());
        auto const &source = luisa::get<DStorageWriteCommand::BufferSource>(view.source());
        expect(eq(source.handle, 0x1234u));
        expect(eq(source.offset_bytes, 16u));
        expect(eq(source.size_bytes, 8u * sizeof(int)));
        expect(view.texture_download_mode() == DStorageTextureDownloadMode::Auto);
        expect(!(luisa::to_underlying(view.flags()) &
                 luisa::to_underlying(DStorageWriteFlags::FlushOnCompletion)));

        view.set_flush_on_completion();
        expect(luisa::to_underlying(view.flags()) &
               luisa::to_underlying(DStorageWriteFlags::FlushOnCompletion));
        view.set_flush_on_completion(false);
        expect(!(luisa::to_underlying(view.flags()) &
                 luisa::to_underlying(DStorageWriteFlags::FlushOnCompletion)));
        view.set_texture_download_mode(DStorageTextureDownloadMode::HostImageCopy);
        expect(view.texture_download_mode() == DStorageTextureDownloadMode::HostImageCopy);

        // Raw memory destinations are bounded by the caller range.
        int raw_storage[8u]{};
        auto raw = view.copy_to(static_cast<void *>(raw_storage), sizeof(raw_storage));
        expect(raw->is_raw_memory_destination());
        expect(eq(raw->required_destination_size_bytes(), 8u * sizeof(int)));
        expect(!raw->destination_too_small());

        // The sparse-tile layout is explicit metadata the caller keeps with the
        // bytes: x-fastest packing at the resource's own stride.
        DStorageSparseTileLayout layout;
        layout.tile_shape = uint3{128u, 128u, 1u};
        layout.tile_size_bytes = 64u * 1024u;
        layout.tile_offset = uint3{1u, 2u, 0u};
        layout.tile_count = uint3{2u, 3u, 1u};
        expect(!layout.empty());
        expect(eq(layout.output_size_bytes(), 6u * 64u * 1024u));
        DStorageSparseTileLayout empty_layout;
        expect(empty_layout.empty());

        // Flags of the manufactured command follow the view.
        auto command = view.copy_to(static_cast<void *>(raw_storage), sizeof(raw_storage));
        expect(command->texture_download_mode() ==
               DStorageTextureDownloadMode::HostImageCopy);

        // An invalid native registration never pretends to be usable.
        DStorageBufferRegistration<int> invalid_registration;
        expect(!invalid_registration.valid());
        expect(!static_cast<bool>(invalid_registration));
        expect(invalid_registration.handle() == invalid_resource_handle);
        expect(!invalid_registration.buffer());
    };

    "dstorage_append_receipt_publishes_payload_before_state"_test = [] {
        // A thread that observes a terminal state must also observe the payload
        // published with it: `set_completed` stores the committed size before
        // `Complete` becomes visible.  The loop is a stress test of that
        // publication path, not a proof, but it fails on any implementation that
        // publishes the state first.
        constexpr size_t kRounds = 256u;
        constexpr size_t kOffset = 4096u;
        constexpr size_t kCommitted = kOffset + 16u;
        for (auto i = 0u; i < kRounds; i++) {
            auto receipt = luisa::make_shared<DStorageAppendReceipt>(16u);
            std::atomic<bool> mismatched{false};
            std::thread reader{[receipt, &mismatched] {
                // Bounded: a broken implementation must not hang the suite.  If
                // the terminal state is never observed, the single-threaded
                // checks below still fail.
                for (auto spin = 0u; spin < (1u << 24u); spin++) {
                    auto state = receipt->state();
                    if (state == DStorageAppendReceipt::State::Complete) {
                        if (receipt->committed_size() != kCommitted) {
                            mismatched.store(true, std::memory_order_relaxed);
                        }
                        return;
                    }
                    if (state == DStorageAppendReceipt::State::Failed) { return; }
                }
            }};
            expect(receipt->set_reserved(kOffset));
            expect(receipt->set_completed(kCommitted));
            reader.join();
            expect(!mismatched.load());
            expect(receipt->complete());
            expect(eq(receipt->committed_size(), kCommitted));
        }
    };

    "dstorage_append_receipt_failed_transition_never_publishes_offset"_test = [] {
        // The offset is published under the same guard as the `Reserved`
        // transition, so a failed transition can never expose a reservation that
        // never became visible.  Two threads race the transitions; whichever wins,
        // an assigned offset must belong to a real reservation and the receipt
        // must stay in a legal terminal state.
        for (auto i = 0u; i < 64u; i++) {
            DStorageAppendReceipt receipt{32u};
            std::thread a{[&receipt] { receipt.set_reserved(128u); }};
            std::thread b{[&receipt] { receipt.set_failed(); }};
            a.join();
            b.join();
            expect(receipt.failed() || receipt.reserved());
            expect(!receipt.complete());
            if (receipt.offset_assigned()) {
                // The offset of a reservation that later failed stays readable
                // (that is how a caller sees what was reserved), so the state can
                // legitimately be `Failed` here.  What must never happen is an
                // offset without a reservation, which the sequential case below
                // covers deterministically.
                expect(eq(receipt.offset_bytes(), 128u));
                expect(receipt.failed());
            }
        }
        // A failure before any reservation leaves no offset at all, even when a
        // late `set_reserved()` is attempted afterwards.
        DStorageAppendReceipt failed{32u};
        expect(failed.set_failed());
        expect(!failed.set_reserved(64u));
        expect(!failed.offset_assigned());
        expect(!failed.set_completed(64u));
        expect(failed.failed());
    };

    "dstorage_write_destination_retains_file_control"_test = [] {
        // The shared control block survives the destruction of every other
        // owner, and every copy of a destination observes the same state: this is
        // what lets a backend commit growth after the `DStorageFile` wrappers
        // (and the views that produced the command) are gone.
        constexpr uint64_t kHandle = 0xabcdu;
        auto control = luisa::make_shared<DStorageFileControl>(
            kHandle, DStorageFileAccess::ReadWrite, 0u);
        auto command = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x1u, 128u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::FileDestination{
                    .handle = kHandle, .offset_bytes = 0u, .size_bytes = 128u,
                    .mode = DStorageWriteCommand::FileWriteMode::Grow,
                    .control = control}});
        control.reset();// only the command keeps the state alive now
        expect(command->has_file_control());
        auto file = command->file_destination();
        expect(file != nullptr);
        expect(file->control != nullptr);
        // A reservation/commit performed by "the backend" through the retained
        // control block is visible through any other copy of the same state.
        auto reservation = file->control->reserve_positioned(0u, 128u);
        expect(reservation.ok());
        expect(file->control->commit(reservation.frontier_after));
        expect(eq(file->control->committed_size(), 128u));
        expect(eq(file->control->reserved_size(), 128u));

        // A descriptor (and the batch built from it) retains the same block,
        // even after the command is destroyed.
        DStorageWriteDesc desc{
            command->source(), command->destination(),
            DStorageTextureDownloadMode::Auto,
            DStorageWriteFlags::FlushOnCompletion};
        expect(desc.has_file_control());
        command.reset();
        expect(desc.has_file_control());
        auto appended = desc.file_destination()->control->reserve_append(64u);
        expect(appended.ok());
        expect(eq(appended.offset_bytes, 128u));
        expect(desc.file_destination()->control->commit(appended.frontier_after));
        expect(eq(desc.file_destination()->control->committed_size(), 192u));

        luisa::vector<DStorageWriteDesc> descs;
        descs.emplace_back(desc);
        DStorageWriteBatchCommand batch{std::move(descs)};
        auto requests = batch.requests();
        expect(eq(requests.size(), 1u));
        expect(requests[0].has_file_control());
        expect(eq(requests[0].file_destination()->control->committed_size(), 192u));

        // Append destinations retain the receipt *and* the control block.
        auto receipt = luisa::make_shared<DStorageAppendReceipt>(64u);
        auto append_control = luisa::make_shared<DStorageFileControl>(
            0x1111u, DStorageFileAccess::WriteOnly, 64u);
        auto append = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x2u, 64u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::AppendFileDestination{
                    .handle = 0x1111u, .size_bytes = 64u,
                    .receipt = receipt, .control = append_control}});
        receipt.reset();
        append_control.reset();
        expect(append->has_file_control());
        expect(append->append_destination() != nullptr);
        expect(append->append_destination()->receipt != nullptr);
        expect(eq(append->append_destination()->receipt->size_bytes(), 64u));
        expect(eq(append->append_destination()->control->committed_size(), 64u));

        // Manually built file destinations without the control block stay
        // fail-closed: later validation rejects them instead of trusting an
        // unverifiable growth state.  A control block of a *different* handle is
        // rejected as well.
        auto manual = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x3u, 16u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::FileDestination{
                    .handle = 0x3u, .offset_bytes = 0u, .size_bytes = 16u}});
        expect(!manual->has_file_control());
        auto other_control = luisa::make_shared<DStorageFileControl>(
            0x4u, DStorageFileAccess::ReadWrite, 16u);
        auto mismatched = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x3u, 16u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::FileDestination{
                    .handle = 0x3u, .offset_bytes = 0u, .size_bytes = 16u,
                    .control = other_control}});
        expect(!mismatched->has_file_control());
        // A non-file destination has no control block to verify.
        auto raw = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x5u, 8u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::RawMemoryDestination{nullptr, 8u}});
        expect(raw->has_file_control());
    };

    "dstorage_granted_file_access_is_authoritative"_test = [] {
        using Access = DStorageFileAccess;
        // A grant must cover the request.  A wider grant is legal and is what the
        // handle reports; a narrower one is rejected instead of being widened.
        static_assert(dstorage_file_access_covers(Access::ReadOnly, Access::ReadOnly));
        static_assert(dstorage_file_access_covers(Access::ReadWrite, Access::ReadOnly));
        static_assert(!dstorage_file_access_covers(Access::WriteOnly, Access::ReadOnly));
        static_assert(!dstorage_file_access_covers(Access::ReadOnly, Access::WriteOnly));
        static_assert(!dstorage_file_access_covers(Access::ReadOnly, Access::ReadWrite));
        static_assert(!dstorage_file_access_covers(Access::WriteOnly, Access::ReadWrite));
        static_assert(dstorage_file_access_covers(Access::ReadWrite, Access::WriteOnly));
        static_assert(dstorage_file_access_covers(Access::ReadWrite, Access::ReadWrite));

        // The option-aware open keeps the granted value, even when it is wider
        // than the request ...
        auto wider = luisa::compute::detail::dstorage_apply_access_grant(Access::ReadWrite, Access::ReadOnly);
        expect(wider.accepted);
        expect(wider.access == Access::ReadWrite);
        // ... and closes (rejects) a narrower or wrong-side grant without
        // mislabeling it.
        auto narrower = luisa::compute::detail::dstorage_apply_access_grant(Access::ReadOnly, Access::ReadWrite);
        expect(!narrower.accepted);
        expect(narrower.access == Access::ReadOnly);
        auto wrong_side = luisa::compute::detail::dstorage_apply_access_grant(Access::ReadOnly, Access::WriteOnly);
        expect(!wrong_side.accepted);
        expect(wrong_side.access == Access::ReadOnly);

        // Creation needs a writable grant; a real ReadOnly grant is not widened
        // to ReadWrite.
        expect(!dstorage_file_access_writable(Access::ReadOnly));
        expect(dstorage_file_access_writable(Access::WriteOnly));
        expect(dstorage_file_access_writable(Access::ReadWrite));
    };

    "dstorage_pin_usage_preserves_the_pin_role"_test = [] {
        // The public factories pass the role through the usage-aware virtual:
        // mutable -> Bidirectional (a legal download destination), const ->
        // Upload (upload-only).
        expect(dstorage_host_memory_access(DStorageHostMemoryUsage::Upload) ==
               DStorageFileAccess::ReadOnly);
        expect(dstorage_host_memory_access(DStorageHostMemoryUsage::Download) ==
               DStorageFileAccess::WriteOnly);
        expect(dstorage_host_memory_access(DStorageHostMemoryUsage::Bidirectional) ==
               DStorageFileAccess::ReadWrite);
        expect(dstorage_host_memory_is_cpu_readable(DStorageHostMemoryUsage::Bidirectional));
        expect(!dstorage_host_memory_is_cpu_readable(DStorageHostMemoryUsage::Upload));

        int storage = 0;
        // Default forwarding: a backend that only implements the legacy pin
        // still receives the call, so it needs no new pure virtual.
        MockDStorageExt default_ext;
        auto forwarded = default_ext.probe_pin_usage(
            &storage, sizeof(storage), DStorageHostMemoryUsage::Bidirectional);
        expect(!forwarded.valid());
        expect(eq(default_ext.legacy_pin_count(), 1));

        // A backend that cares about the role sees it.
        MockUsageAwarePinExt usage_ext;
        auto pinned = usage_ext.probe_usage_pin(
            &storage, sizeof(storage), DStorageHostMemoryUsage::Upload);
        expect(!pinned.valid());
        expect(eq(usage_ext.usage_pin_count(), 1));
        expect(usage_ext.last_usage() == DStorageHostMemoryUsage::Upload);
        (void)usage_ext.probe_usage_pin(
            &storage, sizeof(storage), DStorageHostMemoryUsage::Bidirectional);
        expect(eq(usage_ext.usage_pin_count(), 2));
        expect(usage_ext.last_usage() == DStorageHostMemoryUsage::Bidirectional);
    };

    "dstorage_forced_upload_host_staged_fails_closed"_test = [] {
        auto option = kLegacyTwoField;
        option.upload_file_io_mode = DStorageUploadFileIOMode::HostStaged;
        // The request is self-consistent ...
        expect(dstorage_stream_option_error(option).empty());
        // ... but no backend may serve it without advertising the staged upload
        // route.  DX has no staged upload path and CUDA's bounded positional-read
        // ring is not implemented yet, so both leave the capability false;
        // Metal/Metal4 have no upload ring either.
        expect(!kCaps.supports_upload_host_staged_io);
        expect(!dstorage_stream_option_error(option, kCaps).empty());
        // Vulkan's existing transfer/staging route *is* the documented
        // host-staged path, so a backend that advertises it may accept the forced
        // mode.  `Native` stays a separate capability.
        auto caps = kCaps;
        caps.supports_upload_host_staged_io = true;
        expect(dstorage_stream_option_error(option, caps).empty());
        auto native = kLegacyTwoField;
        native.upload_file_io_mode = DStorageUploadFileIOMode::Native;
        expect(!dstorage_stream_option_error(native, caps).empty());
        // A download stream's HostStaged mode is unrelated and stays valid.
        auto download = kLegacyTwoField;
        download.type = DStorageStreamType::Download;
        download.download_file_io_mode = DStorageFileIOMode::HostStaged;
        expect(dstorage_stream_option_error(download, kCaps).empty());
        // Strict hardware-direct I/O still contradicts every staged mode.
        auto contradiction = option;
        contradiction.require_hardware_direct_io = true;
        expect(!dstorage_stream_option_error(contradiction, caps).empty());
    };

    "dstorage_image_transfer_granularity_rules"_test = [] {
        // Pure Vulkan rule (VUID-VkBufferImageCopy2-imageOffset-07738): a region
        // offset must be a multiple of the selected COPY family's
        // `minImageTransferGranularity` on every axis, and the extent must be a
        // multiple too unless it reaches the mip edge on that axis.  The granularity is
        // in texels for an uncompressed format and in texel *blocks* for a compressed
        // one.  The runtime cannot force a device granularity, so the predicate is
        // pinned here with synthetic values (4x4x1 and an unusable 0).
        auto const one = uint3{1u, 1u, 1u};
        auto const block = uint3{1u, 1u, 1u};
        // 1x1x1 accepts everything: the runtime check is a no-op on such a device.
        expect(dstorage_image_transfer_granularity_is_legal(
            one, block, uint3{0u}, uint3{200u, 136u, 1u}, uint3{200u, 136u, 1u}));
        expect(dstorage_image_transfer_granularity_is_legal(
            one, block, uint3{3u, 5u, 0u}, uint3{7u, 9u, 1u}, uint3{200u, 136u, 1u}));
        auto const four = uint3{4u, 4u, 1u};
        auto const mip = uint3{64u, 64u, 1u};
        // Offset not a multiple of the granularity: rejected on both axes.
        expect(!dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{2u, 0u, 0u}, uint3{4u, 4u, 1u}, mip));
        expect(!dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{0u, 6u, 0u}, uint3{4u, 4u, 1u}, mip));
        expect(dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{4u, 8u, 0u}, uint3{4u, 4u, 1u}, mip));
        // Extent not a multiple of the granularity and not at the mip edge.
        expect(!dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{0u, 0u, 0u}, uint3{6u, 4u, 1u}, mip));
        expect(!dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{0u, 0u, 0u}, uint3{8u, 6u, 1u}, uint3{64u, 66u, 1u}));
        // The mip-edge exception: an extent that reaches the mip edge on that axis is
        // legal even when it is not a multiple (a 62x4 row band of a 62 texel mip).
        expect(dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{0u, 0u, 0u}, uint3{62u, 4u, 1u}, uint3{62u, 64u, 1u}));
        expect(dstorage_image_transfer_granularity_is_legal(
            four, block, uint3{0u, 0u, 0u}, uint3{200u, 4u, 1u}, uint3{200u, 136u, 1u}));
        // Block-compressed: the granularity counts texel *blocks*, so a 16 block row
        // is 4 units and legal, while a single block (4 texels) is one unit and only
        // legal at the mip edge.
        auto const bc_block = uint3{4u, 4u, 1u};
        expect(dstorage_image_transfer_granularity_is_legal(
            four, bc_block, uint3{0u, 0u, 0u}, uint3{64u, 16u, 1u}, uint3{64u, 16u, 1u}));
        expect(!dstorage_image_transfer_granularity_is_legal(
            four, bc_block, uint3{0u, 0u, 0u}, uint3{4u, 4u, 1u}, uint3{64u, 64u, 1u}));
        expect(dstorage_image_transfer_granularity_is_legal(
            four, bc_block, uint3{0u, 0u, 0u}, uint3{4u, 4u, 1u}, uint3{4u, 4u, 1u}));
        // An unusable (0) granularity component accepts nothing: the route is unproven
        // rather than silently assumed to be 1x1x1.
        expect(!dstorage_image_transfer_granularity_is_legal(
            uint3{0u, 1u, 1u}, block, uint3{0u}, uint3{4u, 4u, 1u}, uint3{4u, 4u, 1u}));
    };
    "dstorage_sparse_overflow_and_short_fixed_destination"_test = [] {
        // A tile product that does not fit in size_t is reported instead of
        // wrapping into a small, believable byte count.
        DStorageSparseTileLayout layout;
        layout.tile_size_bytes = (std::numeric_limits<size_t>::max() / 2u) + 1u;
        layout.tile_count = uint3{4u, 4u, 4u};
        expect(layout.output_size_overflow());
        expect(eq(layout.output_size_bytes(), 0u));
        size_t checked = 0u;
        expect(!layout.checked_output_size_bytes(checked));
        // An empty layout is not an overflow.
        DStorageSparseTileLayout empty_layout;
        expect(!empty_layout.output_size_overflow());
        expect(eq(empty_layout.output_size_bytes(), 0u));

        DStorageReadCommand::SparseTileRequest request{};
        request.tile_count[0] = 0x10000u;
        request.tile_count[1] = 0x10000u;
        request.tile_count[2] = 0x10000u;
        auto sparse_source = [request] {
            return DStorageWriteCommand::Source{DStorageWriteCommand::SparseTileSource{
                .request = request, .tile_shape = {64u, 64u, 1u},
                .tile_size_bytes = 64u * 1024u}};
        };
        auto sparse = luisa::make_unique<DStorageWriteCommand>(
            sparse_source(),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::FileDestination{
                    .handle = 1u, .offset_bytes = 0u, .size_bytes = 128u,
                    .mode = DStorageWriteCommand::FileWriteMode::Fixed}});
        expect(sparse->source_size_overflow());
        expect(sparse->destination_too_small());
        expect(eq(sparse->required_destination_size_bytes(), 0u));

        DStorageWriteDesc desc{
            sparse_source(),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::FileDestination{
                    .handle = 1u, .offset_bytes = 0u, .size_bytes = 128u,
                    .mode = DStorageWriteCommand::FileWriteMode::Fixed}},
            DStorageTextureDownloadMode::Auto, DStorageWriteFlags::None};
        expect(desc.source_size_overflow());
        expect(desc.destination_too_small());

        // A short fixed destination is rejected by the factories and stays an
        // error on a manually built command: the clamped
        // `effective_transfer_size()` is a diagnostic, never a licence to write a
        // prefix.
        auto short_fixed = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(0x1u, 128u),
            DStorageWriteCommand::Destination{
                DStorageWriteCommand::FileDestination{
                    .handle = 9u, .offset_bytes = 0u, .size_bytes = 64u,
                    .mode = DStorageWriteCommand::FileWriteMode::Fixed}});
        expect(short_fixed->destination_too_small());
        expect(!short_fixed->is_growing());
        expect(eq(short_fixed->effective_transfer_size(), 64u));
    };

}