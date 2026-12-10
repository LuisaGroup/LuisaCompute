// Host-only regression test for the DStorage stream-direction foundation.
//
// The public contract pinned here is the one the direction phase added to
// `luisa/backends/ext/dstorage_ext_interface.h`:
//
//   * `DStorageStreamType` has exactly two values, `Upload` and `Download`, and
//     deliberately no mixed-direction value; an application that needs both
//     directions composes two streams with events.
//   * `DStorageStreamOption::type` is appended after every pre-existing field
//     and defaults to `Upload`, so all pre-existing aggregate initialisations
//     (`DStorageStreamOption{}`, `DStorageStreamOption{source, staging_bytes}`,
//     the full five-field brace list) keep their exact former upload meaning.
//   * `DStorageCapabilities::supports_download` is appended, defaults to false,
//     and is the single field the fail-closed creation guard consults.
//
// The guard itself (`DStorageExt::create_stream()` rejecting `Download`, with
// and without the validation layer) needs a live device and a child process to
// observe the fatal diagnostic, so it belongs to the backend integration
// tests; this file covers the device-independent enum/default/compatibility
// part and runs on the host without any GPU.

#include "ut/ut.hpp"

#include <cstdint>
#include <type_traits>

#include <luisa/backends/ext/dstorage_ext_interface.h>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa::compute;

namespace {

// --- the enum has exactly two values ---------------------------------------

// `uint8_t`-backed, and the two enumerators keep the documented values.
static_assert(std::is_same_v<std::underlying_type_t<DStorageStreamType>, uint8_t>);
static_assert(static_cast<uint8_t>(DStorageStreamType::Upload) == 0u);
static_assert(static_cast<uint8_t>(DStorageStreamType::Download) == 1u);
// No mixed-direction value: there is no third enumerator and the two documented
// values are distinct, so `option.type` can never request "both".
static_assert(DStorageStreamType::Upload != DStorageStreamType::Download);
// The diagnostic helper names both valid values and flags anything else instead
// of reading past the enumeration.
static_assert(dstorage_stream_type_name(DStorageStreamType::Upload) == "Upload");
static_assert(dstorage_stream_type_name(DStorageStreamType::Download) == "Download");
static_assert(dstorage_stream_type_name(static_cast<DStorageStreamType>(0x7fu)) ==
              "Unknown");

// --- appending `type` keeps the option an aggregate ------------------------

// Every legacy brace initialisation depends on these two properties.
static_assert(std::is_aggregate_v<DStorageStreamOption>);
static_assert(std::is_trivially_copyable_v<DStorageStreamOption>);

inline constexpr size_t kLegacyStagingBytes = 1u << 20u;

// `DStorageStreamOption{}` is an upload stream with the historical defaults.
inline constexpr DStorageStreamOption kDefaultOption{};
static_assert(kDefaultOption.type == DStorageStreamType::Upload);
static_assert(kDefaultOption.source == DStorageStreamSource::FileSource);
static_assert(kDefaultOption.staging_buffer_size ==
              DStorageStreamOption::default_staging_buffer_size);
static_assert(kDefaultOption.supports_hdd == false);
static_assert(kDefaultOption.priority == DStoragePriority::Normal);
static_assert(kDefaultOption.queue_capacity == 0u);

// The two-field shape used by `benchmark_dstorage.cpp` and `test_dstorage.cpp`
// still compiles with its old meaning: the appended field is not in the way.
inline constexpr DStorageStreamOption kLegacyTwoFieldOption{
    DStorageStreamSource::FileSource, kLegacyStagingBytes};
static_assert(kLegacyTwoFieldOption.source == DStorageStreamSource::FileSource);
static_assert(kLegacyTwoFieldOption.staging_buffer_size == kLegacyStagingBytes);
static_assert(kLegacyTwoFieldOption.supports_hdd == false);
static_assert(kLegacyTwoFieldOption.priority == DStoragePriority::Normal);
static_assert(kLegacyTwoFieldOption.queue_capacity == 0u);
static_assert(kLegacyTwoFieldOption.type == DStorageStreamType::Upload);

// Every pre-existing field, positionally: the added field follows them and
// therefore keeps its Upload default.
inline constexpr DStorageStreamOption kLegacyFiveFieldOption{
    DStorageStreamSource::MemorySource, kLegacyStagingBytes, true,
    DStoragePriority::High, 32u};
static_assert(kLegacyFiveFieldOption.source == DStorageStreamSource::MemorySource);
static_assert(kLegacyFiveFieldOption.staging_buffer_size == kLegacyStagingBytes);
static_assert(kLegacyFiveFieldOption.supports_hdd == true);
static_assert(kLegacyFiveFieldOption.priority == DStoragePriority::High);
static_assert(kLegacyFiveFieldOption.queue_capacity == 32u);
static_assert(kLegacyFiveFieldOption.type == DStorageStreamType::Upload);

// --- the capability report stays conservative ------------------------------

inline constexpr DStorageCapabilities kDefaultCapabilities{};
static_assert(kDefaultCapabilities.supports_download == false);
static_assert(kDefaultCapabilities.hardware_direct_io == false);
static_assert(kDefaultCapabilities.supports_sparse_texture == false);
static_assert(kDefaultCapabilities.supports_host_allocation == false);
static_assert(kDefaultCapabilities.supported_compressions == (1u << 0u));

// --- the fail-closed predicate ---------------------------------------------

// A minimal extension whose only interesting property is the direction it
// reports.  `supports_stream_type()` is the predicate that guards stream
// creation, and it reads nothing but `query_capabilities().supports_download`,
// so this is a complete check of the direction plumbing without a device.
class MockDStorageExt final : public DStorageExt {

private:
    bool _supports_download;

public:
    explicit MockDStorageExt(bool supports_download) noexcept
        : _supports_download{supports_download} {}

    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept override {
        auto caps = DStorageExt::query_capabilities();
        caps.supports_download = _supports_download;
        return caps;
    }

protected:
    [[nodiscard]] DeviceInterface *device() const noexcept override { return nullptr; }
    [[nodiscard]] ResourceCreationInfo create_stream_handle(
        const DStorageStreamOption &) noexcept override {
        return ResourceCreationInfo::make_invalid();
    }
    [[nodiscard]] FileCreationInfo open_file_handle(
        luisa::string_view) noexcept override {
        return FileCreationInfo::make_invalid();
    }
    void close_file_handle(uint64_t) noexcept override {}
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(
        void *, size_t) noexcept override {
        return PinnedMemoryInfo::make_invalid();
    }
    void unpin_host_memory(uint64_t) noexcept override {}
    void compress(const void *, size_t,
                  Compression, CompressionQuality,
                  luisa::vector<std::byte> &result) noexcept override {
        result.clear();
    }
};

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "dstorage_stream_type_has_only_upload_and_download"_test = [] {
        expect(eq(static_cast<uint32_t>(DStorageStreamType::Upload), 0u));
        expect(eq(static_cast<uint32_t>(DStorageStreamType::Download), 1u));
        expect(DStorageStreamType::Upload != DStorageStreamType::Download);
        expect(dstorage_stream_type_name(DStorageStreamType::Upload) == "Upload");
        expect(dstorage_stream_type_name(DStorageStreamType::Download) == "Download");
        // An out-of-range value is named, not read: every direction check treats
        // it as unsupported.
        expect(dstorage_stream_type_name(static_cast<DStorageStreamType>(0x7fu)) ==
               "Unknown");
    };

    "dstorage_stream_option_defaults_to_upload"_test = [] {
        DStorageStreamOption option;
        expect(option.type == DStorageStreamType::Upload);
        expect(option.source == DStorageStreamSource::FileSource);
        expect(eq(option.staging_buffer_size,
                  DStorageStreamOption::default_staging_buffer_size));
        expect(option.supports_hdd == false);
        expect(option.priority == DStoragePriority::Normal);
        expect(eq(option.queue_capacity, 0u));
        // The documented default is the 64 MiB process-wide staging buffer.
        expect(eq(DStorageStreamOption::default_staging_buffer_size,
                  64ull * 1024ull * 1024ull));
    };

    "dstorage_stream_option_legacy_aggregates_keep_their_meaning"_test = [] {
        expect(kLegacyTwoFieldOption.type == DStorageStreamType::Upload);
        expect(eq(kLegacyTwoFieldOption.staging_buffer_size, kLegacyStagingBytes));
        expect(kLegacyFiveFieldOption.type == DStorageStreamType::Upload);
        expect(kLegacyFiveFieldOption.priority == DStoragePriority::High);
        expect(eq(kLegacyFiveFieldOption.queue_capacity, 32u));
        expect(kDefaultOption.type == DStorageStreamType::Upload);

        // The direction is a plain appended field: assigning it leaves every
        // pre-existing field untouched (no hidden coupling).
        auto download = kLegacyTwoFieldOption;
        download.type = DStorageStreamType::Download;
        expect(download.type == DStorageStreamType::Download);
        expect(download.source == kLegacyTwoFieldOption.source);
        expect(eq(download.staging_buffer_size, kLegacyTwoFieldOption.staging_buffer_size));
        expect(download.priority == kLegacyTwoFieldOption.priority);
        expect(eq(download.queue_capacity, kLegacyTwoFieldOption.queue_capacity));
    };

    "dstorage_capabilities_default_to_upload_only"_test = [] {
        // The guard in `DStorageExt::create_stream()` reads this field, so its
        // conservative default is what makes an upload-only backend fail closed.
        DStorageCapabilities caps;
        expect(caps.supports_download == false);
        expect(eq(caps.supported_compressions, 1u << 0u));
        expect(caps.supports_host_allocation == false);
        expect(caps.hardware_direct_io == false);
        expect(eq(caps.file_offset_alignment, 1u));
        expect(eq(caps.host_memory_alignment, 4096u));
        expect(eq(kDefaultCapabilities.supports_download, false));
    };

    "dstorage_direction_guard_fails_closed"_test = [] {
        // Default capability report (the value every backend of this version
        // inherits unless it implements a download engine): Upload only.
        MockDStorageExt upload_only{false};
        expect(upload_only.supports_stream_type(DStorageStreamType::Upload));
        expect(!upload_only.supports_stream_type(DStorageStreamType::Download));
        // An out-of-range enum value is rejected exactly like an unsupported
        // direction, never silently treated as Upload.
        expect(!upload_only.supports_stream_type(static_cast<DStorageStreamType>(0x7fu)));
        expect(!upload_only.query_capabilities().supports_download);

        // A backend that reports download support is allowed through; the
        // unknown value still is not.
        MockDStorageExt with_download{true};
        expect(with_download.supports_stream_type(DStorageStreamType::Upload));
        expect(with_download.supports_stream_type(DStorageStreamType::Download));
        expect(!with_download.supports_stream_type(static_cast<DStorageStreamType>(0x7fu)));
        expect(with_download.query_capabilities().supports_download);
    };
}