// Test runtime device creation and shared-handle wrapping.
//
// The wrapped Device must remain usable after the original Device object is
// released. A deterministic buffer transformation verifies that the retained
// backend handle can still create resources, compile, dispatch, and read back.

#include "ut/ut.hpp"
#include "test_device.h"

#include <luisa/dsl/sugar.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <luisa/runtime/stream.h>

#include <array>
#include <utility>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;

namespace {

void test_memory_info_protocol() {
    DeviceMemoryInfo sample;
    sample.total_bytes = UINT64_MAX;
    sample.free_bytes = 0;
    sample.blas_allocation_alignment_bytes = 65536u;
    sample.local_budget_bytes = 10;
    sample.local_usage_bytes = 12;
    auto decoded = DeviceMemoryInfo::decode(sample.encode() + " future_bytes=1");
    expect(decoded && decoded->total_bytes == UINT64_MAX && decoded->free_bytes == 0u &&
           decoded->blas_allocation_alignment_bytes == 65536u &&
           !decoded->nonlocal_free_bytes && decoded->local_usage_bytes == 12u &&
           decoded->local_budget_bytes == 10u)
        << "Preserve missing, zero, full-width and over-budget values";
    for (auto text : {"", "unknown=1", "free_bytes=", "free_bytes=-1", "free_bytes=1x",
                      "free_bytes=0 free_bytes=1", "total_bytes=1 free_bytes=2",
                      "free_bytes=18446744073709551616", "discrete_host_mapping=2",
                      "blas_allocation_alignment_bytes=0", "blas_allocation_alignment_bytes=3"}) {
        expect(!DeviceMemoryInfo::decode(text).has_value()) << text;
    }
}

void test_wrapped_device(Device device) {
    expect(static_cast<bool>(device)) << "context must create a valid device";
    auto *implementation = device.impl();
    auto backend_name = luisa::string{device.backend_name()};
    expect(implementation != nullptr) << "valid device must expose an implementation";
    expect(!backend_name.empty()) << "valid device must report its backend name";

    if (backend_name == "cuda") {
        auto info = device.query<DeviceMemoryInfo>();
        expect(info && info->total_bytes && info->free_bytes &&
               *info->total_bytes > 0u && *info->free_bytes <= *info->total_bytes)
            << "CUDA must expose a consistent memory snapshot";
        if (info && info->total_bytes) {
            expect(device.query("total_memory") == luisa::format("{}", *info->total_bytes));
        }
#if defined(__linux__)
        expect(info && info->local_budget_bytes && info->local_usage_bytes &&
               info->system_available_bytes && *info->system_available_bytes > 0u)
            << "Linux CUDA must report local budget/usage and system available RAM";
        if (info && info->discrete_host_mapping.value_or(0u) != 0u) {
            expect(info->nonlocal_free_bytes && info->nonlocal_budget_bytes &&
                   info->nonlocal_usage_bytes)
                << "Linux discrete CUDA must report non-local host mapping budget";
            if (auto *pinned = device.extension<PinnedMemoryExt>()) {
                const auto before_usage = info->nonlocal_usage_bytes.value_or(0u);
                constexpr size_t kPinnedCount = 1024u * 1024u;
                auto pinned_buf = pinned->allocate_pinned_memory<uint>(kPinnedCount);
                auto after = device.query<DeviceMemoryInfo>();
                expect(after && after->nonlocal_usage_bytes &&
                       *after->nonlocal_usage_bytes >= before_usage + kPinnedCount * sizeof(uint))
                    << "PinnedMemoryExt allocation must update CUDA nonlocal_usage_bytes";
            }
        }
#endif
    }
#if defined(__linux__)
    if (backend_name == "fallback" || backend_name == "simd") {
        auto info = device.query<DeviceMemoryInfo>();
        expect(info && info->system_available_bytes && *info->system_available_bytes > 0u)
            << "Linux CPU backends must report system_available_bytes";
    }
#endif

    Device wrapped{device.impl_shared()};
    expect(wrapped.impl() == implementation)
        << "wrapping a shared backend handle must preserve the implementation";
    expect(wrapped.backend_name() == backend_name)
        << "wrapped device must preserve the backend identity";

    // Drop the original owner before exercising the wrapper. This is the
    // lifetime behavior the old test_wrapped_device stub was meant to cover.
    device = Device{};
    expect(static_cast<bool>(wrapped))
        << "wrapped device must retain the shared backend implementation";

    constexpr auto element_count = 17u;
    std::array<uint, element_count> input{};
    std::array<uint, element_count> output{};
    for (auto i = 0u; i < element_count; i++) {
        input[i] = 0x12345678u ^ (i * 0x9e3779b9u);
    }

    auto buffer = wrapped.create_buffer<uint>(element_count);
    Kernel1D transform = [](BufferUInt values) noexcept {
        auto index = dispatch_x();
        auto value = values.read(index);
        values.write(index, value * 1664525u + 1013904223u);
    };
    auto shader = wrapped.compile(transform);
    auto stream = wrapped.create_stream();
    stream << buffer.copy_from(luisa::span{input})
           << shader(buffer).dispatch(element_count)
           << buffer.copy_to(luisa::span{output})
           << synchronize();

    size_t mismatch_count = 0u;
    for (auto i = 0u; i < element_count; i++) {
        auto expected = input[i] * 1664525u + 1013904223u;
        if (output[i] != expected) {
            if (mismatch_count == 0u) {
                LUISA_WARNING("Wrapped-device mismatch at {}: expected {}, got {}.",
                              i, expected, output[i]);
            }
            mismatch_count++;
        }
    }
    expect(mismatch_count == 0u)
        << luisa::format("wrapped device produced {} incorrect values", mismatch_count);
}

}// namespace

int main(int argc, char *argv[]) {
    test_memory_info_protocol();
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    test_wrapped_device(std::move(dc->device));
}
