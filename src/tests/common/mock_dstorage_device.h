// Minimal `DeviceInterface` fixture for the host-only DStorage tests.
//
// `DeviceInterface` is abstract, so a test that needs a device-backed DStorage
// contract must supply every pure virtual.  This fixture returns neutral/invalid
// results for everything except the direct-storage entry points, which the tests
// override to exercise the runtime contract (capabilities, granted access, host
// usage, stream lifecycle) without a GPU, a driver or a file.

#pragma once

#include <luisa/runtime/rhi/device_interface.h>
#include <luisa/runtime/rhi/dstorage.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/context.h>

namespace luisa::test {

/// One `dispatch_dstorage()` call as observed by `MockDStorageDevice`.
struct MockDStorageDispatch {
    uint64_t stream_handle{0u};
    /// Kinds of the requests the runtime actually forwarded, in list order.
    luisa::vector<luisa::compute::DStorageCommandKind> kinds;
    /// Number of completion callbacks carried by the forwarded list.
    size_t callback_count{0u};
};

/// Kind of one recorded execution event, in the order the device saw them.
enum class MockDStorageEventKind : uint8_t {
    /// `dispatch_dstorage()` (the entry at `index` of `dispatches`).
    Dispatch,
    /// `synchronize_dstorage_stream()` (the entry at `index` of
    /// `synchronized_streams`).
    Synchronize,
};

struct MockDStorageEvent {
    MockDStorageEventKind kind{MockDStorageEventKind::Dispatch};
    size_t index{0u};
};

/// A device that implements only the direct-storage contract.
class MockDStorageDevice : public luisa::compute::DeviceInterface {

public:
    using DStorageErrorRecord = luisa::compute::DStorageErrorRecord;
    using DStorageCapabilities = luisa::compute::DStorageCapabilities;
    using DStorageConfig = luisa::compute::DStorageConfig;
    using DStorageStreamOption = luisa::compute::DStorageStreamOption;
    using DStorageStreamType = luisa::compute::DStorageStreamType;
    using DStorageFileCreationInfo = luisa::compute::DStorageFileCreationInfo;
    using DStoragePinnedMemoryInfo = luisa::compute::DStoragePinnedMemoryInfo;
    using DStorageHostMemoryInfo = luisa::compute::DStorageHostMemoryInfo;
    using DStorageFileInfo = luisa::compute::DStorageFileInfo;
    using DStorageQueueStatus = luisa::compute::DStorageQueueStatus;
    using DStorageStreamInfo = luisa::compute::DStorageStreamInfo;
    using DStorageFileAccess = luisa::compute::DStorageFileAccess;
    using DStorageFileOpenOption = luisa::compute::DStorageFileOpenOption;
    using DStorageFileCreateOption = luisa::compute::DStorageFileCreateOption;
    using DStorageHostMemoryOption = luisa::compute::DStorageHostMemoryOption;
    using DStorageHostMemoryUsage = luisa::compute::DStorageHostMemoryUsage;

private:
    DStorageCapabilities _caps{};
    /// Handles handed out by `create_dstorage_stream()`, 1-based and monotonically
    /// increasing so a test can tell two streams apart.
    uint64_t _next_stream_handle{0x1000u};

public:
    /// Every forwarded dispatch, in submission order (the regression record).
    luisa::vector<MockDStorageDispatch> dispatches;
    /// How many times `synchronize_dstorage_stream()` was called.
    size_t synchronize_calls{0u};
    /// Which stream each synchronize named.
    luisa::vector<uint64_t> synchronized_streams;
    /// Both entry points in one ordered log: the delegate contract under test is
    /// about *order* (a pending request has to be committed before the
    /// synchronize it precedes), not only about presence.
    luisa::vector<MockDStorageEvent> events;

public:
    explicit MockDStorageDevice(const DStorageCapabilities &caps = {}) noexcept
        : DeviceInterface{luisa::compute::Context{luisa::shared_ptr<luisa::compute::detail::ContextImpl>{}}},
          _caps{caps} {}

    // ---- direct storage ---------------------------------------------------
    [[nodiscard]] DStorageCapabilities query_dstorage_capabilities() const noexcept override { return _caps; }
    void set_dstorage_capabilities(const DStorageCapabilities &caps) noexcept { _caps = caps; }
    [[nodiscard]] bool configure_dstorage(const DStorageConfig &) noexcept override { return true; }
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_dstorage_stream(
        const DStorageStreamOption &) noexcept override {
        luisa::compute::ResourceCreationInfo info{};
        info.handle = _next_stream_handle++;
        return info;
    }
    void destroy_dstorage_stream(uint64_t) noexcept override {}
    void synchronize_dstorage_stream(uint64_t stream_handle) noexcept override {
        events.emplace_back(MockDStorageEvent{MockDStorageEventKind::Synchronize,
                                              synchronized_streams.size()});
        synchronize_calls++;
        synchronized_streams.emplace_back(stream_handle);
    }
    void dispatch_dstorage(uint64_t stream_handle,
                           luisa::compute::DStorageCommandList &&list) noexcept override {
        MockDStorageDispatch record;
        record.stream_handle = stream_handle;
        for (auto const &command : list.commands()) {
            record.kinds.emplace_back(luisa::compute::dstorage_command_kind(command));
        }
        record.callback_count = list.callback_count();
        events.emplace_back(MockDStorageEvent{MockDStorageEventKind::Dispatch,
                                              dispatches.size()});
        dispatches.emplace_back(std::move(record));
        // A real encoder takes ownership of both containers, so the list it was
        // handed ends up empty (a non-empty list is a "forgot to commit" assert).
        auto commands = list.steal_commands();
        static_cast<void>(commands);
        // ... and it runs the callbacks when the native work completes; doing that
        // here makes "the pending callback was really flushed" observable without a
        // backend.
        auto callbacks = list.steal_callbacks();
        for (auto &callback : callbacks) { callback(); }
    }

    /// Forget every recorded dispatch/synchronize so the next assertion is local.
    void clear_execution_log() noexcept {
        dispatches.clear();
        synchronize_calls = 0u;
        synchronized_streams.clear();
        events.clear();
    }

    // ---- everything else: neutral ----------------------------------------
    [[nodiscard]] void *native_handle() const noexcept override { return nullptr; }
    [[nodiscard]] uint compute_warp_size() const noexcept override { return 1u; }
    [[nodiscard]] uint64_t memory_granularity() const noexcept override { return 1u; }
    [[nodiscard]] luisa::compute::BufferCreationInfo create_buffer(
        const luisa::compute::Type *, size_t, void *) noexcept override { return {}; }
    void destroy_buffer(uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_texture(
        luisa::compute::PixelFormat, uint, uint, uint, uint, uint, void *, bool, bool) noexcept override { return {}; }
    void destroy_texture(uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_bindless_array(
        size_t, luisa::compute::BindlessSlotType) noexcept override { return {}; }
    void destroy_bindless_array(uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_stream(
        luisa::compute::StreamTag) noexcept override { return {}; }
    void destroy_stream(uint64_t) noexcept override {}
    void synchronize_stream(uint64_t) noexcept override {}
    void dispatch(uint64_t, luisa::compute::CommandList &&) noexcept override {}
    [[nodiscard]] luisa::compute::SwapchainCreationInfo create_swapchain(
        const luisa::compute::SwapchainOption &, uint64_t) noexcept override { return {}; }
    void destroy_swapchain(uint64_t) noexcept override {}
    void present_display_in_stream(uint64_t, uint64_t, uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ShaderCreationInfo create_shader(
        const luisa::compute::ShaderOption &, luisa::compute::Function) noexcept override { return {}; }
    [[nodiscard]] luisa::compute::ShaderCreationInfo load_shader(
        luisa::string_view, luisa::span<const luisa::compute::Type *const>) noexcept override { return {}; }
    luisa::compute::Usage shader_argument_usage(uint64_t, size_t) noexcept override { return luisa::compute::Usage::NONE; }
    void destroy_shader(uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_event() noexcept override { return {}; }
    void destroy_event(uint64_t) noexcept override {}
    void signal_event(uint64_t, uint64_t, uint64_t) noexcept override {}
    void wait_event(uint64_t, uint64_t, uint64_t) noexcept override {}
    [[nodiscard]] bool is_event_completed(uint64_t, uint64_t) const noexcept override { return true; }
    void synchronize_event(uint64_t, uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_mesh(
        const luisa::compute::AccelOption &) noexcept override { return {}; }
    void destroy_mesh(uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_procedural_primitive(
        const luisa::compute::AccelOption &) noexcept override { return {}; }
    void destroy_procedural_primitive(uint64_t) noexcept override {}
    [[nodiscard]] luisa::compute::ResourceCreationInfo create_accel(
        const luisa::compute::AccelOption &) noexcept override { return {}; }
    void destroy_accel(uint64_t) noexcept override {}
    void set_name(luisa::compute::Resource::Tag, uint64_t, luisa::string_view) noexcept override {}
};

}// namespace luisa::test
