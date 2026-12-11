#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/string.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "metal_event.h"
#include "metal_texture.h"
#include "metal_swapchain.h"
#include "metal_command_encoder.h"
#include "metal_device.h"
#include "metal_stream.h"

namespace luisa::compute::metal {

namespace {

struct MetalCommandBufferProfileStats {
    uint64_t count{};
    double total_ms{};
    double min_ms{};
    double max_ms{};
};

class MetalCommandBufferProfiler {

private:
    std::mutex _mutex;
    std::unordered_map<std::string, MetalCommandBufferProfileStats> _gpu_stats;
    std::unordered_map<std::string, MetalCommandBufferProfileStats> _host_stats;
    bool _scope_started{false};

private:
    static void _record(
        std::unordered_map<std::string, MetalCommandBufferProfileStats> &stats,
        const char *name, double elapsed_ms) noexcept {
        if (name == nullptr || name[0] == '\0' || elapsed_ms <= 0.0) { return; }
        auto &profile = stats[name];
        if (profile.count == 0u) {
            profile.min_ms = elapsed_ms;
            profile.max_ms = elapsed_ms;
        } else {
            profile.min_ms = std::min(profile.min_ms, elapsed_ms);
            profile.max_ms = std::max(profile.max_ms, elapsed_ms);
        }
        profile.count++;
        profile.total_ms += elapsed_ms;
    }

public:
    void begin_scope_once() noexcept {
        std::scoped_lock lock{_mutex};
        if (_scope_started) { return; }
        _gpu_stats.clear();
        _host_stats.clear();
        _scope_started = true;
    }

    ~MetalCommandBufferProfiler() noexcept {
        std::vector<std::pair<std::string, MetalCommandBufferProfileStats>> gpu_stats;
        std::vector<std::pair<std::string, MetalCommandBufferProfileStats>> host_stats;
        {
            std::scoped_lock lock{_mutex};
            gpu_stats.reserve(_gpu_stats.size());
            for (auto &&item : _gpu_stats) { gpu_stats.emplace_back(item); }
            host_stats.reserve(_host_stats.size());
            for (auto &&item : _host_stats) { host_stats.emplace_back(item); }
        }
        auto by_total = [](auto &&lhs, auto &&rhs) noexcept {
            return lhs.second.total_ms > rhs.second.total_ms;
        };
        luisa::sort(gpu_stats.begin(), gpu_stats.end(), by_total);
        luisa::sort(host_stats.begin(), host_stats.end(), by_total);
        for (auto &&[stage, profile] : gpu_stats) {
            std::fprintf(
                stderr,
                "LUISA_METAL_COMMAND_BUFFER_PROFILE stage='%s' dispatches=%llu "
                "total_ms=%.6f average_ms=%.6f min_ms=%.6f max_ms=%.6f\n",
                stage.c_str(),
                static_cast<unsigned long long>(profile.count),
                profile.total_ms,
                profile.total_ms / static_cast<double>(profile.count),
                profile.min_ms,
                profile.max_ms);
        }
        for (auto &&[operation, profile] : host_stats) {
            std::fprintf(
                stderr,
                "LUISA_METAL_STREAM_PROFILE operation='%s' calls=%llu "
                "total_ms=%.6f average_ms=%.6f min_ms=%.6f max_ms=%.6f\n",
                operation.c_str(),
                static_cast<unsigned long long>(profile.count),
                profile.total_ms,
                profile.total_ms / static_cast<double>(profile.count),
                profile.min_ms,
                profile.max_ms);
        }
    }

    void record_gpu(const char *stage, double elapsed_ms) noexcept {
        std::scoped_lock lock{_mutex};
        _record(_gpu_stats, stage, elapsed_ms);
    }

    void record_host(const char *operation, double elapsed_ms) noexcept {
        std::scoped_lock lock{_mutex};
        _record(_host_stats, operation, elapsed_ms);
    }
};

[[nodiscard]] bool metal_command_buffer_profiling_enabled() noexcept {
    static const auto enabled =
        std::getenv("LUISA_METAL_COMMAND_BUFFER_PROFILE") != nullptr;
    return enabled;
}

[[nodiscard]] MetalCommandBufferProfiler &metal_command_buffer_profiler() noexcept {
    static MetalCommandBufferProfiler profiler;
    return profiler;
}

[[nodiscard]] const char *metal_command_buffer_profile_start_stage() noexcept {
    static const auto stage =
        std::getenv("LUISA_METAL_COMMAND_BUFFER_PROFILE_START_STAGE");
    return stage;
}

[[nodiscard]] double elapsed_milliseconds(
    std::chrono::steady_clock::time_point begin,
    std::chrono::steady_clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>{end - begin}.count();
}

}// namespace

MetalStream::MetalStream(MTL::Device *device,
                         size_t max_commands) noexcept
    : _queue{max_commands == 0u ?
                 device->newCommandQueue() :
                 device->newCommandQueue(max_commands)} {}

MetalStream::MetalStream(MetalDevice *owner_device,
                         size_t max_commands) noexcept
    : _owner_device{owner_device},
      _queue{max_commands == 0u ?
                 owner_device->handle()->newCommandQueue() :
                 owner_device->handle()->newCommandQueue(max_commands)} {
    if (_owner_device != nullptr && _owner_device->residency_set() != nullptr) {
        _queue->addResidencySet(_owner_device->residency_set());
        _fence = _queue->device()->newFence();
    }
}

MetalStream::~MetalStream() noexcept {
    if (_owner_device != nullptr && _owner_device->residency_set() != nullptr) {
        _queue->removeResidencySet(_owner_device->residency_set());
    }
    if (_fence != nullptr) {
        _fence->release();
        _fence = nullptr;
    }
    _queue->release();
}

MetalStageBufferPool *MetalStream::upload_pool() noexcept {
    {
        std::scoped_lock lock{_upload_pool_creation_mutex};
        if (_upload_pool == nullptr) {
            _upload_pool = luisa::make_unique<MetalStageBufferPool>(
                _queue->device(), 64_M, true);
        }
    }
    return _upload_pool.get();
}

MetalStageBufferPool *MetalStream::download_pool() noexcept {
    {
        std::scoped_lock lock{_download_pool_creation_mutex};
        if (_download_pool == nullptr) {
            _download_pool = luisa::make_unique<MetalStageBufferPool>(
                _queue->device(), 32_M, false);
        }
    }
    return _download_pool.get();
}

void MetalStream::signal(MetalEvent *event, uint64_t value) noexcept {
    auto command_buffer = _queue->commandBufferWithUnretainedReferences();
    event->signal(command_buffer, value);
    CallbackContainer callbacks;
    callbacks.emplace_back(event->host_signal_callback(value));
    submit(command_buffer, std::move(callbacks));
}

void MetalStream::wait(MetalEvent *event, uint64_t value) noexcept {
    auto command_buffer = _queue->commandBufferWithUnretainedReferences();
    event->wait(command_buffer, value);
    submit(command_buffer, {});
}

void MetalStream::synchronize() noexcept {
    auto profile = metal_command_buffer_profiling_enabled();
    auto synchronize_begin = profile ?
                                 std::chrono::steady_clock::now() :
                                 std::chrono::steady_clock::time_point{};
    auto command_buffer = _queue->commandBufferWithUnretainedReferences();
    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    auto command_buffer_done = profile ?
                                   std::chrono::steady_clock::now() :
                                   std::chrono::steady_clock::time_point{};
    if (auto error = command_buffer->error()) {
        LUISA_ERROR_WITH_LOCATION(
            "Metal synchronization command buffer failed: {}.",
            error->localizedDescription()->utf8String());
    }
    auto callback_target =
        _submitted_callback_lists.load(std::memory_order_acquire);
    while (_completed_callback_lists.load(std::memory_order_acquire) <
           callback_target) {
        std::this_thread::yield();
    }
    {
        auto completed = _completed_callback_lists.load(std::memory_order_acquire);
        std::scoped_lock lock{_host_download_mutex};
        erase_host_transfer_if(
            _pending_host_downloads,
            [completed](const PendingHostDownload &entry) noexcept {
                return entry.callback_ticket <= completed;
            });
    }
    if (profile) {
        auto synchronize_done = std::chrono::steady_clock::now();
        auto &profiler = metal_command_buffer_profiler();
        profiler.record_host(
            "synchronize_total",
            elapsed_milliseconds(synchronize_begin, synchronize_done));
        profiler.record_host(
            "synchronize_wait_until_completed",
            elapsed_milliseconds(synchronize_begin, command_buffer_done));
        profiler.record_host(
            "synchronize_callback_drain",
            elapsed_milliseconds(command_buffer_done, synchronize_done));
    }
}

void MetalStream::set_name(luisa::string_view name) noexcept {
    if (name.empty()) {
        _queue->setLabel(nullptr);
    } else {
        auto mtl_name = NS::String::alloc()->init(
            const_cast<char *>(name.data()), name.size(),
            NS::UTF8StringEncoding, false);
        _queue->setLabel(mtl_name);
        mtl_name->release();
    }
}

void MetalStream::_encode(MetalCommandEncoder &encoder,
                          Command *command) noexcept {
    command->accept(encoder);
}

void MetalStream::_wait_if_overlapping_host_download(
    luisa::span<const luisa::unique_ptr<Command>> cmds) noexcept {
    if (cmds.empty()) { return; }
    luisa::fixed_vector<HostByteRange, 8u> upload_ranges;
    for (const auto &cmd : cmds) {
        if (auto range = command_host_upload_range(cmd.get()); !range.empty()) {
            upload_ranges.push_back(range);
        }
    }
    if (upload_ranges.empty()) { return; }
    uint64_t wait_ticket = 0u;
    {
        auto completed = _completed_callback_lists.load(std::memory_order_acquire);
        std::scoped_lock lock{_host_download_mutex};
        erase_host_transfer_if(
            _pending_host_downloads,
            [completed](const PendingHostDownload &entry) noexcept {
                return entry.callback_ticket <= completed;
            });
        for (const auto &entry : _pending_host_downloads) {
            for (const auto &upload : upload_ranges) {
                if (entry.range.overlaps(upload)) {
                    wait_ticket = std::max(wait_ticket, entry.callback_ticket);
                    break;
                }
            }
        }
    }
    while (_completed_callback_lists.load(std::memory_order_acquire) < wait_ticket) {
        std::this_thread::yield();
    }
    if (wait_ticket != 0u) {
        auto completed = _completed_callback_lists.load(std::memory_order_acquire);
        std::scoped_lock lock{_host_download_mutex};
        erase_host_transfer_if(
            _pending_host_downloads,
            [completed](const PendingHostDownload &entry) noexcept {
                return entry.callback_ticket <= completed;
            });
    }
}

void MetalStream::_record_pending_host_downloads(
    luisa::span<const luisa::unique_ptr<Command>> cmds,
    uint64_t callback_ticket) noexcept {
    if (cmds.empty() || callback_ticket == 0u) { return; }
    std::scoped_lock lock{_host_download_mutex};
    for (const auto &cmd : cmds) {
        if (auto range = command_host_download_range(cmd.get()); !range.empty()) {
            _pending_host_downloads.emplace_back(
                PendingHostDownload{range, callback_ticket});
        }
    }
}

void MetalStream::_do_dispatch(MetalCommandEncoder &encoder,
                               CommandList &&list) noexcept {
    if (list.empty()) {
        LUISA_WARNING_WITH_LOCATION(
            "MetalStream::dispatch: Command list is empty.");
    } else {
        auto commands = list.steal_commands();
        auto callbacks = list.steal_callbacks();
        if (commands.empty()) {
            std::scoped_lock lock{_dispatch_mutex};
            encoder.submit(std::move(callbacks));
            return;
        }
        size_t cursor = 0u;
        while (cursor < commands.size()) {
            auto next = find_next_host_transfer_split(
                luisa::span{commands.data(), commands.size()}, cursor);
            auto chunk = luisa::span{commands.data() + cursor, next - cursor};
            bool is_last = (next == commands.size());
            _wait_if_overlapping_host_download(chunk);
            {
                std::scoped_lock lock{_dispatch_mutex};
                bool has_downloads = false;
                for (const auto &command : chunk) {
                    if (!command_host_download_range(command.get()).empty()) {
                        has_downloads = true;
                    }
                    _encode(encoder, command.get());
                }
                auto command_buffer = encoder.submit(
                    is_last ? std::move(callbacks) : CommandList::CallbackContainer{});
                if (has_downloads && command_buffer != nullptr) {
                    auto ticket = _submitted_callback_lists.load(std::memory_order_acquire);
                    _record_pending_host_downloads(chunk, ticket);
                }
            }
            cursor = next;
        }
    }
}

void MetalStream::_do_dispatch_dstorage(MetalCommandEncoder &encoder,
                                         DStorageCommandList &&list) noexcept {
    if (list.empty()) { return; }
    auto commands = list.steal_commands();
    auto callbacks = list.steal_callbacks();
    {
        std::scoped_lock lock{_dispatch_mutex};
        for (auto const &command : commands) { _encode_dstorage(encoder, command); }
        encoder.submit(std::move(callbacks));
    }
}

void MetalStream::_encode_dstorage(MetalCommandEncoder &, const DStorageCommand &) noexcept {
    LUISA_ERROR_WITH_LOCATION(
        "This Metal stream cannot carry a direct-storage request; create the stream "
        "through Device::create_dstorage_stream().");
}

void MetalStream::dispatch(DStorageCommandList &&list) noexcept {
    MetalCommandEncoder encoder{this};
    _do_dispatch_dstorage(encoder, std::move(list));
}

void MetalStream::dispatch(CommandList &&list) noexcept {
    MetalCommandEncoder encoder{this};
    _do_dispatch(encoder, std::move(list));
}

void MetalStream::present(MetalSwapchain *swapchain, MetalTexture *image) noexcept {
    swapchain->present(_queue, image->handle());
}

void MetalStream::submit(MTL::CommandBuffer *command_buffer,
                         MetalStream::CallbackContainer &&callbacks) noexcept {
    if (!callbacks.empty()) {
        {
            std::scoped_lock lock{_callback_mutex};
            _callback_lists.emplace(std::move(callbacks));
            _submitted_callback_lists.fetch_add(
                1u, std::memory_order_release);
        }
        command_buffer->addCompletedHandler(^(MTL::CommandBuffer *) noexcept {
            auto self = this;
            std::scoped_lock execution_lock{
                self->_callback_execution_mutex};
            auto callbacks = [self] {
                std::scoped_lock lock{self->_callback_mutex};
                if (self->_callback_lists.empty()) {
                    LUISA_WARNING_WITH_LOCATION(
                        "MetalStream::submit: Callback list is empty.");
                    return CallbackContainer{};
                }
                auto callbacks = std::move(self->_callback_lists.front());
                self->_callback_lists.pop();
                return callbacks;
            }();
            for (auto callback : callbacks) { callback->recycle(); }
            self->_completed_callback_lists.fetch_add(
                1u, std::memory_order_release);
        });
    }
    command_buffer->addCompletedHandler(^(MTL::CommandBuffer *cb) noexcept {
#ifndef NDEBUG
        if (auto logs = cb->logs()) {
            luisa_compute_metal_stream_print_function_logs(logs);
        }
#endif
        if (auto error = cb->error()) {
            LUISA_ERROR_WITH_LOCATION(
                "Metal command buffer execution failed: {}.",
                error->localizedDescription()->utf8String());
        }
    });
    if (metal_command_buffer_profiling_enabled()) {
        command_buffer->addCompletedHandler(^(MTL::CommandBuffer *cb) noexcept {
            auto begin = cb->GPUStartTime();
            auto end = cb->GPUEndTime();
            auto label = cb->label();
            if (end > begin) {
                auto &profiler = metal_command_buffer_profiler();
                auto label_name =
                    label == nullptr ? "<unlabeled>" : label->utf8String();
                auto start_stage = metal_command_buffer_profile_start_stage();
                if (start_stage != nullptr &&
                    luisa::string_view{label_name} == start_stage) {
                    profiler.begin_scope_once();
                }
                profiler.record_gpu(label_name, (end - begin) * 1.0e3);
            }
        });
    }
    if (_owner_device != nullptr) {
        _owner_device->commit_residency_if_needed();
    }
    command_buffer->commit();
}

}// namespace luisa::compute::metal
