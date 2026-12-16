#include "rw_resource.h"
#include "stream.h"
#include "event.h"
#include <luisa/core/basic_traits.h>
#include <luisa/core/logging.h>
namespace lc::validation {
static std::recursive_mutex mtx;
struct ResMap {
    vstd::unordered_map<uint64_t, RWResource *> map;
    ~ResMap() {
        std::lock_guard lck{mtx};
        for (auto &&i : map) {
            delete i.second;
        }
    }
};
static ResMap res_map;
RWResource::RWResource(uint64_t handle, Tag tag, bool non_simultaneous)
    : Resource{tag}, _non_simultaneous{non_simultaneous}, _handle{handle} {
    std::lock_guard lck{mtx};
    res_map.map[handle] = this;
}
void RWResource::set_usage(Stream *stream, RWResource *res, Usage usage,
                           Range range, bool deferred) noexcept {
    std::lock_guard lck{mtx};
    if (usage == Usage::NONE) [[likely]]
        return;
    {
        auto iter = stream->res_usages.try_emplace(res);
        auto &ite_usage = iter.first->second;
        ite_usage.usage = static_cast<Usage>(luisa::to_underlying(ite_usage.usage) | luisa::to_underlying(usage));
        [&] {
            for (auto &&i : ite_usage.ranges) {
                if (i == range) return;
            }
            ite_usage.ranges.emplace_back(range);
        }();
    }
    {
        auto iter = res->_info.try_emplace(stream->handle());
        auto &info = iter.first->second;
        if (stream->executed_layer() > info.last_frame) {
            info.last_frame = stream->executed_layer();
            info.usage = usage;
            info.strict_use = false;
            info.deferred_use = false;
        } else {
            info.usage = static_cast<Usage>(luisa::to_underlying(info.usage) | luisa::to_underlying(usage));
        }
        if (deferred) {
            info.deferred_use = true;
        } else {
            info.strict_use = true;
        }
    }
}
void RWResource::set_deferred(Stream *stream, Usage usage, Range range) noexcept {
    set_usage(stream, this, usage, range, true);
}
RWResource::~RWResource() {
    // A handle whose backend keeps the underlying object alive for every
    // in-flight request (`DStorageFile` / `DStorageHostMemory`) may be destroyed
    // right after the dispatch: the destructor only drops the *frontend*
    // reference, and the transfer still reads valid storage.  Every other
    // resource keeps the strict premature-destruction check (a `pin_memory()`
    // range whose backing bytes the caller owns, a destination buffer, a
    // texture, ...).
    if (!_deferred_retire) {
        for (auto &&i : _info) {
            auto ptr = RWResource::try_get<Stream>(i.first);
            auto only_deferred_uses = i.second.deferred_use && !i.second.strict_use;
            if (!only_deferred_uses && ptr &&
                i.second.last_frame > ptr->synced_layer()) {
                LUISA_ERROR("Resource {} (handle {}) destroyed when {} (handle {}) "
                            "is still using it (last frame {}, synced frame {}).",
                            get_name(), _handle, ptr->get_name(), i.first,
                            i.second.last_frame, ptr->synced_layer());
            }
        }
    }
    _info.clear();
}
void RWResource::dispose(uint64_t handle) {
    std::lock_guard lck{mtx};
    auto iter = res_map.map.find(handle);
    if (iter != res_map.map.end()) {
        delete iter->second;
        res_map.map.erase(iter);
    }
}
void RWResource::forget_stream(Stream *stream) noexcept {
    std::lock_guard lck{mtx};
    for (auto &&[handle, resource] : res_map.map) {
        static_cast<void>(handle);
        switch (static_cast<Resource *>(resource)->tag()) {
            case Tag::STREAM:
                static_cast<Stream *>(resource)->erase_waiter(stream);
                break;
            case Tag::EVENT:
                static_cast<Event *>(resource)->signaled.erase(stream);
                break;
            default: break;
        }
    }
}
void RWResource::retire_stream(uint64_t stream_handle) noexcept {
    std::lock_guard lck{mtx};
    for (auto &&[handle, resource] : res_map.map) {
        static_cast<void>(handle);
        resource->_info.erase(stream_handle);
    }
}
RWResource *RWResource::_get(uint64_t handle) {
    std::lock_guard lck{mtx};
    auto iter = res_map.map.find(handle);
    if (iter != res_map.map.end()) {
        return iter->second;
    }
    return nullptr;
}
}// namespace lc::validation
