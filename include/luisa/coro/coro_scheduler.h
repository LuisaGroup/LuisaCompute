//
// Created by Mike on 2024/5/10.
//

#pragma once

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <limits>
#include <type_traits>

#include <luisa/core/basic_types.h>
#include <luisa/core/concepts.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace luisa::compute::coro {

/// Host-queryable summary of device memory owned by a CoroScheduler instance.
/// External scene/extension caches and caller-owned auxiliary queues are
/// excluded so they are accounted independently without double-counting.
struct CoroSchedulerDeviceMemoryUsage {
    /// Resident device bytes for coroutine frame storage across active domains.
    uint64_t frame_bytes{0ull};
    /// Resident device bytes for all other scheduler-owned buffers (queues,
    /// rings, counters, tails, join counters, sort scratch, route tables,
    /// snapshots, ready flags, etc.).
    uint64_t other_resident_bytes{0ull};
    /// Tight upper bound on additional transient device bytes allocated during
    /// a single dispatch (alive simultaneously across in-flight and deferred
    /// retirement lifetimes). Zero when dispatch allocates no device buffers.
    uint64_t dispatch_transient_peak_bytes{0ull};

    [[nodiscard]] constexpr uint64_t resident_bytes() const noexcept {
        return frame_bytes > std::numeric_limits<uint64_t>::max() - other_resident_bytes ?
                   std::numeric_limits<uint64_t>::max() :
                   frame_bytes + other_resident_bytes;
    }

    [[nodiscard]] constexpr uint64_t peak_bytes() const noexcept {
        const auto resident = resident_bytes();
        return resident > std::numeric_limits<uint64_t>::max() - dispatch_transient_peak_bytes ?
                   std::numeric_limits<uint64_t>::max() :
                   resident + dispatch_transient_peak_bytes;
    }

    [[nodiscard]] constexpr bool operator==(
        const CoroSchedulerDeviceMemoryUsage &) const noexcept = default;
};

/// Host-visible handler requirements for an allocation-free scheduler quote.
/// Unlisted schemas have no active handler. An explicit synchronous binding
/// overrides an asynchronous annotation (e.g. when no worker is available).
/// Names are borrowed only for the duration of quote_device_memory().
struct CoroExtensionMemoryBinding {
    luisa::string_view schema;
    bool filtered_advance{false};
    bool blocking_async{false};
    luisa::string_view async_domain{};
    uint max_in_flight{std::numeric_limits<uint>::max()};
};

struct CoroExtensionMemoryBindings {
    luisa::span<const CoroExtensionMemoryBinding> handlers;

    [[nodiscard]] const CoroExtensionMemoryBinding *
    find(luisa::string_view schema) const noexcept {
        for (const auto &h : handlers) {
            if (h.schema == schema) { return &h; }
        }
        return nullptr;
    }
};

template<typename... Args>
class CoroScheduler;

namespace detail {

/// Root and child stages can refer to the same async domain. The strictest
/// bound applies to all users regardless of registration or traversal order.
[[nodiscard]] inline size_t coro_intern_async_domain(
    luisa::vector<luisa::string> &names, luisa::vector<uint> &limits,
    luisa::string_view handler_name, luisa::string_view stage_name,
    luisa::string_view prefix, size_t index, uint global_limit, uint handler_limit) noexcept {
    const auto name = handler_name.empty() ? stage_name : handler_name;
    auto key = name.empty() ? luisa::format("__{}_{}", prefix, index) : luisa::string{name};
    const auto it = std::find(names.begin(), names.end(), key);
    const auto domain = static_cast<size_t>(it - names.begin());
    if (it == names.end()) {
        names.emplace_back(std::move(key));
        limits.emplace_back(std::max(1u, global_limit));
    }
    limits[domain] = std::min(limits[domain], std::max(1u, handler_limit));
    return domain;
}

[[nodiscard]] constexpr uint64_t coro_saturating_add(uint64_t a, uint64_t b) noexcept {
    return b > std::numeric_limits<uint64_t>::max() - a ?
               std::numeric_limits<uint64_t>::max() :
               a + b;
}

template<typename BufferLike>
[[nodiscard]] inline uint64_t coro_buffer_device_bytes(const BufferLike &buf) noexcept {
    return buf ? static_cast<uint64_t>(buf.size_bytes()) : 0ull;
}

struct CoroAsyncTransientStageInfo {
    uint32_t frame_domain_id{0u};
    uint64_t domain_buffer_bytes{0ull};
    size_t async_domain_index{0u};
};

// Computes a tight upper bound on simultaneously live per-batch async index
// buffers (`Buffer<uint>(count)`):
// - Every live batch in frame domain `d` holds disjoint slots of `d`, so total
//   live bytes in `d` cannot exceed `C_d * sizeof(uint)`.
// - Each async domain `a` allows at most `domain_max_slots[a]` concurrent
//   batches, and globally at most `global_max_slots` batches can be live
//   concurrently (retired buffers are cleared at the next sync before new
//   submissions).
// - A feasible set of active frame pools forms a transversal matroid matched to
//   distinct async-domain slots, so sorting pools by descending weight and
//   greedily augmenting via bipartite matching yields the exact maximum weight.
[[nodiscard]] inline uint64_t coro_compute_async_transient_peak_bytes(
    luisa::span<const CoroAsyncTransientStageInfo> stages,
    luisa::span<const uint> domain_max_slots,
    uint global_max_slots) noexcept {
    if (stages.empty() || global_max_slots == 0u) { return 0ull; }
    struct Pool {
        uint32_t id;
        uint64_t bytes;
        luisa::vector<size_t> domains;
    };
    luisa::vector<Pool> pools;
    for (const auto &s : stages) {
        if (!s.domain_buffer_bytes) { continue; }
        auto it = std::find_if(pools.begin(), pools.end(), [&](const Pool &p) {
            return p.id == s.frame_domain_id;
        });
        if (it == pools.end()) {
            pools.emplace_back(Pool{s.frame_domain_id, s.domain_buffer_bytes, {}});
            it = pools.end() - 1;
        }
        it->bytes = std::max(it->bytes, s.domain_buffer_bytes);
        auto &domains = it->domains;
        if (std::find(domains.begin(), domains.end(), s.async_domain_index) == domains.end()) {
            domains.emplace_back(s.async_domain_index);
        }
    }
    if (pools.empty()) { return 0ull; }
    std::sort(pools.begin(), pools.end(), [](const Pool &a, const Pool &b) {
        return a.bytes > b.bytes;
    });
    luisa::vector<luisa::vector<size_t>> owners(domain_max_slots.size());
    luisa::vector<size_t> seen(domain_max_slots.size());
    size_t epoch = 0u;
    auto assign = [&](auto &&self, size_t pool) noexcept -> bool {
        for (auto d : pools[pool].domains) {
            if (d >= owners.size()) { return true; } // Unknown cap, stay conservative.
            if (seen[d] == epoch) { continue; }
            seen[d] = epoch;
            if (owners[d].size() < domain_max_slots[d]) {
                owners[d].emplace_back(pool);
                return true;
            }
            for (auto &owner : owners[d]) {
                if (self(self, owner)) {
                    owner = pool;
                    return true;
                }
            }
        }
        return false;
    };
    uint64_t peak = 0ull;
    uint batches = 0u;
    for (size_t i = 0u; i < pools.size() && batches < global_max_slots; ++i) {
        ++epoch;
        if (assign(assign, i)) {
            peak = coro_saturating_add(peak, pools[i].bytes);
            ++batches;
        }
    }
    return peak;
}

// Sanitize a stage label for use in file paths: keep [A-Za-z0-9_-] and
// replace every other character (including '.' and '/') with '_'.
[[nodiscard]] inline luisa::string coro_scheduler_sanitize_stage(
    luisa::string_view stage) noexcept {
    auto result = luisa::string{stage};
    for (auto &c : result) {
        auto uc = static_cast<unsigned char>(c);
        if (!((uc >= 'A' && uc <= 'Z') ||
              (uc >= 'a' && uc <= 'z') ||
              (uc >= '0' && uc <= '9') ||
              c == '_' || c == '-')) {
            c = '_';
        }
    }
    return result;
}

// A scheduler expands one logical coroutine into several physical shaders.
// Every generated shader must inherit the caller's compilation semantics
// (fast-math, debug information, register limits, driver optimization, ...).
// A user-provided AOT name must additionally be made unique per stage; an
// empty name stays empty so ordinary hash-based shader caching remains active.
[[nodiscard]] inline ShaderOption coro_scheduler_shader_option(
    const ShaderOption &base,
    luisa::string_view stage) noexcept {
    auto result = base;
    // Scheduler kernels launch with an explicit extent. A count read inside
    // the kernel narrows that extent without an indirect dispatch buffer.
    result.direct_dispatch_only = true;
    if (!result.name.empty()) {
        result.name = luisa::format("{}_{}", result.name, stage);
    }
    if (!result.stats_file_path.empty()) {
        auto sanitized_stage = coro_scheduler_sanitize_stage(stage);
        auto &path = result.stats_file_path;
        if (path.size() >= 5u) {
            auto ext = path.substr(path.size() - 5u);
            for (auto &c : ext) {
                auto uc = static_cast<unsigned char>(c);
                if (uc >= 'A' && uc <= 'Z') {
                    c = static_cast<char>(uc - 'A' + 'a');
                }
            }
            if (ext == ".json") {
                path.insert(path.size() - 5u,
                            luisa::format("_{}", sanitized_stage));
                return result;
            }
        }
        auto last = path.back();
        if (last == '/' || last == '\\') {
            path.append(luisa::format("{}.json", sanitized_stage));
        } else {
            path.append(luisa::format("_{}.json", sanitized_stage));
        }
    }
    return result;
}

// ShaderOption::name selects the AOT/cache identity and therefore cannot be
// used merely to make scheduler stages visible in backend profilers. Apply a
// runtime resource label after compilation instead. Keep this diagnostic-only
// so ordinary scheduler dispatches do not pay backend encoder-label overhead.
template<typename Shader>
[[nodiscard]] inline Shader coro_scheduler_label_shader(
    Shader shader, luisa::string_view stage) noexcept {
    if (std::getenv("LUISA_CORO_SHADER_MAP") != nullptr ||
        std::getenv("LUISA_HIP_PROFILE") != nullptr) {
        shader.set_name(stage);
    }
    return shader;
}

template<typename... Args>
class CoroSchedulerInvoke;

/// Dispatch object returned by CoroSchedulerInvoke::dispatch().
/// Move-only; holds the concrete dispatch logic.  The primary usage is
///   auto disp = scheduler(args...).dispatch(size);
///   stream << disp;
/// Direct invocation with `disp(stream)` remains available for scheduler
/// implementations that need explicit submission.
class CoroSchedulerDispatch : public concepts::Noncopyable {

private:
    luisa::move_only_function<void(Stream &)> _impl;

private:
    template<typename... Args>
    friend class CoroSchedulerInvoke;
    explicit CoroSchedulerDispatch(luisa::move_only_function<void(Stream &)> impl) noexcept
        : _impl{std::move(impl)} {}

public:
    /// Submit the dispatch to a stream (explicit form).
    void operator()(Stream &stream) noexcept { _impl(stream); }
    /// Stream-pipe syntax:  `stream << dispatch`
    friend Stream &operator<<(Stream &stream, const CoroSchedulerDispatch &d) noexcept {
        d._impl(stream);
        return stream;
    }
};

template<typename... Args>
class CoroSchedulerInvoke : public concepts::Noncopyable {

private:
    using Scheduler = CoroScheduler<Args...>;
    template<typename T>
    using InvocationArgument = compute::detail::prototype_to_shader_invocation_t<T>;
    // Lazy dispatch owns ordinary scalar/aggregate snapshots. Move-only
    // resources such as Accel retain the invocation API's reference lifetime.
    template<typename T>
    using StoredArgument = std::conditional_t<
        std::is_copy_constructible_v<std::decay_t<InvocationArgument<T>>>,
        std::decay_t<InvocationArgument<T>>,
        InvocationArgument<T>>;
    Scheduler *_scheduler;
    std::tuple<StoredArgument<Args>...> _args;

private:
    friend Scheduler;
    explicit CoroSchedulerInvoke(Scheduler *scheduler,
                                 compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept
        : _scheduler{scheduler}, _args{args...} {}

public:
    [[nodiscard]] auto dispatch(uint3 size) && noexcept {
        return CoroSchedulerDispatch{[s = _scheduler, args = std::move(_args), size](Stream &stream) noexcept {
            std::apply(
                [s, size, &stream]<typename... A>(A &&...a) noexcept {
                    s->_dispatch(stream, size, std::forward<A>(a)...);
                },
                args);
        }};
    }
    [[nodiscard]] auto dispatch(uint nx, uint ny, uint nz) && noexcept {
        return std::move(*this).dispatch(luisa::make_uint3(nx, ny, nz));
    }
    [[nodiscard]] auto dispatch(uint nx, uint ny) && noexcept {
        return std::move(*this).dispatch(luisa::make_uint3(nx, ny, 1u));
    }
    [[nodiscard]] auto dispatch(uint2 size) && noexcept {
        return std::move(*this).dispatch(luisa::make_uint3(size, 1u));
    }
    [[nodiscard]] auto dispatch(uint nx) && noexcept {
        return std::move(*this).dispatch(luisa::make_uint3(nx, 1u, 1u));
    }
};

}// namespace detail

template<typename... Args>
class CoroScheduler {

private:
    friend class detail::CoroSchedulerInvoke<Args...>;

    /// Subclasses implement this to submit dispatch commands to the stream.
    virtual void _dispatch(
        Stream &stream, uint3 dispatch_size,
        compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept = 0;

public:
    virtual ~CoroScheduler() noexcept = default;

    /// Finalizes any lazily compiled or lazily allocated extension state before
    /// first dispatch or memory queries. No-op for schedulers that complete all
    /// allocations during construction.
    virtual void finalize() noexcept {}

    /// Reports scheduler-owned device memory allocations (frames, other resident
    /// buffers, and the dispatch-time transient peak upper bound). Pure virtual
    /// so every scheduler must report its real allocations explicitly rather
    /// than silently returning zero.
    [[nodiscard]] virtual CoroSchedulerDeviceMemoryUsage
    device_memory_usage() const noexcept = 0;

    /// Reports the exact scheduler-owned device memory usage expected once
    /// `finalize()` completes, computed from the same layout/buffer plan used to
    /// allocate the device buffers. Before `finalize()`, lets callers budget
    /// memory accurately before allocations happen; after `finalize()`, matches
    /// `device_memory_usage()` identically.
    [[nodiscard]] virtual CoroSchedulerDeviceMemoryUsage
    planned_device_memory_usage() const noexcept = 0;

    /// Binds coroutine arguments. Returns an invoker on which
    /// `.dispatch(size)` is called, yielding a `CoroSchedulerDispatch`
    /// that can be submitted to a stream:
    ///   stream << scheduler(args...).dispatch(size);
    [[nodiscard]] auto operator()(
        compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
        return detail::CoroSchedulerInvoke<Args...>{this, args...};
    }
};

}// namespace luisa::compute::coro
