#pragma once

#include <cstdint>
#include <luisa/core/dll_export.h>

// Host profiling interface (Tracy). Disabled by default: LUISA_ENABLE_TRACY is
// only defined by the build system when lc_enable_tracy /
// LUISA_COMPUTE_ENABLE_TRACY is ON. All public stubs below are ordinary inline
// functions guarded by `if constexpr`; there are no preprocessor-selected stub
// definitions. With the option OFF the discarded branches contain no calls and
// compile away completely in optimized builds.
#ifndef LUISA_ENABLE_TRACY
#define LUISA_ENABLE_TRACY 0
#endif

// Force-inline the public stubs so the disabled build emits neither calls nor
// out-of-line stub bodies even in unoptimized builds.
#if defined(_MSC_VER)
#define LUISA_HOST_PROFILER_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define LUISA_HOST_PROFILER_INLINE __attribute__((always_inline)) inline
#else
#define LUISA_HOST_PROFILER_INLINE inline
#endif

namespace luisa::host_profiler {

inline constexpr bool enabled = (LUISA_ENABLE_TRACY != 0);

namespace detail {

// Opaque zone token passed from begin_zone() to end_zone(). It stores an
// ABI-independent copy of Tracy's C zone context plus the recorded start time.
struct zone_token {
    std::uint64_t payload0{0u};
    std::uint64_t payload1{0u};
    const char *name{nullptr};
    std::uint64_t start_ns{0u};
    bool active{false};
};

[[nodiscard]] LUISA_CORE_API zone_token begin_zone(const char *name) noexcept;
LUISA_CORE_API void end_zone(const zone_token &token) noexcept;
LUISA_CORE_API void frame_mark(const char *name) noexcept;
LUISA_CORE_API void plot(const char *name, double value) noexcept;
LUISA_CORE_API void plot_int(const char *name, std::int64_t value) noexcept;
LUISA_CORE_API void message(const char *text) noexcept;
LUISA_CORE_API void set_thread_name(const char *name) noexcept;
LUISA_CORE_API bool store(const char *path) noexcept;

}// namespace detail

/**
 * @brief RAII host-profiling zone.
 *
 * Usage: `auto _hp = luisa::host_profiler::zone("luisa.stream.submit");`
 * Name must be a string literal (or have static storage duration). When host
 * profiling is disabled this object has no runtime effect.
 */
class [[nodiscard]] zone_scope {
private:
    detail::zone_token _token{};

public:
    LUISA_HOST_PROFILER_INLINE explicit zone_scope(const char *name) noexcept {
        if constexpr (enabled) { _token = detail::begin_zone(name); }
    }
    zone_scope(const zone_scope &) = delete;
    zone_scope &operator=(const zone_scope &) = delete;
    LUISA_HOST_PROFILER_INLINE zone_scope(zone_scope &&other) noexcept : _token{other._token} {
        other._token.active = false;
    }
    LUISA_HOST_PROFILER_INLINE zone_scope &operator=(zone_scope &&other) noexcept {
        if (this != &other) {
            if constexpr (enabled) {
                if (_token.active) { detail::end_zone(_token); }
            }
            _token = other._token;
            other._token.active = false;
        }
        return *this;
    }
    LUISA_HOST_PROFILER_INLINE ~zone_scope() noexcept {
        if constexpr (enabled) {
            if (_token.active) { detail::end_zone(_token); }
        }
    }
};

/**
 * @brief Create a host-profiling zone for the current scope.
 * @param name Stable (static-storage) zone name, e.g. "luisa.stream.submit".
 */
[[nodiscard]] LUISA_HOST_PROFILER_INLINE zone_scope zone(const char *name) noexcept {
    return zone_scope{name};
}

/**
 * @brief Mark one iteration of the application/benchmark working loop.
 */
LUISA_HOST_PROFILER_INLINE void frame_mark(const char *name) noexcept {
    if constexpr (enabled) { detail::frame_mark(name); }
}

/**
 * @brief Record a floating-point counter value (Tracy plot + report counter).
 */
LUISA_HOST_PROFILER_INLINE void plot(const char *name, double value) noexcept {
    if constexpr (enabled) { detail::plot(name, value); }
}

/**
 * @brief Record an integer counter value (Tracy plot + report counter).
 */
LUISA_HOST_PROFILER_INLINE void plot_int(const char *name, std::int64_t value) noexcept {
    if constexpr (enabled) { detail::plot_int(name, value); }
}

/**
 * @brief Record a host message/annotation (Tracy message + report instant).
 */
LUISA_HOST_PROFILER_INLINE void message(const char *text) noexcept {
    if constexpr (enabled) { detail::message(text); }
}

/**
 * @brief Assign a human-readable name to the current host thread.
 */
LUISA_HOST_PROFILER_INLINE void set_thread_name(const char *name) noexcept {
    if constexpr (enabled) { detail::set_thread_name(name); }
}

/**
 * @brief Save the collected host profile report (Chrome Trace Event JSON) to
 * `path`. Returns false in disabled builds and on any write failure.
 *
 * The report is written from the in-process context; a .tracy capture file is
 * produced separately by the matching Tracy server (tracy-profiler/tracy-capture).
 */
LUISA_HOST_PROFILER_INLINE bool store(const char *path) noexcept {
    if constexpr (enabled) {
        return detail::store(path);
    } else {
        return false;
    }
}

}// namespace luisa::host_profiler

#undef LUISA_HOST_PROFILER_INLINE
