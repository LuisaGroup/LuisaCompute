// Host/device synchronization benchmark for the timeline-semaphore wait paths.
//
// What is measured
// ----------------
// The three host-visible wait patterns a backend can see, each repeated
// `iters` times and reported as wall time, process CPU time and the CPU/wall
// ratio (how many cores the process burned while doing the work):
//
//   mode 0 (handoff): dispatch a trivial kernel, copy its result back to the
//     host and `synchronize()`. This is the microsecond-scale per-command
//     round trip that the Vulkan discrete-GPU spin defaults were tuned for.
//   mode 1 (submit): dispatch `iters` trivial kernels back to back without
//     synchronizing, then one `synchronize()`. Stresses the stream retirement
//     thread's busy-spin window after each submitted batch.
//   mode 2 (long): dispatch a multi-millisecond kernel (inner loop length
//     `inner`) and `synchronize()`. This is the path where a host spin budget
//     expires and the wait falls back to blocking.
//
// The Vulkan backend selects its spin budgets from the environment
// (`LUISA_VK_WAIT_SPIN_US`, `LUISA_VK_SYNC_SPIN_US`, `LUISA_VK_RETIRE_SPIN_US`),
// so the same binary measures every setting:
//
//   benchmark_sync_wait vk 0 200 5          # defaults
//   LUISA_VK_WAIT_SPIN_US=0 LUISA_VK_SYNC_SPIN_US=0 LUISA_VK_RETIRE_SPIN_US=0 \
//     benchmark_sync_wait vk 0 200 5        # spin disabled
//
// Usage
// -----
// benchmark_sync_wait <backend:dx|vk> [mode] [iters] [rounds] [inner]
//
// Defaults: mode=0, iters=200, rounds=5, inner=1048576.
//
// Windows' per-process CPU accounting ticks at ~15.6 ms, so pick `iters` such
// that one round lasts a few hundred milliseconds (e.g. 2000 for modes 0/1).
#include "ut/ut.hpp"// boost.ut cfg used by test_device.h
#include "test_device.h"
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/core/stl/algorithm.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <numeric>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#include <windows.h>
#undef NOMINMAX
#else
#include <sys/resource.h>
#endif
using namespace luisa;
using namespace luisa::compute;

namespace {

/// Process CPU time (user + kernel) in nanoseconds, so the busy-spin cost of a
/// wait implementation is visible even when the wall clock is unchanged.
[[nodiscard]] uint64_t process_cpu_ns() noexcept {
#if defined(_WIN32)
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
        return 0u;
    }
    auto to_ns = [](FILETIME const &ft) noexcept {
        ULARGE_INTEGER value;
        value.LowPart = ft.dwLowDateTime;
        value.HighPart = ft.dwHighDateTime;
        return value.QuadPart * 100ull;
    };
    return to_ns(kernel) + to_ns(user);
#else
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    auto sec = static_cast<uint64_t>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec);
    auto usec = static_cast<uint64_t>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec);
    return sec * 1'000'000'000ull + usec * 1'000ull;
#endif
}

struct Options {
    size_t mode{0u};// 0 = handoff, 1 = submit, 2 = long kernel
    size_t iters{200u};
    size_t rounds{5u};
    size_t inner{1u << 20u};
};

[[nodiscard]] size_t parse_uint(const char *text, const char *name, size_t minimum) {
    auto input = luisa::string_view{text};
    size_t value{};
    auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    LUISA_ASSERT(result.ec == std::errc{} && result.ptr == input.data() + input.size() && value >= minimum,
                 "{} must be an integer >= {}, got \"{}\".", name, minimum, text);
    return value;
}

struct Sample {
    double wall_ms{};
    double cpu_ms{};
};

template<typename TinyShader, typename HeavyShader>
[[nodiscard]] Sample measure(int mode, size_t iters, size_t inner,
                             Stream &stream, Buffer<uint> &output,
                             const TinyShader &tiny,
                             const HeavyShader &heavy,
                             luisa::vector<uint> &host) {
    auto cpu_begin = process_cpu_ns();
    auto clock = Clock{};
    switch (mode) {
        case 0u:
            for (auto i = size_t{0}; i < iters; i++) {
                stream << tiny(output).dispatch(1u)
                       << output.copy_to(luisa::span{host})
                       << synchronize();
            }
            break;
        case 1u:
            for (auto i = size_t{0}; i < iters; i++) {
                stream << tiny(output).dispatch(1u);
            }
            stream << synchronize();
            break;
        default:
            for (auto i = size_t{0}; i < iters; i++) {
                stream << heavy(output, static_cast<uint>(inner)).dispatch(1u)
                       << synchronize();
            }
            break;
    }
    auto wall_ms = clock.toc();
    auto cpu_ms = static_cast<double>(process_cpu_ns() - cpu_begin) * 1e-6;
    return {wall_ms, cpu_ms};
}

[[nodiscard]] double median(luisa::vector<double> values) {
    LUISA_ASSERT(!values.empty(), "No samples to summarize.");
    luisa::sort(values.begin(), values.end());
    return values[values.size() / 2u];
}

}// namespace

int main(int argc, char *argv[]) {
    if (argc < 2) {
        LUISA_ERROR_WITH_LOCATION(
            "Usage: {} <backend:dx|vk> [mode] [iters] [rounds] [inner]", argv[0]);
        return 1;
    }
    Options opt;
    if (argc > 2) { opt.mode = parse_uint(argv[2], "mode", 0u); }
    if (argc > 3) { opt.iters = parse_uint(argv[3], "iters", 1u); }
    if (argc > 4) { opt.rounds = parse_uint(argv[4], "rounds", 1u); }
    if (argc > 5) { opt.inner = parse_uint(argv[5], "inner", 1u); }
    LUISA_ASSERT(opt.mode <= 2u,
                 "mode must be 0 (handoff), 1 (submit) or 2 (long kernel).");
    log_level_info();

    auto [context, device] = test::create_device(argc, argv);
    auto stream = device.create_stream();
    auto output = device.create_buffer<uint>(1u);
    luisa::vector<uint> host(1u, 0u);

    // A single-thread trivial dispatch: the GPU work is negligible compared to
    // the host-side submit/readback/wait round trip.
    Kernel1D tiny = [](BufferUInt out) noexcept {
        out.write(dispatch_id().x, 1u);
    };
    // Busy loop long enough to outlive any host spin budget (mode 2). The
    // dependent chain keeps the compiler from folding the loop away.
    Kernel1D heavy = [](BufferUInt out, Var<uint> inner) noexcept {
        Var<uint> acc = dispatch_id().x;
        Var<uint> i = inner;
        $while (i > 0u) {
            acc = acc * 1664525u + 1013904223u;
            i -= 1u;
        };
        out.write(dispatch_id().x, acc);
    };
    auto tiny_shader = device.compile(tiny, ShaderOption{.enable_cache = false});
    auto heavy_shader = device.compile(heavy, ShaderOption{.enable_cache = false});

    // Warm up shader pipelines and the driver's queue/allocator steady state
    // without attributing them to any sample.
    stream << tiny_shader(output).dispatch(1u)
           << output.copy_to(luisa::span{host})
           << heavy_shader(output, static_cast<uint>(opt.inner)).dispatch(1u)
           << synchronize();

    luisa::vector<double> wall_samples;
    luisa::vector<double> cpu_samples;
    wall_samples.reserve(opt.rounds);
    cpu_samples.reserve(opt.rounds);
    for (auto r = size_t{0}; r < opt.rounds; r++) {
        auto sample = measure(static_cast<int>(opt.mode), opt.iters, opt.inner,
                              stream, output, tiny_shader, heavy_shader, host);
        wall_samples.emplace_back(sample.wall_ms);
        cpu_samples.emplace_back(sample.cpu_ms);
    }

    auto wall = median(wall_samples);
    auto cpu = median(cpu_samples);
    auto wall_min = *std::min_element(wall_samples.begin(), wall_samples.end());
    auto cpu_min = *std::min_element(cpu_samples.begin(), cpu_samples.end());
    auto per_iter_wall_us = wall * 1e3 / static_cast<double>(opt.iters);
    auto per_iter_cpu_us = cpu * 1e3 / static_cast<double>(opt.iters);
    auto total_wall = std::accumulate(wall_samples.begin(), wall_samples.end(), 0.0);
    auto total_cpu = std::accumulate(cpu_samples.begin(), cpu_samples.end(), 0.0);
    auto cpu_ratio = total_wall > 0.0 ? total_cpu / total_wall : 0.0;
    LUISA_INFO("mode {} ({}) x {} iters, median of {} rounds: "
               "wall {:.3f} ms ({:.2f} us/iter, min {:.3f} ms), "
               "cpu {:.3f} ms ({:.2f} us/iter, min {:.3f} ms), "
               "cpu/wall {:.2f}x",
               opt.mode,
               opt.mode == 0u ? "handoff" :
               opt.mode == 1u ? "submit" :
                                "long",
               opt.iters, opt.rounds,
               wall, per_iter_wall_us, wall_min,
               cpu, per_iter_cpu_us, cpu_min, cpu_ratio);
    return 0;
}
