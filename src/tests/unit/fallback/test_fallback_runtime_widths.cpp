#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <iostream>
#include <thread>
#include <utility>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <luisa/core/intrin.h>
#include <luisa/backends/ext/fallback_config_ext.h>
#include <luisa/dsl/dispatch_indirect.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

struct TestFloatingPointState {
    uint64_t control{};
    uint64_t status{};

    [[nodiscard]] static TestFloatingPointState read() noexcept {
#if defined(LUISA_ARCH_X86_64)
        return {_mm_getcsr(), 0u};
#else
        TestFloatingPointState state;
        asm volatile("mrs %0, FPCR" : "=r"(state.control)::"memory");
        asm volatile("mrs %0, FPSR" : "=r"(state.status)::"memory");
        return state;
#endif
    }

    void apply() const noexcept {
#if defined(LUISA_ARCH_X86_64)
        _mm_setcsr(static_cast<uint32_t>(control));
#else
        asm volatile("msr FPCR, %0\n\tisb" ::"r"(control) : "memory");
        asm volatile("msr FPSR, %0" ::"r"(status) : "memory");
#endif
    }

    [[nodiscard]] uint64_t mode() const noexcept {
#if defined(LUISA_ARCH_X86_64)
        return control & 0xffc0u;// Sticky exception flags may change in precise code.
#else
        return control;
#endif
    }

    [[nodiscard]] TestFloatingPointState ieee() const noexcept {
        auto state = *this;
#if defined(LUISA_ARCH_X86_64)
        // Round-to-nearest, masked exceptions, gradual underflow, clear status.
        state.control = (control & ~uint64_t{0xe07fu}) | 0x1f80u;
#else
        state.control &= ~((uint64_t{1u} << 24u) | (uint64_t{3u} << 22u) |
                           (uint64_t{0x1fu} << 8u) | uint64_t{3u});
        state.status = 0u;
#endif
        return state;
    }

    [[nodiscard]] TestFloatingPointState flush() const noexcept {
        auto state = *this;
#if defined(LUISA_ARCH_X86_64)
        state.control |= 0x8040u;
#else
        state.control |= uint64_t{1u} << 24u;
#endif
        return state;
    }
};

void test_fast_math_environment(Context &context) {
    const auto original = TestFloatingPointState::read();
    struct Restore {
        TestFloatingPointState state;
        ~Restore() noexcept { state.apply(); }
    } restore{original};
    struct Case {
        uint4 input;
        uint2 precise;
        uint2 fast;
    };
    // Integer input/output bits keep the host's FP environment out of the oracle.
    const std::array cases{
        Case{make_uint4(0x00000001u, 0x40000000u, 0x00000001u, 0u), make_uint2(2u, 2u), make_uint2(0u)},
        Case{make_uint4(0x80000001u, 0x40000000u, 0x80000001u, 0u), make_uint2(0x80000002u), make_uint2(0u)},
        Case{make_uint4(0x00800000u, 0x3f000000u, 0x80800000u, 0u), make_uint2(0x00400000u, 0u), make_uint2(0u)},
        Case{make_uint4(0x80800000u, 0x3f000000u, 0x00800000u, 0u), make_uint2(0x80400000u, 0u), make_uint2(0u)},
        Case{make_uint4(0x00800001u, 0x3f800000u, 0x80800000u, 0u), make_uint2(0x00800001u, 1u), make_uint2(0x00800001u, 0u)},
        Case{make_uint4(0x80800001u, 0x3f800000u, 0x00800000u, 0u), make_uint2(0x80800001u, 0x80000001u), make_uint2(0x80800001u, 0u)},
        Case{make_uint4(0x007fffffu, 0x40000000u, 0x00000001u, 0u), make_uint2(0x00fffffeu, 0x00800000u), make_uint2(0u)},
        Case{make_uint4(0x807fffffu, 0x40000000u, 0x80000001u, 0u), make_uint2(0x80fffffeu, 0x80800000u), make_uint2(0u)}};
    for (auto worker_count : {1u, 4u}) {
        for (auto ambient_flush : {false, true}) {
            auto ambient = original.ieee();
            if (ambient_flush) { ambient = ambient.flush(); }
            // Worker startup FP state is platform-specific (Windows CRT threads
            // start in IEEE mode). Observe each real worker before testing restoration.
            ambient.apply();
            DeviceConfig config{};
            config.extension = luisa::make_unique<FallbackDeviceConfigExt>(4u, worker_count);
            auto device = context.create_device("fallback", &config);
            auto stream = device.create_stream();
            auto input = device.create_buffer<uint4>(cases.size());
            auto count = worker_count * 32u;
            auto output = device.create_buffer<uint2>(count);
            luisa::vector<uint4> host_input;
            for (auto &&item : cases) { host_input.emplace_back(item.input); }
            luisa::vector<uint2> observed(count);
            stream << input.copy_from(luisa::span{host_input}) << synchronize();

            Kernel1D kernel = [](BufferUInt4 input, BufferUInt2 output) noexcept {
                set_block_size(32u);
                set_warp_size(4u);
                // The callback observes the host mode; the following arithmetic
                // verifies that execution re-enters the shader's fast mode.
                $if (thread_x() == 0u) { device_log("fallback-ftz-probe"); };
                auto operands = input.read(dispatch_x() % 8u);
                auto value = operands.x.as<float>();
                auto factor = operands.y.as<float>();
                auto addend = operands.z.as<float>();
                output.write(dispatch_x(), make_uint2((value * factor).as<uint>(), (value + addend).as<uint>()));
            };
            auto precise = device.compile(kernel, {.enable_cache = false, .enable_fast_math = false});
            auto fast = device.compile(kernel, {.enable_cache = false, .enable_fast_math = true});
            std::mutex mutex;
            std::condition_variable ready;
            luisa::vector<std::thread::id> threads;
            luisa::vector<uint64_t> modes;
            bool rendezvous_ok = true;
            stream.set_log_callback([&](luisa::string_view message) noexcept {
                auto mode = TestFloatingPointState::read().mode();
                auto thread = std::this_thread::get_id();
                std::unique_lock lock{mutex};
                rendezvous_ok &= message == "fallback-ftz-probe";
                threads.emplace_back(thread);
                modes.emplace_back(mode);
                ready.notify_all();
                // One block per worker, one chunk per block. Holding the first
                // callback forces all workers to participate without scheduling
                // assumptions. A broken path fails in finite time, not a hang.
                rendezvous_ok &= ready.wait_for(lock, std::chrono::seconds{2}, [&] { return threads.size() >= worker_count; });
            });
            luisa::vector<std::pair<std::thread::id, uint64_t>> initial_worker_modes;
            for (auto phase = 0u; phase < 5u; phase++) {
                const auto fast_math = phase == 1u || phase == 3u;
                threads.clear();
                modes.clear();
                rendezvous_ok = true;
                std::fill(observed.begin(), observed.end(), make_uint2(~0u));
                ambient.apply();
                stream << output.copy_from(luisa::span{observed})
                       << (fast_math ? fast : precise)(input, output).dispatch(count)
                       << output.copy_to(luisa::span{observed}) << synchronize();
                auto returned_mode = TestFloatingPointState::read().mode();
                expect(returned_mode == ambient.mode()) << "Fallback dispatch changed caller FP control state"
                                                        << " workers=" << worker_count << " caller_flush=" << ambient_flush << " phase=" << phase
                                                        << " actual=" << returned_mode << " expected=" << ambient.mode();
                expect(rendezvous_ok && threads.size() == worker_count) << "all Fallback execution threads must reach the probe";
                auto unique_threads = threads;
                std::sort(unique_threads.begin(), unique_threads.end());
                unique_threads.erase(std::unique(unique_threads.begin(), unique_threads.end()), unique_threads.end());
                expect(unique_threads.size() == worker_count) << "probe did not cover every configured worker";
                if (phase == 0u) {
                    for (auto i = size_t{0u}; i < threads.size(); i++) {
                        initial_worker_modes.emplace_back(threads[i], modes[i]);
                    }
                }
                bool restored = true;
                for (auto i = size_t{0u}; i < threads.size(); i++) {
                    auto initial = std::find_if(initial_worker_modes.begin(), initial_worker_modes.end(),
                                                [&](auto &&item) { return item.first == threads[i]; });
                    // The IEEE setup must still prove gradual underflow on every
                    // thread. Only a pre-flushed caller permits platform startup
                    // differences; its workers must preserve their own initial mode.
                    auto expected = !ambient_flush || worker_count == 1u ? ambient.mode() :
                                    initial == initial_worker_modes.end() ? ~uint64_t{0u} : initial->second;
                    if (modes[i] != expected) {
                        LUISA_WARNING("Fallback FP callback mismatch: workers={}, caller_flush={}, phase={}, slot={}, actual=0x{:x}, expected=0x{:x}.",
                                      worker_count, ambient_flush, phase, i, modes[i], expected);
                        restored = false;
                    }
                }
                expect(restored) << "Fallback host callback or later precise dispatch changed the execution thread's original FP mode";
                if (worker_count == 1u) {
                    expect(threads.size() == 1u && threads.front() == std::this_thread::get_id()) << "single-worker dispatch must run on the caller";
                }
                // Precise inherits an existing flush mode; only the IEEE setup
                // asserts gradual underflow. Fast zeros have no sign contract.
                if (!ambient_flush || fast_math) {
                    bool correct = true;
                    for (auto row = 0u; row < count; row++) {
                        auto expected = fast_math ? cases[row % 8u].fast : cases[row % 8u].precise;
                        for (auto component = 0u; component < 2u; component++) {
                            auto actual = observed[row][component];
                            correct &= fast_math && expected[component] == 0u ? (actual & 0x7fffffffu) == 0u : actual == expected[component];
                        }
                    }
                    expect(correct) << "Fallback fast FTZ/DAZ or precise gradual-underflow result differs";
                }
            }
        }
    }
}

int benchmark_fast_math_environment(Context &context, uint worker_count, bool expect_flush) {
    const auto original = TestFloatingPointState::read();
    struct Restore {
        TestFloatingPointState state;
        ~Restore() noexcept { state.apply(); }
    } restore{original};
    original.ieee().apply();
    DeviceConfig config{};
    config.extension = luisa::make_unique<FallbackDeviceConfigExt>(4u, worker_count);
    auto device = context.create_device("fallback", &config);
    auto stream = device.create_stream();
    constexpr auto count = 32768u;
    constexpr auto iterations = 256u;
    auto input = device.create_buffer<uint4>(count);
    auto output = device.create_buffer<uint>(count);
    luisa::vector<uint4> host_input(count);
    luisa::vector<uint> observed(count);
    Kernel1D kernel = [](BufferUInt4 input, BufferUInt output, UInt iterations) noexcept {
        set_block_size(128u);
        set_warp_size(4u);
        auto operands = input.read(dispatch_x());
        Float value = operands.x.as<float>();
        auto factor = operands.y.as<float>();
        auto increment = operands.z.as<float>();
        $for (step, iterations) { value = value * factor + increment; };
        output.write(dispatch_x(), value.as<uint>());
    };
    using Timer = std::chrono::steady_clock;
    auto compile_begin = Timer::now();
    // Both baseline and candidate DLLs compile exactly this fast shader.
    auto shader = device.compile(kernel, {.enable_cache = false, .enable_fast_math = true});
    auto compile_ms = std::chrono::duration<double, std::milli>(Timer::now() - compile_begin).count();
    std::cout << "Fallback_FTZ_BENCH workers=" << worker_count << " width=4 fast_math=true expected="
              << (expect_flush ? "flush" : "gradual") << " elements=" << count
              << " iterations=" << iterations << " compile_ms=" << compile_ms << '\n';
    for (auto denormal : {false, true}) {
        for (auto row = 0u; row < count; row++) {
            host_input[row] = make_uint4(denormal ? 4u + (row & 7u) : 0x3f800000u,
                                         0x3f800000u, denormal ? 2u : 0x3e800000u, 0u);
        }
        stream << input.copy_from(luisa::span{host_input}) << synchronize();
        auto dispatch = [&] { stream << shader(input, output, iterations).dispatch(count) << synchronize(); };
        auto verify = [&] {
            stream << output.copy_to(luisa::span{observed}) << synchronize();
            for (auto row = 0u; row < count; row++) {
                auto expected = denormal ? 4u + (row & 7u) + iterations * 2u : 0x42820000u;
                auto matches = denormal && expect_flush ? (observed[row] & 0x7fffffffu) == 0u : observed[row] == expected;
                if (!matches) {
                    std::cerr << "Fallback FTZ benchmark oracle failed: row=" << row
                              << " actual_bits=" << observed[row] << " gradual_bits=" << expected << '\n';
                    return false;
                }
            }
            return true;
        };
        for (auto warmup = 0u; warmup < 4u; warmup++) { dispatch(); }
        if (!verify()) { return 1; }
        auto measure = [&](uint repeats) {
            auto begin = Timer::now();
            for (auto repeat = 0u; repeat < repeats; repeat++) { dispatch(); }
            return std::chrono::duration<double, std::milli>(Timer::now() - begin).count();
        };
        auto repeats = 1u;
        // Bound calibration work; each stored sample targets >= 100 ms.
        while (measure(repeats) < 100.0 && repeats < 1024u) { repeats *= 2u; }
        std::array<double, 7u> samples{};
        for (auto sample = 0u; sample < samples.size(); sample++) {
            samples[sample] = measure(repeats) / repeats;
            if (!verify()) { return 1; }
            std::cout << "Fallback_FTZ_SAMPLE dataset=" << (denormal ? "denormal" : "normal")
                      << " index=" << sample << " repeats=" << repeats << " ms=" << samples[sample] << '\n';
        }
        std::sort(samples.begin(), samples.end());
        auto median_ms = samples[samples.size() / 2u];
        std::cout << "Fallback_FTZ_RESULT dataset=" << (denormal ? "denormal" : "normal")
                  << " median_ms=" << median_ms << " million_steps_per_s="
                  << (static_cast<double>(count) * iterations / (median_ms * 1000.0)) << '\n';
    }
    return 0;
}

void set_environment_variable(
    const char *name, const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedEnvironmentVariable {
    std::string name;
    luisa::optional<std::string> previous;

    explicit ScopedEnvironmentVariable(
        const char *env_name, const char *value)
        : name{env_name} {
        if (auto *old_value = std::getenv(env_name)) {
            previous.emplace(old_value);
        }
        set_environment_variable(name.c_str(), value);
    }

    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(
            name.c_str(),
            previous ? previous->c_str() : nullptr);
    }
};

[[nodiscard]] float half_bits_to_float(uint16_t bits) noexcept {
    auto value = luisa::half{};
    std::memcpy(&value, &bits, sizeof(bits));
    return static_cast<float>(value);
}

[[nodiscard]] uint16_t float_to_half_bits(float value) noexcept {
    auto converted = luisa::half{value};
    auto bits = uint16_t{0u};
    std::memcpy(&bits, &converted, sizeof(bits));
    return bits;
}

[[nodiscard]] bool invalid_worker_override_fails_closed(
    const char *program) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    auto child = fork();
    if (child < 0) { return false; }
    if (child == 0) {
        const rlimit no_core{0u, 0u};
        static_cast<void>(setrlimit(RLIMIT_CORE, &no_core));
        set_environment_variable("LUISA_FALLBACK_WORKER_COUNT", "invalid");
        Context context{program};
        auto device = context.create_device("fallback");
        static_cast<void>(device.compute_warp_size());
        _exit(EXIT_SUCCESS);
    }
    auto child_status = 0;
    while (waitpid(child, &child_status, 0) < 0) {
        if (errno != EINTR) { return false; }
    }
    return WIFSIGNALED(child_status) &&
           WTERMSIG(child_status) == SIGABRT;
#else
    static_cast<void>(program);
    return true;
#endif
}

[[nodiscard]] bool active_assertion_fails_closed(
    const char *program) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    auto child = fork();
    if (child < 0) { return false; }
    if (child == 0) {
        const rlimit no_core{0u, 0u};
        static_cast<void>(setrlimit(RLIMIT_CORE, &no_core));
        Context context{program};
        DeviceConfig config{};
        config.extension =
            luisa::make_unique<FallbackDeviceConfigExt>(4u, 1u);
        auto device = context.create_device("fallback", &config);
        Kernel1D kernel = []() noexcept {
            set_block_size(4u, 1u, 1u);
            set_warp_size(4u);
            device_assert(
                dispatch_x() != 2u,
                "active Fallback assertion regression");
        };
        auto shader = device.compile(kernel);
        auto stream = device.create_stream();
        stream << shader().dispatch(4u) << synchronize();
        _exit(EXIT_SUCCESS);
    }
    auto child_status = 0;
    while (waitpid(child, &child_status, 0) < 0) {
        if (errno != EINTR) { return false; }
    }
    return WIFSIGNALED(child_status) &&
           WTERMSIG(child_status) == SIGABRT;
#else
    static_cast<void>(program);
    return true;
#endif
}

[[nodiscard]] bool mismatched_loop_barrier_fails_closed(
    const char *program) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    auto child = fork();
    if (child < 0) { return false; }
    if (child == 0) {
        const rlimit no_core{0u, 0u};
        static_cast<void>(setrlimit(RLIMIT_CORE, &no_core));
        Context context{program};
        DeviceConfig config{};
        config.extension =
            luisa::make_unique<FallbackDeviceConfigExt>(8u, 1u);
        auto device = context.create_device("fallback", &config);
        Kernel1D kernel = []() noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(8u);
            UInt iteration = 0u;
            $while (iteration < 2u) {
                // Packet zero reaches this site in iteration zero; the other
                // packets first reach the same static site in iteration one.
                // A static-ID-only wrapper would incorrectly rendezvous them.
                $if ((thread_x() < 8u) == (iteration == 0u)) {
                    sync_block();
                };
                iteration += 1u;
            };
        };
        auto shader = device.compile(kernel);
        auto stream = device.create_stream();
        stream << shader().dispatch(32u) << synchronize();
        _exit(EXIT_SUCCESS);
    }
    auto child_status = 0;
    while (waitpid(child, &child_status, 0) < 0) {
        if (errno != EINTR) { return false; }
    }
    return WIFSIGNALED(child_status);
#else
    static_cast<void>(program);
    return true;
#endif
}

}// namespace

int main(int argc, char *argv[]) {
    if (argc > 1 && std::strcmp(argv[1], "--ftz-benchmark") == 0) {
        if (argc != 4 || (std::strcmp(argv[2], "1") != 0 && std::strcmp(argv[2], "4") != 0) ||
            (std::strcmp(argv[3], "gradual") != 0 && std::strcmp(argv[3], "flush") != 0)) {
            std::cerr << "Usage: --ftz-benchmark <1|4 workers> <gradual|flush expected>\n";
            return 1;
        }
        Context context{argv[0]};
        return benchmark_fast_math_environment(context, argv[2][0] == '1' ? 1u : 4u,
                                               std::strcmp(argv[3], "flush") == 0);
    }
    if (argc == 2 && std::strcmp(argv[1], "--ftz-only") == 0) {
        Context context{argv[0]};
        test_fast_math_environment(context);
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    expect(invalid_worker_override_fails_closed(
        argc > 0 ? argv[0] : ""))
        << "invalid Fallback worker override must fail closed";
    expect(active_assertion_fails_closed(
        argc > 0 ? argv[0] : ""))
        << "an active false Fallback device assertion must fail closed";
    expect(mismatched_loop_barrier_fails_closed(
        argc > 0 ? argv[0] : ""))
        << "mismatched dynamic block-barrier instances must fail closed";
    Context context{argc > 0 ? argv[0] : ""};
    ScopedEnvironmentVariable width_override{
        "LUISA_FALLBACK_WARP_WIDTH", "2"};
    ScopedEnvironmentVariable worker_override{
        "LUISA_FALLBACK_WORKER_COUNT", "1"};

    {
        auto device = context.create_device("fallback");
        expect(device.compute_warp_size() == 2u)
            << "Fallback environment width override was not honored";
    }
    test_fast_math_environment(context);

    {
        ScopedEnvironmentVariable invalid_worker_override{
            "LUISA_FALLBACK_WORKER_COUNT", "invalid"};
        DeviceConfig config{};
        config.extension =
            luisa::make_unique<FallbackDeviceConfigExt>(1u, 1u);
        auto device = context.create_device("fallback", &config);
        expect(device.compute_warp_size() == 1u)
            << "explicit Fallback configuration must override the environment";
    }

    {
        // D6: a scalar kernel pinning set_warp_size(1) must compile and run at
        // W1 even on a wider (W8) device, preserving pre-merge fallback kernels.
        ScopedEnvironmentVariable no_env_width{"LUISA_FALLBACK_WARP_WIDTH", nullptr};
        ScopedEnvironmentVariable no_legacy_width{"LUISA_SIMD_WARP_WIDTH", nullptr};
        DeviceConfig config{};
        config.extension = luisa::make_unique<FallbackDeviceConfigExt>(8u, 2u);
        auto device = context.create_device("fallback", &config);
        expect(device.compute_warp_size() == 8u);
        constexpr auto count = 64u;
        auto output = device.create_buffer<uint>(count);
        Kernel1D pinned = [](BufferUInt result) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            auto lane = warp_lane_id();
            auto sum = warp_active_sum(lane + 1u);
            result.write(dispatch_x(), sum + lane);
        };
        auto shader = device.compile(pinned);
        auto stream = device.create_stream();
        luisa::vector<uint> host(count, 0u);
        stream << shader(output).dispatch(count)
               << output.copy_to(luisa::span{host})
               << synchronize();
        for (auto i = 0u; i < count; i++) {
            expect(host[i] == 1u)
                << "W1-pinned kernel on a W8 device must reduce over 1 lane, got "
                << host[i] << " at thread " << i;
        }
    }

    for (auto width : std::array{1u, 2u, 4u, 8u, 16u}) {
        DeviceConfig config{};
        config.extension =
            luisa::make_unique<FallbackDeviceConfigExt>(width);
        auto device = context.create_device("fallback", &config);
        expect(device.compute_warp_size() == width)
            << "explicit Fallback width must override the environment";

        constexpr auto block_threads = 32u;
        auto output = device.create_buffer<uint>(block_threads);
        Kernel1D kernel = [width](BufferUInt result) noexcept {
            // Block size and logical warp size are separate contracts. Like
            // fallback's scalar thread loop, Fallback partitions this 32-thread
            // block into packets of the configured width.
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto lane = warp_lane_id();
            auto sum = warp_active_sum(lane + 1u);
            result.write(dispatch_x(), sum + lane);
        };
        auto shader = device.compile(kernel);
        auto stream = device.create_stream();
        luisa::vector<uint> host(block_threads, 0u);
        stream << shader(output).dispatch(block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();

        auto sum = width * (width + 1u) / 2u;
        for (auto thread = 0u; thread < block_threads; thread++) {
            auto lane = thread % width;
            expect(host[thread] == sum + lane)
                << "Fallback thread-block packet partition mismatch";
        }

        // DSL $outline adds source-comment metadata to its call site. That
        // metadata must not prevent the Fallback compiler's mandatory callable
        // legalization pass from inlining the outlined region.
        Kernel1D outlined_kernel = [width](BufferUInt result) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            UInt value = dispatch_x();
            $outline {
                value = value * 3u + 7u;
            };
            result.write(dispatch_x(), value);
        };
        auto outlined_shader = device.compile(outlined_kernel);
        stream << outlined_shader(output).dispatch(block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        for (auto thread = 0u; thread < block_threads; thread++) {
            expect(host[thread] == thread * 3u + 7u)
                << "Fallback outlined callable legalization mismatch";
        }

        // Cooperative blocks keep one coroutine per Fallback packet. The second
        // block below has only three logical invocations, so every wider
        // configuration also contains wholly inactive packets. Those packets
        // must not participate in the barrier, while the active packet still
        // observes the one shared allocation owned by the block. Cross-packet
        // shared-memory visibility is covered separately by test_shared_mem.
        constexpr auto shared_tail_threads = block_threads + 3u;
        auto shared_tail_output = device.create_buffer<uint>(
            shared_tail_threads);
        Kernel1D shared_tail_kernel = [width](
                                          BufferUInt result) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            Shared<uint> tile{32u};
            tile.write(thread_x(), dispatch_x() + 17u);
            sync_block();
            result.write(dispatch_x(), tile.read(thread_x()));
        };
        auto shared_tail_shader = device.compile(shared_tail_kernel);
        luisa::vector<uint> shared_tail_host(
            shared_tail_threads, 0u);
        stream << shared_tail_shader(shared_tail_output).dispatch(shared_tail_threads)
               << shared_tail_output.copy_to(
                      luisa::span{shared_tail_host})
               << synchronize();
        for (auto thread = 0u;
             thread < shared_tail_threads; thread++) {
            expect(shared_tail_host[thread] == thread + 17u)
                << "Fallback cooperative inactive-tail mismatch";
        }

        // Repeated static sites are distinct dynamic barrier instances. A
        // uniform runtime trip count must execute at every width, including
        // the wholly inactive packets in the final three-thread block.
        auto loop_barrier_output = device.create_buffer<uint>(
            shared_tail_threads);
        Kernel1D loop_barrier_kernel = [width](
                                           BufferUInt result,
                                           UInt outer_trip_count,
                                           UInt inner_trip_count) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            Shared<uint> values{32u};
            UInt value = dispatch_x() + 1u;
            UInt outer = 0u;
            $while (outer < outer_trip_count) {
                UInt inner = 0u;
                $while (inner < inner_trip_count) {
                    auto phase = outer * inner_trip_count + inner;
                    values.write(thread_x(), value + phase);
                    sync_block();
                    value = values.read(thread_x()) * 3u + 1u;
                    sync_block();
                    inner += 1u;
                };
                outer += 1u;
            };
            result.write(dispatch_x(), value);
        };
        auto loop_barrier_shader = device.compile(
            loop_barrier_kernel);
        luisa::vector<uint> loop_barrier_host(
            shared_tail_threads, 0u);
        constexpr auto loop_barrier_outer_trip_count = 2u;
        constexpr auto loop_barrier_inner_trip_count = 2u;
        stream << loop_barrier_shader(
                      loop_barrier_output,
                      loop_barrier_outer_trip_count,
                      loop_barrier_inner_trip_count)
                      .dispatch(shared_tail_threads)
               << loop_barrier_output.copy_to(
                      luisa::span{loop_barrier_host})
               << synchronize();
        for (auto thread = 0u;
             thread < shared_tail_threads; thread++) {
            auto expected = thread + 1u;
            for (auto outer = 0u;
                 outer < loop_barrier_outer_trip_count; outer++) {
                for (auto inner = 0u;
                     inner < loop_barrier_inner_trip_count; inner++) {
                    auto phase =
                        outer * loop_barrier_inner_trip_count + inner;
                    expected = (expected + phase) * 3u + 1u;
                }
            }
            expect(loop_barrier_host[thread] == expected)
                << "Fallback repeated block-barrier instance mismatch";
        }

        // A partial 2D edge block is not generally a lane-prefix tail. For
        // example, the right edge below has three live lanes followed by five
        // inactive lanes in each row. Cooperative wrappers must retain the
        // full per-dimension dispatch mask rather than relying on the 1D
        // packet-tail narrowing contract.
        constexpr auto shared_2d_size = make_uint2(11u, 5u);
        auto shared_2d_output = device.create_buffer<uint>(
            shared_2d_size.x * shared_2d_size.y);
        Kernel2D shared_2d_kernel = [width](
                                        BufferUInt result) noexcept {
            set_block_size(8u, 4u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            Shared<uint> tile{32u};
            auto local = thread_x() + thread_y() * 8u;
            auto value = dispatch_x() + dispatch_y() * 100u;
            tile.write(local, value);
            sync_block();
            auto output = dispatch_x() + dispatch_y() * 11u;
            result.write(output, tile.read(local));
        };
        auto shared_2d_shader = device.compile(shared_2d_kernel);
        luisa::vector<uint> shared_2d_host(
            shared_2d_size.x * shared_2d_size.y, 0u);
        stream << shared_2d_shader(shared_2d_output).dispatch(shared_2d_size)
               << shared_2d_output.copy_to(
                      luisa::span{shared_2d_host})
               << synchronize();
        for (auto y = 0u; y < shared_2d_size.y; y++) {
            for (auto x = 0u; x < shared_2d_size.x; x++) {
                expect(shared_2d_host[y * shared_2d_size.x + x] ==
                       x + y * 100u)
                    << "Fallback cooperative sparse 2D edge mismatch";
            }
        }

        // Inactive tail lanes have zero divisors. LLVM 23+ uses masked
        // div/rem; older LLVM sanitizes operands before executing div/rem.
        // Check signed/unsigned quotient and remainder across packet widths.
        auto tail_threads = width == 1u ? 1u : width - 1u;
        auto tail_input = device.create_buffer<uint>(tail_threads);
        auto tail_output = device.create_buffer<uint2>(tail_threads);
        auto tail_signed_output = device.create_buffer<int2>(tail_threads);
        Kernel1D tail_kernel = [width](
                                   BufferUInt input,
                                   BufferUInt2 result,
                                   BufferInt2 signed_result) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto divisor = input.read(dispatch_x());
            auto signed_divisor = cast<int>(divisor);
            result.write(dispatch_x(), make_uint2(17u / divisor, 17u % divisor));
            signed_result.write(dispatch_x(), make_int2(
                -17 / signed_divisor, -17 % signed_divisor));
        };
        auto tail_shader = device.compile(tail_kernel);
        luisa::vector<uint> tail_divisors(tail_threads, 3u);
        luisa::vector<uint2> tail_host(tail_threads);
        luisa::vector<int2> tail_signed_host(tail_threads);
        stream << tail_input.copy_from(luisa::span{tail_divisors})
               << tail_shader(tail_input, tail_output, tail_signed_output).dispatch(tail_threads)
               << tail_output.copy_to(luisa::span{tail_host})
               << tail_signed_output.copy_to(luisa::span{tail_signed_host})
               << synchronize();
        for (auto i = 0u; i < tail_threads; i++) {
            expect(tail_host[i].x == 5u && tail_host[i].y == 2u)
                << "inactive Fallback lane reached unsigned division/remainder";
            expect(tail_signed_host[i].x == -5 && tail_signed_host[i].y == -2)
                << "inactive Fallback lane reached signed division/remainder";
        }
        // Clock is sampled once at each dynamic packet/cohort. Assertion
        // reduction must treat inactive tail lanes as true: their synthesized
        // dispatch IDs intentionally fail the source predicate below.
        auto debug_threads = width == 1u ? 1u : width - 1u;
        auto debug_output = device.create_buffer<uint>(debug_threads);
        Kernel1D debug_kernel = [width, debug_threads](
                                    BufferUInt result) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto begin = device_clock();
            device_assert(
                dispatch_x() < debug_threads,
                "inactive Fallback tail lane reached device_assert");
            auto end = device_clock();
            device_assert(
                end >= begin,
                "Fallback device clock moved backwards");
            result.write(dispatch_x(), ite(end >= begin, 1u, 0u));
        };
        auto debug_shader = device.compile(debug_kernel);
        luisa::vector<uint> debug_host(debug_threads, 0u);
        stream << debug_shader(debug_output).dispatch(debug_threads)
               << debug_output.copy_to(luisa::span{debug_host})
               << synchronize();
        for (auto value : debug_host) {
            expect(value == 1u)
                << "Fallback clock/assert lowering mismatch";
        }

        // Exercise the runtime's fixed-width texture packet callback rather
        // than only the generic Schedule-to-LLVM packet ABI. The first
        // 32-thread row is fully contiguous for every supported width, while
        // the final texel exercises an inactive packet tail.
        constexpr auto image_size = make_uint2(33u, 3u);
        Kernel2D image_kernel = [width](ImageFloat target) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto coordinate = dispatch_id().xy();
            auto value = target.read(coordinate);
            target.write(
                coordinate,
                value + make_float4(1.0f, 2.0f, 3.0f, 4.0f));
        };
        auto image_shader = device.compile(image_kernel);
        auto check_float_image = [&](const char *failure_message) noexcept {
            auto image = device.create_image<float>(
                PixelStorage::FLOAT4, image_size);
            luisa::vector<float4> image_input(image_size.x * image_size.y);
            luisa::vector<float4> image_output(image_input.size());
            for (auto y = 0u; y < image_size.y; y++) {
                for (auto x = 0u; x < image_size.x; x++) {
                    image_input[y * image_size.x + x] = make_float4(
                        static_cast<float>(x), static_cast<float>(y),
                        static_cast<float>(x + y), 1.0f);
                }
            }
            stream << image.copy_from(luisa::span{image_input})
                   << image_shader(image).dispatch(image_size)
                   << image.copy_to(luisa::span{image_output})
                   << synchronize();
            for (auto i = size_t{0u}; i < image_input.size(); i++) {
                expect(all(image_output[i] ==
                           image_input[i] +
                               make_float4(1.0f, 2.0f, 3.0f, 4.0f)))
                    << failure_message;
            }
        };
        check_float_image("Fallback contiguous FLOAT4 packet mismatch");
        {
            ScopedEnvironmentVariable disable_contiguous_packets{
                "LUISA_SIMD_DISABLE_CONTIGUOUS_TEXTURE_PACKETS", "1"};
            check_float_image("Fallback generic FLOAT4 packet mismatch");
        }
        if (width >= 4u) {
            ScopedEnvironmentVariable disable_direct_native_packets{
                "LUISA_SIMD_DISABLE_DIRECT_NATIVE_TEXTURE_PACKETS", "1"};
            check_float_image(
                "Fallback callback FLOAT4 packet mismatch");
        }
        if (width == 8u) {
            ScopedEnvironmentVariable disable_gathered_native_reads{
                "LUISA_SIMD_DISABLE_GATHERED_NATIVE_TEXTURE_READS", "1"};
            check_float_image(
                "Fallback callback tail FLOAT4 packet mismatch");
        }

        Kernel2D byte4_image_kernel = [width](
                                          ImageFloat target) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto coordinate = dispatch_id().xy();
            auto x = (cast<float>(coordinate.x) - 1.0f) / 30.0f;
            auto y = cast<float>(coordinate.y) / 2.0f;
            target.write(
                coordinate,
                make_float4(
                    x, y, 0.5f / 255.0f,
                    127.5f / 255.0f));
        };
        auto byte4_image_shader = device.compile(byte4_image_kernel);
        auto check_byte4_image = [&](const char *failure_message) noexcept {
            auto image = device.create_image<float>(
                PixelStorage::BYTE4, image_size);
            luisa::vector<std::byte> output(
                image_size.x * image_size.y * 4u);
            stream << byte4_image_shader(image).dispatch(image_size)
                   << image.copy_to(luisa::span{output})
                   << synchronize();
            auto encode = [](float value) noexcept {
                auto rounded = std::round(value * 255.0f);
                return static_cast<uint8_t>(
                    std::clamp(rounded, 0.0f, 255.0f));
            };
            for (auto y = 0u; y < image_size.y; y++) {
                for (auto x = 0u; x < image_size.x; x++) {
                    auto index = (y * image_size.x + x) * 4u;
                    auto expected = std::array{
                        encode((static_cast<float>(x) - 1.0f) / 30.0f),
                        encode(static_cast<float>(y) / 2.0f),
                        encode(0.5f / 255.0f),
                        encode(127.5f / 255.0f),
                    };
                    for (auto component = 0u; component < 4u;
                         component++) {
                        expect(std::to_integer<uint8_t>(
                                   output[index + component]) ==
                               expected[component])
                            << failure_message;
                    }
                }
            }
        };
        check_byte4_image("Fallback direct BYTE4 packet mismatch");
        if (width >= 4u) {
            ScopedEnvironmentVariable disable_direct_byte4_packets{
                "LUISA_SIMD_DISABLE_DIRECT_BYTE4_TEXTURE_PACKETS", "1"};
            check_byte4_image("Fallback callback BYTE4 packet mismatch");
        }

        Kernel2D half4_write_kernel = [width](
                                          ImageFloat target,
                                          BufferFloat4 source) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto coordinate = dispatch_id().xy();
            auto index = coordinate.x + coordinate.y * 33u;
            target.write(coordinate, source.read(index));
        };
        Kernel2D half4_read_kernel = [width](
                                         ImageFloat source,
                                         BufferFloat4 output) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto coordinate = dispatch_id().xy();
            auto index = coordinate.x + coordinate.y * 33u;
            output.write(index, source.read(coordinate));
        };
        auto half4_write_shader = device.compile(half4_write_kernel);
        auto half4_read_shader = device.compile(half4_read_kernel);
        constexpr std::array half4_special_bits{
            0x00000000u,
            0x80000000u,
            0x7f800000u,
            0xff800000u,
            0x7fc00000u,
            0xffc00000u,
            0x7f800001u,
            0xff800001u,
            0x00000001u,
            0x80000001u,
            0x007fffffu,
            0x807fffffu,
            0x00800000u,
            0x80800000u,
            0x32ffffffu,
            0x33000000u,
            0x337fffffu,
            0x33800000u,
            0x33800001u,
            0x387fffffu,
            0x38800000u,
            0x38800001u,
            0x3f7fffffu,
            0x3f800000u,
            0x3f800fffu,
            0x3f801000u,
            0x3f801001u,
            0x477fdfffu,
            0x477fe000u,
            0x477fefffu,
            0x477ff000u,
            0x477ff001u,
            0x7f7fffffu,
            0xff7fffffu,
        };
        luisa::vector<float4> half4_input(
            image_size.x * image_size.y);
        for (auto i = size_t{0u}; i < half4_input.size() * 4u; i++) {
            auto bits = static_cast<uint32_t>(i) * 0x9e3779b9u +
                        0x7f4a7c15u;
            if (i < half4_special_bits.size()) {
                bits = half4_special_bits[i];
            }
            half4_input[i / 4u][i % 4u] = luisa::bit_cast<float>(bits);
        }
        auto check_half4_image = [&](const char *failure_message) noexcept {
            auto image = device.create_image<float>(
                PixelStorage::HALF4, image_size);
            auto input = device.create_buffer<float4>(half4_input.size());
            auto output = device.create_buffer<float4>(half4_input.size());
            luisa::vector<uint16_t> raw_output(half4_input.size() * 4u);
            luisa::vector<float4> read_output(half4_input.size());
            stream << input.copy_from(luisa::span{half4_input})
                   << half4_write_shader(image, input).dispatch(image_size)
                   << image.copy_to(luisa::span{raw_output})
                   << half4_read_shader(image, output).dispatch(image_size)
                   << output.copy_to(luisa::span{read_output})
                   << synchronize();
            for (auto i = size_t{0u}; i < half4_input.size() * 4u; i++) {
                auto expected_half = float_to_half_bits(
                    half4_input[i / 4u][i % 4u]);
                expect(raw_output[i] == expected_half)
                    << failure_message;
                auto expected_float = half_bits_to_float(expected_half);
                expect(luisa::bit_cast<uint32_t>(
                           read_output[i / 4u][i % 4u]) ==
                       luisa::bit_cast<uint32_t>(expected_float))
                    << failure_message;
            }
        };
        check_half4_image("Fallback direct HALF4 packet mismatch");
        if (width >= 4u) {
            ScopedEnvironmentVariable disable_direct_half4_packets{
                "LUISA_SIMD_DISABLE_DIRECT_HALF4_TEXTURE_PACKETS", "1"};
            check_half4_image("Fallback callback HALF4 packet mismatch");
        }

        auto uint_image = device.create_image<uint>(
            PixelStorage::INT4, image_size);
        luisa::vector<uint4> uint_image_input(image_size.x * image_size.y);
        luisa::vector<uint4> uint_image_output(uint_image_input.size());
        for (auto y = 0u; y < image_size.y; y++) {
            for (auto x = 0u; x < image_size.x; x++) {
                uint_image_input[y * image_size.x + x] = make_uint4(
                    x, y, x + y, x * 3u + y * 5u);
            }
        }
        Kernel2D uint_image_kernel = [width](ImageUInt target) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(static_cast<uint8_t>(width));
            auto coordinate = dispatch_id().xy();
            auto value = target.read(coordinate);
            target.write(
                coordinate,
                value + make_uint4(5u, 7u, 11u, 13u));
        };
        auto uint_image_shader = device.compile(uint_image_kernel);
        stream << uint_image.copy_from(luisa::span{uint_image_input})
               << uint_image_shader(uint_image).dispatch(image_size)
               << uint_image.copy_to(luisa::span{uint_image_output})
               << synchronize();
        for (auto i = size_t{0u}; i < uint_image_input.size(); i++) {
            expect(all(uint_image_output[i] ==
                       uint_image_input[i] +
                           make_uint4(5u, 7u, 11u, 13u)))
                << "Fallback contiguous INT4 packet mismatch";
        }

        auto check_int1_image = [&](const char *failure_message) noexcept {
            auto image = device.create_image<uint>(
                PixelStorage::INT1, image_size);
            luisa::vector<uint> image_input(image_size.x * image_size.y);
            luisa::vector<uint> image_output(image_input.size());
            for (auto i = size_t{0u}; i < image_input.size(); i++) {
                image_input[i] =
                    0x81234567u + static_cast<uint32_t>(i) * 0x01020305u;
            }
            stream << image.copy_from(luisa::span{image_input})
                   << uint_image_shader(image).dispatch(image_size)
                   << image.copy_to(luisa::span{image_output})
                   << synchronize();
            for (auto i = size_t{0u}; i < image_input.size(); i++) {
                expect(image_output[i] == image_input[i] + 5u)
                    << failure_message;
            }
        };
        check_int1_image("Fallback direct INT1 packet mismatch");
        if (width >= 4u) {
            ScopedEnvironmentVariable disable_direct_int1_packets{
                "LUISA_SIMD_DISABLE_DIRECT_INT1_TEXTURE_PACKETS", "1"};
            check_int1_image("Fallback callback INT1 packet mismatch");
        }

        // Indirect dispatch uses a backend-owned header/record ABI. Author
        // more records than the capacity to exercise masked out-of-range
        // lanes and an inactive packet tail at every supported width. A zero
        // block dimension deliberately invalidates record 2.
        constexpr auto indirect_capacity = 7u;
        auto indirect = device.create_indirect_dispatch_buffer(
            indirect_capacity);
        auto indirect_output = device.create_buffer<uint>(
            indirect_capacity);
        Kernel1D set_indirect_count = [](
                                          Var<IndirectDispatchBuffer> buffer) noexcept {
            set_block_size(32u, 1u, 1u);
            buffer.set_dispatch_count(indirect_capacity + 5u);
        };
        Kernel1D write_indirect_records = [](
                                              Var<IndirectDispatchBuffer> buffer) noexcept {
            set_block_size(32u, 1u, 1u);
            auto index = dispatch_x();
            auto block_size = ite(
                index == 2u,
                make_uint3(0u, 1u, 1u),
                make_uint3(8u, 1u, 1u));
            buffer.set_kernel(
                index, block_size,
                make_uint3(index + 1u, 1u, 1u), index);
        };
        Kernel1D consume_indirect = [](
                                        BufferUInt result) noexcept {
            set_block_size(32u, 1u, 1u);
            result.atomic(kernel_id()).fetch_add(dispatch_size().x);
        };
        auto set_indirect_count_shader = device.compile(
            set_indirect_count);
        auto write_indirect_records_shader = device.compile(
            write_indirect_records);
        auto consume_indirect_shader = device.compile(
            consume_indirect);
        luisa::vector<uint> indirect_host(
            indirect_capacity, 0u);
        stream << indirect_output.copy_from(
                      luisa::span{indirect_host})
               << set_indirect_count_shader(indirect).dispatch(width)
               << write_indirect_records_shader(indirect).dispatch(
                      indirect_capacity + 2u)
               << consume_indirect_shader(indirect_output).dispatch(indirect, 1u, 4u)
               << consume_indirect_shader(indirect_output).dispatch(indirect, 6u)
               << consume_indirect_shader(indirect_output).dispatch(indirect)
               << indirect_output.copy_to(
                      luisa::span{indirect_host})
               << synchronize();
        constexpr std::array indirect_expected{
            1u, 8u, 0u, 32u, 50u, 36u, 98u};
        for (auto i = 0u; i < indirect_capacity; i++) {
            expect(indirect_host[i] == indirect_expected[i])
                << "Fallback indirect dispatch mismatch";
        }

        // Batched direct dispatch shares kernel_id() semantics with indirect
        // records: each logical command receives its zero-based batch index.
        std::fill(
            indirect_host.begin(), indirect_host.end(), 0u);
        constexpr std::array direct_batches{
            make_uint3(1u, 1u, 1u),
            make_uint3(2u, 1u, 1u),
            make_uint3(3u, 1u, 1u)};
        stream << indirect_output.copy_from(
                      luisa::span{indirect_host})
               << consume_indirect_shader(indirect_output).dispatch(luisa::span{direct_batches})
               << indirect_output.copy_to(
                      luisa::span{indirect_host})
               << synchronize();
        constexpr std::array direct_expected{
            1u, 4u, 9u, 0u, 0u, 0u, 0u};
        for (auto i = 0u; i < indirect_capacity; i++) {
            expect(indirect_host[i] == direct_expected[i])
                << "Fallback batched dispatch kernel-id mismatch";
        }
    }
}
