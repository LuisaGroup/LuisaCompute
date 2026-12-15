// Test for the fallback CPU backend shader cache and fast-math environment.
// This test covers:
// - Object/metadata cache reuse across devices with dynamic uniforms
// - Fast-math (FTZ/DAZ) vs precise subnormal arithmetic across cold/warm cache hits
// - Worker-thread FP environment restoration under synchronous (D8) stream semantics
// - Single-worker and LUISA_SINGLE_THREADING=1 inline serial execution
// - Fail-closed handling of corrupt/stale cache entries and warp-width-keyed misses
// - Scalar/vector boolean equality, i1 assumptions, and vector spill alignment

#include "ut/ut.hpp"
#include "memory_binary_io.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include <luisa/core/binary_io.h>
#include <luisa/core/intrin.h>
#include <luisa/core/logging.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <luisa/backends/ext/fallback_config_ext.h>

using namespace boost::ut;
using namespace luisa;
using namespace luisa::compute;

namespace {

using luisa::test::MemoryBinaryIO;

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

[[nodiscard]] bool read_env_flag(const char *name) noexcept {
    auto *value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "1") == 0;
}

[[nodiscard]] auto make_ftz_kernel(bool probe, bool pin_width = true) noexcept {
    return Kernel1D{[probe, pin_width](BufferUInt4 input, BufferUInt2 output) noexcept {
        set_block_size(32u);
        if (pin_width) {
            set_warp_size(4u);
        }
        if (probe) {
            $if (thread_x() == 0u) { device_log("fallback-ftz-probe"); };
        }
        auto operands = input.read(dispatch_x() % 8u);
        auto value = operands.x.as<float>();
        auto factor = operands.y.as<float>();
        auto addend = operands.z.as<float>();
        output.write(dispatch_x(), make_uint2((value * factor).as<uint>(), (value + addend).as<uint>()));
    }};
}

void test_fallback_fast_math_environment(const char *program_path) {
    const auto original = TestFloatingPointState::read();
    struct Restore {
        TestFloatingPointState state;
        ~Restore() noexcept { state.apply(); }
    } restore{original};
    const auto ieee = original.ieee();
    ieee.apply();
    MemoryBinaryIO binary_io;
    Context context{program_path};
    DeviceConfig config{.binary_io = &binary_io};
    // Explicit worker_count=4 keeps exercising real worker threads even when
    // CTest sets LUISA_SINGLE_THREADING=1 (explicit API config wins per D7/§7.2).
    config.extension = luisa::make_unique<FallbackDeviceConfigExt>(
        /*warp_width=*/4u, /*worker_count=*/4u);
    auto device = context.create_device("fallback", &config);
    expect(TestFloatingPointState::read().mode() == ieee.mode())
        << "creating a Fallback device must not change caller FP control state";
    expect(device.compute_warp_size() == 4u);
    auto stream = device.create_stream();
    struct Case {
        uint4 input;
        uint2 precise;
        uint2 fast;
    };
    const std::array cases{
        Case{make_uint4(0x00000001u, 0x40000000u, 0x00000001u, 0u), make_uint2(2u, 2u), make_uint2(0u)},
        Case{make_uint4(0x80000001u, 0x40000000u, 0x80000001u, 0u), make_uint2(0x80000002u), make_uint2(0u)},
        Case{make_uint4(0x00800000u, 0x3f000000u, 0x80800000u, 0u), make_uint2(0x00400000u, 0u), make_uint2(0u)},
        Case{make_uint4(0x80800000u, 0x3f000000u, 0x00800000u, 0u), make_uint2(0x80400000u, 0u), make_uint2(0u)},
        Case{make_uint4(0x00800001u, 0x3f800000u, 0x80800000u, 0u), make_uint2(0x00800001u, 1u), make_uint2(0x00800001u, 0u)},
        Case{make_uint4(0x80800001u, 0x3f800000u, 0x00800000u, 0u), make_uint2(0x80800001u, 0x80000001u), make_uint2(0x80800001u, 0u)},
        Case{make_uint4(0x007fffffu, 0x40000000u, 0x00000001u, 0u), make_uint2(0x00fffffeu, 0x00800000u), make_uint2(0u)},
        Case{make_uint4(0x807fffffu, 0x40000000u, 0x80000001u, 0u), make_uint2(0x80fffffeu, 0x80800000u), make_uint2(0u)}};
    constexpr auto block_count = 64u;
    constexpr auto count = block_count * 32u;
    auto input = device.create_buffer<uint4>(cases.size());
    auto output = device.create_buffer<uint2>(count);
    auto probe_output = device.create_buffer<uint2>(count);
    luisa::vector<uint4> host_input;
    for (auto &&item : cases) { host_input.emplace_back(item.input); }
    luisa::vector<uint2> observed(count);
    luisa::vector<uint2> probe_observed(count);
    stream << input.copy_from(luisa::span{host_input}) << synchronize();

    // Fallback intentionally excludes printing kernels from its object cache.
    // Validate warm cache reuse and host log callbacks with separate variants.
    auto kernel = make_ftz_kernel(false);
    auto probe_kernel = make_ftz_kernel(true);
    auto precise = device.compile(kernel, {.enable_cache = true, .enable_fast_math = false});
    auto cold_fast = device.compile(kernel, {.enable_cache = true, .enable_fast_math = true});
    expect(binary_io.cache_write_count == 4u) << "precise and fast cold objects must have separate cache entries";
    auto reads = binary_io.cache_read_count;
    auto writes = binary_io.cache_write_count;
    auto warm_fast = device.compile(kernel, {.enable_cache = true, .enable_fast_math = true});
    expect(binary_io.cache_read_count == reads + 2u && binary_io.cache_write_count == writes)
        << "fast FTZ object must be loaded from the existing object and metadata";
    reads = binary_io.cache_read_count;
    auto warm_precise = device.compile(kernel, {.enable_cache = true, .enable_fast_math = false});
    expect(binary_io.cache_read_count == reads + 2u && binary_io.cache_write_count == writes)
        << "precise object must retain its own warm-cache entry";
    auto probe_precise = device.compile(probe_kernel, {.enable_cache = false, .enable_fast_math = false});
    auto probe_fast = device.compile(probe_kernel, {.enable_cache = false, .enable_fast_math = true});

    std::mutex mutex;
    luisa::vector<std::thread::id> worker_threads;
    luisa::vector<uint64_t> worker_modes;
    bool valid_messages = true;
    stream.set_log_callback([&](luisa::string_view message) noexcept {
        auto mode = TestFloatingPointState::read().mode();
        auto thread = std::this_thread::get_id();
        std::scoped_lock lock{mutex};
        valid_messages &= message == "fallback-ftz-probe";
        worker_threads.emplace_back(thread);
        worker_modes.emplace_back(mode);
    });

    const auto submitter = std::this_thread::get_id();
    // LUISA_SINGLE_THREADING=1 forces even a multi-worker pool to run inline
    // on the caller, so callbacks observe the caller's alternating FP mode.
    const auto force_inline = read_env_flag("LUISA_SINGLE_THREADING");
    for (auto phase = 0u; phase < 5u; phase++) {
        const auto fast_math = phase == 1u || phase == 3u;
        auto &shader = phase == 1u ? cold_fast : phase == 2u ? warm_precise :
                                             phase == 3u     ? warm_fast :
                                                               precise;
        worker_threads.clear();
        worker_modes.clear();
        valid_messages = true;
        std::fill(observed.begin(), observed.end(), make_uint2(~0u));
        std::fill(probe_observed.begin(), probe_observed.end(), make_uint2(~0u));
        // The first precise dispatch initializes the pool with IEEE state.
        // Later submissions deliberately use a different caller environment.
        auto caller_state = phase % 2u == 0u ? ieee : ieee.flush();
        caller_state.apply();
        auto submitter_mode = ~uint64_t{0u};
        auto submitter_callback_thread = std::thread::id{};
        stream << output.copy_from(luisa::span{observed})
               << (fast_math ? probe_fast : probe_precise)(input, probe_output).dispatch(count)
               << probe_output.copy_to(luisa::span{probe_observed})
               << shader(input, output).dispatch(count)
               << output.copy_to(luisa::span{observed})
               << [&]() noexcept {
                      submitter_mode = TestFloatingPointState::read().mode();
                      submitter_callback_thread = std::this_thread::get_id();
                  }
               << synchronize();
        // D8: the CPU stream is synchronous; completion callbacks run inline on
        // the submitter with the caller's FP mode preserved, while shader workers
        // run inside ScopedCPUFloatingPointEnvironment and restore their saved mode.
        expect(TestFloatingPointState::read().mode() == caller_state.mode())
            << "Fallback synchronous submission changed the caller's FP mode";
        expect(submitter_callback_thread == submitter && submitter_mode == caller_state.mode())
            << "synchronous completion callback must run on the submitter with its FP mode intact";
        expect(valid_messages && worker_modes.size() == block_count)
            << "every Fallback block must emit one host callback";
        const auto expected_callback_mode = force_inline ? caller_state.mode() : ieee.mode();
        expect(std::all_of(worker_modes.begin(), worker_modes.end(), [&](auto mode) { return mode == expected_callback_mode; }))
            << "shader log callback must observe the execution thread's saved FP mode";
        if (!force_inline) {
            expect(std::any_of(worker_threads.begin(), worker_threads.end(), [&](auto thread) { return thread != submitter; }))
                << "a 64-block dispatch on a 4-worker pool must execute on pool workers";
        }
        bool correct = true;
        for (auto row = 0u; row < count; row++) {
            auto expected = fast_math ? cases[row % 8u].fast : cases[row % 8u].precise;
            for (auto component = 0u; component < 2u; component++) {
                auto actual = observed[row][component];
                correct &= fast_math && expected[component] == 0u ? (actual & 0x7fffffffu) == 0u : actual == expected[component];
                auto probe_actual = probe_observed[row][component];
                correct &= fast_math && expected[component] == 0u ? (probe_actual & 0x7fffffffu) == 0u : probe_actual == expected[component];
            }
        }
        expect(correct) << "Fallback cold/warm fast FTZ or later precise result differs phase=" << phase;
    }

    // A 1-worker pool executes inline on the calling thread. When
    // LUISA_SINGLE_THREADING=1 is set, the default device configuration must
    // also collapse to a single inline worker (verified by _1 CTest entry).
    const auto run_serial_probe = [&](Device &serial_device, auto &probe_shader, luisa::string_view label) noexcept {
        auto serial_stream = serial_device.create_stream();
        auto serial_out = serial_device.create_buffer<uint2>(count);
        std::mutex serial_mutex;
        luisa::vector<std::thread::id> serial_threads;
        serial_stream.set_log_callback([&](luisa::string_view message) noexcept {
            std::scoped_lock lock{serial_mutex};
            valid_messages &= message == "fallback-ftz-probe";
            serial_threads.emplace_back(std::this_thread::get_id());
        });
        valid_messages = true;
        ieee.apply();
        serial_stream << probe_shader(input, serial_out).dispatch(count) << synchronize();
        expect(valid_messages && serial_threads.size() == block_count)
            << label << " must emit one probe per block";
        expect(std::all_of(serial_threads.begin(), serial_threads.end(), [&](auto thread) { return thread == submitter; }))
            << label << " must execute inline on the submitter thread";
    };
    {
        DeviceConfig single_config{.binary_io = &binary_io};
        single_config.extension = luisa::make_unique<FallbackDeviceConfigExt>(
            /*warp_width=*/4u, /*worker_count=*/1u);
        auto single_device = context.create_device("fallback", &single_config);
        run_serial_probe(single_device, probe_precise, "single-worker fallback device");
    }
    if (read_env_flag("LUISA_SINGLE_THREADING")) {
        DeviceConfig default_config{.binary_io = &binary_io};
        auto single_device = context.create_device("fallback", &default_config);
        // The default device runs at the platform width (8 on x86-64), so use
        // an unpinned kernel that adopts the device width.
        auto unpinned_probe = single_device.compile(
            make_ftz_kernel(true, false), {.enable_cache = false, .enable_fast_math = true});
        run_serial_probe(single_device, unpinned_probe, "LUISA_SINGLE_THREADING=1 fallback device");
    }
}

// BinaryIO wrapper with mutable entries so tests can inject stale or corrupt
// cache blobs without touching the filesystem.
class MutableMemoryBinaryIO final : public BinaryIO {
public:
    mutable std::unordered_map<std::string, luisa::vector<std::byte>> entries;
    mutable size_t reads{};
    mutable size_t writes{};

    void clear_shader_cache() const noexcept override { entries.clear(); }
    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_shader_bytecode(luisa::string_view) const noexcept override { return nullptr; }
    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_shader_cache(luisa::string_view name) const noexcept override {
        reads++;
        auto it = entries.find(std::string{name});
        if (it == entries.end()) { return nullptr; }
        return luisa::make_unique<luisa::test::MemoryBinaryStream>(
            luisa::span<const std::byte>{it->second.data(), it->second.size()});
    }
    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_internal_shader(luisa::string_view) const noexcept override { return nullptr; }
    luisa::filesystem::path write_shader_bytecode(luisa::string_view, luisa::span<const std::byte>) const noexcept override { return {}; }
    luisa::filesystem::path write_shader_cache(luisa::string_view name, luisa::span<const std::byte> data) const noexcept override {
        writes++;
        entries[std::string{name}] = {data.begin(), data.end()};
        return {};
    }
    luisa::filesystem::path write_internal_shader(luisa::string_view, luisa::span<const std::byte>) const noexcept override { return {}; }
};

[[nodiscard]] int run_cached_kernel_at_width(
    const char *program_path, const BinaryIO *binary_io,
    uint32_t width, int value) noexcept {
    Context context{program_path};
    DeviceConfig config{.binary_io = binary_io};
    config.extension = luisa::make_unique<FallbackDeviceConfigExt>(width, 2u);
    auto device = context.create_device("fallback", &config);
    auto output = device.create_buffer<int>(1u);
    Kernel1D kernel = [](BufferVar<int> result, Int parameter) noexcept {
        result->write(0u, parameter * 3 + 1);
    };
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = true});
    auto stream = device.create_stream();
    auto result = 0;
    stream << shader(output, value).dispatch(1u)
           << output.copy_to(luisa::span{&result, 1})
           << synchronize();
    return result;
}

void test_fallback_cache_validation(const char *program_path) {
    "fallback shader cache recompiles corrupt and stale entries"_test = [&] {
        for (auto corruption : {0u, 1u, 2u, 3u}) {
            MutableMemoryBinaryIO io;
            expect(run_cached_kernel_at_width(program_path, &io, 4u, 7) == 22);
            expect(io.writes == 2u);
            expect(io.entries.size() == 2u);
            for (auto &[name, bytes] : io.entries) {
                if (corruption == 0u && name.ends_with(".meta")) {
                    bytes.clear();
                    for (char c : std::string_view{"garbage"}) {
                        bytes.push_back(static_cast<std::byte>(c));
                    }
                } else if (corruption == 1u && name.ends_with(".meta")) {
                    // Valid key line, but truncated/invalid info fields.
                    auto nl = std::find(bytes.begin(), bytes.end(), std::byte{'\n'});
                    LUISA_ASSERT(nl != bytes.end(), "cache metadata must contain a key line");
                    bytes.resize(static_cast<size_t>(nl - bytes.begin()) + 1u);
                    constexpr auto tail = std::string_view{"0|oops|1|2|3|"};
                    for (char c : tail) { bytes.push_back(static_cast<std::byte>(c)); }
                } else if (corruption == 2u && name.ends_with(".obj")) {
                    // Valid metadata key, garbage object bytes.
                    std::fill(bytes.begin(), bytes.end(), std::byte{0xde});
                } else if (corruption == 3u && name.ends_with(".meta")) {
                    // Legacy ABI tag on the first line must miss cleanly.
                    bytes[0] = static_cast<std::byte>(
                        std::to_integer<uint8_t>(bytes[0]) ^ 0x01u);
                }
            }
            io.reads = 0u;
            io.writes = 0u;
            expect(run_cached_kernel_at_width(program_path, &io, 4u, 11) == 34)
                << "corruption mode " << corruption << " must still execute correctly";
            expect(io.writes == 2u)
                << "corruption mode " << corruption << " must recompile and rewrite both cache files";
        }
    };

    "fallback shader cache keys entries by warp width"_test = [&] {
        MutableMemoryBinaryIO io;
        expect(run_cached_kernel_at_width(program_path, &io, 4u, 5) == 16);
        expect(io.writes == 2u);
        expect(run_cached_kernel_at_width(program_path, &io, 8u, 5) == 16);
        expect(io.writes == 4u) << "W8 must not reuse a W4 cache entry";
        expect(run_cached_kernel_at_width(program_path, &io, 4u, 9) == 28);
        expect(io.writes == 4u) << "W4 warm hit must not rewrite";
    };
}

[[nodiscard]] int run_cached_kernel(
    const char *program_path, const BinaryIO *binary_io,
    int value, bool enable_cache) noexcept {
    Context context{program_path};
    DeviceConfig config{.binary_io = binary_io};
    auto device = context.create_device("fallback", &config);
    auto output = device.create_buffer<int>(1u);
    Kernel1D kernel = [](
                          BufferVar<int> result,
                          Int parameter) noexcept {
        result->write(0u, parameter * 3 + 1);
    };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = enable_cache});
    auto stream = device.create_stream();
    auto result = 0;
    stream << shader(output, value).dispatch(1u)
           << output.copy_to(luisa::span{&result, 1})
           << synchronize();
    return result;
}

[[nodiscard]] std::array<uint4, 4u>
run_boolean_comparison_kernel(const char *program_path) noexcept {
    Context context{program_path};
    auto device = context.create_device("fallback");
    auto output = device.create_buffer<uint4>(4u);
    Kernel1D kernel = [](BufferUInt4 result) noexcept {
        const auto index = dispatch_x();
        const auto lhs = (index & 1u) != 0u;
        const auto rhs = index >= 2u;
        const auto scalar_equal = lhs == rhs;
        const auto scalar_not_equal = lhs != rhs;
        const auto vector_equal =
            make_bool2(lhs, !lhs) == make_bool2(rhs, !rhs);
        const auto vector_not_equal =
            make_bool2(lhs, !lhs) != make_bool2(rhs, !rhs);
        const auto pack = [](Bool2 value) noexcept {
            return select(0u, 1u, value.x) |
                   (select(0u, 1u, value.y) << 1u);
        };
        result->write(index,
                      make_uint4(select(0u, 1u, scalar_equal),
                                 select(0u, 1u, scalar_not_equal),
                                 pack(vector_equal),
                                 pack(vector_not_equal)));
    };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    auto stream = device.create_stream();
    std::array<uint4, 4u> result{};
    stream << shader(output).dispatch(4u)
           << output.copy_to(luisa::span{result})
           << synchronize();
    return result;
}

[[nodiscard]] std::array<uint, 4u>
run_assume_kernel(const char *program_path) noexcept {
    Context context{program_path};
    auto device = context.create_device("fallback");
    auto output = device.create_buffer<uint>(4u);
    Kernel1D kernel = [](BufferUInt result) noexcept {
        const auto index = dispatch_x();
        assume(index < 4u);
        result->write(index, index + 1u);
    };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    auto stream = device.create_stream();
    std::array<uint, 4u> result{};
    stream << shader(output).dispatch(4u)
           << output.copy_to(luisa::span{result})
           << synchronize();
    return result;
}

[[nodiscard]] std::array<float4, 4u>
run_minimal_codegen_vector_kernel(const char *program_path) noexcept {
    constexpr auto lane_count = 1024u;
    Context context{program_path};
    auto device = context.create_device("fallback");
    auto input = device.create_buffer<float>(4u * lane_count);
    auto output = device.create_buffer<float4>(4u);
    Kernel1D kernel = [](BufferFloat values, BufferFloat4 result) noexcept {
        // Keep scalar SSA values live until they are assembled into vectors.
        // This is the reduced form of the large material-dispatch kernel that
        // exposed FastISel folding four-byte-aligned spills into aligned
        // vector loads; the 1024-lane live set still exercises aligned spill
        // slots under the packet LLVM optimization pipeline.
        constexpr auto kernel_lane_count = 1024u;
        const auto index = dispatch_x();
        luisa::vector<Float> lanes;
        lanes.reserve(kernel_lane_count);
        for (auto lane = 0u; lane < kernel_lane_count; ++lane) {
            lanes.emplace_back(values.read(index * kernel_lane_count + lane));
        }
        Float4 sum = make_float4(0.0f);
        for (auto group = 0u; group < kernel_lane_count / 4u; ++group) {
            const auto lane = group * 4u;
            sum += make_float4(lanes[lane], lanes[lane + 1u],
                               lanes[lane + 2u], lanes[lane + 3u]);
        }
        result->write(index, sum);
    };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    auto stream = device.create_stream();
    std::array<float, 4u * lane_count> values{};
    for (auto index = 0u; index < 4u; ++index) {
        for (auto lane = 0u; lane < lane_count; ++lane) {
            values[index * lane_count + lane] =
                static_cast<float>(index * 1000u + lane);
        }
    }
    std::array<float4, 4u> result{};
    stream << input.copy_from(luisa::span{values})
           << shader(input, output).dispatch(4u)
           << output.copy_to(luisa::span{result})
           << synchronize();
    return result;
}

}// namespace

int main(int argc, char *argv[]) {
    auto program_path =
        argc > 0 && argv != nullptr ? argv[0] : "";
    if (argc == 2 && std::strcmp(argv[1], "--ftz-only") == 0) {
        test_fallback_fast_math_environment(program_path);
        return 0;
    }
    MemoryBinaryIO binary_io;

    "fallback object cache reuses code across devices and keeps uniforms dynamic"_test =
        [&] {
            auto cold_result = run_cached_kernel(
                program_path, &binary_io, 7, true);
            expect(cold_result == 22);
            expect(binary_io.cache_write_count == 2u);
            auto cold_read_count = binary_io.cache_read_count;
            auto cold_write_count = binary_io.cache_write_count;

            auto hot_result = run_cached_kernel(
                program_path, &binary_io, 11, true);
            expect(hot_result == 34);
            expect(
                binary_io.cache_read_count ==
                cold_read_count + 2u);
            expect(
                binary_io.cache_write_count ==
                cold_write_count);

            auto reads_before_disabled =
                binary_io.cache_read_count;
            auto writes_before_disabled =
                binary_io.cache_write_count;
            auto uncached_result = run_cached_kernel(
                program_path, &binary_io, 13, false);
            expect(uncached_result == 40);
            expect(
                binary_io.cache_read_count ==
                reads_before_disabled);
            expect(
                binary_io.cache_write_count ==
                writes_before_disabled);
        };

    test_fallback_cache_validation(program_path);

    "fallback lowers scalar and vector boolean equality"_test = [&] {
        const auto actual = run_boolean_comparison_kernel(program_path);
        constexpr std::array expected{
            make_uint4(1u, 0u, 3u, 0u),
            make_uint4(0u, 1u, 0u, 3u),
            make_uint4(0u, 1u, 0u, 3u),
            make_uint4(1u, 0u, 3u, 0u)};
        expect(std::memcmp(actual.data(), expected.data(), sizeof(expected)) == 0);
    };

    "fallback lowers scalar boolean assumptions to LLVM i1"_test = [&] {
        const auto actual = run_assume_kernel(program_path);
        constexpr std::array expected{1u, 2u, 3u, 4u};
        expect(actual == expected);
    };

    "fallback minimal codegen preserves vector spill alignment"_test = [&] {
        const auto actual = run_minimal_codegen_vector_kernel(program_path);
        constexpr std::array expected{
            make_float4(130560.0f, 130816.0f, 131072.0f, 131328.0f),
            make_float4(386560.0f, 386816.0f, 387072.0f, 387328.0f),
            make_float4(642560.0f, 642816.0f, 643072.0f, 643328.0f),
            make_float4(898560.0f, 898816.0f, 899072.0f, 899328.0f)};
        expect(std::memcmp(actual.data(), expected.data(), sizeof(expected)) == 0);
    };
}
