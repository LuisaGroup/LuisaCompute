// Real-GPU runtime test for the native DirectX XIR -> DXIL codegen path (M1c).
//
// Everything below runs against a real `dx` device:
//
//  1  JIT readback of `out[i] = float(i) * scale + bias` for dispatch sizes
//     1 / 17 / 64 / 257 / 1000, which exercises a smaller-than-block dispatch, an
//     exact single block, several blocks, a non-multiple tail (the bounds guard)
//     and a large grid;
//  2  vector buffers and vector uniforms (`float4`, `uint3`, `int2`);
//  3  `$if`/`$else` control flow through the raw-CFG normalizer, plus nested
// loops with break/continue, a runtime `switch` and outlined value/reference
// callables (M2a);
//  4  cache hit: the same kernel compiled twice with `enable_cache = true` must run
//     and match, and the second compile must reuse the artifact;
//  5  native AOT: `ShaderOption{.compile_only = true}` writes a v8 `XIR_DXIL`
//     artifact, and `device.load_shader()` instantiates it into a fresh buffer that
//     executes with the exact same values;
//  6  `RasterExt` round-trips two native DXIL programs, `TexCompressExt` is present
//     with native BC6H/BC7 encoder kernels, and HLSL-only `NativeShaderExt` is absent;
//  7  `ShaderOption::native_include` fails closed in a child process (verified by
//     exit status, because the rejection is a `LUISA_ERROR` abort);
//  8  the process never loads `dxcompiler.dll`/`dxil.dll`.
//
// The artifact for case 5 lives in a unique scratch directory created by the test
// and removed again, so nothing is left in the shared shader cache.
// `test_device.h` mentions `boost::ut::detail::cfg` in one helper, so the framework
// header must be visible even though this test does not use its runner.
#include "ut/ut.hpp"
#include "test_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <luisa/backends/ext/accel_archive_ext_interface.h>
#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/dsl/raster/raster_kernel.h>
#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/core/binary_io.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/dispatch_indirect.h>
#include <luisa/dsl/rtx/accel.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/runtime/rtx/aabb.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>
#include <luisa/runtime/rtx/procedural_primitive.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/runtime/stream.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace luisa;
using namespace luisa::compute;

// ---------------------------------------------------------------------------
// M2b layout fixtures
//
// These structures are shared by the host and the shader, so `sizeof`/`offsetof`
// on the host is the exact ABI the shader must reproduce: a nested structure, a
// padded `float3` (16-byte aligned), a `float3x3` (three padded columns) and a
// 16-bit `half`.
// ---------------------------------------------------------------------------
struct M2bInner {
    float3 normal;
    float weight;
};
LUISA_STRUCT(M2bInner, normal, weight) {};

struct M2bOuter {
    half tiny;
    float3 direction;
    M2bInner inner;
    float3x3 basis;
};
LUISA_STRUCT(M2bOuter, tiny, direction, inner, basis) {};

/// M4a printer fixtures: a structure with an over-aligned matrix member (padding
/// before a matrix is exactly the case a device-side packer gets wrong), a nested
/// matrix array, and the 240-byte payload the 1 MiB capacity clamp needs.
struct M4aPrinterStruct {
    float lead;
    float3x3 matrix;
    float2 tail;
};
LUISA_STRUCT(M4aPrinterStruct, lead, matrix, tail) {};

struct M4aPrinterMatrices {
    float2x2 m[2];
    float2 tail;
};
LUISA_STRUCT(M4aPrinterMatrices, m, tail) {};

struct M4aPrinterPayload {
    float4 values[15];
};
LUISA_STRUCT(M4aPrinterPayload, values) {};

namespace {

// ---------------------------------------------------------------------------
// Minimal check harness
//
// This test drives real D3D12 devices. Both this tree's Boost.UT runner and the
// device teardown are order-sensitive at static-destruction time, so every check
// runs directly from `main` instead of from a registered test case. `check` keeps
// the familiar `check(cond) << "message"` form and prints the message on failure.
// ---------------------------------------------------------------------------
size_t g_assertions = 0u;
size_t g_failures = 0u;

[[nodiscard]] inline luisa::string describe(char const *value) { return luisa::string{value}; }
[[nodiscard]] inline luisa::string describe(luisa::string const &value) { return value; }
// `luisa::string_view` and `std::string_view` are the same type in this build, so
// one overload covers both.
[[nodiscard]] inline luisa::string describe(luisa::string_view value) { return luisa::string{value}; }
template<typename T>
    requires(std::is_arithmetic_v<T>)
[[nodiscard]] inline luisa::string describe(T value) { return luisa::format("{}", value); }

struct CheckResult {
    bool ok;
    bool reported{false};
    luisa::string text;

    explicit CheckResult(bool value) noexcept : ok{value} {
        ++g_assertions;
        if (!ok) { ++g_failures; }
    }
    CheckResult(CheckResult &&other) noexcept
        : ok{other.ok}, reported{other.reported}, text{std::move(other.text)} {
        other.reported = true;
    }
    CheckResult(CheckResult const &) = delete;
    CheckResult &operator=(CheckResult const &) = delete;

    template<typename T>
    CheckResult &operator<<(T const &value) {
        if (text.empty()) { text = describe(value); }
        return *this;
    }
    ~CheckResult() noexcept { flush(); }
    void flush() noexcept {
        if (reported) { return; }
        reported = true;
        if (!ok) {
            std::fprintf(stderr, "  [FAIL] %s\n",
                         text.empty() ? "<no message>" : text.c_str());
            std::fflush(stderr);
        }
    }
};

[[nodiscard]] inline CheckResult check(bool condition) noexcept { return CheckResult{condition}; }


// ---------------------------------------------------------------------------
// Child-process marker: compiling with `native_include` must abort.
//
// `LUISA_ERROR` logs and aborts instead of throwing (the project is built without
// exceptions), so the only way to observe the rejection is the child's exit status.
// ---------------------------------------------------------------------------
constexpr std::string_view k_native_include_probe = "--child-native-include";

[[nodiscard]] int run_native_include_probe(int argc, char *argv[]) noexcept {
#ifdef _WIN32
    // Suppress Windows Error Reporting and the MSVC Debug CRT abort dialog so
    // the expected `std::abort()` terminates the child process immediately.
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    _set_abort_behavior(0u, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
    auto device_context = luisa::test::create_device(argc, argv);
    auto &device = device_context.device;
    Kernel1D kernel = [](BufferFloat output) noexcept {
        output.write(dispatch_x(), 1.0f);
    };
    // Reaching this point means the option was accepted; the abort inside
    // `create_shader` is what a pass expects.
    auto shader = device.compile(kernel, ShaderOption{
                                            .enable_cache = false,
                                            .compile_only = false,
                                            .name = luisa::string{"m1c_native_include_probe"},
                                            .native_include = luisa::string{"// hlsl that must never be compiled"}});
    static_cast<void>(shader);
    LUISA_WARNING("The native_include probe returned: the option was accepted.");
    return 3;
}

// ---------------------------------------------------------------------------
// Scratch BinaryIO
//
// A v8 artifact is a file, so the test needs a writable `BinaryIO` whose location
// it controls. Bytecode goes to a scratch directory the test removes afterwards;
// PSO cache blobs stay in memory (they are device/driver specific and irrelevant
// here), which keeps the test independent of the shared shader cache.
// ---------------------------------------------------------------------------
class MemoryStream final : public BinaryStream {
private:
    luisa::vector<std::byte> _data;
    size_t _position{0u};

public:
    explicit MemoryStream(luisa::span<std::byte const> data) noexcept
        : _data{data.begin(), data.end()} {}
    [[nodiscard]] size_t length() const noexcept override { return _data.size(); }
    [[nodiscard]] size_t pos() const noexcept override { return _position; }
    void read(luisa::span<std::byte> dst) noexcept override {
        if (_position > _data.size() || dst.size() > _data.size() - _position) {
            std::memset(dst.data(), 0, dst.size());
            _position = _data.size();
            return;
        }
        std::memcpy(dst.data(), _data.data() + _position, dst.size());
        _position += dst.size();
    }
};

class ScratchBinaryIO final : public BinaryIO {
private:
    std::filesystem::path _dir;
    mutable std::mutex _mutex;
    mutable std::unordered_map<std::string, std::vector<std::byte>> _cache;

    [[nodiscard]] std::filesystem::path path_of(luisa::string_view name) const {
        return _dir / std::filesystem::path{std::string{name}};
    }

    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_file(luisa::string_view name) const {
        std::error_code error;
        auto path = path_of(name);
        if (!std::filesystem::is_regular_file(path, error)) { return nullptr; }
        auto size = std::filesystem::file_size(path, error);
        if (error || size == 0u) { return nullptr; }
        luisa::vector<std::byte> bytes;
        bytes.resize(size);
        auto *file = std::fopen(path.string().c_str(), "rb");
        if (file == nullptr) { return nullptr; }
        auto read = std::fread(bytes.data(), 1u, size, file);
        std::fclose(file);
        if (read != size) { return nullptr; }
        return luisa::make_unique<MemoryStream>(
            luisa::span<std::byte const>{bytes.data(), bytes.size()});
    }

public:
    explicit ScratchBinaryIO(std::filesystem::path dir) : _dir{std::move(dir)} {
        std::error_code error;
        std::filesystem::create_directories(_dir, error);
    }
    void clear_shader_cache() const noexcept override {
        std::lock_guard lock{_mutex};
        _cache.clear();
    }
    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_shader_bytecode(
        luisa::string_view name) const noexcept override {
        return read_file(name);
    }
    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_shader_cache(
        luisa::string_view name) const noexcept override {
        std::lock_guard lock{_mutex};
        auto iter = _cache.find(std::string{name});
        if (iter == _cache.end()) { return nullptr; }
        auto &&bytes = iter->second;
        return luisa::make_unique<MemoryStream>(
            luisa::span<std::byte const>{bytes.data(), bytes.size()});
    }
    [[nodiscard]] luisa::unique_ptr<BinaryStream> read_internal_shader(
        luisa::string_view) const noexcept override { return nullptr; }
    luisa::filesystem::path write_shader_bytecode(
        luisa::string_view name, luisa::span<std::byte const> data) const noexcept override {
        auto path = path_of(name);
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);
        auto *file = std::fopen(path.string().c_str(), "wb");
        if (file == nullptr) {
            LUISA_ERROR("cannot open '{}' for writing", path.string());
        }
        auto written = std::fwrite(data.data(), 1u, data.size(), file);
        std::fclose(file);
        if (written != data.size()) {
            LUISA_ERROR("short write to '{}'", path.string());
        }
        return path;
    }
    luisa::filesystem::path write_shader_cache(
        luisa::string_view name, luisa::span<std::byte const> data) const noexcept override {
        std::lock_guard lock{_mutex};
        _cache[std::string{name}] = std::vector<std::byte>{data.begin(), data.end()};
        return {};
    }
    luisa::filesystem::path write_internal_shader(
        luisa::string_view, luisa::span<std::byte const>) const noexcept override {
        return {};
    }
    [[nodiscard]] luisa::filesystem::path const &directory() const noexcept { return _dir; }
};

/// Captures the messages a stream pushes through its log callback: that is how the
/// native printer reports both `device_log` records and debug diagnostics.
struct LogCapture {
    // `mutable`: the query helpers below are `const`.
    mutable std::mutex mutex;
    luisa::vector<luisa::string> messages;

    void operator()(luisa::string_view message) noexcept {
        std::scoped_lock lock{mutex};
        messages.emplace_back(message);
    }
    void clear() noexcept {
        std::scoped_lock lock{mutex};
        messages.clear();
    }
    [[nodiscard]] size_t size() const noexcept {
        std::scoped_lock lock{mutex};
        return messages.size();
    }
    /// Number of messages starting with `prefix` (printer records only, so unrelated
    /// backend log lines never disturb a count).
    [[nodiscard]] size_t count_prefix(luisa::string_view prefix) const noexcept {
        std::scoped_lock lock{mutex};
        auto count = size_t{0u};
        for (auto const &message : messages) {
            if (luisa::string_view{message}.starts_with(prefix)) { ++count; }
        }
        return count;
    }
    [[nodiscard]] bool contains(luisa::string_view needle) const noexcept {
        std::scoped_lock lock{mutex};
        for (auto const &message : messages) {
            if (message.find(needle) != luisa::string::npos) { return true; }
        }
        return false;
    }
    /// True when one message starts with `prefix` and equals `expected` (an empty
    /// `expected` accepts any message with that prefix).
    [[nodiscard]] bool contains_prefix(luisa::string_view prefix,
                                       luisa::string_view expected) const noexcept {
        std::scoped_lock lock{mutex};
        for (auto const &message : messages) {
            luisa::string_view text{message};
            if (!text.starts_with(prefix)) { continue; }
            if (expected.empty() || text == expected) { return true; }
        }
        return false;
    }
};

/// A unique scratch directory that is removed when the test case ends.
struct ScratchDirectory {
    std::filesystem::path path;

    ScratchDirectory() {
        auto unique = luisa::format("luisa_dx_xir_{:x}",
                                    reinterpret_cast<uintptr_t>(this) ^
                                        static_cast<uintptr_t>(std::rand()));
        path = std::filesystem::current_path() / std::filesystem::path{unique};
        std::error_code error;
        std::filesystem::create_directories(path, error);
    }
    ~ScratchDirectory() noexcept {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
    ScratchDirectory(ScratchDirectory const &) = delete;
    ScratchDirectory &operator=(ScratchDirectory const &) = delete;
};

/// Executable path captured in `main`, so the Boost.UT cases (which run after
/// `main` returns, at static destruction) never touch `argv` again.
///
/// A plain `char` array on purpose: this suite executes during static destruction,
/// so it must not depend on the lifetime of any object with a destructor (a
/// `std::string` here may already have been destroyed by the time a case runs).
char g_executable[4096]{};

/// Creates the `dx` device. `Context` resolves the backend plugin next to this
/// executable, so the path captured above is what a re-executed child needs too.
[[nodiscard]] luisa::test::DeviceContext *create_dx_device(
    DeviceConfig const *config = nullptr) {
    compute::Context context{g_executable};
    auto device = context.create_device("dx", config);
    luisa::test::log_test_backend("dx", device);
    // Deliberately leaked: the Boost.UT cases run during static destruction, i.e.
    // after the other translation units' statics (the runtime's logging and the
    // backend's globals) may already be gone, and tearing a device down there is
    // order-dependent. The process exits right after the suite, so leaking the
    // context/device is both safer and faster (one device for every case).
    return new luisa::test::DeviceContext{std::move(context), std::move(device)};
}

/// The single device shared by the cases that do not need a custom `BinaryIO`.
[[nodiscard]] luisa::test::DeviceContext &shared_device() {
    static auto *context = create_dx_device();
    return *context;
}

/// Runs one dispatch of a compiled 1D shader and returns the read-back values.
template<typename Shader>
[[nodiscard]] std::vector<float> dispatch_and_readback(
    Device &device, Stream &stream, Shader const &shader,
    size_t count, float scale, float bias) noexcept {
    auto output = device.create_buffer<float>(count);
    luisa::vector<float> host(count);
    stream << shader(output, scale, bias).dispatch(static_cast<uint>(count))
           << output.copy_to(luisa::span{host})
           << synchronize();
    return {host.begin(), host.end()};
}

[[nodiscard]] float expected_value(size_t i, float scale, float bias) noexcept {
    return static_cast<float>(i) * scale + bias;
}

[[nodiscard]] bool nearly_equal(float a, float b) noexcept {
    return std::abs(a - b) <= 1e-5f * std::max(1.0f, std::max(std::abs(a), std::abs(b)));
}

}// namespace

int main(int argc, char *argv[]) {
    if (argc > 0 && argv[0] != nullptr) {
        std::snprintf(g_executable, sizeof(g_executable), "%s", argv[0]);
    }
    if (argc >= 2 && argv[1] != nullptr &&
        luisa::string_view{argv[1]} == "dx" && argc >= 3 && argv[2] != nullptr &&
        luisa::string_view{argv[2]} == k_native_include_probe) {
        // Child process: must abort inside create_shader, so any return code other
        // than 0 proves the rejection happened.
        return run_native_include_probe(argc, argv);
    }
    if (argc <= 1 || argv[1] == nullptr) {
        LUISA_INFO("Usage: {} dx [--child-native-include]", argc > 0 ? argv[0] : "test_dx_xir_codegen_path");
        return 2;
    }
    if (luisa::string_view{argv[1]} != "dx") {
        LUISA_INFO("Only the dx backend is covered by this test; skipping '{}'.", argv[1]);
        return 0;
    }


    // -----------------------------------------------------------------------
    // 1. JIT scalar kernel over the interesting dispatch sizes.
    // -----------------------------------------------------------------------
    auto case_dx_xir_jit_scalar_dispatch_sizes = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        // `Kernel1D` records [numthreads(256, 1, 1)] (see `k_kernel_block_size` in
        // the host codegen tests), so the sizes below cover: smaller than one block
        // (1, 17), exactly one block (64 is *not* the block size - 256 is), several
        // blocks (257, 1000) and a non-multiple tail with two block sizes.
        Kernel1D kernel = [](BufferFloat output, Float scale, Float bias) noexcept {
            auto i = dispatch_x();
            output.write(i, i.cast<float>() * scale + bias);
        };
        constexpr float scale = 0.5f;
        constexpr float bias = 1.25f;
        auto shader = device.compile(kernel);
        for (auto count : {1u, 17u, 64u, 257u, 1000u}) {
            auto values = dispatch_and_readback(device, stream, shader, count, scale, bias);
            check(values.size() == count);
            auto mismatches = 0u;
            for (auto i = 0u; i < count; ++i) {
                if (!nearly_equal(values[i], expected_value(i, scale, bias))) { mismatches++; }
            }
            check(mismatches == 0u)
                << luisa::format("{} of {} values are wrong for a {} dispatch",
                                 mismatches, count, count);
        }
    };

    // -----------------------------------------------------------------------
    // 2. Vector buffers and vector uniforms.
    // -----------------------------------------------------------------------
    auto case_dx_xir_jit_vector_buffers_and_uniforms = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        constexpr auto count = 64u;

        {
            Kernel1D kernel = [](BufferFloat4 output, BufferFloat4 input,
                                 Float4 offset) noexcept {
                output.write(dispatch_x(), input.read(dispatch_x()) + offset);
            };
            auto shader = device.compile(kernel);
            auto input = device.create_buffer<float4>(count);
            auto output = device.create_buffer<float4>(count);
            luisa::vector<float4> host_input(count);
            luisa::vector<float4> host_output(count);
            for (auto i = 0u; i < count; ++i) {
                host_input[i] = make_float4(static_cast<float>(i),
                                            static_cast<float>(i) + 1.0f,
                                            static_cast<float>(i) + 2.0f,
                                            static_cast<float>(i) + 3.0f);
            }
            auto offset = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
            stream << input.copy_from(luisa::span{host_input})
                   << shader(output, input, offset).dispatch(count)
                   << output.copy_to(luisa::span{host_output})
                   << synchronize();
            auto mismatches = 0u;
            for (auto i = 0u; i < count; ++i) {
                auto expected = make_float4(host_input[i].x + offset.x,
                                            host_input[i].y + offset.y,
                                            host_input[i].z + offset.z,
                                            host_input[i].w + offset.w);
                if (!nearly_equal(host_output[i].x, expected.x) ||
                    !nearly_equal(host_output[i].y, expected.y) ||
                    !nearly_equal(host_output[i].z, expected.z) ||
                    !nearly_equal(host_output[i].w, expected.w)) {
                    mismatches++;
                }
            }
            check(mismatches == 0u) << "float4 buffer + uniform mismatched";
        }
        {
            Kernel1D kernel = [](BufferUInt3 output, BufferUInt3 input,
                                 UInt3 offset) noexcept {
                output.write(dispatch_x(), input.read(dispatch_x()) + offset);
            };
            auto shader = device.compile(kernel);
            auto input = device.create_buffer<uint3>(count);
            auto output = device.create_buffer<uint3>(count);
            luisa::vector<uint3> host_input(count);
            luisa::vector<uint3> host_output(count);
            for (auto i = 0u; i < count; ++i) {
                host_input[i] = make_uint3(i, i * 2u, i * 3u);
            }
            auto offset = make_uint3(1u, 7u, 11u);
            stream << input.copy_from(luisa::span{host_input})
                   << shader(output, input, offset).dispatch(count)
                   << output.copy_to(luisa::span{host_output})
                   << synchronize();
            auto mismatches = 0u;
            for (auto i = 0u; i < count; ++i) {
                auto expected = make_uint3(i + offset.x,
                                           i * 2u + offset.y,
                                           i * 3u + offset.z);
                if (host_output[i].x != expected.x ||
                    host_output[i].y != expected.y ||
                    host_output[i].z != expected.z) {
                    mismatches++;
                }
            }
            check(mismatches == 0u) << "uint3 buffer + uniform mismatched";
        }
        {
            Kernel1D kernel = [](BufferInt2 output, BufferInt2 input,
                                 Int2 offset) noexcept {
                output.write(dispatch_x(), input.read(dispatch_x()) + offset);
            };
            auto shader = device.compile(kernel);
            auto input = device.create_buffer<int2>(count);
            auto output = device.create_buffer<int2>(count);
            luisa::vector<int2> host_input(count);
            luisa::vector<int2> host_output(count);
            for (auto i = 0u; i < count; ++i) {
                host_input[i] = make_int2(static_cast<int>(i) - 8,
                                          static_cast<int>(i) * -3);
            }
            auto offset = make_int2(-5, 9);
            stream << input.copy_from(luisa::span{host_input})
                   << shader(output, input, offset).dispatch(count)
                   << output.copy_to(luisa::span{host_output})
                   << synchronize();
            auto mismatches = 0u;
            for (auto i = 0u; i < count; ++i) {
                auto expected = make_int2(host_input[i].x + offset.x,
                                          host_input[i].y + offset.y);
                if (host_output[i].x != expected.x || host_output[i].y != expected.y) {
                    mismatches++;
                }
            }
            check(mismatches == 0u) << "int2 buffer + uniform mismatched";
        }
    };

    // -----------------------------------------------------------------------
    // 3. if/else control flow through the raw-CFG normalizer.
    // -----------------------------------------------------------------------
    auto case_dx_xir_jit_if_else_control_flow = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        Kernel1D kernel = [](BufferFloat output, BufferUInt select,
                             Float scale) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $if(select.read(0u) == 0u) {
                $if(i % 2u == 0u) {
                    value = scale;
                }
                $else {
                    value = -scale;
                };
            }
            $else {
                value = i.cast<float>();
            };
            output.write(i, value);
        };
        constexpr auto count = 97u;
        constexpr auto scale = 4.5f;
        auto shader = device.compile(kernel);
        for (auto selector : {0u, 1u}) {
            auto select_buffer = device.create_buffer<uint>(1u);
            auto output = device.create_buffer<float>(count);
            luisa::vector<uint> host_select{selector};
            luisa::vector<float> host_output(count);
            stream << select_buffer.copy_from(luisa::span{host_select})
                   << shader(output, select_buffer, scale).dispatch(count)
                   << output.copy_to(luisa::span{host_output})
                   << synchronize();
            auto mismatches = 0u;
            for (auto i = 0u; i < count; ++i) {
                auto expected = selector == 0u ?
                                    (i % 2u == 0u ? scale : -scale) :
                                    static_cast<float>(i);
                if (!nearly_equal(host_output[i], expected)) { mismatches++; }
            }
check(mismatches == 0u)
              << luisa::format("if/else mismatched for selector {}", selector);
        }
    };

    // -----------------------------------------------------------------------
    // 3b. Nested loops with break/continue, a runtime `switch` discriminant and
    //     both outlined callable ABI forms (value parameter and reference
    //     parameter) executed on the real device.
    // -----------------------------------------------------------------------
    auto case_dx_xir_jit_loops_switch_callables = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        Callable twice = [](Float x) noexcept { return x * 2.0f; };
        Callable add_to = [](Float &slot, Float delta) noexcept {
            slot = slot + delta;
        };
        Kernel1D kernel = [&](BufferFloat output, UInt mode) noexcept {
            auto i = dispatch_x();
            auto acc = def<float>(0.0f);
            $for (j, 4u) {
                $for (k, 4u) {
                    $if(k == 2u) { $continue; };
                    $if(k == 3u) { $break; };
                    acc += 1.0f;
                };
            };
            // After the nested loops acc == 8.0f for every thread.
            $switch (mode) {
                $case(0u) { acc = twice(acc); };
                $case(1u) { add_to(acc, 4.0f); };
                $default { acc = acc + i.cast<float>(); };
            };
            output.write(i, acc);
        };
        constexpr auto count = 63u;
        auto shader = device.compile(kernel);
        for (auto selector : {0u, 1u, 2u}) {
            auto output = device.create_buffer<float>(count);
            luisa::vector<float> host_output(count);
            stream << shader(output, selector).dispatch(count)
                   << output.copy_to(luisa::span{host_output})
                   << synchronize();
            auto mismatches = 0u;
            for (auto i = 0u; i < count; ++i) {
                auto expected = selector == 0u ? 16.0f :
                                selector == 1u ? 12.0f :
                                                 8.0f + static_cast<float>(i);
                if (!nearly_equal(host_output[i], expected)) { mismatches++; }
            }
            check(mismatches == 0u)
                << luisa::format("loops/switch/callables mismatched for mode {}",
                                 selector);
        }
    };

  // -----------------------------------------------------------------------
  // 4. Cache hit: two compiles of the same kernel must agree.
  // -----------------------------------------------------------------------
  auto case_dx_xir_jit_cache_hit_runs_twice = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        Kernel1D kernel = [](BufferFloat output, Float scale) noexcept {
            auto i = dispatch_x();
            output.write(i, i.cast<float>() * scale);
        };
        constexpr auto count = 129u;
        constexpr auto scale = 3.0f;
        auto shader_a = device.compile(kernel, ShaderOption{.enable_cache = true});
        check(shader_a.valid());
        auto run = [&](auto const &shader) {
            auto output = device.create_buffer<float>(count);
            luisa::vector<float> host(count);
            stream << shader(output, scale).dispatch(count)
                   << output.copy_to(luisa::span{host})
                   << synchronize();
            return std::vector<float>{host.begin(), host.end()};
        };
        auto first = run(shader_a);
        // A second compile of the *same* kernel with the same options must hit the
        // native artifact cache (the key covers the kernel, the target policy and the
        // options) and therefore stay cheap and correct.
        auto shader_b = device.compile(kernel, ShaderOption{.enable_cache = true});
        check(shader_b.valid());
        auto second = run(shader_b);
        check(first.size() == count);
        auto mismatches = 0u;
        for (auto i = 0u; i < count; ++i) {
            if (!nearly_equal(first[i], static_cast<float>(i) * scale)) { mismatches++; }
            if (!nearly_equal(second[i], first[i])) { mismatches++; }
        }
        check(mismatches == 0u) << "the cached run does not match the first run";
    };

    // -----------------------------------------------------------------------
    // 5. Native AOT: compile-only artifact + load_shader into a fresh buffer.
    // -----------------------------------------------------------------------
    auto case_dx_xir_aot_artifact_round_trip = [] {
        ScratchDirectory scratch;
        ScratchBinaryIO binary_io{scratch.path};
        DeviceConfig config;
        config.binary_io = &binary_io;
        // A dedicated device: the AOT artifact has to be written through the
        // scratch `BinaryIO`, and the PSO cache must not leak into the other cases.
        static auto *aot_device = create_dx_device(&config);
        auto &device = aot_device->device;
        auto stream = device.create_stream();

        Kernel1D kernel = [](BufferFloat output, Float scale, Float bias) noexcept {
            auto i = dispatch_x();
            output.write(i, i.cast<float>() * scale + bias);
        };
        constexpr auto count = 71u;
        constexpr float scale = 2.0f;
        constexpr float bias = -0.5f;
        auto file_name = luisa::string{"m1c_aot_round_trip.dxil"};
        // `compile_only` performs the whole native compile and persists the v8
        // `XIR_DXIL` artifact; no shader object is created.
        auto aot_shader = device.compile(
            kernel, ShaderOption{.enable_cache = true,
                                 .compile_only = true,
                                 .name = file_name});
        check(aot_shader.compile_ok()) << "the native AOT compile must succeed";
        check(!aot_shader.valid()) << "compile_only must not create a shader object";
        auto artifact_path = scratch.path / std::filesystem::path{file_name.c_str()};
        check(std::filesystem::is_regular_file(artifact_path))
            << "the AOT artifact was not written beside the scratch directory";

        // Distinguish the native graphics pair from an extension that merely
        // registers itself or hands off a source program to another compiler.
        {
            MeshFormat mesh;
            mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RG32F}});
            RasterStageKernel vs = [](Var<AppData> app) noexcept { return make_float4(app.position, 1.f); };
            RasterStageKernel ps = [](Float4 pos) noexcept { return pos; };
            RasterKernel<decltype(vs), decltype(ps)> raster{vs, ps};
            auto name = luisa::string{"native_graphics.dxil"};
            device.compile_to(raster, mesh, name);
            auto path = scratch.path / name.c_str();
            auto file = std::fopen(path.string().c_str(), "rb");
            check(file != nullptr) << "Compiled native raster bytecode file must exist";
            if (file) {
                std::array<uint64_t, 7u> header{};
                check(std::fread(header.data(), sizeof(header), 1u, file) == 1u) << "Native raster bytecode header must be readable";
                check(std::memcmp(&header[1], "LCXRDX01", 8u) == 0) << "Native raster bytecode must carry LCXRDX01 magic";
                auto vertex_size = header[5];
                auto pixel_size = header[6];
                auto bytes = std::filesystem::file_size(path);
                auto valid = vertex_size >= 32u && pixel_size >= 32u &&
                             vertex_size <= bytes && pixel_size <= bytes - vertex_size;
                check(valid) << "Native raster bytecode stage sizes must fit within the file";
                if (valid) {
                    for (auto offset : {bytes - pixel_size - vertex_size, bytes - pixel_size}) {
                        char magic[4]{};
                        check(std::fseek(file, static_cast<long>(offset), SEEK_SET) == 0) << "Seeking to DXBC stage container must succeed";
                        check(std::fread(magic, sizeof(magic), 1u, file) == 1u) << "Reading DXBC stage magic must succeed";
                        check(std::memcmp(magic, "DXBC", 4u) == 0) << "Each raster stage payload must start with DXBC";
                    }
                }
                std::fclose(file);
            }
            auto loaded = device.load_raster_shader<>(name);
            check(static_cast<bool>(loaded)) << "Both native raster stages must validate and reload";
        }

        // The artifact must start with the v8 native header and declare the XIR
        // dialect; a v7 HLSL artifact would be rejected by the reader below.
        {
            auto *file = std::fopen(artifact_path.string().c_str(), "rb");
            check(file != nullptr);
            std::byte header_bytes[16]{};
            auto read = file != nullptr ? std::fread(header_bytes, 1u, sizeof(header_bytes), file) : 0u;
            if (file != nullptr) { std::fclose(file); }
            check(read == sizeof(header_bytes));
            uint64_t version = 0ull;
            uint32_t dialect = 0u;
            std::memcpy(&version, header_bytes, sizeof(version));
            std::memcpy(&dialect, header_bytes + sizeof(version), sizeof(dialect));
            check(version == 8ull) << "the artifact must be a v8 native artifact";
            check(dialect == 1u) << "the artifact dialect must be XIR_DXIL";
        }

        // Instantiate the artifact into this device and run it.
        auto loaded = device.load_shader<1, Buffer<float>, float, float>(file_name);
        check(loaded.valid()) << "load_shader must accept the native artifact";
        auto output = device.create_buffer<float>(count);
        luisa::vector<float> host(count);
        stream << loaded(output, scale, bias).dispatch(count)
               << output.copy_to(luisa::span{host})
               << synchronize();
        auto mismatches = 0u;
        for (auto i = 0u; i < count; ++i) {
            auto expected = static_cast<float>(i) * scale + bias;
            if (!nearly_equal(host[i], expected)) { mismatches++; }
        }
        check(mismatches == 0u) << "the AOT-loaded shader produced wrong values";
    };

    // -----------------------------------------------------------------------
    // 6. The HLSL-only extensions must be absent from the device.
    // -----------------------------------------------------------------------
    // -----------------------------------------------------------------------
 // M4c: hardware DXR 1.1 inline ray queries and the `_MeshInst` surface.
 //
 // One BLAS (a unit quad in the z = 0 plane, two triangles) is emplaced twice:
 // instance 0 keeps the identity transform (a ray from z = +5 hits it at
 // t = 5) and instance 1 is translated to z = -2 (the same ray hits it at
 // t = 7). Every ray therefore crosses the *same* geometry at two distances,
 // so the reported instance alone identifies which intersection won, and a
 // TMin/TMax change alone decides which of the two is reachable.
 // -----------------------------------------------------------------------
 auto m4c_make_quad_scene = [](Device &device, Stream &stream) {
     const std::array quad_vertices{
         make_float3(0.0f, 0.0f, 0.0f),
         make_float3(1.0f, 0.0f, 0.0f),
         make_float3(1.0f, 1.0f, 0.0f),
         make_float3(0.0f, 1.0f, 0.0f)};
     const std::array quad_triangles{Triangle{0u, 1u, 2u}, Triangle{0u, 2u, 3u}};
     auto vertex_buffer = device.create_buffer<float3>(quad_vertices.size());
     auto triangle_buffer = device.create_buffer<Triangle>(quad_triangles.size());
     stream << vertex_buffer.copy_from(luisa::span{quad_vertices})
            << triangle_buffer.copy_from(luisa::span{quad_triangles})
            << synchronize();
     auto mesh = device.create_mesh(vertex_buffer, triangle_buffer);
     auto accel = device.create_accel(AccelOption{.hint = AccelUsageHint::FAST_TRACE,
                                                  .allow_compaction = false,
                                                  .allow_update = true});
     // instance 0: quad at z = 0, visibility 0x0f, user id 7. Both instances are
     // non-opaque: a *stateful* inline ray query only publishes a triangle
     // candidate for non-opaque geometry (an opaque hit is committed by the
     // traversal itself), while the direct traces above force every instance
     // opaque with `RAY_FLAG_FORCE_OPAQUE` and therefore still auto-commit.
     accel.emplace_back(mesh, make_float4x4(1.0f), 0x0fu, false, 7u);
     // instance 1: non-opaque copy at z = -2, visibility 0xf0, user id 9
     accel.emplace_back(mesh, translation(make_float3(0.0f, 0.0f, -2.0f)), 0xf0u,
                        false, 9u);
     // The mesh command re-reads the vertex/index buffers, so the scene owns them.
     struct Scene {
         Buffer<float3> vertices;
         Buffer<Triangle> triangles;
         Mesh mesh;
         Accel accel;
     };
     return Scene{std::move(vertex_buffer), std::move(triangle_buffer),
                  std::move(mesh), std::move(accel)};
 };
 // M4c-1: `ACCEL_SIZE` and the read-only `_MeshInst` surface, then the four
 // device-side instance mutations and their read-back through the same record.
 auto case_dx_xir_m4c_accel_instances = [&] {
     auto &device = shared_device().device;
     auto stream = device.create_stream();
     auto scene = m4c_make_quad_scene(device, stream);
     auto &accel = scene.accel;
     auto &mesh = scene.mesh;
     stream << mesh.build() << accel.build(AccelBuildRequest::FORCE_BUILD)
            << synchronize();
     auto words = device.create_buffer<uint4>(2u);
     auto matrices = device.create_buffer<float4>(8u);
     Kernel1D read_instances = [](AccelVar accel, BufferUInt4 words,
                                  BufferFloat4 matrices) noexcept {
         set_block_size(32u);
         words.write(0u, make_uint4(accel.size(),
                                    accel.instance_user_id(0u),
                                    accel.instance_user_id(1u), 0u));
         words.write(1u, make_uint4(accel.instance_visibility_mask(0u),
                                    accel.instance_visibility_mask(1u), 0u, 0u));
         auto identity = accel.instance_transform(0u);
         auto shifted = accel.instance_transform(1u);
         matrices.write(0u, identity[0]);
         matrices.write(1u, identity[1]);
         matrices.write(2u, identity[2]);
         matrices.write(3u, identity[3]);
         matrices.write(4u, shifted[0]);
         matrices.write(5u, shifted[1]);
         matrices.write(6u, shifted[2]);
         matrices.write(7u, shifted[3]);
     };
     auto read_shader = device.compile(read_instances);
     auto read_back = [&](luisa::span<uint4> host_words,
                          luisa::span<float4> host_matrices) {
         stream << read_shader(accel, words, matrices).dispatch(1u)
                << words.copy_to(host_words)
                << matrices.copy_to(host_matrices)
                << synchronize();
     };
     std::array<uint4, 2u> host_words{};
     std::array<float4, 8u> host_matrices{};
     read_back(luisa::span{host_words}, luisa::span{host_matrices});
     check(host_words[0].x == 2u)
         << luisa::format("ACCEL_SIZE reported {} for a two-instance TLAS",
                          host_words[0].x);
     check(host_words[0].y == 7u && host_words[0].z == 9u)
         << luisa::format("instance_user_id read ({}, {}), expected (7, 9)",
                          host_words[0].y, host_words[0].z);
     check(host_words[1].x == 0x0fu && host_words[1].y == 0xf0u)
         << luisa::format("instance_visibility_mask read ({:#x}, {:#x}), "
                          "expected (0xf, 0xf0)",
                          host_words[1].x, host_words[1].y);
     // The identity instance: unit 3x3, no translation.
     auto is_identity_column = [](float4 column, size_t axis) noexcept {
         return column.x == (axis == 0u ? 1.0f : 0.0f) &&
                column.y == (axis == 1u ? 1.0f : 0.0f) &&
                column.z == (axis == 2u ? 1.0f : 0.0f) &&
                column.w == 0.0f;
     };
     auto is_translate = [](float4 column, float3 expected) noexcept {
         return column.x == expected.x && column.y == expected.y &&
                column.z == expected.z;
     };
     auto describe_column = [](float4 column) noexcept {
         return luisa::format("({}, {}, {})", column.x, column.y, column.z);
     };
     check(is_identity_column(host_matrices[0], 0u) &&
           is_identity_column(host_matrices[1], 1u) &&
           is_identity_column(host_matrices[2], 2u))
         << luisa::format("identity instance_transform is wrong: {}, {}, {}",
                          describe_column(host_matrices[0]),
                          describe_column(host_matrices[1]),
                          describe_column(host_matrices[2]));
     check(is_translate(host_matrices[3], make_float3(0.0f)))
         << luisa::format("identity instance translate is {}",
                          describe_column(host_matrices[3]));
     // The shifted instance keeps the same 3x3 and translates along -z.
     check(is_identity_column(host_matrices[4], 0u) &&
           is_identity_column(host_matrices[6], 2u))
         << luisa::format("translated instance_transform 3x3 is wrong: {}, {}",
                          describe_column(host_matrices[4]),
                          describe_column(host_matrices[6]));
     check(is_translate(host_matrices[7], make_float3(0.0f, 0.0f, -2.0f)))
         << luisa::format("translated instance translate is {}, expected (0, 0, -2)",
                          describe_column(host_matrices[7]));
     // The device-side mutations: a writable accel binds only the instance UAV,
     // so they need their own dispatch. Each write is a read-modify-write of
     // one packed word, which the read-back below proves.
     Kernel1D write_instances = [](AccelVar accel) noexcept {
         set_block_size(32u);
         accel.set_instance_user_id(0u, 123u);
         accel.set_instance_visibility(1u, 0x03u);
         accel.set_instance_opaque(1u, false);
         accel.set_instance_transform(1u, translation(make_float3(0.0f, 0.0f, -4.0f)));
     };
     auto write_shader = device.compile(write_instances);
     stream << write_shader(accel).dispatch(1u) << synchronize();
     read_back(luisa::span{host_words}, luisa::span{host_matrices});
     check(host_words[0].x == 2u)
         << "ACCEL_SIZE must not change after an instance write";
     check(host_words[0].y == 123u && host_words[0].z == 9u)
         << luisa::format("set_instance_user_id(0, 123) read back ({}, {})",
                          host_words[0].y, host_words[0].z);
     check(host_words[1].x == 0x0fu && host_words[1].y == 0x03u)
         << luisa::format("set_instance_visibility(1, 0x03) read back ({:#x}, "
                          "{:#x}); the user-id write must preserve the mask byte",
                          host_words[1].x, host_words[1].y);
     check(is_translate(host_matrices[7], make_float3(0.0f, 0.0f, -4.0f)))
         << luisa::format("set_instance_transform(1, -4z) read back {}",
                          describe_column(host_matrices[7]));
     check(is_identity_column(host_matrices[0], 0u))
         << "an instance write must not disturb the other instance";
 };
 // M4c-2: the two *direct* traces over the overlapping near/far quads:
 // `intersect` (closest) and `intersect_any`, both masked, with TMin/TMax.
 auto case_dx_xir_m4c_direct_traces = [&] {
     auto &device = shared_device().device;
     auto stream = device.create_stream();
     auto scene = m4c_make_quad_scene(device, stream);
     auto &accel = scene.accel;
     auto &mesh = scene.mesh;
     // (t_min, t_max, mask, unused) per ray.
     const std::array params{
         make_float4(0.0f, 100.0f, 0xffu, 0.0f),   // nearest of both instances
         make_float4(0.0f, 100.0f, 0xf0u, 0.0f),   // only instance 1 is visible
         make_float4(6.0f, 100.0f, 0xffu, 0.0f),   // TMin skips instance 0
         make_float4(0.0f, 4.5f, 0xffu, 0.0f),     // TMax below the near hit
         make_float4(7.5f, 100.0f, 0xffu, 0.0f),   // TMin beyond the far hit
         make_float4(0.0f, 100.0f, 0x00u, 0.0f)};  // invisible to every instance
     auto param_buffer = device.create_buffer<float4>(params.size());
     auto hits = device.create_buffer<uint4>(params.size());
     auto distances = device.create_buffer<float4>(params.size());
     Kernel1D probe = [](AccelVar accel, BufferFloat4 params, BufferUInt4 hits,
                         BufferFloat4 distances) noexcept {
         set_block_size(32u);
         auto i = dispatch_x();
         auto p = params.read(i);
         auto ray = make_ray(make_float3(0.5f, 0.5f, 5.0f),
                             make_float3(0.0f, 0.0f, -1.0f), p.x, p.y);
         auto mask = cast<uint>(p.z);
         auto hit = accel.intersect(ray, {.visibility_mask = mask});
         auto any = accel.intersect_any(ray, {.visibility_mask = mask});
         hits.write(i, make_uint4(hit->inst, hit->prim, ite(any, 1u, 0u),
                                  ite(hit->miss(), 0u, 1u)));
         distances.write(i, make_float4(hit->distance(), hit->bary.x,
                                        hit->bary.y, 0.0f));
     };
     auto shader = device.compile(probe);
     std::array<uint4, params.size()> host_hits{};
     std::array<float4, params.size()> host_distances{};
     stream << param_buffer.copy_from(luisa::span{params})
            << mesh.build() << accel.build(AccelBuildRequest::FORCE_BUILD)
            << shader(accel, param_buffer, hits, distances)
                   .dispatch(static_cast<uint>(params.size()))
            << hits.copy_to(luisa::span{host_hits})
            << distances.copy_to(luisa::span{host_distances})
            << synchronize();
     auto expect_hit = [&](size_t index, uint instance, float distance) {
         auto hit = host_hits[index];
         check(hit.w == 1u)
             << luisa::format("ray {} missed a scene it must hit", index);
         check(hit.x == instance)
             << luisa::format("ray {} reported instance {}, expected {}",
                              index, hit.x, instance);
         check((hit.y == 0u || hit.y == 1u))
             << luisa::format("ray {} reported primitive {}", index, hit.y);
         check(hit.z == 1u)
             << luisa::format("intersect_any disagreed with intersect on ray {}", index);
         auto measured = host_distances[index].x;
         check(std::abs(measured - distance) < 1e-4f)
             << luisa::format("ray {} hit distance {} instead of {}", index,
                              measured, distance);
     };
     auto expect_miss = [&](size_t index) {
         check(host_hits[index].w == 0u)
             << luisa::format("ray {} hit instance {} but must miss", index,
                              host_hits[index].x);
         check(host_hits[index].z == 0u)
             << luisa::format("intersect_any reported a hit on ray {}", index);
     };
     expect_hit(0u, 0u, 5.0f);
     expect_hit(1u, 1u, 7.0f);
     expect_hit(2u, 1u, 7.0f);
     expect_miss(3u);
     expect_miss(4u);
     expect_miss(5u);
     // The accel kernel must also survive the artifact paths: two cached compiles
     // of the same kernel reuse the artifact and bind the acceleration argument
     // identically.
     auto cached_a = device.compile(probe, ShaderOption{.enable_cache = true});
     auto cached_b = device.compile(probe, ShaderOption{.enable_cache = true});
     check(cached_a.valid() && cached_b.valid())
         << "the cached accel shader failed to compile";
     std::array<uint4, params.size()> cached_hits{};
     stream << cached_a(accel, param_buffer, hits, distances)
                   .dispatch(static_cast<uint>(params.size()))
            << hits.copy_to(luisa::span{cached_hits})
            << synchronize();
     check(cached_hits[0].w == 1u && cached_hits[0].x == 0u)
         << luisa::format("the cached accel shader reported (inst {}, hit {}) on "
                          "the nearest ray", cached_hits[0].x, cached_hits[0].w);
     check(cached_hits[3u].w == 0u)
         << "the cached accel shader lost the TMax miss";
     // O0 compile (no LLVM optimization) exercises the entry-block scratch alloca
     // and unoptimized DXIL validation on a real DXR dispatch.
     auto o0_shader = device.compile(
         probe, ShaderOption{.enable_cache = false, .enable_driver_optimization = false});
     check(o0_shader.valid()) << "the O0 accel shader failed to compile";
     std::array<uint4, params.size()> o0_hits{};
     stream << o0_shader(accel, param_buffer, hits, distances)
                   .dispatch(static_cast<uint>(params.size()))
            << hits.copy_to(luisa::span{o0_hits})
            << synchronize();
     check(o0_hits[0].w == 1u && o0_hits[0].x == 0u)
         << "the O0 accel shader lost the nearest hit";
     check(o0_hits[3u].w == 0u)
         << "the O0 accel shader lost the TMax miss";
     // Native AOT round-trip: compile_only -> persisted v8 artifact carrying the
     // `InlineRayQuery` target requirement -> load_shader -> real DXR dispatch.
     ScratchDirectory scratch;
     ScratchBinaryIO binary_io{scratch.path};
     DeviceConfig aot_config;
     aot_config.binary_io = &binary_io;
     static auto *aot_device = create_dx_device(&aot_config);
     auto &aot = aot_device->device;
     auto aot_stream = aot.create_stream();
     auto aot_file = luisa::string{"m4c_direct_traces.dxil"};
     auto aot_shader = aot.compile(
         probe, ShaderOption{.enable_cache = true, .compile_only = true, .name = aot_file});
     check(aot_shader.compile_ok()) << "the accel AOT compile must succeed";
     check(!aot_shader.valid()) << "compile_only must not create a shader object";
     auto loaded = aot.load_shader<1, Accel, Buffer<float4>, Buffer<uint4>, Buffer<float4>>(aot_file);
     check(loaded.valid()) << "load_shader must accept an InlineRayQuery artifact";
     auto aot_scene = m4c_make_quad_scene(aot, aot_stream);
     auto aot_params = aot.create_buffer<float4>(params.size());
     auto aot_hits_buf = aot.create_buffer<uint4>(params.size());
     auto aot_dist_buf = aot.create_buffer<float4>(params.size());
     std::array<uint4, params.size()> aot_hits{};
     aot_stream << aot_params.copy_from(luisa::span{params})
                << aot_scene.mesh.build()
                << aot_scene.accel.build(AccelBuildRequest::FORCE_BUILD)
                << loaded(aot_scene.accel, aot_params, aot_hits_buf, aot_dist_buf)
                       .dispatch(static_cast<uint>(params.size()))
                << aot_hits_buf.copy_to(luisa::span{aot_hits})
                << synchronize();
     check(aot_hits[0].w == 1u && aot_hits[0].x == 0u)
         << "the AOT accel shader lost the nearest hit";
     check(aot_hits[1].w == 1u && aot_hits[1].x == 1u)
         << "the AOT accel shader lost the visibility-masked far hit";
     check(aot_hits[3u].w == 0u)
         << "the AOT accel shader lost the TMax miss";
 };
 // M4c-3: the stateful `RayQuery` object (`Accel::query` + `$while (proceed())`),
 // including the commit/terminate state machine, the world/object space rays and
 // the procedural (AABB) commit range. The procedural primitive sits at z = -5
 // (a ray from z = +5 hits it at t = 9), behind both quads.
 auto case_dx_xir_m4c_stateful_traverse = [&] {
     auto &device = shared_device().device;
     auto stream = device.create_stream();
     auto scene = m4c_make_quad_scene(device, stream);
     auto &accel = scene.accel;
     auto &mesh = scene.mesh;
     const std::array boxes{
         AABB{.packed_min = {-1.0f, -1.0f, -5.0f},
              .packed_max = {2.0f, 2.0f, -4.0f}}};
     auto box_buffer = device.create_buffer<AABB>(boxes.size());
     auto primitive = device.create_procedural_primitive(box_buffer);
     accel.emplace_back(primitive);
     auto words = device.create_buffer<uint4>(4u);
     auto values = device.create_buffer<float4>(4u);
     auto debug = device.create_buffer<uint4>(4u);
     Kernel1D traverse = [](AccelVar accel, BufferUInt4 words,
                            BufferFloat4 values, BufferUInt4 debug) noexcept {
         set_block_size(32u);
         auto i = dispatch_x();
         // The procedural run uses an origin outside the [0, 1] quad extent.
         auto origin = ite(i == 2u, make_float3(1.5f, 1.5f, 5.0f),
                           make_float3(0.5f, 0.5f, 5.0f));
         auto ray = make_ray(origin, make_float3(0.0f, 0.0f, -1.0f), 0.0f, 100.0f);
         auto query = accel.query(ray, {});
         UInt candidates = 0u;
         UInt surfaces = 0u;
         UInt procedurals = 0u;
         UInt first_inst = 0xffffffffu;
         UInt first_type = 0xffffffffu;
         Float object_z = 0.0f;
         $while (query.proceed()) {
             candidates += 1u;
             $if (query.is_surface_candidate()) {
                 surfaces += 1u;
                 auto candidate = query.surface_candidate();
                 auto inst = candidate.hit()->inst;
                 $if (first_inst == 0xffffffffu) { first_inst = inst; first_type = 1u; };
                 $if (i == 3u) {
                     candidate.terminate();
                 };
                 $if ((i == 0u) & (inst == 0u)) {
                     object_z = candidate.object_ray()->origin().z;
                     candidate.commit();
                 };
                 $if ((i == 1u) & (inst == 1u)) {
                     object_z = candidate.object_ray()->origin().z;
                     candidate.commit();
                 };
             }
             $else {
                 procedurals += 1u;
                 auto candidate = query.procedural_candidate();
                 $if (first_inst == 0xffffffffu) { first_inst = candidate.hit()->inst; first_type = 2u; };
                 $if (i == 2u) {
                     // The nearer distance commits, the farther one is rejected
                     // by the `local_t < CommittedRayT()` range test.
                     candidate.commit(1.0f);
                     candidate.commit(9.5f);
                 }
                 $else {
                     candidate.terminate();
                 };
             };
         };
         auto committed = query.committed_hit();
         auto world = query.ray();
         words.write(i, make_uint4(committed->hit_type, committed->inst,
                                   candidates, surfaces | (procedurals << 8u)));
         values.write(i, make_float4(committed->distance(), world->origin().z,
                                     world->t_max(), object_z));
         debug.write(i, make_uint4(first_inst, first_type, committed->prim,
                                   ite(committed->bary.x >= 0.0f, 1u, 0u)));
     };
     auto shader = device.compile(traverse);
     std::array<uint4, 4u> host_words{};
     std::array<float4, 4u> host_values{};
     std::array<uint4, 4u> host_debug{};
     stream << box_buffer.copy_from(luisa::span{boxes})
            << primitive.build() << mesh.build()
            << accel.build(AccelBuildRequest::FORCE_BUILD)
            << shader(accel, words, values, debug).dispatch(4u)
            << words.copy_to(luisa::span{host_words})
            << values.copy_to(luisa::span{host_values})
            << debug.copy_to(luisa::span{host_debug})
            << synchronize();
     // 0: the nearest (opaque) triangle of instance 0 at t = 5.
     check(host_words[0].x == 1u)
         << luisa::format("the accepted triangle reported hit type {}",
                          host_words[0].x);
     check(host_words[0].y == 0u)
         << luisa::format("the nearest triangle reported instance {}",
                          host_words[0].y);
     check(std::abs(host_values[0].x - 5.0f) < 1e-4f)
         << luisa::format("the nearest triangle is at {} instead of 5",
                          host_values[0].x);
     check(std::abs(host_values[0].y - 5.0f) < 1e-4f &&
           std::abs(host_values[0].z - 5.0f) < 1e-4f)
         << luisa::format("the committed world ray is (origin z {}, t_max {}), "
                          "expected (5, 5)",
                          host_values[0].y, host_values[0].z);
     check(std::abs(host_values[0].w - 5.0f) < 1e-4f)
         << luisa::format("the identity instance object ray origin z is {}",
                          host_values[0].w);
     check(host_words[0].z >= 1u)
         << "a non-opaque triangle must be published as a candidate";
     check(host_debug[0].x == 0u && host_debug[0].y == 1u)
         << luisa::format("the first candidate was (inst {}, type {})",
                          host_debug[0].x, host_debug[0].y);
     // 1: the non-opaque triangle of instance 1 at t = 7 (the near candidate is
     // rejected by not committing it).
     check(host_words[1].x == 1u && host_words[1].y == 1u)
         << luisa::format("the far candidate reported (hit type {}, instance {})",
                          host_words[1].x, host_words[1].y);
     check(std::abs(host_values[1].x - 7.0f) < 1e-4f)
         << luisa::format("the far triangle is at {} instead of 7",
                          host_values[1].x);
     check(host_words[1].z >= 2u)
         << luisa::format("the far run saw {} candidates, expected the near one "
                          "first", host_words[1].z);
     // The world -> object transform of instance 1 is a +2z translation, so the
     // candidate object ray starts at z = 7 while the world ray starts at z = 5.
     check(std::abs(host_values[1].w - 7.0f) < 1e-4f)
         << luisa::format("the instance-1 object ray origin z is {} instead of 7",
                          host_values[1].w);
     // 2: the procedural AABB; `commit(1.0)` wins over `commit(9.5)`.
     check(host_words[2].x == 2u && host_words[2].y == 2u)
         << luisa::format("the procedural hit reported (hit type {}, instance {}), "
                          "expected (2, 2)",
                          host_words[2].x, host_words[2].y);
     check(std::abs(host_values[2].x - 1.0f) < 1e-4f)
         << luisa::format("the committed procedural distance is {} instead of 1",
                          host_values[2].x);
     check((host_words[2].w & 0xffu) == 0u && (host_words[2].w >> 8u) == 1u)
         << luisa::format("the procedural run saw {} surface and {} procedural "
                          "candidates", host_words[2].w & 0xffu,
                          host_words[2].w >> 8u);
     // 3: `terminate()` aborts the traversal, so the query commits nothing.
     check(host_words[3].x == 0u && host_words[3].y == 0xffffffffu)
         << luisa::format("the terminated query reported (hit type {}, instance "
                          "{:#x}), expected a miss",
                          host_words[3].x, host_words[3].y);
     check(host_words[3].z == 1u)
         << luisa::format("the terminated query visited {} candidates, expected 1",
                          host_words[3].z);
 };
 // Regression repro for the OR-composed parity mask reported to TDR on the
 // initial native DXIL compiler. Keep the straight-line expression separate
 // from the loop-carried form so a failure identifies the relevant stage.
 auto case_dx_xir_or_composed_mask = [] {
     auto &device = shared_device().device;
     auto stream = device.create_stream();
     constexpr auto count = 257u;
     auto input = device.create_buffer<uint2>(count);
     auto output = device.create_buffer<uint2>(count);
     luisa::vector<uint2> host_input(count);
     for (auto i = 0u; i < count; ++i) {
         host_input[i] = make_uint2(i * 0x9e3779b9u, i * 3u + 1u);
     }

     Kernel1D straight_line = [](BufferUInt2 in, BufferUInt2 out) noexcept {
         auto i = dispatch_x();
         auto values = in.read(i);
         auto x = values.x;
         auto y = values.y;
         x = (x & ~1u) | (y & 1u);
         out.write(i, make_uint2(x, y));
     };
     auto straight_shader = device.compile(
         straight_line, ShaderOption{.enable_cache = false});

     Kernel1D loop_carried = [](BufferUInt2 in, BufferUInt2 out) noexcept {
         auto i = dispatch_x();
         auto values = in.read(i);
         auto x = values.x & 1u;
         auto y = values.y;
         auto iteration = def(0u);
         $while (iteration < 16u) {
             // Make forward progress independently of the parity bit, then use
             // the exact reported OR composition in the loop exit dataflow.
             x = x + 2u;
             x = (x & ~1u) | (y & 1u);
             y = y + 1u;
             iteration = iteration + 1u;
         };
         out.write(i, make_uint2(x, iteration));
     };
     // Third form: the OR composition is part of the *loop continuation*
     // condition and the body updates its operands conditionally. This is the
     // dataflow a parity-gated exit produces, so one kernel covers CFG, PHI and
     // the loop-exit path. `iteration` bounds the trip count, which keeps the
     // host oracle exact and the dispatch finite.
     Kernel1D parity_exit = [](BufferUInt2 in, BufferUInt2 out) noexcept {
         auto i = dispatch_x();
         auto values = in.read(i);
         auto x = values.x & 31u;
         auto y = values.y;
         auto iteration = def(0u);
         $while ((((x & ~1u) | (y & 1u)) < 32u) & (iteration < 16u)) {
             auto masked = (x & ~1u) | (y & 1u);
             $if ((masked & 2u) == 0u) {
                 x = x + 4u;
             } $else {
                 x = x + 2u;
             };
             y = y + 1u;
             iteration = iteration + 1u;
         };
         out.write(i, make_uint2(x, iteration));
     };
     auto parity_shader = device.compile(
         parity_exit, ShaderOption{.enable_cache = false});

     auto loop_shader = device.compile(
         loop_carried, ShaderOption{.enable_cache = false});

     luisa::vector<uint2> host_output(count);
     stream << input.copy_from(luisa::span{host_input})
            << straight_shader(input, output).dispatch(count)
            << output.copy_to(luisa::span{host_output})
            << synchronize();
     auto straight_mismatches = 0u;
     for (auto i = 0u; i < count; ++i) {
         auto expected = (host_input[i].x & ~1u) | (host_input[i].y & 1u);
         if (host_output[i].x != expected || host_output[i].y != host_input[i].y) {
             ++straight_mismatches;
         }
     }
     check(straight_mismatches == 0u)
         << luisa::format("{} straight-line OR-mask values are wrong", straight_mismatches);

     stream << loop_shader(input, output).dispatch(count)
            << output.copy_to(luisa::span{host_output})
            << synchronize();
     auto loop_mismatches = 0u;
     for (auto i = 0u; i < count; ++i) {
         auto x = host_input[i].x & 1u;
         auto y = host_input[i].y;
         for (auto iteration = 0u; iteration < 16u; ++iteration) {
             x = (x + 2u & ~1u) | (y & 1u);
             ++y;
         }
         if (host_output[i].x != x || host_output[i].y != 16u) {
             ++loop_mismatches;
         }
     }
     check(loop_mismatches == 0u)
         << luisa::format("{} loop-carried OR-mask values are wrong", loop_mismatches);
     stream << parity_shader(input, output).dispatch(count)
            << output.copy_to(luisa::span{host_output})
            << synchronize();
     auto parity_mismatches = 0u;
     for (auto i = 0u; i < count; ++i) {
         auto x = host_input[i].x & 31u;
         auto y = host_input[i].y;
         auto iteration = 0u;
         while ((((x & ~1u) | (y & 1u)) < 32u) && iteration < 16u) {
             auto masked = (x & ~1u) | (y & 1u);
             x += (masked & 2u) == 0u ? 4u : 2u;
             ++y;
             ++iteration;
         }
         if (host_output[i].x != x || host_output[i].y != iteration) {
             ++parity_mismatches;
         }
     }
     check(parity_mismatches == 0u)
         << luisa::format("{} parity-gated loop-exit values are wrong", parity_mismatches);
 };

 auto case_dx_xir_hlsl_extensions_are_absent = [] {
     auto &device = shared_device().device;
     check(device.extension<RasterExt>() != nullptr)
         << "The native XIR raster extension must be available";
     auto *tex_compress = device.extension<TexCompressExt>();
     check(tex_compress != nullptr)
         << "TexCompressExt must be registered in the native XIR profile";
     if (tex_compress != nullptr) {
         check(tex_compress->check_builtin_shader() == TexCompressExt::Result::Success)
             << "the native BC6H/BC7 encoders must compile";
     }
     check(device.extension<NativeShaderExt>() == nullptr)
         << "NativeShaderExt compiles HLSL and must be absent";
     check(device.extension<AccelArchiveExt>() != nullptr)
         << "AccelArchiveExt must stay registered in the native XIR profile";
 };

// -----------------------------------------------------------------------
      // M2b-1. Nested structure, padded vectors/matrices and 16/64-bit scalars.
      auto case_dx_xir_m2b_struct_and_wide_buffers = [] {
          auto &device = shared_device().device;
          auto stream = device.create_stream();
          constexpr auto count = 32u;
          Kernel1D kernel = [](BufferVar<M2bOuter> io, BufferFloat3 direction_in,
                               BufferVar<half> tiny_io, BufferVar<slong> big_io,
                               BufferVar<double> wide_io) noexcept {
              auto i = dispatch_x();
              auto value = io.read(i);
              // Touch every member: this forces the recursive physical layout of
              // the nested structure, the padded `float3`, the `float3x3` column
              // layout and the 16-bit `half`.
              value.tiny = tiny_io.read(i);
              value.direction = value.direction + direction_in.read(0u);
              value.inner.normal = value.inner.normal * luisa::float3{2.0f};
              value.inner.weight = value.inner.weight + 0.5f;
              auto first_column = value.basis[0u];
              value.basis[0u] = value.basis[1u];
              value.basis[1u] = first_column;
              value.basis[2u] = value.basis[2u] + luisa::float3{1.0f};
              io.write(i, value);
              big_io.write(i, big_io.read(i) + slong{3});
              wide_io.write(i, wide_io.read(i) + 2.0);
          };
          auto shader = device.compile(kernel);
          auto io = device.create_buffer<M2bOuter>(count);
          auto tiny = device.create_buffer<half>(count);
          auto big = device.create_buffer<slong>(count);
          auto wide = device.create_buffer<double>(count);
          auto direction = device.create_buffer<float3>(1u);
          luisa::vector<M2bOuter> host_io(count);
          luisa::vector<half> host_tiny(count);
          luisa::vector<slong> host_big(count);
          luisa::vector<double> host_wide(count);
          for (auto i = 0u; i < count; ++i) {
              auto &v = host_io[i];
              v.tiny = half{0.0f};
              v.direction = make_float3(1.0f, 2.0f, 3.0f);
              v.inner.normal = make_float3(static_cast<float>(i), 1.0f, -1.0f);
              v.inner.weight = 0.75f;
              v.basis = make_float3x3(1.0f);
              v.basis[1u] = make_float3(4.0f, 5.0f, 6.0f);
              v.basis[2u] = make_float3(7.0f, 8.0f, 9.0f);
              host_tiny[i] = half{static_cast<float>(i)};
              host_big[i] = static_cast<slong>(i) * 7;
              host_wide[i] = static_cast<double>(i) * 0.25;
          }
          auto host_direction = make_float3(10.0f, 20.0f, 30.0f);
          luisa::vector<M2bOuter> host_result(count);
          luisa::vector<half> tiny_result(count);
          luisa::vector<slong> big_result(count);
          luisa::vector<double> wide_result(count);
          stream << io.copy_from(luisa::span{host_io})
                 << tiny.copy_from(luisa::span{host_tiny})
                 << big.copy_from(luisa::span{host_big})
                 << wide.copy_from(luisa::span{host_wide})
                 << direction.copy_from(luisa::span{&host_direction, 1u})
                 << shader(io, direction, tiny, big, wide).dispatch(count)
                 << io.copy_to(luisa::span{host_result})
                 << tiny.copy_to(luisa::span{tiny_result})
                 << big.copy_to(luisa::span{big_result})
                 << wide.copy_to(luisa::span{wide_result})
                 << synchronize();
          auto mismatches = 0u;
          for (auto i = 0u; i < count; ++i) {
              auto &expected = host_io[i];
              auto &actual = host_result[i];
              auto ok = actual.tiny == host_tiny[i] &&
                        nearly_equal(actual.direction.x, expected.direction.x + host_direction.x) &&
                        nearly_equal(actual.direction.y, expected.direction.y + host_direction.y) &&
                        nearly_equal(actual.direction.z, expected.direction.z + host_direction.z) &&
                        nearly_equal(actual.inner.normal.x, expected.inner.normal.x * 2.0f) &&
                        nearly_equal(actual.inner.normal.y, expected.inner.normal.y * 2.0f) &&
                        nearly_equal(actual.inner.normal.z, expected.inner.normal.z * 2.0f) &&
                        nearly_equal(actual.inner.weight, expected.inner.weight + 0.5f);
              // Columns 0 and 1 were swapped; column 2 gained one.
              for (auto r = 0u; r < 3u && ok; ++r) {
                  ok = ok && nearly_equal(actual.basis[0u][r], expected.basis[1u][r]) &&
                       nearly_equal(actual.basis[1u][r], expected.basis[0u][r]) &&
                       nearly_equal(actual.basis[2u][r], expected.basis[2u][r] + 1.0f);
              }
              ok = ok && big_result[i] == host_big[i] + 3 &&
                   wide_result[i] == host_wide[i] + 2.0;
              if (!ok) { mismatches++; }
          }
          check(mismatches == 0u)
              << luisa::format("{} of {} nested-structure values are wrong", mismatches, count);
      };

      // -----------------------------------------------------------------------
      // M2b-2. Adjacent one-byte booleans in `Buffer<bool>` and `Buffer<bool3>`.
      auto case_dx_xir_m2b_adjacent_bool_writes = [] {
          auto &device = shared_device().device;
          auto stream = device.create_stream();
          constexpr auto count = 64u;
          // Every thread writes only the boolean at `2 * i`, so every odd element
          // is a neighbour that a byte store must not clobber.
          Kernel1D kernel = [](BufferBool out, BufferBool3 out3) noexcept {
              auto i = dispatch_x();
              out.write(i * 2u, true);
              auto flags = out3.read(i);
              flags.y = !flags.y;
              out3.write(i, flags);
          };
          auto shader = device.compile(kernel);
          auto buffer = device.create_buffer<bool>(count * 2u);
          auto buffer3 = device.create_buffer<bool3>(count);
          std::array<bool, count * 2u> host{};
          luisa::vector<bool3> host3(count);
          for (auto i = 0u; i < count; ++i) {
              host[i * 2u + 1u] = true;
              host3[i] = make_bool3(true, false, true);
          }
          std::array<bool, count * 2u> result{};
          luisa::vector<bool3> result3(count);
          stream << buffer.copy_from(luisa::span{host})
                 << buffer3.copy_from(luisa::span{host3})
                 << shader(buffer, buffer3).dispatch(count)
                 << buffer.copy_to(luisa::span{result})
                 << buffer3.copy_to(luisa::span{result3})
                 << synchronize();
          auto scalar_mismatches = 0u;
          auto vector_mismatches = 0u;
          for (auto i = 0u; i < count; ++i) {
              if (!result[i * 2u] || !result[i * 2u + 1u]) { scalar_mismatches++; }
              auto &v = result3[i];
              if (!v.x || !v.y || !v.z) { vector_mismatches++; }
          }
          check(scalar_mismatches == 0u)
              << luisa::format("{} Buffer<bool> neighbour(s) were clobbered",
                               scalar_mismatches);
          check(vector_mismatches == 0u)
              << luisa::format("{} Buffer<bool3> element(s) are wrong (first: x={} y={} z={})",
                               vector_mismatches, result3[0u].x, result3[0u].y,
                               result3[0u].z);
      };

      // -----------------------------------------------------------------------
      // M4d-1. 8-bit integer buffers: adjacent byte writes, signed/unsigned arithmetic
      // and byte vectors, at O0, O3, through the shader cache and through a native AOT
      // artifact.
      auto case_dx_xir_m4d1_byte_buffers = [] {
          auto &device = shared_device().device;
          auto stream = device.create_stream();
          constexpr auto count = 64u;
          // Every thread writes only the element at `2 * i`, so the odd neighbour is the
          // byte a one-byte store must never clobber. The signed, unsigned and vector
          // results are accumulated into 32-bit outputs so the exact 8-bit value is
          // checked without a widening ambiguity.
          Kernel1D kernel = [count](BufferVar<int8_t> bytes, BufferVar<uint8_t> ubytes,
                                    BufferVar<int8_t> out, BufferVar<int> wide,
                                    BufferVar<int8_t> vector_source, BufferVar<int8_t> vector_out) noexcept {
              auto i = dispatch_x();
              auto a = bytes.read(i * 2u);
              auto b = bytes.read(i * 2u + 1u);
              out.write(i * 2u, cast<int8_t>(a + b));
              out.write(i * 2u + 1u, cast<int8_t>(a - b));
              auto sum = cast<int>(cast<int8_t>(a + b));
              auto difference = cast<int>(cast<int8_t>(a - b));
              auto product = cast<int>(cast<int8_t>(a * cast<int8_t>(3)));
              auto quotient = cast<int>(cast<int8_t>(a / cast<int8_t>(2)));
              auto remainder = cast<int>(cast<int8_t>(a % cast<int8_t>(3)));
              auto shifted = cast<int>(cast<int8_t>(a << cast<int8_t>(1)));
              auto arithmetic = cast<int>(cast<int8_t>(a >> cast<int8_t>(1)));
              auto smaller = cast<int>(min(a, b));
              auto larger = cast<int>(max(a, b));
              auto negated = cast<int>(cast<int8_t>(-a));
              auto inverted = cast<int>(cast<int8_t>(~a));
              auto magnitude = cast<int>(cast<int8_t>(abs(a)));
              auto selected = cast<int>(ite(a > b, a, b));
              auto flags = (cast<int>(cast<int8_t>(a == b)) << 1) |
                           cast<int>(cast<int8_t>(a < b));
              wide.write(i * 4u, sum + difference + product + quotient);
              wide.write(i * 4u + 1u, remainder + shifted + arithmetic + smaller);
              wide.write(i * 4u + 2u, larger + negated + inverted + magnitude);
              wide.write(i * 4u + 3u, selected + flags);
              // The unsigned byte surface, including the three bit-count operations whose
              // result is the 32-bit count of the zero-extended byte.
              auto u = ubytes.read(i);
              auto v = ubytes.read((i + 1u) % count);
              auto u_sum = cast<uint>(cast<uint8_t>(u + v));
              auto u_product = cast<uint>(cast<uint8_t>(u * cast<uint8_t>(3)));
              auto u_shifted = cast<uint>(cast<uint8_t>(u >> cast<uint8_t>(1)));
              auto u_min = cast<uint>(min(u, v));
              auto counted = clz(u) + ctz(u) + popcount(u);
              wide.write(i * 4u, wide.read(i * 4u) + cast<int>(u_sum + u_product +
                                                                u_shifted + u_min + counted));

              // M4d-2 regression: a 16-bit value truncated to an 8-bit one must wrap at 16
              // bits and then re-normalize into the canonical 8-bit image (sign extension for
              // `int8_t`, zero extension for `uint8_t`), whatever the source signedness.
              auto wide_u = cast<uint>(u);
              auto s16 = cast<short>(wide_u * 300u + 1234u);
              auto u16 = cast<ushort>(wide_u * 517u + 40000u);
              auto s8_from_s16 = cast<int8_t>(s16);
              auto u8_from_s16 = cast<uint8_t>(s16);
              auto s8_from_u16 = cast<int8_t>(u16);
              auto u8_from_u16 = cast<uint8_t>(u16);
              wide.write(i * 4u + 1u, wide.read(i * 4u + 1u) + cast<int>(s8_from_s16) +
                                       cast<int>(u8_from_s16));
              wide.write(i * 4u + 2u, wide.read(i * 4u + 2u) + cast<int>(s8_from_u16) +
                                       cast<int>(u8_from_u16));
              // A four-lane byte vector: per-lane arithmetic through the extract/insert path.
              auto lane = vector_source.read(i * 4u + (i & 3u));
              vector_out.write(i * 4u + (i & 3u), cast<int8_t>(lane * cast<int8_t>(2)));
          };
          auto compile_with = [&](ShaderOption option) {
              return device.compile(kernel, option);
          };
          auto run = [&](auto &&shader) {
              auto input = device.create_buffer<int8_t>(count * 2u);
              auto uinput = device.create_buffer<uint8_t>(count);
              auto output = device.create_buffer<int8_t>(count * 2u);
              auto wide = device.create_buffer<int>(count * 4u);
              auto vector_source = device.create_buffer<int8_t>(count * 4u);
              auto vector_out = device.create_buffer<int8_t>(count * 4u);
              luisa::vector<int8_t> host_input(count * 2u);
              luisa::vector<uint8_t> host_uinput(count);
              luisa::vector<int8_t> host_vector(count * 4u, static_cast<int8_t>(0));
              for (auto i = 0u; i < count * 2u; ++i) {
                  host_input[i] = static_cast<int8_t>((i * 37u + 11u) & 0xffu);
              }
              for (auto i = 0u; i < count; ++i) {
                  host_uinput[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
              }
              for (auto i = 0u; i < count; ++i) {
                  auto base = i * 4u + (i & 3u);
                  host_vector[base] = static_cast<int8_t>((i * 13u + 5u) & 0xffu);
              }
              stream << input.copy_from(luisa::span{host_input})
                     << uinput.copy_from(luisa::span{host_uinput})
                     << vector_source.copy_from(luisa::span{host_vector})
                     << shader(input, uinput, output, wide, vector_source, vector_out).dispatch(count)
                     << synchronize();
              luisa::vector<int8_t> result(count * 2u);
              luisa::vector<int> result_wide(count * 4u);
              luisa::vector<int8_t> result_vector(count * 4u);
              stream << output.copy_to(luisa::span{result})
                     << wide.copy_to(luisa::span{result_wide})
                     << vector_out.copy_to(luisa::span{result_vector})
                     << synchronize();
              // CPU reference with the exact C semantics of the 8-bit types.
              auto mismatches = 0u;
              for (auto i = 0u; i < count; ++i) {
                  auto a = static_cast<int>(host_input[i * 2u]);
                  auto b = static_cast<int>(host_input[i * 2u + 1u]);
                  auto wrap = [](int value) { return static_cast<int>(static_cast<int8_t>(value)); };
                  if (static_cast<int>(result[i * 2u]) != wrap(a + b) ||
                      static_cast<int>(result[i * 2u + 1u]) != wrap(a - b)) {
                      ++mismatches;
                  }
                  auto expected0 = wrap(a + b) + wrap(a - b) + wrap(a * 3) + (b == 0 ? 0 : wrap(a / 2));
                  auto expected1 = (b == 0 ? 0 : wrap(a % 3)) + wrap(a << 1) + wrap(a >> 1) +
                                   std::min(a, b);
                  auto expected2 = std::max(a, b) + wrap(-a) + wrap(~a) +
                                   wrap(a < 0 ? -a : a);
                  auto expected3 = (a > b ? a : b) + ((a == b ? 1 : 0) << 1) + (a < b ? 1 : 0);
                  auto u = static_cast<unsigned>(host_uinput[i]);
                  auto v = static_cast<unsigned>(host_uinput[(i + 1u) % count]);
                  auto u8 = [](unsigned value) { return static_cast<unsigned>(static_cast<uint8_t>(value)); };
                  auto count_zeros = [](unsigned x) { for (auto n = 0u; n < 32u; ++n) { if ((x & (0x80000000u >> n)) != 0u) { return n; } } return 32u; };
                  auto count_trailing = [](unsigned x) { for (auto n = 0u; n < 32u; ++n) { if ((x & (1u << n)) != 0u) { return n; } } return 32u; };
                  auto count_bits = [](unsigned x) { auto n = 0u; for (auto b = 0u; b < 32u; ++b) { if ((x & (1u << b)) != 0u) { ++n; } } return n; };
                  // The 16-bit -> 8-bit truncations of the same host values.
                  auto s16_value = static_cast<int>(static_cast<int16_t>(u * 300u + 1234u));
                  auto u16_value = static_cast<int>(static_cast<uint16_t>(u * 517u + 40000u));
                  auto s8_from_s16 = static_cast<int>(static_cast<int8_t>(s16_value));
                  auto u8_from_s16 = static_cast<int>(static_cast<uint8_t>(s16_value));
                  auto s8_from_u16 = static_cast<int>(static_cast<int8_t>(u16_value));
                  auto u8_from_u16 = static_cast<int>(static_cast<uint8_t>(u16_value));
                  auto expected_unsigned = static_cast<int>(u8(u + v) + u8(u * 3u) + u8(u >> 1u) +
                                                      std::min(u, v) + count_zeros(u) +
                                                      count_trailing(u) + count_bits(u));
                  if (result_wide[i * 4u] != expected0 + expected_unsigned) { ++mismatches; }
                  if (result_wide[i * 4u + 1u] != expected1 + s8_from_s16 + u8_from_s16) { ++mismatches; }
                  if (result_wide[i * 4u + 2u] != expected2 + s8_from_u16 + u8_from_u16) { ++mismatches; }
                  if (result_wide[i * 4u + 3u] != expected3) { ++mismatches; }
                  auto lane_index = i * 4u + (i & 3u);
                  auto lane_expected = wrap(static_cast<int>(host_vector[lane_index]) * 2);
                  if (static_cast<int>(result_vector[lane_index]) != lane_expected) { ++mismatches; }
              }
              return mismatches;
          };
          // O3 (the default), then O0, then a cache hit, then a native AOT round trip.
          auto mismatches = run(compile_with(ShaderOption{.enable_cache = false}));
          check(mismatches == 0u)
              << luisa::format("{} 8-bit value(s) are wrong at O3", mismatches);
          mismatches = run(compile_with(ShaderOption{.enable_cache = false,
                                                    .enable_driver_optimization = false}));
          check(mismatches == 0u)
              << luisa::format("{} 8-bit value(s) are wrong at O0", mismatches);
          // A cached compile must produce the identical module and results.
          auto cached = compile_with(ShaderOption{.enable_cache = true});
          mismatches = run(cached);
          check(mismatches == 0u)
              << luisa::format("{} 8-bit value(s) are wrong through the shader cache", mismatches);
          mismatches = run(compile_with(ShaderOption{.enable_cache = true}));
    check(mismatches == 0u) << "the cached artifact does not reproduce the result";
    // A native AOT artifact of the same kernel must instantiate and run identically.
    {
        ScratchDirectory scratch;
        ScratchBinaryIO binary_io{scratch.path};
        DeviceConfig config;
        config.binary_io = &binary_io;
        static auto *aot_device = create_dx_device(&config);
        auto &aot = aot_device->device;
        auto file_name = luisa::string{"m4d1_byte_buffers.dxil"};
        auto artifact = aot.compile(kernel, ShaderOption{.enable_cache = true,
                                                         .compile_only = true,
                                                         .name = file_name});
        check(artifact.compile_ok()) << "the 8-bit AOT compile must succeed";
        check(!artifact.valid()) << "compile_only must not create a shader object";
        auto loaded = aot.template load_shader<1, Buffer<int8_t>, Buffer<uint8_t>,
                                               Buffer<int8_t>, Buffer<int>,
                                               Buffer<int8_t>, Buffer<int8_t>>(file_name);
        check(loaded.valid()) << "load_shader must accept the 8-bit artifact";
        auto aot_stream = aot.create_stream();
        auto input = aot.create_buffer<int8_t>(count * 2u);
        auto uinput = aot.create_buffer<uint8_t>(count);
        auto output = aot.create_buffer<int8_t>(count * 2u);
        auto wide = aot.create_buffer<int>(count * 4u);
        auto vector_source = aot.create_buffer<int8_t>(count * 4u);
        auto vector_out = aot.create_buffer<int8_t>(count * 4u);
        luisa::vector<int8_t> host_input(count * 2u);
        luisa::vector<uint8_t> host_uinput(count);
        luisa::vector<int8_t> host_vector(count * 4u, static_cast<int8_t>(0));
        for (auto i = 0u; i < count * 2u; ++i) {
            host_input[i] = static_cast<int8_t>((i * 37u + 11u) & 0xffu);
        }
        for (auto i = 0u; i < count; ++i) {
            host_uinput[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
        }
        for (auto i = 0u; i < count; ++i) {
            host_vector[i * 4u + (i & 3u)] =
                static_cast<int8_t>((i * 13u + 5u) & 0xffu);
        }
        luisa::vector<int8_t> aot_result(count * 2u);
        aot_stream
            << input.copy_from(luisa::span{host_input})
            << uinput.copy_from(luisa::span{host_uinput})
            << vector_source.copy_from(luisa::span{host_vector})
            << loaded(input, uinput, output, wide, vector_source, vector_out).dispatch(count)
            << output.copy_to(luisa::span{aot_result})
            << synchronize();
        auto aot_mismatches = 0u;
        auto wrap = [](int value) { return static_cast<int>(static_cast<int8_t>(value)); };
        for (auto i = 0u; i < count; ++i) {
            auto a = static_cast<int>(host_input[i * 2u]);
            auto b = static_cast<int>(host_input[i * 2u + 1u]);
            if (static_cast<int>(aot_result[i * 2u]) != wrap(a + b) ||
                static_cast<int>(aot_result[i * 2u + 1u]) != wrap(a - b)) {
                ++aot_mismatches;
            }
        }
        check(aot_mismatches == 0u)
            << luisa::format("{} 8-bit value(s) are wrong through the AOT artifact",
                             aot_mismatches);
    }
};


      // -----------------------------------------------------------------------
      // M4d-2. Software BF16: uniform arguments, a BF16 buffer, both constant
      // tables and the exact 16-bit payload (M4d-2).
      // -----------------------------------------------------------------------
      auto case_dx_xir_m4d2_bfloat16 = [] {
          auto &device = shared_device().device;
          check(device.query("shader_bfloat16") == "true")
              << "the native XIR-to-DXIL target serves BF16 in software";
          auto stream = device.create_stream();
          constexpr auto count = 8u;
          static constexpr std::array constant_scalars{
              bfloat16::from_bits(0x3f80u), bfloat16::from_bits(0xbf80u),
              bfloat16::from_bits(0x7fc1u), bfloat16::from_bits(0x4000u)};
          static constexpr std::array constant_vectors{
              bfloat163{bfloat16{0.5f}, bfloat16{2.0f}, bfloat16{-1.5f}}};
          Kernel1D kernel = [](BufferBFloat16 values, BufferVar<ushort> bits,
                               BFloat16 scalar, BFloat163 vector) noexcept {
              Constant<bfloat16> scalar_table{constant_scalars};
              Constant<bfloat163> vector_table{constant_vectors};
              BFloat16 a = 0.5f;
              BFloat16 b = 2.0f;
              BFloat162 v2 = make_bfloat162(a, b);
              BFloat163 v3 = make_bfloat163(v2, bfloat16{-1.5f});
              values.write(0u, a + b * a);
              values.write(1u, scalar);
              values.write(2u, vector.z);
              values.write(3u, scalar_table.read(dispatch_x() + 3u));
              values.write(4u, vector_table.read(dispatch_x()).z);
              values.write(5u, v3.x * v3.y);
              auto special = make_bfloat163(bfloat16::from_bits(0x7fc1u),
                                            bfloat16::from_bits(0x7f80u),
                                            a);
              auto nan_flags = luisa::compute::dsl::isnan(special);
              auto inf_flags = luisa::compute::dsl::isinf(special);
              values.write(6u, cast<bfloat16>(nan_flags.x & !nan_flags.y & !nan_flags.z));
              values.write(7u, cast<bfloat16>(!inf_flags.x & inf_flags.y & !inf_flags.z));
              // The exact payload of -0.0, of a NaN and of the `as` round trip.
              bits.write(0u, as<ushort>(bfloat16::from_bits(0x8000u)));
              bits.write(1u, as<ushort>(bfloat16::from_bits(0x7fc1u)));
              bits.write(2u, as<ushort>(as<bfloat16>(ushort{0x3f80u})));
              bits.write(3u, as<ushort2>(v2).y);
              bits.write(4u, as<ushort>(scalar_table.read(dispatch_x() + 2u)));
              bits.write(5u, as<ushort>(vector_table.read(dispatch_x()).z));
              bits.write(6u, as<ushort>(scalar));
          };
          auto compile_with = [&](ShaderOption option) {
              return device.compile(kernel, option);
          };
          auto run = [&](auto &&shader) {
              auto values = device.create_buffer<bfloat16>(count);
              auto bits = device.create_buffer<ushort>(count);
              auto scalar = bfloat16{3.0f};
              auto vector = bfloat163{bfloat16{0.5f}, bfloat16{2.0f}, bfloat16{-1.5f}};
              std::array<bfloat16, count> host_values{};
              std::array<ushort, count> host_bits{};
              stream << shader(values, bits, scalar, vector).dispatch(1u)
                     << values.copy_to(luisa::span{host_values})
                     << bits.copy_to(luisa::span{host_bits})
                     << synchronize();
              auto mismatches = 0u;
              auto expect_value = [&](size_t index, ushort expected) {
                  if (host_values[index].bits() != expected) {
                      LUISA_WARNING("BF16 value {}: got 0x{:04x}, expected 0x{:04x}.",
                                    index, host_values[index].bits(), expected);
                      ++mismatches;
                  }
              };
              auto expect_bits = [&](size_t index, ushort expected) {
                  if (host_bits[index] != expected) {
                      LUISA_WARNING("BF16 bits {}: got 0x{:04x}, expected 0x{:04x}.",
                                    index, host_bits[index], expected);
                      ++mismatches;
                  }
              };
              // Every value is exactly representable in BF16, so the comparison is bit-exact.
              expect_value(0u, 0x3fc0u);// 0.5 + 2.0 * 0.5 = 1.5
              expect_value(1u, 0x4040u);// the scalar kernel argument (3.0)
              expect_value(2u, 0xbfc0u);// the vector kernel argument's z lane (-1.5)
              expect_value(3u, 0x4000u);// Constant<bfloat16>[3]
              expect_value(4u, 0xbfc0u);// Constant<bfloat163>[0].z
              expect_value(5u, 0x3f80u);// 0.5 * 2.0
              expect_value(6u, 0x3f80u);// vector BF16 isnan -> bool3
              expect_value(7u, 0x3f80u);// vector BF16 isinf -> bool3
              expect_bits(0u, 0x8000u);// -0.0 survives bit-for-bit
              expect_bits(1u, 0x7fc1u);// a NaN payload survives bit-for-bit
              expect_bits(2u, 0x3f80u);// `as<bfloat16>(ushort)` round trip
              expect_bits(3u, 0x4000u);// `as<ushort2>(bfloat162).y`
              expect_bits(4u, 0x7fc1u);// a NaN payload out of a Constant table
              expect_bits(5u, 0xbfc0u);// a Constant vector lane
              expect_bits(6u, 0x4040u);// the uniform BF16 argument's bits
              return mismatches;
          };
          auto mismatches = run(compile_with(ShaderOption{.enable_cache = false}));
          check(mismatches == 0u)
              << luisa::format("{} BF16 value(s) are wrong at O3", mismatches);
          // A cached compile must reproduce the identical module and results.
          mismatches = run(compile_with(ShaderOption{.enable_cache = true}));
          check(mismatches == 0u)
              << luisa::format("{} BF16 value(s) are wrong through the shader cache", mismatches);
          mismatches = run(compile_with(ShaderOption{.enable_cache = true}));
          check(mismatches == 0u) << "the cached BF16 artifact does not reproduce the result";
          // A native AOT artifact of the same kernel must instantiate and run identically.
          {
              ScratchDirectory scratch;
              ScratchBinaryIO binary_io{scratch.path};
              DeviceConfig config;
              config.binary_io = &binary_io;
              static auto *aot_device = create_dx_device(&config);
              auto &aot = aot_device->device;
              auto file_name = luisa::string{"m4d2_bfloat16.dxil"};
              auto artifact = aot.compile(kernel, ShaderOption{.enable_cache = true,
                                                               .compile_only = true,
                                                               .name = file_name});
              check(artifact.compile_ok()) << "the BF16 AOT compile must succeed";
              check(!artifact.valid()) << "compile_only must not create a shader object";
              auto loaded = aot.template load_shader<1, Buffer<bfloat16>, Buffer<ushort>,
                                                     bfloat16, bfloat163>(file_name);
              check(loaded.valid()) << "load_shader must accept the BF16 artifact";
              auto aot_stream = aot.create_stream();
              auto values = aot.create_buffer<bfloat16>(count);
              auto bits = aot.create_buffer<ushort>(count);
              std::array<bfloat16, count> host_values{};
              std::array<ushort, count> host_bits{};
              aot_stream << loaded(values, bits, bfloat16{3.0f},
                                   bfloat163{bfloat16{0.5f}, bfloat16{2.0f}, bfloat16{-1.5f}})
                                .dispatch(1u)
                         << values.copy_to(luisa::span{host_values})
                         << bits.copy_to(luisa::span{host_bits})
                         << synchronize();
              auto aot_mismatches = 0u;
              for (auto index = 0u; index < count; ++index) {
                  if (index < 6u && host_values[index].bits() !=
                                        std::array<ushort, 6u>{0x3fc0u, 0x4040u, 0xbfc0u,
                                                               0x4000u, 0xbfc0u, 0x3f80u}[index]) {
                      ++aot_mismatches;
                  }
                  if (index < 7u && host_bits[index] !=
                                        std::array<ushort, 7u>{0x8000u, 0x7fc1u, 0x3f80u,
                                                               0x4000u, 0x7fc1u, 0xbfc0u,
                                                               0x4040u}[index]) {
                      ++aot_mismatches;
                  }
              }
              check(aot_mismatches == 0u)
                  << luisa::format("{} BF16 value(s) are wrong through the AOT artifact",
                                   aot_mismatches);
          }
      };
      // -----------------------------------------------------------------------
      // M2b-3. Local array with a dynamic index plus a thread-group array.
      auto case_dx_xir_m2b_local_and_shared_memory = [] {
          auto &device = shared_device().device;
          auto stream = device.create_stream();
          constexpr auto count = 64u;
          // `Local<float>` of eight elements is an `array<float, 8>` image, so the
          // dynamic index exercises the GEP + word-offset path; every thread owns
          // one `Shared<float>` slot, so the round trip needs no barrier.
          Kernel1D kernel = [](BufferFloat out, UInt seed) noexcept {
              Shared<float> smem{count};
              Local<float> local{8u};
              auto i = dispatch_x();
              for (auto j = 0u; j < 8u; j++) {
                  local[j] = (seed + i + j).cast<float>();
              }
              auto dynamic = (i * 3u + seed) % 8u;
              smem.write(i, local[dynamic]);
              out.write(i, smem.read(i) + local[(dynamic + 1u) % 8u]);
          };
          auto shader = device.compile(kernel);
          auto output = device.create_buffer<float>(count);
          luisa::vector<float> result(count);
          constexpr auto seed = 5u;
          stream << shader(output, seed).dispatch(count)
                 << output.copy_to(luisa::span{result})
                 << synchronize();
          auto mismatches = 0u;
          for (auto i = 0u; i < count; ++i) {
              auto dynamic = (i * 3u + seed) % 8u;
              auto first = static_cast<float>(seed + i + dynamic);
              auto second = static_cast<float>(seed + i + (dynamic + 1u) % 8u);
              if (!nearly_equal(result[i], first + second)) { mismatches++; }
          }
          check(mismatches == 0u)
              << luisa::format("{} local/shared values are wrong", mismatches);
      };

      // -----------------------------------------------------------------------
      // M2b-4. `ByteBuffer` scalar/struct/bool access at exact byte addresses.
      auto case_dx_xir_m2b_byte_buffer = [] {
          auto &device = shared_device().device;
          auto stream = device.create_stream();
          constexpr auto count = 16u;
          constexpr auto stride = 64u;
          // Record layout: `float` at byte 0, the 32-byte `M2bInner` at byte 16
          // (16-byte aligned, as the structure requires) and one `bool` at byte
          // 48, whose one-byte write must leave its neighbours intact.
          Kernel1D kernel = [stride](ByteBufferVar bytes) noexcept {
              auto i = dispatch_x();
              auto base = i * stride;
              auto scalar = bytes.read<float>(base);
              auto inner = bytes.read<M2bInner>(base + 16u);
              auto flag = bytes.read<bool>(base + 48u);
              bytes.write(base, scalar + 1.0f);
              inner.weight = inner.weight * 2.0f;
              bytes.write(base + 16u, inner);
              bytes.write(base + 48u, !flag);
          };
          auto shader = device.compile(kernel);
          auto buffer = device.create_byte_buffer(count * stride);
          luisa::vector<std::byte> host(count * stride, std::byte{0});
          luisa::vector<float> host_scalars(count);
          luisa::vector<M2bInner> host_inner(count);
          for (auto i = 0u; i < count; ++i) {
              host_scalars[i] = static_cast<float>(i) + 0.5f;
              host_inner[i].normal = make_float3(1.0f, 2.0f, 3.0f);
              host_inner[i].weight = static_cast<float>(i);
              auto base = i * stride;
              std::memcpy(host.data() + base, &host_scalars[i], sizeof(float));
              std::memcpy(host.data() + base + 16u, &host_inner[i], sizeof(M2bInner));
              auto flag = std::byte{0};
              std::memcpy(host.data() + base + 48u, &flag, 1u);
              auto sentinel = std::byte{0x7f};
              std::memcpy(host.data() + base + 49u, &sentinel, 1u);
          }
          luisa::vector<std::byte> result(count * stride);
          stream << buffer.copy_from(host.data())
                 << shader(buffer).dispatch(count)
                 << buffer.copy_to(result.data())
                 << synchronize();
          auto mismatches = 0u;
          for (auto i = 0u; i < count; ++i) {
              auto base = i * stride;
              auto scalar = float{};
              auto inner = M2bInner{};
              std::memcpy(&scalar, result.data() + base, sizeof(float));
              std::memcpy(&inner, result.data() + base + 16u, sizeof(M2bInner));
              auto flag = std::byte{0};
              auto sentinel = std::byte{0};
              std::memcpy(&flag, result.data() + base + 48u, 1u);
              std::memcpy(&sentinel, result.data() + base + 49u, 1u);
              auto ok = nearly_equal(scalar, host_scalars[i] + 1.0f) &&
                        std::to_integer<int>(flag) != 0 &&
                        std::to_integer<int>(sentinel) == 0x7f &&
                        nearly_equal(inner.weight, host_inner[i].weight * 2.0f) &&
                        inner.normal.x == 1.0f && inner.normal.y == 2.0f &&
                        inner.normal.z == 3.0f;
              if (!ok) { mismatches++; }
          }
          check(mismatches == 0u)
              << luisa::format("{} byte-buffer elements are wrong", mismatches);
      };

      // -----------------------------------------------------------------------
      // M2b-5. Direct `BUFFER_SIZE` / `BYTE_BUFFER_SIZE` from the `_Global` trailer
      // word, including a sub-view of the bound resource.
      auto case_dx_xir_m2b_buffer_size_queries = [] {
          auto &device = shared_device().device;
          auto stream = device.create_stream();
          constexpr auto count = 64u;
          Kernel1D typed_kernel = [](BufferFloat full, BufferFloat view,
                                     BufferUInt sizes) noexcept {
              sizes.write(0u, full.size());
              sizes.write(1u, view.size());
          };
          auto typed = device.compile(typed_kernel);
          auto full = device.create_buffer<float>(count);
          auto view = full.view(8u, 16u);
          auto sizes = device.create_buffer<uint>(4u);
          auto bytes = device.create_byte_buffer(count * 5u);
          luisa::vector<uint> host_sizes(4u, 0u);
          stream << typed(full, view, sizes).dispatch(1u)
                 << sizes.copy_to(luisa::span{host_sizes})
                 << synchronize();
          check(host_sizes[0] == count && host_sizes[1] == 16u)
              << luisa::format("BUFFER_SIZE reported ({}, {}) instead of ({}, {})",
                               host_sizes[0], host_sizes[1], count, 16u);
          // `BYTE_BUFFER_SIZE` has no DSL accessor; the exact-XIR host test
          // (`test_dxil_xir_layout_and_memory`) covers it directly.
          static_cast<void>(bytes);
      };

    // -----------------------------------------------------------------------
    // M3a-1. Bindless buffer/byte-buffer sizes and direct int/uint textures.
    // -----------------------------------------------------------------------
    auto case_dx_xir_m3a_bindless_size_and_int_textures = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        auto arr = device.create_bindless_array(8u);
        auto arr_buf_only = device.create_bindless_array(8u, BindlessSlotType::BUFFER_ONLY);
        auto bf_f32 = device.create_buffer<float>(37u);
        auto bf_u4 = device.create_buffer<uint4>(19u);
        luisa::vector<uint4> init_u4(19u);
        for (uint i = 0u; i < 19u; ++i) {
            init_u4[i] = make_uint4(i * 4u + 1u, i * 4u + 2u, i * 4u + 3u, i * 4u + 4u);
        }
        arr.emplace_on_update(2u, bf_f32);
        arr.emplace_on_update(5u, bf_u4);
        arr.emplace_on_update(6u, bf_u4.view(3u, 11u));
        arr_buf_only.emplace_on_update(1u, bf_f32);
        arr_buf_only.emplace_on_update(4u, bf_u4.view(3u, 11u));
        stream << bf_u4.copy_from(init_u4.data())
               << arr.update()
               << arr_buf_only.update()
               << synchronize();

        auto sizes_out = device.create_buffer<uint>(9u);
        auto read_out = device.create_buffer<uint4>(2u);
        auto img_int = device.create_image<int>(PixelStorage::INT4, 4u, 4u);
        auto img_uint = device.create_image<uint>(PixelStorage::INT4, 4u, 4u);
        auto tex_out = device.create_buffer<int4>(2u);

        Kernel1D size_kernel = [&](BindlessVar bindless, BindlessVar buf_only,
                                   BufferUInt out, BufferUInt4 reads) noexcept {
            out.write(0u, bindless.buffer<float>(2u).size());
            out.write(1u, bindless.buffer<uint4>(5u).size());
            out.write(2u, bindless.byte_buffer(2u).size());
            out.write(3u, bindless.byte_buffer(5u).size());
            out.write(4u, bindless.buffer<uint4>(6u).size());
            out.write(5u, bindless.byte_buffer(6u).size());
            out.write(6u, buf_only.buffer<float>(1u, true).size());
            out.write(7u, buf_only.buffer<uint4>(4u, true).size());
            out.write(8u, buf_only.byte_buffer(4u, true).size());
            reads.write(0u, bindless.buffer<uint4>(6u).read(0u));
            reads.write(1u, buf_only.buffer<uint4>(4u, true).read(0u));
        };
        Kernel2D write_tex_kernel = [&](ImageInt i_img, ImageUInt u_img) noexcept {
            auto p = dispatch_id().xy();
            i_img.write(p, make_int4(-cast<int>(p.x) - 1, cast<int>(p.y) + 10, -42, 77));
            u_img.write(p, make_uint4(p.x + 100u, p.y + 200u, 300u, 400u));
        };
        Kernel1D read_tex_kernel = [&](ImageInt i_img, ImageUInt u_img, BufferInt4 out) noexcept {
            auto iv = i_img.read(make_uint2(2u, 3u));
            auto uv = u_img.read(make_uint2(1u, 2u));
            auto isz = i_img.size();
            auto usz = u_img.size();
            out.write(0u, iv + make_int4(cast<int>(isz.x), cast<int>(isz.y), 0, 0));
            out.write(1u, make_int4(cast<int>(uv.x), cast<int>(uv.y),
                                    cast<int>(usz.x), cast<int>(usz.y)));
        };

        auto size_shader = device.compile(size_kernel);
        auto write_tex_shader = device.compile(write_tex_kernel);
        auto read_tex_shader = device.compile(read_tex_kernel);
        luisa::vector<uint> host_sizes(9u, 0u);
        luisa::vector<uint4> host_reads(2u, make_uint4(0u));
        luisa::vector<int4> host_tex(2u, make_int4(0));
        stream << size_shader(arr, arr_buf_only, sizes_out, read_out).dispatch(1u)
               << write_tex_shader(img_int, img_uint).dispatch(4u, 4u)
               << read_tex_shader(img_int, img_uint, tex_out).dispatch(1u)
               << sizes_out.copy_to(luisa::span{host_sizes})
               << read_out.copy_to(luisa::span{host_reads})
               << tex_out.copy_to(luisa::span{host_tex})
               << synchronize();
        check(host_sizes[0] == 37u) << luisa::format(
            "bindless buffer<float>.size() got {}, expected 37", host_sizes[0]);
        check(host_sizes[1] == 19u) << luisa::format(
            "bindless buffer<uint4>.size() got {}, expected 19", host_sizes[1]);
        check(host_sizes[2] == 37u * sizeof(float)) << luisa::format(
            "bindless byte_buffer.size() got {}, expected {}", host_sizes[2], 37u * sizeof(float));
        check(host_sizes[3] == 19u * sizeof(uint4)) << luisa::format(
            "bindless byte_buffer.size() got {}, expected {}", host_sizes[3], 19u * sizeof(uint4));
        check(host_sizes[4] == 11u) << luisa::format(
            "bindless buffer<uint4> view .size() got {}, expected 11", host_sizes[4]);
        check(host_sizes[5] == 11u * sizeof(uint4)) << luisa::format(
            "bindless byte_buffer view .size() got {}, expected {}", host_sizes[5], 11u * sizeof(uint4));
        check(host_sizes[6] == 37u) << luisa::format(
            "BUFFER_ONLY bindless buffer<float>.size() got {}, expected 37", host_sizes[6]);
        check(host_sizes[7] == 11u) << luisa::format(
            "BUFFER_ONLY bindless buffer<uint4> view .size() got {}, expected 11", host_sizes[7]);
        check(host_sizes[8] == 11u * sizeof(uint4)) << luisa::format(
            "BUFFER_ONLY bindless byte_buffer view .size() got {}, expected {}", host_sizes[8], 11u * sizeof(uint4));
        check(all(host_reads[0] == init_u4[3])) << luisa::format(
            "bindless buffer<uint4> view .read(0) got ({},{},{},{}), expected (13,14,15,16)",
            host_reads[0].x, host_reads[0].y, host_reads[0].z, host_reads[0].w);
        check(all(host_reads[1] == init_u4[3])) << luisa::format(
            "BUFFER_ONLY bindless buffer<uint4> view .read(0) got ({},{},{},{}), expected (13,14,15,16)",
            host_reads[1].x, host_reads[1].y, host_reads[1].z, host_reads[1].w);
        check(host_tex[0].x == 1 && host_tex[0].y == 17 && host_tex[0].z == -42 && host_tex[0].w == 77)
            << "direct Image<int> read/write/size mismatch";
        check(host_tex[1].x == 101 && host_tex[1].y == 202 && host_tex[1].z == 4 && host_tex[1].w == 4)
            << "direct Image<uint> read/write/size mismatch";
    };

    // -----------------------------------------------------------------------
    // M3c-1. GPU-authored indirect dispatch records: empty, single, multiple,
    // nonzero record offset, count clamping, an out-of-range record write, a zero
    // block size, and a target whose block size differs from the writer's.
    // -----------------------------------------------------------------------
    auto case_dx_xir_m3c_indirect_records = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        constexpr auto capacity = 4u;
        // The writer authors every record from the GPU. The record's block size is
        // the *target* block size, so the group count the writer derives is exactly
        // the number of groups the target must run.
        Kernel1D write_count = [](Var<IndirectDispatchBuffer> records,
                                  UInt count) noexcept {
            records->set_dispatch_count(count);
        };
        Kernel1D write_record = [](Var<IndirectDispatchBuffer> records, UInt offset,
                                   UInt3 block, UInt3 size, UInt kid) noexcept {
            records->set_kernel(offset, block, size, kid);
        };
        // Target with block size (8, 4, 1): `kernel_id()` selects the readback slot,
        // `dispatch_size()` must be the *logical* size of the record, `counters`
        // counts the threads that survive the logical-size guard and `groups` keeps
        // the largest `block_id()` seen per dimension, i.e. the exact physical group
        // count minus one.
        Kernel1D target_8x4 = [](BufferUInt meta, BufferUInt counters,
                                 BufferUInt groups) noexcept {
            set_block_size(8u, 4u, 1u);
            auto record = kernel_id();
            meta.write(record * 4u + 0u, dispatch_size().x);
            meta.write(record * 4u + 1u, dispatch_size().y);
            meta.write(record * 4u + 2u, dispatch_size().z);
            meta.write(record * 4u + 3u, record);
            counters.atomic(record).fetch_add(1u);
            groups.atomic(record * 3u + 0u).fetch_max(block_id().x);
            groups.atomic(record * 3u + 1u).fetch_max(block_id().y);
            groups.atomic(record * 3u + 2u).fetch_max(block_id().z);
        };
        // Target with block size (32, 1, 1): the same logical record must produce a
        // different physical group count.
        Kernel1D target_32x1 = [](BufferUInt meta, BufferUInt counters,
                                  BufferUInt groups) noexcept {
            set_block_size(32u, 1u, 1u);
            auto record = kernel_id();
            meta.write(record * 4u + 0u, dispatch_size().x);
            meta.write(record * 4u + 1u, dispatch_size().y);
            meta.write(record * 4u + 2u, dispatch_size().z);
            meta.write(record * 4u + 3u, record);
            counters.atomic(record).fetch_add(1u);
            groups.atomic(record * 3u + 0u).fetch_max(block_id().x);
            groups.atomic(record * 3u + 1u).fetch_max(block_id().y);
            groups.atomic(record * 3u + 2u).fetch_max(block_id().z);
        };
        auto count_shader = device.compile(write_count);
        auto record_shader = device.compile(write_record);
        auto target_8x4_shader = device.compile(target_8x4);
        auto target_32x1_shader = device.compile(target_32x1);

        auto records = device.create_indirect_dispatch_buffer(capacity);
        auto meta = device.create_buffer<uint>(4u * capacity);
        auto counters = device.create_buffer<uint>(capacity);
        auto groups = device.create_buffer<uint>(3u * capacity);
        std::array<uint, 4u * capacity> host_meta{};
        std::array<uint, capacity> host_counters{};
        std::array<uint, 3u * capacity> host_groups{};

        auto clear_and_readback = [&](auto &&body) {
            host_meta.fill(0u);
            host_counters.fill(0u);
            host_groups.fill(0u);
            stream << meta.copy_from(luisa::span{host_meta})
                   << counters.copy_from(luisa::span{host_counters})
                   << groups.copy_from(luisa::span{host_groups});
            body();
            stream << meta.copy_to(luisa::span{host_meta})
                   << counters.copy_to(luisa::span{host_counters})
                   << groups.copy_to(luisa::span{host_groups})
                   << synchronize();
        };
        // Threads that survive the logical-size guard: exactly the logical size, so
        // the dispatched record must cover every one of them.
        auto expected_executed = [](uint3 size) noexcept {
            return size.x == 0u || size.y == 0u || size.z == 0u ?
                       0u :
                       size.x * size.y * size.z;
        };
        // Physical group count of one dimension: the record's own block size.
        auto expected_groups = [](uint3 size, uint3 block) noexcept {
            auto groups_of = [](uint logical, uint extent) noexcept {
                return extent == 0u ? 0u : (logical + extent - 1u) / extent;
            };
            return make_uint3(groups_of(size.x, block.x),
                              groups_of(size.y, block.y),
                              groups_of(size.z, block.z));
        };
        // The `groups` buffer keeps `max(block_id)`, so a group count is proven by
        // `max + 1` for every dimension the record spans.
        auto check_group_counts = [&](uint32_t record, uint3 size, uint3 block) {
            auto expected = expected_groups(size, block);
            for (auto component = 0u; component < 3u; ++component) {
                auto observed = host_groups[record * 3u + component] + 1u;
                auto want = (&expected.x)[component];
                if (want == 0u) { continue; }
                check(observed == want)
                    << luisa::format("record {} dimension {} ran {} group(s), "
                                     "expected {}",
                                     record, component, observed, want);
            }
        };
        constexpr auto block_8x4 = make_uint3(8u, 4u, 1u);
        constexpr auto block_32x1 = make_uint3(32u, 1u, 1u);

        // (a) Empty: count == 0 dispatches nothing at all.
        clear_and_readback([&] {
            stream << count_shader(records, 0u).dispatch(1u)
                   << target_8x4_shader(meta, counters, groups).dispatch(records);
        });
        auto empty_threads = 0u;
        for (auto i = 0u; i < capacity; ++i) { empty_threads += host_counters[i]; }
        check(empty_threads == 0u)
            << luisa::format("an authored count of 0 dispatched {} thread(s)",
                             empty_threads);

        // (b) Single and multiple GPU-authored records, all with the (8,4,1) target.
        constexpr std::array<uint3, 4u> sizes_8x4{
            make_uint3(17u, 1u, 1u),// one partial x group
            make_uint3(16u, 4u, 1u),// exact groups
            make_uint3(65u, 9u, 3u),// partial in every dimension
            make_uint3(0u, 1u, 1u)};// nothing along x
        clear_and_readback([&] {
            stream << count_shader(records, 1u).dispatch(1u)
                   << record_shader(records, 0u, block_8x4, sizes_8x4[0], 0u).dispatch(1u)
                   << target_8x4_shader(meta, counters, groups).dispatch(records);
        });
        check(host_counters[0] == expected_executed(sizes_8x4[0]))
            << luisa::format("single record ran {} thread(s), expected {}",
                             host_counters[0],
                             expected_executed(sizes_8x4[0]));
        check_group_counts(0u, sizes_8x4[0], block_8x4);
        check(host_meta[0] == sizes_8x4[0].x && host_meta[1] == sizes_8x4[0].y &&
              host_meta[2] == sizes_8x4[0].z && host_meta[3] == 0u)
            << luisa::format("single record metadata ({}, {}, {}, {}) is wrong",
                             host_meta[0], host_meta[1], host_meta[2], host_meta[3]);
        for (auto i = 1u; i < capacity; ++i) { check(host_counters[i] == 0u); }

        clear_and_readback([&] {
            stream << count_shader(records, 3u).dispatch(1u);
            for (auto i = 0u; i < 3u; ++i) {
                stream << record_shader(records, i, block_8x4, sizes_8x4[i], i)
                              .dispatch(1u);
            }
            stream << target_8x4_shader(meta, counters, groups).dispatch(records);
        });
        for (auto i = 0u; i < 3u; ++i) {
            check(host_counters[i] == expected_executed(sizes_8x4[i]))
                << luisa::format("record {} ran {} thread(s), expected {}",
                                 i, host_counters[i],
                                 expected_executed(sizes_8x4[i]));
            check_group_counts(i, sizes_8x4[i], block_8x4);
            check(host_meta[4u * i + 0u] == sizes_8x4[i].x &&
                  host_meta[4u * i + 1u] == sizes_8x4[i].y &&
                  host_meta[4u * i + 2u] == sizes_8x4[i].z &&
                  host_meta[4u * i + 3u] == i)
                << luisa::format("record {} metadata is wrong", i);
        }
        check(host_counters[3] == 0u)
            << "a record past the authored count must not run";

        // (c) A nonzero record offset selects a single record.
        clear_and_readback([&] {
            stream << target_8x4_shader(meta, counters, groups).dispatch(records, 2u, 1u);
        });
        check(host_counters[2] == expected_executed(sizes_8x4[2]) &&
              host_counters[0] == 0u && host_counters[1] == 0u &&
              host_counters[3] == 0u)
            << luisa::format("record offset 2 dispatched ({}, {}, {}, {})",
                             host_counters[0], host_counters[1],
                             host_counters[2], host_counters[3]);

        // (d) Count clamping, an out-of-range record write and a zero block size.
        //     Records 0..2 keep their (b) content; the author asks for `capacity + 5`
        //     records and additionally writes a record past the buffer and one with
        //     an all-zero block along x.
        clear_and_readback([&] {
            stream << count_shader(records, capacity + 5u).dispatch(1u)
                   << record_shader(records, capacity + 3u, block_8x4,
                                    make_uint3(1024u, 1024u, 1024u), 3u)
                          .dispatch(1u)
                   << record_shader(records, 3u, make_uint3(0u, 1u, 1u),
                                    sizes_8x4[2], 3u)
                          .dispatch(1u)
                   << target_8x4_shader(meta, counters, groups).dispatch(records);
        });
        for (auto i = 0u; i < 3u; ++i) {
            check(host_counters[i] == expected_executed(sizes_8x4[i]))
                << luisa::format("clamped run lost record {} ({} thread(s))",
                                 i, host_counters[i]);
        }
        check(host_counters[3] == 0u)
            << "a zero block size must dispatch nothing";
        check(host_meta[12] == 0u && host_meta[13] == 0u && host_meta[14] == 0u &&
              host_meta[15] == 0u)
            << "the zero-block record must not have run";

        // (e) The same records on a target whose block size differs: the writer
        //     recomputes the physical group counts from *its* record block size, so
        //     the logical size still yields the exact thread count.
        clear_and_readback([&] {
            stream << count_shader(records, 2u).dispatch(1u)
                   << record_shader(records, 0u, block_32x1,
                                    make_uint3(65u, 3u, 2u), 0u)
                          .dispatch(1u)
                   << record_shader(records, 1u, block_32x1,
                                    make_uint3(1u, 1u, 1u), 1u)
                          .dispatch(1u)
                   << target_32x1_shader(meta, counters, groups).dispatch(records);
        });
        auto wide_size = make_uint3(65u, 3u, 2u);
        auto expected_wide = expected_executed(wide_size);
        check(host_counters[0] == expected_wide)
            << luisa::format("the (32,1,1) target ran {} thread(s), expected {}",
                             host_counters[0], expected_wide);
        check_group_counts(0u, wide_size, block_32x1);
        check(host_meta[0] == 65u && host_meta[1] == 3u && host_meta[2] == 2u &&
              host_meta[3] == 0u)
            << "the (32,1,1) target must see the logical dispatch size";
        check(host_counters[1] == expected_executed(make_uint3(1u, 1u, 1u)))
            << "a one-thread logical record must run exactly one thread";
        check_group_counts(1u, make_uint3(1u, 1u, 1u), block_32x1);

        // (f) A record count left at `capacity + 5` must never walk past the buffer:
        //     the shader clamps it, so the run still completes.
        clear_and_readback([&] {
            stream << count_shader(records, capacity + 5u).dispatch(1u)
                   << target_32x1_shader(meta, counters, groups).dispatch(records);
        });
        check(host_counters[0] == expected_wide)
            << "a clamped count must keep the first record intact";
    };

    // -----------------------------------------------------------------------
    // M3c-2. A callable taking `Var<IndirectDispatchBuffer>` (inlined into the
    // kernel) and a compile-time captured dispatch buffer.
    // -----------------------------------------------------------------------
    auto case_dx_xir_m3c_indirect_callable_and_captured = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        constexpr auto capacity = 2u;
        constexpr auto block = make_uint3(8u, 4u, 1u);
        constexpr auto logical = make_uint3(17u, 1u, 1u);
        Kernel1D target = [](BufferUInt meta, BufferUInt counters) noexcept {
            set_block_size(8u, 4u, 1u);
            auto record = kernel_id();
            meta.write(record * 4u + 0u, dispatch_size().x);
            meta.write(record * 4u + 1u, dispatch_size().y);
            meta.write(record * 4u + 2u, dispatch_size().z);
            meta.write(record * 4u + 3u, record);
            counters.atomic(record).fetch_add(1u);
        };
        // A callable whose parameter is the opaque dispatch buffer: it has no DXIL
        // function ABI, so the normalizer must inline it into the kernel.
        Callable<void(IndirectDispatchBuffer, uint, uint3, uint3, uint)> write_record =
            [](Var<IndirectDispatchBuffer> records, UInt offset, UInt3 size,
               UInt3 block_size, UInt kid) noexcept {
                records->set_kernel(offset, block_size, size, kid);
            };
        Kernel1D writer = [=](Var<IndirectDispatchBuffer> records) noexcept {
            records->set_dispatch_count(1u);
            write_record(records, 0u, logical, block, 0u);
        };
        auto writer_shader = device.compile(writer);
        auto target_shader = device.compile(target);

        auto records = device.create_indirect_dispatch_buffer(capacity);
        auto meta = device.create_buffer<uint>(4u * capacity);
        auto counters = device.create_buffer<uint>(capacity);
        std::array<uint, 4u * capacity> host_meta{};
        std::array<uint, capacity> host_counters{};
        stream << meta.copy_from(luisa::span{host_meta})
               << counters.copy_from(luisa::span{host_counters})
               << writer_shader(records).dispatch(1u)
               << target_shader(meta, counters).dispatch(records)
               << meta.copy_to(luisa::span{host_meta})
               << counters.copy_to(luisa::span{host_counters})
               << synchronize();
        // The logical size is the number of threads that pass the kernel guard.
        constexpr auto expected = logical.x * logical.y * logical.z;
        check(host_counters[0] == expected)
            << luisa::format("the callable-authored record ran {} thread(s), "
                             "expected {}",
                             host_counters[0], expected);
        check(host_meta[0] == logical.x && host_meta[1] == logical.y &&
              host_meta[2] == logical.z && host_meta[3] == 0u)
            << "the callable-authored record metadata is wrong";

        // A dispatch buffer captured at compile time: its slot capacity is part of
        // the binding, so the shader needs no `_Global` trailer word for it.
        auto captured = device.create_indirect_dispatch_buffer(capacity);
        Kernel1D captured_writer = [captured](UInt kid) noexcept {
            captured->set_dispatch_count(1u);
            captured->set_kernel(0u, make_uint3(8u, 4u, 1u),
                                 make_uint3(17u, 1u, 1u), kid);
        };
        auto captured_shader = device.compile(captured_writer);
        host_meta.fill(0u);
        host_counters.fill(0u);
        stream << meta.copy_from(luisa::span{host_meta})
               << counters.copy_from(luisa::span{host_counters})
               << captured_shader(1u).dispatch(1u)
               << target_shader(meta, counters).dispatch(captured)
               << meta.copy_to(luisa::span{host_meta})
               << counters.copy_to(luisa::span{host_counters})
               << synchronize();
        check(host_counters[1] == expected)
            << luisa::format("the captured dispatch buffer ran {} thread(s), "
                             "expected {}",
                             host_counters[1], expected);
        check(host_meta[4] == logical.x && host_meta[7] == 1u)
            << "the captured dispatch buffer bound a wrong record slot";
    };

    // -----------------------------------------------------------------------
    // M3c-3. A spilled UAV descriptor table (the root signature spills above 64
    // root dwords) with the dispatch buffer inside it: the bound view must span the
    // whole buffer, not `capacity / 4` elements.
    // -----------------------------------------------------------------------
    auto case_dx_xir_m3c_indirect_spilled_uav_table = [] {
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        constexpr auto buffer_count = 33u;
        constexpr auto capacity = 1u;
        std::array<Buffer<uint>, buffer_count> buffers{};
        for (auto i = 0u; i < buffer_count; ++i) {
            buffers[i] = device.create_buffer<uint>(4u);
        }
        // Every buffer is written, so the plan binds 33 UAVs (register 0..32) and the
        // dispatch buffer at register 33; above 64 root dwords the runtime spills
        // both tables into descriptor heaps.
        Kernel1D writer = [](Var<IndirectDispatchBuffer> records,
                             BufferUInt b00, BufferUInt b01, BufferUInt b02,
                             BufferUInt b03, BufferUInt b04, BufferUInt b05,
                             BufferUInt b06, BufferUInt b07, BufferUInt b08,
                             BufferUInt b09, BufferUInt b10, BufferUInt b11,
                             BufferUInt b12, BufferUInt b13, BufferUInt b14,
                             BufferUInt b15, BufferUInt b16, BufferUInt b17,
                             BufferUInt b18, BufferUInt b19, BufferUInt b20,
                             BufferUInt b21, BufferUInt b22, BufferUInt b23,
                             BufferUInt b24, BufferUInt b25, BufferUInt b26,
                             BufferUInt b27, BufferUInt b28, BufferUInt b29,
                             BufferUInt b30, BufferUInt b31,
                             BufferUInt b32) noexcept {
            records->set_dispatch_count(1u);
            records->set_kernel(0u, make_uint3(8u, 4u, 1u), make_uint3(17u, 1u, 1u), 0u);
            b00.write(0u, 0u);
            b01.write(0u, 1u);
            b02.write(0u, 2u);
            b03.write(0u, 3u);
            b04.write(0u, 4u);
            b05.write(0u, 5u);
            b06.write(0u, 6u);
            b07.write(0u, 7u);
            b08.write(0u, 8u);
            b09.write(0u, 9u);
            b10.write(0u, 10u);
            b11.write(0u, 11u);
            b12.write(0u, 12u);
            b13.write(0u, 13u);
            b14.write(0u, 14u);
            b15.write(0u, 15u);
            b16.write(0u, 16u);
            b17.write(0u, 17u);
            b18.write(0u, 18u);
            b19.write(0u, 19u);
            b20.write(0u, 20u);
            b21.write(0u, 21u);
            b22.write(0u, 22u);
            b23.write(0u, 23u);
            b24.write(0u, 24u);
            b25.write(0u, 25u);
            b26.write(0u, 26u);
            b27.write(0u, 27u);
            b28.write(0u, 28u);
            b29.write(0u, 29u);
            b30.write(0u, 30u);
            b31.write(0u, 31u);
            b32.write(0u, 32u);
        };
        Kernel1D target = [](BufferUInt meta, BufferUInt counters) noexcept {
            set_block_size(8u, 4u, 1u);
            meta.write(0u, dispatch_size().x);
            counters.atomic(0u).fetch_add(1u);
        };
        auto writer_shader = device.compile(writer);
        auto target_shader = device.compile(target);
        auto records = device.create_indirect_dispatch_buffer(capacity);
        auto meta = device.create_buffer<uint>(4u);
        auto counters = device.create_buffer<uint>(1u);
        std::array<uint, 4u> host_meta{};
        std::array<uint, 1u> host_counters{};
        luisa::vector<uint> host_values(buffer_count, 0xffffffffu);
        stream << meta.copy_from(luisa::span{host_meta})
               << counters.copy_from(luisa::span{host_counters})
               << writer_shader(records,
                                buffers[0], buffers[1], buffers[2], buffers[3],
                                buffers[4], buffers[5], buffers[6], buffers[7],
                                buffers[8], buffers[9], buffers[10], buffers[11],
                                buffers[12], buffers[13], buffers[14], buffers[15],
                                buffers[16], buffers[17], buffers[18], buffers[19],
                                buffers[20], buffers[21], buffers[22], buffers[23],
                                buffers[24], buffers[25], buffers[26], buffers[27],
                                buffers[28], buffers[29], buffers[30], buffers[31],
                                buffers[32])
                              .dispatch(1u)
               << target_shader(meta, counters).dispatch(records);
        for (auto i = 0u; i < buffer_count; ++i) {
            stream << buffers[i].view(0u, 1u).copy_to(luisa::span{&host_values[i], 1u});
        }
        stream << meta.copy_to(luisa::span{host_meta})
               << counters.copy_to(luisa::span{host_counters})
               << synchronize();
        auto mismatches = 0u;
        for (auto i = 0u; i < buffer_count; ++i) {
            if (host_values[i] != i) { ++mismatches; }
        }
        check(mismatches == 0u)
            << luisa::format("{} of {} spilled UAVs hold a wrong value",
                             mismatches, buffer_count);
        // The logical size (17, 1, 1) is what the kernel guard admits, so exactly 17
        // threads must reach the body; a wrong UAV view size would drop the record
        // and run none of them.
        constexpr auto expected = 17u;
        check(host_counters[0] == expected)
            << luisa::format("the spilled-table record ran {} thread(s), "
                             "expected {}",
                             host_counters[0], expected);
        check(host_meta[0] == 17u)
            << luisa::format("the spilled-table record reports dispatch_size.x = {}",
                             host_meta[0]);
    };

    // -----------------------------------------------------------------------
    // 7. The process must not load the external DXC compiler or validator.
    // -----------------------------------------------------------------------
    auto case_dx_xir_process_does_not_load_dxc = [] {
#if defined(_WIN32)
        // Creating a device and compiling a shader is what would load DXC on the
        // legacy route; do it first and only then audit the module list.
        auto &device = shared_device().device;
        auto stream = device.create_stream();
        Kernel1D kernel = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        auto shader = device.compile(kernel);
        auto output = device.create_buffer<float>(16u);
        luisa::vector<float> host(16u);
        stream << shader(output).dispatch(16u)
               << output.copy_to(luisa::span{host})
               << synchronize();
        check(GetModuleHandleA("dxcompiler.dll") == nullptr)
            << "the native XIR-to-DXIL path must never load dxcompiler.dll";
        check(GetModuleHandleA("dxil.dll") == nullptr)
            << "the native XIR-to-DXIL path must never load dxil.dll";
#else
        check(true) << "module audit is Windows-only";
#endif
    };

    // -----------------------------------------------------------------------
    // 8. `ShaderOption::native_include` fails closed, verified in a child process.
    // -----------------------------------------------------------------------
    auto case_dx_xir_native_include_rejected_in_child_process = [] {
        auto command = luisa::format("\"{}\" dx {} > NUL 2>&1",
                                     g_executable, k_native_include_probe);
#ifdef _WIN32
        // `system()` goes through `cmd /C`, which strips the outer quote pair.
        command = luisa::format("\"{}\"", command);
#endif
        auto status = std::system(command.c_str());
        check(status != 0)
            << "a kernel compiled with ShaderOption::native_include must abort";
    };

    // -----------------------------------------------------------------------
    // M4a-1. Native printing: every payload shape, the 1 MiB capacity clamp, a JIT
    // cache hit with printers, and an AOT round trip that persists the printer table.
    // -----------------------------------------------------------------------
    auto case_dx_xir_m4a_printing_and_aot_cache = [] {
        auto &device = shared_device().device;
        auto captured = std::make_shared<LogCapture>();
        auto stream = device.create_stream();
        stream.set_log_callback([captured](luisa::string_view message) noexcept {
            (*captured)(message);
        });

        // ---- 1. payload shapes -------------------------------------------------
        Kernel1D shapes = []() noexcept {
            set_block_size(64u);
            auto id = dispatch_x();
            $if (id == 0u) {
                device_log("m4a-0-arg");
                device_log("m4a-scalar {}", id);
                device_log("m4a-bool {} {}", id == 0u, 3.5f);
                device_log("m4a-64 {}", cast<uint64_t>(id) * 1000000007ull);
                device_log("m4a-half {}", half{0.5f});
                device_log("m4a-vector {}", make_int3(-1, 2, 3));
                device_log("m4a-matrix2 {}", make_float2x2(1.0f, 2.0f, 3.0f, 4.0f));
                device_log("m4a-matrix3 {}", make_float3x3(1.0f, 2.0f, 3.0f,
                                                         4.0f, 5.0f, 6.0f,
                                                         7.0f, 8.0f, 9.0f));
                device_log("m4a-matrix4 {}", make_float4x4(1.0f, 2.0f, 3.0f, 4.0f,
                                                         5.0f, 6.0f, 7.0f, 8.0f,
                                                         9.0f, 10.0f, 11.0f, 12.0f,
                                                         13.0f, 14.0f, 15.0f, 16.0f));
                Var<M4aPrinterStruct> padded;
                padded.lead = 0.5f;
                padded.matrix = make_float3x3(1.0f, 2.0f, 3.0f,
                                              4.0f, 5.0f, 6.0f,
                                              7.0f, 8.0f, 9.0f);
                padded.tail = make_float2(10.0f, 11.0f);
                device_log("m4a-padded {}", padded);
                Var<M4aPrinterMatrices> nested;
                nested.m[0] = make_float2x2(1.0f, 2.0f, 3.0f, 4.0f);
                nested.m[1] = make_float2x2(5.0f, 6.0f, 7.0f, 8.0f);
                nested.tail = make_float2(9.0f, 10.0f);
                device_log("m4a-nested {}", nested);
            };
            // A second site on another path keeps the registration order and the two
            // separate records honest.
            $if (id == 1u) {
                device_log("m4a-second-site {}", id + 41u);
            };
        };
        captured->clear();
        auto shapes_shader = device.compile(shapes);
        stream << shapes_shader().dispatch(2u) << synchronize();
        check(captured->count_prefix("m4a-") == 12u)
            << luisa::format("expected 12 print records, got {}",
                             captured->count_prefix("m4a-"));
        check(captured->contains_prefix("m4a-0-arg", "m4a-0-arg"))
            << "a zero-operand print record must decode";
        check(captured->contains_prefix("m4a-scalar ", "m4a-scalar 0"))
            << "a scalar print record must decode";
        check(captured->contains_prefix("m4a-bool ", "m4a-bool true 3.5"))
            << "bool and float print records must decode";
        check(captured->contains_prefix("m4a-64 ", "m4a-64 0"))
            << "a uint64 print record must decode";
        check(captured->contains_prefix("m4a-half ", "m4a-half 0.5"))
            << "a half print record must decode";
        check(captured->contains_prefix("m4a-vector ", "m4a-vector (-1, 2, 3)"))
            << "a vector print record must decode";
        check(captured->contains_prefix("m4a-matrix2 ", "m4a-matrix2 <(1, 2), (3, 4)>"))
            << "a 2x2 matrix print record must decode";
        check(captured->contains_prefix("m4a-matrix3 ",
                                        "m4a-matrix3 <(1, 2, 3), (4, 5, 6), (7, 8, 9)>"))
            << "a 3x3 matrix print record must decode";
        check(captured->contains_prefix("m4a-padded ",
                                        "m4a-padded {0.5, <(1, 2, 3), (4, 5, 6), "
                                        "(7, 8, 9)>, (10, 11)}"))
            << "a padded-structure print record must decode";
        check(captured->contains_prefix("m4a-nested ",
                                        "m4a-nested {[<(1, 2), (3, 4)>, "
                                        "<(5, 6), (7, 8)>], (9, 10)}"))
            << "a nested matrix-array print record must decode";
        check(captured->contains_prefix("m4a-second-site ", "m4a-second-site 42"))
            << "a second print site must register its own record";

        // ---- 2. the 1 MiB capacity clamp --------------------------------------
        // One record per invocation: `align16(max(16, 4) + 240)` = 256 bytes, so the
        // 1 MiB payload holds exactly 4096 records. 4200 invocations overrun the
        // capacity: the device must survive and the host must receive exactly the
        // 4096-record prefix.
        Kernel1D clamp = []() noexcept {
            set_block_size(256u);
            Var<M4aPrinterPayload> payload;
            $for (i, 15u) {
                payload.values[i] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
            };
            device_log("m4a-clamp {}", payload);
        };
        auto clamp_shader = device.compile(clamp);
        captured->clear();
        stream << clamp_shader().dispatch(4200u) << synchronize();
        check(captured->count_prefix("m4a-clamp") == 4096u)
            << luisa::format("the printer payload holds 4096 records, {} arrived",
                             captured->count_prefix("m4a-clamp"));

        // ---- 3. JIT cache hit with printers -----------------------------------
        // The cache identity covers the printer options, so a second compile of the
        // same kernel must reuse the artifact *including* its printer table.
        auto cached_a = device.compile(clamp, ShaderOption{.enable_cache = true});
        check(cached_a.valid());
        captured->clear();
        stream << cached_a().dispatch(8u) << synchronize();
        check(captured->count_prefix("m4a-clamp") == 8u)
            << luisa::format("the cached shader printed {} record(s), expected 8",
                             captured->count_prefix("m4a-clamp"));
        auto cached_b = device.compile(clamp, ShaderOption{.enable_cache = true});
        check(cached_b.valid());
        captured->clear();
        stream << cached_b().dispatch(8u) << synchronize();
        check(captured->count_prefix("m4a-clamp") == 8u)
            << "a cache hit must keep the printer table of the cached artifact";

        // ---- 4. AOT round trip with printers ----------------------------------
        ScratchDirectory scratch;
        ScratchBinaryIO binary_io{scratch.path};
        DeviceConfig config;
        config.binary_io = &binary_io;
        static auto *aot_device = create_dx_device(&config);
        auto &aot = aot_device->device;
        auto aot_stream = aot.create_stream();
        auto aot_captured = std::make_shared<LogCapture>();
        aot_stream.set_log_callback([aot_captured](luisa::string_view message) noexcept {
            (*aot_captured)(message);
        });
        Kernel1D aot_kernel = [](BufferFloat output, Float scale) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            device_log("m4a-aot id={} value={}", i, i.cast<float>() * scale);
            output.write(i, i.cast<float>() * scale);
        };
        auto file_name = luisa::string{"m4a_printers.dxil"};
        auto aot_shader = aot.compile(aot_kernel,
                                      ShaderOption{.enable_cache = true,
                                                   .compile_only = true,
                                                   .name = file_name});
        check(aot_shader.compile_ok()) << "the printer AOT compile must succeed";
        check(!aot_shader.valid()) << "compile_only must not create a shader object";
        auto artifact_path = scratch.path / std::filesystem::path{file_name.c_str()};
        check(std::filesystem::is_regular_file(artifact_path))
            << "the printer AOT artifact was not written";
        // The persisted artifact must carry the printer table: after `load_shader` the
        // device has to reproduce the exact record text.
        auto loaded = aot.load_shader<1, Buffer<float>, float>(file_name);
        check(loaded.valid()) << "load_shader must accept a printer artifact";
        constexpr auto aot_count = 4u;
        constexpr auto aot_scale = 2.5f;
        auto aot_output = aot.create_buffer<float>(aot_count);
        luisa::vector<float> aot_host(aot_count);
        aot_captured->clear();
        aot_stream << loaded(aot_output, aot_scale).dispatch(aot_count)
                   << aot_output.copy_to(luisa::span{aot_host})
                   << synchronize();
        check(aot_captured->contains_prefix("m4a-aot ", "m4a-aot id=0 value=0"))
            << "the AOT artifact must reproduce its printer output";
        auto aot_mismatches = 0u;
        for (auto i = 0u; i < aot_count; ++i) {
            if (!nearly_equal(aot_host[i], static_cast<float>(i) * aot_scale)) {
                ++aot_mismatches;
            }
        }
        check(aot_mismatches == 0u) << "the printer AOT shader produced wrong values";
    };

    // -----------------------------------------------------------------------
    // M4a-2. Debug assertions and debug out-of-range reporting.
    // -----------------------------------------------------------------------
    auto case_dx_xir_m4a_debug_assert_and_oob = [] {
        auto &device = shared_device().device;
        auto captured = std::make_shared<LogCapture>();
        auto stream = device.create_stream();
        stream.set_log_callback([captured](luisa::string_view message) noexcept {
            (*captured)(message);
        });
        auto debug_option = ShaderOption{.enable_debug_info = true};

        // ---- 1. a passing assertion is silent and keeps the trailing write ----
        {
            Kernel1D kernel = [](BufferUInt flag) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                device_assert(i < 4u, "only four threads");
                $if (i == 0u) { flag.write(0u, 7u); };
            };
            auto shader = device.compile(kernel, debug_option);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<uint> host{0u};
            captured->clear();
            stream << flag.copy_from(luisa::span{host})
                   << shader(flag).dispatch(4u)
                   << flag.copy_to(luisa::span{host})
                   << synchronize();
            check(host[0] == 7u) << "a passing assertion must not stop the invocation";
            check(!captured->contains("LC assert failed"))
                << "a passing assertion must stay silent";
        }

        // ---- 2. a failing assertion reports and aborts the invocation ----------
        {
            Kernel1D kernel = [](BufferUInt flag) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                device_assert(i < 4u, "only four threads");
                $if (i == 7u) { flag.write(0u, 12345u); };
            };
            auto shader = device.compile(kernel, debug_option);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<uint> host{0u};
            captured->clear();
            stream << flag.copy_from(luisa::span{host})
                   << shader(flag).dispatch(8u)
                   << flag.copy_to(luisa::span{host})
                   << synchronize();
            check(captured->contains("LC assert failed"))
                << "a failing assertion must be reported";
            check(captured->contains("only four threads"))
                << "the report must carry the authored message";
            check(host[0] == 0u) << "the invocation must abort before the trailing write";
        }

        // ---- 3. the release lowering is a semantic no-op -----------------------
        {
            Kernel1D kernel = [](BufferUInt flag) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                device_assert(i < 4u, "never checked in release");
                $if (i == 7u) { flag.write(0u, 12345u); };
            };
            auto shader = device.compile(kernel, ShaderOption{.enable_debug_info = false});
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<uint> host{0u};
            captured->clear();
            stream << flag.copy_from(luisa::span{host})
                   << shader(flag).dispatch(8u)
                   << flag.copy_to(luisa::span{host})
                   << synchronize();
            check(host[0] == 12345u)
                << "a release assertion must not change the result";
            check(!captured->contains("LC assert failed"))
                << "a release assertion must stay silent";
        }

#ifndef NDEBUG
        // ---- 4. the debug out-of-range checks ----------------------------------
        // Every case mirrors `test_out_of_range.cpp`: the violation is reported
        // through the printer and the invocation aborts before its trailing write.
        // (a) buffer read
        {
            Kernel1D kernel = [](BufferFloat b, BufferUInt flag) noexcept {
                set_block_size(64u);
                auto value = b.read(10u);
                flag.write(0u, 12345u);
                b.write(0u, value);
            };
            auto shader = device.compile(kernel, debug_option);
            auto buffer = device.create_buffer<float>(4u);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<float> host_values(4u, 42.0f);
            luisa::vector<uint> host_flag{0u};
            stream << buffer.copy_from(luisa::span{host_values})
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(buffer, flag).dispatch(1u)
                   << flag.copy_to(luisa::span{host_flag})
                   << synchronize();
            check(captured->contains("LC OOB access"))
                << "a buffer read OOB must be reported";
            check(host_flag[0] == 0u)
                << "the invocation must abort before the trailing write";
        }
        // (b) buffer write
        {
            Kernel1D kernel = [](BufferFloat b, BufferUInt flag) noexcept {
                set_block_size(64u);
                b.write(10u, 99.0f);
                flag.write(0u, 12345u);
            };
            auto shader = device.compile(kernel, debug_option);
            auto buffer = device.create_buffer<float>(4u);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<float> host_values(4u, 42.0f);
            luisa::vector<uint> host_flag{0u};
            stream << buffer.copy_from(luisa::span{host_values})
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(buffer, flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "a buffer write OOB must be reported";
        }
        // (c) byte buffer
        {
            Kernel1D kernel = [](ByteBufferVar bytes, BufferUInt flag) noexcept {
                set_block_size(64u);
                auto value = bytes.read<float>(64u);// the buffer holds 64 bytes
                flag.write(0u, 12345u);
                bytes.write(0u, value);
            };
            auto shader = device.compile(kernel, debug_option);
            auto bytes = device.create_byte_buffer(64u);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<std::byte> host_bytes(64u, std::byte{0});
            luisa::vector<uint> host_flag{0u};
            stream << bytes.copy_from(host_bytes.data())
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(bytes, flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "a byte-buffer read OOB must be reported";
        }
        // (d) local array
        {
            Kernel1D kernel = [](BufferUInt flag) noexcept {
                set_block_size(64u);
                ArrayVar<uint, 4u> values;
                $for (i, 4u) { values[i] = i + 1u; };
                auto index = dispatch_x() + 7u;// always out of range
                auto value = values[index];
                flag.write(0u, 12345u);
                flag.write(1u, value);
            };
            auto shader = device.compile(kernel, debug_option);
            auto flag = device.create_buffer<uint>(2u);
            luisa::vector<uint> host_flag(2u, 0u);
            stream << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "a local array OOB must be reported";
        }
        // (e) shared array
        {
            Kernel1D kernel = [](BufferUInt flag) noexcept {
                set_block_size(64u);
                Shared<uint> shared_values{4u};
                shared_values.write(dispatch_x(), dispatch_x() + 1u);
                auto value = shared_values.read(dispatch_x() + 100u);
                flag.write(0u, value);
            };
            auto shader = device.compile(kernel, debug_option);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<uint> host_flag{0u};
            stream << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "a shared array OOB must be reported";
        }
        // (f) bindless slot
        {
            Kernel1D kernel = [](BindlessVar bindless, BufferUInt flag) noexcept {
                set_block_size(64u);
                auto value = bindless.buffer<float>(5u).read(0u);// capacity 2
                flag.write(0u, 12345u);
                flag.write(1u, cast<uint>(value));
            };
            auto shader = device.compile(kernel, debug_option);
            auto small = device.create_buffer<float>(4u);
            auto bindless = device.create_bindless_array(2u);
            bindless.emplace_on_update(0u, small);
            auto flag = device.create_buffer<uint>(2u);
            luisa::vector<uint> host_flag(2u, 0u);
            stream << flag.copy_from(luisa::span{host_flag})
                   << bindless.update();
            captured->clear();
            stream << shader(bindless, flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "a bindless slot OOB must be reported";
        }
        // (g) an in-range access stays silent
        {
            Kernel1D kernel = [](BufferFloat b, BufferFloat out, BufferUInt flag) noexcept {
                set_block_size(64u);
                out.write(0u, b.read(2u));
                flag.write(0u, 12345u);
            };
            auto shader = device.compile(kernel, debug_option);
            auto buffer = device.create_buffer<float>(4u);
            auto out = device.create_buffer<float>(1u);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<float> host_values(4u, 0.0f);
            host_values[2] = 77.0f;
            luisa::vector<float> host_out{0.0f};
            luisa::vector<uint> host_flag{0u};
            stream << buffer.copy_from(luisa::span{host_values})
                   << out.copy_from(luisa::span{host_out})
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(buffer, out, flag).dispatch(1u)
                   << out.copy_to(luisa::span{host_out})
                   << flag.copy_to(luisa::span{host_flag})
                   << synchronize();
            check(nearly_equal(host_out[0], 77.0f)) << "an in-range read must succeed";
            check(host_flag[0] == 12345u) << "an in-range read must not abort";
            check(!captured->contains("LC OOB access")) << "an in-range read must be silent";
        }
        // (h) a violation inside a callable aborts the caller too
        {
            Callable inner = [](BufferFloat b, UInt index) noexcept {
                return b.read(index);
            };
            Kernel1D kernel = [&inner](BufferFloat b, BufferUInt flag) noexcept {
                set_block_size(64u);
                auto value = inner(b, 100u);
                flag.write(0u, 12345u);
                flag.write(1u, cast<uint>(value));
            };
            auto shader = device.compile(kernel, debug_option);
            auto buffer = device.create_buffer<float>(4u);
            auto flag = device.create_buffer<uint>(2u);
            luisa::vector<float> host_values(4u, 42.0f);
            luisa::vector<uint> host_flag(2u, 0u);
            stream << buffer.copy_from(luisa::span{host_values})
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(buffer, flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "a callable OOB must be reported";
        }
        // (i) a buffer atomic
        {
            Kernel1D kernel = [](BufferUInt b, BufferUInt flag) noexcept {
                set_block_size(64u);
                auto old = b.atomic(50u).fetch_add(1u);
                flag.write(0u, old + 1u);
            };
            auto shader = device.compile(kernel, debug_option);
            auto buffer = device.create_buffer<uint>(4u);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<uint> host_values(4u, 0u);
            luisa::vector<uint> host_flag{0u};
            stream << buffer.copy_from(luisa::span{host_values})
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(buffer, flag).dispatch(1u) << synchronize();
            check(captured->contains("LC OOB access"))
                << "an atomic OOB must be reported";
        }
        // (j) `add_debug_checks`: the AST-level guard generator reports a buffer OOB
        //     and a bad shift amount through the same printer path.
        {
            Kernel1D buffer_kernel = [](BufferFloat b, BufferUInt flag) noexcept {
                set_block_size(64u);
                auto value = b.read(1000u);
                flag.write(0u, 12345u);
                b.write(0u, value);
            };
            auto shader = device.compile(add_debug_checks(buffer_kernel), debug_option);
            auto buffer = device.create_buffer<float>(4u);
            auto flag = device.create_buffer<uint>(1u);
            luisa::vector<float> host_values(4u, 42.0f);
            luisa::vector<uint> host_flag{0u};
            stream << buffer.copy_from(luisa::span{host_values})
                   << flag.copy_from(luisa::span{host_flag});
            captured->clear();
            stream << shader(buffer, flag).dispatch(1u) << synchronize();
            check(captured->count_prefix("") != 0u)
                << "add_debug_checks must report the out-of-range buffer read";

            Kernel1D shift_kernel = [](BufferUInt flag) noexcept {
                set_block_size(64u);
                auto shifted = 1u << dispatch_x();
                flag.write(0u, shifted);
            };
            auto shift_shader = device.compile(add_debug_checks(shift_kernel), debug_option);
            auto shift_flag = device.create_buffer<uint>(1u);
            luisa::vector<uint> host_shift{0u};
            stream << shift_flag.copy_from(luisa::span{host_shift});
            captured->clear();
            stream << shift_shader(shift_flag).dispatch(64u) << synchronize();
            check(captured->count_prefix("") != 0u)
                << "add_debug_checks must report a shift amount >= the bit width";
        }
#endif
    };

    // -----------------------------------------------------------------------
 // M4b. Native autodiff on the real device: JIT, cache hit and AOT.
 // The kernel exercises every documented construct (arithmetic, trig,
 // `$if`/`$else`, a bounded `$for` loop, a `Callable` invoked inside the
 // scope, `detach` and an explicit `backward(loss, custom_grad)`) and the
 // test compares both gradient buffers with the analytical formula on
 // every lane.
 // -----------------------------------------------------------------------
 auto case_dx_xir_m4b_autodiff_jit_cache_and_aot = [] {
 // f(x, y) = branch + (k + 1)-weighted 4-term sum of x^3 + sin(x) * cos(y)
 //           + detach(x)
 //   branch = x * y  when x > 0, else x - y
 // The `$for` weights k + 1 in 1..4 sum to 10, so d/dx of the loop term is
 // 10 * 3 * x^2 = 30 * x^2, and the seed `backward(loss, 2)` doubles both
 // gradients:
 //   grad(x) = 2 * ([x > 0] * y + 30 * x^2 + cos(x) * cos(y))
 //   grad(y) = 2 * ([x > 0] * x - sin(x) * sin(y))
 Callable cubic = [](Float x) noexcept { return x * x * x; };
 auto count = 64u;
 Kernel1D kernel = [&](BufferFloat input, BufferFloat dx_out, BufferFloat dy_out) noexcept {
 set_block_size(64u);
 auto i = dispatch_x();
 auto x = input.read(i);
 auto y = input.read(i + count);
 $autodiff {
 requires_grad(x, y);
 auto detached = detach(x);
 auto branch = def(0.0f);
 $if (x > 0.0f) {
 branch = x * y;
 }
 $else {
 branch = x - y;
 };
 auto quad = cubic(x);
 auto acc = def(0.0f);
 $for (k, 4u) {
 acc = acc + quad * (k.cast<float>() + 1.0f);
 };
 auto loss = branch + acc + sin(x) * cos(y) + detached;
 backward(loss, def(2.0f));
 dx_out.write(i, grad(x));
 dy_out.write(i, grad(y));
 };
 };
 // Odd lanes have a negative `x` so both branch arms are executed.
 luisa::vector<float> host_input(count * 2u);
 for (auto i = 0u; i < count; ++i) {
 auto magnitude = 0.5f + 0.125f * static_cast<float>(i);
 host_input[i] = i % 2u == 0u ? -magnitude : magnitude;
 host_input[i + count] = 0.25f * static_cast<float>(i) - 4.0f;
 }
 auto run_and_check = [&](Device &device, Stream &stream, auto const &shader) {
 auto input = device.create_buffer<float>(count * 2u);
 auto dx_buffer = device.create_buffer<float>(count);
 auto dy_buffer = device.create_buffer<float>(count);
 luisa::vector<float> host_dx(count), host_dy(count);
 stream << input.copy_from(luisa::span{host_input})
 << shader(input, dx_buffer, dy_buffer).dispatch(count)
 << dx_buffer.copy_to(luisa::span{host_dx})
 << dy_buffer.copy_to(luisa::span{host_dy})
 << synchronize();
 auto mismatches = 0u;
 auto worst_error = 0.0;
 for (auto i = 0u; i < count; ++i) {
 auto x = static_cast<double>(host_input[i]);
 auto y = static_cast<double>(host_input[i + count]);
 auto branch_dx = x > 0.0 ? y : 1.0;
 auto branch_dy = x > 0.0 ? x : -1.0;
 auto expected_dx = 2.0 * (branch_dx + 30.0 * x * x +
 std::cos(x) * std::cos(y));
 auto expected_dy = 2.0 * (branch_dy - std::sin(x) * std::sin(y));
 auto error = std::max(std::abs(static_cast<double>(host_dx[i]) - expected_dx),
 std::abs(static_cast<double>(host_dy[i]) - expected_dy));
 auto tolerance = 1e-4 * std::max(1.0, std::max(std::abs(expected_dx),
 std::abs(expected_dy)));
 if (!std::isfinite(host_dx[i]) || !std::isfinite(host_dy[i]) ||
 error > tolerance) {
 ++mismatches;
 worst_error = std::max(worst_error, error);
 }
 }
 check(mismatches == 0u)
 << luisa::format("{} of {} autodiff lanes are wrong (worst error {})",
 mismatches, count, worst_error);
 };
 auto &device = shared_device().device;
 auto stream = device.create_stream();
 // ---- 1. JIT -------------------------------------------------------------
 auto shader = device.compile(kernel);
 check(shader.valid()) << "the native autodiff shader must compile";
 run_and_check(device, stream, shader);
 // ---- 2. cache hit: the same kernel and options reuse the artifact -------
 auto cached_a = device.compile(kernel, ShaderOption{.enable_cache = true});
 check(cached_a.valid());
 run_and_check(device, stream, cached_a);
 auto cached_b = device.compile(kernel, ShaderOption{.enable_cache = true});
 check(cached_b.valid());
 run_and_check(device, stream, cached_b);
 // ---- 3. native AOT: compile-only artifact, then `load_shader` -----------
 ScratchDirectory scratch;
 ScratchBinaryIO binary_io{scratch.path};
 DeviceConfig config;
 config.binary_io = &binary_io;
 static auto *aot_device = create_dx_device(&config);
 auto &aot = aot_device->device;
 auto aot_stream = aot.create_stream();
 auto file_name = luisa::string{"m4b_autodiff.dxil"};
 auto aot_shader = aot.compile(kernel,
 ShaderOption{.enable_cache = true,
 .compile_only = true,
 .name = file_name});
 check(aot_shader.compile_ok()) << "the native autodiff AOT compile must succeed";
 check(!aot_shader.valid()) << "compile_only must not create a shader object";
 auto artifact_path = scratch.path / std::filesystem::path{file_name.c_str()};
 check(std::filesystem::is_regular_file(artifact_path))
 << "the autodiff AOT artifact was not written";
 auto loaded = aot.load_shader<1, Buffer<float>, Buffer<float>, Buffer<float>>(file_name);
 check(loaded.valid()) << "load_shader must accept the autodiff artifact";
 run_and_check(aot, aot_stream, loaded);
 };

 // Run every case here, while all runtime/backend statics are alive: the cases
    // own real devices, and destroying them from a static destructor is
    // order-dependent.
    auto run_case = [](char const *name, auto const &body) {
        auto failures_before = g_failures;
        body();
        auto failures = g_failures - failures_before;
        LUISA_INFO("{}: {}", name, failures == 0u ? "PASSED" : "FAILED");
        return failures;
    };
    size_t failed_cases = 0u;
    failed_cases += run_case("dx_xir_jit_scalar_dispatch_sizes", case_dx_xir_jit_scalar_dispatch_sizes) != 0u;
    failed_cases += run_case("dx_xir_jit_vector_buffers_and_uniforms", case_dx_xir_jit_vector_buffers_and_uniforms) != 0u;
    failed_cases += run_case("dx_xir_jit_if_else_control_flow", case_dx_xir_jit_if_else_control_flow) != 0u;
    failed_cases += run_case("dx_xir_jit_loops_switch_callables", case_dx_xir_jit_loops_switch_callables) != 0u;
    failed_cases += run_case("dx_xir_jit_cache_hit_runs_twice", case_dx_xir_jit_cache_hit_runs_twice) != 0u;
    failed_cases += run_case("dx_xir_aot_artifact_round_trip", case_dx_xir_aot_artifact_round_trip) != 0u;
    failed_cases += run_case("dx_xir_m2b_struct_and_wide_buffers", case_dx_xir_m2b_struct_and_wide_buffers) != 0u;
    failed_cases += run_case("dx_xir_m2b_adjacent_bool_writes", case_dx_xir_m2b_adjacent_bool_writes) != 0u;
        failed_cases += run_case("dx_xir_m4d1_byte_buffers", case_dx_xir_m4d1_byte_buffers) != 0u;
        failed_cases += run_case("dx_xir_m4d2_bfloat16", case_dx_xir_m4d2_bfloat16) != 0u;
    failed_cases += run_case("dx_xir_m2b_local_and_shared_memory", case_dx_xir_m2b_local_and_shared_memory) != 0u;
    failed_cases += run_case("dx_xir_m2b_byte_buffer", case_dx_xir_m2b_byte_buffer) != 0u;
    failed_cases += run_case("dx_xir_m2b_buffer_size_queries", case_dx_xir_m2b_buffer_size_queries) != 0u;
    failed_cases += run_case("dx_xir_m3a_bindless_size_and_int_textures", case_dx_xir_m3a_bindless_size_and_int_textures) != 0u;
    failed_cases += run_case("dx_xir_m3c_indirect_records", case_dx_xir_m3c_indirect_records) != 0u;
    failed_cases += run_case("dx_xir_m3c_indirect_callable_and_captured", case_dx_xir_m3c_indirect_callable_and_captured) != 0u;
    failed_cases += run_case("dx_xir_m3c_indirect_spilled_uav_table", case_dx_xir_m3c_indirect_spilled_uav_table) != 0u;
    failed_cases += run_case("dx_xir_m4a_printing_and_aot_cache", case_dx_xir_m4a_printing_and_aot_cache) != 0u;
    failed_cases += run_case("dx_xir_m4a_debug_assert_and_oob", case_dx_xir_m4a_debug_assert_and_oob) != 0u;
      failed_cases += run_case("dx_xir_m4b_autodiff_jit_cache_and_aot", case_dx_xir_m4b_autodiff_jit_cache_and_aot) != 0u;
    failed_cases += run_case("dx_xir_m4c_accel_instances", case_dx_xir_m4c_accel_instances) != 0u;
 failed_cases += run_case("dx_xir_m4c_direct_traces", case_dx_xir_m4c_direct_traces) != 0u;
 failed_cases += run_case("dx_xir_m4c_stateful_traverse", case_dx_xir_m4c_stateful_traverse) != 0u;
     failed_cases += run_case("dx_xir_or_composed_mask", case_dx_xir_or_composed_mask) != 0u;
    failed_cases += run_case("dx_xir_hlsl_extensions_are_absent", case_dx_xir_hlsl_extensions_are_absent) != 0u;
    failed_cases += run_case("dx_xir_process_does_not_load_dxc", case_dx_xir_process_does_not_load_dxc) != 0u;
    failed_cases += run_case("dx_xir_native_include_rejected_in_child_process", case_dx_xir_native_include_rejected_in_child_process) != 0u;
    LUISA_INFO("{} assertion(s), {} failure(s), {} of 26 case(s) failed",
               g_assertions, g_failures, failed_cases);
    return g_failures == 0u ? 0 : 1;
}
