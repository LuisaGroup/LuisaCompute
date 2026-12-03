// Repro test for the NVIDIA D3D12 driver bug claimed in
//   src/ext/dxil_builder/vendor/lib/Transforms/Scalar/HoistConstantArray.cpp:179
//
//   "D3D12 drivers (e.g. NVIDIA) can mis-lay-out or compact constant global
//    arrays that contain `undef` elements."
//
// The workaround under test zero-fills `undef` slots (e.g. the padding words
// of float3 array elements, or never-written slots of a partially initialized
// local array) before HoistConstantArray materializes the global constant
// array. This test bypasses that *patched* pass: it compiles HLSL with the
// unpatched SDK DXC (SDKs/dx_sdk_*/dxcompiler.dll), which hoists a partially
// initialized local array into
//   @table.hca = internal unnamed_addr constant [4 x float]
//       [float 1.0, float undef, float 3.0, float undef]
// then runs the shader on the raw D3D12 driver and checks that the *defined*
// slots come back with their exact values. A fully-initialized control array
// validates the harness. If the driver mis-lays-out/compacts the undef array,
// the defined slots read back wrong values and the test fails -- meaning the
// bug reproduces and the workaround must stay.
//
// The test is Windows-only, needs an NVIDIA adapter, and self-skips (passes
// with a warning) when either is missing. It deliberately uses no Luisa
// runtime/backend code: those layers contain the workaround under test.

#include "ut/ut.hpp"

#if defined(_WIN32)

#include "repro/repro_nv_common.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

using namespace luisa;
using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa::test::nvrepro;

namespace {

constexpr uint32_t kThreadCount = 64u;

// Partially initialized local array + dynamic index: the exact frontend shape
// HoistConstantArray was written for. Slots 1 and 3 become `undef`.
constexpr const char *kTriggerHlsl = R"(
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float table[4];
    table[0] = 1.0f;
    table[2] = 3.0f;
    float v = table[tid.x & 3u];
    output.Store(tid.x * 4u, asuint(v));
}
)";

// Same shape, fully initialized: no undef slots, must always work.
constexpr const char *kControlHlsl = R"(
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float table[4];
    table[0] = 10.0f;
    table[1] = 20.0f;
    table[2] = 30.0f;
    table[3] = 40.0f;
    float v = table[tid.x & 3u];
    output.Store(tid.x * 4u, asuint(v));
}
)";

// The "padding words of float3 array elements" case from the comment: 16-byte
// elements with only the xyz lanes written, so lane 3 of every hoisted
// element stays undef. (A plain `float3 table[4]` initializer does NOT work
// here: current DXC scalarizes it into three fully-written per-component
// arrays, so no undef is ever produced.)
constexpr const char *kFloat3Hlsl = R"(
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float4 table[4];
    table[0].xyz = float3(1.0f, 2.0f, 3.0f);
    table[1].xyz = float3(4.0f, 5.0f, 6.0f);
    table[2].xyz = float3(7.0f, 8.0f, 9.0f);
    table[3].xyz = float3(10.0f, 11.0f, 12.0f);
    float3 v = table[tid.x & 3u].xyz;
    output.Store3(tid.x * 16u, asuint(v));
}
)";

// Runs a compute shader that writes `dwords_per_thread` dwords per thread to
// a root UAV and returns the dwords, or std::nullopt on harness failure.
[[nodiscard]] std::optional<std::vector<uint32_t>>
run_uav_writer(ID3D12Device *device, CommandContext &cmd,
               const CompileOutput &shader, uint32_t dispatch_threads,
               uint32_t dwords_per_thread) {
    D3D12_ROOT_PARAMETER param{};
    param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    param.Descriptor.ShaderRegister = 0;// u0
    param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    auto root = create_root_signature(device, &param, 1);
    if (!root) { return std::nullopt; }
    HRESULT hr = S_OK;
    auto pso = create_compute_pso(device, root.Get(), shader.container.data(),
                                  shader.container.size(), hr);
    if (!pso) { return std::nullopt; }

    uint64_t byte_size = static_cast<uint64_t>(dispatch_threads) *
                         dwords_per_thread * sizeof(uint32_t);
    auto output = create_committed_buffer(
        device, byte_size, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!output) { return std::nullopt; }

    cmd.begin();
    cmd.list->SetComputeRootSignature(root.Get());
    cmd.list->SetPipelineState(pso.Get());
    cmd.list->SetComputeRootUnorderedAccessView(0, output->GetGPUVirtualAddress());
    cmd.list->Dispatch((dispatch_threads + 63u) / 64u, 1, 1);
    if (!cmd.submit_and_wait(device)) { return std::nullopt; }

    auto bytes = readback_buffer(device, cmd, output.Get(), byte_size,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    std::vector<uint32_t> values(static_cast<size_t>(dispatch_threads) * dwords_per_thread);
    std::memcpy(values.data(), bytes.data(),
                std::min(bytes.size(), values.size() * sizeof(uint32_t)));
    return values;
}

[[nodiscard]] bool float_eq_bits(uint32_t bits, float expected) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value == expected;
}

// The `.hca` global initializer line, when hoisting happened.
[[nodiscard]] std::string hca_initializer_line(const std::string &disassembly) {
    auto pos = disassembly.find(".hca = internal");
    if (pos == std::string::npos) { return {}; }
    auto end = disassembly.find('\n', pos);
    return disassembly.substr(pos, end == std::string::npos ? end : end - pos);
}

struct Fixture {
    DxcSession dxc;
    std::optional<DeviceContext> device;
    CommandContext cmd;

    [[nodiscard]] bool ready() {
        if (!dxc.load()) { return false; }
        device = create_nvidia_device();
        if (!device) { return false; }
        if (!cmd.init(device->device.Get())) { return false; }
        return true;
    }
};

void run_case(Fixture &fx, const char *name, const char *hlsl,
              bool expect_undef, const std::vector<std::pair<uint32_t, float>> &expected_slots,
              uint32_t stride_dwords, uint32_t dispatch_threads) {
    auto compiled = fx.dxc.compile(hlsl, L"main", L"cs_6_0");
    expect(compiled.ok()) << name << ": HLSL must compile: " << compiled.errors.c_str();
    if (!compiled.ok()) { return; }

    auto initializer = hca_initializer_line(compiled.disassembly);
    if (expect_undef) {
        if (initializer.empty() || initializer.find("undef") == std::string::npos) {
            LUISA_WARNING("nvrepro: [{}] this DXC did not hoist an undef constant "
                          "array (initializer: {}); driver check inconclusive",
                          name, initializer.c_str());
            return;
        }
        LUISA_INFO("nvrepro: [{}] driver-hostile initializer: {}", name, initializer.c_str());
    }

    auto values = run_uav_writer(fx.device->device.Get(), fx.cmd, compiled,
                                 dispatch_threads, stride_dwords);
    expect(values.has_value()) << name << ": dispatch must succeed";
    if (!values) { return; }

    bool all_match = true;
    for (uint32_t i = 0; i < dispatch_threads; ++i) {
        uint32_t slot = i & 3u;
        for (const auto &[expected_slot, expected_value] : expected_slots) {
            if (slot != expected_slot) { continue; }
            uint32_t bits = (*values)[i * stride_dwords];
            if (!float_eq_bits(bits, expected_value)) {
                LUISA_WARNING("nvrepro: [{}] thread {} slot {}: got bits {:#010x}, "
                              "expected {} -- driver mis-laid-out the undef array",
                              name, i, slot, bits, expected_value);
                all_match = false;
            }
        }
    }
    expect(all_match) << name << ": defined slots of the constant array must "
                         "survive the driver unchanged";
    expect(device_alive(fx.device->device.Get()))
        << name << ": device must survive the dispatch";
}

void reg_all(Fixture &fx) {
    "nv_undef_const_array_control"_test = [&fx] {
        // Fully initialized: values 10/20/30/40 must round-trip exactly.
        run_case(fx, "control", kControlHlsl, false,
                 {{0u, 10.0f}, {1u, 20.0f}, {2u, 30.0f}, {3u, 40.0f}}, 1u, kThreadCount);
    };
    "nv_undef_const_array_trigger"_test = [&fx] {
        // Slots 1/3 are undef; the driver must still honor slots 0 and 2.
        run_case(fx, "trigger", kTriggerHlsl, true,
                 {{0u, 1.0f}, {2u, 3.0f}}, 1u, kThreadCount);
    };
    "nv_undef_const_array_float3_padding"_test = [&fx] {
        auto compiled = fx.dxc.compile(kFloat3Hlsl, L"main", L"cs_6_0");
        expect(compiled.ok()) << "float3: HLSL must compile: " << compiled.errors.c_str();
        if (!compiled.ok()) { return; }
        auto initializer = hca_initializer_line(compiled.disassembly);
        if (initializer.empty() || initializer.find("undef") == std::string::npos) {
            LUISA_WARNING("nvrepro: [float3] this DXC did not hoist an undef-padded "
                          "constant array (initializer: {}); driver check inconclusive",
                          initializer.c_str());
            return;
        }
        LUISA_INFO("nvrepro: [float3] driver-hostile initializer: {}", initializer.c_str());
        auto values = run_uav_writer(fx.device->device.Get(), fx.cmd, compiled,
                                     kThreadCount, 4u);
        expect(values.has_value()) << "float3: dispatch must succeed";
        if (!values) { return; }
        const std::array<std::array<float, 3>, 4> expected{{
            {1.0f, 2.0f, 3.0f},
            {4.0f, 5.0f, 6.0f},
            {7.0f, 8.0f, 9.0f},
            {10.0f, 11.0f, 12.0f}}};
        bool all_match = true;
        for (uint32_t i = 0; i < kThreadCount; ++i) {
            uint32_t slot = i & 3u;
            for (uint32_t lane = 0; lane < 3u; ++lane) {
                if (!float_eq_bits((*values)[i * 4u + lane], expected[slot][lane])) {
                    LUISA_WARNING("nvrepro: [float3] thread {} slot {} lane {} "
                                  "mismatch -- driver mis-laid-out the padded array",
                                  i, slot, lane);
                    all_match = false;
                }
            }
        }
        expect(all_match) << "float3: xyz lanes of every element must survive "
                             "the driver unchanged";
        expect(device_alive(fx.device->device.Get()))
            << "float3: device must survive the dispatch";
    };
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    Fixture fx;
    if (!fx.ready()) {
        LUISA_WARNING("nvrepro: prerequisites missing (DX SDK or NVIDIA GPU); "
                      "all cases skip");
        return 0;
    }
    reg_all(fx);
    fx.cmd.shutdown();
    return 0;
}

#else// !_WIN32

int main() {
    return 0;// Windows-only repro; nothing to do on this platform.
}

#endif
