// One-release compatibility: the standalone SIMD CPU backend was merged into
// the fallback backend, so create_device("simd") must transparently resolve to
// the fallback device while "simd" disappears from the installed backend list.
#include <algorithm>
#include <cstring>

#include <luisa/backends/ext/fallback_config_ext.h>
#include <luisa/core/logging.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/rhi/device_execution_info.h>

#include "ut/ut.hpp"

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    auto exe = (argc > 0 && argv[0] != nullptr) ? argv[0] : "test_fallback_simd_alias";
    Context context{exe};

    auto installed = context.installed_backends();
    auto has_fallback = std::find(installed.begin(), installed.end(), "fallback") != installed.end();
    auto has_simd = std::find(installed.begin(), installed.end(), "simd") != installed.end();
    expect(has_fallback) << "the unified CPU backend must be installed as 'fallback'";
    expect(!has_simd) << "'simd' must not appear in installed_backends()";

    using Model = DeviceExecutionInfo::Model;
    expect(Context::backend_execution_model("fallback") == Model::VECTOR_CPU)
        << "fallback must report the VECTOR_CPU execution model";
    expect(Context::backend_execution_model("simd") == Model::VECTOR_CPU)
        << "the deprecated 'simd' name must resolve to the VECTOR_CPU model";

    if (!has_fallback) { return 1; }

    expect(context.backend_device_names("simd") ==
           context.backend_device_names("fallback"))
        << "'simd' must report the same devices as 'fallback'";

    DeviceConfig config{};
    config.extension = luisa::make_unique<FallbackDeviceConfigExt>(
        /*warp_width=*/4u, /*worker_count=*/2u);
    auto device = context.create_device("simd", &config);
    expect(device.backend_name() == "fallback")
        << "a device created through the 'simd' alias must report backend_name() == 'fallback'";
    expect(device.compute_warp_size() == 4u)
        << "FallbackDeviceConfigExt must reach the device through the alias";

    auto info = DeviceExecutionInfo::decode(device.query(DeviceExecutionInfo::query_name));
    expect(info.has_value()) << "fallback must answer the execution_info.v1 query";
    if (info) {
        expect(info->model == Model::VECTOR_CPU)
            << "execution_info.v1 must decode to VECTOR_CPU";
    }

    // Smoke test the aliased device with a real dispatch.
    constexpr auto count = 64u;
    auto buffer = device.create_buffer<uint>(count);
    Kernel1D kernel = [](BufferUInt output) noexcept {
        output.write(dispatch_id().x, dispatch_id().x * 3u + 1u);
    };
    auto shader = device.compile(kernel);
    auto stream = device.create_stream();
    luisa::vector<uint> host(count, 0u);
    stream << shader(buffer).dispatch(count)
           << buffer.copy_to(luisa::span{host})
           << synchronize();

    auto ok = true;
    for (auto i = 0u; i < count; i++) {
        ok &= host[i] == i * 3u + 1u;
    }
    expect(ok) << "dispatch through the aliased fallback device produced wrong results";
    return 0;
}
