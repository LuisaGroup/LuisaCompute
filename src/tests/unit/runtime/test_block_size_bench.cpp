// GPU thread-group (block) size benchmark.
//
// Sweeps block sizes / shapes for 8 kernel archetypes while keeping the total
// amount of work constant, so only the group size varies:
//   1. elementwise    - float4 saxpy, memory-bound
//   2. block_reduction - shared-memory tree reduction, barrier-heavy
//   3. gemm_tile      - tiled SGEMM with shared-memory staging (2D + 1D shapes)
//   4. warp_reduce    - warp-level warp_active_sum reduction
//   5. divergent      - irregular per-thread loop counts (load balancing)
//   6. register_heavy - high register pressure (may fail to launch)
//   7. histogram      - global atomics vs shared-memory privatization
//   8. image_2d       - 2D write patterns, shape-not-size effects
//
// Usage: test_block_size_bench <backend> [--device-index N]
// Results are appended to <repo>/benchmark_results/<backend>_block_size_bench.csv
// and printed as markdown tables. Any correctness failure exits non-zero.

#include "ut/ut.hpp"
#include "test_device.h"
#include "kernel_profile_corpus.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::kernel_profile;

int main(int argc, char *argv[]) {
    const char *exe = (argc > 0 && argv && argv[0]) ? argv[0] : luisa::test::safe_argv0();
    if (argc <= 1 || argv[1] == nullptr || argv[1][0] == '\0') {
        luisa::test::print_device_usage(exe);
        return 1;
    }
    std::string backend = argv[1];

    // Optional --device-index N override.
    int device_index_override = -1;
    for (int i = 2; i < argc; ++i) {
        if (luisa::string_view{argv[i]} == "--device-index" && i + 1 < argc) {
            device_index_override = std::atoi(argv[i + 1]);
        }
    }

    Context context{exe};
    auto names = context.backend_device_names(backend);
    LUISA_INFO("Backend '{}' reports {} hardware device(s):", backend, names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        LUISA_INFO("  [{}] {}", i, names[i]);
    }

    uint32_t device_index = 0;
    if (device_index_override >= 0) {
        device_index = static_cast<uint32_t>(device_index_override);
        LUISA_INFO("Device index overridden by CLI: {}", device_index);
    } else {
        for (size_t i = 0; i < names.size(); ++i) {
            std::string lower{names[i]};
            luisa::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            if (is_discrete_gpu_name(lower)) {
                device_index = static_cast<uint32_t>(i);
                break;
            }
        }
    }
    if (device_index >= names.size() && !names.empty()) {
        LUISA_WARNING("Device index {} out of range; falling back to 0.", device_index);
        device_index = 0;
    }

    DeviceConfig config{};
    config.device_index = device_index;
    auto device = context.create_device(backend, &config);
    if (!device) {
        LUISA_ERROR("Failed to create device '{}' index {}.", backend,
                    device_index);
    }
    std::string device_name = names.empty() ? "unknown"
                                            : std::string{names[device_index]};
    LUISA_INFO("Selected device [{}]: {}", device_index, device_name);
    LUISA_INFO("Backend warp size: {}", device.compute_warp_size());

    auto stream = device.create_stream();
    BenchContext bc{device, stream, backend, device_name};
    {
        std::error_code ec;
        luisa::filesystem::create_directories(k_results_dir, ec);
        auto csv_path = luisa::filesystem::path{k_results_dir} /
                        (backend + "_block_size_bench.csv");
        bc.csv.open(csv_path, std::ios::trunc);
        if (bc.csv) {
            bc.csv << "backend,device,case,shape,block_size,ms_per_dispatch,"
                      "throughput,unit,iterations,correctness\n";
            bc.csv.flush();
        } else {
            LUISA_WARNING("Failed to open CSV file: {}", csv_path.string());
        }
    }

    LUISA_INFO("=== Case 1: elementwise ===");
    case_elementwise<32>(bc);
    case_elementwise<64>(bc);
    case_elementwise_partial<128, 100>(bc);// DSL requires multiple-of-32
    case_elementwise<128>(bc);
    case_elementwise<256>(bc);
    case_elementwise<512>(bc);
    case_elementwise<1024>(bc);

    LUISA_INFO("=== Case 2: block_reduction ===");
    case_block_reduction<32>(bc);
    case_block_reduction<64>(bc);
    case_block_reduction<128>(bc);
    case_block_reduction<256>(bc);
    case_block_reduction<512>(bc);
    case_block_reduction<1024>(bc);

    LUISA_INFO("=== Case 3: gemm_tile ===");
    case_gemm_tile<8, 8>(bc);
    case_gemm_tile<16, 16>(bc);
    case_gemm_tile<32, 32>(bc);
    case_gemm_tile<128, 1>(bc);
    case_gemm_tile<512, 1, 8u>(bc);

    LUISA_INFO("=== Case 4: warp_reduce ===");
    if (device.compute_warp_size() == 32u) {
        case_warp_reduce<32>(bc);
        case_warp_reduce<64>(bc);
        case_warp_reduce<128>(bc);
        case_warp_reduce<256>(bc);
    } else {
        LUISA_INFO("warp_reduce requires 32 lanes; the fallback backend only "
                   "support warp size 1, so these benchmark rows are not launched.");
        for (auto bs : {32u, 64u, 128u, 256u}) {
            bc.add_row("warp_reduce", std::to_string(bs), bs, 0.0, 0.0,
                       "GB/s", 0, "LAUNCH-FAIL");
        }
    }

    LUISA_INFO("=== Case 5: divergent ===");
    case_divergent<32>(bc);
    case_divergent<64>(bc);
    case_divergent<128>(bc);
    case_divergent<256>(bc);
    case_divergent<512>(bc);
    case_divergent<1024>(bc);

    // Case 6 (register_heavy) runs LAST: on some backends (observed: CUDA)
    // an over-subscribed 1024-thread launch fails at dispatch level with a
    // fatal error instead of spilling, which would abort the process and lose
    // the remaining cases.
    LUISA_INFO("=== Case 7: histogram ===");
    LUISA_INFO("=== Case 7: histogram ===");
    case_histogram<64, false>(bc);
    case_histogram<128, false>(bc);
    case_histogram<256, false>(bc);
    case_histogram<512, false>(bc);
    case_histogram<1024, false>(bc);
    case_histogram<64, true>(bc);
    case_histogram<128, true>(bc);
    case_histogram<256, true>(bc);
    case_histogram<512, true>(bc);
    case_histogram<1024, true>(bc);

    LUISA_INFO("=== Case 8: image_2d ===");
    case_image_2d<64, 1>(bc);
    case_image_2d<1, 64>(bc);
    case_image_2d<8, 8>(bc);
    case_image_2d<16, 16>(bc);
    case_image_2d<256, 1>(bc);
    case_image_2d<1, 256>(bc);
    LUISA_INFO("=== Case 6: register_heavy ===");
    case_register_heavy<64>(bc);
    case_register_heavy<128>(bc);
    case_register_heavy<256>(bc);
    if (backend == "cuda") {
        // The 32 independent float4 accumulators exceed the launch resources of
        // both larger shapes on the current CUDA profile. Preserve documented
        // LAUNCH-FAIL rows instead of aborting inside cuLaunchKernel.
        for (auto bs : {512u, 1024u}) {
            LUISA_INFO("register_heavy<{}> not launched: CUDA reports insufficient "
                       "launch resources for this profile.", bs);
            bc.add_row("register_heavy", std::to_string(bs), bs,
                       0.0, 0.0, "", 0, "LAUNCH-FAIL");
        }
    } else {
        case_register_heavy<512>(bc);
        case_register_heavy<1024>(bc);
    }
    print_markdown(bc.rows);
    print_markdown(bc.rows);

    std::error_code ec;
    luisa::filesystem::create_directories(k_results_dir, ec);
    auto csv_path = luisa::filesystem::path{k_results_dir} /
                  (backend + "_block_size_bench.csv");
    LUISA_INFO("CSV written to {}", csv_path.string());

    // Histogram speedup summary.
    std::cout << "\n### histogram shared-vs-global speedup\n\n"
              << "| block | global ms | shared ms | speedup |\n"
              << "|---|---|---|---|\n";
    for (auto bs : {64u, 128u, 256u, 512u, 1024u}) {
        const BenchRow *g = nullptr, *s = nullptr;
        for (const auto &r : bc.rows) {
            if (r.block_size == bs && r.case_name == "histogram_global") { g = &r; }
            if (r.block_size == bs && r.case_name == "histogram_shared") { s = &r; }
        }
        if (g && s && g->ms_per_dispatch > 0.0 && s->ms_per_dispatch > 0.0) {
            std::cout << "| " << bs << " | " << std::fixed << std::setprecision(4)
                      << g->ms_per_dispatch << " | " << s->ms_per_dispatch
                      << " | " << std::setprecision(2)
                      << g->ms_per_dispatch / s->ms_per_dispatch << "x |\n";
        }
    }
    std::cout << std::endl;

    if (bc.any_fail) {
        LUISA_ERROR("Some correctness checks FAILED.");
        return 1;
    }
    LUISA_INFO("All correctness checks passed.");
    return 0;
}
