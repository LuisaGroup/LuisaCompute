// TileIR -> XIR -> Fallback or Metal4 backend -> ordinary Runtime Stream benchmark.
// Host wall time, with compilation/allocation/upload excluded. No TVM dependency.
#include "tile_xir_test_utils.h"
#include "tile_llm_benchmark.h"
#include "tile_rank_benchmark.h"
#include <luisa/core/logging.h>
#include <luisa/tile/runtime.h>
#include <luisa/tile/bridge/xir/planner.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/stream.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace luisa;
using namespace luisa::compute;
using Clock = std::chrono::steady_clock;

namespace {

[[nodiscard]] int64_t positive(const char *text) {
    auto input = luisa::string_view{text};
    int64_t n{};
    auto result = std::from_chars(input.data(), input.data() + input.size(), n);
    LUISA_ASSERT(result.ec == std::errc{} && result.ptr == input.data() + input.size() && n > 0, "expected positive integer: {}", text);
    return n;
}

[[nodiscard]] double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>{Clock::now() - start}.count();
}

[[nodiscard]] vector<float> values(size_t n, int64_t seed) {
    vector<float> result(n);
    for (auto i = size_t{0}; i < n; i++) { result[i] = static_cast<float>((static_cast<int64_t>(i) * seed + 17) % 127 - 63) / 64.0f; }
    return result;
}

void samples(const char *name, span<const double> values) {
    std::cout << std::quoted(name) << ":[";
    auto separator = "";
    for (auto x : values) {
        std::cout << separator << x;
        separator = ",";
    }
    std::cout << ']';
}

}// namespace

int main(int argc, char *argv[]) {
    auto attention_qk_reduction = false;
    auto attention_pv_reduction = false;
    auto attention = argc > 2 && luisa::string_view{argv[1]} == "llm" && luisa::string_view{argv[2]} == "attention";
    for (auto [name, reduction] : {std::pair{"LUISA_TILE_BENCH_ATTENTION_QK", &attention_qk_reduction},
                                   std::pair{"LUISA_TILE_BENCH_ATTENTION_PV", &attention_pv_reduction}}) {
        if (auto setting = std::getenv(name)) {
            if (!attention) {
                std::cerr << name << " requires llm attention\n";
                return 1;
            }
            auto text = luisa::string_view{setting};
            if (text != "mma" && text != "reduce") {
                std::cerr << name << " must be mma or reduce; got '" << text << "'\n";
                return 1;
            }
            *reduction = text == "reduce";
        }
    }
    if (argc > 1 && (luisa::string_view{argv[1]} == "llm" || luisa::string_view{argv[1]} == "rank")) {
        auto planner = tile::bridge::xir::PlannerOptions{};
        // Diagnostic candidate control belongs to the benchmark, not a
        // kernel-name or environment special case in production planning.
        auto search_grain = uint32_t{0u};
        auto mma_2d = uint32_t{0u};
        for (auto [name, value] : {std::pair{"LUISA_TILE_BENCH_XIR_LOCAL_LANES", &planner.local_lanes},
                                   std::pair{"LUISA_TILE_BENCH_XIR_BLOCK_SIZE", &planner.block_size},
                                   std::pair{"LUISA_TILE_BENCH_XIR_BLOCKS_PER_TASK", &planner.blocks_per_task},
                                   std::pair{"LUISA_TILE_BENCH_XIR_REGION_WORK", &planner.max_unrolled_region_work},
                                   std::pair{"LUISA_TILE_BENCH_XIR_MMA_OUTPUT_BLOCK", &planner.mma_output_block},
                                   std::pair{"LUISA_TILE_BENCH_XIR_MMA_2D_BLOCKING", &mma_2d},
                                   std::pair{"LUISA_TILE_BENCH_XIR_MMA_UNROLL_TERMS", &planner.max_unrolled_mma_terms},
                                   std::pair{"LUISA_TILE_BENCH_XIR_SEARCH_TASK_GRAIN", &search_grain}}) {
            if (auto setting = std::getenv(name)) {
                auto text = luisa::string_view{setting};
                auto parsed = std::from_chars(text.data(), text.data() + text.size(), *value);
                if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
                    std::cerr << "Invalid " << name << " (expected unsigned integer)\n";
                    return 1;
                }
            }
        }
        if (search_grain > 1u) {
            std::cerr << "Invalid LUISA_TILE_BENCH_XIR_SEARCH_TASK_GRAIN (expected 0 or 1)\n";
            return 1;
        }
        planner.search_task_grain = search_grain != 0u;
        if (mma_2d > 1u) {
            std::cerr << "Invalid LUISA_TILE_BENCH_XIR_MMA_2D_BLOCKING (expected 0 or 1)\n";
            return 1;
        }
        planner.enable_mma_2d_blocking = mma_2d != 0u;
        for (auto [name, value] : {std::pair{"LUISA_TILE_BENCH_XIR_WORKER_ACTIVATION", &planner.cost.worker_activation},
                                   std::pair{"LUISA_TILE_BENCH_XIR_TASK_DISPATCH", &planner.cost.task_dispatch}}) {
            if (auto setting = std::getenv(name)) {
                char *end = nullptr;
                *value = std::strtod(setting, &end);
                if (end == setting || *end != '\0') {
                    std::cerr << "Invalid " << name << " (expected cost coefficient)\n";
                    return 1;
                }
            }
        }
        auto backend = string_view{"fallback"};
        if (auto setting = std::getenv("LUISA_TILE_BENCH_XIR_BACKEND")) { backend = setting; }
        if (backend != "fallback" && backend != "simd" && backend != "metal4") {
            std::cerr << "LUISA_TILE_BENCH_XIR_BACKEND must be fallback (or the legacy simd alias) or metal4\n";
            return 1;
        }
        if (luisa::string_view{argv[1]} == "rank") { return test::tile_rank::benchmark(argc, argv, backend, {.xir = &planner}); }
        return test::tile_llm::benchmark(argc, argv, backend, {.xir = &planner}, false, false, attention_qk_reduction, attention_pv_reduction);
    }
    if (argc < 12 || argc > 14) {
        std::cerr << "Usage: benchmark_tile_xir fp32 M N K samples sample-ms warmup-ms output.f32 tile-M tile-N tile-K [planned|canonical|reversed [block-workers]]\n";
        return 1;
    }
    LUISA_ASSERT(luisa::string_view{argv[1]} == "fp32", "only FP32 supported");
    test::tile_xir::Gemm cfg{positive(argv[2]), positive(argv[3]), positive(argv[4]), positive(argv[9]), positive(argv[10]), positive(argv[11])};
    auto count = positive(argv[5]), target_ms = positive(argv[6]), warmup_ms = positive(argv[7]);
    LUISA_ASSERT(cfg.m <= 16384 && cfg.n <= 16384 && cfg.k <= 16384 && cfg.bm <= 64 && cfg.bn <= 64 && cfg.bk <= 64 &&
                     count <= 101 && target_ms <= 10000 && warmup_ms <= 60000,
                 "invalid shape/schedule/timing limits");
    auto require_missing = [](const char *path) {
        std::error_code error;
        auto exists = luisa::filesystem::exists(path, error);
        LUISA_ASSERT(!error, "cannot inspect benchmark path {}: {}", path, error.message());
        LUISA_ASSERT(!exists, "benchmark path already exists: {}", path);
    };
    require_missing(argv[8]);
    auto policy = argc > 12 ? luisa::string_view{argv[12]} : luisa::string_view{"planned"};
    auto planner = tile::bridge::xir::PlannerOptions{};
    if (policy == "canonical") {
        planner.root_axis_order = {0u, 1u};
    } else if (policy == "reversed") {
        planner.root_axis_order = {1u, 0u};
    } else if (policy != "planned") {
        LUISA_ERROR("invalid planner policy: {}", policy);
    }
    if (argc > 13) {
        auto workers = positive(argv[13]);
        LUISA_ASSERT(workers <= 1024, "invalid block worker count: {}", workers);
        planner.block_size = static_cast<uint32_t>(workers);
    }
    log_level_error();
    auto start = Clock::now();
    Context context{argv[0]};
    auto backend_name = string_view{"fallback"};
    if (auto *setting = std::getenv("LUISA_TILE_BENCH_XIR_BACKEND")) { backend_name = setting; }
    // create_device accepts both the canonical "fallback" name and the
    // one-release "simd" alias.
    auto device = context.create_device(backend_name);
    auto stream = device.create_stream(StreamTag::COMPUTE);
    auto runtime_ms = elapsed(start);
    start = Clock::now();
    auto kernel = test::tile_xir::gemm(cfg);
    auto capture_ms = elapsed(start);
    start = Clock::now();
    auto shader = tile::compile(device, kernel, {.xir = &planner});
    auto compile_ms = elapsed(start);
    LUISA_ASSERT(shader, "{}", shader.metadata().error.c_str());
    if (auto path = std::getenv("LUISA_TILE_BENCH_DUMP_SOURCE")) {
        require_missing(path);
        std::ofstream file{path};
        file << shader.metadata().source;
        file.close();
        LUISA_ASSERT(file, "cannot write generated source: {}", path);
    }
    auto host_a = values(cfg.m * cfg.k, 5), host_b = values(cfg.k * cfg.n, 11);
    vector<float> output(cfg.m * cfg.n, std::numeric_limits<float>::quiet_NaN());
    start = Clock::now();
    auto a = device.create_buffer<float>(host_a.size());
    auto b = device.create_buffer<float>(host_b.size());
    auto c = device.create_buffer<float>(output.size());
    stream << a.copy_from(luisa::span{host_a}) << b.copy_from(luisa::span{host_b}) << c.copy_from(luisa::span{output}) << synchronize();
    auto upload_ms = elapsed(start);
    auto batch = [&](uint64_t repetitions) {
        stream.synchronize();
        auto before = Clock::now();
        CommandList commands;
        for (auto i = uint64_t{0}; i < repetitions; i++) { commands << shader(a, b, c).dispatch(); }
        stream << commands.commit() << synchronize();
        return elapsed(before);
    };
    auto cold_ms = batch(1);
    start = Clock::now();
    while (elapsed(start) < warmup_ms) { static_cast<void>(batch(8)); }
    auto actual_warmup_ms = elapsed(start);
    uint64_t repetitions = 1;
    for (auto attempt = 0; attempt < 8; attempt++) {
        auto ms = batch(repetitions);
        if (ms >= target_ms * .8 || repetitions == 100000) { break; }
        auto estimate = repetitions * static_cast<double>(target_ms) / std::max(ms, 1e-6);
        repetitions = std::clamp<uint64_t>(static_cast<uint64_t>(estimate), repetitions + 1, 100000);
    }
    vector<double> throughput, latency;
    for (auto i = 0; i < count; i++) { throughput.emplace_back(1000.0 * batch(repetitions) / repetitions); }
    for (auto i = 0; i < count; i++) { latency.emplace_back(1000.0 * batch(1)); }
    stream << c.copy_to(luisa::span{output}) << synchronize();
    std::ofstream file{argv[8], std::ios::binary};
    file.write(reinterpret_cast<const char *>(output.data()), static_cast<std::streamsize>(output.size() * sizeof(float)));
    file.close();
    LUISA_ASSERT(file, "cannot write output: {}", argv[8]);
    std::cout << std::setprecision(12)
              << "{\"implementation\":\"tile_xir_simd\",\"backend\":\"cpu\",\"precision\":\"fp32\","
                 "\"fast_math\":false,\"relaxed_precision\":false,\"timing\":\"synchronized_host_wall\","
                 "\"batch_policy\":\"one_runtime_command_list_per_batch\",\"m\":"
              << cfg.m << ",\"n\":" << cfg.n << ",\"k\":" << cfg.k
              << ",\"block\":[" << cfg.bm << ',' << cfg.bn << ',' << cfg.bk << ']'
              << ",\"planner_policy\":" << std::quoted(std::string{policy})
              << ",\"repetitions\":" << repetitions << ",\"runtime_init_ms\":" << runtime_ms
              << ",\"capture_ms\":" << capture_ms << ",\"compile_ms\":" << compile_ms
              << ",\"allocation_upload_ms\":" << upload_ms << ",\"cold_call_ms\":" << cold_ms
              << ",\"warmup_ms\":" << actual_warmup_ms << ",\"realization\":" << std::quoted(shader.metadata().realization)
              << ",\"source_hash\":" << std::quoted(std::to_string(luisa::hash<luisa::string_view>{}(shader.metadata().source))) << ',';
    samples("throughput_us", throughput);
    std::cout << ',';
    samples("latency_us", latency);
    std::cout << "}\n";
}
