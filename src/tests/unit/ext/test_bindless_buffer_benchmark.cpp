// Host-only regression tests for the bindless buffer benchmark's compute
// readback checks and JSON baseline compatibility rules.
#include "ut/ut.hpp"
#include "bindless_buffer_benchmark.h"

#include <memory>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa::test::bindless_benchmark;

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    "bindless_benchmark_checks_unsampled_slots_lanes_and_tail"_test = [] {
        const auto threads = Options{}.threads;
        for (bool divergent : {true, false}) {
            std::vector<uint32_t> bindless(threads);
            for (uint32_t i = 0u; i < threads; ++i) { bindless[i] = cs_read_expected(i, divergent); }
            auto direct = bindless;
            auto mismatch = [&] { return first_cs_read_mismatch(bindless, direct, divergent); };
            expect(eq(mismatch(), threads));
            // The old default stride of 1024 missed both slot 37 and lane 13.
            // Model a divergent read redirected to slot 0, or a patch read
            // redirected to lane 0 of the same slot.
            auto tid = divergent ? 37u : 37u * 64u + 13u;
            auto wrong_tid = divergent ? 0u : 37u * 64u;
            bindless[tid] = bindless[wrong_tid];
            expect(eq(mismatch(), tid));
            direct[tid] = bindless[tid];
            expect(eq(mismatch(), tid)) << "matching outputs must also agree with the CPU";
            bindless[tid] = direct[tid] = cs_read_expected(tid, divergent);
            direct.back() ^= 1u;
            expect(eq(mismatch(), threads - 1u));
        }
    };

    "bindless_benchmark_compares_only_compatible_measurements"_test = [] {
        constexpr std::string_view json = R"({
            "schema":1,"backend":"vk","warmup":0,"iterations":3,"inner_repeats":2,
            "threads":4194304,"cases":[{
                "name":"cs_divergent","stage":"cs","skipped":false,"verified":true,
                "workload_count":4194304,"inner_repeats":2,
                "bindless":{"samples":3,"median_us":1055},"direct":{"samples":3,"median_us":700}
            }]
        })";
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc{
            yyjson_read(json.data(), json.size(), 0u), &yyjson_doc_free};
        auto *root = yyjson_doc_get_root(doc.get());
        auto *item = yyjson_arr_get_first(yyjson_obj_get(root, "cases"));
        expect(item != nullptr);
        if (!item) { return; }
        Options opt{.backend = "vk", .warmup = 0u, .iterations = 3u, .inner_repeats = 2u};
        expect(baseline_config_error(root, opt) == nullptr);
        auto check = [&] { return baseline_case_error(item, opt, "cs", 4194304u); };
        expect(check() == nullptr);
        expect(baseline_case_error(item, opt, "cs", 65536u) != nullptr);
        expect(baseline_case_error(item, opt, "vs", 4194304u) != nullptr);
        // A write case can dispatch fewer threads than requested. Only the
        // actual workload participates in the comparison.
        opt.threads *= 2u;
        expect(baseline_config_error(root, opt) == nullptr && check() == nullptr);
        auto other = opt;
        other.backend = "dx";
        expect(baseline_config_error(root, other) != nullptr);
        for (auto field : {&Options::warmup, &Options::iterations, &Options::inner_repeats}) {
            other = opt;
            ++(other.*field);
            expect(baseline_config_error(root, other) != nullptr);
        }
        yyjson_set_bool(yyjson_obj_get(item, "verified"), false);
        expect(check() != nullptr);
        yyjson_set_bool(yyjson_obj_get(item, "verified"), true);
        yyjson_set_uint(yyjson_obj_get(item, "inner_repeats"), 1u);
        expect(check() != nullptr);
        yyjson_set_uint(yyjson_obj_get(item, "inner_repeats"), 2u);
        auto *timing = yyjson_obj_get(item, "bindless");
        yyjson_set_uint(yyjson_obj_get(timing, "samples"), 1u);
        expect(check() != nullptr);
        yyjson_set_uint(yyjson_obj_get(timing, "samples"), 3u);
        yyjson_set_uint(yyjson_obj_get(timing, "median_us"), 0u);
        expect(check() != nullptr);
        yyjson_set_uint(yyjson_obj_get(timing, "median_us"), 1055u);
        expect(check() == nullptr);
        yyjson_set_null(yyjson_obj_get(item, "workload_count"));
        expect(check() != nullptr);
    };
}
