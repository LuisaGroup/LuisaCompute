#include "ut/ut.hpp"
#include "coro_test_utils.h"

#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/sugar.h>

#include <array>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;

namespace {

class ResumeAnnotation final : public WavefrontCoroSchedulerExtensionHandler {
public:
    [[nodiscard]] string_view name() const noexcept override { return "producer annotation"; }
    [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
        return WavefrontCoroExtensionExecution::before_resume;
    }
    void dispatch(const WavefrontCoroExtensionDispatchContext &) noexcept override {}
};

}// namespace

int main(int argc, char *argv[]) {
    auto options = luisa::test::coro_test::parse_options(argc, argv);
    "wavefront_multi_stage_structured_pipeline"_test = [options] {
        constexpr uint N = 67u;
        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        auto stream = device.create_stream();
        auto visits = device.create_buffer<uint>(N * 4u);
        for (auto annotated : {false, true}) {
            Coroutine<void(Buffer<uint>)> coro{[annotated, N](BufferUInt visits) {
                const UInt id = dispatch_x();
                if (annotated) {
                    $suspend("publish", coro_annotation("luisa.test.producer").read("id", id));
                } else {
                    $suspend("publish");
                }
                UInt tag = 0u;
                $await {
                    $async_inline("main") {
                        $suspend("main_resume");
                        tag = id + 1u;
                    };
                    $async("pipeline") {
                        $suspend("stage0");
                        visits.atomic(id).fetch_add(1u);
                        $if (id % 3u != 0u) {
                            $suspend("stage1");
                            visits.atomic(id + N).fetch_add(1u);
                        };
                        $if ((id & 7u) == 0u) {
                            $suspend("stage2");
                            visits.atomic(id + 2u * N).fetch_add(1u);
                        };
                    };
                };
                $suspend("after_pipeline");
                visits.write(id + 3u * N, tag + visits.read(id) + visits.read(id + N) +
                                              visits.read(id + 2u * N));
            }};
            expect(coro.graph().spawn_edge_count() == 1u) << fatal;
            for (auto soa : {false, true}) {
                for (uint mode = 0u; mode < 3u; ++mode) {
                    WavefrontCoroSchedulerConfig config;
                    config.thread_count = 8u;
                    config.child_frame_capacity = 3u;
                    config.global_memory_soa = soa;
                    config.frame_buffer_compaction = true;
                    config.execution_block_size = 32u;
                    config.largest_continuation_first = true;
                    config.incremental_continuation_counts = mode != 0u;
                    config.fused_continuation_counts = mode == 2u;
                    config.report_stats = true;
                    WavefrontCoroScheduler scheduler{device, coro, config};
                    if (annotated) {
                        scheduler.register_extension_handler(stream, [](auto &, auto &) {
                            return luisa::make_unique<ResumeAnnotation>();
                        });
                    }
                    for (uint repeat = 0u; repeat < 2u; ++repeat) {
                        luisa::vector<uint> result(N * 4u, 0u);
                        stream << visits.copy_from(luisa::span{result});
                        stream << scheduler(visits).dispatch(N);
                        stream << visits.copy_to(luisa::span{result}) << synchronize();
                        std::array<uint, 3u> totals{};
                        for (uint i = 0u; i < N; ++i) {
                            std::array<uint, 3u> expected{1u, uint(i % 3u != 0u), uint(i % 8u == 0u)};
                            auto tag = i + 1u;
                            for (uint j = 0u; j < 3u; ++j) {
                                expect(eq(result[i + j * N], expected[j]));
                                totals[j] += expected[j];
                                tag += expected[j];
                            }
                            expect(eq(result[i + 3u * N], tag)) << "joined lane " << i;
                        }
                        const auto &stats = scheduler.last_dispatch_stats();
                        expect(stats.generated_count == N);
                        std::array<uint64_t, 3u> visits_by_stage{};
                        for (const auto &node : stats.continuations) {
                            if (node.name == "stage0") { visits_by_stage[0] += node.executed_count; }
                            if (node.name == "stage1") { visits_by_stage[1] += node.executed_count; }
                            if (node.name == "stage2") { visits_by_stage[2] += node.executed_count; }
                        }
                        for (uint j = 0u; j < 3u; ++j) {
                            expect(visits_by_stage[j] == totals[j]) << "stage " << j;
                        }
                    }
                }
            }
        }
    };
    return luisa::test::coro_test::run_tests(argc, argv);
}
