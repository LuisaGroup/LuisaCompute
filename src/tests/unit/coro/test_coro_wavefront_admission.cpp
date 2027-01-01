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

class ProducerAnnotation final : public WavefrontCoroSchedulerExtensionHandler {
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
    auto dc = luisa::test::coro_test::create_device(options);
    auto &device = dc.device;
    auto stream = device.create_stream();
    "wavefront_structured_admission_reuses_only_completed_children"_test = [&] {
        constexpr uint lanes = 11u;
        constexpr uint rounds = 3u;
        auto visits = device.create_buffer<uint>(lanes * (rounds + 1u));
        for (auto annotated : {false, true}) {
            Coroutine<void(Buffer<uint>)> coroutine{[annotated, lanes, rounds](BufferUInt result) {
                const UInt id = dispatch_x();
                $if ((id & 1u) == 0u) {
                    $suspend("prelude");
                };
                UInt total = 0u;
                $for (i, rounds) {
                    if (annotated) {
                        $suspend("producer", coro_annotation("test.admission").read("id", id));
                    } else {
                        $suspend("producer");
                    }
                    UInt main_value = 0u;
                    UInt side_value = 0u;
                    $await {
                        $async_inline("main") {
                            $suspend("parent_step");
                            main_value = id + i;
                        };
                        $async("consumer") {
                            $suspend("child_step");
                            $if (((id + i) & 1u) == 0u) {
                                $suspend("child_delayed");
                            };
                            side_value = 2u * id + i;
                            result.atomic(id + i * lanes).fetch_add(1u);
                        };
                    };
                    total += main_value + side_value;
                };
                result.write(id + rounds * lanes, total);
            }};
            expect(coroutine.graph().spawn_edge_count() == 1u) << fatal;
            for (auto soa : {false, true}) {
                for (uint mode = 0u; mode < 3u; ++mode) {
                    WavefrontCoroSchedulerConfig config;
                    config.thread_count = 4u;
                    config.child_frame_capacity = 1u;
                    config.largest_continuation_first = true;
                    config.global_memory_soa = soa;
                    config.frame_buffer_compaction = true;
                    config.incremental_continuation_counts = mode != 0u;
                    config.fused_continuation_counts = mode == 2u;
                    config.report_stats = true;
                    WavefrontCoroScheduler scheduler{device, coroutine, config};
                    if (annotated) {
                        scheduler.register_extension_handler(stream, [](auto &, auto &) {
                            return luisa::make_unique<ProducerAnnotation>();
                        });
                    }
                    for (uint repeat = 0u; repeat < 2u; ++repeat) {
                        std::array<uint, lanes * (rounds + 1u)> actual{};
                        stream << visits.copy_from(luisa::span{actual});
                        stream << scheduler(visits).dispatch(lanes);
                        stream << visits.copy_to(luisa::span{actual}) << synchronize();
                        for (uint id = 0u; id < lanes; ++id) {
                            for (uint i = 0u; i < rounds; ++i) {
                                expect(eq(actual[id + i * lanes], 1u)) << "lane " << id << " round " << i;
                            }
                            expect(eq(actual[id + rounds * lanes], 9u * id + 6u)) << "joined lane " << id;
                        }
                        const auto &stats = scheduler.last_dispatch_stats();
                        expect(stats.generated_count == lanes);
                        uint64_t main_visits = 0u, children = 0u, delayed = 0u;
                        for (const auto &node : stats.continuations) {
                            if (node.name == "parent_step") { main_visits += node.executed_count; }
                            if (node.name == "child_step") { children += node.executed_count; }
                            if (node.name == "child_delayed") { delayed += node.executed_count; }
                        }
                        expect(main_visits == lanes * rounds);
                        expect(children == lanes * rounds);
                        expect(delayed == (lanes * rounds + 1u) / 2u);
                    }
                }
            }
        }
    };
    return luisa::test::coro_test::run_tests(argc, argv);
}
