// Several mutually exclusive task groups can fill the root without
// exhausting any one child pool. Exercise both fan-out and a partial tail.
#include "ut/ut.hpp"
#include <algorithm>
#include <luisa/luisa-compute.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;
using namespace boost::ut::literals;

void test_join_pressure(Device &device, Stream &stream) {
    "wavefront_join_pressure_across_sites"_test = [&] {
        constexpr uint capacity = 1024u;
        constexpr uint count = 8u * capacity + 5u;
        auto out = device.create_buffer<uint>(count);
        auto visits = device.create_buffer<uint>(count);
        luisa::vector<uint> got(count), observed(count), zeros(count);
        for (auto sites : {1u, 4u}) {
            Coroutine<void(Buffer<uint>, Buffer<uint>)> task =
                [sites](BufferUInt dst, BufferUInt hits) {
                    UInt id = dispatch_x();
                    UInt turn = 0u;
                    UInt result = 0u;
                    UInt limit = 2u + id % 5u;
                    $while (turn < limit) {
                        $suspend("intersect");
                        UInt bucket = ((id * 7u) ^ (turn * 9u)) % sites;
                        for (uint i = 0u; i < sites; ++i) {
                            $if (bucket == i) {
                                auto name = luisa::format("shade_{}", i);
                                $suspend(name.c_str());
                                UInt seed = id + turn * 7u;
                                $if (seed % 5u < 3u) {
                                    UInt contribution = 0u;
                                    $await {
                                        $async_inline("advance") { result += 1u; };
                                        $async("compute") {
                                            $suspend("trace");
                                            $if ((seed & 3u) == 0u) {
                                                $suspend("evaluate");
                                            };
                                            hits.atomic(id).fetch_add(1u);
                                            contribution = seed + 2u;
                                        };
                                    };
                                    result += contribution;
                                };
                            };
                        }
                        turn += 1u;
                    };
                    dst.write(id, result);
                };
            expect(task.graph().spawn_edges().size() == sites) << fatal;
            WavefrontCoroSchedulerConfig config;
            config.thread_count = capacity;
            config.report_stats = true;
            config.frame_buffer_compaction = true;
            config.largest_continuation_first = true;
            config.incremental_continuation_counts = true;
            config.fused_continuation_counts = true;
            config.refill_continuations = {"intersect"};
            WavefrontCoroScheduler scheduler{device, task, config};
            expect(scheduler.planned_device_memory_usage() == scheduler.device_memory_usage());
            // Reuse the same scheduler for one lane so priority statistics
            // from the saturated dispatch cannot leak into the next one.
            for (auto lanes : {count, 1u}) {
                stream << out.copy_from(zeros.data()) << visits.copy_from(zeros.data());
                stream << scheduler(out, visits).dispatch(lanes);
                stream << out.copy_to(got.data()) << visits.copy_to(observed.data()) << synchronize();
                for (uint id = 0u; id < lanes; ++id) {
                    uint expected = 0u;
                    uint n = 0u;
                    for (uint j = 0u; j < 2u + id % 5u; ++j) {
                        uint seed = id + j * 7u;
                        if (seed % 5u < 3u) {
                            expected += seed + 3u;
                            ++n;
                        }
                    }
                    expect(got[id] == expected) << id << sites;
                    expect(observed[id] == n) << id << sites;
                }
                const auto &stats = scheduler.last_dispatch_stats();
                expect(stats.generated_count == lanes);
                expect(stats.max_join_wait_count <= std::min(lanes, capacity));
                if (lanes == count && sites == 4u) {
                    expect(stats.max_join_wait_count > 0u);
                    expect(stats.join_priority_step_count > 0u);
                }
                if (lanes == 1u) { expect(stats.join_priority_step_count == 0u); }
            }
        }
    };
}
