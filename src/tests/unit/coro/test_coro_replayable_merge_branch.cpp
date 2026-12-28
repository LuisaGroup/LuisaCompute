// Regression test for replayable kernel-arg expressions driving terminators in
// empty post-suspend merge blocks across state-machine and wavefront schedulers.
#include "ut/ut.hpp"
#include "coro_test_utils.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;
using namespace boost::ut::literals;

int main(int argc, char *argv[]) {
    auto options = luisa::test::coro_test::parse_options(argc, argv);
    auto dc = luisa::test::coro_test::create_device(options);
    auto &device = dc.device;
    auto stream = device.create_stream();

    "replayable_empty_merge_branch_and_switch"_test = [&] {
        constexpr uint32_t count = 128u;
        auto output = device.create_buffer<uint32_t>(count);

        Coroutine<void(Buffer<uint32_t>, uint32_t, uint32_t)> coroutine =
            [](BufferUInt out, UInt phase, UInt mode) {
                auto x = dispatch_id().x;
                auto is_replay = phase != 2u;
                auto mode_key = (mode + 1u) & 3u;
                UInt acc = x * 3u + 1u;

                $if ((x & 1u) == 0u) {
                    acc += 5u;
                    $suspend("even");
                    acc += 7u;
                }
                $else {
                    acc += 11u;
                    $suspend("odd");
                    acc += 13u;
                };

                // Immediately branch on replayable kernel-arg expressions in
                // the post-suspend merge block with no intervening work.
                $if (is_replay) {
                    acc *= 2u;
                }
                $else {
                    acc += 100u;
                };

                $switch (mode_key) {
                    $case (0u) { acc += 17u; };
                    $case (1u) { acc += 29u; };
                    $case (2u) { acc += 41u; };
                    $default { acc += 53u; };
                };

                out.write(x, acc);
            };

        auto reference = [](uint32_t x, uint32_t phase, uint32_t mode) {
            uint32_t acc = x * 3u + 1u;
            acc += ((x & 1u) == 0u) ? (5u + 7u) : (11u + 13u);
            if (phase != 2u) {
                acc *= 2u;
            } else {
                acc += 100u;
            }
            switch ((mode + 1u) & 3u) {
                case 0u: acc += 17u; break;
                case 1u: acc += 29u; break;
                case 2u: acc += 41u; break;
                default: acc += 53u; break;
            }
            return acc;
        };

        for (uint32_t phase : {0u, 1u, 2u}) {
            for (uint32_t mode : {0u, 1u, 2u, 3u}) {
                auto check = [&](luisa::string_view label) {
                    luisa::vector<uint32_t> values(count, 0u);
                    stream << output.copy_to(luisa::span{values}) << synchronize();
                    for (uint32_t i = 0u; i < count; ++i) {
                        const auto exp = reference(i, phase, mode);
                        expect(values[i] == exp)
                            << label << " phase=" << phase << " mode=" << mode
                            << " idx=" << i << " got=" << values[i] << " exp=" << exp;
                    }
                };
                {
                    StateMachineCoroScheduler scheduler{device, coroutine};
                    stream << scheduler(output, phase, mode).dispatch(count);
                    check("state_machine");
                }
                for (bool soa : {false, true}) {
                    WavefrontCoroSchedulerConfig config;
                    config.thread_count = count;
                    config.global_memory_soa = soa;
                    config.frame_buffer_compaction = true;
                    WavefrontCoroScheduler scheduler{device, coroutine, config};
                    stream << scheduler(output, phase, mode).dispatch(count);
                    check(soa ? "wavefront_soa" : "wavefront_aos");
                }
            }
        }
    };

    return luisa::test::coro_test::run_tests(argc, argv);
}
