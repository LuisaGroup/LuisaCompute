// Regression test for replayable kernel-arg expressions driving terminators in
// empty post-suspend merge blocks across state-machine and wavefront schedulers.
#include "ut/ut.hpp"
#include "coro_test_utils.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/coro/schedulers/fused.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>

#include <cmath>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;
using namespace boost::ut::literals;

struct CoroLoopRedefPayload {
    uint key;
    float weight;
};
LUISA_STRUCT(CoroLoopRedefPayload, key, weight) {};

struct CoroLoopReplayParams {
    uint limit;
    uint diffuse;
    uint glossy;
    uint transmission;
};
LUISA_STRUCT(CoroLoopReplayParams, limit, diffuse, glossy, transmission) {};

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

    "loop_redefined_live_in_ssa_across_sequential_suspends"_test = [&] {
        constexpr uint32_t count = 128u;
        constexpr uint32_t iters = 3u;
        auto in_vecs = device.create_buffer<float4>(count * iters);
        auto in_payloads = device.create_buffer<CoroLoopRedefPayload>(count * iters);
        auto output = device.create_buffer<float>(count);

        luisa::vector<float4> host_vecs(count * iters);
        luisa::vector<CoroLoopRedefPayload> host_payloads(count * iters);
        for (uint32_t i = 0u; i < count * iters; ++i) {
            host_vecs[i] = float4{
                static_cast<float>((i % 13u) + 1u) * 0.25f,
                static_cast<float>((i % 7u) + 2u) * 0.5f,
                static_cast<float>((i % 5u) + 1u) * 0.75f,
                static_cast<float>((i % 11u) + 1u) * 0.125f,
            };
            host_payloads[i] = CoroLoopRedefPayload{
                .key = (i * 5u + 3u) & 7u,
                .weight = static_cast<float>((i % 9u) + 1u) * 0.3f,
            };
        }
        stream << in_vecs.copy_from(host_vecs.data())
               << in_payloads.copy_from(host_payloads.data())
               << synchronize();

        Coroutine<void(Buffer<float4>, Buffer<CoroLoopRedefPayload>, Buffer<float>, uint32_t, uint32_t)> coroutine =
            [=](BufferFloat4 vecs, BufferVar<CoroLoopRedefPayload> payloads, BufferFloat out,
                UInt mask_a, UInt mask_b) {
                auto x = dispatch_id().x;
                Float acc = 0.0f;
                UInt s = 0u;
                $while (s < iters) {
                    auto idx = x * iters + s;
                    Float4 q = vecs.read(idx);
                    Var<CoroLoopRedefPayload> p = payloads.read(idx);
                    Float d2 = q.x * q.x + q.y * q.y + 1.0f;
                    Float inv_d = 1.0f / sqrt(d2);

                    UInt step_a = 0u;
                    $loop {
                        $if (step_a >= 1u) { $break; };
                        step_a += 1u;
                        $if (((mask_a >> s) & 1u) != 0u) {
                            $suspend("stage_a");
                        };
                    };

                    // Use both scalar and aggregate SSA values from the outer loop body after stage_a.
                    acc += q.x * inv_d + cast<float>(p.key + 1u) * 0.1f;

                    UInt step_b = 0u;
                    $loop {
                        $if (step_b >= 1u) { $break; };
                        step_b += 1u;
                        $if (((mask_b >> s) & 1u) != 0u) {
                            $suspend("stage_b");
                        };
                    };

                    // Also read after stage_b: when resumed at stage_b in iteration s=0 and
                    // looping back to s=1 without suspending at stage_a, q/p/d2/inv_d here
                    // must reflect s=1 rather than the resumed frame payload from s=0.
                    acc += q.y * d2 + p.weight * q.w;
                    s += 1u;
                };
                out.write(x, acc);
            };

        auto reference = [&](uint32_t x, uint32_t, uint32_t) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < iters; ++s) {
                auto idx = x * iters + s;
                auto q = host_vecs[idx];
                auto p = host_payloads[idx];
                float d2 = q.x * q.x + q.y * q.y + 1.0f;
                float inv_d = 1.0f / std::sqrt(d2);
                acc += q.x * inv_d + static_cast<float>(p.key + 1u) * 0.1f;
                acc += q.y * d2 + p.weight * q.w;
            }
            return acc;
        };

        for (auto [mask_a, mask_b] : {
                 std::pair{0b000u, 0b000u},
                 std::pair{0b000u, 0b001u},
                 std::pair{0b100u, 0b001u},
                 std::pair{0b100u, 0b011u},
                 std::pair{0b101u, 0b010u},
                 std::pair{0b111u, 0b111u},
             }) {
            auto check = [&](luisa::string_view label) {
                luisa::vector<float> values(count, 0.0f);
                stream << output.copy_to(luisa::span{values}) << synchronize();
                for (uint32_t i = 0u; i < count; ++i) {
                    const auto exp = reference(i, mask_a, mask_b);
                    expect(std::abs(values[i] - exp) <= 1e-4f)
                        << label << " mask_a=" << mask_a << " mask_b=" << mask_b
                        << " idx=" << i << " got=" << values[i] << " exp=" << exp;
                }
            };
            {
                StateMachineCoroScheduler scheduler{device, coroutine};
                stream << scheduler(in_vecs, in_payloads, output, mask_a, mask_b).dispatch(count);
                check("state_machine");
            }
            for (bool soa : {false, true}) {
                WavefrontCoroSchedulerConfig config;
                config.thread_count = count;
                config.global_memory_soa = soa;
                config.frame_buffer_compaction = true;
                WavefrontCoroScheduler scheduler{device, coroutine, config};
                stream << scheduler(in_vecs, in_payloads, output, mask_a, mask_b).dispatch(count);
                check(soa ? "wavefront_soa" : "wavefront_aos");
            }
        }
    };

    "loop_replayable_struct_extract_across_retry_suspend_fork"_test = [&] {
        // Outer grid-stride loop extracts 4 struct-argument members before an
        // inner retry suspend loop; post-suspend fork's even arm skips using
        // them and jumps to the loop back-edge while the odd arm reads all 4.
        // Without dominance checking in CoroSplitValueResolver::_value_map,
        // the resume scope reuses the non-dominating next-iteration extracts,
        // turning them into uninitialized reg2mem spills on resumed odd lanes.
        constexpr uint32_t count = 128u;
        constexpr uint32_t passes = 2u;
        constexpr uint32_t total = count * passes;
        auto output = device.create_buffer<uint4>(total);
        auto waits = device.create_buffer<uint>(total);
        luisa::vector<uint> host_waits(total);
        for (uint32_t i = 0u; i < total; ++i) {
            host_waits[i] = (i % count) % 3u;
        }
        stream << waits.copy_from(host_waits.data()) << synchronize();

        Coroutine<void(Buffer<uint4>, Buffer<uint>, CoroLoopReplayParams, uint, uint)> coroutine =
            [](BufferUInt4 out, BufferUInt missing, Var<CoroLoopReplayParams> p,
               UInt n, UInt stride) {
                UInt tid = dispatch_x();
                $while (tid < n) {
                    const UInt wait = missing.read(tid);
                    const UInt lim0 = p.limit;
                    const UInt lim1 = p.diffuse;
                    const UInt lim2 = p.glossy;
                    const UInt lim3 = p.transmission;
                    UInt i = 0u;
                    $loop {
                        const Bool ready = (i >= wait);
                        $if (ready) {
                            $if ((tid & 1u) == 0u) {
                                out.write(tid, make_uint4(101u, 202u, 303u, 404u));
                            } $else {
                                out.write(tid, make_uint4(lim0, lim1, lim2, lim3));
                            };
                        };
                        $if (ready) { $break; };
                        i += 1u;
                        $suspend("retry");
                    };
                    tid += stride;
                };
            };

        auto run_and_verify = [&](luisa::string_view label, auto &scheduler) {
            luisa::vector<uint4> got(total);
            for (auto params : {CoroLoopReplayParams{13u, 29u, 43u, 59u},
                                CoroLoopReplayParams{127u, 3u, 9u, 55u}}) {
                std::fill(got.begin(), got.end(), make_uint4(0xccccccccu));
                stream << output.copy_from(got.data()) << synchronize();
                stream << scheduler(output, waits, params, total, count).dispatch(count);
                stream << output.copy_to(got.data()) << synchronize();
                for (uint32_t i = 0u; i < total; ++i) {
                    const uint4 exp = ((i & 1u) == 0u) ?
                                          make_uint4(101u, 202u, 303u, 404u) :
                                          make_uint4(params.limit, params.diffuse,
                                                     params.glossy, params.transmission);
                    expect(got[i].x == exp.x && got[i].y == exp.y &&
                           got[i].z == exp.z && got[i].w == exp.w)
                        << label << " i=" << i << " wait=" << host_waits[i]
                        << " got=(" << got[i].x << "," << got[i].y << ","
                        << got[i].z << "," << got[i].w << ") exp=("
                        << exp.x << "," << exp.y << "," << exp.z << "," << exp.w << ")";
                }
            }
        };

        {
            StateMachineCoroScheduler scheduler{device, coroutine};
            run_and_verify("state_machine", scheduler);
        }
        for (bool soa : {false, true}) {
            WavefrontCoroSchedulerConfig config;
            config.thread_count = 64u;
            config.global_memory_soa = soa;
            config.frame_buffer_compaction = true;
            WavefrontCoroScheduler scheduler{device, coroutine, config};
            run_and_verify(soa ? "wavefront_soa" : "wavefront_aos", scheduler);
        }
        for (bool soa : {false, true}) {
            FusedCoroSchedulerConfig config;
            config.thread_count = 64u;
            config.global_memory_soa = soa;
            FusedCoroScheduler scheduler{device, coroutine, config};
            run_and_verify(soa ? "fused_soa" : "fused_aos", scheduler);
        }
    };

    return luisa::test::coro_test::run_tests(argc, argv);
}
