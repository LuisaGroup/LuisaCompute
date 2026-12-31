// Several mutually exclusive task groups can fill the root without
// exhausting any one child pool. Exercise both fan-out and a partial tail.
#include "ut/ut.hpp"
#include "coro_test_env.h"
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
    "wavefront_successor_accounts_for_reference_writes_in_value_calls"_test = [] {
        using Builder = luisa::compute::detail::FunctionBuilder;
        using Proof = luisa::compute::coro::detail::WavefrontTransition;
        CoroFrameDesc desc;
        Callable<uint(uint &)> overwrite = [](UInt &token) {
            token = CoroFrame::TERMINAL_TOKEN;
            return 7u;
        };
        auto make = [&](bool clobber, bool restore) {
            return Builder::define_callable([&] {
                auto b = Builder::current();
                auto u = Type::of<uint>();
                auto frame = b->reference(desc.frame_type());
                auto token = b->member(u, frame, CoroFrameDesc::target_token_index);
                auto target = b->literal(u, 13u);
                b->assign(token, target);
                if (clobber) {
                    b->assign(b->local(u), b->call(u, overwrite.function(), {token}));
                }
                if (restore) { b->assign(token, target); }
                b->return_();
            });
        };
        auto plain = make(false, false);
        auto modified = make(true, false);
        auto reassigned = make(true, true);
        expect(Proof::is_total(plain->function(), 13u));
        expect(!Proof::is_total(plain->function(), 12u));
        expect(!Proof::is_total(modified->function(), 13u));
        expect(Proof::is_total(reassigned->function(), 13u));
    };


    "unified_wavefront_batches_without_child_domains"_test = [&] {
        const auto caps = device.query<DeviceExecutionInfo>();
        constexpr uint capacity = 1024u;
        constexpr uint lanes = 3u * capacity + 37u;
        auto out = device.create_buffer<uint>(lanes);
        auto visits = device.create_buffer<uint>(lanes);
        luisa::vector<uint> got(lanes), observed(lanes), zero(lanes);
        // The three independent routes share a producer and later converge.
        // No task domain or side ring is needed for the snapshot.
        Coroutine<void(Buffer<uint>, Buffer<uint>)> paths =
            [](BufferUInt dst, BufferUInt seen) {
                UInt id = dispatch_x();
                UInt value = id;
                UInt turn = 0u;
                $while (turn < 1u + id % 3u) {
                    $switch ((id + turn) % 3u) {
                        $case (0u) { $suspend("first"); value += 1u; };
                        $case (1u) { $suspend("second"); value += 2u; };
                        $default { $suspend("third"); value += 3u; };
                    };
                    seen.atomic(id).fetch_add(1u);
                    $suspend("common");
                    turn += 1u;
                };
                dst.write(id, value);
            };
        expect(paths.graph().spawn_edges().empty()) << fatal;
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = capacity;
        cfg.report_stats = true;
        cfg.largest_continuation_first = true;
        cfg.incremental_continuation_counts = true;
        cfg.fused_continuation_counts = true;
        cfg.frame_buffer_compaction = true;
        WavefrontCoroScheduler scheduler{device, paths, cfg};
        expect(scheduler.planned_device_memory_usage() == scheduler.device_memory_usage());
        for (bool enabled : {false, true}) {
            luisa::test::coro_test::ScopedEnvVar batching{
                "LUISA_CORO_WAVEFRONT_BATCH_QUEUES", enabled ? "1" : "0"};
            luisa::test::coro_test::ScopedEnvVar verify{
                "LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", nullptr};
            stream << out.copy_from(zero.data()) << visits.copy_from(zero.data());
            stream << scheduler(out, visits).dispatch(lanes);
            stream << out.copy_to(got.data()) << visits.copy_to(observed.data()) << synchronize();
            for (uint id = 0u; id < lanes; ++id) {
                uint expected = id;
                const uint rounds = 1u + id % 3u;
                for (uint turn = 0u; turn < rounds; ++turn) {
                    expected += 1u + (id + turn) % 3u;
                }
                expect(got[id] == expected) << id;
                expect(observed[id] == rounds) << id;
            }
            const auto &stats = scheduler.last_dispatch_stats();
            expect(stats.generated_count == lanes);
            expect((stats.shared_gather_count != 0u) == enabled);
            expect(stats.merged_gather_count >= stats.shared_gather_count);
            expect(stats.merged_admission_count == 0u);
            expect((stats.count_readback_batches != 0u) ==
                   (enabled && caps && caps->stream_signal_event_cmd));
        }
    };

    "wavefront_batches_a_collector_before_its_consumer"_test = [&] {
        constexpr uint lanes = 12288u;
        auto values = device.create_buffer<uint>(lanes);
        luisa::vector<uint> zero(lanes), result(lanes);
        Coroutine<void(Buffer<uint>)> program = [](BufferUInt dst) {
            const auto id = dispatch_x();
            $if (id % 3u == 0u) {
                $suspend("producer");
                dst.atomic(id).fetch_add(2u);
            };
            $suspend("consumer");
            dst.atomic(id).fetch_add(1u);
        };
        auto producer = program.graph().node_by_name("producer");
        auto consumer = program.graph().node_by_name("consumer");
        expect(producer && consumer) << fatal;
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = lanes;
        cfg.report_stats = true;
        cfg.largest_continuation_first = true;
        cfg.incremental_continuation_counts = true;
        cfg.fused_continuation_counts = true;
        cfg.frame_buffer_compaction = true;
        cfg.collect_continuations = {"consumer", "producer"};
        WavefrontCoroScheduler scheduler{device, program, cfg};
        expect(scheduler.planned_device_memory_usage() == scheduler.device_memory_usage());
        for (bool enabled : {false, true}) {
            luisa::test::coro_test::ScopedEnvVar batching{
                "LUISA_CORO_WAVEFRONT_BATCH_QUEUES", enabled ? "1" : "0"};
            luisa::test::coro_test::ScopedEnvVar threshold{
                "LUISA_CORO_WAVEFRONT_BATCH_MIN_COUNT", "4096"};
            luisa::test::coro_test::ScopedEnvVar verify{
                "LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", nullptr};
            stream << values.copy_from(zero.data());
            stream << scheduler(values).dispatch(lanes);
            stream << values.copy_to(result.data()) << synchronize();
            for (uint i = 0u; i < lanes; ++i) {
                expect(result[i] == (i % 3u == 0u ? 3u : 1u)) << i;
            }
            const auto &stats = scheduler.last_dispatch_stats();
            const auto &target = stats.continuations[consumer->index];
            expect(stats.continuations[producer->index].executed_count == lanes / 3u);
            expect(target.executed_count == lanes);
            expect(target.dispatch_count == (enabled ? 1u : 2u)) << target.dispatch_count;
        }
    };

    "wavefront_single_successor_reuses_indices_only_for_a_total_transition"_test = [&] {
        constexpr uint lanes = 3072u + 37u;
        auto buffer = device.create_buffer<uint>(lanes);
        luisa::vector<uint> zero(lanes), got(lanes);
        constexpr std::array vertices{
            make_float3(-1.0f, -1.0f, 0.0f), make_float3(1.0f, -1.0f, 0.0f),
            make_float3(0.0f, 1.0f, 0.0f)};
        constexpr std::array triangles{Triangle{0u, 1u, 2u}};
        auto positions = device.create_buffer<float3>(vertices.size());
        auto faces = device.create_buffer<Triangle>(triangles.size());
        auto mesh = device.create_mesh(positions, faces);
        auto accel = device.create_accel();
        accel.emplace_back(mesh, make_float4x4(1.0f), 0xffu, false);
        stream << positions.copy_from(luisa::span{vertices})
               << faces.copy_from(luisa::span{triangles}) << mesh.build()
               << accel.build() << synchronize();
        enum class Case { dense, collect_source, early_exit, collect_target };
        for (auto test : {Case::dense, Case::collect_source, Case::early_exit, Case::collect_target}) {
            const bool may_stop = test == Case::early_exit;
            const bool sparse = test == Case::collect_source;
            const bool collect_target = test == Case::collect_target;
            Coroutine<void(Buffer<uint>)> p = [may_stop, sparse, &accel](BufferUInt output) {
                UInt id = dispatch_x();
                if (sparse) {
                    $if ((id & 1u) == 0u) { $return(); };
                }
                $suspend("visit");
                auto ray = make_ray(make_float3(0.f, 0.f, 1.f), make_float3(0.f, 0.f, -1.f));
                UInt seen = 0u;
                auto hit = accel->traverse(ray, {})
                               .on_surface_candidate([&](SurfaceCandidate &candidate) {
                                   seen += 1u;
                                   candidate.commit();
                               })
                               .trace();
                output.atomic(id).fetch_add(seen + select(0u, 2u, !hit->miss()));
                if (may_stop) {
                    $if ((id & 1u) == 0u) { $return(); };
                }
                $suspend("finish");
                output.atomic(id).fetch_add(7u);
            };
            auto *visit = p.graph().node_by_name("visit", 0u);
            auto *finish = p.graph().node_by_name("finish", 0u);
            expect(visit && finish) << fatal;
            // A unique outgoing edge alone cannot rule out early termination.
            expect(visit->targets.size() == 1u);
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 1024u;
            cfg.report_stats = true;
            cfg.largest_continuation_first = true;
            cfg.incremental_continuation_counts = true;
            cfg.fused_continuation_counts = true;
            cfg.frame_buffer_compaction = !sparse;
            if (sparse) {
                cfg.collect_continuations = {"visit"};
                cfg.refill_continuations = {"visit"};
            } else if (collect_target) {
                cfg.collect_continuations = {"finish"};
            }
            WavefrontCoroScheduler scheduler{device, p, cfg};
            expect(scheduler.planned_device_memory_usage() == scheduler.device_memory_usage());
            for (const bool enabled : {false, true}) {
                luisa::test::coro_test::ScopedEnvVar batching{
                    "LUISA_CORO_WAVEFRONT_BATCH_QUEUES", enabled ? "1" : "0"};
                luisa::test::coro_test::ScopedEnvVar verify{
                    "LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", nullptr};
                stream << buffer.copy_from(zero.data());
                stream << scheduler(buffer).dispatch(lanes);
                stream << buffer.copy_to(got.data()) << synchronize();
                for (uint i = 0u; i < lanes; ++i) {
                    const auto even = i % 2u == 0u;
                    const auto value = even && sparse ? 0u : (even && may_stop ? 3u : 10u);
                    expect(got[i] == value) << i;
                }
                const auto &stats = scheduler.last_dispatch_stats();
                expect(stats.continuations[visit->index].executed_count ==
                       (sparse ? lanes / 2u : lanes));
                expect(stats.continuations[finish->index].executed_count ==
                       ((sparse || may_stop) ? lanes / 2u : lanes));
                const bool use_indices = enabled && !may_stop && !collect_target;
                const auto &target = stats.continuations[finish->index];
                expect(target.direct_resume_count == stats.direct_resume_count);
                expect((target.direct_resume_count != 0u) == use_indices);
                expect(target.direct_resume_lanes == (use_indices ? target.executed_count : 0u));
                if (sparse) { expect(stats.gather_scan_count > 0u); }
            }
        }
    };

    "wavefront_join_pressure_across_sites"_test = [&] {
        luisa::test::coro_test::ScopedEnvVar batch_enabled{
            "LUISA_CORO_WAVEFRONT_BATCH_QUEUES", "1"};
        luisa::test::coro_test::ScopedEnvVar verify{
            "LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", nullptr};
        const auto caps = device.query<DeviceExecutionInfo>();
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
                    expect(stats.shared_gather_count > 0u);
                    expect(stats.merged_admission_count > 0u);
                    if (caps && caps->stream_signal_event_cmd) {
                        expect(stats.count_readback_batches > 0u);
                    }
                    expect(stats.count_readback_ready <= stats.count_readback_batches);
                    expect(stats.merged_gather_count >= stats.shared_gather_count);
                    expect(stats.merged_gather_count >= stats.merged_admission_count);
                    expect(stats.join_priority_step_count > 0u);
                }
                if (lanes == 1u) { expect(stats.join_priority_step_count == 0u); }
            }
        }
    };

    "wavefront_issues_group_entries_together_with_backpressure"_test = [&] {
        constexpr uint n = 43u;
        constexpr uint child_capacity = 3u;
        auto dst = device.create_buffer<uint>(n);
        auto visits = device.create_buffer<uint>(n);
        luisa::vector<uint> zeros(n), results(n), counts(n);
        for (auto adopted : {false, true}) {
            Coroutine<void(Buffer<uint>, Buffer<uint>)> group =
                [adopted](BufferUInt out, BufferUInt events) {
                    UInt id = dispatch_x();
                    UInt left = 0u;
                    UInt right = id + 2u;
                    UInt extra = 0u;
                    $await {
                        if (adopted) {
                            $async_inline("parent_work") {
                                $suspend("continue_parent");
                                extra = 5u;
                            };
                        }
                        $async("left") {
                            $suspend("l");
                            events.atomic(id).fetch_add(1u);
                            left = id * 2u + 1u;
                        };
                        if (adopted) {
                            $async("right") {
                                $if ((id & 1u) != 0u) { $suspend("r"); };
                                events.atomic(id).fetch_add(2u);
                                right = id + 3u;
                            };
                        }
                    };
                    out.write(id, left + right + extra);
                };
            expect(group.graph().spawn_edge_count() == 1u) << fatal;
            const auto &edge = group.graph().spawn_edge(0u);
            expect(edge.has_stolen_job == adopted);
            expect(edge.jobs.size() == (adopted ? 2u : 1u)) << fatal;
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 13u;
            cfg.child_frame_capacity = child_capacity;
            cfg.report_stats = true;
            cfg.largest_continuation_first = true;
            cfg.incremental_continuation_counts = true;
            cfg.fused_continuation_counts = true;
            cfg.frame_buffer_compaction = true;
            WavefrontCoroScheduler scheduler{device, group, cfg};
            expect(scheduler.planned_device_memory_usage() == scheduler.device_memory_usage());
            for (uint mode : {0u, 1u, 2u}) {
                const bool verify = mode == 1u;
                luisa::test::coro_test::ScopedEnvVar batch_enabled{
                    "LUISA_CORO_WAVEFRONT_BATCH_QUEUES", mode == 2u ? "0" : "1"};
                luisa::test::coro_test::ScopedEnvVar check{
                    "LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", verify ? "1" : nullptr};
                stream << visits.copy_from(zeros.data()) << dst.copy_from(zeros.data());
                stream << scheduler(dst, visits).dispatch(n);
                stream << dst.copy_to(results.data()) << visits.copy_to(counts.data()) << synchronize();
                for (uint id = 0u; id < n; ++id) {
                    expect(results[id] == 3u * id + 3u + (adopted ? 6u : 0u)) << id << adopted;
                    expect(counts[id] == (adopted ? 3u : 1u)) << id << adopted;
                }
                const auto &stats = scheduler.last_dispatch_stats();
                expect(stats.generated_count == n);
                expect(stats.grouped_parent_count == (mode == 0u ? n : 0u));
                expect(stats.scheduler_sync_count + stats.count_readback_batches > 0u);
                expect(stats.grouped_entry_dispatches ==
                       stats.grouped_admission_batches * (adopted ? 3u : 1u));
                if (mode != 0u) {
                    expect(stats.grouped_admission_batches == 0u);
                } else {
                    expect(stats.grouped_admission_batches >= (n + child_capacity - 1u) / child_capacity);
                }
            }
        }
    };

    "wavefront_groups_nested_admissions_after_a_suspend"_test = [&] {
        luisa::test::coro_test::ScopedEnvVar batch_enabled{
            "LUISA_CORO_WAVEFRONT_BATCH_QUEUES", "1"};
        luisa::test::coro_test::ScopedEnvVar verify{
            "LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", nullptr};
        Coroutine<void(Buffer<uint>, Buffer<uint>)> work =
            [](BufferUInt out, BufferUInt counts) {
                UInt lane = dispatch_x();
                UInt result = 0u;
                $await {
                    $async("outer") {
                        $suspend("start_inner");
                        UInt left = 0u;
                        UInt right = 0u;
                        $await {
                            $async_inline("inner_owner") {
                                $suspend("owner_step");
                                left = 2u * lane + 1u;
                                counts.atomic(lane).fetch_add(1u);
                            };
                            $async("inner_child") {
                                $if ((lane & 1u) != 0u) { $suspend("child_step"); };
                                right = lane + 2u;
                                counts.atomic(lane).fetch_add(2u);
                            };
                        };
                        result = left + right;
                    };
                };
                out.write(lane, result);
            };
        expect(work.graph().spawn_edge_count() == 2u) << fatal;
        constexpr uint lanes = 67u;
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 11u;
        cfg.child_frame_capacity = 3u;
        cfg.report_stats = true;
        cfg.largest_continuation_first = true;
        cfg.incremental_continuation_counts = true;
        cfg.fused_continuation_counts = true;
        cfg.frame_buffer_compaction = true;
        WavefrontCoroScheduler scheduler{device, work, cfg};
        auto out = device.create_buffer<uint>(lanes);
        auto counts = device.create_buffer<uint>(lanes);
        luisa::vector<uint> values(lanes), hits(lanes, 0u);
        stream << counts.copy_from(hits.data());
        stream << scheduler(out, counts).dispatch(lanes);
        stream << out.copy_to(values.data()) << counts.copy_to(hits.data()) << synchronize();
        for (uint i = 0u; i < lanes; ++i) {
            expect(values[i] == 3u * i + 3u) << i;
            expect(hits[i] == 3u) << i;
        }
        const auto &stats = scheduler.last_dispatch_stats();
        expect(stats.grouped_parent_count == 2u * lanes);
        expect(stats.grouped_entry_dispatches > stats.grouped_admission_batches);
        expect(scheduler.planned_device_memory_usage() == scheduler.device_memory_usage());
    };
}
